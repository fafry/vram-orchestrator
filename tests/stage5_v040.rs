use std::collections::{BTreeMap, HashMap};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use async_trait::async_trait;
use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::{Request, StatusCode};
use axum::routing::get;
use axum::Router;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tower::ServiceExt;

use vram_orchestrator::config::{
    is_loopback_host, resolve_secret_value, AppConfig, KvCacheType, ModelProfile, PresetProfile,
    ServerConfig, SolverConfig,
};
use vram_orchestrator::doctor::{collect_doctor_report, format_doctor_text, DoctorBackendSection};
use vram_orchestrator::gguf::{estimate_mmproj_bytes, GgufModelInfo, LayerFootprint};
use vram_orchestrator::host::{HostTelemetry, MockHostTelemetry};
use vram_orchestrator::proxy::{build_router, constant_time_eq, ProxyState};
use vram_orchestrator::solver::{solve_with_options, MmprojSpec, MIB, MMPROJ_VISION_RESERVE_BYTES};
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

#[derive(Clone, Default)]
struct RecordingRunner {
    specs: Arc<Mutex<Vec<BackendLaunchSpec>>>,
}

#[async_trait]
impl BackendRunner for RecordingRunner {
    async fn start(
        &self,
        spec: &BackendLaunchSpec,
    ) -> Result<Box<dyn RunningBackend>, SupervisorError> {
        self.specs.lock().unwrap().push(spec.clone());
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

fn make_moe_model(path: &str) -> GgufModelInfo {
    let layers = (0..12)
        .map(|i| LayerFootprint {
            index: i,
            dense_bytes: 100 * MIB,
            moe_expert_bytes: 500 * MIB,
            head_count_kv: 4,
            is_recurrent: false,
        })
        .collect();
    GgufModelInfo {
        path: PathBuf::from(path),
        shards: vec![PathBuf::from(path)],
        version: 3,
        architecture: "qwen4exp".into(),
        name: Some("Test-MoE".into()),
        file_type: Some(20),
        block_count: 12,
        context_length: 131072,
        embedding_length: 2048,
        head_count: 16,
        head_count_kv_per_layer: vec![4; 12],
        key_length: 128,
        value_length: 128,
        sliding_window: None,
        expert_count: 64,
        expert_used_count: 4,
        nextn_predict_layers: 0,
        has_mtp: false,
        mtp_layer_indices: Vec::new(),
        mtp_bytes: 0,
        tokenizer_model: Some("gpt2".into()),
        vocab_size: Some(64000),
        ssm: None,
        tensor_count: 120,
        total_weights_bytes: 12 * 600 * MIB + 400 * MIB,
        token_embd_bytes: 200 * MIB,
        per_layer_embd_bytes: 0,
        output_bytes: 200 * MIB,
        dense_layer_bytes: 12 * 100 * MIB,
        moe_expert_bytes: 12 * 500 * MIB,
        moe_layer_bytes: (0..12).map(|i| (i, 500 * MIB)).collect(),
        other_bytes: 0,
        layers,
        file_size_bytes: 7600 * MIB,
        parse_time_us: 10,
    }
}

fn make_supervisor(
    server_cfg: ServerConfig,
    presets: Vec<PresetProfile>,
    mmproj_path: Option<PathBuf>,
    mmproj_offload_cpu: bool,
) -> (Arc<Supervisor>, RecordingRunner, tempfile::TempDir) {
    let tmp = tempfile::tempdir().unwrap();
    let cal_file = tmp.path().join("cal.json");
    let model_path = PathBuf::from("test-moe.gguf");
    let mut models_map = HashMap::new();
    models_map.insert(model_path.clone(), make_moe_model("test-moe.gguf"));

    let models = vec![ModelProfile {
        id: "test-moe".into(),
        path: model_path,
        backend: Some("llama_cpp".into()),
        draft_path: None,
        mmproj_path,
        mmproj_offload_cpu,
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

    let mut cfg = AppConfig {
        server: server_cfg,
        presets,
        solver: SolverConfig {
            target_context: 32768,
            min_context: 4096,
            max_context: 131072,
            kv_cache_preferences: vec![KvCacheType::Q8_0, KvCacheType::Q4_0],
            strict_gpu: true,
            ..Default::default()
        },
        models: models.clone(),
        ..Default::default()
    };
    cfg.wddm_guard.enabled = false;
    cfg.wddm_guard.calibration_file = Some(cal_file);
    cfg.auto_yield.enabled = false;

    let vram = Arc::new(MockVramProvider::from_mb("RTX 3080 Ti", 12288, 11000));
    let runner = RecordingRunner::default();
    let sup = Arc::new(Supervisor::with_dependencies(
        cfg,
        models,
        vram,
        Arc::new(runner.clone()),
        Arc::new(MapLoader { models: models_map }),
        Arc::new(DummyInspector),
        SupervisorOptions::default(),
    ));
    (sup, runner, tmp)
}

fn with_loopback(mut req: Request<Body>) -> Request<Body> {
    req.extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([127, 0, 0, 1], 0))));
    req
}

async fn read_json(resp: axum::response::Response) -> (StatusCode, Value) {
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let json: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, json)
}

#[test]
fn constant_time_eq_works_and_env_secret_resolves() {
    assert!(constant_time_eq(b"secret-123", b"secret-123"));
    assert!(!constant_time_eq(b"secret-123", b"secret-124"));
    assert!(!constant_time_eq(b"secret-123", b"secret-12"));
    assert!(!constant_time_eq(b"", b"a"));
    assert!(constant_time_eq(b"", b""));

    let var_name = "VRAM_ORCH_TEST_SECRET_V040";
    std::env::set_var(var_name, "  super-secret-env-token  ");
    let resolved =
        resolve_secret_value("server.api_key", Some(&format!("env:{var_name}"))).unwrap();
    assert_eq!(resolved.as_deref(), Some("super-secret-env-token"));
    std::env::remove_var(var_name);

    let err = resolve_secret_value(
        "server.api_key",
        Some("env:VRAM_ORCH_DEFINITELY_MISSING_XYZ"),
    );
    assert!(err.is_err());

    // Ensure Debug output never leaks secret material.
    let srv = ServerConfig {
        api_key: Some("my-top-secret-api-key".into()),
        admin_api_key: Some("my-top-secret-admin-key".into()),
        ..Default::default()
    };
    let dbg = format!("{srv:?}");
    assert!(!dbg.contains("my-top-secret-api-key"));
    assert!(!dbg.contains("my-top-secret-admin-key"));
    assert!(dbg.contains("<redacted>"));

    assert!(is_loopback_host("127.0.0.1"));
    assert!(is_loopback_host("::1"));
    assert!(is_loopback_host("localhost"));
    assert!(!is_loopback_host("0.0.0.0"));
    assert!(!is_loopback_host("::"));
}

#[tokio::test]
async fn auth_middleware_enforces_keys_public_health_and_admin_localhost_only() {
    let server_cfg = ServerConfig {
        api_key: Some("v1-secret".into()),
        admin_api_key: Some("admin-secret".into()),
        admin_localhost_only: true,
        ..Default::default()
    };
    let (sup, _runner, _tmp) = make_supervisor(server_cfg, vec![], None, false);
    let app = build_router(ProxyState::new(sup).unwrap());

    // 1. /health is public and minimal.
    let (st, body) = read_json(
        app.clone()
            .oneshot(Request::get("/health").body(Body::empty()).unwrap())
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body, json!({"status": "ok"}));

    // 2. /v1/models without key -> 401 authentication_error.
    let (st, body) = read_json(
        app.clone()
            .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    assert_eq!(body["error"]["type"], "authentication_error");

    // 3. /v1/models with Bearer and x-api-key -> 200.
    let (st, _) = read_json(
        app.clone()
            .oneshot(
                Request::get("/v1/models")
                    .header("Authorization", "Bearer v1-secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, _) = read_json(
        app.clone()
            .oneshot(
                Request::get("/v1/models")
                    .header("x-api-key", "v1-secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // 4. /admin/status rejects v1 api_key when separate admin_api_key is configured.
    let (st, body) = read_json(
        app.clone()
            .oneshot(with_loopback(
                Request::get("/admin/status")
                    .header("Authorization", "Bearer v1-secret")
                    .body(Body::empty())
                    .unwrap(),
            ))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    assert_eq!(body["error"]["type"], "authentication_error");

    // 5. /admin/status with admin_api_key from loopback -> 200 and no leaked secrets.
    let mut req_ok = Request::get("/admin/status")
        .header("x-api-key", "admin-secret")
        .body(Body::empty())
        .unwrap();
    req_ok.extensions_mut().insert(ConnectInfo(
        "127.0.0.1:54321".parse::<SocketAddr>().unwrap(),
    ));
    let (st, body) = read_json(app.clone().oneshot(req_ok).await.unwrap()).await;
    assert_eq!(st, StatusCode::OK);
    let dumped = body.to_string();
    assert!(!dumped.contains("v1-secret"));
    assert!(!dumped.contains("admin-secret"));

    // 6. /admin/status from non-loopback IP -> 403 Forbidden even with valid admin_api_key.
    let mut req_remote = Request::get("/admin/status")
        .header("Authorization", "Bearer admin-secret")
        .body(Body::empty())
        .unwrap();
    req_remote.extensions_mut().insert(ConnectInfo(
        "192.168.1.42:54321".parse::<SocketAddr>().unwrap(),
    ));
    let (st, body) = read_json(app.oneshot(req_remote).await.unwrap()).await;
    assert_eq!(st, StatusCode::FORBIDDEN);
    assert_eq!(body["error"]["type"], "permission_error");
}

#[tokio::test]
async fn admin_localhost_only_fails_closed_without_connect_info() {
    let server_cfg = ServerConfig {
        admin_localhost_only: true,
        ..Default::default()
    };
    let (sup, _runner, _tmp) = make_supervisor(server_cfg, vec![], None, false);
    let app = build_router(ProxyState::new(sup).unwrap());

    let (st, body) = read_json(
        app.oneshot(Request::get("/admin/status").body(Body::empty()).unwrap())
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN);
    assert_eq!(body["error"]["type"], "permission_error");
}

#[test]
fn mmproj_solver_reserves_vram_plus_256mb_or_offloads_to_cpu_host() {
    let model = make_moe_model("test-moe.gguf");
    let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 6000)
        .query_gpu(0)
        .unwrap();
    let host = MockHostTelemetry::from_mb(16384, 12000, 6, 12).query_host();
    let cfg = SolverConfig {
        target_context: 16384,
        min_context: 4096,
        kv_cache_preferences: vec![KvCacheType::Q8_0],
        strict_gpu: true,
        ..Default::default()
    };

    let base_res = solve_with_options(&model, None, None, &vram, &host, &cfg);
    assert!(!base_res.mmproj_enabled);
    assert_eq!(base_res.mmproj_vram_mb, 0.0);

    let mm_bytes = 1024 * MIB; // 1 GiB projector -> +256 MiB = 1280 MiB VRAM reserve
    let mm_gpu = MmprojSpec {
        path: PathBuf::from("mmproj-model.gguf"),
        bytes: mm_bytes,
        offload_cpu: false,
    };
    let gpu_res = solve_with_options(&model, None, Some(&mm_gpu), &vram, &host, &cfg);
    assert!(gpu_res.mmproj_enabled);
    assert!(!gpu_res.mmproj_offload_cpu);
    assert_eq!(
        gpu_res.memory.mmproj_vram_bytes,
        mm_bytes + MMPROJ_VISION_RESERVE_BYTES
    );
    assert!((gpu_res.mmproj_vram_mb - 1280.0).abs() < 0.01);
    assert!(
        gpu_res.gpu_moe_layers < base_res.gpu_moe_layers,
        "expected GPU mmproj to leave fewer MoE layers on GPU ({} vs {})",
        gpu_res.gpu_moe_layers,
        base_res.gpu_moe_layers
    );
    assert!(gpu_res
        .args
        .windows(2)
        .any(|w| w[0] == "--mmproj" && w[1] == "mmproj-model.gguf"));
    assert!(!gpu_res.args.iter().any(|a| a == "--no-mmproj-offload"));

    let mm_cpu = MmprojSpec {
        path: PathBuf::from("mmproj-model.gguf"),
        bytes: mm_bytes,
        offload_cpu: true,
    };
    let cpu_res = solve_with_options(&model, None, Some(&mm_cpu), &vram, &host, &cfg);
    assert!(cpu_res.mmproj_enabled);
    assert!(cpu_res.mmproj_offload_cpu);
    assert_eq!(cpu_res.memory.mmproj_vram_bytes, 0);
    assert_eq!(cpu_res.mmproj_vram_mb, 0.0);
    assert_eq!(
        cpu_res.host_offload_bytes,
        base_res.host_offload_bytes + mm_bytes
    );
    assert!(cpu_res
        .args
        .windows(2)
        .any(|w| w[0] == "--mmproj" && w[1] == "mmproj-model.gguf"));
    assert!(cpu_res.args.iter().any(|a| a == "--no-mmproj-offload"));
}

#[test]
fn estimate_mmproj_bytes_falls_back_to_file_size_for_non_gguf() {
    let tmp = tempfile::tempdir().unwrap();
    let p = tmp.path().join("mmproj-custom.bin");
    let data = vec![42u8; 4096];
    std::fs::write(&p, &data).unwrap();
    assert_eq!(estimate_mmproj_bytes(&p).unwrap(), 4096);
}

#[tokio::test]
async fn presets_switch_unload_apply_to_next_launch_and_reject_unknown_id() {
    let tmp = tempfile::tempdir().unwrap();
    let fake_mm = tmp.path().join("mmproj-test.gguf");
    std::fs::write(&fake_mm, vec![0u8; 2048]).unwrap();

    let (sup, runner, _tmp2) =
        make_supervisor(ServerConfig::default(), vec![], Some(fake_mm), false);
    let app = build_router(ProxyState::new(Arc::clone(&sup)).unwrap());

    // Initial launch uses model config (32768).
    let lease = sup.acquire("test-moe").await.unwrap();
    assert_eq!(lease.state().plan.ctx_size, 32768);
    drop(lease);

    // GET /admin/status shows default preset, 3 built-ins + default, and mmproj metadata.
    let (st, status) = read_json(
        app.clone()
            .oneshot(with_loopback(
                Request::get("/admin/status").body(Body::empty()).unwrap(),
            ))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(status["active_preset"], "default");
    assert_eq!(status["available_presets"].as_array().unwrap().len(), 4);
    assert_eq!(status["launch_plan"]["mmproj_enabled"], true);
    assert_eq!(status["launch_plan"]["mmproj_offload_cpu"], false);
    assert!(status["launch_plan"]["mmproj_vram_mb"].as_f64().unwrap() >= 256.0);

    // POST /admin/preset unknown -> 400 Bad Request.
    let (st, body) = read_json(
        app.clone()
            .oneshot(with_loopback(
                Request::post("/admin/preset")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"preset":"does_not_exist"}"#))
                    .unwrap(),
            ))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["type"], "invalid_request_error");

    // POST /admin/preset long_ctx with unload_active=true unloads active model and switches preset.
    let (st, body) = read_json(
        app.clone()
            .oneshot(with_loopback(
                Request::post("/admin/preset")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"preset":"long_ctx","unload_active":true}"#))
                    .unwrap(),
            ))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["active_preset"], "long_ctx");
    assert_eq!(body["was_loaded"], true);
    assert!(sup.active_state().await.is_none());

    // Next acquire launches with long_ctx (65536) and --mmproj.
    let lease2 = sup.acquire("test-moe").await.unwrap();
    assert_eq!(lease2.state().plan.ctx_size, 65536);
    drop(lease2);
    {
        let specs = runner.specs.lock().unwrap();
        let last = specs.last().unwrap();
        assert!(last
            .args
            .windows(2)
            .any(|w| w[0] == "-c" && w[1] == "65536"));
        assert!(last.args.windows(2).any(|w| w[0] == "--mmproj"));
    }

    // Reset via query ?preset=default.
    let (st, body) = read_json(
        app.oneshot(with_loopback(
            Request::post("/admin/preset?preset=default")
                .body(Body::empty())
                .unwrap(),
        ))
        .await
        .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["active_preset"], "default");
}

#[tokio::test]
async fn preset_switching_is_case_insensitive_via_supervisor_and_http() {
    let presets = vec![PresetProfile {
        id: "Gaming".into(),
        label: "Gaming (8k)".into(),
        desired_ctx: Some(8192),
        kv_cache_preferences: Some(vec![KvCacheType::Q8_0]),
        moe_strategy: None,
    }];
    let (sup, _runner, _tmp) = make_supervisor(ServerConfig::default(), presets, None, false);
    let app = build_router(ProxyState::new(Arc::clone(&sup)).unwrap());

    let rep = sup
        .set_preset(Some("  GAMING ".into()), false)
        .await
        .unwrap();
    assert_eq!(rep.active_preset, "gaming");
    assert_eq!(sup.active_preset_id(), "gaming");

    let (st, body) = read_json(
        app.clone()
            .oneshot(with_loopback(
                Request::post("/admin/preset")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"preset":"GaMiNg","unload_active":false}"#))
                    .unwrap(),
            ))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["active_preset"], "gaming");

    let (st, body) = read_json(
        app.oneshot(with_loopback(
            Request::post("/admin/preset?preset=DeFaUlT")
                .body(Body::empty())
                .unwrap(),
        ))
        .await
        .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["active_preset"], "default");
}

#[test]
fn doctor_warns_on_non_loopback_without_api_key_and_missing_mmproj() {
    let mut cfg = AppConfig::default();
    cfg.server.host = "0.0.0.0".into();
    cfg.server.api_key = None;
    cfg.models.push(ModelProfile {
        id: "vision-test".into(),
        path: PathBuf::from(r"C:\Users\alice\models\model.gguf"),
        backend: Some("llama_cpp".into()),
        draft_path: None,
        mmproj_path: Some(PathBuf::from(r"C:\Users\alice\models\missing-mmproj.gguf")),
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
        extra_args: vec![],
    });

    let vram = MockVramProvider {
        info: VramInfo {
            index: 0,
            vendor: "NVIDIA".into(),
            name: "Mock GPU".into(),
            total_bytes: 12288 * MIB,
            free_bytes: 10000 * MIB,
            used_bytes: 2288 * MIB,
            compute_capability: None,
            source: "mock".into(),
        },
    };
    let host = MockHostTelemetry::from_mb(16384, 12000, 6, 12);
    let report = collect_doctor_report(&cfg, None, &vram, &host, &DummyInspector, |name, path| {
        let mut flags = BTreeMap::new();
        flags.insert("--mmproj".into(), true);
        flags.insert("--no-mmproj-offload".into(), true);
        DoctorBackendSection {
            name: name.into(),
            path: path.to_string_lossy().into_owned(),
            exists: true,
            version: Some("1.0".into()),
            supported_flags: flags,
            error: None,
        }
    });

    assert!(report
        .config
        .warnings
        .iter()
        .any(|w| w.contains("non-loopback") && w.contains("api_key")));
    assert!(report
        .config
        .warnings
        .iter()
        .any(|w| w.contains("mmproj_path not found")));
    let txt = format_doctor_text(&report);
    assert!(txt.contains("--mmproj=yes"));
    assert!(txt.contains("--no-mmproj-offload=yes"));
    assert!(txt.contains("mmproj (exists: false)"));
}

#[tokio::test]
async fn tray_tooltip_shows_active_preset_within_127_utf16() {
    let (sup, _runner, _tmp) = make_supervisor(ServerConfig::default(), vec![], None, false);
    let _ = sup
        .set_preset(Some("long_ctx".into()), false)
        .await
        .unwrap();
    let status = sup.admin_status();
    assert_eq!(status.active_preset, "long_ctx");
    let tip = vram_orchestrator::tray::format_tooltip(&status);
    assert!(
        tip.contains("Длинный контекст (64k)"),
        "expected preset label in tooltip, got: {tip}"
    );
    assert!(tip.encode_utf16().count() <= vram_orchestrator::tray::MAX_TOOLTIP_UTF16);
}
