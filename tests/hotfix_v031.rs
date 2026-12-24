use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use async_trait::async_trait;
use axum::body::Bytes;
use axum::http::header::CONTENT_TYPE;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::{watch, Notify};

use vram_orchestrator::config::{
    AppConfig, ModelProfile, ServerConfig, SolverConfig, WddmGuardConfig,
};
use vram_orchestrator::gguf::{GgufModelInfo, LayerFootprint};
use vram_orchestrator::proxy::{build_router, ProxyState};
use vram_orchestrator::solver::MIB;
use vram_orchestrator::supervisor::{
    BackendLaunchSpec, BackendRunner, CalibrationStore, ModelMetadataLoader, RunningBackend,
    Supervisor, SupervisorError, SupervisorOptions,
};
use vram_orchestrator::vram::{VramInfo, VramProvider};

struct StaticVram {
    total_bytes: u64,
    free_bytes: u64,
}

impl VramProvider for StaticVram {
    fn query_gpu(&self, index: u32) -> Result<VramInfo> {
        Ok(VramInfo {
            index,
            vendor: "NVIDIA".into(),
            name: "Mock GPU".into(),
            total_bytes: self.total_bytes,
            free_bytes: self.free_bytes,
            used_bytes: self.total_bytes.saturating_sub(self.free_bytes),
            compute_capability: None,
            source: "mock".into(),
        })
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

fn fake_model(path: &str, arch: &str, layer_mb: u64) -> GgufModelInfo {
    let layers = (0..4)
        .map(|i| LayerFootprint {
            index: i,
            dense_bytes: layer_mb * MIB,
            moe_expert_bytes: 0,
            head_count_kv: 4,
            is_recurrent: false,
        })
        .collect();
    let dense_total = 4 * layer_mb * MIB;
    GgufModelInfo {
        path: PathBuf::from(path),
        shards: vec![PathBuf::from(path)],
        version: 3,
        architecture: arch.into(),
        name: Some(path.into()),
        file_type: Some(15),
        block_count: 4,
        context_length: 32768,
        embedding_length: 2048,
        head_count: 16,
        head_count_kv_per_layer: vec![4; 4],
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
        tensor_count: 32,
        total_weights_bytes: dense_total + 400 * MIB,
        token_embd_bytes: 200 * MIB,
        per_layer_embd_bytes: 0,
        output_bytes: 200 * MIB,
        dense_layer_bytes: dense_total,
        moe_expert_bytes: 0,
        moe_layer_bytes: std::collections::BTreeMap::new(),
        other_bytes: 0,
        layers,
        file_size_bytes: dense_total + 400 * MIB,
        parse_time_us: 10,
    }
}

struct MockRunning {
    base_url: String,
    port: u16,
    stopped: Arc<AtomicUsize>,
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
}

#[async_trait]
impl RunningBackend for MockRunning {
    fn base_url(&self) -> &str {
        &self.base_url
    }
    fn port(&self) -> u16 {
        self.port
    }
    async fn stop(&mut self) -> Result<()> {
        self.stopped.fetch_add(1, Ordering::SeqCst);
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        Ok(())
    }
}

#[derive(Clone)]
struct HotfixRunner {
    started_models: Arc<Mutex<Vec<String>>>,
    stopped_count: Arc<AtomicUsize>,
    cancelled_mid_load: Arc<AtomicBool>,
    start_delay: Duration,
    start_entered: Arc<Notify>,
}

#[async_trait]
impl BackendRunner for HotfixRunner {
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
        self.start_entered.notify_waiters();
        if !self.start_delay.is_zero() {
            tokio::select! {
                biased;
                _ = async {
                    if *cancel_rx.borrow() {
                        return;
                    }
                    loop {
                        if cancel_rx.changed().await.is_err() {
                            std::future::pending::<()>().await;
                        }
                        if *cancel_rx.borrow() {
                            return;
                        }
                    }
                } => {
                    self.cancelled_mid_load.store(true, Ordering::SeqCst);
                    return Err(SupervisorError::Cancelled {
                        model_id: spec.model_id.clone(),
                        reason: "cancelled mid-load".into(),
                    });
                }
                _ = tokio::time::sleep(self.start_delay) => {}
            }
        }

        self.started_models
            .lock()
            .unwrap()
            .push(spec.model_id.clone());

        let mid = spec.model_id.clone();
        let app = Router::new()
            .route("/health", get(|| async { StatusCode::OK }))
            .route(
                "/v1/chat/completions",
                post(move |_body: Bytes| {
                    let mid = mid.clone();
                    async move {
                        (
                            StatusCode::OK,
                            [(CONTENT_TYPE, "application/json")],
                            serde_json::to_string(&json!({
                                "id": "cmpl-1",
                                "model": mid,
                                "choices": [{"message": {"role": "assistant", "content": format!("ok-{mid}")}}]
                            }))
                            .unwrap(),
                        )
                            .into_response()
                    }
                }),
            );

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

        Ok(Box::new(MockRunning {
            base_url: format!("http://{addr}"),
            port: addr.port(),
            stopped: Arc::clone(&self.stopped_count),
            shutdown_tx: Some(tx),
        }))
    }
}

struct HotfixHarness {
    url: String,
    supervisor: Arc<Supervisor>,
    runner: HotfixRunner,
    client: reqwest::Client,
    cal_file: PathBuf,
    _tmp: tempfile::TempDir,
}

async fn setup_hotfix(start_delay: Duration, wddm_cfg: Option<WddmGuardConfig>) -> HotfixHarness {
    let tmp = tempfile::tempdir().unwrap();
    let cal_file = tmp.path().join("vram_calibration.json");
    let mut models_map = HashMap::new();
    models_map.insert(
        PathBuf::from("a.gguf"),
        fake_model("a.gguf", "arch_a", 500),
    );
    models_map.insert(
        PathBuf::from("b.gguf"),
        fake_model("b.gguf", "arch_b", 550),
    );

    let models = vec![
        ModelProfile {
            id: "model-a".into(),
            path: PathBuf::from("a.gguf"),
            backend: Some("llama_cpp".into()),
            draft_path: None,
            mmproj_path: None,
            mmproj_offload_cpu: false,
            target_context: Some(4096),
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
        },
        ModelProfile {
            id: "model-b".into(),
            path: PathBuf::from("b.gguf"),
            backend: Some("llama_cpp".into()),
            draft_path: None,
            mmproj_path: None,
            mmproj_offload_cpu: false,
            target_context: Some(4096),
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
        },
    ];

    let wddm_guard = wddm_cfg.unwrap_or_else(|| WddmGuardConfig {
        enabled: true,
        danger_free_floor_mb: 100,
        overrun_tolerance_mb: 5000,
        calibration_step_mb: 256,
        max_extra_reserve_mb: 1024,
        calibration_file: Some(cal_file.clone()),
        decay_after_clean_runs: 2,
        decay_step_mb: 128,
        ..Default::default()
    });

    let cfg = AppConfig {
        server: ServerConfig {
            idle_timeout_sec: 300,
            startup_timeout_sec: 30,
            ..Default::default()
        },
        solver: SolverConfig {
            strict_gpu: true,
            safety_margin_mb: 256,
            cuda_overhead_mb: 256,
            target_context: 4096,
            min_context: 4096,
            ..Default::default()
        },
        wddm_guard,
        models: models.clone(),
        ..Default::default()
    };

    let runner = HotfixRunner {
        started_models: Arc::new(Mutex::new(Vec::new())),
        stopped_count: Arc::new(AtomicUsize::new(0)),
        cancelled_mid_load: Arc::new(AtomicBool::new(false)),
        start_delay,
        start_entered: Arc::new(Notify::new()),
    };

    let opts = SupervisorOptions {
        vram_settle_timeout: Duration::ZERO,
        vram_poll_interval: Duration::from_millis(10),
        idle_check_interval: Duration::from_secs(60),
        auto_yield_poll_interval: Duration::from_millis(50),
    };

    let supervisor = Arc::new(Supervisor::with_options(
        cfg,
        models,
        Arc::new(StaticVram {
            total_bytes: 12288 * MIB,
            free_bytes: 10000 * MIB,
        }),
        Arc::new(runner.clone()),
        Arc::new(MapLoader { models: models_map }),
        opts,
    ));

    let app = build_router(ProxyState::new(Arc::clone(&supervisor)).unwrap());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(
            listener,
            app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await;
    });

    HotfixHarness {
        url: format!("http://{addr}"),
        supervisor,
        runner,
        client: reqwest::Client::new(),
        cal_file,
        _tmp: tmp,
    }
}

#[tokio::test]
async fn repro_client_disconnect_during_cold_load() {
    let h = setup_hotfix(Duration::from_millis(1500), None).await;
    let short_client = reqwest::Client::builder()
        .timeout(Duration::from_millis(400))
        .build()
        .unwrap();

    // Three sequential requests with a 400ms timeout while the backend takes 1500ms to load.
    for i in 0..3 {
        let res = short_client
            .post(format!("{}/v1/chat/completions", h.url))
            .json(&json!({"model": "model-a", "stream": false, "messages": []}))
            .send()
            .await;
        assert!(res.is_err(), "request #{i} should time out on client side");
    }

    // Wait until 3s so the detached background load finishes completely.
    tokio::time::sleep(Duration::from_secs(3)).await;

    let status: Value = h
        .client
        .get(format!("{}/admin/status", h.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status["state"], "ready", "status was: {status}");
    assert_eq!(status["active_model"]["id"], "model-a");
    assert_eq!(status["active_model"]["active_requests"], 0);
    assert_eq!(
        *h.runner.started_models.lock().unwrap(),
        vec!["model-a"],
        "background load must run exactly once across client retries"
    );
    assert!(!h.runner.cancelled_mid_load.load(Ordering::SeqCst));
}

#[tokio::test]
async fn switching_out_resets_when_switch_is_interrupted() {
    let h = setup_hotfix(Duration::ZERO, None).await;

    // Load model-a and hold an active lease so switch to model-b blocks in wait_for_drain.
    let held_lease = h.supervisor.acquire("model-a").await.unwrap();
    assert_eq!(*h.runner.started_models.lock().unwrap(), vec!["model-a"]);

    let sup = Arc::clone(&h.supervisor);
    let switch_res = tokio::time::timeout(
        Duration::from_millis(120),
        sup.acquire("model-b"),
    )
    .await;
    assert!(switch_res.is_err(), "switch should time out while model-a lease is held");

    // Release lease after switch future was dropped/interrupted.
    drop(held_lease);

    let status: Value = h
        .client
        .get(format!("{}/admin/status", h.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status["state"], "ready", "status was: {status}");
    assert_eq!(status["active_model"]["id"], "model-a");

    // Subsequent request to model-a must succeed immediately via fast path without reloading.
    let resp = h
        .client
        .post(format!("{}/v1/chat/completions", h.url))
        .json(&json!({"model": "model-a", "stream": false, "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(*h.runner.started_models.lock().unwrap(), vec!["model-a"]);
    assert_eq!(h.runner.stopped_count.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn background_load_cancels_immediately_on_unload() {
    let h = setup_hotfix(Duration::from_secs(10), None).await;

    let client = h.client.clone();
    let url = format!("{}/v1/chat/completions", h.url);
    let req_task = tokio::spawn(async move {
        client
            .post(url)
            .json(&json!({"model": "model-a", "stream": false, "messages": []}))
            .send()
            .await
    });

    tokio::time::timeout(Duration::from_secs(2), h.runner.start_entered.notified())
        .await
        .expect("backend start was not entered");

    let start = Instant::now();
    let unload_resp = h
        .client
        .post(format!("{}/admin/unload", h.url))
        .send()
        .await
        .unwrap();
    assert_eq!(unload_resp.status(), StatusCode::OK);
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "unload should cancel background load immediately, took {:?}",
        start.elapsed()
    );

    let req_res = tokio::time::timeout(Duration::from_secs(1), req_task)
        .await
        .expect("waiting HTTP request did not finish after cancel")
        .unwrap()
        .unwrap();
    assert_eq!(req_res.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(h.runner.cancelled_mid_load.load(Ordering::SeqCst));

    let status: Value = h
        .client
        .get(format!("{}/admin/status", h.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status["state"], "idle");
}

#[tokio::test]
async fn background_load_cancels_immediately_on_shutdown() {
    let h = setup_hotfix(Duration::from_secs(10), None).await;

    let client = h.client.clone();
    let url = format!("{}/v1/chat/completions", h.url);
    let req_task = tokio::spawn(async move {
        client
            .post(url)
            .json(&json!({"model": "model-a", "stream": false, "messages": []}))
            .send()
            .await
    });

    tokio::time::timeout(Duration::from_secs(2), h.runner.start_entered.notified())
        .await
        .expect("backend start was not entered");

    let start = Instant::now();
    h.supervisor.request_shutdown();
    h.supervisor.shutdown().await;
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "shutdown should cancel background load immediately, took {:?}",
        start.elapsed()
    );

    let req_res = tokio::time::timeout(Duration::from_secs(1), req_task)
        .await
        .expect("HTTP request hung during shutdown")
        .unwrap()
        .unwrap();
    assert_eq!(req_res.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(h.runner.cancelled_mid_load.load(Ordering::SeqCst));
    assert_eq!(h.supervisor.admin_status().state, vram_orchestrator::supervisor::RuntimePhase::Idle);
}

#[tokio::test]
async fn calibration_reset_endpoint_clears_single_model_and_all() {
    let h = setup_hotfix(Duration::ZERO, None).await;

    // Seed calibration file directly and load it through a fresh supervisor with the same file.
    let mut store = CalibrationStore::default();
    store.overrides_mb.insert("arch_a".into(), 512);
    store.overrides_mb.insert("arch_b".into(), 256);
    store.baseline_gen_tok_s.insert("model-a".into(), 58.0);
    store.baseline_gen_tok_s.insert("model-b".into(), 42.0);
    store.clean_runs.insert("arch_a".into(), 3);
    store.save_atomic(Some(&h.cal_file));

    let cfg = AppConfig {
        wddm_guard: WddmGuardConfig {
            enabled: true,
            calibration_file: Some(h.cal_file.clone()),
            ..Default::default()
        },
        solver: SolverConfig {
            strict_gpu: true,
            safety_margin_mb: 256,
            cuda_overhead_mb: 256,
            target_context: 4096,
            min_context: 4096,
            ..Default::default()
        },
        ..Default::default()
    };
    let models = vec![
        ModelProfile {
            id: "model-a".into(),
            path: PathBuf::from("a.gguf"),
            backend: Some("llama_cpp".into()),
            draft_path: None,
            mmproj_path: None,
            mmproj_offload_cpu: false,
            target_context: Some(4096),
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
        },
        ModelProfile {
            id: "model-b".into(),
            path: PathBuf::from("b.gguf"),
            backend: Some("llama_cpp".into()),
            draft_path: None,
            mmproj_path: None,
            mmproj_offload_cpu: false,
            target_context: Some(4096),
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
        },
    ];
    let mut models_map = HashMap::new();
    models_map.insert(PathBuf::from("a.gguf"), fake_model("a.gguf", "arch_a", 500));
    models_map.insert(PathBuf::from("b.gguf"), fake_model("b.gguf", "arch_b", 550));
    let sup = Arc::new(Supervisor::with_options(
        cfg,
        models,
        Arc::new(StaticVram {
            total_bytes: 12288 * MIB,
            free_bytes: 10000 * MIB,
        }),
        Arc::new(h.runner.clone()),
        Arc::new(MapLoader { models: models_map }),
        SupervisorOptions::default(),
    ));
    let app = build_router(ProxyState::new(Arc::clone(&sup)).unwrap());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let _ = axum::serve(
            listener,
            app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await;
    });

    // Reset only model-a (should clear arch_a override & model-a baseline, keep model-b/arch_b).
    let r1: Value = h
        .client
        .post(format!("{url}/admin/calibration/reset?model=model-a"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r1["scope"], "model");
    assert_eq!(r1["model"], "model-a");
    let after_one = CalibrationStore::load(Some(&h.cal_file));
    assert_eq!(after_one.extra_reserve_mb("arch_a"), 0);
    assert_eq!(after_one.baseline_gen_tok_s("model-a"), None);
    assert_eq!(after_one.extra_reserve_mb("arch_b"), 256);
    assert_eq!(after_one.baseline_gen_tok_s("model-b"), Some(42.0));

    // Reset all.
    let r2: Value = h
        .client
        .post(format!("{url}/admin/calibration/reset"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r2["scope"], "all");
    let after_all = CalibrationStore::load(Some(&h.cal_file));
    assert!(after_all.overrides_mb.is_empty());
    assert!(after_all.baseline_gen_tok_s.is_empty());
    assert!(after_all.clean_runs.is_empty());
}
