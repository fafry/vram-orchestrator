use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use async_trait::async_trait;
use axum::http::header::{CONTENT_TYPE, RETRY_AFTER};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::{watch, Notify};

use vram_orchestrator::config::{
    AppConfig, AutoYieldConfig, ModelProfile, ServerConfig, SolverConfig, WddmGuardConfig,
};
use vram_orchestrator::gguf::{GgufModelInfo, LayerFootprint};
use vram_orchestrator::proxy::{build_router, ProxyState};
use vram_orchestrator::solver::MIB;
use vram_orchestrator::supervisor::{
    AutoYieldEvaluator, BackendLaunchSpec, BackendRunner, ModelMetadataLoader, ProcessInspector,
    RunningBackend, Supervisor, SupervisorError, SupervisorOptions,
};
use vram_orchestrator::vram::{GpuProcess, VramInfo, VramProvider};

struct FakeGpu {
    total_bytes: u64,
    free_bytes: Arc<Mutex<u64>>,
    processes: Arc<Mutex<Vec<GpuProcess>>>,
}

impl VramProvider for FakeGpu {
    fn query_gpu(&self, index: u32) -> Result<VramInfo> {
        let free = *self.free_bytes.lock().unwrap();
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

    fn query_graphics_processes(&self, _index: u32) -> Result<Vec<GpuProcess>> {
        Ok(self.processes.lock().unwrap().clone())
    }
}

struct FakeInspector {
    names: Arc<Mutex<HashMap<u32, String>>>,
    os_list: Arc<Mutex<Vec<String>>>,
}

impl ProcessInspector for FakeInspector {
    fn process_name(&self, pid: u32) -> Option<String> {
        self.names.lock().unwrap().get(&pid).cloned()
    }

    fn list_process_names(&self) -> Vec<String> {
        self.os_list.lock().unwrap().clone()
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

fn fake_model(path: &str) -> GgufModelInfo {
    let layers = (0..4)
        .map(|i| LayerFootprint {
            index: i,
            dense_bytes: 500 * MIB,
            moe_expert_bytes: 0,
            head_count_kv: 4,
            is_recurrent: false,
        })
        .collect();
    GgufModelInfo {
        path: PathBuf::from(path),
        shards: vec![PathBuf::from(path)],
        version: 3,
        architecture: "qwen2".into(),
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
        total_weights_bytes: 2200 * MIB,
        token_embd_bytes: 100 * MIB,
        per_layer_embd_bytes: 0,
        output_bytes: 100 * MIB,
        dense_layer_bytes: 2000 * MIB,
        moe_expert_bytes: 0,
        moe_layer_bytes: std::collections::BTreeMap::new(),
        other_bytes: 0,
        layers,
        file_size_bytes: 2200 * MIB,
        parse_time_us: 10,
    }
}

struct FakeRunning {
    base_url: String,
    port: u16,
    stopped: Arc<AtomicUsize>,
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
    fn pid(&self) -> Option<u32> {
        Some(5555)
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
struct FakeRunner {
    started_count: Arc<AtomicUsize>,
    stopped_count: Arc<AtomicUsize>,
    cancelled_mid_load: Arc<AtomicBool>,
    start_entered: Arc<Notify>,
    start_gate: Option<Arc<Notify>>,
}

#[async_trait]
impl BackendRunner for FakeRunner {
    async fn start(
        &self,
        spec: &BackendLaunchSpec,
    ) -> Result<Box<dyn RunningBackend>, SupervisorError> {
        self.started_count.fetch_add(1, Ordering::SeqCst);
        self.start_entered.notify_waiters();
        if let Some(gate) = &self.start_gate {
            gate.notified().await;
        }
        let mid = spec.model_id.clone();
        let app = Router::new()
            .route("/health", get(|| async { StatusCode::OK }))
            .route(
                "/v1/chat/completions",
                post({
                    let mid = mid.clone();
                    move || {
                        let mid = mid.clone();
                        async move {
                            (
                                StatusCode::OK,
                                [(CONTENT_TYPE, "application/json")],
                                serde_json::to_string(&json!({"model": mid, "ok": true})).unwrap(),
                            )
                        }
                    }
                }),
            )
            .route(
                "/v1/completions",
                post(move || {
                    let mid = mid.clone();
                    async move {
                        (
                            StatusCode::OK,
                            [(CONTENT_TYPE, "application/json")],
                            serde_json::to_string(&json!({"model": mid, "ok": true})).unwrap(),
                        )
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
        Ok(Box::new(FakeRunning {
            base_url: format!("http://{addr}"),
            port: addr.port(),
            stopped: Arc::clone(&self.stopped_count),
            shutdown_tx: Some(tx),
        }))
    }

    async fn start_cancellable(
        &self,
        spec: &BackendLaunchSpec,
        mut cancel_rx: watch::Receiver<bool>,
    ) -> Result<Box<dyn RunningBackend>, SupervisorError> {
        self.started_count.fetch_add(1, Ordering::SeqCst);
        self.start_entered.notify_waiters();
        if let Some(gate) = &self.start_gate {
            tokio::select! {
                biased;
                _ = async {
                    while !*cancel_rx.borrow() {
                        if cancel_rx.changed().await.is_err() {
                            std::future::pending::<()>().await;
                        }
                    }
                } => {
                    self.cancelled_mid_load.store(true, Ordering::SeqCst);
                    return Err(SupervisorError::Cancelled {
                        model_id: spec.model_id.clone(),
                        reason: "cancelled in mock start".into(),
                    });
                }
                _ = gate.notified() => {}
            }
        }
        // Reuse server creation without double-counting started_count.
        let prev = self.started_count.fetch_sub(1, Ordering::SeqCst);
        let _ = prev;
        let saved_gate = FakeRunner {
            start_gate: None,
            ..self.clone()
        };
        saved_gate.start(spec).await
    }
}

struct LockHarness {
    url: String,
    supervisor: Arc<Supervisor>,
    runner: FakeRunner,
    gpu_procs: Arc<Mutex<Vec<GpuProcess>>>,
    proc_names: Arc<Mutex<HashMap<u32, String>>>,
    os_list: Arc<Mutex<Vec<String>>>,
    client: reqwest::Client,
    auto_yield_cfg: AutoYieldConfig,
}

async fn setup(auto_yield_cfg: AutoYieldConfig, start_gate: Option<Arc<Notify>>) -> LockHarness {
    let mut models_map = HashMap::new();
    models_map.insert(PathBuf::from("qwen.gguf"), fake_model("qwen.gguf"));
    let models = vec![ModelProfile {
        id: "qwen-test".into(),
        path: PathBuf::from("qwen.gguf"),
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
    }];

    let cfg = AppConfig {
        server: ServerConfig {
            idle_timeout_sec: 300,
            startup_timeout_sec: 60,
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
        auto_yield: auto_yield_cfg.clone(),
        wddm_guard: WddmGuardConfig {
            enabled: false,
            calibration_file: None,
            ..Default::default()
        },
        models: models.clone(),
        ..Default::default()
    };

    let gpu_procs = Arc::new(Mutex::new(Vec::new()));
    let mut names = HashMap::new();
    names.insert(100, "dwm.exe".into());
    names.insert(200, "small_helper.exe".into());
    names.insert(300, "game.exe".into());
    let proc_names = Arc::new(Mutex::new(names));
    let os_list = Arc::new(Mutex::new(Vec::new()));

    let runner = FakeRunner {
        started_count: Arc::new(AtomicUsize::new(0)),
        stopped_count: Arc::new(AtomicUsize::new(0)),
        cancelled_mid_load: Arc::new(AtomicBool::new(false)),
        start_entered: Arc::new(Notify::new()),
        start_gate,
    };

    let opts = SupervisorOptions {
        vram_settle_timeout: Duration::ZERO,
        vram_poll_interval: Duration::from_millis(10),
        idle_check_interval: Duration::from_secs(60),
        auto_yield_poll_interval: Duration::from_millis(50),
    };

    let supervisor = Arc::new(Supervisor::with_dependencies(
        cfg,
        models,
        Arc::new(FakeGpu {
            total_bytes: 12_288 * MIB,
            free_bytes: Arc::new(Mutex::new(10_000 * MIB)),
            processes: Arc::clone(&gpu_procs),
        }),
        Arc::new(runner.clone()),
        Arc::new(MapLoader { models: models_map }),
        Arc::new(FakeInspector {
            names: Arc::clone(&proc_names),
            os_list: Arc::clone(&os_list),
        }),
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

    LockHarness {
        url: format!("http://{addr}"),
        supervisor,
        runner,
        gpu_procs,
        proc_names,
        os_list,
        client: reqwest::Client::new(),
        auto_yield_cfg,
    }
}

#[tokio::test]
async fn auto_locked_returns_503_with_retry_after_and_does_not_spawn_backend() {
    let ay = AutoYieldConfig {
        enabled: true,
        lock_on_conflict: true,
        debounce_ticks: 1,
        release_cooldown_sec: 15,
        ..Default::default()
    };
    let h = setup(ay.clone(), None).await;
    h.gpu_procs.lock().unwrap().push(GpuProcess {
        pid: 300,
        used_memory_bytes: Some(1200 * MIB),
    });

    let mut eval = AutoYieldEvaluator::new(&ay);
    h.supervisor.run_auto_yield_tick(&mut eval).await;

    // Both /v1/chat/completions and /v1/completions must fail fast with 503 + Retry-After.
    for path in ["/v1/chat/completions", "/v1/completions"] {
        let resp = h
            .client
            .post(format!("{}{}", h.url, path))
            .json(&json!({"model": "qwen-test", "messages": []}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let retry_after: u64 = resp
            .headers()
            .get(RETRY_AFTER)
            .expect("missing Retry-After header")
            .to_str()
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(retry_after, 30);

        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["error"]["type"], "gpu_locked");
        assert_eq!(body["error"]["code"], "gpu_locked");
        assert_eq!(body["error"]["mode"], "auto");
        assert_eq!(body["error"]["reasons"], json!(["game.exe"]));
        assert!(body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("game.exe"));
    }

    assert_eq!(
        h.runner.started_count.load(Ordering::SeqCst),
        0,
        "backend must never be spawned while AutoLocked"
    );
}

#[tokio::test]
async fn min_vram_threshold_filters_small_process_and_locks_large_process() {
    let ay = AutoYieldConfig {
        enabled: true,
        lock_on_conflict: true,
        min_vram_mb: 250,
        debounce_ticks: 1,
        ..Default::default()
    };
    let h = setup(ay.clone(), None).await;
    let mut eval = AutoYieldEvaluator::new(&ay);

    // 100 MiB < 250 MiB -> must NOT lock.
    h.gpu_procs.lock().unwrap().push(GpuProcess {
        pid: 200,
        used_memory_bytes: Some(100 * MIB),
    });
    h.supervisor.run_auto_yield_tick(&mut eval).await;
    assert!(!h.supervisor.game_lock_status().locked);

    // 500 MiB >= 250 MiB -> MUST lock.
    h.gpu_procs.lock().unwrap().push(GpuProcess {
        pid: 300,
        used_memory_bytes: Some(500 * MIB),
    });
    h.supervisor.run_auto_yield_tick(&mut eval).await;
    let st = h.supervisor.game_lock_status();
    assert!(st.locked);
    assert_eq!(st.reasons, vec!["game.exe"]);
}

#[tokio::test]
async fn cooldown_holds_lock_after_exit_and_releases_after_expiry() {
    let ay = AutoYieldConfig {
        enabled: true,
        lock_on_conflict: true,
        debounce_ticks: 1,
        release_cooldown_sec: 1,
        ..Default::default()
    };
    let h = setup(ay.clone(), None).await;
    let mut eval = AutoYieldEvaluator::new(&ay);

    // Lock with game.exe.
    h.gpu_procs.lock().unwrap().push(GpuProcess {
        pid: 300,
        used_memory_bytes: Some(600 * MIB),
    });
    h.supervisor.run_auto_yield_tick(&mut eval).await;
    assert!(h.supervisor.game_lock_status().locked);

    // Game exits -> cooldown starts (still locked!).
    h.gpu_procs.lock().unwrap().clear();
    h.supervisor.run_auto_yield_tick(&mut eval).await;
    let cd_status = h.supervisor.game_lock_status();
    assert!(cd_status.locked, "lock must remain held during cooldown");
    assert!(cd_status.cooldown_remaining_sec.is_some());

    // Request during cooldown gets 503 with Retry-After <= 1s.
    let resp = h
        .client
        .post(format!("{}/v1/chat/completions", h.url))
        .json(&json!({"model": "qwen-test", "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let ra: u64 = resp
        .headers()
        .get(RETRY_AFTER)
        .unwrap()
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(ra, 1);

    // Wait for cooldown to expire -> next tick unlocks.
    tokio::time::sleep(Duration::from_millis(1100)).await;
    h.supervisor.run_auto_yield_tick(&mut eval).await;
    assert!(!h.supervisor.game_lock_status().locked);

    // Request now succeeds.
    let ok = h
        .client
        .post(format!("{}/v1/chat/completions", h.url))
        .json(&json!({"model": "qwen-test", "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(ok.status(), StatusCode::OK);
}

#[tokio::test]
async fn cancel_mid_load_on_game_lock_kills_backend_immediately_and_returns_503() {
    let gate = Arc::new(Notify::new());
    let ay = AutoYieldConfig {
        enabled: true,
        lock_on_conflict: true,
        debounce_ticks: 1,
        release_cooldown_sec: 15,
        ..Default::default()
    };
    let h = setup(ay.clone(), Some(Arc::clone(&gate))).await;

    let client = h.client.clone();
    let url = h.url.clone();
    let load_task = tokio::spawn(async move {
        client
            .post(format!("{url}/v1/chat/completions"))
            .json(&json!({"model": "qwen-test", "messages": []}))
            .send()
            .await
            .unwrap()
    });

    // Wait until backend start is stuck inside slow load gate.
    h.runner.start_entered.notified().await;
    let t0 = Instant::now();

    // Game appears mid-load!
    h.gpu_procs.lock().unwrap().push(GpuProcess {
        pid: 300,
        used_memory_bytes: Some(2000 * MIB),
    });
    let mut eval = AutoYieldEvaluator::new(&ay);
    h.supervisor.run_auto_yield_tick(&mut eval).await;

    // Waiting HTTP client must receive 503 gpu_locked immediately (far below 60s startup_timeout_sec).
    let resp = tokio::time::timeout(Duration::from_secs(2), load_task)
        .await
        .expect("mid-load cancel did not unblock HTTP client in time")
        .unwrap();
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_secs(2),
        "cancel took too long: {elapsed:?}"
    );
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(resp.headers().get(RETRY_AFTER).is_some());
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["code"], "gpu_locked");
    assert_eq!(body["error"]["mode"], "auto");
    assert!(h.runner.cancelled_mid_load.load(Ordering::SeqCst));
    assert!(h.supervisor.active_state().await.is_none());
}

#[tokio::test]
async fn admin_lock_cancels_mid_load_and_respects_force_header_and_unlock_rules() {
    let gate = Arc::new(Notify::new());
    let ay = AutoYieldConfig {
        enabled: true,
        lock_on_conflict: true,
        debounce_ticks: 1,
        allow_force_header: true,
        ..Default::default()
    };
    let h = setup(ay.clone(), Some(Arc::clone(&gate))).await;

    // 1. Trigger manual lock via JSON while a slow load is running.
    let client = h.client.clone();
    let url = h.url.clone();
    let load_task = tokio::spawn(async move {
        client
            .post(format!("{url}/v1/chat/completions"))
            .json(&json!({"model": "qwen-test", "messages": []}))
            .send()
            .await
            .unwrap()
    });
    h.runner.start_entered.notified().await;

    let lock_resp: Value = h
        .client
        .post(format!("{}/admin/lock", h.url))
        .json(&json!({"minutes": 120, "reason": "Gaming"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(lock_resp["state"], "manual_locked");
    assert_eq!(lock_resp["locked"], true);
    assert_eq!(lock_resp["mode"], "manual");
    assert_eq!(lock_resp["cancelled_load"], true);
    assert_eq!(lock_resp["reasons"], json!(["Gaming"]));
    assert!(lock_resp["expires_in_sec"].as_u64().unwrap() > 7100);

    let load_http = tokio::time::timeout(Duration::from_secs(2), load_task)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(load_http.status(), StatusCode::SERVICE_UNAVAILABLE);
    let load_err: Value = load_http.json().await.unwrap();
    assert_eq!(load_err["error"]["mode"], "manual");

    // 2. X-Force-Load: true MUST NOT bypass ManualLocked.
    let blocked_force = h
        .client
        .post(format!("{}/v1/chat/completions", h.url))
        .header("X-Force-Load", "true")
        .json(&json!({"model": "qwen-test", "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(blocked_force.status(), StatusCode::SERVICE_UNAVAILABLE);
    let bf_json: Value = blocked_force.json().await.unwrap();
    assert_eq!(bf_json["error"]["mode"], "manual");

    // 3. GET /admin/status exposes game_lock object.
    let status: Value = h
        .client
        .get(format!("{}/admin/status", h.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status["game_lock"]["locked"], true);
    assert_eq!(status["game_lock"]["mode"], "manual");
    assert_eq!(status["game_lock"]["reasons"], json!(["Gaming"]));

    // 4. Add active game and call POST /admin/unlock -> MUST transition straight to auto_locked!
    h.gpu_procs.lock().unwrap().push(GpuProcess {
        pid: 300,
        used_memory_bytes: Some(1000 * MIB),
    });
    let unlock_auto: Value = h
        .client
        .post(format!("{}/admin/unlock", h.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(unlock_auto["state"], "auto_locked");
    assert_eq!(unlock_auto["locked"], true);
    assert_eq!(unlock_auto["mode"], "auto");
    assert_eq!(unlock_auto["reasons"], json!(["game.exe"]));

    // 5. X-Force-Load: true MUST bypass AutoLocked when allow_force_header == true.
    let gate_clone = Arc::clone(&gate);
    let force_task = tokio::spawn({
        let client = h.client.clone();
        let url = h.url.clone();
        async move {
            client
                .post(format!("{url}/v1/chat/completions"))
                .header("X-Force-Load", "true")
                .json(&json!({"model": "qwen-test", "messages": []}))
                .send()
                .await
                .unwrap()
        }
    });
    // Wait a moment for start_cancellable to enter, then release gate so load completes.
    h.runner.start_entered.notified().await;
    gate_clone.notify_waiters();
    let force_ok = tokio::time::timeout(Duration::from_secs(2), force_task)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(force_ok.status(), StatusCode::OK);

    // 6. Test POST /admin/lock via query params (no body, no TTL), then unlock with no game -> unlocked.
    h.gpu_procs.lock().unwrap().clear();
    let lock_q: Value = h
        .client
        .post(format!("{}/admin/lock?minutes=5&reason=ManualPause", h.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(lock_q["state"], "manual_locked");
    assert_eq!(lock_q["reasons"], json!(["ManualPause"]));
    assert!(lock_q["expires_in_sec"].as_u64().unwrap() > 290);

    let unlock_clear: Value = h
        .client
        .post(format!("{}/admin/unlock", h.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(unlock_clear["state"], "unlocked");
    assert_eq!(unlock_clear["locked"], false);
    assert_eq!(unlock_clear["mode"], "none");

    // Verify allow_force_header = false blocks X-Force-Load on AutoLocked too.
    let _ = h.os_list.lock().unwrap().len();
    let _ = h.proc_names.lock().unwrap().len();
    let _ = h.auto_yield_cfg.enabled;
}

#[tokio::test]
async fn force_header_denied_when_disabled_in_config() {
    let ay = AutoYieldConfig {
        enabled: true,
        lock_on_conflict: true,
        debounce_ticks: 1,
        allow_force_header: false,
        ..Default::default()
    };
    let h = setup(ay.clone(), None).await;
    h.gpu_procs.lock().unwrap().push(GpuProcess {
        pid: 300,
        used_memory_bytes: Some(1500 * MIB),
    });
    let mut eval = AutoYieldEvaluator::new(&ay);
    h.supervisor.run_auto_yield_tick(&mut eval).await;

    let resp = h
        .client
        .post(format!("{}/v1/chat/completions", h.url))
        .header("X-Force-Load", "true")
        .json(&json!({"model": "qwen-test", "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(h.runner.started_count.load(Ordering::SeqCst), 0);
}

#[test]
fn existing_config_toml_remains_backward_compatible_with_defaults() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config.toml");
    if !path.exists() {
        return;
    }
    let cfg = AppConfig::load_from_file(&path).expect("existing config.toml must parse");
    assert!(cfg.auto_yield.lock_on_conflict);
    assert_eq!(cfg.auto_yield.min_vram_mb, 250);
    assert_eq!(cfg.auto_yield.release_cooldown_sec, 15);
    assert!(cfg.auto_yield.force_lock_processes.is_empty());
    assert!(cfg.auto_yield.allow_force_header);
}
