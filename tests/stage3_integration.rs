use std::collections::HashMap;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use async_trait::async_trait;
use axum::body::{Body, Bytes};
use axum::http::header::{CACHE_CONTROL, CONTENT_TYPE};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use futures_util::StreamExt;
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
    AutoYieldEvaluator, BackendLaunchSpec, BackendRunner, CalibrationStore, ModelMetadataLoader,
    ProcessInspector, RunningBackend, Supervisor, SupervisorError, SupervisorOptions,
};
use vram_orchestrator::vram::{GpuProcess, VramInfo, VramProvider};

// ---------------------------------------------------------------------------
// Stage 3 test fakes
// ---------------------------------------------------------------------------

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
}

impl ProcessInspector for FakeInspector {
    fn process_name(&self, pid: u32) -> Option<String> {
        self.names.lock().unwrap().get(&pid).cloned()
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
        total_weights_bytes: (4 * layer_mb + 200) * MIB,
        token_embd_bytes: 100 * MIB,
        per_layer_embd_bytes: 0,
        output_bytes: 100 * MIB,
        dense_layer_bytes: 4 * layer_mb * MIB,
        moe_expert_bytes: 0,
        moe_layer_bytes: std::collections::BTreeMap::new(),
        other_bytes: 0,
        layers,
        file_size_bytes: (4 * layer_mb + 200) * MIB,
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
    stopped: Arc<AtomicUsize>,
    release_chunk2: Arc<Notify>,
    start_gate: Option<Arc<Notify>>,
    start_entered: Arc<Notify>,
    free_bytes: Arc<Mutex<u64>>,
    consume_on_start_mb: u64,
}

#[async_trait]
impl BackendRunner for FakeRunner {
    async fn start(
        &self,
        spec: &BackendLaunchSpec,
    ) -> Result<Box<dyn RunningBackend>, SupervisorError> {
        self.start_entered.notify_waiters();
        if let Some(gate) = &self.start_gate {
            gate.notified().await;
        }
        if self.consume_on_start_mb > 0 {
            let mut f = self.free_bytes.lock().unwrap();
            *f = f.saturating_sub(self.consume_on_start_mb * MIB);
        }

        let mid = spec.model_id.clone();
        let release = Arc::clone(&self.release_chunk2);
        let app = Router::new()
            .route("/health", get(|| async { StatusCode::OK }))
            .route(
                "/v1/chat/completions",
                post(move |body: Bytes| {
                    let mid = mid.clone();
                    let release = Arc::clone(&release);
                    async move {
                        let req: Value = serde_json::from_slice(&body).unwrap_or_default();
                        let stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
                        if !stream {
                            return (
                                StatusCode::OK,
                                [(CONTENT_TYPE, "application/json")],
                                serde_json::to_string(&json!({"model": mid, "ok": true})).unwrap(),
                            )
                                .into_response();
                        }
                        let (tx, mut rx) =
                            tokio::sync::mpsc::channel::<Result<Bytes, Infallible>>(4);
                        tokio::spawn(async move {
                            let _ = tx
                                .send(Ok(Bytes::from(format!(
                                    "data: {{\"chunk\":1,\"m\":\"{mid}\"}}\n\n"
                                ))))
                                .await;
                            tokio::select! {
                                _ = tx.closed() => return,
                                _ = release.notified() => {}
                            }
                            let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
                        });
                        let s = futures_util::stream::poll_fn(move |cx| rx.poll_recv(cx));
                        Response::builder()
                            .status(StatusCode::OK)
                            .header(CONTENT_TYPE, "text/event-stream")
                            .header(CACHE_CONTROL, "no-cache")
                            .body(Body::from_stream(s))
                            .unwrap()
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
            stopped: Arc::clone(&self.stopped),
            shutdown_tx: Some(tx),
        }))
    }
}

struct Stage3Harness {
    url: String,
    supervisor: Arc<Supervisor>,
    runner: FakeRunner,
    gpu_procs: Arc<Mutex<Vec<GpuProcess>>>,
    proc_names: Arc<Mutex<HashMap<u32, String>>>,
    free_bytes: Arc<Mutex<u64>>,
    shutdown_tx: watch::Sender<bool>,
    client: reqwest::Client,
    _tmp: tempfile::TempDir,
    cal_file: PathBuf,
}

async fn setup_stage3(
    consume_on_start_mb: u64,
    start_gate: Option<Arc<Notify>>,
    free_mb: u64,
) -> Stage3Harness {
    let tmp = tempfile::tempdir().unwrap();
    let cal_file = tmp.path().join("vram_calibration.json");
    let total_bytes = 12_288 * MIB;
    let free_bytes = Arc::new(Mutex::new(free_mb * MIB));
    let gpu_procs = Arc::new(Mutex::new(vec![
        GpuProcess {
            pid: 100,
            used_memory_bytes: None,
        },
        GpuProcess {
            pid: 101,
            used_memory_bytes: Some(120 * MIB),
        },
    ]));
    let mut names = HashMap::new();
    names.insert(100, "dwm.exe".into());
    names.insert(101, "chrome.exe".into());
    names.insert(102, "discord.exe".into());
    names.insert(5555, "llama-server.exe".into());
    names.insert(7777, "game.exe".into());
    let proc_names = Arc::new(Mutex::new(names));

    let mut models_map = HashMap::new();
    models_map.insert(
        PathBuf::from("qwen.gguf"),
        fake_model("qwen.gguf", "qwen2", 500),
    );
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
            startup_timeout_sec: 5,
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
        auto_yield: AutoYieldConfig {
            enabled: true,
            poll_interval_sec: 1,
            min_free_vram_mb: 512,
            debounce_ticks: 2,
            ..Default::default()
        },
        wddm_guard: WddmGuardConfig {
            enabled: true,
            danger_free_floor_mb: 256,
            overrun_tolerance_mb: 192,
            calibration_step_mb: 256,
            max_extra_reserve_mb: 512,
            calibration_file: Some(cal_file.clone()),
            ..Default::default()
        },
        models: models.clone(),
        ..Default::default()
    };

    let runner = FakeRunner {
        stopped: Arc::new(AtomicUsize::new(0)),
        release_chunk2: Arc::new(Notify::new()),
        start_gate,
        start_entered: Arc::new(Notify::new()),
        free_bytes: Arc::clone(&free_bytes),
        consume_on_start_mb,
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
            total_bytes,
            free_bytes: Arc::clone(&free_bytes),
            processes: Arc::clone(&gpu_procs),
        }),
        Arc::new(runner.clone()),
        Arc::new(MapLoader { models: models_map }),
        Arc::new(FakeInspector {
            names: Arc::clone(&proc_names),
        }),
        opts,
    ));

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let _yield_task = supervisor.spawn_auto_yield_watcher(shutdown_rx);

    let state = ProxyState::new(Arc::clone(&supervisor)).unwrap();
    let app = build_router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(
            listener,
            app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await;
    });

    Stage3Harness {
        url: format!("http://{addr}"),
        supervisor,
        runner,
        gpu_procs,
        proc_names,
        free_bytes,
        shutdown_tx,
        client: reqwest::Client::new(),
        _tmp: tmp,
        cal_file,
    }
}

#[tokio::test]
async fn auto_yield_ignores_background_apps_and_debounces_game_with_unavailable_vram() {
    let h = setup_stage3(2500, None, 10_000).await;

    // Load model.
    let ok = h
        .client
        .post(format!("{}/v1/chat/completions", h.url))
        .json(&json!({"model": "qwen-test", "stream": false, "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(ok.status(), StatusCode::OK);

    let mut eval = AutoYieldEvaluator::new(&AutoYieldConfig {
        debounce_ticks: 2,
        ..Default::default()
    });
    // Background apps (dwm.exe, chrome.exe, discord.exe) must never trigger.
    h.gpu_procs.lock().unwrap().push(GpuProcess {
        pid: 102,
        used_memory_bytes: None,
    });
    for _ in 0..4 {
        assert!(!h.supervisor.run_auto_yield_tick(&mut eval).await);
    }
    assert!(h.supervisor.active_state().await.is_some());

    // Add game.exe with WDDM Unavailable: tick 1 must NOT trigger.
    h.gpu_procs.lock().unwrap().push(GpuProcess {
        pid: 7777,
        used_memory_bytes: None,
    });
    assert!(!h.supervisor.run_auto_yield_tick(&mut eval).await);
    assert!(h.supervisor.active_state().await.is_some());

    // Tick 2 consecutive -> MUST yield immediately because active_requests == 0!
    assert!(h.supervisor.run_auto_yield_tick(&mut eval).await);
    assert!(h.supervisor.active_state().await.is_none());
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
    assert!(status["auto_yield"]["triggering_process"]
        .as_str()
        .unwrap()
        .contains("game.exe"));
    let _ = h.shutdown_tx.send(true);
}

#[tokio::test]
async fn auto_yield_defers_during_active_sse_then_unloads_on_stream_end() {
    let h = setup_stage3(2500, None, 10_000).await;

    let resp = h
        .client
        .post(format!("{}/v1/chat/completions", h.url))
        .json(&json!({"model": "qwen-test", "stream": true, "messages": []}))
        .send()
        .await
        .unwrap();
    let mut stream = resp.bytes_stream();
    let first = stream.next().await.unwrap().unwrap();
    assert!(String::from_utf8_lossy(&first).contains("\"chunk\":1"));

    // Trigger Auto-Yield while SSE stream is still open.
    let unloaded_now = h
        .supervisor
        .trigger_auto_yield(
            "foreign 3D process detected: 'game.exe' (pid 7777)".into(),
            Some("game.exe (pid 7777)".into()),
        )
        .await;
    assert!(!unloaded_now, "must NOT kill model mid-stream");
    let st = h.supervisor.active_state().await.unwrap();
    assert!(st.yield_pending);
    assert_eq!(h.runner.stopped.load(Ordering::SeqCst), 0);

    // Finish stream -> background watcher wakes on yield_notify and unloads immediately!
    h.runner.release_chunk2.notify_waiters();
    while stream.next().await.is_some() {}

    let deadline = Instant::now() + Duration::from_secs(2);
    while h.supervisor.active_state().await.is_some() {
        assert!(
            Instant::now() < deadline,
            "model did not yield after SSE ended"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(h.runner.stopped.load(Ordering::SeqCst), 1);
    let _ = h.shutdown_tx.send(true);
}

#[tokio::test]
async fn wddm_guard_detects_overrun_persists_calibration_and_applies_on_next_launch() {
    // Consume 9900 MiB on load so free_after = 100 MiB (< danger_free_floor_mb 256) and actual >> forecast!
    let h = setup_stage3(9900, None, 10_000).await;

    let ok = h
        .client
        .post(format!("{}/v1/chat/completions", h.url))
        .json(&json!({"model": "qwen-test", "stream": false, "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(ok.status(), StatusCode::OK);

    let status: Value = h
        .client
        .get(format!("{}/admin/status", h.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status["wddm_guard"]["spillover_suspected_on_current"], true);
    assert_eq!(
        status["wddm_guard"]["calibration_overrides_mb"]["qwen2"],
        256
    );

    // Verify persisted file on disk.
    let saved = CalibrationStore::load(Some(&h.cal_file));
    assert_eq!(saved.extra_reserve_mb("qwen2"), 256);

    // Unload, reset free VRAM, reload -> solver MUST apply calibrated_extra_reserve_mb == 256!
    let _ = h
        .client
        .post(format!("{}/admin/unload", h.url))
        .send()
        .await
        .unwrap();
    *h.free_bytes.lock().unwrap() = 10_000 * MIB;

    let ok2 = h
        .client
        .post(format!("{}/v1/chat/completions", h.url))
        .json(&json!({"model": "qwen-test", "stream": false, "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(ok2.status(), StatusCode::OK);
    let status2: Value = h
        .client
        .get(format!("{}/admin/status", h.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status2["launch_plan"]["base_reserve_mb"], 256);
    assert_eq!(status2["launch_plan"]["calibrated_extra_reserve_mb"], 256);
    let _ = h.shutdown_tx.send(true);
}

#[tokio::test]
async fn admin_status_is_non_blocking_during_load_and_unload_returns_idle() {
    let gate = Arc::new(Notify::new());
    let h = setup_stage3(2500, Some(Arc::clone(&gate)), 10_000).await;

    let client = h.client.clone();
    let url = h.url.clone();
    let load_task = tokio::spawn(async move {
        client
            .post(format!("{url}/v1/chat/completions"))
            .json(&json!({"model": "qwen-test", "stream": false, "messages": []}))
            .send()
            .await
            .unwrap()
    });

    // Wait until backend start is blocked inside `gate`.
    h.runner.start_entered.notified().await;
    tokio::time::sleep(Duration::from_millis(20)).await;

    // GET /admin/status MUST respond in < 100 ms with state == "loading"!
    let t0 = Instant::now();
    let st_resp = h
        .client
        .get(format!("{}/admin/status", h.url))
        .send()
        .await
        .unwrap();
    let elapsed = t0.elapsed();
    assert_eq!(st_resp.status(), StatusCode::OK);
    assert!(
        elapsed < Duration::from_millis(100),
        "/admin/status blocked during load: {elapsed:?}"
    );
    let st_json: Value = st_resp.json().await.unwrap();
    assert_eq!(st_json["state"], "loading");
    assert!(st_json.get("gpu").is_some());
    assert!(st_json.get("auto_yield").is_some());
    assert!(st_json.get("wddm_guard").is_some());

    // Release backend start -> becomes "ready".
    gate.notify_waiters();
    assert_eq!(load_task.await.unwrap().status(), StatusCode::OK);

    let ready: Value = h
        .client
        .get(format!("{}/admin/status", h.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ready["state"], "ready");
    assert_eq!(ready["active_model"]["id"], "qwen-test");
    assert_eq!(ready["launch_plan"]["kv_quant_k"], "f16");
    let _ = h.proc_names.lock().unwrap().len();

    // POST /admin/unload returns idle report.
    let unload: Value = h
        .client
        .post(format!("{}/admin/unload", h.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(unload["was_loaded"], true);
    assert_eq!(unload["unloaded_model"], "qwen-test");

    let idle: Value = h
        .client
        .get(format!("{}/admin/status", h.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(idle["state"], "idle");
    assert!(idle["active_model"].is_null());
    let _ = h.shutdown_tx.send(true);
}
