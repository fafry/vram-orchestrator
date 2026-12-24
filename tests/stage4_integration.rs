use std::collections::HashMap;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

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

use vram_orchestrator::config::{
    AppConfig, AutoYieldConfig, ModelProfile, ServerConfig, SolverConfig, WddmGuardConfig,
};
use vram_orchestrator::gguf::{GgufModelInfo, LayerFootprint};
use vram_orchestrator::proxy::{build_router, ProxyState};
use vram_orchestrator::solver::MIB;
use vram_orchestrator::supervisor::{
    BackendLaunchSpec, BackendRunner, CalibrationStore, ModelMetadataLoader, ProcessInspector,
    RunningBackend, Supervisor, SupervisorError, SupervisorOptions,
};
use vram_orchestrator::vram::{VramInfo, VramProvider};

struct MultiGpuFake {
    gpus: Vec<VramInfo>,
}

impl VramProvider for MultiGpuFake {
    fn query_gpu(&self, index: u32) -> Result<VramInfo> {
        self.gpus
            .iter()
            .find(|g| g.index == index)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("GPU {index} not found"))
    }

    fn list_gpus(&self) -> Result<Vec<VramInfo>> {
        Ok(self.gpus.clone())
    }
}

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

#[derive(Clone)]
struct ScriptedTimingsRunner {
    started_count: Arc<AtomicUsize>,
    last_visible_gpu: Arc<Mutex<Option<u32>>>,
    next_timings: Arc<Mutex<(f64, f64, u32)>>,
}

#[async_trait]
impl BackendRunner for ScriptedTimingsRunner {
    async fn start(
        &self,
        spec: &BackendLaunchSpec,
    ) -> Result<Box<dyn RunningBackend>, SupervisorError> {
        self.started_count.fetch_add(1, Ordering::SeqCst);
        *self.last_visible_gpu.lock().unwrap() = spec.visible_gpu_index;
        let next = Arc::clone(&self.next_timings);

        let app = Router::new()
            .route("/health", get(|| async { StatusCode::OK }))
            .route(
                "/v1/chat/completions",
                post(move |body: Bytes| {
                    let next = Arc::clone(&next);
                    async move {
                        let req: Value = serde_json::from_slice(&body).unwrap_or_default();
                        let stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
                        let (p_tps, g_tps, n) = *next.lock().unwrap();
                        if !stream {
                            return (
                                StatusCode::OK,
                                [(CONTENT_TYPE, "application/json")],
                                serde_json::to_string(&json!({
                                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                                    "timings": {
                                        "prompt_per_second": p_tps,
                                        "predicted_per_second": g_tps,
                                        "predicted_n": n
                                    }
                                }))
                                .unwrap(),
                            )
                                .into_response();
                        }

                        // Deliberately split the `timings` JSON across two SSE chunks.
                        let full = format!(
                            "data: {{\"choices\":[{{\"delta\":{{\"content\":\"hi\"}}}}],\"timings\":{{\"prompt_per_second\":{p_tps},\"predicted_per_second\":{g_tps},\"predicted_n\":{n}}}}}\n\ndata: [DONE]\n\n"
                        );
                        let split = full.len() / 2;
                        let part1 = Bytes::from(full[..split].to_string());
                        let part2 = Bytes::from(full[split..].to_string());
                        let s = futures_util::stream::iter(vec![
                            Ok::<Bytes, Infallible>(part1),
                            Ok::<Bytes, Infallible>(part2),
                        ]);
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
            shutdown_tx: Some(tx),
        }))
    }
}

struct Stage4Harness {
    url: String,
    supervisor: Arc<Supervisor>,
    runner: ScriptedTimingsRunner,
    client: reqwest::Client,
    cal_file: PathBuf,
    _tmp: tempfile::TempDir,
}

async fn setup_stage4(configured_gpu: Option<u32>, gpus: Vec<VramInfo>) -> Stage4Harness {
    let tmp = tempfile::tempdir().unwrap();
    let cal_file = tmp.path().join("vram_calibration.json");
    let mut models_map = HashMap::new();
    models_map.insert(PathBuf::from("qwen.gguf"), fake_model("qwen.gguf"));
    let models = vec![ModelProfile {
        id: "qwen-v2".into(),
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
            startup_timeout_sec: 10,
            preload_model: Some("qwen-v2".into()),
            preload_delay_sec: 0,
            ..Default::default()
        },
        solver: SolverConfig {
            gpu_index: configured_gpu,
            strict_gpu: true,
            safety_margin_mb: 256,
            cuda_overhead_mb: 256,
            target_context: 4096,
            min_context: 4096,
            ..Default::default()
        },
        auto_yield: AutoYieldConfig {
            enabled: true,
            lock_on_conflict: true,
            ..Default::default()
        },
        wddm_guard: WddmGuardConfig {
            enabled: true,
            danger_free_floor_mb: 100,
            overrun_tolerance_mb: 5000,
            calibration_step_mb: 256,
            max_extra_reserve_mb: 1024,
            calibration_file: Some(cal_file.clone()),
            speed_drop_detection: true,
            speed_drop_ratio: 0.35,
            speed_drop_min_tokens: 32,
            speed_drop_consecutive: 2,
            ..Default::default()
        },
        models: models.clone(),
        ..Default::default()
    };

    let runner = ScriptedTimingsRunner {
        started_count: Arc::new(AtomicUsize::new(0)),
        last_visible_gpu: Arc::new(Mutex::new(None)),
        next_timings: Arc::new(Mutex::new((300.0, 60.0, 64))),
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
        Arc::new(MultiGpuFake { gpus }),
        Arc::new(runner.clone()),
        Arc::new(MapLoader { models: models_map }),
        Arc::new(DummyInspector),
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

    Stage4Harness {
        url: format!("http://{addr}"),
        supervisor,
        runner,
        client: reqwest::Client::new(),
        cal_file,
        _tmp: tmp,
    }
}

fn single_gpu() -> Vec<VramInfo> {
    vec![VramInfo {
        index: 0,
        vendor: "NVIDIA".into(),
        name: "Mock RTX 3080 Ti".into(),
        total_bytes: 12288 * MIB,
        free_bytes: 10000 * MIB,
        used_bytes: 2288 * MIB,
        compute_capability: Some((8, 6)),
        source: "mock".into(),
    }]
}

#[tokio::test]
async fn wddm_v2_parses_non_stream_and_sse_timings_and_detects_speed_drop() {
    let h = setup_stage4(None, single_gpu()).await;

    // 1. Healthy non-stream response establishes baseline = 60.0 tok/s.
    *h.runner.next_timings.lock().unwrap() = (400.0, 60.0, 64);
    let r1 = h
        .client
        .post(format!("{}/v1/chat/completions", h.url))
        .json(&json!({"model": "qwen-v2", "stream": false, "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);

    let s1: Value = h
        .client
        .get(format!("{}/admin/status", h.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(s1["telemetry"]["last_prompt_tok_s"], 400.0);
    assert_eq!(s1["telemetry"]["last_gen_tok_s"], 60.0);
    assert_eq!(s1["telemetry"]["baseline_gen_tok_s"], 60.0);
    assert_eq!(s1["telemetry"]["speed_drop_streak"], 0);
    assert_eq!(s1["wddm_guard"]["spillover_suspected_on_current"], false);

    // 2. Second healthy SSE response (split across chunks) updates EMA: 60*0.8 + 50*0.2 = 58.0.
    *h.runner.next_timings.lock().unwrap() = (350.0, 50.0, 48);
    let r2 = h
        .client
        .post(format!("{}/v1/chat/completions", h.url))
        .json(&json!({"model": "qwen-v2", "stream": true, "messages": []}))
        .send()
        .await
        .unwrap();
    let mut stream = r2.bytes_stream();
    while let Some(c) = stream.next().await {
        let _ = c.unwrap();
    }
    tokio::time::sleep(Duration::from_millis(30)).await;
    let s2: Value = h
        .client
        .get(format!("{}/admin/status", h.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(s2["telemetry"]["last_gen_tok_s"], 50.0);
    assert!((s2["telemetry"]["baseline_gen_tok_s"].as_f64().unwrap() - 58.0).abs() < 1e-6);

    // 3. Slow short response (< min_tokens=32) must be ignored (streak stays 0).
    *h.runner.next_timings.lock().unwrap() = (100.0, 5.0, 10);
    let _ = h
        .client
        .post(format!("{}/v1/chat/completions", h.url))
        .json(&json!({"model": "qwen-v2", "stream": false, "messages": []}))
        .send()
        .await
        .unwrap();
    let s3: Value = h
        .client
        .get(format!("{}/admin/status", h.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(s3["telemetry"]["speed_drop_streak"], 0);
    assert_eq!(s3["wddm_guard"]["spillover_suspected_on_current"], false);

    // 4. Slow long response #1 (10 tok/s < 58*0.35=20.3): streak = 1, NO spillover yet.
    *h.runner.next_timings.lock().unwrap() = (120.0, 10.0, 64);
    let _ = h
        .client
        .post(format!("{}/v1/chat/completions", h.url))
        .json(&json!({"model": "qwen-v2", "stream": false, "messages": []}))
        .send()
        .await
        .unwrap();
    let s4: Value = h
        .client
        .get(format!("{}/admin/status", h.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(s4["telemetry"]["speed_drop_streak"], 1);
    assert_eq!(s4["wddm_guard"]["spillover_suspected_on_current"], false);

    // 5. Normal response resets streak back to 0.
    *h.runner.next_timings.lock().unwrap() = (300.0, 58.0, 64);
    let _ = h
        .client
        .post(format!("{}/v1/chat/completions", h.url))
        .json(&json!({"model": "qwen-v2", "stream": false, "messages": []}))
        .send()
        .await
        .unwrap();
    let s5: Value = h
        .client
        .get(format!("{}/admin/status", h.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(s5["telemetry"]["speed_drop_streak"], 0);
    assert_eq!(s5["wddm_guard"]["spillover_suspected_on_current"], false);

    // 6. Two consecutive slow long responses -> triggers spillover with reason="speed_drop" and bumps reserve!
    *h.runner.next_timings.lock().unwrap() = (90.0, 8.0, 64);
    let _ = h
        .client
        .post(format!("{}/v1/chat/completions", h.url))
        .json(&json!({"model": "qwen-v2", "stream": false, "messages": []}))
        .send()
        .await
        .unwrap();
    let _ = h
        .client
        .post(format!("{}/v1/chat/completions", h.url))
        .json(&json!({"model": "qwen-v2", "stream": false, "messages": []}))
        .send()
        .await
        .unwrap();
    let s6: Value = h
        .client
        .get(format!("{}/admin/status", h.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(s6["telemetry"]["speed_drop_streak"], 2);
    assert_eq!(s6["wddm_guard"]["spillover_suspected_on_current"], true);
    assert_eq!(s6["wddm_guard"]["spillover_reason"], "speed_drop");
    assert_eq!(s6["wddm_guard"]["calibration_overrides_mb"]["qwen2"], 256);

    // Baseline must NOT be corrupted by slow spillover samples!
    let saved = CalibrationStore::load(Some(&h.cal_file));
    assert_eq!(saved.extra_reserve_mb("qwen2"), 256);
    assert!((saved.baseline_gen_tok_s("qwen-v2").unwrap() - 58.0).abs() < 1e-6);
}

#[tokio::test]
async fn preload_model_skips_when_locked_and_runs_when_unlocked() {
    let h = setup_stage4(None, single_gpu()).await;

    // Locked -> preload must skip and NOT spawn backend.
    let _ = h
        .supervisor
        .manual_lock(Some(5), Some("Gaming".into()))
        .await;
    assert!(!h.supervisor.run_preload_once("qwen-v2").await);
    assert_eq!(h.runner.started_count.load(Ordering::SeqCst), 0);

    // Unlock -> preload loads model cleanly and leaves active_requests == 0.
    let _ = h.supervisor.manual_unlock().await;
    assert!(h.supervisor.run_preload_once("qwen-v2").await);
    assert_eq!(h.runner.started_count.load(Ordering::SeqCst), 1);
    let active = h.supervisor.active_state().await.unwrap();
    assert_eq!(active.model_id, "qwen-v2");
    assert_eq!(active.active_requests, 0);

    // Already loaded -> second preload skips cleanly without restarting.
    assert!(!h.supervisor.run_preload_once("qwen-v2").await);
    assert_eq!(h.runner.started_count.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn auto_selects_largest_vram_gpu_and_propagates_to_status_and_backend() {
    let gpus = vec![
        VramInfo {
            index: 0,
            vendor: "NVIDIA".into(),
            name: "RTX 3060 6GB".into(),
            total_bytes: 6144 * MIB,
            free_bytes: 5500 * MIB,
            used_bytes: 644 * MIB,
            compute_capability: Some((8, 6)),
            source: "mock".into(),
        },
        VramInfo {
            index: 1,
            vendor: "NVIDIA".into(),
            name: "RTX 3080 Ti 12GB".into(),
            total_bytes: 12288 * MIB,
            free_bytes: 11000 * MIB,
            used_bytes: 1288 * MIB,
            compute_capability: Some((8, 6)),
            source: "mock".into(),
        },
    ];
    let h = setup_stage4(None, gpus).await;
    assert_eq!(h.supervisor.gpu_index(), 1);

    let st: Value = h
        .client
        .get(format!("{}/admin/status", h.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(st["gpu"]["index"], 1);
    assert_eq!(st["gpu"]["name"], "RTX 3080 Ti 12GB");

    let _ = h.supervisor.run_preload_once("qwen-v2").await;
    assert_eq!(*h.runner.last_visible_gpu.lock().unwrap(), Some(1));
}

#[test]
fn existing_config_toml_remains_backward_compatible_with_stage2_defaults() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config.toml");
    if !path.exists() {
        return;
    }
    let cfg = AppConfig::load_from_file(&path).expect("existing config.toml must parse");
    assert_eq!(cfg.solver.gpu_index, Some(0));
    assert!(cfg.wddm_guard.speed_drop_detection);
    assert!((cfg.wddm_guard.speed_drop_ratio - 0.35).abs() < 1e-9);
    assert_eq!(cfg.wddm_guard.speed_drop_min_tokens, 32);
    assert_eq!(cfg.wddm_guard.speed_drop_consecutive, 2);
    assert_eq!(cfg.server.preload_model, None);
    assert_eq!(cfg.server.preload_delay_sec, 15);
}
