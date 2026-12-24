use std::collections::HashMap;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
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
use tokio::sync::Notify;

use vram_orchestrator::config::{AppConfig, ModelProfile, ServerConfig, SolverConfig};
use vram_orchestrator::gguf::{GgufModelInfo, LayerFootprint};
use vram_orchestrator::proxy::{build_router, ProxyState};
use vram_orchestrator::solver::MIB;
use vram_orchestrator::supervisor::{
    BackendLaunchSpec, BackendRunner, ModelMetadataLoader, RunningBackend, Supervisor,
    SupervisorError, SupervisorOptions,
};
use vram_orchestrator::vram::{VramInfo, VramProvider};

// ---------------------------------------------------------------------------
// Test fakes (mock VramProvider, metadata loader, and local Axum mock backend)
// ---------------------------------------------------------------------------

struct DynamicVramProvider {
    total_bytes: u64,
    free_bytes: Arc<Mutex<u64>>,
}

impl VramProvider for DynamicVramProvider {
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
}

struct MapMetadataLoader {
    models: HashMap<PathBuf, GgufModelInfo>,
}

impl ModelMetadataLoader for MapMetadataLoader {
    fn load(&self, path: &Path) -> Result<GgufModelInfo> {
        self.models
            .get(path)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("missing fake metadata for {}", path.display()))
    }
}

fn fake_gguf(path: &str, layer_count: u32, layer_mb: u64, embd_mb: u64) -> GgufModelInfo {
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
        moe_layer_bytes: std::collections::BTreeMap::new(),
        other_bytes: 0,
        layers,
        file_size_bytes: dense_total + embd_mb * MIB,
        parse_time_us: 10,
    }
}

struct MockRunningBackend {
    base_url: String,
    port: u16,
    stopped: Arc<AtomicUsize>,
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
    free_vram: Arc<Mutex<u64>>,
    total_vram: u64,
    allocated: u64,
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
        self.stopped.fetch_add(1, Ordering::SeqCst);
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        let mut free = self.free_vram.lock().unwrap();
        *free = (*free + self.allocated).min(self.total_vram);
        Ok(())
    }
}

#[derive(Clone)]
struct MockBackendRunner {
    started_models: Arc<Mutex<Vec<String>>>,
    stopped_count: Arc<AtomicUsize>,
    release_second_chunk: Arc<Notify>,
    first_chunk_sent: Arc<Notify>,
    upstream_cancelled: Arc<AtomicBool>,
    start_delay: Duration,
    free_vram: Arc<Mutex<u64>>,
    total_vram: u64,
    model_allocations: HashMap<String, u64>,
}

#[async_trait]
impl BackendRunner for MockBackendRunner {
    async fn start(
        &self,
        spec: &BackendLaunchSpec,
    ) -> Result<Box<dyn RunningBackend>, SupervisorError> {
        if !self.start_delay.is_zero() {
            tokio::time::sleep(self.start_delay).await;
        }
        self.started_models
            .lock()
            .unwrap()
            .push(spec.model_id.clone());

        let alloc = self
            .model_allocations
            .get(&spec.model_id)
            .copied()
            .unwrap_or(2000 * MIB);
        {
            let mut free = self.free_vram.lock().unwrap();
            *free = free.saturating_sub(alloc);
        }

        let model_id = spec.model_id.clone();
        let first_sent = Arc::clone(&self.first_chunk_sent);
        let release_second = Arc::clone(&self.release_second_chunk);
        let cancelled = Arc::clone(&self.upstream_cancelled);

        let app = Router::new()
            .route("/health", get(|| async { StatusCode::OK }))
            .route(
                "/v1/chat/completions",
                post(move |body: Bytes| {
                    let mid = model_id.clone();
                    let first_sent = Arc::clone(&first_sent);
                    let release_second = Arc::clone(&release_second);
                    let cancelled = Arc::clone(&cancelled);
                    async move {
                        let req: Value = serde_json::from_slice(&body).unwrap_or_default();
                        let stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
                        if !stream {
                            return (
                                StatusCode::OK,
                                [(CONTENT_TYPE, "application/json")],
                                serde_json::to_string(&json!({
                                    "id": "cmpl-1",
                                    "model": mid,
                                    "choices": [{"message": {"role": "assistant", "content": format!("from-{mid}")}}]
                                }))
                                .unwrap(),
                            )
                                .into_response();
                        }

                        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, Infallible>>(4);
                        tokio::spawn(async move {
                            let c1 = format!("data: {{\"model\":\"{mid}\",\"chunk\":1}}\n\n");
                            if tx.send(Ok(Bytes::from(c1))).await.is_err() {
                                cancelled.store(true, Ordering::SeqCst);
                                return;
                            }
                            first_sent.notify_waiters();
                            tokio::select! {
                                _ = tx.closed() => {
                                    cancelled.store(true, Ordering::SeqCst);
                                    return;
                                }
                                _ = release_second.notified() => {}
                            }
                            let c2 = format!("data: {{\"model\":\"{mid}\",\"chunk\":2}}\n\n");
                            let _ = tx.send(Ok(Bytes::from(c2))).await;
                            let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
                        });

                        let s = tokio_stream_from_rx(rx);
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

        Ok(Box::new(MockRunningBackend {
            base_url: format!("http://{addr}"),
            port: addr.port(),
            stopped: Arc::clone(&self.stopped_count),
            shutdown_tx: Some(tx),
            free_vram: Arc::clone(&self.free_vram),
            total_vram: self.total_vram,
            allocated: alloc,
        }))
    }
}

fn tokio_stream_from_rx(
    mut rx: tokio::sync::mpsc::Receiver<Result<Bytes, Infallible>>,
) -> impl futures_util::Stream<Item = Result<Bytes, Infallible>> {
    futures_util::stream::poll_fn(move |cx| rx.poll_recv(cx))
}

struct TestHarness {
    proxy_url: String,
    supervisor: Arc<Supervisor>,
    runner: MockBackendRunner,
    client: reqwest::Client,
}

async fn setup_harness(idle_timeout_sec: u64) -> TestHarness {
    setup_harness_with_delay(idle_timeout_sec, Duration::ZERO).await
}

async fn setup_harness_with_delay(idle_timeout_sec: u64, start_delay: Duration) -> TestHarness {
    let total_vram = 10_000 * MIB;
    let free_vram = Arc::new(Mutex::new(10_000 * MIB));

    let mut meta_map = HashMap::new();
    // model-a: 4 layers * 500 + 500 = 2500 MiB (fits easily)
    meta_map.insert(PathBuf::from("a.gguf"), fake_gguf("a.gguf", 4, 500, 500));
    // model-b: 4 layers * 600 + 600 = 3000 MiB (fits easily)
    meta_map.insert(PathBuf::from("b.gguf"), fake_gguf("b.gguf", 4, 600, 600));
    // model-huge: 4 layers * 3000 + 1000 = 13000 MiB (NEVER fits in 10000 MiB even with reclaim!)
    meta_map.insert(
        PathBuf::from("huge.gguf"),
        fake_gguf("huge.gguf", 4, 3000, 1000),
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
        ModelProfile {
            id: "model-huge".into(),
            path: PathBuf::from("huge.gguf"),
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

    let cfg = AppConfig {
        server: ServerConfig {
            idle_timeout_sec,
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
        models: models.clone(),
        ..Default::default()
    };

    let mut allocs = HashMap::new();
    allocs.insert("model-a".into(), 3200 * MIB);
    allocs.insert("model-b".into(), 3700 * MIB);

    let runner = MockBackendRunner {
        started_models: Arc::new(Mutex::new(Vec::new())),
        stopped_count: Arc::new(AtomicUsize::new(0)),
        release_second_chunk: Arc::new(Notify::new()),
        first_chunk_sent: Arc::new(Notify::new()),
        upstream_cancelled: Arc::new(AtomicBool::new(false)),
        start_delay,
        free_vram: Arc::clone(&free_vram),
        total_vram,
        model_allocations: allocs,
    };

    let vram = Arc::new(DynamicVramProvider {
        total_bytes: total_vram,
        free_bytes: free_vram,
    });

    let opts = SupervisorOptions {
        vram_settle_timeout: Duration::ZERO,
        vram_poll_interval: Duration::from_millis(10),
        idle_check_interval: Duration::from_millis(50),
        ..Default::default()
    };

    let supervisor = Arc::new(Supervisor::with_options(
        cfg,
        models,
        vram,
        Arc::new(runner.clone()),
        Arc::new(MapMetadataLoader { models: meta_map }),
        opts,
    ));

    let state = ProxyState::new(Arc::clone(&supervisor)).unwrap();
    let app = build_router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    TestHarness {
        proxy_url: format!("http://{addr}"),
        supervisor,
        runner,
        client: reqwest::Client::new(),
    }
}

#[tokio::test]
async fn list_models_returns_openai_format_and_unknown_model_is_404() {
    let h = setup_harness(60).await;
    let resp = h
        .client
        .get(format!("{}/v1/models", h.proxy_url))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["object"], "list");
    let ids: Vec<&str> = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["model-a", "model-b", "model-huge"]);

    let err = h
        .client
        .post(format!("{}/v1/chat/completions", h.proxy_url))
        .json(&json!({"model": "nonexistent", "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(err.status(), StatusCode::NOT_FOUND);
    let err_json: Value = err.json().await.unwrap();
    assert_eq!(err_json["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn sse_streams_incrementally_and_holds_model_lease_until_end() {
    let h = setup_harness(1).await;

    let resp = h
        .client
        .post(format!("{}/v1/chat/completions", h.proxy_url))
        .json(&json!({"model": "model-a", "stream": true, "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get(CACHE_CONTROL)
            .and_then(|v| v.to_str().ok()),
        Some("no-cache")
    );

    let mut stream = resp.bytes_stream();
    // First chunk must arrive while backend is still blocked before chunk 2!
    let first = tokio::time::timeout(Duration::from_secs(2), stream.next())
        .await
        .expect("timed out waiting for first SSE chunk")
        .unwrap()
        .unwrap();
    let first_str = String::from_utf8_lossy(&first);
    assert!(first_str.contains("\"chunk\":1"), "got: {first_str}");

    // While SSE stream is open, ModelLease MUST hold active_requests == 1 and block idle unload.
    let active = h.supervisor.active_state().await.unwrap();
    assert_eq!(active.model_id, "model-a");
    assert_eq!(active.active_requests, 1);

    tokio::time::sleep(Duration::from_millis(1100)).await;
    assert!(
        !h.supervisor.unload_if_idle().await,
        "idle unload MUST NOT fire while SSE stream is still active"
    );

    // Release second chunk and drain stream.
    h.runner.release_second_chunk.notify_waiters();
    let mut rest = String::new();
    while let Some(chunk) = stream.next().await {
        rest.push_str(&String::from_utf8_lossy(&chunk.unwrap()));
    }
    assert!(rest.contains("\"chunk\":2"));
    assert!(rest.contains("[DONE]"));

    // Give runtime a moment to drop LeaseStream and decrement active_requests.
    tokio::time::sleep(Duration::from_millis(50)).await;
    let after = h.supervisor.active_state().await.unwrap();
    assert_eq!(after.active_requests, 0);

    // After idle timeout passes with 0 active requests, model MUST unload.
    tokio::time::sleep(Duration::from_millis(1100)).await;
    assert!(h.supervisor.unload_if_idle().await);
    assert!(h.supervisor.active_state().await.is_none());
}

#[tokio::test]
async fn hot_swap_waits_for_active_sse_stream_then_switches() {
    let h = setup_harness(60).await;

    // Start long SSE stream on model-a.
    let resp_a = h
        .client
        .post(format!("{}/v1/chat/completions", h.proxy_url))
        .json(&json!({"model": "model-a", "stream": true, "messages": []}))
        .send()
        .await
        .unwrap();
    let mut stream_a = resp_a.bytes_stream();
    let _ = stream_a.next().await.unwrap().unwrap();

    // Launch request for model-b concurrently — must wait for model-a stream to finish!
    let client_b = h.client.clone();
    let url_b = format!("{}/v1/chat/completions", h.proxy_url);
    let task_b = tokio::spawn(async move {
        client_b
            .post(url_b)
            .json(&json!({"model": "model-b", "stream": false, "messages": []}))
            .send()
            .await
            .unwrap()
    });

    tokio::time::sleep(Duration::from_millis(150)).await;
    assert_eq!(
        h.runner.stopped_count.load(Ordering::SeqCst),
        0,
        "model-a must NOT be killed while its SSE stream is still open"
    );

    // Finish model-a's stream -> switch proceeds cleanly.
    h.runner.release_second_chunk.notify_waiters();
    while stream_a.next().await.is_some() {}

    let resp_b = tokio::time::timeout(Duration::from_secs(3), task_b)
        .await
        .expect("model-b request timed out")
        .unwrap();
    assert_eq!(resp_b.status(), StatusCode::OK);
    let b_json: Value = resp_b.json().await.unwrap();
    assert_eq!(b_json["model"], "model-b");
    assert_eq!(h.runner.stopped_count.load(Ordering::SeqCst), 1);
    assert_eq!(
        *h.runner.started_models.lock().unwrap(),
        vec!["model-a", "model-b"]
    );
}

#[tokio::test]
async fn fail_fast_keeps_current_model_alive_when_new_model_cannot_fit() {
    let h = setup_harness(60).await;

    // Warm up model-a.
    let r1 = h
        .client
        .post(format!("{}/v1/chat/completions", h.proxy_url))
        .json(&json!({"model": "model-a", "stream": false, "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);

    // Request model-huge (13 GiB on 10 GiB GPU -> fails even with reclaimable_vram_bytes).
    let r_fail = h
        .client
        .post(format!("{}/v1/chat/completions", h.proxy_url))
        .json(&json!({"model": "model-huge", "stream": false, "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_fail.status(), StatusCode::INSUFFICIENT_STORAGE);
    let err_json: Value = r_fail.json().await.unwrap();
    assert_eq!(err_json["error"]["type"], "insufficient_vram");

    // model-a MUST still be active and untouched!
    assert_eq!(h.runner.stopped_count.load(Ordering::SeqCst), 0);
    let active = h.supervisor.active_state().await.unwrap();
    assert_eq!(active.model_id, "model-a");

    // Subsequent request to model-a succeeds without restart.
    let r2 = h
        .client
        .post(format!("{}/v1/chat/completions", h.proxy_url))
        .json(&json!({"model": "model-a", "stream": false, "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    assert_eq!(*h.runner.started_models.lock().unwrap(), vec!["model-a"]);
}

#[tokio::test]
async fn concurrent_cold_starts_launch_backend_only_once() {
    let h = setup_harness_with_delay(60, Duration::from_millis(150)).await;
    let c1 = h.client.clone();
    let c2 = h.client.clone();
    let u1 = format!("{}/v1/chat/completions", h.proxy_url);
    let u2 = u1.clone();

    let t1 = tokio::spawn(async move {
        c1.post(u1)
            .json(&json!({"model": "model-a", "stream": false, "messages": []}))
            .send()
            .await
            .unwrap()
    });
    let t2 = tokio::spawn(async move {
        c2.post(u2)
            .json(&json!({"model": "model-a", "stream": false, "messages": []}))
            .send()
            .await
            .unwrap()
    });

    let (r1, r2) = tokio::join!(t1, t2);
    assert_eq!(r1.unwrap().status(), StatusCode::OK);
    assert_eq!(r2.unwrap().status(), StatusCode::OK);
    assert_eq!(
        *h.runner.started_models.lock().unwrap(),
        vec!["model-a"],
        "double-checked locking must spawn backend exactly once"
    );
    assert_eq!(h.runner.stopped_count.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn early_sse_disconnect_releases_lease_and_cancels_upstream() {
    let h = setup_harness(60).await;

    let resp = h
        .client
        .post(format!("{}/v1/chat/completions", h.proxy_url))
        .json(&json!({"model": "model-a", "stream": true, "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let mut stream = resp.bytes_stream();
    let first = stream.next().await.unwrap().unwrap();
    assert!(String::from_utf8_lossy(&first).contains("\"chunk\":1"));
    assert_eq!(
        h.supervisor.active_state().await.unwrap().active_requests,
        1
    );

    // Client disconnects early by dropping the response stream before chunk 2.
    drop(stream);

    // Poll briefly for lease drop and upstream TCP cancellation.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        let active = h.supervisor.active_state().await.unwrap().active_requests;
        let cancelled = h.runner.upstream_cancelled.load(Ordering::SeqCst);
        if active == 0 && cancelled {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "expected active_requests=0 and upstream_cancelled=true, got active={active}, cancelled={cancelled}"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

#[tokio::test]
async fn non_streaming_and_bad_requests_follow_openai_format() {
    let h = setup_harness(60).await;

    // Invalid JSON -> 400 OpenAI error
    let bad_json = h
        .client
        .post(format!("{}/v1/chat/completions", h.proxy_url))
        .header(CONTENT_TYPE, "application/json")
        .body("{not-json")
        .send()
        .await
        .unwrap();
    assert_eq!(bad_json.status(), StatusCode::BAD_REQUEST);
    let ej1: Value = bad_json.json().await.unwrap();
    assert_eq!(ej1["error"]["type"], "invalid_request_error");

    // Missing `model` -> 400 OpenAI error
    let no_model = h
        .client
        .post(format!("{}/v1/chat/completions", h.proxy_url))
        .json(&json!({"messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(no_model.status(), StatusCode::BAD_REQUEST);
    let ej2: Value = no_model.json().await.unwrap();
    assert_eq!(ej2["error"]["type"], "invalid_request_error");

    // Non-streaming JSON response -> 200 OK
    let ok = h
        .client
        .post(format!("{}/v1/chat/completions", h.proxy_url))
        .json(&json!({"model": "model-a", "stream": false, "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(ok.status(), StatusCode::OK);
    let oj: Value = ok.json().await.unwrap();
    assert_eq!(oj["choices"][0]["message"]["content"], "from-model-a");
}

#[tokio::test]
async fn long_request_exceeding_idle_timeout_resets_timer_on_completion() {
    let h = setup_harness(1).await;

    let resp = h
        .client
        .post(format!("{}/v1/chat/completions", h.proxy_url))
        .json(&json!({"model": "model-a", "stream": true, "messages": []}))
        .send()
        .await
        .unwrap();
    let mut stream = resp.bytes_stream();
    let _ = stream.next().await.unwrap().unwrap();

    // Wait longer than idle_timeout_sec (1s) while the stream is still open.
    tokio::time::sleep(Duration::from_millis(1250)).await;
    assert!(
        !h.supervisor.unload_if_idle().await,
        "must not unload during long active request"
    );

    // Finish the request and immediately check idle unload — must NOT unload because
    // last_finished_ms was updated on completion, not start!
    h.runner.release_second_chunk.notify_waiters();
    while stream.next().await.is_some() {}
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        !h.supervisor.unload_if_idle().await,
        "must not unload immediately after a long request completes"
    );
    assert!(h.supervisor.active_state().await.is_some());

    // After a full idle_timeout_sec following completion, idle unload MUST fire.
    tokio::time::sleep(Duration::from_millis(1100)).await;
    assert!(h.supervisor.unload_if_idle().await);
    assert!(h.supervisor.active_state().await.is_none());
}
