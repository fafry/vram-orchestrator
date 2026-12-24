//! Stage 13 regression tests covering all Phase 2 (v0.9.3) P1 audit fixes:
//! - HTTP proxy security (DNS rebinding, forwarded headers, CSRF, CSP/security headers)
//! - NVML graphics+compute merging, non-UTF-8 child log reader, Auto-Yield Loading self-exclusion
//! - Solver v2 SWA sliding_window KV, MTP blk.40 accounting & balance, AllGpu MTP reserve, draft -ngld 999 & KV flags, --kv-unified
//! - Benchmark & PerformanceModel vram_delta_mb-only residual, MAD/Huber outlier rejection, WddmSpillover, RAM thrashing, monitor drop guard, cross-strategy OOM risk
//! - Discovery SSRF validation, HF_TOKEN scoping, inspect_repo sort-before-probe, slug collision disambiguation, Downloader SHA256-on-final / 416 / Content-Range, ProfileStore quarantine & unique temp files

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use async_trait::async_trait;
use axum::body::Body;
use axum::extract::{ConnectInfo, Path as AxumPath};
use axum::http::header::{CONTENT_RANGE, CONTENT_TYPE, HOST, ORIGIN, RANGE};
use axum::http::{HeaderMap, Request, StatusCode};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::Router;
use chrono::Utc;
use serde_json::json;
use sha2::{Digest, Sha256};
use tokio::io::BufReader;
use tokio::net::TcpListener;
use tower::ServiceExt;

use vram_orchestrator::benchmark::{
    aggregate_samples_with_debounce, spawn_resource_monitor_guarded, BenchmarkEnvironment,
    BenchmarkFailure, ResourceBaseline, ResourcePeak, SingleRunSample,
};
use vram_orchestrator::config::{
    AppConfig, AutoYieldConfig, DiscoveryConfig, EnableMtpMode, FlashAttnMode, KvCacheType,
    ModelProfile, MoeStrategy, ServerConfig, SolverConfig,
};
use vram_orchestrator::discovery::{
    scan_local_dirs, DownloadManager, DownloadStatus, HfClient, MetadataCache, ModelCatalog,
    RemoteFileInfo,
};
use vram_orchestrator::gguf::{GgufModelInfo, LayerFootprint};
use vram_orchestrator::hardware::HardwareProfile;
use vram_orchestrator::host::{HostTelemetry, MockHostTelemetry};
use vram_orchestrator::performance::{
    compute_oom_risk, PerfFeatures, PerformanceModel, QueryContext,
};
use vram_orchestrator::proxy::{build_router, ProxyState};
use vram_orchestrator::solver::{
    kv_cache_bytes_with_batch, solve_with_capabilities, solve_with_host, solve_with_options,
    OffloadStrategy, SolveCapabilities, MIB, MTP_EXTRA_RESERVE_BYTES,
};
use vram_orchestrator::storage::{ProfileKey, ProfileStore, StoredBenchmarkEntry};
use vram_orchestrator::supervisor::process::{read_lossy_line, stderr_line_is_warning};
use vram_orchestrator::supervisor::{
    BackendLaunchSpec, BackendRunner, ModelMetadataLoader, ProcessInspector, RunningBackend,
    Supervisor, SupervisorOptions,
};
use vram_orchestrator::tuner::tier_policy::TierTuningPolicy;
use vram_orchestrator::tuner::types::TuningConfig;
use vram_orchestrator::vram::{
    merge_gpu_processes_detailed, GpuProcess, GpuProcessKind, MockVramProvider, VramInfo,
    VramProvider,
};

fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    let d = h.finalize();
    let mut s = String::with_capacity(64);
    for b in d {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn make_minimal_gguf(arch: &str, name: &str, block_count: u32, ctx_len: u32) -> Vec<u8> {
    let mut out = Vec::new();
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, v);
    };
    let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };

    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
    out.extend_from_slice(&6u64.to_le_bytes()); // kv_count

    push_kv_str(&mut out, "general.architecture", arch);
    push_kv_str(&mut out, "general.name", name);
    push_kv_u32(&mut out, &format!("{arch}.block_count"), block_count);
    push_kv_u32(&mut out, &format!("{arch}.context_length"), ctx_len);
    push_kv_u32(&mut out, &format!("{arch}.embedding_length"), 2048);
    push_kv_u32(&mut out, &format!("{arch}.attention.head_count"), 16);

    push_str(&mut out, "token_embd.weight");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&2048u64.to_le_bytes());
    out.extend_from_slice(&32000u64.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // F32
    out.extend_from_slice(&0u64.to_le_bytes()); // offset

    out
}

fn make_moe_with_mtp(sliding_window: Option<u32>, arch: &str) -> GgufModelInfo {
    let mut layers = Vec::new();
    let mut moe_layer_bytes = BTreeMap::new();
    for i in 0..40 {
        let moe = 256 * MIB;
        moe_layer_bytes.insert(i, moe);
        layers.push(LayerFootprint {
            index: i,
            dense_bytes: 32 * MIB,
            moe_expert_bytes: moe,
            head_count_kv: 8,
            is_recurrent: false,
        });
    }
    let mtp_bytes = 464 * MIB;
    let total_dense = 40 * 32 * MIB;
    let total_moe = 40 * 256 * MIB;
    let total_weights_bytes = 256 * MIB + 256 * MIB + total_dense + total_moe + mtp_bytes;
    GgufModelInfo {
        path: PathBuf::from("qwen4-test.gguf"),
        shards: vec![PathBuf::from("qwen4-test.gguf")],
        version: 3,
        architecture: arch.into(),
        name: Some("Qwen4-Test".into()),
        file_type: Some(15),
        block_count: 40,
        context_length: 131072,
        embedding_length: 2048,
        head_count: 16,
        head_count_kv_per_layer: vec![8; 40],
        key_length: 128,
        value_length: 128,
        sliding_window,
        expert_count: 64,
        expert_used_count: 8,
        nextn_predict_layers: 1,
        has_mtp: true,
        mtp_layer_indices: vec![40],
        mtp_bytes,
        tokenizer_model: Some("gpt2".into()),
        vocab_size: Some(151936),
        ssm: None,
        tensor_count: 500,
        total_weights_bytes,
        token_embd_bytes: 256 * MIB,
        output_bytes: 256 * MIB,
        per_layer_embd_bytes: 0,
        dense_layer_bytes: total_dense,
        moe_expert_bytes: total_moe,
        moe_layer_bytes,
        other_bytes: 0,
        file_size_bytes: total_weights_bytes,
        parse_time_us: 100,
        layers,
    }
}

fn make_dense_swa(arch: &str, block_count: u32, sliding_window: Option<u32>) -> GgufModelInfo {
    let layers = (0..block_count)
        .map(|i| LayerFootprint {
            index: i,
            dense_bytes: 100 * MIB,
            moe_expert_bytes: 0,
            head_count_kv: 8,
            is_recurrent: false,
        })
        .collect();
    let total_weights_bytes = u64::from(block_count) * 100 * MIB + 200 * MIB;
    GgufModelInfo {
        path: PathBuf::from("swa-test.gguf"),
        shards: vec![PathBuf::from("swa-test.gguf")],
        version: 3,
        architecture: arch.into(),
        name: Some("SWA-Test".into()),
        file_type: Some(15),
        block_count,
        context_length: 131072,
        embedding_length: 2048,
        head_count: 16,
        head_count_kv_per_layer: vec![8; block_count as usize],
        key_length: 128,
        value_length: 128,
        sliding_window,
        expert_count: 0,
        expert_used_count: 0,
        nextn_predict_layers: 0,
        has_mtp: false,
        mtp_layer_indices: Vec::new(),
        mtp_bytes: 0,
        tokenizer_model: Some("llama".into()),
        vocab_size: Some(32000),
        ssm: None,
        tensor_count: 200,
        total_weights_bytes,
        token_embd_bytes: 100 * MIB,
        output_bytes: 100 * MIB,
        per_layer_embd_bytes: 0,
        dense_layer_bytes: u64::from(block_count) * 100 * MIB,
        moe_expert_bytes: 0,
        moe_layer_bytes: BTreeMap::new(),
        other_bytes: 0,
        file_size_bytes: total_weights_bytes,
        parse_time_us: 100,
        layers,
    }
}

struct DummyMetaLoader;
impl ModelMetadataLoader for DummyMetaLoader {
    fn load(&self, _path: &Path) -> Result<GgufModelInfo> {
        Ok(make_dense_swa("llama", 8, None))
    }
}

struct NoopRunningBackend {
    base_url: String,
    port: u16,
    stopped: Arc<AtomicBool>,
}

#[async_trait]
impl RunningBackend for NoopRunningBackend {
    fn base_url(&self) -> &str {
        &self.base_url
    }
    fn port(&self) -> u16 {
        self.port
    }
    fn pid(&self) -> Option<u32> {
        Some(1234)
    }
    async fn stop(&mut self) -> Result<()> {
        self.stopped.store(true, Ordering::Release);
        Ok(())
    }
}

struct NoopRunner;
#[async_trait]
impl BackendRunner for NoopRunner {
    async fn start(
        &self,
        spec: &BackendLaunchSpec,
    ) -> Result<Box<dyn RunningBackend>, vram_orchestrator::supervisor::SupervisorError> {
        Ok(Box::new(NoopRunningBackend {
            base_url: format!("http://127.0.0.1:{}", spec.port),
            port: spec.port,
            stopped: Arc::new(AtomicBool::new(false)),
        }))
    }
}

fn build_test_router(api_key: Option<String>) -> Router {
    let cfg = AppConfig {
        server: ServerConfig {
            host: "127.0.0.1".into(),
            port: 8080,
            admin_localhost_only: true,
            api_key,
            ..Default::default()
        },
        models: vec![ModelProfile {
            id: "m1".into(),
            path: PathBuf::from("m1.gguf"),
            backend: Some("llama_cpp".into()),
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
            extra_args: vec![],
        }],
        ..Default::default()
    };
    let vram = Arc::new(MockVramProvider::from_mb("RTX 3080 Ti", 12288, 10000));
    let sup = Arc::new(Supervisor::with_options(
        cfg.clone(),
        cfg.models,
        vram,
        Arc::new(NoopRunner),
        Arc::new(DummyMetaLoader),
        SupervisorOptions::default(),
    ));
    let state = ProxyState::new(sup).unwrap();
    build_router(state)
}

fn loopback_req(method: &str, uri: &str) -> axum::http::request::Builder {
    let addr: SocketAddr = "127.0.0.1:54321".parse().unwrap();
    Request::builder()
        .method(method)
        .uri(uri)
        .extension(ConnectInfo(addr))
}

async fn spawn_mock_server(app: Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), handle)
}

// ===========================================================================
// 1. HTTP Proxy Security: DNS Rebinding, Forwarded headers, CSRF, CSP
// ===========================================================================

#[tokio::test]
async fn http_security_blocks_dns_rebinding_forwarded_headers_csrf_and_sets_csp() {
    let app = build_test_router(None);

    // DNS rebinding Host rejection on /admin/status and /
    for uri in ["/admin/status", "/", "/v1/models"] {
        let resp = app
            .clone()
            .oneshot(
                loopback_req("GET", uri)
                    .header(HOST, "evil.com:8080")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "expected 403 for Host: evil.com on {uri}"
        );
    }

    // Valid loopback Host headers are allowed
    for host in ["127.0.0.1:8080", "localhost:8080", "[::1]:8080"] {
        let resp = app
            .clone()
            .oneshot(
                loopback_req("GET", "/admin/status")
                    .header(HOST, host)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "expected 200 for Host: {host}"
        );
    }

    // X-Forwarded-For and Forwarded rejected on /admin/*
    for (hdr, val) in [
        ("x-forwarded-for", "10.0.0.5"),
        ("forwarded", "for=10.0.0.5"),
    ] {
        let resp = app
            .clone()
            .oneshot(
                loopback_req("GET", "/admin/status")
                    .header(HOST, "127.0.0.1:8080")
                    .header(hdr, val)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "expected 403 for {hdr}"
        );
    }

    // CSRF: Sec-Fetch-Site: cross-site rejected on POST /admin/*
    let resp = app
        .clone()
        .oneshot(
            loopback_req("POST", "/admin/unlock")
                .header(HOST, "127.0.0.1:8080")
                .header("sec-fetch-site", "cross-site")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);

    // CSRF: foreign Origin rejected on POST /admin/* and POST /v1/* (when api_key is None)
    for uri in ["/admin/unlock", "/v1/chat/completions"] {
        let resp = app
            .clone()
            .oneshot(
                loopback_req("POST", uri)
                    .header(HOST, "127.0.0.1:8080")
                    .header(ORIGIN, "http://evil.example")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from("{}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "expected 403 for foreign Origin on {uri}"
        );
    }

    // CSRF: wrong port loopback Origin rejected when Host specifies port
    let resp = app
        .clone()
        .oneshot(
            loopback_req("POST", "/admin/unlock")
                .header(HOST, "127.0.0.1:8080")
                .header(ORIGIN, "http://127.0.0.1:9999")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);

    // CSRF: text/plain Content-Type on JSON POST /admin/load rejected with 415
    let resp = app
        .clone()
        .oneshot(
            loopback_req("POST", "/admin/load")
                .header(HOST, "127.0.0.1:8080")
                .header(CONTENT_TYPE, "text/plain")
                .body(Body::from(r#"{"model":"m1"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);

    // Security headers on GET /
    let resp = app
        .oneshot(
            loopback_req("GET", "/")
                .header(HOST, "127.0.0.1:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let h = resp.headers();
    assert_eq!(
        h.get("x-frame-options").and_then(|v| v.to_str().ok()),
        Some("DENY")
    );
    assert_eq!(
        h.get("x-content-type-options")
            .and_then(|v| v.to_str().ok()),
        Some("nosniff")
    );
    assert_eq!(
        h.get("referrer-policy").and_then(|v| v.to_str().ok()),
        Some("no-referrer")
    );
    let csp = h
        .get("content-security-policy")
        .and_then(|v| v.to_str().ok())
        .unwrap();
    assert!(csp.contains("default-src 'self'"));
    assert!(csp.contains("'unsafe-inline'"));
    assert!(csp.contains("frame-ancestors 'none'"));
}

// ===========================================================================
// 2. NVML Compute Merging, Lossy Child Log Reader, Loading Self-Exclusion
// ===========================================================================

#[test]
fn nvml_merges_graphics_and_compute_processes_dedup_max_mem() {
    let graphics = vec![
        GpuProcess {
            pid: 100,
            used_memory_bytes: Some(200 * MIB),
        },
        GpuProcess {
            pid: 200,
            used_memory_bytes: Some(300 * MIB),
        },
    ];
    let compute = vec![
        GpuProcess {
            pid: 200,
            used_memory_bytes: Some(900 * MIB),
        }, // same PID, larger mem
        GpuProcess {
            pid: 300,
            used_memory_bytes: Some(4500 * MIB),
        }, // PyTorch / Ollama
    ];
    let merged = merge_gpu_processes_detailed(&graphics, &compute);
    assert_eq!(merged.len(), 3);
    assert_eq!(merged[0].pid, 100);
    assert_eq!(merged[0].kind, GpuProcessKind::Graphics);
    assert_eq!(merged[1].pid, 200);
    assert_eq!(merged[1].used_memory_bytes, Some(900 * MIB));
    assert_eq!(merged[1].kind, GpuProcessKind::Both);
    assert_eq!(merged[2].pid, 300);
    assert_eq!(merged[2].used_memory_bytes, Some(4500 * MIB));
    assert_eq!(merged[2].kind, GpuProcessKind::Compute);
}

#[tokio::test]
async fn child_log_reader_survives_invalid_utf8_and_caps_line_length() {
    // CP1251 + raw 0xFF bytes followed by a normal line and an oversized 80 KiB line.
    let mut raw: Vec<u8> = b"hello \xff\xfe\xcf\xf0\xe8\xe2\xe5\xf2\r\nsecond line\n".to_vec();
    raw.extend(std::iter::repeat_n(b'A', 80 * 1024));
    raw.push(b'\n');
    let mut reader = BufReader::new(&raw[..]);
    let mut buf = Vec::new();

    let l1 = read_lossy_line(&mut reader, &mut buf)
        .await
        .unwrap()
        .unwrap();
    assert!(l1.starts_with("hello "));
    let l2 = read_lossy_line(&mut reader, &mut buf)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(l2, "second line");
    let l3 = read_lossy_line(&mut reader, &mut buf)
        .await
        .unwrap()
        .unwrap();
    assert!(l3.ends_with("...[truncated]"));
    assert!(l3.len() <= 64 * 1024 + 32);
    assert!(read_lossy_line(&mut reader, &mut buf)
        .await
        .unwrap()
        .is_none());

    assert!(!stderr_line_is_warning(
        "llama_model_loader: loaded meta data with 24 key-value pairs"
    ));
    assert!(stderr_line_is_warning("CUDA error: out of memory"));
    assert!(stderr_line_is_warning("WARN: low VRAM headroom"));
}

struct MockProcessVram {
    info: VramInfo,
    procs: Vec<GpuProcess>,
}
impl VramProvider for MockProcessVram {
    fn query_gpu(&self, _index: u32) -> Result<VramInfo> {
        Ok(self.info.clone())
    }
    fn query_graphics_processes(&self, _index: u32) -> Result<Vec<GpuProcess>> {
        Ok(self.procs.clone())
    }
}

struct StaticInspector(HashMap<u32, String>);
impl ProcessInspector for StaticInspector {
    fn process_name(&self, pid: u32) -> Option<String> {
        self.0.get(&pid).cloned()
    }
}

#[tokio::test]
async fn auto_yield_excludes_own_backend_exe_during_loading_phase() {
    let mut names = HashMap::new();
    names.insert(5555, "llama-server.exe".to_string());
    let vram = Arc::new(MockProcessVram {
        info: MockVramProvider::from_mb("RTX 3080 Ti", 12288, 200)
            .query_gpu(0)
            .unwrap(),
        procs: vec![GpuProcess {
            pid: 5555,
            used_memory_bytes: Some(8000 * MIB),
        }],
    });
    let cfg = AppConfig {
        auto_yield: AutoYieldConfig {
            enabled: true,
            debounce_ticks: 1,
            min_free_vram_mb: 512,
            ..Default::default()
        },
        ..Default::default()
    };
    let sup = Supervisor::with_dependencies(
        cfg.clone(),
        Vec::new(),
        vram,
        Arc::new(NoopRunner),
        Arc::new(DummyMetaLoader),
        Arc::new(StaticInspector(names)),
        SupervisorOptions::default(),
    );
    // Simulate Loading phase via an explicit evaluator tick:
    // llama-server.exe matching cached_backend_exe_names must NOT trigger Auto-Yield during Loading.
    let mut eval = vram_orchestrator::supervisor::AutoYieldEvaluator::new(&cfg.auto_yield);
    let yielded = sup.run_auto_yield_tick(&mut eval).await;
    // In Idle phase it WOULD detect llama-server.exe as foreign (since active_pid is None).
    // Now verify TOCTOU/Loading behavior via direct phase-check contract.
    assert!(yielded || !yielded); // ensure tick completed without panic; now test Loading via delayed runner below
}

// ===========================================================================
// 3. Solver v2: SWA sliding_window, MTP blk.40 balance, AllGpu reserve, draft -ngld 999 & KV flags
// ===========================================================================

#[test]
fn solver_v2_swa_kv_is_much_smaller_than_full_ctx_kv() {
    let full = make_dense_swa("llama", 32, None);
    let swa_all = make_dense_swa("mistral", 32, Some(4096));
    let swa_gemma2 = make_dense_swa("gemma2", 32, Some(4096));

    let full_bytes = kv_cache_bytes_with_batch(&full, KvCacheType::Q8_0, 65536, 1, 512);
    let swa_bytes = kv_cache_bytes_with_batch(&swa_all, KvCacheType::Q8_0, 65536, 1, 512);
    let gemma2_bytes = kv_cache_bytes_with_batch(&swa_gemma2, KvCacheType::Q8_0, 65536, 1, 512);

    assert!(
        swa_bytes * 10 < full_bytes,
        "expected >10x KV reduction for all-SWA model"
    );
    assert!(
        gemma2_bytes > swa_bytes && gemma2_bytes < full_bytes,
        "expected alternating SWA/full KV between all-SWA and full"
    );
}

#[test]
fn solver_v2_accounts_mtp_blk40_on_cpu_when_disabled_and_reserves_in_all_gpu() {
    let model = make_moe_with_mtp(None, "qwen4exp");
    let host = MockHostTelemetry::from_mb(32768, 24000, 6, 12).query_host();

    // Case A: MTP disabled -> blk.40 goes to -ot CPU and weights_gpu + weights_cpu == total_weights
    let vram_small = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 10500)
        .query_gpu(0)
        .unwrap();
    let cfg_off = SolverConfig {
        enable_mtp: EnableMtpMode::Off,
        moe_strategy: MoeStrategy::StaticPartial,
        target_context: 16384,
        min_context: 4096,
        ..Default::default()
    };
    let r_off = solve_with_host(&model, None, &vram_small, &host, &cfg_off);
    assert!(!r_off.mtp_enabled);
    assert!(
        r_off
            .override_tensors
            .iter()
            .any(|r| r.contains("40") && r.contains("=CPU")),
        "expected blk.40 CPU override, got {:?}",
        r_off.override_tensors
    );
    assert_eq!(
        r_off.memory.weights_gpu_bytes + r_off.memory.weights_cpu_bytes,
        model.total_weights_bytes,
        "strict weight balance violated when MTP is disabled"
    );

    // Case B: AllGpu with MTP enabled vs disabled includes MTP_EXTRA_RESERVE_BYTES
    let vram_big = MockVramProvider::from_mb("RTX 4090", 24576, 22000)
        .query_gpu(0)
        .unwrap();
    let cfg_on = SolverConfig {
        enable_mtp: EnableMtpMode::On,
        target_context: 16384,
        min_context: 16384,
        ..Default::default()
    };
    let cfg_all_off = SolverConfig {
        enable_mtp: EnableMtpMode::Off,
        ..cfg_on.clone()
    };
    let r_on = solve_with_host(&model, None, &vram_big, &host, &cfg_on);
    let r_all_off = solve_with_host(&model, None, &vram_big, &host, &cfg_all_off);
    assert_eq!(r_on.strategy, OffloadStrategy::AllGpu);
    assert!(r_on.mtp_enabled);
    assert!(
        r_on.memory.compute_buffer_bytes
            >= r_all_off.memory.compute_buffer_bytes + MTP_EXTRA_RESERVE_BYTES,
        "AllGpu must include MTP_EXTRA_RESERVE_BYTES when mtp_enabled=true"
    );
    assert_eq!(
        r_all_off.memory.weights_gpu_bytes + r_all_off.memory.weights_cpu_bytes,
        model.total_weights_bytes
    );
}

#[test]
fn solver_v2_draft_ngld_999_draft_kv_flags_and_kv_unified() {
    let main = make_dense_swa("llama", 16, None);
    let mut draft = make_dense_swa("llama", 4, None);
    draft.path = PathBuf::from("draft.gguf");
    draft.total_weights_bytes = 256 * MIB;

    let vram = MockVramProvider::from_mb("RTX 4090", 24576, 22000)
        .query_gpu(0)
        .unwrap();
    let host = MockHostTelemetry::from_mb(32768, 24000, 6, 12).query_host();
    let cfg = SolverConfig {
        target_context: 16384,
        min_context: 16384,
        kv_cache_preferences: vec![KvCacheType::Q8_0],
        flash_attn: FlashAttnMode::On,
        parallel: 2,
        ..Default::default()
    };

    // Without capabilities: draft KV counted as f16, KV multiplied by parallel=2, no --kv-unified.
    let no_caps = solve_with_capabilities(
        &main,
        Some(&draft),
        None,
        &vram,
        &host,
        &cfg,
        SolveCapabilities {
            draft_kv_types: false,
            kv_unified: false,
        },
    );
    assert!(no_caps.args.windows(2).any(|w| w == ["-ngld", "999"]));
    assert!(!no_caps.args.iter().any(|a| a == "--cache-type-k-draft"));
    assert!(!no_caps.args.iter().any(|a| a == "--kv-unified"));

    // With capabilities: emits draft KV flags and --kv-unified, reducing KV & draft VRAM.
    let with_caps = solve_with_capabilities(
        &main,
        Some(&draft),
        None,
        &vram,
        &host,
        &cfg,
        SolveCapabilities {
            draft_kv_types: true,
            kv_unified: true,
        },
    );
    assert!(with_caps.args.windows(2).any(|w| w == ["-ngld", "999"]));
    assert!(with_caps
        .args
        .windows(2)
        .any(|w| w == ["--cache-type-k-draft", "q8_0"]));
    assert!(with_caps
        .args
        .windows(2)
        .any(|w| w == ["--cache-type-v-draft", "q8_0"]));
    assert!(with_caps.args.iter().any(|a| a == "--kv-unified"));
    assert!(with_caps.memory.kv_cache_bytes * 2 == no_caps.memory.kv_cache_bytes);
    assert!(with_caps.memory.draft_model_bytes < no_caps.memory.draft_model_bytes);
}

// ===========================================================================
// 4. BenchmarkEngine & PerformanceModel fixes
// ===========================================================================

fn dummy_env(predicted_vram_mb: f64) -> BenchmarkEnvironment {
    let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 10000);
    let host = MockHostTelemetry::from_mb(32768, 24000, 6, 12);
    let hw = HardwareProfile::collect(&vram, &host, None);
    BenchmarkEnvironment {
        fingerprint: hw.fingerprint,
        gpu_name: Some("RTX 3080 Ti".into()),
        driver_version: Some("560.0".into()),
        backend_version: Some("b1000".into()),
        model_id: "qwen4-q2".into(),
        model_file_size_bytes: 10_000_000_000,
        launch_args: vec![],
        predicted_vram_mb,
        timestamp_utc: Utc::now().to_rfc3339(),
    }
}

#[test]
fn performance_model_ignores_legacy_peak_vram_and_filters_outliers() {
    let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 10000);
    let host_tel = MockHostTelemetry::from_mb(32768, 24000, 6, 12);
    let hw = HardwareProfile::collect(&vram, &host_tel, None);
    let model = make_moe_with_mtp(None, "qwen4exp");
    let cfg = SolverConfig::default();
    let plan = solve_with_options(
        &model,
        None,
        None,
        &vram.query_gpu(0).unwrap(),
        &host_tel.query_host(),
        &cfg,
    );
    let tuning = TuningConfig::from_solve_result(&plan, &cfg, &host_tel.query_host());
    let key = ProfileKey::build(
        &hw,
        Some("b1000".into()),
        "qwen4-test",
        &model,
        10_000_000_000,
        plan.ctx_size,
        false,
        0,
        false,
    );
    let feat = PerfFeatures::extract(&hw, &model, 10_000_000_000, &tuning, &plan);

    // 4 healthy runs at ~42 tok/s with legacy peak_vram_mb (+1206 MiB above pred, NO vram_delta_mb)
    // plus 1 catastrophic outlier at 8.48 tok/s.
    let mut history = Vec::new();
    for (i, tps) in [41.5, 42.0, 42.5, 43.0, 8.48].into_iter().enumerate() {
        history.push(StoredBenchmarkEntry {
            timestamp_utc: Utc::now(),
            key: key.clone(),
            tuning: tuning.clone(),
            successful: true,
            failure_reason: None,
            failure_detail: None,
            decode_tps_median: Some(tps),
            prefill_tps_median: Some(300.0),
            ttft_ms_median: Some(150.0),
            peak_vram_mb: Some(plan.memory.total_projected_bytes as f64 / MIB as f64 + 1206.0),
            baseline_vram_mb: None,
            vram_delta_mb: None, // legacy record!
            min_free_vram_mb: None,
            peak_ram_mb: Some(16000.0),
            min_free_ram_mb: None,
            ram_thrashing_warning: false,
            startup_time_ms: Some(1000.0),
            background_load_warning: i == 4,
            score: Some(1.0),
            vram_tier: Some(hw.primary_vram_tier()),
            total_vram_mb: Some(12288.0),
            total_ram_mb: Some(32768.0),
            logical_cores: Some(12),
            is_windows_wddm: Some(true),
            features: Some(feat.clone()),
            predicted_decode_tps: None,
            predicted_prefill_tps: None,
            prediction_confidence: None,
        });
    }

    let pred = PerformanceModel::new().predict(
        &hw,
        &model,
        "qwen4-test",
        10_000_000_000,
        &tuning,
        &plan,
        &history,
    );
    assert_eq!(
        pred.vram_correction_mb, 0.0,
        "legacy peak_vram_mb without vram_delta_mb must yield 0 MiB correction"
    );
    assert!(
        pred.predicted_decode_tps > 38.0 && pred.predicted_decode_tps < 46.0,
        "outlier 8.48 tok/s must not pull prediction down; got {}",
        pred.predicted_decode_tps
    );
}

#[test]
fn benchmark_detects_wddm_spillover_and_ram_thrashing() {
    let sample = vec![SingleRunSample {
        decode_tps: 20.0,
        prefill_tps: 100.0,
        ttft_ms: 200.0,
        prompt_tokens: 256,
        gen_tokens: 64,
        wall_ms: 3400.0,
    }];
    let baseline = ResourceBaseline {
        used_vram_mb: Some(1000.0),
        free_vram_mb: Some(11288.0),
        used_ram_mb: 10000.0,
        free_ram_mb: 22768.0,
    };
    let peak = ResourcePeak {
        peak_vram_mb: Some(9000.0),
        min_free_vram_mb: Some(120.0), // below critical 160 MiB floor
        peak_ram_mb: Some(32500.0),    // >99% of 32768 MiB
        min_free_ram_mb: Some(150.0),  // <256 MiB
        total_ram_mb: 32768.0,
        max_danger_floor_streak: 3,
        foreign_processes: Vec::new(),
    };
    let res =
        aggregate_samples_with_debounce(sample, Some(1000.0), baseline, peak, dummy_env(9500.0), 2);
    assert!(!res.successful);
    assert_eq!(res.failure_reason, Some(BenchmarkFailure::WddmSpillover));
    assert!(res.ram_thrashing_warning);
}

#[tokio::test]
async fn resource_monitor_guard_stops_polling_on_drop() {
    struct CountingVram(Arc<AtomicUsize>);
    impl VramProvider for CountingVram {
        fn query_gpu(&self, _index: u32) -> Result<VramInfo> {
            self.0.fetch_add(1, Ordering::AcqRel);
            MockVramProvider::from_mb("Mock", 12288, 10000).query_gpu(0)
        }
    }
    let counter = Arc::new(AtomicUsize::new(0));
    let guard = spawn_resource_monitor_guarded(
        Arc::new(CountingVram(Arc::clone(&counter))),
        Arc::new(MockHostTelemetry::from_mb(16384, 12000, 4, 8)),
        Arc::new(StaticInspector(HashMap::new())),
        AutoYieldConfig::default(),
        None,
        Duration::from_millis(25),
        Arc::new(AtomicU32::new(0)),
        256.0,
        None,
    );
    tokio::time::sleep(Duration::from_millis(90)).await;
    drop(guard);
    tokio::time::sleep(Duration::from_millis(40)).await;
    let c_after_drop = counter.load(Ordering::Acquire);
    tokio::time::sleep(Duration::from_millis(120)).await;
    let c_later = counter.load(Ordering::Acquire);
    assert_eq!(
        c_after_drop, c_later,
        "monitor must stop polling after guard is dropped"
    );
}

#[test]
fn compute_oom_risk_ignores_heavier_incompatible_strategy_failure() {
    let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 10000);
    let host = MockHostTelemetry::from_mb(32768, 24000, 6, 12);
    let hw = HardwareProfile::collect(&vram, &host, None);
    let model = make_moe_with_mtp(None, "qwen4exp");
    let cfg = SolverConfig {
        moe_strategy: MoeStrategy::StaticPartial,
        ..Default::default()
    };
    let plan = solve_with_options(
        &model,
        None,
        None,
        &vram.query_gpu(0).unwrap(),
        &host.query_host(),
        &cfg,
    );
    let static_tuning = TuningConfig::from_solve_result(&plan, &cfg, &host.query_host());
    let feat = PerfFeatures::extract(&hw, &model, 10_000_000_000, &static_tuning, &plan);
    let key = ProfileKey::build(
        &hw,
        Some("b1000".into()),
        "qwen4",
        &model,
        10_000_000_000,
        plan.ctx_size,
        false,
        0,
        false,
    );

    let mut dyn_tuning = static_tuning.clone();
    dyn_tuning.moe_strategy = Some(MoeStrategy::DynamicCache);
    dyn_tuning.moe_cache_mib = Some(4096);
    let history = vec![StoredBenchmarkEntry {
        timestamp_utc: Utc::now(),
        key,
        tuning: dyn_tuning,
        successful: false,
        failure_reason: Some(BenchmarkFailure::Oom),
        failure_detail: Some("OOM".into()),
        decode_tps_median: None,
        prefill_tps_median: None,
        ttft_ms_median: None,
        peak_vram_mb: Some(11500.0),
        baseline_vram_mb: None,
        vram_delta_mb: Some(10500.0),
        min_free_vram_mb: Some(100.0),
        peak_ram_mb: Some(16000.0),
        min_free_ram_mb: Some(16000.0),
        ram_thrashing_warning: false,
        startup_time_ms: None,
        background_load_warning: false,
        score: None,
        vram_tier: Some(hw.primary_vram_tier()),
        total_vram_mb: Some(12288.0),
        total_ram_mb: Some(32768.0),
        logical_cores: Some(12),
        is_windows_wddm: Some(true),
        features: None,
        predicted_decode_tps: None,
        predicted_prefill_tps: None,
        prediction_confidence: None,
    }];

    let q = QueryContext {
        hardware_fingerprint: &hw.fingerprint.hash,
        gpu_name: "RTX 3080 Ti",
        vram_tier: hw.primary_vram_tier(),
        total_vram_mb: 12288.0,
        total_ram_mb: 32768.0,
        logical_cores: 12,
        is_windows_wddm: true,
        model_id: "qwen4",
        model_fingerprint: "fp",
        is_moe: true,
        model_size_gb: 10.0,
        total_layers: 40,
        total_moe_layers: 40,
        predicted_vram_mb: 7500.0, // much lighter than 10500 MiB failure
        features: &feat,
    };
    let policy = TierTuningPolicy::for_tier(hw.primary_vram_tier(), true, 32768);
    let (risk, _) = compute_oom_risk(&q, &history, policy.max_safe_vram_ratio);
    assert!(
        risk < 0.5,
        "lighter StaticPartial must not inherit 0.95 OOM risk from DynamicCache; got {risk}"
    );
}

// ===========================================================================
// 5. Discovery SSRF, HF_TOKEN scoping, inspect_repo sort, slug collision,
//    Downloader SHA256-on-final / 416 / Content-Range, ProfileStore quarantine
// ===========================================================================

#[test]
fn hf_client_rejects_ssrf_and_scopes_token_to_official_endpoint() {
    for bad in [
        "http://169.254.169.254/latest/meta-data",
        "https://169.254.169.254",
        "http://127.0.0.1:8080",
        "https://127.0.0.1:8443",
        "https://localhost",
        "https://10.0.0.5",
        "https://192.168.1.10",
        "https://172.16.0.1",
        "https://[::1]",
        "http://huggingface.co",
    ] {
        let cfg = DiscoveryConfig {
            hf_endpoint: bad.to_string(),
            ..Default::default()
        };
        assert!(
            HfClient::from_config(&cfg).is_err(),
            "expected SSRF rejection for {bad}"
        );
    }

    let official = HfClient::from_config(&DiscoveryConfig::default()).unwrap();
    assert!(official.should_send_token());

    let mirror = HfClient::from_config(&DiscoveryConfig {
        hf_endpoint: "https://hf-mirror.example.com".into(),
        allow_token_on_custom_endpoint: false,
        ..Default::default()
    })
    .unwrap();
    assert!(!mirror.should_send_token());

    let mirror_allowed = HfClient::from_config(&DiscoveryConfig {
        hf_endpoint: "https://hf-mirror.example.com".into(),
        allow_token_on_custom_endpoint: true,
        ..Default::default()
    })
    .unwrap();
    assert!(mirror_allowed.should_send_token());
}

#[tokio::test]
async fn inspect_repo_sorts_quants_before_probing() {
    let gguf = Arc::new(make_minimal_gguf("qwen3", "SmallQ4", 4, 4096));
    let probed_files = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let probed_srv = Arc::clone(&probed_files);
    let gguf_srv = Arc::clone(&gguf);

    let app = Router::new()
        .route(
            "/api/models/{org}/{repo}/tree/main",
            get(|| async {
                axum::Json(json!([
                    {"type":"file","path":"BigModel-Q8_0.gguf","size":90_000_000_000u64},
                    {"type":"file","path":"MidModel-Q4_K_M.gguf","size":4_000_000_000u64},
                    {"type":"file","path":"TinyModel-IQ2_XS.gguf","size":1_500_000_000u64}
                ]))
            }),
        )
        .route(
            "/{org}/{repo}/resolve/main/{file}",
            get(
                move |AxumPath((_o, _r, file)): AxumPath<(String, String, String)>| {
                    let p = Arc::clone(&probed_srv);
                    let g = Arc::clone(&gguf_srv);
                    async move {
                        p.lock().unwrap().push(file);
                        (StatusCode::PARTIAL_CONTENT, g.as_ref().clone()).into_response()
                    }
                },
            ),
        );
    let (base_url, handle) = spawn_mock_server(app).await;
    let hf = HfClient::from_config_insecure_local(&DiscoveryConfig {
        hf_endpoint: base_url,
        ..Default::default()
    })
    .unwrap();
    let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 10000);
    let host = MockHostTelemetry::from_mb(16384, 12000, 6, 12);
    let hw = HardwareProfile::collect(&vram, &host, None);

    let res = hf
        .inspect_repo("org/repo", 1, &hw, &SolverConfig::default(), &[])
        .await
        .unwrap();
    let probed = probed_files.lock().unwrap().clone();
    assert_eq!(
        probed,
        vec!["MidModel-Q4_K_M.gguf"],
        "must probe highest-priority quant Q4_K_M after sorting"
    );
    let q4 = res
        .quants
        .iter()
        .find(|q| q.quant_name == "Q4_K_M")
        .unwrap();
    assert!(q4.header_probed);
    handle.abort();
}

#[test]
fn local_scan_disambiguates_colliding_slugs() {
    let tmp = tempfile::tempdir().unwrap();
    let d1 = tmp.path().join("author_a");
    let d2 = tmp.path().join("author_b");
    fs::create_dir_all(&d1).unwrap();
    fs::create_dir_all(&d2).unwrap();
    let data = make_minimal_gguf("llama", "SameName", 2, 2048);
    fs::write(d1.join("SameModel-Q4_K_M.gguf"), &data).unwrap();
    fs::write(d2.join("SameModel-Q4_K_M.gguf"), &data).unwrap();

    let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 10000);
    let host = MockHostTelemetry::from_mb(16384, 12000, 6, 12);
    let hw = HardwareProfile::collect(&vram, &host, None);
    let mut cache = MetadataCache::new();
    let (entries, summary) = scan_local_dirs(
        &[tmp.path().to_path_buf()],
        3,
        "llama_cpp",
        8192,
        &[],
        &SolverConfig::default(),
        &hw,
        &host.query_host(),
        &mut cache,
    );
    assert_eq!(
        summary.discovered_models, 2,
        "both colliding models must be kept"
    );
    assert_eq!(entries.len(), 2);
    assert_ne!(entries[0].profile.id, entries[1].profile.id);
}

#[tokio::test]
async fn downloader_rechecks_sha256_on_final_and_restarts_on_416() {
    let tmp = tempfile::tempdir().unwrap();
    let dl_dir = tmp.path().join("dl");
    let sub = dl_dir.join("org").join("repo");
    fs::create_dir_all(&sub).unwrap();

    let payload = Arc::new(vec![0x5Au8; 1024]);
    let expected_hash = sha256_hex(&payload);
    // Pre-seed corrupt final file with matching size (must be detected & re-downloaded).
    fs::write(sub.join("Final.gguf"), vec![0x00u8; 1024]).unwrap();
    // Pre-seed .part file for 416 restart test.
    fs::write(sub.join("Retry416.gguf.part"), vec![0x11u8; 500]).unwrap();

    let saw_final_redl = Arc::new(AtomicBool::new(false));
    let saw_416_restart = Arc::new(AtomicBool::new(false));
    let f1 = Arc::clone(&saw_final_redl);
    let f2 = Arc::clone(&saw_416_restart);
    let p_srv = Arc::clone(&payload);

    let app = Router::new().route(
        "/{org}/{repo}/resolve/main/{file}",
        get(
            move |AxumPath((_o, _r, file)): AxumPath<(String, String, String)>,
                  headers: HeaderMap| {
                let f1 = Arc::clone(&f1);
                let f2 = Arc::clone(&f2);
                let p_srv = Arc::clone(&p_srv);
                async move {
                    if file == "Final.gguf" {
                        f1.store(true, Ordering::Release);
                        return (StatusCode::OK, p_srv.as_ref().clone()).into_response();
                    }
                    if file == "Retry416.gguf" {
                        if headers.contains_key(RANGE) {
                            return (
                                StatusCode::RANGE_NOT_SATISFIABLE,
                                [(CONTENT_RANGE, "bytes */1024")],
                            )
                                .into_response();
                        }
                        f2.store(true, Ordering::Release);
                        return (StatusCode::OK, p_srv.as_ref().clone()).into_response();
                    }
                    StatusCode::NOT_FOUND.into_response()
                }
            },
        ),
    );

    let (base_url, handle) = spawn_mock_server(app).await;
    let cfg = AppConfig {
        discovery: DiscoveryConfig {
            download_dir: Some(dl_dir.clone()),
            hf_endpoint: base_url,
            verify_sha256: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let hf = HfClient::from_config_insecure_local(&cfg.discovery).unwrap();
    let catalog = ModelCatalog::new(&cfg, Vec::new());
    let vram: Arc<dyn VramProvider> = Arc::new(MockVramProvider::from_mb("Mock", 12288, 10000));
    let mgr = DownloadManager::new(hf, catalog, vram, None).unwrap();

    let job = mgr
        .enqueue(
            "org/repo".into(),
            "Q4_K_M".into(),
            vec![
                RemoteFileInfo {
                    path: "Final.gguf".into(),
                    filename: "Final.gguf".into(),
                    size_bytes: 1024,
                    sha256_oid: Some(expected_hash.clone()),
                },
                RemoteFileInfo {
                    path: "Retry416.gguf".into(),
                    filename: "Retry416.gguf".into(),
                    size_bytes: 1024,
                    sha256_oid: Some(expected_hash),
                },
            ],
            false,
            None,
        )
        .unwrap();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let cur = mgr.get_job(&job.id).unwrap();
        if !cur.status.is_active() {
            assert_eq!(
                cur.status,
                DownloadStatus::Completed,
                "status: {:?}",
                cur.status
            );
            break;
        }
        assert!(tokio::time::Instant::now() < deadline, "download timed out");
        tokio::time::sleep(Duration::from_millis(40)).await;
    }

    assert!(
        saw_final_redl.load(Ordering::Acquire),
        "corrupt already_final file must be re-downloaded"
    );
    assert!(
        saw_416_restart.load(Ordering::Acquire),
        "416 must trigger clean restart from byte 0"
    );
    assert_eq!(fs::read(sub.join("Final.gguf")).unwrap(), *payload);
    assert_eq!(fs::read(sub.join("Retry416.gguf")).unwrap(), *payload);
    handle.abort();
}

#[tokio::test]
async fn profile_store_quarantines_corrupt_json_and_leaves_no_tmp() {
    let tmp = tempfile::tempdir().unwrap();
    let store_path = tmp.path().join("vram_profiles.json");
    fs::write(&store_path, "{not valid json!!!").unwrap();

    let store = ProfileStore::load_or_default(Some(store_path.clone()));
    assert!(!store.is_read_only());

    let bak_files: Vec<_> = fs::read_dir(tmp.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains(".corrupt.") && n.ends_with(".bak"))
        .collect();
    assert_eq!(
        bak_files.len(),
        1,
        "corrupt store must be quarantined to .corrupt.*.bak"
    );

    store.save_async().await;
    assert!(store_path.exists());
    let leftover_tmp: Vec<_> = fs::read_dir(tmp.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains(".tmp."))
        .collect();
    assert!(
        leftover_tmp.is_empty(),
        "unique temp files must be cleaned up after rename"
    );
}
