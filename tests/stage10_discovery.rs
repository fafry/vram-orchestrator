use std::collections::BTreeMap;
use std::fs;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::body::Body;
use axum::extract::{ConnectInfo, Path as AxumPath, Query};
use axum::http::header::{AUTHORIZATION, CONTENT_RANGE, CONTENT_TYPE, RANGE};
use axum::http::{HeaderMap, Request, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::net::TcpListener;
use tower::ServiceExt;

use vram_orchestrator::config::{
    AppConfig, DiscoveryConfig, ModelProfile, ServerConfig, SolverConfig,
};
use vram_orchestrator::discovery::{
    curated_recommendations, resolve_safe_target_path, sanitize_filename, scan_local_dirs,
    DownloadManager, DownloadStatus, FitVerdict, HfClient, MetadataCache, ModelCatalog,
    ModelSource, RemoteFileInfo,
};
use vram_orchestrator::gguf::{is_header_truncated, parse_gguf_header_from_reader};
use vram_orchestrator::hardware::{HardwareProfile, VramTier};
use vram_orchestrator::host::MockHostTelemetry;
use vram_orchestrator::proxy::{build_router, ProxyState};
use vram_orchestrator::supervisor::{
    BackendLaunchSpec, BackendRunner, ProcessInspector, RunningBackend, Supervisor,
    SupervisorError, SupervisorOptions,
};
use vram_orchestrator::vram::{MockVramProvider, VramProvider};

// ---------------------------------------------------------------------------
// Minimal GGUF v3 builder for deterministic tests
// ---------------------------------------------------------------------------

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    write_str(buf, k);
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_str(buf, v);
}

fn write_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    write_str(buf, k);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_tensor_info(buf: &mut Vec<u8>, name: &str, dims: &[u64], ggml_type: u32, off: u64) {
    write_str(buf, name);
    buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for d in dims {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    buf.extend_from_slice(&ggml_type.to_le_bytes());
    buf.extend_from_slice(&off.to_le_bytes());
}

fn build_minimal_gguf(arch: &str, name: &str, blocks: u32, trailing_pad: usize) -> Vec<u8> {
    let mut kv = Vec::new();
    write_kv_str(&mut kv, "general.architecture", arch);
    write_kv_str(&mut kv, "general.name", name);
    write_kv_u32(&mut kv, &format!("{arch}.block_count"), blocks);
    write_kv_u32(&mut kv, &format!("{arch}.context_length"), 32768);
    write_kv_u32(&mut kv, &format!("{arch}.embedding_length"), 1024);
    write_kv_u32(&mut kv, &format!("{arch}.attention.head_count"), 8);
    write_kv_u32(&mut kv, &format!("{arch}.attention.head_count_kv"), 2);

    let mut tensors = Vec::new();
    write_tensor_info(&mut tensors, "token_embd.weight", &[1024, 1024], 8, 0);
    for i in 0..blocks.min(4) {
        write_tensor_info(
            &mut tensors,
            &format!("blk.{i}.attn_q.weight"),
            &[1024, 1024],
            12,
            0,
        );
    }
    let tensor_count = 1 + blocks.min(4) as u64;

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&tensor_count.to_le_bytes());
    out.extend_from_slice(&7u64.to_le_bytes());
    out.extend_from_slice(&kv);
    out.extend_from_slice(&tensors);
    out.resize(out.len() + trailing_pad, 0xAB);
    out
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    let dig = h.finalize();
    let mut s = String::with_capacity(64);
    for b in dig {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

struct DummyInspector;
impl ProcessInspector for DummyInspector {
    fn process_name(&self, _pid: u32) -> Option<String> {
        None
    }
}

struct DummyRunner;
#[async_trait]
impl BackendRunner for DummyRunner {
    async fn start(
        &self,
        _spec: &BackendLaunchSpec,
    ) -> anyhow::Result<Box<dyn RunningBackend>, SupervisorError> {
        Err(SupervisorError::BackendStartFailed {
            model_id: "dummy".into(),
            reason: "unused in discovery tests".into(),
        })
    }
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

async fn spawn_mock_server(app: Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), handle)
}

// ---------------------------------------------------------------------------
// 1. Local scanner tests
// ---------------------------------------------------------------------------

#[test]
fn local_scanner_groups_shards_detects_incomplete_attaches_mmproj_and_caches() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();

    // Complete split model (case-insensitive) + single mmproj in subfolder
    let split_dir = root.join("qwen-split");
    fs::create_dir_all(&split_dir).unwrap();
    let s1 = build_minimal_gguf("qwen3", "Qwen3-Split", 4, 256);
    let s2 = build_minimal_gguf("qwen3", "Qwen3-Split", 2, 128);
    let mmproj = build_minimal_gguf("clip", "mmproj-qwen3", 1, 64);
    fs::write(
        split_dir.join("Qwen3-Split-Q4_K_M-00001-OF-00002.GGUF"),
        &s1,
    )
    .unwrap();
    fs::write(
        split_dir.join("Qwen3-Split-Q4_K_M-00002-of-00002.gguf"),
        &s2,
    )
    .unwrap();
    fs::write(split_dir.join("mmproj-Qwen3-f16.gguf"), &mmproj).unwrap();
    fs::write(split_dir.join("imatrix.gguf"), b"ignored").unwrap();
    fs::write(split_dir.join("temp.gguf.part"), b"partial").unwrap();
    fs::write(split_dir.join(".hidden.gguf"), b"hidden").unwrap();

    // Incomplete split model (missing shard 2)
    let inc_dir = root.join("incomplete");
    fs::create_dir_all(&inc_dir).unwrap();
    fs::write(inc_dir.join("Missing-Model-00001-of-00002.gguf"), &s1).unwrap();

    // Two models + two mmprojs sharing a directory -> longest prefix match
    let shared_dir = root.join("shared");
    fs::create_dir_all(&shared_dir).unwrap();
    let alpha_path = shared_dir.join("alpha-vision-q4.gguf");
    let beta_path = shared_dir.join("beta-vision-q4.gguf");
    fs::write(&alpha_path, &s1).unwrap();
    fs::write(&beta_path, &s1).unwrap();
    fs::write(shared_dir.join("mmproj-alpha-vision.gguf"), &mmproj).unwrap();
    fs::write(shared_dir.join("mmproj-beta-vision.gguf"), &mmproj).unwrap();

    // Manual config model overriding alpha by canonical path (under a custom ID)
    let config_models = vec![ModelProfile {
        id: "manual-alpha".into(),
        path: alpha_path.clone(),
        backend: Some("llama_cpp".into()),
        draft_path: None,
        mmproj_path: None,
        mmproj_offload_cpu: false,
        target_context: Some(8192),
        min_context: None,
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

    let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 10240);
    let host = MockHostTelemetry::from_mb(16384, 12000, 6, 12);
    let hw = HardwareProfile::collect(&vram, &host, None);
    let host_info = vram_orchestrator::host::HostTelemetry::query_host(&host);
    let solver_cfg = SolverConfig::default();

    let mut cache = MetadataCache::new();
    let (entries, summary) = scan_local_dirs(
        &[root.to_path_buf()],
        3,
        "llama_cpp",
        16384,
        &config_models,
        &solver_cfg,
        &hw,
        &host_info,
        &mut cache,
    );

    assert_eq!(summary.config_models, 1);
    assert_eq!(summary.incomplete_models, 1);
    assert_eq!(summary.parsed_count, 3, "manual-alpha + qwen-split + beta");
    assert_eq!(summary.cache_hits, 0);

    // Config model wins on canonical path (alpha-vision-q4 is not duplicated).
    assert!(entries
        .iter()
        .any(|e| e.profile.id == "manual-alpha" && e.source == ModelSource::Config));
    assert!(!entries.iter().any(|e| e.profile.id == "alpha-vision-q4"));

    // Split model grouped and mmproj attached.
    let split = entries
        .iter()
        .find(|e| e.profile.id == "qwen3-split-q4_k_m")
        .expect("split model slug");
    assert_eq!(split.source, ModelSource::Discovered);
    assert_eq!(split.shards.len(), 2);
    assert!(split.complete);
    assert_eq!(split.total_bytes, (s1.len() + s2.len()) as u64);
    assert!(split.mmproj_path.is_some());
    assert_eq!(split.fit_verdict, Some(FitVerdict::AllGpu));

    // Incomplete split flagged properly.
    let inc = entries
        .iter()
        .find(|e| e.profile.id == "missing-model")
        .expect("incomplete model slug");
    assert!(!inc.complete);
    assert_eq!(inc.missing_shards, vec![2]);

    // Prefix-matched mmproj for beta.
    let beta = entries
        .iter()
        .find(|e| e.profile.id == "beta-vision-q4")
        .expect("beta model slug");
    assert!(beta
        .mmproj_path
        .as_ref()
        .unwrap()
        .file_name()
        .unwrap()
        .to_string_lossy()
        .contains("beta"));

    // Second scan hits mtime/size cache without re-parsing GGUF files.
    let (_entries2, summary2) = scan_local_dirs(
        &[root.to_path_buf()],
        3,
        "llama_cpp",
        16384,
        &config_models,
        &solver_cfg,
        &hw,
        &host_info,
        &mut cache,
    );
    assert_eq!(summary2.cache_hits, 3);
    assert_eq!(summary2.parsed_count, 0);
}

#[test]
fn gguf_reader_reports_header_truncated_for_short_cursor() {
    let gguf = build_minimal_gguf("llama", "ShortTest", 2, 0);
    let short = gguf[..24].to_vec();
    let mut cursor = std::io::Cursor::new(short);
    let err = parse_gguf_header_from_reader(&mut cursor, gguf.len() as u64, 1, 0).unwrap_err();
    assert!(
        is_header_truncated(&err),
        "expected HeaderTruncated, got: {err:#}"
    );

    let mut full_cursor = std::io::Cursor::new(gguf.clone());
    let parsed = parse_gguf_header_from_reader(&mut full_cursor, gguf.len() as u64, 1, 0).unwrap();
    assert_eq!(parsed.architecture, "llama");
    assert_eq!(parsed.block_count, 2);
}

// ---------------------------------------------------------------------------
// 2. Remote HF Range parsing & fallback tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn hf_client_reads_remote_gguf_via_range_and_falls_back_when_unavailable() {
    let gguf_bytes = Arc::new(build_minimal_gguf("qwen3", "MockRemote-Q4", 4, 4096));
    let range_hits = Arc::new(AtomicUsize::new(0));
    let auth_seen = Arc::new(Mutex::new(None::<String>));

    let gguf_for_srv = Arc::clone(&gguf_bytes);
    let range_hits_srv = Arc::clone(&range_hits);
    let auth_seen_srv = Arc::clone(&auth_seen);
    let size = gguf_bytes.len();
    let oid = sha256_hex(&gguf_bytes);
    let oid_srv = oid.clone();

    let app = Router::new()
        .route(
            "/api/models",
            get(
                move |headers: HeaderMap, Query(q): Query<BTreeMap<String, String>>| {
                    let auth_seen_srv = Arc::clone(&auth_seen_srv);
                    async move {
                        if let Some(a) = headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok()) {
                            *auth_seen_srv.lock().unwrap() = Some(a.to_string());
                        }
                        assert_eq!(q.get("filter").map(String::as_str), Some("gguf"));
                        Json(json!([
                            {
                                "id": "mockorg/mockmodel-GGUF",
                                "downloads": 4200,
                                "likes": 150,
                                "tags": ["gguf", "qwen3"]
                            }
                        ]))
                    }
                },
            ),
        )
        .route(
            "/api/models/{org}/{repo}/tree/main",
            get(move |AxumPath((_org, _repo)): AxumPath<(String, String)>| {
                let oid_srv = oid_srv.clone();
                async move {
                    Json(json!([
                        {
                            "type": "file",
                            "path": "MockModel-Q4_K_M.gguf",
                            "size": size,
                            "lfs": { "oid": format!("sha256:{oid_srv}"), "size": size }
                        },
                        {
                            "type": "file",
                            "path": "Broken-Q8_0.gguf",
                            "size": 1024
                        }
                    ]))
                }
            }),
        )
        .route(
            "/{org}/{repo}/resolve/main/{file}",
            get(
                move |AxumPath((_org, _repo, file)): AxumPath<(String, String, String)>,
                      headers: HeaderMap| {
                    let gguf_for_srv = Arc::clone(&gguf_for_srv);
                    let range_hits_srv = Arc::clone(&range_hits_srv);
                    async move {
                        if file == "Broken-Q8_0.gguf" {
                            return StatusCode::NOT_FOUND.into_response();
                        }
                        if let Some(range) = headers.get(RANGE).and_then(|v| v.to_str().ok()) {
                            range_hits_srv.fetch_add(1, Ordering::AcqRel);
                            let end = range
                                .strip_prefix("bytes=0-")
                                .and_then(|s| s.parse::<usize>().ok())
                                .unwrap_or(gguf_for_srv.len() - 1)
                                .min(gguf_for_srv.len() - 1);
                            let slice = gguf_for_srv[..=end].to_vec();
                            let cr = format!("bytes 0-{end}/{}", gguf_for_srv.len());
                            return (StatusCode::PARTIAL_CONTENT, [(CONTENT_RANGE, cr)], slice)
                                .into_response();
                        }
                        (StatusCode::OK, gguf_for_srv.as_ref().clone()).into_response()
                    }
                },
            ),
        );

    let (base_url, srv_handle) = spawn_mock_server(app).await;

    let dcfg = DiscoveryConfig {
        hf_endpoint: base_url,
        hf_token_env: "VRAM_TEST_NO_TOKEN_ENV_VAR_XYZ".to_string(),
        ..Default::default()
    };
    let hf = HfClient::from_config_insecure_local(&dcfg).unwrap();

    let search = hf.search_models("mockmodel", 5).await.unwrap();
    assert_eq!(search.len(), 1);
    assert_eq!(search[0].repo_id, "mockorg/mockmodel-GGUF");

    let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 10240);
    let host = MockHostTelemetry::from_mb(16384, 12000, 6, 12);
    let hw = HardwareProfile::collect(&vram, &host, None);

    let inspected = hf
        .inspect_repo(
            "mockorg/mockmodel-GGUF",
            4,
            &hw,
            &SolverConfig::default(),
            &[],
        )
        .await
        .unwrap();
    assert_eq!(inspected.quants.len(), 2);

    let q4 = inspected
        .quants
        .iter()
        .find(|q| q.quant_name == "Q4_K_M")
        .unwrap();
    assert!(q4.header_probed);
    assert!(!q4.estimated_without_header);
    assert_eq!(q4.architecture.as_deref(), Some("qwen3"));
    assert_eq!(q4.fit_verdict, FitVerdict::AllGpu);
    assert!(q4.prediction.is_some());
    assert!(range_hits.load(Ordering::Acquire) >= 1);

    let q8 = inspected
        .quants
        .iter()
        .find(|q| q.quant_name == "Q8_0")
        .unwrap();
    assert!(!q8.header_probed);
    assert!(q8.estimated_without_header);

    // Offline curated recommendations include families for current tier.
    let recs = curated_recommendations(VramTier::MidRange10To12Gb);
    assert!(recs
        .iter()
        .any(|r| r.recommended_for_current_tier && r.family == "Qwen"));
    assert!(recs.iter().any(|r| r.family == "Gemma"));
    assert!(recs.iter().any(|r| r.family == "Llama"));
    assert!(recs.iter().any(|r| r.family == "DeepSeek"));
    assert!(recs.iter().any(|r| r.family == "Mistral"));

    srv_handle.abort();
}

// ---------------------------------------------------------------------------
// 3. Download Manager tests (multi-shard SHA256, resume, traversal, cancel)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn downloader_fetches_multi_shard_verifies_sha256_resumes_and_updates_catalog() {
    let tmp = tempfile::tempdir().unwrap();
    let dl_dir = tmp.path().join("models");
    fs::create_dir_all(&dl_dir).unwrap();

    let s1 = Arc::new(build_minimal_gguf("llama", "DlShard1", 2, 1024));
    let s2 = Arc::new(build_minimal_gguf("llama", "DlShard2", 2, 1024));
    let h1 = sha256_hex(&s1);
    let h2 = sha256_hex(&s2);
    let resume_seen = Arc::new(AtomicBool::new(false));
    let resume_seen_srv = Arc::clone(&resume_seen);
    let s1_srv = Arc::clone(&s1);
    let s2_srv = Arc::clone(&s2);

    let app = Router::new().route(
        "/{org}/{repo}/resolve/main/{file}",
        get(
            move |AxumPath((_org, _repo, file)): AxumPath<(String, String, String)>,
                  headers: HeaderMap| {
                let s1_srv = Arc::clone(&s1_srv);
                let s2_srv = Arc::clone(&s2_srv);
                let resume_seen_srv = Arc::clone(&resume_seen_srv);
                async move {
                    let data = if file.contains("00001") {
                        s1_srv
                    } else {
                        s2_srv
                    };
                    if let Some(range) = headers.get(RANGE).and_then(|v| v.to_str().ok()) {
                        if let Some(start_str) = range
                            .strip_prefix("bytes=")
                            .and_then(|s| s.strip_suffix('-'))
                        {
                            if let Ok(start) = start_str.parse::<usize>() {
                                if start < data.len() {
                                    resume_seen_srv.store(true, Ordering::Release);
                                    let slice = data[start..].to_vec();
                                    let cr =
                                        format!("bytes {start}-{}/{}", data.len() - 1, data.len());
                                    return (
                                        StatusCode::PARTIAL_CONTENT,
                                        [(CONTENT_RANGE, cr)],
                                        slice,
                                    )
                                        .into_response();
                                }
                            }
                        }
                    }
                    (StatusCode::OK, data.as_ref().clone()).into_response()
                }
            },
        ),
    );

    let (base_url, srv_handle) = spawn_mock_server(app).await;

    let cfg = AppConfig {
        discovery: DiscoveryConfig {
            scan_dirs: vec![dl_dir.clone()],
            download_dir: Some(dl_dir.clone()),
            hf_endpoint: base_url,
            verify_sha256: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let catalog = ModelCatalog::new(&cfg, Vec::new());
    let hf = HfClient::from_config_insecure_local(&cfg.discovery).unwrap();
    let vram: Arc<dyn VramProvider> =
        Arc::new(MockVramProvider::from_mb("RTX 3080 Ti", 12288, 10240));
    let mgr = DownloadManager::new(hf, catalog.clone(), vram, None).unwrap();

    // Seed a partial `.part` file for shard 1 to exercise HTTP Range resume.
    let target_sub = dl_dir.join("testorg").join("testrepo");
    fs::create_dir_all(&target_sub).unwrap();
    let partial_bytes = &s1[..200];
    fs::write(
        target_sub.join("Model-Q4_K_M-00001-of-00002.gguf.part"),
        partial_bytes,
    )
    .unwrap();

    let files = vec![
        RemoteFileInfo {
            path: "Model-Q4_K_M-00001-of-00002.gguf".into(),
            filename: "Model-Q4_K_M-00001-of-00002.gguf".into(),
            size_bytes: s1.len() as u64,
            sha256_oid: Some(h1),
        },
        RemoteFileInfo {
            path: "Model-Q4_K_M-00002-of-00002.gguf".into(),
            filename: "Model-Q4_K_M-00002-of-00002.gguf".into(),
            size_bytes: s2.len() as u64,
            sha256_oid: Some(h2),
        },
    ];

    let job = mgr
        .enqueue(
            "testorg/testrepo".into(),
            "Q4_K_M".into(),
            files,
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
                "unexpected status: {:?}",
                cur.status
            );
            break;
        }
        assert!(tokio::time::Instant::now() < deadline, "download timed out");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    assert!(
        resume_seen.load(Ordering::Acquire),
        "expected Range resume request on shard 1"
    );
    assert!(target_sub
        .join("Model-Q4_K_M-00001-of-00002.gguf")
        .is_file());
    assert!(target_sub
        .join("Model-Q4_K_M-00002-of-00002.gguf")
        .is_file());
    assert!(!target_sub
        .join("Model-Q4_K_M-00001-of-00002.gguf.part")
        .exists());

    // Newly downloaded model auto-appears in ModelCatalog.
    assert!(catalog.contains("model-q4_k_m"));

    // Corrupt SHA256 must fail and remove `.part`.
    let bad_file = vec![RemoteFileInfo {
        path: "Bad-00001-of-00002.gguf".into(),
        filename: "Bad-00001-of-00002.gguf".into(),
        size_bytes: s1.len() as u64,
        sha256_oid: Some("0".repeat(64)),
    }];
    let bad_job = mgr
        .enqueue(
            "testorg/testrepo".into(),
            "BAD".into(),
            bad_file,
            false,
            None,
        )
        .unwrap();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let cur = mgr.get_job(&bad_job.id).unwrap();
        if !cur.status.is_active() {
            assert!(matches!(cur.status, DownloadStatus::Failed(ref m) if m.contains("SHA256")));
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "bad hash job timed out"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(!target_sub.join("Bad-00001-of-00002.gguf.part").exists());

    // Path traversal rejection tests.
    assert!(sanitize_filename("../evil.gguf").is_err());
    assert!(sanitize_filename("..\\evil.gguf").is_err());
    assert!(sanitize_filename("sub/evil.gguf").is_err());
    assert!(sanitize_filename("CON.gguf").is_err());
    assert!(resolve_safe_target_path(&dl_dir, "testorg/testrepo", "../evil.gguf").is_err());
    assert!(mgr
        .enqueue(
            "testorg/testrepo".into(),
            "EVIL".into(),
            vec![RemoteFileInfo {
                path: "../evil.gguf".into(),
                filename: "../evil.gguf".into(),
                size_bytes: 10,
                sha256_oid: None,
            }],
            false,
            None,
        )
        .is_err());

    srv_handle.abort();
}

#[tokio::test]
async fn downloader_cancels_in_flight_stream() {
    let tmp = tempfile::tempdir().unwrap();
    let dl_dir = tmp.path().join("dl");
    fs::create_dir_all(&dl_dir).unwrap();

    let app = Router::new().route(
        "/{org}/{repo}/resolve/main/{file}",
        get(|| async {
            let stream = futures_util::stream::unfold(0u32, |n| async move {
                tokio::time::sleep(Duration::from_millis(40)).await;
                let chunk = axum::body::Bytes::from(vec![n as u8; 4096]);
                Some((Ok::<_, std::convert::Infallible>(chunk), n + 1))
            });
            Response::builder()
                .status(StatusCode::OK)
                .body(Body::from_stream(stream))
                .unwrap()
        }),
    );
    let (base_url, srv_handle) = spawn_mock_server(app).await;

    let cfg = AppConfig {
        discovery: DiscoveryConfig {
            download_dir: Some(dl_dir.clone()),
            hf_endpoint: base_url,
            verify_sha256: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let catalog = ModelCatalog::new(&cfg, Vec::new());
    let hf = HfClient::from_config_insecure_local(&cfg.discovery).unwrap();
    let vram: Arc<dyn VramProvider> =
        Arc::new(MockVramProvider::from_mb("RTX 3080 Ti", 12288, 10240));
    let mgr = DownloadManager::new(hf, catalog, vram, None).unwrap();

    let job = mgr
        .enqueue(
            "slow/repo".into(),
            "Q4_K_M".into(),
            vec![RemoteFileInfo {
                path: "Slow-Q4_K_M.gguf".into(),
                filename: "Slow-Q4_K_M.gguf".into(),
                size_bytes: 100 * 1024 * 1024,
                sha256_oid: None,
            }],
            false,
            None,
        )
        .unwrap();

    tokio::time::sleep(Duration::from_millis(120)).await;
    mgr.cancel(&job.id, false).unwrap();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let cur = mgr.get_job(&job.id).unwrap();
        if !cur.status.is_active() {
            assert_eq!(cur.status, DownloadStatus::Cancelled);
            break;
        }
        assert!(tokio::time::Instant::now() < deadline, "cancel timed out");
        tokio::time::sleep(Duration::from_millis(30)).await;
    }

    srv_handle.abort();
}

// ---------------------------------------------------------------------------
// 4. Admin API security & contract tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn discovery_admin_routes_enforce_auth_and_fail_closed_localhost() {
    let tmp = tempfile::tempdir().unwrap();
    let scan_dir = tmp.path().join("scan");
    fs::create_dir_all(&scan_dir).unwrap();
    fs::write(
        scan_dir.join("Local-Model.gguf"),
        build_minimal_gguf("llama", "Local", 2, 128),
    )
    .unwrap();

    let secret = "stage10-secret-key";
    let cfg = AppConfig {
        server: ServerConfig {
            api_key: Some(secret.into()),
            admin_localhost_only: true,
            ..Default::default()
        },
        discovery: DiscoveryConfig {
            scan_dirs: vec![scan_dir],
            download_dir: None, // intentionally unset -> /admin/downloads/start returns 400
            hf_endpoint: "http://127.0.0.1:9".to_string(),
            ..Default::default()
        },
        ..Default::default()
    };

    let vram: Arc<dyn VramProvider> =
        Arc::new(MockVramProvider::from_mb("RTX 3080 Ti", 12288, 10240));
    let sup = Arc::new(Supervisor::with_dependencies(
        cfg,
        Vec::new(),
        vram,
        Arc::new(DummyRunner),
        Arc::new(vram_orchestrator::supervisor::process::GgufFileLoader),
        Arc::new(DummyInspector),
        SupervisorOptions::default(),
    ));
    let app = build_router(ProxyState::new(Arc::clone(&sup)).unwrap());

    let loopback: SocketAddr = "127.0.0.1:51000".parse().unwrap();
    let remote: SocketAddr = "10.0.0.9:51000".parse().unwrap();

    let routes: Vec<(&str, &str, Option<Value>)> = vec![
        ("POST", "/admin/models/rescan", None),
        ("GET", "/admin/discover/recommended", None),
        ("GET", "/admin/discover/search?q=qwen", None),
        ("GET", "/admin/discover/inspect?repo=org/repo", None),
        ("GET", "/admin/downloads", None),
        (
            "POST",
            "/admin/downloads/start",
            Some(json!({"repo": "org/repo", "quant": "Q4_K_M"})),
        ),
        (
            "POST",
            "/admin/downloads/cancel",
            Some(json!({"id": "dl-1"})),
        ),
    ];

    for (method, uri, body) in &routes {
        // Missing ConnectInfo -> 403 Forbidden (fail-closed)
        let r_no_ci = app
            .clone()
            .oneshot(req_with_peer(method, uri, None, Some(secret), body.clone()))
            .await
            .unwrap();
        assert_eq!(
            r_no_ci.status(),
            StatusCode::FORBIDDEN,
            "{method} {uri} without ConnectInfo"
        );

        // Non-loopback -> 403 Forbidden
        let r_remote = app
            .clone()
            .oneshot(req_with_peer(
                method,
                uri,
                Some(remote),
                Some(secret),
                body.clone(),
            ))
            .await
            .unwrap();
        assert_eq!(
            r_remote.status(),
            StatusCode::FORBIDDEN,
            "{method} {uri} from remote"
        );

        // Missing auth on loopback -> 401 Unauthorized
        let r_unauth = app
            .clone()
            .oneshot(req_with_peer(
                method,
                uri,
                Some(loopback),
                None,
                body.clone(),
            ))
            .await
            .unwrap();
        assert_eq!(
            r_unauth.status(),
            StatusCode::UNAUTHORIZED,
            "{method} {uri} without auth"
        );
    }

    // Valid rescan discovers Local-Model.gguf.
    let rescan_resp = app
        .clone()
        .oneshot(req_with_peer(
            "POST",
            "/admin/models/rescan",
            Some(loopback),
            Some(secret),
            None,
        ))
        .await
        .unwrap();
    assert_eq!(rescan_resp.status(), StatusCode::OK);
    let rescan_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(rescan_resp.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(rescan_json["discovered_models"], 1);

    // /admin/status includes source, fit_verdict, and discovery summary.
    let st_resp = app
        .clone()
        .oneshot(req_with_peer(
            "GET",
            "/admin/status",
            Some(loopback),
            Some(secret),
            None,
        ))
        .await
        .unwrap();
    assert_eq!(st_resp.status(), StatusCode::OK);
    let st: Value = serde_json::from_slice(
        &axum::body::to_bytes(st_resp.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(st["discovery"]["scan_dirs_count"], 1);
    assert_eq!(st["discovery"]["download_dir_configured"], true);
    assert_eq!(st["models"][0]["id"], "local-model");
    assert_eq!(st["models"][0]["source"], "discovered");
    assert_eq!(st["models"][0]["fit_verdict"], "all_gpu");

    // Offline recommended endpoint works without hitting HF.
    let rec_resp = app
        .clone()
        .oneshot(req_with_peer(
            "GET",
            "/admin/discover/recommended",
            Some(loopback),
            Some(secret),
            None,
        ))
        .await
        .unwrap();
    assert_eq!(rec_resp.status(), StatusCode::OK);

    // Dashboard HTML contains Discover tab and Rescan Local button, and zero http:// / https://.
    let html_resp = app
        .oneshot(req_with_peer("GET", "/", Some(loopback), None, None))
        .await
        .unwrap();
    let html = String::from_utf8(
        axum::body::to_bytes(html_resp.into_body(), 2 * 1024 * 1024)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(html.contains("Discover"));
    assert!(html.contains("Rescan Local"));
    assert!(!html.contains("http://"));
    assert!(!html.contains("https://"));
}

#[test]
fn compute_fit_verdict_treats_viable_moe_mmap_as_swap_risk_not_too_large() {
    use vram_orchestrator::config::{FlashAttnMode, KvCacheType};
    use vram_orchestrator::discovery::compute_fit_verdict;
    use vram_orchestrator::solver::{MemoryBreakdown, OffloadStrategy, SolveResult, MIB};
    use vram_orchestrator::tuner::tier_policy::TierTuningPolicy;

    let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 10240);
    let host = MockHostTelemetry::from_mb(16384, 12000, 6, 12);
    let hw = HardwareProfile::collect(&vram, &host, None);
    let policy = TierTuningPolicy::for_tier(hw.primary_vram_tier(), true, 16384);

    let make_plan =
        |strategy: OffloadStrategy, gpu_mb: u64, cpu_mb: u64, headroom_mb: i64| SolveResult {
            ctx_size: 32768,
            kv_type_k: KvCacheType::Q8_0,
            kv_type_v: KvCacheType::Q8_0,
            flash_attn: FlashAttnMode::On,
            ngl: 999,
            total_layers: 40,
            batch_size: 512,
            ubatch_size: 256,
            parallel: 1,
            override_tensors: Vec::new(),
            draft_model_path: None,
            draft_ngl: None,
            mmproj_enabled: false,
            mmproj_vram_mb: 0.0,
            mmproj_offload_cpu: false,
            strategy,
            gpu_moe_layers: 19,
            total_moe_layers: 40,
            gpu_moe_bytes: gpu_mb * MIB,
            cpu_moe_bytes: cpu_mb * MIB,
            mtp_enabled: false,
            mtp_draft_n_max: None,
            moe_cache_mib: None,
            moe_cache_cpu_share: None,
            threads: Some(8),
            threads_batch: Some(10),
            host_offload_bytes: cpu_mb * MIB,
            host_active_moe_bytes: 0,
            available_ram_bytes: 12000 * MIB,
            ram_warning: None,
            strict_gpu_satisfied: true,
            memory: MemoryBreakdown {
                total_vram_bytes: 12288 * MIB,
                free_vram_bytes: 10240 * MIB,
                reclaimable_vram_bytes: 0,
                effective_free_vram_bytes: 10240 * MIB,
                safety_margin_bytes: 512 * MIB,
                cuda_overhead_bytes: 320 * MIB,
                compute_buffer_bytes: 512 * MIB,
                draft_model_bytes: 0,
                mmproj_vram_bytes: 0,
                usable_for_model_bytes: 9000 * MIB,
                weights_gpu_bytes: gpu_mb * MIB,
                weights_cpu_bytes: cpu_mb * MIB,
                kv_cache_bytes: 512 * MIB,
                recurrent_state_bytes: 0,
                total_projected_bytes: (gpu_mb + 1024) * MIB,
                headroom_after_load_bytes: headroom_mb * MIB as i64,
            },
            warnings: Vec::new(),
            args: Vec::new(),
        };

    // qwen4-q3 style: PartialMoeOffload (19/40), ~19.5 GiB RAM offload on 16 GiB RAM, fits VRAM -> TightSwapRisk
    let moe_mmap = make_plan(
        OffloadStrategy::PartialMoeOffload {
            gpu_moe_layers: 19,
            total_moe_layers: 40,
        },
        9200,
        19968,
        512,
    );
    assert_eq!(
        compute_fit_verdict(&moe_mmap, &hw, &policy),
        FitVerdict::TightSwapRisk
    );

    // Extreme MoE (> total_ram * 2.5 = 40 GiB) -> TooLarge
    let moe_huge = make_plan(
        OffloadStrategy::PartialMoeOffload {
            gpu_moe_layers: 10,
            total_moe_layers: 40,
        },
        9200,
        45000,
        512,
    );
    assert_eq!(
        compute_fit_verdict(&moe_huge, &hw, &policy),
        FitVerdict::TooLarge
    );

    // Dense model with ram_offload > total_ram * 1.05 -> TooLarge
    let dense_large = make_plan(
        OffloadStrategy::PartialLayers {
            gpu_layers: 12,
            total_layers: 40,
        },
        9200,
        19968,
        512,
    );
    assert_eq!(
        compute_fit_verdict(&dense_large, &hw, &policy),
        FitVerdict::TooLarge
    );

    // MoE failing VRAM headroom -> TooLarge
    let moe_vram_oom = make_plan(
        OffloadStrategy::PartialMoeOffload {
            gpu_moe_layers: 19,
            total_moe_layers: 40,
        },
        11800,
        19968,
        -256,
    );
    assert_eq!(
        compute_fit_verdict(&moe_vram_oom, &hw, &policy),
        FitVerdict::TooLarge
    );
}
