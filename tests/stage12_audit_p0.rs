//! Stage 12 — Phase 1 Technical Audit P0 Regression Tests (C1–C6).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use async_trait::async_trait;
use chrono::Utc;

use vram_orchestrator::config::{AppConfig, KvCacheType, ModelProfile, SolverConfig};
use vram_orchestrator::discovery::{scan_local_dirs, MetadataCache};
use vram_orchestrator::gguf::{
    discover_shards, parse_gguf_header_from_reader, parse_split_filename, shard_digit_width,
    GgufModelInfo, LayerFootprint, MAX_BLOCK_COUNT, MAX_SHARDS,
};
use vram_orchestrator::hardware::HardwareProfile;
use vram_orchestrator::host::{HostInfo, HostTelemetry, MockHostTelemetry, RealHostTelemetry};
use vram_orchestrator::solver::{solve_with_options, OffloadStrategy, MIB};
use vram_orchestrator::storage::{
    total_shard_file_bytes, ProfileKey, ProfileStore, TunedMetricsSummary, TunedProfile,
};
use vram_orchestrator::supervisor::{
    BackendLaunchSpec, BackendRunner, ModelMetadataLoader, RunningBackend, RuntimePhase,
    Supervisor, SupervisorError, SupervisorOptions,
};
use vram_orchestrator::tray::{try_borrow_tray_mut, HwndSlot};
use vram_orchestrator::tuner::{
    detect_extra_args_conflicts, strip_conflicting_extra_args, TuningConfig,
};
use vram_orchestrator::vram::{MockVramProvider, VramProvider};

// ===========================================================================
// Helpers for synthetic GGUF generation
// ===========================================================================

fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    write_gguf_str(buf, k);
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(buf, v);
}

fn write_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    write_gguf_str(buf, k);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_kv_str_array(buf: &mut Vec<u8>, k: &str, vals: &[&str]) {
    write_gguf_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for s in vals {
        write_gguf_str(buf, s);
    }
}

fn write_tensor_info(buf: &mut Vec<u8>, name: &str, dims: &[u64], ggml_type: u32, off: u64) {
    write_gguf_str(buf, name);
    buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for d in dims {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    buf.extend_from_slice(&ggml_type.to_le_bytes());
    buf.extend_from_slice(&off.to_le_bytes());
}

fn build_gguf_bytes(kv_count: u64, kv: &[u8], tensor_count: u64, tensors: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&tensor_count.to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());
    out.extend_from_slice(kv);
    out.extend_from_slice(tensors);
    out
}

fn fake_dense_gguf(path: &str, blocks: u32, layer_mb: u64, max_ctx: u32) -> GgufModelInfo {
    let layer_bytes = layer_mb * MIB;
    let layers = (0..blocks)
        .map(|i| LayerFootprint {
            index: i,
            dense_bytes: layer_bytes,
            moe_expert_bytes: 0,
            head_count_kv: 8,
            is_recurrent: false,
        })
        .collect();
    let dense_total = u64::from(blocks) * layer_bytes;
    let tok_bytes = 256 * MIB;
    let out_bytes = 256 * MIB;
    GgufModelInfo {
        path: PathBuf::from(path),
        shards: vec![PathBuf::from(path)],
        version: 3,
        architecture: "llama".into(),
        name: Some("TestDense".into()),
        file_type: Some(15),
        block_count: blocks,
        context_length: max_ctx,
        embedding_length: 4096,
        head_count: 32,
        head_count_kv_per_layer: vec![8; blocks as usize],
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
        tensor_count: 200,
        total_weights_bytes: dense_total + tok_bytes + out_bytes,
        token_embd_bytes: tok_bytes,
        per_layer_embd_bytes: 0,
        output_bytes: out_bytes,
        dense_layer_bytes: dense_total,
        moe_expert_bytes: 0,
        moe_layer_bytes: BTreeMap::new(),
        other_bytes: 0,
        layers,
        file_size_bytes: dense_total + tok_bytes + out_bytes,
        parse_time_us: 100,
    }
}

// ===========================================================================
// C1 — Tray re-entrancy & idempotent HWND shutdown
// ===========================================================================

#[test]
fn c1_tray_reentrant_borrow_and_idempotent_hwnd_slot() {
    // Re-entrant borrow guard: holding a mutable borrow makes `try_borrow_tray_mut` return Err
    // without panicking (simulating WM_TIMER firing while state is mutably borrowed).
    let state = RefCell::new(42u32);
    {
        let mut active_guard = state.borrow_mut();
        *active_guard += 1;
        let reentrant = try_borrow_tray_mut(&state, |v| {
            *v += 100;
            *v
        });
        assert!(
            reentrant.is_err(),
            "re-entrant try_borrow_tray_mut must return Err instead of panicking"
        );
    }
    let after = try_borrow_tray_mut(&state, |v| {
        *v += 1;
        *v
    });
    assert_eq!(after.unwrap(), 44);

    // HwndSlot guarantees PostMessageW is only ever dispatched once across shutdown() + Drop.
    let slot = HwndSlot::new(0x0012_3456);
    assert!(!slot.is_empty());
    assert_eq!(slot.take(), Some(0x0012_3456));
    assert!(slot.is_empty());
    assert_eq!(slot.take(), None);
    assert_eq!(slot.take(), None);
}

// ===========================================================================
// C2 — Interruptible wait_for_drain & dead child detection
// ===========================================================================

struct CrashableBackend {
    base_url: String,
    port: u16,
    pid: u32,
    dead: Arc<AtomicBool>,
    stopped: Arc<AtomicUsize>,
}

#[async_trait]
impl RunningBackend for CrashableBackend {
    fn base_url(&self) -> &str {
        &self.base_url
    }
    fn port(&self) -> u16 {
        self.port
    }
    fn pid(&self) -> Option<u32> {
        Some(self.pid)
    }
    fn check_exited(&mut self) -> Option<String> {
        self.dead
            .load(Ordering::Acquire)
            .then(|| "mock process exited with status 137 (SIGKILL)".to_string())
    }
    async fn stop(&mut self) -> Result<()> {
        self.stopped.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }
}

struct CrashableRunner {
    starts: Arc<AtomicUsize>,
    stops: Arc<AtomicUsize>,
    last_args: Arc<StdMutex<Vec<String>>>,
    dead_flags: Arc<StdMutex<Vec<Arc<AtomicBool>>>>,
}

impl CrashableRunner {
    fn new() -> Self {
        Self {
            starts: Arc::new(AtomicUsize::new(0)),
            stops: Arc::new(AtomicUsize::new(0)),
            last_args: Arc::new(StdMutex::new(Vec::new())),
            dead_flags: Arc::new(StdMutex::new(Vec::new())),
        }
    }

    fn kill_latest(&self) {
        if let Some(flag) = self.dead_flags.lock().unwrap().last() {
            flag.store(true, Ordering::Release);
        }
    }
}

#[async_trait]
impl BackendRunner for CrashableRunner {
    async fn start(
        &self,
        spec: &BackendLaunchSpec,
    ) -> Result<Box<dyn RunningBackend>, SupervisorError> {
        let seq = self.starts.fetch_add(1, Ordering::AcqRel) + 1;
        *self.last_args.lock().unwrap() = spec.args.clone();
        let dead = Arc::new(AtomicBool::new(false));
        self.dead_flags.lock().unwrap().push(Arc::clone(&dead));
        Ok(Box::new(CrashableBackend {
            base_url: format!("http://127.0.0.1:{}", spec.port),
            port: spec.port,
            pid: 50_000 + seq as u32,
            dead,
            stopped: Arc::clone(&self.stops),
        }))
    }
}

struct StaticMetaLoader {
    models: BTreeMap<PathBuf, GgufModelInfo>,
}

impl ModelMetadataLoader for StaticMetaLoader {
    fn load(&self, path: &Path) -> Result<GgufModelInfo> {
        self.models
            .get(path)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("missing mock meta for {}", path.display()))
    }
}

fn build_c2_supervisor(runner: Arc<CrashableRunner>) -> Arc<Supervisor> {
    let mut cfg = AppConfig::default();
    cfg.auto_yield.enabled = false;
    cfg.wddm_guard.enabled = false;
    cfg.tuner.auto_apply_profiles = false;
    cfg.solver.target_context = 4096;
    cfg.solver.min_context = 4096;
    cfg.solver.strict_gpu = true;

    let m1 = fake_dense_gguf("m1.gguf", 8, 128, 32768);
    let m2 = fake_dense_gguf("m2.gguf", 8, 128, 32768);
    let mut map = BTreeMap::new();
    map.insert(PathBuf::from("m1.gguf"), m1);
    map.insert(PathBuf::from("m2.gguf"), m2);

    let profiles = vec![
        ModelProfile {
            id: "m1".into(),
            path: PathBuf::from("m1.gguf"),
            backend: None,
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
            extra_args: Vec::new(),
        },
        ModelProfile {
            id: "m2".into(),
            path: PathBuf::from("m2.gguf"),
            backend: None,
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
            extra_args: Vec::new(),
        },
    ];

    let vram = Arc::new(MockVramProvider::from_mb("RTX 3080 Ti", 12288, 10000));
    let opts = SupervisorOptions {
        vram_settle_timeout: Duration::ZERO,
        ..SupervisorOptions::default()
    };
    Arc::new(Supervisor::with_options(
        cfg,
        profiles,
        vram,
        runner,
        Arc::new(StaticMetaLoader { models: map }),
        opts,
    ))
}

#[tokio::test]
async fn c2_force_unload_manual_lock_and_shutdown_interrupt_stuck_drain() {
    // Case A: Active lease blocks switch drain -> manual_unload(true) interrupts immediately.
    {
        let runner = Arc::new(CrashableRunner::new());
        let sup = build_c2_supervisor(Arc::clone(&runner));
        let _stuck_lease = sup.acquire("m1").await.expect("load m1");

        let sup_switch = Arc::clone(&sup);
        let switch_task = tokio::spawn(async move { sup_switch.acquire("m2").await });
        tokio::time::sleep(Duration::from_millis(50)).await;

        let unload_res = tokio::time::timeout(Duration::from_secs(2), sup.manual_unload(true))
            .await
            .expect("manual_unload(true) must not deadlock on stuck drain");
        let _ = unload_res;

        let switch_res = tokio::time::timeout(Duration::from_secs(2), switch_task)
            .await
            .expect("switch task must unblock promptly")
            .unwrap();
        assert!(
            matches!(switch_res, Err(SupervisorError::Cancelled { .. })),
            "expected Cancelled when drain interrupted by force unload, got {:?}",
            switch_res.err()
        );
        assert_eq!(sup.admin_status().state, RuntimePhase::Idle);
    }

    // Case B: Active lease blocks manual_unload(false) -> manual_lock() interrupts immediately.
    {
        let runner = Arc::new(CrashableRunner::new());
        let sup = build_c2_supervisor(Arc::clone(&runner));
        let _stuck_lease = sup.acquire("m1").await.expect("load m1");

        let sup_u = Arc::clone(&sup);
        let unload_task = tokio::spawn(async move { sup_u.manual_unload(false).await });
        tokio::time::sleep(Duration::from_millis(50)).await;

        let lock_report = tokio::time::timeout(
            Duration::from_secs(2),
            sup.manual_lock(Some(10), Some("Gaming".into())),
        )
        .await
        .expect("manual_lock must not deadlock on stuck drain");
        assert!(lock_report.locked);

        let _ = tokio::time::timeout(Duration::from_secs(2), unload_task)
            .await
            .expect("graceful unload task must finish after manual_lock cancels drain")
            .unwrap();
        assert_eq!(sup.admin_status().state, RuntimePhase::Idle);
    }

    // Case C: Active lease blocks drain -> shutdown() interrupts immediately.
    {
        let runner = Arc::new(CrashableRunner::new());
        let sup = build_c2_supervisor(Arc::clone(&runner));
        let _stuck_lease = sup.acquire("m1").await.expect("load m1");

        let sup_s = Arc::clone(&sup);
        let switch_task = tokio::spawn(async move { sup_s.acquire("m2").await });
        tokio::time::sleep(Duration::from_millis(50)).await;

        tokio::time::timeout(Duration::from_secs(2), sup.shutdown())
            .await
            .expect("shutdown() must not deadlock on stuck drain");
        let _ = tokio::time::timeout(Duration::from_secs(2), switch_task)
            .await
            .expect("switch task must finish on shutdown");
        assert_eq!(sup.admin_status().state, RuntimePhase::Idle);
    }
}

#[tokio::test]
async fn c2_dead_child_process_resets_to_idle_and_respawns_on_next_request() {
    let runner = Arc::new(CrashableRunner::new());
    let sup = build_c2_supervisor(Arc::clone(&runner));

    let lease1 = sup.acquire("m1").await.expect("initial load");
    let pid1 = lease1.state().pid;
    drop(lease1);
    assert_eq!(sup.admin_status().state, RuntimePhase::Ready);
    assert_eq!(runner.starts.load(Ordering::Acquire), 1);

    // Simulate child llama-server crashing in the background.
    runner.kill_latest();

    // `admin_status()` detects exit via non-blocking check and resets Ready -> Idle.
    let st = sup.admin_status();
    assert_eq!(
        st.state,
        RuntimePhase::Idle,
        "dead child must transition supervisor out of Ready"
    );
    assert!(st.active_model.is_none());

    // Next acquire transparently spawns a brand-new healthy instance.
    let lease2 = sup.acquire("m1").await.expect("respawn after crash");
    assert_eq!(runner.starts.load(Ordering::Acquire), 2);
    assert_ne!(lease2.state().pid, pid1);
    drop(lease2);
}

// ===========================================================================
// C3 — Full SOLVER_MANAGED_FLAGS detection & stripping
// ===========================================================================

#[test]
fn c3_detects_and_strips_conflicting_extra_args_without_orphans() {
    let extra = vec![
        "--load-mode".into(),
        "mmap".into(),
        "--spec-type".into(),
        "draft-mtp".into(),
        "--spec-draft-n-max".into(),
        "2".into(),
        "-ot".into(),
        r"blk\.0\.ffn_.*_exps\.weight$=CPU".into(),
        "--moe-cache-mib=4096".into(),
        "-c".into(),
        "8192".into(),
        "--no-mmproj-offload".into(),
        "--host".into(),
        "0.0.0.0".into(),
        "--port=9999".into(),
        "--jinja".into(),
        "--cache-type-k-draft".into(),
        "q8_0".into(),
    ];

    let conflicts = detect_extra_args_conflicts(&extra);
    for expected in [
        "--spec-type",
        "--spec-draft-n-max",
        "-ot",
        "--moe-cache-mib",
        "-c",
        "--no-mmproj-offload",
        "--host",
        "--port",
    ] {
        assert!(
            conflicts.iter().any(|c| c == expected),
            "missing expected conflict '{expected}' in {conflicts:?}"
        );
    }

    let (filtered, _) = strip_conflicting_extra_args(&extra);
    assert_eq!(
        filtered,
        vec![
            "--load-mode",
            "mmap",
            "--jinja",
            "--cache-type-k-draft",
            "q8_0",
        ]
    );

    // Also verify TuningConfig::apply_to_launch_args strips conflicts cleanly.
    let model = fake_dense_gguf("dense.gguf", 8, 128, 32768);
    let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 10000)
        .query_gpu(0)
        .unwrap();
    let host = MockHostTelemetry::from_mb(32768, 24000, 6, 12).query_host();
    let cfg = SolverConfig {
        target_context: 4096,
        min_context: 4096,
        ..Default::default()
    };
    let plan = solve_with_options(&model, None, None, &vram, &host, &cfg);
    let launch_args = TuningConfig::apply_to_launch_args(&plan, 41234, &extra);

    assert!(!launch_args
        .iter()
        .any(|a| a == "--spec-type" || a == "draft-mtp"));
    assert!(!launch_args
        .iter()
        .any(|a| a == "--spec-draft-n-max" || a == "2"));
    assert!(!launch_args.iter().any(|a| a.starts_with("--moe-cache-mib")));
    assert!(!launch_args.iter().any(|a| a == "8192"));
    assert!(!launch_args
        .iter()
        .any(|a| a == "0.0.0.0" || a == "--port=9999"));
    assert!(launch_args.iter().any(|a| a == "--jinja"));
    assert!(launch_args.iter().any(|a| a == "--cache-type-k-draft"));
}

// ===========================================================================
// C4 — ProfileKey alignment, parallel, draft fingerprint & case normalization
// ===========================================================================

#[tokio::test]
async fn c4_profile_key_matches_trimmed_ctx_parallel_and_case_normalization() {
    let vram = MockVramProvider::from_mb("NVIDIA GeForce RTX 3080 Ti", 12288, 10000);
    let host = MockHostTelemetry::from_mb(32768, 24000, 6, 12);
    let hw = HardwareProfile::collect(&vram, &host, None);
    let model = fake_dense_gguf("m_ctx.gguf", 8, 128, 32768);

    // 1. parallel=1 vs parallel=2 produce distinct keys & IDs.
    let k_p1 = ProfileKey::build(
        &hw,
        Some("b5000".into()),
        "Qwen4-Q2",
        &model,
        1000,
        32768,
        false,
        0,
        false,
    )
    .with_parallel(1);
    let k_p2 = ProfileKey::build(
        &hw,
        Some("b5000".into()),
        "Qwen4-Q2",
        &model,
        1000,
        32768,
        false,
        0,
        false,
    )
    .with_parallel(2);
    assert_ne!(k_p1.as_id(), k_p2.as_id());
    assert!(!k_p1.is_compatible_with(&k_p2));

    // 2. Case-insensitive normalization: `is_compatible_with` matches `as_id()`.
    let k_upper = ProfileKey {
        hardware_fingerprint: k_p1.hardware_fingerprint.to_ascii_uppercase(),
        gpu_name: "NVIDIA GEFORCE RTX 3080 TI".into(),
        driver_version: k_p1.driver_version.clone().map(|s| s.to_ascii_uppercase()),
        backend_version: Some("B5000".into()),
        model_id: "QWEN4-Q2".into(),
        model_fingerprint: k_p1.model_fingerprint.to_ascii_uppercase(),
        context_size: 32768,
        parallel: 1,
        draft_model_fingerprint: None,
        mmproj_enabled: false,
        mmproj_offload_cpu: false,
    };
    assert_eq!(k_p1.as_id(), k_upper.as_id());
    assert!(k_p1.is_compatible_with(&k_upper));
    assert!(k_upper.is_compatible_with(&k_p1));

    // 3. Backward compatibility: deserializing legacy v2 JSON without `parallel`/`draft_model_fingerprint`.
    let legacy_json = serde_json::json!({
        "hardware_fingerprint": k_p1.hardware_fingerprint,
        "gpu_name": "NVIDIA GeForce RTX 3080 Ti",
        "driver_version": k_p1.driver_version,
        "backend_version": "b5000",
        "model_id": "qwen4-q2",
        "model_fingerprint": k_p1.model_fingerprint,
        "context_size": 32768,
        "mmproj_enabled": false,
        "mmproj_offload_cpu": false
    });
    let deserialized: ProfileKey =
        serde_json::from_value(legacy_json).expect("legacy v2 ProfileKey");
    assert_eq!(deserialized.parallel, 1);
    assert_eq!(deserialized.draft_model_fingerprint, None);
    assert!(deserialized.is_compatible_with(&k_p1));
    assert_eq!(deserialized.as_id(), k_p1.as_id());

    // 4. Trimmed context lookup in Supervisor::acquire:
    //    target_context = 65536, but model max context_length = 32768 -> final_plan.ctx_size = 32768.
    //    A saved TunedProfile keyed at 32768 MUST be found and applied!
    let mut cfg = AppConfig::default();
    cfg.auto_yield.enabled = false;
    cfg.wddm_guard.enabled = false;
    cfg.tuner.auto_apply_profiles = true;
    cfg.solver.target_context = 65536;
    cfg.solver.min_context = 4096;
    cfg.solver.max_context = 65536;
    cfg.solver.strict_gpu = true;

    let mut map = BTreeMap::new();
    map.insert(PathBuf::from("m_ctx.gguf"), model.clone());
    let profiles = vec![ModelProfile {
        id: "m_ctx".into(),
        path: PathBuf::from("m_ctx.gguf"),
        backend: None,
        draft_path: None,
        mmproj_path: None,
        mmproj_offload_cpu: false,
        target_context: Some(65536),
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
        extra_args: Vec::new(),
    }];

    let vram_arc = Arc::new(MockVramProvider::from_mb("RTX 3080 Ti", 12288, 10000));
    let runner = Arc::new(CrashableRunner::new());
    let live_hw = HardwareProfile::collect(vram_arc.as_ref(), &RealHostTelemetry, None);
    let saved_key = ProfileKey::build(
        &live_hw,
        None,
        "m_ctx",
        &model,
        total_shard_file_bytes(&model),
        32768,
        false,
        0,
        false,
    )
    .with_parallel(1);
    let store = ProfileStore::in_memory();
    let now = Utc::now();
    store.upsert_best_profile(TunedProfile {
        id: saved_key.as_id(),
        key: saved_key,
        tuning: TuningConfig {
            context_size: 32768,
            kv_cache_k: KvCacheType::Q8_0,
            kv_cache_v: KvCacheType::Q8_0,
            flash_attention: true,
            batch_size: 1024,
            ubatch_size: Some(256),
            threads_gen: 6,
            threads_batch: 10,
            gpu_layers: Some(8),
            moe_strategy: None,
            gpu_moe_layers: None,
            moe_cache_mib: None,
            enable_mtp: false,
        },
        metrics: TunedMetricsSummary {
            decode_tps_median: 90.0,
            prefill_tps_median: 600.0,
            ttft_ms_median: 50.0,
            peak_vram_mb: Some(3000.0),
            peak_ram_mb: Some(1000.0),
            startup_time_ms: Some(500.0),
        },
        baseline_decode_tps: 75.0,
        speedup_pct: 20.0,
        score: 1.2,
        enabled: true,
        created_at_utc: now,
        updated_at_utc: now,
    });

    let sup = Supervisor::with_options(
        cfg,
        profiles,
        vram_arc,
        Arc::clone(&runner) as Arc<dyn BackendRunner>,
        Arc::new(StaticMetaLoader { models: map }),
        SupervisorOptions {
            vram_settle_timeout: Duration::ZERO,
            ..SupervisorOptions::default()
        },
    )
    .with_profile_store(store);

    let lease = sup
        .acquire("m_ctx")
        .await
        .expect("acquire with trimmed ctx");
    assert_eq!(lease.state().plan.ctx_size, 32768);
    assert_eq!(
        lease.state().plan.batch_size,
        1024,
        "saved TunedProfile (batch_size=1024) must be matched and applied for trimmed ctx=32768"
    );
    drop(lease);
}

// ===========================================================================
// C5 — OOM DoS, UTF-8 safety, shard-1 resolve, MTP nextn, Dense -ngl
// ===========================================================================

#[test]
fn c5_rejects_oom_dos_headers_and_bogus_shard_counts() {
    // 1. block_count = u32::MAX must be rejected before allocation.
    let mut kv = Vec::new();
    write_kv_str(&mut kv, "general.architecture", "llama");
    write_kv_u32(&mut kv, "llama.block_count", u32::MAX);
    let raw = build_gguf_bytes(2, &kv, 0, &[]);
    let mut cur = Cursor::new(raw);
    let err = parse_gguf_header_from_reader(&mut cur, 1024, 1, 0).unwrap_err();
    assert!(
        err.to_string().contains(&MAX_BLOCK_COUNT.to_string()),
        "expected MAX_BLOCK_COUNT rejection, got: {err:#}"
    );

    // 2. Huge string length exceeding remaining bytes must fail without allocating.
    let mut bad_str_kv = Vec::new();
    bad_str_kv.extend_from_slice(&(10_000_000u64).to_le_bytes()); // claims 10 MB string in 40-byte file
    let raw_str = build_gguf_bytes(1, &bad_str_kv, 0, &[]);
    let mut cur_str = Cursor::new(raw_str);
    assert!(parse_gguf_header_from_reader(&mut cur_str, 64, 1, 0).is_err());

    // 3. `model-1-of-999999999.gguf` rejected in parse_split_filename, discover_shards & scan_local_dirs.
    assert_eq!(parse_split_filename("model-1-of-999999999.gguf"), None);
    let dir = tempfile::tempdir().unwrap();
    let bogus = dir.path().join("model-1-of-999999999.gguf");
    std::fs::write(&bogus, b"GGUF").unwrap();
    let shard_err = discover_shards(&bogus).unwrap_err();
    assert!(
        shard_err.to_string().contains(&MAX_SHARDS.to_string()),
        "expected MAX_SHARDS rejection, got: {shard_err:#}"
    );

    let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 10000);
    let host = MockHostTelemetry::from_mb(32768, 24000, 6, 12);
    let hw = HardwareProfile::collect(&vram, &host, None);
    let mut cache = MetadataCache::new();
    let (entries, summary) = scan_local_dirs(
        &[dir.path().to_path_buf()],
        2,
        "llama_cpp",
        16384,
        &[],
        &SolverConfig::default(),
        &hw,
        &host.query_host(),
        &mut cache,
    );
    assert!(entries.is_empty(), "bogus shard file must be ignored");
    assert!(
        summary.errors.iter().any(|e| e.contains("MAX_SHARDS")),
        "expected MAX_SHARDS warning in scan summary, got {:?}",
        summary.errors
    );
}

#[test]
fn c5_cyrillic_utf8_names_never_panic_and_secondary_shard_resolves_to_first() {
    // Non-ASCII Cyrillic filenames with and without `.gguf` suffix must never panic.
    for name in [
        "Модель_тест_кириллица.gguf",
        "Модель_тест_кириллица.bin",
        "АБВГД",
        "Я.gguf",
        "Кириллица-00001-of-00002.gguf",
    ] {
        let _ = parse_split_filename(name);
        let _ = shard_digit_width(name);
    }
    assert_eq!(
        parse_split_filename("Кириллица-00001-of-00002.gguf"),
        Some(("Кириллица", 1, 2))
    );

    // Passing shard 2 (`*-00002-of-00002.gguf`) to `GgufModelInfo::parse` returns shard 1 as `info.path`.
    let dir = tempfile::tempdir().unwrap();
    let s1 = dir.path().join("split-00001-of-00002.gguf");
    let s2 = dir.path().join("split-00002-of-00002.gguf");
    let mut kv1 = Vec::new();
    write_kv_str(&mut kv1, "general.architecture", "llama");
    write_kv_u32(&mut kv1, "llama.block_count", 2);
    write_kv_u32(&mut kv1, "llama.context_length", 4096);
    write_kv_u32(&mut kv1, "llama.embedding_length", 256);
    write_kv_u32(&mut kv1, "llama.attention.head_count", 4);
    write_kv_u32(&mut kv1, "llama.attention.head_count_kv", 4);
    let mut t1 = Vec::new();
    write_tensor_info(&mut t1, "blk.0.attn_q.weight", &[256, 256], 8, 0);
    let mut t2 = Vec::new();
    write_tensor_info(&mut t2, "blk.1.attn_q.weight", &[256, 256], 8, 0);
    std::fs::write(&s1, build_gguf_bytes(6, &kv1, 1, &t1)).unwrap();
    std::fs::write(&s2, build_gguf_bytes(0, &[], 1, &t2)).unwrap();

    let info = GgufModelInfo::parse(&s2).expect("parse from shard 2");
    assert_eq!(info.path, s1, "canonical path must resolve to shard 1");
    assert_eq!(info.shards, vec![s1, s2]);
}

#[test]
fn c5_mtp_nextn_blk40_preserves_40_working_layers_and_blk39() {
    let mut kv = Vec::new();
    write_kv_str(&mut kv, "general.architecture", "qwen4exp");
    write_kv_u32(&mut kv, "qwen4exp.block_count", 40);
    write_kv_u32(&mut kv, "qwen4exp.context_length", 65536);
    write_kv_u32(&mut kv, "qwen4exp.embedding_length", 2048);
    write_kv_u32(&mut kv, "qwen4exp.attention.head_count", 16);
    write_kv_u32(&mut kv, "qwen4exp.attention.head_count_kv", 2);
    write_kv_u32(&mut kv, "qwen4exp.expert_count", 64);
    write_kv_u32(&mut kv, "qwen4exp.nextn_predict_layers", 1);

    let mut tensors = Vec::new();
    for i in 0..40 {
        let name = format!("blk.{i}.ffn_gate_exps.weight");
        write_tensor_info(&mut tensors, &name, &[256, 64], 8, 0);
    }
    // External MTP layer at blk.40 (index == block_count).
    write_tensor_info(
        &mut tensors,
        "blk.40.ffn_gate_exps.weight",
        &[256, 64],
        8,
        0,
    );
    write_tensor_info(
        &mut tensors,
        "blk.40.nextn.eh_proj.weight",
        &[256, 16],
        8,
        0,
    );

    let raw = build_gguf_bytes(8, &kv, 42, &tensors);
    let mut cur = Cursor::new(raw);
    let info = parse_gguf_header_from_reader(&mut cur, 1024 * 1024, 1, 0).expect("parse mtp");

    assert_eq!(info.block_count, 40, "total_layers must stay 40, not 41");
    assert_eq!(info.layers.len(), 40);
    assert!(info.has_mtp);
    assert_eq!(
        info.mtp_layer_indices,
        vec![40],
        "only blk.40 is MTP, not blk.39"
    );
    assert_eq!(info.moe_layer_bytes.len(), 40);
    assert!(
        info.moe_layer_bytes.contains_key(&39),
        "blk.39 must stay a normal MoE layer"
    );
    assert!(
        !info.moe_layer_bytes.contains_key(&40),
        "blk.40 must not be in moe_layer_bytes"
    );
    assert!(info.mtp_bytes > 0);
}

#[test]
fn c5_dense_fit_ngl_zero_and_tuner_ngl_plus_minus_one_steps() {
    let model = fake_dense_gguf("dense32.gguf", 32, 135, 32768);
    let host = HostInfo {
        total_ram_bytes: 32768 * MIB,
        available_ram_bytes: 24000 * MIB,
        physical_cores: 6,
        logical_cores: 12,
        cpu_model: None,
        base_freq_mhz: None,
        isa_features: Vec::new(),
    };
    let cfg = SolverConfig {
        target_context: 4096,
        min_context: 4096,
        strict_gpu: false,
        safety_margin_mb: 256,
        cuda_overhead_mb: 256,
        ..Default::default()
    };

    // 1. Weak GPU -> fit_ngl == 0 -> weights_gpu_bytes == 0 and kv_cache_bytes == 0.
    let tiny_vram = MockVramProvider::from_mb("Tiny GPU", 2048, 800)
        .query_gpu(0)
        .unwrap();
    let zero_plan = solve_with_options(&model, None, None, &tiny_vram, &host, &cfg);
    assert_eq!(
        zero_plan.strategy,
        OffloadStrategy::PartialLayers {
            gpu_layers: 0,
            total_layers: 32,
        }
    );
    assert_eq!(zero_plan.memory.weights_gpu_bytes, 0);
    assert_eq!(zero_plan.memory.kv_cache_bytes, 0);
    assert_eq!(zero_plan.memory.recurrent_state_bytes, 0);
    assert!(
        zero_plan.memory.headroom_after_load_bytes >= 0,
        "pure CPU -ngl 0 candidate must not be falsely pruned on weak GPU (headroom={})",
        zero_plan.memory.headroom_after_load_bytes
    );

    // 2. Mid GPU -> PartialLayers with fit_ngl > 2 -> TuningConfig::build_plan for fit_ngl + 1
    //    and fit_ngl - 1 must emit exact CLI `-ngl` steps (`(fit_ngl+1)+1` and `(fit_ngl-1)+1`).
    let mid_vram = MockVramProvider::from_mb("RTX 2060", 6144, 3000)
        .query_gpu(0)
        .unwrap();
    let base_plan = solve_with_options(&model, None, None, &mid_vram, &host, &cfg);
    let fit_ngl = base_plan.ngl;
    assert!(
        fit_ngl > 1 && fit_ngl < 30,
        "expected partial offload, got {fit_ngl}"
    );

    let cli_ngl_of = |args: &[String]| -> u32 {
        args.windows(2).find(|w| w[0] == "-ngl").unwrap()[1]
            .parse()
            .unwrap()
    };
    let base_cli_ngl = cli_ngl_of(&base_plan.args);
    assert_eq!(base_cli_ngl, fit_ngl + 1);

    let mut plus_tuning = TuningConfig::from_solve_result(&base_plan, &cfg, &host);
    plus_tuning.gpu_layers = Some(fit_ngl + 1);
    let plus_plan = plus_tuning.build_plan(&model, None, None, &mid_vram, &host, &cfg);
    assert_eq!(plus_plan.ngl, fit_ngl + 1);
    assert_eq!(cli_ngl_of(&plus_plan.args), base_cli_ngl + 1);
    assert!(plus_plan.memory.weights_gpu_bytes > base_plan.memory.weights_gpu_bytes);
    assert!(plus_plan.memory.kv_cache_bytes > base_plan.memory.kv_cache_bytes);

    let mut minus_tuning = TuningConfig::from_solve_result(&base_plan, &cfg, &host);
    minus_tuning.gpu_layers = Some(fit_ngl - 1);
    let minus_plan = minus_tuning.build_plan(&model, None, None, &mid_vram, &host, &cfg);
    assert_eq!(minus_plan.ngl, fit_ngl - 1);
    assert_eq!(cli_ngl_of(&minus_plan.args), base_cli_ngl - 1);
    assert!(minus_plan.memory.weights_gpu_bytes < base_plan.memory.weights_gpu_bytes);
    assert!(minus_plan.memory.kv_cache_bytes < base_plan.memory.kv_cache_bytes);

    // Pure CPU candidate built via TuningConfig::build_plan also zeroes GPU weights & KV.
    let mut cpu_tuning = TuningConfig::from_solve_result(&base_plan, &cfg, &host);
    cpu_tuning.gpu_layers = Some(0);
    let cpu_plan = cpu_tuning.build_plan(&model, None, None, &mid_vram, &host, &cfg);
    assert_eq!(cpu_plan.ngl, 0);
    assert_eq!(cli_ngl_of(&cpu_plan.args), 0);
    assert_eq!(cpu_plan.memory.weights_gpu_bytes, 0);
    assert_eq!(cpu_plan.memory.kv_cache_bytes, 0);
}

// ===========================================================================
// C6 — Buffered GGUF skip avoids per-token read/seek syscalls
// ===========================================================================

struct CountingReader<R> {
    inner: R,
    reads: usize,
    seeks: usize,
}

impl<R: Read> Read for CountingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.reads += 1;
        self.inner.read(buf)
    }
}

impl<R: Seek> Seek for CountingReader<R> {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.seeks += 1;
        self.inner.seek(pos)
    }
}

#[test]
fn c6_buffered_gguf_skip_parses_50k_vocab_with_minimal_io_calls() {
    let vocab_count = 50_000usize;
    let tokens: Vec<&str> = vec!["token_abcdef"; vocab_count];

    let mut kv = Vec::new();
    write_kv_str(&mut kv, "general.architecture", "llama");
    write_kv_u32(&mut kv, "llama.block_count", 4);
    write_kv_u32(&mut kv, "llama.context_length", 8192);
    write_kv_u32(&mut kv, "llama.embedding_length", 512);
    write_kv_u32(&mut kv, "llama.attention.head_count", 8);
    write_kv_u32(&mut kv, "llama.attention.head_count_kv", 8);
    write_kv_str_array(&mut kv, "tokenizer.ggml.tokens", &tokens);

    let mut tensors = Vec::new();
    write_tensor_info(&mut tensors, "blk.0.attn_q.weight", &[512, 512], 8, 0);

    let raw = build_gguf_bytes(7, &kv, 1, &tensors);
    let len = raw.len() as u64;
    let mut counting = CountingReader {
        inner: Cursor::new(raw),
        reads: 0,
        seeks: 0,
    };

    let t0 = Instant::now();
    let info = parse_gguf_header_from_reader(&mut counting, len, 1, 0).expect("parse 50k vocab");
    let elapsed_ms = t0.elapsed().as_millis();

    assert_eq!(info.vocab_size, Some(vocab_count as u64));
    assert_eq!(info.block_count, 4);
    assert!(
        counting.reads < 50,
        "expected < 50 underlying reads for 50k tokens (~1 MiB), got {}",
        counting.reads
    );
    assert!(
        counting.seeks < 10,
        "expected < 10 underlying seeks for 50k tokens, got {}",
        counting.seeks
    );
    assert!(
        elapsed_ms < 500,
        "expected fast buffered skip (< 500 ms), took {elapsed_ms} ms"
    );
}
