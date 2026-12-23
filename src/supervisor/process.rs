//! Process supervisor for `llama-server` / `ik_llama` with:
//! - Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) keeping its `HANDLE` alive
//!   for the entire child lifetime;
//! - Unix `SIGTERM` -> timeout -> `SIGKILL` shutdown;
//! - Lock-free fast-path + deadlock-free hot-swap with `reclaimable_vram_bytes` fail-fast check;
//! - RAII `ModelLease` held across full SSE streaming lifetimes;
//! - Auto-Yield (`yield_pending` drained cleanly on last lease drop);
//! - Post-start & post-first-request WDDM spillover detection with auto-calibrated reserve;
//! - Non-blocking `RuntimePhase` / `AdminStatus` snapshot (never blocks on `switch_lock`).

use std::collections::{BTreeMap, VecDeque};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex, RwLock as StdRwLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use async_trait::async_trait;
use serde::Serialize;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{watch, Mutex, Notify, RwLock};
use tokio::task::JoinHandle;
use tracing::{debug, error, info, warn};

use crate::config::{AppConfig, ModelProfile};
use crate::gguf::GgufModelInfo;
use crate::host::{HostTelemetry, RealHostTelemetry};
use crate::solver::{solve_with_host, OffloadStrategy, SolveResult, MIB};
use crate::supervisor::autoyield::{
    unix_timestamp_now, AutoYieldEvaluator, AutoYieldEvent, AutoYieldStatus, ProcessInspector,
    SystemProcessInspector,
};
use crate::supervisor::wddm::{check_spillover, CalibrationStore};
use crate::vram::{VramInfo, VramProvider};

const STDERR_RING_CAPACITY: usize = 50;
const HEALTH_POLL_INTERVAL: Duration = Duration::from_millis(250);
const DEFAULT_VRAM_SETTLE_TIMEOUT: Duration = Duration::from_millis(2500);
const DEFAULT_VRAM_POLL_INTERVAL: Duration = Duration::from_millis(150);
const DEFAULT_IDLE_CHECK_INTERVAL: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum RuntimePhase {
    Idle,
    Loading,
    Ready,
    Unloading,
}

#[derive(Debug, Clone, Serialize)]
pub struct ActiveModelState {
    pub model_id: String,
    pub backend: String,
    pub base_url: String,
    pub port: u16,
    pub pid: Option<u32>,
    pub uptime_sec: u64,
    pub active_requests: usize,
    pub last_used_sec_ago: u64,
    pub yield_pending: bool,
    pub plan: SolveResult,
    pub idle_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminActiveModel {
    pub id: String,
    pub backend: String,
    pub pid: Option<u32>,
    pub uptime_sec: u64,
    pub active_requests: usize,
    pub last_used_sec_ago: u64,
    pub yield_pending: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminLaunchPlan {
    pub context_size: u32,
    pub kv_quant_k: String,
    pub kv_quant_v: String,
    pub gpu_layers: u32,
    pub moe_offload: bool,
    pub gpu_moe_layers: u32,
    pub total_moe_layers: u32,
    pub gpu_moe_bytes: u64,
    pub cpu_moe_bytes: u64,
    pub mtp_enabled: bool,
    pub mtp_draft_n_max: Option<u32>,
    pub moe_cache_mib: Option<u64>,
    pub moe_cache_cpu_share: Option<f32>,
    pub threads: Option<u32>,
    pub threads_batch: Option<u32>,
    pub host_offload_mb: f64,
    pub available_ram_mb: f64,
    pub ram_warning: Option<String>,
    pub draft_model: Option<String>,
    pub predicted_vram_mb: f64,
    pub actual_vram_mb: Option<f64>,
    pub base_reserve_mb: u64,
    pub calibrated_extra_reserve_mb: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminGpuProcess {
    pub pid: u32,
    pub name: Option<String>,
    pub used_vram_mb: Option<f64>,
    pub ignored: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminGpuStatus {
    pub name: String,
    pub total_mb: f64,
    pub used_mb: f64,
    pub free_mb: f64,
    pub processes: Vec<AdminGpuProcess>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminWddmStatus {
    pub spillover_suspected_on_current: bool,
    pub calibration_overrides_mb: BTreeMap<String, u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminStatus {
    pub state: RuntimePhase,
    pub active_model: Option<AdminActiveModel>,
    pub launch_plan: Option<AdminLaunchPlan>,
    pub gpu: Option<AdminGpuStatus>,
    pub auto_yield: AutoYieldStatus,
    pub wddm_guard: AdminWddmStatus,
}

#[derive(Debug, Clone, Serialize)]
pub struct UnloadReport {
    pub unloaded_model: Option<String>,
    pub was_loaded: bool,
}

#[derive(Debug)]
pub enum SupervisorError {
    ModelNotFound(String),
    InsufficientVram { model_id: String, reason: String },
    BackendStartFailed { model_id: String, reason: String },
    BackendTimeout {
        model_id: String,
        timeout_sec: u64,
        reason: String,
    },
    MetadataError { model_id: String, reason: String },
    GpuError(String),
}

impl std::fmt::Display for SupervisorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ModelNotFound(id) => write!(f, "model '{id}' not found in configuration"),
            Self::InsufficientVram { model_id, reason } => {
                write!(f, "insufficient VRAM for model '{model_id}': {reason}")
            }
            Self::BackendStartFailed { model_id, reason } => {
                write!(f, "failed to start backend for model '{model_id}': {reason}")
            }
            Self::BackendTimeout {
                model_id,
                timeout_sec,
                reason,
            } => write!(
                f,
                "backend healthcheck timed out for model '{model_id}' after {timeout_sec}s: {reason}"
            ),
            Self::MetadataError { model_id, reason } => {
                write!(f, "failed to load model metadata for '{model_id}': {reason}")
            }
            Self::GpuError(msg) => write!(f, "GPU telemetry error: {msg}"),
        }
    }
}

impl std::error::Error for SupervisorError {}

#[derive(Debug, Clone)]
pub struct BackendLaunchSpec {
    pub model_id: String,
    pub backend_name: String,
    pub executable: PathBuf,
    pub port: u16,
    pub args: Vec<String>,
    pub startup_timeout: Duration,
}

#[async_trait]
pub trait RunningBackend: Send + Sync {
    fn base_url(&self) -> &str;
    fn port(&self) -> u16;
    fn pid(&self) -> Option<u32> {
        None
    }
    async fn stop(&mut self) -> Result<()>;
}

#[async_trait]
pub trait BackendRunner: Send + Sync {
    async fn start(&self, spec: &BackendLaunchSpec) -> Result<Box<dyn RunningBackend>, SupervisorError>;
}

pub trait ModelMetadataLoader: Send + Sync {
    fn load(&self, path: &Path) -> Result<GgufModelInfo>;
}

pub struct GgufFileLoader;

impl ModelMetadataLoader for GgufFileLoader {
    fn load(&self, path: &Path) -> Result<GgufModelInfo> {
        GgufModelInfo::parse(path)
    }
}

/// Optional tuning knobs (useful for fast, deterministic tests).
#[derive(Debug, Clone)]
pub struct SupervisorOptions {
    pub vram_settle_timeout: Duration,
    pub vram_poll_interval: Duration,
    pub idle_check_interval: Duration,
    pub auto_yield_poll_interval: Duration,
}

impl Default for SupervisorOptions {
    fn default() -> Self {
        Self {
            vram_settle_timeout: DEFAULT_VRAM_SETTLE_TIMEOUT,
            vram_poll_interval: DEFAULT_VRAM_POLL_INTERVAL,
            idle_check_interval: DEFAULT_IDLE_CHECK_INTERVAL,
            auto_yield_poll_interval: Duration::from_secs(2),
        }
    }
}

// ---------------------------------------------------------------------------
// Real child-process runner (Windows Job Object / Unix SIGTERM->SIGKILL)
// ---------------------------------------------------------------------------

pub struct LlamaServerRunner {
    http: reqwest::Client,
}

impl LlamaServerRunner {
    pub fn new() -> Result<Self> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(2))
            .build()
            .context("failed to build healthcheck HTTP client")?;
        Ok(Self { http })
    }
}

pub fn pick_free_local_port() -> Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .context("failed to bind ephemeral port on 127.0.0.1:0")?;
    let port = listener
        .local_addr()
        .context("failed to inspect bound local address")?
        .port();
    drop(listener);
    Ok(port)
}

#[cfg(windows)]
mod platform {
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::ptr;

    use anyhow::{bail, Result};
    use tokio::process::Child;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    /// Owns a Windows Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
    /// Must be kept alive for the entire lifetime of the child process.
    pub struct ProcessGuard {
        job: HANDLE,
    }

    // SAFETY: Windows Job Object handles are kernel objects safe to transfer/share across threads;
    // ownership is exclusive and CloseHandle is called once in Drop.
    unsafe impl Send for ProcessGuard {}
    unsafe impl Sync for ProcessGuard {}

    impl ProcessGuard {
        pub fn attach(child: &Child) -> Result<Self> {
            let raw_proc = child
                .raw_handle()
                .ok_or_else(|| anyhow::anyhow!("child process handle unavailable"))?;

            // SAFETY: CreateJobObjectW creates a new anonymous job object owned by this struct.
            let job = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
            if job.is_null() || job == INVALID_HANDLE_VALUE {
                bail!(
                    "CreateJobObjectW failed: {}",
                    std::io::Error::last_os_error()
                );
            }

            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

            // SAFETY: `info` is properly initialized and sized for JobObjectExtendedLimitInformation.
            let ok = unsafe {
                SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast::<c_void>(),
                    size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                )
            };
            if ok == 0 {
                let err = std::io::Error::last_os_error();
                unsafe {
                    CloseHandle(job);
                }
                bail!("SetInformationJobObject(KILL_ON_JOB_CLOSE) failed: {err}");
            }

            // SAFETY: `raw_proc` is a valid process handle owned by `child`.
            let assigned = unsafe { AssignProcessToJobObject(job, raw_proc as HANDLE) };
            if assigned == 0 {
                let err = std::io::Error::last_os_error();
                unsafe {
                    CloseHandle(job);
                }
                bail!("AssignProcessToJobObject failed: {err}");
            }

            Ok(Self { job })
        }

        pub async fn terminate_and_wait(&mut self, child: &mut Child) -> Result<()> {
            let _ = child.kill().await;
            let _ = child.wait().await;
            Ok(())
        }
    }

    impl Drop for ProcessGuard {
        fn drop(&mut self) {
            if !self.job.is_null() && self.job != INVALID_HANDLE_VALUE {
                // SAFETY: closes the owned Job Object handle, triggering KILL_ON_JOB_CLOSE.
                unsafe {
                    CloseHandle(self.job);
                }
                self.job = ptr::null_mut();
            }
        }
    }
}

#[cfg(unix)]
mod platform {
    use std::time::Duration;

    use anyhow::Result;
    use tokio::process::Child;

    pub struct ProcessGuard {
        pid: Option<u32>,
    }

    impl ProcessGuard {
        pub fn attach(child: &Child) -> Result<Self> {
            Ok(Self { pid: child.id() })
        }

        pub async fn terminate_and_wait(&mut self, child: &mut Child) -> Result<()> {
            if let Some(pid) = self.pid.take() {
                // SAFETY: sending SIGTERM to our own child PID.
                unsafe {
                    libc::kill(pid as libc::pid_t, libc::SIGTERM);
                }
                match tokio::time::timeout(Duration::from_secs(5), child.wait()).await {
                    Ok(_) => return Ok(()),
                    Err(_) => {
                        let _ = child.kill().await;
                        let _ = child.wait().await;
                        return Ok(());
                    }
                }
            }
            let _ = child.kill().await;
            let _ = child.wait().await;
            Ok(())
        }
    }

    impl Drop for ProcessGuard {
        fn drop(&mut self) {
            if let Some(pid) = self.pid.take() {
                // SAFETY: last-resort cleanup for owned child process on drop.
                unsafe {
                    libc::kill(pid as libc::pid_t, libc::SIGKILL);
                }
            }
        }
    }
}

pub struct LlamaServerProcess {
    base_url: String,
    port: u16,
    pid: Option<u32>,
    child: Option<Child>,
    /// Held alive for the entire lifetime of `child` (Windows Job Object KILL_ON_JOB_CLOSE).
    guard: Option<platform::ProcessGuard>,
    _log_tasks: Vec<JoinHandle<()>>,
}

#[async_trait]
impl RunningBackend for LlamaServerProcess {
    fn base_url(&self) -> &str {
        &self.base_url
    }

    fn port(&self) -> u16 {
        self.port
    }

    fn pid(&self) -> Option<u32> {
        self.pid
    }

    async fn stop(&mut self) -> Result<()> {
        if let Some(mut child) = self.child.take() {
            if let Some(mut guard) = self.guard.take() {
                guard.terminate_and_wait(&mut child).await?;
                drop(guard);
            } else {
                let _ = child.kill().await;
                let _ = child.wait().await;
            }
        } else {
            self.guard.take();
        }
        Ok(())
    }
}

fn push_log_line(buf: &Arc<StdMutex<VecDeque<String>>>, line: String) {
    if let Ok(mut guard) = buf.lock() {
        if guard.len() >= STDERR_RING_CAPACITY {
            guard.pop_front();
        }
        guard.push_back(line);
    }
}

fn dump_log_tail(buf: &Arc<StdMutex<VecDeque<String>>>) -> String {
    match buf.lock() {
        Ok(guard) if !guard.is_empty() => guard.iter().cloned().collect::<Vec<_>>().join(" | "),
        _ => "(no stderr/stdout output captured)".to_string(),
    }
}

#[async_trait]
impl BackendRunner for LlamaServerRunner {
    async fn start(&self, spec: &BackendLaunchSpec) -> Result<Box<dyn RunningBackend>, SupervisorError> {
        let mut cmd = Command::new(&spec.executable);
        cmd.args(&spec.args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Threading::CREATE_NO_WINDOW;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        info!(
            model = %spec.model_id,
            backend = %spec.backend_name,
            exe = %spec.executable.display(),
            port = spec.port,
            "spawning llama-server"
        );
        debug!(args = ?spec.args, "llama-server arguments");

        let mut child = cmd.spawn().map_err(|e| SupervisorError::BackendStartFailed {
            model_id: spec.model_id.clone(),
            reason: format!("failed to spawn '{}': {e}", spec.executable.display()),
        })?;
        let pid = child.id();

        let guard = match platform::ProcessGuard::attach(&child) {
            Ok(g) => g,
            Err(e) => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                return Err(SupervisorError::BackendStartFailed {
                    model_id: spec.model_id.clone(),
                    reason: format!("failed to attach process guard: {e}"),
                });
            }
        };

        let log_ring = Arc::new(StdMutex::new(VecDeque::with_capacity(STDERR_RING_CAPACITY)));
        let mut log_tasks = Vec::new();

        if let Some(stdout) = child.stdout.take() {
            let ring = Arc::clone(&log_ring);
            let mid = spec.model_id.clone();
            log_tasks.push(tokio::spawn(async move {
                let mut lines = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    debug!(model = %mid, target = "llama_stdout", "{line}");
                    push_log_line(&ring, line);
                }
            }));
        }
        if let Some(stderr) = child.stderr.take() {
            let ring = Arc::clone(&log_ring);
            let mid = spec.model_id.clone();
            log_tasks.push(tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    warn!(model = %mid, target = "llama_stderr", "{line}");
                    push_log_line(&ring, line);
                }
            }));
        }

        let base_url = format!("http://127.0.0.1:{}", spec.port);
        let health_url = format!("{base_url}/health");
        let deadline = Instant::now() + spec.startup_timeout;

        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    for task in log_tasks {
                        let _ = tokio::time::timeout(Duration::from_millis(200), task).await;
                    }
                    let tail = dump_log_tail(&log_ring);
                    return Err(SupervisorError::BackendStartFailed {
                        model_id: spec.model_id.clone(),
                        reason: format!("process exited early with status {status}: {tail}"),
                    });
                }
                Ok(None) => {}
                Err(e) => {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    return Err(SupervisorError::BackendStartFailed {
                        model_id: spec.model_id.clone(),
                        reason: format!("failed checking child status: {e}"),
                    });
                }
            }

            if let Ok(resp) = self.http.get(&health_url).send().await {
                if resp.status().is_success() {
                    info!(model = %spec.model_id, port = spec.port, pid = ?pid, "llama-server is ready");
                    return Ok(Box::new(LlamaServerProcess {
                        base_url,
                        port: spec.port,
                        pid,
                        child: Some(child),
                        guard: Some(guard),
                        _log_tasks: log_tasks,
                    }));
                }
                // 503 Service Unavailable is normal while weights are loading.
                debug!(model = %spec.model_id, status = %resp.status(), "llama-server still loading");
            }

            if Instant::now() >= deadline {
                let mut guard = guard;
                let _ = guard.terminate_and_wait(&mut child).await;
                let tail = dump_log_tail(&log_ring);
                return Err(SupervisorError::BackendTimeout {
                    model_id: spec.model_id.clone(),
                    timeout_sec: spec.startup_timeout.as_secs(),
                    reason: tail,
                });
            }

            tokio::time::sleep(HEALTH_POLL_INTERVAL).await;
        }
    }
}

// ---------------------------------------------------------------------------
// Supervisor state, non-blocking RuntimeSnapshot, RAII ModelLease,
// Auto-Yield & WDDM spillover detection
// ---------------------------------------------------------------------------

struct ActiveModelEntry {
    model_id: String,
    architecture: String,
    backend: String,
    base_url: String,
    port: u16,
    pid: Option<u32>,
    started_at: Instant,
    plan: SolveResult,
    base_reserve_mb: u64,
    calibrated_extra_reserve_mb: u64,
    free_before_bytes: u64,
    actual_vram_bytes: Arc<AtomicU64>,
    has_actual_vram: Arc<AtomicBool>,
    spillover_suspected: Arc<AtomicBool>,
    first_request_checked: Arc<AtomicBool>,
    active_requests: Arc<AtomicUsize>,
    last_finished_ms: Arc<AtomicU64>,
    drain_notify: Arc<Notify>,
    yield_pending: Arc<AtomicBool>,
    yield_notify: Arc<Notify>,
    wddm_recheck_notify: Arc<Notify>,
    switching_out: Arc<AtomicBool>,
    process: Mutex<Option<Box<dyn RunningBackend>>>,
}

impl ActiveModelEntry {
    fn snapshot(&self, now_ms: u64) -> ActiveModelState {
        let active = self.active_requests.load(Ordering::Acquire);
        let last = self.last_finished_ms.load(Ordering::Acquire);
        let idle_ms = if active == 0 {
            now_ms.saturating_sub(last)
        } else {
            0
        };
        ActiveModelState {
            model_id: self.model_id.clone(),
            backend: self.backend.clone(),
            base_url: self.base_url.clone(),
            port: self.port,
            pid: self.pid,
            uptime_sec: self.started_at.elapsed().as_secs(),
            active_requests: active,
            last_used_sec_ago: idle_ms / 1000,
            yield_pending: self.yield_pending.load(Ordering::Acquire),
            plan: self.plan.clone(),
            idle_ms,
        }
    }

    fn build_launch_plan_status(&self) -> AdminLaunchPlan {
        let actual_mb = if self.has_actual_vram.load(Ordering::Acquire) {
            Some(self.actual_vram_bytes.load(Ordering::Acquire) as f64 / MIB as f64)
        } else {
            None
        };
        let moe_offload = matches!(
            self.plan.strategy,
            OffloadStrategy::PartialMoeOffload { .. }
                | OffloadStrategy::MoeDynamicCache { .. }
                | OffloadStrategy::HybridMoeCache { .. }
                | OffloadStrategy::MoeExpertsCpu
                | OffloadStrategy::MoeAndPerLayerEmbdCpu
        );
        AdminLaunchPlan {
            context_size: self.plan.ctx_size,
            kv_quant_k: self.plan.kv_type_k.as_cli_value().to_string(),
            kv_quant_v: self.plan.kv_type_v.as_cli_value().to_string(),
            gpu_layers: self.plan.ngl,
            moe_offload,
            gpu_moe_layers: self.plan.gpu_moe_layers,
            total_moe_layers: self.plan.total_moe_layers,
            gpu_moe_bytes: self.plan.gpu_moe_bytes,
            cpu_moe_bytes: self.plan.cpu_moe_bytes,
            mtp_enabled: self.plan.mtp_enabled,
            mtp_draft_n_max: self.plan.mtp_draft_n_max,
            moe_cache_mib: self.plan.moe_cache_mib,
            moe_cache_cpu_share: self.plan.moe_cache_cpu_share,
            threads: self.plan.threads,
            threads_batch: self.plan.threads_batch,
            host_offload_mb: self.plan.host_offload_bytes as f64 / MIB as f64,
            available_ram_mb: self.plan.available_ram_bytes as f64 / MIB as f64,
            ram_warning: self.plan.ram_warning.clone(),
            draft_model: self
                .plan
                .draft_model_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            predicted_vram_mb: self.plan.memory.total_projected_bytes as f64 / MIB as f64,
            actual_vram_mb: actual_mb,
            base_reserve_mb: self.base_reserve_mb,
            calibrated_extra_reserve_mb: self.calibrated_extra_reserve_mb,
        }
    }
}

/// Lightweight snapshot readable without ever locking `switch_lock` or `active.write()`.
struct RuntimeSnapshot {
    phase: RuntimePhase,
    active_entry: Option<Arc<ActiveModelEntry>>,
    auto_yield: AutoYieldStatus,
    spillover_suspected_on_current: bool,
}

/// RAII guard holding one active-request slot on the currently loaded model.
/// Must be moved into streaming SSE response bodies so the model cannot be
/// swapped, yielded, or idle-unloaded until the stream completes or the client disconnects.
pub struct ModelLease {
    state: ActiveModelState,
    active_requests: Arc<AtomicUsize>,
    last_finished_ms: Arc<AtomicU64>,
    drain_notify: Arc<Notify>,
    yield_pending: Arc<AtomicBool>,
    yield_notify: Arc<Notify>,
    first_request_checked: Arc<AtomicBool>,
    wddm_recheck_notify: Arc<Notify>,
    epoch: Instant,
}

impl ModelLease {
    pub fn model_id(&self) -> &str {
        &self.state.model_id
    }

    pub fn base_url(&self) -> &str {
        &self.state.base_url
    }

    pub fn port(&self) -> u16 {
        self.state.port
    }

    pub fn state(&self) -> &ActiveModelState {
        &self.state
    }
}

impl Drop for ModelLease {
    fn drop(&mut self) {
        let now_ms = self.epoch.elapsed().as_millis() as u64;
        self.last_finished_ms.store(now_ms, Ordering::Release);
        let prev = self.active_requests.fetch_sub(1, Ordering::AcqRel);
        // Trigger post-first-request WDDM measurement via background notification (panic-free in Drop).
        if !self.first_request_checked.swap(true, Ordering::AcqRel) {
            self.wddm_recheck_notify.notify_one();
        }
        if prev <= 1 {
            self.drain_notify.notify_waiters();
            if self.yield_pending.load(Ordering::Acquire) {
                self.yield_notify.notify_one();
            }
        }
    }
}

pub struct Supervisor {
    config: AppConfig,
    models: BTreeMap<String, ModelProfile>,
    vram: Arc<dyn VramProvider>,
    runner: Arc<dyn BackendRunner>,
    metadata_loader: Arc<dyn ModelMetadataLoader>,
    inspector: Arc<dyn ProcessInspector>,
    opts: SupervisorOptions,
    switch_lock: Mutex<()>,
    active: RwLock<Option<Arc<ActiveModelEntry>>>,
    runtime: StdRwLock<RuntimeSnapshot>,
    calibration: StdMutex<CalibrationStore>,
    yield_notify: Arc<Notify>,
    wddm_recheck_notify: Arc<Notify>,
    epoch: Instant,
}

impl Supervisor {
    pub fn new(
        config: AppConfig,
        models: Vec<ModelProfile>,
        vram: Arc<dyn VramProvider>,
        runner: Arc<dyn BackendRunner>,
    ) -> Self {
        Self::with_dependencies(
            config,
            models,
            vram,
            runner,
            Arc::new(GgufFileLoader),
            Arc::new(SystemProcessInspector),
            SupervisorOptions::default(),
        )
    }

    pub fn with_options(
        config: AppConfig,
        models: Vec<ModelProfile>,
        vram: Arc<dyn VramProvider>,
        runner: Arc<dyn BackendRunner>,
        metadata_loader: Arc<dyn ModelMetadataLoader>,
        opts: SupervisorOptions,
    ) -> Self {
        Self::with_dependencies(
            config,
            models,
            vram,
            runner,
            metadata_loader,
            Arc::new(SystemProcessInspector),
            opts,
        )
    }

    pub fn with_dependencies(
        config: AppConfig,
        models: Vec<ModelProfile>,
        vram: Arc<dyn VramProvider>,
        runner: Arc<dyn BackendRunner>,
        metadata_loader: Arc<dyn ModelMetadataLoader>,
        inspector: Arc<dyn ProcessInspector>,
        opts: SupervisorOptions,
    ) -> Self {
        let calibration = CalibrationStore::load(config.wddm_guard.calibration_file.as_deref());
        let auto_yield = AutoYieldStatus::new(config.auto_yield.enabled);
        let map = models.into_iter().map(|m| (m.id.clone(), m)).collect();
        Self {
            config,
            models: map,
            vram,
            runner,
            metadata_loader,
            inspector,
            opts,
            switch_lock: Mutex::new(()),
            active: RwLock::new(None),
            runtime: StdRwLock::new(RuntimeSnapshot {
                phase: RuntimePhase::Idle,
                active_entry: None,
                auto_yield,
                spillover_suspected_on_current: false,
            }),
            calibration: StdMutex::new(calibration),
            yield_notify: Arc::new(Notify::new()),
            wddm_recheck_notify: Arc::new(Notify::new()),
            epoch: Instant::now(),
        }
    }

    pub fn model_profiles(&self) -> Vec<&ModelProfile> {
        self.models.values().collect()
    }

    pub fn has_model(&self, model_id: &str) -> bool {
        self.models.contains_key(model_id)
    }

    fn now_ms(&self) -> u64 {
        self.epoch.elapsed().as_millis() as u64
    }

    fn set_phase(&self, phase: RuntimePhase, entry: Option<Arc<ActiveModelEntry>>) {
        if let Ok(mut rt) = self.runtime.write() {
            rt.phase = phase;
            if entry.is_some() || phase == RuntimePhase::Idle {
                rt.active_entry = entry;
            }
            if phase == RuntimePhase::Idle {
                rt.spillover_suspected_on_current = false;
            }
        }
    }

    fn calibration_reserve_mb(&self, key: &str) -> u64 {
        self.calibration
            .lock()
            .map(|c| c.extra_reserve_mb(key))
            .unwrap_or(0)
    }

    fn calibration_snapshot(&self) -> BTreeMap<String, u64> {
        self.calibration
            .lock()
            .map(|c| c.overrides_mb.clone())
            .unwrap_or_default()
    }

    /// Returns a snapshot of the currently active model and request count (never blocks on `switch_lock`).
    pub async fn active_state(&self) -> Option<ActiveModelState> {
        let entry = self
            .runtime
            .read()
            .ok()
            .and_then(|rt| rt.active_entry.clone());
        entry.map(|e| e.snapshot(self.now_ms()))
    }

    /// Non-blocking administrative status snapshot for `GET /admin/status`.
    /// NEVER acquires `switch_lock` so it responds instantaneously even during a model load.
    pub fn admin_status(&self) -> AdminStatus {
        let (phase, active_entry, auto_yield, spillover) = match self.runtime.read() {
            Ok(rt) => (
                rt.phase,
                rt.active_entry.clone(),
                rt.auto_yield.clone(),
                rt.spillover_suspected_on_current,
            ),
            Err(_) => (
                RuntimePhase::Idle,
                None,
                AutoYieldStatus::new(self.config.auto_yield.enabled),
                false,
            ),
        };

        let now_ms = self.now_ms();
        let active_model = active_entry.as_ref().map(|e| {
            let s = e.snapshot(now_ms);
            AdminActiveModel {
                id: s.model_id,
                backend: s.backend,
                pid: s.pid,
                uptime_sec: s.uptime_sec,
                active_requests: s.active_requests,
                last_used_sec_ago: s.last_used_sec_ago,
                yield_pending: s.yield_pending,
            }
        });
        let launch_plan = active_entry.as_ref().map(|e| e.build_launch_plan_status());

        let ignore_eval = AutoYieldEvaluator::new(&self.config.auto_yield);
        let gpu = self
            .vram
            .query_gpu(self.config.solver.gpu_index)
            .ok()
            .map(|info| {
                let procs = self
                    .vram
                    .query_graphics_processes(self.config.solver.gpu_index)
                    .unwrap_or_default()
                    .into_iter()
                    .map(|p| {
                        let name = self.inspector.process_name(p.pid);
                        let ignored = name.as_deref().is_some_and(|n| ignore_eval.is_ignored(n))
                            || active_entry.as_ref().is_some_and(|e| e.pid == Some(p.pid));
                        AdminGpuProcess {
                            pid: p.pid,
                            name,
                            used_vram_mb: p.used_memory_bytes.map(|b| b as f64 / MIB as f64),
                            ignored,
                        }
                    })
                    .collect();
                AdminGpuStatus {
                    name: info.name,
                    total_mb: info.total_bytes as f64 / MIB as f64,
                    used_mb: info.used_bytes as f64 / MIB as f64,
                    free_mb: info.free_bytes as f64 / MIB as f64,
                    processes: procs,
                }
            });

        AdminStatus {
            state: phase,
            active_model,
            launch_plan,
            gpu,
            auto_yield,
            wddm_guard: AdminWddmStatus {
                spillover_suspected_on_current: spillover,
                calibration_overrides_mb: self.calibration_snapshot(),
            },
        }
    }

    /// Acquires an active-request lease for `model_id`, lazily loading or hot-swapping as needed.
    pub async fn acquire(&self, model_id: &str) -> Result<ModelLease, SupervisorError> {
        let profile = self
            .models
            .get(model_id)
            .cloned()
            .ok_or_else(|| SupervisorError::ModelNotFound(model_id.to_string()))?;

        // Fast path: requested model is already active and not draining for a switch/yield.
        {
            let guard = self.active.read().await;
            if let Some(entry) = guard.as_ref() {
                if entry.model_id == model_id
                    && !entry.switching_out.load(Ordering::Acquire)
                    && !entry.yield_pending.load(Ordering::Acquire)
                {
                    return Ok(self.create_lease(entry));
                }
            }
        }

        // Slow path: serialize model load/switch transitions.
        let _switch_guard = self.switch_lock.lock().await;

        // Double-checked locking after acquiring switch_lock.
        let old_entry = {
            let guard = self.active.read().await;
            if let Some(entry) = guard.as_ref() {
                if entry.model_id == model_id
                    && !entry.switching_out.load(Ordering::Acquire)
                    && !entry.yield_pending.load(Ordering::Acquire)
                {
                    return Ok(self.create_lease(entry));
                }
                Some(Arc::clone(entry))
            } else {
                None
            }
        };

        // Load metadata once before making any switch decision.
        let model_info = self.metadata_loader.load(&profile.path).map_err(|e| {
            SupervisorError::MetadataError {
                model_id: model_id.to_string(),
                reason: format!("{e:#}"),
            }
        })?;
        let draft_info = match &profile.draft_path {
            Some(dp) => Some(self.metadata_loader.load(dp).map_err(|e| {
                SupervisorError::MetadataError {
                    model_id: model_id.to_string(),
                    reason: format!("draft model error: {e:#}"),
                }
            })?),
            None => None,
        };

        let mut solver_cfg = self.config.solver.clone();
        profile.apply_to_solver(&mut solver_cfg);
        let host_info = RealHostTelemetry.query_host();

        // Apply WDDM auto-calibrated extra reserve for this architecture.
        let base_reserve_mb = solver_cfg.safety_margin_mb;
        let cal_key = model_info.architecture.clone();
        let extra_reserve_mb = self.calibration_reserve_mb(&cal_key);
        solver_cfg.safety_margin_mb = base_reserve_mb.saturating_add(extra_reserve_mb);

        // 1. Fail-fast dry-check when switching away from an already-running model.
        let expected_free_after_stop = if let Some(old) = &old_entry {
            let live_vram = self.query_vram()?;
            let reclaimable = old
                .plan
                .memory
                .total_projected_bytes
                .min(live_vram.used_bytes);
            let mut dry_cfg = solver_cfg.clone();
            dry_cfg.reclaimable_vram_bytes = reclaimable;
            let dry_plan =
                solve_with_host(&model_info, draft_info.as_ref(), &live_vram, &host_info, &dry_cfg);
            if dry_cfg.strict_gpu
                && (!dry_plan.strict_gpu_satisfied
                    || dry_plan.memory.headroom_after_load_bytes < 0)
            {
                return Err(SupervisorError::InsufficientVram {
                    model_id: model_id.to_string(),
                    reason: format!(
                        "model does not fit even after reclaiming ~{} MiB from '{}'; keeping current model alive",
                        reclaimable / MIB,
                        old.model_id
                    ),
                });
            }
            Some(
                live_vram
                    .free_bytes
                    .saturating_add(reclaimable)
                    .min(live_vram.total_bytes),
            )
        } else {
            None
        };

        // 2. Drain active requests on old model, stop it, and wait for VRAM to settle.
        if let Some(old) = old_entry {
            self.set_phase(RuntimePhase::Unloading, Some(Arc::clone(&old)));
            old.switching_out.store(true, Ordering::Release);
            wait_for_drain(&old).await;

            {
                let mut w = self.active.write().await;
                if w.as_ref().is_some_and(|e| Arc::ptr_eq(e, &old)) {
                    w.take();
                }
            }
            info!(model = %old.model_id, "unloading previous model before switch");
            stop_entry(&old).await;
            self.set_phase(RuntimePhase::Idle, None);

            if let Some(expected_free) = expected_free_after_stop {
                self.wait_for_vram_settle(expected_free).await;
            }
        }

        // 3. Recompute final plan on real live free VRAM (reclaimable = 0).
        solver_cfg.reclaimable_vram_bytes = 0;
        let fresh_vram = self.query_vram()?;
        let free_before_bytes = fresh_vram.free_bytes;
        let final_plan = solve_with_host(
            &model_info,
            draft_info.as_ref(),
            &fresh_vram,
            &host_info,
            &solver_cfg,
        );
        if solver_cfg.strict_gpu
            && (!final_plan.strict_gpu_satisfied
                || final_plan.memory.headroom_after_load_bytes < 0)
        {
            return Err(SupervisorError::InsufficientVram {
                model_id: model_id.to_string(),
                reason: format!(
                    "model requires more VRAM than currently free ({:.1} MiB free, strict_gpu=true)",
                    fresh_vram.free_bytes as f64 / MIB as f64
                ),
            });
        }

        // 4. Resolve backend binary, allocate port, assemble args, start process (expose Loading phase).
        let (backend_name, executable) = self
            .config
            .resolve_backend(profile.backend.as_deref())
            .map_err(|e| SupervisorError::BackendStartFailed {
                model_id: model_id.to_string(),
                reason: e.to_string(),
            })?;
        let port = pick_free_local_port().map_err(|e| SupervisorError::BackendStartFailed {
            model_id: model_id.to_string(),
            reason: e.to_string(),
        })?;

        let mut args = final_plan.args.clone();
        args.push("--host".to_string());
        args.push("127.0.0.1".to_string());
        args.push("--port".to_string());
        args.push(port.to_string());
        args.extend(profile.extra_args.iter().cloned());

        let spec = BackendLaunchSpec {
            model_id: model_id.to_string(),
            backend_name: backend_name.clone(),
            executable,
            port,
            args,
            startup_timeout: Duration::from_secs(self.config.server.startup_timeout_sec.max(1)),
        };

        self.set_phase(RuntimePhase::Loading, None);
        let running = match self.runner.start(&spec).await {
            Ok(r) => r,
            Err(e) => {
                self.set_phase(RuntimePhase::Idle, None);
                return Err(e);
            }
        };
        let base_url = running.base_url().to_string();
        let actual_port = running.port();
        let pid = running.pid();

        let entry = Arc::new(ActiveModelEntry {
            model_id: model_id.to_string(),
            architecture: cal_key,
            backend: backend_name,
            base_url,
            port: actual_port,
            pid,
            started_at: Instant::now(),
            plan: final_plan,
            base_reserve_mb,
            calibrated_extra_reserve_mb: extra_reserve_mb,
            free_before_bytes,
            actual_vram_bytes: Arc::new(AtomicU64::new(0)),
            has_actual_vram: Arc::new(AtomicBool::new(false)),
            spillover_suspected: Arc::new(AtomicBool::new(false)),
            first_request_checked: Arc::new(AtomicBool::new(false)),
            active_requests: Arc::new(AtomicUsize::new(0)),
            last_finished_ms: Arc::new(AtomicU64::new(self.now_ms())),
            drain_notify: Arc::new(Notify::new()),
            yield_pending: Arc::new(AtomicBool::new(false)),
            yield_notify: Arc::clone(&self.yield_notify),
            wddm_recheck_notify: Arc::clone(&self.wddm_recheck_notify),
            switching_out: Arc::new(AtomicBool::new(false)),
            process: Mutex::new(Some(running)),
        });

        // 5. Post-start WDDM spillover check & reserve auto-calibration.
        self.check_and_calibrate_wddm(&entry);

        let lease = self.create_lease(&entry);
        {
            let mut w = self.active.write().await;
            *w = Some(Arc::clone(&entry));
        }
        self.set_phase(RuntimePhase::Ready, Some(entry));
        Ok(lease)
    }

    /// Runs the WDDM spillover detector against current NVML `free_bytes` and updates
    /// persistent reserve calibration if spillover or reserve overrun is detected.
    fn check_and_calibrate_wddm(&self, entry: &Arc<ActiveModelEntry>) {
        if !self.config.wddm_guard.enabled {
            return;
        }
        let Ok(after_vram) = self.vram.query_gpu(self.config.solver.gpu_index) else {
            return;
        };
        let predicted = entry.plan.memory.total_projected_bytes;
        let (suspected, reasons, actual_bytes) = check_spillover(
            &self.config.wddm_guard,
            predicted,
            entry.free_before_bytes,
            after_vram.free_bytes,
        );
        entry.actual_vram_bytes.store(actual_bytes, Ordering::Release);
        entry.has_actual_vram.store(true, Ordering::Release);

        if suspected {
            let already_bumped = entry.spillover_suspected.swap(true, Ordering::AcqRel);
            if let Ok(mut rt) = self.runtime.write() {
                if rt
                    .active_entry
                    .as_ref()
                    .is_some_and(|e| Arc::ptr_eq(e, entry))
                    || rt.active_entry.is_none()
                {
                    rt.spillover_suspected_on_current = true;
                }
            }
            if !already_bumped {
                let new_extra = if let Ok(mut store) = self.calibration.lock() {
                    let next = store.bump(&entry.architecture, &self.config.wddm_guard);
                    store.save_atomic(self.config.wddm_guard.calibration_file.as_deref());
                    next
                } else {
                    0
                };
                warn!(
                    model = %entry.model_id,
                    arch = %entry.architecture,
                    predicted_mb = predicted as f64 / MIB as f64,
                    actual_mb = actual_bytes as f64 / MIB as f64,
                    free_after_mb = after_vram.free_bytes as f64 / MIB as f64,
                    new_extra_reserve_mb = new_extra,
                    reasons = %reasons.join("; "),
                    "WDDM guard triggered — calibrated extra VRAM reserve"
                );
            }
        }
    }

    /// Triggers Auto-Yield: unloads immediately when `active_requests == 0`, otherwise
    /// sets `yield_pending = true` so the model unloads the instant the last `ModelLease` drops.
    pub async fn trigger_auto_yield(
        &self,
        reason: String,
        triggering_process: Option<String>,
    ) -> bool {
        if let Ok(mut rt) = self.runtime.write() {
            rt.auto_yield.record(AutoYieldEvent {
                triggered_at_unix: unix_timestamp_now(),
                reason: reason.clone(),
                triggering_process: triggering_process.clone(),
            });
        }

        let immediate = {
            let guard = self.active.read().await;
            let Some(entry) = guard.as_ref() else {
                return false;
            };
            entry.yield_pending.store(true, Ordering::Release);
            let active = entry.active_requests.load(Ordering::Acquire);
            if active > 0 {
                info!(
                    model = %entry.model_id,
                    active_requests = active,
                    reason = %reason,
                    "Auto-Yield deferred (yield_pending=true) until active requests complete"
                );
                false
            } else {
                true
            }
        };

        if immediate {
            warn!(reason = %reason, "Auto-Yield unloading active model immediately");
            let report = self.unload_if_zero_active_or_yield().await;
            return report;
        }
        false
    }

    /// Unloads the active model immediately if `active_requests == 0` (used by Auto-Yield).
    pub async fn unload_if_yield_pending(&self) -> bool {
        self.unload_if_zero_active_or_yield().await
    }

    async fn unload_if_zero_active_or_yield(&self) -> bool {
        let _switch_guard = self.switch_lock.lock().await;
        let to_stop = {
            let mut w = self.active.write().await;
            let Some(entry) = w.as_ref() else {
                return false;
            };
            if !entry.yield_pending.load(Ordering::Acquire) {
                return false;
            }
            if entry.active_requests.load(Ordering::Acquire) > 0 {
                return false;
            }
            entry.switching_out.store(true, Ordering::Release);
            w.take()
        };
        if let Some(entry) = to_stop {
            self.set_phase(RuntimePhase::Unloading, Some(Arc::clone(&entry)));
            info!(model = %entry.model_id, "Auto-Yield unloading model");
            stop_entry(&entry).await;
            self.set_phase(RuntimePhase::Idle, None);
            return true;
        }
        false
    }

    /// Performs a single Auto-Yield polling tick using the provided evaluator.
    pub async fn run_auto_yield_tick(&self, evaluator: &mut AutoYieldEvaluator) -> bool {
        if !self.config.auto_yield.enabled {
            return false;
        }
        let (loaded, pid) = {
            let guard = self.active.read().await;
            match guard.as_ref() {
                Some(e) => (true, e.pid),
                None => (false, None),
            }
        };
        if !loaded {
            evaluator.reset();
            return false;
        }
        let Ok(vram) = self.vram.query_gpu(self.config.solver.gpu_index) else {
            return false;
        };
        let procs = self
            .vram
            .query_graphics_processes(self.config.solver.gpu_index)
            .unwrap_or_default();

        if let Some(decision) =
            evaluator.evaluate(loaded, pid, &vram, &procs, self.inspector.as_ref())
        {
            return self
                .trigger_auto_yield(decision.reason, decision.triggering_process)
                .await;
        }
        false
    }

    /// Manual unload used by `POST /admin/unload[?force=true]`.
    pub async fn manual_unload(&self, force: bool) -> UnloadReport {
        let _switch_guard = self.switch_lock.lock().await;
        let entry = {
            let guard = self.active.read().await;
            guard.clone()
        };
        let Some(entry) = entry else {
            return UnloadReport {
                unloaded_model: None,
                was_loaded: false,
            };
        };

        self.set_phase(RuntimePhase::Unloading, Some(Arc::clone(&entry)));
        entry.switching_out.store(true, Ordering::Release);
        if !force {
            wait_for_drain(&entry).await;
        }
        {
            let mut w = self.active.write().await;
            if w.as_ref().is_some_and(|e| Arc::ptr_eq(e, &entry)) {
                w.take();
            }
        }
        let model_name = entry.model_id.clone();
        info!(model = %model_name, force, "manual unload requested");
        stop_entry(&entry).await;
        self.set_phase(RuntimePhase::Idle, None);
        UnloadReport {
            unloaded_model: Some(model_name),
            was_loaded: true,
        }
    }

    /// Unloads the active model if `active_requests == 0` and idle duration >= `idle_timeout_sec`.
    pub async fn unload_if_idle(&self) -> bool {
        let idle_timeout_ms = self.config.server.idle_timeout_sec.saturating_mul(1000);
        if idle_timeout_ms == 0 {
            return false;
        }
        let Ok(_switch_guard) = self.switch_lock.try_lock() else {
            return false;
        };
        let to_stop = {
            let mut w = self.active.write().await;
            let Some(entry) = w.as_ref() else {
                return false;
            };
            if entry.active_requests.load(Ordering::Acquire) > 0 {
                return false;
            }
            let last = entry.last_finished_ms.load(Ordering::Acquire);
            if self.now_ms().saturating_sub(last) < idle_timeout_ms {
                return false;
            }
            entry.switching_out.store(true, Ordering::Release);
            w.take()
        };

        if let Some(entry) = to_stop {
            self.set_phase(RuntimePhase::Unloading, Some(Arc::clone(&entry)));
            info!(
                model = %entry.model_id,
                idle_timeout_sec = self.config.server.idle_timeout_sec,
                "unloading idle model"
            );
            stop_entry(&entry).await;
            self.set_phase(RuntimePhase::Idle, None);
            return true;
        }
        false
    }

    /// Spawns the background idle-unload watcher task.
    pub fn spawn_idle_watcher(
        self: &Arc<Self>,
        mut shutdown_rx: watch::Receiver<bool>,
    ) -> JoinHandle<()> {
        let sup = Arc::clone(self);
        let interval = sup.opts.idle_check_interval;
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.tick().await;
            loop {
                tokio::select! {
                    _ = ticker.tick() => {
                        let _ = sup.unload_if_idle().await;
                    }
                    res = shutdown_rx.changed() => {
                        if res.is_err() || *shutdown_rx.borrow() {
                            break;
                        }
                    }
                }
            }
        })
    }

    /// Spawns the background Auto-Yield, deferred-yield drain, and post-first-request WDDM checker task.
    pub fn spawn_auto_yield_watcher(
        self: &Arc<Self>,
        mut shutdown_rx: watch::Receiver<bool>,
    ) -> JoinHandle<()> {
        let sup = Arc::clone(self);
        let poll = Duration::from_secs(sup.config.auto_yield.poll_interval_sec.max(1))
            .min(sup.opts.auto_yield_poll_interval.max(Duration::from_millis(50)));
        let yield_notify = Arc::clone(&sup.yield_notify);
        let wddm_notify = Arc::clone(&sup.wddm_recheck_notify);
        tokio::spawn(async move {
            let mut evaluator = AutoYieldEvaluator::new(&sup.config.auto_yield);
            let mut ticker = tokio::time::interval(poll);
            ticker.tick().await;
            loop {
                tokio::select! {
                    _ = ticker.tick() => {
                        let _ = sup.run_auto_yield_tick(&mut evaluator).await;
                    }
                    _ = yield_notify.notified() => {
                        let _ = sup.unload_if_yield_pending().await;
                    }
                    _ = wddm_notify.notified() => {
                        let entry = sup.active.read().await.clone();
                        if let Some(e) = entry {
                            sup.check_and_calibrate_wddm(&e);
                        }
                    }
                    res = shutdown_rx.changed() => {
                        if res.is_err() || *shutdown_rx.borrow() {
                            break;
                        }
                    }
                }
            }
        })
    }

    /// Stops any active backend process during graceful shutdown.
    pub async fn shutdown(&self) {
        let _switch_guard = self.switch_lock.lock().await;
        let entry = {
            let mut w = self.active.write().await;
            w.take()
        };
        if let Some(e) = entry {
            self.set_phase(RuntimePhase::Unloading, Some(Arc::clone(&e)));
            info!(model = %e.model_id, "shutting down active llama-server");
            stop_entry(&e).await;
            self.set_phase(RuntimePhase::Idle, None);
        }
    }

    fn create_lease(&self, entry: &Arc<ActiveModelEntry>) -> ModelLease {
        entry.active_requests.fetch_add(1, Ordering::AcqRel);
        let state = entry.snapshot(self.now_ms());
        ModelLease {
            state,
            active_requests: Arc::clone(&entry.active_requests),
            last_finished_ms: Arc::clone(&entry.last_finished_ms),
            drain_notify: Arc::clone(&entry.drain_notify),
            yield_pending: Arc::clone(&entry.yield_pending),
            yield_notify: Arc::clone(&entry.yield_notify),
            first_request_checked: Arc::clone(&entry.first_request_checked),
            wddm_recheck_notify: Arc::clone(&entry.wddm_recheck_notify),
            epoch: self.epoch,
        }
    }

    fn query_vram(&self) -> Result<VramInfo, SupervisorError> {
        self.vram
            .query_gpu(self.config.solver.gpu_index)
            .map_err(|e| SupervisorError::GpuError(format!("{e:#}")))
    }

    async fn wait_for_vram_settle(&self, expected_free: u64) {
        if self.opts.vram_settle_timeout.is_zero() {
            return;
        }
        let initial_free = self
            .vram
            .query_gpu(self.config.solver.gpu_index)
            .map(|i| i.free_bytes)
            .unwrap_or(0);
        let deadline = Instant::now() + self.opts.vram_settle_timeout;
        let mut prev_free: Option<u64> = None;
        while Instant::now() < deadline {
            if let Ok(info) = self.vram.query_gpu(self.config.solver.gpu_index) {
                if info.free_bytes >= expected_free.saturating_sub(256 * MIB) {
                    return;
                }
                let reclaimed = info.free_bytes > initial_free.saturating_add(16 * MIB);
                if reclaimed
                    && prev_free.is_some_and(|p| info.free_bytes <= p.saturating_add(16 * MIB))
                {
                    return;
                }
                prev_free = Some(info.free_bytes);
            }
            tokio::time::sleep(self.opts.vram_poll_interval).await;
        }
    }
}

async fn wait_for_drain(entry: &ActiveModelEntry) {
    loop {
        let notified = entry.drain_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if entry.active_requests.load(Ordering::Acquire) == 0 {
            return;
        }
        notified.await;
    }
}

async fn stop_entry(entry: &ActiveModelEntry) {
    let mut proc_guard = entry.process.lock().await;
    if let Some(mut running) = proc_guard.take() {
        if let Err(e) = running.stop().await {
            error!(model = %entry.model_id, error = %e, "error stopping backend process");
        }
    }
}
