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

use crate::benchmark::{
    BenchProgressStage, BenchmarkEngine, BenchmarkEnvironment, BenchmarkFailure, BenchmarkRequest,
    BenchmarkSpec,
};
use crate::config::{AppConfig, ModelProfile, PresetProfile, ResolvedAuth};
use crate::discovery::{
    DiscoveryStatusSummary, DownloadManager, FitVerdict, HfClient, ModelCatalog, ModelSource,
    ScanSummary,
};
use crate::doctor::probe_backend_binary;
use crate::gguf::{estimate_mmproj_bytes, GgufModelInfo};
use crate::hardware::{HardwareProfile, VramTier};
use crate::host::{HostTelemetry, RealHostTelemetry};
use crate::performance::{
    ConfidenceLevel, PerfFeatures, PerformanceModel, PerformancePrediction, PredictionMethod,
};
use crate::solver::{
    compute_auto_threads, solve_with_capabilities, solve_with_options, MmprojSpec, OffloadStrategy,
    SolveCapabilities, SolveResult, MIB,
};
use crate::storage::{
    compute_model_fingerprint, total_shard_file_bytes, ProfileKey, ProfileStore,
    StoredBenchmarkEntry, TunedProfile,
};
use crate::supervisor::autoyield::{
    unix_timestamp_now, AutoYieldEvaluator, AutoYieldEvent, AutoYieldStatus, ProcessInspector,
    SystemProcessInspector,
};
use crate::supervisor::gamelock::{GameLockState, GameLockStatus, LockBlockInfo};
use crate::supervisor::wddm::{check_spillover, CalibrationStore, TimingsSample};
use crate::tuner::tier_policy::detect_windows_wddm;
use crate::tuner::types::bytes_to_mb;
use crate::tuner::{
    detect_extra_args_conflicts, AutoTuner, BackendCapabilities, CandidatePhase,
    OptimizeProgressEvent, OptimizeRequest, PredictionAccuracySummary, TrialRecord, TrialStatus,
    TuningBudget, TuningConfig, TuningGoal,
};
use crate::vram::{select_gpu_index, VramInfo, VramProvider};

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
    Optimizing,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OptimizeJobMode {
    #[default]
    Optimize,
    Bench,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OptimizeJobStatus {
    Idle,
    Running,
    Completed,
    CancelledByUser,
    CancelledByGameLock,
    Failed,
}

fn default_optimize_budget() -> Option<TuningBudget> {
    Some(TuningBudget::Quick)
}

fn default_optimize_goal() -> Option<TuningGoal> {
    Some(TuningGoal::Balanced)
}

fn default_true_bool() -> bool {
    true
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct OptimizeStartParams {
    pub model: String,
    #[serde(default)]
    pub mode: OptimizeJobMode,
    #[serde(default)]
    pub preset: Option<String>,
    #[serde(default = "default_optimize_budget")]
    pub budget: Option<TuningBudget>,
    #[serde(default = "default_optimize_goal")]
    pub goal: Option<TuningGoal>,
    #[serde(default)]
    pub max_trials: Option<usize>,
    #[serde(default)]
    pub no_model_prune: bool,
    #[serde(default)]
    pub runs: Option<u32>,
    #[serde(default = "default_true_bool")]
    pub apply: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct OptimizeStartReport {
    pub job_id: String,
    pub status: OptimizeJobStatus,
    pub model: String,
    pub mode: OptimizeJobMode,
}

#[derive(Debug, Clone, Serialize)]
pub struct OptimizeCancelReport {
    pub status: String,
    pub job_id: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct OptimizeJobSnapshot {
    pub job_id: String,
    pub model: String,
    pub mode: OptimizeJobMode,
    pub preset: Option<String>,
    pub budget: Option<TuningBudget>,
    pub goal: Option<TuningGoal>,
    pub status: OptimizeJobStatus,
    pub started_at_utc: Option<String>,
    pub finished_at_utc: Option<String>,
    pub elapsed_sec: u64,
    pub eta_sec: Option<u64>,
    pub current_phase: Option<String>,
    pub current_trial_index: Option<usize>,
    pub total_planned_trials: usize,
    pub current_stage: Option<String>,
    pub current_label: Option<String>,
    pub extra_args_warnings: Vec<String>,
    pub trials: Vec<TrialRecord>,
    pub winner_trial_index: Option<usize>,
    pub saved_profile_id: Option<String>,
    pub speedup_decode_pct: Option<f64>,
    pub speedup_prefill_pct: Option<f64>,
    pub prediction_accuracy: Option<PredictionAccuracySummary>,
    pub error: Option<String>,
}

impl OptimizeJobSnapshot {
    pub fn idle() -> Self {
        Self {
            job_id: String::new(),
            model: String::new(),
            mode: OptimizeJobMode::Optimize,
            preset: None,
            budget: None,
            goal: None,
            status: OptimizeJobStatus::Idle,
            started_at_utc: None,
            finished_at_utc: None,
            elapsed_sec: 0,
            eta_sec: None,
            current_phase: None,
            current_trial_index: None,
            total_planned_trials: 0,
            current_stage: None,
            current_label: None,
            extra_args_warnings: Vec::new(),
            trials: Vec::new(),
            winner_trial_index: None,
            saved_profile_id: None,
            speedup_decode_pct: None,
            speedup_prefill_pct: None,
            prediction_accuracy: None,
            error: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminOptimizationSummary {
    pub running: bool,
    pub job_id: String,
    pub model: String,
    pub mode: OptimizeJobMode,
    pub status: OptimizeJobStatus,
    pub completed_trials: usize,
    pub total_planned_trials: usize,
    pub current_stage: Option<String>,
    pub elapsed_sec: u64,
    pub eta_sec: Option<u64>,
    pub best_decode_tps: Option<f64>,
}

struct OptimizeJobManager {
    snapshot: OptimizeJobSnapshot,
    started_instant: Option<Instant>,
    trial_started_at: Option<Instant>,
    executed_durations_ms: Vec<u64>,
    all_durations_ms: Vec<u64>,
    cancel_tx: Option<watch::Sender<bool>>,
    cancel_reason: Option<OptimizeJobStatus>,
    done_tx: Option<watch::Sender<bool>>,
    next_job_seq: u64,
    current_best_decode_tps: Option<f64>,
}

impl OptimizeJobManager {
    fn new() -> Self {
        Self {
            snapshot: OptimizeJobSnapshot::idle(),
            started_instant: None,
            trial_started_at: None,
            executed_durations_ms: Vec::new(),
            all_durations_ms: Vec::new(),
            cancel_tx: None,
            cancel_reason: None,
            done_tx: None,
            next_job_seq: 0,
            current_best_decode_tps: None,
        }
    }

    fn is_running(&self) -> bool {
        self.snapshot.status == OptimizeJobStatus::Running
    }

    fn running_model(&self) -> Option<String> {
        self.is_running().then(|| self.snapshot.model.clone())
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_job(
        &mut self,
        model: String,
        mode: OptimizeJobMode,
        preset: Option<String>,
        budget: Option<TuningBudget>,
        goal: Option<TuningGoal>,
        total_planned_trials: usize,
        extra_args_warnings: Vec<String>,
    ) -> (String, watch::Receiver<bool>) {
        self.next_job_seq = self.next_job_seq.saturating_add(1);
        let job_id = format!("opt-{}", self.next_job_seq);
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let (done_tx, _done_rx) = watch::channel(false);
        self.started_instant = Some(Instant::now());
        self.trial_started_at = None;
        self.executed_durations_ms.clear();
        self.all_durations_ms.clear();
        self.cancel_tx = Some(cancel_tx);
        self.cancel_reason = None;
        self.done_tx = Some(done_tx);
        self.current_best_decode_tps = None;
        self.snapshot = OptimizeJobSnapshot {
            job_id: job_id.clone(),
            model,
            mode,
            preset,
            budget,
            goal,
            status: OptimizeJobStatus::Running,
            started_at_utc: Some(chrono::Utc::now().to_rfc3339()),
            finished_at_utc: None,
            elapsed_sec: 0,
            eta_sec: None,
            current_phase: None,
            current_trial_index: None,
            total_planned_trials,
            current_stage: Some("Preparing".to_string()),
            current_label: None,
            extra_args_warnings,
            trials: Vec::new(),
            winner_trial_index: None,
            saved_profile_id: None,
            speedup_decode_pct: None,
            speedup_prefill_pct: None,
            prediction_accuracy: None,
            error: None,
        };
        (job_id, cancel_rx)
    }

    fn apply_progress(&mut self, event: OptimizeProgressEvent) {
        if !self.is_running() {
            return;
        }
        match event {
            OptimizeProgressEvent::Planned {
                total_trials,
                extra_args_warnings,
            } => {
                self.snapshot.total_planned_trials = total_trials;
                self.snapshot.extra_args_warnings = extra_args_warnings;
            }
            OptimizeProgressEvent::TrialStarted {
                trial_index,
                phase,
                label,
            } => {
                let phase_name = match phase {
                    CandidatePhase::Baseline => "baseline",
                    CandidatePhase::Phase1Coarse => "phase1_coarse",
                    CandidatePhase::Phase2Fine => "phase2_fine",
                };
                self.snapshot.current_trial_index = Some(trial_index);
                self.snapshot.current_phase = Some(phase_name.to_string());
                self.snapshot.current_label = Some(label);
                self.snapshot.current_stage = Some("Starting".to_string());
                self.trial_started_at = Some(Instant::now());
            }
            OptimizeProgressEvent::TrialStage { trial_index, stage } => {
                self.snapshot.current_trial_index = Some(trial_index);
                self.snapshot.current_stage = Some(stage.display_label());
            }
            OptimizeProgressEvent::TrialFinished {
                trial,
                current_best_index,
                current_best_decode_tps,
            } => {
                let dur_ms = self
                    .trial_started_at
                    .take()
                    .map(|t| t.elapsed().as_millis() as u64)
                    .unwrap_or(0);
                self.all_durations_ms.push(dur_ms);
                if matches!(trial.status, TrialStatus::Ok | TrialStatus::Failed) {
                    self.executed_durations_ms.push(dur_ms);
                }
                self.snapshot.trials.push(trial);
                self.snapshot.winner_trial_index = current_best_index;
                self.current_best_decode_tps = current_best_decode_tps;
                self.snapshot.current_stage = None;
            }
        }
    }

    fn request_cancel(
        &mut self,
        reason: OptimizeJobStatus,
    ) -> Option<(String, watch::Receiver<bool>)> {
        if !self.is_running() {
            return None;
        }
        // Game Lock always takes precedence over manual user cancellation reason.
        if reason == OptimizeJobStatus::CancelledByGameLock || self.cancel_reason.is_none() {
            self.cancel_reason = Some(reason);
        }
        if let Some(tx) = self.cancel_tx.as_ref() {
            let _ = tx.send(true);
        }
        let rx = self.done_tx.as_ref().map(|tx| tx.subscribe())?;
        Some((self.snapshot.job_id.clone(), rx))
    }

    fn cancel_reason(&self) -> Option<OptimizeJobStatus> {
        self.cancel_reason
    }

    fn compute_eta_sec(&self) -> Option<u64> {
        if !self.is_running() || self.snapshot.trials.is_empty() {
            return None;
        }
        let remaining = self
            .snapshot
            .total_planned_trials
            .saturating_sub(self.snapshot.trials.len());
        if remaining == 0 {
            return Some(0);
        }
        let src = if !self.executed_durations_ms.is_empty() {
            &self.executed_durations_ms
        } else {
            &self.all_durations_ms
        };
        if src.is_empty() {
            return None;
        }
        let sum: u64 = src.iter().sum();
        let avg_ms = sum as f64 / src.len() as f64;
        Some(((avg_ms * remaining as f64) / 1000.0).ceil() as u64)
    }

    fn snapshot(&self) -> OptimizeJobSnapshot {
        let mut snap = self.snapshot.clone();
        if self.is_running() {
            snap.elapsed_sec = self
                .started_instant
                .map(|t| t.elapsed().as_secs())
                .unwrap_or(0);
            snap.eta_sec = self.compute_eta_sec();
        } else {
            snap.eta_sec = None;
        }
        snap
    }

    fn summary(&self) -> Option<AdminOptimizationSummary> {
        if self.snapshot.status == OptimizeJobStatus::Idle && self.snapshot.job_id.is_empty() {
            return None;
        }
        let snap = self.snapshot();
        Some(AdminOptimizationSummary {
            running: snap.status == OptimizeJobStatus::Running,
            job_id: snap.job_id,
            model: snap.model,
            mode: snap.mode,
            status: snap.status,
            completed_trials: snap.trials.len(),
            total_planned_trials: snap.total_planned_trials,
            current_stage: snap.current_stage,
            elapsed_sec: snap.elapsed_sec,
            eta_sec: snap.eta_sec,
            best_decode_tps: self.current_best_decode_tps,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_job(
        &mut self,
        status: OptimizeJobStatus,
        saved_profile_id: Option<String>,
        winner_trial_index: Option<usize>,
        speedup_decode_pct: Option<f64>,
        speedup_prefill_pct: Option<f64>,
        prediction_accuracy: Option<PredictionAccuracySummary>,
        error: Option<String>,
    ) {
        if !self.is_running() {
            return;
        }
        let final_status = match self.cancel_reason {
            Some(OptimizeJobStatus::CancelledByGameLock) => OptimizeJobStatus::CancelledByGameLock,
            Some(r)
                if matches!(
                    status,
                    OptimizeJobStatus::CancelledByUser | OptimizeJobStatus::Completed
                ) =>
            {
                r
            }
            _ => status,
        };
        let elapsed = self
            .started_instant
            .take()
            .map(|t| t.elapsed().as_secs())
            .unwrap_or(self.snapshot.elapsed_sec);
        self.trial_started_at = None;
        self.cancel_tx = None;
        self.cancel_reason = None;
        self.snapshot.status = final_status;
        self.snapshot.elapsed_sec = elapsed;
        self.snapshot.eta_sec = None;
        self.snapshot.finished_at_utc = Some(chrono::Utc::now().to_rfc3339());
        self.snapshot.current_stage = None;
        self.snapshot.current_label = None;
        if winner_trial_index.is_some() {
            self.snapshot.winner_trial_index = winner_trial_index;
        }
        if saved_profile_id.is_some() {
            self.snapshot.saved_profile_id = saved_profile_id;
        }
        if speedup_decode_pct.is_some() {
            self.snapshot.speedup_decode_pct = speedup_decode_pct;
        }
        if speedup_prefill_pct.is_some() {
            self.snapshot.speedup_prefill_pct = speedup_prefill_pct;
        }
        if prediction_accuracy.is_some() {
            self.snapshot.prediction_accuracy = prediction_accuracy;
        }
        self.snapshot.error = error;
        if let Some(done_tx) = self.done_tx.take() {
            let _ = done_tx.send(true);
        }
    }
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
    pub strategy: String,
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
    pub mmproj_enabled: bool,
    pub mmproj_vram_mb: f64,
    pub mmproj_offload_cpu: bool,
    pub predicted_vram_mb: f64,
    pub actual_vram_mb: Option<f64>,
    pub base_reserve_mb: u64,
    pub calibrated_extra_reserve_mb: u64,
    pub tuned_applied: bool,
    pub tuned_profile_id: Option<String>,
    pub tuned_speedup_pct: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminGpuProcess {
    pub pid: u32,
    pub name: Option<String>,
    pub used_vram_mb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    pub ignored: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminGpuStatus {
    pub index: u32,
    pub name: String,
    pub total_mb: f64,
    pub used_mb: f64,
    pub free_mb: f64,
    pub vram_tier: VramTier,
    pub driver_version: Option<String>,
    pub temperature_c: Option<u32>,
    pub processes: Vec<AdminGpuProcess>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminHostStatus {
    pub ram_total_mb: f64,
    pub ram_free_mb: f64,
    pub physical_cores: u32,
    pub logical_cores: u32,
    pub auto_threads_t: u32,
    pub auto_threads_tb: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminTunedSummary {
    pub profile_id: String,
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub ttft_ms: f64,
    pub speedup_pct: f64,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminModelPrediction {
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub vram_mb: f64,
    pub oom_risk: f64,
    pub confidence: f64,
    pub confidence_level: ConfidenceLevel,
    pub method: PredictionMethod,
    pub supporting_samples: usize,
}

impl From<&PerformancePrediction> for AdminModelPrediction {
    fn from(p: &PerformancePrediction) -> Self {
        Self {
            decode_tps: p.predicted_decode_tps,
            prefill_tps: p.predicted_prefill_tps,
            vram_mb: p.predicted_vram_mb,
            oom_risk: p.oom_risk,
            confidence: p.confidence,
            confidence_level: p.confidence_level,
            method: p.method,
            supporting_samples: p.supporting_samples,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminPredictResponse {
    pub model_id: String,
    pub gpu_name: Option<String>,
    pub vram_tier: VramTier,
    pub strategy: String,
    pub context_size: u32,
    pub prediction: PerformancePrediction,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminModelInfo {
    pub id: String,
    pub backend: String,
    pub desired_ctx: u32,
    pub mmproj_enabled: bool,
    pub file_size_gb: Option<f64>,
    pub source: ModelSource,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fit_verdict: Option<FitVerdict>,
    pub tuned: bool,
    pub tuned_summary: Option<AdminTunedSummary>,
    pub prediction: Option<AdminModelPrediction>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminProfileItem {
    pub compatible: bool,
    #[serde(flatten)]
    pub profile: TunedProfile,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProfileResetReport {
    pub scope: String,
    pub model: Option<String>,
    pub removed_count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminSecurityStatus {
    pub auth_enabled: bool,
    pub admin_localhost_only: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminWddmStatus {
    pub spillover_suspected_on_current: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spillover_reason: Option<String>,
    pub calibration_overrides_mb: BTreeMap<String, u64>,
    pub decay_after_clean_runs: u32,
    pub decay_step_mb: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct AdminTelemetry {
    pub last_prompt_tok_s: Option<f64>,
    pub last_gen_tok_s: Option<f64>,
    pub baseline_gen_tok_s: Option<f64>,
    pub speed_drop_streak: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminPresetItem {
    pub id: String,
    pub label: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct PresetSetReport {
    pub active_preset: String,
    pub unloaded_model: Option<String>,
    pub was_loaded: bool,
    pub available_presets: Vec<AdminPresetItem>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdminStatus {
    pub version: String,
    pub state: RuntimePhase,
    pub active_model: Option<AdminActiveModel>,
    pub launch_plan: Option<AdminLaunchPlan>,
    pub gpu: Option<AdminGpuStatus>,
    pub host: AdminHostStatus,
    pub models: Vec<AdminModelInfo>,
    pub auto_yield: AutoYieldStatus,
    pub wddm_guard: AdminWddmStatus,
    pub telemetry: AdminTelemetry,
    pub game_lock: GameLockStatus,
    pub active_preset: String,
    pub available_presets: Vec<AdminPresetItem>,
    pub security: AdminSecurityStatus,
    pub discovery: DiscoveryStatusSummary,
    #[serde(default)]
    pub optimization: Option<AdminOptimizationSummary>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ManualLockReport {
    pub state: String,
    pub locked: bool,
    pub mode: crate::supervisor::gamelock::GameLockMode,
    pub reasons: Vec<String>,
    pub cooldown_remaining_sec: Option<u64>,
    pub expires_in_sec: Option<u64>,
    pub unloaded_model: Option<String>,
    pub cancelled_load: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct UnloadReport {
    pub unloaded_model: Option<String>,
    pub was_loaded: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct CalibrationResetReport {
    pub scope: String,
    pub model: Option<String>,
    pub removed_overrides_keys: Vec<String>,
    pub removed_baseline_keys: Vec<String>,
    pub calibration_overrides_mb: BTreeMap<String, u64>,
}

#[derive(Debug)]
pub enum SupervisorError {
    ModelNotFound(String),
    InvalidPreset(String),
    GpuLocked(LockBlockInfo),
    OptimizingInProgress {
        model_id: String,
    },
    Busy {
        reason: String,
    },
    Cancelled {
        model_id: String,
        reason: String,
    },
    InsufficientVram {
        model_id: String,
        reason: String,
    },
    BackendStartFailed {
        model_id: String,
        reason: String,
    },
    BackendTimeout {
        model_id: String,
        timeout_sec: u64,
        reason: String,
    },
    MetadataError {
        model_id: String,
        reason: String,
    },
    GpuError(String),
}

impl std::fmt::Display for SupervisorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ModelNotFound(id) => write!(f, "model '{id}' not found in configuration"),
            Self::InvalidPreset(id) => write!(f, "preset '{id}' not found in configuration"),
            Self::GpuLocked(info) => write!(f, "{}", info.message()),
            Self::OptimizingInProgress { model_id } => {
                write!(f, "Model optimization in progress for '{model_id}'")
            }
            Self::Busy { reason } => write!(f, "{reason}"),
            Self::Cancelled { model_id, reason } => {
                write!(f, "load cancelled for model '{model_id}': {reason}")
            }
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

#[derive(Clone)]
pub struct BackendLaunchSpec {
    pub model_id: String,
    pub backend_name: String,
    pub executable: PathBuf,
    pub port: u16,
    pub args: Vec<String>,
    pub startup_timeout: Duration,
    /// When set, pins `llama-server` to this NVML GPU via `CUDA_DEVICE_ORDER=PCI_BUS_ID`
    /// and `CUDA_VISIBLE_DEVICES=<idx>`.
    pub visible_gpu_index: Option<u32>,
    /// Optional ephemeral per-launch `--api-key` passed to `llama-server` (never logged or serialized).
    pub api_key: Option<String>,
}

impl std::fmt::Debug for BackendLaunchSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BackendLaunchSpec")
            .field("model_id", &self.model_id)
            .field("backend_name", &self.backend_name)
            .field("executable", &self.executable)
            .field("port", &self.port)
            .field("args", &redact_cli_args_for_log(&self.args))
            .field("startup_timeout", &self.startup_timeout)
            .field("visible_gpu_index", &self.visible_gpu_index)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

/// Generates a 256-bit cryptographically secure hex API key using the OS CSPRNG.
pub fn generate_ephemeral_api_key() -> Result<String> {
    let mut bytes = [0u8; 32];
    fill_os_random(&mut bytes)?;
    let mut hex = String::with_capacity(64);
    for b in bytes {
        hex.push_str(&format!("{b:02x}"));
    }
    Ok(hex)
}

#[cfg(windows)]
fn fill_os_random(buf: &mut [u8]) -> Result<()> {
    #[link(name = "advapi32")]
    extern "system" {
        fn SystemFunction036(random_buffer: *mut u8, random_buffer_length: u32) -> u8;
    }
    let len = u32::try_from(buf.len()).context("random buffer length overflow")?;
    // SAFETY: `buf` is valid writable memory of `len` bytes.
    let ok = unsafe { SystemFunction036(buf.as_mut_ptr(), len) };
    if ok == 0 {
        anyhow::bail!("OS CSPRNG (SystemFunction036) failed");
    }
    Ok(())
}

#[cfg(unix)]
fn fill_os_random(buf: &mut [u8]) -> Result<()> {
    use std::io::Read;
    let mut f = std::fs::File::open("/dev/urandom")
        .context("failed to open /dev/urandom for ephemeral API key")?;
    f.read_exact(buf)
        .context("failed to read random bytes from /dev/urandom")?;
    Ok(())
}

#[cfg(not(any(windows, unix)))]
fn fill_os_random(_buf: &mut [u8]) -> Result<()> {
    anyhow::bail!("CSPRNG unavailable on this platform")
}

/// Redacts `--api-key <secret>` values before emitting CLI args to logs.
pub fn redact_cli_args_for_log(args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut redact_next = false;
    for a in args {
        if redact_next {
            out.push("<redacted>".to_string());
            redact_next = false;
            continue;
        }
        if a == "--api-key" {
            out.push(a.clone());
            redact_next = true;
        } else if a.starts_with("--api-key=") {
            out.push("--api-key=<redacted>".to_string());
        } else {
            out.push(a.clone());
        }
    }
    out
}

#[async_trait]
pub trait RunningBackend: Send + Sync {
    fn base_url(&self) -> &str;
    fn port(&self) -> u16;
    fn pid(&self) -> Option<u32> {
        None
    }
    /// Returns the ephemeral bearer key configured on this backend process, if any.
    fn api_key(&self) -> Option<&str> {
        None
    }
    /// Non-blocking check whether the underlying backend process has exited unexpectedly.
    /// Returns `Some(reason)` when confirmed dead, or `None` while still alive.
    fn check_exited(&mut self) -> Option<String> {
        None
    }
    async fn stop(&mut self) -> Result<()>;
}

#[async_trait]
pub trait BackendRunner: Send + Sync {
    async fn start(
        &self,
        spec: &BackendLaunchSpec,
    ) -> Result<Box<dyn RunningBackend>, SupervisorError>;

    /// Starts the backend while listening for mid-load cancellation via `cancel_rx`.
    /// Default implementation races `start()` against `cancel_rx` using `tokio::select!`.
    async fn start_cancellable(
        &self,
        spec: &BackendLaunchSpec,
        mut cancel_rx: watch::Receiver<bool>,
    ) -> Result<Box<dyn RunningBackend>, SupervisorError> {
        tokio::select! {
            biased;
            _ = wait_for_cancel(&mut cancel_rx) => {
                Err(SupervisorError::Cancelled {
                    model_id: spec.model_id.clone(),
                    reason: "cancelled mid-load".to_string(),
                })
            }
            res = self.start(spec) => res,
        }
    }

    /// Starts the backend while writing its OS PID into `pid_out` immediately after spawn
    /// (before model loading finishes) so resource monitors never misclassify it as foreign.
    async fn start_cancellable_with_pid(
        &self,
        spec: &BackendLaunchSpec,
        cancel_rx: watch::Receiver<bool>,
        pid_out: Arc<std::sync::atomic::AtomicU32>,
    ) -> Result<Box<dyn RunningBackend>, SupervisorError> {
        let res = self.start_cancellable(spec, cancel_rx).await;
        if let Ok(ref b) = res {
            if let Some(pid) = b.pid() {
                pid_out.store(pid, Ordering::Release);
            }
        }
        res
    }
}

async fn wait_for_cancel(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    loop {
        if rx.changed().await.is_err() {
            // Sender dropped without cancelling; never fire spuriously.
            std::future::pending::<()>().await;
        }
        if *rx.borrow() {
            return;
        }
    }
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
    let listener =
        TcpListener::bind("127.0.0.1:0").context("failed to bind ephemeral port on 127.0.0.1:0")?;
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
            let _ = tokio::time::timeout(std::time::Duration::from_secs(5), child.wait()).await;
            Ok(())
        }

        /// Resumes all suspended threads belonging to `pid` after assigning to the Job Object.
        pub fn resume_process_threads(pid: u32) -> Result<()> {
            use windows_sys::Win32::System::Diagnostics::ToolHelp::{
                CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD,
                THREADENTRY32,
            };
            use windows_sys::Win32::System::Threading::{
                OpenThread, ResumeThread, THREAD_SUSPEND_RESUME,
            };

            // SAFETY: takes a read-only thread snapshot; handle is closed unconditionally below.
            let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
            if snap.is_null() || snap == INVALID_HANDLE_VALUE {
                bail!(
                    "CreateToolhelp32Snapshot(THREAD) failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            let mut te: THREADENTRY32 = unsafe { std::mem::zeroed() };
            te.dwSize = size_of::<THREADENTRY32>() as u32;
            let mut resumed = 0u32;
            let mut ok = unsafe { Thread32First(snap, &mut te) };
            while ok != 0 {
                if te.th32OwnerProcessID == pid {
                    let th = unsafe { OpenThread(THREAD_SUSPEND_RESUME, 0, te.th32ThreadID) };
                    if !th.is_null() {
                        unsafe {
                            ResumeThread(th);
                            CloseHandle(th);
                        }
                        resumed += 1;
                    }
                }
                ok = unsafe { Thread32Next(snap, &mut te) };
            }
            unsafe {
                CloseHandle(snap);
            }
            if resumed == 0 {
                bail!("no threads resumed for spawned process pid {pid}");
            }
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
                // SAFETY: sending SIGTERM to our own child process group (created with process_group(0)).
                unsafe {
                    libc::killpg(pid as libc::pid_t, libc::SIGTERM);
                    libc::kill(pid as libc::pid_t, libc::SIGTERM);
                }
                match tokio::time::timeout(Duration::from_secs(5), child.wait()).await {
                    Ok(_) => return Ok(()),
                    Err(_) => {
                        unsafe {
                            libc::killpg(pid as libc::pid_t, libc::SIGKILL);
                        }
                        let _ = child.kill().await;
                        let _ = tokio::time::timeout(Duration::from_secs(5), child.wait()).await;
                        return Ok(());
                    }
                }
            }
            let _ = child.kill().await;
            let _ = tokio::time::timeout(Duration::from_secs(5), child.wait()).await;
            Ok(())
        }
    }

    impl Drop for ProcessGuard {
        fn drop(&mut self) {
            if let Some(pid) = self.pid.take() {
                // SAFETY: last-resort cleanup for owned child process group on drop.
                unsafe {
                    libc::killpg(pid as libc::pid_t, libc::SIGKILL);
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
    api_key: Option<String>,
    child: Option<Child>,
    /// Cached exit reason once `try_wait()` observes child termination.
    exit_reason: Option<String>,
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

    fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }

    fn check_exited(&mut self) -> Option<String> {
        if let Some(reason) = &self.exit_reason {
            return Some(reason.clone());
        }
        let child = self.child.as_mut()?;
        match child.try_wait() {
            Ok(Some(status)) => {
                let msg = format!("process exited unexpectedly with {status}");
                self.exit_reason = Some(msg.clone());
                Some(msg)
            }
            Ok(None) => None,
            Err(e) => {
                let msg = format!("failed polling child process status: {e}");
                self.exit_reason = Some(msg.clone());
                Some(msg)
            }
        }
    }

    async fn stop(&mut self) -> Result<()> {
        if let Some(mut child) = self.child.take() {
            if let Some(mut guard) = self.guard.take() {
                guard.terminate_and_wait(&mut child).await?;
                drop(guard);
            } else {
                let _ = child.kill().await;
                let _ = tokio::time::timeout(Duration::from_secs(5), child.wait()).await;
            }
        } else {
            self.guard.take();
        }
        for task in self._log_tasks.drain(..) {
            task.abort();
            let _ = tokio::time::timeout(Duration::from_millis(200), task).await;
        }
        Ok(())
    }
}

const MAX_CHILD_LOG_LINE_BYTES: usize = 64 * 1024;

/// Reads lines from an async byte stream without failing on non-UTF-8 / CP1251 bytes,
/// capping any single stored line at `MAX_CHILD_LOG_LINE_BYTES`.
pub async fn read_lossy_line<R>(
    reader: &mut BufReader<R>,
    buf: &mut Vec<u8>,
) -> std::io::Result<Option<String>>
where
    R: tokio::io::AsyncRead + Unpin,
{
    buf.clear();
    let mut saw_any = false;
    let mut truncated = false;
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            if !saw_any {
                return Ok(None);
            }
            break;
        }
        saw_any = true;
        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let chunk = &available[..nl_pos];
            let space = MAX_CHILD_LOG_LINE_BYTES.saturating_sub(buf.len());
            if space > 0 {
                let take = chunk.len().min(space);
                buf.extend_from_slice(&chunk[..take]);
                if chunk.len() > space {
                    truncated = true;
                }
            } else {
                truncated = true;
            }
            reader.consume(nl_pos + 1);
            break;
        } else {
            let chunk_len = available.len();
            let space = MAX_CHILD_LOG_LINE_BYTES.saturating_sub(buf.len());
            if space > 0 {
                let take = chunk_len.min(space);
                buf.extend_from_slice(&available[..take]);
                if chunk_len > space {
                    truncated = true;
                }
            } else {
                truncated = true;
            }
            reader.consume(chunk_len);
        }
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    let mut line = String::from_utf8_lossy(buf).into_owned();
    if truncated {
        line.push_str("...[truncated]");
    }
    Ok(Some(line))
}

/// Returns `true` when a `llama-server` stderr line looks like a real warning or error.
pub fn stderr_line_is_warning(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    [
        "error",
        "warn",
        "oom",
        "failed",
        "cuda error",
        "out of memory",
        "exception",
        "fatal",
        "assert",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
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

const MAX_PORT_BIND_RETRIES: u32 = 2;
const PORT_RACE_EXIT_WINDOW: Duration = Duration::from_secs(5);

fn is_port_in_use_error(log_tail: &str) -> bool {
    let lower = log_tail.to_ascii_lowercase();
    [
        "address already in use",
        "port is already in use",
        "unable to bind",
        "failed to bind",
        "bind failed",
        "could not bind",
        "eaddrinuse",
        "wsaeaddrinuse",
        "10048",
        "only one usage of each socket address",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

fn replace_port_arg(args: &mut [String], new_port: u16) -> bool {
    for i in 0..args.len().saturating_sub(1) {
        if args[i] == "--port" {
            args[i + 1] = new_port.to_string();
            return true;
        }
    }
    false
}

#[async_trait]
impl BackendRunner for LlamaServerRunner {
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
        cancel_rx: watch::Receiver<bool>,
    ) -> Result<Box<dyn RunningBackend>, SupervisorError> {
        self.start_cancellable_inner(spec, cancel_rx, None).await
    }

    async fn start_cancellable_with_pid(
        &self,
        spec: &BackendLaunchSpec,
        cancel_rx: watch::Receiver<bool>,
        pid_out: Arc<std::sync::atomic::AtomicU32>,
    ) -> Result<Box<dyn RunningBackend>, SupervisorError> {
        self.start_cancellable_inner(spec, cancel_rx, Some(pid_out))
            .await
    }
}

impl LlamaServerRunner {
    async fn start_cancellable_inner(
        &self,
        spec: &BackendLaunchSpec,
        mut cancel_rx: watch::Receiver<bool>,
        pid_out: Option<Arc<std::sync::atomic::AtomicU32>>,
    ) -> Result<Box<dyn RunningBackend>, SupervisorError> {
        let mut current_port = spec.port;
        let mut current_args = spec.args.clone();
        if let Some(ref key) = spec.api_key {
            if !key.is_empty()
                && !current_args
                    .iter()
                    .any(|a| a == "--api-key" || a.starts_with("--api-key="))
            {
                current_args.push("--api-key".to_string());
                current_args.push(key.clone());
            }
        }
        let mut attempt = 0u32;

        loop {
            if *cancel_rx.borrow() {
                return Err(SupervisorError::Cancelled {
                    model_id: spec.model_id.clone(),
                    reason: "cancelled before spawn".to_string(),
                });
            }

            let mut cmd = Command::new(&spec.executable);
            cmd.args(&current_args)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);

            if let Some(gpu_idx) = spec.visible_gpu_index {
                // Ensure NVML index ordering matches CUDA device selection on multi-GPU hosts.
                cmd.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
                cmd.env("CUDA_VISIBLE_DEVICES", gpu_idx.to_string());
            }

            #[cfg(windows)]
            {
                use windows_sys::Win32::System::Threading::{CREATE_NO_WINDOW, CREATE_SUSPENDED};
                cmd.creation_flags(CREATE_NO_WINDOW | CREATE_SUSPENDED);
            }
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                cmd.process_group(0);
            }

            info!(
                model = %spec.model_id,
                backend = %spec.backend_name,
                exe = %spec.executable.display(),
                port = current_port,
                attempt = attempt + 1,
                "spawning llama-server"
            );
            debug!(args = ?redact_cli_args_for_log(&current_args), "llama-server arguments");

            let spawn_started_at = Instant::now();
            let mut child = cmd
                .spawn()
                .map_err(|e| SupervisorError::BackendStartFailed {
                    model_id: spec.model_id.clone(),
                    reason: format!("failed to spawn '{}': {e}", spec.executable.display()),
                })?;
            let pid = child.id();
            if let (Some(out), Some(p)) = (&pid_out, pid) {
                out.store(p, Ordering::Release);
            }

            let mut guard = match platform::ProcessGuard::attach(&child) {
                Ok(g) => g,
                Err(e) => {
                    let _ = child.kill().await;
                    let _ = tokio::time::timeout(Duration::from_secs(5), child.wait()).await;
                    return Err(SupervisorError::BackendStartFailed {
                        model_id: spec.model_id.clone(),
                        reason: format!("failed to attach process guard: {e}"),
                    });
                }
            };
            #[cfg(windows)]
            if let Some(spawn_pid) = pid {
                if let Err(e) = platform::ProcessGuard::resume_process_threads(spawn_pid) {
                    let _ = guard.terminate_and_wait(&mut child).await;
                    return Err(SupervisorError::BackendStartFailed {
                        model_id: spec.model_id.clone(),
                        reason: format!("failed to resume spawned child threads: {e}"),
                    });
                }
            }

            let log_ring = Arc::new(StdMutex::new(VecDeque::with_capacity(STDERR_RING_CAPACITY)));
            let mut log_tasks = Vec::new();

            if let Some(stdout) = child.stdout.take() {
                let ring = Arc::clone(&log_ring);
                let mid = spec.model_id.clone();
                log_tasks.push(tokio::spawn(async move {
                    let mut reader = BufReader::new(stdout);
                    let mut buf = Vec::with_capacity(512);
                    while let Ok(Some(line)) = read_lossy_line(&mut reader, &mut buf).await {
                        debug!(model = %mid, target = "llama_stdout", "{line}");
                        push_log_line(&ring, line);
                    }
                }));
            }
            if let Some(stderr) = child.stderr.take() {
                let ring = Arc::clone(&log_ring);
                let mid = spec.model_id.clone();
                log_tasks.push(tokio::spawn(async move {
                    let mut reader = BufReader::new(stderr);
                    let mut buf = Vec::with_capacity(512);
                    while let Ok(Some(line)) = read_lossy_line(&mut reader, &mut buf).await {
                        if stderr_line_is_warning(&line) {
                            warn!(model = %mid, target = "llama_stderr", "{line}");
                        } else {
                            debug!(model = %mid, target = "llama_stderr", "{line}");
                        }
                        push_log_line(&ring, line);
                    }
                }));
            }

            let base_url = format!("http://127.0.0.1:{current_port}");
            let health_url = format!("{base_url}/health");
            let deadline = Instant::now() + spec.startup_timeout;

            let retry_with_new_port = loop {
                if *cancel_rx.borrow() {
                    info!(model = %spec.model_id, pid = ?pid, "load cancelled mid-flight; killing llama-server");
                    let _ = guard.terminate_and_wait(&mut child).await;
                    for task in log_tasks {
                        task.abort();
                    }
                    return Err(SupervisorError::Cancelled {
                        model_id: spec.model_id.clone(),
                        reason: "cancelled mid-load by Game Lock, admin unload, or shutdown"
                            .to_string(),
                    });
                }

                match child.try_wait() {
                    Ok(Some(status)) => {
                        for task in log_tasks {
                            let _ = tokio::time::timeout(Duration::from_millis(200), task).await;
                        }
                        let tail = dump_log_tail(&log_ring);
                        let early_port_race = !*cancel_rx.borrow()
                            && attempt < MAX_PORT_BIND_RETRIES
                            && spawn_started_at.elapsed() <= PORT_RACE_EXIT_WINDOW
                            && is_port_in_use_error(&tail);
                        if early_port_race {
                            if let Ok(new_port) = pick_free_local_port() {
                                if replace_port_arg(&mut current_args, new_port) {
                                    warn!(
                                        model = %spec.model_id,
                                        old_port = current_port,
                                        new_port = new_port,
                                        attempt = attempt + 1,
                                        "llama-server exited early due to port conflict; retrying with new port"
                                    );
                                    current_port = new_port;
                                    attempt += 1;
                                    break true;
                                }
                            }
                        }
                        return Err(SupervisorError::BackendStartFailed {
                            model_id: spec.model_id.clone(),
                            reason: format!("process exited early with status {status}: {tail}"),
                        });
                    }
                    Ok(None) => {}
                    Err(e) => {
                        let _ = guard.terminate_and_wait(&mut child).await;
                        return Err(SupervisorError::BackendStartFailed {
                            model_id: spec.model_id.clone(),
                            reason: format!("failed checking child status: {e}"),
                        });
                    }
                }

                let mut health_req = self.http.get(&health_url);
                if let Some(ref key) = spec.api_key {
                    if let Ok(mut hv) =
                        reqwest::header::HeaderValue::from_str(&format!("Bearer {key}"))
                    {
                        hv.set_sensitive(true);
                        health_req = health_req.header(reqwest::header::AUTHORIZATION, hv);
                    }
                }
                let health_res = tokio::select! {
                    biased;
                    _ = wait_for_cancel(&mut cancel_rx) => {
                        info!(model = %spec.model_id, pid = ?pid, "load cancelled during health poll; killing llama-server");
                        let _ = guard.terminate_and_wait(&mut child).await;
                        for task in log_tasks {
                            task.abort();
                        }
                        return Err(SupervisorError::Cancelled {
                            model_id: spec.model_id.clone(),
                            reason: "cancelled mid-load by Game Lock, admin unload, or shutdown".to_string(),
                        });
                    }
                    resp = health_req.send() => resp,
                };

                if let Ok(resp) = health_res {
                    if resp.status().is_success() {
                        // Confirm the child process is still alive before accepting /health (guards against stale port responders).
                        if matches!(child.try_wait(), Ok(None)) {
                            info!(model = %spec.model_id, port = current_port, pid = ?pid, "llama-server is ready");
                            return Ok(Box::new(LlamaServerProcess {
                                base_url,
                                port: current_port,
                                pid,
                                api_key: spec.api_key.clone(),
                                child: Some(child),
                                exit_reason: None,
                                guard: Some(guard),
                                _log_tasks: log_tasks,
                            }));
                        }
                    }
                    // 503 Service Unavailable is normal while weights are loading.
                    debug!(model = %spec.model_id, status = %resp.status(), "llama-server still loading");
                }

                if Instant::now() >= deadline {
                    let _ = guard.terminate_and_wait(&mut child).await;
                    let tail = dump_log_tail(&log_ring);
                    return Err(SupervisorError::BackendTimeout {
                        model_id: spec.model_id.clone(),
                        timeout_sec: spec.startup_timeout.as_secs(),
                        reason: tail,
                    });
                }

                tokio::select! {
                    biased;
                    _ = wait_for_cancel(&mut cancel_rx) => {
                        info!(model = %spec.model_id, pid = ?pid, "load cancelled while waiting to retry health; killing llama-server");
                        let _ = guard.terminate_and_wait(&mut child).await;
                        for task in log_tasks {
                            task.abort();
                        }
                        return Err(SupervisorError::Cancelled {
                            model_id: spec.model_id.clone(),
                            reason: "cancelled mid-load by Game Lock, admin unload, or shutdown".to_string(),
                        });
                    }
                    _ = tokio::time::sleep(HEALTH_POLL_INTERVAL) => {}
                }
            };

            if !retry_with_new_port {
                unreachable!();
            }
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
    api_key: Option<String>,
    started_at: Instant,
    plan: SolveResult,
    base_reserve_mb: u64,
    calibrated_extra_reserve_mb: u64,
    tuned_profile_id: Option<String>,
    tuned_speedup_pct: Option<f64>,
    free_before_bytes: u64,
    free_after_load_bytes: Arc<AtomicU64>,
    has_free_after_load: Arc<AtomicBool>,
    actual_vram_bytes: Arc<AtomicU64>,
    has_actual_vram: Arc<AtomicBool>,
    spillover_suspected: Arc<AtomicBool>,
    clean_run_recorded: Arc<AtomicBool>,
    first_request_checked: Arc<AtomicBool>,
    active_requests: Arc<AtomicUsize>,
    total_requests: Arc<AtomicU64>,
    last_finished_ms: Arc<AtomicU64>,
    drain_notify: Arc<Notify>,
    drain_cancel: Arc<AtomicBool>,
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
        let strategy = match &self.plan.strategy {
            OffloadStrategy::AllGpu => "AllGpu",
            OffloadStrategy::PerLayerEmbdCpu => "PerLayerEmbdCpu",
            OffloadStrategy::PartialMoeOffload { .. } => "PartialMoeOffload",
            OffloadStrategy::MoeDynamicCache { .. } => "MoeDynamicCache",
            OffloadStrategy::HybridMoeCache { .. } => "HybridMoeCache",
            OffloadStrategy::MoeExpertsCpu => "MoeExpertsCpu",
            OffloadStrategy::MoeAndPerLayerEmbdCpu => "MoeAndPerLayerEmbdCpu",
            OffloadStrategy::PartialLayers { .. } => "PartialLayers",
        }
        .to_string();
        AdminLaunchPlan {
            strategy,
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
            mmproj_enabled: self.plan.mmproj_enabled,
            mmproj_vram_mb: self.plan.mmproj_vram_mb,
            mmproj_offload_cpu: self.plan.mmproj_offload_cpu,
            predicted_vram_mb: self.plan.memory.total_projected_bytes as f64 / MIB as f64,
            actual_vram_mb: actual_mb,
            base_reserve_mb: self.base_reserve_mb,
            calibrated_extra_reserve_mb: self.calibrated_extra_reserve_mb,
            tuned_applied: self.tuned_profile_id.is_some(),
            tuned_profile_id: self.tuned_profile_id.clone(),
            tuned_speedup_pct: self.tuned_speedup_pct,
        }
    }
}

/// Lightweight snapshot readable without ever locking `switch_lock` or `active.write()`.
struct RuntimeSnapshot {
    phase: RuntimePhase,
    active_entry: Option<Arc<ActiveModelEntry>>,
    auto_yield: AutoYieldStatus,
    spillover_suspected_on_current: bool,
    spillover_reason: Option<String>,
    telemetry: AdminTelemetry,
    game_lock: GameLockState,
    active_preset: Option<String>,
}

struct CancelSlotGuard<'a> {
    slot: &'a StdMutex<Option<watch::Sender<bool>>>,
}

impl Drop for CancelSlotGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.slot.lock() {
            guard.take();
        }
    }
}

/// RAII guard ensuring `RuntimePhase::Loading` never remains stuck if the load future
/// is cancelled, dropped, or panics before transitioning to `Ready`.
struct LoadingPhaseGuard<'a> {
    supervisor: &'a Supervisor,
    active: bool,
}

impl<'a> LoadingPhaseGuard<'a> {
    fn arm(supervisor: &'a Supervisor) -> Self {
        Self {
            supervisor,
            active: true,
        }
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for LoadingPhaseGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            if let Ok(mut rt) = self.supervisor.runtime.write() {
                if rt.phase == RuntimePhase::Loading {
                    rt.phase = RuntimePhase::Idle;
                    rt.active_entry = None;
                    rt.spillover_suspected_on_current = false;
                    rt.spillover_reason = None;
                    rt.telemetry.speed_drop_streak = 0;
                }
            }
        }
    }
}

/// RAII guard protecting `entry.switching_out` and `RuntimePhase::Unloading` around `wait_for_drain`.
/// If the future is cancelled or panics before removing the entry from `active`, both
/// `switching_out = false` and `phase = Ready` are restored so the old model remains usable.
struct SwitchingOutGuard<'a> {
    supervisor: &'a Supervisor,
    entry: Arc<ActiveModelEntry>,
    active: bool,
}

impl<'a> SwitchingOutGuard<'a> {
    fn arm(supervisor: &'a Supervisor, entry: Arc<ActiveModelEntry>) -> Self {
        entry.switching_out.store(true, Ordering::Release);
        supervisor.set_phase(RuntimePhase::Unloading, Some(Arc::clone(&entry)));
        Self {
            supervisor,
            entry,
            active: true,
        }
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for SwitchingOutGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.entry.switching_out.store(false, Ordering::Release);
            if let Ok(mut rt) = self.supervisor.runtime.write() {
                if rt.phase == RuntimePhase::Unloading {
                    rt.phase = RuntimePhase::Ready;
                    rt.active_entry = Some(Arc::clone(&self.entry));
                }
            }
        }
    }
}

/// RAII guard ensuring `RuntimePhase::Unloading` transitions back to `Idle` even if
/// `stop_entry` is cancelled or panics.
struct UnloadingToIdleGuard<'a> {
    supervisor: &'a Supervisor,
}

impl<'a> UnloadingToIdleGuard<'a> {
    fn arm(supervisor: &'a Supervisor, entry: Arc<ActiveModelEntry>) -> Self {
        supervisor.set_phase(RuntimePhase::Unloading, Some(entry));
        Self { supervisor }
    }
}

impl Drop for UnloadingToIdleGuard<'_> {
    fn drop(&mut self) {
        self.supervisor.set_phase(RuntimePhase::Idle, None);
    }
}

/// RAII guard holding one active-request slot on the currently loaded model.
/// Must be moved into streaming SSE response bodies so the model cannot be
/// swapped, yielded, or idle-unloaded until the stream completes or the client disconnects.
pub struct ModelLease {
    state: ActiveModelState,
    api_key: Option<String>,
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

    pub fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }

    pub fn state(&self) -> &ActiveModelState {
        &self.state
    }
}

impl Drop for ModelLease {
    fn drop(&mut self) {
        let now_ms = self.epoch.elapsed().as_millis() as u64;
        self.last_finished_ms.store(now_ms, Ordering::Release);
        // Dekker pair with `trigger_auto_yield` requires SeqCst so `yield_notify` cannot be lost.
        let prev = self.active_requests.fetch_sub(1, Ordering::SeqCst);
        // Trigger post-first-request WDDM measurement via background notification (panic-free in Drop).
        if !self.first_request_checked.swap(true, Ordering::AcqRel) {
            self.wddm_recheck_notify.notify_one();
        }
        if prev <= 1 {
            self.drain_notify.notify_waiters();
            if self.yield_pending.load(Ordering::SeqCst) {
                self.yield_notify.notify_one();
            }
        }
    }
}

fn self_backend_supports_api_key(
    cached_flags: &BTreeMap<String, BTreeMap<String, bool>>,
    backend_name: &str,
) -> bool {
    cached_flags
        .get(backend_name)
        .and_then(|f| f.get("--api-key"))
        .copied()
        .unwrap_or(false)
}

fn solve_caps_for_backend(
    cached_flags: &BTreeMap<String, BTreeMap<String, bool>>,
    backend_name: &str,
) -> SolveCapabilities {
    let flags = cached_flags.get(backend_name);
    let has = |k: &str| flags.and_then(|f| f.get(k)).copied().unwrap_or(false);
    SolveCapabilities {
        draft_kv_types: has("--cache-type-k-draft") && has("--cache-type-v-draft"),
        kv_unified: has("--kv-unified"),
    }
}

pub struct Supervisor {
    config: AppConfig,
    gpu_index: u32,
    gpu_count: usize,
    cached_driver_version: Option<String>,
    cached_backend_versions: BTreeMap<String, Option<String>>,
    cached_backend_flags: BTreeMap<String, BTreeMap<String, bool>>,
    cached_backend_exe_names: Vec<String>,
    admin_telemetry_cache: StdMutex<Option<(Instant, Option<AdminGpuStatus>, AdminHostStatus)>>,
    cached_models_info: StdRwLock<BTreeMap<String, AdminModelInfo>>,
    cached_model_meta: StdRwLock<BTreeMap<String, (GgufModelInfo, u64)>>,
    cached_predictions: StdRwLock<BTreeMap<String, (usize, AdminModelPrediction)>>,
    catalog: ModelCatalog,
    hf_client: HfClient,
    downloader: DownloadManager,
    presets: Vec<PresetProfile>,
    vram: Arc<dyn VramProvider>,
    runner: Arc<dyn BackendRunner>,
    metadata_loader: Arc<dyn ModelMetadataLoader>,
    inspector: Arc<dyn ProcessInspector>,
    opts: SupervisorOptions,
    profile_store: Arc<ProfileStore>,
    optimize_manager: Arc<StdMutex<OptimizeJobManager>>,
    switch_lock: Mutex<()>,
    active: RwLock<Option<Arc<ActiveModelEntry>>>,
    runtime: StdRwLock<RuntimeSnapshot>,
    calibration: StdMutex<CalibrationStore>,
    calibration_io_lock: Arc<StdMutex<()>>,
    calibration_save_seq: AtomicU64,
    calibration_written_seq: Arc<AtomicU64>,
    load_cancel_tx: StdMutex<Option<watch::Sender<bool>>>,
    shutting_down: AtomicBool,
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
        let profile_store =
            ProfileStore::load_or_default(Some(config.tuner.profile_store_path.clone()));
        let auto_yield = AutoYieldStatus::from_config(&config.auto_yield);
        let (gpu_index, gpu_count) = match vram.list_gpus() {
            Ok(gpus) => (select_gpu_index(config.solver.gpu_index, &gpus), gpus.len()),
            Err(_) => (config.solver.gpu_index.unwrap_or(0), 1),
        };
        let cached_driver_version = vram.driver_version().ok().flatten();
        let mut cached_backend_versions = BTreeMap::new();
        let mut cached_backend_flags = BTreeMap::new();
        let mut cached_backend_exe_names = Vec::new();
        if config.backends.is_empty() {
            let probe = config
                .server
                .llama_server_path
                .exists()
                .then(|| probe_backend_binary("default", &config.server.llama_server_path));
            let ver = probe.as_ref().and_then(|p| p.version.clone());
            let flags = probe.map(|p| p.supported_flags).unwrap_or_default();
            cached_backend_versions.insert("default".to_string(), ver);
            cached_backend_flags.insert("default".to_string(), flags);
            if let Some(fname) = config
                .server
                .llama_server_path
                .file_name()
                .and_then(|s| s.to_str())
            {
                cached_backend_exe_names.push(fname.to_ascii_lowercase());
            }
        } else {
            for (name, path) in &config.backends {
                let probe = path.exists().then(|| probe_backend_binary(name, path));
                let ver = probe.as_ref().and_then(|p| p.version.clone());
                let flags = probe.map(|p| p.supported_flags).unwrap_or_default();
                cached_backend_versions.insert(name.clone(), ver);
                cached_backend_flags.insert(name.clone(), flags);
                if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
                    let lower = fname.to_ascii_lowercase();
                    if !cached_backend_exe_names.contains(&lower) {
                        cached_backend_exe_names.push(lower);
                    }
                }
            }
        }
        let presets = config.resolved_presets();
        let catalog = ModelCatalog::new(&config, models.clone());
        let hf_client = match HfClient::from_config(&config.discovery) {
            Ok(c) => c,
            Err(e) => {
                error!(
                    endpoint = %config.discovery.hf_endpoint,
                    error = %e,
                    "invalid discovery.hf_endpoint rejected (SSRF protection); falling back to default https://huggingface.co"
                );
                HfClient::from_config(&crate::config::DiscoveryConfig::default())
                    .expect("default HfClient")
            }
        };
        let downloader =
            DownloadManager::new(hf_client.clone(), catalog.clone(), Arc::clone(&vram), None)
                .expect("failed to initialize DownloadManager");

        let mut cached_info_map = BTreeMap::new();
        for entry in catalog.entries() {
            cached_info_map.insert(
                entry.profile.id.clone(),
                build_model_info(
                    &config,
                    &entry.profile,
                    entry.source,
                    entry.fit_verdict,
                    entry.total_bytes,
                ),
            );
        }
        Self {
            config,
            gpu_index,
            gpu_count,
            cached_driver_version,
            cached_backend_versions,
            cached_backend_flags,
            cached_backend_exe_names,
            admin_telemetry_cache: StdMutex::new(None),
            cached_models_info: StdRwLock::new(cached_info_map),
            cached_model_meta: StdRwLock::new(BTreeMap::new()),
            cached_predictions: StdRwLock::new(BTreeMap::new()),
            catalog,
            hf_client,
            downloader,
            presets,
            vram,
            runner,
            metadata_loader,
            inspector,
            opts,
            profile_store: Arc::new(profile_store),
            optimize_manager: Arc::new(StdMutex::new(OptimizeJobManager::new())),
            switch_lock: Mutex::new(()),
            active: RwLock::new(None),
            runtime: StdRwLock::new(RuntimeSnapshot {
                phase: RuntimePhase::Idle,
                active_entry: None,
                auto_yield,
                spillover_suspected_on_current: false,
                spillover_reason: None,
                telemetry: AdminTelemetry::default(),
                game_lock: GameLockState::Unlocked,
                active_preset: None,
            }),
            calibration: StdMutex::new(calibration),
            calibration_io_lock: Arc::new(StdMutex::new(())),
            calibration_save_seq: AtomicU64::new(0),
            calibration_written_seq: Arc::new(AtomicU64::new(0)),
            load_cancel_tx: StdMutex::new(None),
            shutting_down: AtomicBool::new(false),
            yield_notify: Arc::new(Notify::new()),
            wddm_recheck_notify: Arc::new(Notify::new()),
            epoch: Instant::now(),
        }
    }

    pub fn model_profiles(&self) -> Vec<ModelProfile> {
        self.catalog.profiles()
    }

    pub fn catalog(&self) -> &ModelCatalog {
        &self.catalog
    }

    pub fn hf_client(&self) -> &HfClient {
        &self.hf_client
    }

    pub fn downloader(&self) -> &DownloadManager {
        &self.downloader
    }

    pub fn app_config(&self) -> &AppConfig {
        &self.config
    }

    pub fn vram_provider(&self) -> &Arc<dyn VramProvider> {
        &self.vram
    }

    /// Rescans all configured local `scan_dirs`, refreshes cached model info,
    /// and warms up performance predictions for newly discovered models.
    pub async fn rescan_models(self: &Arc<Self>) -> Result<ScanSummary> {
        let summary = self.catalog.rescan_async(Arc::clone(&self.vram)).await?;
        let entries = self.catalog.entries();
        let mut next_info = BTreeMap::new();
        let mut new_ids = Vec::new();
        for entry in &entries {
            let info = build_model_info(
                &self.config,
                &entry.profile,
                entry.source,
                entry.fit_verdict,
                entry.total_bytes,
            );
            if let Some(meta) = &entry.metadata {
                if let Ok(mut meta_guard) = self.cached_model_meta.write() {
                    meta_guard.insert(entry.profile.id.clone(), (meta.clone(), entry.total_bytes));
                }
            }
            if !self
                .cached_predictions
                .read()
                .ok()
                .is_some_and(|g| g.contains_key(&entry.profile.id))
            {
                new_ids.push(entry.profile.id.clone());
            }
            next_info.insert(entry.profile.id.clone(), info);
        }
        if let Ok(mut g) = self.cached_models_info.write() {
            *g = next_info;
        }
        if !new_ids.is_empty() {
            let sup = Arc::clone(self);
            tokio::spawn(async move {
                for id in new_ids {
                    if sup.shutting_down.load(Ordering::Acquire) {
                        break;
                    }
                    let _ = sup.predict_model_async(&id).await;
                }
            });
        }
        Ok(summary)
    }

    /// Replaces the attached [`ProfileStore`] (useful for integration tests or custom paths).
    pub fn with_profile_store(mut self, store: ProfileStore) -> Self {
        self.profile_store = Arc::new(store);
        self
    }

    /// Returns a handle to the supervisor's [`ProfileStore`].
    pub fn profile_store(&self) -> &ProfileStore {
        self.profile_store.as_ref()
    }

    /// Returns the shared `Arc<ProfileStore>` handle used by `Supervisor` and `AutoTuner`.
    pub fn profile_store_arc(&self) -> Arc<ProfileStore> {
        Arc::clone(&self.profile_store)
    }

    /// Returns the current (or last finished) optimization/benchmark job snapshot.
    pub fn optimization_status(&self) -> OptimizeJobSnapshot {
        self.optimize_manager
            .lock()
            .map(|m| m.snapshot())
            .unwrap_or_else(|_| OptimizeJobSnapshot::idle())
    }

    fn optimizing_model_name(&self) -> Option<String> {
        self.optimize_manager
            .lock()
            .ok()
            .and_then(|m| m.running_model())
    }

    fn cancel_active_optimization(
        &self,
        reason: OptimizeJobStatus,
    ) -> Option<(String, watch::Receiver<bool>)> {
        self.optimize_manager
            .lock()
            .ok()
            .and_then(|mut m| m.request_cancel(reason))
    }

    async fn wait_for_optimization_stop(&self, mut rx: watch::Receiver<bool>) {
        let _ = tokio::time::timeout(Duration::from_secs(30), async move {
            while !*rx.borrow() {
                if rx.changed().await.is_err() {
                    break;
                }
            }
        })
        .await;
    }

    /// Requests manual cancellation of the active optimization/benchmark job.
    /// Returns `Err(SupervisorError::Busy)` when no optimization job is currently running.
    pub fn cancel_optimization(&self) -> Result<OptimizeCancelReport, SupervisorError> {
        let Some((job_id, _rx)) =
            self.cancel_active_optimization(OptimizeJobStatus::CancelledByUser)
        else {
            return Err(SupervisorError::Busy {
                reason: "no active optimization job to cancel".to_string(),
            });
        };
        info!(job_id = %job_id, "manual cancellation requested for optimization job");
        Ok(OptimizeCancelReport {
            status: "cancelling".to_string(),
            job_id,
        })
    }

    /// Starts an asynchronous coordinate `AutoTuner` or single `BenchmarkEngine` run inside the
    /// supervisor on top of the shared `Arc<ProfileStore>`.
    pub async fn start_optimization(
        self: &Arc<Self>,
        params: OptimizeStartParams,
    ) -> Result<OptimizeStartReport, SupervisorError> {
        let model_id = params.model.trim().to_string();
        let Some(profile) = self.catalog.get_profile(&model_id) else {
            return Err(SupervisorError::ModelNotFound(model_id));
        };

        let requested_preset = params
            .preset
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("default"))
            .map(|s| s.to_ascii_lowercase());
        if let Some(ref pid) = requested_preset {
            if !self.presets.iter().any(|p| p.id == *pid) {
                return Err(SupervisorError::InvalidPreset(pid.clone()));
            }
        }

        self.reconcile_expired_lock_if_needed();
        self.check_lock_for_acquire(false)?;

        let _switch_guard = self.switch_lock.lock().await;

        if self.shutting_down.load(Ordering::Acquire) {
            return Err(SupervisorError::Cancelled {
                model_id,
                reason: "orchestrator is shutting down".to_string(),
            });
        }
        self.reconcile_expired_lock_if_needed();
        self.check_lock_for_acquire(false)?;

        {
            let rt_phase = self
                .runtime
                .read()
                .map(|rt| rt.phase)
                .unwrap_or(RuntimePhase::Idle);
            if rt_phase == RuntimePhase::Optimizing || self.optimizing_model_name().is_some() {
                let running = self
                    .optimizing_model_name()
                    .unwrap_or_else(|| "unknown".to_string());
                return Err(SupervisorError::Busy {
                    reason: format!("Model optimization already in progress for '{running}'"),
                });
            }
            if matches!(rt_phase, RuntimePhase::Loading | RuntimePhase::Unloading) {
                return Err(SupervisorError::Busy {
                    reason: format!("Cannot start optimization while supervisor is {rt_phase:?}"),
                });
            }
        }

        // Check active model: reject if active inference requests exist; otherwise gently unload.
        let idle_model_to_unload = {
            let mut w = self.active.write().await;
            if let Some(entry) = w.as_ref() {
                let active_reqs = entry.active_requests.load(Ordering::Acquire);
                if active_reqs > 0 {
                    return Err(SupervisorError::Busy {
                        reason: format!(
                            "Cannot start optimization while {active_reqs} active inference request(s) are running on '{}'",
                            entry.model_id
                        ),
                    });
                }
                entry.switching_out.store(true, Ordering::Release);
                if entry.active_requests.load(Ordering::Acquire) > 0 {
                    entry.switching_out.store(false, Ordering::Release);
                    return Err(SupervisorError::Busy {
                        reason: format!(
                            "Cannot start optimization while active inference requests are running on '{}'",
                            entry.model_id
                        ),
                    });
                }
                w.take()
            } else {
                None
            }
        };

        if let Some(old) = idle_model_to_unload {
            let expected_free = self.vram.query_gpu(self.gpu_index).ok().map(|v| {
                let reclaimable = old.plan.memory.total_projected_bytes.min(v.used_bytes);
                v.free_bytes.saturating_add(reclaimable).min(v.total_bytes)
            });
            {
                let _unload_guard = UnloadingToIdleGuard::arm(self, Arc::clone(&old));
                info!(model = %old.model_id, "unloading idle model before starting optimization");
                stop_entry(&old).await;
                self.record_clean_run_for_entry(&old).await;
            }
            if let Some(ef) = expected_free {
                self.wait_for_vram_settle(ef).await;
            }
            // Re-check Game Lock after unload in case it fired while stopping the idle model.
            self.check_lock_for_acquire(false)?;
        }

        let budget = if params.mode == OptimizeJobMode::Optimize {
            Some(params.budget.unwrap_or(TuningBudget::Quick))
        } else {
            None
        };
        let goal = if params.mode == OptimizeJobMode::Optimize {
            Some(params.goal.unwrap_or(TuningGoal::Balanced))
        } else {
            None
        };
        let max_trials = match params.mode {
            OptimizeJobMode::Optimize => params
                .max_trials
                .unwrap_or_else(|| budget.unwrap_or(TuningBudget::Quick).max_trials())
                .max(1),
            OptimizeJobMode::Bench => 1,
        };
        let extra_args_warnings = detect_extra_args_conflicts(&profile.extra_args);
        let effective_preset = requested_preset.or_else(|| {
            let cur = self.active_preset_id();
            (cur != "default").then_some(cur)
        });

        let (job_id, cancel_rx) = {
            let mut mgr = self
                .optimize_manager
                .lock()
                .map_err(|_| SupervisorError::GpuError("optimize manager lock poisoned".into()))?;
            mgr.begin_job(
                model_id.clone(),
                params.mode,
                effective_preset.clone(),
                budget,
                goal,
                max_trials,
                extra_args_warnings.clone(),
            )
        };

        if let Ok(mut rt) = self.runtime.write() {
            rt.phase = RuntimePhase::Optimizing;
            rt.active_entry = None;
        }

        let sup = Arc::clone(self);
        let job_id_task = job_id.clone();
        let model_id_report = model_id.clone();
        let mode = params.mode;
        let bench_runs = params.runs.unwrap_or(2).clamp(1, 10);
        let apply = params.apply;
        let model_prune = !params.no_model_prune;
        let budget_val = budget.unwrap_or(TuningBudget::Quick);
        let goal_val = goal.unwrap_or(TuningGoal::Balanced);

        tokio::spawn(async move {
            struct OptimizingPhaseGuard<'a> {
                sup: &'a Supervisor,
                finished: bool,
            }
            impl Drop for OptimizingPhaseGuard<'_> {
                fn drop(&mut self) {
                    if !self.finished {
                        if let Ok(mut mgr) = self.sup.optimize_manager.lock() {
                            mgr.finish_job(
                                OptimizeJobStatus::Failed,
                                None,
                                None,
                                None,
                                None,
                                None,
                                Some("optimization task aborted unexpectedly".to_string()),
                            );
                        }
                    }
                    if let Ok(mut rt) = self.sup.runtime.write() {
                        if rt.phase == RuntimePhase::Optimizing {
                            rt.phase = RuntimePhase::Idle;
                            rt.active_entry = None;
                        }
                    }
                }
            }
            let mut phase_guard = OptimizingPhaseGuard {
                sup: &sup,
                finished: false,
            };

            let (backend_name, executable) =
                match sup.config.resolve_backend(profile.backend.as_deref()) {
                    Ok(pair) => pair,
                    Err(e) => {
                        if let Ok(mut mgr) = sup.optimize_manager.lock() {
                            mgr.finish_job(
                                OptimizeJobStatus::Failed,
                                None,
                                None,
                                None,
                                None,
                                None,
                                Some(format!("backend resolution failed: {e}")),
                            );
                        }
                        phase_guard.finished = true;
                        drop(phase_guard);
                        return;
                    }
                };

            let mut solver_cfg = sup.config.solver.clone();
            profile.apply_to_solver(&mut solver_cfg);
            if let Some(ref pid) = effective_preset {
                if let Some(preset) = sup.presets.iter().find(|p| p.id == *pid) {
                    preset.apply_to_solver(&mut solver_cfg);
                }
            }

            let loader = Arc::clone(&sup.metadata_loader);
            let vram = Arc::clone(&sup.vram);
            let model_path = profile.path.clone();
            let draft_path = profile.draft_path.clone();
            let mmproj_path = profile.mmproj_path.clone();
            let mmproj_offload_cpu = profile.mmproj_offload_cpu;
            let exec_for_probe = executable.clone();
            let bname_for_probe = backend_name.clone();
            let cached_bver = sup.backend_version_for(&backend_name);
            let gpu_idx = solver_cfg.gpu_index;

            let prep = tokio::task::spawn_blocking(move || {
                let model_info = loader
                    .load(&model_path)
                    .map_err(|e| format!("failed to parse model metadata: {e:#}"))?;
                let file_size_bytes = total_shard_file_bytes(&model_info);
                let draft_info = match draft_path {
                    Some(dp) => Some(
                        loader
                            .load(&dp)
                            .map_err(|e| format!("failed to parse draft metadata: {e:#}"))?,
                    ),
                    None => None,
                };
                let mmproj_spec = match mmproj_path {
                    Some(mp) => {
                        let bytes = estimate_mmproj_bytes(&mp)
                            .map_err(|e| format!("failed to inspect mmproj: {e:#}"))?;
                        Some(MmprojSpec {
                            path: mp,
                            bytes,
                            offload_cpu: mmproj_offload_cpu,
                        })
                    }
                    None => None,
                };
                let (backend_version, backend_caps) = if exec_for_probe.exists() {
                    let probe = probe_backend_binary(&bname_for_probe, &exec_for_probe);
                    let caps = BackendCapabilities {
                        supports_moe_cache: probe
                            .supported_flags
                            .get("--moe-cache-mib")
                            .copied()
                            .unwrap_or(false),
                        supports_mtp: probe
                            .supported_flags
                            .get("--spec-type")
                            .copied()
                            .unwrap_or(false),
                        supports_fa: probe.supported_flags.get("-fa").copied().unwrap_or(true),
                    };
                    (probe.version.or(cached_bver), caps)
                } else {
                    (cached_bver, BackendCapabilities::default())
                };
                let hw = HardwareProfile::collect(vram.as_ref(), &RealHostTelemetry, gpu_idx);
                Ok::<_, String>((
                    model_info,
                    file_size_bytes,
                    draft_info,
                    mmproj_spec,
                    backend_version,
                    backend_caps,
                    hw,
                ))
            })
            .await;

            let (
                model_info,
                file_size_bytes,
                draft_info,
                mmproj_spec,
                backend_version,
                backend_caps,
                hardware,
            ) = match prep {
                Ok(Ok(data)) => data,
                Ok(Err(msg)) => {
                    if let Ok(mut mgr) = sup.optimize_manager.lock() {
                        mgr.finish_job(
                            OptimizeJobStatus::Failed,
                            None,
                            None,
                            None,
                            None,
                            None,
                            Some(msg),
                        );
                    }
                    phase_guard.finished = true;
                    drop(phase_guard);
                    return;
                }
                Err(e) => {
                    if let Ok(mut mgr) = sup.optimize_manager.lock() {
                        mgr.finish_job(
                            OptimizeJobStatus::Failed,
                            None,
                            None,
                            None,
                            None,
                            None,
                            Some(format!("preparation task panicked: {e}")),
                        );
                    }
                    phase_guard.finished = true;
                    drop(phase_guard);
                    return;
                }
            };

            let mgr_cb = Arc::clone(&sup.optimize_manager);
            let progress_cb: Arc<dyn Fn(OptimizeProgressEvent) + Send + Sync> =
                Arc::new(move |ev: OptimizeProgressEvent| {
                    if let Ok(mut mgr) = mgr_cb.lock() {
                        mgr.apply_progress(ev);
                    }
                });

            match mode {
                OptimizeJobMode::Optimize => {
                    let tuner = match AutoTuner::with_shared_store(
                        Arc::clone(&sup.runner),
                        Arc::clone(&sup.vram),
                        Arc::new(RealHostTelemetry),
                        Arc::clone(&sup.inspector),
                        sup.config.auto_yield.clone(),
                        Arc::clone(&sup.profile_store),
                    ) {
                        Ok(t) => t,
                        Err(e) => {
                            if let Ok(mut mgr) = sup.optimize_manager.lock() {
                                mgr.finish_job(
                                    OptimizeJobStatus::Failed,
                                    None,
                                    None,
                                    None,
                                    None,
                                    None,
                                    Some(format!("failed initializing AutoTuner: {e:#}")),
                                );
                            }
                            phase_guard.finished = true;
                            drop(phase_guard);
                            return;
                        }
                    };

                    let res = tuner
                        .optimize_with_progress(
                            OptimizeRequest {
                                model_id: model_id.clone(),
                                model_info,
                                model_file_size_bytes: file_size_bytes,
                                draft_info,
                                mmproj_spec,
                                base_solver_cfg: solver_cfg,
                                extra_args: profile.extra_args.clone(),
                                backend_name,
                                backend_executable: executable,
                                backend_version,
                                backend_caps,
                                startup_timeout: Duration::from_secs(
                                    sup.config.server.startup_timeout_sec.max(1),
                                ),
                                hardware,
                                budget: budget_val,
                                goal: goal_val,
                                max_trials,
                                apply,
                                dry_plan: false,
                                model_prune,
                                check_auto_yield: sup.config.auto_yield.enabled,
                                cancel_rx: cancel_rx.clone(),
                            },
                            Some(progress_cb),
                        )
                        .await;

                    if let Ok(mut mgr) = sup.optimize_manager.lock() {
                        let status = if mgr.cancel_reason()
                            == Some(OptimizeJobStatus::CancelledByGameLock)
                        {
                            OptimizeJobStatus::CancelledByGameLock
                        } else if res.cancelled || *cancel_rx.borrow() {
                            OptimizeJobStatus::CancelledByUser
                        } else {
                            OptimizeJobStatus::Completed
                        };
                        mgr.finish_job(
                            status,
                            res.saved_profile_id,
                            res.winner_index,
                            res.decode_speedup_pct,
                            res.prefill_speedup_pct,
                            res.prediction_accuracy,
                            None,
                        );
                    }
                    info!(job_id = %job_id_task, model = %model_id, "optimization job finished");
                }
                OptimizeJobMode::Bench => {
                    let bench_engine = match BenchmarkEngine::new(
                        Arc::clone(&sup.runner),
                        Arc::clone(&sup.vram),
                        Arc::new(RealHostTelemetry),
                        Arc::clone(&sup.inspector),
                        sup.config.auto_yield.clone(),
                    ) {
                        Ok(b) => b,
                        Err(e) => {
                            if let Ok(mut mgr) = sup.optimize_manager.lock() {
                                mgr.finish_job(
                                    OptimizeJobStatus::Failed,
                                    None,
                                    None,
                                    None,
                                    None,
                                    None,
                                    Some(format!("failed initializing BenchmarkEngine: {e:#}")),
                                );
                            }
                            phase_guard.finished = true;
                            drop(phase_guard);
                            return;
                        }
                    };

                    let vram_for_plan = Arc::clone(&sup.vram);
                    let cfg_gpu = solver_cfg.gpu_index;
                    let (live_vram, live_host) = tokio::task::spawn_blocking(move || {
                        let h = RealHostTelemetry.query_host();
                        let v = match vram_for_plan.list_gpus() {
                            Ok(gpus) if !gpus.is_empty() => {
                                let idx = select_gpu_index(cfg_gpu, &gpus);
                                gpus.into_iter().find(|g| g.index == idx)
                            }
                            _ => None,
                        }
                        .unwrap_or_else(|| VramInfo {
                            index: 0,
                            vendor: "CPU".to_string(),
                            name: "No NVIDIA GPU (CPU fallback)".to_string(),
                            total_bytes: 0,
                            free_bytes: 0,
                            used_bytes: 0,
                            compute_capability: None,
                            source: "cpu_fallback".to_string(),
                        });
                        (v, h)
                    })
                    .await
                    .unwrap_or_else(|_| {
                        (
                            VramInfo {
                                index: 0,
                                vendor: "CPU".to_string(),
                                name: "No NVIDIA GPU (CPU fallback)".to_string(),
                                total_bytes: 0,
                                free_bytes: 0,
                                used_bytes: 0,
                                compute_capability: None,
                                source: "cpu_fallback".to_string(),
                            },
                            RealHostTelemetry.query_host(),
                        )
                    });

                    let mut plan = solve_with_options(
                        &model_info,
                        draft_info.as_ref(),
                        mmproj_spec.as_ref(),
                        &live_vram,
                        &live_host,
                        &solver_cfg,
                    );
                    let mmproj_enabled = mmproj_spec.is_some();
                    let mmproj_bytes = mmproj_spec.as_ref().map(|m| m.bytes).unwrap_or(0);
                    let draft_fp = draft_info
                        .as_ref()
                        .map(|d| compute_model_fingerprint(d, total_shard_file_bytes(d), 0));
                    let key = ProfileKey::build(
                        &hardware,
                        backend_version.clone(),
                        &model_id,
                        &model_info,
                        file_size_bytes,
                        plan.ctx_size,
                        mmproj_enabled,
                        mmproj_bytes,
                        profile.mmproj_offload_cpu,
                    )
                    .with_parallel(plan.parallel)
                    .with_draft_fingerprint(draft_fp);
                    if sup.config.tuner.auto_apply_profiles {
                        if let Some(saved) = sup.profile_store.find_compatible_best(&key) {
                            let cand_plan = saved.tuning.build_plan(
                                &model_info,
                                draft_info.as_ref(),
                                mmproj_spec.as_ref(),
                                &live_vram,
                                &live_host,
                                &solver_cfg,
                            );
                            if cand_plan.memory.headroom_after_load_bytes >= 0
                                && (!solver_cfg.strict_gpu || cand_plan.strict_gpu_satisfied)
                            {
                                plan = cand_plan;
                            }
                        }
                    }

                    let tuning = TuningConfig::from_solve_result(&plan, &solver_cfg, &live_host);
                    let predicted_vram_mb = bytes_to_mb(plan.memory.total_projected_bytes);
                    let port = match pick_free_local_port() {
                        Ok(p) => p,
                        Err(e) => {
                            if let Ok(mut mgr) = sup.optimize_manager.lock() {
                                mgr.finish_job(
                                    OptimizeJobStatus::Failed,
                                    None,
                                    None,
                                    None,
                                    None,
                                    None,
                                    Some(format!("failed allocating ephemeral port: {e}")),
                                );
                            }
                            phase_guard.finished = true;
                            drop(phase_guard);
                            return;
                        }
                    };
                    let args = TuningConfig::apply_to_launch_args(&plan, port, &profile.extra_args);
                    let environment = BenchmarkEnvironment {
                        fingerprint: hardware.fingerprint.clone(),
                        gpu_name: hardware.selected_gpu().map(|g| g.name.clone()),
                        driver_version: hardware
                            .selected_gpu()
                            .and_then(|g| g.driver_version.clone()),
                        backend_version,
                        model_id: model_id.clone(),
                        model_file_size_bytes: file_size_bytes,
                        launch_args: args.clone(),
                        predicted_vram_mb,
                        timestamp_utc: chrono::Utc::now().to_rfc3339(),
                    };
                    let api_key =
                        self_backend_supports_api_key(&sup.cached_backend_flags, &backend_name)
                            .then(generate_ephemeral_api_key)
                            .and_then(Result::ok);
                    let launch_spec = BackendLaunchSpec {
                        model_id: model_id.clone(),
                        backend_name,
                        executable,
                        port,
                        args,
                        startup_timeout: Duration::from_secs(
                            sup.config.server.startup_timeout_sec.max(1),
                        ),
                        visible_gpu_index: solver_cfg.gpu_index.or(hardware.selected_gpu_index),
                        api_key,
                    };
                    let bench_spec = BenchmarkSpec {
                        prompt_tokens_target: 256,
                        max_gen_tokens: 64,
                        warmup_runs: 1,
                        measured_runs: bench_runs,
                        ..BenchmarkSpec::default()
                    };

                    progress_cb(OptimizeProgressEvent::Planned {
                        total_trials: 1,
                        extra_args_warnings,
                    });
                    progress_cb(OptimizeProgressEvent::TrialStarted {
                        trial_index: 0,
                        phase: CandidatePhase::Baseline,
                        label: "benchmark".to_string(),
                    });

                    let pcb_stage = Arc::clone(&progress_cb);
                    let stage_cb: Arc<dyn Fn(BenchProgressStage) + Send + Sync> =
                        Arc::new(move |stage: BenchProgressStage| {
                            pcb_stage(OptimizeProgressEvent::TrialStage {
                                trial_index: 0,
                                stage,
                            });
                        });

                    let bench_res = bench_engine
                        .run_with_progress(
                            BenchmarkRequest {
                                spec: bench_spec,
                                launch_spec,
                                environment,
                                gpu_index: solver_cfg.gpu_index.or(hardware.selected_gpu_index),
                                check_auto_yield: sup.config.auto_yield.enabled,
                                cancel_rx: cancel_rx.clone(),
                            },
                            Some(stage_cb),
                        )
                        .await;

                    let history = sup.profile_store.history_snapshot();
                    let features = PerfFeatures::extract(
                        &hardware,
                        &model_info,
                        file_size_bytes,
                        &tuning,
                        &plan,
                    );
                    let prediction = PerformanceModel::new().predict(
                        &hardware,
                        &model_info,
                        &model_id,
                        file_size_bytes,
                        &tuning,
                        &plan,
                        &history,
                    );
                    let entry = StoredBenchmarkEntry::from_benchmark(
                        key,
                        tuning.clone(),
                        &bench_res,
                        bench_res.successful.then_some(1.0),
                    )
                    .with_performance_context(
                        hardware.primary_vram_tier(),
                        bytes_to_mb(live_vram.total_bytes),
                        bytes_to_mb(live_host.total_ram_bytes),
                        live_host.logical_cores,
                        detect_windows_wddm(),
                        Some(features),
                        Some(prediction.predicted_decode_tps),
                        Some(prediction.predicted_prefill_tps),
                        Some(prediction.confidence),
                    );
                    sup.profile_store.record_benchmark(entry);
                    sup.profile_store.save_async().await;

                    let status = if bench_res.successful {
                        TrialStatus::Ok
                    } else if bench_res.failure_reason == Some(BenchmarkFailure::Cancelled) {
                        TrialStatus::Cancelled
                    } else {
                        TrialStatus::Failed
                    };
                    let decode_med = bench_res.decode_tps_median;
                    let prefill_med = bench_res.prefill_tps_median;
                    let decode_error_pct = decode_med
                        .filter(|&d| d > 0.0)
                        .map(|d| ((prediction.predicted_decode_tps - d).abs() / d) * 100.0);
                    let prefill_error_pct = prefill_med
                        .filter(|&p| p > 0.0)
                        .map(|p| ((prediction.predicted_prefill_tps - p).abs() / p) * 100.0);
                    let err_detail = bench_res.failure_detail.clone();
                    let record = TrialRecord {
                        index: 0,
                        phase: CandidatePhase::Baseline,
                        label: "benchmark".to_string(),
                        diff: "current plan".to_string(),
                        tuning,
                        status,
                        status_detail: err_detail.clone(),
                        predicted_vram_mb,
                        score: bench_res.successful.then_some(1.0),
                        benchmark: Some(bench_res),
                        prediction: Some(prediction),
                        decode_error_pct,
                        prefill_error_pct,
                    };
                    progress_cb(OptimizeProgressEvent::TrialFinished {
                        trial: record,
                        current_best_index: (status == TrialStatus::Ok).then_some(0),
                        current_best_decode_tps: decode_med,
                    });

                    if let Ok(mut mgr) = sup.optimize_manager.lock() {
                        let job_status = if mgr.cancel_reason()
                            == Some(OptimizeJobStatus::CancelledByGameLock)
                        {
                            OptimizeJobStatus::CancelledByGameLock
                        } else if status == TrialStatus::Cancelled || *cancel_rx.borrow() {
                            OptimizeJobStatus::CancelledByUser
                        } else if status == TrialStatus::Ok {
                            OptimizeJobStatus::Completed
                        } else {
                            OptimizeJobStatus::Failed
                        };
                        mgr.finish_job(
                            job_status,
                            None,
                            (status == TrialStatus::Ok).then_some(0),
                            None,
                            None,
                            None,
                            (job_status == OptimizeJobStatus::Failed)
                                .then_some(err_detail)
                                .flatten(),
                        );
                    }
                    info!(job_id = %job_id_task, model = %model_id, "benchmark job finished");
                }
            }

            phase_guard.finished = true;
            drop(phase_guard);
            drop(sup.spawn_prediction_warmup());
        });

        Ok(OptimizeStartReport {
            job_id,
            status: OptimizeJobStatus::Running,
            model: model_id_report,
            mode,
        })
    }

    /// Computes a full [`PerformancePrediction`] for `model_id` without blocking Tokio workers,
    /// caching GGUF metadata and the lightweight prediction summary for `GET /admin/status`.
    pub async fn predict_model_async(
        &self,
        model_id: &str,
    ) -> Result<AdminPredictResponse, SupervisorError> {
        let Some(profile) = self.catalog.get_profile(model_id) else {
            return Err(SupervisorError::ModelNotFound(model_id.to_string()));
        };

        let cached_meta = self
            .cached_model_meta
            .read()
            .ok()
            .and_then(|g| g.get(model_id).cloned());

        let (model_info, file_size_bytes) = match cached_meta {
            Some(pair) => pair,
            None => {
                let loader = Arc::clone(&self.metadata_loader);
                let path = profile.path.clone();
                let mid = model_id.to_string();
                let loaded = tokio::task::spawn_blocking(move || {
                    let info = loader.load(&path)?;
                    let sz = total_shard_file_bytes(&info);
                    Ok::<_, anyhow::Error>((info, sz))
                })
                .await
                .map_err(|e| SupervisorError::MetadataError {
                    model_id: model_id.to_string(),
                    reason: format!("metadata task panicked: {e}"),
                })?
                .map_err(|e| SupervisorError::MetadataError {
                    model_id: mid,
                    reason: format!("{e:#}"),
                })?;

                if let Ok(mut guard) = self.cached_model_meta.write() {
                    guard.insert(model_id.to_string(), loaded.clone());
                }
                loaded
            }
        };

        let mut solver_cfg = self.config.solver.clone();
        profile.apply_to_solver(&mut solver_cfg);
        let active_preset_id = self.active_preset_id();
        if active_preset_id != "default" {
            if let Some(preset) = self.presets.iter().find(|p| p.id == active_preset_id) {
                preset.apply_to_solver(&mut solver_cfg);
            }
        }

        let vram = Arc::clone(&self.vram);
        let gpu_idx = solver_cfg.gpu_index;
        let history = self.profile_store.history_snapshot();
        let history_len = history.len();
        let model_id_owned = model_id.to_string();

        let (resp, fit_verdict) = tokio::task::spawn_blocking(move || {
            let hw = HardwareProfile::collect(vram.as_ref(), &RealHostTelemetry, gpu_idx);
            let host_info = RealHostTelemetry.query_host();
            let vram_info = hw
                .selected_gpu()
                .map(|g| VramInfo {
                    index: g.index,
                    vendor: g.vendor.clone(),
                    name: g.name.clone(),
                    total_bytes: g.total_bytes,
                    free_bytes: g.free_bytes,
                    used_bytes: g.used_bytes,
                    compute_capability: g.compute_capability,
                    source: g.source.clone(),
                })
                .unwrap_or_else(|| VramInfo {
                    index: 0,
                    vendor: "CPU".to_string(),
                    name: "No NVIDIA GPU (CPU fallback)".to_string(),
                    total_bytes: 0,
                    free_bytes: 0,
                    used_bytes: 0,
                    compute_capability: None,
                    source: "cpu_fallback".to_string(),
                });
            let plan =
                solve_with_options(&model_info, None, None, &vram_info, &host_info, &solver_cfg);
            let policy = crate::tuner::tier_policy::TierTuningPolicy::for_tier(
                hw.primary_vram_tier(),
                crate::tuner::tier_policy::detect_windows_wddm(),
                hw.memory.total_ram_bytes / MIB,
            );
            let fit = crate::discovery::compute_fit_verdict(&plan, &hw, &policy);
            let tuning = TuningConfig::from_solve_result(&plan, &solver_cfg, &host_info);
            let pred = PerformanceModel::new().predict(
                &hw,
                &model_info,
                &model_id_owned,
                file_size_bytes,
                &tuning,
                &plan,
                &history,
            );
            (
                AdminPredictResponse {
                    model_id: model_id_owned,
                    gpu_name: hw.selected_gpu().map(|g| g.name.clone()),
                    vram_tier: hw.primary_vram_tier(),
                    strategy: format!("{:?}", plan.strategy),
                    context_size: plan.ctx_size,
                    prediction: pred,
                },
                fit,
            )
        })
        .await
        .map_err(|e| SupervisorError::MetadataError {
            model_id: model_id.to_string(),
            reason: format!("predict task panicked: {e}"),
        })?;

        if let Ok(mut info_guard) = self.cached_models_info.write() {
            if let Some(info) = info_guard.get_mut(model_id) {
                info.fit_verdict = Some(fit_verdict);
            }
        }
        if let Ok(mut guard) = self.cached_predictions.write() {
            guard.insert(
                model_id.to_string(),
                (history_len, AdminModelPrediction::from(&resp.prediction)),
            );
        }

        Ok(resp)
    }

    /// Spawns a non-blocking background warmup that populates cached predictions for `GET /admin/status`
    /// without re-reading GGUF files on subsequent 2.5-second polls.
    pub fn spawn_prediction_warmup(self: &Arc<Self>) -> tokio::task::JoinHandle<()> {
        let sup = Arc::clone(self);
        let model_ids: Vec<String> = self.catalog.profiles().into_iter().map(|p| p.id).collect();
        tokio::spawn(async move {
            for id in model_ids {
                if sup.shutting_down.load(Ordering::Acquire) {
                    break;
                }
                if let Err(err) = sup.predict_model_async(&id).await {
                    debug!(model = %id, error = %err, "background prediction warmup skipped");
                }
            }
        })
    }

    /// Lists all saved profiles annotated with compatibility against the current hardware/backend.
    pub fn list_profiles_status(&self) -> Vec<AdminProfileItem> {
        let hw = HardwareProfile::collect(
            self.vram.as_ref(),
            &RealHostTelemetry,
            self.config.solver.gpu_index,
        );
        self.profile_store
            .list_profiles()
            .into_iter()
            .map(|profile| {
                let backend_ver = self
                    .catalog
                    .get_profile(&profile.key.model_id)
                    .and_then(|m| self.config.resolve_backend(m.backend.as_deref()).ok())
                    .and_then(|(bname, _)| {
                        self.cached_backend_versions.get(&bname).cloned().flatten()
                    });
                let compatible = profile.key.matches_hardware(&hw, backend_ver.as_deref());
                AdminProfileItem {
                    compatible,
                    profile,
                }
            })
            .collect()
    }

    /// Removes tuned profiles for `model_id` (or all profiles when `None`) and persists asynchronously.
    pub async fn reset_profiles(&self, model_id: Option<&str>) -> ProfileResetReport {
        let removed_count = self.profile_store.remove_by_model(model_id);
        self.profile_store.save_async().await;
        info!(
            scope = if model_id.is_some() { "model" } else { "all" },
            model = ?model_id,
            removed_count,
            "reset tuned profiles"
        );
        ProfileResetReport {
            scope: if model_id.is_some() {
                "model".to_string()
            } else {
                "all".to_string()
            },
            model: model_id.map(String::from),
            removed_count,
        }
    }

    fn backend_version_for(&self, backend_name: &str) -> Option<String> {
        self.cached_backend_versions
            .get(backend_name)
            .cloned()
            .flatten()
    }

    pub fn has_model(&self, model_id: &str) -> bool {
        self.catalog.contains(model_id)
    }

    /// Resolves configured authentication secrets (expanding `env:VAR_NAME`).
    pub fn resolve_auth(&self) -> Result<ResolvedAuth> {
        self.config.server.resolve_auth()
    }

    /// Returns the currently active preset ID (`"default"` when using model config).
    pub fn active_preset_id(&self) -> String {
        self.runtime
            .read()
            .ok()
            .and_then(|rt| rt.active_preset.clone())
            .unwrap_or_else(|| "default".to_string())
    }

    /// Returns all selectable presets including virtual `"default"`.
    pub fn available_presets(&self) -> Vec<AdminPresetItem> {
        let mut items = Vec::with_capacity(self.presets.len() + 1);
        items.push(AdminPresetItem {
            id: "default".to_string(),
            label: "По конфигу модели".to_string(),
        });
        for p in &self.presets {
            items.push(AdminPresetItem {
                id: p.id.clone(),
                label: p.label.clone(),
            });
        }
        items
    }

    /// Switches the active mode/context preset and optionally unloads any currently loaded model
    /// so the next request launches with the new budget without blocking the caller on reload.
    pub async fn set_preset(
        &self,
        id: Option<String>,
        unload_active: bool,
    ) -> Result<PresetSetReport, SupervisorError> {
        if let Some(opt_model) = self.optimizing_model_name() {
            return Err(SupervisorError::Busy {
                reason: format!("Model optimization in progress for '{opt_model}'"),
            });
        }
        if self
            .runtime
            .read()
            .is_ok_and(|rt| rt.phase == RuntimePhase::Optimizing)
        {
            return Err(SupervisorError::Busy {
                reason: "Model optimization in progress".to_string(),
            });
        }
        let normalized_input = id.as_deref().map(|s| s.trim().to_ascii_lowercase());
        let normalized = match normalized_input.as_deref() {
            None | Some("") | Some("default") => None,
            Some(pid) => {
                if !self.presets.iter().any(|p| p.id == pid) {
                    return Err(SupervisorError::InvalidPreset(pid.to_string()));
                }
                Some(pid.to_string())
            }
        };

        let active_label = normalized.as_deref().unwrap_or("default").to_string();
        if let Ok(mut rt) = self.runtime.write() {
            rt.active_preset = normalized;
        }
        info!(preset = %active_label, unload_active, "active preset updated");

        let unload = if unload_active {
            self.manual_unload(false).await
        } else {
            UnloadReport {
                unloaded_model: None,
                was_loaded: false,
            }
        };

        Ok(PresetSetReport {
            active_preset: active_label,
            unloaded_model: unload.unloaded_model,
            was_loaded: unload.was_loaded,
            available_presets: self.available_presets(),
        })
    }

    fn now_ms(&self) -> u64 {
        self.epoch.elapsed().as_millis() as u64
    }

    pub fn gpu_index(&self) -> u32 {
        self.gpu_index
    }

    fn visible_gpu_env(&self) -> Option<u32> {
        if self.gpu_count > 1 || self.gpu_index > 0 {
            Some(self.gpu_index)
        } else {
            None
        }
    }

    fn set_phase(&self, phase: RuntimePhase, entry: Option<Arc<ActiveModelEntry>>) {
        if let Ok(mut rt) = self.runtime.write() {
            rt.phase = phase;
            if entry.is_some() || phase == RuntimePhase::Idle {
                rt.active_entry = entry;
            }
            if phase == RuntimePhase::Idle {
                rt.spillover_suspected_on_current = false;
                rt.spillover_reason = None;
                rt.telemetry.speed_drop_streak = 0;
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

    /// Serializes a calibration snapshot while the caller already holds `self.calibration` lock.
    fn snapshot_calibration_save(
        &self,
        store: &CalibrationStore,
    ) -> Option<(PathBuf, String, u64)> {
        let path = self.config.wddm_guard.calibration_file.as_deref()?;
        let serialized = store.serialize_pretty(path)?;
        let seq = self.calibration_save_seq.fetch_add(1, Ordering::AcqRel) + 1;
        Some((path.to_path_buf(), serialized, seq))
    }

    fn spawn_calibration_write(&self, snap: (PathBuf, String, u64)) -> Option<JoinHandle<()>> {
        let (path, serialized, seq) = snap;
        let io_lock = Arc::clone(&self.calibration_io_lock);
        let written_seq = Arc::clone(&self.calibration_written_seq);
        let write_fn = move || {
            let _guard = io_lock.lock().unwrap_or_else(|e| e.into_inner());
            if seq <= written_seq.load(Ordering::Acquire) {
                return;
            }
            match CalibrationStore::write_serialized_atomic_checked(&path, &serialized) {
                Ok(()) => {
                    written_seq.store(seq, Ordering::Release);
                }
                Err(e) => {
                    error!(
                        dst = %path.display(),
                        seq,
                        error = %e,
                        "failed to persist VRAM calibration atomically; written_seq not advanced"
                    );
                }
            }
        };
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            Some(handle.spawn_blocking(write_fn))
        } else {
            write_fn();
            None
        }
    }

    async fn persist_calibration_async(&self, snap: Option<(PathBuf, String, u64)>) {
        if let Some(s) = snap {
            if let Some(jh) = self.spawn_calibration_write(s) {
                let _ = jh.await;
            }
        }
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

    /// Fires the mid-load cancellation signal if a backend start is currently in flight.
    /// Returns `true` if there was an active loading backend to signal.
    pub fn cancel_active_load(&self) -> bool {
        if let Ok(guard) = self.load_cancel_tx.lock() {
            if let Some(tx) = guard.as_ref() {
                let _ = tx.send(true);
                return true;
            }
        }
        false
    }

    /// Aborts any active `wait_for_drain` immediately without blocking on `switch_lock`.
    /// Called by `manual_unload(true)`, `manual_lock`, emergency Auto-Yield, and `shutdown`.
    pub fn cancel_active_drain(&self) -> bool {
        let entry = self
            .runtime
            .read()
            .ok()
            .and_then(|rt| rt.active_entry.clone());
        if let Some(e) = entry {
            e.drain_cancel.store(true, Ordering::Release);
            e.drain_notify.notify_waiters();
            return true;
        }
        false
    }

    /// Marks the supervisor as shutting down and cancels any in-flight model load or drain immediately.
    pub fn request_shutdown(&self) -> bool {
        self.shutting_down.store(true, Ordering::Release);
        let cancelled_drain = self.cancel_active_drain();
        let cancelled_load = self.cancel_active_load();
        cancelled_load || cancelled_drain
    }

    /// Checks whether the currently active backend process exited unexpectedly in the background.
    /// If dead, transitions the supervisor from `Ready` back to `Idle` and clears active metadata.
    pub async fn reap_dead_backend(&self) -> bool {
        let dead_candidate = {
            let guard = self.active.read().await;
            guard.clone()
        };
        let Some(entry) = dead_candidate else {
            return false;
        };
        if check_entry_exited(&entry).await.is_none() {
            return false;
        }
        let Ok(_switch_guard) = self.switch_lock.try_lock() else {
            return false;
        };
        let to_clean = {
            let mut w = self.active.write().await;
            let Some(current) = w.as_ref() else {
                return false;
            };
            if !Arc::ptr_eq(current, &entry) {
                return false;
            }
            if let Some(reason) = check_entry_exited(current).await {
                warn!(
                    model = %current.model_id,
                    pid = ?current.pid,
                    reason = %reason,
                    "active backend process exited unexpectedly; resetting supervisor to Idle"
                );
                current.switching_out.store(true, Ordering::Release);
                w.take()
            } else {
                None
            }
        };
        if let Some(dead) = to_clean {
            stop_entry(&dead).await;
            self.set_phase(RuntimePhase::Idle, None);
            return true;
        }
        false
    }

    /// Resets WDDM calibration overrides, clean-run counters, and baseline speeds.
    /// When `model_id` is `Some(id)`, removes entries for `id` (and its architecture key if known).
    pub async fn reset_calibration(&self, model_id: Option<&str>) -> CalibrationResetReport {
        match model_id {
            None => {
                let (ov_count, base_count, save_snap) = self
                    .calibration
                    .lock()
                    .map(|mut store| {
                        let counts = store.reset_all();
                        let snap = self.snapshot_calibration_save(&store);
                        (counts.0, counts.1, snap)
                    })
                    .unwrap_or((0, 0, None));
                self.persist_calibration_async(save_snap).await;
                if let Ok(mut rt) = self.runtime.write() {
                    rt.telemetry.baseline_gen_tok_s = None;
                    rt.telemetry.speed_drop_streak = 0;
                }
                info!(
                    removed_overrides = ov_count,
                    removed_baselines = base_count,
                    "reset all WDDM calibration data"
                );
                CalibrationResetReport {
                    scope: "all".to_string(),
                    model: None,
                    removed_overrides_keys: if ov_count > 0 {
                        vec![format!("* ({ov_count})")]
                    } else {
                        Vec::new()
                    },
                    removed_baseline_keys: if base_count > 0 {
                        vec![format!("* ({base_count})")]
                    } else {
                        Vec::new()
                    },
                    calibration_overrides_mb: self.calibration_snapshot(),
                }
            }
            Some(id) => {
                let active_arch = self.runtime.read().ok().and_then(|rt| {
                    rt.active_entry
                        .as_ref()
                        .filter(|e| e.model_id == id)
                        .map(|e| e.architecture.clone())
                });
                let arch_key = active_arch.or_else(|| {
                    self.catalog
                        .get_profile(id)
                        .and_then(|p| self.metadata_loader.load(&p.path).ok())
                        .map(|m| m.architecture)
                });
                let (removed_overrides_keys, removed_baseline_keys, save_snap) = self
                    .calibration
                    .lock()
                    .map(|mut store| {
                        let removed = store.reset_key(id, arch_key.as_deref());
                        let snap = self.snapshot_calibration_save(&store);
                        (removed.0, removed.1, snap)
                    })
                    .unwrap_or_default();
                self.persist_calibration_async(save_snap).await;
                if let Ok(mut rt) = self.runtime.write() {
                    if rt.active_entry.as_ref().is_some_and(|e| e.model_id == id) {
                        rt.telemetry.baseline_gen_tok_s = None;
                        rt.telemetry.speed_drop_streak = 0;
                    }
                }
                info!(
                    model = %id,
                    arch = ?arch_key,
                    removed_overrides = ?removed_overrides_keys,
                    removed_baselines = ?removed_baseline_keys,
                    "reset WDDM calibration data for model"
                );
                CalibrationResetReport {
                    scope: "model".to_string(),
                    model: Some(id.to_string()),
                    removed_overrides_keys,
                    removed_baseline_keys,
                    calibration_overrides_mb: self.calibration_snapshot(),
                }
            }
        }
    }

    async fn record_clean_run_for_entry(&self, entry: &ActiveModelEntry) {
        if !self.config.wddm_guard.enabled {
            return;
        }
        // Never count idle sessions with 0 handled requests as clean runs.
        if entry.total_requests.load(Ordering::Acquire) == 0 {
            return;
        }
        if entry.spillover_suspected.load(Ordering::Acquire) {
            return;
        }
        if entry.clean_run_recorded.swap(true, Ordering::AcqRel) {
            return;
        }
        let cfg = &self.config.wddm_guard;
        let outcome = self.calibration.lock().ok().map(|mut store| {
            let res = store.record_clean_run(&entry.architecture, cfg);
            let snap = if res.0 {
                self.snapshot_calibration_save(&store)
            } else {
                None
            };
            (res, snap)
        });
        if let Some(((changed, decayed_to), snap)) = outcome {
            if changed {
                self.persist_calibration_async(snap).await;
            }
            if let Some(new_extra) = decayed_to {
                info!(
                    model = %entry.model_id,
                    arch = %entry.architecture,
                    new_extra_reserve_mb = new_extra,
                    "WDDM calibration reserve decayed after clean sessions"
                );
            }
        }
    }

    pub fn game_lock_status(&self) -> GameLockStatus {
        let now = Instant::now();
        self.runtime
            .read()
            .map(|rt| rt.game_lock.status_at(now))
            .unwrap_or_else(|_| GameLockState::Unlocked.status_at(now))
    }

    fn check_lock_for_acquire(&self, force_load: bool) -> Result<(), SupervisorError> {
        let now = Instant::now();
        let res = self.runtime.read().ok().map(|rt| {
            rt.game_lock
                .check_acquire(now, force_load, self.config.auto_yield.allow_force_header)
        });
        if let Some(Err(block)) = res {
            return Err(SupervisorError::GpuLocked(block));
        }
        Ok(())
    }

    fn reconcile_expired_lock_if_needed(&self) {
        let now = Instant::now();
        let (was_manual_expired, was_auto_expired) = match self.runtime.read() {
            Ok(rt) => match &rt.game_lock {
                GameLockState::ManualLocked {
                    expires_at: Some(t),
                    ..
                } if now >= *t => (true, false),
                GameLockState::AutoLocked {
                    cooldown_until: Some(t),
                    ..
                } if now >= *t => (false, true),
                _ => (false, false),
            },
            Err(_) => (false, false),
        };
        if !was_manual_expired && !was_auto_expired {
            return;
        }
        if was_auto_expired {
            if let Ok(mut rt) = self.runtime.write() {
                if rt.game_lock.is_expired_at(now) {
                    rt.game_lock = GameLockState::Unlocked;
                }
            }
            return;
        }
        if was_manual_expired {
            // If ManualLocked TTL expired while a game is running, transition directly into AutoLocked.
            let next_auto = self.probe_auto_lock_triggers(None);
            if let Ok(mut rt) = self.runtime.write() {
                if matches!(rt.game_lock, GameLockState::ManualLocked { .. })
                    && rt.game_lock.is_expired_at(now)
                {
                    if let Some((triggers, reason, proc_label)) = next_auto {
                        rt.game_lock.enter_auto_lock(triggers);
                        rt.auto_yield.record(AutoYieldEvent {
                            triggered_at_unix: unix_timestamp_now(),
                            reason,
                            triggering_process: proc_label,
                        });
                    } else {
                        rt.game_lock = GameLockState::Unlocked;
                    }
                }
            }
        }
    }

    /// Records inference timings from `llama-server` and runs WDDM Guard 2.0 speed-drop detection.
    /// Any disk persistence is offloaded to `tokio::task::spawn_blocking` (safe to call from `Drop`).
    pub fn record_timings(&self, model_id: &str, sample: TimingsSample) {
        let (snaps, profile_disabled) = self.apply_timings(model_id, sample);
        for snap in snaps {
            let _ = self.spawn_calibration_write(snap);
        }
        if profile_disabled {
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                let store = self.profile_store.clone();
                handle.spawn(async move {
                    store.save_async().await;
                });
            }
        }
    }

    /// Async variant of [`Self::record_timings`] that awaits background disk persistence
    /// on `tokio::task::spawn_blocking` without stalling async worker threads.
    pub async fn record_timings_async(&self, model_id: &str, sample: TimingsSample) {
        let (snaps, profile_disabled) = self.apply_timings(model_id, sample);
        if let Some(last) = snaps.into_iter().last() {
            self.persist_calibration_async(Some(last)).await;
        }
        if profile_disabled {
            self.profile_store.save_async().await;
        }
    }

    fn apply_timings(
        &self,
        model_id: &str,
        sample: TimingsSample,
    ) -> (Vec<(PathBuf, String, u64)>, bool) {
        let mut pending_saves = Vec::new();
        let mut profile_disabled = false;
        let prompt_tps = sample
            .prompt_per_second
            .filter(|v| v.is_finite() && *v > 0.0);
        let gen_tps = sample
            .predicted_per_second
            .filter(|v| v.is_finite() && *v > 0.0);
        let predicted_n = sample.predicted_n.unwrap_or(0);

        let cfg = &self.config.wddm_guard;
        let min_tokens = cfg.speed_drop_min_tokens;
        let consecutive_limit = cfg.speed_drop_consecutive.max(1);
        let ratio = cfg.speed_drop_ratio.clamp(0.0, 1.0);

        let (active_entry, active_preset, already_spillover) = match self.runtime.read() {
            Ok(rt) => (
                rt.active_entry.clone(),
                rt.active_preset.clone(),
                rt.spillover_suspected_on_current,
            ),
            Err(_) => (None, None, false),
        };

        // Ignore late timings arriving from a previously swapped-out model.
        if let Some(ref entry) = active_entry {
            if entry.model_id != model_id {
                debug!(
                    expected_model = %entry.model_id,
                    got_model = %model_id,
                    "ignoring cross-model timings sample after hot-swap"
                );
                return (pending_saves, false);
            }
        }

        let scoped_baseline_key = crate::supervisor::wddm::baseline_key(
            model_id,
            active_preset.as_deref(),
            active_entry.as_ref().map(|e| e.plan.ctx_size),
        );

        // Update raw telemetry values immediately (preferring preset/ctx-scoped key with exact legacy fallback).
        let mut updated_baseline: Option<f64> = self.calibration.lock().ok().and_then(|c| {
            c.baseline_gen_tok_s_exact(&scoped_baseline_key)
                .or_else(|| c.baseline_gen_tok_s_exact(model_id))
        });
        let mut trigger_spillover = false;
        let mut new_streak: Option<u32> = None;

        if let Some(tps) = gen_tps {
            if predicted_n >= min_tokens {
                let is_drop = cfg.enabled
                    && cfg.speed_drop_detection
                    && updated_baseline.is_some_and(|base| base > 0.0 && tps < base * ratio);

                if is_drop {
                    let streak = self
                        .runtime
                        .write()
                        .ok()
                        .map(|mut rt| {
                            rt.telemetry.speed_drop_streak =
                                rt.telemetry.speed_drop_streak.saturating_add(1);
                            rt.telemetry.speed_drop_streak
                        })
                        .unwrap_or(0);
                    new_streak = Some(streak);
                    if streak >= consecutive_limit {
                        trigger_spillover = true;
                    }
                } else {
                    new_streak = Some(0);
                    if !already_spillover && !trigger_spillover {
                        if let Ok(mut store) = self.calibration.lock() {
                            let next = store.update_baseline(&scoped_baseline_key, tps);
                            if let Some(snap) = self.snapshot_calibration_save(&store) {
                                pending_saves.push(snap);
                            }
                            updated_baseline = Some(next);
                        }
                    }
                }
            }
        }

        if let Ok(mut rt) = self.runtime.write() {
            if let Some(p) = prompt_tps {
                rt.telemetry.last_prompt_tok_s = Some(p);
            }
            if let Some(g) = gen_tps {
                rt.telemetry.last_gen_tok_s = Some(g);
            }
            if updated_baseline.is_some() {
                rt.telemetry.baseline_gen_tok_s = updated_baseline;
            }
            if let Some(s) = new_streak {
                rt.telemetry.speed_drop_streak = s;
            }
            if trigger_spillover {
                rt.spillover_suspected_on_current = true;
                rt.spillover_reason = Some("speed_drop".to_string());
            }
        }

        if trigger_spillover {
            let (arch_key, already_bumped) = match active_entry.as_ref() {
                Some(entry) => (
                    entry.architecture.clone(),
                    entry.spillover_suspected.swap(true, Ordering::AcqRel),
                ),
                None => (model_id.to_string(), false),
            };
            if !already_bumped {
                let new_extra = self
                    .calibration
                    .lock()
                    .ok()
                    .map(|mut store| {
                        let next = store.bump(&arch_key, cfg);
                        if let Some(snap) = self.snapshot_calibration_save(&store) {
                            pending_saves.push(snap);
                        }
                        next
                    })
                    .unwrap_or(0);
                warn!(
                    model = %model_id,
                    arch = %arch_key,
                    gen_tok_s = ?gen_tps,
                    baseline_tok_s = ?updated_baseline,
                    ratio = ratio,
                    consecutive = consecutive_limit,
                    new_extra_reserve_mb = new_extra,
                    "WDDM Guard 2.0 triggered by speed_drop — calibrated extra VRAM reserve"
                );
                if let Some(pid) = active_entry
                    .as_ref()
                    .and_then(|e| e.tuned_profile_id.as_deref())
                {
                    if self.profile_store.disable_profile(pid) {
                        profile_disabled = true;
                        warn!(
                            model = %model_id,
                            profile_id = %pid,
                            "auto-disabled tuned profile after WDDM speed_drop spillover"
                        );
                    }
                }
            }
        }
        (pending_saves, profile_disabled)
    }

    /// Background preload helper used by `server.preload_model`.
    /// Skips cleanly if Game Lock is active or a model is already loading/loaded.
    pub async fn run_preload_once(&self, model_id: &str) -> bool {
        if !self.has_model(model_id) {
            warn!(model = %model_id, "preload skipped: model not found in config");
            return false;
        }
        let lock_status = self.game_lock_status();
        if lock_status.locked {
            info!(
                model = %model_id,
                mode = lock_status.mode.as_str(),
                reasons = ?lock_status.reasons,
                "preload skipped: Game Lock is active"
            );
            return false;
        }
        let is_idle = self
            .runtime
            .read()
            .map(|rt| rt.phase == RuntimePhase::Idle && rt.active_entry.is_none())
            .unwrap_or(false);
        if !is_idle {
            info!(model = %model_id, "preload skipped: a model is already loaded or loading");
            return false;
        }
        info!(model = %model_id, "starting background preload");
        match self.acquire(model_id).await {
            Ok(lease) => {
                drop(lease);
                info!(model = %model_id, "background preload completed");
                true
            }
            Err(SupervisorError::GpuLocked(info)) => {
                info!(
                    model = %model_id,
                    mode = info.mode.as_str(),
                    reasons = ?info.reasons,
                    "background preload skipped/cancelled by Game Lock"
                );
                false
            }
            Err(e) => {
                warn!(model = %model_id, error = %e, "background preload failed");
                false
            }
        }
    }

    /// Spawns the optional background `preload_model` task.
    pub fn spawn_preload_task(
        self: &Arc<Self>,
        mut shutdown_rx: watch::Receiver<bool>,
    ) -> Option<JoinHandle<()>> {
        let model_id = self
            .config
            .server
            .preload_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())?
            .to_string();
        let delay = Duration::from_secs(self.config.server.preload_delay_sec);
        let sup = Arc::clone(self);
        Some(tokio::spawn(async move {
            if !delay.is_zero() {
                info!(
                    model = %model_id,
                    delay_sec = delay.as_secs(),
                    "scheduled background preload"
                );
                tokio::select! {
                    _ = tokio::time::sleep(delay) => {}
                    res = shutdown_rx.changed() => {
                        if res.is_err() || *shutdown_rx.borrow() {
                            return;
                        }
                    }
                }
            }
            if *shutdown_rx.borrow() {
                return;
            }
            let _ = sup.run_preload_once(&model_id).await;
        }))
    }

    fn probe_auto_lock_triggers(
        &self,
        active_backend_pid: Option<u32>,
    ) -> Option<(Vec<String>, String, Option<String>)> {
        if !self.config.auto_yield.enabled || !self.config.auto_yield.lock_on_conflict {
            return None;
        }
        let vram = self.vram.query_gpu(self.gpu_index).ok()?;
        let procs = self
            .vram
            .query_graphics_processes(self.gpu_index)
            .unwrap_or_default();
        let eval = AutoYieldEvaluator::new(&self.config.auto_yield);
        let report =
            eval.detect_conflicts(active_backend_pid, &vram, &procs, self.inspector.as_ref());
        if report.has_conflict() {
            let reason = report
                .reason
                .unwrap_or_else(|| format!("GPU conflict: {}", report.triggers.join(", ")));
            Some((report.triggers, reason, report.triggering_process))
        } else {
            None
        }
    }

    /// Non-blocking administrative status snapshot for `GET /admin/status`.
    /// NEVER acquires `switch_lock` so it responds instantaneously even during a model load.
    pub fn admin_status(&self) -> AdminStatus {
        let now = Instant::now();
        let (
            mut phase,
            mut active_entry,
            auto_yield,
            mut spillover,
            mut spillover_reason,
            telemetry,
            game_lock,
        ) = match self.runtime.read() {
            Ok(rt) => (
                rt.phase,
                rt.active_entry.clone(),
                rt.auto_yield.clone(),
                rt.spillover_suspected_on_current,
                rt.spillover_reason.clone(),
                rt.telemetry.clone(),
                rt.game_lock.status_at(now),
            ),
            Err(_) => (
                RuntimePhase::Idle,
                None,
                AutoYieldStatus::from_config(&self.config.auto_yield),
                false,
                None,
                AdminTelemetry::default(),
                GameLockState::Unlocked.status_at(now),
            ),
        };

        if phase == RuntimePhase::Ready {
            if let Some(ref entry) = active_entry {
                if let Some(reason) = try_check_entry_exited(entry) {
                    warn!(
                        model = %entry.model_id,
                        pid = ?entry.pid,
                        reason = %reason,
                        "detected crashed backend process during admin_status check; resetting to Idle"
                    );
                    if let Ok(mut w) = self.active.try_write() {
                        if w.as_ref().is_some_and(|e| Arc::ptr_eq(e, entry)) {
                            w.take();
                        }
                    }
                    self.set_phase(RuntimePhase::Idle, None);
                    phase = RuntimePhase::Idle;
                    active_entry = None;
                    spillover = false;
                    spillover_reason = None;
                }
            }
        }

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

        let (gpu, host) =
            self.query_admin_telemetry_cached(active_entry.as_ref().and_then(|e| e.pid));

        let auth_enabled = self
            .config
            .server
            .api_key
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
            || self
                .config
                .server
                .admin_api_key
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty());

        let cached_preds = self.cached_predictions.read().ok();
        let cached_info = self.cached_models_info.read().ok();
        let models: Vec<AdminModelInfo> = self
            .catalog
            .entries()
            .into_iter()
            .map(|entry| {
                let id = entry.profile.id.clone();
                let mut item = cached_info
                    .as_ref()
                    .and_then(|g| g.get(&id).cloned())
                    .unwrap_or_else(|| {
                        build_model_info(
                            &self.config,
                            &entry.profile,
                            entry.source,
                            entry.fit_verdict,
                            entry.total_bytes,
                        )
                    });
                item.source = entry.source;
                if entry.fit_verdict.is_some() {
                    item.fit_verdict = entry.fit_verdict;
                }
                if entry.total_bytes > 0 {
                    const GIB: f64 = (1024u64 * 1024 * 1024) as f64;
                    item.file_size_gb =
                        Some(((entry.total_bytes as f64 / GIB) * 100.0).round() / 100.0);
                }
                if let Some(best) = self.profile_store.find_best_for_model(&id) {
                    item.tuned = true;
                    item.tuned_summary = Some(AdminTunedSummary {
                        profile_id: best.id,
                        decode_tps: best.metrics.decode_tps_median,
                        prefill_tps: best.metrics.prefill_tps_median,
                        ttft_ms: best.metrics.ttft_ms_median,
                        speedup_pct: best.speedup_pct,
                        updated_at: best.updated_at_utc.to_rfc3339(),
                    });
                }
                if let Some(pred) = cached_preds
                    .as_ref()
                    .and_then(|g| g.get(&id))
                    .map(|(_, p)| p.clone())
                {
                    item.prediction = Some(pred);
                }
                item
            })
            .collect();
        drop(cached_info);
        drop(cached_preds);

        let discovery = DiscoveryStatusSummary {
            scan_dirs_count: self.catalog.scan_dirs().len(),
            download_dir_configured: self.downloader.download_dir().is_some(),
            active_downloads: self.downloader.active_count(),
        };
        let optimization = self.optimize_manager.lock().ok().and_then(|m| m.summary());

        AdminStatus {
            version: env!("CARGO_PKG_VERSION").to_string(),
            state: phase,
            active_model,
            launch_plan,
            gpu,
            host,
            models,
            auto_yield,
            wddm_guard: AdminWddmStatus {
                spillover_suspected_on_current: spillover,
                spillover_reason,
                calibration_overrides_mb: self.calibration_snapshot(),
                decay_after_clean_runs: self.config.wddm_guard.decay_after_clean_runs,
                decay_step_mb: self.config.wddm_guard.decay_step_mb,
            },
            telemetry,
            game_lock,
            active_preset: self.active_preset_id(),
            available_presets: self.available_presets(),
            security: AdminSecurityStatus {
                auth_enabled,
                admin_localhost_only: self.config.server.admin_localhost_only,
            },
            discovery,
            optimization,
        }
    }

    /// Validates an explicit `POST /admin/load` request before spawning background loading.
    /// Returns `Ok(true)` if the model is already ready, `Ok(false)` if loading should be spawned.
    pub fn check_manual_load(&self, model_id: &str) -> Result<bool, SupervisorError> {
        if !self.has_model(model_id) {
            return Err(SupervisorError::ModelNotFound(model_id.to_string()));
        }
        self.reconcile_expired_lock_if_needed();
        self.check_lock_for_acquire(false)?;
        if let Ok(rt) = self.runtime.read() {
            if rt.phase == RuntimePhase::Optimizing {
                let opt_model = self
                    .optimizing_model_name()
                    .unwrap_or_else(|| "unknown".to_string());
                return Err(SupervisorError::Busy {
                    reason: format!("Model optimization in progress for '{opt_model}'"),
                });
            }
            if rt.phase == RuntimePhase::Ready {
                if let Some(entry) = rt.active_entry.as_ref() {
                    if entry.model_id == model_id
                        && !entry.switching_out.load(Ordering::Acquire)
                        && !entry.yield_pending.load(Ordering::Acquire)
                    {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }

    /// Acquires an active-request lease for `model_id`, lazily loading or hot-swapping as needed.
    pub async fn acquire(&self, model_id: &str) -> Result<ModelLease, SupervisorError> {
        self.acquire_with_options(model_id, false).await
    }

    /// Acquires an active-request lease for `model_id`.
    /// When `force_load` is `true` (via `X-Force-Load: true`), `AutoLocked` may be bypassed
    /// if `auto_yield.allow_force_header` is enabled; `ManualLocked` is never bypassed.
    pub async fn acquire_with_options(
        &self,
        model_id: &str,
        force_load: bool,
    ) -> Result<ModelLease, SupervisorError> {
        let profile = self
            .catalog
            .get_profile(model_id)
            .ok_or_else(|| SupervisorError::ModelNotFound(model_id.to_string()))?;

        if self.shutting_down.load(Ordering::Acquire) {
            return Err(SupervisorError::Cancelled {
                model_id: model_id.to_string(),
                reason: "orchestrator is shutting down".to_string(),
            });
        }

        self.reconcile_expired_lock_if_needed();
        self.check_lock_for_acquire(force_load)?;
        if self
            .runtime
            .read()
            .is_ok_and(|rt| rt.phase == RuntimePhase::Optimizing)
        {
            let opt_model = self
                .optimizing_model_name()
                .unwrap_or_else(|| "unknown".to_string());
            return Err(SupervisorError::OptimizingInProgress {
                model_id: opt_model,
            });
        }

        // Fast path: requested model is already active, alive, and not draining for a switch/yield.
        {
            let guard = self.active.read().await;
            if let Some(entry) = guard.as_ref() {
                if entry.model_id == model_id
                    && !entry.switching_out.load(Ordering::Acquire)
                    && !entry.yield_pending.load(Ordering::Acquire)
                {
                    if let Some(reason) = try_check_entry_exited(entry) {
                        warn!(
                            model = %entry.model_id,
                            pid = ?entry.pid,
                            reason = %reason,
                            "active backend exited unexpectedly on fast path; falling through to respawn"
                        );
                    } else {
                        return Ok(self.create_lease(entry));
                    }
                }
            }
        }

        // Slow path: serialize model load/switch transitions.
        let _switch_guard = self.switch_lock.lock().await;

        if self.shutting_down.load(Ordering::Acquire) {
            return Err(SupervisorError::Cancelled {
                model_id: model_id.to_string(),
                reason: "orchestrator is shutting down".to_string(),
            });
        }

        self.reconcile_expired_lock_if_needed();
        self.check_lock_for_acquire(force_load)?;
        if self
            .runtime
            .read()
            .is_ok_and(|rt| rt.phase == RuntimePhase::Optimizing)
        {
            let opt_model = self
                .optimizing_model_name()
                .unwrap_or_else(|| "unknown".to_string());
            return Err(SupervisorError::OptimizingInProgress {
                model_id: opt_model,
            });
        }

        // Double-checked locking after acquiring switch_lock, including dead-child reaping.
        let mut dead_entry: Option<Arc<ActiveModelEntry>> = None;
        let old_entry = {
            let guard = self.active.read().await;
            if let Some(entry) = guard.as_ref() {
                if let Some(reason) = check_entry_exited(entry).await {
                    warn!(
                        model = %entry.model_id,
                        pid = ?entry.pid,
                        reason = %reason,
                        "reaping dead backend process before reload"
                    );
                    dead_entry = Some(Arc::clone(entry));
                    None
                } else if entry.model_id == model_id
                    && !entry.switching_out.load(Ordering::Acquire)
                    && !entry.yield_pending.load(Ordering::Acquire)
                {
                    return Ok(self.create_lease(entry));
                } else {
                    Some(Arc::clone(entry))
                }
            } else {
                None
            }
        };
        if let Some(dead) = dead_entry {
            {
                let mut w = self.active.write().await;
                if w.as_ref().is_some_and(|e| Arc::ptr_eq(e, &dead)) {
                    w.take();
                }
            }
            stop_entry(&dead).await;
            self.set_phase(RuntimePhase::Idle, None);
        }

        // Load metadata once before making any switch decision.
        let model_info = self.metadata_loader.load(&profile.path).map_err(|e| {
            SupervisorError::MetadataError {
                model_id: model_id.to_string(),
                reason: format!("{e:#}"),
            }
        })?;
        let draft_info =
            match &profile.draft_path {
                Some(dp) => Some(self.metadata_loader.load(dp).map_err(|e| {
                    SupervisorError::MetadataError {
                        model_id: model_id.to_string(),
                        reason: format!("draft model error: {e:#}"),
                    }
                })?),
                None => None,
            };
        let mmproj_spec = match &profile.mmproj_path {
            Some(mp) => {
                let bytes =
                    estimate_mmproj_bytes(mp).map_err(|e| SupervisorError::MetadataError {
                        model_id: model_id.to_string(),
                        reason: format!("mmproj error: {e:#}"),
                    })?;
                Some(MmprojSpec {
                    path: mp.clone(),
                    bytes,
                    offload_cpu: profile.mmproj_offload_cpu,
                })
            }
            None => None,
        };

        let mut solver_cfg = self.config.solver.clone();
        profile.apply_to_solver(&mut solver_cfg);
        // Overlay active runtime preset without mutating the original config.toml.
        let active_preset_id = self
            .runtime
            .read()
            .ok()
            .and_then(|rt| rt.active_preset.clone());
        if let Some(pid) = active_preset_id.as_deref() {
            if let Some(preset) = self.presets.iter().find(|p| p.id == pid) {
                preset.apply_to_solver(&mut solver_cfg);
            }
        }
        let host_info = RealHostTelemetry.query_host();

        // Apply WDDM auto-calibrated extra reserve for this architecture.
        let base_reserve_mb = solver_cfg.safety_margin_mb;
        let cal_key = model_info.architecture.clone();
        let extra_reserve_mb = self.calibration_reserve_mb(&cal_key);
        solver_cfg.safety_margin_mb = base_reserve_mb.saturating_add(extra_reserve_mb);

        // 1. Fail-fast dry-check when switching away from an already-running model.
        let expected_free_after_stop = if let Some(old) = &old_entry {
            let live_vram = self.query_vram()?;
            let measured = old
                .has_actual_vram
                .load(Ordering::Acquire)
                .then(|| old.actual_vram_bytes.load(Ordering::Acquire))
                .filter(|&b| b > 0);
            let reclaimable = measured
                .unwrap_or(old.plan.memory.total_projected_bytes)
                .min(live_vram.used_bytes);
            let mut dry_cfg = solver_cfg.clone();
            dry_cfg.reclaimable_vram_bytes = reclaimable;
            let dry_plan = solve_with_options(
                &model_info,
                draft_info.as_ref(),
                mmproj_spec.as_ref(),
                &live_vram,
                &host_info,
                &dry_cfg,
            );
            if dry_cfg.strict_gpu
                && (!dry_plan.strict_gpu_satisfied || dry_plan.memory.headroom_after_load_bytes < 0)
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
            let mut switching_guard = SwitchingOutGuard::arm(self, Arc::clone(&old));
            let drain_outcome = wait_for_drain(&old, &self.shutting_down).await;

            {
                let mut w = self.active.write().await;
                if w.as_ref().is_some_and(|e| Arc::ptr_eq(e, &old)) {
                    w.take();
                }
            }
            switching_guard.disarm();
            {
                let _unload_guard = UnloadingToIdleGuard::arm(self, Arc::clone(&old));
                info!(
                    model = %old.model_id,
                    drain_cancelled = (drain_outcome == DrainOutcome::Cancelled),
                    "unloading previous model before switch"
                );
                stop_entry(&old).await;
                self.record_clean_run_for_entry(&old).await;
            }

            if drain_outcome == DrainOutcome::Cancelled {
                self.check_lock_for_acquire(force_load)?;
                return Err(SupervisorError::Cancelled {
                    model_id: model_id.to_string(),
                    reason:
                        "model switch drain interrupted by force unload, Game Lock, or shutdown"
                            .to_string(),
                });
            }

            if let Some(expected_free) = expected_free_after_stop {
                self.wait_for_vram_settle(expected_free).await;
            }
        }

        if self.shutting_down.load(Ordering::Acquire) {
            return Err(SupervisorError::Cancelled {
                model_id: model_id.to_string(),
                reason: "orchestrator is shutting down".to_string(),
            });
        }

        // 3. Resolve backend binary and recompute final plan on real live free VRAM (reclaimable = 0).
        let (backend_name, executable) = self
            .config
            .resolve_backend(profile.backend.as_deref())
            .map_err(|e| SupervisorError::BackendStartFailed {
                model_id: model_id.to_string(),
                reason: e.to_string(),
            })?;
        solver_cfg.reclaimable_vram_bytes = 0;
        let fresh_vram = self.query_vram()?;
        let free_before_bytes = fresh_vram.free_bytes;
        let solve_caps = solve_caps_for_backend(&self.cached_backend_flags, &backend_name);
        let mut final_plan = solve_with_capabilities(
            &model_info,
            draft_info.as_ref(),
            mmproj_spec.as_ref(),
            &fresh_vram,
            &host_info,
            &solver_cfg,
            solve_caps,
        );

        // 4. Check compatible TunedProfile auto-apply, allocate port, assemble args.

        let mut tuned_profile_id: Option<String> = None;
        let mut tuned_speedup_pct: Option<f64> = None;
        if self.config.tuner.auto_apply_profiles {
            let hw = HardwareProfile::collect(
                self.vram.as_ref(),
                &RealHostTelemetry,
                self.config.solver.gpu_index,
            );
            let backend_ver = self.backend_version_for(&backend_name);
            let file_size_bytes = total_shard_file_bytes(&model_info);
            let mmproj_bytes = mmproj_spec.as_ref().map(|m| m.bytes).unwrap_or(0);
            let draft_fp = draft_info
                .as_ref()
                .map(|d| compute_model_fingerprint(d, total_shard_file_bytes(d), 0));
            let key = ProfileKey::build(
                &hw,
                backend_ver,
                model_id,
                &model_info,
                file_size_bytes,
                final_plan.ctx_size,
                mmproj_spec.is_some(),
                mmproj_bytes,
                profile.mmproj_offload_cpu,
            )
            .with_parallel(final_plan.parallel)
            .with_draft_fingerprint(draft_fp);
            if let Some(saved) = self.profile_store.find_compatible_best(&key) {
                let candidate_plan = saved.tuning.build_plan(
                    &model_info,
                    draft_info.as_ref(),
                    mmproj_spec.as_ref(),
                    &fresh_vram,
                    &host_info,
                    &solver_cfg,
                );
                let fits_live = candidate_plan.memory.headroom_after_load_bytes >= 0
                    && (!solver_cfg.strict_gpu || candidate_plan.strict_gpu_satisfied);
                if fits_live {
                    info!(
                        model = %model_id,
                        profile_id = %saved.id,
                        speedup_pct = saved.speedup_pct,
                        "applying compatible tuned profile"
                    );
                    final_plan = candidate_plan;
                    tuned_profile_id = Some(saved.id);
                    tuned_speedup_pct = Some(saved.speedup_pct);
                } else {
                    warn!(
                        model = %model_id,
                        profile_id = %saved.id,
                        projected_vram_mb = candidate_plan.memory.total_projected_bytes as f64 / MIB as f64,
                        free_vram_mb = fresh_vram.free_bytes as f64 / MIB as f64,
                        headroom_mb = candidate_plan.memory.headroom_after_load_bytes as f64 / MIB as f64,
                        "saved tuned profile does not fit current live VRAM; falling back to dynamic solver plan"
                    );
                }
            }
        }

        if solver_cfg.strict_gpu
            && (!final_plan.strict_gpu_satisfied || final_plan.memory.headroom_after_load_bytes < 0)
        {
            return Err(SupervisorError::InsufficientVram {
                model_id: model_id.to_string(),
                reason: format!(
                    "model requires more VRAM than currently free ({:.1} MiB free, strict_gpu=true)",
                    fresh_vram.free_bytes as f64 / MIB as f64
                ),
            });
        }

        let port = pick_free_local_port().map_err(|e| SupervisorError::BackendStartFailed {
            model_id: model_id.to_string(),
            reason: e.to_string(),
        })?;

        let args = TuningConfig::apply_to_launch_args(&final_plan, port, &profile.extra_args);

        let api_key = self_backend_supports_api_key(&self.cached_backend_flags, &backend_name)
            .then(generate_ephemeral_api_key)
            .and_then(Result::ok);
        let spec = BackendLaunchSpec {
            model_id: model_id.to_string(),
            backend_name: backend_name.clone(),
            executable,
            port,
            args,
            startup_timeout: Duration::from_secs(self.config.server.startup_timeout_sec.max(1)),
            visible_gpu_index: self.visible_gpu_env(),
            api_key,
        };

        // Atomically verify shutdown/lock state and install the cancel channel so no Game Lock
        // or shutdown signal can slip between the check and the start call.
        let (cancel_tx, cancel_rx) = watch::channel(false);
        {
            let now = Instant::now();
            let mut rt = self
                .runtime
                .write()
                .map_err(|_| SupervisorError::GpuError("runtime state lock poisoned".into()))?;
            if self.shutting_down.load(Ordering::Acquire) {
                return Err(SupervisorError::Cancelled {
                    model_id: model_id.to_string(),
                    reason: "orchestrator is shutting down".to_string(),
                });
            }
            if let Err(block) = rt.game_lock.check_acquire(
                now,
                force_load,
                self.config.auto_yield.allow_force_header,
            ) {
                return Err(SupervisorError::GpuLocked(block));
            }
            if let Ok(mut slot) = self.load_cancel_tx.lock() {
                *slot = Some(cancel_tx);
            }
            rt.phase = RuntimePhase::Loading;
        }
        // Declare `loading_guard` before `cancel_guard` so drop clears `load_cancel_tx` first,
        // then resets `phase` from `Loading` back to `Idle` on early return, cancel, or panic.
        let mut loading_guard = LoadingPhaseGuard::arm(self);
        let cancel_guard = CancelSlotGuard {
            slot: &self.load_cancel_tx,
        };

        let running = match self.runner.start_cancellable(&spec, cancel_rx).await {
            Ok(r) => {
                drop(cancel_guard);
                r
            }
            Err(SupervisorError::Cancelled { model_id, reason }) => {
                drop(cancel_guard);
                drop(loading_guard);
                if let Err(block) = self.runtime.read().ok().map_or(Ok(()), |rt| {
                    rt.game_lock.check_acquire(
                        Instant::now(),
                        force_load,
                        self.config.auto_yield.allow_force_header,
                    )
                }) {
                    return Err(SupervisorError::GpuLocked(block));
                }
                return Err(SupervisorError::Cancelled { model_id, reason });
            }
            Err(e) => {
                drop(cancel_guard);
                drop(loading_guard);
                return Err(e);
            }
        };
        let base_url = running.base_url().to_string();
        let actual_port = running.port();
        let pid = running.pid();
        let running_api_key = running.api_key().map(String::from);

        let entry = Arc::new(ActiveModelEntry {
            model_id: model_id.to_string(),
            architecture: cal_key,
            backend: backend_name,
            base_url,
            port: actual_port,
            pid,
            api_key: running_api_key,
            started_at: Instant::now(),
            plan: final_plan,
            base_reserve_mb,
            calibrated_extra_reserve_mb: extra_reserve_mb,
            tuned_profile_id,
            tuned_speedup_pct,
            free_before_bytes,
            free_after_load_bytes: Arc::new(AtomicU64::new(0)),
            has_free_after_load: Arc::new(AtomicBool::new(false)),
            actual_vram_bytes: Arc::new(AtomicU64::new(0)),
            has_actual_vram: Arc::new(AtomicBool::new(false)),
            spillover_suspected: Arc::new(AtomicBool::new(false)),
            clean_run_recorded: Arc::new(AtomicBool::new(false)),
            first_request_checked: Arc::new(AtomicBool::new(false)),
            active_requests: Arc::new(AtomicUsize::new(0)),
            total_requests: Arc::new(AtomicU64::new(0)),
            last_finished_ms: Arc::new(AtomicU64::new(self.now_ms())),
            drain_notify: Arc::new(Notify::new()),
            drain_cancel: Arc::new(AtomicBool::new(false)),
            yield_pending: Arc::new(AtomicBool::new(false)),
            yield_notify: Arc::clone(&self.yield_notify),
            wddm_recheck_notify: Arc::clone(&self.wddm_recheck_notify),
            switching_out: Arc::new(AtomicBool::new(false)),
            process: Mutex::new(Some(running)),
        });

        // 5. Post-start WDDM spillover check & reserve auto-calibration.
        self.check_and_calibrate_wddm(&entry, false).await;

        // 6. TOCTOU guard: re-verify shutdown / Game Lock before committing Ready state.
        let aborted_err: Option<SupervisorError> = if self.shutting_down.load(Ordering::Acquire) {
            Some(SupervisorError::Cancelled {
                model_id: model_id.to_string(),
                reason: "orchestrator entered shutdown while model finished loading".to_string(),
            })
        } else if let Ok(rt) = self.runtime.read() {
            match rt.game_lock.check_acquire(
                Instant::now(),
                force_load,
                self.config.auto_yield.allow_force_header,
            ) {
                Ok(()) => None,
                Err(block) => Some(SupervisorError::GpuLocked(block)),
            }
        } else {
            None
        };
        if let Some(err) = aborted_err {
            warn!(model = %model_id, pid = ?pid, error = %err, "TOCTOU guard caught lock/shutdown after load; stopping freshly started backend");
            stop_entry(&entry).await;
            drop(loading_guard);
            return Err(err);
        }

        let lease = self.create_lease(&entry);
        {
            let mut w = self.active.write().await;
            *w = Some(Arc::clone(&entry));
        }
        self.set_phase(RuntimePhase::Ready, Some(entry));
        loading_guard.disarm();
        Ok(lease)
    }

    /// Runs the WDDM spillover detector against current NVML `free_bytes` and updates
    /// persistent reserve calibration if spillover or reserve overrun is detected.
    /// When `is_recheck` is `true` (post-first-request recheck), evaluates against the fresh
    /// post-load free VRAM baseline and danger floor rather than stale `free_before_bytes`.
    async fn check_and_calibrate_wddm(&self, entry: &Arc<ActiveModelEntry>, is_recheck: bool) {
        if !self.config.wddm_guard.enabled {
            return;
        }
        let vram = Arc::clone(&self.vram);
        let gpu_idx = self.gpu_index;
        let Ok(Ok(after_vram)) = tokio::task::spawn_blocking(move || vram.query_gpu(gpu_idx)).await
        else {
            return;
        };
        let predicted = entry.plan.memory.total_projected_bytes;
        let (suspected, reasons, actual_bytes) = if is_recheck {
            let cfg = &self.config.wddm_guard;
            let danger_floor = cfg.danger_free_floor_mb.saturating_mul(MIB);
            let overrun_tol = cfg.overrun_tolerance_mb.saturating_mul(MIB);
            let mut r = Vec::new();
            if after_vram.free_bytes < danger_floor {
                r.push(format!(
                    "post-request free VRAM ({:.1} MiB) dropped below danger floor ({} MiB)",
                    after_vram.free_bytes as f64 / MIB as f64,
                    cfg.danger_free_floor_mb
                ));
            }
            let base_free = if entry.has_free_after_load.load(Ordering::Acquire) {
                entry.free_after_load_bytes.load(Ordering::Acquire)
            } else {
                after_vram.free_bytes
            };
            let post_req_drop = base_free.saturating_sub(after_vram.free_bytes);
            if post_req_drop > overrun_tol {
                r.push(format!(
                    "post-request VRAM grew by {:.1} MiB (exceeds {} MiB tolerance from post-load baseline {:.1} MiB)",
                    post_req_drop as f64 / MIB as f64,
                    cfg.overrun_tolerance_mb,
                    base_free as f64 / MIB as f64
                ));
            }
            let total_actual = if entry.has_actual_vram.load(Ordering::Acquire) {
                entry
                    .actual_vram_bytes
                    .load(Ordering::Acquire)
                    .saturating_add(post_req_drop)
            } else {
                entry
                    .free_before_bytes
                    .saturating_sub(after_vram.free_bytes)
            };
            entry
                .free_after_load_bytes
                .store(after_vram.free_bytes, Ordering::Release);
            entry.has_free_after_load.store(true, Ordering::Release);
            (!r.is_empty(), r, total_actual)
        } else {
            let res = check_spillover(
                &self.config.wddm_guard,
                predicted,
                entry.free_before_bytes,
                after_vram.free_bytes,
            );
            entry
                .free_after_load_bytes
                .store(after_vram.free_bytes, Ordering::Release);
            entry.has_free_after_load.store(true, Ordering::Release);
            res
        };
        entry
            .actual_vram_bytes
            .store(actual_bytes, Ordering::Release);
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
                    rt.spillover_reason = Some("vram_check".to_string());
                }
            }
            if !already_bumped {
                let (new_extra, save_snap) = if let Ok(mut store) = self.calibration.lock() {
                    let next = store.bump(&entry.architecture, &self.config.wddm_guard);
                    let snap = self.snapshot_calibration_save(&store);
                    (next, snap)
                } else {
                    (0, None)
                };
                self.persist_calibration_async(save_snap).await;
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
                if let Some(pid) = entry.tuned_profile_id.as_deref() {
                    if self.profile_store.disable_profile(pid) {
                        self.profile_store.save_async().await;
                        warn!(
                            model = %entry.model_id,
                            profile_id = %pid,
                            "auto-disabled tuned profile after WDDM VRAM spillover"
                        );
                    }
                }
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
            // Dekker pair with `ModelLease::drop` requires SeqCst so `yield_notify` cannot be lost.
            entry.yield_pending.store(true, Ordering::SeqCst);
            let active = entry.active_requests.load(Ordering::SeqCst);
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
            if !entry.yield_pending.load(Ordering::SeqCst) {
                return false;
            }
            if entry.active_requests.load(Ordering::SeqCst) > 0 {
                return false;
            }
            entry.switching_out.store(true, Ordering::Release);
            w.take()
        };
        if let Some(entry) = to_stop {
            let _unload_guard = UnloadingToIdleGuard::arm(self, Arc::clone(&entry));
            info!(model = %entry.model_id, "Auto-Yield unloading model");
            stop_entry(&entry).await;
            self.record_clean_run_for_entry(&entry).await;
            return true;
        }
        false
    }

    /// Performs a single Auto-Yield + Game Lock polling tick using the provided evaluator.
    /// Runs even when no model is loaded so active games lock out new requests immediately.
    pub async fn run_auto_yield_tick(&self, evaluator: &mut AutoYieldEvaluator) -> bool {
        if !self.config.auto_yield.enabled {
            return false;
        }

        let now = Instant::now();
        let active_pid = {
            let guard = self.active.read().await;
            guard.as_ref().and_then(|e| e.pid)
        };

        // Handle ManualLocked state (skip auto transitions while active; reconcile when expired).
        let (phase, manual_active, manual_expired) = match self.runtime.read() {
            Ok(rt) => {
                let (ma, me) = match &rt.game_lock {
                    GameLockState::ManualLocked { .. } if !rt.game_lock.is_expired_at(now) => {
                        (true, false)
                    }
                    GameLockState::ManualLocked { .. } => (false, true),
                    _ => (false, false),
                };
                (rt.phase, ma, me)
            }
            Err(_) => (RuntimePhase::Idle, false, false),
        };
        if manual_active {
            evaluator.reset();
            return false;
        }

        let vram_prov = Arc::clone(&self.vram);
        let insp = Arc::clone(&self.inspector);
        let gpu_idx = self.gpu_index;
        let exclude_backend_exes =
            matches!(phase, RuntimePhase::Loading | RuntimePhase::Optimizing)
                && !self.cached_backend_exe_names.is_empty();
        let backend_exes = if exclude_backend_exes {
            self.cached_backend_exe_names.clone()
        } else {
            Vec::new()
        };
        let Ok(Some((vram, procs))) = tokio::task::spawn_blocking(move || {
            let vram = vram_prov.query_gpu(gpu_idx).ok()?;
            let mut procs = vram_prov
                .query_graphics_processes(gpu_idx)
                .unwrap_or_default();
            if !backend_exes.is_empty() {
                procs.retain(|p| {
                    let Some(name) = insp.process_name(p.pid) else {
                        return true;
                    };
                    let lower = name.to_ascii_lowercase();
                    !backend_exes.iter().any(|exe| exe == &lower)
                });
            }
            Some((vram, procs))
        })
        .await
        else {
            return false;
        };

        // Suppress the free VRAM floor check while our own backend is loading/unloading/optimizing weights.
        let check_low_vram = !matches!(
            phase,
            RuntimePhase::Loading | RuntimePhase::Unloading | RuntimePhase::Optimizing
        );
        let report = evaluator.detect_conflicts_with_options(
            active_pid,
            &vram,
            &procs,
            self.inspector.as_ref(),
            check_low_vram,
        );
        let has_conflict = report.has_conflict();
        let lock_on_conflict = self.config.auto_yield.lock_on_conflict;

        if has_conflict {
            let (in_auto_cooldown, triggers_for_reset) = match self.runtime.read() {
                Ok(rt) => match &rt.game_lock {
                    GameLockState::AutoLocked {
                        cooldown_until: Some(_),
                        ..
                    } => (true, Some(report.triggers.clone())),
                    _ => (false, None),
                },
                Err(_) => (false, None),
            };

            // During cooldown or right after ManualLocked TTL expired, re-lock immediately
            // without debounce so launcher -> anticheat -> game transitions cannot slip through.
            if (in_auto_cooldown || manual_expired) && lock_on_conflict {
                let triggers = triggers_for_reset.unwrap_or_else(|| report.triggers.clone());
                let reason = report
                    .reason
                    .unwrap_or_else(|| format!("GPU conflict: {}", triggers.join(", ")));
                let proc_label = report.triggering_process;
                if let Ok(mut rt) = self.runtime.write() {
                    rt.game_lock.enter_auto_lock(triggers);
                    rt.auto_yield.record(AutoYieldEvent {
                        triggered_at_unix: unix_timestamp_now(),
                        reason: reason.clone(),
                        triggering_process: proc_label.clone(),
                    });
                }
                evaluator.reset();
                self.cancel_active_load();
                self.cancel_active_drain();
                if let Some((_job_id, done_rx)) =
                    self.cancel_active_optimization(OptimizeJobStatus::CancelledByGameLock)
                {
                    self.wait_for_optimization_stop(done_rx).await;
                }
                return self.trigger_auto_yield(reason, proc_label).await;
            }

            if let Some(decision) = evaluator.evaluate_report(report) {
                if lock_on_conflict {
                    if let Ok(mut rt) = self.runtime.write() {
                        rt.game_lock.enter_auto_lock(decision.triggers);
                    }
                    // Immediately abort any mid-flight backend load, active drain, or optimization.
                    self.cancel_active_load();
                    self.cancel_active_drain();
                    if let Some((_job_id, done_rx)) =
                        self.cancel_active_optimization(OptimizeJobStatus::CancelledByGameLock)
                    {
                        self.wait_for_optimization_stop(done_rx).await;
                    }
                } else {
                    self.cancel_active_drain();
                }
                return self
                    .trigger_auto_yield(decision.reason, decision.triggering_process)
                    .await;
            }
            return false;
        }

        // No conflicts on this tick: reset debounce and advance cooldown / expiry.
        evaluator.reset();
        let cooldown = Duration::from_secs(self.config.auto_yield.release_cooldown_sec);
        if let Ok(mut rt) = self.runtime.write() {
            if rt.game_lock.on_conflicts_cleared(now, cooldown) {
                rt.auto_yield.triggering_process = None;
                info!("Game Lock released (no active conflicting GPU processes)");
            }
        }
        false
    }

    /// Enables `ManualLocked` (with optional TTL in minutes and optional reason), cancels any
    /// in-flight model load immediately, and unloads any currently running backend.
    pub async fn manual_lock(
        &self,
        minutes: Option<u64>,
        reason: Option<String>,
    ) -> ManualLockReport {
        let now = Instant::now();
        if let Ok(mut rt) = self.runtime.write() {
            rt.game_lock.enter_manual_lock(minutes, reason, now);
        }
        let cancelled_load = self.cancel_active_load();
        self.cancel_active_drain();
        let cancelled_opt = if let Some((job_id, done_rx)) =
            self.cancel_active_optimization(OptimizeJobStatus::CancelledByGameLock)
        {
            info!(job_id = %job_id, "Game Lock preempted active optimization job");
            self.wait_for_optimization_stop(done_rx).await;
            true
        } else {
            false
        };

        // Force-unload any active model immediately (also waits cleanly for a cancelled load to drop switch_lock).
        let unload = self.manual_unload(true).await;
        let status = self.game_lock_status();
        info!(
            mode = status.mode.as_str(),
            expires_in_sec = ?status.expires_in_sec,
            cancelled_load,
            cancelled_opt,
            unloaded_model = ?unload.unloaded_model,
            "manual Game Lock enabled"
        );
        ManualLockReport {
            state: status.state_label().to_string(),
            locked: status.locked,
            mode: status.mode,
            reasons: status.reasons,
            cooldown_remaining_sec: status.cooldown_remaining_sec,
            expires_in_sec: status.expires_in_sec,
            unloaded_model: unload.unloaded_model,
            cancelled_load: cancelled_load || cancelled_opt,
        }
    }

    /// Removes `ManualLocked` and returns the actual current lock state (`unlocked` or
    /// `auto_locked` if a conflicting game/3D process is still running).
    pub async fn manual_unlock(&self) -> GameLockStatus {
        let was_manual = self
            .runtime
            .read()
            .map(|rt| matches!(rt.game_lock, GameLockState::ManualLocked { .. }))
            .unwrap_or(false);

        if was_manual {
            let active_pid = self.active.read().await.as_ref().and_then(|e| e.pid);
            let next_auto = self.probe_auto_lock_triggers(active_pid);
            if let Ok(mut rt) = self.runtime.write() {
                if matches!(rt.game_lock, GameLockState::ManualLocked { .. }) {
                    if let Some((triggers, reason, proc_label)) = next_auto {
                        rt.game_lock.enter_auto_lock(triggers);
                        rt.auto_yield.record(AutoYieldEvent {
                            triggered_at_unix: unix_timestamp_now(),
                            reason,
                            triggering_process: proc_label,
                        });
                        info!("manual Game Lock removed; active conflict kept GPU in AutoLocked");
                    } else {
                        rt.game_lock = GameLockState::Unlocked;
                        rt.auto_yield.triggering_process = None;
                        info!("manual Game Lock removed; GPU is now unlocked");
                    }
                }
            }
        }
        self.game_lock_status()
    }

    /// Manual unload used by `POST /admin/unload[?force=true]`.
    pub async fn manual_unload(&self, force: bool) -> UnloadReport {
        // Immediately abort any mid-flight backend load (and any stuck drain if force=true)
        // before waiting on switch_lock.
        self.cancel_active_load();
        if force {
            self.cancel_active_drain();
        }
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

        let mut switching_guard = SwitchingOutGuard::arm(self, Arc::clone(&entry));
        if !force {
            let _ = wait_for_drain(&entry, &self.shutting_down).await;
        }
        {
            let mut w = self.active.write().await;
            if w.as_ref().is_some_and(|e| Arc::ptr_eq(e, &entry)) {
                w.take();
            }
        }
        switching_guard.disarm();
        let model_name = entry.model_id.clone();
        {
            let _unload_guard = UnloadingToIdleGuard::arm(self, Arc::clone(&entry));
            info!(model = %model_name, force, "manual unload requested");
            stop_entry(&entry).await;
            self.record_clean_run_for_entry(&entry).await;
        }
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
            let _unload_guard = UnloadingToIdleGuard::arm(self, Arc::clone(&entry));
            info!(
                model = %entry.model_id,
                idle_timeout_sec = self.config.server.idle_timeout_sec,
                "unloading idle model"
            );
            stop_entry(&entry).await;
            self.record_clean_run_for_entry(&entry).await;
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
                        let _ = sup.reap_dead_backend().await;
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
        let poll = if sup.config.auto_yield.poll_interval_sec > 0 {
            Duration::from_secs(sup.config.auto_yield.poll_interval_sec)
        } else {
            sup.opts
                .auto_yield_poll_interval
                .max(Duration::from_millis(50))
        };
        let yield_notify = Arc::clone(&sup.yield_notify);
        let wddm_notify = Arc::clone(&sup.wddm_recheck_notify);
        tokio::spawn(async move {
            let mut evaluator = AutoYieldEvaluator::new(&sup.config.auto_yield);
            let mut ticker = tokio::time::interval(poll);
            ticker.tick().await;
            loop {
                tokio::select! {
                    _ = ticker.tick() => {
                        let _ = sup.reap_dead_backend().await;
                        let _ = sup.run_auto_yield_tick(&mut evaluator).await;
                    }
                    _ = yield_notify.notified() => {
                        let _ = sup.unload_if_yield_pending().await;
                    }
                    _ = wddm_notify.notified() => {
                        let entry = sup.active.read().await.clone();
                        if let Some(e) = entry {
                            sup.check_and_calibrate_wddm(&e, true).await;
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

    /// Stops any active backend process and cancels any in-flight load/drain/optimization during graceful shutdown.
    pub async fn shutdown(&self) {
        self.request_shutdown();
        if let Some((_job_id, done_rx)) =
            self.cancel_active_optimization(OptimizeJobStatus::CancelledByUser)
        {
            self.wait_for_optimization_stop(done_rx).await;
        }
        // Guard against any lingering holder of `switch_lock` with a bounded safety timeout
        // after cancelling active load & drain.
        let switch_guard = tokio::time::timeout(Duration::from_secs(5), self.switch_lock.lock())
            .await
            .ok();
        if switch_guard.is_none() {
            warn!("Supervisor::shutdown timed out waiting for switch_lock after 5s; forcing active backend stop");
        }
        let entry = {
            let mut w = self.active.write().await;
            w.take()
        };
        if let Some(e) = entry {
            let _unload_guard = UnloadingToIdleGuard::arm(self, Arc::clone(&e));
            info!(model = %e.model_id, "shutting down active llama-server");
            stop_entry(&e).await;
            self.record_clean_run_for_entry(&e).await;
        }
        drop(switch_guard);
    }

    fn query_admin_telemetry_cached(
        &self,
        active_pid: Option<u32>,
    ) -> (Option<AdminGpuStatus>, AdminHostStatus) {
        const TTL: Duration = Duration::from_millis(500);
        if let Ok(cache) = self.admin_telemetry_cache.lock() {
            if let Some((ts, ref gpu, ref host)) = *cache {
                if ts.elapsed() < TTL {
                    return (gpu.clone(), host.clone());
                }
            }
        }

        let ignore_eval = AutoYieldEvaluator::new(&self.config.auto_yield);
        let driver_version = self.cached_driver_version.clone();
        let gpu = self.vram.query_gpu(self.gpu_index).ok().map(|info| {
            let temperature_c = self.vram.temperature_c(self.gpu_index).ok().flatten();
            let procs = self
                .vram
                .query_all_processes(self.gpu_index)
                .unwrap_or_default()
                .into_iter()
                .map(|p| {
                    let name = self.inspector.process_name(p.pid);
                    let ignored = name.as_deref().is_some_and(|n| ignore_eval.is_ignored(n))
                        || active_pid.is_some_and(|apid| apid == p.pid);
                    AdminGpuProcess {
                        pid: p.pid,
                        name,
                        used_vram_mb: p.used_memory_bytes.map(|b| b as f64 / MIB as f64),
                        kind: Some(p.kind.as_str().to_string()),
                        ignored,
                    }
                })
                .collect();
            let vram_tier = VramTier::from_vram_bytes(info.total_bytes);
            AdminGpuStatus {
                index: info.index,
                name: info.name,
                total_mb: info.total_bytes as f64 / MIB as f64,
                used_mb: info.used_bytes as f64 / MIB as f64,
                free_mb: info.free_bytes as f64 / MIB as f64,
                vram_tier,
                driver_version,
                temperature_c,
                processes: procs,
            }
        });

        let host_info = RealHostTelemetry.query_host();
        let (auto_threads_t, auto_threads_tb) = compute_auto_threads(&host_info);
        let host = AdminHostStatus {
            ram_total_mb: host_info.total_ram_bytes as f64 / MIB as f64,
            ram_free_mb: host_info.available_ram_bytes as f64 / MIB as f64,
            physical_cores: host_info.physical_cores,
            logical_cores: host_info.logical_cores,
            auto_threads_t,
            auto_threads_tb,
        };

        if let Ok(mut cache) = self.admin_telemetry_cache.lock() {
            *cache = Some((Instant::now(), gpu.clone(), host.clone()));
        }
        (gpu, host)
    }

    fn create_lease(&self, entry: &Arc<ActiveModelEntry>) -> ModelLease {
        entry.active_requests.fetch_add(1, Ordering::AcqRel);
        entry.total_requests.fetch_add(1, Ordering::Relaxed);
        let state = entry.snapshot(self.now_ms());
        ModelLease {
            state,
            api_key: entry.api_key.clone(),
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
            .query_gpu(self.gpu_index)
            .map_err(|e| SupervisorError::GpuError(format!("{e:#}")))
    }

    async fn wait_for_vram_settle(&self, expected_free: u64) {
        if self.opts.vram_settle_timeout.is_zero() {
            return;
        }
        let initial_free = self
            .vram
            .query_gpu(self.gpu_index)
            .map(|i| i.free_bytes)
            .unwrap_or(0);
        let deadline = Instant::now() + self.opts.vram_settle_timeout;
        let mut prev_free: Option<u64> = None;
        while Instant::now() < deadline {
            if let Ok(info) = self.vram.query_gpu(self.gpu_index) {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DrainOutcome {
    Drained,
    Cancelled,
}

async fn wait_for_drain(entry: &ActiveModelEntry, shutting_down: &AtomicBool) -> DrainOutcome {
    loop {
        let notified = entry.drain_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if entry.active_requests.load(Ordering::Acquire) == 0 {
            return DrainOutcome::Drained;
        }
        if entry.drain_cancel.load(Ordering::Acquire) || shutting_down.load(Ordering::Acquire) {
            return DrainOutcome::Cancelled;
        }
        notified.await;
    }
}

async fn check_entry_exited(entry: &ActiveModelEntry) -> Option<String> {
    let mut guard = entry.process.lock().await;
    guard.as_mut().and_then(|proc| proc.check_exited())
}

fn try_check_entry_exited(entry: &ActiveModelEntry) -> Option<String> {
    let mut guard = entry.process.try_lock().ok()?;
    guard.as_mut().and_then(|proc| proc.check_exited())
}

fn compute_model_file_size_gb(path: &Path) -> Option<f64> {
    const GIB: f64 = (1024u64 * 1024 * 1024) as f64;
    let total_bytes = match crate::gguf::discover_shards(path) {
        Ok(shards) if !shards.is_empty() => {
            let mut sum = 0u64;
            let mut any = false;
            for shard in shards {
                if let Ok(md) = std::fs::metadata(&shard) {
                    sum = sum.saturating_add(md.len());
                    any = true;
                }
            }
            if any {
                Some(sum)
            } else {
                None
            }
        }
        _ => std::fs::metadata(path).ok().map(|md| md.len()),
    }?;
    Some(((total_bytes as f64 / GIB) * 100.0).round() / 100.0)
}

fn build_model_info(
    config: &AppConfig,
    m: &ModelProfile,
    source: ModelSource,
    fit_verdict: Option<FitVerdict>,
    total_bytes: u64,
) -> AdminModelInfo {
    const GIB: f64 = (1024u64 * 1024 * 1024) as f64;
    let backend = config
        .resolve_backend(m.backend.as_deref())
        .map(|(k, _)| k)
        .unwrap_or_else(|_| m.backend.clone().unwrap_or_else(|| "default".to_string()));
    let file_size_gb = if total_bytes > 0 {
        Some(((total_bytes as f64 / GIB) * 100.0).round() / 100.0)
    } else {
        compute_model_file_size_gb(&m.path)
    };
    AdminModelInfo {
        id: m.id.clone(),
        backend,
        desired_ctx: m.target_context.unwrap_or(config.solver.target_context),
        mmproj_enabled: m.mmproj_path.is_some(),
        file_size_gb,
        source,
        fit_verdict,
        tuned: false,
        tuned_summary: None,
        prediction: None,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_port_in_use_errors_and_replaces_port_arg() {
        assert!(is_port_in_use_error(
            "couldn't bind HTTP server socket: Address already in use"
        ));
        assert!(is_port_in_use_error(
            "Error: Only one usage of each socket address (10048)"
        ));
        assert!(is_port_in_use_error("failed to bind to 127.0.0.1:41234"));
        assert!(!is_port_in_use_error(
            "failed to load model: invalid GGUF magic"
        ));

        let mut args = vec![
            "-m".to_string(),
            "model.gguf".to_string(),
            "--port".to_string(),
            "40000".to_string(),
        ];
        assert!(replace_port_arg(&mut args, 45678));
        assert_eq!(args[3], "45678");
    }

    #[tokio::test]
    async fn zero_request_session_does_not_increment_clean_runs() {
        let dir = tempfile::tempdir().unwrap();
        let cal_path = dir.path().join("vram_calibration.json");
        std::fs::write(&cal_path, r#"{"overrides_mb":{"qwen3moe":256}}"#).unwrap();

        let mut cfg = AppConfig::default();
        cfg.auto_yield.enabled = false;
        cfg.wddm_guard.enabled = true;
        cfg.wddm_guard.calibration_file = Some(cal_path.clone());
        cfg.wddm_guard.decay_after_clean_runs = 1;
        cfg.wddm_guard.decay_step_mb = 128;

        let vram = Arc::new(crate::vram::MockVramProvider::from_mb(
            "Mock GPU", 12288, 10000,
        ));
        let sup = Supervisor::with_dependencies(
            cfg,
            vec![],
            vram,
            Arc::new(NoopRunner),
            Arc::new(GgufFileLoader),
            Arc::new(SystemProcessInspector),
            SupervisorOptions::default(),
        );

        let entry = ActiveModelEntry {
            model_id: "m".into(),
            architecture: "qwen3moe".into(),
            backend: "default".into(),
            base_url: "http://127.0.0.1:1".into(),
            port: 1,
            pid: None,
            api_key: None,
            started_at: Instant::now(),
            plan: crate::solver::SolveResult {
                ctx_size: 4096,
                parallel: 1,
                batch_size: 512,
                ubatch_size: 256,
                kv_type_k: crate::config::KvCacheType::Q8_0,
                kv_type_v: crate::config::KvCacheType::Q8_0,
                flash_attn: crate::config::FlashAttnMode::On,
                ngl: 0,
                total_layers: 0,
                gpu_moe_layers: 0,
                total_moe_layers: 0,
                gpu_moe_bytes: 0,
                cpu_moe_bytes: 0,
                moe_cache_mib: None,
                moe_cache_cpu_share: None,
                mtp_enabled: false,
                mtp_draft_n_max: None,
                threads: None,
                threads_batch: None,
                host_offload_bytes: 0,
                host_active_moe_bytes: 0,
                available_ram_bytes: 0,
                ram_warning: None,
                draft_model_path: None,
                draft_ngl: None,
                mmproj_enabled: false,
                mmproj_vram_mb: 0.0,
                mmproj_offload_cpu: false,
                strategy: OffloadStrategy::AllGpu,
                override_tensors: Vec::new(),
                memory: crate::solver::MemoryBreakdown {
                    total_vram_bytes: 12288 * MIB,
                    free_vram_bytes: 10000 * MIB,
                    reclaimable_vram_bytes: 0,
                    effective_free_vram_bytes: 10000 * MIB,
                    safety_margin_bytes: 512 * MIB,
                    cuda_overhead_bytes: 0,
                    compute_buffer_bytes: 0,
                    draft_model_bytes: 0,
                    mmproj_vram_bytes: 0,
                    usable_for_model_bytes: 9488 * MIB,
                    weights_gpu_bytes: 0,
                    weights_cpu_bytes: 0,
                    kv_cache_bytes: 0,
                    recurrent_state_bytes: 0,
                    total_projected_bytes: 0,
                    headroom_after_load_bytes: 9488 * MIB as i64,
                },
                strict_gpu_satisfied: true,
                warnings: Vec::new(),
                args: Vec::new(),
            },
            base_reserve_mb: 512,
            calibrated_extra_reserve_mb: 256,
            tuned_profile_id: None,
            tuned_speedup_pct: None,
            free_before_bytes: 10000 * MIB,
            free_after_load_bytes: Arc::new(AtomicU64::new(0)),
            has_free_after_load: Arc::new(AtomicBool::new(false)),
            actual_vram_bytes: Arc::new(AtomicU64::new(0)),
            has_actual_vram: Arc::new(AtomicBool::new(false)),
            spillover_suspected: Arc::new(AtomicBool::new(false)),
            clean_run_recorded: Arc::new(AtomicBool::new(false)),
            first_request_checked: Arc::new(AtomicBool::new(false)),
            active_requests: Arc::new(AtomicUsize::new(0)),
            total_requests: Arc::new(AtomicU64::new(0)),
            last_finished_ms: Arc::new(AtomicU64::new(0)),
            drain_notify: Arc::new(Notify::new()),
            drain_cancel: Arc::new(AtomicBool::new(false)),
            yield_pending: Arc::new(AtomicBool::new(false)),
            yield_notify: Arc::new(Notify::new()),
            wddm_recheck_notify: Arc::new(Notify::new()),
            switching_out: Arc::new(AtomicBool::new(false)),
            process: Mutex::new(None),
        };

        sup.record_clean_run_for_entry(&entry).await;
        assert_eq!(
            sup.calibration_reserve_mb("qwen3moe"),
            256,
            "idle session with 0 handled requests must not decay calibration reserve"
        );
        assert_eq!(
            sup.calibration.lock().unwrap().clean_run_count("qwen3moe"),
            0,
            "idle session with 0 handled requests must not increment clean_runs"
        );
    }

    struct NoopRunner;
    #[async_trait]
    impl BackendRunner for NoopRunner {
        async fn start(
            &self,
            _spec: &BackendLaunchSpec,
        ) -> Result<Box<dyn RunningBackend>, SupervisorError> {
            Err(SupervisorError::Busy {
                reason: "noop".into(),
            })
        }
    }
}
