//! Auto-Tuner orchestrator with PerformanceModel ranking/pruning, pre-flight memory checks,
//! OOM/WDDM watermark pruning, branch pruning, cancellation preservation, and single-GPU serialization.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use tokio::sync::{watch, Mutex};

use crate::benchmark::{
    BenchProgressStage, BenchmarkEngine, BenchmarkEnvironment, BenchmarkFailure, BenchmarkRequest,
    BenchmarkSpec,
};
use crate::config::{AutoYieldConfig, KvCacheType, SolverConfig};
use crate::gguf::GgufModelInfo;
use crate::hardware::HardwareProfile;
use crate::host::{HostTelemetry, MIB};
use crate::performance::{PerfFeatures, PerformanceModel, PerformancePrediction};
use crate::solver::{MmprojSpec, SolveResult};
use crate::storage::{
    compute_model_fingerprint, total_shard_file_bytes, ProfileKey, ProfileStore,
    StoredBenchmarkEntry, TunedMetricsSummary, TunedProfile,
};
use crate::supervisor::{pick_free_local_port, BackendLaunchSpec, BackendRunner, ProcessInspector};
use crate::tuner::search_space::{
    generate_phase1_candidates, generate_phase2_candidates, phase1_trial_cap, plan_dry_candidates,
    BackendCapabilities,
};
use crate::tuner::tier_policy::detect_windows_wddm;
use crate::tuner::types::{
    bytes_to_mb, detect_extra_args_conflicts, CandidatePhase, CandidatePlan, OptimizationResult,
    OptimizeProgressEvent, PredictionAccuracySummary, TrialRecord, TrialStatus, TuningBudget,
    TuningConfig, TuningGoal,
};
use crate::vram::{select_gpu_index, VramInfo, VramProvider};

/// Minimum model confidence required before Model-Guided Pruning may skip a candidate.
pub const MODEL_PRUNE_MIN_CONFIDENCE: f64 = 0.70;
/// OOM risk threshold at or above which a high-confidence forecast prunes a candidate.
pub const MODEL_PRUNE_OOM_RISK: f64 = 0.75;
/// Relative score floor (`< best_score * 0.65`) for high-confidence pruning.
pub const MODEL_PRUNE_SCORE_FLOOR_RATIO: f64 = 0.65;

/// Inputs for a single [`AutoTuner::optimize`] execution.
pub struct OptimizeRequest {
    pub model_id: String,
    pub model_info: GgufModelInfo,
    pub model_file_size_bytes: u64,
    pub draft_info: Option<GgufModelInfo>,
    pub mmproj_spec: Option<MmprojSpec>,
    pub base_solver_cfg: SolverConfig,
    pub extra_args: Vec<String>,
    pub backend_name: String,
    pub backend_executable: PathBuf,
    pub backend_version: Option<String>,
    pub backend_caps: BackendCapabilities,
    pub startup_timeout: Duration,
    pub hardware: HardwareProfile,
    pub budget: TuningBudget,
    pub goal: TuningGoal,
    pub max_trials: usize,
    pub apply: bool,
    pub dry_plan: bool,
    pub model_prune: bool,
    pub check_auto_yield: bool,
    pub cancel_rx: watch::Receiver<bool>,
}

/// Coordinates 2-phase empirical tuning on top of [`BenchmarkEngine`], [`PerformanceModel`], and [`ProfileStore`].
pub struct AutoTuner {
    bench: BenchmarkEngine,
    vram: Arc<dyn VramProvider>,
    host: Arc<dyn HostTelemetry>,
    store: Arc<ProfileStore>,
    perf_model: PerformanceModel,
    gpu_mutex: Arc<Mutex<()>>,
}

impl AutoTuner {
    pub fn new(
        runner: Arc<dyn BackendRunner>,
        vram: Arc<dyn VramProvider>,
        host: Arc<dyn HostTelemetry>,
        inspector: Arc<dyn ProcessInspector>,
        auto_yield_cfg: AutoYieldConfig,
        store: ProfileStore,
    ) -> anyhow::Result<Self> {
        Self::with_shared_store(
            runner,
            vram,
            host,
            inspector,
            auto_yield_cfg,
            Arc::new(store),
        )
    }

    pub fn with_shared_store(
        runner: Arc<dyn BackendRunner>,
        vram: Arc<dyn VramProvider>,
        host: Arc<dyn HostTelemetry>,
        inspector: Arc<dyn ProcessInspector>,
        auto_yield_cfg: AutoYieldConfig,
        store: Arc<ProfileStore>,
    ) -> anyhow::Result<Self> {
        let bench = BenchmarkEngine::new(
            runner,
            Arc::clone(&vram),
            Arc::clone(&host),
            inspector,
            auto_yield_cfg,
        )?;
        Ok(Self {
            bench,
            vram,
            host,
            store,
            perf_model: PerformanceModel::new(),
            gpu_mutex: Arc::new(Mutex::new(())),
        })
    }

    pub fn store(&self) -> &ProfileStore {
        self.store.as_ref()
    }

    pub fn store_arc(&self) -> Arc<ProfileStore> {
        Arc::clone(&self.store)
    }

    /// Scores a predicted `(decode, prefill)` relative to a baseline `(base_decode, base_prefill)`.
    fn predicted_score(
        goal: TuningGoal,
        pred: &PerformancePrediction,
        base_decode: f64,
        base_prefill: f64,
    ) -> f64 {
        let d_ratio = if base_decode > 0.0 {
            pred.predicted_decode_tps / base_decode
        } else {
            pred.predicted_decode_tps
        };
        let p_ratio = if base_prefill > 0.0 {
            pred.predicted_prefill_tps / base_prefill
        } else {
            pred.predicted_prefill_tps
        };
        match goal {
            TuningGoal::Balanced => 0.70 * d_ratio + 0.30 * p_ratio,
            TuningGoal::MaxDecode => 0.90 * d_ratio + 0.10 * p_ratio,
            TuningGoal::MaxPrefill => 0.30 * d_ratio + 0.70 * p_ratio,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn score_and_sort_candidates(
        &self,
        candidates: &mut [CandidatePlan],
        req: &OptimizeRequest,
        vram: &VramInfo,
        host: &crate::host::HostInfo,
        history: &[StoredBenchmarkEntry],
        keep_first_baseline: bool,
        base_decode_ref: f64,
        base_prefill_ref: f64,
    ) {
        for cand in candidates.iter_mut() {
            let plan = cand.tuning.build_plan(
                &req.model_info,
                req.draft_info.as_ref(),
                req.mmproj_spec.as_ref(),
                vram,
                host,
                &req.base_solver_cfg,
            );
            let pred = self.perf_model.predict(
                &req.hardware,
                &req.model_info,
                &req.model_id,
                req.model_file_size_bytes,
                &cand.tuning,
                &plan,
                history,
            );
            cand.prediction = Some(pred);
        }

        let (ref_d, ref_p) = if base_decode_ref > 0.0 {
            (base_decode_ref, base_prefill_ref.max(1.0))
        } else if let Some(base_pred) = candidates
            .first()
            .filter(|c| c.phase == CandidatePhase::Baseline)
            .and_then(|c| c.prediction.as_ref())
        {
            (
                base_pred.predicted_decode_tps.max(0.1),
                base_pred.predicted_prefill_tps.max(0.1),
            )
        } else {
            (0.0, 0.0)
        };

        let start = if keep_first_baseline
            && candidates
                .first()
                .is_some_and(|c| c.phase == CandidatePhase::Baseline)
        {
            1
        } else {
            0
        };

        if start < candidates.len() {
            candidates[start..].sort_by(|a, b| {
                let sa = a
                    .prediction
                    .as_ref()
                    .map(|p| Self::predicted_score(req.goal, p, ref_d, ref_p))
                    .unwrap_or(0.0);
                let sb = b
                    .prediction
                    .as_ref()
                    .map(|p| Self::predicted_score(req.goal, p, ref_d, ref_p))
                    .unwrap_or(0.0);
                sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
            });
        }
    }

    fn compute_accuracy_summary(trials: &[TrialRecord]) -> Option<PredictionAccuracySummary> {
        let mut count = 0usize;
        let mut dec_err_sum = 0.0f64;
        let mut pre_err_sum = 0.0f64;
        let mut vram_err_sum = 0.0f64;
        let mut vram_count = 0usize;

        for t in trials {
            if t.status != TrialStatus::Ok {
                continue;
            }
            let (Some(pred), Some(bench)) = (t.prediction.as_ref(), t.benchmark.as_ref()) else {
                continue;
            };
            let (Some(act_d), Some(act_p)) = (bench.decode_tps_median, bench.prefill_tps_median)
            else {
                continue;
            };
            if act_d > 0.0 && act_p > 0.0 {
                dec_err_sum += ((pred.predicted_decode_tps - act_d).abs() / act_d) * 100.0;
                pre_err_sum += ((pred.predicted_prefill_tps - act_p).abs() / act_p) * 100.0;
                count += 1;
            }
            if let Some(peak_vram) = bench.peak_vram_mb {
                vram_err_sum += (pred.predicted_vram_mb - peak_vram).abs();
                vram_count += 1;
            }
        }

        if count == 0 {
            return None;
        }
        Some(PredictionAccuracySummary {
            evaluated_trials: count,
            decode_mape_pct: dec_err_sum / count as f64,
            prefill_mape_pct: pre_err_sum / count as f64,
            vram_mae_mb: (vram_count > 0).then_some(vram_err_sum / vram_count as f64),
        })
    }

    /// Executes coordinate optimization (or returns a ranked dry plan without launching `llama-server`).
    pub async fn optimize(&self, req: OptimizeRequest) -> OptimizationResult {
        self.optimize_with_progress(req, None).await
    }

    /// Executes coordinate optimization while emitting [`OptimizeProgressEvent`] updates
    /// at planning, trial start, backend stage, and trial completion boundaries.
    pub async fn optimize_with_progress(
        &self,
        req: OptimizeRequest,
        progress: Option<Arc<dyn Fn(OptimizeProgressEvent) + Send + Sync>>,
    ) -> OptimizationResult {
        let emit = |event: OptimizeProgressEvent| {
            if let Some(cb) = progress.as_ref() {
                cb(event);
            }
        };

        // Prevent overlapping heavy tuning runs on the same GPU.
        let _gpu_guard = self.gpu_mutex.lock().await;

        let max_trials = req.max_trials.max(1);
        let host_info = {
            let h = Arc::clone(&self.host);
            tokio::task::spawn_blocking(move || h.query_host())
                .await
                .unwrap_or_else(|_| self.host.query_host())
        };
        let initial_vram = self.query_live_vram(req.base_solver_cfg.gpu_index).await;
        let history = self.store.history_snapshot();

        if req.dry_plan {
            let mut planned = plan_dry_candidates(
                &req.model_info,
                req.draft_info.as_ref(),
                req.mmproj_spec.as_ref(),
                &initial_vram,
                &host_info,
                &req.base_solver_cfg,
                req.backend_caps,
                req.budget,
                max_trials,
            );
            // Predict and rank Phase 1 (keeping Baseline #0 first) and Phase 2 separately.
            let p2_start = planned
                .iter()
                .position(|c| c.phase == CandidatePhase::Phase2Fine)
                .unwrap_or(planned.len());
            self.score_and_sort_candidates(
                &mut planned[..p2_start],
                &req,
                &initial_vram,
                &host_info,
                &history,
                true,
                0.0,
                0.0,
            );
            let (base_d, base_p) = planned
                .first()
                .and_then(|c| c.prediction.as_ref())
                .map(|p| (p.predicted_decode_tps, p.predicted_prefill_tps))
                .unwrap_or((0.0, 0.0));
            if p2_start < planned.len() {
                self.score_and_sort_candidates(
                    &mut planned[p2_start..],
                    &req,
                    &initial_vram,
                    &host_info,
                    &history,
                    false,
                    base_d,
                    base_p,
                );
            }
            for (i, c) in planned.iter_mut().enumerate() {
                c.index = i;
            }
            return OptimizationResult {
                model_id: req.model_id,
                budget: req.budget,
                goal: req.goal,
                dry_plan: true,
                cancelled: false,
                applied: false,
                saved_profile_id: None,
                winner_index: None,
                winner_tuning: None,
                baseline_decode_tps: None,
                baseline_prefill_tps: None,
                decode_speedup_pct: None,
                prefill_speedup_pct: None,
                prediction_accuracy: None,
                trials: Vec::new(),
                planned_candidates: planned,
            };
        }

        let mut seen = HashSet::new();
        let mut phase1 = generate_phase1_candidates(
            &req.model_info,
            req.draft_info.as_ref(),
            req.mmproj_spec.as_ref(),
            &initial_vram,
            &host_info,
            &req.base_solver_cfg,
            req.backend_caps,
            req.budget,
            &mut seen,
        );
        self.score_and_sort_candidates(
            &mut phase1,
            &req,
            &initial_vram,
            &host_info,
            &history,
            true,
            0.0,
            0.0,
        );
        for (i, c) in phase1.iter_mut().enumerate() {
            c.index = i;
        }

        let mmproj_enabled = req.mmproj_spec.is_some();
        let mmproj_bytes = req.mmproj_spec.as_ref().map(|m| m.bytes).unwrap_or(0);
        let mmproj_offload_cpu = req.mmproj_spec.as_ref().is_some_and(|m| m.offload_cpu);

        let baseline_tuning = phase1.first().map(|c| c.tuning.clone());
        let mut trials: Vec<TrialRecord> = Vec::new();
        let mut planned_candidates: Vec<CandidatePlan> = phase1.clone();
        let mut cancelled = false;

        // Watermarks from failed OOM / WDDM spillover candidates.
        let mut failed_vram_watermark_mb: Option<f64> = None;
        let mut failed_max_layers_by_kv: HashMap<
            (KvCacheType, KvCacheType, Option<crate::config::MoeStrategy>),
            u32,
        > = HashMap::new();

        let mut base_decode = 0.0f64;
        let mut base_prefill = 0.0f64;
        let mut base_ttft = 0.0f64;

        let mut best_valid: Option<(usize, f64, f64, f64, f64, TuningConfig, TunedMetricsSummary)> =
            None;

        // Execute Phase 1 candidates, reserving at least 2 slots for Phase 2 when max_trials >= 4.
        let p1_cap = phase1_trial_cap(max_trials);
        let extra_args_warnings = detect_extra_args_conflicts(&req.extra_args);
        emit(OptimizeProgressEvent::Planned {
            total_trials: max_trials,
            extra_args_warnings: extra_args_warnings.clone(),
        });
        let mut executed_count = 0usize;
        for cand in phase1 {
            if executed_count >= p1_cap {
                break;
            }
            if *req.cancel_rx.borrow() {
                cancelled = true;
                break;
            }
            let diff = baseline_tuning
                .as_ref()
                .map(|b| cand.tuning.diff_summary(b))
                .unwrap_or_else(|| "baseline".to_string());

            emit(OptimizeProgressEvent::TrialStarted {
                trial_index: cand.index,
                phase: cand.phase,
                label: cand.label.clone(),
            });

            let stage_cb: Option<Arc<dyn Fn(BenchProgressStage) + Send + Sync>> =
                progress.as_ref().map(|cb| {
                    let cb = Arc::clone(cb);
                    let tidx = cand.index;
                    Arc::new(move |stage: BenchProgressStage| {
                        cb(OptimizeProgressEvent::TrialStage {
                            trial_index: tidx,
                            stage,
                        });
                    }) as Arc<dyn Fn(BenchProgressStage) + Send + Sync>
                });

            let record = self
                .run_single_candidate(
                    &req,
                    &cand,
                    diff,
                    mmproj_enabled,
                    mmproj_bytes,
                    mmproj_offload_cpu,
                    &history,
                    &mut failed_vram_watermark_mb,
                    &mut failed_max_layers_by_kv,
                    &mut base_decode,
                    &mut base_prefill,
                    &mut base_ttft,
                    best_valid.as_ref().map(|b| (b.1, b.2)),
                    stage_cb,
                )
                .await;

            if record.status == TrialStatus::Cancelled {
                cancelled = true;
                emit(OptimizeProgressEvent::TrialFinished {
                    trial: record.clone(),
                    current_best_index: best_valid.as_ref().map(|b| b.0),
                    current_best_decode_tps: best_valid.as_ref().map(|b| b.2),
                });
                trials.push(record);
                break;
            }
            if record.status == TrialStatus::Ok {
                executed_count += 1;
                Self::update_best(&mut best_valid, &record, cand.index);
            } else if !matches!(
                record.status,
                TrialStatus::PrunedUnsafeMemory
                    | TrialStatus::PrunedWatermark
                    | TrialStatus::PrunedByModel
            ) {
                executed_count += 1;
            }
            emit(OptimizeProgressEvent::TrialFinished {
                trial: record.clone(),
                current_best_index: best_valid.as_ref().map(|b| b.0),
                current_best_decode_tps: best_valid.as_ref().map(|b| b.2),
            });
            trials.push(record);
        }

        // Phase 2: fine-tune threads & batch size around the Phase 1 winner.
        if !cancelled && executed_count < max_trials {
            if let Some(ref winner_p1) = best_valid.as_ref().map(|b| b.5.clone()) {
                let mut p2 = generate_phase2_candidates(
                    winner_p1,
                    planned_candidates.len(),
                    &req.model_info,
                    req.draft_info.as_ref(),
                    req.mmproj_spec.as_ref(),
                    &initial_vram,
                    &host_info,
                    &req.base_solver_cfg,
                    req.budget,
                    &mut seen,
                );
                let live_history = self.store.history_snapshot();
                self.score_and_sort_candidates(
                    &mut p2,
                    &req,
                    &initial_vram,
                    &host_info,
                    &live_history,
                    false,
                    base_decode,
                    base_prefill,
                );
                let base_idx = planned_candidates.len();
                for (i, c) in p2.iter_mut().enumerate() {
                    c.index = base_idx + i;
                }
                planned_candidates.extend(p2.clone());

                for cand in p2 {
                    if executed_count >= max_trials {
                        break;
                    }
                    if *req.cancel_rx.borrow() {
                        cancelled = true;
                        break;
                    }
                    let diff = baseline_tuning
                        .as_ref()
                        .map(|b| cand.tuning.diff_summary(b))
                        .unwrap_or_else(|| cand.label.clone());

                    emit(OptimizeProgressEvent::TrialStarted {
                        trial_index: cand.index,
                        phase: cand.phase,
                        label: cand.label.clone(),
                    });

                    let stage_cb: Option<Arc<dyn Fn(BenchProgressStage) + Send + Sync>> =
                        progress.as_ref().map(|cb| {
                            let cb = Arc::clone(cb);
                            let tidx = cand.index;
                            Arc::new(move |stage: BenchProgressStage| {
                                cb(OptimizeProgressEvent::TrialStage {
                                    trial_index: tidx,
                                    stage,
                                });
                            })
                                as Arc<dyn Fn(BenchProgressStage) + Send + Sync>
                        });

                    let record = self
                        .run_single_candidate(
                            &req,
                            &cand,
                            diff,
                            mmproj_enabled,
                            mmproj_bytes,
                            mmproj_offload_cpu,
                            &live_history,
                            &mut failed_vram_watermark_mb,
                            &mut failed_max_layers_by_kv,
                            &mut base_decode,
                            &mut base_prefill,
                            &mut base_ttft,
                            best_valid.as_ref().map(|b| (b.1, b.2)),
                            stage_cb,
                        )
                        .await;

                    if record.status == TrialStatus::Cancelled {
                        cancelled = true;
                        emit(OptimizeProgressEvent::TrialFinished {
                            trial: record.clone(),
                            current_best_index: best_valid.as_ref().map(|b| b.0),
                            current_best_decode_tps: best_valid.as_ref().map(|b| b.2),
                        });
                        trials.push(record);
                        break;
                    }
                    if record.status == TrialStatus::Ok {
                        executed_count += 1;
                        Self::update_best(&mut best_valid, &record, cand.index);
                    } else if !matches!(
                        record.status,
                        TrialStatus::PrunedUnsafeMemory
                            | TrialStatus::PrunedWatermark
                            | TrialStatus::PrunedByModel
                    ) {
                        executed_count += 1;
                    }
                    emit(OptimizeProgressEvent::TrialFinished {
                        trial: record.clone(),
                        current_best_index: best_valid.as_ref().map(|b| b.0),
                        current_best_decode_tps: best_valid.as_ref().map(|b| b.2),
                    });
                    trials.push(record);
                }
            }
        }

        let prediction_accuracy = Self::compute_accuracy_summary(&trials);

        // Persist completed benchmark history even when cancelled.
        let mut applied = false;
        let mut saved_profile_id = None;
        let mut winner_index = None;
        let mut winner_tuning = None;
        let mut decode_speedup_pct = None;
        let mut prefill_speedup_pct = None;

        if let Some((w_idx, w_score, w_decode, w_prefill, _w_ttft, w_tuning, w_metrics)) =
            best_valid
        {
            winner_index = Some(w_idx);
            winner_tuning = Some(w_tuning.clone());
            if base_decode > 0.0 {
                decode_speedup_pct = Some(((w_decode - base_decode) / base_decode) * 100.0);
            }
            if base_prefill > 0.0 {
                prefill_speedup_pct = Some(((w_prefill - base_prefill) / base_prefill) * 100.0);
            }

            if req.apply && !cancelled {
                let draft_fp = req
                    .draft_info
                    .as_ref()
                    .map(|d| compute_model_fingerprint(d, total_shard_file_bytes(d), 0));
                let key = ProfileKey::build(
                    &req.hardware,
                    req.backend_version.clone(),
                    &req.model_id,
                    &req.model_info,
                    req.model_file_size_bytes,
                    w_tuning.context_size,
                    mmproj_enabled,
                    mmproj_bytes,
                    mmproj_offload_cpu,
                )
                .with_parallel(req.base_solver_cfg.parallel.max(1))
                .with_draft_fingerprint(draft_fp);
                let id = key.as_id();
                let now = Utc::now();
                let profile = TunedProfile {
                    id: id.clone(),
                    key,
                    tuning: w_tuning,
                    metrics: w_metrics,
                    baseline_decode_tps: if base_decode > 0.0 {
                        base_decode
                    } else {
                        w_decode
                    },
                    speedup_pct: decode_speedup_pct.unwrap_or(0.0),
                    score: w_score,
                    enabled: true,
                    created_at_utc: now,
                    updated_at_utc: now,
                };
                self.store.upsert_best_profile(profile);
                saved_profile_id = Some(id);
                applied = true;
            }
        }

        self.store.save_async().await;

        OptimizationResult {
            model_id: req.model_id,
            budget: req.budget,
            goal: req.goal,
            dry_plan: false,
            cancelled,
            applied,
            saved_profile_id,
            winner_index,
            winner_tuning,
            baseline_decode_tps: (base_decode > 0.0).then_some(base_decode),
            baseline_prefill_tps: (base_prefill > 0.0).then_some(base_prefill),
            decode_speedup_pct,
            prefill_speedup_pct,
            prediction_accuracy,
            trials,
            planned_candidates,
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_single_candidate(
        &self,
        req: &OptimizeRequest,
        cand: &CandidatePlan,
        diff: String,
        mmproj_enabled: bool,
        mmproj_bytes: u64,
        mmproj_offload_cpu: bool,
        history: &[StoredBenchmarkEntry],
        failed_vram_watermark_mb: &mut Option<f64>,
        failed_max_layers_by_kv: &mut HashMap<
            (KvCacheType, KvCacheType, Option<crate::config::MoeStrategy>),
            u32,
        >,
        base_decode: &mut f64,
        base_prefill: &mut f64,
        base_ttft: &mut f64,
        leader: Option<(f64, f64)>, // (best_score, best_decode)
        stage_progress: Option<Arc<dyn Fn(BenchProgressStage) + Send + Sync>>,
    ) -> TrialRecord {
        // 1. Live pre-flight memory check via solver.rs.
        let live_vram = self.query_live_vram(req.base_solver_cfg.gpu_index).await;
        let live_host = {
            let h = Arc::clone(&self.host);
            tokio::task::spawn_blocking(move || h.query_host())
                .await
                .unwrap_or_else(|_| self.host.query_host())
        };
        let plan: SolveResult = cand.tuning.build_plan(
            &req.model_info,
            req.draft_info.as_ref(),
            req.mmproj_spec.as_ref(),
            &live_vram,
            &live_host,
            &req.base_solver_cfg,
        );
        let predicted_vram_mb = bytes_to_mb(plan.memory.total_projected_bytes);
        let features = PerfFeatures::extract(
            &req.hardware,
            &req.model_info,
            req.model_file_size_bytes,
            &cand.tuning,
            &plan,
        );
        let prediction = cand.prediction.clone().unwrap_or_else(|| {
            self.perf_model.predict(
                &req.hardware,
                &req.model_info,
                &req.model_id,
                req.model_file_size_bytes,
                &cand.tuning,
                &plan,
                history,
            )
        });

        // 2. Watermark pruning from prior OOM / WDDM spillover.
        if let Some(wm) = *failed_vram_watermark_mb {
            if predicted_vram_mb >= wm {
                return TrialRecord {
                    index: cand.index,
                    phase: cand.phase,
                    label: cand.label.clone(),
                    diff,
                    tuning: cand.tuning.clone(),
                    status: TrialStatus::PrunedWatermark,
                    status_detail: Some(format!(
                        "predicted VRAM {predicted_vram_mb:.0} MiB >= failed watermark {wm:.0} MiB"
                    )),
                    predicted_vram_mb,
                    score: None,
                    benchmark: None,
                    prediction: Some(prediction),
                    decode_error_pct: None,
                    prefill_error_pct: None,
                };
            }
        }
        let kv_pair = (
            cand.tuning.kv_cache_k,
            cand.tuning.kv_cache_v,
            cand.tuning.moe_strategy,
        );
        if let Some(&max_bad_layers) = failed_max_layers_by_kv.get(&kv_pair) {
            let cur_layers = cand
                .tuning
                .gpu_moe_layers
                .or(cand.tuning.gpu_layers)
                .unwrap_or(0);
            if cur_layers >= max_bad_layers && max_bad_layers > 0 {
                return TrialRecord {
                    index: cand.index,
                    phase: cand.phase,
                    label: cand.label.clone(),
                    diff,
                    tuning: cand.tuning.clone(),
                    status: TrialStatus::PrunedWatermark,
                    status_detail: Some(format!(
                        "layers {cur_layers} >= previously failed {max_bad_layers} at {:?}/{:?}",
                        kv_pair.0, kv_pair.1
                    )),
                    predicted_vram_mb,
                    score: None,
                    benchmark: None,
                    prediction: Some(prediction),
                    decode_error_pct: None,
                    prefill_error_pct: None,
                };
            }
        }

        // 3. Unsafe memory pre-flight check (no llama-server spawn).
        if plan.memory.headroom_after_load_bytes < 0
            || (req.base_solver_cfg.strict_gpu && !plan.strict_gpu_satisfied)
        {
            return TrialRecord {
                index: cand.index,
                phase: cand.phase,
                label: cand.label.clone(),
                diff,
                tuning: cand.tuning.clone(),
                status: TrialStatus::PrunedUnsafeMemory,
                status_detail: Some(format!(
                    "predicted VRAM {predicted_vram_mb:.0} MiB exceeds safe live budget (headroom {:.0} MiB)",
                    plan.memory.headroom_after_load_bytes as f64 / MIB as f64
                )),
                predicted_vram_mb,
                score: None,
                benchmark: None,
                prediction: Some(prediction),
                decode_error_pct: None,
                prefill_error_pct: None,
            };
        }

        // 4. Model-Guided Pruning (never prunes Baseline #0; requires high confidence >= 0.70).
        if req.model_prune
            && cand.phase != CandidatePhase::Baseline
            && prediction.confidence >= MODEL_PRUNE_MIN_CONFIDENCE
        {
            if prediction.oom_risk >= MODEL_PRUNE_OOM_RISK {
                return TrialRecord {
                    index: cand.index,
                    phase: cand.phase,
                    label: cand.label.clone(),
                    diff,
                    tuning: cand.tuning.clone(),
                    status: TrialStatus::PrunedByModel,
                    status_detail: Some(format!(
                        "high OOM risk {:.0}% (conf {:.0}%)",
                        prediction.oom_risk * 100.0,
                        prediction.confidence * 100.0
                    )),
                    predicted_vram_mb,
                    score: None,
                    benchmark: None,
                    prediction: Some(prediction),
                    decode_error_pct: None,
                    prefill_error_pct: None,
                };
            }
            if let Some((best_score, _)) = leader {
                if *base_decode > 0.0 && best_score > 0.0 {
                    let pred_score = Self::predicted_score(
                        req.goal,
                        &prediction,
                        *base_decode,
                        (*base_prefill).max(0.1),
                    );
                    if pred_score < best_score * MODEL_PRUNE_SCORE_FLOOR_RATIO {
                        return TrialRecord {
                            index: cand.index,
                            phase: cand.phase,
                            label: cand.label.clone(),
                            diff,
                            tuning: cand.tuning.clone(),
                            status: TrialStatus::PrunedByModel,
                            status_detail: Some(format!(
                                "predicted score {pred_score:.3} < {:.0}% of leader {best_score:.3} (conf {:.0}%)",
                                MODEL_PRUNE_SCORE_FLOOR_RATIO * 100.0,
                                prediction.confidence * 100.0
                            )),
                            predicted_vram_mb,
                            score: None,
                            benchmark: None,
                            prediction: Some(prediction),
                            decode_error_pct: None,
                            prefill_error_pct: None,
                        };
                    }
                }
            }
        }

        let port = match pick_free_local_port() {
            Ok(p) => p,
            Err(e) => {
                return TrialRecord {
                    index: cand.index,
                    phase: cand.phase,
                    label: cand.label.clone(),
                    diff,
                    tuning: cand.tuning.clone(),
                    status: TrialStatus::Failed,
                    status_detail: Some(format!("failed allocating ephemeral port: {e}")),
                    predicted_vram_mb,
                    score: None,
                    benchmark: None,
                    prediction: Some(prediction),
                    decode_error_pct: None,
                    prefill_error_pct: None,
                };
            }
        };

        let args = TuningConfig::apply_to_launch_args(&plan, port, &req.extra_args);
        let environment = BenchmarkEnvironment {
            fingerprint: req.hardware.fingerprint.clone(),
            gpu_name: req.hardware.selected_gpu().map(|g| g.name.clone()),
            driver_version: req
                .hardware
                .selected_gpu()
                .and_then(|g| g.driver_version.clone()),
            backend_version: req.backend_version.clone(),
            model_id: req.model_id.clone(),
            model_file_size_bytes: req.model_file_size_bytes,
            launch_args: args.clone(),
            predicted_vram_mb,
            timestamp_utc: Utc::now().to_rfc3339(),
        };

        let launch_spec = BackendLaunchSpec {
            model_id: req.model_id.clone(),
            backend_name: req.backend_name.clone(),
            executable: req.backend_executable.clone(),
            port,
            args,
            startup_timeout: req.startup_timeout,
            visible_gpu_index: req
                .base_solver_cfg
                .gpu_index
                .or(req.hardware.selected_gpu_index),
            api_key: None,
        };

        let bench_spec = BenchmarkSpec {
            prompt_tokens_target: req.budget.prompt_tokens(),
            max_gen_tokens: req.budget.gen_tokens(),
            warmup_runs: req.budget.warmup_runs(),
            measured_runs: req.budget.measured_runs(),
            ..BenchmarkSpec::default()
        };

        let bench_res = self
            .bench
            .run_with_progress(
                BenchmarkRequest {
                    spec: bench_spec,
                    launch_spec,
                    environment,
                    gpu_index: req
                        .base_solver_cfg
                        .gpu_index
                        .or(req.hardware.selected_gpu_index),
                    check_auto_yield: req.check_auto_yield,
                    cancel_rx: req.cancel_rx.clone(),
                },
                stage_progress,
            )
            .await;

        let draft_fp = req
            .draft_info
            .as_ref()
            .map(|d| compute_model_fingerprint(d, total_shard_file_bytes(d), 0));
        let key = ProfileKey::build(
            &req.hardware,
            req.backend_version.clone(),
            &req.model_id,
            &req.model_info,
            req.model_file_size_bytes,
            cand.tuning.context_size,
            mmproj_enabled,
            mmproj_bytes,
            mmproj_offload_cpu,
        )
        .with_parallel(plan.parallel)
        .with_draft_fingerprint(draft_fp);

        let total_vram_mb = bytes_to_mb(live_vram.total_bytes);
        let total_ram_mb = bytes_to_mb(live_host.total_ram_bytes);
        let tier = req.hardware.primary_vram_tier();
        let is_wddm = detect_windows_wddm();

        if !bench_res.successful {
            let reason = bench_res.failure_reason;
            if matches!(
                reason,
                Some(BenchmarkFailure::Oom) | Some(BenchmarkFailure::WddmSpillover)
            ) {
                let prev = *failed_vram_watermark_mb;
                *failed_vram_watermark_mb =
                    Some(prev.map_or(predicted_vram_mb, |p| p.min(predicted_vram_mb)));
                if let Some(layers) = cand.tuning.gpu_moe_layers.or(cand.tuning.gpu_layers) {
                    failed_max_layers_by_kv
                        .entry(kv_pair)
                        .and_modify(|m| *m = (*m).min(layers))
                        .or_insert(layers);
                }
            }
            let status = if reason == Some(BenchmarkFailure::Cancelled) {
                TrialStatus::Cancelled
            } else {
                TrialStatus::Failed
            };
            let entry =
                StoredBenchmarkEntry::from_benchmark(key, cand.tuning.clone(), &bench_res, None)
                    .with_performance_context(
                        tier,
                        total_vram_mb,
                        total_ram_mb,
                        live_host.logical_cores,
                        is_wddm,
                        Some(features),
                        Some(prediction.predicted_decode_tps),
                        Some(prediction.predicted_prefill_tps),
                        Some(prediction.confidence),
                    );
            self.store.record_benchmark(entry);
            return TrialRecord {
                index: cand.index,
                phase: cand.phase,
                label: cand.label.clone(),
                diff,
                tuning: cand.tuning.clone(),
                status,
                status_detail: bench_res.failure_detail.clone(),
                predicted_vram_mb,
                score: None,
                benchmark: Some(bench_res),
                prediction: Some(prediction),
                decode_error_pct: None,
                prefill_error_pct: None,
            };
        }

        let decode = bench_res.decode_tps_median.unwrap_or(0.0);
        let prefill = bench_res.prefill_tps_median.unwrap_or(0.0);
        let ttft = bench_res.ttft_ms_median.unwrap_or(0.0);

        if *base_decode <= 0.0 && decode > 0.0 {
            *base_decode = decode;
            *base_prefill = prefill;
            *base_ttft = ttft;
        }

        let score = req.goal.score(
            decode,
            prefill,
            ttft,
            *base_decode,
            *base_prefill,
            *base_ttft,
            bench_res.background_load_warning,
        );

        let decode_error_pct = (decode > 0.0)
            .then_some(((prediction.predicted_decode_tps - decode).abs() / decode) * 100.0);
        let prefill_error_pct = (prefill > 0.0)
            .then_some(((prediction.predicted_prefill_tps - prefill).abs() / prefill) * 100.0);

        let mut detail = None;
        if let Some((_, leader_decode)) = leader {
            if leader_decode > 0.0 && decode < leader_decode * 0.65 {
                detail = Some(format!(
                    "branch unpromising: decode {decode:.2} tok/s is >35% slower than leader {leader_decode:.2} tok/s"
                ));
            }
        }

        let entry =
            StoredBenchmarkEntry::from_benchmark(key, cand.tuning.clone(), &bench_res, Some(score))
                .with_performance_context(
                    tier,
                    total_vram_mb,
                    total_ram_mb,
                    live_host.logical_cores,
                    is_wddm,
                    Some(features),
                    Some(prediction.predicted_decode_tps),
                    Some(prediction.predicted_prefill_tps),
                    Some(prediction.confidence),
                );
        self.store.record_benchmark(entry);

        TrialRecord {
            index: cand.index,
            phase: cand.phase,
            label: cand.label.clone(),
            diff,
            tuning: cand.tuning.clone(),
            status: TrialStatus::Ok,
            status_detail: detail,
            predicted_vram_mb,
            score: Some(score),
            benchmark: Some(bench_res),
            prediction: Some(prediction),
            decode_error_pct,
            prefill_error_pct,
        }
    }

    #[allow(clippy::type_complexity)]
    fn update_best(
        best: &mut Option<(usize, f64, f64, f64, f64, TuningConfig, TunedMetricsSummary)>,
        record: &TrialRecord,
        idx: usize,
    ) {
        let Some(score) = record.score else {
            return;
        };
        let Some(ref bench) = record.benchmark else {
            return;
        };
        if !bench.successful
            || matches!(
                bench.failure_reason,
                Some(BenchmarkFailure::Oom) | Some(BenchmarkFailure::WddmSpillover)
            )
        {
            return;
        }
        let decode = bench.decode_tps_median.unwrap_or(0.0);
        let prefill = bench.prefill_tps_median.unwrap_or(0.0);
        let ttft = bench.ttft_ms_median.unwrap_or(0.0);
        let should_replace = match best {
            None => true,
            Some((_, prev_score, _, _, _, _, _)) => score > *prev_score,
        };
        if should_replace {
            *best = Some((
                idx,
                score,
                decode,
                prefill,
                ttft,
                record.tuning.clone(),
                TunedMetricsSummary {
                    decode_tps_median: decode,
                    prefill_tps_median: prefill,
                    ttft_ms_median: ttft,
                    peak_vram_mb: bench.peak_vram_mb,
                    peak_ram_mb: bench.peak_ram_mb,
                    startup_time_ms: bench.startup_time_ms,
                },
            ));
        }
    }

    async fn query_live_vram(&self, configured_gpu_index: Option<u32>) -> VramInfo {
        let vram = Arc::clone(&self.vram);
        tokio::task::spawn_blocking(move || match vram.list_gpus() {
            Ok(gpus) if !gpus.is_empty() => {
                let idx = select_gpu_index(configured_gpu_index, &gpus);
                gpus.into_iter()
                    .find(|g| g.index == idx)
                    .unwrap_or_else(cpu_fallback_vram)
            }
            _ => cpu_fallback_vram(),
        })
        .await
        .unwrap_or_else(|_| cpu_fallback_vram())
    }
}

fn cpu_fallback_vram() -> VramInfo {
    VramInfo {
        index: 0,
        vendor: "CPU".to_string(),
        name: "No NVIDIA GPU (CPU fallback)".to_string(),
        total_bytes: 0,
        free_bytes: 0,
        used_bytes: 0,
        compute_capability: None,
        source: "cpu_fallback".to_string(),
    }
}
