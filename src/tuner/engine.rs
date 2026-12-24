//! Auto-Tuner orchestrator with pre-flight memory checks, OOM/WDDM watermark pruning,
//! branch pruning, cancellation preservation, and single-GPU serialization.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use tokio::sync::{watch, Mutex};

use crate::benchmark::{
    BenchmarkEngine, BenchmarkEnvironment, BenchmarkFailure, BenchmarkRequest, BenchmarkSpec,
};
use crate::config::{AutoYieldConfig, KvCacheType, SolverConfig};
use crate::gguf::GgufModelInfo;
use crate::hardware::HardwareProfile;
use crate::host::{HostTelemetry, MIB};
use crate::solver::{MmprojSpec, SolveResult};
use crate::storage::{
    ProfileKey, ProfileStore, StoredBenchmarkEntry, TunedMetricsSummary, TunedProfile,
};
use crate::supervisor::{pick_free_local_port, BackendLaunchSpec, BackendRunner, ProcessInspector};
use crate::tuner::search_space::{
    generate_phase1_candidates, generate_phase2_candidates, phase1_trial_cap,
    plan_dry_candidates, BackendCapabilities,
};
use crate::tuner::types::{
    bytes_to_mb, CandidatePlan, OptimizationResult, TrialRecord, TrialStatus, TuningBudget,
    TuningConfig, TuningGoal,
};
use crate::vram::{select_gpu_index, VramInfo, VramProvider};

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
    pub check_auto_yield: bool,
    pub cancel_rx: watch::Receiver<bool>,
}

/// Coordinates 2-phase empirical tuning on top of [`BenchmarkEngine`] and [`ProfileStore`].
pub struct AutoTuner {
    bench: BenchmarkEngine,
    vram: Arc<dyn VramProvider>,
    host: Arc<dyn HostTelemetry>,
    store: ProfileStore,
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
            gpu_mutex: Arc::new(Mutex::new(())),
        })
    }

    pub fn store(&self) -> &ProfileStore {
        &self.store
    }

    /// Executes coordinate optimization (or returns a dry plan without launching `llama-server`).
    pub async fn optimize(&self, req: OptimizeRequest) -> OptimizationResult {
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

        if req.dry_plan {
            let planned = plan_dry_candidates(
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
                trials: Vec::new(),
                planned_candidates: planned,
            };
        }

        let mut seen = HashSet::new();
        let phase1 = generate_phase1_candidates(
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

        let mmproj_enabled = req.mmproj_spec.is_some();
        let mmproj_bytes = req.mmproj_spec.as_ref().map(|m| m.bytes).unwrap_or(0);
        let mmproj_offload_cpu = req.mmproj_spec.as_ref().is_some_and(|m| m.offload_cpu);

        let baseline_tuning = phase1.first().map(|c| c.tuning.clone());
        let mut trials: Vec<TrialRecord> = Vec::new();
        let mut planned_candidates: Vec<CandidatePlan> = phase1.clone();
        let mut cancelled = false;

        // Watermarks from failed OOM / WDDM spillover candidates.
        let mut failed_vram_watermark_mb: Option<f64> = None;
        let mut failed_max_layers_by_kv: HashMap<(KvCacheType, KvCacheType), u32> = HashMap::new();

        let mut base_decode = 0.0f64;
        let mut base_prefill = 0.0f64;
        let mut base_ttft = 0.0f64;

        let mut best_valid: Option<(usize, f64, f64, f64, f64, TuningConfig, TunedMetricsSummary)> =
            None;

        // Execute Phase 1 candidates, reserving at least 2 slots for Phase 2 when max_trials >= 4.
        let p1_cap = phase1_trial_cap(max_trials);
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

            let record = self
                .run_single_candidate(
                    &req,
                    &cand,
                    diff,
                    mmproj_enabled,
                    mmproj_bytes,
                    mmproj_offload_cpu,
                    &mut failed_vram_watermark_mb,
                    &mut failed_max_layers_by_kv,
                    &mut base_decode,
                    &mut base_prefill,
                    &mut base_ttft,
                    best_valid.as_ref().map(|b| b.2),
                )
                .await;

            if record.status == TrialStatus::Cancelled {
                cancelled = true;
                trials.push(record);
                break;
            }
            if record.status == TrialStatus::Ok {
                executed_count += 1;
                Self::update_best(&mut best_valid, &record, cand.index);
            } else if !matches!(
                record.status,
                TrialStatus::PrunedUnsafeMemory | TrialStatus::PrunedWatermark
            ) {
                executed_count += 1;
            }
            trials.push(record);
        }

        // Phase 2: fine-tune threads & batch size around the Phase 1 winner.
        if !cancelled && executed_count < max_trials {
            if let Some(ref winner_p1) = best_valid.as_ref().map(|b| b.5.clone()) {
                let p2 = generate_phase2_candidates(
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

                    let record = self
                        .run_single_candidate(
                            &req,
                            &cand,
                            diff,
                            mmproj_enabled,
                            mmproj_bytes,
                            mmproj_offload_cpu,
                            &mut failed_vram_watermark_mb,
                            &mut failed_max_layers_by_kv,
                            &mut base_decode,
                            &mut base_prefill,
                            &mut base_ttft,
                            best_valid.as_ref().map(|b| b.2),
                        )
                        .await;

                    if record.status == TrialStatus::Cancelled {
                        cancelled = true;
                        trials.push(record);
                        break;
                    }
                    if record.status == TrialStatus::Ok {
                        executed_count += 1;
                        Self::update_best(&mut best_valid, &record, cand.index);
                    } else if !matches!(
                        record.status,
                        TrialStatus::PrunedUnsafeMemory | TrialStatus::PrunedWatermark
                    ) {
                        executed_count += 1;
                    }
                    trials.push(record);
                }
            }
        }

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
                );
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
        failed_vram_watermark_mb: &mut Option<f64>,
        failed_max_layers_by_kv: &mut HashMap<(KvCacheType, KvCacheType), u32>,
        base_decode: &mut f64,
        base_prefill: &mut f64,
        base_ttft: &mut f64,
        leader_decode: Option<f64>,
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
                };
            }
        }
        let kv_pair = (cand.tuning.kv_cache_k, cand.tuning.kv_cache_v);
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
            };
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
            .run(BenchmarkRequest {
                spec: bench_spec,
                launch_spec,
                environment,
                gpu_index: req
                    .base_solver_cfg
                    .gpu_index
                    .or(req.hardware.selected_gpu_index),
                check_auto_yield: req.check_auto_yield,
                cancel_rx: req.cancel_rx.clone(),
            })
            .await;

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
        );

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
            self.store.record_benchmark(StoredBenchmarkEntry::from_benchmark(
                key,
                cand.tuning.clone(),
                &bench_res,
                None,
            ));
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

        let mut detail = None;
        if let Some(leader) = leader_decode {
            if leader > 0.0 && decode < leader * 0.65 {
                detail = Some(format!(
                    "branch unpromising: decode {decode:.2} tok/s is >35% slower than leader {leader:.2} tok/s"
                ));
            }
        }

        self.store.record_benchmark(StoredBenchmarkEntry::from_benchmark(
            key,
            cand.tuning.clone(),
            &bench_res,
            Some(score),
        ));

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
