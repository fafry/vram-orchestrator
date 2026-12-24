//! Core types for the coordinate Auto-Tuner (`TuningConfig`, `TuningBudget`, `TuningGoal`).

use serde::{Deserialize, Serialize};

use crate::benchmark::{BenchProgressStage, BenchmarkResult};
use crate::config::{EnableMtpMode, FlashAttnMode, KvCacheType, MoeStrategy, SolverConfig};
use crate::gguf::GgufModelInfo;
use crate::host::HostInfo;
use crate::performance::PerformancePrediction;
use crate::solver::{
    build_blk_ot_rule, estimate_compute_buffer_bytes, kv_cache_bytes, layer_kv_cache_bytes,
    layer_recurrent_state_bytes, recurrent_state_bytes, solve_with_options, MmprojSpec,
    OffloadStrategy, SolveResult, MIB, MOE_FULL_GPU_NGL,
};
use crate::vram::VramInfo;

/// Alias reusing [`KvCacheType`] so solver, storage, and tuner share one type.
pub type KvQuant = KvCacheType;

/// Unified tuning configuration covering both Dense and MoE models.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TuningConfig {
    pub context_size: u32,
    pub kv_cache_k: KvQuant,
    pub kv_cache_v: KvQuant,
    pub flash_attention: bool,
    pub batch_size: u32,
    #[serde(default)]
    pub ubatch_size: Option<u32>,
    pub threads_gen: u32,
    pub threads_batch: u32,
    /// Dense layer offload (`-ngl`), honoring the `fit_ngl + 1` output-layer convention from v0.4.1.
    #[serde(default)]
    pub gpu_layers: Option<u32>,
    /// MoE placement strategy (`StaticPartial`, `DynamicCache`, `Hybrid`, `Auto`).
    #[serde(default)]
    pub moe_strategy: Option<MoeStrategy>,
    /// Number of MoE routed-expert layers pinned on GPU (for `StaticPartial`/`Hybrid`).
    #[serde(default)]
    pub gpu_moe_layers: Option<u32>,
    /// GPU MoE cache size in MiB (`--moe-cache-mib`).
    #[serde(default)]
    pub moe_cache_mib: Option<u64>,
    /// Enable built-in MTP speculative decoding (`--spec-type draft-mtp`).
    #[serde(default)]
    pub enable_mtp: bool,
}

impl TuningConfig {
    /// Extracts a canonical [`TuningConfig`] from a solver-produced [`SolveResult`].
    pub fn from_solve_result(plan: &SolveResult, cfg: &SolverConfig, host: &HostInfo) -> Self {
        let is_moe = plan.total_moe_layers > 0;
        let moe_strategy = if is_moe {
            match &plan.strategy {
                OffloadStrategy::PartialMoeOffload { .. } => Some(MoeStrategy::StaticPartial),
                OffloadStrategy::MoeDynamicCache { .. } => Some(MoeStrategy::DynamicCache),
                OffloadStrategy::HybridMoeCache { .. } => Some(MoeStrategy::Hybrid),
                OffloadStrategy::AllGpu | OffloadStrategy::PerLayerEmbdCpu => {
                    Some(MoeStrategy::StaticPartial)
                }
                _ => Some(cfg.moe_strategy),
            }
        } else {
            None
        };
        let (default_t, default_tb) = crate::solver::compute_auto_threads(host);
        Self {
            context_size: plan.ctx_size,
            kv_cache_k: plan.kv_type_k,
            kv_cache_v: plan.kv_type_v,
            flash_attention: !matches!(plan.flash_attn, FlashAttnMode::Off),
            batch_size: plan.batch_size,
            ubatch_size: Some(plan.ubatch_size),
            threads_gen: plan.threads.unwrap_or(default_t),
            threads_batch: plan.threads_batch.unwrap_or(default_tb),
            gpu_layers: if is_moe { None } else { Some(plan.ngl) },
            moe_strategy,
            gpu_moe_layers: if is_moe {
                Some(plan.gpu_moe_layers)
            } else {
                None
            },
            moe_cache_mib: plan.moe_cache_mib,
            enable_mtp: plan.mtp_enabled,
        }
    }

    /// Overlays this tuning configuration onto a cloned [`SolverConfig`].
    pub fn to_solve_overrides(&self, base: &SolverConfig) -> SolverConfig {
        let mut cfg = base.clone();
        cfg.target_context = self.context_size;
        if cfg.min_context > self.context_size {
            cfg.min_context = self.context_size;
        }
        if cfg.max_context < self.context_size {
            cfg.max_context = self.context_size;
        }
        cfg.kv_cache_preferences = vec![self.kv_cache_k];
        cfg.flash_attn = if self.flash_attention {
            FlashAttnMode::On
        } else {
            FlashAttnMode::Off
        };
        cfg.batch_size = self.batch_size.max(1);
        if let Some(ub) = self.ubatch_size {
            cfg.ubatch_size = ub.max(1).min(cfg.batch_size);
        } else {
            cfg.ubatch_size = cfg.ubatch_size.min(cfg.batch_size).max(1);
        }
        cfg.auto_threads = false;
        cfg.threads = Some(self.threads_gen.max(1));
        cfg.threads_batch = Some(self.threads_batch.max(self.threads_gen.max(1)));
        if let Some(ms) = self.moe_strategy {
            cfg.moe_strategy = ms;
        }
        cfg.moe_cache_mib = self.moe_cache_mib;
        cfg.enable_mtp = if self.enable_mtp {
            EnableMtpMode::On
        } else {
            EnableMtpMode::Off
        };
        cfg
    }

    /// Builds a complete [`SolveResult`] and `llama-server` argument vector using `solver.rs`
    /// as the single source of truth, then applies any exact layer/override refinements.
    pub fn build_plan(
        &self,
        model: &GgufModelInfo,
        draft: Option<&GgufModelInfo>,
        mmproj: Option<&MmprojSpec>,
        vram: &VramInfo,
        host: &HostInfo,
        base_cfg: &SolverConfig,
    ) -> SolveResult {
        let solver_cfg = self.to_solve_overrides(base_cfg);
        let mut plan = solve_with_options(model, draft, mmproj, vram, host, &solver_cfg);

        // Ensure KV types & flash attention match the exact tuning choice (note: quantized KV requires FA on).
        let effective_fa = if self.flash_attention
            || self.kv_cache_k.requires_flash_attn()
            || self.kv_cache_v.requires_flash_attn()
        {
            FlashAttnMode::On
        } else {
            FlashAttnMode::Off
        };
        plan.flash_attn = effective_fa;
        replace_flag_value(&mut plan.args, "-fa", effective_fa.as_cli_value());

        if plan.kv_type_k != self.kv_cache_k || plan.kv_type_v != self.kv_cache_v {
            let old_kv = plan.memory.kv_cache_bytes;
            let k_bytes = kv_cache_bytes(model, self.kv_cache_k, plan.ctx_size, plan.parallel) / 2;
            let v_bytes = kv_cache_bytes(model, self.kv_cache_v, plan.ctx_size, plan.parallel) / 2;
            let new_kv = k_bytes.saturating_add(v_bytes);
            plan.kv_type_k = self.kv_cache_k;
            plan.kv_type_v = self.kv_cache_v;
            plan.memory.kv_cache_bytes = new_kv;
            plan.memory.total_projected_bytes = plan
                .memory
                .total_projected_bytes
                .saturating_sub(old_kv)
                .saturating_add(new_kv);
            replace_flag_value(&mut plan.args, "-ctk", self.kv_cache_k.as_cli_value());
            replace_flag_value(&mut plan.args, "-ctv", self.kv_cache_v.as_cli_value());
        }

        // Apply explicit MoE GPU layer count override (e.g. +1/-1/-2 layer search).
        if model.is_moe() && !model.moe_layer_bytes.is_empty() {
            if let Some(target_gpu_moe) = self.gpu_moe_layers {
                let total_moe = model.moe_layer_bytes.len() as u32;
                let clamped = target_gpu_moe.min(total_moe);
                if clamped != plan.gpu_moe_layers {
                    let old_gpu_moe = plan.gpu_moe_bytes;
                    let old_cpu_moe = plan.cpu_moe_bytes;

                    // Keep the first `clamped` MoE layers (sorted by index via BTreeMap) on GPU, matching solver convention.
                    let mut new_gpu_moe = 0u64;
                    let mut new_cpu_moe = 0u64;
                    let mut cpu_indices = Vec::new();
                    for (pos, (&blk_idx, &bytes)) in model.moe_layer_bytes.iter().enumerate() {
                        if (pos as u32) < clamped {
                            new_gpu_moe = new_gpu_moe.saturating_add(bytes);
                        } else {
                            new_cpu_moe = new_cpu_moe.saturating_add(bytes);
                            cpu_indices.push(blk_idx);
                        }
                    }

                    let mut ot_rules = Vec::new();
                    if let Some(rule) = build_blk_ot_rule(&cpu_indices) {
                        ot_rules.push(rule);
                    }
                    if solver_cfg.allow_embedding_cpu_offload && model.per_layer_embd_bytes > 0 {
                        ot_rules.push(r"per_layer_token_embd\.weight$=CPU".to_string());
                    }

                    plan.gpu_moe_layers = clamped;
                    plan.gpu_moe_bytes = new_gpu_moe;
                    plan.cpu_moe_bytes = new_cpu_moe;
                    plan.override_tensors = ot_rules;
                    plan.ngl = MOE_FULL_GPU_NGL;
                    plan.strategy = match self.moe_strategy {
                        Some(MoeStrategy::Hybrid) if plan.moe_cache_mib.is_some() => {
                            OffloadStrategy::HybridMoeCache {
                                gpu_moe_layers: clamped,
                                total_moe_layers: total_moe,
                                cache_mib: plan.moe_cache_mib.unwrap_or(0),
                            }
                        }
                        Some(MoeStrategy::DynamicCache) if plan.moe_cache_mib.is_some() => {
                            OffloadStrategy::MoeDynamicCache {
                                cache_mib: plan.moe_cache_mib.unwrap_or(0),
                                total_moe_layers: total_moe,
                            }
                        }
                        _ if clamped == total_moe => OffloadStrategy::AllGpu,
                        _ if clamped == 0 => OffloadStrategy::MoeExpertsCpu,
                        _ => OffloadStrategy::PartialMoeOffload {
                            gpu_moe_layers: clamped,
                            total_moe_layers: total_moe,
                        },
                    };

                    plan.memory.weights_gpu_bytes = plan
                        .memory
                        .weights_gpu_bytes
                        .saturating_sub(old_gpu_moe)
                        .saturating_add(new_gpu_moe);
                    plan.memory.weights_cpu_bytes = plan
                        .memory
                        .weights_cpu_bytes
                        .saturating_sub(old_cpu_moe)
                        .saturating_add(new_cpu_moe);
                    plan.memory.total_projected_bytes = plan
                        .memory
                        .total_projected_bytes
                        .saturating_sub(old_gpu_moe)
                        .saturating_add(new_gpu_moe);
                    plan.host_offload_bytes = plan
                        .host_offload_bytes
                        .saturating_sub(old_cpu_moe)
                        .saturating_add(new_cpu_moe);
                    plan.host_active_moe_bytes = new_cpu_moe;

                    replace_flag_value(&mut plan.args, "-ngl", &MOE_FULL_GPU_NGL.to_string());
                    if plan.override_tensors.is_empty() {
                        remove_flag_and_value(&mut plan.args, "-ot");
                    } else {
                        replace_or_push_flag(
                            &mut plan.args,
                            "-ot",
                            &plan.override_tensors.join(","),
                        );
                    }
                }
            }
        } else if let Some(target_ngl) = self.gpu_layers {
            // Dense model: `gpu_layers` is the number of offloaded transformer blocks (`0..=block_count`).
            // CLI `-ngl` follows `solver.rs`: 0 when CPU-only, `fit + 1` for partial offload (output head),
            // and `block_count` when `AllGpu`.
            let new_fit = target_ngl.min(model.block_count);
            let old_w_gpu = plan.memory.weights_gpu_bytes;
            let old_w_cpu = plan.memory.weights_cpu_bytes;
            let old_kv = plan.memory.kv_cache_bytes;
            let old_rec = plan.memory.recurrent_state_bytes;
            let old_compute = plan.memory.compute_buffer_bytes;

            let (new_w_gpu, new_kv_gpu, new_rec_gpu, new_compute, cli_ngl, new_strategy) =
                if new_fit == 0 {
                    (
                        0u64,
                        0u64,
                        0u64,
                        0u64,
                        0u32,
                        OffloadStrategy::PartialLayers {
                            gpu_layers: 0,
                            total_layers: model.block_count,
                        },
                    )
                } else if new_fit >= model.block_count {
                    let k_bytes =
                        kv_cache_bytes(model, self.kv_cache_k, plan.ctx_size, plan.parallel) / 2;
                    let v_bytes =
                        kv_cache_bytes(model, self.kv_cache_v, plan.ctx_size, plan.parallel) / 2;
                    let compute_b = estimate_compute_buffer_bytes(
                        model,
                        plan.ctx_size,
                        plan.ubatch_size,
                        plan.parallel,
                        plan.flash_attn,
                    );
                    (
                        model.total_weights_bytes,
                        k_bytes.saturating_add(v_bytes),
                        recurrent_state_bytes(model, plan.parallel),
                        compute_b,
                        model.block_count,
                        OffloadStrategy::AllGpu,
                    )
                } else {
                    let fixed_non_layer = model
                        .token_embd_bytes
                        .saturating_add(model.output_bytes)
                        .saturating_add(model.other_bytes)
                        .saturating_add(model.per_layer_embd_bytes);
                    let mut gpu_layer_bytes = 0u64;
                    let mut gpu_kv_bytes = 0u64;
                    let mut gpu_rec_bytes = 0u64;
                    for layer in model.layers.iter().rev().take(new_fit as usize) {
                        gpu_layer_bytes = gpu_layer_bytes.saturating_add(layer.dense_bytes);
                        let l_k = layer_kv_cache_bytes(
                            model,
                            layer,
                            self.kv_cache_k,
                            plan.ctx_size,
                            plan.parallel,
                        ) / 2;
                        let l_v = layer_kv_cache_bytes(
                            model,
                            layer,
                            self.kv_cache_v,
                            plan.ctx_size,
                            plan.parallel,
                        ) / 2;
                        gpu_kv_bytes = gpu_kv_bytes.saturating_add(l_k).saturating_add(l_v);
                        gpu_rec_bytes = gpu_rec_bytes.saturating_add(layer_recurrent_state_bytes(
                            model,
                            layer,
                            plan.parallel,
                        ));
                    }
                    let compute_b = estimate_compute_buffer_bytes(
                        model,
                        plan.ctx_size,
                        plan.ubatch_size,
                        plan.parallel,
                        plan.flash_attn,
                    );
                    (
                        fixed_non_layer.saturating_add(gpu_layer_bytes),
                        gpu_kv_bytes,
                        gpu_rec_bytes,
                        compute_b,
                        new_fit.saturating_add(1),
                        OffloadStrategy::PartialLayers {
                            gpu_layers: new_fit,
                            total_layers: model.block_count,
                        },
                    )
                };

            let new_w_cpu = model.total_weights_bytes.saturating_sub(new_w_gpu);
            plan.ngl = new_fit;
            plan.strategy = new_strategy;
            plan.memory.weights_gpu_bytes = new_w_gpu;
            plan.memory.weights_cpu_bytes = new_w_cpu;
            plan.memory.kv_cache_bytes = new_kv_gpu;
            plan.memory.recurrent_state_bytes = new_rec_gpu;
            plan.memory.compute_buffer_bytes = new_compute;
            plan.memory.total_projected_bytes = plan
                .memory
                .total_projected_bytes
                .saturating_sub(old_w_gpu)
                .saturating_sub(old_kv)
                .saturating_sub(old_rec)
                .saturating_sub(old_compute)
                .saturating_add(new_w_gpu)
                .saturating_add(new_kv_gpu)
                .saturating_add(new_rec_gpu)
                .saturating_add(new_compute);
            plan.host_offload_bytes = plan
                .host_offload_bytes
                .saturating_sub(old_w_cpu)
                .saturating_add(new_w_cpu);
            replace_flag_value(&mut plan.args, "-ngl", &cli_ngl.to_string());
        }

        // Recompute headroom against live effective free VRAM minus safety margin.
        let usable_total = plan
            .memory
            .effective_free_vram_bytes
            .saturating_sub(plan.memory.safety_margin_bytes);
        plan.memory.headroom_after_load_bytes =
            (usable_total as i128 - plan.memory.total_projected_bytes as i128)
                .clamp(i64::MIN as i128, i64::MAX as i128) as i64;
        if plan.memory.headroom_after_load_bytes < 0 && solver_cfg.strict_gpu {
            plan.strict_gpu_satisfied = false;
        }
        plan
    }

    /// Appends host/port and sanitized model `extra_args` identically across `Supervisor`,
    /// `AutoTuner`, and `BenchmarkEngine`, stripping any solver/tuner-managed flags.
    pub fn apply_to_launch_args(
        plan: &SolveResult,
        port: u16,
        extra_args: &[String],
    ) -> Vec<String> {
        let mut args = plan.args.clone();
        args.push("--host".to_string());
        args.push("127.0.0.1".to_string());
        args.push("--port".to_string());
        args.push(port.to_string());
        let (filtered, stripped) = strip_conflicting_extra_args(extra_args);
        if !stripped.is_empty() {
            tracing::warn!(
                flags = ?stripped,
                "stripped solver/tuner-managed flag(s) from extra_args to prevent overriding LaunchPlan"
            );
        }
        args.extend(filtered);
        args
    }

    /// Compact human-readable diff against a baseline [`TuningConfig`].
    pub fn diff_summary(&self, baseline: &TuningConfig) -> String {
        let mut parts = Vec::new();
        if self.moe_strategy != baseline.moe_strategy {
            parts.push(format!(
                "moe={}",
                self.moe_strategy
                    .map(|s| format!("{s:?}"))
                    .unwrap_or_else(|| "none".into())
            ));
        }
        if self.gpu_moe_layers != baseline.gpu_moe_layers {
            parts.push(format!(
                "gpu_moe={}",
                self.gpu_moe_layers
                    .map(|l| l.to_string())
                    .unwrap_or_else(|| "none".into())
            ));
        }
        if self.moe_cache_mib != baseline.moe_cache_mib {
            parts.push(format!("moe_cache={}M", self.moe_cache_mib.unwrap_or(0)));
        }
        if self.gpu_layers != baseline.gpu_layers {
            parts.push(format!(
                "ngl={}",
                self.gpu_layers
                    .map(|l| l.to_string())
                    .unwrap_or_else(|| "none".into())
            ));
        }
        if self.kv_cache_k != baseline.kv_cache_k || self.kv_cache_v != baseline.kv_cache_v {
            parts.push(format!(
                "kv={}/{}",
                self.kv_cache_k.as_cli_value(),
                self.kv_cache_v.as_cli_value()
            ));
        }
        if self.flash_attention != baseline.flash_attention {
            parts.push(format!(
                "fa={}",
                if self.flash_attention { "on" } else { "off" }
            ));
        }
        if self.enable_mtp != baseline.enable_mtp {
            parts.push(format!(
                "mtp={}",
                if self.enable_mtp { "on" } else { "off" }
            ));
        }
        if self.threads_gen != baseline.threads_gen || self.threads_batch != baseline.threads_batch
        {
            parts.push(format!("t={}/{}", self.threads_gen, self.threads_batch));
        }
        if self.batch_size != baseline.batch_size {
            parts.push(format!("b={}", self.batch_size));
        }
        if parts.is_empty() {
            "baseline".to_string()
        } else {
            parts.join(", ")
        }
    }
}

fn replace_flag_value(args: &mut [String], flag: &str, value: &str) -> bool {
    for i in 0..args.len().saturating_sub(1) {
        if args[i] == flag {
            args[i + 1] = value.to_string();
            return true;
        }
    }
    false
}

fn replace_or_push_flag(args: &mut Vec<String>, flag: &str, value: &str) {
    if !replace_flag_value(args, flag, value) {
        args.push(flag.to_string());
        args.push(value.to_string());
    }
}

fn remove_flag_and_value(args: &mut Vec<String>, flag: &str) {
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            args.remove(i);
            if i < args.len() {
                args.remove(i);
            }
        } else {
            i += 1;
        }
    }
}

/// Tuning time/fidelity preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TuningBudget {
    Quick,
    Deep,
}

impl TuningBudget {
    pub fn max_trials(self) -> usize {
        match self {
            Self::Quick => 6,
            Self::Deep => 14,
        }
    }

    pub fn measured_runs(self) -> u32 {
        match self {
            Self::Quick => 2,
            Self::Deep => 3,
        }
    }

    pub fn prompt_tokens(self) -> u32 {
        match self {
            Self::Quick => 256,
            Self::Deep => 512,
        }
    }

    pub fn gen_tokens(self) -> u32 {
        match self {
            Self::Quick => 64,
            Self::Deep => 128,
        }
    }

    pub fn warmup_runs(self) -> u32 {
        1
    }
}

/// Objective function used to rank valid benchmarked candidates relative to Baseline #0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TuningGoal {
    Balanced,
    MaxDecode,
    MaxPrefill,
}

impl TuningGoal {
    /// Scores a candidate relative to the baseline medians.
    /// Applies a `0.97` penalty when `background_load_warning` is true.
    #[allow(clippy::too_many_arguments)]
    pub fn score(
        self,
        decode_tps: f64,
        prefill_tps: f64,
        ttft_ms: f64,
        base_decode: f64,
        base_prefill: f64,
        base_ttft: f64,
        background_load_warning: bool,
    ) -> f64 {
        let d_ratio = if base_decode > 0.0 {
            decode_tps / base_decode
        } else {
            1.0
        };
        let p_ratio = if base_prefill > 0.0 {
            prefill_tps / base_prefill
        } else {
            1.0
        };
        let t_ratio = if ttft_ms > 0.0 && base_ttft > 0.0 {
            (base_ttft / ttft_ms).clamp(0.1, 3.0)
        } else {
            1.0
        };
        let raw = match self {
            Self::Balanced => 0.70 * d_ratio + 0.20 * p_ratio + 0.10 * t_ratio,
            Self::MaxDecode => 0.90 * d_ratio + 0.10 * p_ratio,
            Self::MaxPrefill => 0.30 * d_ratio + 0.70 * p_ratio,
        };
        if background_load_warning {
            raw * 0.97
        } else {
            raw
        }
    }
}

/// Outcome status of a single candidate in an optimization run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrialStatus {
    Ok,
    PrunedUnsafeMemory,
    PrunedWatermark,
    PrunedByModel,
    PrunedUnpromisingBranch,
    Failed,
    Cancelled,
}

impl std::fmt::Display for TrialStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Self::Ok => "OK",
            Self::PrunedUnsafeMemory => "PRUNED(mem)",
            Self::PrunedWatermark => "PRUNED(oom)",
            Self::PrunedByModel => "PRUNED(model)",
            Self::PrunedUnpromisingBranch => "PRUNED(slow)",
            Self::Failed => "FAILED",
            Self::Cancelled => "CANCELLED",
        };
        f.write_str(s)
    }
}

/// Phase in which a candidate was scheduled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidatePhase {
    Baseline,
    Phase1Coarse,
    Phase2Fine,
}

/// Alias matching progress-event naming (`TuningPhase` == `CandidatePhase`).
pub type TuningPhase = CandidatePhase;

/// Live progress event emitted by [`crate::tuner::AutoTuner::optimize_with_progress`].
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum OptimizeProgressEvent {
    Planned {
        total_trials: usize,
        extra_args_warnings: Vec<String>,
    },
    TrialStarted {
        trial_index: usize,
        phase: TuningPhase,
        label: String,
    },
    TrialStage {
        trial_index: usize,
        stage: BenchProgressStage,
    },
    TrialFinished {
        trial: TrialRecord,
        current_best_index: Option<usize>,
        current_best_decode_tps: Option<f64>,
    },
}

/// Summary of `PerformanceModel` accuracy across evaluated benchmark trials.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictionAccuracySummary {
    pub evaluated_trials: usize,
    pub decode_mape_pct: f64,
    pub prefill_mape_pct: f64,
    pub vram_mae_mb: Option<f64>,
}

/// Planned candidate with predicted VRAM/RAM footprint and optional model forecast.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidatePlan {
    pub index: usize,
    pub phase: CandidatePhase,
    pub label: String,
    pub tuning: TuningConfig,
    pub predicted_vram_mb: f64,
    pub predicted_ram_offload_mb: f64,
    pub safe_memory: bool,
    pub prune_reason: Option<String>,
    #[serde(default)]
    pub high_ram_pressure: bool,
    #[serde(default)]
    pub prediction: Option<PerformancePrediction>,
}

/// Recorded result for one optimization candidate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialRecord {
    pub index: usize,
    pub phase: CandidatePhase,
    pub label: String,
    pub diff: String,
    pub tuning: TuningConfig,
    pub status: TrialStatus,
    pub status_detail: Option<String>,
    pub predicted_vram_mb: f64,
    pub score: Option<f64>,
    pub benchmark: Option<BenchmarkResult>,
    #[serde(default)]
    pub prediction: Option<PerformancePrediction>,
    #[serde(default)]
    pub decode_error_pct: Option<f64>,
    #[serde(default)]
    pub prefill_error_pct: Option<f64>,
}

/// Full report returned by [`crate::tuner::AutoTuner::optimize`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizationResult {
    pub model_id: String,
    pub budget: TuningBudget,
    pub goal: TuningGoal,
    pub dry_plan: bool,
    pub cancelled: bool,
    pub applied: bool,
    pub saved_profile_id: Option<String>,
    pub winner_index: Option<usize>,
    pub winner_tuning: Option<TuningConfig>,
    pub baseline_decode_tps: Option<f64>,
    pub baseline_prefill_tps: Option<f64>,
    pub decode_speedup_pct: Option<f64>,
    pub prefill_speedup_pct: Option<f64>,
    #[serde(default)]
    pub prediction_accuracy: Option<PredictionAccuracySummary>,
    pub trials: Vec<TrialRecord>,
    pub planned_candidates: Vec<CandidatePlan>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ManagedFlagArity {
    /// Boolean flag taking no separate value token (e.g. `--no-mmproj-offload`).
    Zero,
    /// Value-taking flag expecting 1 following argument unless written as `--flag=value`.
    One,
    /// Flag that takes an optional argument (e.g. `-fa on|off|auto` or bare `-fa`).
    Optional,
}

/// CLI flags managed by `solver.rs`, `Supervisor`, and `AutoTuner` that conflict if passed in `extra_args`.
const SOLVER_MANAGED_FLAGS: &[(&str, ManagedFlagArity)] = &[
    ("-t", ManagedFlagArity::One),
    ("--threads", ManagedFlagArity::One),
    ("-tb", ManagedFlagArity::One),
    ("--threads-batch", ManagedFlagArity::One),
    ("-b", ManagedFlagArity::One),
    ("--batch-size", ManagedFlagArity::One),
    ("-ub", ManagedFlagArity::One),
    ("--ubatch-size", ManagedFlagArity::One),
    ("-ngl", ManagedFlagArity::One),
    ("--n-gpu-layers", ManagedFlagArity::One),
    ("-ctk", ManagedFlagArity::One),
    ("--cache-type-k", ManagedFlagArity::One),
    ("-ctv", ManagedFlagArity::One),
    ("--cache-type-v", ManagedFlagArity::One),
    ("-fa", ManagedFlagArity::Optional),
    ("--flash-attn", ManagedFlagArity::Optional),
    ("--spec-type", ManagedFlagArity::One),
    ("--spec-draft-n-max", ManagedFlagArity::One),
    ("-ot", ManagedFlagArity::One),
    ("--override-tensor", ManagedFlagArity::One),
    ("--moe-cache-mib", ManagedFlagArity::One),
    ("--moe-cache-cpu-share", ManagedFlagArity::One),
    ("-c", ManagedFlagArity::One),
    ("--ctx-size", ManagedFlagArity::One),
    ("-np", ManagedFlagArity::One),
    ("--parallel", ManagedFlagArity::One),
    ("--mmproj", ManagedFlagArity::One),
    ("--no-mmproj-offload", ManagedFlagArity::Zero),
    ("--host", ManagedFlagArity::One),
    ("--port", ManagedFlagArity::One),
];

fn managed_flag_arity(flag: &str) -> Option<ManagedFlagArity> {
    SOLVER_MANAGED_FLAGS
        .iter()
        .find_map(|&(name, arity)| (name == flag).then_some(arity))
}

/// Detects `extra_args` flags that override parameters managed by `solver.rs` / `AutoTuner`.
pub fn detect_extra_args_conflicts(extra_args: &[String]) -> Vec<String> {
    let (_filtered, conflicts) = strip_conflicting_extra_args(extra_args);
    conflicts
}

/// Removes solver/tuner-managed flags (and their associated value tokens, supporting both
/// `--flag value` and `--flag=value`) from `extra_args`.
/// Returns `(filtered_args, stripped_flag_names)`.
pub fn strip_conflicting_extra_args(extra_args: &[String]) -> (Vec<String>, Vec<String>) {
    let mut filtered = Vec::with_capacity(extra_args.len());
    let mut stripped = Vec::new();
    let mut i = 0;

    while i < extra_args.len() {
        let token = extra_args[i].trim();
        let (flag, has_inline_val) = match token.split_once('=') {
            Some((f, _)) => (f, true),
            None => (token, false),
        };

        if let Some(arity) = managed_flag_arity(flag) {
            if !stripped.iter().any(|c| c == flag) {
                stripped.push(flag.to_string());
            }
            i += 1;
            if !has_inline_val {
                match arity {
                    ManagedFlagArity::Zero => {}
                    ManagedFlagArity::One => {
                        if i < extra_args.len() {
                            i += 1;
                        }
                    }
                    ManagedFlagArity::Optional => {
                        if i < extra_args.len() && !extra_args[i].trim().starts_with('-') {
                            i += 1;
                        }
                    }
                }
            }
        } else {
            filtered.push(extra_args[i].clone());
            i += 1;
        }
    }

    (filtered, stripped)
}

pub fn bytes_to_mb(bytes: u64) -> f64 {
    bytes as f64 / MIB as f64
}
