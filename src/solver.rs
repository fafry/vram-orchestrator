//! VRAM budget solver for `llama-server` on 6–12 GB NVIDIA GPUs.
//!
//! Computes exact `ggml` KV-cache block footprints (`f16`, `q8_0`, `q4_0`),
//! recurrent/SSM state reservation, CUDA + compute scratch buffer overhead,
//! optional draft model budget, and MoE/per-layer-embedding CPU offload (`-ot`).

use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::config::{EnableMtpMode, FlashAttnMode, KvCacheType, MoeStrategy, SolverConfig};
use crate::gguf::GgufModelInfo;
use crate::host::{HostInfo, HostTelemetry, RealHostTelemetry};
use crate::vram::VramInfo;

pub const MIB: u64 = 1024 * 1024;
/// Passed as `-ngl` when MoE tensor overrides (`-ot`) keep routed experts on CPU so all
/// attention, norm, shared-expert, and output layers stay pinned on GPU.
pub const MOE_FULL_GPU_NGL: u32 = 999;
/// Extra VRAM safety buffer reserved when placing a subset of MoE expert layers on GPU
/// (`PartialMoeOffload`) to cover CUDA graph and working buffer growth.
pub const PARTIAL_MOE_EXTRA_BUFFER_BYTES: u64 = 256 * MIB;
/// Extra compute/state VRAM headroom reserved when built-in MTP (`--spec-type draft-mtp`) is enabled.
pub const MTP_EXTRA_RESERVE_BYTES: u64 = 128 * MIB;
/// Extra VRAM headroom reserved for vision compute / image buffers alongside a GPU-resident `--mmproj` projector.
pub const MMPROJ_VISION_RESERVE_BYTES: u64 = 256 * MIB;
/// Staging buffer reserved alongside `--moe-cache-mib`.
pub const MOE_CACHE_STAGING_BYTES: u64 = 64 * MIB;
/// Rounding step for `--moe-cache-mib`.
pub const MOE_CACHE_GRANULARITY_MIB: u64 = 64;
/// Minimum useful GPU MoE cache size in MiB.
pub const MOE_CACHE_MIN_MIB: u64 = 512;

const CONTEXT_CANDIDATES: &[u32] = &[
    131072, 98304, 65536, 49152, 32768, 24576, 16384, 12288, 8192, 6144, 4096, 2048,
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum OffloadStrategy {
    AllGpu,
    PerLayerEmbdCpu,
    PartialMoeOffload {
        gpu_moe_layers: u32,
        total_moe_layers: u32,
    },
    MoeDynamicCache {
        cache_mib: u64,
        total_moe_layers: u32,
    },
    HybridMoeCache {
        gpu_moe_layers: u32,
        total_moe_layers: u32,
        cache_mib: u64,
    },
    MoeExpertsCpu,
    MoeAndPerLayerEmbdCpu,
    PartialLayers {
        gpu_layers: u32,
        total_layers: u32,
    },
}

/// Optional multimodal projector (`--mmproj`) specification for the solver.
#[derive(Debug, Clone)]
pub struct MmprojSpec {
    pub path: PathBuf,
    pub bytes: u64,
    pub offload_cpu: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryBreakdown {
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    /// VRAM expected to be reclaimed after unloading the currently active model (Stage 2 hot-swap).
    pub reclaimable_vram_bytes: u64,
    /// `min(total_vram_bytes, free_vram_bytes + reclaimable_vram_bytes)`.
    pub effective_free_vram_bytes: u64,
    pub safety_margin_bytes: u64,
    pub cuda_overhead_bytes: u64,
    pub compute_buffer_bytes: u64,
    pub draft_model_bytes: u64,
    /// Mandatory VRAM reserved for multimodal projector weights + vision compute buffer (`0` when CPU-offloaded or unused).
    pub mmproj_vram_bytes: u64,
    /// Free VRAM left for the main model's GPU weights, KV cache, and recurrent state.
    pub usable_for_model_bytes: u64,
    pub weights_gpu_bytes: u64,
    pub weights_cpu_bytes: u64,
    pub kv_cache_bytes: u64,
    pub recurrent_state_bytes: u64,
    /// Total GPU VRAM consumed by this launch (weights + KV + recurrent + compute + draft + CUDA).
    pub total_projected_bytes: u64,
    /// Remaining free VRAM after launch (excluding `safety_margin_bytes` reserve).
    pub headroom_after_load_bytes: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SolveResult {
    pub ctx_size: u32,
    pub kv_type_k: KvCacheType,
    pub kv_type_v: KvCacheType,
    pub flash_attn: FlashAttnMode,
    pub ngl: u32,
    pub total_layers: u32,
    pub batch_size: u32,
    pub ubatch_size: u32,
    pub parallel: u32,
    pub override_tensors: Vec<String>,
    pub draft_model_path: Option<PathBuf>,
    pub draft_ngl: Option<u32>,
    pub mmproj_enabled: bool,
    pub mmproj_vram_mb: f64,
    pub mmproj_offload_cpu: bool,
    pub strategy: OffloadStrategy,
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
    pub host_offload_bytes: u64,
    pub host_active_moe_bytes: u64,
    pub available_ram_bytes: u64,
    pub ram_warning: Option<String>,
    pub strict_gpu_satisfied: bool,
    pub memory: MemoryBreakdown,
    pub warnings: Vec<String>,
    pub args: Vec<String>,
}

/// Computes recommended `(threads, threads_batch)` for CPU-offloaded workloads.
/// Uses physical cores + ~1/3 of SMT threads for `-t` and `logical - 2` (min physical) for `-tb`.
pub fn compute_auto_threads(host: &HostInfo) -> (u32, u32) {
    let phys = host.physical_cores.max(1);
    let tb = host.logical_cores.saturating_sub(2).max(phys);
    let smt_bonus = host.logical_cores.saturating_sub(phys) / 3;
    let t = phys.saturating_add(smt_bonus).min(tb).max(phys);
    (t, tb.max(t))
}

const DEFAULT_SWA_BATCH_FALLBACK: u32 = 512;

/// Optional backend CLI feature flags discovered via `probe_backend_binary`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SolveCapabilities {
    /// Backend supports `--cache-type-k-draft` and `--cache-type-v-draft`.
    pub draft_kv_types: bool,
    /// Backend supports `--kv-unified` (shared KV pool across `-np` slots).
    pub kv_unified: bool,
}

/// Returns `true` when `layer_idx` uses Sliding Window Attention (SWA) on `model`.
///
/// Follows architecture interleaving rules when known (`gemma2`: 1:1 alternating,
/// `gemma3`/`gemma3n`: 5 SWA : 1 full attention); otherwise treats all attention layers
/// as SWA when `model.sliding_window` is set.
pub fn is_swa_layer(model: &GgufModelInfo, layer_idx: u32) -> bool {
    if model.sliding_window.is_none_or(|sw| sw == 0) {
        return false;
    }
    let arch = model.architecture.to_ascii_lowercase();
    if arch == "gemma2" {
        layer_idx.is_multiple_of(2)
    } else if arch == "gemma3" || arch == "gemma3n" {
        !(layer_idx + 1).is_multiple_of(6)
    } else {
        true
    }
}

/// Effective KV sequence length for one layer, capping SWA layers at `sliding_window + batch_size`.
pub fn effective_layer_ctx_len(
    model: &GgufModelInfo,
    layer_idx: u32,
    ctx_size: u32,
    batch_size: u32,
) -> u32 {
    if is_swa_layer(model, layer_idx) {
        if let Some(sw) = model.sliding_window {
            return ctx_size.min(sw.saturating_add(batch_size));
        }
    }
    ctx_size
}

/// Exact KV cache size in bytes for a single layer using `ggml` block sizing and SWA cap.
pub fn layer_kv_cache_bytes_with_batch(
    model: &GgufModelInfo,
    layer: &crate::gguf::LayerFootprint,
    kv_type: KvCacheType,
    ctx_size: u32,
    parallel: u32,
    batch_size: u32,
) -> u64 {
    if layer.is_recurrent || layer.head_count_kv == 0 {
        return 0;
    }
    let eff_ctx = effective_layer_ctx_len(model, layer.index, ctx_size, batch_size);
    let k_elems = u64::from(layer.head_count_kv).saturating_mul(u64::from(model.key_length));
    let v_elems = u64::from(layer.head_count_kv).saturating_mul(u64::from(model.value_length));
    kv_type
        .bytes_for_elements(k_elems)
        .saturating_add(kv_type.bytes_for_elements(v_elems))
        .saturating_mul(u64::from(eff_ctx))
        .saturating_mul(u64::from(parallel.max(1)))
}

/// Exact KV cache size in bytes for a single layer using `ggml` block sizing.
pub fn layer_kv_cache_bytes(
    model: &GgufModelInfo,
    layer: &crate::gguf::LayerFootprint,
    kv_type: KvCacheType,
    ctx_size: u32,
    parallel: u32,
) -> u64 {
    layer_kv_cache_bytes_with_batch(
        model,
        layer,
        kv_type,
        ctx_size,
        parallel,
        DEFAULT_SWA_BATCH_FALLBACK,
    )
}

/// Exact KV cache size in bytes using `ggml` block sizing per non-recurrent layer and SWA cap.
pub fn kv_cache_bytes_with_batch(
    model: &GgufModelInfo,
    kv_type: KvCacheType,
    ctx_size: u32,
    parallel: u32,
    batch_size: u32,
) -> u64 {
    let mut total = 0u64;
    for layer in &model.layers {
        total = total.saturating_add(layer_kv_cache_bytes_with_batch(
            model, layer, kv_type, ctx_size, parallel, batch_size,
        ));
    }
    total
}

/// Exact KV cache size in bytes using `ggml` block sizing per non-recurrent layer.
pub fn kv_cache_bytes(
    model: &GgufModelInfo,
    kv_type: KvCacheType,
    ctx_size: u32,
    parallel: u32,
) -> u64 {
    kv_cache_bytes_with_batch(
        model,
        kv_type,
        ctx_size,
        parallel,
        DEFAULT_SWA_BATCH_FALLBACK,
    )
}

/// Conservative upper-bound VRAM estimate for a single recurrent / SSM layer state (FP32).
pub fn layer_recurrent_state_bytes(
    model: &GgufModelInfo,
    layer: &crate::gguf::LayerFootprint,
    parallel: u32,
) -> u64 {
    if !layer.is_recurrent {
        return 0;
    }
    let Some(ssm) = &model.ssm else {
        return 0;
    };
    let inner = u64::from(ssm.inner_size);
    let conv_state = u64::from(ssm.conv_kernel.saturating_sub(1))
        .saturating_mul(inner)
        .saturating_mul(4);
    let ssm_state = inner
        .saturating_mul(u64::from(ssm.state_size))
        .saturating_mul(4);
    conv_state
        .saturating_add(ssm_state)
        .saturating_mul(u64::from(parallel.max(1)))
}

/// Conservative upper-bound VRAM estimate for recurrent / SSM layer states (FP32).
pub fn recurrent_state_bytes(model: &GgufModelInfo, parallel: u32) -> u64 {
    let Some(ssm) = &model.ssm else {
        return 0;
    };
    let rec_layers = model.recurrent_layer_count() as u64;
    if rec_layers == 0 {
        return 0;
    }
    let inner = u64::from(ssm.inner_size);
    let conv_state = u64::from(ssm.conv_kernel.saturating_sub(1))
        .saturating_mul(inner)
        .saturating_mul(4);
    let ssm_state = inner
        .saturating_mul(u64::from(ssm.state_size))
        .saturating_mul(4);
    conv_state
        .saturating_add(ssm_state)
        .saturating_mul(rec_layers)
        .saturating_mul(u64::from(parallel.max(1)))
}

/// Validates whether a draft model is tokenizer-compatible with the main model.
/// Matching `general.architecture` alone is NOT sufficient: both `tokenizer.ggml.model`
/// and `vocab_size` must be present and identical.
pub fn check_draft_compatibility(
    main: &GgufModelInfo,
    draft: &GgufModelInfo,
) -> Result<(), String> {
    let main_tok = main
        .tokenizer_model
        .as_deref()
        .ok_or_else(|| "main model is missing tokenizer.ggml.model metadata".to_string())?;
    let draft_tok = draft
        .tokenizer_model
        .as_deref()
        .ok_or_else(|| "draft model is missing tokenizer.ggml.model metadata".to_string())?;
    if main_tok != draft_tok {
        return Err(format!(
            "tokenizer.ggml.model mismatch (main='{main_tok}', draft='{draft_tok}')"
        ));
    }

    let main_vocab = main
        .vocab_size
        .ok_or_else(|| "main model is missing tokenizer.ggml.tokens vocab_size".to_string())?;
    let draft_vocab = draft
        .vocab_size
        .ok_or_else(|| "draft model is missing tokenizer.ggml.tokens vocab_size".to_string())?;
    if main_vocab != draft_vocab {
        return Err(format!(
            "vocab_size mismatch (main={main_vocab}, draft={draft_vocab})"
        ));
    }
    Ok(())
}

/// Conservative estimate of `llama.cpp` CUDA compute scratch buffers.
/// Adds extra headroom for large vocabularies (> 100k tokens, e.g. Qwen/Gemma)
/// and long contexts (> 16k tokens) to avoid Windows WDDM paging.
pub fn estimate_compute_buffer_bytes(
    model: &GgufModelInfo,
    ctx_size: u32,
    ubatch_size: u32,
    parallel: u32,
    flash_attn: FlashAttnMode,
) -> u64 {
    let vocab = model.vocab_size.unwrap_or(128_000);
    let embed = u64::from(model.embedding_length.max(1024));
    let heads = u64::from(model.head_count.max(8));
    let ub = u64::from(ubatch_size.max(1));
    let p = u64::from(parallel.max(1));
    let ctx = u64::from(ctx_size);

    let logits = vocab.saturating_mul(4).saturating_mul(p);
    let hidden = ub.saturating_mul(embed).saturating_mul(32);
    let attn_scratch = match flash_attn {
        FlashAttnMode::On => ub.saturating_mul(heads).saturating_mul(4 * 64),
        FlashAttnMode::Auto => ub.saturating_mul(heads).saturating_mul(4 * 128),
        FlashAttnMode::Off => ub.saturating_mul(heads).saturating_mul(4 * 512),
    };
    let large_vocab_bump = if vocab > 100_000 {
        // ~1 MiB per 1,000 extra vocab tokens above 100k for logits/softmax/sampling scratch (e.g. Qwen/Gemma).
        (vocab - 100_000)
            .saturating_mul(MIB)
            .saturating_div(1000)
            .saturating_mul(p)
    } else {
        0
    };
    let long_ctx_bump = if ctx > 16_384 {
        // ~1.5 MiB per extra 1024 tokens for attention/RoPE graph workspace (f64 to avoid overflow).
        (((ctx - 16_384) as f64 / 1024.0) * 1.5 * (MIB as f64)) as u64
    } else {
        0
    };

    let estimate = logits
        .saturating_add(hidden)
        .saturating_add(attn_scratch)
        .saturating_add(large_vocab_bump)
        .saturating_add(long_ctx_bump);
    estimate.max(256 * MIB)
}

/// Computes the total VRAM reservation required for an optional draft model (`-md`).
pub fn estimate_draft_model_bytes(
    draft: &GgufModelInfo,
    kv_type: KvCacheType,
    ctx_size: u32,
    parallel: u32,
) -> u64 {
    estimate_draft_model_bytes_with_batch(
        draft,
        kv_type,
        ctx_size,
        parallel,
        DEFAULT_SWA_BATCH_FALLBACK,
    )
}

/// Computes draft model VRAM reservation using explicit `batch_size` for SWA capping.
pub fn estimate_draft_model_bytes_with_batch(
    draft: &GgufModelInfo,
    kv_type: KvCacheType,
    ctx_size: u32,
    parallel: u32,
    batch_size: u32,
) -> u64 {
    draft
        .total_weights_bytes
        .saturating_add(kv_cache_bytes_with_batch(
            draft, kv_type, ctx_size, parallel, batch_size,
        ))
        .saturating_add(recurrent_state_bytes(draft, parallel))
        .saturating_add(64 * MIB)
}

struct WeightStrategy {
    kind: OffloadStrategy,
    weights_gpu_bytes: u64,
    weights_cpu_bytes: u64,
    override_tensors: Vec<String>,
    gpu_moe_layers: u32,
    gpu_moe_bytes: u64,
    cpu_moe_bytes: u64,
}

struct ChosenPlan {
    strategy: OffloadStrategy,
    ctx_size: u32,
    kv_type: KvCacheType,
    flash_attn: FlashAttnMode,
    ngl: u32,
    weights_gpu_bytes: u64,
    weights_cpu_bytes: u64,
    compute_buffer_bytes: u64,
    draft_model_bytes: u64,
    override_tensors: Vec<String>,
    gpu_moe_layers: u32,
    total_moe_layers: u32,
    gpu_moe_bytes: u64,
    cpu_moe_bytes: u64,
    mtp_enabled: bool,
    moe_cache_mib: Option<u64>,
    moe_cache_cpu_share: Option<f32>,
    gpu_kv_bytes_override: Option<u64>,
    gpu_rec_bytes_override: Option<u64>,
    strict_gpu_satisfied: bool,
}

fn build_context_candidates(model: &GgufModelInfo, cfg: &SolverConfig) -> (u32, Vec<u32>) {
    let model_cap = if model.context_length > 0 {
        model.context_length
    } else {
        cfg.max_context
    };
    let min_ctx = cfg.min_context.min(model_cap).max(512);
    // Allow an explicit min_ctx to stay enforced instead of silently shrinking below it.
    let target = cfg
        .target_context
        .min(cfg.max_context)
        .min(model_cap)
        .max(min_ctx);

    let mut candidates = Vec::with_capacity(CONTEXT_CANDIDATES.len() + 1);
    candidates.push(target);
    for &c in CONTEXT_CANDIDATES {
        if c < target && c >= min_ctx {
            candidates.push(c);
        }
    }
    if !candidates.contains(&min_ctx) {
        candidates.push(min_ctx);
    }
    candidates.sort_unstable_by(|a, b| b.cmp(a));
    candidates.dedup();
    (target, candidates)
}

fn total_moe_layer_count(model: &GgufModelInfo) -> u32 {
    if !model.moe_layer_bytes.is_empty() {
        model.moe_layer_bytes.len() as u32
    } else if model.is_moe() && model.moe_expert_bytes > 0 {
        model
            .layers
            .iter()
            .filter(|l| l.moe_expert_bytes > 0)
            .count() as u32
    } else {
        0
    }
}

struct MoePlanBudget {
    total_vram_bytes: u64,
    total_ram_bytes: u64,
    effective_free_vram_bytes: u64,
    safety_margin_bytes: u64,
    cuda_overhead_bytes: u64,
    draft_bytes: u64,
    mmproj_vram_bytes: u64,
    rec_bytes: u64,
    parallel: u32,
}

fn should_enable_mtp(model: &GgufModelInfo, cfg: &SolverConfig, cpu_moe_layers: u32) -> bool {
    if !model.has_mtp {
        return false;
    }
    match cfg.enable_mtp {
        EnableMtpMode::On => true,
        EnableMtpMode::Auto => cpu_moe_layers == 0,
        EnableMtpMode::Off => false,
    }
}

pub fn build_blk_ot_rule(cpu_layer_indices: &[u32]) -> Option<String> {
    if cpu_layer_indices.is_empty() {
        return None;
    }
    let joined = cpu_layer_indices
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join("|");
    Some(format!(r"blk\.({joined})\.ffn_.*_exps\.weight$=CPU"))
}

/// Builds an `-ot` rule that pins all tensors of disabled MTP/nextn layers (e.g. `blk.40.*`) to CPU.
pub fn build_mtp_ot_rule(mtp_layer_indices: &[u32]) -> Option<String> {
    if mtp_layer_indices.is_empty() {
        return None;
    }
    let joined = mtp_layer_indices
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join("|");
    Some(format!(r"blk\.({joined})\..*=CPU"))
}

fn push_disabled_mtp_override(
    model: &GgufModelInfo,
    mtp_enabled: bool,
    override_tensors: &mut Vec<String>,
) {
    if !mtp_enabled && model.mtp_bytes > 0 {
        if let Some(rule) = build_mtp_ot_rule(&model.mtp_layer_indices) {
            if !override_tensors.contains(&rule) {
                override_tensors.push(rule);
            }
        }
    }
}

fn round_down_cache_mib(bytes: u64) -> u64 {
    let mib = bytes / MIB;
    (mib / MOE_CACHE_GRANULARITY_MIB) * MOE_CACHE_GRANULARITY_MIB
}

fn build_partial_moe_plan(
    model: &GgufModelInfo,
    cfg: &SolverConfig,
    ctx: u32,
    kv: KvCacheType,
    fa: FlashAttnMode,
    budget: &MoePlanBudget,
) -> Option<ChosenPlan> {
    if !model.is_moe() || !cfg.allow_moe_cpu_offload || model.moe_layer_bytes.is_empty() {
        return None;
    }

    let ple_on_cpu = cfg.allow_embedding_cpu_offload && model.per_layer_embd_bytes > 0;
    let indexed_moe_total: u64 = model
        .moe_layer_bytes
        .values()
        .copied()
        .fold(0u64, u64::saturating_add);
    let base_gpu_weights = model
        .total_weights_bytes
        .saturating_sub(indexed_moe_total)
        .saturating_sub(model.mtp_bytes)
        .saturating_sub(if ple_on_cpu {
            model.per_layer_embd_bytes
        } else {
            0
        });

    let kv_b = kv_cache_bytes_with_batch(model, kv, ctx, budget.parallel, cfg.batch_size);
    let base_compute =
        estimate_compute_buffer_bytes(model, ctx, cfg.ubatch_size, budget.parallel, fa)
            .saturating_add(PARTIAL_MOE_EXTRA_BUFFER_BYTES);
    let usable_base = budget
        .effective_free_vram_bytes
        .saturating_sub(budget.safety_margin_bytes)
        .saturating_sub(budget.cuda_overhead_bytes)
        .saturating_sub(base_compute)
        .saturating_sub(budget.draft_bytes)
        .saturating_sub(budget.mmproj_vram_bytes);
    let fixed_needed = base_gpu_weights
        .saturating_add(kv_b)
        .saturating_add(budget.rec_bytes);

    let mut remaining = usable_base.checked_sub(fixed_needed)?;

    let effective_strategy = match cfg.moe_strategy {
        MoeStrategy::Auto => MoeStrategy::StaticPartial,
        other => other,
    };

    // MTP reservation:
    // - `on`: force MTP whenever it fits in VRAM (keeps blk.<mtp> out of -ot).
    // - `auto`: enable MTP ONLY when cpu_moe_layers == 0 (all MoE experts fit on GPU).
    // - `off`: never enable MTP.
    let mtp_total_reserve = model.mtp_bytes.saturating_add(MTP_EXTRA_RESERVE_BYTES);
    let wants_mtp_before_split = match (model.has_mtp, cfg.enable_mtp) {
        (true, EnableMtpMode::On) => true,
        (true, EnableMtpMode::Auto) => {
            effective_strategy == MoeStrategy::StaticPartial
                && remaining >= indexed_moe_total.saturating_add(mtp_total_reserve)
        }
        _ => false,
    };
    let mtp_enabled = if wants_mtp_before_split && remaining >= mtp_total_reserve {
        remaining -= mtp_total_reserve;
        true
    } else {
        false
    };

    let active_mtp_weights = if mtp_enabled { model.mtp_bytes } else { 0 };
    let active_compute = if mtp_enabled {
        base_compute.saturating_add(MTP_EXTRA_RESERVE_BYTES)
    } else {
        base_compute
    };
    let total_moe_layers = model.moe_layer_bytes.len() as u32;
    let unindexed_moe = model.unindexed_moe_bytes();

    // Tier-aware physical VRAM ceiling for `moe_cache_mib` so `hybrid` / `dynamic_cache` always
    // preserves at least `policy.wddm_headroom_mb` from physical VRAM (prevents 99% WDDM packing).
    let tier = crate::hardware::VramTier::from_vram_bytes(budget.total_vram_bytes);
    let tier_policy = crate::tuner::tier_policy::TierTuningPolicy::for_tier(
        tier,
        crate::tuner::tier_policy::detect_windows_wddm(),
        budget.total_ram_bytes / MIB,
    );
    let physical_cache_ceiling_bytes = |extra_gpu_bytes: u64| -> u64 {
        if budget.total_vram_bytes == 0 {
            return u64::MAX;
        }
        budget
            .total_vram_bytes
            .saturating_sub(tier_policy.wddm_headroom_mb.saturating_mul(MIB))
            .saturating_sub(budget.cuda_overhead_bytes)
            .saturating_sub(active_compute)
            .saturating_sub(budget.draft_bytes)
            .saturating_sub(budget.mmproj_vram_bytes)
            .saturating_sub(fixed_needed)
            .saturating_sub(active_mtp_weights)
            .saturating_sub(extra_gpu_bytes)
            .saturating_sub(MOE_CACHE_STAGING_BYTES)
    };

    // Dynamic cache mode: put all main MoE layers on CPU, give safe VRAM remainder to --moe-cache-mib.
    if effective_strategy == MoeStrategy::DynamicCache {
        let cache_avail = remaining
            .saturating_sub(MOE_CACHE_STAGING_BYTES)
            .min(physical_cache_ceiling_bytes(0));
        let auto_mib = round_down_cache_mib(cache_avail);
        let cache_mib = match cfg.moe_cache_mib {
            Some(manual) => manual.min(auto_mib),
            None => auto_mib,
        };
        if cache_mib >= MOE_CACHE_MIN_MIB {
            let cpu_indices: Vec<u32> = model.moe_layer_bytes.keys().copied().collect();
            let cpu_moe_bytes = indexed_moe_total;
            let mut override_tensors = Vec::new();
            if mtp_enabled && !model.mtp_layer_indices.is_empty() {
                if let Some(rule) = build_blk_ot_rule(&cpu_indices) {
                    override_tensors.push(rule);
                }
            } else {
                override_tensors.push(r"\.ffn_.*_exps\.weight$=CPU".to_string());
            }
            if ple_on_cpu {
                override_tensors.push(r"per_layer_token_embd\.weight$=CPU".to_string());
            }
            push_disabled_mtp_override(model, mtp_enabled, &mut override_tensors);
            let cache_bytes = cache_mib.saturating_mul(MIB);
            let weights_gpu_bytes = base_gpu_weights
                .saturating_add(active_mtp_weights)
                .saturating_add(cache_bytes);
            let weights_cpu_bytes = cpu_moe_bytes
                .saturating_add(if ple_on_cpu {
                    model.per_layer_embd_bytes
                } else {
                    0
                })
                .saturating_add(if mtp_enabled { 0 } else { model.mtp_bytes });
            return Some(ChosenPlan {
                strategy: OffloadStrategy::MoeDynamicCache {
                    cache_mib,
                    total_moe_layers,
                },
                ctx_size: ctx,
                kv_type: kv,
                flash_attn: fa,
                ngl: MOE_FULL_GPU_NGL,
                weights_gpu_bytes,
                weights_cpu_bytes,
                compute_buffer_bytes: active_compute.saturating_add(MOE_CACHE_STAGING_BYTES),
                draft_model_bytes: budget.draft_bytes,
                override_tensors,
                gpu_moe_layers: 0,
                total_moe_layers,
                gpu_moe_bytes: cache_bytes.saturating_add(unindexed_moe),
                cpu_moe_bytes,
                mtp_enabled,
                moe_cache_mib: Some(cache_mib),
                moe_cache_cpu_share: Some(cfg.moe_cache_cpu_share.clamp(0.0, 1.0)),
                gpu_kv_bytes_override: None,
                gpu_rec_bytes_override: None,
                strict_gpu_satisfied: true,
            });
        }
    }

    // Hybrid mode: ~50% of MoE VRAM budget -> static lower layers, ~50% -> --moe-cache-mib.
    if effective_strategy == MoeStrategy::Hybrid {
        let static_budget = remaining / 2;
        let mut rem_static = static_budget;
        let mut gpu_moe_layers = 0u32;
        let mut gpu_moe_static_bytes = 0u64;
        let mut cpu_moe_bytes = 0u64;
        let mut cpu_layer_indices: Vec<u32> = Vec::new();

        for (&layer_idx, &layer_bytes) in &model.moe_layer_bytes {
            if cpu_layer_indices.is_empty() && rem_static >= layer_bytes {
                rem_static -= layer_bytes;
                gpu_moe_layers = gpu_moe_layers.saturating_add(1);
                gpu_moe_static_bytes = gpu_moe_static_bytes.saturating_add(layer_bytes);
            } else {
                cpu_layer_indices.push(layer_idx);
                cpu_moe_bytes = cpu_moe_bytes.saturating_add(layer_bytes);
            }
        }

        let cache_avail = remaining
            .saturating_sub(gpu_moe_static_bytes)
            .saturating_sub(MOE_CACHE_STAGING_BYTES)
            .min(physical_cache_ceiling_bytes(gpu_moe_static_bytes));
        let auto_mib = round_down_cache_mib(cache_avail);
        let cache_mib = match cfg.moe_cache_mib {
            Some(manual) => manual.min(auto_mib),
            None => auto_mib,
        };

        if !cpu_layer_indices.is_empty() && cache_mib >= MOE_CACHE_MIN_MIB {
            let mut override_tensors = Vec::new();
            if let Some(rule) = build_blk_ot_rule(&cpu_layer_indices) {
                override_tensors.push(rule);
            }
            if ple_on_cpu {
                override_tensors.push(r"per_layer_token_embd\.weight$=CPU".to_string());
            }
            push_disabled_mtp_override(model, mtp_enabled, &mut override_tensors);
            let cache_bytes = cache_mib.saturating_mul(MIB);
            let weights_gpu_bytes = base_gpu_weights
                .saturating_add(active_mtp_weights)
                .saturating_add(gpu_moe_static_bytes)
                .saturating_add(cache_bytes);
            let weights_cpu_bytes = cpu_moe_bytes
                .saturating_add(if ple_on_cpu {
                    model.per_layer_embd_bytes
                } else {
                    0
                })
                .saturating_add(if mtp_enabled { 0 } else { model.mtp_bytes });
            return Some(ChosenPlan {
                strategy: OffloadStrategy::HybridMoeCache {
                    gpu_moe_layers,
                    total_moe_layers,
                    cache_mib,
                },
                ctx_size: ctx,
                kv_type: kv,
                flash_attn: fa,
                ngl: MOE_FULL_GPU_NGL,
                weights_gpu_bytes,
                weights_cpu_bytes,
                compute_buffer_bytes: active_compute.saturating_add(MOE_CACHE_STAGING_BYTES),
                draft_model_bytes: budget.draft_bytes,
                override_tensors,
                gpu_moe_layers,
                total_moe_layers,
                gpu_moe_bytes: gpu_moe_static_bytes.saturating_add(unindexed_moe),
                cpu_moe_bytes,
                mtp_enabled,
                moe_cache_mib: Some(cache_mib),
                moe_cache_cpu_share: Some(cfg.moe_cache_cpu_share.clamp(0.0, 1.0)),
                gpu_kv_bytes_override: None,
                gpu_rec_bytes_override: None,
                strict_gpu_satisfied: true,
            });
        }
    }

    // Static partial MoE offload (also used as graceful fallback when cache_mib < 512 MiB).
    let mut rem = remaining;
    let mut gpu_moe_layers = 0u32;
    let mut gpu_moe_bytes = 0u64;
    let mut cpu_moe_bytes = 0u64;
    let mut cpu_layer_indices: Vec<u32> = Vec::new();

    for (&layer_idx, &layer_bytes) in &model.moe_layer_bytes {
        if cpu_layer_indices.is_empty() && rem >= layer_bytes {
            rem -= layer_bytes;
            gpu_moe_layers = gpu_moe_layers.saturating_add(1);
            gpu_moe_bytes = gpu_moe_bytes.saturating_add(layer_bytes);
        } else {
            cpu_layer_indices.push(layer_idx);
            cpu_moe_bytes = cpu_moe_bytes.saturating_add(layer_bytes);
        }
    }

    if gpu_moe_layers == 0 && !mtp_enabled {
        return None;
    }

    let mut override_tensors = Vec::new();
    if let Some(rule) = build_blk_ot_rule(&cpu_layer_indices) {
        override_tensors.push(rule);
    }
    if ple_on_cpu {
        override_tensors.push(r"per_layer_token_embd\.weight$=CPU".to_string());
    }
    push_disabled_mtp_override(model, mtp_enabled, &mut override_tensors);

    let weights_gpu_bytes = base_gpu_weights
        .saturating_add(active_mtp_weights)
        .saturating_add(gpu_moe_bytes);
    let weights_cpu_bytes = cpu_moe_bytes
        .saturating_add(if ple_on_cpu {
            model.per_layer_embd_bytes
        } else {
            0
        })
        .saturating_add(if mtp_enabled { 0 } else { model.mtp_bytes });
    let strategy = if cpu_layer_indices.is_empty() {
        if ple_on_cpu {
            OffloadStrategy::PerLayerEmbdCpu
        } else {
            OffloadStrategy::AllGpu
        }
    } else if gpu_moe_layers == 0 {
        if ple_on_cpu {
            OffloadStrategy::MoeAndPerLayerEmbdCpu
        } else {
            OffloadStrategy::MoeExpertsCpu
        }
    } else {
        OffloadStrategy::PartialMoeOffload {
            gpu_moe_layers,
            total_moe_layers,
        }
    };
    let ngl = if override_tensors.is_empty() {
        model.block_count
    } else {
        MOE_FULL_GPU_NGL
    };

    Some(ChosenPlan {
        strategy,
        ctx_size: ctx,
        kv_type: kv,
        flash_attn: fa,
        ngl,
        weights_gpu_bytes,
        weights_cpu_bytes,
        compute_buffer_bytes: active_compute,
        draft_model_bytes: budget.draft_bytes,
        override_tensors,
        gpu_moe_layers,
        total_moe_layers,
        gpu_moe_bytes: gpu_moe_bytes.saturating_add(unindexed_moe),
        cpu_moe_bytes,
        mtp_enabled,
        moe_cache_mib: None,
        moe_cache_cpu_share: None,
        gpu_kv_bytes_override: None,
        gpu_rec_bytes_override: None,
        strict_gpu_satisfied: true,
    })
}

fn build_weight_strategies(model: &GgufModelInfo, cfg: &SolverConfig) -> Vec<WeightStrategy> {
    let total_moe = total_moe_layer_count(model);
    let mut strategies = vec![WeightStrategy {
        kind: OffloadStrategy::AllGpu,
        weights_gpu_bytes: model.total_weights_bytes,
        weights_cpu_bytes: 0,
        override_tensors: Vec::new(),
        gpu_moe_layers: total_moe,
        gpu_moe_bytes: model.moe_expert_bytes,
        cpu_moe_bytes: 0,
    }];

    // Offload nearly-free per_layer_token_embd BEFORE moving any MoE experts to CPU.
    if model.is_moe() && cfg.allow_embedding_cpu_offload && model.per_layer_embd_bytes > 0 {
        let gpu_after_ple = model
            .total_weights_bytes
            .saturating_sub(model.per_layer_embd_bytes);
        strategies.push(WeightStrategy {
            kind: OffloadStrategy::PerLayerEmbdCpu,
            weights_gpu_bytes: gpu_after_ple,
            weights_cpu_bytes: model.per_layer_embd_bytes,
            override_tensors: vec![r"per_layer_token_embd\.weight$=CPU".to_string()],
            gpu_moe_layers: total_moe,
            gpu_moe_bytes: model.moe_expert_bytes,
            cpu_moe_bytes: 0,
        });
    }

    if model.is_moe() && cfg.allow_moe_cpu_offload && model.moe_expert_bytes > 0 {
        if cfg.allow_embedding_cpu_offload && model.per_layer_embd_bytes > 0 {
            let cpu_total = model
                .moe_expert_bytes
                .saturating_add(model.per_layer_embd_bytes);
            let gpu_after_both = model.total_weights_bytes.saturating_sub(cpu_total);
            strategies.push(WeightStrategy {
                kind: OffloadStrategy::MoeAndPerLayerEmbdCpu,
                weights_gpu_bytes: gpu_after_both,
                weights_cpu_bytes: cpu_total,
                override_tensors: vec![
                    r"\.ffn_.*_exps\.weight$=CPU".to_string(),
                    r"per_layer_token_embd\.weight$=CPU".to_string(),
                ],
                gpu_moe_layers: 0,
                gpu_moe_bytes: 0,
                cpu_moe_bytes: model.moe_expert_bytes,
            });
        } else {
            let gpu_after_moe = model
                .total_weights_bytes
                .saturating_sub(model.moe_expert_bytes);
            strategies.push(WeightStrategy {
                kind: OffloadStrategy::MoeExpertsCpu,
                weights_gpu_bytes: gpu_after_moe,
                weights_cpu_bytes: model.moe_expert_bytes,
                override_tensors: vec![r"\.ffn_.*_exps\.weight$=CPU".to_string()],
                gpu_moe_layers: 0,
                gpu_moe_bytes: 0,
                cpu_moe_bytes: model.moe_expert_bytes,
            });
        }
    }

    strategies
}

/// Enforces Flash Attention invariants for RTX 20–30 GPUs:
/// - Always enables `-fa on` (even for `f16` KV cache) to avoid bloated attention scratch buffers.
/// - Guarantees quantized V-cache (`q8_0` / `q4_0`) is never paired with `-fa off` or `-fa auto`.
pub fn enforce_flash_attn_invariant(
    kv_k: KvCacheType,
    kv_v: KvCacheType,
    configured: FlashAttnMode,
) -> (FlashAttnMode, bool) {
    let forced_for_quant = kv_k.requires_flash_attn() || kv_v.requires_flash_attn();
    if configured != FlashAttnMode::On {
        (
            FlashAttnMode::On,
            forced_for_quant || configured == FlashAttnMode::Off,
        )
    } else {
        (FlashAttnMode::On, false)
    }
}

/// Solves for the best GPU launch configuration using live host RAM/CPU telemetry.
pub fn solve(
    model: &GgufModelInfo,
    draft: Option<&GgufModelInfo>,
    vram: &VramInfo,
    cfg: &SolverConfig,
) -> SolveResult {
    let host = RealHostTelemetry.query_host();
    solve_with_host(model, draft, vram, &host, cfg)
}

/// Solves for the best GPU launch configuration using caller-supplied host telemetry (testable).
pub fn solve_with_host(
    model: &GgufModelInfo,
    draft: Option<&GgufModelInfo>,
    vram: &VramInfo,
    host: &HostInfo,
    cfg: &SolverConfig,
) -> SolveResult {
    solve_with_options(model, draft, None, vram, host, cfg)
}

/// Solves for the best GPU launch configuration with optional draft and multimodal projector (`--mmproj`).
pub fn solve_with_options(
    model: &GgufModelInfo,
    draft: Option<&GgufModelInfo>,
    mmproj: Option<&MmprojSpec>,
    vram: &VramInfo,
    host: &HostInfo,
    cfg: &SolverConfig,
) -> SolveResult {
    solve_with_capabilities(
        model,
        draft,
        mmproj,
        vram,
        host,
        cfg,
        SolveCapabilities::default(),
    )
}

/// Solves for the best GPU launch configuration honoring probed backend CLI capabilities
/// (`--cache-type-k-draft`/`--cache-type-v-draft` and `--kv-unified`).
pub fn solve_with_capabilities(
    model: &GgufModelInfo,
    draft: Option<&GgufModelInfo>,
    mmproj: Option<&MmprojSpec>,
    vram: &VramInfo,
    host: &HostInfo,
    cfg: &SolverConfig,
    caps: SolveCapabilities,
) -> SolveResult {
    let mut warnings = Vec::new();
    let parallel = cfg.parallel.max(1);
    let use_kv_unified = parallel > 1 && caps.kv_unified;
    let effective_kv_parallel = if use_kv_unified { 1 } else { parallel };
    let total_layers = model.block_count;
    let safety_margin_bytes = cfg.safety_margin_mb.saturating_mul(MIB);
    let cuda_overhead_bytes = cfg.cuda_overhead_mb.saturating_mul(MIB);
    let mmproj_enabled = mmproj.is_some();
    let mmproj_offload_cpu = mmproj.is_some_and(|m| m.offload_cpu);
    let mmproj_vram_bytes = mmproj
        .filter(|m| !m.offload_cpu)
        .map(|m| m.bytes.saturating_add(MMPROJ_VISION_RESERVE_BYTES))
        .unwrap_or(0);
    let mmproj_cpu_bytes = mmproj
        .filter(|m| m.offload_cpu)
        .map(|m| m.bytes)
        .unwrap_or(0);
    let reclaimable_vram_bytes = cfg.reclaimable_vram_bytes;
    let effective_free_vram_bytes = vram
        .free_bytes
        .saturating_add(reclaimable_vram_bytes)
        .min(vram.total_bytes);

    let validated_draft = match draft {
        Some(d) => match check_draft_compatibility(model, d) {
            Ok(()) => Some(d),
            Err(reason) => {
                warnings.push(format!("draft model rejected: {reason}"));
                None
            }
        },
        None => None,
    };

    let (target_ctx, ctx_candidates) = build_context_candidates(model, cfg);
    let kv_prefs = if cfg.kv_cache_preferences.is_empty() {
        vec![KvCacheType::F16, KvCacheType::Q8_0, KvCacheType::Q4_0]
    } else {
        cfg.kv_cache_preferences.clone()
    };
    let strategies = build_weight_strategies(model, cfg);
    let rec_bytes = recurrent_state_bytes(model, parallel);

    let total_moe_layers = total_moe_layer_count(model);
    let mut forced_fa_warning = false;
    let mut chosen: Option<ChosenPlan> = None;

    let draft_kv_for = |kv: KvCacheType| -> KvCacheType {
        if caps.draft_kv_types {
            kv
        } else {
            KvCacheType::F16
        }
    };

    let full_gpu_moe_strategies: Vec<&WeightStrategy> = strategies
        .iter()
        .filter(|s| {
            matches!(
                s.kind,
                OffloadStrategy::AllGpu | OffloadStrategy::PerLayerEmbdCpu
            )
        })
        .collect();
    let cpu_moe_strategies: Vec<&WeightStrategy> = strategies
        .iter()
        .filter(|s| {
            matches!(
                s.kind,
                OffloadStrategy::MoeExpertsCpu | OffloadStrategy::MoeAndPerLayerEmbdCpu
            )
        })
        .collect();

    if model.is_moe() {
        // For MoE models, preserve `target_context` (with preferred KV) over aggressively
        // shrinking context down to `min_ctx` / `q4_0` solely to force `AllGpu`.
        'moe_outer: for &ctx in &ctx_candidates {
            // 1. At this context, try keeping all MoE experts on GPU (`AllGpu` -> `PerLayerEmbdCpu`).
            for strat in &full_gpu_moe_strategies {
                for &kv in &kv_prefs {
                    let (fa, forced) = enforce_flash_attn_invariant(kv, kv, cfg.flash_attn);
                    let mtp_on = should_enable_mtp(model, cfg, 0);
                    let compute_bytes =
                        estimate_compute_buffer_bytes(model, ctx, cfg.ubatch_size, parallel, fa)
                            .saturating_add(if mtp_on { MTP_EXTRA_RESERVE_BYTES } else { 0 });
                    let draft_bytes = validated_draft
                        .map(|d| {
                            estimate_draft_model_bytes_with_batch(
                                d,
                                draft_kv_for(kv),
                                ctx,
                                effective_kv_parallel,
                                cfg.batch_size,
                            )
                        })
                        .unwrap_or(0);
                    let usable = effective_free_vram_bytes
                        .saturating_sub(safety_margin_bytes)
                        .saturating_sub(cuda_overhead_bytes)
                        .saturating_sub(compute_bytes)
                        .saturating_sub(draft_bytes)
                        .saturating_sub(mmproj_vram_bytes);
                    let kv_b = kv_cache_bytes_with_batch(
                        model,
                        kv,
                        ctx,
                        effective_kv_parallel,
                        cfg.batch_size,
                    );
                    let (weights_gpu, weights_cpu) = if !mtp_on && model.mtp_bytes > 0 {
                        (
                            strat.weights_gpu_bytes.saturating_sub(model.mtp_bytes),
                            strat.weights_cpu_bytes.saturating_add(model.mtp_bytes),
                        )
                    } else {
                        (strat.weights_gpu_bytes, strat.weights_cpu_bytes)
                    };
                    let needed = weights_gpu.saturating_add(kv_b).saturating_add(rec_bytes);

                    if needed <= usable {
                        forced_fa_warning = forced;
                        let mut override_tensors = strat.override_tensors.clone();
                        push_disabled_mtp_override(model, mtp_on, &mut override_tensors);
                        let ngl = if override_tensors.is_empty() {
                            total_layers
                        } else {
                            MOE_FULL_GPU_NGL
                        };
                        chosen = Some(ChosenPlan {
                            strategy: strat.kind.clone(),
                            ctx_size: ctx,
                            kv_type: kv,
                            flash_attn: fa,
                            ngl,
                            weights_gpu_bytes: weights_gpu,
                            weights_cpu_bytes: weights_cpu,
                            compute_buffer_bytes: compute_bytes,
                            draft_model_bytes: draft_bytes,
                            override_tensors,
                            gpu_moe_layers: strat.gpu_moe_layers,
                            total_moe_layers,
                            gpu_moe_bytes: strat.gpu_moe_bytes,
                            cpu_moe_bytes: strat.cpu_moe_bytes,
                            mtp_enabled: mtp_on,
                            moe_cache_mib: None,
                            moe_cache_cpu_share: None,
                            gpu_kv_bytes_override: None,
                            gpu_rec_bytes_override: None,
                            strict_gpu_satisfied: true,
                        });
                        break 'moe_outer;
                    }
                }
            }

            // 2. Next at this context, try Solver v2 partial MoE strategies (`static_partial` / `dynamic_cache` / `hybrid`).
            for &kv in &kv_prefs {
                let (fa, forced) = enforce_flash_attn_invariant(kv, kv, cfg.flash_attn);
                let draft_bytes = validated_draft
                    .map(|d| {
                        estimate_draft_model_bytes_with_batch(
                            d,
                            draft_kv_for(kv),
                            ctx,
                            effective_kv_parallel,
                            cfg.batch_size,
                        )
                    })
                    .unwrap_or(0);
                let budget = MoePlanBudget {
                    total_vram_bytes: vram.total_bytes,
                    total_ram_bytes: host.total_ram_bytes,
                    effective_free_vram_bytes,
                    safety_margin_bytes,
                    cuda_overhead_bytes,
                    draft_bytes,
                    mmproj_vram_bytes,
                    rec_bytes,
                    parallel: effective_kv_parallel,
                };
                if let Some(p) = build_partial_moe_plan(model, cfg, ctx, kv, fa, &budget) {
                    forced_fa_warning = forced;
                    chosen = Some(p);
                    break 'moe_outer;
                }
            }

            // 3. Finally at this context, try full MoE expert CPU offload (`MoeExpertsCpu` / `MoeAndPerLayerEmbdCpu`).
            for strat in &cpu_moe_strategies {
                for &kv in &kv_prefs {
                    let (fa, forced) = enforce_flash_attn_invariant(kv, kv, cfg.flash_attn);
                    let compute_bytes =
                        estimate_compute_buffer_bytes(model, ctx, cfg.ubatch_size, parallel, fa);
                    let draft_bytes = validated_draft
                        .map(|d| {
                            estimate_draft_model_bytes_with_batch(
                                d,
                                draft_kv_for(kv),
                                ctx,
                                effective_kv_parallel,
                                cfg.batch_size,
                            )
                        })
                        .unwrap_or(0);
                    let usable = effective_free_vram_bytes
                        .saturating_sub(safety_margin_bytes)
                        .saturating_sub(cuda_overhead_bytes)
                        .saturating_sub(compute_bytes)
                        .saturating_sub(draft_bytes)
                        .saturating_sub(mmproj_vram_bytes);
                    let kv_b = kv_cache_bytes_with_batch(
                        model,
                        kv,
                        ctx,
                        effective_kv_parallel,
                        cfg.batch_size,
                    );
                    let weights_gpu = strat.weights_gpu_bytes.saturating_sub(model.mtp_bytes);
                    let weights_cpu = strat.weights_cpu_bytes.saturating_add(model.mtp_bytes);
                    let needed = weights_gpu.saturating_add(kv_b).saturating_add(rec_bytes);

                    if needed <= usable {
                        forced_fa_warning = forced;
                        let mut override_tensors = strat.override_tensors.clone();
                        push_disabled_mtp_override(model, false, &mut override_tensors);
                        chosen = Some(ChosenPlan {
                            strategy: strat.kind.clone(),
                            ctx_size: ctx,
                            kv_type: kv,
                            flash_attn: fa,
                            ngl: MOE_FULL_GPU_NGL,
                            weights_gpu_bytes: weights_gpu,
                            weights_cpu_bytes: weights_cpu,
                            compute_buffer_bytes: compute_bytes,
                            draft_model_bytes: draft_bytes,
                            override_tensors,
                            gpu_moe_layers: strat.gpu_moe_layers,
                            total_moe_layers,
                            gpu_moe_bytes: strat.gpu_moe_bytes,
                            cpu_moe_bytes: strat.cpu_moe_bytes,
                            mtp_enabled: false,
                            moe_cache_mib: None,
                            moe_cache_cpu_share: None,
                            gpu_kv_bytes_override: None,
                            gpu_rec_bytes_override: None,
                            strict_gpu_satisfied: true,
                        });
                        break 'moe_outer;
                    }
                }
            }
        }
    } else {
        // Dense models: try keeping all layers on GPU (`AllGpu`) across ctx & KV preferences.
        'dense_full: for strat in &full_gpu_moe_strategies {
            for &ctx in &ctx_candidates {
                for &kv in &kv_prefs {
                    let (fa, forced) = enforce_flash_attn_invariant(kv, kv, cfg.flash_attn);
                    let mtp_on = should_enable_mtp(model, cfg, 0);
                    let compute_bytes =
                        estimate_compute_buffer_bytes(model, ctx, cfg.ubatch_size, parallel, fa)
                            .saturating_add(if mtp_on { MTP_EXTRA_RESERVE_BYTES } else { 0 });
                    let draft_bytes = validated_draft
                        .map(|d| {
                            estimate_draft_model_bytes_with_batch(
                                d,
                                draft_kv_for(kv),
                                ctx,
                                effective_kv_parallel,
                                cfg.batch_size,
                            )
                        })
                        .unwrap_or(0);
                    let usable = effective_free_vram_bytes
                        .saturating_sub(safety_margin_bytes)
                        .saturating_sub(cuda_overhead_bytes)
                        .saturating_sub(compute_bytes)
                        .saturating_sub(draft_bytes)
                        .saturating_sub(mmproj_vram_bytes);
                    let kv_b = kv_cache_bytes_with_batch(
                        model,
                        kv,
                        ctx,
                        effective_kv_parallel,
                        cfg.batch_size,
                    );
                    let (weights_gpu, weights_cpu) = if !mtp_on && model.mtp_bytes > 0 {
                        (
                            strat.weights_gpu_bytes.saturating_sub(model.mtp_bytes),
                            strat.weights_cpu_bytes.saturating_add(model.mtp_bytes),
                        )
                    } else {
                        (strat.weights_gpu_bytes, strat.weights_cpu_bytes)
                    };
                    let needed = weights_gpu.saturating_add(kv_b).saturating_add(rec_bytes);

                    if needed <= usable {
                        forced_fa_warning = forced;
                        let mut override_tensors = strat.override_tensors.clone();
                        push_disabled_mtp_override(model, mtp_on, &mut override_tensors);
                        let ngl = if override_tensors.is_empty() {
                            total_layers
                        } else {
                            MOE_FULL_GPU_NGL
                        };
                        chosen = Some(ChosenPlan {
                            strategy: strat.kind.clone(),
                            ctx_size: ctx,
                            kv_type: kv,
                            flash_attn: fa,
                            ngl,
                            weights_gpu_bytes: weights_gpu,
                            weights_cpu_bytes: weights_cpu,
                            compute_buffer_bytes: compute_bytes,
                            draft_model_bytes: draft_bytes,
                            override_tensors,
                            gpu_moe_layers: strat.gpu_moe_layers,
                            total_moe_layers,
                            gpu_moe_bytes: strat.gpu_moe_bytes,
                            cpu_moe_bytes: strat.cpu_moe_bytes,
                            mtp_enabled: mtp_on,
                            moe_cache_mib: None,
                            moe_cache_cpu_share: None,
                            gpu_kv_bytes_override: None,
                            gpu_rec_bytes_override: None,
                            strict_gpu_satisfied: true,
                        });
                        break 'dense_full;
                    }
                }
            }
        }
    }

    // Fallback: partial layer offload (`-ngl < total_layers`).
    let plan = chosen.unwrap_or_else(|| {
        let base_strat = strategies.last().expect("strategies is never empty");
        let (fallback_ctx, fallback_kv) = if cfg.strict_gpu {
            (
                *ctx_candidates.last().unwrap_or(&target_ctx),
                *kv_prefs.last().unwrap_or(&KvCacheType::Q4_0),
            )
        } else {
            (target_ctx, kv_prefs[0])
        };

        let (fa, forced) = enforce_flash_attn_invariant(fallback_kv, fallback_kv, cfg.flash_attn);
        forced_fa_warning = forced;
        let compute_bytes =
            estimate_compute_buffer_bytes(model, fallback_ctx, cfg.ubatch_size, parallel, fa);
        let draft_bytes = validated_draft
            .map(|d| {
                estimate_draft_model_bytes_with_batch(
                    d,
                    draft_kv_for(fallback_kv),
                    fallback_ctx,
                    effective_kv_parallel,
                    cfg.batch_size,
                )
            })
            .unwrap_or(0);
        let usable = effective_free_vram_bytes
            .saturating_sub(safety_margin_bytes)
            .saturating_sub(cuda_overhead_bytes)
            .saturating_sub(compute_bytes)
            .saturating_sub(draft_bytes)
            .saturating_sub(mmproj_vram_bytes);
        // Keep token_embd + output + other conservatively reserved on GPU (matches llama.cpp
        // keeping the output head on GPU when offloading top layers).
        let fixed_non_layer = model
            .token_embd_bytes
            .saturating_add(model.output_bytes)
            .saturating_add(model.other_bytes)
            .saturating_add(if base_strat.override_tensors.iter().any(|s| s.contains("per_layer")) {
                0
            } else {
                model.per_layer_embd_bytes
            });
        let moe_on_cpu = base_strat.override_tensors.iter().any(|s| s.contains("_exps"));

        let mut fit_ngl = 0u32;
        let mut gpu_layer_bytes = 0u64;
        let mut gpu_kv_bytes = 0u64;
        let mut gpu_rec_bytes = 0u64;
        let mut fit_moe_layers = 0u32;
        let mut fit_moe_bytes = 0u64;
        if fixed_non_layer <= usable {
            // Match llama.cpp partial `-ngl` placement: layers are assigned to GPU from the
            // output end backward (`blk.(N-1)` down), and KV/SSM buffers are only allocated
            // in VRAM for those `K` GPU layers.
            for layer in model.layers.iter().rev() {
                let lb = if moe_on_cpu {
                    layer.dense_bytes
                } else {
                    layer.dense_bytes.saturating_add(layer.moe_expert_bytes)
                };
                let l_kv = layer_kv_cache_bytes_with_batch(
                    model,
                    layer,
                    fallback_kv,
                    fallback_ctx,
                    effective_kv_parallel,
                    cfg.batch_size,
                );
                let l_rec = layer_recurrent_state_bytes(model, layer, parallel);
                let next_total = fixed_non_layer
                    .saturating_add(gpu_layer_bytes)
                    .saturating_add(lb)
                    .saturating_add(gpu_kv_bytes)
                    .saturating_add(l_kv)
                    .saturating_add(gpu_rec_bytes)
                    .saturating_add(l_rec);
                if next_total <= usable {
                    gpu_layer_bytes = gpu_layer_bytes.saturating_add(lb);
                    gpu_kv_bytes = gpu_kv_bytes.saturating_add(l_kv);
                    gpu_rec_bytes = gpu_rec_bytes.saturating_add(l_rec);
                    fit_ngl = fit_ngl.saturating_add(1);
                    if !moe_on_cpu && layer.moe_expert_bytes > 0 {
                        fit_moe_layers = fit_moe_layers.saturating_add(1);
                        fit_moe_bytes = fit_moe_bytes.saturating_add(layer.moe_expert_bytes);
                    }
                } else {
                    break;
                }
            }
        }

        // When `fit_ngl == 0` (`-ngl 0`, pure CPU execution), no model weights, KV cache,
        // recurrent state, or GPU compute graph live in VRAM.
        let (weights_gpu, effective_kv_bytes, effective_rec_bytes, effective_compute_bytes) =
            if fit_ngl == 0 {
                (0u64, 0u64, 0u64, 0u64)
            } else {
                (
                    fixed_non_layer.saturating_add(gpu_layer_bytes),
                    gpu_kv_bytes,
                    gpu_rec_bytes,
                    compute_bytes,
                )
            };
        let weights_cpu = model.total_weights_bytes.saturating_sub(weights_gpu);
        let cpu_moe_bytes = model.moe_expert_bytes.saturating_sub(fit_moe_bytes);

        if cfg.strict_gpu {
            warnings.push(format!(
                "strict_gpu could not fit all {total_layers} layers in VRAM even at ctx={fallback_ctx} ({}); \
                 falling back to safest -ngl {fit_ngl} to prevent WDDM swap",
                fallback_kv.as_cli_value()
            ));
        }

        let mut fallback_ot = base_strat.override_tensors.clone();
        if fit_ngl > 0 {
            push_disabled_mtp_override(model, false, &mut fallback_ot);
        }
        ChosenPlan {
            strategy: OffloadStrategy::PartialLayers {
                gpu_layers: fit_ngl,
                total_layers,
            },
            ctx_size: fallback_ctx,
            kv_type: fallback_kv,
            flash_attn: fa,
            ngl: fit_ngl,
            weights_gpu_bytes: weights_gpu,
            weights_cpu_bytes: weights_cpu,
            compute_buffer_bytes: effective_compute_bytes,
            draft_model_bytes: draft_bytes,
            override_tensors: fallback_ot,
            gpu_moe_layers: fit_moe_layers,
            total_moe_layers,
            gpu_moe_bytes: fit_moe_bytes,
            cpu_moe_bytes,
            mtp_enabled: false,
            moe_cache_mib: None,
            moe_cache_cpu_share: None,
            gpu_kv_bytes_override: Some(effective_kv_bytes),
            gpu_rec_bytes_override: Some(effective_rec_bytes),
            strict_gpu_satisfied: !cfg.strict_gpu,
        }
    });

    if forced_fa_warning {
        warnings.push(format!(
            "flash_attn forced to 'on' for RTX 20-30 efficiency and KV cache safety ({})",
            plan.kv_type.as_cli_value()
        ));
    }
    if plan.kv_type != kv_prefs[0] {
        warnings.push(format!(
            "KV cache compressed from {} to {} to stay inside physical VRAM",
            kv_prefs[0].as_cli_value(),
            plan.kv_type.as_cli_value()
        ));
    }
    if plan.ctx_size < target_ctx {
        warnings.push(format!(
            "context trimmed from {target_ctx} to {} tokens to stay inside physical VRAM",
            plan.ctx_size
        ));
    }
    match &plan.strategy {
        OffloadStrategy::PerLayerEmbdCpu => {
            warnings.push(
                "per_layer_token_embd offloaded to CPU RAM via -ot; all MoE experts, attention, and KV stay on GPU (-ngl 999)"
                    .into(),
            );
        }
        OffloadStrategy::PartialMoeOffload {
            gpu_moe_layers,
            total_moe_layers,
        } => {
            warnings.push(format!(
                "Partial MoE offload: {gpu_moe_layers}/{total_moe_layers} MoE expert layers kept on GPU (remaining layers offloaded via -ot, -ngl 999)"
            ));
        }
        OffloadStrategy::MoeDynamicCache {
            cache_mib,
            total_moe_layers,
        } => {
            warnings.push(format!(
                "Dynamic MoE GPU cache: {total_moe_layers} MoE expert layers on CPU with --moe-cache-mib {cache_mib}"
            ));
        }
        OffloadStrategy::HybridMoeCache {
            gpu_moe_layers,
            total_moe_layers,
            cache_mib,
        } => {
            warnings.push(format!(
                "Hybrid MoE cache: {gpu_moe_layers}/{total_moe_layers} static MoE layers on GPU + --moe-cache-mib {cache_mib}"
            ));
        }
        OffloadStrategy::MoeExpertsCpu => {
            warnings.push(
                "MoE routed experts offloaded to CPU RAM via -ot; attention/norms/KV stay on GPU (-ngl 999)"
                    .into(),
            );
        }
        OffloadStrategy::MoeAndPerLayerEmbdCpu => {
            warnings.push(
                "MoE routed experts and per_layer_token_embd offloaded to CPU RAM via -ot; attention/norms/KV stay on GPU (-ngl 999)"
                    .into(),
            );
        }
        _ => {}
    }

    let kv_b = plan.gpu_kv_bytes_override.unwrap_or_else(|| {
        kv_cache_bytes_with_batch(
            model,
            plan.kv_type,
            plan.ctx_size,
            effective_kv_parallel,
            cfg.batch_size,
        )
    });
    let rec_b = plan.gpu_rec_bytes_override.unwrap_or(rec_bytes);
    let usable_for_model = effective_free_vram_bytes
        .saturating_sub(safety_margin_bytes)
        .saturating_sub(cuda_overhead_bytes)
        .saturating_sub(plan.compute_buffer_bytes)
        .saturating_sub(plan.draft_model_bytes)
        .saturating_sub(mmproj_vram_bytes);
    let total_projected = plan
        .weights_gpu_bytes
        .saturating_add(kv_b)
        .saturating_add(rec_b)
        .saturating_add(plan.compute_buffer_bytes)
        .saturating_add(plan.draft_model_bytes)
        .saturating_add(mmproj_vram_bytes)
        .saturating_add(cuda_overhead_bytes);
    let headroom = (i128::from(effective_free_vram_bytes)
        - i128::from(safety_margin_bytes)
        - i128::from(total_projected))
    .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;

    if headroom < 0 {
        let deficit_mib = ((-i128::from(headroom) + i128::from(MIB) - 1) / i128::from(MIB)) as u64;
        warnings.push(format!(
            "projected VRAM exceeds safe budget by {deficit_mib} MiB — risk of OOM or WDDM paging"
        ));
    }

    let draft_path = validated_draft.map(|d| d.path.clone());
    // Pass 999 so the draft model's output.weight stays on GPU too (fixes off-by-one).
    let draft_ngl = validated_draft.map(|_| MOE_FULL_GPU_NGL);

    // Final invariant: quantized V-cache must never be emitted without Flash Attention enabled.
    let (final_fa, _) = enforce_flash_attn_invariant(plan.kv_type, plan.kv_type, plan.flash_attn);
    debug_assert!(
        !(plan.kv_type.requires_flash_attn() && final_fa != FlashAttnMode::On),
        "quantized KV cache requires -fa on"
    );

    // In PartialLayers, llama.cpp counts the GPU-resident output layer (`output.weight`)
    // toward `-ngl`, while `plan.ngl` and `OffloadStrategy::PartialLayers::gpu_layers`
    // continue reporting the number of offloaded transformer blocks (`fit_ngl`).
    let cli_ngl = match plan.strategy {
        OffloadStrategy::PartialLayers { gpu_layers, .. } if gpu_layers > 0 => {
            gpu_layers.saturating_add(1)
        }
        OffloadStrategy::PartialLayers { .. } => 0,
        _ => plan.ngl,
    };

    let mut args = vec![
        "-m".to_string(),
        model.path.to_string_lossy().into_owned(),
        "-c".to_string(),
        plan.ctx_size.to_string(),
        "-ngl".to_string(),
        cli_ngl.to_string(),
        "-fa".to_string(),
        final_fa.as_cli_value().to_string(),
        "-ctk".to_string(),
        plan.kv_type.as_cli_value().to_string(),
        "-ctv".to_string(),
        plan.kv_type.as_cli_value().to_string(),
        "-b".to_string(),
        cfg.batch_size.to_string(),
        "-ub".to_string(),
        cfg.ubatch_size.to_string(),
        "-np".to_string(),
        parallel.to_string(),
    ];
    let host_offload_bytes = plan.weights_cpu_bytes.saturating_add(mmproj_cpu_bytes);
    let host_active_moe_bytes = plan.cpu_moe_bytes;
    let available_ram_bytes = host.available_ram_bytes;
    let ram_warning = if host_offload_bytes > 0 && available_ram_bytes > 0 {
        let offload_mib = host_offload_bytes as f64 / MIB as f64;
        let avail_mib = available_ram_bytes as f64 / MIB as f64;
        if host_offload_bytes as f64 > 1.2 * available_ram_bytes as f64 {
            let msg = format!(
                "CPU offload ({offload_mib:.0} MiB) exceeds 1.2x available RAM ({avail_mib:.0} MiB); heavy SSD paging / Direct I/O threshold likely"
            );
            warnings.push(msg.clone());
            Some(msg)
        } else if host_offload_bytes > available_ram_bytes {
            let msg = format!(
                "CPU offload ({offload_mib:.0} MiB) exceeds available RAM ({avail_mib:.0} MiB); expect mmap page-ins on cold prompts"
            );
            warnings.push(msg.clone());
            Some(msg)
        } else {
            None
        }
    } else {
        None
    };

    let (threads, threads_batch) = match (cfg.threads, cfg.threads_batch) {
        (Some(t), Some(tb)) => (Some(t.max(1)), Some(tb.max(1))),
        (manual_t, manual_tb) if cfg.auto_threads && host_offload_bytes > 0 => {
            let (auto_t, auto_tb) = compute_auto_threads(host);
            let tb = manual_tb.unwrap_or(auto_tb).max(host.physical_cores.max(1));
            let t = manual_t.unwrap_or(auto_t.min(tb)).max(1);
            (Some(t), Some(tb.max(t)))
        }
        (manual_t, manual_tb) => (manual_t.map(|v| v.max(1)), manual_tb.map(|v| v.max(1))),
    };

    let mtp_draft_n_max = if plan.mtp_enabled {
        Some(cfg.mtp_draft_n_max.max(1))
    } else {
        None
    };

    if !plan.override_tensors.is_empty() {
        args.push("-ot".to_string());
        args.push(plan.override_tensors.join(","));
    }
    if let (Some(cache_mib), Some(share)) = (plan.moe_cache_mib, plan.moe_cache_cpu_share) {
        args.push("--moe-cache-mib".to_string());
        args.push(cache_mib.to_string());
        args.push("--moe-cache-cpu-share".to_string());
        args.push(format!("{share:.2}"));
    }
    if let Some(n_max) = mtp_draft_n_max {
        args.push("--spec-type".to_string());
        args.push("draft-mtp".to_string());
        args.push("--spec-draft-n-max".to_string());
        args.push(n_max.to_string());
    }
    if let Some(t) = threads {
        args.push("-t".to_string());
        args.push(t.to_string());
    }
    if let Some(tb) = threads_batch {
        args.push("-tb".to_string());
        args.push(tb.to_string());
    }
    if use_kv_unified {
        args.push("--kv-unified".to_string());
    }
    if let (Some(dp), Some(dn)) = (&draft_path, draft_ngl) {
        args.push("-md".to_string());
        args.push(dp.to_string_lossy().into_owned());
        args.push("-ngld".to_string());
        args.push(dn.to_string());
        if caps.draft_kv_types {
            args.push("--cache-type-k-draft".to_string());
            args.push(plan.kv_type.as_cli_value().to_string());
            args.push("--cache-type-v-draft".to_string());
            args.push(plan.kv_type.as_cli_value().to_string());
        }
    }
    if let Some(mp) = mmproj {
        args.push("--mmproj".to_string());
        args.push(mp.path.to_string_lossy().into_owned());
        if mp.offload_cpu {
            args.push("--no-mmproj-offload".to_string());
        }
    }

    SolveResult {
        ctx_size: plan.ctx_size,
        kv_type_k: plan.kv_type,
        kv_type_v: plan.kv_type,
        flash_attn: final_fa,
        ngl: plan.ngl,
        total_layers,
        batch_size: cfg.batch_size,
        ubatch_size: cfg.ubatch_size,
        parallel,
        override_tensors: plan.override_tensors,
        draft_model_path: draft_path,
        draft_ngl,
        mmproj_enabled,
        mmproj_vram_mb: mmproj_vram_bytes as f64 / MIB as f64,
        mmproj_offload_cpu,
        strategy: plan.strategy,
        gpu_moe_layers: plan.gpu_moe_layers,
        total_moe_layers: plan.total_moe_layers,
        gpu_moe_bytes: plan.gpu_moe_bytes,
        cpu_moe_bytes: plan.cpu_moe_bytes,
        mtp_enabled: plan.mtp_enabled,
        mtp_draft_n_max,
        moe_cache_mib: plan.moe_cache_mib,
        moe_cache_cpu_share: plan.moe_cache_cpu_share,
        threads,
        threads_batch,
        host_offload_bytes,
        host_active_moe_bytes,
        available_ram_bytes,
        ram_warning,
        strict_gpu_satisfied: plan.strict_gpu_satisfied,
        memory: MemoryBreakdown {
            total_vram_bytes: vram.total_bytes,
            free_vram_bytes: vram.free_bytes,
            reclaimable_vram_bytes,
            effective_free_vram_bytes,
            safety_margin_bytes,
            cuda_overhead_bytes,
            compute_buffer_bytes: plan.compute_buffer_bytes,
            draft_model_bytes: plan.draft_model_bytes,
            mmproj_vram_bytes,
            usable_for_model_bytes: usable_for_model,
            weights_gpu_bytes: plan.weights_gpu_bytes,
            weights_cpu_bytes: plan.weights_cpu_bytes,
            kv_cache_bytes: kv_b,
            recurrent_state_bytes: rec_b,
            total_projected_bytes: total_projected,
            headroom_after_load_bytes: headroom,
        },
        warnings,
        args,
    }
}

/// Formats a ready-to-run command line, quoting arguments containing spaces or shell metacharacters.
pub fn format_command(server_bin: &Path, args: &[String]) -> String {
    let mut parts = Vec::with_capacity(args.len() + 1);
    parts.push(quote_arg(&server_bin.to_string_lossy()));
    for a in args {
        parts.push(quote_arg(a));
    }
    parts.join(" ")
}

fn quote_arg(s: &str) -> String {
    if s.chars()
        .any(|c| c.is_whitespace() || c == '"' || c == '$' || c == ',' || c == '*')
    {
        format!("\"{}\"", s.replace('"', "\\\""))
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{LayerFootprint, SsmInfo};
    use crate::vram::{MockVramProvider, VramProvider};
    use std::collections::BTreeMap;

    fn make_llama_8b() -> GgufModelInfo {
        let dense_per_layer = 135 * MIB; // ~4320 MiB total layers
        let layers = (0..32)
            .map(|i| LayerFootprint {
                index: i,
                dense_bytes: dense_per_layer,
                moe_expert_bytes: 0,
                head_count_kv: 8,
                is_recurrent: false,
            })
            .collect();
        GgufModelInfo {
            path: PathBuf::from("llama-8b-q4km.gguf"),
            shards: vec![PathBuf::from("llama-8b-q4km.gguf")],
            version: 3,
            architecture: "llama".into(),
            name: Some("Llama-3-8B".into()),
            file_type: Some(15),
            block_count: 32,
            context_length: 131072,
            embedding_length: 4096,
            head_count: 32,
            head_count_kv_per_layer: vec![8; 32],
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
            vocab_size: Some(128256),
            ssm: None,
            tensor_count: 291,
            total_weights_bytes: 32 * dense_per_layer + 580 * MIB,
            token_embd_bytes: 290 * MIB,
            per_layer_embd_bytes: 0,
            output_bytes: 290 * MIB,
            dense_layer_bytes: 32 * dense_per_layer,
            moe_expert_bytes: 0,
            moe_layer_bytes: BTreeMap::new(),
            other_bytes: 0,
            layers,
            file_size_bytes: 4900 * MIB,
            parse_time_us: 150,
        }
    }

    fn make_hybrid_moe() -> GgufModelInfo {
        let layers = (0..40)
            .map(|i| LayerFootprint {
                index: i,
                dense_bytes: 40 * MIB,
                moe_expert_bytes: 260 * MIB,
                head_count_kv: 2,
                is_recurrent: i % 4 != 3, // 30 recurrent, 10 full attention
            })
            .collect();
        GgufModelInfo {
            path: PathBuf::from("qwen4-moe.gguf"),
            shards: vec![PathBuf::from("qwen4-moe.gguf")],
            version: 3,
            architecture: "qwen4exp".into(),
            name: Some("Qwen4-35B-A3B".into()),
            file_type: Some(20),
            block_count: 40,
            context_length: 131072,
            embedding_length: 2048,
            head_count: 16,
            head_count_kv_per_layer: vec![2; 40],
            key_length: 256,
            value_length: 256,
            sliding_window: None,
            expert_count: 256,
            expert_used_count: 8,
            nextn_predict_layers: 1,
            has_mtp: true,
            mtp_layer_indices: vec![40],
            mtp_bytes: 464 * MIB,
            tokenizer_model: Some("gpt2".into()),
            vocab_size: Some(248320),
            ssm: Some(SsmInfo {
                conv_kernel: 4,
                state_size: 128,
                inner_size: 4096,
                group_count: 16,
                time_step_rank: 32,
            }),
            tensor_count: 912,
            total_weights_bytes: 40 * 300 * MIB + 11000 * MIB + 500 * MIB + 464 * MIB,
            token_embd_bytes: 250 * MIB,
            per_layer_embd_bytes: 11000 * MIB,
            output_bytes: 250 * MIB,
            dense_layer_bytes: 40 * 40 * MIB,
            moe_expert_bytes: 40 * 260 * MIB,
            moe_layer_bytes: (0..40).map(|i| (i, 260 * MIB)).collect(),
            other_bytes: 0,
            layers,
            file_size_bytes: 23500 * MIB,
            parse_time_us: 300,
        }
    }

    #[test]
    fn exact_kv_cache_block_math() {
        let m = make_llama_8b();
        // 32 layers * 8 kv heads * 128 dim = 32768 elements per K (and same per V) per token
        // f16: 2 bytes/el -> 131072 B/tok -> 128 MiB per 1024 tokens
        assert_eq!(kv_cache_bytes(&m, KvCacheType::F16, 1024, 1), 128 * MIB);
        // q8_0: 34/32 bytes/el -> 131072 * 17/16 = 139264 B/tok? Wait: 65536 elems * 34/32 = 69632 B/tok -> 68 MiB / 1024 tok
        assert_eq!(kv_cache_bytes(&m, KvCacheType::Q8_0, 1024, 1), 68 * MIB);
        // q4_0: 18/32 bytes/el -> 65536 elems * 18/32 = 36864 B/tok -> 36 MiB / 1024 tok
        assert_eq!(kv_cache_bytes(&m, KvCacheType::Q4_0, 1024, 1), 36 * MIB);
    }

    #[test]
    fn strict_gpu_compresses_kv_before_dropping_ngl() {
        let m = make_llama_8b();
        // Model weights: 4900 MiB. Compute+CUDA+safety ~= 384+320+256 = 960 MiB.
        // At 16384 ctx: f16=2048 MiB (total 7908 MiB), q8_0=1088 MiB (total 6948 MiB), q4_0=576 MiB (total 6436 MiB).
        let vram = MockVramProvider::from_mb("RTX 3070", 8192, 7200)
            .query_gpu(0)
            .unwrap();
        let cfg = SolverConfig {
            target_context: 16384,
            min_context: 16384,
            strict_gpu: true,
            ..Default::default()
        };
        let res = solve(&m, None, &vram, &cfg);
        assert!(res.strict_gpu_satisfied);
        assert_eq!(res.ngl, 32);
        assert_eq!(res.ctx_size, 16384);
        assert_eq!(res.kv_type_k, KvCacheType::Q8_0);
        assert_eq!(res.flash_attn, FlashAttnMode::On);
        assert!(res.memory.headroom_after_load_bytes >= 0);
    }

    #[test]
    fn strict_gpu_trims_context_when_q4_does_not_fit() {
        let m = make_llama_8b();
        // Only ~6200 MiB free -> 4900 + ~960 = 5860 MiB fixed -> ~340 MiB left for KV
        // At 8192 q4_0 = 288 MiB (fits!); at 16384 q4_0 = 576 MiB (does not fit)
        let vram = MockVramProvider::from_mb("RTX 2060", 6144, 6200)
            .query_gpu(0)
            .unwrap();
        let cfg = SolverConfig {
            target_context: 16384,
            min_context: 4096,
            strict_gpu: true,
            safety_margin_mb: 256,
            cuda_overhead_mb: 256,
            ..Default::default()
        };
        let res = solve(&m, None, &vram, &cfg);
        assert!(res.strict_gpu_satisfied);
        assert_eq!(res.ngl, 32);
        assert!(res.ctx_size < 16384);
        assert_eq!(res.kv_type_k, KvCacheType::Q4_0);
        assert!(res.memory.headroom_after_load_bytes >= 0);
    }

    #[test]
    fn hybrid_moe_offloads_experts_and_ple_and_only_counts_attn_kv_layers() {
        let m = make_hybrid_moe();
        assert_eq!(m.kv_layer_count(), 10);
        assert_eq!(m.recurrent_layer_count(), 30);

        // With 11000 MiB free on 12 GB GPU, PartialMoeOffload keeps as many MoE expert layers
        // on GPU as fit after reserving skeleton + KV + recurrent + compute + 256 MiB margin.
        let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 11000)
            .query_gpu(0)
            .unwrap();
        let cfg = SolverConfig {
            target_context: 32768,
            min_context: 4096,
            strict_gpu: true,
            ..Default::default()
        };
        let res = solve(&m, None, &vram, &cfg);
        assert!(res.strict_gpu_satisfied);
        assert!(matches!(
            res.strategy,
            OffloadStrategy::PartialMoeOffload {
                gpu_moe_layers,
                total_moe_layers: 40,
            } if gpu_moe_layers > 0 && gpu_moe_layers < 40
        ));
        assert_eq!(res.ngl, MOE_FULL_GPU_NGL);
        assert_eq!(res.total_moe_layers, 40);
        assert_eq!(res.gpu_moe_bytes + res.cpu_moe_bytes, m.moe_expert_bytes);
        let ot = arg_value(&res.args, "-ot").expect("missing -ot");
        assert!(ot.contains(r"blk\.(") && ot.contains(r")\.ffn_.*_exps\.weight$=CPU"));
        assert!(ot.contains(r"per_layer_token_embd\.weight$=CPU"));
        // KV cache only for 10 full-attn layers (2 * 256 * 2 = 1024 elems/layer/tok * 10 = 10240 f16 elems = 20480 B/tok -> 640 MiB at 32k)
        assert_eq!(kv_cache_bytes(&m, KvCacheType::F16, 32768, 1), 640 * MIB);
        assert!(res.memory.headroom_after_load_bytes >= 0);
    }

    #[test]
    fn per_layer_embd_offloads_before_any_moe_expert_layers() {
        let m = make_hybrid_moe();
        // Total weights = 23500 MiB, PLE = 11000 MiB -> without PLE weights = 12500 MiB.
        // On a 16 GB GPU with 15000 MiB free, AllGpu fails, PerLayerEmbdCpu fits ALL MoE experts on GPU.
        let vram = MockVramProvider::from_mb("RTX 4080", 16384, 15000)
            .query_gpu(0)
            .unwrap();
        let cfg = SolverConfig {
            target_context: 32768,
            min_context: 4096,
            strict_gpu: true,
            ..Default::default()
        };
        let res = solve(&m, None, &vram, &cfg);
        assert!(res.strict_gpu_satisfied);
        assert_eq!(res.strategy, OffloadStrategy::PerLayerEmbdCpu);
        assert_eq!(res.ngl, MOE_FULL_GPU_NGL);
        assert_eq!(res.gpu_moe_layers, 40);
        assert_eq!(res.cpu_moe_bytes, 0);
        assert_eq!(
            arg_value(&res.args, "-ot"),
            Some(r"per_layer_token_embd\.weight$=CPU")
        );
        assert!(res.memory.headroom_after_load_bytes >= 0);
    }

    #[test]
    fn partial_moe_greedy_fill_respects_non_uniform_sizes_and_256mb_extra_buffer() {
        let mut m = make_hybrid_moe();
        m.block_count = 4;
        m.layers = (0..4)
            .map(|i| LayerFootprint {
                index: i,
                dense_bytes: 50 * MIB,
                moe_expert_bytes: if i == 0 || i == 3 {
                    400 * MIB
                } else {
                    200 * MIB
                },
                head_count_kv: 2,
                is_recurrent: i != 3,
            })
            .collect();
        m.head_count_kv_per_layer = vec![2; 4];
        m.dense_layer_bytes = 200 * MIB;
        m.moe_layer_bytes = [
            (0, 400 * MIB),
            (1, 200 * MIB),
            (2, 200 * MIB),
            (3, 400 * MIB),
        ]
        .into_iter()
        .collect();
        m.moe_expert_bytes = 1200 * MIB;
        m.token_embd_bytes = 100 * MIB;
        m.output_bytes = 100 * MIB;
        m.per_layer_embd_bytes = 0; // Also verify -ot omits per_layer_token_embd when absent!
        m.has_mtp = false;
        m.mtp_layer_indices.clear();
        m.mtp_bytes = 0;
        m.total_weights_bytes = 1600 * MIB;

        let cfg = SolverConfig {
            target_context: 4096,
            min_context: 4096,
            kv_cache_preferences: vec![KvCacheType::F16],
            safety_margin_mb: 384,
            cuda_overhead_mb: 320,
            strict_gpu: true,
            ..Default::default()
        };
        let compute_base =
            estimate_compute_buffer_bytes(&m, 4096, cfg.ubatch_size, 1, FlashAttnMode::On);
        let kv_b = kv_cache_bytes(&m, KvCacheType::F16, 4096, 1);
        let rec_b = recurrent_state_bytes(&m, 1);
        let skeleton = 400 * MIB + kv_b + rec_b;
        let fixed_reserves = cfg.safety_margin_mb * MIB + cfg.cuda_overhead_mb * MIB + compute_base;

        // Give exact room for skeleton + 256 MiB partial MoE buffer + blk.0 (400) + blk.1 (200) + 10 MiB slack.
        // Without the +256 MiB extra reserve, blk.2 (200 MiB) would have been erroneously placed on GPU!
        let free_exact = fixed_reserves + PARTIAL_MOE_EXTRA_BUFFER_BYTES + skeleton + 610 * MIB;
        let vram = VramInfo {
            index: 0,
            vendor: "NVIDIA".into(),
            name: "Mock".into(),
            total_bytes: 12288 * MIB,
            used_bytes: (12288 * MIB).saturating_sub(free_exact),
            free_bytes: free_exact,
            compute_capability: None,
            source: "mock".to_string(),
        };
        let res = solve(&m, None, &vram, &cfg);
        assert_eq!(
            res.strategy,
            OffloadStrategy::PartialMoeOffload {
                gpu_moe_layers: 2,
                total_moe_layers: 4,
            }
        );
        assert_eq!(res.gpu_moe_layers, 2);
        assert_eq!(res.total_moe_layers, 4);
        assert_eq!(res.gpu_moe_bytes, 600 * MIB);
        assert_eq!(res.cpu_moe_bytes, 600 * MIB);
        assert_eq!(
            res.memory.compute_buffer_bytes,
            compute_base + PARTIAL_MOE_EXTRA_BUFFER_BYTES
        );
        assert_eq!(
            arg_value(&res.args, "-ot"),
            Some(r"blk\.(2|3)\.ffn_.*_exps\.weight$=CPU")
        );
        assert!(res.memory.headroom_after_load_bytes >= 0);
        assert!(res.memory.total_projected_bytes + cfg.safety_margin_mb * MIB <= free_exact);
    }

    #[test]
    fn partial_moe_falls_back_to_full_cpu_experts_when_zero_layers_fit() {
        let m = make_hybrid_moe();
        // Skeleton = 2100 MiB + KV(4096, q4_0) + rec + reserves (~960 MiB). 4200 MiB free fits
        // the skeleton cleanly but cannot fit even one 260 MiB MoE layer + 256 MiB extra buffer
        // Wait: compute for 248k vocab is ~400 MiB -> let's use exact tight budget.
        let cfg = SolverConfig {
            target_context: 4096,
            min_context: 4096,
            kv_cache_preferences: vec![KvCacheType::F16],
            safety_margin_mb: 384,
            cuda_overhead_mb: 320,
            strict_gpu: true,
            ..Default::default()
        };
        let compute_base =
            estimate_compute_buffer_bytes(&m, 4096, cfg.ubatch_size, 1, FlashAttnMode::On);
        let kv_b = kv_cache_bytes(&m, KvCacheType::F16, 4096, 1);
        let rec_b = recurrent_state_bytes(&m, 1);
        let skeleton =
            (m.total_weights_bytes - m.moe_expert_bytes - m.per_layer_embd_bytes - m.mtp_bytes)
                + kv_b
                + rec_b;
        let free_tight = cfg.safety_margin_mb * MIB
            + cfg.cuda_overhead_mb * MIB
            + compute_base
            + skeleton
            + 100 * MIB;
        let vram = VramInfo {
            index: 0,
            vendor: "NVIDIA".into(),
            name: "Tight".into(),
            total_bytes: 12288 * MIB,
            used_bytes: (12288 * MIB).saturating_sub(free_tight),
            free_bytes: free_tight,
            compute_capability: None,
            source: "mock".to_string(),
        };
        let cfg_off = SolverConfig {
            enable_mtp: EnableMtpMode::Off,
            ..cfg
        };
        let res = solve(&m, None, &vram, &cfg_off);
        assert!(res.strict_gpu_satisfied);
        assert_eq!(res.strategy, OffloadStrategy::MoeAndPerLayerEmbdCpu);
        assert_eq!(res.gpu_moe_layers, 0);
        assert_eq!(res.total_moe_layers, 40);
        assert_eq!(res.gpu_moe_bytes, 0);
        assert_eq!(res.cpu_moe_bytes, m.moe_expert_bytes);
        assert_eq!(
            arg_value(&res.args, "-ot"),
            Some(r"\.ffn_.*_exps\.weight$=CPU,per_layer_token_embd\.weight$=CPU,blk\.(40)\..*=CPU")
        );
    }

    #[test]
    fn solver_v2_strategies_mtp_auto_threads_and_ram_guard() {
        use crate::host::MockHostTelemetry;
        // Add real total_weights including MTP layer 40 (464 MiB) — already included by make_hybrid_moe().
        let m = make_hybrid_moe();

        let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 11100)
            .query_gpu(0)
            .unwrap();
        // Simulate 16 GB system RAM host with 10 GB currently available and 6C/12T CPU.
        let host = MockHostTelemetry::from_mb(16384, 10240, 6, 12).query_host();

        // 1. static_partial with MTP ON keeps blk.40 OUT of -ot and emits draft-mtp + auto -t/-tb.
        let cfg_static = SolverConfig {
            target_context: 32768,
            min_context: 4096,
            kv_cache_preferences: vec![KvCacheType::Q8_0],
            moe_strategy: MoeStrategy::StaticPartial,
            enable_mtp: EnableMtpMode::On,
            mtp_draft_n_max: 3,
            auto_threads: true,
            strict_gpu: true,
            ..Default::default()
        };
        let r_static = solve_with_host(&m, None, &vram, &host, &cfg_static);
        assert!(r_static.mtp_enabled);
        assert_eq!(arg_value(&r_static.args, "--spec-type"), Some("draft-mtp"));
        assert_eq!(arg_value(&r_static.args, "--spec-draft-n-max"), Some("3"));
        assert_eq!(arg_value(&r_static.args, "-t"), Some("8")); // 6 + (12-6)/3
        assert_eq!(arg_value(&r_static.args, "-tb"), Some("10")); // max(6, 12-2)
        let ot_s = arg_value(&r_static.args, "-ot").unwrap();
        assert!(
            !ot_s.contains("40"),
            "MTP layer 40 must not be in -ot: {ot_s}"
        );
        assert!(r_static.ram_warning.is_some());
        assert!(r_static.ram_warning.as_deref().unwrap().contains("1.2x"));

        // 2. dynamic_cache puts blk.0..39 on CPU (never blk.40!) and sizes --moe-cache-mib.
        let cfg_dyn = SolverConfig {
            moe_strategy: MoeStrategy::DynamicCache,
            moe_cache_cpu_share: 0.95,
            ..cfg_static.clone()
        };
        let r_dyn = solve_with_host(&m, None, &vram, &host, &cfg_dyn);
        assert!(matches!(
            r_dyn.strategy,
            OffloadStrategy::MoeDynamicCache { .. }
        ));
        assert!(r_dyn.mtp_enabled);
        let cache_mib = r_dyn.moe_cache_mib.expect("expected moe_cache_mib");
        assert_eq!(cache_mib % MOE_CACHE_GRANULARITY_MIB, 0);
        assert!(cache_mib >= MOE_CACHE_MIN_MIB);
        assert_eq!(
            arg_value(&r_dyn.args, "--moe-cache-mib"),
            Some(cache_mib.to_string().as_str())
        );
        assert_eq!(
            arg_value(&r_dyn.args, "--moe-cache-cpu-share"),
            Some("0.95")
        );
        let ot_d = arg_value(&r_dyn.args, "-ot").unwrap();
        assert!(
            !ot_d.contains("40"),
            "MTP layer 40 must stay on GPU: {ot_d}"
        );
        assert!(ot_d.contains("39"));
        assert!(r_dyn.memory.headroom_after_load_bytes >= 0);

        // 3. hybrid splits ~50% static layers + ~50% --moe-cache-mib with MTP enabled.
        let cfg_hyb = SolverConfig {
            moe_strategy: MoeStrategy::Hybrid,
            moe_cache_cpu_share: 0.5,
            ..cfg_static.clone()
        };
        let r_hyb = solve_with_host(&m, None, &vram, &host, &cfg_hyb);
        assert!(matches!(
            r_hyb.strategy,
            OffloadStrategy::HybridMoeCache { .. }
        ));
        assert!(r_hyb.gpu_moe_layers > 0 && r_hyb.gpu_moe_layers < 40);
        assert!(r_hyb.moe_cache_mib.unwrap() >= MOE_CACHE_MIN_MIB);
        assert_eq!(
            arg_value(&r_hyb.args, "--moe-cache-cpu-share"),
            Some("0.50")
        );
        assert!(r_hyb.mtp_enabled);
        let ot_h = arg_value(&r_hyb.args, "-ot").unwrap();
        assert!(!ot_h.contains("40"));
        assert!(r_hyb.memory.headroom_after_load_bytes >= 0);

        // 4. enable_mtp = off omits --spec-type draft-mtp and frees mtp_bytes for more experts.
        let cfg_nomtp = SolverConfig {
            enable_mtp: EnableMtpMode::Off,
            ..cfg_static.clone()
        };
        let r_nomtp = solve_with_host(&m, None, &vram, &host, &cfg_nomtp);
        assert!(!r_nomtp.mtp_enabled);
        assert!(arg_value(&r_nomtp.args, "--spec-type").is_none());
        assert!(r_nomtp.gpu_moe_layers >= r_static.gpu_moe_layers);

        // 5. enable_mtp = auto MUST stay OFF whenever any MoE layer is offloaded to CPU.
        let cfg_auto = SolverConfig {
            enable_mtp: EnableMtpMode::Auto,
            moe_strategy: MoeStrategy::Auto,
            ..cfg_static
        };
        let r_auto = solve_with_host(&m, None, &vram, &host, &cfg_auto);
        assert!(matches!(
            r_auto.strategy,
            OffloadStrategy::PartialMoeOffload { .. }
        ));
        assert!(r_auto.gpu_moe_layers < r_auto.total_moe_layers);
        assert!(!r_auto.mtp_enabled);
        assert!(arg_value(&r_auto.args, "--spec-type").is_none());

        // 6. When cpu_moe_layers == 0 (all MoE layers fit), enable_mtp = auto turns MTP ON.
        let vram_big = MockVramProvider::from_mb("RTX 4090", 24576, 20000)
            .query_gpu(0)
            .unwrap();
        let r_full = solve_with_host(&m, None, &vram_big, &host, &cfg_auto);
        assert_eq!(r_full.gpu_moe_layers, r_full.total_moe_layers);
        assert!(r_full.mtp_enabled);
        assert_eq!(arg_value(&r_full.args, "--spec-type"), Some("draft-mtp"));
    }

    #[test]
    fn non_strict_mode_falls_back_to_partial_ngl() {
        let m = make_llama_8b();
        let vram = MockVramProvider::from_mb("RTX 2060", 6144, 3000)
            .query_gpu(0)
            .unwrap();
        let cfg = SolverConfig {
            target_context: 4096,
            min_context: 4096,
            strict_gpu: false,
            safety_margin_mb: 256,
            cuda_overhead_mb: 256,
            ..Default::default()
        };
        let res = solve(&m, None, &vram, &cfg);
        assert!(matches!(
            res.strategy,
            OffloadStrategy::PartialLayers { .. }
        ));
        assert!(res.ngl < 32);
        assert!(res.strict_gpu_satisfied);
        assert!(res.memory.headroom_after_load_bytes >= 0);
    }

    fn arg_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
        args.windows(2)
            .find(|w| w[0] == flag)
            .map(|w| w[1].as_str())
    }

    #[test]
    fn no_overflow_at_131072_context_and_large_vocab_compute_bump() {
        let mut m = make_llama_8b();
        m.vocab_size = Some(256_000);
        let kv_131k = kv_cache_bytes(&m, KvCacheType::F16, 131072, 1);
        assert_eq!(kv_131k, 16 * 1024 * MIB);
        let compute_short = estimate_compute_buffer_bytes(&m, 4096, 256, 1, FlashAttnMode::On);
        let compute_long = estimate_compute_buffer_bytes(&m, 131072, 256, 1, FlashAttnMode::On);
        assert!(compute_long > compute_short);
        assert!(compute_short >= 256 * MIB);

        let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 11500)
            .query_gpu(0)
            .unwrap();
        let cfg = SolverConfig {
            target_context: 131072,
            min_context: 4096,
            strict_gpu: true,
            ..Default::default()
        };
        let res = solve(&m, None, &vram, &cfg);
        assert!(res.memory.total_projected_bytes < vram.total_bytes * 2);
        assert_eq!(arg_value(&res.args, "-np"), Some("1"));
    }

    #[test]
    fn always_emits_fa_on_and_never_allows_quantized_kv_without_fa() {
        let m = make_llama_8b();
        let vram = MockVramProvider::from_mb("RTX 3070", 8192, 7200)
            .query_gpu(0)
            .unwrap();
        let cfg = SolverConfig {
            flash_attn: FlashAttnMode::Off,
            kv_cache_preferences: vec![KvCacheType::Q8_0, KvCacheType::Q4_0],
            target_context: 16384,
            min_context: 4096,
            ..Default::default()
        };
        let res = solve(&m, None, &vram, &cfg);
        assert_eq!(res.flash_attn, FlashAttnMode::On);
        assert_eq!(arg_value(&res.args, "-fa"), Some("on"));
        assert_eq!(arg_value(&res.args, "-ctv"), Some("q8_0"));
        assert_eq!(arg_value(&res.args, "-np"), Some("1"));
        assert!(res.warnings.iter().any(|w| w.contains("flash_attn")));

        // Even for f16, RTX 20-30 invariant forces -fa on.
        let cfg_f16 = SolverConfig {
            flash_attn: FlashAttnMode::Off,
            kv_cache_preferences: vec![KvCacheType::F16],
            target_context: 4096,
            min_context: 4096,
            ..Default::default()
        };
        let res_f16 = solve(&m, None, &vram, &cfg_f16);
        assert_eq!(arg_value(&res_f16.args, "-fa"), Some("on"));
        assert_eq!(arg_value(&res_f16.args, "-ctv"), Some("f16"));
    }

    #[test]
    fn moe_ot_emits_ngl_999() {
        let m = make_hybrid_moe();
        let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 11000)
            .query_gpu(0)
            .unwrap();
        let res = solve(&m, None, &vram, &SolverConfig::default());
        assert_eq!(arg_value(&res.args, "-ngl"), Some("999"));
        assert!(arg_value(&res.args, "-ot").is_some());
    }

    #[test]
    fn rejects_incompatible_draft_model_even_with_same_architecture() {
        let main = make_llama_8b();
        let mut draft_bad_vocab = make_llama_8b();
        draft_bad_vocab.path = PathBuf::from("draft-bad-vocab.gguf");
        draft_bad_vocab.vocab_size = Some(32_000); // same arch "llama", different vocab!

        let mut draft_bad_tok = make_llama_8b();
        draft_bad_tok.path = PathBuf::from("draft-bad-tok.gguf");
        draft_bad_tok.tokenizer_model = Some("gpt2".into());

        let mut draft_ok = make_llama_8b();
        draft_ok.path = PathBuf::from("draft-ok.gguf");
        draft_ok.block_count = 8;
        draft_ok.layers.truncate(8);
        draft_ok.total_weights_bytes = 512 * MIB;

        let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 11500)
            .query_gpu(0)
            .unwrap();
        let cfg = SolverConfig {
            target_context: 8192,
            min_context: 4096,
            ..Default::default()
        };

        let r1 = solve(&main, Some(&draft_bad_vocab), &vram, &cfg);
        assert!(r1.draft_model_path.is_none());
        assert_eq!(r1.memory.draft_model_bytes, 0);
        assert!(r1
            .warnings
            .iter()
            .any(|w| w.contains("vocab_size mismatch")));

        let r2 = solve(&main, Some(&draft_bad_tok), &vram, &cfg);
        assert!(r2.draft_model_path.is_none());
        assert!(r2
            .warnings
            .iter()
            .any(|w| w.contains("tokenizer.ggml.model mismatch")));

        let r3 = solve(&main, Some(&draft_ok), &vram, &cfg);
        assert_eq!(
            r3.draft_model_path.as_deref(),
            Some(Path::new("draft-ok.gguf"))
        );
        assert!(r3.memory.draft_model_bytes > 512 * MIB);
        assert_eq!(arg_value(&r3.args, "-ngld"), Some("999"));
    }

    #[test]
    fn reclaimable_vram_enables_hot_swap_fit() {
        let m = make_llama_8b();
        let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 1500)
            .query_gpu(0)
            .unwrap();
        let cfg = SolverConfig {
            target_context: 16384,
            min_context: 4096,
            strict_gpu: true,
            reclaimable_vram_bytes: 9000 * MIB,
            ..Default::default()
        };
        let res = solve(&m, None, &vram, &cfg);
        assert!(res.strict_gpu_satisfied);
        assert_eq!(res.ngl, 32);
        assert_eq!(res.memory.reclaimable_vram_bytes, 9000 * MIB);
        assert_eq!(res.memory.effective_free_vram_bytes, 10500 * MIB);
        assert!(res.memory.headroom_after_load_bytes >= 0);
    }

    #[test]
    fn partial_ngl_accounts_for_nonlinear_embd_and_output() {
        let mut m = make_llama_8b();
        // Make token_embd + output = 2000 MiB, each of 32 layers = 100 MiB.
        m.token_embd_bytes = 1000 * MIB;
        m.output_bytes = 1000 * MIB;
        for l in &mut m.layers {
            l.dense_bytes = 100 * MIB;
        }
        m.dense_layer_bytes = 32 * 100 * MIB;
        m.total_weights_bytes = 2000 * MIB + m.dense_layer_bytes;

        let vram = MockVramProvider::from_mb("RTX 2060", 6144, 3400)
            .query_gpu(0)
            .unwrap();
        let cfg = SolverConfig {
            target_context: 4096,
            min_context: 4096,
            strict_gpu: false,
            safety_margin_mb: 256,
            cuda_overhead_mb: 256,
            ..Default::default()
        };
        let res = solve(&m, None, &vram, &cfg);
        assert!(res.ngl < 10);
        // Must have reserved full 2000 MiB non-layer weights on GPU.
        assert_eq!(
            res.memory.weights_gpu_bytes,
            2000 * MIB + u64::from(res.ngl) * 100 * MIB
        );
    }

    #[test]
    fn explicit_min_context_is_not_silently_clamped_by_global_max_context() {
        let m = make_hybrid_moe();
        let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 11300)
            .query_gpu(0)
            .unwrap();
        let cfg = SolverConfig {
            target_context: 131072,
            min_context: 131072,
            max_context: 32768,
            strict_gpu: true,
            ..Default::default()
        };
        let (_, candidates) = build_context_candidates(&m, &cfg);
        assert_eq!(candidates, vec![131072]);
        // At 131072 ctx on 12 GB, MoE model can still fit via q4_0/q8_0 KV, but if min_context is
        // 1_048_576 on a 1M model, strict_gpu must NOT silently shrink it to 32768.
        let mut m1m = m.clone();
        m1m.context_length = 1_048_576;
        let cfg1m = SolverConfig {
            target_context: 1_048_576,
            min_context: 1_048_576,
            max_context: 32768,
            kv_cache_preferences: vec![KvCacheType::F16],
            strict_gpu: true,
            ..Default::default()
        };
        let res = solve(&m1m, None, &vram, &cfg1m);
        assert!(!res.strict_gpu_satisfied);
        assert_eq!(res.ctx_size, 1_048_576);
    }

    #[test]
    fn partial_layers_allocates_kv_cache_per_layer_instead_of_full_model() {
        let m = make_llama_8b();
        // 32 layers, each 135 MiB weights. At ctx=32768 f16, full KV cache is 4096 MiB (128 MiB/layer).
        // Free VRAM = 6144 MiB -> usable ~= 5000 MiB; fixed_non_layer (580) + full KV (4096) = 4676 MiB
        // (old code only left ~324 MiB -> at most 2 layers, or 0 layers at tighter VRAM).
        // With layer-wise KV (263 MiB per layer total), 6144 MiB fits far more layers on GPU!
        let vram = MockVramProvider::from_mb("RTX 2060", 6144, 5200)
            .query_gpu(0)
            .unwrap();
        let cfg = SolverConfig {
            target_context: 32768,
            min_context: 32768,
            kv_cache_preferences: vec![KvCacheType::F16],
            strict_gpu: false,
            safety_margin_mb: 256,
            cuda_overhead_mb: 256,
            ..Default::default()
        };
        let res = solve(&m, None, &vram, &cfg);
        assert!(matches!(
            res.strategy,
            OffloadStrategy::PartialLayers { .. }
        ));
        // Full KV alone (4096 MiB) + fixed (580 MiB) = 4676 MiB > usable (~4300 MiB),
        // so the old code gave ngl = 0. Layer-wise KV puts > 10 layers on GPU cleanly!
        assert!(
            res.ngl >= 10,
            "expected layer-wise KV to place >= 10 layers on GPU, got {}",
            res.ngl
        );
        assert!(res.ngl < 32);
        let expected_kv = u64::from(res.ngl) * 128 * MIB;
        assert_eq!(res.memory.kv_cache_bytes, expected_kv);
        assert!(res.memory.headroom_after_load_bytes >= 0);
    }

    #[test]
    fn moe_prefers_partial_moe_at_target_ctx_over_shrinking_ctx_for_all_gpu() {
        // Construct a compact MoE model where:
        // - At desired_ctx=32768, AllGpu does NOT fit even with q4_0 KV,
        // - At min_ctx=4096 q4_0 KV, AllGpu DOES fit (so the old loop order would shrink ctx),
        // - At desired_ctx=32768 f16 KV, PartialMoeOffload fits cleanly with most MoE layers on GPU.
        let layers = (0..16)
            .map(|i| LayerFootprint {
                index: i,
                dense_bytes: 75 * MIB,
                moe_expert_bytes: 400 * MIB,
                head_count_kv: 4,
                is_recurrent: false,
            })
            .collect();
        let m = GgufModelInfo {
            path: PathBuf::from("compact-moe.gguf"),
            shards: vec![PathBuf::from("compact-moe.gguf")],
            version: 3,
            architecture: "qwen3moe".into(),
            name: Some("Compact-MoE".into()),
            file_type: Some(15),
            block_count: 16,
            context_length: 65536,
            embedding_length: 2048,
            head_count: 16,
            head_count_kv_per_layer: vec![4; 16],
            key_length: 128,
            value_length: 128,
            sliding_window: None,
            expert_count: 64,
            expert_used_count: 4,
            nextn_predict_layers: 0,
            has_mtp: false,
            mtp_layer_indices: Vec::new(),
            mtp_bytes: 0,
            tokenizer_model: Some("gpt2".into()),
            vocab_size: Some(64000),
            ssm: None,
            tensor_count: 200,
            total_weights_bytes: 16 * 475 * MIB + 400 * MIB, // 8000 MiB total (1200 dense + 6400 MoE + 400 embd/out)
            token_embd_bytes: 200 * MIB,
            per_layer_embd_bytes: 0,
            output_bytes: 200 * MIB,
            dense_layer_bytes: 16 * 75 * MIB,
            moe_expert_bytes: 16 * 400 * MIB,
            moe_layer_bytes: (0..16).map(|i| (i, 400 * MIB)).collect(),
            other_bytes: 0,
            layers,
            file_size_bytes: 8000 * MIB,
            parse_time_us: 100,
        };
        // KV(32768, f16) = 1024 MiB, KV(32768, q4_0) = 288 MiB, KV(4096, q4_0) = 36 MiB.
        // Free = 9200 MiB, safety=384, cuda=320, compute~=256-280 -> usable ~= 8216-8240 MiB.
        // AllGpu @ 32k q4_0 = 8000 + 288 = 8288 > 8216 (fails!).
        // AllGpu @ 4k q4_0  = 8000 + 36  = 8036 <= 8240 (fits — old solver would shrink ctx here!).
        // PartialMoeOffload @ 32k f16 fits cleanly with ~13/16 MoE layers on GPU!
        let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 9200)
            .query_gpu(0)
            .unwrap();
        let cfg = SolverConfig {
            target_context: 32768,
            min_context: 4096,
            kv_cache_preferences: vec![KvCacheType::F16, KvCacheType::Q8_0, KvCacheType::Q4_0],
            strict_gpu: true,
            safety_margin_mb: 384,
            cuda_overhead_mb: 320,
            ..Default::default()
        };
        let res = solve(&m, None, &vram, &cfg);
        assert!(res.strict_gpu_satisfied);
        assert_eq!(
            res.ctx_size, 32768,
            "must preserve target_context instead of shrinking to min_ctx for AllGpu"
        );
        assert_eq!(res.kv_type_k, KvCacheType::F16);
        assert!(matches!(
            res.strategy,
            OffloadStrategy::PartialMoeOffload { gpu_moe_layers, total_moe_layers: 16 }
            if gpu_moe_layers > 0 && gpu_moe_layers < 16
        ));
        assert!(res.memory.headroom_after_load_bytes >= 0);
    }

    #[test]
    fn partial_layers_cli_ngl_adds_output_layer_offset_when_nonzero() {
        let m = make_llama_8b();
        let cfg = SolverConfig {
            target_context: 4096,
            min_context: 4096,
            strict_gpu: false,
            safety_margin_mb: 256,
            cuda_overhead_mb: 256,
            ..Default::default()
        };

        // Case 1: fit_ngl > 0 -> report/plan keep fit_ngl, CLI flag emits fit_ngl + 1.
        let vram_partial = MockVramProvider::from_mb("RTX 2060", 6144, 3000)
            .query_gpu(0)
            .unwrap();
        let res_partial = solve(&m, None, &vram_partial, &cfg);
        assert!(matches!(
            res_partial.strategy,
            OffloadStrategy::PartialLayers { gpu_layers, total_layers: 32 } if gpu_layers == res_partial.ngl && gpu_layers > 0
        ));
        let expected_cli_ngl = (res_partial.ngl + 1).to_string();
        assert_eq!(
            arg_value(&res_partial.args, "-ngl"),
            Some(expected_cli_ngl.as_str())
        );

        // Case 2: fit_ngl == 0 -> report/plan and CLI flag both remain 0.
        let vram_tiny = MockVramProvider::from_mb("Tiny GPU", 1024, 512)
            .query_gpu(0)
            .unwrap();
        let res_zero = solve(&m, None, &vram_tiny, &cfg);
        assert_eq!(
            res_zero.strategy,
            OffloadStrategy::PartialLayers {
                gpu_layers: 0,
                total_layers: 32,
            }
        );
        assert_eq!(res_zero.ngl, 0);
        assert_eq!(arg_value(&res_zero.args, "-ngl"), Some("0"));
    }
}
