//! VRAM budget solver for `llama-server` on 6–12 GB NVIDIA GPUs.
//!
//! Computes exact `ggml` KV-cache block footprints (`f16`, `q8_0`, `q4_0`),
//! recurrent/SSM state reservation, CUDA + compute scratch buffer overhead,
//! optional draft model budget, and MoE/per-layer-embedding CPU offload (`-ot`).

use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::config::{FlashAttnMode, KvCacheType, SolverConfig};
use crate::gguf::GgufModelInfo;
use crate::vram::VramInfo;

pub const MIB: u64 = 1024 * 1024;
/// Passed as `-ngl` when MoE tensor overrides (`-ot`) keep routed experts on CPU so all
/// attention, norm, shared-expert, and output layers stay pinned on GPU.
pub const MOE_FULL_GPU_NGL: u32 = 999;

const CONTEXT_CANDIDATES: &[u32] = &[
    131072, 98304, 65536, 49152, 32768, 24576, 16384, 12288, 8192, 6144, 4096, 2048,
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum OffloadStrategy {
    AllGpu,
    MoeExpertsCpu,
    MoeAndPerLayerEmbdCpu,
    PartialLayers { gpu_layers: u32, total_layers: u32 },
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
    pub strategy: OffloadStrategy,
    pub strict_gpu_satisfied: bool,
    pub memory: MemoryBreakdown,
    pub warnings: Vec<String>,
    pub args: Vec<String>,
}

/// Exact KV cache size in bytes using `ggml` block sizing per non-recurrent layer.
pub fn kv_cache_bytes(
    model: &GgufModelInfo,
    kv_type: KvCacheType,
    ctx_size: u32,
    parallel: u32,
) -> u64 {
    let mut bytes_per_token = 0u64;
    for layer in &model.layers {
        if layer.is_recurrent || layer.head_count_kv == 0 {
            continue;
        }
        let k_elems = u64::from(layer.head_count_kv).saturating_mul(u64::from(model.key_length));
        let v_elems = u64::from(layer.head_count_kv).saturating_mul(u64::from(model.value_length));
        bytes_per_token = bytes_per_token
            .saturating_add(kv_type.bytes_for_elements(k_elems))
            .saturating_add(kv_type.bytes_for_elements(v_elems));
    }
    bytes_per_token
        .saturating_mul(u64::from(ctx_size))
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
    draft
        .total_weights_bytes
        .saturating_add(kv_cache_bytes(draft, kv_type, ctx_size, parallel))
        .saturating_add(recurrent_state_bytes(draft, parallel))
        .saturating_add(64 * MIB)
}

struct WeightStrategy {
    kind: OffloadStrategy,
    weights_gpu_bytes: u64,
    weights_cpu_bytes: u64,
    override_tensors: Vec<String>,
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

fn build_weight_strategies(model: &GgufModelInfo, cfg: &SolverConfig) -> Vec<WeightStrategy> {
    let mut strategies = vec![WeightStrategy {
        kind: OffloadStrategy::AllGpu,
        weights_gpu_bytes: model.total_weights_bytes,
        weights_cpu_bytes: 0,
        override_tensors: Vec::new(),
    }];

    if model.is_moe() && cfg.allow_moe_cpu_offload && model.moe_expert_bytes > 0 {
        let gpu_after_moe = model.total_weights_bytes.saturating_sub(model.moe_expert_bytes);
        strategies.push(WeightStrategy {
            kind: OffloadStrategy::MoeExpertsCpu,
            weights_gpu_bytes: gpu_after_moe,
            weights_cpu_bytes: model.moe_expert_bytes,
            override_tensors: vec![r"\.ffn_.*_exps\.weight$=CPU".to_string()],
        });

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
        (FlashAttnMode::On, forced_for_quant || configured == FlashAttnMode::Off)
    } else {
        (FlashAttnMode::On, false)
    }
}

/// Solves for the best GPU launch configuration without spilling into Windows WDDM swap.
pub fn solve(
    model: &GgufModelInfo,
    draft: Option<&GgufModelInfo>,
    vram: &VramInfo,
    cfg: &SolverConfig,
) -> SolveResult {
    let mut warnings = Vec::new();
    let parallel = cfg.parallel.max(1);
    let total_layers = model.block_count;
    let safety_margin_bytes = cfg.safety_margin_mb.saturating_mul(MIB);
    let cuda_overhead_bytes = cfg.cuda_overhead_mb.saturating_mul(MIB);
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

    let mut forced_fa_warning = false;
    let mut chosen: Option<ChosenPlan> = None;

    // Try full-GPU layer placement strategies first (AllGpu -> MoeExpertsCpu -> MoeAndPerLayerEmbdCpu).
    'outer: for strat in &strategies {
        for &ctx in &ctx_candidates {
            for &kv in &kv_prefs {
                let (fa, forced) = enforce_flash_attn_invariant(kv, kv, cfg.flash_attn);
                let compute_bytes =
                    estimate_compute_buffer_bytes(model, ctx, cfg.ubatch_size, parallel, fa);
                let draft_bytes = validated_draft
                    .map(|d| estimate_draft_model_bytes(d, kv, ctx, parallel))
                    .unwrap_or(0);
                let usable = effective_free_vram_bytes
                    .saturating_sub(safety_margin_bytes)
                    .saturating_sub(cuda_overhead_bytes)
                    .saturating_sub(compute_bytes)
                    .saturating_sub(draft_bytes);
                let kv_b = kv_cache_bytes(model, kv, ctx, parallel);
                let needed = strat
                    .weights_gpu_bytes
                    .saturating_add(kv_b)
                    .saturating_add(rec_bytes);

                if needed <= usable {
                    forced_fa_warning = forced;
                    let ngl = if strat.override_tensors.is_empty() {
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
                        weights_gpu_bytes: strat.weights_gpu_bytes,
                        weights_cpu_bytes: strat.weights_cpu_bytes,
                        compute_buffer_bytes: compute_bytes,
                        draft_model_bytes: draft_bytes,
                        override_tensors: strat.override_tensors.clone(),
                        strict_gpu_satisfied: true,
                    });
                    break 'outer;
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
            .map(|d| estimate_draft_model_bytes(d, fallback_kv, fallback_ctx, parallel))
            .unwrap_or(0);
        let usable = effective_free_vram_bytes
            .saturating_sub(safety_margin_bytes)
            .saturating_sub(cuda_overhead_bytes)
            .saturating_sub(compute_bytes)
            .saturating_sub(draft_bytes);
        let kv_b = kv_cache_bytes(model, fallback_kv, fallback_ctx, parallel);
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
        if fixed_non_layer.saturating_add(kv_b).saturating_add(rec_bytes) <= usable {
            for layer in &model.layers {
                let lb = if moe_on_cpu {
                    layer.dense_bytes
                } else {
                    layer.dense_bytes.saturating_add(layer.moe_expert_bytes)
                };
                let next_total = fixed_non_layer
                    .saturating_add(gpu_layer_bytes)
                    .saturating_add(lb)
                    .saturating_add(kv_b)
                    .saturating_add(rec_bytes);
                if next_total <= usable {
                    gpu_layer_bytes = gpu_layer_bytes.saturating_add(lb);
                    fit_ngl = fit_ngl.saturating_add(1);
                } else {
                    break;
                }
            }
        }

        let weights_gpu = fixed_non_layer.saturating_add(gpu_layer_bytes);
        let weights_cpu = model.total_weights_bytes.saturating_sub(weights_gpu);

        if cfg.strict_gpu {
            warnings.push(format!(
                "strict_gpu could not fit all {total_layers} layers in VRAM even at ctx={fallback_ctx} ({}); \
                 falling back to safest -ngl {fit_ngl} to prevent WDDM swap",
                fallback_kv.as_cli_value()
            ));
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
            compute_buffer_bytes: compute_bytes,
            draft_model_bytes: draft_bytes,
            override_tensors: base_strat.override_tensors.clone(),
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
    if matches!(plan.strategy, OffloadStrategy::MoeExpertsCpu) {
        warnings.push(
            "MoE routed experts offloaded to CPU RAM via -ot; attention/norms/KV stay on GPU (-ngl 999)".into(),
        );
    } else if matches!(plan.strategy, OffloadStrategy::MoeAndPerLayerEmbdCpu) {
        warnings.push(
            "MoE routed experts and per_layer_token_embd offloaded to CPU RAM via -ot; attention/norms/KV stay on GPU (-ngl 999)"
                .into(),
        );
    }

    let kv_b = kv_cache_bytes(model, plan.kv_type, plan.ctx_size, parallel);
    let usable_for_model = effective_free_vram_bytes
        .saturating_sub(safety_margin_bytes)
        .saturating_sub(cuda_overhead_bytes)
        .saturating_sub(plan.compute_buffer_bytes)
        .saturating_sub(plan.draft_model_bytes);
    let total_projected = plan
        .weights_gpu_bytes
        .saturating_add(kv_b)
        .saturating_add(rec_bytes)
        .saturating_add(plan.compute_buffer_bytes)
        .saturating_add(plan.draft_model_bytes)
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
    let draft_ngl = validated_draft.map(|d| d.block_count);

    // Final invariant: quantized V-cache must never be emitted without Flash Attention enabled.
    let (final_fa, _) = enforce_flash_attn_invariant(plan.kv_type, plan.kv_type, plan.flash_attn);
    debug_assert!(
        !(plan.kv_type.requires_flash_attn() && final_fa != FlashAttnMode::On),
        "quantized KV cache requires -fa on"
    );

    let mut args = vec![
        "-m".to_string(),
        model.path.to_string_lossy().into_owned(),
        "-c".to_string(),
        plan.ctx_size.to_string(),
        "-ngl".to_string(),
        plan.ngl.to_string(),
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
    if !plan.override_tensors.is_empty() {
        args.push("-ot".to_string());
        args.push(plan.override_tensors.join(","));
    }
    if let (Some(dp), Some(dn)) = (&draft_path, draft_ngl) {
        args.push("-md".to_string());
        args.push(dp.to_string_lossy().into_owned());
        args.push("-ngld".to_string());
        args.push(dn.to_string());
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
        strategy: plan.strategy,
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
            usable_for_model_bytes: usable_for_model,
            weights_gpu_bytes: plan.weights_gpu_bytes,
            weights_cpu_bytes: plan.weights_cpu_bytes,
            kv_cache_bytes: kv_b,
            recurrent_state_bytes: rec_bytes,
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
            total_weights_bytes: 40 * 300 * MIB + 11000 * MIB + 500 * MIB,
            token_embd_bytes: 250 * MIB,
            per_layer_embd_bytes: 11000 * MIB,
            output_bytes: 250 * MIB,
            dense_layer_bytes: 40 * 40 * MIB,
            moe_expert_bytes: 40 * 260 * MIB,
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

        // Non-expert + non-PLE weights = 1600 + 500 = 2100 MiB -> fits easily on 12 GB GPU!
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
        assert_eq!(res.strategy, OffloadStrategy::MoeAndPerLayerEmbdCpu);
        assert_eq!(res.ngl, MOE_FULL_GPU_NGL);
        assert!(res.override_tensors.iter().any(|s| s.contains("_exps")));
        assert!(res.override_tensors.iter().any(|s| s.contains("per_layer_token_embd")));
        // KV cache only for 10 full-attn layers (2 * 256 * 2 = 1024 elems/layer/tok * 10 = 10240 f16 elems = 20480 B/tok -> 640 MiB at 32k)
        assert_eq!(kv_cache_bytes(&m, KvCacheType::F16, 32768, 1), 640 * MIB);
        assert!(res.memory.headroom_after_load_bytes >= 0);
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
        assert!(matches!(res.strategy, OffloadStrategy::PartialLayers { .. }));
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
        assert!(r1.warnings.iter().any(|w| w.contains("vocab_size mismatch")));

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
        assert_eq!(arg_value(&r3.args, "-ngld"), Some("8"));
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
}
