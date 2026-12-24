//! Deterministic normalized feature extraction for [`crate::performance::PerformanceModel`].

use serde::{Deserialize, Serialize};

use crate::config::KvCacheType;
use crate::gguf::GgufModelInfo;
use crate::hardware::HardwareProfile;
use crate::solver::{SolveResult, MIB};
use crate::tuner::tier_policy::detect_windows_wddm;
use crate::tuner::types::TuningConfig;

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Compact feature vector describing hardware, model, and launch configuration.
/// All fields are `f64` for deterministic serialization and pure-Rust math.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerfFeatures {
    pub total_vram_gb: f64,
    pub total_ram_gb: f64,
    pub logical_cores: f64,
    pub is_windows_wddm: f64,
    pub model_size_gb_log: f64,
    pub is_moe: f64,
    pub ctx_log2: f64,
    pub gpu_offload_ratio: f64,
    pub vram_utilization_ratio: f64,
    pub ram_offload_ratio: f64,
    pub is_hybrid_moe: f64,
    pub is_dynamic_moe: f64,
    pub kv_bits_norm: f64,
    pub flash_attn: f64,
    pub batch_log2_norm: f64,
    pub threads_ratio: f64,
    pub enable_mtp: f64,
}

impl PerfFeatures {
    /// Extracts deterministic features from live hardware, model metadata, tuning, and solver plan.
    pub fn extract(
        hw: &HardwareProfile,
        model: &GgufModelInfo,
        model_file_size_bytes: u64,
        tuning: &TuningConfig,
        plan: &SolveResult,
    ) -> Self {
        let total_vram_bytes = hw.selected_gpu().map(|g| g.total_bytes).unwrap_or(0);
        let total_ram_bytes = hw.memory.total_ram_bytes;
        let effective_size_bytes = if model_file_size_bytes > 0 {
            model_file_size_bytes
        } else {
            model.total_weights_bytes
        };
        let gpu_offload_ratio = compute_gpu_offload_ratio(model, tuning, plan);

        Self::from_raw(
            total_vram_bytes as f64 / GIB,
            total_ram_bytes as f64 / GIB,
            f64::from(hw.cpu.logical_cores.max(1)),
            if detect_windows_wddm() { 1.0 } else { 0.0 },
            effective_size_bytes as f64 / GIB,
            model.is_moe(),
            tuning.context_size,
            gpu_offload_ratio,
            plan.memory.total_projected_bytes as f64 / MIB as f64,
            total_vram_bytes as f64 / MIB as f64,
            plan.host_offload_bytes as f64 / MIB as f64,
            total_ram_bytes as f64 / MIB as f64,
            tuning,
        )
    }

    /// Lower-level constructor shared by live extraction and `v1 -> v2` history reconstruction.
    #[allow(clippy::too_many_arguments)]
    pub fn from_raw(
        total_vram_gb: f64,
        total_ram_gb: f64,
        logical_cores: f64,
        is_windows_wddm: f64,
        model_size_gb: f64,
        is_moe: bool,
        ctx_size: u32,
        gpu_offload_ratio: f64,
        predicted_vram_mb: f64,
        total_vram_mb: f64,
        ram_offload_mb: f64,
        total_ram_mb: f64,
        tuning: &TuningConfig,
    ) -> Self {
        let safe_cores = logical_cores.max(1.0);
        let safe_vram_mb = total_vram_mb.max(0.0);
        let safe_ram_mb = total_ram_mb.max(0.0);

        let vram_utilization_ratio = if safe_vram_mb > 0.0 {
            (predicted_vram_mb.max(0.0) / safe_vram_mb).clamp(0.0, 2.0)
        } else {
            0.0
        };
        let ram_offload_ratio = if safe_ram_mb > 0.0 {
            (ram_offload_mb.max(0.0) / safe_ram_mb).clamp(0.0, 4.0)
        } else {
            0.0
        };

        let is_hybrid_moe = matches!(
            tuning.moe_strategy,
            Some(crate::config::MoeStrategy::Hybrid)
        );
        let is_dynamic_moe = matches!(
            tuning.moe_strategy,
            Some(crate::config::MoeStrategy::DynamicCache)
        );

        let kv_bits_norm = 0.5 * (kv_norm(tuning.kv_cache_k) + kv_norm(tuning.kv_cache_v));
        let batch_log2_norm = (f64::from(tuning.batch_size.max(1)).log2() / 12.0).clamp(0.0, 1.5);
        let threads_ratio = (f64::from(tuning.threads_gen.max(1)) / safe_cores).clamp(0.0, 2.0);

        Self {
            total_vram_gb: total_vram_gb.max(0.0),
            total_ram_gb: total_ram_gb.max(0.0),
            logical_cores: safe_cores,
            is_windows_wddm: if is_windows_wddm >= 0.5 { 1.0 } else { 0.0 },
            model_size_gb_log: (model_size_gb.max(0.0) + 1.0).ln(),
            is_moe: if is_moe { 1.0 } else { 0.0 },
            ctx_log2: f64::from(ctx_size.max(1)).log2(),
            gpu_offload_ratio: gpu_offload_ratio.clamp(0.0, 1.0),
            vram_utilization_ratio,
            ram_offload_ratio,
            is_hybrid_moe: if is_hybrid_moe { 1.0 } else { 0.0 },
            is_dynamic_moe: if is_dynamic_moe { 1.0 } else { 0.0 },
            kv_bits_norm,
            flash_attn: if tuning.flash_attention { 1.0 } else { 0.0 },
            batch_log2_norm,
            threads_ratio,
            enable_mtp: if tuning.enable_mtp { 1.0 } else { 0.0 },
        }
    }

    /// Compact normalized 13-element feature slice for Ridge regression.
    /// Includes `is_dynamic_moe`, `flash_attn`, and `enable_mtp` signals.
    pub fn to_regression_vec(&self) -> [f64; 13] {
        [
            (self.total_vram_gb / 24.0).clamp(0.0, 4.0),
            (self.model_size_gb_log / 4.0).clamp(0.0, 2.0),
            (self.ctx_log2 / 17.0).clamp(0.0, 1.5),
            self.gpu_offload_ratio.clamp(0.0, 1.0),
            self.vram_utilization_ratio.clamp(0.0, 2.0),
            self.ram_offload_ratio.clamp(0.0, 4.0),
            self.is_hybrid_moe.clamp(0.0, 1.0),
            self.is_dynamic_moe.clamp(0.0, 1.0),
            self.kv_bits_norm.clamp(0.0, 1.0),
            self.flash_attn.clamp(0.0, 1.0),
            self.batch_log2_norm.clamp(0.0, 1.5),
            self.threads_ratio.clamp(0.0, 2.0),
            self.enable_mtp.clamp(0.0, 1.0),
        ]
    }
}

/// Computes normalized KV precision (`q4_0=0.25`, `q8_0=0.5`, `f16=1.0`).
pub fn kv_norm(kv: KvCacheType) -> f64 {
    match kv {
        KvCacheType::Q4_0 => 0.25,
        KvCacheType::Q8_0 => 0.5,
        KvCacheType::F16 => 1.0,
    }
}

/// Estimates the fraction (`0.0..=1.0`) of model layers/experts placed on GPU.
pub fn compute_gpu_offload_ratio(
    model: &GgufModelInfo,
    tuning: &TuningConfig,
    plan: &SolveResult,
) -> f64 {
    if model.is_moe() && plan.total_moe_layers > 0 {
        let total = f64::from(plan.total_moe_layers);
        let static_ratio =
            (f64::from(plan.gpu_moe_layers.min(plan.total_moe_layers)) / total).clamp(0.0, 1.0);
        if let Some(cache_mib) = tuning.moe_cache_mib.or(plan.moe_cache_mib) {
            let total_moe_mib = model.moe_expert_bytes as f64 / MIB as f64;
            if total_moe_mib > 0.0 {
                let cache_ratio = (cache_mib as f64 / total_moe_mib).clamp(0.0, 1.0);
                return (static_ratio + cache_ratio).clamp(0.0, 1.0);
            }
        }
        return static_ratio;
    }

    if plan.total_layers > 0 {
        let layers_on_gpu = plan.ngl.min(plan.total_layers);
        return (f64::from(layers_on_gpu) / f64::from(plan.total_layers)).clamp(0.0, 1.0);
    }

    if model.total_weights_bytes > 0 {
        return (plan.memory.weights_gpu_bytes as f64 / model.total_weights_bytes as f64)
            .clamp(0.0, 1.0);
    }

    1.0
}
