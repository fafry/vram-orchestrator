//! VRAM tier-aware tuning policies for 4–12 GB (and 16+ GB / CPU-only) GPUs.
//!
//! Encapsulates batch-size candidates, WDDM headroom reserves, PCIe offload boundary windows,
//! MoE cache capping, and host-RAM swap pressure warnings without any external dependencies.

use serde::{Deserialize, Serialize};

use crate::hardware::VramTier;

/// Returns `true` when running on Windows where WDDM manages GPU memory paging.
pub const fn detect_windows_wddm() -> bool {
    cfg!(windows)
}

/// Host RAM threshold (MiB) at or below which aggressive `mmap` offload risks swap thrashing.
pub const LOW_HOST_RAM_THRESHOLD_MB: u64 = 17_000;
/// Fraction of available RAM above which offload on low-RAM hosts is flagged as high swap pressure.
pub const LOW_HOST_RAM_OFFLOAD_FACTOR: f64 = 1.15;

/// Tier-specific search-space and safety policy used by both `solver.rs` and `AutoTuner`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TierTuningPolicy {
    pub tier: VramTier,
    pub is_windows_wddm: bool,
    pub total_ram_mb: u64,
    /// Candidate `-b` batch sizes explored during Phase 2.
    pub batch_candidates: Vec<u32>,
    /// Minimum VRAM reserve (MiB) left free relative to physical VRAM for WDDM stability.
    pub wddm_headroom_mb: u64,
    /// Maximum recommended VRAM utilization ratio (`0.0..=1.0`) before WDDM cliff risk spikes.
    pub max_safe_vram_ratio: f64,
    /// Relative `ngl` offsets probed for Dense `PartialLayers` around `fit_ngl`.
    /// Positive offsets are only attempted when VRAM headroom exceeds `safety_margin_mb`.
    pub dense_ngl_offsets: Vec<i32>,
    /// Relative `gpu_moe_layers` offsets probed for MoE models around baseline.
    pub moe_layer_offsets: Vec<i32>,
    /// If `Some(ratio)` and GPU layer ratio is `< ratio`, probe `ngl = 0` (CPU-only) to test
    /// whether PCIe offload overhead is slower than pure CPU inference.
    pub cpu_only_fallback_ratio: Option<f64>,
    /// Prioritize testing `q4_0/q4_0` KV cache before other Phase 1 candidates.
    pub prioritize_q4_kv: bool,
    /// Compare `q8_0` vs `q4_0` KV on MoE models even when `q4_0` does not free an extra MoE layer.
    pub compare_moekv_q8_vs_q4: bool,
    /// Focus search on `AllGpu`, `f16/q8_0` KV, and MTP speculative decoding.
    pub focus_mtp_and_all_gpu: bool,
}

impl TierTuningPolicy {
    /// Builds the recommended [`TierTuningPolicy`] for a GPU tier, OS driver model, and host RAM.
    pub fn for_tier(tier: VramTier, is_windows_wddm: bool, total_ram_mb: u64) -> Self {
        match tier {
            VramTier::CpuOnly => Self {
                tier,
                is_windows_wddm,
                total_ram_mb,
                batch_candidates: vec![256, 512],
                wddm_headroom_mb: 0,
                max_safe_vram_ratio: 0.0,
                dense_ngl_offsets: Vec::new(),
                moe_layer_offsets: Vec::new(),
                cpu_only_fallback_ratio: None,
                prioritize_q4_kv: false,
                compare_moekv_q8_vs_q4: false,
                focus_mtp_and_all_gpu: false,
            },
            VramTier::Entry4Gb => Self {
                tier,
                is_windows_wddm,
                total_ram_mb,
                batch_candidates: vec![128, 256],
                wddm_headroom_mb: 384,
                max_safe_vram_ratio: 0.90,
                dense_ngl_offsets: vec![-1, -2, -4],
                moe_layer_offsets: vec![-1, -2],
                cpu_only_fallback_ratio: Some(0.20),
                prioritize_q4_kv: true,
                compare_moekv_q8_vs_q4: true,
                focus_mtp_and_all_gpu: false,
            },
            VramTier::Budget6To8Gb => Self {
                tier,
                is_windows_wddm,
                total_ram_mb,
                batch_candidates: vec![256, 512],
                wddm_headroom_mb: 512,
                max_safe_vram_ratio: 0.91,
                dense_ngl_offsets: vec![-3, -1, 1],
                moe_layer_offsets: vec![-1, -2],
                cpu_only_fallback_ratio: Some(0.15),
                prioritize_q4_kv: false,
                compare_moekv_q8_vs_q4: true,
                focus_mtp_and_all_gpu: false,
            },
            VramTier::MidRange10To12Gb => Self {
                tier,
                is_windows_wddm,
                total_ram_mb,
                batch_candidates: vec![256, 512, 1024],
                wddm_headroom_mb: if is_windows_wddm { 448 } else { 256 },
                max_safe_vram_ratio: 0.94,
                dense_ngl_offsets: vec![-2, -1, 1],
                moe_layer_offsets: vec![-1, -2],
                cpu_only_fallback_ratio: None,
                prioritize_q4_kv: false,
                compare_moekv_q8_vs_q4: false,
                focus_mtp_and_all_gpu: false,
            },
            VramTier::HighEnd16PlusGb => Self {
                tier,
                is_windows_wddm,
                total_ram_mb,
                batch_candidates: vec![512, 1024, 2048],
                wddm_headroom_mb: 384,
                max_safe_vram_ratio: 0.95,
                dense_ngl_offsets: vec![-1, 1],
                moe_layer_offsets: vec![-1],
                cpu_only_fallback_ratio: None,
                prioritize_q4_kv: false,
                compare_moekv_q8_vs_q4: false,
                focus_mtp_and_all_gpu: true,
            },
        }
    }

    /// Flags candidates with high `mmap` swap risk on hosts with `<= 16 GiB` RAM.
    pub fn is_high_ram_pressure(&self, ram_offload_mb: f64, free_ram_mb: f64) -> bool {
        if self.total_ram_mb > LOW_HOST_RAM_THRESHOLD_MB {
            return false;
        }
        ram_offload_mb > free_ram_mb.max(0.0) * LOW_HOST_RAM_OFFLOAD_FACTOR
    }

    /// Computes the maximum `moe_cache_mib` that preserves at least `wddm_headroom_mb`
    /// of physical VRAM (rounded down to `granularity_mib`).
    pub fn max_moe_cache_mib_for_physical_vram(
        &self,
        total_vram_mb: u64,
        fixed_gpu_mb: u64,
        staging_mb: u64,
        granularity_mib: u64,
    ) -> u64 {
        if total_vram_mb == 0 {
            return 0;
        }
        let budget_mb = total_vram_mb
            .saturating_sub(self.wddm_headroom_mb)
            .saturating_sub(fixed_gpu_mb)
            .saturating_sub(staging_mb);
        let step = granularity_mib.max(1);
        (budget_mb / step) * step
    }

    /// Returns `true` when `gpu_layers / total_layers` falls below the tier's CPU-only probe threshold.
    pub fn should_probe_cpu_only(&self, gpu_layers: u32, total_layers: u32) -> bool {
        let Some(thresh) = self.cpu_only_fallback_ratio else {
            return false;
        };
        if total_layers == 0 || gpu_layers == 0 {
            return false;
        }
        (f64::from(gpu_layers) / f64::from(total_layers)) < thresh
    }
}
