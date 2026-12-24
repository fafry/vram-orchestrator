//! Weighted similarity metrics across hardware, model, and config plus historical OOM risk.

use crate::benchmark::BenchmarkFailure;
use crate::hardware::VramTier;
use crate::performance::features::PerfFeatures;
use crate::storage::StoredBenchmarkEntry;

/// Query descriptor matched against stored benchmark history entries.
#[derive(Debug, Clone)]
pub struct QueryContext<'a> {
    pub hardware_fingerprint: &'a str,
    pub gpu_name: &'a str,
    pub vram_tier: VramTier,
    pub total_vram_mb: f64,
    pub total_ram_mb: f64,
    pub logical_cores: u32,
    pub is_windows_wddm: bool,
    pub model_id: &'a str,
    pub model_fingerprint: &'a str,
    pub is_moe: bool,
    pub model_size_gb: f64,
    pub total_layers: u32,
    pub total_moe_layers: u32,
    pub predicted_vram_mb: f64,
    pub features: &'a PerfFeatures,
}

/// Infers a stored entry's [`VramTier`] from explicit metadata or common GPU naming heuristics.
pub fn infer_entry_vram_tier(entry: &StoredBenchmarkEntry) -> VramTier {
    if let Some(tier) = entry.vram_tier {
        return tier;
    }
    if let Some(vram_mb) = entry.total_vram_mb {
        if vram_mb > 0.0 {
            return VramTier::from_vram_mb(vram_mb.round() as u64);
        }
    }
    infer_tier_from_gpu_name(&entry.key.gpu_name)
}

fn infer_tier_from_gpu_name(name: &str) -> VramTier {
    let n = name.to_ascii_lowercase();
    if n.contains("cpu") || n.trim().is_empty() || n == "none" {
        return VramTier::CpuOnly;
    }
    if n.contains("4090")
        || n.contains("3090")
        || n.contains("5090")
        || n.contains("5080")
        || n.contains("4080")
        || n.contains("4070 ti super")
        || (n.contains("4060 ti") && (n.contains("16gb") || n.contains("16 gb")))
        || n.contains("a100")
        || n.contains("h100")
        || n.contains("a40")
        || n.contains("a5000")
        || n.contains("a6000")
        || n.contains("l40")
    {
        return VramTier::HighEnd16PlusGb;
    }
    if n.contains("3080 ti")
        || n.contains("3080")
        || n.contains("3060 12")
        || n.contains("4070")
        || n.contains("3060 ti") && n.contains("12")
    {
        return VramTier::MidRange10To12Gb;
    }
    if n.contains("1650") || n.contains("1050 ti") || n.contains("3050 4") || n.contains("4 gb") {
        return VramTier::Entry4Gb;
    }
    if n.contains("4060")
        || n.contains("3050")
        || n.contains("3060")
        || n.contains("2060")
        || n.contains("1660")
        || n.contains("1060")
        || n.contains("2070")
        || n.contains("2080")
        || n.contains("3070")
    {
        return VramTier::Budget6To8Gb;
    }
    VramTier::MidRange10To12Gb
}

/// Hardware similarity in `[0.10, 1.0]`.
pub fn hardware_similarity(q: &QueryContext<'_>, entry: &StoredBenchmarkEntry) -> f64 {
    if !q.hardware_fingerprint.is_empty()
        && entry.key.hardware_fingerprint == q.hardware_fingerprint
    {
        return 1.0;
    }

    let s_tier = infer_entry_vram_tier(entry);
    let tier_diff = (q.vram_tier.ordinal() - s_tier.ordinal()).abs();
    if tier_diff == 0 {
        let mut score = 0.78f64;
        if let Some(s_vram) = entry.total_vram_mb {
            if q.total_vram_mb > 0.0 && s_vram > 0.0 {
                let ratio = (q.total_vram_mb.min(s_vram)) / (q.total_vram_mb.max(s_vram));
                score = 0.60 + 0.25 * ratio;
            }
        }
        if let Some(s_ram) = entry.total_ram_mb {
            if q.total_ram_mb > 0.0 && s_ram > 0.0 {
                let ratio = (q.total_ram_mb.min(s_ram)) / (q.total_ram_mb.max(s_ram));
                score *= 0.85 + 0.15 * ratio;
            }
        }
        if let Some(s_cores) = entry.logical_cores {
            if q.logical_cores > 0 && s_cores > 0 {
                let ratio = f64::from(q.logical_cores.min(s_cores))
                    / f64::from(q.logical_cores.max(s_cores));
                score *= 0.90 + 0.10 * ratio;
            }
        }
        return score.clamp(0.60, 0.85);
    }

    if tier_diff == 1 {
        let mut score = 0.38f64;
        if let Some(s_vram) = entry.total_vram_mb {
            if q.total_vram_mb > 0.0 && s_vram > 0.0 {
                let ratio = (q.total_vram_mb.min(s_vram)) / (q.total_vram_mb.max(s_vram));
                score = 0.25 + 0.20 * ratio;
            }
        }
        return score.clamp(0.25, 0.45);
    }

    0.10
}

/// Model similarity in `[0.15, 1.0]`.
pub fn model_similarity(q: &QueryContext<'_>, entry: &StoredBenchmarkEntry) -> f64 {
    if !q.model_fingerprint.is_empty() && entry.key.model_fingerprint == q.model_fingerprint {
        return 1.0;
    }

    let entry_is_moe = entry
        .features
        .as_ref()
        .map(|f| f.is_moe >= 0.5)
        .unwrap_or_else(|| {
            entry.tuning.moe_strategy.is_some() || entry.tuning.gpu_moe_layers.is_some()
        });

    if entry_is_moe != q.is_moe {
        return 0.15;
    }

    // Same Dense/MoE class: compare model size if available.
    if let Some(ref f) = entry.features {
        let s_size_gb = (f.model_size_gb_log.exp() - 1.0).max(0.0);
        if q.model_size_gb > 0.0 && s_size_gb > 0.0 {
            let ratio = q.model_size_gb.min(s_size_gb) / q.model_size_gb.max(s_size_gb);
            return (0.55 + 0.25 * ratio).clamp(0.55, 0.80);
        }
    }

    if entry.key.model_id.eq_ignore_ascii_case(q.model_id) {
        return 0.78;
    }

    0.62
}

/// Exponential RBF config similarity in `(0.0, 1.0]` over weighted [`PerfFeatures`] distance.
pub fn config_similarity(q: &PerfFeatures, s: &PerfFeatures) -> f64 {
    let diffs = [
        (4.0, q.gpu_offload_ratio - s.gpu_offload_ratio),
        (3.0, q.is_hybrid_moe - s.is_hybrid_moe),
        (3.0, q.is_dynamic_moe - s.is_dynamic_moe),
        (2.5, q.vram_utilization_ratio - s.vram_utilization_ratio),
        (2.0, (q.ctx_log2 - s.ctx_log2) / 4.0),
        (1.2, q.kv_bits_norm - s.kv_bits_norm),
        (1.0, q.batch_log2_norm - s.batch_log2_norm),
        (1.0, q.threads_ratio - s.threads_ratio),
        (1.0, q.enable_mtp - s.enable_mtp),
        (0.8, q.flash_attn - s.flash_attn),
        (0.8, (q.ram_offload_ratio - s.ram_offload_ratio) / 2.0),
    ];

    let mut dist_sq = 0.0f64;
    for (w, d) in diffs {
        dist_sq += w * d * d;
    }
    let sigma = 0.85f64;
    (-dist_sq / sigma).exp().clamp(0.0, 1.0)
}

/// Reconstructs [`PerfFeatures`] for a stored benchmark entry (supports legacy `v1` records).
pub fn resolve_entry_features(entry: &StoredBenchmarkEntry, q: &QueryContext<'_>) -> PerfFeatures {
    if let Some(ref f) = entry.features {
        return f.clone();
    }

    let same_hw = !q.hardware_fingerprint.is_empty()
        && entry.key.hardware_fingerprint == q.hardware_fingerprint;
    let same_model =
        !q.model_fingerprint.is_empty() && entry.key.model_fingerprint == q.model_fingerprint;

    let total_vram_mb = entry.total_vram_mb.unwrap_or_else(|| {
        if same_hw {
            q.total_vram_mb
        } else {
            default_tier_vram_mb(infer_entry_vram_tier(entry))
        }
    });
    let total_ram_mb =
        entry
            .total_ram_mb
            .unwrap_or(if same_hw { q.total_ram_mb } else { 16_384.0 });
    let logical_cores = entry
        .logical_cores
        .unwrap_or(if same_hw { q.logical_cores } else { 8 });
    let is_wddm = entry.is_windows_wddm.unwrap_or(if same_hw {
        q.is_windows_wddm
    } else {
        cfg!(windows)
    });

    let is_moe = entry.tuning.moe_strategy.is_some() || entry.tuning.gpu_moe_layers.is_some();
    let gpu_offload_ratio = if same_model && is_moe && q.total_moe_layers > 0 {
        let static_r = f64::from(entry.tuning.gpu_moe_layers.unwrap_or(0))
            / f64::from(q.total_moe_layers.max(1));
        if entry.tuning.moe_cache_mib.is_some() && q.model_size_gb > 0.0 {
            let cache_r = (entry.tuning.moe_cache_mib.unwrap_or(0) as f64 / 1024.0)
                / q.model_size_gb.max(1.0);
            (static_r + cache_r).clamp(0.0, 1.0)
        } else {
            static_r.clamp(0.0, 1.0)
        }
    } else if same_model && !is_moe && q.total_layers > 0 {
        f64::from(entry.tuning.gpu_layers.unwrap_or(0).min(q.total_layers))
            / f64::from(q.total_layers.max(1))
    } else if is_moe {
        let l = entry.tuning.gpu_moe_layers.unwrap_or(0);
        (f64::from(l) / 40.0).clamp(0.0, 1.0)
    } else {
        let l = entry.tuning.gpu_layers.unwrap_or(0);
        (f64::from(l) / 36.0).clamp(0.0, 1.0)
    };

    let pred_vram_mb = entry.peak_vram_mb.unwrap_or(q.predicted_vram_mb);
    let ram_offload_mb = entry.peak_ram_mb.unwrap_or(0.0) * 0.6;
    let model_size_gb = if same_model {
        q.model_size_gb
    } else {
        (total_vram_mb / 1024.0).max(2.0)
    };

    PerfFeatures::from_raw(
        total_vram_mb / 1024.0,
        total_ram_mb / 1024.0,
        f64::from(logical_cores.max(1)),
        if is_wddm { 1.0 } else { 0.0 },
        model_size_gb,
        is_moe,
        entry.tuning.context_size,
        gpu_offload_ratio,
        pred_vram_mb,
        total_vram_mb,
        ram_offload_mb,
        total_ram_mb,
        &entry.tuning,
    )
}

fn default_tier_vram_mb(tier: VramTier) -> f64 {
    match tier {
        VramTier::CpuOnly => 0.0,
        VramTier::Entry4Gb => 4096.0,
        VramTier::Budget6To8Gb => 8192.0,
        VramTier::MidRange10To12Gb => 12288.0,
        VramTier::HighEnd16PlusGb => 24576.0,
    }
}

/// Combined sample similarity in `[0.0, 1.0]` blending hardware, model, and config proximity.
pub fn sample_similarity(q: &QueryContext<'_>, entry: &StoredBenchmarkEntry) -> f64 {
    let hw_sim = hardware_similarity(q, entry);
    let model_sim = model_similarity(q, entry);
    let s_feat = resolve_entry_features(entry, q);
    let cfg_sim = config_similarity(q.features, &s_feat);
    (hw_sim * model_sim * (0.20 + 0.80 * cfg_sim)).clamp(0.0, 1.0)
}

/// Estimates historical + VRAM-pressure OOM/WDDM-spillover risk in `[0.0, 1.0]`.
pub fn compute_oom_risk(
    q: &QueryContext<'_>,
    history: &[StoredBenchmarkEntry],
    max_safe_vram_ratio: f64,
) -> (f64, Option<String>) {
    let mut risk = 0.0f64;
    let mut note: Option<String> = None;

    // 1. Analytic pressure term based on predicted VRAM ratio.
    if q.total_vram_mb > 0.0 && max_safe_vram_ratio > 0.0 {
        let util = q.features.vram_utilization_ratio;
        if util > 1.0 {
            risk = risk.max(0.95);
            note = Some(format!(
                "Predicted VRAM exceeds physical capacity ({:.0}% utilization)",
                util * 100.0
            ));
        } else if util > max_safe_vram_ratio {
            let excess = (util - max_safe_vram_ratio) / (1.0 - max_safe_vram_ratio).max(0.01);
            let cliff_risk = (0.35 + 0.55 * excess).clamp(0.0, 0.90);
            if cliff_risk > risk {
                risk = cliff_risk;
                note = Some(format!(
                    "WDDM cliff pressure ({:.1}% VRAM > {:.0}% safe ratio)",
                    util * 100.0,
                    max_safe_vram_ratio * 100.0
                ));
            }
        } else if util > max_safe_vram_ratio - 0.04 {
            risk = risk.max(0.12);
        }
    }

    // 2. Historical OOM / WddmSpillover term.
    let mut best_hist_risk = 0.0f64;
    let mut best_hist_reason = None;
    for entry in history {
        if !matches!(
            entry.failure_reason,
            Some(BenchmarkFailure::Oom) | Some(BenchmarkFailure::WddmSpillover)
        ) {
            continue;
        }
        let hw_sim = hardware_similarity(q, entry);
        let model_sim = model_similarity(q, entry);
        let env_sim = hw_sim * model_sim;
        if env_sim < 0.35 {
            continue;
        }

        let failed_vram_mb = entry
            .vram_delta_mb
            .filter(|v| v.is_finite() && *v > 0.0)
            .or_else(|| {
                entry.features.as_ref().and_then(|f| {
                    let v = entry.total_vram_mb.unwrap_or(q.total_vram_mb);
                    (v > 0.0).then_some(f.vram_utilization_ratio * v)
                })
            })
            .or(entry.peak_vram_mb);

        let same_moe_strategy = match entry.tuning.moe_strategy {
            Some(ms) => {
                let s_is_dyn = matches!(ms, crate::config::MoeStrategy::DynamicCache);
                let s_is_hyb = matches!(ms, crate::config::MoeStrategy::Hybrid);
                let q_is_dyn = q.features.is_dynamic_moe >= 0.5;
                let q_is_hyb = q.features.is_hybrid_moe >= 0.5;
                s_is_dyn == q_is_dyn && s_is_hyb == q_is_hyb
            }
            None => true,
        };

        let heavier_vram = match failed_vram_mb {
            Some(fv) if fv > 0.0 => q.predicted_vram_mb >= fv * 0.98,
            _ => {
                same_moe_strategy
                    && match entry.tuning.gpu_moe_layers.or(entry.tuning.gpu_layers) {
                        Some(failed_layers) => {
                            let s_feat = resolve_entry_features(entry, q);
                            s_feat.gpu_offload_ratio <= q.features.gpu_offload_ratio + 0.01
                                || (failed_layers == 0
                                    && entry.tuning.context_size
                                        <= q.features.ctx_log2.exp2().round() as u32)
                        }
                        None => false,
                    }
            }
        };

        if heavier_vram
            && (same_moe_strategy
                || failed_vram_mb.is_some_and(|fv| fv > 0.0 && q.predicted_vram_mb >= fv * 1.02))
        {
            let reason_label = match entry.failure_reason {
                Some(BenchmarkFailure::Oom) => "OOM",
                _ => "WDDM spillover",
            };
            let hist_risk = (0.95 * env_sim).clamp(0.0, 0.98);
            if hist_risk > best_hist_risk {
                best_hist_risk = hist_risk;
                best_hist_reason = Some(format!(
                    "Historical {reason_label} on {} at similar/lighter config",
                    entry.key.gpu_name
                ));
            }
        }
    }

    if best_hist_risk > risk {
        risk = best_hist_risk;
        note = best_hist_reason;
    }

    (risk.clamp(0.0, 1.0), note)
}
