//! Hybrid pure-Rust [`PerformanceModel`] combining cold-start priors, weighted kNN similarity,
//! and Ridge regression with calibrated confidence and OOM risk estimates.

use serde::{Deserialize, Serialize};

use crate::gguf::GgufModelInfo;
use crate::hardware::{HardwareProfile, VramTier};
use crate::performance::features::PerfFeatures;
use crate::performance::regression::{WeightedRidgeModel, MIN_RIDGE_SAMPLES, RIDGE_DIM};
use crate::performance::similarity::{
    compute_oom_risk, hardware_similarity, resolve_entry_features, sample_similarity, QueryContext,
};
use crate::solver::{SolveResult, MIB, MMPROJ_VISION_RESERVE_BYTES};
use crate::storage::{compute_model_fingerprint, StoredBenchmarkEntry};
use crate::tuner::tier_policy::{detect_windows_wddm, TierTuningPolicy};
use crate::tuner::types::TuningConfig;

const MIN_RELEVANT_SIM: f64 = 0.25;
const MIN_HISTORICAL_SIM: f64 = 0.30;
const MAX_VRAM_CORRECTION_MB: f64 = 1500.0;

/// Forecasting algorithm selected automatically based on history density and relevance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredictionMethod {
    ColdStartPrior,
    HistoricalSimilarity,
    RidgeHybrid,
}

impl std::fmt::Display for PredictionMethod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Self::ColdStartPrior => "cold_start_prior",
            Self::HistoricalSimilarity => "historical_similarity",
            Self::RidgeHybrid => "ridge_hybrid",
        };
        f.write_str(s)
    }
}

/// Human-readable confidence bucket derived from numeric `confidence`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfidenceLevel {
    Low,
    Medium,
    High,
}

impl std::fmt::Display for ConfidenceLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
        };
        f.write_str(s)
    }
}

pub fn confidence_level_for(confidence: f64) -> ConfidenceLevel {
    if confidence >= 0.70 {
        ConfidenceLevel::High
    } else if confidence >= 0.40 {
        ConfidenceLevel::Medium
    } else {
        ConfidenceLevel::Low
    }
}

/// Full empirical performance forecast for one candidate configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerformancePrediction {
    pub predicted_decode_tps: f64,
    pub predicted_prefill_tps: f64,
    pub predicted_vram_mb: f64,
    pub vram_correction_mb: f64,
    pub oom_risk: f64,
    pub confidence: f64,
    pub confidence_level: ConfidenceLevel,
    pub method: PredictionMethod,
    pub supporting_samples: usize,
    pub similar_hardware_matches: usize,
    pub rationale: Vec<String>,
}

/// Stateless pure-Rust predictor operating on live context + `benchmark_history` snapshots.
#[derive(Debug, Clone, Default)]
pub struct PerformanceModel;

impl PerformanceModel {
    pub fn new() -> Self {
        Self
    }

    /// Predicts performance for a live hardware/model/tuning/solver tuple.
    #[allow(clippy::too_many_arguments)]
    pub fn predict(
        &self,
        hw: &HardwareProfile,
        model: &GgufModelInfo,
        model_id: &str,
        model_file_size_bytes: u64,
        tuning: &TuningConfig,
        plan: &SolveResult,
        history: &[StoredBenchmarkEntry],
    ) -> PerformancePrediction {
        let features = PerfFeatures::extract(hw, model, model_file_size_bytes, tuning, plan);
        let tier = hw.primary_vram_tier();
        let gpu_name = hw
            .selected_gpu()
            .map(|g| g.name.as_str())
            .unwrap_or("CPU-only");
        let total_vram_mb = hw
            .selected_gpu()
            .map(|g| g.total_bytes as f64 / MIB as f64)
            .unwrap_or(0.0);
        let total_ram_mb = hw.memory.total_ram_bytes as f64 / MIB as f64;
        let mmproj_bytes = if plan.mmproj_enabled && !plan.mmproj_offload_cpu {
            plan.memory
                .mmproj_vram_bytes
                .saturating_sub(MMPROJ_VISION_RESERVE_BYTES)
        } else {
            0
        };
        let model_fp = compute_model_fingerprint(model, model_file_size_bytes, mmproj_bytes);
        let effective_size_bytes = if model_file_size_bytes > 0 {
            model_file_size_bytes
        } else {
            model.total_weights_bytes
        };
        let model_size_gb = effective_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let predicted_vram_mb = plan.memory.total_projected_bytes as f64 / MIB as f64;

        let policy = TierTuningPolicy::for_tier(
            tier,
            detect_windows_wddm(),
            (hw.memory.total_ram_bytes / MIB).max(1),
        );

        let q = QueryContext {
            hardware_fingerprint: &hw.fingerprint.hash,
            gpu_name,
            vram_tier: tier,
            total_vram_mb,
            total_ram_mb,
            logical_cores: hw.cpu.logical_cores,
            is_windows_wddm: policy.is_windows_wddm,
            model_id,
            model_fingerprint: &model_fp,
            is_moe: model.is_moe(),
            model_size_gb,
            total_layers: plan.total_layers,
            total_moe_layers: plan.total_moe_layers,
            predicted_vram_mb,
            features: &features,
        };

        self.predict_from_context(&q, &policy, history)
    }

    /// Lower-level prediction entrypoint taking a pre-built [`QueryContext`] and [`TierTuningPolicy`].
    pub fn predict_from_context(
        &self,
        q: &QueryContext<'_>,
        policy: &TierTuningPolicy,
        history: &[StoredBenchmarkEntry],
    ) -> PerformancePrediction {
        let mut rationale = Vec::new();
        let (oom_risk, oom_note) = compute_oom_risk(q, history, policy.max_safe_vram_ratio);
        if let Some(note) = oom_note {
            rationale.push(note);
        }

        // Gather successful historical observations with similarity weights.
        struct MatchedSample {
            sim: f64,
            x: [f64; RIDGE_DIM],
            ln_decode: f64,
            ln_prefill: f64,
            vram_residual_mb: Option<f64>,
        }

        let mut matched: Vec<MatchedSample> = Vec::new();
        let mut similar_hw_matches = 0usize;

        for entry in history {
            if !entry.successful {
                continue;
            }
            let (Some(dec), Some(pre)) = (entry.decode_tps_median, entry.prefill_tps_median) else {
                continue;
            };
            if !dec.is_finite() || !pre.is_finite() || dec <= 0.0 || pre <= 0.0 {
                continue;
            }

            let hw_sim = hardware_similarity(q, entry);
            let base_sim = sample_similarity(q, entry);
            if base_sim < MIN_RELEVANT_SIM {
                continue;
            }
            if hw_sim >= 0.60 {
                similar_hw_matches += 1;
            }

            // Downweight noisy / swap-thrashed observations instead of letting them skew forecasts.
            let mut quality_weight = 1.0f64;
            if entry.background_load_warning {
                quality_weight *= 0.35;
            }
            if entry.ram_thrashing_warning {
                quality_weight *= 0.25;
            }
            let sim = (base_sim * quality_weight).max(1e-6);

            let s_feat = resolve_entry_features(entry, q);
            // Strictly compute VRAM residual from `vram_delta_mb` so legacy entries containing
            // system/desktop baseline VRAM inside `peak_vram_mb` never bias corrections by +1200 MiB.
            let vram_residual_mb = entry.vram_delta_mb.and_then(|delta| {
                if !delta.is_finite() || delta < 0.0 {
                    return None;
                }
                let ref_pred = entry.features.as_ref().and_then(|f| {
                    let v = entry.total_vram_mb.unwrap_or(q.total_vram_mb);
                    (v > 0.0).then_some(f.vram_utilization_ratio * v)
                });
                match ref_pred {
                    Some(stored_pred) if stored_pred > 0.0 => Some(
                        (delta - stored_pred)
                            .clamp(-MAX_VRAM_CORRECTION_MB, MAX_VRAM_CORRECTION_MB),
                    ),
                    None if hw_sim >= 0.85 && base_sim >= 0.65 && q.predicted_vram_mb > 0.0 => {
                        Some(
                            (delta - q.predicted_vram_mb)
                                .clamp(-MAX_VRAM_CORRECTION_MB, MAX_VRAM_CORRECTION_MB),
                        )
                    }
                    _ => None,
                }
            });

            matched.push(MatchedSample {
                sim,
                x: s_feat.to_regression_vec(),
                ln_decode: dec.ln(),
                ln_prefill: pre.ln(),
                vram_residual_mb,
            });
        }

        // Robust MAD outlier rejection across close neighbors in log-decode space so a single
        // anomalous drop (e.g. 8.48 tok/s among 40+ tok/s runs) cannot corrupt kNN or Ridge.
        if matched.len() >= 3 {
            let mut ln_decs: Vec<f64> = matched.iter().map(|m| m.ln_decode).collect();
            ln_decs.sort_by(|a, b| a.total_cmp(b));
            let mid = ln_decs.len() / 2;
            let med = if ln_decs.len() % 2 == 1 {
                ln_decs[mid]
            } else {
                (ln_decs[mid - 1] + ln_decs[mid]) / 2.0
            };
            let mut abs_devs: Vec<f64> = ln_decs.iter().map(|v| (v - med).abs()).collect();
            abs_devs.sort_by(|a, b| a.total_cmp(b));
            let mad = if abs_devs.len() % 2 == 1 {
                abs_devs[mid]
            } else {
                (abs_devs[mid - 1] + abs_devs[mid]) / 2.0
            };
            let sigma = (1.4826 * mad).max(0.18);
            let cutoff = if matched.len() >= 4 {
                3.0 * sigma
            } else {
                3.5 * sigma
            };
            let filtered: Vec<MatchedSample> = matched
                .iter()
                .filter(|m| (m.ln_decode - med).abs() <= cutoff)
                .map(|m| MatchedSample {
                    sim: m.sim,
                    x: m.x,
                    ln_decode: m.ln_decode,
                    ln_prefill: m.ln_prefill,
                    vram_residual_mb: m.vram_residual_mb,
                })
                .collect();
            if filtered.len() >= 2 {
                matched = filtered;
            }
        }

        let (prior_dec, prior_pre, prior_notes) = cold_start_prior(q, policy);
        for n in &prior_notes {
            if !rationale.contains(n) {
                rationale.push(n.clone());
            }
        }

        // Case 1: Cold start (< 2 strong matches)
        let strong_matches: Vec<&MatchedSample> = matched
            .iter()
            .filter(|m| m.sim >= MIN_HISTORICAL_SIM)
            .collect();

        if strong_matches.len() < 2 {
            let conf = if strong_matches.is_empty() {
                0.15
            } else {
                (0.18 + 0.07 * strong_matches[0].sim).clamp(0.10, 0.25)
            };
            rationale.insert(
                0,
                format!(
                    "Cold-start prior for {} ({} matching runs)",
                    q.vram_tier.as_str(),
                    strong_matches.len()
                ),
            );
            return PerformancePrediction {
                predicted_decode_tps: prior_dec,
                predicted_prefill_tps: prior_pre,
                predicted_vram_mb: q.predicted_vram_mb,
                vram_correction_mb: 0.0,
                oom_risk,
                confidence: conf,
                confidence_level: confidence_level_for(conf),
                method: PredictionMethod::ColdStartPrior,
                supporting_samples: strong_matches.len(),
                similar_hardware_matches: similar_hw_matches,
                rationale,
            };
        }

        // Weighted kNN estimates in log-space (guarantees strictly positive TPS).
        let (knn_ln_dec, knn_dec_std, knn_w_sum) =
            weighted_mean_and_std(strong_matches.iter().map(|m| (m.ln_decode, m.sim)));
        let (knn_ln_pre, _knn_pre_std, _) =
            weighted_mean_and_std(strong_matches.iter().map(|m| (m.ln_prefill, m.sim)));
        let knn_dec = knn_ln_dec.exp().max(0.1);
        let knn_pre = knn_ln_pre.exp().max(0.1);
        let mean_sim = knn_w_sum / strong_matches.len() as f64;

        let knn_vram_corr = {
            let mut sum = 0.0f64;
            let mut w = 0.0f64;
            for m in &strong_matches {
                if let Some(res) = m.vram_residual_mb {
                    sum += m.sim * res;
                    w += m.sim;
                }
            }
            if w > 0.0 {
                (sum / w).clamp(-MAX_VRAM_CORRECTION_MB, MAX_VRAM_CORRECTION_MB)
            } else {
                0.0
            }
        };

        // Case 2: Try Ridge Hybrid when >= 8 relevant samples are available.
        if matched.len() >= MIN_RIDGE_SAMPLES {
            let qx = q.features.to_regression_vec();
            let dec_data: Vec<([f64; RIDGE_DIM], f64, f64)> =
                matched.iter().map(|m| (m.x, m.ln_decode, m.sim)).collect();
            let pre_data: Vec<([f64; RIDGE_DIM], f64, f64)> =
                matched.iter().map(|m| (m.x, m.ln_prefill, m.sim)).collect();
            let vram_data: Vec<([f64; RIDGE_DIM], f64, f64)> = matched
                .iter()
                .filter_map(|m| m.vram_residual_mb.map(|r| (m.x, r, m.sim)))
                .collect();

            if let (Some(dec_ridge), Some(pre_ridge)) = (
                WeightedRidgeModel::fit_robust(&dec_data, 0.25, 3),
                WeightedRidgeModel::fit_robust(&pre_data, 0.25, 3),
            ) {
                let raw_dec_pred = dec_ridge.predict(&qx);
                let raw_pre_pred = pre_ridge.predict(&qx);
                let raw_ridge_dec = if raw_dec_pred.is_finite() {
                    raw_dec_pred.clamp(0.1_f64.ln(), 5000.0_f64.ln())
                } else {
                    knn_ln_dec
                };
                let raw_ridge_pre = if raw_pre_pred.is_finite() {
                    raw_pre_pred.clamp(0.1_f64.ln(), 20000.0_f64.ln())
                } else {
                    knn_ln_pre
                };

                // Guard against extreme extrapolation by clamping Ridge around the kNN anchor.
                let ridge_dec = raw_ridge_dec.clamp(knn_ln_dec - 0.9, knn_ln_dec + 0.9);
                let ridge_pre = raw_ridge_pre.clamp(knn_ln_pre - 1.1, knn_ln_pre + 1.1);

                // Weight Ridge up smoothly as sample count & fit quality improve.
                let alpha = ((matched.len() as f64 - 6.0) / 14.0).clamp(0.30, 0.65);
                let blend_dec = ((1.0 - alpha) * knn_ln_dec + alpha * ridge_dec)
                    .exp()
                    .max(0.1);
                let blend_pre = ((1.0 - alpha) * knn_ln_pre + alpha * ridge_pre)
                    .exp()
                    .max(0.1);

                let vram_corr =
                    if let Some(vram_ridge) = WeightedRidgeModel::fit_robust(&vram_data, 1.0, 2) {
                        let raw_v = vram_ridge.predict(&qx);
                        if raw_v.is_finite() {
                            let raw = raw_v.clamp(-MAX_VRAM_CORRECTION_MB, MAX_VRAM_CORRECTION_MB);
                            (0.45 * knn_vram_corr + 0.55 * raw)
                                .clamp(-MAX_VRAM_CORRECTION_MB, MAX_VRAM_CORRECTION_MB)
                        } else {
                            knn_vram_corr
                        }
                    } else {
                        knn_vram_corr
                    };

                // Calibrated confidence: requires both close neighbors and low fit residual.
                let n_factor = ((matched.len() as f64) / 20.0).clamp(0.0, 1.0);
                let rmse_penalty = (dec_ridge.in_sample_rmse / 0.60).clamp(0.0, 0.35);
                let sim_factor = mean_sim.clamp(0.0, 1.0);
                let hw_bonus = if similar_hw_matches >= 4 { 0.06 } else { 0.0 };
                let conf = (0.55 + 0.22 * sim_factor + 0.18 * n_factor + hw_bonus - rmse_penalty)
                    .clamp(0.55, 0.95);

                rationale.insert(
                    0,
                    format!(
                        "Matched {} runs on {} ({}) [Ridge+kNN, rmse={:.2}]",
                        matched.len(),
                        q.gpu_name,
                        q.vram_tier.as_str(),
                        dec_ridge.in_sample_rmse
                    ),
                );
                if vram_corr.abs() >= 32.0 {
                    rationale.push(format!("VRAM empirical correction: {vram_corr:+.0} MiB"));
                }

                return PerformancePrediction {
                    predicted_decode_tps: blend_dec,
                    predicted_prefill_tps: blend_pre,
                    predicted_vram_mb: (q.predicted_vram_mb + vram_corr).max(0.0),
                    vram_correction_mb: vram_corr,
                    oom_risk,
                    confidence: conf,
                    confidence_level: confidence_level_for(conf),
                    method: PredictionMethod::RidgeHybrid,
                    supporting_samples: matched.len(),
                    similar_hardware_matches: similar_hw_matches,
                    rationale,
                };
            }
        }

        // Case 3: Weighted Historical Similarity (kNN)
        let n_factor = ((strong_matches.len() as f64 - 1.0) / 7.0).clamp(0.0, 1.0);
        let disp_penalty = (knn_dec_std / 0.85).clamp(0.0, 0.28);
        let conf = (0.30 + 0.25 * n_factor + 0.25 * mean_sim.clamp(0.0, 1.0) - disp_penalty)
            .clamp(0.30, 0.75);

        rationale.insert(
            0,
            format!(
                "Matched {} runs on {} ({}) [kNN]",
                strong_matches.len(),
                q.gpu_name,
                q.vram_tier.as_str()
            ),
        );
        if knn_vram_corr.abs() >= 32.0 {
            rationale.push(format!(
                "VRAM empirical correction: {knn_vram_corr:+.0} MiB"
            ));
        }

        PerformancePrediction {
            predicted_decode_tps: knn_dec,
            predicted_prefill_tps: knn_pre,
            predicted_vram_mb: (q.predicted_vram_mb + knn_vram_corr).max(0.0),
            vram_correction_mb: knn_vram_corr,
            oom_risk,
            confidence: conf,
            confidence_level: confidence_level_for(conf),
            method: PredictionMethod::HistoricalSimilarity,
            supporting_samples: strong_matches.len(),
            similar_hardware_matches: similar_hw_matches,
            rationale,
        }
    }
}

fn weighted_mean_and_std(items: impl Iterator<Item = (f64, f64)>) -> (f64, f64, f64) {
    let vals: Vec<(f64, f64)> = items
        .filter(|(v, w)| v.is_finite() && w.is_finite() && *w > 0.0)
        .collect();
    let w_sum: f64 = vals.iter().map(|(_, w)| *w).sum();
    if w_sum <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let mean = vals.iter().map(|(v, w)| v * w).sum::<f64>() / w_sum;
    let var = vals
        .iter()
        .map(|(v, w)| w * (v - mean) * (v - mean))
        .sum::<f64>()
        / w_sum;
    (mean, var.sqrt(), w_sum)
}

fn cold_start_prior(q: &QueryContext<'_>, policy: &TierTuningPolicy) -> (f64, f64, Vec<String>) {
    let mut notes = Vec::new();
    let (base_dec, base_pre) = match q.vram_tier {
        VramTier::CpuOnly => (6.0, 28.0),
        VramTier::Entry4Gb => (14.0, 75.0),
        VramTier::Budget6To8Gb => (26.0, 145.0),
        VramTier::MidRange10To12Gb => (44.0, 260.0),
        VramTier::HighEnd16PlusGb => (72.0, 480.0),
    };

    // Larger models generate slower; MoE models activate far fewer weights per token.
    let size_gb = q.model_size_gb.max(1.0);
    let size_factor = if q.is_moe {
        (8.0 / (size_gb * 0.25 + 6.0)).clamp(0.45, 1.35)
    } else {
        (8.0 / (size_gb + 2.0)).clamp(0.20, 1.60)
    };

    let offload = q.features.gpu_offload_ratio;
    let mut offload_factor = 0.25 + 0.75 * offload;
    if matches!(
        q.vram_tier,
        VramTier::Entry4Gb | VramTier::Budget6To8Gb | VramTier::MidRange10To12Gb
    ) && q.vram_tier != VramTier::CpuOnly
        && offload > 0.0
        && offload < 0.30
    {
        // PCIe transfer overhead dominates when only a thin slice of layers resides on GPU.
        // Pure CPU-only (`offload == 0.0`) avoids PCIe layer ping-pong and must not get penalized.
        offload_factor *= 0.68;
        notes.push("PCIe offload penalty (low GPU layer ratio)".to_string());
    }

    let mut wddm_factor = 1.0f64;
    if q.total_vram_mb > 0.0
        && policy.max_safe_vram_ratio > 0.0
        && q.features.vram_utilization_ratio > policy.max_safe_vram_ratio
    {
        let over =
            (q.features.vram_utilization_ratio - policy.max_safe_vram_ratio).clamp(0.0, 0.25);
        wddm_factor = (1.0 - over * 3.0).clamp(0.35, 0.90);
        notes.push(format!(
            "WDDM cliff penalty (>{:.0}% VRAM)",
            policy.max_safe_vram_ratio * 100.0
        ));
    }

    let kv_factor = 1.0 + (0.5 - q.features.kv_bits_norm) * 0.12;
    let fa_factor = if q.features.flash_attn >= 0.5 {
        1.06
    } else {
        0.94
    };
    let mtp_factor = if q.features.enable_mtp >= 0.5 {
        1.18
    } else {
        1.0
    };
    let batch_prefill_factor = (0.75 + 0.35 * q.features.batch_log2_norm).clamp(0.70, 1.35);

    let pred_dec = (base_dec
        * size_factor
        * offload_factor
        * wddm_factor
        * kv_factor
        * fa_factor
        * mtp_factor)
        .max(0.5);
    let pred_pre =
        (base_pre * size_factor * offload_factor * wddm_factor * fa_factor * batch_prefill_factor)
            .max(2.0);

    (pred_dec, pred_pre, notes)
}
