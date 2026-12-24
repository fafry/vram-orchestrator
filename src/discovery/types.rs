//! Shared data types for local auto-scanning, dynamic catalog,
//! Hugging Face discovery, compatibility verdicts, and downloads.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::config::ModelProfile;
use crate::gguf::GgufModelInfo;
use crate::hardware::{HardwareProfile, VramTier};
use crate::performance::PerformancePrediction;
use crate::solver::{OffloadStrategy, SolveResult, MIB};
use crate::tuner::tier_policy::{TierTuningPolicy, LOW_HOST_RAM_OFFLOAD_FACTOR};

/// Origin of a model entry in [`crate::discovery::ModelCatalog`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ModelSource {
    #[default]
    Config,
    Discovered,
}

impl ModelSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Config => "config",
            Self::Discovered => "discovered",
        }
    }
}

/// Hardware compatibility verdict for a local or remote GGUF model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitVerdict {
    AllGpu,
    HybridOptimal,
    PartialOffload,
    TightSwapRisk,
    TooLarge,
}

impl FitVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AllGpu => "all_gpu",
            Self::HybridOptimal => "hybrid_optimal",
            Self::PartialOffload => "partial_offload",
            Self::TightSwapRisk => "tight_swap_risk",
            Self::TooLarge => "too_large",
        }
    }

    pub fn display_label(self) -> &'static str {
        match self {
            Self::AllGpu => "All GPU",
            Self::HybridOptimal => "Hybrid",
            Self::PartialOffload => "Partial",
            Self::TightSwapRisk => "Swap Risk",
            Self::TooLarge => "Too Large",
        }
    }
}

impl std::fmt::Display for FitVerdict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.display_label())
    }
}

/// Computes a consistent [`FitVerdict`] from a solver plan, live hardware, and tier policy.
pub fn compute_fit_verdict(
    plan: &SolveResult,
    hw: &HardwareProfile,
    policy: &TierTuningPolicy,
) -> FitVerdict {
    let total_vram_mb = hw
        .selected_gpu()
        .map(|g| g.total_bytes as f64 / MIB as f64)
        .unwrap_or(0.0);
    let total_ram_mb = hw.memory.total_ram_bytes as f64 / MIB as f64;
    let free_ram_mb = hw.memory.available_ram_bytes as f64 / MIB as f64;
    let ram_offload_mb = plan.host_offload_bytes as f64 / MIB as f64;
    let projected_vram_mb = plan.memory.total_projected_bytes as f64 / MIB as f64;

    // Total weights exceeding physical host RAM when CPU offload is required cannot run safely.
    let total_weights_mb = (plan
        .memory
        .weights_gpu_bytes
        .saturating_add(plan.memory.weights_cpu_bytes)) as f64
        / MIB as f64;

    if total_vram_mb <= 0.0 {
        if total_ram_mb > 0.0 && total_weights_mb > total_ram_mb * 1.05 {
            return FitVerdict::TooLarge;
        }
        if free_ram_mb > 0.0 && ram_offload_mb > free_ram_mb * LOW_HOST_RAM_OFFLOAD_FACTOR {
            return FitVerdict::TightSwapRisk;
        }
        return FitVerdict::PartialOffload;
    }

    let is_partial_moe = matches!(
        plan.strategy,
        OffloadStrategy::PartialMoeOffload { .. }
            | OffloadStrategy::HybridMoeCache { .. }
            | OffloadStrategy::MoeDynamicCache { .. }
    );
    let moe_mmap_viable = is_partial_moe
        && plan.memory.headroom_after_load_bytes >= 0
        && (total_ram_mb <= 0.0 || ram_offload_mb <= total_ram_mb * 2.5);

    if total_ram_mb > 0.0 && ram_offload_mb > total_ram_mb * 1.05 {
        return if moe_mmap_viable {
            FitVerdict::TightSwapRisk
        } else {
            FitVerdict::TooLarge
        };
    }

    if total_ram_mb > 0.0 && total_weights_mb > (total_vram_mb + total_ram_mb) * 0.98 {
        return if moe_mmap_viable {
            FitVerdict::TightSwapRisk
        } else {
            FitVerdict::TooLarge
        };
    }

    if plan.memory.headroom_after_load_bytes < 0 && plan.ngl == 0 {
        return FitVerdict::TooLarge;
    }

    let vram_util = projected_vram_mb / total_vram_mb.max(1.0);
    let vram_tight = plan.memory.headroom_after_load_bytes < 0
        || (policy.max_safe_vram_ratio > 0.0 && vram_util > policy.max_safe_vram_ratio);
    let ram_swap_risk =
        free_ram_mb > 0.0 && ram_offload_mb > free_ram_mb * LOW_HOST_RAM_OFFLOAD_FACTOR;

    if !plan.strict_gpu_satisfied && plan.ngl == 0 && ram_offload_mb > free_ram_mb * 1.0 {
        return FitVerdict::TooLarge;
    }

    if vram_tight || ram_swap_risk {
        return FitVerdict::TightSwapRisk;
    }

    match plan.strategy {
        OffloadStrategy::AllGpu => FitVerdict::AllGpu,
        OffloadStrategy::PerLayerEmbdCpu
        | OffloadStrategy::PartialMoeOffload { .. }
        | OffloadStrategy::MoeDynamicCache { .. }
        | OffloadStrategy::HybridMoeCache { .. }
        | OffloadStrategy::MoeExpertsCpu
        | OffloadStrategy::MoeAndPerLayerEmbdCpu => FitVerdict::HybridOptimal,
        OffloadStrategy::PartialLayers { gpu_layers, .. } => {
            if gpu_layers == 0 {
                FitVerdict::TightSwapRisk
            } else {
                FitVerdict::PartialOffload
            }
        }
    }
}

/// Formats a human-readable short label for an [`OffloadStrategy`].
pub fn format_strategy_label(strategy: &OffloadStrategy) -> String {
    match strategy {
        OffloadStrategy::AllGpu => "AllGpu".to_string(),
        OffloadStrategy::PerLayerEmbdCpu => "PerLayerEmbdCpu".to_string(),
        OffloadStrategy::PartialMoeOffload {
            gpu_moe_layers,
            total_moe_layers,
        } => format!("PartialMoeOffload ({gpu_moe_layers}/{total_moe_layers})"),
        OffloadStrategy::MoeDynamicCache {
            cache_mib,
            total_moe_layers,
        } => format!("MoeDynamicCache ({total_moe_layers} CPU + {cache_mib} MiB)"),
        OffloadStrategy::HybridMoeCache {
            gpu_moe_layers,
            total_moe_layers,
            cache_mib,
        } => format!("HybridMoeCache ({gpu_moe_layers}/{total_moe_layers} + {cache_mib} MiB)"),
        OffloadStrategy::MoeExpertsCpu => "MoeExpertsCpu".to_string(),
        OffloadStrategy::MoeAndPerLayerEmbdCpu => "MoeAndPerLayerEmbdCpu".to_string(),
        OffloadStrategy::PartialLayers {
            gpu_layers,
            total_layers,
        } => format!("PartialLayers ({gpu_layers}/{total_layers})"),
    }
}

/// Converts a raw filename stem into a stable lowercase slug containing only `[a-z0-9._-]`.
pub fn slugify_model_id(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_sep = false;
    for ch in raw.trim().chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_alphanumeric() || lower == '.' || lower == '_' || lower == '-' {
            if lower == '-' {
                if !prev_sep && !out.is_empty() {
                    out.push('-');
                    prev_sep = true;
                }
            } else {
                out.push(lower);
                prev_sep = false;
            }
        } else if !prev_sep && !out.is_empty() {
            out.push('-');
            prev_sep = true;
        }
    }
    let trimmed = out.trim_matches(|c| c == '-' || c == '_' || c == '.');
    if trimmed.is_empty() {
        "model".to_string()
    } else {
        trimmed.to_string()
    }
}

/// One unified model entry inside [`crate::discovery::ModelCatalog`].
#[derive(Debug, Clone, Serialize)]
pub struct CatalogEntry {
    pub profile: ModelProfile,
    pub source: ModelSource,
    pub shards: Vec<PathBuf>,
    pub total_bytes: u64,
    pub missing_shards: Vec<u32>,
    pub complete: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmproj_path: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fit_verdict: Option<FitVerdict>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strategy_label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predicted_vram_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_offload_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parse_error: Option<String>,
    #[serde(skip_serializing)]
    pub metadata: Option<GgufModelInfo>,
}

/// Summary returned by `POST /admin/models/rescan` and `ModelCatalog::rescan_async`.
#[derive(Debug, Clone, Serialize)]
pub struct ScanSummary {
    pub total_models: usize,
    pub config_models: usize,
    pub discovered_models: usize,
    pub incomplete_models: usize,
    pub cache_hits: usize,
    pub parsed_count: usize,
    pub errors: Vec<String>,
}

/// Lightweight discovery state included in `GET /admin/status`.
#[derive(Debug, Clone, Serialize)]
pub struct DiscoveryStatusSummary {
    pub scan_dirs_count: usize,
    pub download_dir_configured: bool,
    pub active_downloads: usize,
}

/// Built-in curated model recommendation shown offline and highlighted by `VramTier`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecommendedModel {
    pub repo_id: String,
    pub family: String,
    pub name: String,
    pub params_label: String,
    pub is_moe: bool,
    pub supports_vision: bool,
    pub min_vram_tier: VramTier,
    pub recommended_for_current_tier: bool,
    pub suggested_quants: Vec<String>,
    pub description: String,
}

/// Compact Hugging Face repository card returned by search.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfRepoCard {
    pub repo_id: String,
    pub downloads: u64,
    pub likes: u64,
    pub last_modified: Option<String>,
    pub tags: Vec<String>,
}

/// One remote GGUF or `mmproj` file inside a Hugging Face repository.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteFileInfo {
    pub path: String,
    pub filename: String,
    pub size_bytes: u64,
    pub sha256_oid: Option<String>,
}

/// Grouped remote quantization variant (one or more split shards).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteQuantInfo {
    pub quant_name: String,
    pub files: Vec<RemoteFileInfo>,
    pub total_bytes: u64,
    pub shard_count: usize,
}

/// Compatibility inspection result for a single remote quant.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantInspection {
    pub quant_name: String,
    pub total_bytes: u64,
    pub shard_count: usize,
    pub files: Vec<RemoteFileInfo>,
    pub fit_verdict: FitVerdict,
    pub strategy_label: String,
    pub predicted_vram_mb: f64,
    pub ram_offload_mb: f64,
    pub header_probed: bool,
    pub estimated_without_header: bool,
    pub architecture: Option<String>,
    pub context_length: Option<u32>,
    pub is_moe: Option<bool>,
    pub prediction: Option<PerformancePrediction>,
    pub notes: Vec<String>,
}

/// Full inspection result returned by `GET /admin/discover/inspect`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoInspectResult {
    pub repo_id: String,
    pub gpu_name: Option<String>,
    pub vram_tier: VramTier,
    pub mmproj_files: Vec<RemoteFileInfo>,
    pub quants: Vec<QuantInspection>,
}

/// Lifecycle state of a queued or active download job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", content = "error", rename_all = "snake_case")]
pub enum DownloadStatus {
    Queued,
    Downloading,
    Verifying,
    Completed,
    Cancelled,
    Failed(String),
}

impl DownloadStatus {
    pub fn is_active(&self) -> bool {
        matches!(self, Self::Queued | Self::Downloading | Self::Verifying)
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Downloading => "downloading",
            Self::Verifying => "verifying",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
            Self::Failed(_) => "failed",
        }
    }
}

/// Public snapshot of one download job.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadJob {
    pub id: String,
    pub repo_id: String,
    pub quant_name: String,
    pub include_mmproj: bool,
    pub files: Vec<RemoteFileInfo>,
    pub target_dir: PathBuf,
    pub status: DownloadStatus,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub speed_bytes_per_sec: u64,
    pub eta_sec: Option<u64>,
    pub current_file: Option<String>,
    pub created_at_utc: String,
    pub finished_at_utc: Option<String>,
}

/// Request body for `POST /admin/downloads/start`.
#[derive(Debug, Clone, Deserialize)]
pub struct DownloadStartRequest {
    pub repo: String,
    pub quant: String,
    #[serde(default)]
    pub include_mmproj: bool,
    #[serde(default)]
    pub mmproj_path: Option<String>,
}

/// Snapshot returned by `GET /admin/downloads`.
#[derive(Debug, Clone, Serialize)]
pub struct DownloadsSnapshot {
    pub download_dir: Option<PathBuf>,
    pub download_dir_configured: bool,
    pub free_disk_bytes: Option<u64>,
    pub active_count: usize,
    pub jobs: Vec<DownloadJob>,
}
