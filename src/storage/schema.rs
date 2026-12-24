//! Versioned JSON schema for the pure-Rust Profile Store.

use std::collections::BTreeMap;

use anyhow::{bail, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::benchmark::{BenchmarkFailure, BenchmarkResult};
use crate::gguf::GgufModelInfo;
use crate::hardware::{HardwareProfile, VramTier};
use crate::performance::PerfFeatures;
use crate::tuner::TuningConfig;

/// Current on-disk schema version.
pub const PROFILE_STORE_SCHEMA_VERSION: u32 = 2;
/// Maximum number of entries retained in `benchmark_history`.
pub const MAX_BENCHMARK_HISTORY: usize = 500;

fn default_parallel_one() -> u32 {
    1
}

fn normalize_key_str(s: &str) -> String {
    s.trim().to_ascii_lowercase()
}

fn normalize_key_opt(opt: Option<String>) -> Option<String> {
    opt.map(|s| normalize_key_str(&s)).filter(|s| !s.is_empty())
}

/// Compatibility key preventing profiles tuned on one hardware/driver/backend/model/context
/// environment from being mistakenly applied to another.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileKey {
    pub hardware_fingerprint: String,
    pub gpu_name: String,
    pub driver_version: Option<String>,
    pub backend_version: Option<String>,
    pub model_id: String,
    pub model_fingerprint: String,
    pub context_size: u32,
    #[serde(default = "default_parallel_one")]
    pub parallel: u32,
    #[serde(default)]
    pub draft_model_fingerprint: Option<String>,
    pub mmproj_enabled: bool,
    pub mmproj_offload_cpu: bool,
}

impl ProfileKey {
    /// Builds a canonical normalized key from live hardware, model metadata, and context/mmproj settings.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        hw: &HardwareProfile,
        backend_version: Option<String>,
        model_id: &str,
        model_info: &GgufModelInfo,
        file_size_bytes: u64,
        context_size: u32,
        mmproj_enabled: bool,
        mmproj_bytes: u64,
        mmproj_offload_cpu: bool,
    ) -> Self {
        let gpu_name = hw
            .selected_gpu()
            .map(|g| normalize_key_str(&g.name))
            .unwrap_or_else(|| "cpu-only".to_string());
        let driver_version =
            normalize_key_opt(hw.selected_gpu().and_then(|g| g.driver_version.clone()));
        let model_fingerprint = normalize_key_str(&compute_model_fingerprint(
            model_info,
            file_size_bytes,
            mmproj_bytes,
        ));
        Self {
            hardware_fingerprint: normalize_key_str(&hw.fingerprint.hash),
            gpu_name,
            driver_version,
            backend_version: normalize_key_opt(backend_version),
            model_id: normalize_key_str(model_id),
            model_fingerprint,
            context_size,
            parallel: 1,
            draft_model_fingerprint: None,
            mmproj_enabled,
            mmproj_offload_cpu,
        }
    }

    /// Sets the parallel slots count (`-np`) on this key.
    pub fn with_parallel(mut self, parallel: u32) -> Self {
        self.parallel = parallel.max(1);
        self
    }

    /// Sets the optional draft model fingerprint on this key.
    pub fn with_draft_fingerprint(mut self, draft_fingerprint: Option<String>) -> Self {
        self.draft_model_fingerprint = normalize_key_opt(draft_fingerprint);
        self
    }

    /// Returns a normalized copy with trimmed, ASCII-lowercased string fields and `parallel >= 1`.
    pub fn normalized(&self) -> Self {
        Self {
            hardware_fingerprint: normalize_key_str(&self.hardware_fingerprint),
            gpu_name: normalize_key_str(&self.gpu_name),
            driver_version: normalize_key_opt(self.driver_version.clone()),
            backend_version: normalize_key_opt(self.backend_version.clone()),
            model_id: normalize_key_str(&self.model_id),
            model_fingerprint: normalize_key_str(&self.model_fingerprint),
            context_size: self.context_size,
            parallel: self.parallel.max(1),
            draft_model_fingerprint: normalize_key_opt(self.draft_model_fingerprint.clone()),
            mmproj_enabled: self.mmproj_enabled,
            mmproj_offload_cpu: self.mmproj_offload_cpu,
        }
    }

    /// Returns a deterministic canonical ID string suitable as a `BTreeMap` key.
    pub fn as_id(&self) -> String {
        let n = self.normalized();
        let canonical = format!(
            "hw={}|gpu={}|drv={}|bk={}|mid={}|mfp={}|ctx={}|par={}|dft={}|mm={}|mmcpu={}",
            n.hardware_fingerprint,
            n.gpu_name,
            n.driver_version.as_deref().unwrap_or("none"),
            n.backend_version.as_deref().unwrap_or("none"),
            n.model_id,
            n.model_fingerprint,
            n.context_size,
            n.parallel,
            n.draft_model_fingerprint.as_deref().unwrap_or("none"),
            u8::from(n.mmproj_enabled),
            u8::from(n.mmproj_offload_cpu),
        );
        let hash = fnv1a_64(canonical.as_bytes());
        format!("{hash:016x}")
    }

    /// Checks whether this profile key matches the current runtime hardware/driver/backend/model.
    /// Normalized consistently with [`Self::as_id`].
    pub fn is_compatible_with(&self, current: &ProfileKey) -> bool {
        self.normalized() == current.normalized()
    }

    /// Checks whether this profile key matches the current host hardware & driver (regardless of model).
    pub fn matches_hardware(&self, hw: &HardwareProfile, backend_version: Option<&str>) -> bool {
        let n = self.normalized();
        let cur_hw = normalize_key_str(&hw.fingerprint.hash);
        let cur_gpu = hw
            .selected_gpu()
            .map(|g| normalize_key_str(&g.name))
            .unwrap_or_else(|| "cpu-only".to_string());
        let cur_drv = normalize_key_opt(hw.selected_gpu().and_then(|g| g.driver_version.clone()));
        let cur_bk = normalize_key_opt(backend_version.map(str::to_string));
        n.hardware_fingerprint == cur_hw
            && n.gpu_name == cur_gpu
            && n.driver_version == cur_drv
            && (cur_bk.is_none() || n.backend_version == cur_bk)
    }
}

/// Computes total file size across all GGUF shards (`0` if shard paths do not exist on disk).
pub fn total_shard_file_bytes(info: &GgufModelInfo) -> u64 {
    info.shards
        .iter()
        .filter_map(|s| std::fs::metadata(s).ok().map(|m| m.len()))
        .sum()
}

/// Computes a stable fingerprint from GGUF architecture, layer counts, file size, and mmproj size.
pub fn compute_model_fingerprint(
    info: &GgufModelInfo,
    file_size_bytes: u64,
    mmproj_bytes: u64,
) -> String {
    let raw = format!(
        "arch={}|blk={}|kv={}|moe={}|sz={}|mm={}",
        info.architecture.trim().to_ascii_lowercase(),
        info.block_count,
        info.kv_layer_count(),
        info.moe_layer_bytes.len(),
        file_size_bytes,
        mmproj_bytes,
    );
    format!("{:016x}", fnv1a_64(raw.as_bytes()))
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// Compact summary of empirical benchmark medians stored alongside a winning profile.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TunedMetricsSummary {
    pub decode_tps_median: f64,
    pub prefill_tps_median: f64,
    pub ttft_ms_median: f64,
    pub peak_vram_mb: Option<f64>,
    pub peak_ram_mb: Option<f64>,
    pub startup_time_ms: Option<f64>,
}

/// Winning tuned configuration saved for a specific [`ProfileKey`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TunedProfile {
    pub id: String,
    pub key: ProfileKey,
    pub tuning: TuningConfig,
    pub metrics: TunedMetricsSummary,
    pub baseline_decode_tps: f64,
    pub speedup_pct: f64,
    pub score: f64,
    pub enabled: bool,
    pub created_at_utc: DateTime<Utc>,
    pub updated_at_utc: DateTime<Utc>,
}

/// Single entry in the bounded benchmark history ring buffer (feeds Iteration 3 Performance Model).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredBenchmarkEntry {
    pub timestamp_utc: DateTime<Utc>,
    pub key: ProfileKey,
    pub tuning: TuningConfig,
    pub successful: bool,
    pub failure_reason: Option<BenchmarkFailure>,
    pub failure_detail: Option<String>,
    pub decode_tps_median: Option<f64>,
    pub prefill_tps_median: Option<f64>,
    pub ttft_ms_median: Option<f64>,
    pub peak_vram_mb: Option<f64>,
    #[serde(default)]
    pub baseline_vram_mb: Option<f64>,
    #[serde(default)]
    pub vram_delta_mb: Option<f64>,
    #[serde(default)]
    pub min_free_vram_mb: Option<f64>,
    pub peak_ram_mb: Option<f64>,
    #[serde(default)]
    pub min_free_ram_mb: Option<f64>,
    #[serde(default)]
    pub ram_thrashing_warning: bool,
    pub startup_time_ms: Option<f64>,
    pub background_load_warning: bool,
    pub score: Option<f64>,
    #[serde(default)]
    pub vram_tier: Option<VramTier>,
    #[serde(default)]
    pub total_vram_mb: Option<f64>,
    #[serde(default)]
    pub total_ram_mb: Option<f64>,
    #[serde(default)]
    pub logical_cores: Option<u32>,
    #[serde(default)]
    pub is_windows_wddm: Option<bool>,
    #[serde(default)]
    pub features: Option<PerfFeatures>,
    #[serde(default)]
    pub predicted_decode_tps: Option<f64>,
    #[serde(default)]
    pub predicted_prefill_tps: Option<f64>,
    #[serde(default)]
    pub prediction_confidence: Option<f64>,
}

impl StoredBenchmarkEntry {
    pub fn from_benchmark(
        key: ProfileKey,
        tuning: TuningConfig,
        res: &BenchmarkResult,
        score: Option<f64>,
    ) -> Self {
        Self {
            timestamp_utc: Utc::now(),
            key,
            tuning,
            successful: res.successful,
            failure_reason: res.failure_reason,
            failure_detail: res.failure_detail.clone(),
            decode_tps_median: res.decode_tps_median,
            prefill_tps_median: res.prefill_tps_median,
            ttft_ms_median: res.ttft_ms_median,
            peak_vram_mb: res.peak_vram_mb,
            baseline_vram_mb: res.baseline_vram_mb,
            vram_delta_mb: res.vram_delta_mb,
            min_free_vram_mb: res.min_free_vram_mb,
            peak_ram_mb: res.peak_ram_mb,
            min_free_ram_mb: res.min_free_ram_mb,
            ram_thrashing_warning: res.ram_thrashing_warning,
            startup_time_ms: res.startup_time_ms,
            background_load_warning: res.background_load_warning,
            score,
            vram_tier: None,
            total_vram_mb: None,
            total_ram_mb: None,
            logical_cores: None,
            is_windows_wddm: None,
            features: None,
            predicted_decode_tps: None,
            predicted_prefill_tps: None,
            prediction_confidence: None,
        }
    }

    /// Enriches a benchmark entry with hardware tier/context, features, and prior prediction metadata.
    #[allow(clippy::too_many_arguments)]
    pub fn with_performance_context(
        mut self,
        vram_tier: VramTier,
        total_vram_mb: f64,
        total_ram_mb: f64,
        logical_cores: u32,
        is_windows_wddm: bool,
        features: Option<PerfFeatures>,
        predicted_decode_tps: Option<f64>,
        predicted_prefill_tps: Option<f64>,
        prediction_confidence: Option<f64>,
    ) -> Self {
        self.vram_tier = Some(vram_tier);
        self.total_vram_mb = Some(total_vram_mb);
        self.total_ram_mb = Some(total_ram_mb);
        self.logical_cores = Some(logical_cores);
        self.is_windows_wddm = Some(is_windows_wddm);
        self.features = features;
        self.predicted_decode_tps = predicted_decode_tps;
        self.predicted_prefill_tps = predicted_prefill_tps;
        self.prediction_confidence = prediction_confidence;
        self
    }
}

/// Root versioned JSON document persisted to `vram_profiles.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileStoreFile {
    pub schema_version: u32,
    #[serde(default)]
    pub best_profiles: BTreeMap<String, TunedProfile>,
    #[serde(default)]
    pub benchmark_history: Vec<StoredBenchmarkEntry>,
}

impl Default for ProfileStoreFile {
    fn default() -> Self {
        Self {
            schema_version: PROFILE_STORE_SCHEMA_VERSION,
            best_profiles: BTreeMap::new(),
            benchmark_history: Vec::new(),
        }
    }
}

impl ProfileStoreFile {
    pub fn push_history(&mut self, entry: StoredBenchmarkEntry) {
        self.benchmark_history.push(entry);
        if self.benchmark_history.len() > MAX_BENCHMARK_HISTORY {
            let excess = self.benchmark_history.len() - MAX_BENCHMARK_HISTORY;
            self.benchmark_history.drain(0..excess);
        }
    }
}

/// Migration entrypoint from unversioned / v0 store JSON to schema version 1.
pub fn migrate_v0_to_v1(raw: serde_json::Value) -> Result<ProfileStoreFile> {
    let Some(obj) = raw.as_object() else {
        bail!("expected JSON object when migrating profile store v0 -> v1");
    };
    let best_profiles: BTreeMap<String, TunedProfile> = obj
        .get("best_profiles")
        .cloned()
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default();
    let mut benchmark_history: Vec<StoredBenchmarkEntry> = obj
        .get("benchmark_history")
        .cloned()
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default();
    if benchmark_history.len() > MAX_BENCHMARK_HISTORY {
        let excess = benchmark_history.len() - MAX_BENCHMARK_HISTORY;
        benchmark_history.drain(0..excess);
    }
    Ok(ProfileStoreFile {
        schema_version: 1,
        best_profiles,
        benchmark_history,
    })
}

/// Seamless migration from schema version 1 to schema version 2.
/// Preserves all `best_profiles` and `benchmark_history` and infers missing `vram_tier`
/// hints from stored GPU names without discarding any fields.
pub fn migrate_v1_to_v2(raw: serde_json::Value) -> Result<ProfileStoreFile> {
    let Some(obj) = raw.as_object() else {
        bail!("expected JSON object when migrating profile store v1 -> v2");
    };
    let best_profiles: BTreeMap<String, TunedProfile> = obj
        .get("best_profiles")
        .cloned()
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default();
    let mut benchmark_history: Vec<StoredBenchmarkEntry> = obj
        .get("benchmark_history")
        .cloned()
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default();

    for entry in &mut benchmark_history {
        if entry.vram_tier.is_none() {
            entry.vram_tier = Some(infer_vram_tier_from_name(&entry.key.gpu_name));
        }
    }

    if benchmark_history.len() > MAX_BENCHMARK_HISTORY {
        let excess = benchmark_history.len() - MAX_BENCHMARK_HISTORY;
        benchmark_history.drain(0..excess);
    }

    Ok(ProfileStoreFile {
        schema_version: PROFILE_STORE_SCHEMA_VERSION,
        best_profiles,
        benchmark_history,
    })
}

pub fn infer_vram_tier_from_name(gpu_name: &str) -> VramTier {
    let n = gpu_name.to_ascii_lowercase();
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
    if n.contains("3080 ti") || n.contains("3080") || n.contains("3060 12") || n.contains("4070") {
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
