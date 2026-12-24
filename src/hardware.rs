//! Thin hardware aggregator built on top of [`crate::vram`] and [`crate::host`].
//!
//! Produces a [`HardwareProfile`] with a stable [`HardwareFingerprint`] for profile persistence
//! and empirical benchmark metadata. Missing NVML libraries or absent NVIDIA GPUs gracefully
//! degrade to a CPU-only profile instead of returning an error.

use serde::{Deserialize, Serialize};

use crate::host::{HostInfo, HostTelemetry};
use crate::solver::{compute_auto_threads, MIB};
use crate::vram::{select_gpu_index, VramInfo, VramProvider};

/// Stable hash/key identifying the host hardware environment
/// (GPU model + VRAM + driver + CPU + RAM).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareFingerprint {
    /// 64-bit FNV-1a hex digest derived from `summary`.
    pub hash: String,
    /// Human-readable canonical string used to compute `hash`.
    pub summary: String,
}

impl HardwareFingerprint {
    pub fn from_components(
        gpu_name: Option<&str>,
        gpu_vram_mb: Option<u64>,
        driver_version: Option<&str>,
        cpu_model: Option<&str>,
        physical_cores: u32,
        logical_cores: u32,
        ram_total_mb: u64,
    ) -> Self {
        let gpu_part = gpu_name.unwrap_or("none").trim().to_ascii_lowercase();
        let vram_part = gpu_vram_mb
            .map(|m| format!("{m}mib"))
            .unwrap_or_else(|| "0mib".to_string());
        let driver_part = driver_version.unwrap_or("none").trim().to_ascii_lowercase();
        let cpu_part = cpu_model.unwrap_or("unknown").trim().to_ascii_lowercase();
        let summary = format!(
            "gpu={gpu_part}|vram={vram_part}|drv={driver_part}|cpu={cpu_part}|cores={physical_cores}p/{logical_cores}l|ram={ram_total_mb}mib"
        );
        let hash = format!("{:016x}", fnv1a_64(summary.as_bytes()));
        Self { hash, summary }
    }
}

impl std::fmt::Display for HardwareFingerprint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.hash)
    }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendKind {
    Cuda,
    Cpu,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendProfile {
    pub kind: BackendKind,
    pub available: bool,
    pub detail: Option<String>,
}

/// GPU VRAM capacity tier used for tier-aware tuning policies and performance priors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VramTier {
    #[default]
    #[serde(rename = "cpu_only")]
    CpuOnly,
    #[serde(rename = "entry_4gb")]
    Entry4Gb,
    #[serde(rename = "budget_6_to_8gb")]
    Budget6To8Gb,
    #[serde(rename = "mid_range_10_to_12gb")]
    MidRange10To12Gb,
    #[serde(rename = "high_end_16_plus_gb")]
    HighEnd16PlusGb,
}

impl VramTier {
    /// Classifies a GPU by its total VRAM in MiB.
    pub fn from_vram_mb(total_vram_mb: u64) -> Self {
        match total_vram_mb {
            0 => Self::CpuOnly,
            1..=4608 => Self::Entry4Gb,
            4609..=8704 => Self::Budget6To8Gb,
            8705..=12800 => Self::MidRange10To12Gb,
            _ => Self::HighEnd16PlusGb,
        }
    }

    /// Classifies a GPU by its total VRAM in bytes.
    pub fn from_vram_bytes(total_vram_bytes: u64) -> Self {
        Self::from_vram_mb(total_vram_bytes / MIB)
    }

    /// Human-readable short label for UI and CLI output.
    pub fn display_label(self) -> &'static str {
        match self {
            Self::CpuOnly => "CPU-only",
            Self::Entry4Gb => "4 GB",
            Self::Budget6To8Gb => "6–8 GB",
            Self::MidRange10To12Gb => "10–12 GB",
            Self::HighEnd16PlusGb => "16+ GB",
        }
    }

    /// Canonical `snake_case` identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CpuOnly => "cpu_only",
            Self::Entry4Gb => "entry_4gb",
            Self::Budget6To8Gb => "budget_6_to_8gb",
            Self::MidRange10To12Gb => "mid_range_10_to_12gb",
            Self::HighEnd16PlusGb => "high_end_16_plus_gb",
        }
    }

    /// Ordinal rank used for hardware tier distance in similarity matching.
    pub fn ordinal(self) -> i32 {
        match self {
            Self::CpuOnly => 0,
            Self::Entry4Gb => 1,
            Self::Budget6To8Gb => 2,
            Self::MidRange10To12Gb => 3,
            Self::HighEnd16PlusGb => 4,
        }
    }
}

impl std::fmt::Display for VramTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Detected GPU capabilities and live memory state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuProfile {
    pub index: u32,
    pub vendor: String,
    pub name: String,
    pub total_bytes: u64,
    pub used_bytes: u64,
    pub free_bytes: u64,
    #[serde(default)]
    pub vram_tier: VramTier,
    /// Detected CUDA Compute Capability `(major, minor)`, or `None` if unavailable.
    pub compute_capability: Option<(i32, i32)>,
    /// Detected driver version string, or `None` if unavailable.
    pub driver_version: Option<String>,
    /// Detected core temperature in Celsius, or `None` if unsupported.
    pub temperature_c: Option<u32>,
    pub source: String,
    pub selected: bool,
}

/// Detected CPU identity and capabilities plus solver-estimated thread defaults.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuProfile {
    /// Detected CPU model name (`None` if OS did not expose it).
    pub model: Option<String>,
    pub physical_cores: u32,
    pub logical_cores: u32,
    /// Detected base clock frequency in MHz (`None` if unavailable).
    pub base_freq_mhz: Option<u32>,
    /// Runtime-detected x86/x86_64 ISA extensions (`AVX2`, `FMA`, `AVX512F`).
    pub isa_features: Vec<String>,
    /// Solver-estimated default decode thread count (`-t`).
    pub estimated_threads: u32,
    /// Solver-estimated default batch/prefill thread count (`-tb`).
    pub estimated_threads_batch: u32,
}

/// Detected host system RAM footprint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryProfile {
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
}

/// Aggregated hardware profile combining GPU/NVML, CPU, RAM, backends, and fingerprint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub nvml_available: bool,
    pub nvml_error: Option<String>,
    pub gpus: Vec<GpuProfile>,
    pub selected_gpu_index: Option<u32>,
    pub cpu: CpuProfile,
    pub memory: MemoryProfile,
    pub backends: Vec<BackendProfile>,
    pub fingerprint: HardwareFingerprint,
}

impl HardwareProfile {
    /// Collects a full [`HardwareProfile`] without failing when NVML or NVIDIA GPUs are absent.
    ///
    /// Note: performs synchronous OS/NVML queries; call inside `tokio::task::spawn_blocking`
    /// when invoked from an async runtime.
    pub fn collect(
        vram: &dyn VramProvider,
        host_tel: &dyn HostTelemetry,
        configured_gpu_index: Option<u32>,
    ) -> Self {
        let host = host_tel.query_host();
        Self::from_raw(vram, host, configured_gpu_index)
    }

    fn from_raw(
        vram: &dyn VramProvider,
        host: HostInfo,
        configured_gpu_index: Option<u32>,
    ) -> Self {
        let (nvml_available, nvml_error, raw_gpus, driver_version) = match vram.list_gpus() {
            Ok(list) if !list.is_empty() => {
                let drv = vram.driver_version().ok().flatten();
                (true, None, list, drv)
            }
            Ok(_) => (false, None, Vec::new(), None),
            Err(e) => (false, Some(format!("{e:#}")), Vec::new(), None),
        };

        let selected_gpu_index = if raw_gpus.is_empty() {
            None
        } else {
            Some(select_gpu_index(configured_gpu_index, &raw_gpus))
        };

        let gpus: Vec<GpuProfile> = raw_gpus
            .into_iter()
            .map(|g: VramInfo| {
                let selected = selected_gpu_index == Some(g.index);
                let temperature_c = vram.temperature_c(g.index).ok().flatten();
                GpuProfile {
                    index: g.index,
                    vendor: g.vendor,
                    name: g.name,
                    total_bytes: g.total_bytes,
                    used_bytes: g.used_bytes,
                    free_bytes: g.free_bytes,
                    vram_tier: VramTier::from_vram_bytes(g.total_bytes),
                    compute_capability: g.compute_capability,
                    driver_version: driver_version.clone(),
                    temperature_c,
                    source: g.source,
                    selected,
                }
            })
            .collect();

        let selected_gpu = gpus.iter().find(|g| g.selected).or_else(|| gpus.first());

        let (est_t, est_tb) = compute_auto_threads(&host);
        let cpu = CpuProfile {
            model: host.cpu_model,
            physical_cores: host.physical_cores,
            logical_cores: host.logical_cores,
            base_freq_mhz: host.base_freq_mhz,
            isa_features: host.isa_features,
            estimated_threads: est_t,
            estimated_threads_batch: est_tb,
        };

        let memory = MemoryProfile {
            total_ram_bytes: host.total_ram_bytes,
            available_ram_bytes: host.available_ram_bytes,
        };

        let mut backends = Vec::new();
        if let Some(gpu) = selected_gpu {
            let cc_detail = gpu
                .compute_capability
                .map(|(maj, min)| format!("{} (sm_{maj}{min})", gpu.name))
                .unwrap_or_else(|| gpu.name.clone());
            backends.push(BackendProfile {
                kind: BackendKind::Cuda,
                available: true,
                detail: Some(cc_detail),
            });
        }
        backends.push(BackendProfile {
            kind: BackendKind::Cpu,
            available: true,
            detail: Some(if cpu.isa_features.is_empty() {
                format!(
                    "{} physical / {} logical cores",
                    cpu.physical_cores, cpu.logical_cores
                )
            } else {
                format!(
                    "{} physical / {} logical cores ({})",
                    cpu.physical_cores,
                    cpu.logical_cores,
                    cpu.isa_features.join(", ")
                )
            }),
        });

        let fingerprint = HardwareFingerprint::from_components(
            selected_gpu.map(|g| g.name.as_str()),
            selected_gpu.map(|g| g.total_bytes / MIB),
            selected_gpu.and_then(|g| g.driver_version.as_deref()),
            cpu.model.as_deref(),
            cpu.physical_cores,
            cpu.logical_cores,
            memory.total_ram_bytes / MIB,
        );

        Self {
            nvml_available,
            nvml_error,
            gpus,
            selected_gpu_index,
            cpu,
            memory,
            backends,
            fingerprint,
        }
    }

    pub fn selected_gpu(&self) -> Option<&GpuProfile> {
        self.gpus
            .iter()
            .find(|g| g.selected)
            .or_else(|| self.gpus.first())
    }

    /// Returns the [`VramTier`] of the selected primary GPU, or [`VramTier::CpuOnly`].
    pub fn primary_vram_tier(&self) -> VramTier {
        self.selected_gpu()
            .map(|g| g.vram_tier)
            .unwrap_or(VramTier::CpuOnly)
    }

    pub fn has_backend(&self, kind: BackendKind) -> bool {
        self.backends.iter().any(|b| b.kind == kind && b.available)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::MockHostTelemetry;
    use crate::vram::{MockVramProvider, UnavailableVramProvider};

    #[test]
    fn graceful_fallback_when_nvml_missing_returns_cpu_backend() {
        let vram = UnavailableVramProvider::new("nvml.dll not found");
        let host = MockHostTelemetry::from_mb(16384, 10000, 6, 12).with_cpu_details(
            Some("AMD Ryzen 5 5600X".into()),
            Some(3700),
            vec!["AVX2".into(), "FMA".into()],
        );
        let profile = HardwareProfile::collect(&vram, &host, None);

        assert!(!profile.nvml_available);
        assert!(profile
            .nvml_error
            .as_deref()
            .is_some_and(|e| e.contains("nvml.dll")));
        assert!(profile.gpus.is_empty());
        assert_eq!(profile.selected_gpu_index, None);
        assert!(!profile.has_backend(BackendKind::Cuda));
        assert!(profile.has_backend(BackendKind::Cpu));
        assert_eq!(profile.cpu.model.as_deref(), Some("AMD Ryzen 5 5600X"));
        assert_eq!(profile.cpu.base_freq_mhz, Some(3700));
        assert_eq!(profile.cpu.isa_features, vec!["AVX2", "FMA"]);
        assert_eq!(profile.fingerprint.hash.len(), 16);
    }

    #[test]
    fn fingerprint_is_stable_and_changes_with_hardware() {
        let h1 = MockHostTelemetry::from_mb(16384, 10000, 6, 12).with_cpu_details(
            Some("Intel i5-12400".into()),
            Some(2500),
            vec!["AVX2".into()],
        );
        let v1 =
            MockVramProvider::from_mb("RTX 3080 Ti", 12288, 9000).with_compute_capability(8, 6);
        let p1 = HardwareProfile::collect(&v1, &h1, None);
        let p2 = HardwareProfile::collect(&v1, &h1, None);
        assert_eq!(p1.fingerprint, p2.fingerprint);

        let v2 = MockVramProvider::from_mb("RTX 4090", 24576, 20000).with_compute_capability(8, 9);
        let p3 = HardwareProfile::collect(&v2, &h1, None);
        assert_ne!(p1.fingerprint.hash, p3.fingerprint.hash);
        assert!(p1.has_backend(BackendKind::Cuda));
        assert!(p1.has_backend(BackendKind::Cpu));
        assert_eq!(
            p1.selected_gpu().and_then(|g| g.compute_capability),
            Some((8, 6))
        );
    }
}
