use anyhow::{Context, Result};
use nvml_wrapper::enum_wrappers::device::TemperatureSensor;
use nvml_wrapper::enums::device::UsedGpuMemory;
use nvml_wrapper::Nvml;
use serde::Serialize;

const MIB: u64 = 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GpuProcess {
    pub pid: u32,
    /// `None` when Windows WDDM reports `UsedGpuMemory::Unavailable`.
    pub used_memory_bytes: Option<u64>,
}

/// Converts NVML `UsedGpuMemory` safely without dropping processes on Windows WDDM.
pub fn map_used_gpu_memory(mem: UsedGpuMemory) -> Option<u64> {
    match mem {
        UsedGpuMemory::Used(bytes) => Some(bytes),
        UsedGpuMemory::Unavailable => None,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct VramInfo {
    pub index: u32,
    pub vendor: String,
    pub name: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub used_bytes: u64,
    /// CUDA Compute Capability `(major, minor)` reported by NVML, if available.
    pub compute_capability: Option<(i32, i32)>,
    pub source: String,
}

pub trait VramProvider: Send + Sync {
    fn query_gpu(&self, index: u32) -> Result<VramInfo>;

    /// Lists all detected NVIDIA GPUs (default returns only index 0 via `query_gpu`).
    fn list_gpus(&self) -> Result<Vec<VramInfo>> {
        Ok(vec![self.query_gpu(0)?])
    }

    /// Returns the NVIDIA driver version string if available.
    fn driver_version(&self) -> Result<Option<String>> {
        Ok(None)
    }

    /// Returns GPU core temperature in Celsius if supported by the provider/driver.
    fn temperature_c(&self, _index: u32) -> Result<Option<u32>> {
        Ok(None)
    }

    /// Lists running graphics/3D processes on the GPU (used for Auto-Yield in Stage 3).
    /// Processes reporting `UsedGpuMemory::Unavailable` on Windows WDDM are preserved with `None`.
    fn query_graphics_processes(&self, _index: u32) -> Result<Vec<GpuProcess>> {
        Ok(Vec::new())
    }
}

/// Picks the GPU index to use: explicit `configured` index, otherwise the GPU with the
/// largest total VRAM (ties broken by lowest index; fallback `0` if list is empty).
pub fn select_gpu_index(configured: Option<u32>, gpus: &[VramInfo]) -> u32 {
    if let Some(idx) = configured {
        return idx;
    }
    gpus.iter()
        .max_by(|a, b| a.total_bytes.cmp(&b.total_bytes).then_with(|| b.index.cmp(&a.index)))
        .map(|g| g.index)
        .unwrap_or(0)
}

pub struct NvmlProvider;

impl VramProvider for NvmlProvider {
    fn query_gpu(&self, index: u32) -> Result<VramInfo> {
        let nvml = Nvml::init().context("failed to initialize NVML (is the NVIDIA driver installed?)")?;
        let device = nvml
            .device_by_index(index)
            .with_context(|| format!("failed to get NVML device #{index}"))?;

        let name = device
            .name()
            .unwrap_or_else(|_| format!("GPU #{index}"))
            .trim()
            .to_string();

        // nvml-wrapper v0.10 MemoryInfo reports total/free/used in bytes (u64).
        let mem = device
            .memory_info()
            .with_context(|| format!("failed to read memory info on GPU #{index}"))?;
        let compute_capability = device
            .cuda_compute_capability()
            .ok()
            .map(|cc| (cc.major, cc.minor));

        Ok(VramInfo {
            index,
            vendor: "NVIDIA".to_string(),
            name,
            total_bytes: mem.total,
            free_bytes: mem.free,
            used_bytes: mem.used,
            compute_capability,
            source: "nvml".to_string(),
        })
    }

    fn list_gpus(&self) -> Result<Vec<VramInfo>> {
        let nvml = Nvml::init().context("failed to initialize NVML (is the NVIDIA driver installed?)")?;
        let count = nvml
            .device_count()
            .context("failed to query NVML device count")?;
        let mut gpus = Vec::with_capacity(count as usize);
        for index in 0..count {
            let device = nvml
                .device_by_index(index)
                .with_context(|| format!("failed to get NVML device #{index}"))?;
            let name = device
                .name()
                .unwrap_or_else(|_| format!("GPU #{index}"))
                .trim()
                .to_string();
            let mem = device
                .memory_info()
                .with_context(|| format!("failed to read memory info on GPU #{index}"))?;
            let compute_capability = device
                .cuda_compute_capability()
                .ok()
                .map(|cc| (cc.major, cc.minor));
            gpus.push(VramInfo {
                index,
                vendor: "NVIDIA".to_string(),
                name,
                total_bytes: mem.total,
                free_bytes: mem.free,
                used_bytes: mem.used,
                compute_capability,
                source: "nvml".to_string(),
            });
        }
        Ok(gpus)
    }

    fn driver_version(&self) -> Result<Option<String>> {
        let nvml = Nvml::init().context("failed to initialize NVML (is the NVIDIA driver installed?)")?;
        Ok(nvml.sys_driver_version().ok())
    }

    fn temperature_c(&self, index: u32) -> Result<Option<u32>> {
        let nvml = Nvml::init().context("failed to initialize NVML (is the NVIDIA driver installed?)")?;
        let device = nvml
            .device_by_index(index)
            .with_context(|| format!("failed to get NVML device #{index}"))?;
        Ok(device.temperature(TemperatureSensor::Gpu).ok())
    }

    fn query_graphics_processes(&self, index: u32) -> Result<Vec<GpuProcess>> {
        let nvml = Nvml::init().context("failed to initialize NVML (is the NVIDIA driver installed?)")?;
        let device = nvml
            .device_by_index(index)
            .with_context(|| format!("failed to get NVML device #{index}"))?;

        let procs = device
            .running_graphics_processes()
            .with_context(|| format!("failed to query graphics processes on GPU #{index}"))?;

        Ok(procs
            .into_iter()
            .map(|p| GpuProcess {
                pid: p.pid,
                used_memory_bytes: map_used_gpu_memory(p.used_gpu_memory),
            })
            .collect())
    }
}

/// Provider simulating missing NVML library (`nvml.dll`/`libnvidia-ml.so`) or absent NVIDIA GPU.
#[derive(Debug, Clone)]
pub struct UnavailableVramProvider {
    pub reason: String,
}

impl UnavailableVramProvider {
    pub fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
        }
    }
}

impl Default for UnavailableVramProvider {
    fn default() -> Self {
        Self::new("NVML library unavailable (no NVIDIA driver/GPU detected)")
    }
}

impl VramProvider for UnavailableVramProvider {
    fn query_gpu(&self, _index: u32) -> Result<VramInfo> {
        anyhow::bail!("{}", self.reason)
    }

    fn list_gpus(&self) -> Result<Vec<VramInfo>> {
        anyhow::bail!("{}", self.reason)
    }
}

pub struct MockVramProvider {
    pub info: VramInfo,
}

impl MockVramProvider {
    pub fn from_mb(name: impl Into<String>, total_mb: u64, free_mb: u64) -> Self {
        let total_bytes = total_mb.saturating_mul(MIB);
        let free_bytes = free_mb.saturating_mul(MIB).min(total_bytes);
        Self {
            info: VramInfo {
                index: 0,
                vendor: "NVIDIA".to_string(),
                name: name.into(),
                total_bytes,
                free_bytes,
                used_bytes: total_bytes.saturating_sub(free_bytes),
                compute_capability: None,
                source: "mock".to_string(),
            },
        }
    }

    pub fn with_compute_capability(mut self, major: i32, minor: i32) -> Self {
        self.info.compute_capability = Some((major, minor));
        self
    }
}

impl VramProvider for MockVramProvider {
    fn query_gpu(&self, index: u32) -> Result<VramInfo> {
        Ok(VramInfo {
            index,
            ..self.info.clone()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_from_mb_computes_used() {
        let p = MockVramProvider::from_mb("Mock GPU", 8192, 2048);
        assert_eq!(p.info.total_bytes, 8192 * MIB);
        assert_eq!(p.info.free_bytes, 2048 * MIB);
        assert_eq!(p.info.used_bytes, 6144 * MIB);
        assert_eq!(p.info.source, "mock");
        assert_eq!(p.info.name, "Mock GPU");

        let over = MockVramProvider::from_mb("X", 1024, 4096);
        assert_eq!(over.info.free_bytes, 1024 * MIB);
        assert_eq!(over.info.used_bytes, 0);
    }

    #[test]
    fn unavailable_wddm_gpu_memory_keeps_process() {
        assert_eq!(map_used_gpu_memory(UsedGpuMemory::Used(512 * MIB)), Some(512 * MIB));
        assert_eq!(map_used_gpu_memory(UsedGpuMemory::Unavailable), None);
    }

    #[test]
    fn select_gpu_index_picks_explicit_or_largest_vram() {
        let gpus = vec![
            VramInfo {
                index: 0,
                vendor: "NVIDIA".into(),
                name: "RTX 3060".into(),
                total_bytes: 6144 * MIB,
                free_bytes: 5000 * MIB,
                used_bytes: 1144 * MIB,
                compute_capability: Some((8, 6)),
                source: "mock".into(),
            },
            VramInfo {
                index: 1,
                vendor: "NVIDIA".into(),
                name: "RTX 3080 Ti".into(),
                total_bytes: 12288 * MIB,
                free_bytes: 10000 * MIB,
                used_bytes: 2288 * MIB,
                compute_capability: Some((8, 6)),
                source: "mock".into(),
            },
        ];
        assert_eq!(select_gpu_index(None, &gpus), 1);
        assert_eq!(select_gpu_index(Some(0), &gpus), 0);
        assert_eq!(select_gpu_index(None, &[]), 0);
    }
}
