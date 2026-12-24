use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result};
use nvml_wrapper::enum_wrappers::device::TemperatureSensor;
use nvml_wrapper::enums::device::UsedGpuMemory;
use nvml_wrapper::error::NvmlError;
use nvml_wrapper::Nvml;
use serde::Serialize;

const MIB: u64 = 1024 * 1024;

/// Origin of a GPU process reported by NVML.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuProcessKind {
    Graphics,
    Compute,
    Both,
}

impl GpuProcessKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Graphics => "graphics",
            Self::Compute => "compute",
            Self::Both => "both",
        }
    }
}

/// GPU process record enriched with its NVML queue source (`graphics`, `compute`, or `both`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DetailedGpuProcess {
    pub pid: u32,
    pub used_memory_bytes: Option<u64>,
    pub kind: GpuProcessKind,
}

fn merge_used_memory(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

/// Merges NVML graphics and compute process lists, deduplicating by PID and taking the max memory.
pub fn merge_gpu_processes_detailed(
    graphics: &[GpuProcess],
    compute: &[GpuProcess],
) -> Vec<DetailedGpuProcess> {
    let mut map: BTreeMap<u32, DetailedGpuProcess> = BTreeMap::new();
    for p in graphics {
        map.entry(p.pid)
            .and_modify(|e| {
                e.used_memory_bytes = merge_used_memory(e.used_memory_bytes, p.used_memory_bytes);
            })
            .or_insert(DetailedGpuProcess {
                pid: p.pid,
                used_memory_bytes: p.used_memory_bytes,
                kind: GpuProcessKind::Graphics,
            });
    }
    for p in compute {
        map.entry(p.pid)
            .and_modify(|e| {
                e.used_memory_bytes = merge_used_memory(e.used_memory_bytes, p.used_memory_bytes);
                if e.kind == GpuProcessKind::Graphics {
                    e.kind = GpuProcessKind::Both;
                }
            })
            .or_insert(DetailedGpuProcess {
                pid: p.pid,
                used_memory_bytes: p.used_memory_bytes,
                kind: GpuProcessKind::Compute,
            });
    }
    map.into_values().collect()
}

/// Merges graphics and compute lists into deduplicated [`GpuProcess`] entries.
pub fn merge_gpu_processes(graphics: &[GpuProcess], compute: &[GpuProcess]) -> Vec<GpuProcess> {
    merge_gpu_processes_detailed(graphics, compute)
        .into_iter()
        .map(|p| GpuProcess {
            pid: p.pid,
            used_memory_bytes: p.used_memory_bytes,
        })
        .collect()
}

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

    /// Lists running CUDA compute processes on the GPU (PyTorch, ComfyUI, Blender CUDA, Ollama, etc.).
    fn query_compute_processes(&self, _index: u32) -> Result<Vec<GpuProcess>> {
        Ok(Vec::new())
    }

    /// Lists merged graphics + compute processes, deduplicated by PID with max memory and source kind.
    fn query_all_processes(&self, index: u32) -> Result<Vec<DetailedGpuProcess>> {
        let g = self.query_graphics_processes(index).unwrap_or_default();
        let c = self.query_compute_processes(index).unwrap_or_default();
        Ok(merge_gpu_processes_detailed(&g, &c))
    }
}

/// Picks the GPU index to use: explicit `configured` index, otherwise the GPU with the
/// largest total VRAM (ties broken by lowest index; fallback `0` if list is empty).
pub fn select_gpu_index(configured: Option<u32>, gpus: &[VramInfo]) -> u32 {
    if let Some(idx) = configured {
        return idx;
    }
    gpus.iter()
        .max_by(|a, b| {
            a.total_bytes
                .cmp(&b.total_bytes)
                .then_with(|| b.index.cmp(&a.index))
        })
        .map(|g| g.index)
        .unwrap_or(0)
}

static NVML_CACHE: OnceLock<Mutex<Option<Nvml>>> = OnceLock::new();

fn should_reinit_nvml(err: &NvmlError) -> bool {
    matches!(
        err,
        NvmlError::Uninitialized
            | NvmlError::DriverNotLoaded
            | NvmlError::GpuLost
            | NvmlError::Unknown
            | NvmlError::OperatingSystem
            | NvmlError::ResetRequired
    )
}

pub struct NvmlProvider;

impl NvmlProvider {
    /// Runs `f` with a process-wide cached `Nvml` handle, lazily initializing once and
    /// reinitializing only when the driver reports a fatal handle error.
    fn with_nvml<T, F>(f: F) -> Result<T>
    where
        F: Fn(&Nvml) -> std::result::Result<T, NvmlError>,
    {
        let cell = NVML_CACHE.get_or_init(|| Mutex::new(None));
        let mut guard = cell.lock().unwrap_or_else(|poisoned| poisoned.into_inner());

        for attempt in 0..2 {
            if guard.is_none() {
                let nvml = Nvml::init()
                    .context("failed to initialize NVML (is the NVIDIA driver installed?)")?;
                *guard = Some(nvml);
            }
            let nvml_ref = guard.as_ref().expect("NVML handle initialized");
            match f(nvml_ref) {
                Ok(val) => return Ok(val),
                Err(err) if attempt == 0 && should_reinit_nvml(&err) => {
                    *guard = None;
                    continue;
                }
                Err(err) => return Err(anyhow::Error::new(err)),
            }
        }
        anyhow::bail!("NVML handle reinitialization exhausted")
    }
}

impl VramProvider for NvmlProvider {
    fn query_gpu(&self, index: u32) -> Result<VramInfo> {
        Self::with_nvml(|nvml| {
            let device = nvml.device_by_index(index)?;
            let name = device
                .name()
                .unwrap_or_else(|_| format!("GPU #{index}"))
                .trim()
                .to_string();
            let mem = device.memory_info()?;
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
        })
        .with_context(|| format!("failed to query NVML device #{index}"))
    }

    fn list_gpus(&self) -> Result<Vec<VramInfo>> {
        Self::with_nvml(|nvml| {
            let count = nvml.device_count()?;
            let mut gpus = Vec::with_capacity(count as usize);
            for index in 0..count {
                let device = nvml.device_by_index(index)?;
                let name = device
                    .name()
                    .unwrap_or_else(|_| format!("GPU #{index}"))
                    .trim()
                    .to_string();
                let mem = device.memory_info()?;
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
        })
        .context("failed to list NVML devices")
    }

    fn driver_version(&self) -> Result<Option<String>> {
        Self::with_nvml(|nvml| Ok(nvml.sys_driver_version().ok()))
    }

    fn temperature_c(&self, index: u32) -> Result<Option<u32>> {
        Self::with_nvml(|nvml| {
            let device = nvml.device_by_index(index)?;
            Ok(device.temperature(TemperatureSensor::Gpu).ok())
        })
        .with_context(|| format!("failed to query temperature on GPU #{index}"))
    }

    fn query_graphics_processes(&self, index: u32) -> Result<Vec<GpuProcess>> {
        let detailed = self.query_all_processes(index)?;
        Ok(detailed
            .into_iter()
            .map(|p| GpuProcess {
                pid: p.pid,
                used_memory_bytes: p.used_memory_bytes,
            })
            .collect())
    }

    fn query_compute_processes(&self, index: u32) -> Result<Vec<GpuProcess>> {
        Self::with_nvml(|nvml| {
            let device = nvml.device_by_index(index)?;
            let procs = device.running_compute_processes()?;
            Ok(procs
                .into_iter()
                .map(|p| GpuProcess {
                    pid: p.pid,
                    used_memory_bytes: map_used_gpu_memory(p.used_gpu_memory),
                })
                .collect())
        })
        .with_context(|| format!("failed to query compute processes on GPU #{index}"))
    }

    fn query_all_processes(&self, index: u32) -> Result<Vec<DetailedGpuProcess>> {
        Self::with_nvml(|nvml| {
            let device = nvml.device_by_index(index)?;
            let g_res = device.running_graphics_processes();
            let c_res = device.running_compute_processes();

            if let (Err(ge), Err(ce)) = (&g_res, &c_res) {
                if should_reinit_nvml(ge) {
                    return Err(NvmlError::Unknown);
                }
                if should_reinit_nvml(ce) {
                    return Err(NvmlError::Unknown);
                }
            }

            let graphics: Vec<GpuProcess> = g_res
                .unwrap_or_default()
                .into_iter()
                .map(|p| GpuProcess {
                    pid: p.pid,
                    used_memory_bytes: map_used_gpu_memory(p.used_gpu_memory),
                })
                .collect();
            let compute: Vec<GpuProcess> = c_res
                .unwrap_or_default()
                .into_iter()
                .map(|p| GpuProcess {
                    pid: p.pid,
                    used_memory_bytes: map_used_gpu_memory(p.used_gpu_memory),
                })
                .collect();
            Ok(merge_gpu_processes_detailed(&graphics, &compute))
        })
        .with_context(|| format!("failed to query GPU processes on GPU #{index}"))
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
        assert_eq!(
            map_used_gpu_memory(UsedGpuMemory::Used(512 * MIB)),
            Some(512 * MIB)
        );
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
