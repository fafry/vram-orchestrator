//! Host system telemetry (physical/available RAM, CPU topology, model, frequency, and ISA).
//!
//! Uses only OS-native APIs (`GlobalMemoryStatusEx`, `GetLogicalProcessorInformationEx`, and
//! `RegQueryValueExW` on Windows; `/proc/meminfo`, `/proc/cpuinfo`, and sysfs topology on Unix)
//! with zero extra DLL dependencies and no subprocess spawning.

use serde::Serialize;
use std::sync::OnceLock;

pub const MIB: u64 = 1024 * 1024;

#[derive(Debug, Clone)]
struct StaticCpuInfo {
    logical_cores: u32,
    physical_cores: u32,
    cpu_model: Option<String>,
    base_freq_mhz: Option<u32>,
    isa_features: Vec<String>,
}

fn cached_static_cpu_info() -> &'static StaticCpuInfo {
    static CACHE: OnceLock<StaticCpuInfo> = OnceLock::new();
    CACHE.get_or_init(|| {
        let logical_cores = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(1)
            .max(1);
        let physical_cores = detect_physical_cores(logical_cores);
        let (cpu_model, base_freq_mhz) = detect_cpu_identity();
        let isa_features = detect_isa_features();
        StaticCpuInfo {
            logical_cores,
            physical_cores,
            cpu_model,
            base_freq_mhz,
            isa_features,
        }
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct HostInfo {
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub physical_cores: u32,
    pub logical_cores: u32,
    /// Detected CPU model string (Windows registry `ProcessorNameString` / Linux `/proc/cpuinfo`).
    pub cpu_model: Option<String>,
    /// Detected base CPU clock in MHz, when exposed by the OS.
    pub base_freq_mhz: Option<u32>,
    /// Runtime-detected x86/x86_64 SIMD instruction sets (`AVX2`, `FMA`, `AVX512F`).
    pub isa_features: Vec<String>,
}

pub trait HostTelemetry: Send + Sync {
    fn query_host(&self) -> HostInfo;
}

#[derive(Debug, Default)]
pub struct RealHostTelemetry;

impl HostTelemetry for RealHostTelemetry {
    fn query_host(&self) -> HostInfo {
        let cpu = cached_static_cpu_info();
        let (total_ram_bytes, available_ram_bytes) = detect_ram_bytes();
        HostInfo {
            total_ram_bytes,
            available_ram_bytes,
            physical_cores: cpu.physical_cores,
            logical_cores: cpu.logical_cores,
            cpu_model: cpu.cpu_model.clone(),
            base_freq_mhz: cpu.base_freq_mhz,
            isa_features: cpu.isa_features.clone(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct MockHostTelemetry {
    info: HostInfo,
}

impl MockHostTelemetry {
    pub fn from_mb(
        total_mb: u64,
        available_mb: u64,
        physical_cores: u32,
        logical_cores: u32,
    ) -> Self {
        Self {
            info: HostInfo {
                total_ram_bytes: total_mb.saturating_mul(MIB),
                available_ram_bytes: available_mb.saturating_mul(MIB),
                physical_cores: physical_cores.max(1),
                logical_cores: logical_cores.max(1),
                cpu_model: None,
                base_freq_mhz: None,
                isa_features: Vec::new(),
            },
        }
    }

    pub fn with_cpu_details(
        mut self,
        cpu_model: Option<String>,
        base_freq_mhz: Option<u32>,
        isa_features: Vec<String>,
    ) -> Self {
        self.info.cpu_model = cpu_model;
        self.info.base_freq_mhz = base_freq_mhz;
        self.info.isa_features = isa_features;
        self
    }
}

impl HostTelemetry for MockHostTelemetry {
    fn query_host(&self) -> HostInfo {
        self.info.clone()
    }
}

fn detect_isa_features() -> Vec<String> {
    let mut features = Vec::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            features.push("AVX2".to_string());
        }
        if std::arch::is_x86_feature_detected!("fma") {
            features.push("FMA".to_string());
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            features.push("AVX512F".to_string());
        }
    }
    features
}

#[cfg(windows)]
fn detect_ram_bytes() -> (u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok != 0 {
        (status.ullTotalPhys, status.ullAvailPhys)
    } else {
        (0, 0)
    }
}

#[cfg(windows)]
fn detect_physical_cores(logical_fallback: u32) -> u32 {
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationProcessorCore,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };

    let mut needed: u32 = 0;
    unsafe {
        GetLogicalProcessorInformationEx(RelationProcessorCore, std::ptr::null_mut(), &mut needed);
    }
    if needed == 0 {
        return (logical_fallback / 2).max(1);
    }

    // Allocate aligned buffer in u64 words so pointer casts respect struct alignment.
    let words = (needed as usize).div_ceil(std::mem::size_of::<u64>());
    let mut buf = vec![0u64; words];
    let ok = unsafe {
        GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            buf.as_mut_ptr()
                .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(),
            &mut needed,
        )
    };
    if ok == 0 {
        return (logical_fallback / 2).max(1);
    }

    let bytes = buf.as_ptr().cast::<u8>();
    let total = needed as usize;
    let header_min = std::mem::size_of::<i32>() + std::mem::size_of::<u32>();
    let mut offset = 0usize;
    let mut cores = 0u32;
    while offset.saturating_add(header_min) <= total {
        // SAFETY: `offset + header_min <= total <= buf.len() * 8`; use read_unaligned because
        // variable-sized entries are not guaranteed to match full struct alignment.
        let rel = unsafe { std::ptr::read_unaligned(bytes.add(offset).cast::<i32>()) };
        let size = unsafe {
            std::ptr::read_unaligned(bytes.add(offset + std::mem::size_of::<i32>()).cast::<u32>())
        } as usize;
        if size < header_min || offset.saturating_add(size) > total {
            break;
        }
        if rel == RelationProcessorCore {
            cores = cores.saturating_add(1);
        }
        offset += size;
    }

    if cores > 0 {
        cores
    } else {
        (logical_fallback / 2).max(1)
    }
}

#[cfg(unix)]
fn detect_ram_bytes() -> (u64, u64) {
    let mut total = 0u64;
    let mut avail = 0u64;
    if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    total = kb.saturating_mul(1024);
                }
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    avail = kb.saturating_mul(1024);
                }
            }
        }
    }
    // Respect Linux container cgroup v2 memory limits when smaller than physical RAM.
    if let Some((cg_max, cg_cur)) = read_cgroup_v2_memory() {
        if total == 0 || cg_max < total {
            total = cg_max;
            let cg_avail = cg_max.saturating_sub(cg_cur);
            if avail == 0 || cg_avail < avail {
                avail = cg_avail;
            }
        }
    }
    (total, avail)
}

#[cfg(unix)]
fn read_cgroup_v2_memory() -> Option<(u64, u64)> {
    let raw_max = std::fs::read_to_string("/sys/fs/cgroup/memory.max").ok()?;
    let trimmed = raw_max.trim();
    if trimmed == "max" || trimmed.is_empty() {
        return None;
    }
    let max_bytes = trimmed.parse::<u64>().ok()?;
    if max_bytes == 0 {
        return None;
    }
    let cur_bytes = std::fs::read_to_string("/sys/fs/cgroup/memory.current")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0);
    Some((max_bytes, cur_bytes))
}

#[cfg(unix)]
fn detect_physical_cores(logical_fallback: u32) -> u32 {
    let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") else {
        return (logical_fallback / 2).max(1);
    };
    let mut unique = std::collections::BTreeSet::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if let Some(rest) = name_str.strip_prefix("cpu") {
            if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                let topo = entry.path().join("topology/thread_siblings_list");
                if let Ok(s) = std::fs::read_to_string(topo) {
                    let trimmed = s.trim().to_string();
                    if !trimmed.is_empty() {
                        unique.insert(trimmed);
                    }
                }
            }
        }
    }
    if !unique.is_empty() {
        unique.len() as u32
    } else {
        (logical_fallback / 2).max(1)
    }
}

#[cfg(windows)]
fn detect_cpu_identity() -> (Option<String>, Option<u32>) {
    use windows_sys::Win32::System::Registry::{
        RegCloseKey, RegOpenKeyExW, RegQueryValueExW, HKEY, HKEY_LOCAL_MACHINE, KEY_READ,
        REG_DWORD, REG_SZ,
    };

    let subkey: Vec<u16> = "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0\0"
        .encode_utf16()
        .collect();
    let mut hkey: HKEY = std::ptr::null_mut();
    // SAFETY: read-only registry open on well-known HKLM CPU key.
    let status =
        unsafe { RegOpenKeyExW(HKEY_LOCAL_MACHINE, subkey.as_ptr(), 0, KEY_READ, &mut hkey) };
    if status != 0 || hkey.is_null() {
        return (None, None);
    }

    // Read ProcessorNameString (REG_SZ).
    let name_val: Vec<u16> = "ProcessorNameString\0".encode_utf16().collect();
    let mut value_type: u32 = 0;
    let mut byte_len: u32 = 0;
    let mut cpu_model = None;
    let q1 = unsafe {
        RegQueryValueExW(
            hkey,
            name_val.as_ptr(),
            std::ptr::null(),
            &mut value_type,
            std::ptr::null_mut(),
            &mut byte_len,
        )
    };
    if q1 == 0 && value_type == REG_SZ && byte_len > 0 && byte_len <= 4096 {
        let mut buf = vec![0u16; (byte_len as usize).div_ceil(2)];
        let mut actual_len = (buf.len() * 2) as u32;
        let q2 = unsafe {
            RegQueryValueExW(
                hkey,
                name_val.as_ptr(),
                std::ptr::null(),
                &mut value_type,
                buf.as_mut_ptr().cast::<u8>(),
                &mut actual_len,
            )
        };
        if q2 == 0 && value_type == REG_SZ {
            let u16_len = (actual_len as usize) / 2;
            let slice = &buf[..u16_len.min(buf.len())];
            let end = slice.iter().position(|&c| c == 0).unwrap_or(slice.len());
            let trimmed = String::from_utf16_lossy(&slice[..end]).trim().to_string();
            if !trimmed.is_empty() {
                cpu_model = Some(trimmed);
            }
        }
    }

    // Read ~MHz (REG_DWORD).
    let mhz_val: Vec<u16> = "~MHz\0".encode_utf16().collect();
    let mut mhz_type: u32 = 0;
    let mut mhz_raw: u32 = 0;
    let mut mhz_len: u32 = std::mem::size_of::<u32>() as u32;
    let q_mhz = unsafe {
        RegQueryValueExW(
            hkey,
            mhz_val.as_ptr(),
            std::ptr::null(),
            &mut mhz_type,
            (&mut mhz_raw as *mut u32).cast::<u8>(),
            &mut mhz_len,
        )
    };
    let base_freq_mhz = if q_mhz == 0 && mhz_type == REG_DWORD && mhz_raw > 0 {
        Some(mhz_raw)
    } else {
        None
    };

    // SAFETY: closes the opened registry handle unconditionally.
    unsafe {
        RegCloseKey(hkey);
    }
    (cpu_model, base_freq_mhz)
}

#[cfg(unix)]
fn detect_cpu_identity() -> (Option<String>, Option<u32>) {
    let mut cpu_model = None;
    let mut base_freq_mhz = None;

    if let Ok(content) = std::fs::read_to_string("/proc/cpuinfo") {
        let mut arm_model_fallback = None;
        for line in content.lines() {
            if cpu_model.is_none() {
                if let Some(rest) = line.strip_prefix("model name") {
                    if let Some((_, val)) = rest.split_once(':') {
                        let trimmed = val.trim();
                        if !trimmed.is_empty() {
                            cpu_model = Some(trimmed.to_string());
                        }
                    }
                } else if arm_model_fallback.is_none() {
                    if let Some(rest) = line
                        .strip_prefix("Model")
                        .or_else(|| line.strip_prefix("Hardware"))
                    {
                        if let Some((_, val)) = rest.split_once(':') {
                            let trimmed = val.trim();
                            if !trimmed.is_empty() {
                                arm_model_fallback = Some(trimmed.to_string());
                            }
                        }
                    }
                }
            }
            if base_freq_mhz.is_none() {
                if let Some(rest) = line.strip_prefix("cpu MHz") {
                    if let Some((_, val)) = rest.split_once(':') {
                        if let Ok(mhz) = val.trim().parse::<f64>() {
                            if mhz.is_finite() && mhz > 0.0 {
                                base_freq_mhz = Some(mhz.round() as u32);
                            }
                        }
                    }
                }
            }
            if cpu_model.is_some() && base_freq_mhz.is_some() {
                break;
            }
        }
        if cpu_model.is_none() {
            cpu_model = arm_model_fallback;
        }
    }

    if base_freq_mhz.is_none() {
        if let Ok(raw) =
            std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/base_frequency")
        {
            if let Ok(khz) = raw.trim().parse::<u64>() {
                if khz > 0 {
                    base_freq_mhz = Some((khz / 1000) as u32);
                }
            }
        }
    }

    (cpu_model, base_freq_mhz)
}

#[cfg(not(any(windows, unix)))]
fn detect_ram_bytes() -> (u64, u64) {
    (0, 0)
}

#[cfg(not(any(windows, unix)))]
fn detect_physical_cores(logical_fallback: u32) -> u32 {
    (logical_fallback / 2).max(1)
}

#[cfg(not(any(windows, unix)))]
fn detect_cpu_identity() -> (Option<String>, Option<u32>) {
    (None, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_host_telemetry_returns_sane_values() {
        let info = RealHostTelemetry.query_host();
        assert!(info.logical_cores >= 1);
        assert!(info.physical_cores >= 1);
        assert!(info.physical_cores <= info.logical_cores);
        #[cfg(any(windows, unix))]
        {
            assert!(info.total_ram_bytes > 0);
            assert!(info.available_ram_bytes <= info.total_ram_bytes);
        }
    }
}
