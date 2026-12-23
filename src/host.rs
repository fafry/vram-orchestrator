//! Host system telemetry (physical/available RAM and CPU core counts).
//!
//! Uses only OS-native APIs (`GlobalMemoryStatusEx` and `GetLogicalProcessorInformationEx`
//! on Windows; `/proc/meminfo` and sysfs topology on Unix) with zero extra DLL dependencies.

use serde::Serialize;

pub const MIB: u64 = 1024 * 1024;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct HostInfo {
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub physical_cores: u32,
    pub logical_cores: u32,
}

pub trait HostTelemetry: Send + Sync {
    fn query_host(&self) -> HostInfo;
}

#[derive(Debug, Default)]
pub struct RealHostTelemetry;

impl HostTelemetry for RealHostTelemetry {
    fn query_host(&self) -> HostInfo {
        let logical_cores = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(1)
            .max(1);
        let physical_cores = detect_physical_cores(logical_cores);
        let (total_ram_bytes, available_ram_bytes) = detect_ram_bytes();
        HostInfo {
            total_ram_bytes,
            available_ram_bytes,
            physical_cores,
            logical_cores,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MockHostTelemetry {
    info: HostInfo,
}

impl MockHostTelemetry {
    pub fn from_mb(total_mb: u64, available_mb: u64, physical_cores: u32, logical_cores: u32) -> Self {
        Self {
            info: HostInfo {
                total_ram_bytes: total_mb.saturating_mul(MIB),
                available_ram_bytes: available_mb.saturating_mul(MIB),
                physical_cores: physical_cores.max(1),
                logical_cores: logical_cores.max(1),
            },
        }
    }
}

impl HostTelemetry for MockHostTelemetry {
    fn query_host(&self) -> HostInfo {
        self.info
    }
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
        GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            std::ptr::null_mut(),
            &mut needed,
        );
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
            buf.as_mut_ptr().cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(),
            &mut needed,
        )
    };
    if ok == 0 {
        return (logical_fallback / 2).max(1);
    }

    let bytes = buf.as_ptr().cast::<u8>();
    let total = needed as usize;
    let mut offset = 0usize;
    let mut cores = 0u32;
    while offset + std::mem::size_of::<u32>() * 2 <= total {
        let entry = unsafe {
            bytes
                .add(offset)
                .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>()
        };
        let (rel, size) = unsafe { ((*entry).Relationship, (*entry).Size as usize) };
        if size == 0 || offset + size > total {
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
    let Ok(content) = std::fs::read_to_string("/proc/meminfo") else {
        return (0, 0);
    };
    let mut total = 0u64;
    let mut avail = 0u64;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                total = kb.saturating_mul(1024);
            }
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                avail = kb.saturating_mul(1024);
            }
        }
    }
    (total, avail)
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

#[cfg(not(any(windows, unix)))]
fn detect_ram_bytes() -> (u64, u64) {
    (0, 0)
}

#[cfg(not(any(windows, unix)))]
fn detect_physical_cores(logical_fallback: u32) -> u32 {
    (logical_fallback / 2).max(1)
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
