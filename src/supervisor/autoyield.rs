//! Auto-Yield watcher: detects external 3D apps / games or critically low physical VRAM
//! and yields the GPU gracefully (without cutting off in-flight SSE responses).

use std::collections::HashSet;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

use crate::config::AutoYieldConfig;
use crate::solver::MIB;
use crate::vram::{GpuProcess, VramInfo};

/// Resolves an OS executable name for a PID (mockable in tests).
pub trait ProcessInspector: Send + Sync {
    fn process_name(&self, pid: u32) -> Option<String>;
}

pub struct SystemProcessInspector;

impl ProcessInspector for SystemProcessInspector {
    #[cfg(windows)]
    fn process_name(&self, pid: u32) -> Option<String> {
        use std::ffi::OsString;
        use std::os::windows::ffi::OsStringExt;
        use std::path::Path;

        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{
            OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
        };

        if pid == 0 {
            return None;
        }
        // SAFETY: opens process with minimal query-only access; closed unconditionally below.
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return None;
        }
        let mut buf = vec![0u16; 1024];
        let mut len = buf.len() as u32;
        // SAFETY: `buf` is valid for `len` u16 elements and `len` is initialized.
        let ok = unsafe { QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut len) };
        unsafe {
            CloseHandle(handle);
        }
        if ok == 0 || len == 0 {
            return None;
        }
        let os = OsString::from_wide(&buf[..len as usize]);
        Path::new(&os)
            .file_name()
            .and_then(|s| s.to_str())
            .map(String::from)
    }

    #[cfg(unix)]
    fn process_name(&self, pid: u32) -> Option<String> {
        if pid == 0 {
            return None;
        }
        let raw = std::fs::read_to_string(format!("/proc/{pid}/comm")).ok()?;
        let name = raw.trim();
        if name.is_empty() {
            None
        } else {
            Some(name.to_string())
        }
    }

    #[cfg(not(any(windows, unix)))]
    fn process_name(&self, _pid: u32) -> Option<String> {
        None
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct AutoYieldEvent {
    pub triggered_at_unix: u64,
    pub reason: String,
    pub triggering_process: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AutoYieldStatus {
    pub enabled: bool,
    pub last_triggered_at: Option<u64>,
    pub last_reason: Option<String>,
    pub triggering_process: Option<String>,
}

impl AutoYieldStatus {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            last_triggered_at: None,
            last_reason: None,
            triggering_process: None,
        }
    }

    pub fn record(&mut self, event: AutoYieldEvent) {
        self.last_triggered_at = Some(event.triggered_at_unix);
        self.last_reason = Some(event.reason);
        self.triggering_process = event.triggering_process;
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct YieldDecision {
    pub reason: String,
    pub triggering_process: Option<String>,
}

pub struct AutoYieldEvaluator {
    ignore_lower: HashSet<String>,
    min_free_vram_bytes: u64,
    debounce_ticks: u32,
    consecutive_hits: u32,
}

impl AutoYieldEvaluator {
    pub fn new(cfg: &AutoYieldConfig) -> Self {
        let ignore_lower = cfg
            .ignore_processes
            .iter()
            .map(|s| s.trim().to_ascii_lowercase())
            .collect();
        Self {
            ignore_lower,
            min_free_vram_bytes: cfg.min_free_vram_mb.saturating_mul(MIB),
            debounce_ticks: cfg.debounce_ticks.max(1),
            consecutive_hits: 0,
        }
    }

    pub fn is_ignored(&self, name: &str) -> bool {
        self.ignore_lower.contains(&name.trim().to_ascii_lowercase())
    }

    pub fn reset(&mut self) {
        self.consecutive_hits = 0;
    }

    /// Evaluates one telemetry sample. Returns `Some(YieldDecision)` only after
    /// `debounce_ticks` consecutive positive ticks.
    pub fn evaluate(
        &mut self,
        model_loaded: bool,
        active_backend_pid: Option<u32>,
        vram: &VramInfo,
        processes: &[GpuProcess],
        inspector: &dyn ProcessInspector,
    ) -> Option<YieldDecision> {
        if !model_loaded {
            self.consecutive_hits = 0;
            return None;
        }

        let mut candidate: Option<YieldDecision> = None;

        // Trigger 1: Foreign (non-ignored) 3D process, even if WDDM reports UsedGpuMemory::Unavailable.
        for proc in processes {
            if active_backend_pid == Some(proc.pid) {
                continue;
            }
            let Some(name) = inspector.process_name(proc.pid) else {
                // Protected/system PID whose name cannot be queried: do not false-trigger;
                // rely on the physical free VRAM floor below instead.
                continue;
            };
            if self.is_ignored(&name) {
                continue;
            }
            let mem_desc = match proc.used_memory_bytes {
                Some(b) => format!("{:.1} MiB", b as f64 / MIB as f64),
                None => "WDDM Unavailable".to_string(),
            };
            candidate = Some(YieldDecision {
                reason: format!(
                    "foreign 3D process detected: '{name}' (pid {}, VRAM: {mem_desc})",
                    proc.pid
                ),
                triggering_process: Some(format!("{name} (pid {})", proc.pid)),
            });
            break;
        }

        // Trigger 2: Critical physical free VRAM floor.
        if candidate.is_none() && vram.free_bytes < self.min_free_vram_bytes {
            candidate = Some(YieldDecision {
                reason: format!(
                    "free physical VRAM dropped to {:.1} MiB (< {} MiB threshold)",
                    vram.free_bytes as f64 / MIB as f64,
                    self.min_free_vram_bytes / MIB
                ),
                triggering_process: None,
            });
        }

        match candidate {
            Some(decision) => {
                self.consecutive_hits = self.consecutive_hits.saturating_add(1);
                if self.consecutive_hits >= self.debounce_ticks {
                    self.consecutive_hits = 0;
                    Some(decision)
                } else {
                    None
                }
            }
            None => {
                self.consecutive_hits = 0;
                None
            }
        }
    }
}

pub fn unix_timestamp_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct MockInspector {
        names: HashMap<u32, String>,
    }

    impl ProcessInspector for MockInspector {
        fn process_name(&self, pid: u32) -> Option<String> {
            self.names.get(&pid).cloned()
        }
    }

    fn vram(free_mb: u64) -> VramInfo {
        VramInfo {
            index: 0,
            name: "Mock GPU".into(),
            total_bytes: 12288 * MIB,
            free_bytes: free_mb * MIB,
            used_bytes: (12288 - free_mb) * MIB,
            source: "mock".into(),
        }
    }

    #[test]
    fn ignores_allowlisted_background_and_protected_processes() {
        let cfg = AutoYieldConfig::default();
        let mut eval = AutoYieldEvaluator::new(&cfg);
        let mut names = HashMap::new();
        names.insert(10, "DWM.EXE".into());
        names.insert(11, "chrome.exe".into());
        names.insert(12, "Discord.exe".into());
        names.insert(99, "llama-server.exe".into());
        let inspector = MockInspector { names };

        let procs = vec![
            GpuProcess { pid: 10, used_memory_bytes: None },
            GpuProcess { pid: 11, used_memory_bytes: None },
            GpuProcess { pid: 12, used_memory_bytes: Some(200 * MIB) },
            GpuProcess { pid: 777, used_memory_bytes: None }, // protected system PID (None name)
            GpuProcess { pid: 99, used_memory_bytes: Some(5000 * MIB) }, // own llama-server PID
        ];

        for _ in 0..5 {
            assert!(eval.evaluate(true, Some(99), &vram(4000), &procs, &inspector).is_none());
        }
    }

    #[test]
    fn triggers_for_foreign_3d_app_with_unavailable_vram_only_after_debounce() {
        let cfg = AutoYieldConfig {
            debounce_ticks: 2,
            ..Default::default()
        };
        let mut eval = AutoYieldEvaluator::new(&cfg);
        let mut names = HashMap::new();
        names.insert(4242, "game.exe".into());
        let inspector = MockInspector { names };

        let game = vec![GpuProcess {
            pid: 4242,
            used_memory_bytes: None, // Windows WDDM Unavailable
        }];

        // Tick 1: transient spike must NOT trigger.
        assert!(eval.evaluate(true, Some(99), &vram(4000), &game, &inspector).is_none());
        // Spike disappears -> debounce resets.
        assert!(eval.evaluate(true, Some(99), &vram(4000), &[], &inspector).is_none());
        // Tick 1 again -> still must NOT trigger.
        assert!(eval.evaluate(true, Some(99), &vram(4000), &game, &inspector).is_none());
        // Tick 2 consecutive -> MUST trigger!
        let decision = eval
            .evaluate(true, Some(99), &vram(4000), &game, &inspector)
            .expect("expected Auto-Yield trigger on tick 2");
        assert!(decision.reason.contains("game.exe"));
        assert_eq!(decision.triggering_process.as_deref(), Some("game.exe (pid 4242)"));
    }

    #[test]
    fn triggers_on_low_free_vram_floor_after_debounce() {
        let cfg = AutoYieldConfig {
            min_free_vram_mb: 512,
            debounce_ticks: 2,
            ..Default::default()
        };
        let mut eval = AutoYieldEvaluator::new(&cfg);
        let inspector = MockInspector {
            names: HashMap::new(),
        };

        assert!(eval.evaluate(true, None, &vram(300), &[], &inspector).is_none());
        let decision = eval
            .evaluate(true, None, &vram(300), &[], &inspector)
            .expect("expected low-VRAM trigger");
        assert!(decision.reason.contains("free physical VRAM"));
    }
}
