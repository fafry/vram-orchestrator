//! Auto-Yield watcher: detects external 3D apps / games or critically low physical VRAM
//! and yields the GPU gracefully (without cutting off in-flight SSE responses).

use std::collections::HashSet;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

use crate::config::AutoYieldConfig;
use crate::solver::MIB;
use crate::vram::{GpuProcess, VramInfo};

/// Resolves an OS executable name for a PID and lists running processes (mockable in tests).
pub trait ProcessInspector: Send + Sync {
    fn process_name(&self, pid: u32) -> Option<String>;

    /// Lists executable names of active OS processes (used for `force_lock_processes`).
    fn list_process_names(&self) -> Vec<String> {
        Vec::new()
    }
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

    #[cfg(windows)]
    fn list_process_names(&self) -> Vec<String> {
        use std::ffi::OsString;
        use std::os::windows::ffi::OsStringExt;

        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
            TH32CS_SNAPPROCESS,
        };

        // SAFETY: takes a read-only process snapshot; handle is closed unconditionally below.
        let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
        if snapshot.is_null() || snapshot == INVALID_HANDLE_VALUE {
            return Vec::new();
        }
        let mut entry: PROCESSENTRY32W = unsafe { std::mem::zeroed() };
        entry.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
        let mut out = Vec::new();
        // SAFETY: `entry` is zero-initialized with `dwSize` set as required by Win32.
        let mut ok = unsafe { Process32FirstW(snapshot, &mut entry) };
        while ok != 0 {
            let len = entry
                .szExeFile
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(entry.szExeFile.len());
            if len > 0 {
                let name = OsString::from_wide(&entry.szExeFile[..len])
                    .to_string_lossy()
                    .into_owned();
                out.push(name);
            }
            ok = unsafe { Process32NextW(snapshot, &mut entry) };
        }
        unsafe {
            CloseHandle(snapshot);
        }
        out
    }

    #[cfg(target_os = "linux")]
    fn process_name(&self, pid: u32) -> Option<String> {
        if pid == 0 {
            return None;
        }
        linux_process_name(pid)
    }

    #[cfg(target_os = "linux")]
    fn list_process_names(&self) -> Vec<String> {
        let Ok(entries) = std::fs::read_dir("/proc") else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let fname = entry.file_name();
            let Some(s) = fname.to_str() else {
                continue;
            };
            if !s.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            if let Ok(pid) = s.parse::<u32>() {
                if let Some(name) = linux_process_name(pid) {
                    out.push(name);
                }
            }
        }
        out
    }

    #[cfg(all(unix, not(target_os = "linux")))]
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

    #[cfg(all(unix, not(target_os = "linux")))]
    fn list_process_names(&self) -> Vec<String> {
        let Ok(entries) = std::fs::read_dir("/proc") else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let fname = entry.file_name();
            let Some(s) = fname.to_str() else {
                continue;
            };
            if !s.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            if let Ok(comm) = std::fs::read_to_string(entry.path().join("comm")) {
                let name = comm.trim();
                if !name.is_empty() {
                    out.push(name.to_string());
                }
            }
        }
        out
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
    pub min_vram_mb: u64,
    pub release_cooldown_sec: u64,
    pub force_lock_processes: Vec<String>,
}

impl AutoYieldStatus {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            last_triggered_at: None,
            last_reason: None,
            triggering_process: None,
            min_vram_mb: 0,
            release_cooldown_sec: 0,
            force_lock_processes: Vec::new(),
        }
    }

    pub fn from_config(cfg: &AutoYieldConfig) -> Self {
        Self {
            enabled: cfg.enabled,
            last_triggered_at: None,
            last_reason: None,
            triggering_process: None,
            min_vram_mb: cfg.min_vram_mb,
            release_cooldown_sec: cfg.release_cooldown_sec,
            force_lock_processes: cfg.force_lock_processes.clone(),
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
    pub triggers: Vec<String>,
    pub immediate: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConflictReport {
    pub triggers: Vec<String>,
    pub reason: Option<String>,
    pub triggering_process: Option<String>,
    /// True if matched an explicit `force_lock_processes` entry (bypasses debounce).
    pub force_match: bool,
}

impl ConflictReport {
    pub fn has_conflict(&self) -> bool {
        !self.triggers.is_empty()
    }
}

pub struct AutoYieldEvaluator {
    ignore_lower: HashSet<String>,
    force_lock_lower: HashSet<String>,
    min_free_vram_bytes: u64,
    min_vram_bytes: u64,
    debounce_ticks: u32,
    consecutive_hits: u32,
}

impl AutoYieldEvaluator {
    pub fn new(cfg: &AutoYieldConfig) -> Self {
        let ignore_lower = cfg
            .ignore_processes
            .iter()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        let force_lock_lower = cfg
            .force_lock_processes
            .iter()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        Self {
            ignore_lower,
            force_lock_lower,
            min_free_vram_bytes: cfg.min_free_vram_mb.saturating_mul(MIB),
            min_vram_bytes: cfg.min_vram_mb.saturating_mul(MIB),
            debounce_ticks: cfg.debounce_ticks.max(1),
            consecutive_hits: 0,
        }
    }

    pub fn is_ignored(&self, name: &str) -> bool {
        self.ignore_lower
            .contains(&name.trim().to_ascii_lowercase())
    }

    pub fn is_force_lock(&self, name: &str) -> bool {
        self.force_lock_lower
            .contains(&name.trim().to_ascii_lowercase())
    }

    pub fn reset(&mut self) {
        self.consecutive_hits = 0;
    }

    /// Scans NVML processes (filtered by `ignore_processes`, `min_vram_mb`, and
    /// `force_lock_processes`), OS process list (only when `force_lock_processes` is non-empty),
    /// and the critical free VRAM floor.
    pub fn detect_conflicts(
        &self,
        active_backend_pid: Option<u32>,
        vram: &VramInfo,
        processes: &[GpuProcess],
        inspector: &dyn ProcessInspector,
    ) -> ConflictReport {
        self.detect_conflicts_with_options(active_backend_pid, vram, processes, inspector, true)
    }

    /// Same as `detect_conflicts`, but allows suppressing the free VRAM floor check
    /// (e.g. while our own backend is actively loading weights into VRAM).
    pub fn detect_conflicts_with_options(
        &self,
        active_backend_pid: Option<u32>,
        vram: &VramInfo,
        processes: &[GpuProcess],
        inspector: &dyn ProcessInspector,
        check_low_vram: bool,
    ) -> ConflictReport {
        let mut triggers: Vec<String> = Vec::new();
        let mut seen_lower: HashSet<String> = HashSet::new();
        let mut primary_reason: Option<String> = None;
        let mut primary_process: Option<String> = None;
        let mut force_match = false;

        // 1. NVML graphics processes.
        for proc in processes {
            if active_backend_pid == Some(proc.pid) {
                continue;
            }
            let Some(name) = inspector.process_name(proc.pid) else {
                // Protected/system PID whose name cannot be queried: do not false-trigger;
                // rely on the physical free VRAM floor below instead.
                continue;
            };
            let is_forced = self.is_force_lock(&name);
            if !is_forced && self.is_ignored(&name) {
                continue;
            }
            if !is_forced {
                if let Some(used_bytes) = proc.used_memory_bytes {
                    if used_bytes < self.min_vram_bytes {
                        continue;
                    }
                }
            } else {
                force_match = true;
            }

            let lower = name.trim().to_ascii_lowercase();
            if seen_lower.insert(lower) {
                triggers.push(name.clone());
            }
            if primary_reason.is_none() {
                let mem_desc = match proc.used_memory_bytes {
                    Some(b) => format!("{:.1} MiB", b as f64 / MIB as f64),
                    None => "WDDM Unavailable".to_string(),
                };
                primary_reason = Some(if is_forced {
                    format!(
                        "force-lock process detected: '{name}' (pid {}, VRAM: {mem_desc})",
                        proc.pid
                    )
                } else {
                    format!(
                        "foreign 3D process detected: '{name}' (pid {}, VRAM: {mem_desc})",
                        proc.pid
                    )
                });
                primary_process = Some(format!("{name} (pid {})", proc.pid));
            }
        }

        // 2. Full OS process list check when `force_lock_processes` is configured.
        if !self.force_lock_lower.is_empty() {
            for proc_name in inspector.list_process_names() {
                if !self.is_force_lock(&proc_name) {
                    continue;
                }
                force_match = true;
                let lower = proc_name.trim().to_ascii_lowercase();
                if seen_lower.insert(lower) {
                    triggers.push(proc_name.clone());
                }
                if primary_reason.is_none() {
                    primary_reason = Some(format!("force-lock process detected: '{proc_name}'"));
                    primary_process = Some(proc_name);
                }
            }
        }

        // 3. Critical physical free VRAM floor (fallback when process list has no match).
        // Suppressed during Loading/Unloading so our own backend never cancels itself.
        if check_low_vram && triggers.is_empty() && vram.free_bytes < self.min_free_vram_bytes {
            let free_mb = vram.free_bytes as f64 / MIB as f64;
            triggers.push(format!("low VRAM ({free_mb:.0} MiB free)"));
            primary_reason = Some(format!(
                "free physical VRAM dropped to {free_mb:.1} MiB (< {} MiB threshold)",
                self.min_free_vram_bytes / MIB
            ));
            primary_process = None;
        }

        ConflictReport {
            triggers,
            reason: primary_reason,
            triggering_process: primary_process,
            force_match,
        }
    }

    /// Evaluates one telemetry sample with debouncing for non-forced conflicts.
    /// `force_lock_processes` matches bypass debounce and return immediately.
    pub fn evaluate_report(&mut self, report: ConflictReport) -> Option<YieldDecision> {
        if !report.has_conflict() {
            self.consecutive_hits = 0;
            return None;
        }
        if report.force_match {
            self.consecutive_hits = 0;
            return Some(YieldDecision {
                reason: report.reason.unwrap_or_else(|| {
                    format!("force-lock process: {}", report.triggers.join(", "))
                }),
                triggering_process: report.triggering_process,
                triggers: report.triggers,
                immediate: true,
            });
        }
        self.consecutive_hits = self.consecutive_hits.saturating_add(1);
        if self.consecutive_hits >= self.debounce_ticks {
            self.consecutive_hits = 0;
            Some(YieldDecision {
                reason: report
                    .reason
                    .unwrap_or_else(|| format!("GPU conflict: {}", report.triggers.join(", "))),
                triggering_process: report.triggering_process,
                triggers: report.triggers,
                immediate: false,
            })
        } else {
            None
        }
    }

    /// Evaluates one telemetry sample. Returns `Some(YieldDecision)` only after
    /// `debounce_ticks` consecutive positive ticks (or immediately for `force_lock_processes`).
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
        let report = self.detect_conflicts(active_backend_pid, vram, processes, inspector);
        self.evaluate_report(report)
    }
}

/// Extracts the basename from a `/proc/<pid>/exe` symlink target, stripping any trailing
/// `" (deleted)"` suffix so binary names longer than 15 bytes are preserved intact.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn extract_linux_exe_name(target: &std::path::Path) -> Option<String> {
    let fname = target.file_name()?.to_str()?;
    let cleaned = fname.strip_suffix(" (deleted)").unwrap_or(fname).trim();
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned.to_string())
    }
}

/// Extracts the basename from `argv[0]` inside `/proc/<pid>/cmdline` bytes.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn extract_linux_cmdline_name(cmdline: &[u8]) -> Option<String> {
    let first = cmdline.split(|&b| b == 0).next()?;
    let s = std::str::from_utf8(first).ok()?.trim();
    if s.is_empty() {
        return None;
    }
    let name = std::path::Path::new(s).file_name()?.to_str()?.trim();
    if name.is_empty() {
        None
    } else {
        Some(name.to_string())
    }
}

#[cfg(target_os = "linux")]
fn linux_process_name(pid: u32) -> Option<String> {
    if let Ok(exe_path) = std::fs::read_link(format!("/proc/{pid}/exe")) {
        if let Some(name) = extract_linux_exe_name(&exe_path) {
            return Some(name);
        }
    }
    if let Ok(cmdline) = std::fs::read(format!("/proc/{pid}/cmdline")) {
        if let Some(name) = extract_linux_cmdline_name(&cmdline) {
            return Some(name);
        }
    }
    let raw = std::fs::read_to_string(format!("/proc/{pid}/comm")).ok()?;
    let name = raw.trim();
    if name.is_empty() {
        None
    } else {
        Some(name.to_string())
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
            vendor: "NVIDIA".into(),
            name: "Mock GPU".into(),
            total_bytes: 12288 * MIB,
            free_bytes: free_mb * MIB,
            used_bytes: (12288 - free_mb) * MIB,
            compute_capability: None,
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
            GpuProcess {
                pid: 10,
                used_memory_bytes: None,
            },
            GpuProcess {
                pid: 11,
                used_memory_bytes: None,
            },
            GpuProcess {
                pid: 12,
                used_memory_bytes: Some(200 * MIB),
            },
            GpuProcess {
                pid: 777,
                used_memory_bytes: None,
            }, // protected system PID (None name)
            GpuProcess {
                pid: 99,
                used_memory_bytes: Some(5000 * MIB),
            }, // own llama-server PID
        ];

        for _ in 0..5 {
            assert!(eval
                .evaluate(true, Some(99), &vram(4000), &procs, &inspector)
                .is_none());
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
        assert!(eval
            .evaluate(true, Some(99), &vram(4000), &game, &inspector)
            .is_none());
        // Spike disappears -> debounce resets.
        assert!(eval
            .evaluate(true, Some(99), &vram(4000), &[], &inspector)
            .is_none());
        // Tick 1 again -> still must NOT trigger.
        assert!(eval
            .evaluate(true, Some(99), &vram(4000), &game, &inspector)
            .is_none());
        // Tick 2 consecutive -> MUST trigger!
        let decision = eval
            .evaluate(true, Some(99), &vram(4000), &game, &inspector)
            .expect("expected Auto-Yield trigger on tick 2");
        assert!(decision.reason.contains("game.exe"));
        assert_eq!(
            decision.triggering_process.as_deref(),
            Some("game.exe (pid 4242)")
        );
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

        assert!(eval
            .evaluate(true, None, &vram(300), &[], &inspector)
            .is_none());
        let decision = eval
            .evaluate(true, None, &vram(300), &[], &inspector)
            .expect("expected low-VRAM trigger");
        assert!(decision.reason.contains("free physical VRAM"));
    }

    #[test]
    fn min_vram_mb_ignores_small_process_and_triggers_large_process() {
        let cfg = AutoYieldConfig {
            min_vram_mb: 250,
            debounce_ticks: 1,
            ..Default::default()
        };
        let mut eval = AutoYieldEvaluator::new(&cfg);
        let mut names = HashMap::new();
        names.insert(200, "helper.exe".into());
        names.insert(201, "game.exe".into());
        let inspector = MockInspector { names };

        let small = vec![GpuProcess {
            pid: 200,
            used_memory_bytes: Some(150 * MIB),
        }];
        assert!(eval
            .evaluate(true, None, &vram(8000), &small, &inspector)
            .is_none());

        let big = vec![GpuProcess {
            pid: 201,
            used_memory_bytes: Some(300 * MIB),
        }];
        let decision = eval
            .evaluate(true, None, &vram(8000), &big, &inspector)
            .expect("expected trigger for process above min_vram_mb");
        assert_eq!(decision.triggers, vec!["game.exe"]);
    }

    struct MockInspectorWithList {
        names: HashMap<u32, String>,
        os_list: Vec<String>,
    }

    impl ProcessInspector for MockInspectorWithList {
        fn process_name(&self, pid: u32) -> Option<String> {
            self.names.get(&pid).cloned()
        }

        fn list_process_names(&self) -> Vec<String> {
            self.os_list.clone()
        }
    }

    #[test]
    fn force_lock_processes_triggers_below_min_vram_and_from_os_list() {
        let cfg = AutoYieldConfig {
            min_vram_mb: 500,
            debounce_ticks: 3,
            force_lock_processes: vec!["cs2.exe".into(), "Launcher.EXE".into()],
            ..Default::default()
        };
        let mut eval = AutoYieldEvaluator::new(&cfg);

        // Below min_vram_mb in NVML, case-insensitive match -> immediate trigger (bypasses debounce).
        let mut names = HashMap::new();
        names.insert(300, "CS2.EXE".into());
        let insp_nvml = MockInspectorWithList {
            names,
            os_list: vec![],
        };
        let procs = vec![GpuProcess {
            pid: 300,
            used_memory_bytes: Some(20 * MIB),
        }];
        let d1 = eval
            .evaluate(true, None, &vram(8000), &procs, &insp_nvml)
            .expect("force_lock_processes should trigger immediately even below min_vram_mb");
        assert!(d1.immediate);
        assert_eq!(d1.triggers, vec!["CS2.EXE"]);

        // Not in NVML at all, only in OS process list -> immediate trigger.
        let insp_os = MockInspectorWithList {
            names: HashMap::new(),
            os_list: vec!["explorer.exe".into(), "launcher.exe".into()],
        };
        let d2 = eval
            .evaluate(true, None, &vram(8000), &[], &insp_os)
            .expect("force_lock_processes should trigger from OS process list");
        assert!(d2.immediate);
        assert_eq!(d2.triggers, vec!["launcher.exe"]);
    }

    #[test]
    fn suppresses_low_vram_floor_during_loading_while_keeping_foreign_process_detection() {
        let cfg = AutoYieldConfig {
            min_free_vram_mb: 512,
            debounce_ticks: 1,
            ..Default::default()
        };
        let eval = AutoYieldEvaluator::new(&cfg);
        let mut names = HashMap::new();
        names.insert(42, "game.exe".into());
        let inspector = MockInspector { names };

        // Low VRAM alone during Loading must NOT self-trigger.
        let r_low = eval.detect_conflicts_with_options(None, &vram(200), &[], &inspector, false);
        assert!(!r_low.has_conflict());

        // Real foreign GPU process during Loading MUST still trigger.
        let game = vec![GpuProcess {
            pid: 42,
            used_memory_bytes: Some(900 * MIB),
        }];
        let r_game = eval.detect_conflicts_with_options(None, &vram(200), &game, &inspector, false);
        assert!(r_game.has_conflict());
        assert_eq!(r_game.triggers, vec!["game.exe"]);
    }

    #[test]
    fn linux_exe_name_preserves_long_names_and_strips_deleted_suffix() {
        use std::path::Path;
        assert_eq!(
            extract_linux_exe_name(Path::new("/usr/bin/my-very-long-game-binary-name")).as_deref(),
            Some("my-very-long-game-binary-name")
        );
        assert_eq!(
            extract_linux_exe_name(Path::new("/opt/games/cyberpunk2077_launcher (deleted)"))
                .as_deref(),
            Some("cyberpunk2077_launcher")
        );
    }
}
