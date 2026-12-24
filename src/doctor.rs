//! Diagnostic CLI report (`vram-orchestrator doctor [--json]`).
//!
//! Collects GPU/NVML telemetry, host RAM/CPU and thread formula, backend binary/version
//! and supported flags via `--help`, and validates `config.toml` + per-model `dry-run` plans.
//! Text output masks the user's home directory prefix (`<USER_HOME>`) for safe issue sharing.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

use serde::Serialize;

use crate::config::{is_loopback_host, AppConfig};
use crate::gguf::{estimate_mmproj_bytes, GgufModelInfo};
use crate::hardware::{HardwareProfile, VramTier};
use crate::host::HostTelemetry;
use crate::solver::{compute_auto_threads, solve_with_options, MmprojSpec, MIB};
use crate::supervisor::{AutoYieldEvaluator, ProcessInspector};
use crate::tuner::detect_extra_args_conflicts;
use crate::vram::{VramInfo, VramProvider};

const CHECKED_FLAGS: &[&str] = &[
    "-ot",
    "-fa",
    "--moe-cache-mib",
    "--spec-type",
    "-t",
    "-tb",
    "--mmproj",
    "--no-mmproj-offload",
    "--api-key",
    "--cache-type-k-draft",
    "--cache-type-v-draft",
    "--kv-unified",
];

#[derive(Debug, Clone, Serialize)]
pub struct DoctorReport {
    pub gpu: DoctorGpuSection,
    pub host: DoctorHostSection,
    pub hardware: HardwareProfile,
    pub backends: Vec<DoctorBackendSection>,
    pub config: DoctorConfigSection,
}

#[derive(Debug, Clone, Serialize)]
pub struct DoctorGpuItem {
    pub index: u32,
    pub vendor: String,
    pub name: String,
    pub total_mb: f64,
    pub used_mb: f64,
    pub free_mb: f64,
    pub vram_tier: VramTier,
    pub compute_capability: Option<(i32, i32)>,
    pub selected: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct DoctorGpuProcess {
    pub pid: u32,
    pub name: Option<String>,
    pub used_vram_mb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    pub ignored: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct DoctorGpuSection {
    pub nvml_ok: bool,
    pub error: Option<String>,
    pub driver_version: Option<String>,
    pub selected_gpu_index: Option<u32>,
    pub selection_mode: String,
    pub vram_tier: VramTier,
    pub gpus: Vec<DoctorGpuItem>,
    pub active_processes: Vec<DoctorGpuProcess>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DoctorHostSection {
    pub cpu_model: Option<String>,
    pub base_freq_mhz: Option<u32>,
    pub isa_features: Vec<String>,
    pub total_ram_mb: f64,
    pub available_ram_mb: f64,
    pub physical_cores: u32,
    pub logical_cores: u32,
    pub recommended_threads: u32,
    pub recommended_threads_batch: u32,
    pub thread_formula: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DoctorBackendSection {
    pub name: String,
    pub path: String,
    pub exists: bool,
    pub version: Option<String>,
    pub supported_flags: BTreeMap<String, bool>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DoctorDryRunSummary {
    pub strategy: String,
    pub context_size: u32,
    pub kv_type_k: String,
    pub kv_type_v: String,
    pub gpu_layers: u32,
    pub mmproj_enabled: bool,
    pub mmproj_vram_mb: f64,
    pub mmproj_offload_cpu: bool,
    pub projected_vram_mb: f64,
    pub host_offload_mb: f64,
    pub strict_gpu_satisfied: bool,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DoctorModelReport {
    pub id: String,
    pub path: String,
    pub backend: String,
    pub exists: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmproj_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmproj_exists: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_args_conflicts: Vec<String>,
    pub dry_run: Option<DoctorDryRunSummary>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DoctorConfigSection {
    pub config_path: Option<String>,
    pub config_valid: bool,
    pub validation_error: Option<String>,
    pub warnings: Vec<String>,
    pub preload_model: Option<String>,
    pub preload_delay_sec: u64,
    pub models: Vec<DoctorModelReport>,
}

const PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

fn run_probe_command(path: &Path, arg: &str) -> std::io::Result<std::process::Output> {
    use std::io::Read;
    use std::process::Stdio;

    let mut cmd = Command::new(path);
    cmd.arg(arg).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child = cmd.spawn()?;
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let stdout_task = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = stdout_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });
    let stderr_task = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = stderr_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });

    let deadline = std::time::Instant::now() + PROBE_TIMEOUT;
    let status = loop {
        match child.try_wait()? {
            Some(st) => break st,
            None if std::time::Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    format!("{arg} timed out after {}s", PROBE_TIMEOUT.as_secs()),
                ));
            }
            None => std::thread::sleep(std::time::Duration::from_millis(25)),
        }
    };
    let stdout = stdout_task.join().unwrap_or_default();
    let stderr = stderr_task.join().unwrap_or_default();
    Ok(std::process::Output {
        status,
        stdout,
        stderr,
    })
}

/// Probes a backend executable (`--version` and `--help`) for version and flag support
/// with a 5-second timeout and exit code validation.
pub fn probe_backend_binary(name: &str, path: &Path) -> DoctorBackendSection {
    let exists = path.exists();
    let mut flags = BTreeMap::new();
    for &f in CHECKED_FLAGS {
        flags.insert(f.to_string(), false);
    }
    if !exists {
        return DoctorBackendSection {
            name: name.to_string(),
            path: path.to_string_lossy().into_owned(),
            exists: false,
            version: None,
            supported_flags: flags,
            error: Some("executable not found on disk".to_string()),
        };
    }

    let mut version = None;
    let mut error = None;
    match run_probe_command(path, "--version") {
        Ok(out) => {
            if !out.status.success() {
                error = Some(format!("--version exited with {}", out.status));
            }
            let combined = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            version = combined
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .map(String::from);
        }
        Err(e) => {
            error = Some(format!("failed running --version: {e}"));
        }
    }

    match run_probe_command(path, "--help") {
        Ok(out) => {
            if !out.status.success() && error.is_none() {
                error = Some(format!("--help exited with {}", out.status));
            }
            let help_text = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            for &flag in CHECKED_FLAGS {
                let supported = help_flag_present(&help_text, flag);
                flags.insert(flag.to_string(), supported);
            }
        }
        Err(e) => {
            if error.is_none() {
                error = Some(format!("failed running --help: {e}"));
            }
        }
    }

    DoctorBackendSection {
        name: name.to_string(),
        path: path.to_string_lossy().into_owned(),
        exists: true,
        version,
        supported_flags: flags,
        error,
    }
}

/// Matches a CLI flag token in `--help` text without false positives (e.g. `-t` inside `-ts`).
fn help_flag_present(help_text: &str, flag: &str) -> bool {
    for token in
        help_text.split(|c: char| c.is_whitespace() || c == ',' || c == '|' || c == '[' || c == ']')
    {
        if token == flag {
            return true;
        }
    }
    false
}

/// Collects a full diagnostic report using injectable providers (easy to unit-test).
pub fn collect_doctor_report(
    cfg: &AppConfig,
    config_path: Option<&Path>,
    vram: &dyn VramProvider,
    host_tel: &dyn HostTelemetry,
    inspector: &dyn ProcessInspector,
    backend_probe: impl Fn(&str, &Path) -> DoctorBackendSection,
) -> DoctorReport {
    // 1. Unified HardwareProfile (soft fallback when NVML or NVIDIA GPUs are absent).
    let selection_mode = if cfg.solver.gpu_index.is_some() {
        "config".to_string()
    } else {
        "auto_max_vram".to_string()
    };
    let hardware = HardwareProfile::collect(vram, host_tel, cfg.solver.gpu_index);
    let host = host_tel.query_host();

    let (gpu_section, selected_vram_info) = if hardware.nvml_available {
        let selected = hardware.selected_gpu_index.unwrap_or(0);
        let driver_version = hardware
            .selected_gpu()
            .and_then(|g| g.driver_version.clone());
        let selected_info = hardware.selected_gpu().map(|g| VramInfo {
            index: g.index,
            vendor: g.vendor.clone(),
            name: g.name.clone(),
            total_bytes: g.total_bytes,
            free_bytes: g.free_bytes,
            used_bytes: g.used_bytes,
            compute_capability: g.compute_capability,
            source: g.source.clone(),
        });
        let items: Vec<DoctorGpuItem> = hardware
            .gpus
            .iter()
            .map(|g| DoctorGpuItem {
                index: g.index,
                vendor: g.vendor.clone(),
                name: g.name.clone(),
                total_mb: g.total_bytes as f64 / MIB as f64,
                used_mb: g.used_bytes as f64 / MIB as f64,
                free_mb: g.free_bytes as f64 / MIB as f64,
                vram_tier: g.vram_tier,
                compute_capability: g.compute_capability,
                selected: g.selected,
            })
            .collect();
        let eval = AutoYieldEvaluator::new(&cfg.auto_yield);
        let backend_exe_names: Vec<String> = {
            let mut names = Vec::new();
            if cfg.backends.is_empty() {
                if let Some(n) = cfg
                    .server
                    .llama_server_path
                    .file_name()
                    .and_then(|s| s.to_str())
                {
                    names.push(n.to_ascii_lowercase());
                }
            } else {
                for path in cfg.backends.values() {
                    if let Some(n) = path.file_name().and_then(|s| s.to_str()) {
                        let lower = n.to_ascii_lowercase();
                        if !names.contains(&lower) {
                            names.push(lower);
                        }
                    }
                }
            }
            names
        };
        let procs: Vec<DoctorGpuProcess> = vram
            .query_all_processes(selected)
            .unwrap_or_default()
            .into_iter()
            .map(|p| {
                let name = inspector.process_name(p.pid);
                let is_self_backend = name.as_deref().is_some_and(|n| {
                    let lower = n.to_ascii_lowercase();
                    backend_exe_names.iter().any(|b| b == &lower)
                });
                let ignored = is_self_backend
                    || p.pid == std::process::id()
                    || name.as_deref().is_some_and(|n| eval.is_ignored(n));
                DoctorGpuProcess {
                    pid: p.pid,
                    name,
                    used_vram_mb: p.used_memory_bytes.map(|b| b as f64 / MIB as f64),
                    kind: Some(p.kind.as_str().to_string()),
                    ignored,
                }
            })
            .collect();
        (
            DoctorGpuSection {
                nvml_ok: true,
                error: None,
                driver_version,
                selected_gpu_index: Some(selected),
                selection_mode,
                vram_tier: hardware.primary_vram_tier(),
                gpus: items,
                active_processes: procs,
            },
            selected_info,
        )
    } else {
        (
            DoctorGpuSection {
                nvml_ok: false,
                error: hardware.nvml_error.clone(),
                driver_version: None,
                selected_gpu_index: None,
                selection_mode,
                vram_tier: VramTier::CpuOnly,
                gpus: Vec::new(),
                active_processes: Vec::new(),
            },
            None,
        )
    };

    // 2. Host telemetry & thread formula
    let (rec_t, rec_tb) = compute_auto_threads(&host);
    let smt = host.logical_cores.saturating_sub(host.physical_cores);
    let thread_formula = format!(
        "-tb = max(phys={}, logical-2={}) = {}; -t = min(tb, phys + smt/3 = {} + {}/3) = {}",
        host.physical_cores,
        host.logical_cores.saturating_sub(2),
        rec_tb,
        host.physical_cores,
        smt,
        rec_t
    );
    let host_section = DoctorHostSection {
        cpu_model: hardware.cpu.model.clone(),
        base_freq_mhz: hardware.cpu.base_freq_mhz,
        isa_features: hardware.cpu.isa_features.clone(),
        total_ram_mb: host.total_ram_bytes as f64 / MIB as f64,
        available_ram_mb: host.available_ram_bytes as f64 / MIB as f64,
        physical_cores: host.physical_cores,
        logical_cores: host.logical_cores,
        recommended_threads: rec_t,
        recommended_threads_batch: rec_tb,
        thread_formula,
    };

    // 3. Backends
    let backends: Vec<DoctorBackendSection> = if cfg.backends.is_empty() {
        vec![backend_probe("default", &cfg.server.llama_server_path)]
    } else {
        cfg.backends
            .iter()
            .map(|(name, path)| backend_probe(name, path))
            .collect()
    };

    // 4. Config & Models dry-run
    let (config_valid, validation_error, resolved_models) = match cfg.validate() {
        Ok(models) => (true, None, models),
        Err(e) => (
            false,
            Some(format!("{e:#}")),
            cfg.resolved_models().unwrap_or_else(|_| cfg.models.clone()),
        ),
    };

    let mut config_warnings = Vec::new();
    if cfg.auto_yield.enabled && cfg.auto_yield.min_free_vram_mb >= cfg.solver.safety_margin_mb {
        config_warnings.push(format!(
            "auto_yield.min_free_vram_mb ({} MiB) >= solver.safety_margin_mb ({} MiB): Auto-Yield may false-trigger on the orchestrator's own model right after reaching Ready; lower min_free_vram_mb below safety_margin_mb",
            cfg.auto_yield.min_free_vram_mb, cfg.solver.safety_margin_mb
        ));
    }
    let has_api_key = cfg
        .server
        .resolve_auth()
        .ok()
        .and_then(|a| a.api_key)
        .is_some();
    if !is_loopback_host(&cfg.server.host) && !has_api_key {
        config_warnings.push(format!(
            "server.host is '{}' (non-loopback) without server.api_key: /v1/* endpoints are exposed without authentication",
            cfg.server.host
        ));
    }

    let mut model_reports = Vec::new();
    let backend_holding_vram = gpu_section.active_processes.iter().any(|p| {
        p.name.as_deref().is_some_and(|n| {
            let lower = n.to_ascii_lowercase();
            lower.contains("llama-server") || lower.contains("vram-orchestrator")
        })
    });
    for m in resolved_models {
        let backend_name = cfg
            .resolve_backend(m.backend.as_deref())
            .map(|(n, _)| n)
            .unwrap_or_else(|_| "unknown".to_string());
        let mmproj_path_str = m
            .mmproj_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());
        let mmproj_exists = m.mmproj_path.as_ref().map(|p| p.exists());
        if m.mmproj_path.is_some() && mmproj_exists == Some(false) {
            config_warnings.push(format!(
                "model '{}' mmproj_path not found on disk: {}",
                m.id,
                mmproj_path_str.as_deref().unwrap_or("")
            ));
        }
        let extra_args_conflicts = detect_extra_args_conflicts(&m.extra_args);
        if !extra_args_conflicts.is_empty() {
            config_warnings.push(format!(
                "model '{}' extra_args contains solver-managed flag(s): {} (may override solver/Auto-Tuner choices)",
                m.id,
                extra_args_conflicts.join(", ")
            ));
        }
        let exists = m.path.exists();
        if !exists {
            model_reports.push(DoctorModelReport {
                id: m.id,
                path: m.path.to_string_lossy().into_owned(),
                backend: backend_name,
                exists: false,
                mmproj_path: mmproj_path_str,
                mmproj_exists,
                extra_args_conflicts,
                dry_run: None,
                error: Some("model file not found on disk".to_string()),
            });
            continue;
        }
        match GgufModelInfo::parse(&m.path) {
            Ok(info) => {
                let draft_info = m
                    .draft_path
                    .as_deref()
                    .and_then(|p| GgufModelInfo::parse(p).ok());
                let mmproj_spec = m.mmproj_path.as_deref().and_then(|p| {
                    estimate_mmproj_bytes(p).ok().map(|bytes| MmprojSpec {
                        path: p.to_path_buf(),
                        bytes,
                        offload_cpu: m.mmproj_offload_cpu,
                    })
                });
                let dry_run = selected_vram_info.as_ref().map(|gpu_info| {
                    let mut solver_cfg = cfg.solver.clone();
                    m.apply_to_solver(&mut solver_cfg);
                    let res = solve_with_options(
                        &info,
                        draft_info.as_ref(),
                        mmproj_spec.as_ref(),
                        gpu_info,
                        &host,
                        &solver_cfg,
                    );
                    let mut warnings = res.warnings;
                    if backend_holding_vram && !res.strict_gpu_satisfied {
                        warnings.push("Note: a local llama-server / vram-orchestrator instance is currently holding VRAM; dry-run reflects currently free VRAM".to_string());
                    }
                    DoctorDryRunSummary {
                        strategy: format!("{:?}", res.strategy),
                        context_size: res.ctx_size,
                        kv_type_k: res.kv_type_k.as_cli_value().to_string(),
                        kv_type_v: res.kv_type_v.as_cli_value().to_string(),
                        gpu_layers: res.ngl,
                        mmproj_enabled: res.mmproj_enabled,
                        mmproj_vram_mb: res.mmproj_vram_mb,
                        mmproj_offload_cpu: res.mmproj_offload_cpu,
                        projected_vram_mb: res.memory.total_projected_bytes as f64 / MIB as f64,
                        host_offload_mb: res.host_offload_bytes as f64 / MIB as f64,
                        strict_gpu_satisfied: res.strict_gpu_satisfied,
                        warnings,
                    }
                });
                model_reports.push(DoctorModelReport {
                    id: m.id,
                    path: m.path.to_string_lossy().into_owned(),
                    backend: backend_name,
                    exists: true,
                    mmproj_path: mmproj_path_str,
                    mmproj_exists,
                    extra_args_conflicts,
                    dry_run,
                    error: None,
                });
            }
            Err(e) => {
                model_reports.push(DoctorModelReport {
                    id: m.id,
                    path: m.path.to_string_lossy().into_owned(),
                    backend: backend_name,
                    exists: true,
                    mmproj_path: mmproj_path_str,
                    mmproj_exists,
                    extra_args_conflicts,
                    dry_run: None,
                    error: Some(format!("failed to parse GGUF: {e:#}")),
                });
            }
        }
    }

    DoctorReport {
        gpu: gpu_section,
        host: host_section,
        hardware,
        backends,
        config: DoctorConfigSection {
            config_path: config_path.map(|p| p.to_string_lossy().into_owned()),
            config_valid,
            validation_error,
            warnings: config_warnings,
            preload_model: cfg.server.preload_model.clone(),
            preload_delay_sec: cfg.server.preload_delay_sec,
            models: model_reports,
        },
    }
}

/// Redacts home directory prefix (`C:\Users\<name>` or `$HOME`) with `<USER_HOME>`.
pub fn redact_home_dir(text: &str) -> String {
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .ok();
    redact_home_dir_with(text, home.as_deref())
}

pub fn redact_home_dir_with(text: &str, home_opt: Option<&str>) -> String {
    let Some(home) = home_opt.filter(|s| !s.is_empty()) else {
        return text.to_string();
    };
    let trimmed = home.trim_end_matches(['\\', '/']);
    let mut out = replace_case_insensitive(text, trimmed, "<USER_HOME>");
    let slash_variant = trimmed.replace('\\', "/");
    if slash_variant != trimmed {
        out = replace_case_insensitive(&out, &slash_variant, "<USER_HOME>");
    }
    out
}

fn replace_case_insensitive(input: &str, needle: &str, replacement: &str) -> String {
    if needle.is_empty() {
        return input.to_string();
    }
    let lower_in = input.to_ascii_lowercase();
    let lower_needle = needle.to_ascii_lowercase();
    let mut result = String::with_capacity(input.len());
    let mut cursor = 0usize;
    while let Some(pos) = lower_in[cursor..].find(&lower_needle) {
        let abs = cursor + pos;
        result.push_str(&input[cursor..abs]);
        result.push_str(replacement);
        cursor = abs + lower_needle.len();
    }
    result.push_str(&input[cursor..]);
    result
}

/// Renders a human-readable diagnostic report with user home directory masked.
pub fn format_doctor_text(report: &DoctorReport) -> String {
    let mut lines = Vec::new();
    lines.push("=== vram-orchestrator doctor ===".to_string());

    // GPU
    lines.push("\n[GPU / NVML]".to_string());
    if report.gpu.nvml_ok {
        lines.push(format!(
            "  Driver version:   {}",
            report.gpu.driver_version.as_deref().unwrap_or("unknown")
        ));
        lines.push(format!(
            "  Selection:        index {} ({})",
            report
                .gpu
                .selected_gpu_index
                .map(|i| i.to_string())
                .unwrap_or_else(|| "none".into()),
            report.gpu.selection_mode
        ));
        lines.push(format!(
            "  VRAM Tier:        {} ({})",
            report.gpu.vram_tier.as_str(),
            report.gpu.vram_tier.display_label()
        ));
        for g in &report.gpu.gpus {
            let mark = if g.selected { " [selected]" } else { "" };
            let cc = g
                .compute_capability
                .map(|(maj, min)| format!(" | CUDA CC {maj}.{min}"))
                .unwrap_or_default();
            lines.push(format!(
                "  GPU [{}]:          [{}] {} — {:.0} MiB total, {:.0} MiB used, {:.0} MiB free{}{}",
                g.index, g.vendor, g.name, g.total_mb, g.used_mb, g.free_mb, cc, mark
            ));
        }
        if report.gpu.active_processes.is_empty() {
            lines.push("  Active processes: none".to_string());
        } else {
            lines.push(format!(
                "  Active processes: {} ({} ignored)",
                report.gpu.active_processes.len(),
                report
                    .gpu
                    .active_processes
                    .iter()
                    .filter(|p| p.ignored)
                    .count()
            ));
            for p in &report.gpu.active_processes {
                let name = p.name.as_deref().unwrap_or("<protected>");
                let mem = p
                    .used_vram_mb
                    .map(|m| format!("{m:.1} MiB"))
                    .unwrap_or_else(|| "WDDM N/A".into());
                let tag = if p.ignored { "ignored" } else { "active" };
                let kind = p.kind.as_deref().unwrap_or("graphics");
                lines.push(format!(
                    "    - pid {:>5}  {:<28}  {:<10}  [{}|{}]",
                    p.pid, name, mem, kind, tag
                ));
            }
        }
    } else {
        lines.push(format!(
            "  ERROR:            {}",
            report.gpu.error.as_deref().unwrap_or("NVML unavailable")
        ));
    }

    // Host
    lines.push("\n[Host]".to_string());
    lines.push(format!(
        "  CPU model:        {}",
        report.host.cpu_model.as_deref().unwrap_or("unknown")
    ));
    if let Some(mhz) = report.host.base_freq_mhz {
        lines.push(format!("  CPU base clock:   {} MHz", mhz));
    }
    lines.push(format!(
        "  CPU ISA flags:    {}",
        if report.host.isa_features.is_empty() {
            "none detected".to_string()
        } else {
            report.host.isa_features.join(", ")
        }
    ));
    lines.push(format!(
        "  RAM:              {:.0} MiB total, {:.0} MiB free",
        report.host.total_ram_mb, report.host.available_ram_mb
    ));
    lines.push(format!(
        "  CPU cores:        {} physical / {} logical",
        report.host.physical_cores, report.host.logical_cores
    ));
    lines.push(format!(
        "  Threads formula:  {}",
        report.host.thread_formula
    ));
    lines.push(format!(
        "  Fingerprint:      {}",
        report.hardware.fingerprint.hash
    ));

    // Backends
    lines.push("\n[Backends]".to_string());
    for b in &report.backends {
        lines.push(format!("  {} -> {} (exists: {})", b.name, b.path, b.exists));
        if let Some(v) = &b.version {
            lines.push(format!("    Version:        {v}"));
        }
        let flags_summary: Vec<String> = b
            .supported_flags
            .iter()
            .map(|(f, ok)| format!("{f}={}", if *ok { "yes" } else { "no" }))
            .collect();
        lines.push(format!("    Flags:          {}", flags_summary.join(", ")));
        if let Some(e) = &b.error {
            lines.push(format!("    Warning:        {e}"));
        }
    }

    // Config & Models
    lines.push("\n[Config & Models]".to_string());
    lines.push(format!(
        "  Config path:      {}",
        report.config.config_path.as_deref().unwrap_or("(defaults)")
    ));
    lines.push(format!(
        "  Valid:            {}",
        report.config.config_valid
    ));
    if let Some(err) = &report.config.validation_error {
        lines.push(format!("  Validation error: {err}"));
    }
    for w in &report.config.warnings {
        lines.push(format!("  WARNING:          {w}"));
    }
    if let Some(pm) = &report.config.preload_model {
        lines.push(format!(
            "  Preload model:    {} (delay {}s)",
            pm, report.config.preload_delay_sec
        ));
    }
    for m in &report.config.models {
        lines.push(format!(
            "  - {} [{}] (exists: {}) -> {}",
            m.id, m.backend, m.exists, m.path
        ));
        if let (Some(mp), Some(mp_ok)) = (&m.mmproj_path, m.mmproj_exists) {
            lines.push(format!("      mmproj (exists: {mp_ok}) -> {mp}"));
        }
        if !m.extra_args_conflicts.is_empty() {
            lines.push(format!(
                "      WARNING: extra_args conflicts with solver/tuner flags: {}",
                m.extra_args_conflicts.join(", ")
            ));
        }
        if let Some(d) = &m.dry_run {
            let mm_info = if d.mmproj_enabled {
                if d.mmproj_offload_cpu {
                    " | mmproj=cpu".to_string()
                } else {
                    format!(" | mmproj={:.0} MiB", d.mmproj_vram_mb)
                }
            } else {
                String::new()
            };
            lines.push(format!(
                "      dry-run: {} | ctx={} | kv={}/{} | ngl={} | vram={:.0} MiB | ram_offload={:.0} MiB{} | strict_ok={}",
                d.strategy,
                d.context_size,
                d.kv_type_k,
                d.kv_type_v,
                d.gpu_layers,
                d.projected_vram_mb,
                d.host_offload_mb,
                mm_info,
                d.strict_gpu_satisfied
            ));
            for w in &d.warnings {
                lines.push(format!("      ! {w}"));
            }
        } else if let Some(e) = &m.error {
            lines.push(format!("      WARNING: {e}"));
        }
    }

    redact_home_dir(&lines.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::MockHostTelemetry;
    use crate::vram::{MockVramProvider, VramInfo};
    use std::collections::HashMap;

    struct DummyInspector(HashMap<u32, String>);
    impl ProcessInspector for DummyInspector {
        fn process_name(&self, pid: u32) -> Option<String> {
            self.0.get(&pid).cloned()
        }
    }

    #[test]
    fn redacts_windows_and_posix_home_dir_case_insensitively() {
        let s = r"Path: c:\users\alice\AppData\Local\vram-orchestrator and C:/Users/Alice/models";
        let out = redact_home_dir_with(s, Some(r"C:\Users\Alice"));
        assert!(!out.to_ascii_lowercase().contains("alice"), "got: {out}");
        assert!(out.contains(r"<USER_HOME>\AppData\Local\vram-orchestrator"));
        assert!(out.contains("<USER_HOME>/models"));
    }

    #[test]
    fn help_flag_matching_avoids_prefix_false_positives() {
        let help = "  -t, --threads N\n  -tb, --threads-batch N\n  -fa, --flash-attn [on|off|auto]\n  -ts, --tensor-split";
        assert!(help_flag_present(help, "-t"));
        assert!(help_flag_present(help, "-tb"));
        assert!(help_flag_present(help, "-fa"));
        assert!(!help_flag_present(help, "--moe-cache-mib"));
        assert!(!help_flag_present(help, "-ot"));
    }

    #[test]
    fn doctor_json_contains_expected_sections_and_auto_gpu_selection() {
        let cfg = AppConfig::default();
        let vram = MockVramProvider {
            info: VramInfo {
                index: 0,
                vendor: "NVIDIA".into(),
                name: "Mock GPU".into(),
                total_bytes: 12288 * MIB,
                free_bytes: 10000 * MIB,
                used_bytes: 2288 * MIB,
                compute_capability: Some((8, 6)),
                source: "mock".into(),
            },
        };
        let host = MockHostTelemetry::from_mb(16384, 12000, 6, 12).with_cpu_details(
            Some("Mock CPU".into()),
            Some(3600),
            vec!["AVX2".into(), "FMA".into()],
        );
        let insp = DummyInspector(HashMap::new());
        let report = collect_doctor_report(&cfg, None, &vram, &host, &insp, |name, path| {
            let mut flags = BTreeMap::new();
            flags.insert("-fa".into(), true);
            DoctorBackendSection {
                name: name.into(),
                path: path.to_string_lossy().into_owned(),
                exists: true,
                version: Some("1.0-mock".into()),
                supported_flags: flags,
                error: None,
            }
        });
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["gpu"]["nvml_ok"], true);
        assert_eq!(json["gpu"]["selected_gpu_index"], 0);
        assert_eq!(json["gpu"]["selection_mode"], "auto_max_vram");
        assert_eq!(json["gpu"]["gpus"][0]["vendor"], "NVIDIA");
        assert_eq!(
            json["gpu"]["gpus"][0]["compute_capability"],
            serde_json::json!([8, 6])
        );
        assert_eq!(json["host"]["cpu_model"], "Mock CPU");
        assert_eq!(json["host"]["base_freq_mhz"], 3600);
        assert_eq!(
            json["host"]["isa_features"],
            serde_json::json!(["AVX2", "FMA"])
        );
        assert_eq!(json["host"]["recommended_threads"], 8);
        assert_eq!(json["host"]["recommended_threads_batch"], 10);
        assert!(json["hardware"]["fingerprint"]["hash"].is_string());
        assert_eq!(json["backends"][0]["version"], "1.0-mock");
        assert_eq!(json["backends"][0]["supported_flags"]["-fa"], true);
        assert!(json["config"].is_object());
    }

    #[test]
    fn warns_when_min_free_vram_mb_is_not_below_safety_margin_mb() {
        let mut cfg = AppConfig::default();
        cfg.auto_yield.enabled = true;
        cfg.auto_yield.min_free_vram_mb = 512;
        cfg.solver.safety_margin_mb = 384;

        let vram = MockVramProvider {
            info: VramInfo {
                index: 0,
                vendor: "NVIDIA".into(),
                name: "Mock GPU".into(),
                total_bytes: 12288 * MIB,
                free_bytes: 10000 * MIB,
                used_bytes: 2288 * MIB,
                compute_capability: None,
                source: "mock".into(),
            },
        };
        let host = MockHostTelemetry::from_mb(16384, 12000, 6, 12);
        let insp = DummyInspector(HashMap::new());
        let report = collect_doctor_report(&cfg, None, &vram, &host, &insp, |name, path| {
            DoctorBackendSection {
                name: name.into(),
                path: path.to_string_lossy().into_owned(),
                exists: false,
                version: None,
                supported_flags: BTreeMap::new(),
                error: None,
            }
        });
        assert!(
            report
                .config
                .warnings
                .iter()
                .any(|w| w.contains("min_free_vram_mb") && w.contains("safety_margin_mb")),
            "expected config warning, got {:?}",
            report.config.warnings
        );

        let mut safe_cfg = cfg;
        safe_cfg.auto_yield.min_free_vram_mb = 256;
        safe_cfg.solver.safety_margin_mb = 512;
        let safe_report =
            collect_doctor_report(&safe_cfg, None, &vram, &host, &insp, |name, path| {
                DoctorBackendSection {
                    name: name.into(),
                    path: path.to_string_lossy().into_owned(),
                    exists: false,
                    version: None,
                    supported_flags: BTreeMap::new(),
                    error: None,
                }
            });
        assert!(safe_report.config.warnings.is_empty());
    }
}
