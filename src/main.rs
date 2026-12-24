use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

use vram_orchestrator::benchmark::{
    BenchmarkEngine, BenchmarkEnvironment, BenchmarkRequest, BenchmarkResult, BenchmarkSpec,
};
use vram_orchestrator::config::{is_loopback_host, AppConfig, KvCacheType};
use vram_orchestrator::discovery::{
    curated_recommendations, DownloadManager, DownloadStatus, HfClient, ModelCatalog,
};
use vram_orchestrator::doctor::{collect_doctor_report, format_doctor_text, probe_backend_binary};
use vram_orchestrator::gguf::{estimate_mmproj_bytes, GgufModelInfo};
use vram_orchestrator::hardware::HardwareProfile;
use vram_orchestrator::host::{HostTelemetry, RealHostTelemetry};
use vram_orchestrator::performance::{PerformanceModel, PerformancePrediction};
use vram_orchestrator::proxy::{build_router, ProxyState};
use vram_orchestrator::solver::{
    format_command, solve_with_options, MmprojSpec, OffloadStrategy, MIB,
};
use vram_orchestrator::storage::{
    resolve_profile_store_path, total_shard_file_bytes, ProfileStore,
};
use vram_orchestrator::supervisor::{
    pick_free_local_port, BackendLaunchSpec, LlamaServerRunner, Supervisor, SystemProcessInspector,
};
use vram_orchestrator::tray::{TrayConfigRuntime, TrayHandle};
use vram_orchestrator::tuner::{
    detect_extra_args_conflicts, AutoTuner, BackendCapabilities, OptimizationResult,
    OptimizeRequest, TrialStatus, TuningBudget, TuningConfig, TuningGoal,
};
use vram_orchestrator::vram::{
    select_gpu_index, MockVramProvider, NvmlProvider, VramInfo, VramProvider,
};

#[derive(Debug, Parser)]
#[command(
    name = "vram-orchestrator",
    version,
    about = "VRAM-aware llama-server orchestrator for 6-12 GB NVIDIA GPUs"
)]
struct Cli {
    /// Path to TOML configuration file.
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Parse a .gguf model (or directory, or configured `--model` ID), inspect VRAM, and print the optimal llama-server command.
    DryRun {
        /// Path to a .gguf file (single or any shard of a split set) or a directory containing .gguf files.
        #[arg(required_unless_present = "model")]
        path: Option<PathBuf>,

        /// Model ID from config.toml (or scan_dirs) to dry-run with its per-model profile overrides.
        #[arg(long, conflicts_with = "path")]
        model: Option<String>,

        /// Override NVML GPU index.
        #[arg(long)]
        gpu: Option<u32>,

        /// Simulate free VRAM in MiB instead of querying NVML (useful for testing or non-NVIDIA hosts).
        #[arg(long, alias = "vram-mb")]
        mock_vram_mb: Option<u64>,

        /// Simulated total VRAM in MiB (only used with --mock-vram-mb).
        #[arg(long)]
        total_vram_mb: Option<u64>,

        /// Additional reclaimable VRAM in MiB expected when unloading the current model (Stage 2 hot-swap).
        #[arg(long)]
        reclaimable_vram_mb: Option<u64>,

        /// Override target context size (-c).
        #[arg(long)]
        target_ctx: Option<u32>,

        /// Override minimum acceptable context size.
        #[arg(long)]
        min_ctx: Option<u32>,

        /// Override strict_gpu mode (true/false).
        #[arg(long)]
        strict_gpu: Option<bool>,

        /// Optional draft model .gguf path for speculative decoding (-md).
        #[arg(long)]
        draft: Option<PathBuf>,

        /// Optional multimodal projector .gguf path (--mmproj).
        #[arg(long)]
        mmproj: Option<PathBuf>,

        /// Keep multimodal projector on CPU (--no-mmproj-offload).
        #[arg(long)]
        mmproj_offload_cpu: bool,

        /// Override llama-server executable path in the printed command.
        #[arg(long)]
        llama_server: Option<PathBuf>,

        /// Prefer a specific KV cache quantization first (f16, q8_0, q4_0).
        #[arg(long)]
        kv: Option<String>,
    },

    /// Start the OpenAI-compatible HTTP/SSE proxy and llama-server supervisor (lazy model loading).
    Serve {
        /// Override bind host (default from config: 127.0.0.1).
        #[arg(long)]
        host: Option<String>,

        /// Override bind port (default from config: 8080).
        #[arg(long)]
        port: Option<u16>,

        /// Enable native Windows system tray icon.
        #[arg(long, conflicts_with = "no_tray")]
        tray: bool,

        /// Explicitly disable system tray icon (overrides `[tray] enabled = true`).
        #[arg(long, conflicts_with = "tray")]
        no_tray: bool,

        /// Log file path (falls back to env VRAM_ORCHESTRATOR_LOG_FILE; also used by tray "Open Logs").
        #[arg(long)]
        log_file: Option<PathBuf>,
    },

    /// Inspect GPU/NVML, Host RAM/CPU, backend capabilities, and config/models readiness.
    Doctor {
        /// Output diagnostics as JSON (unredacted paths for automation).
        #[arg(long)]
        json: bool,
    },

    /// Run an empirical benchmark (startup, prefill/decode tok/s, TTFT, peak VRAM/RAM) for a model.
    Bench {
        /// Model ID from config.toml (or models_dir discovery).
        #[arg(long)]
        model: String,

        /// Optional preset ID to overlay onto solver configuration.
        #[arg(long)]
        preset: Option<String>,

        /// Number of measured runs (default: 3).
        #[arg(long, default_value_t = 3)]
        runs: u32,

        /// Approximate target prompt tokens (deterministic structured prompt).
        #[arg(long, default_value_t = 512)]
        prompt_tokens: u32,

        /// Maximum generated tokens per measured run.
        #[arg(long, default_value_t = 128)]
        gen_tokens: u32,

        /// Skip the warmup run (default performs 1 short 16-token warmup).
        #[arg(long)]
        no_warmup: bool,

        /// Output serialized BenchmarkResult as pure JSON to stdout (logs go to stderr).
        #[arg(long)]
        json: bool,
    },

    /// Run 2-phase coordinate Auto-Tuner for a model and save the winning profile.
    Optimize {
        /// Model ID from config.toml (or models_dir discovery).
        #[arg(long)]
        model: String,

        /// Optional preset ID to overlay onto solver configuration.
        #[arg(long)]
        preset: Option<String>,

        /// Search budget preset (quick or deep).
        #[arg(long, default_value = "quick")]
        budget: String,

        /// Optimization objective (balanced, max-decode, or max-prefill).
        #[arg(long, default_value = "balanced")]
        goal: String,

        /// Override maximum number of executed trials.
        #[arg(long)]
        max_trials: Option<usize>,

        /// Save the winning profile to the Profile Store (default: enabled).
        #[arg(long, conflicts_with = "no_apply")]
        apply: bool,

        /// Do not save the winning profile to the Profile Store.
        #[arg(long, conflicts_with = "apply")]
        no_apply: bool,

        /// Print the planned candidate queue and memory estimates without launching llama-server.
        #[arg(long)]
        dry_plan: bool,

        /// Disable high-confidence Model-Guided Pruning during optimization.
        #[arg(long)]
        no_model_prune: bool,

        /// Override Profile Store JSON path (defaults to `[tuner] profile_store_path`).
        #[arg(long)]
        store: Option<PathBuf>,

        /// Output serialized OptimizationResult as pure JSON to stdout (logs go to stderr).
        #[arg(long)]
        json: bool,
    },

    /// Predict TPS, corrected peak VRAM, OOM risk, and confidence for a model using Performance Model.
    Predict {
        /// Model ID from config.toml (or models_dir discovery).
        #[arg(long)]
        model: String,

        /// Optional preset ID to overlay onto solver configuration.
        #[arg(long)]
        preset: Option<String>,

        /// Override Profile Store JSON path (defaults to `[tuner] profile_store_path`).
        #[arg(long)]
        store: Option<PathBuf>,

        /// Output prediction report as pure JSON to stdout (logs go to stderr).
        #[arg(long)]
        json: bool,
    },

    /// Inspect or clear saved tuning profiles.
    Profiles {
        #[command(subcommand)]
        action: ProfilesAction,
    },

    /// Scan local directories for GGUF models, group split shards, attach mmproj, and score FitVerdict.
    Scan {
        /// Override directories to scan (defaults to `[discovery] scan_dirs` + legacy `models_dir`).
        #[arg(long)]
        dir: Option<PathBuf>,

        /// Output scan results as JSON.
        #[arg(long)]
        json: bool,
    },

    /// Search Hugging Face GGUF models, inspect a repository's quants, or list offline tier recommendations.
    Discover {
        /// Search query for Hugging Face GGUF repositories.
        #[arg(long)]
        query: Option<String>,

        /// Inspect all quants of a specific Hugging Face repository (`org/repo`).
        #[arg(long)]
        repo: Option<String>,

        /// Maximum search results or probed quants (default: 10).
        #[arg(long, default_value_t = 10)]
        limit: usize,

        /// Output results as JSON.
        #[arg(long)]
        json: bool,
    },

    /// Download a GGUF quant (all shards + optional mmproj) from Hugging Face with resume & SHA256 check.
    Pull {
        /// Hugging Face repository ID (`org/repo`).
        repo: String,

        /// Quantization label to download (e.g. `Q4_K_M`, `IQ4_XS`, `UD-IQ2_XS`).
        #[arg(long)]
        quant: String,

        /// Also download matching `mmproj*.gguf` projector if available.
        #[arg(long)]
        with_mmproj: bool,

        /// Override target download directory (defaults to `[discovery] download_dir` or `scan_dirs[0]`).
        #[arg(long)]
        dir: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
enum ProfilesAction {
    /// List saved tuning profiles and their compatibility with current hardware/driver.
    List {
        /// Override Profile Store JSON path.
        #[arg(long)]
        store: Option<PathBuf>,

        /// Output as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Remove a model's saved tuning profile or clear all profiles.
    Clear {
        /// Optional model ID to remove (omitting clears all profiles).
        #[arg(long)]
        model: Option<String>,

        /// Override Profile Store JSON path.
        #[arg(long)]
        store: Option<PathBuf>,
    },
}

fn fmt_mib(bytes: u64) -> String {
    format!("{:>8.1} MiB", bytes as f64 / MIB as f64)
}

fn fmt_mib_signed(bytes: i64) -> String {
    format!("{:>+8.1} MiB", bytes as f64 / MIB as f64)
}

fn strategy_short_label(strategy: &OffloadStrategy) -> String {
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

fn format_bench_table(
    res: &BenchmarkResult,
    strategy: &OffloadStrategy,
    ctx_size: u32,
    kv_k: KvCacheType,
    kv_v: KvCacheType,
    threads: Option<u32>,
    threads_batch: Option<u32>,
) -> String {
    let mut lines = Vec::new();
    lines.push("=== vram-orchestrator bench ===".to_string());
    lines.push(format!("  Model:            {}", res.environment.model_id));
    lines.push(format!(
        "  Strategy:         {}",
        strategy_short_label(strategy)
    ));
    lines.push(format!(
        "  Context / KV:     {} tokens | K={} / V={}",
        ctx_size,
        kv_k.as_cli_value(),
        kv_v.as_cli_value()
    ));
    let threads_str = match (threads, threads_batch) {
        (Some(t), Some(tb)) => format!("-t {t} / -tb {tb}"),
        (Some(t), None) => format!("-t {t}"),
        (None, Some(tb)) => format!("-tb {tb}"),
        (None, None) => "default".to_string(),
    };
    lines.push(format!("  CPU threads:      {threads_str}"));
    lines.push(format!(
        "  Fingerprint:      {}",
        res.environment.fingerprint.hash
    ));

    lines.push("\n[Performance]".to_string());
    let fmt_opt = |v: Option<f64>, unit: &str| {
        v.map(|x| format!("{x:.2} {unit}"))
            .unwrap_or_else(|| "N/A".to_string())
    };
    lines.push(format!(
        "  Startup time:     {}",
        fmt_opt(res.startup_time_ms, "ms")
    ));
    lines.push(format!(
        "  Median Prefill:   {} (min {}, max {})",
        fmt_opt(res.prefill_tps_median, "tok/s"),
        fmt_opt(res.prefill_tps_min, "tok/s"),
        fmt_opt(res.prefill_tps_max, "tok/s"),
    ));
    lines.push(format!(
        "  Median Decode:    {} (min {}, max {})",
        fmt_opt(res.decode_tps_median, "tok/s"),
        fmt_opt(res.decode_tps_min, "tok/s"),
        fmt_opt(res.decode_tps_max, "tok/s"),
    ));
    lines.push(format!(
        "  Median TTFT:      {} (min {}, max {})",
        fmt_opt(res.ttft_ms_median, "ms"),
        fmt_opt(res.ttft_ms_min, "ms"),
        fmt_opt(res.ttft_ms_max, "ms"),
    ));

    lines.push("\n[Memory]".to_string());
    let predicted = res.predicted_vram_mb;
    match res.vram_delta_mb {
        Some(actual_delta) => {
            let diff_mb = actual_delta - predicted;
            let diff_pct = if predicted > 0.0 {
                (diff_mb / predicted) * 100.0
            } else {
                0.0
            };
            lines.push(format!(
                "  VRAM Pred/Delta:  {predicted:.1} MiB predicted vs {actual_delta:.1} MiB delta ({diff_mb:+.1} MiB, {diff_pct:+.1}%)"
            ));
        }
        None => {
            lines.push(format!(
                "  VRAM Predicted:   {predicted:.1} MiB (actual delta N/A)"
            ));
        }
    }
    lines.push(format!(
        "  Actual Peak VRAM: {}",
        fmt_opt(res.peak_vram_mb, "MiB")
    ));
    lines.push(format!(
        "  Peak RAM:         {} (delta {})",
        fmt_opt(res.peak_ram_mb, "MiB"),
        fmt_opt(res.ram_delta_mb, "MiB")
    ));

    lines.push("\n[Status]".to_string());
    if res.successful {
        let stability = if res.background_load_warning {
            "OK (with warnings)"
        } else {
            "OK (stable)"
        };
        lines.push(format!("  Result:           {stability}"));
    } else {
        let reason = res
            .failure_reason
            .map(|r| r.to_string())
            .unwrap_or_else(|| "unknown".to_string());
        lines.push(format!(
            "  Result:           FAILED ({reason}) {}",
            res.failure_detail.as_deref().unwrap_or("")
        ));
    }
    for w in &res.warning_reasons {
        lines.push(format!("  WARNING:          {w}"));
    }
    lines.join("\n")
}

fn parse_kv_type(s: &str) -> Result<KvCacheType> {
    match s.to_ascii_lowercase().as_str() {
        "f16" => Ok(KvCacheType::F16),
        "q8_0" | "q8" => Ok(KvCacheType::Q8_0),
        "q4_0" | "q4" => Ok(KvCacheType::Q4_0),
        other => bail!("unsupported KV cache type '{other}' (expected f16, q8_0, or q4_0)"),
    }
}

fn parse_tuning_budget(s: &str) -> Result<TuningBudget> {
    match s.trim().to_ascii_lowercase().as_str() {
        "quick" => Ok(TuningBudget::Quick),
        "deep" => Ok(TuningBudget::Deep),
        other => bail!("unsupported budget '{other}' (expected quick or deep)"),
    }
}

fn parse_tuning_goal(s: &str) -> Result<TuningGoal> {
    match s.trim().to_ascii_lowercase().as_str() {
        "balanced" => Ok(TuningGoal::Balanced),
        "max-decode" | "max_decode" => Ok(TuningGoal::MaxDecode),
        "max-prefill" | "max_prefill" => Ok(TuningGoal::MaxPrefill),
        other => {
            bail!("unsupported goal '{other}' (expected balanced, max-decode, or max-prefill)")
        }
    }
}

fn format_optimize_table(
    res: &OptimizationResult,
    vram_tier: Option<vram_orchestrator::hardware::VramTier>,
    extra_args_conflicts: &[String],
) -> String {
    let mut lines = Vec::new();
    let tier_suffix = vram_tier
        .map(|t| format!(", tier={} ({})", t.as_str(), t.display_label()))
        .unwrap_or_default();
    lines.push(format!(
        "=== vram-orchestrator optimize (model={}, budget={:?}, goal={:?}{tier_suffix}) ===",
        res.model_id, res.budget, res.goal
    ));
    if !extra_args_conflicts.is_empty() {
        lines.push(format!(
            "  WARNING: extra_args conflicts with solver/tuner flags: {}",
            extra_args_conflicts.join(", ")
        ));
    }

    if res.dry_plan {
        lines.push("\n[Dry Plan Candidates]".to_string());
        lines.push(format!(
            "  {:<4} {:<13} {:<28} {:>9} {:>10} {:>10} {:>9} {:>9}  {}",
            "#",
            "Phase",
            "Label",
            "Pred VRAM",
            "Pred Dec",
            "Pred Pre",
            "Conf",
            "OOM Risk",
            "Safety / Hints"
        ));
        for c in &res.planned_candidates {
            let phase = format!("{:?}", c.phase);
            let (pred_d, pred_p, conf_s, oom_s, model_hint) = match &c.prediction {
                Some(p) => {
                    let hint = if c.phase != vram_orchestrator::tuner::CandidatePhase::Baseline
                        && p.confidence >= 0.70
                        && p.oom_risk >= 0.75
                    {
                        " [LIKELY MODEL PRUNE: OOM]"
                    } else {
                        ""
                    };
                    (
                        format!("{:.1}", p.predicted_decode_tps),
                        format!("{:.1}", p.predicted_prefill_tps),
                        format!("{:.0}% {}", p.confidence * 100.0, p.confidence_level),
                        format!("{:.0}%", p.oom_risk * 100.0),
                        hint,
                    )
                }
                None => ("—".into(), "—".into(), "—".into(), "—".into(), ""),
            };
            let ram_flag = if c.high_ram_pressure {
                " [HIGH RAM]"
            } else {
                ""
            };
            let safety = if c.safe_memory {
                format!("SAFE{ram_flag}{model_hint}")
            } else {
                format!(
                    "PRUNE: {}{ram_flag}{model_hint}",
                    c.prune_reason.as_deref().unwrap_or("unsafe")
                )
            };
            lines.push(format!(
                "  {:<4} {:<13} {:<28} {:>7.0} M {:>10} {:>10} {:>9} {:>9}  {}",
                format!("#{}", c.index),
                phase,
                c.label,
                c.predicted_vram_mb,
                pred_d,
                pred_p,
                conf_s,
                oom_s,
                safety
            ));
        }
        return lines.join("\n");
    }

    lines.push("\n[Trials]".to_string());
    lines.push(format!(
        "  {:<4} {:<24} {:>10} {:>11} {:>9} {:>10}  {:<12} {:>7}",
        "#", "Diff vs Baseline", "Decode", "Prefill", "TTFT ms", "Peak VRAM", "Status", "Score"
    ));
    for t in &res.trials {
        let decode_s = t
            .benchmark
            .as_ref()
            .and_then(|b| b.decode_tps_median)
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "—".into());
        let prefill_s = t
            .benchmark
            .as_ref()
            .and_then(|b| b.prefill_tps_median)
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "—".into());
        let ttft_s = t
            .benchmark
            .as_ref()
            .and_then(|b| b.ttft_ms_median)
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "—".into());
        let vram_s = t
            .benchmark
            .as_ref()
            .and_then(|b| b.peak_vram_mb)
            .map(|v| format!("{v:.0} M"))
            .unwrap_or_else(|| format!("{:.0}p M", t.predicted_vram_mb));
        let score_s = t
            .score
            .map(|s| format!("{s:.4}"))
            .unwrap_or_else(|| "—".into());
        let mark = if res.winner_index == Some(t.index) {
            "*"
        } else {
            ""
        };
        let warn_flag = if t
            .benchmark
            .as_ref()
            .is_some_and(|b| b.background_load_warning)
        {
            "!"
        } else {
            ""
        };
        lines.push(format!(
            "  {:<4} {:<24} {:>10} {:>11} {:>9} {:>10}  {:<12} {:>7}{mark}{warn_flag}",
            format!("#{}", t.index),
            t.diff,
            decode_s,
            prefill_s,
            ttft_s,
            vram_s,
            t.status.to_string(),
            score_s
        ));
        if matches!(
            t.status,
            TrialStatus::PrunedUnsafeMemory
                | TrialStatus::PrunedWatermark
                | TrialStatus::PrunedByModel
                | TrialStatus::Failed
                | TrialStatus::Cancelled
        ) {
            if let Some(d) = &t.status_detail {
                lines.push(format!("       └─ {d}"));
            }
        }
    }

    if let Some(acc) = &res.prediction_accuracy {
        lines.push("\n[Prediction vs Actual]".to_string());
        let vram_mae = acc
            .vram_mae_mb
            .map(|v| format!("{v:.1} MiB"))
            .unwrap_or_else(|| "N/A".to_string());
        lines.push(format!(
            "  Evaluated trials: {} | Decode MAPE: {:.1}% | Prefill MAPE: {:.1}% | VRAM MAE: {}",
            acc.evaluated_trials, acc.decode_mape_pct, acc.prefill_mape_pct, vram_mae
        ));
    }

    lines.push(String::new());
    if let Some(w_idx) = res.winner_index {
        let d_pct = res.decode_speedup_pct.unwrap_or(0.0);
        let p_pct = res.prefill_speedup_pct.unwrap_or(0.0);
        lines.push(format!(
            "Winner: #{w_idx} ({d_pct:+.1}% decode, {p_pct:+.1}% prefill vs baseline)"
        ));
        if res.applied {
            lines.push(format!(
                "Saved profile ID: {}",
                res.saved_profile_id.as_deref().unwrap_or("unknown")
            ));
        }
    } else {
        lines.push("Winner: none (no candidate succeeded)".to_string());
    }
    if res.cancelled {
        lines.push("Status: CANCELLED (completed benchmark history preserved)".to_string());
    }
    lines.join("\n")
}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut sigterm = signal(SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                if let Some(ref mut s) = sigterm {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let default_filter = match &cli.command {
        Commands::DryRun { .. }
        | Commands::Doctor { .. }
        | Commands::Bench { .. }
        | Commands::Optimize { .. }
        | Commands::Predict { .. }
        | Commands::Profiles { .. }
        | Commands::Scan { .. }
        | Commands::Discover { .. }
        | Commands::Pull { .. } => "warn",
        Commands::Serve { .. } => "info",
    };
    let force_stderr_logs = matches!(
        &cli.command,
        Commands::Bench { .. }
            | Commands::Doctor { .. }
            | Commands::Optimize { .. }
            | Commands::Predict { .. }
            | Commands::Profiles { .. }
            | Commands::Scan { .. }
            | Commands::Discover { .. }
            | Commands::Pull { .. }
    );
    let env_filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_filter));
    let log_file_for_subscriber = match &cli.command {
        Commands::Serve { log_file, .. } => log_file
            .clone()
            .or_else(|| std::env::var_os("VRAM_ORCHESTRATOR_LOG_FILE").map(PathBuf::from)),
        _ => None,
    };
    let _log_guard = if let Some(log_path) = log_file_for_subscriber {
        let (writer, guard) = vram_orchestrator::logging::spawn_rotating_log_writer(
            &log_path,
            vram_orchestrator::logging::DEFAULT_LOG_MAX_BYTES,
            vram_orchestrator::logging::DEFAULT_LOG_MAX_ARCHIVES,
            vram_orchestrator::logging::DEFAULT_LOG_SYNC_INTERVAL,
        )?;
        tracing_subscriber::fmt()
            .with_env_filter(env_filter)
            .with_target(false)
            .with_ansi(false)
            .with_writer(writer)
            .init();
        Some(guard)
    } else if force_stderr_logs {
        tracing_subscriber::fmt()
            .with_env_filter(env_filter)
            .with_target(false)
            .with_writer(std::io::stderr)
            .init();
        None
    } else {
        tracing_subscriber::fmt()
            .with_env_filter(env_filter)
            .with_target(false)
            .init();
        None
    };

    let run_res = run_command(cli).await;
    if let Err(ref err) = run_res {
        tracing::error!(error = %format!("{err:#}"), "fatal error exiting vram-orchestrator");
    }
    if let Some(ref guard) = _log_guard {
        guard.flush();
    }
    run_res
}

async fn run_command(cli: Cli) -> Result<()> {
    let mut cfg = match &cli.config {
        Some(path) => AppConfig::load_from_file(path)?,
        None => AppConfig::default(),
    };

    match cli.command {
        Commands::DryRun {
            path,
            model: model_id_arg,
            gpu,
            mock_vram_mb,
            total_vram_mb,
            reclaimable_vram_mb,
            target_ctx,
            min_ctx,
            strict_gpu,
            draft,
            mmproj,
            mmproj_offload_cpu,
            llama_server,
            kv,
        } => {
            let mut matched_profile: Option<vram_orchestrator::config::ModelProfile> = None;
            let resolved_path = if let Some(ref mid) = model_id_arg {
                let models = resolve_cli_models(&cfg, &NvmlProvider).await?;
                let prof = models.into_iter().find(|m| m.id == *mid).with_context(|| {
                    format!("model '{mid}' not found in configuration or scan_dirs")
                })?;
                prof.apply_to_solver(&mut cfg.solver);
                if let Ok((_, bin_path)) = cfg.resolve_backend(prof.backend.as_deref()) {
                    cfg.server.llama_server_path = bin_path;
                }
                let p = prof.path.clone();
                matched_profile = Some(prof);
                p
            } else {
                path.expect("clap requires path or --model")
            };

            if let Some(g) = gpu {
                cfg.solver.gpu_index = Some(g);
            }
            if let Some(r_mb) = reclaimable_vram_mb {
                cfg.solver.reclaimable_vram_bytes = r_mb.saturating_mul(MIB);
            }
            if let Some(c) = target_ctx {
                cfg.solver.target_context = c;
            }
            if let Some(c) = min_ctx {
                cfg.solver.min_context = c;
            }
            if let Some(s) = strict_gpu {
                cfg.solver.strict_gpu = s;
            }
            if let Some(srv) = llama_server {
                cfg.server.llama_server_path = srv;
            }
            if let Some(kv_str) = kv {
                let preferred = parse_kv_type(&kv_str)?;
                cfg.solver.kv_cache_preferences.retain(|&t| t != preferred);
                cfg.solver.kv_cache_preferences.insert(0, preferred);
            }

            let effective_draft =
                draft.or_else(|| matched_profile.as_ref().and_then(|p| p.draft_path.clone()));
            let effective_mmproj =
                mmproj.or_else(|| matched_profile.as_ref().and_then(|p| p.mmproj_path.clone()));
            let effective_mmproj_cpu = mmproj_offload_cpu
                || matched_profile
                    .as_ref()
                    .is_some_and(|p| p.mmproj_offload_cpu);

            let model = GgufModelInfo::parse(&resolved_path)?;
            let draft_info = effective_draft
                .as_deref()
                .map(GgufModelInfo::parse)
                .transpose()?;
            let mmproj_spec = match effective_mmproj {
                Some(mp) => Some(MmprojSpec {
                    bytes: estimate_mmproj_bytes(&mp)?,
                    path: mp,
                    offload_cpu: effective_mmproj_cpu,
                }),
                None => None,
            };

            let (vram, gpu_procs) = match mock_vram_mb {
                Some(free_mb) => {
                    let idx = cfg.solver.gpu_index.unwrap_or(0);
                    let total_mb = total_vram_mb.unwrap_or_else(|| free_mb.max(12288));
                    let p = MockVramProvider::from_mb("Simulated GPU", total_mb, free_mb);
                    (p.query_gpu(idx)?, Vec::new())
                }
                None => {
                    let gpus = NvmlProvider.list_gpus().unwrap_or_default();
                    let idx = select_gpu_index(cfg.solver.gpu_index, &gpus);
                    let info = NvmlProvider.query_gpu(idx)?;
                    let procs = NvmlProvider
                        .query_graphics_processes(idx)
                        .unwrap_or_default();
                    (info, procs)
                }
            };

            let host = RealHostTelemetry.query_host();
            let res = solve_with_options(
                &model,
                draft_info.as_ref(),
                mmproj_spec.as_ref(),
                &vram,
                &host,
                &cfg.solver,
            );

            println!("=== MODEL ===");
            println!(
                "  Name:             {}",
                model.name.as_deref().unwrap_or("(unnamed)")
            );
            println!("  Entry:            {}", model.path.display());
            println!(
                "  Architecture:     {} (GGUF v{})",
                model.architecture, model.version
            );
            println!(
                "  Shards / Tensors: {} / {}",
                model.shards.len(),
                model.tensor_count
            );
            println!(
                "  Layers:           {} total ({} KV attn, {} recurrent)",
                model.block_count,
                model.kv_layer_count(),
                model.recurrent_layer_count()
            );
            println!(
                "  Heads / Head dim: {} Q / {} KV | K={} V={}",
                model.head_count,
                model.head_count_kv_summary(),
                model.key_length,
                model.value_length
            );
            println!("  Max context:      {}", model.context_length);
            if model.is_moe() {
                println!(
                    "  MoE experts:      {} total ({} active)",
                    model.expert_count, model.expert_used_count
                );
            }
            if let Some(tok_model) = &model.tokenizer_model {
                println!("  Tokenizer model:  {}", tok_model);
            }
            if let Some(vs) = model.vocab_size {
                println!("  Vocab size:       {} (skipped via seek)", vs);
            }
            println!(
                "  Parse time:       {:.3} ms",
                model.parse_time_us as f64 / 1000.0
            );

            println!("\n=== WEIGHTS BREAKDOWN ===");
            println!("  Total weights:    {}", fmt_mib(model.total_weights_bytes));
            println!("  Dense layers:     {}", fmt_mib(model.dense_layer_bytes));
            if model.moe_expert_bytes > 0 {
                println!("  MoE experts:      {}", fmt_mib(model.moe_expert_bytes));
            }
            if model.has_mtp {
                println!(
                    "  MTP / nextn:      {} (layers {:?})",
                    fmt_mib(model.mtp_bytes),
                    model.mtp_layer_indices
                );
            }
            println!("  Token embd:       {}", fmt_mib(model.token_embd_bytes));
            if model.per_layer_embd_bytes > 0 {
                println!(
                    "  Per-layer embd:   {}",
                    fmt_mib(model.per_layer_embd_bytes)
                );
            }
            println!("  Output head:      {}", fmt_mib(model.output_bytes));
            if model.other_bytes > 0 {
                println!("  Other tensors:    {}", fmt_mib(model.other_bytes));
            }

            println!("\n=== GPU / VRAM ({}) ===", vram.source);
            println!("  Device [{}]:       {}", vram.index, vram.name);
            println!("  Total:            {}", fmt_mib(vram.total_bytes));
            println!("  Used:             {}", fmt_mib(vram.used_bytes));
            println!("  Free:             {}", fmt_mib(vram.free_bytes));
            if !gpu_procs.is_empty() {
                let unavail = gpu_procs
                    .iter()
                    .filter(|p| p.used_memory_bytes.is_none())
                    .count();
                println!(
                    "  3D processes:     {} active ({} with WDDM Unavailable memory)",
                    gpu_procs.len(),
                    unavail
                );
            }

            let strategy_label = match &res.strategy {
                OffloadStrategy::AllGpu => "AllGpu".to_string(),
                OffloadStrategy::PerLayerEmbdCpu => "PerLayerEmbdCpu".to_string(),
                OffloadStrategy::PartialMoeOffload {
                    gpu_moe_layers,
                    total_moe_layers,
                } => format!("PartialMoeOffload ({gpu_moe_layers}/{total_moe_layers} MoE layers GPU)"),
                OffloadStrategy::MoeDynamicCache {
                    cache_mib,
                    total_moe_layers,
                } => format!("MoeDynamicCache ({total_moe_layers} CPU MoE + {cache_mib} MiB cache)"),
                OffloadStrategy::HybridMoeCache {
                    gpu_moe_layers,
                    total_moe_layers,
                    cache_mib,
                } => format!(
                    "HybridMoeCache ({gpu_moe_layers}/{total_moe_layers} static GPU + {cache_mib} MiB cache)"
                ),
                OffloadStrategy::MoeExpertsCpu => "MoeExpertsCpu".to_string(),
                OffloadStrategy::MoeAndPerLayerEmbdCpu => "MoeAndPerLayerEmbdCpu".to_string(),
                OffloadStrategy::PartialLayers {
                    gpu_layers,
                    total_layers,
                } => format!("PartialLayers ({gpu_layers}/{total_layers})"),
            };

            println!("\n=== SOLVER DECISION ===");
            println!("  Strategy:         {}", strategy_label);
            println!(
                "  strict_gpu:       {} (satisfied: {})",
                cfg.solver.strict_gpu, res.strict_gpu_satisfied
            );
            println!(
                "  Context (-c):     {} tokens (slots -np: {})",
                res.ctx_size, res.parallel
            );
            println!(
                "  KV cache:         K={} / V={} (flash_attn={})",
                res.kv_type_k.as_cli_value(),
                res.kv_type_v.as_cli_value(),
                res.flash_attn.as_cli_value()
            );
            println!("  GPU layers (-ngl): {}/{}", res.ngl, res.total_layers);
            if res.total_moe_layers > 0 {
                println!(
                    "  MoE layers (GPU): {}/{} ({:.1} MiB GPU / {:.1} MiB CPU)",
                    res.gpu_moe_layers,
                    res.total_moe_layers,
                    res.gpu_moe_bytes as f64 / MIB as f64,
                    res.cpu_moe_bytes as f64 / MIB as f64
                );
            }
            if let Some(cache_mib) = res.moe_cache_mib {
                println!(
                    "  MoE GPU cache:    {} MiB (cpu-share {:.2})",
                    cache_mib,
                    res.moe_cache_cpu_share.unwrap_or(0.5)
                );
            }
            if res.mtp_enabled {
                println!(
                    "  MTP speculative:  on (n_max={})",
                    res.mtp_draft_n_max.unwrap_or(0)
                );
            } else {
                println!("  MTP speculative:  off");
            }
            if let (Some(t), Some(tb)) = (res.threads, res.threads_batch) {
                println!("  CPU threads:      -t {} / -tb {}", t, tb);
            }
            println!(
                "  Host RAM offload: {:.1} MiB (avail {:.1} MiB)",
                res.host_offload_bytes as f64 / MIB as f64,
                res.available_ram_bytes as f64 / MIB as f64
            );
            println!(
                "  Batch (-b / -ub): {} / {}",
                res.batch_size, res.ubatch_size
            );
            if !res.override_tensors.is_empty() {
                println!("  Tensor overrides: {}", res.override_tensors.join(","));
            }
            if let Some(dp) = &res.draft_model_path {
                println!(
                    "  Draft (-md):      {} (-ngld {})",
                    dp.display(),
                    res.draft_ngl.unwrap_or(0)
                );
            }
            if res.mmproj_enabled {
                if res.mmproj_offload_cpu {
                    println!("  Multimodal:       CPU offload (--no-mmproj-offload)");
                } else {
                    println!(
                        "  Multimodal:       GPU ({:.1} MiB incl. 256 MiB vision reserve)",
                        res.mmproj_vram_mb
                    );
                }
            }

            let m = &res.memory;
            println!("\n=== MEMORY BUDGET ===");
            println!("  Free VRAM:        {}", fmt_mib(m.free_vram_bytes));
            if m.reclaimable_vram_bytes > 0 {
                println!("  + Reclaimable:    {}", fmt_mib(m.reclaimable_vram_bytes));
                println!(
                    "  = Effective free: {}",
                    fmt_mib(m.effective_free_vram_bytes)
                );
            }
            println!("  - Safety margin:  {}", fmt_mib(m.safety_margin_bytes));
            println!("  - CUDA overhead:  {}", fmt_mib(m.cuda_overhead_bytes));
            println!("  - Compute buffer: {}", fmt_mib(m.compute_buffer_bytes));
            if m.draft_model_bytes > 0 {
                println!("  - Draft model:    {}", fmt_mib(m.draft_model_bytes));
            }
            if m.mmproj_vram_bytes > 0 {
                println!("  - MMProj + vis:   {}", fmt_mib(m.mmproj_vram_bytes));
            }
            println!("  = Usable budget:  {}", fmt_mib(m.usable_for_model_bytes));
            println!("  Weights (GPU):    {}", fmt_mib(m.weights_gpu_bytes));
            if m.weights_cpu_bytes > 0 {
                println!("  Weights (CPU):    {}", fmt_mib(m.weights_cpu_bytes));
            }
            println!("  KV cache:         {}", fmt_mib(m.kv_cache_bytes));
            if m.recurrent_state_bytes > 0 {
                println!("  Recurrent state:  {}", fmt_mib(m.recurrent_state_bytes));
            }
            println!("  Projected GPU:    {}", fmt_mib(m.total_projected_bytes));
            println!(
                "  Headroom left:    {}",
                fmt_mib_signed(m.headroom_after_load_bytes)
            );

            let extra_args_warnings = matched_profile
                .as_ref()
                .map(|p| detect_extra_args_conflicts(&p.extra_args))
                .unwrap_or_default();
            if !extra_args_warnings.is_empty() {
                println!(
                    "  extra_args warn:  conflicts stripped ({})",
                    extra_args_warnings.join(", ")
                );
            } else if matched_profile.is_some() {
                println!("  extra_args warn:  none");
            }

            if !res.warnings.is_empty() {
                println!("\n=== WARNINGS ===");
                for w in &res.warnings {
                    println!("  ! {w}");
                }
            }

            let cmd_args = if let Some(ref prof) = matched_profile {
                let (filtered, _) =
                    vram_orchestrator::tuner::strip_conflicting_extra_args(&prof.extra_args);
                let mut combined = res.args.clone();
                combined.extend(filtered);
                combined
            } else {
                res.args.clone()
            };
            println!("\n=== COMMAND ===");
            println!(
                "  {}",
                format_command(&cfg.server.llama_server_path, &cmd_args)
            );
        }

        Commands::Serve {
            host,
            port,
            tray,
            no_tray,
            log_file,
        } => {
            if let Some(h) = host {
                cfg.server.host = h;
            }
            if let Some(p) = port {
                cfg.server.port = p;
            }
            let tray_enabled = if tray {
                true
            } else if no_tray {
                false
            } else {
                cfg.tray.enabled
            };

            let models = cfg.validate()?;
            let bind_addr: SocketAddr = format!("{}:{}", cfg.server.host, cfg.server.port)
                .parse()
                .with_context(|| {
                    format!(
                        "invalid listen address '{}:{}'",
                        cfg.server.host, cfg.server.port
                    )
                })?;

            let (_, server_bin) = cfg.resolve_backend(None)?;
            if !server_bin.exists() {
                warn!(
                    path = %server_bin.display(),
                    "default backend binary path does not currently exist on disk"
                );
            }
            if cfg.auto_yield.enabled
                && cfg.auto_yield.min_free_vram_mb >= cfg.solver.safety_margin_mb
            {
                warn!(
                    min_free_vram_mb = cfg.auto_yield.min_free_vram_mb,
                    safety_margin_mb = cfg.solver.safety_margin_mb,
                    "auto_yield.min_free_vram_mb >= solver.safety_margin_mb; Auto-Yield may false-trigger on the loaded model after Ready"
                );
            }

            let auth = cfg.server.resolve_auth()?;
            if !is_loopback_host(&cfg.server.host) && auth.api_key.is_none() {
                warn!(
                    host = %cfg.server.host,
                    "server.host is non-loopback without server.api_key; /v1/* endpoints are exposed without authentication"
                );
            }
            info!(
                addr = %bind_addr,
                model_count = models.len(),
                tray = tray_enabled,
                auth_enabled = auth.api_key.is_some(),
                admin_auth_enabled = auth.admin_api_key.is_some() || auth.api_key.is_some(),
                admin_localhost_only = auth.admin_localhost_only,
                "starting vram-orchestrator (lazy loading enabled)"
            );
            for m in &models {
                info!(id = %m.id, path = %m.path.display(), backend = ?m.backend, "registered model");
            }

            let config_dir = cli.config.as_deref().and_then(|p| p.parent());
            let resolved_store_path =
                resolve_profile_store_path(&cfg.tuner.profile_store_path, config_dir);
            cfg.tuner.profile_store_path = resolved_store_path;
            if let Some(cal_path) = cfg.wddm_guard.calibration_file.clone() {
                cfg.wddm_guard.calibration_file = Some(
                    vram_orchestrator::supervisor::wddm::resolve_calibration_path(
                        &cal_path, config_dir,
                    ),
                );
            }

            let runner = Arc::new(LlamaServerRunner::new()?);
            let vram = Arc::new(NvmlProvider);
            let supervisor = Arc::new(Supervisor::new(cfg, models, vram, runner));
            if !supervisor.catalog().scan_dirs().is_empty() {
                match supervisor.rescan_models().await {
                    Ok(summary) => info!(
                        total = summary.total_models,
                        discovered = summary.discovered_models,
                        incomplete = summary.incomplete_models,
                        "initial local model scan completed"
                    ),
                    Err(e) => warn!(error = %e, "initial local model scan failed"),
                }
            }
            let (shutdown_tx, shutdown_rx) = watch::channel(false);
            let idle_task = supervisor.spawn_idle_watcher(shutdown_rx.clone());
            let yield_task = supervisor.spawn_auto_yield_watcher(shutdown_rx.clone());
            let preload_task = supervisor.spawn_preload_task(shutdown_rx.clone());
            supervisor.spawn_prediction_warmup();

            let mut tray_handle = if tray_enabled {
                let effective_log_file = log_file
                    .or_else(|| std::env::var_os("VRAM_ORCHESTRATOR_LOG_FILE").map(PathBuf::from));
                let config_dir = cli
                    .config
                    .as_deref()
                    .and_then(|p| p.parent().map(|d| d.to_path_buf()));
                let tray_host = if bind_addr.ip().is_unspecified() {
                    std::net::SocketAddr::from(([127, 0, 0, 1], bind_addr.port())).to_string()
                } else {
                    bind_addr.to_string()
                };
                match TrayHandle::spawn(TrayConfigRuntime {
                    supervisor: Arc::clone(&supervisor),
                    rt_handle: tokio::runtime::Handle::current(),
                    shutdown_tx: shutdown_tx.clone(),
                    web_ui_url: format!("http://{tray_host}/"),
                    status_url: format!("http://{tray_host}/admin/status"),
                    log_file: effective_log_file,
                    config_dir,
                }) {
                    Ok(h) => Some(h),
                    Err(e) => {
                        warn!(error = %e, "failed to initialize system tray; continuing headless");
                        None
                    }
                }
            } else {
                None
            };

            let proxy_state = ProxyState::with_auth(Arc::clone(&supervisor), auth)?;
            let app = build_router(proxy_state);
            let listener = TcpListener::bind(bind_addr)
                .await
                .with_context(|| format!("failed to bind HTTP server on {bind_addr}"))?;

            info!("OpenAI-compatible proxy listening on http://{bind_addr}");

            let mut shutdown_wait_rx = shutdown_rx.clone();
            let mut shutdown_deadline_rx = shutdown_rx;
            let supervisor_shutdown = Arc::clone(&supervisor);
            let serve_fut = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .with_graceful_shutdown(async move {
                tokio::select! {
                    _ = wait_for_shutdown_signal() => {
                        info!("shutdown signal received, stopping proxy, idle watcher, and Auto-Yield");
                        supervisor_shutdown.request_shutdown();
                        let _ = shutdown_tx.send(true);
                    }
                    res = shutdown_wait_rx.changed() => {
                        if res.is_ok() && *shutdown_wait_rx.borrow() {
                            info!("shutdown requested by system tray");
                            supervisor_shutdown.request_shutdown();
                        }
                    }
                }
            });

            // Bound graceful HTTP drain to 5s after shutdown is triggered so hung SSE clients
            // can never prevent `supervisor.shutdown()` from terminating `llama-server` and freeing VRAM.
            let serve_res = tokio::select! {
                res = serve_fut => Some(res),
                _ = async move {
                    if !*shutdown_deadline_rx.borrow() {
                        while shutdown_deadline_rx.changed().await.is_ok() {
                            if *shutdown_deadline_rx.borrow() {
                                break;
                            }
                        }
                    }
                    tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                } => {
                    warn!("HTTP server graceful shutdown timed out after 5s (hanging SSE clients?); forcing shutdown");
                    None
                }
            };
            if let Some(res) = serve_res {
                res.context("HTTP server failed")?;
            }

            if let Some(h) = tray_handle.as_mut() {
                h.shutdown();
            }
            let _ = tokio::time::timeout(std::time::Duration::from_secs(2), idle_task).await;
            let _ = tokio::time::timeout(std::time::Duration::from_secs(2), yield_task).await;
            if let Some(t) = preload_task {
                let _ = tokio::time::timeout(std::time::Duration::from_secs(2), t).await;
            }
            supervisor.shutdown().await;
            info!("orchestrator exited cleanly");
        }

        Commands::Doctor { json } => {
            let report = tokio::task::spawn_blocking(move || {
                collect_doctor_report(
                    &cfg,
                    cli.config.as_deref(),
                    &NvmlProvider,
                    &RealHostTelemetry,
                    &SystemProcessInspector,
                    probe_backend_binary,
                )
            })
            .await
            .context("doctor task panicked")?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("{}", format_doctor_text(&report));
            }
        }

        Commands::Bench {
            model,
            preset,
            runs,
            prompt_tokens,
            gen_tokens,
            no_warmup,
            json,
        } => {
            let models = resolve_cli_models(&cfg, &NvmlProvider).await?;
            let profile = models
                .into_iter()
                .find(|m| m.id == model)
                .with_context(|| {
                    format!("model '{model}' not found in configuration or scan_dirs")
                })?;

            let mut solver_cfg = cfg.solver.clone();
            profile.apply_to_solver(&mut solver_cfg);
            if let Some(preset_id) = &preset {
                let norm = preset_id.trim().to_ascii_lowercase();
                if norm != "default" {
                    let presets = cfg.resolved_presets();
                    let found = presets.iter().find(|p| p.id == norm).with_context(|| {
                        format!("preset '{preset_id}' not found in configuration")
                    })?;
                    found.apply_to_solver(&mut solver_cfg);
                }
            }

            let (backend_name, executable) = cfg.resolve_backend(profile.backend.as_deref())?;
            if !executable.exists() {
                bail!("backend executable not found: {}", executable.display());
            }

            let model_path = profile.path.clone();
            let draft_path = profile.draft_path.clone();
            let mmproj_path = profile.mmproj_path.clone();
            let mmproj_offload_cpu = profile.mmproj_offload_cpu;
            let gpu_index_cfg = solver_cfg.gpu_index;
            let exec_for_probe = executable.clone();
            let bname_for_probe = backend_name.clone();

            let (
                hw,
                host_info,
                gguf_info,
                draft_info,
                mmproj_spec,
                model_file_size_bytes,
                backend_version,
            ) = tokio::task::spawn_blocking(move || -> Result<_> {
                let hw = HardwareProfile::collect(&NvmlProvider, &RealHostTelemetry, gpu_index_cfg);
                let host_info = RealHostTelemetry.query_host();
                let gguf_info = GgufModelInfo::parse(&model_path)?;
                let draft_info = draft_path
                    .as_deref()
                    .map(GgufModelInfo::parse)
                    .transpose()?;
                let mmproj_spec = match mmproj_path {
                    Some(mp) => Some(MmprojSpec {
                        bytes: estimate_mmproj_bytes(&mp)?,
                        path: mp,
                        offload_cpu: mmproj_offload_cpu,
                    }),
                    None => None,
                };
                let total_file_bytes: u64 = gguf_info
                    .shards
                    .iter()
                    .filter_map(|s| std::fs::metadata(s).ok().map(|m| m.len()))
                    .sum();
                let probe = probe_backend_binary(&bname_for_probe, &exec_for_probe);
                Ok((
                    hw,
                    host_info,
                    gguf_info,
                    draft_info,
                    mmproj_spec,
                    total_file_bytes,
                    probe.version,
                ))
            })
            .await
            .context("benchmark preparation task panicked")??;

            let vram_for_solver = hw
                .selected_gpu()
                .map(|g| VramInfo {
                    index: g.index,
                    vendor: g.vendor.clone(),
                    name: g.name.clone(),
                    total_bytes: g.total_bytes,
                    free_bytes: g.free_bytes,
                    used_bytes: g.used_bytes,
                    compute_capability: g.compute_capability,
                    source: g.source.clone(),
                })
                .unwrap_or_else(|| VramInfo {
                    index: 0,
                    vendor: "CPU".to_string(),
                    name: "No NVIDIA GPU (CPU fallback)".to_string(),
                    total_bytes: 0,
                    free_bytes: 0,
                    used_bytes: 0,
                    compute_capability: None,
                    source: "cpu_fallback".to_string(),
                });

            let plan = solve_with_options(
                &gguf_info,
                draft_info.as_ref(),
                mmproj_spec.as_ref(),
                &vram_for_solver,
                &host_info,
                &solver_cfg,
            );
            let port = pick_free_local_port()?;
            let args = TuningConfig::apply_to_launch_args(&plan, port, &profile.extra_args);

            let predicted_vram_mb = plan.memory.total_projected_bytes as f64 / MIB as f64;
            let environment = BenchmarkEnvironment {
                fingerprint: hw.fingerprint.clone(),
                gpu_name: hw.selected_gpu().map(|g| g.name.clone()),
                driver_version: hw.selected_gpu().and_then(|g| g.driver_version.clone()),
                backend_version,
                model_id: profile.id.clone(),
                model_file_size_bytes,
                launch_args: args.clone(),
                predicted_vram_mb,
                timestamp_utc: chrono::Utc::now().to_rfc3339(),
            };

            let launch_spec = BackendLaunchSpec {
                model_id: profile.id.clone(),
                backend_name,
                executable,
                port,
                args,
                startup_timeout: std::time::Duration::from_secs(
                    cfg.server.startup_timeout_sec.max(1),
                ),
                visible_gpu_index: solver_cfg.gpu_index.or(hw.selected_gpu_index),
                api_key: None,
            };

            let spec = BenchmarkSpec {
                prompt_tokens_target: prompt_tokens.max(16),
                max_gen_tokens: gen_tokens.max(1),
                warmup_runs: if no_warmup { 0 } else { 1 },
                measured_runs: runs.max(1),
                ..BenchmarkSpec::default()
            };

            let (cancel_tx, cancel_rx) = watch::channel(false);
            let signal_task = tokio::spawn(async move {
                wait_for_shutdown_signal().await;
                let _ = cancel_tx.send(true);
            });

            let runner = Arc::new(LlamaServerRunner::new()?);
            let engine = BenchmarkEngine::new(
                runner,
                Arc::new(NvmlProvider),
                Arc::new(RealHostTelemetry),
                Arc::new(SystemProcessInspector),
                cfg.auto_yield.clone(),
            )?;

            let result = engine
                .run(BenchmarkRequest {
                    spec,
                    launch_spec,
                    environment,
                    gpu_index: solver_cfg.gpu_index.or(hw.selected_gpu_index),
                    check_auto_yield: cfg.auto_yield.enabled,
                    cancel_rx,
                })
                .await;
            signal_task.abort();

            if json {
                println!("{}", serde_json::to_string_pretty(&result)?);
            } else {
                println!(
                    "{}",
                    format_bench_table(
                        &result,
                        &plan.strategy,
                        plan.ctx_size,
                        plan.kv_type_k,
                        plan.kv_type_v,
                        plan.threads,
                        plan.threads_batch
                    )
                );
            }

            if !result.successful {
                bail!(
                    "benchmark failed ({}): {}",
                    result
                        .failure_reason
                        .map(|r| r.to_string())
                        .unwrap_or_else(|| "unknown".to_string()),
                    result.failure_detail.as_deref().unwrap_or("")
                );
            }
        }

        Commands::Optimize {
            model,
            preset,
            budget,
            goal,
            max_trials,
            apply: _,
            no_apply,
            dry_plan,
            no_model_prune,
            store,
            json,
        } => {
            let budget_val = parse_tuning_budget(&budget)?;
            let goal_val = parse_tuning_goal(&goal)?;
            let max_trials_val = max_trials.unwrap_or_else(|| budget_val.max_trials()).max(1);
            let apply_winner = !no_apply && !dry_plan;

            let models = resolve_cli_models(&cfg, &NvmlProvider).await?;
            let profile = models
                .into_iter()
                .find(|m| m.id == model)
                .with_context(|| {
                    format!("model '{model}' not found in configuration or scan_dirs")
                })?;

            let mut solver_cfg = cfg.solver.clone();
            profile.apply_to_solver(&mut solver_cfg);
            if let Some(preset_id) = &preset {
                let norm = preset_id.trim().to_ascii_lowercase();
                if norm != "default" {
                    let presets = cfg.resolved_presets();
                    let found = presets.iter().find(|p| p.id == norm).with_context(|| {
                        format!("preset '{preset_id}' not found in configuration")
                    })?;
                    found.apply_to_solver(&mut solver_cfg);
                }
            }

            let (backend_name, executable) = cfg.resolve_backend(profile.backend.as_deref())?;
            if !dry_plan && !executable.exists() {
                bail!("backend executable not found: {}", executable.display());
            }

            let config_dir = cli.config.as_deref().and_then(|p| p.parent());
            let store_path = store.unwrap_or_else(|| {
                resolve_profile_store_path(&cfg.tuner.profile_store_path, config_dir)
            });

            let model_path = profile.path.clone();
            let draft_path = profile.draft_path.clone();
            let mmproj_path = profile.mmproj_path.clone();
            let mmproj_offload_cpu = profile.mmproj_offload_cpu;
            let gpu_index_cfg = solver_cfg.gpu_index;
            let exec_for_probe = executable.clone();
            let bname_for_probe = backend_name.clone();

            let (
                hw,
                gguf_info,
                draft_info,
                mmproj_spec,
                file_size_bytes,
                backend_version,
                backend_caps,
            ) = tokio::task::spawn_blocking(move || -> Result<_> {
                let hw = HardwareProfile::collect(&NvmlProvider, &RealHostTelemetry, gpu_index_cfg);
                let gguf_info = GgufModelInfo::parse(&model_path)?;
                let draft_info = draft_path
                    .as_deref()
                    .map(GgufModelInfo::parse)
                    .transpose()?;
                let mmproj_spec = match mmproj_path {
                    Some(mp) => Some(MmprojSpec {
                        bytes: estimate_mmproj_bytes(&mp)?,
                        path: mp,
                        offload_cpu: mmproj_offload_cpu,
                    }),
                    None => None,
                };
                let file_size_bytes = total_shard_file_bytes(&gguf_info);
                let (backend_version, backend_caps) = if exec_for_probe.exists() {
                    let probe = probe_backend_binary(&bname_for_probe, &exec_for_probe);
                    let caps = BackendCapabilities {
                        supports_moe_cache: probe
                            .supported_flags
                            .get("--moe-cache-mib")
                            .copied()
                            .unwrap_or(false),
                        supports_mtp: probe
                            .supported_flags
                            .get("--spec-type")
                            .copied()
                            .unwrap_or(false),
                        supports_fa: probe.supported_flags.get("-fa").copied().unwrap_or(false),
                    };
                    (probe.version, caps)
                } else {
                    (None, BackendCapabilities::default())
                };
                Ok((
                    hw,
                    gguf_info,
                    draft_info,
                    mmproj_spec,
                    file_size_bytes,
                    backend_version,
                    backend_caps,
                ))
            })
            .await
            .context("optimize preparation task panicked")??;

            let profile_store = ProfileStore::load_or_default(Some(store_path));
            let (cancel_tx, cancel_rx) = watch::channel(false);
            let signal_task = tokio::spawn(async move {
                wait_for_shutdown_signal().await;
                let _ = cancel_tx.send(true);
            });

            let runner = Arc::new(LlamaServerRunner::new()?);
            let tuner = AutoTuner::new(
                runner,
                Arc::new(NvmlProvider),
                Arc::new(RealHostTelemetry),
                Arc::new(SystemProcessInspector),
                cfg.auto_yield.clone(),
                profile_store,
            )?;

            let extra_args_conflicts = detect_extra_args_conflicts(&profile.extra_args);
            let hw_tier = hw.primary_vram_tier();
            let result = tuner
                .optimize(OptimizeRequest {
                    model_id: profile.id,
                    model_info: gguf_info,
                    model_file_size_bytes: file_size_bytes,
                    draft_info,
                    mmproj_spec,
                    base_solver_cfg: solver_cfg,
                    extra_args: profile.extra_args,
                    backend_name,
                    backend_executable: executable,
                    backend_version,
                    backend_caps,
                    startup_timeout: std::time::Duration::from_secs(
                        cfg.server.startup_timeout_sec.max(1),
                    ),
                    hardware: hw,
                    budget: budget_val,
                    goal: goal_val,
                    max_trials: max_trials_val,
                    apply: apply_winner,
                    dry_plan,
                    model_prune: !no_model_prune,
                    check_auto_yield: cfg.auto_yield.enabled,
                    cancel_rx,
                })
                .await;
            signal_task.abort();

            if json {
                println!("{}", serde_json::to_string_pretty(&result)?);
            } else {
                println!(
                    "{}",
                    format_optimize_table(&result, Some(hw_tier), &extra_args_conflicts)
                );
            }
        }

        Commands::Predict {
            model,
            preset,
            store,
            json,
        } => {
            let models = resolve_cli_models(&cfg, &NvmlProvider).await?;
            let profile = models
                .into_iter()
                .find(|m| m.id == model)
                .with_context(|| {
                    format!("model '{model}' not found in configuration or scan_dirs")
                })?;

            let mut solver_cfg = cfg.solver.clone();
            profile.apply_to_solver(&mut solver_cfg);
            if let Some(preset_id) = &preset {
                let norm = preset_id.trim().to_ascii_lowercase();
                if norm != "default" {
                    let presets = cfg.resolved_presets();
                    let found = presets.iter().find(|p| p.id == norm).with_context(|| {
                        format!("preset '{preset_id}' not found in configuration")
                    })?;
                    found.apply_to_solver(&mut solver_cfg);
                }
            }

            let config_dir = cli.config.as_deref().and_then(|p| p.parent());
            let store_path = store.unwrap_or_else(|| {
                resolve_profile_store_path(&cfg.tuner.profile_store_path, config_dir)
            });

            let model_path = profile.path.clone();
            let draft_path = profile.draft_path.clone();
            let mmproj_path = profile.mmproj_path.clone();
            let mmproj_offload_cpu = profile.mmproj_offload_cpu;
            let gpu_index_cfg = solver_cfg.gpu_index;
            let model_id = profile.id.clone();

            let (hw, strategy_label, ctx_size, pred, extra_conflicts): (
                HardwareProfile,
                String,
                u32,
                PerformancePrediction,
                Vec<String>,
            ) = tokio::task::spawn_blocking(move || -> Result<_> {
                let hw = HardwareProfile::collect(&NvmlProvider, &RealHostTelemetry, gpu_index_cfg);
                let host_info = RealHostTelemetry.query_host();
                let gguf_info = GgufModelInfo::parse(&model_path)?;
                let draft_info = draft_path
                    .as_deref()
                    .map(GgufModelInfo::parse)
                    .transpose()?;
                let mmproj_spec = match mmproj_path {
                    Some(mp) => Some(MmprojSpec {
                        bytes: estimate_mmproj_bytes(&mp)?,
                        path: mp,
                        offload_cpu: mmproj_offload_cpu,
                    }),
                    None => None,
                };
                let file_size_bytes = total_shard_file_bytes(&gguf_info);
                let vram_for_solver = hw
                    .selected_gpu()
                    .map(|g| VramInfo {
                        index: g.index,
                        vendor: g.vendor.clone(),
                        name: g.name.clone(),
                        total_bytes: g.total_bytes,
                        free_bytes: g.free_bytes,
                        used_bytes: g.used_bytes,
                        compute_capability: g.compute_capability,
                        source: g.source.clone(),
                    })
                    .unwrap_or_else(|| VramInfo {
                        index: 0,
                        vendor: "CPU".to_string(),
                        name: "No NVIDIA GPU (CPU fallback)".to_string(),
                        total_bytes: 0,
                        free_bytes: 0,
                        used_bytes: 0,
                        compute_capability: None,
                        source: "cpu_fallback".to_string(),
                    });
                let plan = solve_with_options(
                    &gguf_info,
                    draft_info.as_ref(),
                    mmproj_spec.as_ref(),
                    &vram_for_solver,
                    &host_info,
                    &solver_cfg,
                );
                let tuning = TuningConfig::from_solve_result(&plan, &solver_cfg, &host_info);
                let ps = ProfileStore::load_or_default(Some(store_path));
                let history = ps.history_snapshot();
                let pred = PerformanceModel::new().predict(
                    &hw,
                    &gguf_info,
                    &model_id,
                    file_size_bytes,
                    &tuning,
                    &plan,
                    &history,
                );
                let conflicts = detect_extra_args_conflicts(&profile.extra_args);
                Ok((
                    hw,
                    strategy_short_label(&plan.strategy),
                    plan.ctx_size,
                    pred,
                    conflicts,
                ))
            })
            .await
            .context("predict task panicked")??;

            if json {
                let payload = serde_json::json!({
                    "model_id": profile.id,
                    "gpu_name": hw.selected_gpu().map(|g| g.name.clone()),
                    "vram_tier": hw.primary_vram_tier(),
                    "strategy": strategy_label,
                    "context_size": ctx_size,
                    "extra_args_conflicts": extra_conflicts,
                    "prediction": pred,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                let gpu_name = hw
                    .selected_gpu()
                    .map(|g| g.name.as_str())
                    .unwrap_or("CPU-only");
                let tier = hw.primary_vram_tier();
                println!("=== vram-orchestrator predict ===");
                println!("  Model:            {}", profile.id);
                println!(
                    "  GPU / Tier:       {} | {} ({})",
                    gpu_name,
                    tier.as_str(),
                    tier.display_label()
                );
                println!("  Strategy:         {strategy_label} (ctx={ctx_size})");
                if !extra_conflicts.is_empty() {
                    println!(
                        "  WARNING:          extra_args conflicts with solver/tuner flags: {}",
                        extra_conflicts.join(", ")
                    );
                }
                println!("\n[Prediction]");
                println!("  Decode:           {:.2} tok/s", pred.predicted_decode_tps);
                println!(
                    "  Prefill:          {:.2} tok/s",
                    pred.predicted_prefill_tps
                );
                println!(
                    "  Peak VRAM:        {:.0} MiB (correction {:+.0} MiB)",
                    pred.predicted_vram_mb, pred.vram_correction_mb
                );
                println!("  OOM Risk:         {:.0}%", pred.oom_risk * 100.0);
                println!(
                    "  Confidence:       {:.0}% ({})",
                    pred.confidence * 100.0,
                    pred.confidence_level
                );
                println!("  Method:           {}", pred.method);
                println!(
                    "  Support:          {} runs ({} similar hardware)",
                    pred.supporting_samples, pred.similar_hardware_matches
                );
                if !pred.rationale.is_empty() {
                    println!("\n[Rationale]");
                    for r in &pred.rationale {
                        println!("  - {r}");
                    }
                }
            }
        }

        Commands::Profiles { action } => {
            let config_dir = cli.config.as_deref().and_then(|p| p.parent());
            match action {
                ProfilesAction::List { store, json } => {
                    let store_path = store.unwrap_or_else(|| {
                        resolve_profile_store_path(&cfg.tuner.profile_store_path, config_dir)
                    });
                    let gpu_idx = cfg.solver.gpu_index;
                    let (items, backend_ver) = tokio::task::spawn_blocking(move || {
                        let hw =
                            HardwareProfile::collect(&NvmlProvider, &RealHostTelemetry, gpu_idx);
                        let ps = ProfileStore::load_or_default(Some(store_path));
                        let (_, bpath) = cfg.resolve_backend(None).unwrap_or_else(|_| {
                            ("default".into(), cfg.server.llama_server_path.clone())
                        });
                        let bver = bpath
                            .exists()
                            .then(|| probe_backend_binary("default", &bpath).version)
                            .flatten();
                        let list: Vec<serde_json::Value> = ps
                            .list_profiles()
                            .into_iter()
                            .map(|p| {
                                let compatible = p.key.matches_hardware(&hw, bver.as_deref());
                                serde_json::json!({
                                    "compatible": compatible,
                                    "profile": p,
                                })
                            })
                            .collect();
                        (list, bver)
                    })
                    .await
                    .context("profiles list task panicked")?;
                    let _ = backend_ver;
                    if json {
                        println!("{}", serde_json::to_string_pretty(&items)?);
                    } else if items.is_empty() {
                        println!("No saved tuning profiles.");
                    } else {
                        println!("=== Saved Tuning Profiles ===");
                        for it in &items {
                            let compat = if it["compatible"].as_bool().unwrap_or(false) {
                                "yes"
                            } else {
                                "no"
                            };
                            let p = &it["profile"];
                            println!(
                                "  - {} [model={}, ctx={}, compatible={}, enabled={}] | decode={:.2} tok/s ({:+.1}%) | prefill={:.2} tok/s | ttft={:.1} ms",
                                p["id"].as_str().unwrap_or(""),
                                p["key"]["model_id"].as_str().unwrap_or(""),
                                p["key"]["context_size"].as_u64().unwrap_or(0),
                                compat,
                                p["enabled"].as_bool().unwrap_or(false),
                                p["metrics"]["decode_tps_median"].as_f64().unwrap_or(0.0),
                                p["speedup_pct"].as_f64().unwrap_or(0.0),
                                p["metrics"]["prefill_tps_median"].as_f64().unwrap_or(0.0),
                                p["metrics"]["ttft_ms_median"].as_f64().unwrap_or(0.0),
                            );
                        }
                    }
                }
                ProfilesAction::Clear { model, store } => {
                    let store_path = store.unwrap_or_else(|| {
                        resolve_profile_store_path(&cfg.tuner.profile_store_path, config_dir)
                    });
                    let ps = ProfileStore::load_or_default(Some(store_path));
                    let removed = ps.remove_by_model(model.as_deref());
                    ps.save_async().await;
                    match model {
                        Some(id) => {
                            println!("Removed {removed} tuning profile(s) for model '{id}'.")
                        }
                        None => println!("Cleared {removed} tuning profile(s)."),
                    }
                }
            }
        }

        Commands::Scan { dir, json } => {
            if let Some(d) = dir {
                cfg.discovery.scan_dirs = vec![d];
                cfg.models_dir = None;
            }
            let catalog = ModelCatalog::new(&cfg, cfg.models.clone());
            let summary = catalog.rescan_async(Arc::new(NvmlProvider)).await?;
            let entries = catalog.entries();
            if json {
                let payload = serde_json::json!({
                    "summary": summary,
                    "models": entries,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                println!(
                    "=== vram-orchestrator scan ({} total: {} config, {} discovered, {} incomplete) ===",
                    summary.total_models,
                    summary.config_models,
                    summary.discovered_models,
                    summary.incomplete_models
                );
                if entries.is_empty() {
                    println!("  No GGUF models found.");
                } else {
                    println!(
                        "  {:<32} {:<10} {:>9} {:>7} {:<10} {:<14} Strategy",
                        "ID", "Source", "Size", "Shards", "MMProj", "Fit"
                    );
                    for e in &entries {
                        let size_gb = e.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                        let mm = if e.mmproj_path.is_some() { "yes" } else { "no" };
                        let fit = if !e.complete {
                            "Incomplete"
                        } else {
                            e.fit_verdict.map(|v| v.display_label()).unwrap_or("—")
                        };
                        let strat = e
                            .strategy_label
                            .as_deref()
                            .or(e.parse_error.as_deref())
                            .unwrap_or("—");
                        println!(
                            "  {:<32} {:<10} {:>7.2} G {:>7} {:<10} {:<14} {}",
                            e.profile.id,
                            e.source.as_str(),
                            size_gb,
                            e.shards.len(),
                            mm,
                            fit,
                            strat
                        );
                    }
                }
                for err in &summary.errors {
                    eprintln!("  WARN: {err}");
                }
            }
        }

        Commands::Discover {
            query,
            repo,
            limit,
            json,
        } => {
            let gpu_idx = cfg.solver.gpu_index;
            let hw = tokio::task::spawn_blocking(move || {
                HardwareProfile::collect(&NvmlProvider, &RealHostTelemetry, gpu_idx)
            })
            .await
            .context("hardware probe panicked")?;
            let tier = hw.primary_vram_tier();
            let hf = HfClient::from_config(&cfg.discovery)?;

            if let Some(repo_id) = repo {
                let config_dir = cli.config.as_deref().and_then(|p| p.parent());
                let store_path =
                    resolve_profile_store_path(&cfg.tuner.profile_store_path, config_dir);
                let history = ProfileStore::load_or_default(Some(store_path)).history_snapshot();
                let res = hf
                    .inspect_repo(&repo_id, limit.min(12), &hw, &cfg.solver, &history)
                    .await?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&res)?);
                } else {
                    println!(
                        "=== Inspect: {} ({} | {}) ===",
                        res.repo_id,
                        res.gpu_name.as_deref().unwrap_or("CPU-only"),
                        res.vram_tier.display_label()
                    );
                    if !res.mmproj_files.is_empty() {
                        println!(
                            "  MMProj available: {}",
                            res.mmproj_files
                                .iter()
                                .map(|m| m.filename.as_str())
                                .collect::<Vec<_>>()
                                .join(", ")
                        );
                    }
                    println!(
                        "  {:<22} {:>8} {:>6} {:<12} {:>9} {:>9} {:>9}  Source",
                        "Quant", "Size", "Shard", "Fit", "VRAM MB", "RAM MB", "Est tok/s"
                    );
                    for q in &res.quants {
                        let size_gb = q.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                        let tps = q
                            .prediction
                            .as_ref()
                            .map(|p| format!("{:.1}", p.predicted_decode_tps))
                            .unwrap_or_else(|| "—".to_string());
                        let src = if q.estimated_without_header {
                            "size-est"
                        } else {
                            "hdr-range"
                        };
                        println!(
                            "  {:<22} {:>6.2} G {:>6} {:<12} {:>9.0} {:>9.0} {:>9}  {}",
                            q.quant_name,
                            size_gb,
                            q.shard_count,
                            q.fit_verdict.display_label(),
                            q.predicted_vram_mb,
                            q.ram_offload_mb,
                            tps,
                            src
                        );
                    }
                }
            } else if let Some(q) = query {
                let repos = hf.search_models(&q, limit).await?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&repos)?);
                } else {
                    println!(
                        "=== Hugging Face GGUF Search: '{q}' ({} results) ===",
                        repos.len()
                    );
                    for r in &repos {
                        println!(
                            "  - {:<52} dl={:<8} likes={}",
                            r.repo_id, r.downloads, r.likes
                        );
                    }
                }
            } else {
                let recs = curated_recommendations(tier);
                if json {
                    println!("{}", serde_json::to_string_pretty(&recs)?);
                } else {
                    let gpu_name = hw
                        .selected_gpu()
                        .map(|g| g.name.as_str())
                        .unwrap_or("CPU-only");
                    println!(
                        "=== Recommended GGUF Models (offline catalog) — {} | {} ({}) ===",
                        gpu_name,
                        tier.as_str(),
                        tier.display_label()
                    );
                    for r in &recs {
                        let mark = if r.recommended_for_current_tier {
                            "*"
                        } else {
                            " "
                        };
                        let moe = if r.is_moe { " [MoE]" } else { "" };
                        let vis = if r.supports_vision { " [Vision]" } else { "" };
                        println!(
                            " {mark} {:<44} {:<18} min={:<20}{moe}{vis}",
                            r.repo_id,
                            r.params_label,
                            r.min_vram_tier.as_str()
                        );
                        println!(
                            "     quants: {} | {}",
                            r.suggested_quants.join(", "),
                            r.description
                        );
                    }
                    println!("\nTip: pass --query <text> to search Hugging Face or --repo <org/repo> to inspect quants.");
                }
            }
        }

        Commands::Pull {
            repo,
            quant,
            with_mmproj,
            dir,
        } => {
            if let Some(d) = dir.clone() {
                cfg.discovery.download_dir = Some(d);
            }
            if cfg.discovery.effective_download_dir().is_none() {
                bail!("download_dir is not configured; pass --dir <path> or set [discovery] download_dir / scan_dirs in config.toml");
            }
            let hf = HfClient::from_config(&cfg.discovery)?;
            let (quants, mmprojs) = hf.fetch_repo_tree(&repo).await?;
            let matched = quants
                .into_iter()
                .find(|q| q.quant_name.eq_ignore_ascii_case(quant.trim()))
                .with_context(|| format!("quant '{quant}' not found in '{repo}'"))?;
            let mut files = matched.files;
            if with_mmproj {
                if let Some(mp) = mmprojs.into_iter().next() {
                    files.push(mp);
                } else {
                    eprintln!("WARN: no mmproj*.gguf found in '{repo}'; continuing without mmproj");
                }
            }
            let catalog = ModelCatalog::new(&cfg, cfg.models.clone());
            let vram: Arc<dyn VramProvider> = Arc::new(NvmlProvider);
            let mgr = DownloadManager::new(hf, catalog, vram, None)?;
            let job = mgr.enqueue(
                repo.clone(),
                matched.quant_name.clone(),
                files,
                with_mmproj,
                dir,
            )?;
            eprintln!(
                "Downloading {} ({}) -> {} ({:.2} GiB)...",
                job.repo_id,
                job.quant_name,
                job.target_dir.display(),
                job.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            loop {
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                let Some(cur) = mgr.get_job(&job.id) else {
                    break;
                };
                match &cur.status {
                    DownloadStatus::Queued => {}
                    DownloadStatus::Downloading => {
                        let pct = if cur.total_bytes > 0 {
                            (cur.downloaded_bytes as f64 / cur.total_bytes as f64) * 100.0
                        } else {
                            0.0
                        };
                        let mib_s = cur.speed_bytes_per_sec as f64 / (1024.0 * 1024.0);
                        let eta = cur
                            .eta_sec
                            .map(|s| format!("{s}s"))
                            .unwrap_or_else(|| "—".to_string());
                        eprint!(
                            "\r  {:>5.1}%  {:.1}/{:.1} MiB  {:.2} MB/s  ETA {}  {}   ",
                            pct,
                            cur.downloaded_bytes as f64 / (1024.0 * 1024.0),
                            cur.total_bytes as f64 / (1024.0 * 1024.0),
                            mib_s,
                            eta,
                            cur.current_file.as_deref().unwrap_or("")
                        );
                    }
                    DownloadStatus::Verifying => {
                        eprint!(
                            "\r  Verifying SHA256 for {}...   ",
                            cur.current_file.as_deref().unwrap_or("")
                        );
                    }
                    DownloadStatus::Completed => {
                        eprintln!("\nCompleted: {} ({})", cur.repo_id, cur.quant_name);
                        break;
                    }
                    DownloadStatus::Cancelled => {
                        eprintln!("\nCancelled: {}", cur.id);
                        bail!("download cancelled");
                    }
                    DownloadStatus::Failed(msg) => {
                        eprintln!("\nFailed: {msg}");
                        bail!("download failed: {msg}");
                    }
                }
            }
        }
    }

    Ok(())
}

async fn resolve_cli_models(
    cfg: &AppConfig,
    vram: &NvmlProvider,
) -> Result<Vec<vram_orchestrator::config::ModelProfile>> {
    let initial = cfg.resolved_models()?;
    let scan_dirs = cfg.effective_scan_dirs();
    if scan_dirs.is_empty() {
        return Ok(initial);
    }
    let catalog = ModelCatalog::new(cfg, initial);
    let _ = vram;
    let _ = catalog.rescan_async(Arc::new(NvmlProvider)).await?;
    Ok(catalog.profiles())
}
