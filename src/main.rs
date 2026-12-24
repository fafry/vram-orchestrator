use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

use vram_orchestrator::config::{is_loopback_host, AppConfig, KvCacheType};
use vram_orchestrator::doctor::{collect_doctor_report, format_doctor_text, probe_backend_binary};
use vram_orchestrator::gguf::{estimate_mmproj_bytes, GgufModelInfo};
use vram_orchestrator::host::{HostTelemetry, RealHostTelemetry};
use vram_orchestrator::proxy::{build_router, ProxyState};
use vram_orchestrator::solver::{format_command, solve_with_options, MmprojSpec, OffloadStrategy, MIB};
use vram_orchestrator::supervisor::{LlamaServerRunner, Supervisor, SystemProcessInspector};
use vram_orchestrator::tray::{TrayConfigRuntime, TrayHandle};
use vram_orchestrator::vram::{select_gpu_index, MockVramProvider, NvmlProvider, VramProvider};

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
    /// Parse a .gguf model (or directory), inspect VRAM, and print the optimal llama-server command.
    DryRun {
        /// Path to a .gguf file (single or any shard of a split set) or a directory containing .gguf files.
        path: PathBuf,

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
}

fn fmt_mib(bytes: u64) -> String {
    format!("{:>8.1} MiB", bytes as f64 / MIB as f64)
}

fn fmt_mib_signed(bytes: i64) -> String {
    format!("{:>+8.1} MiB", bytes as f64 / MIB as f64)
}

fn parse_kv_type(s: &str) -> Result<KvCacheType> {
    match s.to_ascii_lowercase().as_str() {
        "f16" => Ok(KvCacheType::F16),
        "q8_0" | "q8" => Ok(KvCacheType::Q8_0),
        "q4_0" | "q4" => Ok(KvCacheType::Q4_0),
        other => bail!("unsupported KV cache type '{other}' (expected f16, q8_0, or q4_0)"),
    }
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
        Commands::DryRun { .. } | Commands::Doctor { .. } => "warn",
        Commands::Serve { .. } => "info",
    };
    let env_filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_filter));
    let log_file_for_subscriber = match &cli.command {
        Commands::Serve { log_file, .. } => log_file
            .clone()
            .or_else(|| std::env::var_os("VRAM_ORCHESTRATOR_LOG_FILE").map(PathBuf::from)),
        _ => None,
    };
    if let Some(log_path) = log_file_for_subscriber {
        if let Some(parent) = log_path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .with_context(|| format!("failed to open log file: {}", log_path.display()))?;
        tracing_subscriber::fmt()
            .with_env_filter(env_filter)
            .with_target(false)
            .with_ansi(false)
            .with_writer(std::sync::Mutex::new(file))
            .init();
    } else {
        tracing_subscriber::fmt()
            .with_env_filter(env_filter)
            .with_target(false)
            .init();
    }

    let mut cfg = match &cli.config {
        Some(path) => AppConfig::load_from_file(path)?,
        None => AppConfig::default(),
    };

    match cli.command {
        Commands::DryRun {
            path,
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
                cfg.solver
                    .kv_cache_preferences
                    .retain(|&t| t != preferred);
                cfg.solver.kv_cache_preferences.insert(0, preferred);
            }

            let model = GgufModelInfo::parse(&path)?;
            let draft_info = draft
                .as_deref()
                .map(GgufModelInfo::parse)
                .transpose()?;
            let mmproj_spec = match mmproj {
                Some(mp) => Some(MmprojSpec {
                    bytes: estimate_mmproj_bytes(&mp)?,
                    path: mp,
                    offload_cpu: mmproj_offload_cpu,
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
            println!("  Architecture:     {} (GGUF v{})", model.architecture, model.version);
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
            println!("  Batch (-b / -ub): {} / {}", res.batch_size, res.ubatch_size);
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

            if !res.warnings.is_empty() {
                println!("\n=== WARNINGS ===");
                for w in &res.warnings {
                    println!("  ! {w}");
                }
            }

            println!("\n=== COMMAND ===");
            println!("  {}", format_command(&cfg.server.llama_server_path, &res.args));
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
                    format!("invalid listen address '{}:{}'", cfg.server.host, cfg.server.port)
                })?;

            let (_, server_bin) = cfg.resolve_backend(None)?;
            if !server_bin.exists() {
                warn!(
                    path = %server_bin.display(),
                    "default backend binary path does not currently exist on disk"
                );
            }
            if cfg.auto_yield.enabled && cfg.auto_yield.min_free_vram_mb >= cfg.solver.safety_margin_mb {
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

            let runner = Arc::new(LlamaServerRunner::new()?);
            let vram = Arc::new(NvmlProvider);
            let supervisor = Arc::new(Supervisor::new(cfg, models, vram, runner));
            let (shutdown_tx, shutdown_rx) = watch::channel(false);
            let idle_task = supervisor.spawn_idle_watcher(shutdown_rx.clone());
            let yield_task = supervisor.spawn_auto_yield_watcher(shutdown_rx.clone());
            let preload_task = supervisor.spawn_preload_task(shutdown_rx.clone());

            let mut tray_handle = if tray_enabled {
                let effective_log_file = log_file
                    .or_else(|| std::env::var_os("VRAM_ORCHESTRATOR_LOG_FILE").map(PathBuf::from));
                let config_dir = cli
                    .config
                    .as_deref()
                    .and_then(|p| p.parent().map(|d| d.to_path_buf()));
                match TrayHandle::spawn(TrayConfigRuntime {
                    supervisor: Arc::clone(&supervisor),
                    rt_handle: tokio::runtime::Handle::current(),
                    shutdown_tx: shutdown_tx.clone(),
                    web_ui_url: format!("http://127.0.0.1:{}/", bind_addr.port()),
                    status_url: format!("http://{bind_addr}/admin/status"),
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

            let mut shutdown_wait_rx = shutdown_rx;
            let supervisor_shutdown = Arc::clone(&supervisor);
            axum::serve(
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
                })
                .await
                .context("HTTP server failed")?;

            if let Some(h) = tray_handle.as_mut() {
                h.shutdown();
            }
            let _ = idle_task.await;
            let _ = yield_task.await;
            if let Some(t) = preload_task {
                let _ = t.await;
            }
            supervisor.shutdown().await;
            info!("orchestrator exited cleanly");
        }

        Commands::Doctor { json } => {
            let report = collect_doctor_report(
                &cfg,
                cli.config.as_deref(),
                &NvmlProvider,
                &RealHostTelemetry,
                &SystemProcessInspector,
                probe_backend_binary,
            );
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("{}", format_doctor_text(&report));
            }
        }
    }

    Ok(())
}
