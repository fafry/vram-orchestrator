use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::gguf::is_secondary_split_shard;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    #[serde(default)]
    pub server: ServerConfig,
    /// Map of backend name -> path to executable (e.g. `llama_cpp`, `ik_llama`).
    #[serde(default = "default_backends")]
    pub backends: BTreeMap<String, PathBuf>,
    #[serde(default)]
    pub solver: SolverConfig,
    /// Optional directory scanned for `.gguf` models (ignores secondary shards `*-00002-of-*`, `mmproj`, `imatrix`).
    #[serde(default)]
    pub models_dir: Option<PathBuf>,
    #[serde(default)]
    pub auto_yield: AutoYieldConfig,
    #[serde(default)]
    pub wddm_guard: WddmGuardConfig,
    #[serde(default)]
    pub tuner: TunerConfig,
    #[serde(default)]
    pub tray: TrayConfig,
    #[serde(default)]
    pub discovery: DiscoveryConfig,
    /// Optional quick context/mode presets. When empty, 3 built-in presets are used.
    #[serde(default)]
    pub presets: Vec<PresetProfile>,
    #[serde(default)]
    pub models: Vec<ModelProfile>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            server: ServerConfig::default(),
            backends: default_backends(),
            solver: SolverConfig::default(),
            models_dir: None,
            auto_yield: AutoYieldConfig::default(),
            wddm_guard: WddmGuardConfig::default(),
            tuner: TunerConfig::default(),
            tray: TrayConfig::default(),
            discovery: DiscoveryConfig::default(),
            presets: Vec::new(),
            models: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PresetProfile {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub desired_ctx: Option<u32>,
    #[serde(default)]
    pub kv_cache_preferences: Option<Vec<KvCacheType>>,
    #[serde(default)]
    pub moe_strategy: Option<MoeStrategy>,
}

impl PresetProfile {
    /// Overlays preset parameters onto a cloned `SolverConfig` (without mutating `config.toml`).
    pub fn apply_to_solver(&self, cfg: &mut SolverConfig) {
        if let Some(ctx) = self.desired_ctx {
            cfg.target_context = ctx;
            if cfg.min_context > ctx {
                cfg.min_context = ctx;
            }
            if cfg.max_context < ctx {
                cfg.max_context = ctx;
            }
        }
        if let Some(kvs) = &self.kv_cache_preferences {
            if !kvs.is_empty() {
                cfg.kv_cache_preferences = kvs.clone();
            }
        }
        if let Some(ms) = self.moe_strategy {
            cfg.moe_strategy = ms;
        }
    }
}

/// Built-in quick presets used when `[[presets]]` is not specified in `config.toml`.
pub fn default_presets() -> Vec<PresetProfile> {
    vec![
        PresetProfile {
            id: "max_speed".to_string(),
            label: "Макс. скорость (16k)".to_string(),
            desired_ctx: Some(16384),
            kv_cache_preferences: Some(vec![KvCacheType::Q8_0]),
            moe_strategy: None,
        },
        PresetProfile {
            id: "balanced".to_string(),
            label: "Баланс (32k)".to_string(),
            desired_ctx: Some(32768),
            kv_cache_preferences: Some(vec![KvCacheType::Q8_0]),
            moe_strategy: None,
        },
        PresetProfile {
            id: "long_ctx".to_string(),
            label: "Длинный контекст (64k)".to_string(),
            desired_ctx: Some(65536),
            kv_cache_preferences: Some(vec![KvCacheType::Q8_0, KvCacheType::Q4_0]),
            moe_strategy: None,
        },
    ]
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TrayConfig {
    #[serde(default)]
    pub enabled: bool,
}

/// Optional `[discovery]` configuration for local GGUF auto-scanning,
/// Hugging Face discovery, and resumable downloads.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveryConfig {
    /// Local directories scanned recursively for `.gguf` models.
    #[serde(default)]
    pub scan_dirs: Vec<PathBuf>,
    /// Target directory for downloaded models (falls back to `scan_dirs[0]` if unset).
    #[serde(default)]
    pub download_dir: Option<PathBuf>,
    /// Maximum recursion depth when scanning `scan_dirs` (default: 3).
    #[serde(default = "default_max_scan_depth")]
    pub max_scan_depth: usize,
    /// Default backend key applied to auto-discovered models.
    #[serde(default = "default_discovery_backend")]
    pub default_backend: String,
    /// Default context size applied to auto-discovered models.
    #[serde(default = "default_discovery_ctx")]
    pub default_ctx: u32,
    /// Hugging Face base endpoint URL (supports custom mirrors).
    #[serde(default = "default_hf_endpoint")]
    pub hf_endpoint: String,
    /// Environment variable name holding an optional Hugging Face bearer token.
    /// Secrets are never stored in `config.toml` or returned in `/admin/status`.
    #[serde(default = "default_hf_token_env")]
    pub hf_token_env: String,
    /// Allow sending `HF_TOKEN` to a custom non-official `hf_endpoint` (default: `false`).
    #[serde(default)]
    pub allow_token_on_custom_endpoint: bool,
    /// Verify SHA256 digest of downloaded LFS blobs before renaming `.part` -> `.gguf`.
    #[serde(default = "default_true")]
    pub verify_sha256: bool,
}

impl Default for DiscoveryConfig {
    fn default() -> Self {
        Self {
            scan_dirs: Vec::new(),
            download_dir: None,
            max_scan_depth: default_max_scan_depth(),
            default_backend: default_discovery_backend(),
            default_ctx: default_discovery_ctx(),
            hf_endpoint: default_hf_endpoint(),
            hf_token_env: default_hf_token_env(),
            allow_token_on_custom_endpoint: false,
            verify_sha256: true,
        }
    }
}

impl DiscoveryConfig {
    /// Returns the effective download directory (`download_dir` or first entry of `scan_dirs`).
    pub fn effective_download_dir(&self) -> Option<PathBuf> {
        self.download_dir
            .clone()
            .or_else(|| self.scan_dirs.first().cloned())
    }

    /// Reads the optional Hugging Face bearer token from the configured environment variable.
    pub fn resolve_hf_token(&self) -> Option<String> {
        let var_name = self.hf_token_env.trim();
        if var_name.is_empty() {
            return None;
        }
        std::env::var(var_name)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }

    /// Returns normalized `hf_endpoint` without trailing slashes.
    pub fn normalized_hf_endpoint(&self) -> String {
        let trimmed = self.hf_endpoint.trim().trim_end_matches('/');
        if trimmed.is_empty() {
            default_hf_endpoint()
        } else {
            trimmed.to_string()
        }
    }
}

fn default_max_scan_depth() -> usize {
    3
}

fn default_discovery_backend() -> String {
    "llama_cpp".to_string()
}

fn default_discovery_ctx() -> u32 {
    16384
}

fn default_hf_endpoint() -> String {
    "https://huggingface.co".to_string()
}

fn default_hf_token_env() -> String {
    "HF_TOKEN".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TunerConfig {
    /// Automatically apply compatible saved tuning profiles when launching models in `serve`.
    #[serde(default = "default_true")]
    pub auto_apply_profiles: bool,
    /// Path to the pure-Rust versioned JSON Profile Store (relative paths resolved like `calibration_file`).
    #[serde(default = "default_profile_store_path")]
    pub profile_store_path: PathBuf,
}

impl Default for TunerConfig {
    fn default() -> Self {
        Self {
            auto_apply_profiles: true,
            profile_store_path: default_profile_store_path(),
        }
    }
}

fn default_profile_store_path() -> PathBuf {
    PathBuf::from("vram_profiles.json")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoYieldConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_auto_yield_poll_sec")]
    pub poll_interval_sec: u64,
    #[serde(default = "default_min_free_vram_mb")]
    pub min_free_vram_mb: u64,
    #[serde(default = "default_debounce_ticks")]
    pub debounce_ticks: u32,
    #[serde(default = "default_ignore_processes")]
    pub ignore_processes: Vec<String>,
    /// Block loading new models while a conflicting GPU process is active (Game Lock).
    #[serde(default = "default_true")]
    pub lock_on_conflict: bool,
    /// Ignore non-allowlisted GPU processes using strictly less VRAM than this threshold (MiB),
    /// unless listed in `force_lock_processes`.
    #[serde(default = "default_min_vram_mb")]
    pub min_vram_mb: u64,
    /// Seconds to keep Auto-Lock active after all conflicting processes exit.
    #[serde(default = "default_release_cooldown_sec")]
    pub release_cooldown_sec: u64,
    /// Case-insensitive executable names that trigger Auto-Lock immediately when running,
    /// even before allocating `min_vram_mb`.
    #[serde(default)]
    pub force_lock_processes: Vec<String>,
    /// Allow `X-Force-Load: true` header to bypass Auto-Lock (never bypasses Manual Lock).
    #[serde(default = "default_true")]
    pub allow_force_header: bool,
}

impl Default for AutoYieldConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            poll_interval_sec: default_auto_yield_poll_sec(),
            min_free_vram_mb: default_min_free_vram_mb(),
            debounce_ticks: default_debounce_ticks(),
            ignore_processes: default_ignore_processes(),
            lock_on_conflict: true,
            min_vram_mb: default_min_vram_mb(),
            release_cooldown_sec: default_release_cooldown_sec(),
            force_lock_processes: Vec::new(),
            allow_force_header: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WddmGuardConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_danger_free_floor_mb")]
    pub danger_free_floor_mb: u64,
    #[serde(default = "default_overrun_tolerance_mb")]
    pub overrun_tolerance_mb: u64,
    #[serde(default = "default_calibration_step_mb")]
    pub calibration_step_mb: u64,
    #[serde(default = "default_max_extra_reserve_mb")]
    pub max_extra_reserve_mb: u64,
    #[serde(default = "default_calibration_file")]
    pub calibration_file: Option<PathBuf>,
    /// Detect silent WDDM spillover from consecutive generation speed drops relative to baseline.
    #[serde(default = "default_true")]
    pub speed_drop_detection: bool,
    /// Alert when generation speed falls below `baseline_gen_tok_s * speed_drop_ratio`.
    #[serde(default = "default_speed_drop_ratio")]
    pub speed_drop_ratio: f64,
    /// Ignore short completions with fewer than this many predicted tokens.
    #[serde(default = "default_speed_drop_min_tokens")]
    pub speed_drop_min_tokens: u32,
    /// Require this many consecutive slow completions before triggering `speed_drop`.
    #[serde(default = "default_speed_drop_consecutive")]
    pub speed_drop_consecutive: u32,
    /// Number of clean sessions (no spillover and no speed_drop) required before decaying extra reserve.
    #[serde(default = "default_decay_after_clean_runs")]
    pub decay_after_clean_runs: u32,
    /// Amount (MiB) subtracted from `extra_reserve_mb` on each decay step (removed when it reaches 0).
    #[serde(default = "default_decay_step_mb")]
    pub decay_step_mb: u64,
}

impl Default for WddmGuardConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            danger_free_floor_mb: default_danger_free_floor_mb(),
            overrun_tolerance_mb: default_overrun_tolerance_mb(),
            calibration_step_mb: default_calibration_step_mb(),
            max_extra_reserve_mb: default_max_extra_reserve_mb(),
            calibration_file: default_calibration_file(),
            speed_drop_detection: true,
            speed_drop_ratio: default_speed_drop_ratio(),
            speed_drop_min_tokens: default_speed_drop_min_tokens(),
            speed_drop_consecutive: default_speed_drop_consecutive(),
            decay_after_clean_runs: default_decay_after_clean_runs(),
            decay_step_mb: default_decay_step_mb(),
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    /// Legacy single-backend fallback if `[backends]` is empty.
    #[serde(default = "default_llama_server_path")]
    pub llama_server_path: PathBuf,
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default = "default_idle_timeout_sec")]
    pub idle_timeout_sec: u64,
    #[serde(default = "default_startup_timeout_sec")]
    pub startup_timeout_sec: u64,
    /// Optional model ID to preload in background after `serve` starts.
    #[serde(default)]
    pub preload_model: Option<String>,
    /// Delay before background preload begins (seconds).
    #[serde(default = "default_preload_delay_sec")]
    pub preload_delay_sec: u64,
    /// Optional API key protecting `/v1/*` and `/admin/*` (when `admin_api_key` is unset).
    /// Supports `env:VAR_NAME` syntax to load the secret from an environment variable.
    #[serde(default, skip_serializing)]
    pub api_key: Option<String>,
    /// Optional separate API key protecting `/admin/*` only.
    /// Supports `env:VAR_NAME` syntax.
    #[serde(default, skip_serializing)]
    pub admin_api_key: Option<String>,
    /// When `true` (default), `/admin/*` rejects non-loopback client IPs with `403 Forbidden`.
    #[serde(default = "default_true")]
    pub admin_localhost_only: bool,
}

impl std::fmt::Debug for ServerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServerConfig")
            .field("llama_server_path", &self.llama_server_path)
            .field("host", &self.host)
            .field("port", &self.port)
            .field("idle_timeout_sec", &self.idle_timeout_sec)
            .field("startup_timeout_sec", &self.startup_timeout_sec)
            .field("preload_model", &self.preload_model)
            .field("preload_delay_sec", &self.preload_delay_sec)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field(
                "admin_api_key",
                &self.admin_api_key.as_ref().map(|_| "<redacted>"),
            )
            .field("admin_localhost_only", &self.admin_localhost_only)
            .finish()
    }
}

/// Resolved server authentication configuration with redacted `Debug`.
#[derive(Clone)]
pub struct ResolvedAuth {
    pub api_key: Option<String>,
    pub admin_api_key: Option<String>,
    pub admin_localhost_only: bool,
}

impl std::fmt::Debug for ResolvedAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResolvedAuth")
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field(
                "admin_api_key",
                &self.admin_api_key.as_ref().map(|_| "<redacted>"),
            )
            .field("admin_localhost_only", &self.admin_localhost_only)
            .finish()
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            llama_server_path: default_llama_server_path(),
            host: default_host(),
            port: default_port(),
            idle_timeout_sec: default_idle_timeout_sec(),
            startup_timeout_sec: default_startup_timeout_sec(),
            preload_model: None,
            preload_delay_sec: default_preload_delay_sec(),
            api_key: None,
            admin_api_key: None,
            admin_localhost_only: true,
        }
    }
}

impl ServerConfig {
    /// Resolves `api_key` and `admin_api_key` (expanding `env:VAR_NAME` syntax).
    pub fn resolve_auth(&self) -> Result<ResolvedAuth> {
        Ok(ResolvedAuth {
            api_key: resolve_secret_value("server.api_key", self.api_key.as_deref())?,
            admin_api_key: resolve_secret_value(
                "server.admin_api_key",
                self.admin_api_key.as_deref(),
            )?,
            admin_localhost_only: self.admin_localhost_only,
        })
    }
}

/// Resolves an optional secret string, expanding `env:VAR_NAME` from the environment.
/// Rejects explicit empty/whitespace strings (`Some("")`) so auth is never silently disabled.
pub fn resolve_secret_value(field_name: &str, raw: Option<&str>) -> Result<Option<String>> {
    let Some(s) = raw else {
        return Ok(None);
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        bail!(
            "{field_name} is set to an empty string; omit it to disable authentication or provide a non-empty key"
        );
    }
    if let Some(var_name) = trimmed.strip_prefix("env:") {
        let var_name = var_name.trim();
        if var_name.is_empty() {
            bail!("{field_name} uses empty 'env:' variable name");
        }
        let val = std::env::var(var_name).map_err(|_| {
            anyhow::anyhow!(
                "{field_name} references environment variable '{var_name}', which is not set"
            )
        })?;
        let val_trimmed = val.trim();
        if val_trimmed.is_empty() {
            bail!("{field_name} references environment variable '{var_name}', which is empty");
        }
        return Ok(Some(val_trimmed.to_string()));
    }
    Ok(Some(trimmed.to_string()))
}

/// Returns `true` when `host` refers to a loopback address (`127.0.0.1`, `::1`, `localhost`, etc.).
pub fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim();
    let stripped = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    if stripped.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Ok(ip) = stripped.parse::<std::net::IpAddr>() {
        return ip.is_loopback();
    }
    false
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolverConfig {
    /// Optional NVML GPU index (`None` = auto-select NVIDIA GPU with largest total VRAM).
    #[serde(default)]
    pub gpu_index: Option<u32>,
    #[serde(default = "default_true")]
    pub strict_gpu: bool,
    #[serde(default = "default_safety_margin_mb", alias = "vram_reserve_mb")]
    pub safety_margin_mb: u64,
    #[serde(default = "default_cuda_overhead_mb")]
    pub cuda_overhead_mb: u64,
    #[serde(default = "default_flash_attn")]
    pub flash_attn: FlashAttnMode,
    #[serde(default = "default_batch_size")]
    pub batch_size: u32,
    #[serde(default = "default_ubatch_size")]
    pub ubatch_size: u32,
    #[serde(default = "default_parallel")]
    pub parallel: u32,
    #[serde(default = "default_kv_preferences")]
    pub kv_cache_preferences: Vec<KvCacheType>,
    #[serde(default = "default_target_context", alias = "desired_ctx")]
    pub target_context: u32,
    #[serde(default = "default_min_context", alias = "min_ctx")]
    pub min_context: u32,
    #[serde(default = "default_max_context")]
    pub max_context: u32,
    #[serde(default = "default_true")]
    pub allow_moe_cpu_offload: bool,
    #[serde(default = "default_true")]
    pub allow_embedding_cpu_offload: bool,
    /// MoE GPU placement strategy when all routed experts do not fit in VRAM.
    #[serde(default = "default_moe_strategy")]
    pub moe_strategy: MoeStrategy,
    /// Share of MoE cache misses computed by the CPU (`--moe-cache-cpu-share`, `0.0..=1.0`).
    #[serde(default = "default_moe_cache_cpu_share")]
    pub moe_cache_cpu_share: f32,
    /// Optional manual cap for `--moe-cache-mib` (`None` = auto-sized from free VRAM).
    #[serde(default)]
    pub moe_cache_mib: Option<u64>,
    /// Built-in MTP speculative decoding (`--spec-type draft-mtp`).
    #[serde(default = "default_enable_mtp")]
    pub enable_mtp: EnableMtpMode,
    /// Maximum drafted tokens for MTP (`--spec-draft-n-max`).
    #[serde(default = "default_mtp_draft_n_max")]
    pub mtp_draft_n_max: u32,
    /// Automatically compute `-t` and `-tb` from host physical/logical CPU cores when offloading to CPU.
    #[serde(default = "default_true")]
    pub auto_threads: bool,
    /// Optional manual override for `-t` / `--threads`.
    #[serde(default)]
    pub threads: Option<u32>,
    /// Optional manual override for `-tb` / `--threads-batch`.
    #[serde(default)]
    pub threads_batch: Option<u32>,
    /// VRAM (in bytes) expected to be freed by stopping the currently running model (Stage 2 hot-swap).
    #[serde(default)]
    pub reclaimable_vram_bytes: u64,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            gpu_index: None,
            strict_gpu: true,
            safety_margin_mb: default_safety_margin_mb(),
            cuda_overhead_mb: default_cuda_overhead_mb(),
            flash_attn: default_flash_attn(),
            batch_size: default_batch_size(),
            ubatch_size: default_ubatch_size(),
            parallel: default_parallel(),
            kv_cache_preferences: default_kv_preferences(),
            target_context: default_target_context(),
            min_context: default_min_context(),
            max_context: default_max_context(),
            allow_moe_cpu_offload: true,
            allow_embedding_cpu_offload: true,
            moe_strategy: default_moe_strategy(),
            moe_cache_cpu_share: default_moe_cache_cpu_share(),
            moe_cache_mib: None,
            enable_mtp: default_enable_mtp(),
            mtp_draft_n_max: default_mtp_draft_n_max(),
            auto_threads: true,
            threads: None,
            threads_batch: None,
            reclaimable_vram_bytes: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelProfile {
    pub id: String,
    pub path: PathBuf,
    /// Backend key from `[backends]` (defaults to `"llama_cpp"` or first configured backend).
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default, alias = "draft_model")]
    pub draft_path: Option<PathBuf>,
    /// Optional multimodal projector `.gguf` path (`--mmproj`).
    #[serde(default)]
    pub mmproj_path: Option<PathBuf>,
    /// Keep multimodal projector on CPU (`--no-mmproj-offload`) instead of allocating VRAM.
    #[serde(default)]
    pub mmproj_offload_cpu: bool,
    #[serde(default, alias = "desired_ctx")]
    pub target_context: Option<u32>,
    #[serde(default, alias = "min_ctx")]
    pub min_context: Option<u32>,
    #[serde(default)]
    pub strict_gpu: Option<bool>,
    #[serde(default)]
    pub moe_strategy: Option<MoeStrategy>,
    #[serde(default)]
    pub moe_cache_cpu_share: Option<f32>,
    #[serde(default)]
    pub moe_cache_mib: Option<u64>,
    #[serde(default)]
    pub enable_mtp: Option<EnableMtpMode>,
    #[serde(default)]
    pub mtp_draft_n_max: Option<u32>,
    #[serde(default)]
    pub auto_threads: Option<bool>,
    #[serde(default)]
    pub threads: Option<u32>,
    #[serde(default)]
    pub threads_batch: Option<u32>,
    #[serde(default)]
    pub extra_args: Vec<String>,
}

impl ModelProfile {
    /// Applies per-model overrides onto a cloned global `SolverConfig`.
    pub fn apply_to_solver(&self, cfg: &mut SolverConfig) {
        if let Some(c) = self.target_context {
            cfg.target_context = c;
        }
        if let Some(c) = self.min_context {
            cfg.min_context = c;
        }
        if let Some(s) = self.strict_gpu {
            cfg.strict_gpu = s;
        }
        if let Some(ms) = self.moe_strategy {
            cfg.moe_strategy = ms;
        }
        if let Some(share) = self.moe_cache_cpu_share {
            cfg.moe_cache_cpu_share = share.clamp(0.0, 1.0);
        }
        if let Some(mib) = self.moe_cache_mib {
            cfg.moe_cache_mib = Some(mib);
        }
        if let Some(mtp) = self.enable_mtp {
            cfg.enable_mtp = mtp;
        }
        if let Some(n) = self.mtp_draft_n_max {
            cfg.mtp_draft_n_max = n;
        }
        if let Some(at) = self.auto_threads {
            cfg.auto_threads = at;
        }
        if let Some(t) = self.threads {
            cfg.threads = Some(t);
        }
        if let Some(tb) = self.threads_batch {
            cfg.threads_batch = Some(tb);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoeStrategy {
    Auto,
    StaticPartial,
    DynamicCache,
    Hybrid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EnableMtpMode {
    Auto,
    On,
    Off,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FlashAttnMode {
    On,
    Off,
    Auto,
}

impl FlashAttnMode {
    pub fn as_cli_value(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Off => "off",
            Self::Auto => "auto",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCacheType {
    F16,
    #[serde(rename = "q8_0")]
    Q8_0,
    #[serde(rename = "q4_0")]
    Q4_0,
}

impl KvCacheType {
    pub fn as_cli_value(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }

    /// Returns `(block_size_elements, block_size_bytes)` matching ggml tensor storage.
    pub const fn ggml_block_spec(self) -> (u64, u64) {
        match self {
            Self::F16 => (1, 2),
            Self::Q8_0 => (32, 34), // 2-byte f16 scale + 32 x i8
            Self::Q4_0 => (32, 18), // 2-byte f16 scale + 16 packed bytes (32 x 4-bit)
        }
    }

    pub const fn requires_flash_attn(self) -> bool {
        !matches!(self, Self::F16)
    }

    /// Computes exact byte size for `elements` elements stored in this KV cache format.
    pub fn bytes_for_elements(self, elements: u64) -> u64 {
        let (block_elems, block_bytes) = self.ggml_block_spec();
        let blocks = elements.div_ceil(block_elems);
        blocks.saturating_mul(block_bytes)
    }
}

impl AppConfig {
    pub fn load_from_file(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read config file: {}", path.display()))?;
        let cfg: Self = toml::from_str(&content)
            .with_context(|| format!("failed to parse TOML config: {}", path.display()))?;
        Ok(cfg)
    }

    /// Resolves backend executable path for a model profile.
    pub fn resolve_backend(&self, backend_key: Option<&str>) -> Result<(String, PathBuf)> {
        if let Some(key) = backend_key {
            let path = self
                .backends
                .get(key)
                .ok_or_else(|| anyhow::anyhow!("unknown backend '{key}' in config"))?;
            return Ok((key.to_string(), path.clone()));
        }
        if let Some(path) = self.backends.get("llama_cpp") {
            return Ok(("llama_cpp".to_string(), path.clone()));
        }
        if let Some((key, path)) = self.backends.iter().next() {
            return Ok((key.clone(), path.clone()));
        }
        Ok(("default".to_string(), self.server.llama_server_path.clone()))
    }

    /// Returns effective local scan directories merging legacy `models_dir` and `[discovery] scan_dirs`.
    pub fn effective_scan_dirs(&self) -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        for d in &self.discovery.scan_dirs {
            if !dirs.contains(d) {
                dirs.push(d.clone());
            }
        }
        if let Some(legacy) = &self.models_dir {
            if !dirs.contains(legacy) {
                dirs.push(legacy.clone());
            }
        }
        dirs
    }

    /// Returns the default backend key for auto-discovered models (prefers `discovery.default_backend`
    /// if declared in `[backends]`, otherwise `"llama_cpp"` or the first configured backend).
    pub fn discovery_default_backend(&self) -> String {
        let preferred = self.discovery.default_backend.trim();
        if !preferred.is_empty()
            && (self.backends.is_empty() || self.backends.contains_key(preferred))
        {
            return preferred.to_string();
        }
        if self.backends.contains_key("llama_cpp") {
            return "llama_cpp".to_string();
        }
        if let Some((k, _)) = self.backends.iter().next() {
            return k.clone();
        }
        if !preferred.is_empty() {
            preferred.to_string()
        } else {
            "default".to_string()
        }
    }

    /// Returns explicit models merged with auto-discovered models from `models_dir` (if configured).
    /// Explicit entries take precedence when IDs match.
    pub fn resolved_models(&self) -> Result<Vec<ModelProfile>> {
        let mut models = self.models.clone();
        if let Some(dir) = &self.models_dir {
            if !dir.is_dir() {
                bail!(
                    "models_dir does not exist or is not a directory: {}",
                    dir.display()
                );
            }
            let discovered = discover_models_in_dir(dir)?;
            for m in discovered {
                if !models.iter().any(|existing| existing.id == m.id) {
                    models.push(m);
                }
            }
        }
        Ok(models)
    }

    /// Returns configured `[[presets]]` (with normalized lowercase IDs), or the 3 built-in defaults if none are configured.
    pub fn resolved_presets(&self) -> Vec<PresetProfile> {
        if self.presets.is_empty() {
            default_presets()
        } else {
            self.presets
                .iter()
                .map(|p| {
                    let mut normalized = p.clone();
                    normalized.id = p.id.trim().to_ascii_lowercase();
                    normalized
                })
                .collect()
        }
    }

    /// Validates configuration for `serve` mode without loading any GGUF weights.
    pub fn validate(&self) -> Result<Vec<ModelProfile>> {
        if self.server.port == 0 {
            bail!("server.port must be between 1 and 65535");
        }
        let _ = self.server.resolve_auth()?;
        let mut seen_presets = std::collections::BTreeSet::new();
        for p in &self.presets {
            let pid = p.id.trim().to_ascii_lowercase();
            if pid.is_empty() {
                bail!("preset entry has an empty id");
            }
            if pid == "default" {
                bail!("preset id 'default' is reserved for the model default configuration");
            }
            if !seen_presets.insert(pid.clone()) {
                bail!("duplicate preset id '{pid}' in config");
            }
        }
        let models = self.resolved_models()?;
        if models.is_empty() && self.discovery.scan_dirs.is_empty() {
            bail!("no models configured (set [[models]], models_dir, or [discovery] scan_dirs)");
        }
        for m in &models {
            if m.id.trim().is_empty() {
                bail!("model entry has an empty id");
            }
            let (backend_name, _) = self.resolve_backend(m.backend.as_deref())?;
            if !self.backends.is_empty() && !self.backends.contains_key(&backend_name) {
                bail!(
                    "model '{}' references unknown backend '{backend_name}'",
                    m.id
                );
            }
        }
        Ok(models)
    }
}

/// Scans `dir` (and one level of subdirectories) for `.gguf` models, ignoring
/// secondary split shards (`*-00002-of-*`, etc.), `mmproj`, and `imatrix` files.
pub fn discover_models_in_dir(dir: &Path) -> Result<Vec<ModelProfile>> {
    let mut found = Vec::new();
    collect_gguf_models(dir, 0, &mut found)?;
    found.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(found)
}

fn collect_gguf_models(dir: &Path, depth: u32, out: &mut Vec<ModelProfile>) -> Result<()> {
    if depth > 2 {
        return Ok(());
    }
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("failed reading models directory: {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    entries.sort();

    for path in entries {
        if path.is_dir() {
            collect_gguf_models(&path, depth + 1, out)?;
            continue;
        }
        let is_gguf = path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        if !is_gguf {
            continue;
        }
        let Some(file_name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let lower = file_name.to_ascii_lowercase();
        if lower.contains("mmproj") || lower.contains("imatrix") {
            continue;
        }
        if is_secondary_split_shard(file_name) {
            continue;
        }
        let id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string();
        // Strip `-00001-of-0000N` suffix from auto-discovered split model IDs for clean API names.
        let clean_id = strip_first_shard_suffix(&id).to_string();
        out.push(ModelProfile {
            id: clean_id,
            path,
            backend: None,
            draft_path: None,
            mmproj_path: None,
            mmproj_offload_cpu: false,
            target_context: None,
            min_context: None,
            strict_gpu: None,
            moe_strategy: None,
            moe_cache_cpu_share: None,
            moe_cache_mib: None,
            enable_mtp: None,
            mtp_draft_n_max: None,
            auto_threads: None,
            threads: None,
            threads_batch: None,
            extra_args: Vec::new(),
        });
    }
    Ok(())
}

fn strip_first_shard_suffix(stem: &str) -> &str {
    let Some(of_pos) = stem.rfind("-of-") else {
        return stem;
    };
    let total = &stem[of_pos + 4..];
    if total.is_empty() || !total.bytes().all(|b| b.is_ascii_digit()) {
        return stem;
    }
    let before = &stem[..of_pos];
    let Some(dash) = before.rfind('-') else {
        return stem;
    };
    let idx = &before[dash + 1..];
    if idx.is_empty() || !idx.bytes().all(|b| b.is_ascii_digit()) {
        return stem;
    }
    &before[..dash]
}

fn default_backends() -> BTreeMap<String, PathBuf> {
    let mut map = BTreeMap::new();
    map.insert("llama_cpp".to_string(), default_llama_server_path());
    map
}

fn default_llama_server_path() -> PathBuf {
    if cfg!(windows) {
        PathBuf::from("llama-server.exe")
    } else {
        PathBuf::from("llama-server")
    }
}

fn default_host() -> String {
    "127.0.0.1".to_string()
}

fn default_port() -> u16 {
    8080
}

fn default_idle_timeout_sec() -> u64 {
    300
}

fn default_startup_timeout_sec() -> u64 {
    180
}

fn default_true() -> bool {
    true
}

fn default_safety_margin_mb() -> u64 {
    if cfg!(windows) {
        512
    } else {
        256
    }
}

fn default_cuda_overhead_mb() -> u64 {
    if cfg!(windows) {
        320
    } else {
        256
    }
}

fn default_flash_attn() -> FlashAttnMode {
    FlashAttnMode::On
}

fn default_batch_size() -> u32 {
    512
}

fn default_ubatch_size() -> u32 {
    256
}

fn default_parallel() -> u32 {
    1
}

fn default_kv_preferences() -> Vec<KvCacheType> {
    vec![KvCacheType::F16, KvCacheType::Q8_0, KvCacheType::Q4_0]
}

fn default_target_context() -> u32 {
    32768
}

fn default_min_context() -> u32 {
    4096
}

fn default_max_context() -> u32 {
    131072
}

fn default_moe_strategy() -> MoeStrategy {
    MoeStrategy::Auto
}

fn default_moe_cache_cpu_share() -> f32 {
    0.5
}

fn default_enable_mtp() -> EnableMtpMode {
    EnableMtpMode::Auto
}

fn default_mtp_draft_n_max() -> u32 {
    3
}

fn default_auto_yield_poll_sec() -> u64 {
    2
}

fn default_min_free_vram_mb() -> u64 {
    if cfg!(windows) {
        320
    } else {
        192
    }
}

fn default_debounce_ticks() -> u32 {
    2
}

fn default_min_vram_mb() -> u64 {
    250
}

fn default_release_cooldown_sec() -> u64 {
    15
}

fn default_ignore_processes() -> Vec<String> {
    [
        "dwm.exe",
        "explorer.exe",
        "csrss.exe",
        "chrome.exe",
        "msedge.exe",
        "firefox.exe",
        "discord.exe",
        "steamwebhelper.exe",
        "obs64.exe",
        "nvidia broadcast.exe",
        "code.exe",
        // Windows 11 shell / system UI hosts
        "ShellHost.exe",
        "CrossDeviceResume.exe",
        "StartMenuExperienceHost.exe",
        "SearchHost.exe",
        "TextInputHost.exe",
        "ShellExperienceHost.exe",
        "ApplicationFrameHost.exe",
        "LockApp.exe",
        "Taskmgr.exe",
        // Desktop AI / chat clients & overlays
        "Antigravity.exe",
        "ChatGPT.exe",
        "Gemini.exe",
        "claude.exe",
        "Telegram.exe",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

fn default_danger_free_floor_mb() -> u64 {
    256
}

fn default_overrun_tolerance_mb() -> u64 {
    192
}

fn default_calibration_step_mb() -> u64 {
    256
}

fn default_max_extra_reserve_mb() -> u64 {
    2048
}

fn default_calibration_file() -> Option<PathBuf> {
    Some(PathBuf::from("vram_calibration.json"))
}

fn default_preload_delay_sec() -> u64 {
    15
}

fn default_speed_drop_ratio() -> f64 {
    0.35
}

fn default_speed_drop_min_tokens() -> u32 {
    32
}

fn default_speed_drop_consecutive() -> u32 {
    2
}

fn default_decay_after_clean_runs() -> u32 {
    5
}

fn default_decay_step_mb() -> u64 {
    128
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_only_first_shards_and_skips_helpers() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("Qwen4-35B-A3B");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("Qwen4-35B-A3B-00001-of-00002.gguf"), b"").unwrap();
        std::fs::write(sub.join("Qwen4-35B-A3B-00002-of-00002.gguf"), b"").unwrap();
        std::fs::write(sub.join("mmproj-model.gguf"), b"").unwrap();
        std::fs::write(sub.join("imatrix.gguf"), b"").unwrap();
        std::fs::write(dir.path().join("Llama-8B.gguf"), b"").unwrap();

        let models = discover_models_in_dir(dir.path()).unwrap();
        let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, vec!["Llama-8B", "Qwen4-35B-A3B"]);
    }

    #[test]
    fn filters_all_secondary_shards_and_keeps_explicit_config_priority() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("BigMoE-00001-of-00003.gguf"), b"").unwrap();
        std::fs::write(dir.path().join("BigMoE-00002-of-00003.gguf"), b"").unwrap();
        std::fs::write(dir.path().join("BigMoE-00003-of-00003.gguf"), b"").unwrap();

        let explicit_path = dir.path().join("custom-override.gguf");
        let cfg = AppConfig {
            models_dir: Some(dir.path().to_path_buf()),
            models: vec![ModelProfile {
                id: "BigMoE".into(),
                path: explicit_path.clone(),
                backend: Some("llama_cpp".into()),
                draft_path: None,
                mmproj_path: None,
                mmproj_offload_cpu: false,
                target_context: Some(16384),
                min_context: None,
                strict_gpu: Some(true),
                moe_strategy: None,
                moe_cache_cpu_share: None,
                moe_cache_mib: None,
                enable_mtp: None,
                mtp_draft_n_max: None,
                auto_threads: None,
                threads: None,
                threads_batch: None,
                extra_args: vec![],
            }],
            ..Default::default()
        };

        let resolved = cfg.resolved_models().unwrap();
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].id, "BigMoE");
        assert_eq!(resolved[0].path, explicit_path);
        assert_eq!(resolved[0].target_context, Some(16384));
    }

    #[test]
    fn model_profile_parses_min_ctx_and_desired_ctx_aliases() {
        let toml_src = r#"
            [[models]]
            id = "m1"
            path = "m1.gguf"
            desired_ctx = 65536
            min_ctx = 32768
            draft_model = "draft.gguf"
        "#;
        let cfg: AppConfig = toml::from_str(toml_src).unwrap();
        assert_eq!(cfg.models[0].target_context, Some(65536));
        assert_eq!(cfg.models[0].min_context, Some(32768));
        assert_eq!(cfg.models[0].draft_path, Some(PathBuf::from("draft.gguf")));
    }

    #[test]
    fn validates_and_normalizes_preset_ids_case_insensitively() {
        let mut cfg = AppConfig::default();
        cfg.models.push(ModelProfile {
            id: "m1".into(),
            path: PathBuf::from("m1.gguf"),
            backend: Some("llama_cpp".into()),
            draft_path: None,
            mmproj_path: None,
            mmproj_offload_cpu: false,
            target_context: None,
            min_context: None,
            strict_gpu: None,
            moe_strategy: None,
            moe_cache_cpu_share: None,
            moe_cache_mib: None,
            enable_mtp: None,
            mtp_draft_n_max: None,
            auto_threads: None,
            threads: None,
            threads_batch: None,
            extra_args: vec![],
        });
        cfg.presets = vec![
            PresetProfile {
                id: "Gaming".into(),
                label: "Gaming Upper".into(),
                desired_ctx: Some(8192),
                kv_cache_preferences: None,
                moe_strategy: None,
            },
            PresetProfile {
                id: "gaming".into(),
                label: "Gaming Lower".into(),
                desired_ctx: Some(4096),
                kv_cache_preferences: None,
                moe_strategy: None,
            },
        ];
        let err = cfg.validate().unwrap_err();
        assert!(
            err.to_string().contains("duplicate preset id 'gaming'"),
            "unexpected error: {err}"
        );

        // Single mixed-case preset validates and normalizes via resolved_presets().
        cfg.presets.pop();
        cfg.presets[0].id = "  Gaming  ".into();
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.resolved_presets()[0].id, "gaming");
    }
}
