//! Hugging Face GGUF discovery client with offline curated recommendations,
//! repo search, tree inspection, split-shard grouping, HTTP `Range` GGUF header
//! parsing (`2 MiB` -> `8 MiB` retry), 15-minute TTL cache, and `Solver v2` + `PerformanceModel` scoring.

use std::collections::{BTreeMap, HashMap};
use std::io::Cursor;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use reqwest::header::{HeaderValue, AUTHORIZATION, RANGE, USER_AGENT};
use reqwest::Client;
use serde::Deserialize;
use tracing::{debug, warn};

use crate::config::{DiscoveryConfig, SolverConfig};
use crate::discovery::types::{
    compute_fit_verdict, format_strategy_label, FitVerdict, HfRepoCard, QuantInspection,
    RecommendedModel, RemoteFileInfo, RemoteQuantInfo, RepoInspectResult,
};
use crate::gguf::{
    is_header_truncated, is_imatrix_filename, is_mmproj_filename, parse_gguf_header_from_reader,
    parse_split_filename, GgufModelInfo,
};
use crate::hardware::{HardwareProfile, VramTier};
use crate::host::{HostTelemetry, RealHostTelemetry};
use crate::performance::PerformanceModel;
use crate::solver::{solve_with_options, MIB};
use crate::storage::StoredBenchmarkEntry;
use crate::tuner::tier_policy::{detect_windows_wddm, TierTuningPolicy};
use crate::tuner::types::TuningConfig;
use crate::vram::VramInfo;

const API_TIMEOUT: Duration = Duration::from_secs(15);
const RANGE_TIMEOUT: Duration = Duration::from_secs(30);
const CACHE_TTL: Duration = Duration::from_secs(15 * 60);
const INITIAL_HEADER_PROBE_BYTES: usize = 2 * 1024 * 1024; // 2 MiB
const RETRY_HEADER_PROBE_BYTES: usize = 8 * 1024 * 1024; // 8 MiB
const GIB: u64 = 1024 * 1024 * 1024;

/// Returns the built-in offline catalog of popular GGUF model families
/// annotated for the caller's [`VramTier`].
pub fn curated_recommendations(current_tier: VramTier) -> Vec<RecommendedModel> {
    let all = vec![
        RecommendedModel {
            repo_id: "unsloth/Qwen3-4B-GGUF".to_string(),
            family: "Qwen".to_string(),
            name: "Qwen3 4B".to_string(),
            params_label: "4B dense".to_string(),
            is_moe: false,
            supports_vision: false,
            min_vram_tier: VramTier::Entry4Gb,
            recommended_for_current_tier: false,
            suggested_quants: vec!["Q4_K_M".into(), "Q6_K".into(), "Q8_0".into()],
            description: "Fast compact general & coding model ideal for 4–8 GB VRAM.".to_string(),
        },
        RecommendedModel {
            repo_id: "unsloth/gemma-3-4b-it-GGUF".to_string(),
            family: "Gemma".to_string(),
            name: "Gemma 3 4B IT".to_string(),
            params_label: "4B dense".to_string(),
            is_moe: false,
            supports_vision: true,
            min_vram_tier: VramTier::Entry4Gb,
            recommended_for_current_tier: false,
            suggested_quants: vec!["Q4_K_M".into(), "Q8_0".into()],
            description: "Multimodal-capable compact instruction model with optional mmproj."
                .to_string(),
        },
        RecommendedModel {
            repo_id: "unsloth/Qwen3-8B-GGUF".to_string(),
            family: "Qwen".to_string(),
            name: "Qwen3 8B".to_string(),
            params_label: "8B dense".to_string(),
            is_moe: false,
            supports_vision: false,
            min_vram_tier: VramTier::Budget6To8Gb,
            recommended_for_current_tier: false,
            suggested_quants: vec!["Q4_K_M".into(), "Q5_K_M".into(), "Q6_K".into()],
            description: "Balanced all-GPU choice for 6–12 GB GPUs with long context.".to_string(),
        },
        RecommendedModel {
            repo_id: "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF".to_string(),
            family: "Llama".to_string(),
            name: "Llama 3.1 8B Instruct".to_string(),
            params_label: "8B dense".to_string(),
            is_moe: false,
            supports_vision: false,
            min_vram_tier: VramTier::Budget6To8Gb,
            recommended_for_current_tier: false,
            suggested_quants: vec!["Q4_K_M".into(), "Q5_K_M".into(), "Q8_0".into()],
            description: "Reliable 8B instruction model with broad tooling compatibility."
                .to_string(),
        },
        RecommendedModel {
            repo_id: "unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF".to_string(),
            family: "DeepSeek".to_string(),
            name: "DeepSeek R1 Distill Qwen 7B".to_string(),
            params_label: "7B dense".to_string(),
            is_moe: false,
            supports_vision: false,
            min_vram_tier: VramTier::Budget6To8Gb,
            recommended_for_current_tier: false,
            suggested_quants: vec!["Q4_K_M".into(), "Q6_K".into()],
            description: "Reasoning-focused distilled 7B model fitting comfortably on 6–12 GB."
                .to_string(),
        },
        RecommendedModel {
            repo_id: "unsloth/Mistral-Small-24B-Instruct-2501-GGUF".to_string(),
            family: "Mistral".to_string(),
            name: "Mistral Small 24B Instruct".to_string(),
            params_label: "24B dense".to_string(),
            is_moe: false,
            supports_vision: false,
            min_vram_tier: VramTier::HighEnd16PlusGb,
            recommended_for_current_tier: false,
            suggested_quants: vec!["IQ4_XS".into(), "Q4_K_M".into(), "Q3_K_M".into()],
            description: "High-capability 24B dense model; best on 16+ GB VRAM (partial on 12 GB)."
                .to_string(),
        },
        RecommendedModel {
            repo_id: "unsloth/gemma-3-12b-it-GGUF".to_string(),
            family: "Gemma".to_string(),
            name: "Gemma 3 12B IT".to_string(),
            params_label: "12B dense".to_string(),
            is_moe: false,
            supports_vision: true,
            min_vram_tier: VramTier::MidRange10To12Gb,
            recommended_for_current_tier: false,
            suggested_quants: vec!["Q4_K_M".into(), "IQ4_XS".into(), "Q3_K_M".into()],
            description: "Strong 12B multimodal model tuned for 10–12+ GB VRAM.".to_string(),
        },
        RecommendedModel {
            repo_id: "unsloth/Qwen3-14B-GGUF".to_string(),
            family: "Qwen".to_string(),
            name: "Qwen3 14B".to_string(),
            params_label: "14B dense".to_string(),
            is_moe: false,
            supports_vision: false,
            min_vram_tier: VramTier::MidRange10To12Gb,
            recommended_for_current_tier: false,
            suggested_quants: vec!["Q4_K_M".into(), "IQ4_XS".into(), "Q3_K_XL".into()],
            description: "Sweet-spot 14B dense model for 12 GB GPUs at Q4/IQ4 quants.".to_string(),
        },
        RecommendedModel {
            repo_id: "unsloth/Qwen3-30B-A3B-GGUF".to_string(),
            family: "Qwen".to_string(),
            name: "Qwen3 30B-A3B (MoE)".to_string(),
            params_label: "30B MoE (3B active)".to_string(),
            is_moe: true,
            supports_vision: false,
            min_vram_tier: VramTier::MidRange10To12Gb,
            recommended_for_current_tier: false,
            suggested_quants: vec!["UD-IQ2_XS".into(), "IQ4_XS".into(), "Q4_K_M".into()],
            description: "Sparse MoE ideal for PartialMoeOffload on 10–12+ GB VRAM + 16–32 GB RAM."
                .to_string(),
        },
        RecommendedModel {
            repo_id: "unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF".to_string(),
            family: "DeepSeek".to_string(),
            name: "DeepSeek R1 Distill Qwen 14B".to_string(),
            params_label: "14B dense".to_string(),
            is_moe: false,
            supports_vision: false,
            min_vram_tier: VramTier::MidRange10To12Gb,
            recommended_for_current_tier: false,
            suggested_quants: vec!["Q4_K_M".into(), "IQ4_XS".into(), "Q3_K_M".into()],
            description: "Strong reasoning model fitting 10–12+ GB VRAM with q8_0/q4_0 KV."
                .to_string(),
        },
        RecommendedModel {
            repo_id: "unsloth/Llama-3.3-70B-Instruct-GGUF".to_string(),
            family: "Llama".to_string(),
            name: "Llama 3.3 70B Instruct".to_string(),
            params_label: "70B dense".to_string(),
            is_moe: false,
            supports_vision: false,
            min_vram_tier: VramTier::HighEnd16PlusGb,
            recommended_for_current_tier: false,
            suggested_quants: vec!["IQ2_XS".into(), "IQ4_XS".into()],
            description: "Large flagship model requiring 16+ GB VRAM and generous host RAM."
                .to_string(),
        },
        RecommendedModel {
            repo_id: "unsloth/gemma-3-27b-it-GGUF".to_string(),
            family: "Gemma".to_string(),
            name: "Gemma 3 27B IT".to_string(),
            params_label: "27B dense".to_string(),
            is_moe: false,
            supports_vision: true,
            min_vram_tier: VramTier::HighEnd16PlusGb,
            recommended_for_current_tier: false,
            suggested_quants: vec!["IQ4_XS".into(), "Q4_K_M".into()],
            description: "High-quality 27B multimodal model recommended for 16+ GB GPUs."
                .to_string(),
        },
        RecommendedModel {
            repo_id: "unsloth/Mistral-Small-3.1-24B-Instruct-2503-GGUF".to_string(),
            family: "Mistral".to_string(),
            name: "Mistral Small 3.1 24B".to_string(),
            params_label: "24B dense".to_string(),
            is_moe: false,
            supports_vision: true,
            min_vram_tier: VramTier::HighEnd16PlusGb,
            recommended_for_current_tier: false,
            suggested_quants: vec!["Q4_K_M".into(), "IQ4_XS".into()],
            description: "Updated Mistral 24B with vision projector support.".to_string(),
        },
    ];

    let cur_ord = current_tier.ordinal();
    let mut items: Vec<RecommendedModel> = all
        .into_iter()
        .map(|mut r| {
            let min_ord = r.min_vram_tier.ordinal();
            r.recommended_for_current_tier = match current_tier {
                VramTier::CpuOnly => min_ord <= VramTier::Entry4Gb.ordinal(),
                _ => min_ord <= cur_ord,
            };
            r
        })
        .collect();

    // Sort recommended items for the user's tier first (closest tier match first).
    items.sort_by_key(|r| {
        let best_fit_rank = if r.min_vram_tier == current_tier {
            0
        } else if r.recommended_for_current_tier {
            1
        } else {
            2
        };
        (best_fit_rank, (cur_ord - r.min_vram_tier.ordinal()).abs())
    });
    items
}

struct CachedEntry<T> {
    inserted_at: Instant,
    value: T,
}

type RepoTreeData = (Vec<RemoteQuantInfo>, Vec<RemoteFileInfo>);

#[derive(Default)]
struct HfCache {
    trees: HashMap<String, CachedEntry<RepoTreeData>>,
    headers: HashMap<(String, String, u64), CachedEntry<GgufModelInfo>>,
}

/// Pure-Rust Hugging Face API client for GGUF discovery and remote header inspection.
/// Never sends network requests automatically — every call is explicit.
#[derive(Clone)]
pub struct HfClient {
    endpoint: String,
    token_env: String,
    allow_token_on_custom_endpoint: bool,
    api_http: Client,
    range_http: Client,
    cache: Arc<Mutex<HfCache>>,
}

/// Validates a production Hugging Face endpoint against SSRF (requires `https://` and blocks
/// loopback, link-local, unspecified, and private RFC1918/ULA IP ranges).
pub fn validate_hf_endpoint(raw: &str) -> Result<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        bail!("hf_endpoint must not be empty");
    }
    let Some(rest) = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("HTTPS://"))
    else {
        bail!("hf_endpoint must use https:// (got '{trimmed}')");
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        bail!("invalid hf_endpoint authority: '{trimmed}'");
    }
    let host_raw = if let Some(after_lb) = authority.strip_prefix('[') {
        let Some(end) = after_lb.find(']') else {
            bail!("unclosed IPv6 bracket in hf_endpoint: '{trimmed}'");
        };
        &after_lb[..end]
    } else {
        authority.split(':').next().unwrap_or("")
    };
    let host_lower = host_raw.trim().to_ascii_lowercase();
    if host_lower.is_empty() {
        bail!("empty host in hf_endpoint: '{trimmed}'");
    }
    if host_lower == "localhost"
        || host_lower.ends_with(".localhost")
        || host_lower.ends_with(".local")
    {
        bail!("hf_endpoint host '{host_lower}' is blocked (loopback/local SSRF protection)");
    }
    if let Ok(ip) = host_lower.parse::<std::net::IpAddr>() {
        if is_blocked_ssrf_ip(ip) {
            bail!("hf_endpoint IP '{ip}' is blocked (SSRF protection)");
        }
    }
    Ok(trimmed.to_string())
}

fn is_blocked_ssrf_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || v4.octets()[0] == 100 && (v4.octets()[1] & 0b1100_0000) == 64
        }
        std::net::IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_blocked_ssrf_ip(std::net::IpAddr::V4(v4));
            }
            let seg0 = v6.segments()[0];
            v6.is_loopback()
                || v6.is_unspecified()
                || (seg0 & 0xfe00) == 0xfc00 // ULA fc00::/7
                || (seg0 & 0xffc0) == 0xfe80 // link-local fe80::/10
        }
    }
}

fn is_official_hf_endpoint(endpoint: &str) -> bool {
    let lower = endpoint.trim().trim_end_matches('/').to_ascii_lowercase();
    let Some(rest) = lower.strip_prefix("https://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    authority == "huggingface.co" || authority == "huggingface.co:443"
}

impl HfClient {
    pub fn from_config(cfg: &DiscoveryConfig) -> Result<Self> {
        let endpoint = validate_hf_endpoint(&cfg.normalized_hf_endpoint())?;
        Self::build_with_endpoint(cfg, endpoint)
    }

    /// Explicit constructor allowing insecure loopback HTTP endpoints for local mock servers
    /// in integration tests. Never exposed via `config.toml`.
    pub fn from_config_insecure_local(cfg: &DiscoveryConfig) -> Result<Self> {
        let endpoint = cfg.normalized_hf_endpoint();
        Self::build_with_endpoint(cfg, endpoint)
    }

    fn build_with_endpoint(cfg: &DiscoveryConfig, endpoint: String) -> Result<Self> {
        let api_http = Client::builder()
            .timeout(API_TIMEOUT)
            .connect_timeout(Duration::from_secs(10))
            .build()
            .context("failed to build Hugging Face API client")?;
        let range_http = Client::builder()
            .timeout(RANGE_TIMEOUT)
            .connect_timeout(Duration::from_secs(10))
            .build()
            .context("failed to build Hugging Face Range client")?;
        Ok(Self {
            endpoint,
            token_env: cfg.hf_token_env.clone(),
            allow_token_on_custom_endpoint: cfg.allow_token_on_custom_endpoint,
            api_http,
            range_http,
            cache: Arc::new(Mutex::new(HfCache::default())),
        })
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Returns `true` only for the official `https://huggingface.co` endpoint,
    /// unless `allow_token_on_custom_endpoint` was explicitly enabled in config.
    pub fn should_send_token(&self) -> bool {
        is_official_hf_endpoint(&self.endpoint) || self.allow_token_on_custom_endpoint
    }

    pub fn resolve_token(&self) -> Option<String> {
        if !self.should_send_token() {
            return None;
        }
        let var = self.token_env.trim();
        if var.is_empty() {
            return None;
        }
        std::env::var(var)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }

    fn apply_headers(&self, mut req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        req = req.header(
            USER_AGENT,
            concat!("vram-orchestrator/", env!("CARGO_PKG_VERSION")),
        );
        if let Some(tok) = self.resolve_token() {
            if let Ok(mut hv) = HeaderValue::from_str(&format!("Bearer {tok}")) {
                hv.set_sensitive(true);
                req = req.header(AUTHORIZATION, hv);
            }
        }
        req
    }

    /// Searches Hugging Face GGUF repositories by query string.
    pub async fn search_models(&self, query: &str, limit: usize) -> Result<Vec<HfRepoCard>> {
        let clamped_limit = limit.clamp(1, 50);
        let q_enc = url_encode_query(query.trim());
        let url = format!(
            "{}/api/models?search={}&filter=gguf&sort=downloads&direction=-1&limit={}",
            self.endpoint, q_enc, clamped_limit
        );
        debug!(url = %url, "searching Hugging Face GGUF models");
        let resp = self
            .apply_headers(self.api_http.get(&url))
            .send()
            .await
            .with_context(|| format!("Hugging Face search request failed ({url})"))?;
        if !resp.status().is_success() {
            bail!(
                "Hugging Face search failed with HTTP {}",
                resp.status().as_u16()
            );
        }

        #[derive(Deserialize)]
        struct RawRepo {
            id: Option<String>,
            #[serde(rename = "modelId")]
            model_id: Option<String>,
            #[serde(default)]
            downloads: u64,
            #[serde(default)]
            likes: u64,
            #[serde(rename = "lastModified")]
            last_modified: Option<String>,
            #[serde(default)]
            tags: Vec<String>,
        }

        let raw: Vec<RawRepo> = resp
            .json()
            .await
            .context("failed decoding Hugging Face search JSON")?;
        Ok(raw
            .into_iter()
            .filter_map(|r| {
                let repo_id = r.id.or(r.model_id)?;
                Some(HfRepoCard {
                    repo_id,
                    downloads: r.downloads,
                    likes: r.likes,
                    last_modified: r.last_modified,
                    tags: r.tags.into_iter().take(12).collect(),
                })
            })
            .collect())
    }

    /// Fetches the repository tree and groups `.gguf` files into quants + `mmproj` files.
    /// Results are cached in memory for 15 minutes.
    pub async fn fetch_repo_tree(
        &self,
        repo_id: &str,
    ) -> Result<(Vec<RemoteQuantInfo>, Vec<RemoteFileInfo>)> {
        validate_repo_id(repo_id)?;

        if let Ok(guard) = self.cache.lock() {
            if let Some(cached) = guard.trees.get(repo_id) {
                if cached.inserted_at.elapsed() < CACHE_TTL {
                    return Ok(cached.value.clone());
                }
            }
        }

        let encoded_repo = encode_repo_id(repo_id);
        let url = format!(
            "{}/api/models/{}/tree/main?recursive=true",
            self.endpoint, encoded_repo
        );
        debug!(repo = %repo_id, url = %url, "fetching Hugging Face repo tree");
        let resp = self
            .apply_headers(self.api_http.get(&url))
            .send()
            .await
            .with_context(|| format!("failed fetching HF tree for '{repo_id}'"))?;
        if !resp.status().is_success() {
            bail!(
                "Hugging Face tree API returned HTTP {} for '{repo_id}'",
                resp.status().as_u16()
            );
        }

        #[derive(Deserialize)]
        struct RawLfs {
            oid: Option<String>,
            size: Option<u64>,
        }
        #[derive(Deserialize)]
        struct RawTreeItem {
            #[serde(rename = "type")]
            kind: Option<String>,
            path: String,
            #[serde(default)]
            size: u64,
            lfs: Option<RawLfs>,
        }

        let items: Vec<RawTreeItem> = resp
            .json()
            .await
            .with_context(|| format!("failed parsing HF tree JSON for '{repo_id}'"))?;

        let mut remote_files = Vec::new();
        for item in items {
            if item.kind.as_deref().is_some_and(|k| k != "file") {
                continue;
            }
            if !item.path.to_ascii_lowercase().ends_with(".gguf") {
                continue;
            }
            let filename = item
                .path
                .rsplit('/')
                .next()
                .unwrap_or(&item.path)
                .to_string();
            let size_bytes = item
                .lfs
                .as_ref()
                .and_then(|l| l.size)
                .filter(|&s| s > 0)
                .unwrap_or(item.size);
            let sha256_oid = item
                .lfs
                .as_ref()
                .and_then(|l| l.oid.as_deref())
                .map(normalize_sha256_oid)
                .filter(|s| !s.is_empty());
            remote_files.push(RemoteFileInfo {
                path: item.path,
                filename,
                size_bytes,
                sha256_oid,
            });
        }

        let grouped = group_remote_files(remote_files);
        if let Ok(mut guard) = self.cache.lock() {
            guard.trees.insert(
                repo_id.to_string(),
                CachedEntry {
                    inserted_at: Instant::now(),
                    value: grouped.clone(),
                },
            );
        }
        Ok(grouped)
    }

    /// Resolves download URL for a file inside a Hugging Face repository.
    pub fn file_download_url(&self, repo_id: &str, file_path: &str) -> String {
        format!(
            "{}/{}/resolve/main/{}",
            self.endpoint,
            encode_repo_id(repo_id),
            encode_path_segments(file_path)
        )
    }

    /// Fetches the first `max_bytes` bytes of a remote file via HTTP `Range`.
    /// Stops streaming immediately at `max_bytes` even if the server ignores `Range` and returns `200 OK`.
    pub async fn fetch_range_prefix(
        &self,
        repo_id: &str,
        file_path: &str,
        max_bytes: usize,
    ) -> Result<Vec<u8>> {
        let url = self.file_download_url(repo_id, file_path);
        let range_header = format!("bytes=0-{}", max_bytes.saturating_sub(1));
        let resp = self
            .apply_headers(self.range_http.get(&url).header(RANGE, range_header))
            .send()
            .await
            .with_context(|| format!("Range request failed for '{repo_id}/{file_path}'"))?;
        let status = resp.status();
        if !status.is_success() {
            bail!(
                "Range request returned HTTP {} for '{repo_id}/{file_path}'",
                status.as_u16()
            );
        }

        let mut buf = Vec::with_capacity(max_bytes.min(256 * 1024));
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let bytes = chunk.context("error reading Range response chunk")?;
            let remaining = max_bytes.saturating_sub(buf.len());
            if remaining == 0 {
                break;
            }
            if bytes.len() >= remaining {
                buf.extend_from_slice(&bytes[..remaining]);
                break;
            }
            buf.extend_from_slice(&bytes);
        }
        Ok(buf)
    }

    /// Reads and parses a remote GGUF header (2 MiB initial probe, single 8 MiB retry on `HeaderTruncated`),
    /// caching the parsed metadata in memory for 15 minutes.
    pub async fn probe_remote_gguf_header(
        &self,
        repo_id: &str,
        quant: &RemoteQuantInfo,
        mmproj_bytes: u64,
    ) -> Result<GgufModelInfo> {
        let Some(first_file) = quant.files.first() else {
            bail!("quant '{}' has no files", quant.quant_name);
        };
        let cache_key = (
            repo_id.to_string(),
            first_file.path.clone(),
            quant.total_bytes,
        );
        if let Ok(guard) = self.cache.lock() {
            if let Some(hit) = guard.headers.get(&cache_key) {
                if hit.inserted_at.elapsed() < CACHE_TTL {
                    return Ok(hit.value.clone());
                }
            }
        }

        let mut last_err = None;
        for limit in [INITIAL_HEADER_PROBE_BYTES, RETRY_HEADER_PROBE_BYTES] {
            let buf = self
                .fetch_range_prefix(repo_id, &first_file.path, limit)
                .await?;
            let total_bytes = quant.total_bytes;
            let shard_count = quant.shard_count;
            let parse_res = tokio::task::spawn_blocking(move || {
                let mut cursor = Cursor::new(buf);
                parse_gguf_header_from_reader(&mut cursor, total_bytes, shard_count, mmproj_bytes)
            })
            .await
            .context("GGUF remote header parse task panicked")?;

            match parse_res {
                Ok(mut info) => {
                    // For multi-shard GGUFs, shard 0 only lists its own subset of tensors.
                    // Scale tensor byte breakdowns proportionally when parsed total is far below repo size.
                    if shard_count > 1
                        && info.total_weights_bytes > 0
                        && (info.total_weights_bytes as f64) < (total_bytes as f64 * 0.85)
                    {
                        scale_split_header_weights(&mut info, total_bytes);
                    }
                    if let Ok(mut guard) = self.cache.lock() {
                        guard.headers.insert(
                            cache_key,
                            CachedEntry {
                                inserted_at: Instant::now(),
                                value: info.clone(),
                            },
                        );
                    }
                    return Ok(info);
                }
                Err(e) if is_header_truncated(&e) && limit < RETRY_HEADER_PROBE_BYTES => {
                    debug!(
                        repo = %repo_id,
                        quant = %quant.quant_name,
                        limit,
                        "remote GGUF header truncated; retrying with 8 MiB Range"
                    );
                    last_err = Some(e);
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("remote GGUF header truncated")))
    }

    /// Inspects all quants in a Hugging Face repository, probing up to `probe_top` candidates
    /// via HTTP `Range` and scoring every quant with `Solver v2` + `PerformanceModel`.
    pub async fn inspect_repo(
        &self,
        repo_id: &str,
        probe_top: usize,
        hw: &HardwareProfile,
        solver_cfg: &SolverConfig,
        history: &[StoredBenchmarkEntry],
    ) -> Result<RepoInspectResult> {
        let (mut quants, mmproj_files) = self.fetch_repo_tree(repo_id).await?;
        let mmproj_bytes = mmproj_files.first().map(|m| m.size_bytes).unwrap_or(0);

        // Sort output quants cleanly by size ascending BEFORE computing `to_probe` indices.
        quants.sort_by_key(|q| q.total_bytes);

        // Choose probe order prioritizing popular quants that reasonably fit total VRAM + RAM.
        let total_mem = hw
            .selected_gpu()
            .map(|g| g.total_bytes)
            .unwrap_or(0)
            .saturating_add(hw.memory.total_ram_bytes);
        let mut probe_indices: Vec<usize> = (0..quants.len()).collect();
        probe_indices.sort_by_key(|&i| {
            let q = &quants[i];
            let fits_rough = u8::from(total_mem > 0 && q.total_bytes > total_mem);
            let prio = quant_preference_rank(&q.quant_name);
            (fits_rough, prio, q.total_bytes)
        });
        let to_probe: std::collections::HashSet<usize> =
            probe_indices.into_iter().take(probe_top).collect();

        let vram_info = hw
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
        let host_info = RealHostTelemetry.query_host();
        let policy = TierTuningPolicy::for_tier(
            hw.primary_vram_tier(),
            detect_windows_wddm(),
            hw.memory.total_ram_bytes / MIB,
        );
        let perf_model = PerformanceModel::new();

        let mut inspections = Vec::with_capacity(quants.len());
        for (idx, q) in quants.into_iter().enumerate() {
            let mut notes = Vec::new();
            let probed_meta = if to_probe.contains(&idx) {
                match self
                    .probe_remote_gguf_header(repo_id, &q, mmproj_bytes)
                    .await
                {
                    Ok(meta) => Some(meta),
                    Err(e) => {
                        warn!(
                            repo = %repo_id,
                            quant = %q.quant_name,
                            error = %e,
                            "remote GGUF header Range probe failed; falling back to size estimate"
                        );
                        notes.push(format!("Header probe fallback: {e}"));
                        None
                    }
                }
            } else {
                None
            };

            if let Some(meta) = probed_meta {
                if q.shard_count > 1 {
                    notes.push(format!(
                        "Split GGUF ({} shards); weights scaled from shard 1 header to {:.2} GiB total",
                        q.shard_count,
                        q.total_bytes as f64 / GIB as f64
                    ));
                }
                let plan =
                    solve_with_options(&meta, None, None, &vram_info, &host_info, solver_cfg);
                let verdict = compute_fit_verdict(&plan, hw, &policy);
                let tuning = TuningConfig::from_solve_result(&plan, solver_cfg, &host_info);
                let pred = perf_model.predict(
                    hw,
                    &meta,
                    &format!("{repo_id}:{}", q.quant_name),
                    q.total_bytes,
                    &tuning,
                    &plan,
                    history,
                );
                inspections.push(QuantInspection {
                    quant_name: q.quant_name,
                    total_bytes: q.total_bytes,
                    shard_count: q.shard_count,
                    files: q.files,
                    fit_verdict: verdict,
                    strategy_label: format_strategy_label(&plan.strategy),
                    predicted_vram_mb: plan.memory.total_projected_bytes as f64 / MIB as f64,
                    ram_offload_mb: plan.host_offload_bytes as f64 / MIB as f64,
                    header_probed: true,
                    estimated_without_header: false,
                    architecture: Some(meta.architecture.clone()),
                    context_length: (meta.context_length > 0).then_some(meta.context_length),
                    is_moe: Some(meta.is_moe()),
                    prediction: Some(pred),
                    notes,
                });
            } else {
                let est = estimate_quant_without_header(&q, hw, &policy, solver_cfg);
                notes.push("Estimated from file size (remote header not probed)".to_string());
                inspections.push(QuantInspection {
                    quant_name: q.quant_name,
                    total_bytes: q.total_bytes,
                    shard_count: q.shard_count,
                    files: q.files,
                    fit_verdict: est.fit_verdict,
                    strategy_label: est.strategy_label,
                    predicted_vram_mb: est.predicted_vram_mb,
                    ram_offload_mb: est.ram_offload_mb,
                    header_probed: false,
                    estimated_without_header: true,
                    architecture: None,
                    context_length: None,
                    is_moe: None,
                    prediction: None,
                    notes,
                });
            }
        }

        Ok(RepoInspectResult {
            repo_id: repo_id.to_string(),
            gpu_name: hw.selected_gpu().map(|g| g.name.clone()),
            vram_tier: hw.primary_vram_tier(),
            mmproj_files,
            quants: inspections,
        })
    }
}

struct FallbackEstimate {
    fit_verdict: FitVerdict,
    strategy_label: String,
    predicted_vram_mb: f64,
    ram_offload_mb: f64,
}

fn estimate_quant_without_header(
    q: &RemoteQuantInfo,
    hw: &HardwareProfile,
    policy: &TierTuningPolicy,
    solver_cfg: &SolverConfig,
) -> FallbackEstimate {
    let size_mb = q.total_bytes as f64 / MIB as f64;
    let total_vram_mb = hw
        .selected_gpu()
        .map(|g| g.total_bytes as f64 / MIB as f64)
        .unwrap_or(0.0);
    let free_vram_mb = hw
        .selected_gpu()
        .map(|g| g.free_bytes as f64 / MIB as f64)
        .unwrap_or(0.0);
    let total_ram_mb = hw.memory.total_ram_bytes as f64 / MIB as f64;
    let free_ram_mb = hw.memory.available_ram_bytes as f64 / MIB as f64;

    // Conservative overhead estimate (CUDA + compute + KV scratch).
    let overhead_mb = (solver_cfg.cuda_overhead_mb + solver_cfg.safety_margin_mb + 768) as f64;
    let usable_vram_mb = (free_vram_mb.max(total_vram_mb * 0.85) - overhead_mb).max(0.0);

    if total_vram_mb <= 0.0 {
        let verdict = if total_ram_mb > 0.0 && size_mb > total_ram_mb * 1.05 {
            FitVerdict::TooLarge
        } else if free_ram_mb > 0.0 && size_mb > free_ram_mb * 1.15 {
            FitVerdict::TightSwapRisk
        } else {
            FitVerdict::PartialOffload
        };
        return FallbackEstimate {
            fit_verdict: verdict,
            strategy_label: "CPU-only (est.)".to_string(),
            predicted_vram_mb: 0.0,
            ram_offload_mb: size_mb,
        };
    }

    if size_mb <= usable_vram_mb {
        let predicted = size_mb + 768.0 + solver_cfg.cuda_overhead_mb as f64;
        let tight = policy.max_safe_vram_ratio > 0.0
            && (predicted / total_vram_mb) > policy.max_safe_vram_ratio;
        return FallbackEstimate {
            fit_verdict: if tight {
                FitVerdict::TightSwapRisk
            } else {
                FitVerdict::AllGpu
            },
            strategy_label: "AllGpu (est.)".to_string(),
            predicted_vram_mb: predicted,
            ram_offload_mb: 0.0,
        };
    }

    let ram_offload_mb = (size_mb - usable_vram_mb).max(0.0);
    let verdict = if total_ram_mb > 0.0 && ram_offload_mb > total_ram_mb * 1.05 {
        FitVerdict::TooLarge
    } else if free_ram_mb > 0.0 && ram_offload_mb > free_ram_mb * 1.15 {
        FitVerdict::TightSwapRisk
    } else {
        FitVerdict::PartialOffload
    };

    FallbackEstimate {
        fit_verdict: verdict,
        strategy_label: "PartialOffload (est.)".to_string(),
        predicted_vram_mb: usable_vram_mb + 768.0 + solver_cfg.cuda_overhead_mb as f64,
        ram_offload_mb,
    }
}

fn scale_split_header_weights(info: &mut GgufModelInfo, total_file_bytes: u64) {
    if info.total_weights_bytes == 0 || total_file_bytes == 0 {
        return;
    }
    let ratio = total_file_bytes as f64 / info.total_weights_bytes as f64;
    if !ratio.is_finite() || ratio <= 1.0 {
        return;
    }
    let scale = |v: u64| (v as f64 * ratio) as u64;
    info.total_weights_bytes = scale(info.total_weights_bytes);
    info.dense_layer_bytes = scale(info.dense_layer_bytes);
    info.moe_expert_bytes = scale(info.moe_expert_bytes);
    info.token_embd_bytes = scale(info.token_embd_bytes);
    info.per_layer_embd_bytes = scale(info.per_layer_embd_bytes);
    info.output_bytes = scale(info.output_bytes);
    info.other_bytes = scale(info.other_bytes);
    info.mtp_bytes = scale(info.mtp_bytes);
    for v in info.moe_layer_bytes.values_mut() {
        *v = scale(*v);
    }
    for layer in &mut info.layers {
        layer.dense_bytes = scale(layer.dense_bytes);
        layer.moe_expert_bytes = scale(layer.moe_expert_bytes);
    }
}

/// Groups raw Hugging Face `.gguf` files into quants (handling split shards) and `mmproj` helpers.
pub fn group_remote_files(
    files: Vec<RemoteFileInfo>,
) -> (Vec<RemoteQuantInfo>, Vec<RemoteFileInfo>) {
    let mut mmproj_files = Vec::new();
    let mut split_map: BTreeMap<String, Vec<(u32, RemoteFileInfo)>> = BTreeMap::new();
    let mut single_quants: Vec<RemoteQuantInfo> = Vec::new();

    for f in files {
        if is_mmproj_filename(&f.filename) {
            mmproj_files.push(f);
            continue;
        }
        if is_imatrix_filename(&f.filename) {
            continue;
        }
        if let Some((prefix, idx, _total)) = parse_split_filename(&f.filename) {
            let key = if let Some(parent) = f.path.rsplit_once('/').map(|(p, _)| p) {
                format!("{parent}/{prefix}")
            } else {
                prefix.to_string()
            };
            split_map.entry(key).or_default().push((idx, f));
        } else {
            let quant_name = extract_quant_label(&f.filename);
            let total_bytes = f.size_bytes;
            single_quants.push(RemoteQuantInfo {
                quant_name,
                files: vec![f],
                total_bytes,
                shard_count: 1,
            });
        }
    }

    for (key, mut shards) in split_map {
        shards.sort_by_key(|(idx, _)| *idx);
        let shard_count = shards.len();
        let files_vec: Vec<RemoteFileInfo> = shards.into_iter().map(|(_, f)| f).collect();
        let total_bytes = files_vec
            .iter()
            .fold(0u64, |acc, f| acc.saturating_add(f.size_bytes));
        let base_name = key.rsplit('/').next().unwrap_or(&key);
        let quant_name = extract_quant_label(base_name);
        single_quants.push(RemoteQuantInfo {
            quant_name,
            files: files_vec,
            total_bytes,
            shard_count,
        });
    }

    mmproj_files.sort_by(|a, b| a.filename.cmp(&b.filename));
    (single_quants, mmproj_files)
}

fn extract_quant_label(name: &str) -> String {
    let stem = if name.len() >= 5 && name[name.len() - 5..].eq_ignore_ascii_case(".gguf") {
        &name[..name.len() - 5]
    } else {
        name
    };
    // Look for common quant suffixes (e.g. UD-Q4_K_XL, Q4_K_M, IQ2_XS, Q8_0, BF16, F16).
    let tokens: Vec<&str> = stem.split(['-', '.']).collect();
    if let Some(pos) = tokens.iter().position(|t| {
        let u = t.to_ascii_uppercase();
        u == "UD"
            || u.starts_with("IQ")
            || u.starts_with("TQ")
            || u == "BF16"
            || u == "F16"
            || u == "F32"
            || u == "MXFP4"
            || (u.starts_with('Q')
                && u.len() >= 3
                && u.as_bytes().get(1).is_some_and(u8::is_ascii_digit))
    }) {
        return tokens[pos..].join("-");
    }
    stem.to_string()
}

fn quant_preference_rank(quant_name: &str) -> u8 {
    let u = quant_name.to_ascii_uppercase();
    if u.contains("Q4_K_M") {
        0
    } else if u.contains("IQ4_XS") || u.contains("Q4_K_S") {
        1
    } else if u.contains("UD-Q4_K") || u.contains("UD-IQ2_XS") {
        2
    } else if u.contains("Q5_K_M") || u.contains("Q3_K_XL") {
        3
    } else if u.contains("Q6_K") || u.contains("Q3_K_M") {
        4
    } else if u.contains("Q8_0") || u.contains("IQ2_XS") {
        5
    } else {
        10
    }
}

fn normalize_sha256_oid(oid: &str) -> String {
    let trimmed = oid.trim();
    trimmed
        .strip_prefix("sha256:")
        .or_else(|| trimmed.strip_prefix("SHA256:"))
        .unwrap_or(trimmed)
        .to_ascii_lowercase()
}

/// Validates a Hugging Face `org/repo` identifier against path traversal and unsafe characters.
pub fn validate_repo_id(repo_id: &str) -> Result<()> {
    let trimmed = repo_id.trim();
    if trimmed.is_empty() {
        bail!("repository id must not be empty");
    }
    if trimmed.contains("..") || trimmed.contains('\\') || trimmed.contains('\0') {
        bail!("invalid repository id '{trimmed}': contains forbidden path characters");
    }
    let parts: Vec<&str> = trimmed.split('/').collect();
    if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
        bail!("invalid repository id '{trimmed}': expected 'org/repo' format");
    }
    for part in parts {
        if !part
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
        {
            bail!("invalid repository id '{trimmed}': unsafe character in segment '{part}'");
        }
    }
    Ok(())
}

fn encode_repo_id(repo_id: &str) -> String {
    repo_id
        .split('/')
        .map(url_encode_segment)
        .collect::<Vec<_>>()
        .join("/")
}

fn encode_path_segments(path: &str) -> String {
    path.split('/')
        .map(url_encode_segment)
        .collect::<Vec<_>>()
        .join("/")
}

fn url_encode_query(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn url_encode_segment(s: &str) -> String {
    url_encode_query(s)
}
