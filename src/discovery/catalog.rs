//! Thread-safe dynamic [`ModelCatalog`] combining `config.toml` models
//! with auto-discovered local GGUF models.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use anyhow::Result;

use crate::config::{AppConfig, DiscoveryConfig, ModelProfile, SolverConfig};
use crate::discovery::local::{scan_local_dirs, MetadataCache};
use crate::discovery::types::{CatalogEntry, ModelSource, ScanSummary};
use crate::hardware::HardwareProfile;
use crate::host::{HostTelemetry, RealHostTelemetry};
use crate::vram::VramProvider;

struct CatalogInner {
    config_models: Vec<ModelProfile>,
    entries: BTreeMap<String, CatalogEntry>,
    cache: MetadataCache,
    last_summary: Option<ScanSummary>,
}

/// Shared dynamic catalog of `config.toml` + auto-discovered models.
#[derive(Clone)]
pub struct ModelCatalog {
    inner: Arc<RwLock<CatalogInner>>,
    scan_dirs: Vec<PathBuf>,
    discovery_cfg: DiscoveryConfig,
    default_backend: String,
    solver_cfg: SolverConfig,
}

impl ModelCatalog {
    /// Creates a new catalog seeded with initial models (typically from `AppConfig::resolved_models`).
    pub fn new(config: &AppConfig, initial_models: Vec<ModelProfile>) -> Self {
        let mut entries = BTreeMap::new();
        for m in &initial_models {
            entries.insert(
                m.id.clone(),
                CatalogEntry {
                    profile: m.clone(),
                    source: if config.models.iter().any(|cm| cm.id == m.id) {
                        ModelSource::Config
                    } else {
                        ModelSource::Discovered
                    },
                    shards: vec![m.path.clone()],
                    total_bytes: 0,
                    missing_shards: Vec::new(),
                    complete: true,
                    architecture: None,
                    mmproj_path: m.mmproj_path.clone(),
                    fit_verdict: None,
                    strategy_label: None,
                    predicted_vram_mb: None,
                    ram_offload_mb: None,
                    parse_error: None,
                    metadata: None,
                },
            );
        }

        let config_models = if config.models.is_empty() && !initial_models.is_empty() {
            // Preserve caller-supplied explicit list when tests pass models without setting cfg.models.
            initial_models
        } else {
            config.models.clone()
        };

        Self {
            inner: Arc::new(RwLock::new(CatalogInner {
                config_models,
                entries,
                cache: MetadataCache::new(),
                last_summary: None,
            })),
            scan_dirs: config.effective_scan_dirs(),
            discovery_cfg: config.discovery.clone(),
            default_backend: config.discovery_default_backend(),
            solver_cfg: config.solver.clone(),
        }
    }

    pub fn scan_dirs(&self) -> &[PathBuf] {
        &self.scan_dirs
    }

    pub fn discovery_config(&self) -> &DiscoveryConfig {
        &self.discovery_cfg
    }

    pub fn contains(&self, model_id: &str) -> bool {
        self.inner
            .read()
            .map(|g| g.entries.contains_key(model_id))
            .unwrap_or(false)
    }

    pub fn get_profile(&self, model_id: &str) -> Option<ModelProfile> {
        self.inner
            .read()
            .ok()
            .and_then(|g| g.entries.get(model_id).map(|e| e.profile.clone()))
    }

    pub fn get_entry(&self, model_id: &str) -> Option<CatalogEntry> {
        self.inner
            .read()
            .ok()
            .and_then(|g| g.entries.get(model_id).cloned())
    }

    pub fn profiles(&self) -> Vec<ModelProfile> {
        self.inner
            .read()
            .map(|g| g.entries.values().map(|e| e.profile.clone()).collect())
            .unwrap_or_default()
    }

    pub fn entries(&self) -> Vec<CatalogEntry> {
        self.inner
            .read()
            .map(|g| g.entries.values().cloned().collect())
            .unwrap_or_default()
    }

    pub fn last_scan_summary(&self) -> Option<ScanSummary> {
        self.inner.read().ok().and_then(|g| g.last_summary.clone())
    }

    /// Synchronously rescans all configured `scan_dirs` and merges results with `config_models`.
    /// Intended to run inside `tokio::task::spawn_blocking` when called from async code.
    pub fn rescan_sync(&self, vram: &dyn VramProvider) -> ScanSummary {
        let (config_models, mut cache) = match self.inner.read() {
            Ok(g) => (g.config_models.clone(), g.cache.clone()),
            Err(_) => {
                return ScanSummary {
                    total_models: 0,
                    config_models: 0,
                    discovered_models: 0,
                    incomplete_models: 0,
                    cache_hits: 0,
                    parsed_count: 0,
                    errors: vec!["catalog lock poisoned".to_string()],
                };
            }
        };

        let host_info = RealHostTelemetry.query_host();
        let hw = HardwareProfile::collect(vram, &RealHostTelemetry, self.solver_cfg.gpu_index);
        let (scanned_entries, summary) = scan_local_dirs(
            &self.scan_dirs,
            self.discovery_cfg.max_scan_depth,
            &self.default_backend,
            self.discovery_cfg.default_ctx,
            &config_models,
            &self.solver_cfg,
            &hw,
            &host_info,
            &mut cache,
        );

        let mut next_map = BTreeMap::new();
        for e in scanned_entries {
            next_map.insert(e.profile.id.clone(), e);
        }

        if let Ok(mut g) = self.inner.write() {
            g.entries = next_map;
            g.cache = cache;
            g.last_summary = Some(summary.clone());
        }
        summary
    }

    /// Non-blocking rescan executing FS traversal and GGUF header parsing on `spawn_blocking`.
    pub async fn rescan_async(&self, vram: Arc<dyn VramProvider>) -> Result<ScanSummary> {
        let catalog = self.clone();
        tokio::task::spawn_blocking(move || catalog.rescan_sync(vram.as_ref()))
            .await
            .map_err(|e| anyhow::anyhow!("local model rescan task panicked: {e}"))
    }
}
