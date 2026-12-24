//! Recursive local GGUF scanner with split-shard grouping, `mmproj` auto-attachment,
//! incremental metadata caching, and `config.toml` precedence.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use tracing::{debug, warn};

use crate::config::ModelProfile;
use crate::discovery::types::{
    compute_fit_verdict, format_strategy_label, slugify_model_id, CatalogEntry, FitVerdict,
    ModelSource, ScanSummary,
};
use crate::gguf::{
    is_imatrix_filename, is_mmproj_filename, parse_split_filename_unchecked, GgufModelInfo,
    MAX_SHARDS,
};
use crate::hardware::HardwareProfile;
use crate::host::HostInfo;
use crate::solver::{solve_with_options, MmprojSpec, MIB};
use crate::tuner::tier_policy::{detect_windows_wddm, TierTuningPolicy};
use crate::vram::VramInfo;

/// Key uniquely identifying a local model file version for incremental metadata caching.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CacheKey {
    pub canonical_path: PathBuf,
    pub modified_unix_sec: u64,
    pub total_bytes: u64,
}

/// Incremental metadata cache preserving parsed [`GgufModelInfo`] across rescans.
#[derive(Debug, Default, Clone)]
pub struct MetadataCache {
    entries: HashMap<CacheKey, GgufModelInfo>,
}

impl MetadataCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, key: &CacheKey) -> Option<&GgufModelInfo> {
        self.entries.get(key)
    }

    pub fn insert(&mut self, key: CacheKey, info: GgufModelInfo) {
        self.entries.insert(key, info);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn retain_paths(&mut self, valid_paths: &HashSet<PathBuf>) {
        self.entries
            .retain(|k, _| valid_paths.contains(&k.canonical_path));
    }
}

/// Intermediate result of scanning local directories before merging into [`ModelCatalog`].
#[derive(Debug, Clone)]
pub struct ScannedModel {
    pub entry: CatalogEntry,
    pub canonical_path: PathBuf,
}

#[derive(Debug)]
struct RawFileEntry {
    path: PathBuf,
    file_name: String,
    parent: PathBuf,
    size_bytes: u64,
    modified_unix_sec: u64,
}

#[derive(Debug)]
struct ShardGroup {
    prefix: String,
    parent: PathBuf,
    expected_total: u32,
    shards_by_idx: BTreeMap<u32, RawFileEntry>,
}

/// Recursively scans `scan_dirs` up to `max_depth`, grouping split shards, auto-attaching
/// `mmproj*.gguf` projectors, reusing cached GGUF headers, and computing `FitVerdict`.
#[allow(clippy::too_many_arguments)]
pub fn scan_local_dirs(
    scan_dirs: &[PathBuf],
    max_depth: usize,
    default_backend: &str,
    default_ctx: u32,
    config_models: &[ModelProfile],
    solver_cfg: &crate::config::SolverConfig,
    hw: &HardwareProfile,
    host_info: &HostInfo,
    cache: &mut MetadataCache,
) -> (Vec<CatalogEntry>, ScanSummary) {
    let mut errors = Vec::new();
    let mut cache_hits = 0usize;
    let mut parsed_count = 0usize;
    let mut valid_cache_paths = HashSet::new();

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

    let policy = TierTuningPolicy::for_tier(
        hw.primary_vram_tier(),
        detect_windows_wddm(),
        hw.memory.total_ram_bytes / MIB,
    );

    // 1. Seed manual config models (always take priority).
    let mut merged: BTreeMap<String, CatalogEntry> = BTreeMap::new();
    let mut config_canonical_paths: HashSet<PathBuf> = HashSet::new();

    for m in config_models {
        let canonical = canonicalize_or_self(&m.path);
        config_canonical_paths.insert(canonical.clone());
        let shards = match crate::gguf::discover_shards(&m.path) {
            Ok(s) => s,
            Err(_) => vec![m.path.clone()],
        };
        let mut total_bytes = 0u64;
        let mut max_mtime = 0u64;
        let mut exists_all = !shards.is_empty();
        for s in &shards {
            if let Ok(md) = fs::metadata(s) {
                total_bytes = total_bytes.saturating_add(md.len());
                max_mtime = max_mtime.max(mtime_unix_sec(&md));
            } else {
                exists_all = false;
            }
        }
        let mut metadata = None;
        let mut architecture = None;
        let mut fit_verdict = None;
        let mut strategy_label = None;
        let mut predicted_vram_mb = None;
        let mut ram_offload_mb = None;
        let mut parse_error = None;

        if exists_all && total_bytes > 0 {
            let key = CacheKey {
                canonical_path: canonical.clone(),
                modified_unix_sec: max_mtime,
                total_bytes,
            };
            valid_cache_paths.insert(canonical);
            let loaded = if let Some(hit) = cache.get(&key) {
                cache_hits += 1;
                Ok(hit.clone())
            } else {
                parsed_count += 1;
                GgufModelInfo::parse(&m.path).inspect(|info| {
                    cache.insert(key, info.clone());
                })
            };
            match loaded {
                Ok(info) => {
                    let mut scfg = solver_cfg.clone();
                    m.apply_to_solver(&mut scfg);
                    let mmproj_spec = m.mmproj_path.as_ref().and_then(|mp| {
                        crate::gguf::estimate_mmproj_bytes(mp)
                            .ok()
                            .map(|bytes| MmprojSpec {
                                path: mp.clone(),
                                bytes,
                                offload_cpu: m.mmproj_offload_cpu,
                            })
                    });
                    let plan = solve_with_options(
                        &info,
                        None,
                        mmproj_spec.as_ref(),
                        &vram_info,
                        host_info,
                        &scfg,
                    );
                    architecture = Some(info.architecture.clone());
                    fit_verdict = Some(compute_fit_verdict(&plan, hw, &policy));
                    strategy_label = Some(format_strategy_label(&plan.strategy));
                    predicted_vram_mb = Some(plan.memory.total_projected_bytes as f64 / MIB as f64);
                    ram_offload_mb = Some(plan.host_offload_bytes as f64 / MIB as f64);
                    metadata = Some(info);
                }
                Err(e) => {
                    parse_error = Some(format!("{e:#}"));
                }
            }
        }

        merged.insert(
            m.id.clone(),
            CatalogEntry {
                profile: m.clone(),
                source: ModelSource::Config,
                shards,
                total_bytes,
                missing_shards: Vec::new(),
                complete: exists_all,
                architecture,
                mmproj_path: m.mmproj_path.clone(),
                fit_verdict,
                strategy_label,
                predicted_vram_mb,
                ram_offload_mb,
                parse_error,
                metadata,
            },
        );
    }

    // 2. Collect candidate .gguf files across all scan_dirs.
    let mut visited_dirs: HashSet<PathBuf> = HashSet::new();
    let mut raw_files: Vec<RawFileEntry> = Vec::new();
    for dir in scan_dirs {
        if !dir.exists() {
            let msg = format!("scan directory does not exist: {}", dir.display());
            debug!("{msg}");
            errors.push(msg);
            continue;
        }
        if !dir.is_dir() {
            let msg = format!("scan path is not a directory: {}", dir.display());
            warn!("{msg}");
            errors.push(msg);
            continue;
        }
        collect_files_recursive(
            dir,
            0,
            max_depth,
            &mut visited_dirs,
            &mut raw_files,
            &mut errors,
        );
    }

    // 3. Separate mmproj helpers from LLM files and group split shards.
    let mut mmprojs_by_dir: HashMap<PathBuf, Vec<RawFileEntry>> = HashMap::new();
    let mut split_groups: BTreeMap<(PathBuf, String, u32), ShardGroup> = BTreeMap::new();
    let mut single_files: Vec<RawFileEntry> = Vec::new();

    for f in raw_files {
        if is_mmproj_filename(&f.file_name) {
            mmprojs_by_dir.entry(f.parent.clone()).or_default().push(f);
            continue;
        }
        if is_imatrix_filename(&f.file_name) {
            continue;
        }
        if let Some((prefix, idx, total)) = parse_split_filename_unchecked(&f.file_name) {
            if total > MAX_SHARDS {
                let msg = format!(
                    "ignoring suspicious split GGUF '{}' with shard count {} > MAX_SHARDS ({})",
                    f.file_name, total, MAX_SHARDS
                );
                warn!("{msg}");
                errors.push(msg);
                continue;
            }
            let key = (f.parent.clone(), prefix.to_ascii_lowercase(), total);
            let group = split_groups.entry(key).or_insert_with(|| ShardGroup {
                prefix: prefix.to_string(),
                parent: f.parent.clone(),
                expected_total: total,
                shards_by_idx: BTreeMap::new(),
            });
            group.shards_by_idx.insert(idx, f);
        } else {
            single_files.push(f);
        }
    }

    // Track claimed discovered IDs and canonical paths to prevent duplicates.
    let mut llm_count_by_dir: HashMap<PathBuf, usize> = HashMap::new();
    for g in split_groups.values() {
        *llm_count_by_dir.entry(g.parent.clone()).or_insert(0) += 1;
    }
    for f in &single_files {
        *llm_count_by_dir.entry(f.parent.clone()).or_insert(0) += 1;
    }
    let mut seen_discovered_paths: HashSet<PathBuf> = HashSet::new();
    let mut discovered_models = 0usize;
    let mut incomplete_models = 0usize;

    // Helper closure to process one discovered model candidate (single or grouped split).
    let mut process_candidate =
        |raw_name: &str, parent: &Path, shards: Vec<&RawFileEntry>, missing_shards: Vec<u32>| {
            let Some(first) = shards.first().copied() else {
                return;
            };
            let canonical = canonicalize_or_self(&first.path);
            if config_canonical_paths.contains(&canonical)
                || !seen_discovered_paths.insert(canonical.clone())
            {
                return;
            }

            let base_slug = slugify_model_id(raw_name);
            let slug = if let Some(existing) = merged.get(&base_slug) {
                if existing.source == ModelSource::Config {
                    // Manual config entry takes precedence for this slug.
                    return;
                }
                // Disambiguate colliding discovered models deterministically (never drop silently).
                let parent_slug = parent
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(slugify_model_id)
                    .filter(|s| !s.is_empty());
                let mut candidate = parent_slug
                    .map(|p| format!("{base_slug}-{p}"))
                    .unwrap_or_else(|| format!("{base_slug}-{}", short_path_hash(&canonical)));
                if merged.contains_key(&candidate) {
                    candidate = format!("{base_slug}-{}", short_path_hash(&canonical));
                }
                candidate
            } else {
                base_slug
            };

            let models_in_dir = llm_count_by_dir.get(parent).copied().unwrap_or(1);
            let mmproj_path =
                match_mmproj_for_model(raw_name, mmprojs_by_dir.get(parent), models_in_dir);
            let total_bytes: u64 = shards
                .iter()
                .fold(0u64, |acc, s| acc.saturating_add(s.size_bytes));
            let max_mtime: u64 = shards
                .iter()
                .map(|s| s.modified_unix_sec)
                .max()
                .unwrap_or(0);
            let shard_paths: Vec<PathBuf> = shards.iter().map(|s| s.path.clone()).collect();
            let complete = missing_shards.is_empty();

            let profile = ModelProfile {
                id: slug.clone(),
                path: first.path.clone(),
                backend: Some(default_backend.to_string()),
                draft_path: None,
                mmproj_path: mmproj_path.clone(),
                mmproj_offload_cpu: false,
                target_context: Some(default_ctx),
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
            };

            let mut metadata = None;
            let mut architecture = None;
            let mut fit_verdict: Option<FitVerdict> = None;
            let mut strategy_label = None;
            let mut predicted_vram_mb = None;
            let mut ram_offload_mb = None;
            let mut parse_error = None;

            if complete {
                let key = CacheKey {
                    canonical_path: canonical.clone(),
                    modified_unix_sec: max_mtime,
                    total_bytes,
                };
                valid_cache_paths.insert(canonical);
                let loaded = if let Some(hit) = cache.get(&key) {
                    cache_hits += 1;
                    Ok(hit.clone())
                } else {
                    parsed_count += 1;
                    GgufModelInfo::parse(&first.path).inspect(|info| {
                        cache.insert(key, info.clone());
                    })
                };
                match loaded {
                    Ok(info) => {
                        let mut scfg = solver_cfg.clone();
                        profile.apply_to_solver(&mut scfg);
                        let mmproj_spec = mmproj_path.as_ref().and_then(|mp| {
                            crate::gguf::estimate_mmproj_bytes(mp)
                                .ok()
                                .map(|bytes| MmprojSpec {
                                    path: mp.clone(),
                                    bytes,
                                    offload_cpu: false,
                                })
                        });
                        let plan = solve_with_options(
                            &info,
                            None,
                            mmproj_spec.as_ref(),
                            &vram_info,
                            host_info,
                            &scfg,
                        );
                        architecture = Some(info.architecture.clone());
                        fit_verdict = Some(compute_fit_verdict(&plan, hw, &policy));
                        strategy_label = Some(format_strategy_label(&plan.strategy));
                        predicted_vram_mb =
                            Some(plan.memory.total_projected_bytes as f64 / MIB as f64);
                        ram_offload_mb = Some(plan.host_offload_bytes as f64 / MIB as f64);
                        metadata = Some(info);
                    }
                    Err(e) => {
                        parse_error = Some(format!("{e:#}"));
                    }
                }
            } else {
                incomplete_models += 1;
                parse_error = Some(format!(
                    "incomplete split GGUF set (missing shard indices: {missing_shards:?})"
                ));
            }

            discovered_models += 1;
            merged.insert(
                slug,
                CatalogEntry {
                    profile,
                    source: ModelSource::Discovered,
                    shards: shard_paths,
                    total_bytes,
                    missing_shards,
                    complete,
                    architecture,
                    mmproj_path,
                    fit_verdict,
                    strategy_label,
                    predicted_vram_mb,
                    ram_offload_mb,
                    parse_error,
                    metadata,
                },
            );
        };

    for group in split_groups.values() {
        let mut present = Vec::new();
        let mut missing = Vec::new();
        for idx in 1..=group.expected_total {
            if let Some(entry) = group.shards_by_idx.get(&idx) {
                present.push(entry);
            } else {
                missing.push(idx);
            }
        }
        process_candidate(&group.prefix, &group.parent, present, missing);
    }

    single_files.sort_by(|a, b| a.path.cmp(&b.path));
    for f in &single_files {
        let stem = strip_gguf_ext(&f.file_name);
        process_candidate(stem, &f.parent, vec![f], Vec::new());
    }

    cache.retain_paths(&valid_cache_paths);

    let entries: Vec<CatalogEntry> = merged.into_values().collect();
    let config_count = entries
        .iter()
        .filter(|e| e.source == ModelSource::Config)
        .count();
    let summary = ScanSummary {
        total_models: entries.len(),
        config_models: config_count,
        discovered_models,
        incomplete_models,
        cache_hits,
        parsed_count,
        errors,
    };
    (entries, summary)
}

fn collect_files_recursive(
    dir: &Path,
    depth: usize,
    max_depth: usize,
    visited: &mut HashSet<PathBuf>,
    out: &mut Vec<RawFileEntry>,
    errors: &mut Vec<String>,
) {
    let canonical = canonicalize_or_self(dir);
    if !visited.insert(canonical) {
        return;
    }

    let read_dir = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) => {
            errors.push(format!("failed reading '{}': {e}", dir.display()));
            return;
        }
    };

    let mut subdirs = Vec::new();
    for entry in read_dir.flatten() {
        let path = entry.path();
        let Some(file_name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        // Ignore hidden files/folders and partial/temp downloads.
        if is_ignored_temp_name(file_name) {
            continue;
        }
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            if depth < max_depth {
                subdirs.push(path);
            }
            continue;
        }
        if !file_type.is_file() {
            continue;
        }
        if !is_gguf_extension(file_name) {
            continue;
        }
        let Ok(md) = entry.metadata() else {
            continue;
        };
        let parent = path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| dir.to_path_buf());
        let file_name_owned = file_name.to_string();
        out.push(RawFileEntry {
            path,
            file_name: file_name_owned,
            parent,
            size_bytes: md.len(),
            modified_unix_sec: mtime_unix_sec(&md),
        });
    }

    subdirs.sort();
    for sub in subdirs {
        collect_files_recursive(&sub, depth + 1, max_depth, visited, out, errors);
    }
}

fn is_ignored_temp_name(name: &str) -> bool {
    if name.starts_with('.') {
        return true;
    }
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".part")
        || lower.ends_with(".tmp")
        || lower.ends_with(".partial")
        || lower.ends_with(".download")
        || lower.ends_with(".bak")
}

fn is_gguf_extension(name: &str) -> bool {
    let b = name.as_bytes();
    b.len() >= 5 && b[b.len() - 5..].eq_ignore_ascii_case(b".gguf")
}

fn strip_gguf_ext(name: &str) -> &str {
    if is_gguf_extension(name) {
        &name[..name.len() - 5]
    } else {
        name
    }
}

fn mtime_unix_sec(md: &fs::Metadata) -> u64 {
    md.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn canonicalize_or_self(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn short_path_hash(path: &Path) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(path.to_string_lossy().as_bytes());
    let digest = hasher.finalize();
    format!("{:02x}{:02x}", digest[0], digest[1])
}

/// Selects the index of the best matching `mmproj*.gguf` filename in a directory for `model_stem`.
/// - When the directory contains exactly 1 LLM model and 1 `mmproj`, attaches it unconditionally.
/// - Otherwise requires a meaningful common prefix (`>= 4` chars after stripping `mmproj-`/`mmproj_`)
///   so an unrelated `mmproj` in a shared folder is never attached to the wrong model.
pub fn select_mmproj_index(
    model_stem: &str,
    mmproj_filenames: &[&str],
    models_in_dir: usize,
) -> Option<usize> {
    if mmproj_filenames.is_empty() {
        return None;
    }
    if mmproj_filenames.len() == 1 && models_in_dir <= 1 {
        return Some(0);
    }
    let target = model_stem.to_ascii_lowercase();
    let min_prefix = 4usize;
    mmproj_filenames
        .iter()
        .enumerate()
        .filter_map(|(idx, fname)| {
            let norm = strip_gguf_ext(fname).to_ascii_lowercase();
            let trimmed = norm
                .strip_prefix("mmproj-")
                .or_else(|| norm.strip_prefix("mmproj_"))
                .unwrap_or(&norm);
            let score = common_prefix_len(&target, trimmed);
            (score >= min_prefix).then_some((idx, score))
        })
        .max_by_key(|&(_, score)| score)
        .map(|(idx, _)| idx)
}

fn match_mmproj_for_model(
    model_stem: &str,
    candidates: Option<&Vec<RawFileEntry>>,
    models_in_dir: usize,
) -> Option<PathBuf> {
    let list = candidates?;
    let names: Vec<&str> = list.iter().map(|c| c.file_name.as_str()).collect();
    let idx = select_mmproj_index(model_stem, &names, models_in_dir)?;
    Some(list[idx].path.clone())
}

fn common_prefix_len(a: &str, b: &str) -> usize {
    a.chars()
        .zip(b.chars())
        .take_while(|(ca, cb)| ca == cb)
        .count()
}
