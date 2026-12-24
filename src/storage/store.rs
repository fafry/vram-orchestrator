//! Thread-safe pure-Rust [`ProfileStore`] backed by atomic versioned JSON writes
//! executed exclusively inside `tokio::task::spawn_blocking`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, RwLock as StdRwLock};

use chrono::Utc;
use tracing::{error, info, warn};

use crate::storage::schema::{
    migrate_v0_to_v1, migrate_v1_to_v2, ProfileKey, ProfileStoreFile, StoredBenchmarkEntry,
    TunedProfile, PROFILE_STORE_SCHEMA_VERSION,
};
use crate::supervisor::CalibrationStore;

/// Pure-Rust persistent store for tuned profiles and empirical benchmark history.
#[derive(Clone)]
pub struct ProfileStore {
    path: Option<PathBuf>,
    inner: Arc<StdRwLock<ProfileStoreFile>>,
    /// Set to `true` when an unknown future `schema_version` is encountered on load,
    /// preventing accidental overwrite of a newer user file.
    read_only: Arc<AtomicBool>,
    io_lock: Arc<StdMutex<()>>,
    save_seq: Arc<AtomicU64>,
    written_seq: Arc<AtomicU64>,
}

impl ProfileStore {
    /// Creates an in-memory-only empty store (useful for unit tests).
    pub fn in_memory() -> Self {
        Self {
            path: None,
            inner: Arc::new(StdRwLock::new(ProfileStoreFile::default())),
            read_only: Arc::new(AtomicBool::new(false)),
            io_lock: Arc::new(StdMutex::new(())),
            save_seq: Arc::new(AtomicU64::new(0)),
            written_seq: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Loads an existing store from disk, migrating v0/v1 if needed, quarantining corrupt JSON
    /// to `<name>.corrupt.<timestamp>.bak`, and entering safe read-only mode on transient I/O errors
    /// or unknown future schema versions.
    pub fn load_or_default(path: impl Into<Option<PathBuf>>) -> Self {
        let path = path.into();
        let Some(ref p) = path else {
            return Self::in_memory();
        };
        if !p.exists() {
            return Self {
                path,
                inner: Arc::new(StdRwLock::new(ProfileStoreFile::default())),
                read_only: Arc::new(AtomicBool::new(false)),
                io_lock: Arc::new(StdMutex::new(())),
                save_seq: Arc::new(AtomicU64::new(0)),
                written_seq: Arc::new(AtomicU64::new(0)),
            };
        }

        let (mut file_data, read_only) = match std::fs::read_to_string(p) {
            Ok(raw_str) => match serde_json::from_str::<serde_json::Value>(&raw_str) {
                Ok(val) => {
                    let version = val
                        .get("schema_version")
                        .and_then(|v| v.as_u64())
                        .and_then(|v| u32::try_from(v).ok())
                        .unwrap_or(0);
                    if version > PROFILE_STORE_SCHEMA_VERSION {
                        warn!(
                            path = %p.display(),
                            found_version = version,
                            supported_version = PROFILE_STORE_SCHEMA_VERSION,
                            "profile store uses unknown future schema version; running in safe read-only fallback without overwriting file"
                        );
                        (ProfileStoreFile::default(), true)
                    } else if version == 0 {
                        match migrate_v0_to_v1(val).and_then(|v1| {
                            serde_json::to_value(v1)
                                .map_err(anyhow::Error::from)
                                .and_then(migrate_v1_to_v2)
                        }) {
                            Ok(migrated) => {
                                info!(path = %p.display(), "migrated profile store from v0 to v2");
                                (migrated, false)
                            }
                            Err(e) => {
                                quarantine_corrupt_file(
                                    p,
                                    &format!("failed to migrate v0 store: {e}"),
                                );
                                (ProfileStoreFile::default(), false)
                            }
                        }
                    } else if version == 1 {
                        match migrate_v1_to_v2(val) {
                            Ok(migrated) => {
                                info!(
                                    path = %p.display(),
                                    profiles = migrated.best_profiles.len(),
                                    history = migrated.benchmark_history.len(),
                                    "migrated profile store from v1 to v2"
                                );
                                (migrated, false)
                            }
                            Err(e) => {
                                quarantine_corrupt_file(
                                    p,
                                    &format!("failed to migrate v1 store: {e}"),
                                );
                                (ProfileStoreFile::default(), false)
                            }
                        }
                    } else {
                        match serde_json::from_value::<ProfileStoreFile>(val) {
                            Ok(parsed) => {
                                info!(
                                    path = %p.display(),
                                    profiles = parsed.best_profiles.len(),
                                    history = parsed.benchmark_history.len(),
                                    "loaded profile store"
                                );
                                (parsed, false)
                            }
                            Err(e) => {
                                quarantine_corrupt_file(
                                    p,
                                    &format!("failed to deserialize v2 store: {e}"),
                                );
                                (ProfileStoreFile::default(), false)
                            }
                        }
                    }
                }
                Err(e) => {
                    quarantine_corrupt_file(p, &format!("invalid JSON: {e}"));
                    (ProfileStoreFile::default(), false)
                }
            },
            Err(e) => {
                error!(
                    path = %p.display(),
                    error = %e,
                    "transient I/O error reading profile store; refusing to overwrite existing file (read-only fallback)"
                );
                (ProfileStoreFile::default(), true)
            }
        };

        // Re-index best_profiles by canonical normalized `key.as_id()` so profiles loaded from
        // older v2 files remain discoverable after `ProfileKey` normalization/field additions.
        if !file_data.best_profiles.is_empty() {
            let old = std::mem::take(&mut file_data.best_profiles);
            for (_old_id, mut profile) in old {
                profile.key = profile.key.normalized();
                let canonical_id = profile.key.as_id();
                profile.id = canonical_id.clone();
                file_data.best_profiles.insert(canonical_id, profile);
            }
        }

        Self {
            path,
            inner: Arc::new(StdRwLock::new(file_data)),
            read_only: Arc::new(AtomicBool::new(read_only)),
            io_lock: Arc::new(StdMutex::new(())),
            save_seq: Arc::new(AtomicU64::new(0)),
            written_seq: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn is_read_only(&self) -> bool {
        self.read_only.load(Ordering::Acquire)
    }

    /// Appends a benchmark entry to the bounded ring buffer (max 500 entries).
    pub fn record_benchmark(&self, entry: StoredBenchmarkEntry) {
        if let Ok(mut guard) = self.inner.write() {
            guard.push_history(entry);
        }
    }

    /// Inserts or replaces the best profile for its canonical [`ProfileKey`].
    pub fn upsert_best_profile(&self, mut profile: TunedProfile) {
        let key_id = profile.key.as_id();
        profile.id = key_id.clone();
        profile.updated_at_utc = Utc::now();
        if let Ok(mut guard) = self.inner.write() {
            if let Some(existing) = guard.best_profiles.get(&key_id) {
                profile.created_at_utc = existing.created_at_utc;
            }
            guard.best_profiles.insert(key_id, profile);
        }
    }

    /// Looks up an enabled, strictly compatible [`TunedProfile`] for `key`.
    pub fn find_compatible_best(&self, key: &ProfileKey) -> Option<TunedProfile> {
        let key_id = key.as_id();
        self.inner
            .read()
            .ok()
            .and_then(|guard| guard.best_profiles.get(&key_id).cloned())
            .filter(|p| p.enabled && p.key.is_compatible_with(key))
    }

    /// Returns the most recent enabled profile for a given `model_id` (used for status summaries).
    pub fn find_best_for_model(&self, model_id: &str) -> Option<TunedProfile> {
        let target = model_id.trim();
        self.inner
            .read()
            .ok()?
            .best_profiles
            .values()
            .filter(|p| p.enabled && p.key.model_id.eq_ignore_ascii_case(target))
            .max_by_key(|p| p.updated_at_utc)
            .cloned()
    }

    /// Lists all stored profiles sorted by key ID.
    pub fn list_profiles(&self) -> Vec<TunedProfile> {
        self.inner
            .read()
            .map(|g| g.best_profiles.values().cloned().collect())
            .unwrap_or_default()
    }

    /// Returns a snapshot of `benchmark_history`.
    pub fn benchmark_history(&self) -> Vec<StoredBenchmarkEntry> {
        self.history_snapshot()
    }

    /// Returns a point-in-time clone of `benchmark_history` under a short read lock
    /// for feeding into [`crate::performance::PerformanceModel`].
    pub fn history_snapshot(&self) -> Vec<StoredBenchmarkEntry> {
        self.inner
            .read()
            .map(|g| g.benchmark_history.clone())
            .unwrap_or_default()
    }

    /// Removes profiles matching `model_id`, or all profiles when `model_id` is `None`.
    pub fn remove_by_model(&self, model_id: Option<&str>) -> usize {
        let Ok(mut guard) = self.inner.write() else {
            return 0;
        };
        let before = guard.best_profiles.len();
        match model_id {
            None => guard.best_profiles.clear(),
            Some(target) => {
                let target = target.trim();
                guard
                    .best_profiles
                    .retain(|_, p| !p.key.model_id.eq_ignore_ascii_case(target));
            }
        }
        before.saturating_sub(guard.best_profiles.len())
    }

    /// Marks a profile disabled (e.g. after WDDM spillover) so subsequent launches fall back to `solver.rs`.
    pub fn disable_profile(&self, id: &str) -> bool {
        let Ok(mut guard) = self.inner.write() else {
            return false;
        };
        if let Some(p) = guard.best_profiles.get_mut(id) {
            if p.enabled {
                p.enabled = false;
                p.updated_at_utc = Utc::now();
                return true;
            }
        }
        false
    }

    /// Serializes a snapshot AND assigns its monotonic sequence number under the same lock,
    /// then writes atomically via unique `.tmp.<pid>.<seq>` + `sync_all()` + rename.
    /// `written_seq` advances ONLY after the rename succeeds.
    pub async fn save_async(&self) {
        if self.is_read_only() {
            return;
        }
        let Some(ref path) = self.path else {
            return;
        };
        let (serialized, seq) = {
            let Ok(g) = self.inner.read() else {
                return;
            };
            let Ok(s) = serde_json::to_string_pretty(&*g) else {
                return;
            };
            let seq = self.save_seq.fetch_add(1, Ordering::AcqRel) + 1;
            (s, seq)
        };
        let path_buf = path.clone();
        let io_lock = Arc::clone(&self.io_lock);
        let written_seq = Arc::clone(&self.written_seq);

        let _ = tokio::task::spawn_blocking(move || {
            let _guard = io_lock.lock().unwrap_or_else(|e| e.into_inner());
            if seq <= written_seq.load(Ordering::Acquire) {
                return;
            }
            match CalibrationStore::write_serialized_atomic_checked(&path_buf, &serialized) {
                Ok(()) => {
                    written_seq.store(seq, Ordering::Release);
                }
                Err(e) => {
                    error!(
                        dst = %path_buf.display(),
                        seq,
                        error = %e,
                        "failed to persist profile store atomically; written_seq not advanced"
                    );
                }
            }
        })
        .await;
    }

    /// Returns the schema version currently held in memory.
    pub fn schema_version(&self) -> u32 {
        self.inner
            .read()
            .map(|g| g.schema_version)
            .unwrap_or(PROFILE_STORE_SCHEMA_VERSION)
    }
}

fn quarantine_corrupt_file(path: &Path, reason: &str) {
    let ts = Utc::now().format("%Y%m%dT%H%M%SZ");
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("vram_profiles.json");
    let backup_name = format!("{file_name}.corrupt.{ts}.bak");
    let backup_path = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(backup_name),
        _ => PathBuf::from(backup_name),
    };
    match std::fs::rename(path, &backup_path) {
        Ok(()) => {
            error!(
                path = %path.display(),
                quarantine = %backup_path.display(),
                reason = %reason,
                "corrupt profile store quarantined to backup; starting empty"
            );
        }
        Err(e) => {
            error!(
                path = %path.display(),
                quarantine = %backup_path.display(),
                reason = %reason,
                rename_error = %e,
                "failed to quarantine corrupt profile store"
            );
        }
    }
}

/// Resolves a profile store path relative to an optional config file directory (same rule as `calibration_file`).
pub fn resolve_profile_store_path(configured: &Path, config_dir: Option<&Path>) -> PathBuf {
    if configured.is_absolute() {
        configured.to_path_buf()
    } else if let Some(dir) = config_dir {
        dir.join(configured)
    } else {
        configured.to_path_buf()
    }
}
