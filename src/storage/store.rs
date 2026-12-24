//! Thread-safe pure-Rust [`ProfileStore`] backed by atomic versioned JSON writes
//! executed exclusively inside `tokio::task::spawn_blocking`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, RwLock as StdRwLock};

use chrono::Utc;
use tracing::{info, warn};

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

    /// Loads an existing store from disk, migrating v0 if needed, or returns an empty store.
    ///
    /// If the file declares a future `schema_version > PROFILE_STORE_SCHEMA_VERSION`, logs a
    /// warning and returns a safe read-only empty store so the file on disk is never overwritten.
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
                                warn!(path = %p.display(), error = %e, "failed to migrate v0 profile store; starting empty");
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
                                warn!(path = %p.display(), error = %e, "failed to migrate v1 profile store; starting empty");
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
                                warn!(path = %p.display(), error = %e, "failed to deserialize profile store; starting empty");
                                (ProfileStoreFile::default(), false)
                            }
                        }
                    }
                }
                Err(e) => {
                    warn!(path = %p.display(), error = %e, "invalid JSON in profile store; starting empty");
                    (ProfileStoreFile::default(), false)
                }
            },
            Err(e) => {
                warn!(path = %p.display(), error = %e, "failed reading profile store; starting empty");
                (ProfileStoreFile::default(), false)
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

    /// Serializes a snapshot under a short read lock and writes it atomically via temp-file +
    /// 3x `PermissionDenied` retry inside `tokio::task::spawn_blocking`.
    pub async fn save_async(&self) {
        if self.is_read_only() {
            return;
        }
        let Some(ref path) = self.path else {
            return;
        };
        let serialized = match self
            .inner
            .read()
            .ok()
            .and_then(|g| serde_json::to_string_pretty(&*g).ok())
        {
            Some(s) => s,
            None => return,
        };
        let seq = self.save_seq.fetch_add(1, Ordering::AcqRel) + 1;
        let path_buf = path.clone();
        let io_lock = Arc::clone(&self.io_lock);
        let written_seq = Arc::clone(&self.written_seq);

        let _ = tokio::task::spawn_blocking(move || {
            let _guard = io_lock.lock().unwrap_or_else(|e| e.into_inner());
            if seq <= written_seq.load(Ordering::Acquire) {
                return;
            }
            // Reuse CalibrationStore's atomic temp-file + PermissionDenied retry helper.
            CalibrationStore::write_serialized_atomic(&path_buf, &serialized);
            written_seq.store(seq, Ordering::Release);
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
