//! Silent Windows WDDM spillover detector and persistent per-architecture reserve calibration.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::config::WddmGuardConfig;
use crate::solver::MIB;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SpilloverReport {
    pub spillover_suspected: bool,
    pub reasons: Vec<String>,
    pub predicted_vram_bytes: u64,
    pub actual_vram_bytes: u64,
    pub free_after_bytes: u64,
    pub new_extra_reserve_mb: Option<u64>,
}

/// Evaluates post-launch VRAM telemetry for silent WDDM spillover or reserve underestimation.
pub fn check_spillover(
    cfg: &WddmGuardConfig,
    predicted_vram_bytes: u64,
    free_before_bytes: u64,
    free_after_bytes: u64,
) -> (bool, Vec<String>, u64) {
    let actual_vram_bytes = free_before_bytes.saturating_sub(free_after_bytes);
    if !cfg.enabled {
        return (false, Vec::new(), actual_vram_bytes);
    }

    let danger_floor = cfg.danger_free_floor_mb.saturating_mul(MIB);
    let overrun_tol = cfg.overrun_tolerance_mb.saturating_mul(MIB);
    let mut reasons = Vec::new();

    let below_floor = free_after_bytes < danger_floor;
    if below_floor {
        reasons.push(format!(
            "free VRAM after load ({:.1} MiB) is below danger floor ({} MiB)",
            free_after_bytes as f64 / MIB as f64,
            cfg.danger_free_floor_mb
        ));
    }

    if actual_vram_bytes > predicted_vram_bytes.saturating_add(overrun_tol) {
        reasons.push(format!(
            "actual VRAM ({:.1} MiB) exceeded forecast ({:.1} MiB) by more than {} MiB tolerance",
            actual_vram_bytes as f64 / MIB as f64,
            predicted_vram_bytes as f64 / MIB as f64,
            cfg.overrun_tolerance_mb
        ));
    }

    // Symptom of silent WDDM RAM spillover: physical VRAM ran out while measured GPU delta is suspiciously smaller than forecast.
    if below_floor && actual_vram_bytes.saturating_add(overrun_tol) < predicted_vram_bytes {
        reasons.push(format!(
            "suspected silent WDDM spillover into system RAM (VRAM exhausted while actual {:.1} MiB < predicted {:.1} MiB)",
            actual_vram_bytes as f64 / MIB as f64,
            predicted_vram_bytes as f64 / MIB as f64
        ));
    }

    (!reasons.is_empty(), reasons, actual_vram_bytes)
}

/// Resolves a relative `calibration_file` path against the `config.toml` directory.
pub fn resolve_calibration_path(configured: &Path, config_dir: Option<&Path>) -> PathBuf {
    if configured.is_absolute() {
        configured.to_path_buf()
    } else if let Some(dir) = config_dir {
        dir.join(configured)
    } else {
        configured.to_path_buf()
    }
}

/// Builds a context/preset-scoped key for `baseline_gen_tok_s` so changing context size
/// or preset never triggers a false speed-drop spillover alert.
pub fn baseline_key(model_id: &str, preset: Option<&str>, ctx_size: Option<u32>) -> String {
    match (preset.filter(|s| !s.is_empty()), ctx_size) {
        (Some(p), Some(c)) => format!("{model_id}@{p}@ctx{c}"),
        (None, Some(c)) => format!("{model_id}@ctx{c}"),
        (Some(p), None) => format!("{model_id}@{p}"),
        (None, None) => model_id.to_string(),
    }
}

pub const BASELINE_EMA_ALPHA: f64 = 0.2;

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct TimingsSample {
    pub prompt_per_second: Option<f64>,
    pub predicted_per_second: Option<f64>,
    pub prompt_n: Option<u32>,
    pub predicted_n: Option<u32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CalibrationStore {
    /// Extra safety margin (MiB) keyed by architecture (`general.architecture`) or `model_id`.
    #[serde(default)]
    pub overrides_mb: BTreeMap<String, u64>,
    /// Per-model EMA baseline generation speed in tokens/sec (alpha = 0.2).
    #[serde(default)]
    pub baseline_gen_tok_s: BTreeMap<String, f64>,
    /// Consecutive clean sessions (no spillover and no speed_drop) per calibration key.
    #[serde(default)]
    pub clean_runs: BTreeMap<String, u32>,
}

impl CalibrationStore {
    /// Loads existing calibration overrides from disk (returns empty store if file does not exist).
    pub fn load(path: Option<&Path>) -> Self {
        let Some(p) = path else {
            return Self::default();
        };
        if !p.exists() {
            return Self::default();
        }
        match std::fs::read_to_string(p).and_then(|s| {
            serde_json::from_str::<Self>(&s)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
        }) {
            Ok(store) => {
                info!(path = %p.display(), entries = store.overrides_mb.len(), "loaded VRAM calibration");
                store
            }
            Err(e) => {
                warn!(path = %p.display(), error = %e, "failed to load VRAM calibration; starting fresh");
                Self::default()
            }
        }
    }

    pub fn extra_reserve_mb(&self, key: &str) -> u64 {
        self.overrides_mb.get(key).copied().unwrap_or(0)
    }

    pub fn baseline_gen_tok_s_exact(&self, key: &str) -> Option<f64> {
        self.baseline_gen_tok_s.get(key).copied()
    }

    pub fn baseline_gen_tok_s(&self, model_id: &str) -> Option<f64> {
        if let Some(v) = self.baseline_gen_tok_s.get(model_id).copied() {
            return Some(v);
        }
        if !model_id.contains('@') {
            let prefix = format!("{model_id}@");
            return self
                .baseline_gen_tok_s
                .iter()
                .find(|(k, _)| k.starts_with(&prefix))
                .map(|(_, v)| *v);
        }
        None
    }

    /// Updates per-model EMA baseline generation speed (`alpha = 0.2`).
    pub fn update_baseline(&mut self, model_id: &str, gen_tok_s: f64) -> f64 {
        let next = match self.baseline_gen_tok_s.get(model_id).copied() {
            Some(prev) if prev.is_finite() && prev > 0.0 => {
                prev * (1.0 - BASELINE_EMA_ALPHA) + gen_tok_s * BASELINE_EMA_ALPHA
            }
            _ => gen_tok_s,
        };
        self.baseline_gen_tok_s.insert(model_id.to_string(), next);
        next
    }

    /// Bumps the calibration reserve for `key` by `cfg.calibration_step_mb` (clamped to `max_extra_reserve_mb`),
    /// resets the clean-run counter for `key` to `0`, and returns the new value.
    pub fn bump(&mut self, key: &str, cfg: &WddmGuardConfig) -> u64 {
        let current = self.extra_reserve_mb(key);
        let next = current
            .saturating_add(cfg.calibration_step_mb)
            .min(cfg.max_extra_reserve_mb);
        self.overrides_mb.insert(key.to_string(), next);
        self.clean_runs.remove(key);
        next
    }

    pub fn clean_run_count(&self, key: &str) -> u32 {
        self.clean_runs.get(key).copied().unwrap_or(0)
    }

    /// Records a clean session (no spillover and no `speed_drop`) for `key`.
    /// When the counter reaches `cfg.decay_after_clean_runs`, subtracts `cfg.decay_step_mb`
    /// from `overrides_mb[key]` (removing the entry when it reaches `0`) and resets the counter.
    /// Returns `(changed, decayed_to)` where `changed` indicates the store should be persisted
    /// and `decayed_to` is `Some(new_extra_mb)` when a decay step occurred.
    pub fn record_clean_run(&mut self, key: &str, cfg: &WddmGuardConfig) -> (bool, Option<u64>) {
        let current = self.extra_reserve_mb(key);
        if current == 0 {
            let removed = self.clean_runs.remove(key).is_some();
            return (removed, None);
        }
        if cfg.decay_after_clean_runs == 0 || cfg.decay_step_mb == 0 {
            return (false, None);
        }
        let next_count = self.clean_run_count(key).saturating_add(1);
        if next_count >= cfg.decay_after_clean_runs {
            let next_reserve = current.saturating_sub(cfg.decay_step_mb);
            self.clean_runs.remove(key);
            if next_reserve == 0 {
                self.overrides_mb.remove(key);
            } else {
                self.overrides_mb.insert(key.to_string(), next_reserve);
            }
            (true, Some(next_reserve))
        } else {
            self.clean_runs.insert(key.to_string(), next_count);
            (true, None)
        }
    }

    /// Clears all calibration overrides, clean-run counters, and baseline speeds.
    pub fn reset_all(&mut self) -> (usize, usize) {
        let removed_overrides = self.overrides_mb.len();
        let removed_baselines = self.baseline_gen_tok_s.len();
        self.overrides_mb.clear();
        self.baseline_gen_tok_s.clear();
        self.clean_runs.clear();
        (removed_overrides, removed_baselines)
    }

    /// Clears calibration entries for a specific key (and optionally an architecture alias).
    pub fn reset_key(&mut self, key: &str, arch_key: Option<&str>) -> (Vec<String>, Vec<String>) {
        let mut removed_overrides = Vec::new();
        let mut removed_baselines = Vec::new();

        if self.overrides_mb.remove(key).is_some() {
            removed_overrides.push(key.to_string());
        }
        self.clean_runs.remove(key);
        if self.baseline_gen_tok_s.remove(key).is_some() {
            removed_baselines.push(key.to_string());
        }
        let scoped_prefix = format!("{key}@");
        let scoped_keys: Vec<String> = self
            .baseline_gen_tok_s
            .keys()
            .filter(|k| k.starts_with(&scoped_prefix))
            .cloned()
            .collect();
        for sk in scoped_keys {
            if self.baseline_gen_tok_s.remove(&sk).is_some() {
                removed_baselines.push(sk);
            }
        }

        if let Some(arch) = arch_key {
            if arch != key {
                if self.overrides_mb.remove(arch).is_some() {
                    removed_overrides.push(arch.to_string());
                }
                self.clean_runs.remove(arch);
            }
        }
        (removed_overrides, removed_baselines)
    }

    /// Serializes calibration state to pretty JSON for disk persistence.
    pub fn serialize_pretty(&self, path: &Path) -> Option<String> {
        match serde_json::to_string_pretty(self) {
            Ok(s) => Some(s),
            Err(e) => {
                warn!(path = %path.display(), error = %e, "failed to serialize VRAM calibration");
                None
            }
        }
    }

    /// Writes already-serialized calibration JSON atomically via a unique temporary file
    /// (`.tmp.<pid>.<seq>`), `sync_all()`, and rename with 3x `PermissionDenied` retry.
    /// Returns `Ok(())` only after the atomic rename completes.
    pub fn write_serialized_atomic_checked(path: &Path, serialized: &str) -> std::io::Result<()> {
        use std::io::Write;
        use std::sync::atomic::{AtomicU64, Ordering};

        static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("state.json");
        let tmp_name = format!("{file_name}.tmp.{pid}.{seq}");
        let tmp = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => {
                std::fs::create_dir_all(parent)?;
                parent.join(tmp_name)
            }
            _ => std::path::PathBuf::from(tmp_name),
        };

        {
            let mut file = std::fs::File::create(&tmp)?;
            if let Err(e) = file
                .write_all(serialized.as_bytes())
                .and_then(|()| file.sync_all())
            {
                drop(file);
                let _ = std::fs::remove_file(&tmp);
                return Err(e);
            }
        }

        let mut last_err = None;
        for attempt in 0..3 {
            match std::fs::rename(&tmp, path) {
                Ok(()) => {
                    last_err = None;
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied && attempt < 2 => {
                    warn!(
                        tmp = %tmp.display(),
                        dst = %path.display(),
                        attempt = attempt + 1,
                        error = %e,
                        "atomic rename hit PermissionDenied; retrying after 50ms"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    last_err = Some(e);
                }
                Err(e) => {
                    last_err = Some(e);
                    break;
                }
            }
        }
        if let Some(e) = last_err {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        Ok(())
    }

    /// Writes already-serialized calibration JSON atomically, logging any error.
    pub fn write_serialized_atomic(path: &Path, serialized: &str) {
        if let Err(e) = Self::write_serialized_atomic_checked(path, serialized) {
            warn!(dst = %path.display(), error = %e, "failed to atomically persist file");
        }
    }

    /// Atomically persists calibration JSON synchronously (for unit tests and blocking threads).
    /// Errors are logged only.
    pub fn save_atomic(&self, path: Option<&Path>) {
        let Some(p) = path else {
            return;
        };
        if let Some(serialized) = self.serialize_pretty(p) {
            Self::write_serialized_atomic(p, &serialized);
        }
    }

    /// Atomically persists calibration JSON without blocking Tokio worker threads.
    pub async fn save_async(&self, path: Option<&Path>) {
        let Some(p) = path else {
            return;
        };
        let Some(serialized) = self.serialize_pretty(p) else {
            return;
        };
        let path_buf = p.to_path_buf();
        let _ = tokio::task::spawn_blocking(move || {
            Self::write_serialized_atomic(&path_buf, &serialized);
        })
        .await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_danger_floor_overrun_and_ram_spillover() {
        let cfg = WddmGuardConfig {
            enabled: true,
            danger_free_floor_mb: 256,
            overrun_tolerance_mb: 192,
            calibration_step_mb: 256,
            max_extra_reserve_mb: 1024,
            calibration_file: None,
            ..Default::default()
        };

        // Healthy load.
        let (bad, reasons, actual) = check_spillover(&cfg, 4000 * MIB, 10000 * MIB, 5950 * MIB);
        assert!(!bad);
        assert!(reasons.is_empty());
        assert_eq!(actual, 4050 * MIB);

        // Overrun above tolerance.
        let (bad, reasons, _) = check_spillover(&cfg, 4000 * MIB, 10000 * MIB, 5500 * MIB);
        assert!(bad);
        assert!(reasons.iter().any(|r| r.contains("exceeded forecast")));

        // Exhausted VRAM with suspiciously smaller measured delta -> silent RAM spillover symptom.
        let (bad, reasons, _) = check_spillover(&cfg, 6000 * MIB, 5200 * MIB, 128 * MIB);
        assert!(bad);
        assert!(reasons.iter().any(|r| r.contains("danger floor")));
        assert!(reasons.iter().any(|r| r.contains("silent WDDM spillover")));
    }

    #[test]
    fn calibrates_with_cap_and_persists_atomically() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("vram_calibration.json");
        let cfg = WddmGuardConfig {
            calibration_step_mb: 256,
            max_extra_reserve_mb: 512,
            calibration_file: Some(file.clone()),
            ..Default::default()
        };

        let mut store = CalibrationStore::default();
        assert_eq!(store.bump("qwen2", &cfg), 256);
        assert_eq!(store.bump("qwen2", &cfg), 512);
        assert_eq!(store.bump("qwen2", &cfg), 512); // capped!
        store.save_atomic(cfg.calibration_file.as_deref());

        let loaded = CalibrationStore::load(cfg.calibration_file.as_deref());
        assert_eq!(loaded.extra_reserve_mb("qwen2"), 512);
        assert_eq!(loaded.extra_reserve_mb("llama"), 0);
    }

    #[test]
    fn loads_legacy_calibration_json_and_updates_ema_baseline() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("vram_calibration.json");
        std::fs::write(&file, r#"{"overrides_mb":{"qwen2":256}}"#).unwrap();

        let mut store = CalibrationStore::load(Some(&file));
        assert_eq!(store.extra_reserve_mb("qwen2"), 256);
        assert_eq!(store.baseline_gen_tok_s("qwen4"), None);

        let b1 = store.update_baseline("qwen4", 50.0);
        assert!((b1 - 50.0).abs() < 1e-6);
        let b2 = store.update_baseline("qwen4", 40.0);
        // 50 * 0.8 + 40 * 0.2 = 48.0
        assert!((b2 - 48.0).abs() < 1e-6);

        store.save_atomic(Some(&file));
        let reloaded = CalibrationStore::load(Some(&file));
        assert!((reloaded.baseline_gen_tok_s("qwen4").unwrap() - 48.0).abs() < 1e-6);
    }

    #[test]
    fn repeated_atomic_overwrite_succeeds_and_leaves_no_tmp() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("vram_calibration.json");
        let tmp = file.with_extension("json.tmp");
        let cfg = WddmGuardConfig {
            calibration_step_mb: 128,
            max_extra_reserve_mb: 2048,
            calibration_file: Some(file.clone()),
            ..Default::default()
        };

        let mut store = CalibrationStore::default();
        for i in 1..=5 {
            assert_eq!(store.bump("qwen4exp", &cfg), i * 128);
            store.update_baseline("qwen4", 50.0 + i as f64);
            store.save_atomic(Some(&file));
            assert!(
                file.exists(),
                "target calibration file must exist after overwrite #{i}"
            );
            assert!(!tmp.exists(), "temp file must be removed after rename #{i}");
        }

        let reloaded = CalibrationStore::load(Some(&file));
        assert_eq!(reloaded.extra_reserve_mb("qwen4exp"), 5 * 128);
        assert!(reloaded.baseline_gen_tok_s("qwen4").is_some());
    }

    #[test]
    fn decays_extra_reserve_after_clean_runs_and_resets_counter_on_bump() {
        let cfg = WddmGuardConfig {
            calibration_step_mb: 256,
            max_extra_reserve_mb: 1024,
            decay_after_clean_runs: 3,
            decay_step_mb: 128,
            ..Default::default()
        };

        let mut store = CalibrationStore::default();
        assert_eq!(store.bump("qwen4exp", &cfg), 256);
        assert_eq!(store.clean_run_count("qwen4exp"), 0);

        // Two clean runs do not decay yet.
        assert_eq!(store.record_clean_run("qwen4exp", &cfg), (true, None));
        assert_eq!(store.record_clean_run("qwen4exp", &cfg), (true, None));
        assert_eq!(store.clean_run_count("qwen4exp"), 2);
        assert_eq!(store.extra_reserve_mb("qwen4exp"), 256);

        // Any bump resets the clean-run counter to 0.
        assert_eq!(store.bump("qwen4exp", &cfg), 512);
        assert_eq!(store.clean_run_count("qwen4exp"), 0);

        // Three clean runs drop 512 -> 384.
        assert_eq!(store.record_clean_run("qwen4exp", &cfg), (true, None));
        assert_eq!(store.record_clean_run("qwen4exp", &cfg), (true, None));
        assert_eq!(store.record_clean_run("qwen4exp", &cfg), (true, Some(384)));
        assert_eq!(store.extra_reserve_mb("qwen4exp"), 384);
        assert_eq!(store.clean_run_count("qwen4exp"), 0);

        // Decay all the way to 0 removes the entry from overrides_mb.
        store.overrides_mb.insert("qwen4exp".into(), 100);
        assert_eq!(store.record_clean_run("qwen4exp", &cfg), (true, None));
        assert_eq!(store.record_clean_run("qwen4exp", &cfg), (true, None));
        assert_eq!(store.record_clean_run("qwen4exp", &cfg), (true, Some(0)));
        assert!(!store.overrides_mb.contains_key("qwen4exp"));
        assert!(!store.clean_runs.contains_key("qwen4exp"));

        // Further clean runs at 0 are no-ops.
        assert_eq!(store.record_clean_run("qwen4exp", &cfg), (false, None));
    }

    #[tokio::test]
    async fn save_async_persists_atomically_via_blocking_pool() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("vram_calibration.json");
        let tmp = file.with_extension("json.tmp");
        let cfg = WddmGuardConfig {
            calibration_step_mb: 256,
            max_extra_reserve_mb: 1024,
            calibration_file: Some(file.clone()),
            ..Default::default()
        };

        let mut store = CalibrationStore::default();
        store.bump("qwen4exp", &cfg);
        store.update_baseline("qwen4", 55.5);
        store.save_async(Some(&file)).await;

        assert!(file.exists());
        assert!(!tmp.exists());
        let reloaded = CalibrationStore::load(Some(&file));
        assert_eq!(reloaded.extra_reserve_mb("qwen4exp"), 256);
        assert!((reloaded.baseline_gen_tok_s("qwen4").unwrap() - 55.5).abs() < 1e-6);
    }
}
