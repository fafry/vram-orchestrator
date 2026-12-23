//! Silent Windows WDDM spillover detector and persistent per-architecture reserve calibration.

use std::collections::BTreeMap;
use std::path::Path;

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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CalibrationStore {
    /// Extra safety margin (MiB) keyed by architecture (`general.architecture`) or `model_id`.
    #[serde(default)]
    pub overrides_mb: BTreeMap<String, u64>,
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
        match std::fs::read_to_string(p)
            .and_then(|s| {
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

    /// Bumps the calibration reserve for `key` by `cfg.calibration_step_mb` (clamped to `max_extra_reserve_mb`)
    /// and returns the new value.
    pub fn bump(&mut self, key: &str, cfg: &WddmGuardConfig) -> u64 {
        let current = self.extra_reserve_mb(key);
        let next = current
            .saturating_add(cfg.calibration_step_mb)
            .min(cfg.max_extra_reserve_mb);
        self.overrides_mb.insert(key.to_string(), next);
        next
    }

    /// Atomically persists calibration JSON via a temporary file + rename. Errors are logged only.
    pub fn save_atomic(&self, path: Option<&Path>) {
        let Some(p) = path else {
            return;
        };
        let tmp = p.with_extension("json.tmp");
        let serialized = match serde_json::to_string_pretty(self) {
            Ok(s) => s,
            Err(e) => {
                warn!(path = %p.display(), error = %e, "failed to serialize VRAM calibration");
                return;
            }
        };
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(e) = std::fs::create_dir_all(parent) {
                    warn!(dir = %parent.display(), error = %e, "failed to create calibration directory");
                    return;
                }
            }
        }
        if let Err(e) = std::fs::write(&tmp, serialized) {
            warn!(tmp = %tmp.display(), error = %e, "failed to write temp calibration file");
            return;
        }
        if let Err(e) = std::fs::rename(&tmp, p) {
            warn!(tmp = %tmp.display(), dst = %p.display(), error = %e, "failed to atomically rename calibration file");
            let _ = std::fs::remove_file(&tmp);
        }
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
}
