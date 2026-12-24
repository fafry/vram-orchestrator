//! Pure-Rust versioned JSON Profile Store (`vram_profiles.json`).
//!
//! Stores winning per-environment [`TunedProfile`] entries and a bounded ring buffer of
//! empirical benchmark history without any C dependencies.

pub mod schema;
pub mod store;

pub use schema::{
    compute_model_fingerprint, infer_vram_tier_from_name, migrate_v0_to_v1, migrate_v1_to_v2,
    total_shard_file_bytes, ProfileKey, ProfileStoreFile, StoredBenchmarkEntry,
    TunedMetricsSummary, TunedProfile, MAX_BENCHMARK_HISTORY, PROFILE_STORE_SCHEMA_VERSION,
};
pub use store::{resolve_profile_store_path, ProfileStore};
