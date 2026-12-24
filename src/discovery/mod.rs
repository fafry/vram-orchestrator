pub mod catalog;
pub mod downloader;
pub mod huggingface;
pub mod local;
pub mod types;

pub use catalog::ModelCatalog;
pub use downloader::{
    available_disk_space_bytes, resolve_safe_target_path, sanitize_filename, sanitize_repo_subdir,
    DownloadManager,
};
pub use huggingface::{curated_recommendations, HfClient};
pub use local::{scan_local_dirs, MetadataCache, ScannedModel};
pub use types::{
    compute_fit_verdict, slugify_model_id, CatalogEntry, DiscoveryStatusSummary, DownloadJob,
    DownloadStartRequest, DownloadStatus, DownloadsSnapshot, FitVerdict, HfRepoCard, ModelSource,
    QuantInspection, RecommendedModel, RemoteFileInfo, RemoteQuantInfo, RepoInspectResult,
    ScanSummary,
};
