//! Resumable single-active download manager with path-traversal protection,
//! disk space verification, HTTP `Range` resume, pure-Rust SHA256 verification,
//! immediate cancellation, and automatic `ModelCatalog` rescan on completion.

use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use chrono::Utc;
use futures_util::StreamExt;
use reqwest::header::{
    HeaderValue, AUTHORIZATION, CONTENT_RANGE, ETAG, IF_RANGE, LAST_MODIFIED, RANGE, USER_AGENT,
};
use reqwest::{Client, StatusCode};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use tokio::sync::{mpsc, watch};
use tracing::{info, warn};

use crate::discovery::catalog::ModelCatalog;
use crate::discovery::huggingface::{validate_repo_id, HfClient};
use crate::discovery::types::{DownloadJob, DownloadStatus, DownloadsSnapshot, RemoteFileInfo};
use crate::vram::VramProvider;

const DISK_RESERVE_BYTES: u64 = 2 * 1024 * 1024 * 1024; // 2 GiB safety margin
const MAX_RECENT_JOBS: usize = 30;
const DOWNLOAD_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const DOWNLOAD_READ_TIMEOUT: Duration = Duration::from_secs(60);

/// Callback invoked after a download completes and `ModelCatalog` has rescanned.
pub type OnCompleteHook = Arc<dyn Fn() + Send + Sync>;

/// Sanitizes a single filename segment and rejects any path traversal or unsafe characters.
pub fn sanitize_filename(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("filename must not be empty");
    }
    if trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains(':')
        || trimmed.contains('\0')
    {
        bail!("invalid filename '{trimmed}': path traversal or separator forbidden");
    }
    if trimmed.ends_with('.') || trimmed.ends_with(' ') || trimmed.starts_with('.') {
        bail!("invalid filename '{trimmed}': leading/trailing dot or space forbidden");
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        bail!("invalid filename '{trimmed}': contains unsupported characters");
    }
    let stem_upper = trimmed.split('.').next().unwrap_or("").to_ascii_uppercase();
    const RESERVED: &[&str] = &[
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
        "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    ];
    if RESERVED.contains(&stem_upper.as_str()) {
        bail!("invalid filename '{trimmed}': reserved OS device name");
    }
    Ok(trimmed.to_string())
}

/// Converts a validated `org/repo` identifier into a safe subdirectory path (`<org>/<repo>`).
pub fn sanitize_repo_subdir(repo_id: &str) -> Result<PathBuf> {
    validate_repo_id(repo_id)?;
    let (org, repo) = repo_id
        .trim()
        .split_once('/')
        .context("expected 'org/repo'")?;
    let org_safe = sanitize_filename(org)?;
    let repo_safe = sanitize_filename(repo)?;
    Ok(PathBuf::from(org_safe).join(repo_safe))
}

/// Resolves and verifies that the final destination file stays strictly inside `download_dir`
/// without traversing symlinks or escaping via `..`.
pub fn resolve_safe_target_path(
    download_dir: &Path,
    repo_id: &str,
    raw_filename: &str,
) -> Result<PathBuf> {
    if raw_filename.contains("..")
        || raw_filename.contains('/')
        || raw_filename.contains('\\')
        || raw_filename.contains(':')
        || raw_filename.contains('\0')
    {
        bail!("path traversal rejected for filename '{raw_filename}'");
    }
    let safe_file = sanitize_filename(raw_filename)?;
    let subdir = sanitize_repo_subdir(repo_id)?;

    // Reject symlinks on download_dir itself if it exists.
    if download_dir.exists() {
        let md = fs::symlink_metadata(download_dir)
            .with_context(|| format!("failed stating download_dir '{}'", download_dir.display()))?;
        if md.file_type().is_symlink() {
            bail!(
                "download_dir must not be a symlink: {}",
                download_dir.display()
            );
        }
    } else {
        fs::create_dir_all(download_dir).with_context(|| {
            format!("failed creating download_dir '{}'", download_dir.display())
        })?;
    }

    let canon_root = fs::canonicalize(download_dir).with_context(|| {
        format!(
            "failed canonicalizing download_dir '{}'",
            download_dir.display()
        )
    })?;

    let target_dir = download_dir.join(&subdir);
    // Check existing intermediate components for symlinks before creating directories.
    let mut cursor = download_dir.to_path_buf();
    for comp in subdir.components() {
        cursor.push(comp);
        if cursor.exists() {
            let md = fs::symlink_metadata(&cursor)?;
            if md.file_type().is_symlink() {
                bail!(
                    "refusing to follow symlink inside download_dir: {}",
                    cursor.display()
                );
            }
        }
    }
    fs::create_dir_all(&target_dir)
        .with_context(|| format!("failed creating target dir '{}'", target_dir.display()))?;

    let canon_parent = fs::canonicalize(&target_dir).with_context(|| {
        format!(
            "failed canonicalizing target dir '{}'",
            target_dir.display()
        )
    })?;
    if !canon_parent.starts_with(&canon_root) {
        bail!(
            "resolved target directory '{}' escaped download_dir '{}'",
            canon_parent.display(),
            canon_root.display()
        );
    }

    let dest = canon_parent.join(&safe_file);
    ensure_not_symlink(&dest, "target file")?;
    let part = part_path_for(&dest);
    ensure_not_symlink(&part, ".part file")?;
    Ok(dest)
}

/// Rejects symlinks (without following them) on `path`.
/// Missing paths are allowed and return `Ok(())`.
pub fn ensure_not_symlink(path: &Path, label: &str) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(md) => {
            if md.file_type().is_symlink() {
                bail!("refusing to follow symlink {label} '{}'", path.display());
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("failed stating {label} '{}'", path.display())),
    }
}

/// Returns free disk space (bytes) available to the current user at `dir` (or its nearest
/// existing ancestor directory).
pub fn available_disk_space_bytes(dir: &Path) -> Result<u64> {
    let mut probe = dir;
    while !probe.exists() {
        match probe.parent() {
            Some(p) if p != probe => probe = p,
            _ => break,
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

        let wide: Vec<u16> = probe
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let mut free_available = 0u64;
        let mut total_bytes = 0u64;
        let mut total_free = 0u64;
        // SAFETY: `wide` is NUL-terminated UTF-16 and output pointers are valid stack locals.
        let ok = unsafe {
            GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut free_available,
                &mut total_bytes,
                &mut total_free,
            )
        };
        if ok == 0 {
            bail!(
                "GetDiskFreeSpaceExW failed for '{}': {}",
                probe.display(),
                std::io::Error::last_os_error()
            );
        }
        Ok(free_available)
    }
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let c_path = CString::new(probe.as_os_str().as_bytes())
            .context("invalid path containing NUL byte")?;
        let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
        // SAFETY: `c_path` is valid NUL-terminated bytes and `stat` is writable.
        let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) };
        if rc != 0 {
            bail!(
                "statvfs failed for '{}': {}",
                probe.display(),
                std::io::Error::last_os_error()
            );
        }
        let avail = (stat.f_bavail as u64).saturating_mul(stat.f_frsize as u64);
        Ok(avail)
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = probe;
        bail!("disk space check unsupported on this platform");
    }
}

struct JobEntry {
    job: DownloadJob,
    cancel_tx: watch::Sender<bool>,
    cleanup_on_cancel: bool,
    verified_override_root: Option<PathBuf>,
}

struct ManagerInner {
    jobs: HashMap<String, JobEntry>,
    order: VecDeque<String>,
    next_seq: u64,
}

/// Resumable download queue ensuring at most 1 active download runs at a time.
#[derive(Clone)]
pub struct DownloadManager {
    inner: Arc<Mutex<ManagerInner>>,
    tx: mpsc::UnboundedSender<String>,
    rx: Arc<Mutex<Option<mpsc::UnboundedReceiver<String>>>>,
    worker_started: Arc<AtomicBool>,
    on_complete: Option<OnCompleteHook>,
    hf: HfClient,
    catalog: ModelCatalog,
    vram: Arc<dyn VramProvider>,
    verify_sha256: bool,
    download_dir: Option<PathBuf>,
    http: Client,
    resume_validators: Arc<Mutex<HashMap<PathBuf, String>>>,
}

impl DownloadManager {
    pub fn new(
        hf: HfClient,
        catalog: ModelCatalog,
        vram: Arc<dyn VramProvider>,
        on_complete: Option<OnCompleteHook>,
    ) -> Result<Self> {
        let cfg = catalog.discovery_config().clone();
        let http = Client::builder()
            .connect_timeout(DOWNLOAD_CONNECT_TIMEOUT)
            .read_timeout(DOWNLOAD_READ_TIMEOUT)
            .build()
            .context("failed to build download HTTP client")?;
        let inner = Arc::new(Mutex::new(ManagerInner {
            jobs: HashMap::new(),
            order: VecDeque::new(),
            next_seq: 1,
        }));
        let (tx, rx) = mpsc::unbounded_channel::<String>();
        let manager = Self {
            inner: Arc::clone(&inner),
            tx,
            rx: Arc::new(Mutex::new(Some(rx))),
            worker_started: Arc::new(AtomicBool::new(false)),
            on_complete,
            hf,
            catalog,
            vram,
            verify_sha256: cfg.verify_sha256,
            download_dir: cfg.effective_download_dir(),
            http,
            resume_validators: Arc::new(Mutex::new(HashMap::new())),
        };
        manager.ensure_worker_started();
        Ok(manager)
    }

    fn ensure_worker_started(&self) {
        if self.worker_started.load(Ordering::Acquire) {
            return;
        }
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let maybe_rx = self.rx.lock().ok().and_then(|mut g| g.take());
        let Some(mut rx) = maybe_rx else {
            return;
        };
        self.worker_started.store(true, Ordering::Release);
        let worker_mgr = self.clone();
        handle.spawn(async move {
            while let Some(job_id) = rx.recv().await {
                let completed = worker_mgr.run_job(&job_id).await;
                if completed {
                    if let Err(e) = worker_mgr
                        .catalog
                        .rescan_async(Arc::clone(&worker_mgr.vram))
                        .await
                    {
                        warn!(error = %e, "post-download catalog rescan failed");
                    }
                    if let Some(hook) = &worker_mgr.on_complete {
                        hook();
                    }
                }
            }
        });
    }

    pub fn download_dir(&self) -> Option<&Path> {
        self.download_dir.as_deref()
    }

    pub fn active_count(&self) -> usize {
        self.inner
            .lock()
            .map(|g| g.jobs.values().filter(|e| e.job.status.is_active()).count())
            .unwrap_or(0)
    }

    pub async fn snapshot(&self) -> DownloadsSnapshot {
        let jobs: Vec<DownloadJob> = self
            .inner
            .lock()
            .map(|g| {
                g.order
                    .iter()
                    .rev()
                    .filter_map(|id| g.jobs.get(id).map(|e| e.job.clone()))
                    .collect()
            })
            .unwrap_or_default();
        let active_count = jobs.iter().filter(|j| j.status.is_active()).count();
        let dl_dir = self.download_dir.clone();
        let free_disk_bytes = match dl_dir.clone() {
            Some(dir) => tokio::task::spawn_blocking(move || available_disk_space_bytes(&dir).ok())
                .await
                .ok()
                .flatten(),
            None => None,
        };
        DownloadsSnapshot {
            download_dir: dl_dir,
            download_dir_configured: self.download_dir.is_some(),
            free_disk_bytes,
            active_count,
            jobs,
        }
    }

    pub fn get_job(&self, id: &str) -> Option<DownloadJob> {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.jobs.get(id).map(|e| e.job.clone()))
    }

    /// Validates paths and enqueues a download job into the sequential worker queue.
    pub fn enqueue(
        &self,
        repo_id: String,
        quant_name: String,
        files: Vec<RemoteFileInfo>,
        include_mmproj: bool,
        override_download_dir: Option<PathBuf>,
    ) -> Result<DownloadJob> {
        validate_repo_id(&repo_id)?;
        if files.is_empty() {
            bail!("cannot enqueue empty download file list");
        }
        let root_dir = override_download_dir
            .clone()
            .or_else(|| self.download_dir.clone())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "download_dir is not configured; set [discovery] download_dir or scan_dirs in config.toml"
                )
            })?;

        // Validate every single filename up front against path traversal before queuing.
        for f in &files {
            if f.path.contains("..") || f.path.contains('\\') || f.path.contains('\0') {
                bail!("path traversal rejected in remote file path '{}'", f.path);
            }
            let _ = sanitize_filename(&f.filename)?;
        }
        let subdir = sanitize_repo_subdir(&repo_id)?;
        let target_dir = root_dir.join(&subdir);
        let total_bytes = files
            .iter()
            .fold(0u64, |acc, f| acc.saturating_add(f.size_bytes));

        let (cancel_tx, _cancel_rx) = watch::channel(false);
        let job = {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| anyhow::anyhow!("download manager lock poisoned"))?;
            let id = format!("dl-{}", g.next_seq);
            g.next_seq += 1;
            let job = DownloadJob {
                id: id.clone(),
                repo_id,
                quant_name,
                include_mmproj,
                files,
                target_dir,
                status: DownloadStatus::Queued,
                downloaded_bytes: 0,
                total_bytes,
                speed_bytes_per_sec: 0,
                eta_sec: None,
                current_file: None,
                created_at_utc: Utc::now().to_rfc3339(),
                finished_at_utc: None,
            };
            g.order.push_back(id.clone());
            g.jobs.insert(
                id,
                JobEntry {
                    job: job.clone(),
                    cancel_tx,
                    cleanup_on_cancel: false,
                    verified_override_root: Some(root_dir),
                },
            );
            while g.order.len() > MAX_RECENT_JOBS {
                if let Some(old_id) = g.order.front().cloned() {
                    if g.jobs
                        .get(&old_id)
                        .is_some_and(|e| !e.job.status.is_active())
                    {
                        g.order.pop_front();
                        g.jobs.remove(&old_id);
                        continue;
                    }
                }
                break;
            }
            job
        };

        self.ensure_worker_started();
        self.tx
            .send(job.id.clone())
            .context("download worker channel closed")?;
        Ok(job)
    }

    /// Cancels a queued or active download job immediately.
    /// When `cleanup` is `true`, removes any `.part` file for the job.
    pub fn cancel(&self, id: &str, cleanup: bool) -> Result<DownloadJob> {
        let mut g = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("download manager lock poisoned"))?;
        let Some(entry) = g.jobs.get_mut(id) else {
            bail!("download job '{id}' not found");
        };
        entry.cleanup_on_cancel = cleanup;
        if entry.job.status == DownloadStatus::Queued {
            entry.job.status = DownloadStatus::Cancelled;
            entry.job.speed_bytes_per_sec = 0;
            entry.job.eta_sec = None;
            entry.job.finished_at_utc = Some(Utc::now().to_rfc3339());
        }
        let _ = entry.cancel_tx.send(true);
        Ok(entry.job.clone())
    }

    async fn run_job(&self, job_id: &str) -> bool {
        let (repo_id, files, root_dir, cancel_rx) = {
            let mut g = match self.inner.lock() {
                Ok(g) => g,
                Err(_) => return false,
            };
            let Some(entry) = g.jobs.get_mut(job_id) else {
                return false;
            };
            if entry.job.status != DownloadStatus::Queued || *entry.cancel_tx.borrow() {
                return false;
            }
            entry.job.status = DownloadStatus::Downloading;
            let root = entry
                .verified_override_root
                .clone()
                .or_else(|| self.download_dir.clone());
            (
                entry.job.repo_id.clone(),
                entry.job.files.clone(),
                root,
                entry.cancel_tx.subscribe(),
            )
        };

        let Some(root_dir) = root_dir else {
            self.fail_job(job_id, "download_dir is not configured".to_string());
            return false;
        };

        let res = self
            .execute_files(job_id, &repo_id, &files, &root_dir, cancel_rx)
            .await;

        match res {
            Ok(()) => {
                if let Ok(mut g) = self.inner.lock() {
                    if let Some(e) = g.jobs.get_mut(job_id) {
                        e.job.status = DownloadStatus::Completed;
                        e.job.downloaded_bytes = e.job.total_bytes;
                        e.job.speed_bytes_per_sec = 0;
                        e.job.eta_sec = Some(0);
                        e.job.current_file = None;
                        e.job.finished_at_utc = Some(Utc::now().to_rfc3339());
                    }
                }
                info!(job = %job_id, repo = %repo_id, "download completed");
                true
            }
            Err(JobAbort::Cancelled) => {
                let cleanup = self
                    .inner
                    .lock()
                    .ok()
                    .and_then(|g| g.jobs.get(job_id).map(|e| e.cleanup_on_cancel))
                    .unwrap_or(false);
                if cleanup {
                    let root = root_dir.clone();
                    let rid = repo_id.clone();
                    let fs_list = files.clone();
                    let _ = tokio::task::spawn_blocking(move || {
                        for f in &fs_list {
                            if let Ok(dest) = resolve_safe_target_path(&root, &rid, &f.filename) {
                                let part = part_path_for(&dest);
                                let _ = fs::remove_file(part);
                            }
                        }
                    })
                    .await;
                }
                if let Ok(mut g) = self.inner.lock() {
                    if let Some(e) = g.jobs.get_mut(job_id) {
                        e.job.status = DownloadStatus::Cancelled;
                        e.job.speed_bytes_per_sec = 0;
                        e.job.eta_sec = None;
                        e.job.finished_at_utc = Some(Utc::now().to_rfc3339());
                    }
                }
                info!(job = %job_id, cleanup, "download cancelled");
                false
            }
            Err(JobAbort::Failed(msg)) => {
                self.fail_job(job_id, msg);
                false
            }
        }
    }

    fn fail_job(&self, job_id: &str, msg: String) {
        warn!(job = %job_id, error = %msg, "download failed");
        if let Ok(mut g) = self.inner.lock() {
            if let Some(e) = g.jobs.get_mut(job_id) {
                e.job.status = DownloadStatus::Failed(msg);
                e.job.speed_bytes_per_sec = 0;
                e.job.eta_sec = None;
                e.job.finished_at_utc = Some(Utc::now().to_rfc3339());
            }
        }
    }

    async fn execute_files(
        &self,
        job_id: &str,
        repo_id: &str,
        files: &[RemoteFileInfo],
        root_dir: &Path,
        mut cancel_rx: watch::Receiver<bool>,
    ) -> std::result::Result<(), JobAbort> {
        // 1. Resolve all paths safely and compute remaining bytes + check disk space.
        let root_clone = root_dir.to_path_buf();
        let repo_clone = repo_id.to_string();
        let files_clone = files.to_vec();
        let (dest_paths, existing_total, remaining_bytes, free_bytes) =
            tokio::task::spawn_blocking(move || -> Result<_> {
                let mut paths = Vec::with_capacity(files_clone.len());
                let mut existing_total = 0u64;
                let mut remaining = 0u64;
                for f in &files_clone {
                    let dest = resolve_safe_target_path(&root_clone, &repo_clone, &f.filename)?;
                    let have = match fs::symlink_metadata(&dest) {
                        Ok(md) if md.file_type().is_symlink() => {
                            bail!(
                                "refusing to follow symlink target file '{}'",
                                dest.display()
                            );
                        }
                        Ok(md) if md.file_type().is_file() => md.len(),
                        _ => {
                            let part = part_path_for(&dest);
                            match fs::symlink_metadata(&part) {
                                Ok(pmd) if pmd.file_type().is_symlink() => {
                                    bail!(
                                        "refusing to follow symlink .part file '{}'",
                                        part.display()
                                    );
                                }
                                Ok(pmd) if pmd.file_type().is_file() => pmd.len().min(f.size_bytes),
                                _ => 0,
                            }
                        }
                    };
                    existing_total = existing_total.saturating_add(have.min(f.size_bytes));
                    remaining = remaining.saturating_add(f.size_bytes.saturating_sub(have));
                    paths.push(dest);
                }
                let free = available_disk_space_bytes(&root_clone)?;
                Ok((paths, existing_total, remaining, free))
            })
            .await
            .map_err(|e| JobAbort::Failed(format!("disk check panicked: {e}")))?
            .map_err(|e| JobAbort::Failed(format!("{e:#}")))?;

        let needed = remaining_bytes.saturating_add(DISK_RESERVE_BYTES);
        if free_bytes < needed {
            return Err(JobAbort::Failed(format!(
                "insufficient disk space: {:.2} GiB free, need {:.2} GiB (download + 2 GiB reserve)",
                free_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                needed as f64 / (1024.0 * 1024.0 * 1024.0)
            )));
        }

        let mut cumulative_done = 0u64;
        let job_started = Instant::now();
        let initial_existing = existing_total;
        let total_job_bytes = files
            .iter()
            .fold(0u64, |acc, f| acc.saturating_add(f.size_bytes));

        for (file_info, dest) in files.iter().zip(dest_paths) {
            if *cancel_rx.borrow() {
                return Err(JobAbort::Cancelled);
            }
            if file_info.size_bytes == 0 {
                return Err(JobAbort::Failed(format!(
                    "refusing to download '{}' with zero expected size",
                    file_info.filename
                )));
            }

            self.update_progress(
                job_id,
                DownloadStatus::Downloading,
                cumulative_done,
                0,
                None,
                Some(file_info.filename.clone()),
            );

            // Check existing completed destination file; reject symlinks and re-verify SHA-256 when enabled.
            if let Err(e) = ensure_not_symlink(&dest, "target file") {
                return Err(JobAbort::Failed(format!("{e:#}")));
            }
            let size_matches = fs::symlink_metadata(&dest)
                .map(|m| m.file_type().is_file() && m.len() == file_info.size_bytes)
                .unwrap_or(false);
            if size_matches {
                let mut valid = true;
                if self.verify_sha256 {
                    if let Some(expected_oid) = file_info.sha256_oid.clone() {
                        self.update_progress(
                            job_id,
                            DownloadStatus::Verifying,
                            cumulative_done.saturating_add(file_info.size_bytes),
                            0,
                            None,
                            Some(file_info.filename.clone()),
                        );
                        let dest_for_hash = dest.clone();
                        let actual_hex =
                            tokio::task::spawn_blocking(move || compute_sha256_hex(&dest_for_hash))
                                .await
                                .map_err(|e| {
                                    JobAbort::Failed(format!("SHA256 task panicked: {e}"))
                                })?
                                .map_err(|e| JobAbort::Failed(format!("SHA256 read error: {e}")))?;
                        if !actual_hex.eq_ignore_ascii_case(&expected_oid) {
                            warn!(
                                file = %file_info.filename,
                                expected = %expected_oid,
                                actual = %actual_hex,
                                "existing file failed SHA256 verification; re-downloading"
                            );
                            let _ = fs::remove_file(&dest);
                            valid = false;
                        }
                    } else {
                        warn!(
                            file = %file_info.filename,
                            "verify_sha256 is enabled, but remote file metadata has no sha256_oid"
                        );
                    }
                }
                if valid {
                    cumulative_done = cumulative_done.saturating_add(file_info.size_bytes);
                    continue;
                }
            }

            let part = part_path_for(&dest);
            if let Err(e) = ensure_not_symlink(&part, ".part file") {
                return Err(JobAbort::Failed(format!("{e:#}")));
            }
            let mut existing = match fs::symlink_metadata(&part) {
                Ok(md) if md.file_type().is_file() => md.len(),
                _ => 0,
            };

            if existing > file_info.size_bytes {
                let _ = fs::remove_file(&part);
                existing = 0;
            }

            if existing < file_info.size_bytes {
                let url = self.hf.file_download_url(repo_id, &file_info.path);
                let mut restarted_from_zero = false;

                loop {
                    let mut req = self.http.get(&url).header(
                        USER_AGENT,
                        concat!("vram-orchestrator/", env!("CARGO_PKG_VERSION")),
                    );
                    if let Some(tok) = self.hf.resolve_token() {
                        if let Ok(mut hv) = HeaderValue::from_str(&format!("Bearer {tok}")) {
                            hv.set_sensitive(true);
                            req = req.header(AUTHORIZATION, hv);
                        }
                    }
                    if existing > 0 {
                        req = req.header(RANGE, format!("bytes={existing}-"));
                        if let Some(val) = self
                            .resume_validators
                            .lock()
                            .ok()
                            .and_then(|m| m.get(&part).cloned())
                        {
                            req = req.header(IF_RANGE, val);
                        }
                    }

                    let resp = tokio::select! {
                        biased;
                        _ = wait_cancel(&mut cancel_rx) => return Err(JobAbort::Cancelled),
                        r = req.send() => r.map_err(|e| JobAbort::Failed(format!("download request failed for '{}': {e}", file_info.filename)))?,
                    };

                    let status = resp.status();
                    if status == StatusCode::RANGE_NOT_SATISFIABLE
                        && existing > 0
                        && !restarted_from_zero
                    {
                        warn!(
                            file = %file_info.filename,
                            existing,
                            "server returned 416 Range Not Satisfiable; removing .part and restarting from byte 0"
                        );
                        let _ = fs::remove_file(&part);
                        existing = 0;
                        restarted_from_zero = true;
                        continue;
                    }

                    let mut file_offset = existing;
                    if status == StatusCode::PARTIAL_CONTENT {
                        let cr_ok = resp
                            .headers()
                            .get(CONTENT_RANGE)
                            .and_then(|v| v.to_str().ok())
                            .and_then(parse_content_range_start)
                            .is_some_and(|start| start == existing);
                        if !cr_ok {
                            if !restarted_from_zero {
                                warn!(
                                    file = %file_info.filename,
                                    expected_offset = existing,
                                    "invalid or mismatched Content-Range on 206 response; restarting from byte 0"
                                );
                                let _ = fs::remove_file(&part);
                                existing = 0;
                                restarted_from_zero = true;
                                continue;
                            }
                            return Err(JobAbort::Failed(format!(
                                "invalid Content-Range header on 206 response for '{}'",
                                file_info.filename
                            )));
                        }
                    } else if status == StatusCode::OK {
                        // Server ignored Range or fresh download; write from byte 0.
                        file_offset = 0;
                    } else {
                        return Err(JobAbort::Failed(format!(
                            "server returned HTTP {} for '{}'",
                            status.as_u16(),
                            file_info.filename
                        )));
                    }

                    // Store ETag or Last-Modified validator for future If-Range resume requests.
                    let validator = resp
                        .headers()
                        .get(ETAG)
                        .or_else(|| resp.headers().get(LAST_MODIFIED))
                        .and_then(|v| v.to_str().ok())
                        .map(String::from);
                    if let Some(v) = validator {
                        if let Ok(mut map) = self.resume_validators.lock() {
                            map.insert(part.clone(), v);
                        }
                    }

                    let mut out = if file_offset > 0 {
                        tokio::fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(&part)
                            .await
                    } else {
                        tokio::fs::File::create(&part).await
                    }
                    .map_err(|e| {
                        JobAbort::Failed(format!("failed opening '{}': {e}", part.display()))
                    })?;

                    let mut file_done = file_offset;
                    let mut last_tick = Instant::now();
                    let mut stream = resp.bytes_stream();

                    loop {
                        let next_chunk = tokio::select! {
                            biased;
                            _ = wait_cancel(&mut cancel_rx) => {
                                let _ = out.flush().await;
                                return Err(JobAbort::Cancelled);
                            }
                            item = stream.next() => item,
                        };
                        let Some(chunk_res) = next_chunk else {
                            break;
                        };
                        let chunk = chunk_res.map_err(|e| {
                            JobAbort::Failed(format!(
                                "stream error for '{}': {e}",
                                file_info.filename
                            ))
                        })?;
                        let next_total = file_done.saturating_add(chunk.len() as u64);
                        if next_total > file_info.size_bytes {
                            drop(out);
                            let _ = fs::remove_file(&part);
                            return Err(JobAbort::Failed(format!(
                                "server exceeded expected size for '{}': > {} bytes",
                                file_info.filename, file_info.size_bytes
                            )));
                        }
                        out.write_all(&chunk).await.map_err(|e| {
                            JobAbort::Failed(format!(
                                "disk write failed for '{}': {e}",
                                part.display()
                            ))
                        })?;
                        file_done = next_total;

                        if last_tick.elapsed() >= Duration::from_millis(200) {
                            let total_done = cumulative_done.saturating_add(file_done);
                            let downloaded_this_run = total_done.saturating_sub(initial_existing);
                            let elapsed_s = job_started.elapsed().as_secs_f64().max(0.05);
                            let speed = (downloaded_this_run as f64 / elapsed_s) as u64;
                            let eta = (speed > 0).then(|| {
                                total_job_bytes
                                    .saturating_sub(total_done)
                                    .saturating_div(speed)
                            });
                            self.update_progress(
                                job_id,
                                DownloadStatus::Downloading,
                                total_done,
                                speed,
                                eta,
                                Some(file_info.filename.clone()),
                            );
                            last_tick = Instant::now();
                        }
                    }
                    out.flush().await.map_err(|e| {
                        JobAbort::Failed(format!("failed flushing '{}': {e}", part.display()))
                    })?;
                    drop(out);

                    if file_done != file_info.size_bytes {
                        return Err(JobAbort::Failed(format!(
                            "incomplete download for '{}': received {} of {} bytes",
                            file_info.filename, file_done, file_info.size_bytes
                        )));
                    }
                    break;
                }
            }

            if *cancel_rx.borrow() {
                return Err(JobAbort::Cancelled);
            }

            // SHA256 verification (when enabled and LFS oid provided).
            if self.verify_sha256 {
                if let Some(expected_oid) = file_info.sha256_oid.clone() {
                    self.update_progress(
                        job_id,
                        DownloadStatus::Verifying,
                        cumulative_done.saturating_add(file_info.size_bytes),
                        0,
                        None,
                        Some(file_info.filename.clone()),
                    );
                    let part_for_hash = part.clone();
                    let actual_hex =
                        tokio::task::spawn_blocking(move || compute_sha256_hex(&part_for_hash))
                            .await
                            .map_err(|e| JobAbort::Failed(format!("SHA256 task panicked: {e}")))?
                            .map_err(|e| JobAbort::Failed(format!("SHA256 read error: {e}")))?;
                    if !actual_hex.eq_ignore_ascii_case(&expected_oid) {
                        let _ = fs::remove_file(&part);
                        return Err(JobAbort::Failed(format!(
                            "SHA256 mismatch for '{}': expected {expected_oid}, got {actual_hex}",
                            file_info.filename
                        )));
                    }
                } else {
                    warn!(
                        file = %file_info.filename,
                        "verify_sha256 is enabled, but remote file metadata has no sha256_oid; skipping digest verification"
                    );
                }
            }

            if let Ok(mut map) = self.resume_validators.lock() {
                map.remove(&part);
            }

            // Atomic rename `.part` -> `.gguf`.
            let part_mv = part.clone();
            let dest_mv = dest.clone();
            tokio::task::spawn_blocking(move || fs::rename(&part_mv, &dest_mv))
                .await
                .map_err(|e| JobAbort::Failed(format!("rename task panicked: {e}")))?
                .map_err(|e| {
                    JobAbort::Failed(format!(
                        "failed renaming '{}' -> '{}': {e}",
                        part.display(),
                        dest.display()
                    ))
                })?;

            cumulative_done = cumulative_done.saturating_add(file_info.size_bytes);
        }

        Ok(())
    }

    fn update_progress(
        &self,
        job_id: &str,
        status: DownloadStatus,
        downloaded_bytes: u64,
        speed_bytes_per_sec: u64,
        eta_sec: Option<u64>,
        current_file: Option<String>,
    ) {
        if let Ok(mut g) = self.inner.lock() {
            if let Some(e) = g.jobs.get_mut(job_id) {
                if !matches!(e.job.status, DownloadStatus::Cancelled) {
                    e.job.status = status;
                }
                e.job.downloaded_bytes = downloaded_bytes;
                e.job.speed_bytes_per_sec = speed_bytes_per_sec;
                e.job.eta_sec = eta_sec;
                e.job.current_file = current_file;
            }
        }
    }
}

enum JobAbort {
    Cancelled,
    Failed(String),
}

fn parse_content_range_start(header: &str) -> Option<u64> {
    let rest = header.trim().strip_prefix("bytes ")?;
    let range_part = rest.split('/').next()?;
    let (start_str, _end_str) = range_part.split_once('-')?;
    start_str.trim().parse::<u64>().ok()
}

fn part_path_for(dest: &Path) -> PathBuf {
    let mut os = dest.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

fn compute_sha256_hex(path: &Path) -> Result<String> {
    let mut file = File::open(path)
        .with_context(|| format!("failed opening '{}' for SHA256", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

async fn wait_cancel(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    loop {
        if rx.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
        if *rx.borrow() {
            return;
        }
    }
}
