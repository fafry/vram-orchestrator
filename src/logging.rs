//! Non-blocking rotating file logger with periodic `sync_data()` for live NTFS visibility.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use tracing_subscriber::fmt::MakeWriter;

pub const DEFAULT_LOG_MAX_BYTES: u64 = 10 * 1024 * 1024; // 10 MiB
pub const DEFAULT_LOG_MAX_ARCHIVES: usize = 3; // .1, .2, .3
pub const DEFAULT_LOG_SYNC_INTERVAL: Duration = Duration::from_secs(2);
const DEFAULT_CHANNEL_CAPACITY: usize = 4096;

enum LogMsg {
    Data(Vec<u8>),
    Flush(mpsc::SyncSender<()>),
    Shutdown,
}

/// Cloneable, non-blocking writer handle safe to pass to `tracing_subscriber`.
///
/// Uses a bounded `sync_channel` with `try_send` so Tokio worker threads never block on disk I/O.
#[derive(Clone)]
pub struct NonBlockingLogWriter {
    tx: SyncSender<LogMsg>,
}

impl NonBlockingLogWriter {
    pub fn write_bytes(&self, buf: &[u8]) {
        if buf.is_empty() {
            return;
        }
        // Drop excess log lines rather than blocking async runtime threads.
        let _ = self.tx.try_send(LogMsg::Data(buf.to_vec()));
    }
}

impl Write for NonBlockingLogWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.write_bytes(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for NonBlockingLogWriter {
    type Writer = NonBlockingLogWriter;

    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

/// Lifecycle guard for the background log writer thread.
/// Flushes and calls `sync_data()` on drop.
pub struct LogWriterGuard {
    tx: SyncSender<LogMsg>,
    handle: Option<JoinHandle<()>>,
}

impl LogWriterGuard {
    /// Forces a synchronous flush + `sync_data()` on the background writer thread.
    pub fn flush(&self) {
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        if self.tx.send(LogMsg::Flush(ack_tx)).is_ok() {
            let _ = ack_rx.recv_timeout(Duration::from_secs(2));
        }
    }
}

impl Drop for LogWriterGuard {
    fn drop(&mut self) {
        let _ = self.tx.send(LogMsg::Shutdown);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn archive_path(base: &Path, idx: usize) -> PathBuf {
    let mut os = base.as_os_str().to_os_string();
    os.push(format!(".{idx}"));
    PathBuf::from(os)
}

fn open_log_file(path: &Path) -> io::Result<(File, u64)> {
    let file = OpenOptions::new().create(true).append(true).open(path)?;
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    Ok((file, len))
}

fn rotate_files(base: &Path, max_archives: usize) -> io::Result<(File, u64)> {
    if max_archives > 0 {
        let oldest = archive_path(base, max_archives);
        if oldest.exists() {
            let _ = fs::remove_file(&oldest);
        }
        for idx in (1..max_archives).rev() {
            let src = archive_path(base, idx);
            if src.exists() {
                let dst = archive_path(base, idx + 1);
                let _ = fs::rename(&src, &dst);
            }
        }
        if base.exists() {
            let first = archive_path(base, 1);
            let _ = fs::rename(base, &first);
        }
    } else if base.exists() {
        let _ = fs::remove_file(base);
    }
    open_log_file(base)
}

/// Spawns the dedicated background rotating log writer thread.
pub fn spawn_rotating_log_writer(
    log_path: &Path,
    max_bytes: u64,
    max_archives: usize,
    sync_interval: Duration,
) -> Result<(NonBlockingLogWriter, LogWriterGuard)> {
    if let Some(parent) = log_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create log directory: {}", parent.display()))?;
        }
    }
    let (mut file, mut current_len) = open_log_file(log_path)
        .with_context(|| format!("failed to open log file: {}", log_path.display()))?;

    let (tx, rx) = mpsc::sync_channel::<LogMsg>(DEFAULT_CHANNEL_CAPACITY);
    let path_owned = log_path.to_path_buf();
    let eff_max = max_bytes.max(1024);
    let eff_sync = sync_interval.max(Duration::from_millis(20));

    let handle = thread::Builder::new()
        .name("vram-orch-log".to_string())
        .spawn(move || {
            let mut dirty = false;
            let mut last_sync = Instant::now();

            let flush_file = |f: &mut File, is_dirty: &mut bool, ts: &mut Instant| {
                if *is_dirty {
                    let _ = f.flush();
                    let _ = f.sync_data();
                    *is_dirty = false;
                    *ts = Instant::now();
                }
            };

            loop {
                let wait = if dirty {
                    eff_sync.saturating_sub(last_sync.elapsed())
                } else {
                    eff_sync
                };
                match rx.recv_timeout(wait) {
                    Ok(LogMsg::Data(bytes)) => {
                        if current_len.saturating_add(bytes.len() as u64) > eff_max
                            && current_len > 0
                        {
                            let _ = file.flush();
                            let _ = file.sync_data();
                            dirty = false;
                            if let Ok((new_file, new_len)) = rotate_files(&path_owned, max_archives)
                            {
                                file = new_file;
                                current_len = new_len;
                            }
                        }
                        if file.write_all(&bytes).is_ok() {
                            current_len = current_len.saturating_add(bytes.len() as u64);
                            dirty = true;
                        }
                        if dirty && last_sync.elapsed() >= eff_sync {
                            flush_file(&mut file, &mut dirty, &mut last_sync);
                        }
                    }
                    Ok(LogMsg::Flush(ack)) => {
                        flush_file(&mut file, &mut dirty, &mut last_sync);
                        let _ = ack.send(());
                    }
                    Ok(LogMsg::Shutdown) => {
                        flush_file(&mut file, &mut dirty, &mut last_sync);
                        break;
                    }
                    Err(RecvTimeoutError::Timeout) => {
                        flush_file(&mut file, &mut dirty, &mut last_sync);
                    }
                    Err(RecvTimeoutError::Disconnected) => {
                        flush_file(&mut file, &mut dirty, &mut last_sync);
                        break;
                    }
                }
            }
        })
        .context("failed to spawn background log writer thread")?;

    Ok((
        NonBlockingLogWriter { tx: tx.clone() },
        LogWriterGuard {
            tx,
            handle: Some(handle),
        },
    ))
}
