//! Native Windows system tray icon (`#[cfg(windows)]`) built directly on `windows-sys`
//! (`Shell_NotifyIconW`, `CreatePopupMenu`, `CreateIcon`, `ShellExecuteW`) with procedural
//! 32x32 RGBA status icons, zero external DLLs, and zero `.ico`/`.png` assets.
//! On non-Windows platforms this module exposes a clean no-op stub.

use std::cell::{BorrowMutError, RefCell};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use tokio::sync::watch;

use crate::supervisor::{AdminStatus, GameLockMode, RuntimePhase, Supervisor};

pub const ICON_SIZE: u32 = 32;
pub const MAX_TOOLTIP_UTF16: usize = 127;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayVisualState {
    Idle,
    Loading,
    Unloading,
    Optimizing,
    Ready,
    Locked,
    Warning,
}

impl TrayVisualState {
    pub fn from_status(status: &AdminStatus) -> Self {
        if status.game_lock.locked {
            return Self::Locked;
        }
        if status.wddm_guard.spillover_suspected_on_current {
            return Self::Warning;
        }
        if status
            .active_model
            .as_ref()
            .is_some_and(|m| m.yield_pending)
        {
            return Self::Warning;
        }
        match status.state {
            RuntimePhase::Loading => Self::Loading,
            RuntimePhase::Unloading => Self::Unloading,
            RuntimePhase::Optimizing => Self::Optimizing,
            RuntimePhase::Ready => Self::Ready,
            RuntimePhase::Idle => {
                if status.auto_yield.last_triggered_at.is_some()
                    && (status.auto_yield.triggering_process.is_some()
                        || status.game_lock.cooldown_remaining_sec.is_some())
                {
                    Self::Warning
                } else {
                    Self::Idle
                }
            }
        }
    }

    pub const fn fill_rgba(self) -> [u8; 4] {
        match self {
            Self::Idle => [120, 130, 145, 255],      // Slate gray
            Self::Loading => [245, 180, 35, 255],    // Amber / yellow
            Self::Unloading => [56, 189, 248, 255],  // Sky blue
            Self::Optimizing => [217, 70, 239, 255], // Fuchsia / amber-violet
            Self::Ready => [16, 185, 129, 255],      // Emerald green
            Self::Locked => [147, 51, 234, 255],     // Purple (Game Lock)
            Self::Warning => [249, 115, 22, 255],    // Orange (Auto-Yield / WDDM)
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Loading => "Loading",
            Self::Unloading => "Unloading",
            Self::Optimizing => "Optimizing",
            Self::Ready => "Ready",
            Self::Locked => "Locked",
            Self::Warning => "Warning",
        }
    }
}

/// Renders an anti-aliased 32x32 RGBA circular status indicator with a crisp dark border.
pub fn render_tray_icon_rgba(state: TrayVisualState) -> Vec<u8> {
    let size = ICON_SIZE as usize;
    let mut rgba = vec![0u8; size * size * 4];
    let fill = state.fill_rgba();
    let border = [22u8, 26u8, 34u8];
    let highlight = [
        fill[0].saturating_add(48),
        fill[1].saturating_add(48),
        fill[2].saturating_add(48),
    ];

    let center = (ICON_SIZE as f32 - 1.0) * 0.5;
    let outer_r = 13.5f32;
    let inner_r = 10.6f32;

    for y in 0..size {
        for x in 0..size {
            let dx = x as f32 - center;
            let dy = y as f32 - center;
            let dist = (dx * dx + dy * dy).sqrt();

            // Outer alpha coverage (anti-aliased edge ~1px).
            let outer_cov = (outer_r + 0.6 - dist).clamp(0.0, 1.0);
            if outer_cov <= 0.0 {
                continue;
            }

            // Inner fill coverage.
            let inner_cov = (inner_r + 0.5 - dist).clamp(0.0, 1.0);

            // Subtle upper-left specular highlight inside the indicator dot.
            let hdx = x as f32 - (center - 3.2);
            let hdy = y as f32 - (center - 3.4);
            let hdist = (hdx * hdx + hdy * hdy).sqrt();
            let spec = (1.0 - (hdist / 6.0)).clamp(0.0, 1.0) * 0.45 * inner_cov;

            let r_f = border[0] as f32 * (1.0 - inner_cov)
                + (fill[0] as f32 * (1.0 - spec) + highlight[0] as f32 * spec) * inner_cov;
            let g_f = border[1] as f32 * (1.0 - inner_cov)
                + (fill[1] as f32 * (1.0 - spec) + highlight[1] as f32 * spec) * inner_cov;
            let b_f = border[2] as f32 * (1.0 - inner_cov)
                + (fill[2] as f32 * (1.0 - spec) + highlight[2] as f32 * spec) * inner_cov;

            let idx = (y * size + x) * 4;
            rgba[idx] = r_f.round().clamp(0.0, 255.0) as u8;
            rgba[idx + 1] = g_f.round().clamp(0.0, 255.0) as u8;
            rgba[idx + 2] = b_f.round().clamp(0.0, 255.0) as u8;
            rgba[idx + 3] = (outer_cov * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    rgba
}

/// Formats a compact Windows tooltip guaranteed to fit within 127 UTF-16 code units.
pub fn format_tooltip(status: &AdminStatus) -> String {
    let head = if status.game_lock.locked {
        let mode = match status.game_lock.mode {
            GameLockMode::Auto => "auto",
            GameLockMode::Manual => "manual",
            GameLockMode::None => "unknown",
        };
        if status.game_lock.reasons.is_empty() {
            format!("Locked ({mode})")
        } else {
            format!("Locked ({mode}): {}", status.game_lock.reasons.join(", "))
        }
    } else {
        match (&status.state, &status.active_model) {
            (RuntimePhase::Loading, _) => "Loading...".to_string(),
            (RuntimePhase::Unloading, Some(m)) => format!("Unloading {}", m.id),
            (RuntimePhase::Unloading, None) => "Unloading...".to_string(),
            (RuntimePhase::Optimizing, _) => match status.optimization.as_ref() {
                Some(opt) => format!(
                    "Optimizing {} ({}/{})",
                    opt.model, opt.completed_trials, opt.total_planned_trials
                ),
                None => "Optimizing...".to_string(),
            },
            (RuntimePhase::Ready, Some(m)) => {
                if status.wddm_guard.spillover_suspected_on_current {
                    format!("Ready {} [WDDM!]", m.id)
                } else if m.yield_pending {
                    format!("Yielding {}", m.id)
                } else {
                    format!("Ready {}", m.id)
                }
            }
            (RuntimePhase::Ready, None) => "Ready".to_string(),
            (RuntimePhase::Idle, _) => "Idle".to_string(),
        }
    };

    let vram_part = status.gpu.as_ref().map(|g| {
        format!(
            "VRAM: {:.1}/{:.1} GB",
            g.free_mb / 1024.0,
            g.total_mb / 1024.0
        )
    });

    let yield_part = if !status.game_lock.locked && status.state == RuntimePhase::Idle {
        status
            .auto_yield
            .triggering_process
            .as_deref()
            .map(|p| format!("Yield: {p}"))
    } else {
        None
    };

    let mut parts = vec![head];
    if status.active_preset != "default" {
        let preset_label = status
            .available_presets
            .iter()
            .find(|p| p.id == status.active_preset)
            .map(|p| p.label.as_str())
            .unwrap_or(status.active_preset.as_str());
        parts.push(preset_label.to_string());
    }
    if !status.game_lock.locked
        && status.state == RuntimePhase::Ready
        && status.active_model.is_some()
    {
        if let Some(tps) = status.telemetry.last_gen_tok_s {
            if tps.is_finite() && tps > 0.0 {
                parts.push(format!("{tps:.1} tok/s"));
            }
        }
    }
    if let Some(cd) = status.game_lock.cooldown_remaining_sec {
        parts.push(format!("cooldown: {cd}s"));
    }
    if let Some(v) = vram_part {
        parts.push(v);
    }
    if let Some(y) = yield_part {
        parts.push(y);
    }
    truncate_utf16(&parts.join(" | "), MAX_TOOLTIP_UTF16)
}

/// Formats the disabled status header menu lines from live `AdminStatus`.
pub fn format_menu_headers(status: &AdminStatus) -> (String, String) {
    let line1 = if status.game_lock.locked {
        let mode = match status.game_lock.mode {
            GameLockMode::Auto => "auto",
            GameLockMode::Manual => "manual",
            GameLockMode::None => "unknown",
        };
        if status.game_lock.reasons.is_empty() {
            format!("Status: Locked ({mode})")
        } else {
            format!(
                "Status: Locked ({mode}) — {}",
                status.game_lock.reasons.join(", ")
            )
        }
    } else {
        match &status.active_model {
            Some(m) => {
                let phase = match status.state {
                    RuntimePhase::Loading => "Loading",
                    RuntimePhase::Unloading => "Unloading",
                    RuntimePhase::Optimizing => "Optimizing",
                    RuntimePhase::Ready => "Ready",
                    RuntimePhase::Idle => "Idle",
                };
                format!("Status: {phase} — {}", m.id)
            }
            None => match status.state {
                RuntimePhase::Loading => "Status: Loading...".to_string(),
                RuntimePhase::Unloading => "Status: Unloading...".to_string(),
                RuntimePhase::Optimizing => match status.optimization.as_ref() {
                    Some(opt) => format!("Status: Optimizing — {}", opt.model),
                    None => "Status: Optimizing...".to_string(),
                },
                _ => "Status: Idle".to_string(),
            },
        }
    };
    let reqs = status
        .active_model
        .as_ref()
        .map(|m| m.active_requests)
        .unwrap_or(0);
    let line2 = match &status.gpu {
        Some(g) => format!(
            "VRAM: {:.1} / {:.1} GB used ({reqs} req)",
            g.used_mb / 1024.0,
            g.total_mb / 1024.0
        ),
        None => format!("VRAM: unavailable ({reqs} req)"),
    };
    (line1, line2)
}

/// Resolves the path opened by the "Open Logs" menu action.
pub fn resolve_logs_target(
    log_file: Option<&Path>,
    exe_dir: Option<&Path>,
    config_dir: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(p) = log_file {
        return Some(p.to_path_buf());
    }
    if let Some(dir) = exe_dir {
        let logs = dir.join("logs");
        if logs.is_dir() {
            return Some(logs);
        }
    }
    config_dir
        .map(Path::to_path_buf)
        .or_else(|| exe_dir.map(Path::to_path_buf))
}

fn truncate_utf16(s: &str, max_units: usize) -> String {
    if s.encode_utf16().count() <= max_units {
        return s.to_string();
    }
    let limit = max_units.saturating_sub(3);
    let mut out = String::new();
    let mut units = 0usize;
    for ch in s.chars() {
        let w = ch.len_utf16();
        if units + w > limit {
            break;
        }
        out.push(ch);
        units += w;
    }
    out.push_str("...");
    out
}

/// Normalizes wildcard bind hosts (`0.0.0.0`, `[::]`, `::`) in local URLs to `127.0.0.1`.
pub fn normalize_status_url(url: &str) -> String {
    if let Some(rest) = url.strip_prefix("http://0.0.0.0:") {
        return format!("http://127.0.0.1:{rest}");
    }
    if let Some(rest) = url.strip_prefix("http://[::]:") {
        return format!("http://127.0.0.1:{rest}");
    }
    if let Some(rest) = url.strip_prefix("http://:::") {
        return format!("http://127.0.0.1:{rest}");
    }
    url.to_string()
}

pub struct TrayConfigRuntime {
    pub supervisor: Arc<Supervisor>,
    pub rt_handle: tokio::runtime::Handle,
    pub shutdown_tx: watch::Sender<bool>,
    pub web_ui_url: String,
    pub status_url: String,
    pub log_file: Option<PathBuf>,
    pub config_dir: Option<PathBuf>,
}

/// Atomic one-shot slot for a Win32 `HWND` ensuring `PostMessageW` is never sent twice
/// across explicit `shutdown()` and `Drop`.
#[derive(Debug)]
pub struct HwndSlot(AtomicUsize);

impl HwndSlot {
    pub const fn new(hwnd: usize) -> Self {
        Self(AtomicUsize::new(hwnd))
    }

    /// Atomically takes the stored `HWND` once; subsequent calls return `None`.
    pub fn take(&self) -> Option<usize> {
        let prev = self.0.swap(0, Ordering::AcqRel);
        (prev != 0).then_some(prev)
    }

    pub fn is_empty(&self) -> bool {
        self.0.load(Ordering::Acquire) == 0
    }
}

/// Safely attempts a mutable borrow on tray window state, returning `Err` instead of panicking
/// when `wnd_proc` is entered re-entrantly (e.g., `WM_TIMER` while a popup menu is open).
pub fn try_borrow_tray_mut<T, F, R>(cell: &RefCell<T>, f: F) -> Result<R, BorrowMutError>
where
    F: FnOnce(&mut T) -> R,
{
    let mut guard = cell.try_borrow_mut()?;
    Ok(f(&mut *guard))
}

#[cfg(windows)]
pub struct TrayHandle {
    hwnd: HwndSlot,
    thread: Option<std::thread::JoinHandle<()>>,
}

#[cfg(windows)]
impl TrayHandle {
    pub fn spawn(cfg: TrayConfigRuntime) -> anyhow::Result<Self> {
        win::spawn_tray(cfg)
    }

    /// Atomically takes the `HWND` and posts `WM_TRAY_QUIT` at most once (idempotent with `Drop`).
    pub fn shutdown(&mut self) {
        if let Some(hwnd) = self.hwnd.take() {
            win::stop_tray(hwnd);
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(windows)]
impl Drop for TrayHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(not(windows))]
pub struct TrayHandle;

#[cfg(not(windows))]
impl TrayHandle {
    pub fn spawn(_cfg: TrayConfigRuntime) -> anyhow::Result<Self> {
        Ok(Self)
    }

    pub fn shutdown(&mut self) {}
}

#[cfg(windows)]
mod win {
    use std::cell::RefCell;
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::ptr;
    use std::rc::Rc;
    use std::sync::mpsc;

    use anyhow::{bail, Context, Result};
    use tracing::{error, info, warn};
    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, WPARAM};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::Shell::{
        ShellExecuteW, Shell_NotifyIconW, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE,
        NIM_MODIFY, NOTIFYICONDATAW,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        AppendMenuW, CreateIcon, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyIcon,
        DestroyMenu, DestroyWindow, DispatchMessageW, GetCursorPos, GetMessageW, GetWindowLongPtrW,
        KillTimer, PostMessageW, PostQuitMessage, RegisterClassW, RegisterWindowMessageW,
        SetForegroundWindow, SetTimer, SetWindowLongPtrW, TrackPopupMenu, TranslateMessage,
        CW_USEDEFAULT, GWLP_USERDATA, HICON, MF_CHECKED, MF_GRAYED, MF_POPUP, MF_SEPARATOR,
        MF_STRING, MF_UNCHECKED, MSG, SW_SHOWNORMAL, TPM_BOTTOMALIGN, TPM_LEFTALIGN,
        TPM_RIGHTBUTTON, WM_APP, WM_COMMAND, WM_CONTEXTMENU, WM_DESTROY, WM_LBUTTONDBLCLK, WM_NULL,
        WM_RBUTTONUP, WM_TIMER, WNDCLASSW,
    };

    use super::{
        format_menu_headers, format_tooltip, normalize_status_url, render_tray_icon_rgba,
        resolve_logs_target, try_borrow_tray_mut, HwndSlot, TrayConfigRuntime, TrayHandle,
        TrayVisualState, ICON_SIZE,
    };

    const WM_TRAY_CALLBACK: u32 = WM_APP + 1;
    const WM_TRAY_QUIT: u32 = WM_APP + 2;
    const TIMER_REFRESH_ID: usize = 1;
    const TIMER_REFRESH_MS: u32 = 1500;

    const CMD_UNLOAD: usize = 1001;
    const CMD_FORCE_UNLOAD: usize = 1002;
    const CMD_OPEN_STATUS: usize = 1003;
    const CMD_OPEN_LOGS: usize = 1004;
    const CMD_EXIT: usize = 1005;
    const CMD_TOGGLE_GAME_LOCK: usize = 1006;
    const CMD_OPEN_WEB_UI: usize = 1007;
    const CMD_PRESET_BASE: usize = 2000;

    struct TrayState {
        cfg: TrayConfigRuntime,
        nid: NOTIFYICONDATAW,
        taskbar_created_msg: u32,
        current_icon_state: TrayVisualState,
        current_hicon: HICON,
        last_tooltip: String,
        menu_preset_ids: Vec<String>,
        icon_removed: bool,
    }

    impl TrayState {
        fn cleanup_win32_resources(&mut self) {
            if !self.icon_removed {
                self.icon_removed = true;
                // SAFETY: `self.nid` was registered via `NIM_ADD` and is removed at most once.
                unsafe {
                    Shell_NotifyIconW(NIM_DELETE, &self.nid);
                }
            }
            if !self.current_hicon.is_null() {
                let h = self.current_hicon;
                self.current_hicon = ptr::null_mut();
                // SAFETY: `h` is an owned icon handle created by `CreateIcon`.
                unsafe {
                    DestroyIcon(h);
                }
            }
        }
    }

    impl Drop for TrayState {
        fn drop(&mut self) {
            self.cleanup_win32_resources();
        }
    }

    /// Clones the `Rc<RefCell<TrayState>>` stored in `GWLP_USERDATA` without taking ownership,
    /// keeping the allocation alive for the entire duration of a `wnd_proc` call even if
    /// `WM_DESTROY` runs re-entrantly.
    unsafe fn clone_state_rc(ptr: *const RefCell<TrayState>) -> Option<Rc<RefCell<TrayState>>> {
        if ptr.is_null() {
            return None;
        }
        Rc::increment_strong_count(ptr);
        Some(Rc::from_raw(ptr))
    }

    fn to_wide_null(s: &str) -> Vec<u16> {
        OsStr::new(s)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    fn copy_tooltip(dst: &mut [u16; 128], text: &str) {
        dst.fill(0);
        for (i, unit) in text.encode_utf16().take(127).enumerate() {
            dst[i] = unit;
        }
    }

    fn create_hicon(state: TrayVisualState) -> Result<HICON> {
        let rgba = render_tray_icon_rgba(state);
        let pixels = (ICON_SIZE * ICON_SIZE) as usize;
        // Convert RGBA -> BGRA for Win32 32-bit color XOR mask, plus 1-bit AND mask from alpha.
        let mut xor_bgra = vec![0u8; pixels * 4];
        let row_bytes = ICON_SIZE.div_ceil(8) as usize;
        let mut and_mask = vec![0u8; row_bytes * ICON_SIZE as usize];

        for y in 0..ICON_SIZE as usize {
            for x in 0..ICON_SIZE as usize {
                let idx = (y * ICON_SIZE as usize + x) * 4;
                let (r, g, b, a) = (rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]);
                xor_bgra[idx] = b;
                xor_bgra[idx + 1] = g;
                xor_bgra[idx + 2] = r;
                xor_bgra[idx + 3] = a;
                if a < 16 {
                    let byte_idx = y * row_bytes + (x / 8);
                    and_mask[byte_idx] |= 0x80 >> (x % 8);
                }
            }
        }

        // SAFETY: masks are sized for 32x32 1bpp AND and 32bpp BGRA XOR bitmaps.
        let hinst = unsafe { GetModuleHandleW(ptr::null()) };
        let hicon = unsafe {
            CreateIcon(
                hinst,
                ICON_SIZE as i32,
                ICON_SIZE as i32,
                1,
                32,
                and_mask.as_ptr(),
                xor_bgra.as_ptr(),
            )
        };
        if hicon.is_null() {
            bail!("CreateIcon failed: {}", std::io::Error::last_os_error());
        }
        Ok(hicon)
    }

    fn shell_open(target: &str) {
        let verb = to_wide_null("open");
        let wide_target = to_wide_null(target);
        // SAFETY: valid null-terminated UTF-16 strings passed to ShellExecuteW.
        unsafe {
            ShellExecuteW(
                ptr::null_mut(),
                verb.as_ptr(),
                wide_target.as_ptr(),
                ptr::null(),
                ptr::null(),
                SW_SHOWNORMAL,
            );
        }
    }

    fn refresh_tray(state: &mut TrayState) {
        let status = state.cfg.supervisor.admin_status();
        let next_visual = TrayVisualState::from_status(&status);
        let next_tip = format_tooltip(&status);

        let mut flags = 0u32;
        if next_visual != state.current_icon_state {
            if let Ok(new_icon) = create_hicon(next_visual) {
                let old = state.current_hicon;
                state.current_hicon = new_icon;
                state.current_icon_state = next_visual;
                state.nid.hIcon = new_icon;
                flags |= NIF_ICON;
                if !old.is_null() {
                    unsafe {
                        DestroyIcon(old);
                    }
                }
            }
        }
        if next_tip != state.last_tooltip {
            copy_tooltip(&mut state.nid.szTip, &next_tip);
            state.last_tooltip = next_tip;
            flags |= NIF_TIP;
        }
        if flags != 0 && !state.icon_removed {
            state.nid.uFlags = flags;
            // SAFETY: `state.nid` is initialized and registered via NIM_ADD.
            unsafe {
                Shell_NotifyIconW(NIM_MODIFY, &state.nid);
            }
        }
    }

    struct PreparedMenuData {
        line1: String,
        line2: String,
        model_loaded: bool,
        is_manual_locked: bool,
        active_preset: String,
        available_presets: Vec<crate::supervisor::AdminPresetItem>,
    }

    fn show_context_menu(hwnd: HWND, state_rc: &Rc<RefCell<TrayState>>) {
        // Prepare menu data under a short mutable borrow, then completely release the borrow
        // BEFORE invoking `TrackPopupMenu()` (which runs a nested modal message loop that
        // re-entrantly dispatches `WM_TIMER` and `WM_COMMAND` to `wnd_proc`).
        let menu_data = {
            let Ok(mut state) = state_rc.try_borrow_mut() else {
                return;
            };
            let status = state.cfg.supervisor.admin_status();
            let (line1, line2) = format_menu_headers(&status);
            let model_loaded = status.active_model.is_some();
            let is_manual_locked = status.game_lock.mode == crate::supervisor::GameLockMode::Manual
                && status.game_lock.locked;
            state.menu_preset_ids = status
                .available_presets
                .iter()
                .map(|p| p.id.clone())
                .collect();
            PreparedMenuData {
                line1,
                line2,
                model_loaded,
                is_manual_locked,
                active_preset: status.active_preset,
                available_presets: status.available_presets,
            }
        };

        // SAFETY: no `RefCell` borrow is active while Win32 runs the modal popup menu loop.
        unsafe {
            let menu = CreatePopupMenu();
            if menu.is_null() {
                return;
            }
            let l1 = to_wide_null(&menu_data.line1);
            let l2 = to_wide_null(&menu_data.line2);
            AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, l1.as_ptr());
            AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, l2.as_ptr());
            AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());

            let lock_label = if menu_data.is_manual_locked {
                "Снять Game Lock"
            } else {
                "Game Lock (Пауза GPU)"
            };
            let m_lock = to_wide_null(lock_label);
            AppendMenuW(menu, MF_STRING, CMD_TOGGLE_GAME_LOCK, m_lock.as_ptr());

            let preset_menu = CreatePopupMenu();
            if !preset_menu.is_null() {
                for (idx, preset) in menu_data.available_presets.iter().enumerate() {
                    let check = if preset.id == menu_data.active_preset {
                        MF_CHECKED
                    } else {
                        MF_UNCHECKED
                    };
                    let label = to_wide_null(&preset.label);
                    AppendMenuW(
                        preset_menu,
                        MF_STRING | check,
                        CMD_PRESET_BASE + idx,
                        label.as_ptr(),
                    );
                }
                let sub_title = to_wide_null("Пресет режима");
                AppendMenuW(menu, MF_POPUP, preset_menu as usize, sub_title.as_ptr());
            }
            AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());

            let unload_flags = if menu_data.model_loaded {
                MF_STRING
            } else {
                MF_STRING | MF_GRAYED
            };
            let m_unload = to_wide_null("Unload Model");
            let m_force = to_wide_null("Force Unload");
            AppendMenuW(menu, unload_flags, CMD_UNLOAD, m_unload.as_ptr());
            AppendMenuW(menu, unload_flags, CMD_FORCE_UNLOAD, m_force.as_ptr());
            AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());

            let m_web_ui = to_wide_null("Открыть Web UI");
            let m_status = to_wide_null("Open Status (JSON)");
            let m_logs = to_wide_null("Open Logs");
            AppendMenuW(menu, MF_STRING, CMD_OPEN_WEB_UI, m_web_ui.as_ptr());
            AppendMenuW(menu, MF_STRING, CMD_OPEN_STATUS, m_status.as_ptr());
            AppendMenuW(menu, MF_STRING, CMD_OPEN_LOGS, m_logs.as_ptr());
            AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());

            let m_exit = to_wide_null("Exit");
            AppendMenuW(menu, MF_STRING, CMD_EXIT, m_exit.as_ptr());

            let mut pt = POINT { x: 0, y: 0 };
            GetCursorPos(&mut pt);
            SetForegroundWindow(hwnd);
            TrackPopupMenu(
                menu,
                TPM_LEFTALIGN | TPM_BOTTOMALIGN | TPM_RIGHTBUTTON,
                pt.x,
                pt.y,
                0,
                hwnd,
                ptr::null(),
            );
            PostMessageW(hwnd, WM_NULL, 0, 0);
            DestroyMenu(menu);
        }
    }

    fn handle_command(hwnd: HWND, cmd_id: usize, state_rc: &Rc<RefCell<TrayState>>) {
        // Extract everything needed under a short shared borrow and release BEFORE calling
        // Win32 APIs (`ShellExecuteW`, `PostMessageW`) or spawning async tasks.
        enum CommandAction {
            ToggleGameLock {
                sup: std::sync::Arc<crate::supervisor::Supervisor>,
                rt: tokio::runtime::Handle,
            },
            Unload {
                sup: std::sync::Arc<crate::supervisor::Supervisor>,
                rt: tokio::runtime::Handle,
                force: bool,
            },
            OpenUrl(String),
            OpenLogs {
                log_file: Option<std::path::PathBuf>,
                config_dir: Option<std::path::PathBuf>,
            },
            Exit {
                shutdown_tx: tokio::sync::watch::Sender<bool>,
            },
            SetPreset {
                sup: std::sync::Arc<crate::supervisor::Supervisor>,
                rt: tokio::runtime::Handle,
                preset_id: String,
            },
            None,
        }

        let action = {
            let Ok(state) = state_rc.try_borrow() else {
                return;
            };
            match cmd_id {
                CMD_TOGGLE_GAME_LOCK => CommandAction::ToggleGameLock {
                    sup: state.cfg.supervisor.clone(),
                    rt: state.cfg.rt_handle.clone(),
                },
                CMD_UNLOAD => CommandAction::Unload {
                    sup: state.cfg.supervisor.clone(),
                    rt: state.cfg.rt_handle.clone(),
                    force: false,
                },
                CMD_FORCE_UNLOAD => CommandAction::Unload {
                    sup: state.cfg.supervisor.clone(),
                    rt: state.cfg.rt_handle.clone(),
                    force: true,
                },
                CMD_OPEN_WEB_UI => {
                    CommandAction::OpenUrl(normalize_status_url(&state.cfg.web_ui_url))
                }
                CMD_OPEN_STATUS => {
                    CommandAction::OpenUrl(normalize_status_url(&state.cfg.status_url))
                }
                CMD_OPEN_LOGS => CommandAction::OpenLogs {
                    log_file: state.cfg.log_file.clone(),
                    config_dir: state.cfg.config_dir.clone(),
                },
                CMD_EXIT => CommandAction::Exit {
                    shutdown_tx: state.cfg.shutdown_tx.clone(),
                },
                id if id >= CMD_PRESET_BASE => {
                    let idx = id - CMD_PRESET_BASE;
                    match state.menu_preset_ids.get(idx).cloned() {
                        Some(preset_id) => CommandAction::SetPreset {
                            sup: state.cfg.supervisor.clone(),
                            rt: state.cfg.rt_handle.clone(),
                            preset_id,
                        },
                        None => CommandAction::None,
                    }
                }
                _ => CommandAction::None,
            }
        };

        match action {
            CommandAction::ToggleGameLock { sup, rt } => {
                let is_manual_locked = {
                    let st = sup.game_lock_status();
                    st.locked && st.mode == crate::supervisor::GameLockMode::Manual
                };
                rt.spawn(async move {
                    if is_manual_locked {
                        let _ = sup.manual_unlock().await;
                    } else {
                        let _ = sup
                            .manual_lock(None, Some("Tray manual lock".to_string()))
                            .await;
                    }
                });
            }
            CommandAction::Unload { sup, rt, force } => {
                rt.spawn(async move {
                    let _ = sup.manual_unload(force).await;
                });
            }
            CommandAction::OpenUrl(url) => {
                shell_open(&url);
            }
            CommandAction::OpenLogs {
                log_file,
                config_dir,
            } => {
                let exe_dir = std::env::current_exe()
                    .ok()
                    .and_then(|p| p.parent().map(|d| d.to_path_buf()));
                if let Some(target) = resolve_logs_target(
                    log_file.as_deref(),
                    exe_dir.as_deref(),
                    config_dir.as_deref(),
                ) {
                    shell_open(&target.to_string_lossy());
                } else {
                    warn!("no log file or directory found to open");
                }
            }
            CommandAction::Exit { shutdown_tx } => {
                info!("Exit selected from system tray — initiating graceful shutdown");
                let _ = shutdown_tx.send(true);
                // Post asynchronously so `DestroyWindow` and `WM_DESTROY` run at the top level
                // of the message loop after all menu/command frames have unwound.
                unsafe {
                    PostMessageW(hwnd, WM_TRAY_QUIT, 0, 0);
                }
            }
            CommandAction::SetPreset { sup, rt, preset_id } => {
                let target = if preset_id == "default" {
                    None
                } else {
                    Some(preset_id)
                };
                rt.spawn(async move {
                    if let Err(e) = sup.set_preset(target, true).await {
                        warn!(error = %e, "failed to switch preset from tray");
                    }
                });
            }
            CommandAction::None => {}
        }
    }

    unsafe fn dispatch_wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const RefCell<TrayState>;
        match msg {
            WM_TRAY_CALLBACK => {
                if let Some(state_rc) = clone_state_rc(ptr) {
                    let event = lparam as u32;
                    if event == WM_RBUTTONUP || event == WM_CONTEXTMENU {
                        show_context_menu(hwnd, &state_rc);
                        return 0;
                    }
                    if event == WM_LBUTTONDBLCLK {
                        let status_url = state_rc
                            .try_borrow()
                            .ok()
                            .map(|s| normalize_status_url(&s.cfg.status_url));
                        if let Some(url) = status_url {
                            shell_open(&url);
                        }
                        return 0;
                    }
                }
            }
            WM_COMMAND => {
                if let Some(state_rc) = clone_state_rc(ptr) {
                    let cmd_id = wparam & 0xFFFF;
                    handle_command(hwnd, cmd_id, &state_rc);
                    return 0;
                }
            }
            WM_TIMER if wparam == TIMER_REFRESH_ID => {
                if let Some(state_rc) = clone_state_rc(ptr) {
                    // Skip timer tick cleanly if state is currently borrowed (re-entrancy guard).
                    let _ = try_borrow_tray_mut(&state_rc, refresh_tray);
                    return 0;
                }
            }
            WM_TRAY_QUIT => {
                DestroyWindow(hwnd);
                return 0;
            }
            WM_DESTROY => {
                KillTimer(hwnd, TIMER_REFRESH_ID);
                if !ptr.is_null() {
                    // Clear GWLP_USERDATA BEFORE reclaiming and dropping the Rc.
                    SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                    let state_rc = Rc::from_raw(ptr);
                    if let Ok(mut st) = state_rc.try_borrow_mut() {
                        st.cleanup_win32_resources();
                    };
                }
                PostQuitMessage(0);
                return 0;
            }
            _ => {
                if let Some(state_rc) = clone_state_rc(ptr) {
                    let is_taskbar_created = state_rc.try_borrow().ok().is_some_and(|st| {
                        st.taskbar_created_msg != 0 && msg == st.taskbar_created_msg
                    });
                    if is_taskbar_created {
                        let _ = try_borrow_tray_mut(&state_rc, |st| {
                            st.nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
                            st.icon_removed = Shell_NotifyIconW(NIM_ADD, &st.nid) == 0;
                        });
                        info!("re-registered Windows system tray icon after TaskbarCreated");
                        return 0;
                    }
                }
            }
        }
        DefWindowProcW(hwnd, msg, wparam, lparam)
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match catch_unwind(AssertUnwindSafe(|| {
            dispatch_wnd_proc(hwnd, msg, wparam, lparam)
        })) {
            Ok(res) => res,
            Err(_) => {
                error!(
                    msg = format_args!("{msg:#x}"),
                    "panic caught inside Win32 tray wnd_proc; removing tray icon safely without unwinding across FFI"
                );
                let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const RefCell<TrayState>;
                if let Some(state_rc) = clone_state_rc(ptr) {
                    if let Ok(mut st) = state_rc.try_borrow_mut() {
                        st.cleanup_win32_resources();
                    }
                }
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
        }
    }

    pub fn spawn_tray(cfg: TrayConfigRuntime) -> Result<TrayHandle> {
        let (tx, rx) = mpsc::channel::<Result<usize>>();
        let thread = std::thread::Builder::new()
            .name("win-tray".to_string())
            .spawn(move || unsafe {
                let hinst = GetModuleHandleW(ptr::null());
                let class_name = to_wide_null("VramOrchestratorTrayClass");
                let wc = WNDCLASSW {
                    style: 0,
                    lpfnWndProc: Some(wnd_proc),
                    cbClsExtra: 0,
                    cbWndExtra: 0,
                    hInstance: hinst,
                    hIcon: ptr::null_mut(),
                    hCursor: ptr::null_mut(),
                    hbrBackground: ptr::null_mut(),
                    lpszMenuName: ptr::null(),
                    lpszClassName: class_name.as_ptr(),
                };
                RegisterClassW(&wc);

                let hwnd = CreateWindowExW(
                    0,
                    class_name.as_ptr(),
                    class_name.as_ptr(),
                    0,
                    CW_USEDEFAULT,
                    CW_USEDEFAULT,
                    0,
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    hinst,
                    ptr::null(),
                );
                if hwnd.is_null() {
                    let _ = tx.send(Err(anyhow::anyhow!(
                        "CreateWindowExW failed: {}",
                        std::io::Error::last_os_error()
                    )));
                    return;
                }

                let status = cfg.supervisor.admin_status();
                let visual = TrayVisualState::from_status(&status);
                let hicon = match create_hicon(visual) {
                    Ok(h) => h,
                    Err(e) => {
                        DestroyWindow(hwnd);
                        let _ = tx.send(Err(e));
                        return;
                    }
                };
                let tip = format_tooltip(&status);

                let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
                nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
                nid.hWnd = hwnd;
                nid.uID = 1;
                nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
                nid.uCallbackMessage = WM_TRAY_CALLBACK;
                nid.hIcon = hicon;
                copy_tooltip(&mut nid.szTip, &tip);

                if Shell_NotifyIconW(NIM_ADD, &nid) == 0 {
                    DestroyIcon(hicon);
                    DestroyWindow(hwnd);
                    let _ = tx.send(Err(anyhow::anyhow!(
                        "Shell_NotifyIconW(NIM_ADD) failed: {}",
                        std::io::Error::last_os_error()
                    )));
                    return;
                }

                let tb_msg_name = to_wide_null("TaskbarCreated");
                let taskbar_created_msg = RegisterWindowMessageW(tb_msg_name.as_ptr());

                let state = Rc::new(RefCell::new(TrayState {
                    cfg,
                    nid,
                    taskbar_created_msg,
                    current_icon_state: visual,
                    current_hicon: hicon,
                    last_tooltip: tip,
                    menu_preset_ids: Vec::new(),
                    icon_removed: false,
                }));
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, Rc::into_raw(state) as isize);
                SetTimer(hwnd, TIMER_REFRESH_ID, TIMER_REFRESH_MS, None);

                let _ = tx.send(Ok(hwnd as usize));
                info!("Windows system tray icon initialized");

                let mut msg: MSG = std::mem::zeroed();
                while GetMessageW(&mut msg, ptr::null_mut(), 0, 0) > 0 {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            })
            .context("failed to spawn win-tray OS thread")?;

        let hwnd = rx
            .recv()
            .context("tray thread exited before initializing")??;

        Ok(TrayHandle {
            hwnd: HwndSlot::new(hwnd),
            thread: Some(thread),
        })
    }

    pub fn stop_tray(hwnd: usize) {
        if hwnd != 0 {
            // SAFETY: posting WM_TRAY_QUIT triggers DestroyWindow -> NIM_DELETE -> PostQuitMessage.
            unsafe {
                PostMessageW(hwnd as HWND, WM_TRAY_QUIT, 0, 0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::supervisor::process::{
        AdminActiveModel, AdminGpuStatus, AdminHostStatus, AdminSecurityStatus, AdminWddmStatus,
    };
    use crate::supervisor::{AdminTelemetry, AutoYieldStatus, GameLockStatus};
    use std::collections::BTreeMap;

    fn sample_status(
        phase: RuntimePhase,
        model_id: Option<&str>,
        trigger: Option<&str>,
    ) -> AdminStatus {
        AdminStatus {
            version: env!("CARGO_PKG_VERSION").to_string(),
            state: phase,
            active_model: model_id.map(|id| AdminActiveModel {
                id: id.to_string(),
                backend: "llama_cpp".into(),
                pid: Some(1234),
                uptime_sec: 10,
                active_requests: 1,
                last_used_sec_ago: 0,
                yield_pending: false,
            }),
            launch_plan: None,
            gpu: Some(AdminGpuStatus {
                index: 0,
                name: "RTX 3080 Ti".into(),
                total_mb: 12288.0,
                used_mb: 2662.4,
                free_mb: 9625.6,
                vram_tier: crate::hardware::VramTier::MidRange10To12Gb,
                driver_version: Some("566.03".into()),
                temperature_c: Some(42),
                processes: vec![],
            }),
            host: AdminHostStatus {
                ram_total_mb: 16384.0,
                ram_free_mb: 8192.0,
                physical_cores: 6,
                logical_cores: 12,
                auto_threads_t: 8,
                auto_threads_tb: 10,
            },
            models: Vec::new(),
            auto_yield: AutoYieldStatus {
                enabled: true,
                last_triggered_at: trigger.map(|_| 1_700_000_000),
                last_reason: trigger.map(|t| format!("foreign 3D: {t}")),
                triggering_process: trigger.map(String::from),
                min_vram_mb: 256,
                release_cooldown_sec: 15,
                force_lock_processes: Vec::new(),
            },
            wddm_guard: AdminWddmStatus {
                spillover_suspected_on_current: false,
                spillover_reason: None,
                calibration_overrides_mb: BTreeMap::new(),
                decay_after_clean_runs: 5,
                decay_step_mb: 128,
            },
            telemetry: AdminTelemetry::default(),
            game_lock: GameLockStatus {
                locked: false,
                mode: GameLockMode::None,
                reasons: Vec::new(),
                cooldown_remaining_sec: None,
                expires_in_sec: None,
            },
            active_preset: "default".into(),
            available_presets: vec![crate::supervisor::AdminPresetItem {
                id: "default".into(),
                label: "По конфигу модели".into(),
            }],
            security: AdminSecurityStatus {
                auth_enabled: false,
                admin_localhost_only: true,
            },
            discovery: crate::discovery::DiscoveryStatusSummary {
                scan_dirs_count: 0,
                download_dir_configured: false,
                active_downloads: 0,
            },
            optimization: None,
        }
    }

    #[test]
    fn renders_valid_distinct_32x32_rgba_icons_for_all_states() {
        let states = [
            TrayVisualState::Idle,
            TrayVisualState::Loading,
            TrayVisualState::Unloading,
            TrayVisualState::Optimizing,
            TrayVisualState::Ready,
            TrayVisualState::Locked,
            TrayVisualState::Warning,
        ];
        let mut center_pixels = Vec::new();
        for s in states {
            let buf = render_tray_icon_rgba(s);
            assert_eq!(buf.len(), (ICON_SIZE * ICON_SIZE * 4) as usize);
            // Corner pixel (0,0) must be transparent.
            assert_eq!(buf[3], 0);
            // Center pixel (16,16) must be opaque and distinct per state.
            let cidx = (16 * ICON_SIZE as usize + 16) * 4;
            let px = [buf[cidx], buf[cidx + 1], buf[cidx + 2], buf[cidx + 3]];
            assert_eq!(px[3], 255);
            assert!(
                !center_pixels.contains(&px),
                "duplicate icon center color for state {s:?}: {px:?}"
            );
            center_pixels.push(px);
        }
    }

    #[test]
    fn tooltip_respects_127_utf16_limit_with_long_names() {
        let long_model = "super-long-model-name-".repeat(10);
        let long_proc = "extremely-long-game-executable-name-".repeat(10);
        let st_ready = sample_status(RuntimePhase::Ready, Some(&long_model), None);
        let tip1 = format_tooltip(&st_ready);
        assert!(tip1.encode_utf16().count() <= MAX_TOOLTIP_UTF16);
        assert!(tip1.ends_with("..."));

        let st_yield = sample_status(RuntimePhase::Idle, None, Some(&long_proc));
        let tip2 = format_tooltip(&st_yield);
        assert!(tip2.encode_utf16().count() <= MAX_TOOLTIP_UTF16);
        assert!(tip2.contains("Idle"));

        let mut st_short = sample_status(RuntimePhase::Ready, Some("qwen4-ok"), None);
        st_short.telemetry.last_gen_tok_s = Some(46.4);
        let tip3 = format_tooltip(&st_short);
        assert!(tip3.contains("qwen4-ok"));
        assert!(tip3.contains("46.4 tok/s"), "got: {tip3}");
        assert!(tip3.contains("VRAM:"));
        assert!(tip3.encode_utf16().count() <= MAX_TOOLTIP_UTF16);

        let mut st_auto_lock = sample_status(RuntimePhase::Idle, None, None);
        st_auto_lock.game_lock = GameLockStatus {
            locked: true,
            mode: GameLockMode::Auto,
            reasons: vec!["game.exe".into()],
            cooldown_remaining_sec: Some(12),
            expires_in_sec: None,
        };
        assert_eq!(
            TrayVisualState::from_status(&st_auto_lock),
            TrayVisualState::Locked
        );
        let tip_auto = format_tooltip(&st_auto_lock);
        assert!(
            tip_auto.contains("Locked (auto): game.exe"),
            "got: {tip_auto}"
        );
        assert!(tip_auto.contains("cooldown: 12s"), "got: {tip_auto}");

        let mut st_manual_lock = sample_status(RuntimePhase::Idle, None, None);
        st_manual_lock.game_lock = GameLockStatus {
            locked: true,
            mode: GameLockMode::Manual,
            reasons: Vec::new(),
            cooldown_remaining_sec: None,
            expires_in_sec: None,
        };
        assert_eq!(
            TrayVisualState::from_status(&st_manual_lock),
            TrayVisualState::Locked
        );
        let tip_manual = format_tooltip(&st_manual_lock);
        assert!(tip_manual.contains("Locked (manual)"), "got: {tip_manual}");
    }

    #[test]
    fn resolves_logs_target_with_fallbacks() {
        let explicit = Path::new("C:\\custom\\orch.log");
        assert_eq!(
            resolve_logs_target(Some(explicit), None, None),
            Some(explicit.to_path_buf())
        );
        let dir = tempfile::tempdir().unwrap();
        let logs = dir.path().join("logs");
        std::fs::create_dir_all(&logs).unwrap();
        assert_eq!(
            resolve_logs_target(None, Some(dir.path()), None),
            Some(logs)
        );
    }
}
