# Changelog

All notable changes to `vram-orchestrator` are documented in this file.

## [0.9.4] - 2026-12-24

### Fixed
- **Logging (`src/logging.rs`, `src/main.rs`)**:
  - Added non-blocking `NonBlockingLogWriter` backed by a dedicated writer thread with periodic `sync_data()` every `2s` (reporting live file size on NTFS while running), `10 MiB` rotation (up to 3 archives), and flushing of fatal startup errors before exit.
- **Web UI (`src/assets/dashboard.html`)**:
  - Escaped `j.current_file` and other dynamic strings against DOM XSS.
  - Fixed `pendingLoadModel`, `authPromptDismissed`, `busyActionCount`, `discoverInspectCache`, `401` handling in `cancelDownload`, `downloadsInFlight`, and stopping polling once optimization completes.
- **WDDM Guard 2.0 & Lifecycle (`src/supervisor/wddm.rs`, `src/supervisor/process.rs`, `src/config.rs`)**:
  - Isolated `apply_timings` by `model_id` and `baseline_key(model, preset, ctx)`, used the current baseline in `wddm_recheck`, ignored 0-request sessions in `clean_runs`, and resolved `calibration_file` relative to `config_dir`.
  - Switched Windows backend spawning to `CREATE_SUSPENDED` → `AssignProcessToJobObject` → `ResumeThread`, added a `5s` timeout on `child.wait()`, and drained/cleaned up `_log_tasks`.
  - Used `actual_vram_bytes` for `reclaimable` calculations and honored `auto_yield.poll_interval_sec`.
- **Proxy & Auth (`src/proxy/routes.rs`, `src/config.rs`)**:
  - Implemented `constant_time_eq` using 32-byte SHA-256 digests, rejected empty `api_key = ""`, and marked API keys with `skip_serializing`.
  - Hid internal backend port numbers in `/v1/*` error messages, added `OPTIONS` CORS preflight support on `/v1/*` and `/tokenize`, and added `/v1/models/{model}`, `/v1/embeddings`, and `/tokenize` routes.
- **Tray / Tuner / Performance / Discovery / Doctor / Host (`src/tray.rs`, `src/tuner/`, `src/performance/`, `src/discovery/`, `src/doctor.rs`, `src/host.rs`)**:
  - Reset the `Warning` tray icon when cleared, handled `TaskbarCreated` and `WM_NULL`, and mapped `0.0.0.0` to `127.0.0.1` when opening the dashboard.
  - Skipped `mtp=on` when `!has_mtp` and applied MoE strategy handling in `failed_max_layers_by_kv`.
  - Expanded `RIDGE_DIM = 13`, removed the PCIe penalty for CPU-only plans, and fixed GPU specs for `RTX 4060 Ti 16GB` and `RTX 5080`.
  - Improved `select_mmproj_index`, switched `.part` cleanup checks to `symlink_metadata`, added a `5s` timeout in `doctor`, and used `read_unaligned` + `OnceLock` in `host.rs`.
- **Linux / Unix (`src/supervisor/process.rs`, `src/supervisor/autoyield.rs`, `src/host.rs`)**:
  - Spawned child backends with `process_group(0)` and terminated process groups via `killpg`, added `/proc/{pid}/cmdline` fallback for process naming, respected `cgroup v2` (`memory.max`) limits, and added ARM64 `/proc/cpuinfo` parsing.
- **Installers, Docs & CI/CD (`scripts/`, `config.example.toml`, `.github/workflows/`, `.gitignore`)**:
  - Added `-Purge` protection in `uninstall.ps1`, `WaitForExit` and `Get-ConfigPort` fixes in `install*.ps1`, and service restart + semver validation in `install-release.ps1`.
  - Documented native fields in `config.example.toml` and added `.codegraph/` to `.gitignore`.
  - SHA-pinned GitHub Actions, added a cross-OS `verify` job, and added `linux-x64.tar.gz` release builds in `release.yml`.

### Русский (v0.9.4)

#### Исправлено
- **Logging:** неблокирующий `NonBlockingLogWriter` с фоновым потоком, периодическим `sync_data()` каждые `2s` (реальный размер файла на NTFS при работе), ротацией `10 MiB` (до 3 архивов) и сбросом фатальных ошибок старта.
- **Web UI (`dashboard.html`):** экранирование `j.current_file` и динамических строк против DOM XSS, фиксы `pendingLoadModel`, `authPromptDismissed`, `busyActionCount`, `discoverInspectCache`, `401` в `cancelDownload`, `downloadsInFlight` и остановки polling после завершения оптимизации.
- **WDDM Guard 2.0 & Lifecycle:** изоляция `apply_timings` по `model_id` и `baseline_key(model, preset, ctx)`, актуальная база в `wddm_recheck`, игнор 0-request сессий в `clean_runs`, резолв `calibration_file` от `config_dir`, Windows `CREATE_SUSPENDED` → `AssignProcessToJobObject` → `ResumeThread`, таймаут `5s` на `child.wait()` и очистка `_log_tasks`, `actual_vram_bytes` для `reclaimable`, уважение `auto_yield.poll_interval_sec`.
- **Proxy & Auth:** `constant_time_eq` через 32-байтовые SHA-256 дайджесты, запрет пустого `api_key = ""`, `skip_serializing` на ключах, скрытие внутреннего порта в ошибках `/v1/*`, `OPTIONS` CORS preflight на `/v1/*` и `/tokenize`, маршруты `/v1/models/{model}`, `/v1/embeddings` и `/tokenize`.
- **Tray / Tuner / Performance / Discovery / Doctor / Host:** сброс `Warning`-иконки, обработка `TaskbarCreated` и `WM_NULL`, подмена `0.0.0.0` на `127.0.0.1`, пропуск `mtp=on` при `!has_mtp`, стратегия MoE в `failed_max_layers_by_kv`, расширение `RIDGE_DIM = 13`, снятие PCIe-штрафа для CPU-only, фикс `RTX 4060 Ti 16GB` / `RTX 5080`, умный `select_mmproj_index`, `symlink_metadata` на `.part`, таймаут `5s` в `doctor` и `read_unaligned` + `OnceLock` в `host.rs`.
- **Linux / Unix:** `process_group(0)` + `killpg`, `/proc/{pid}/cmdline` fallback, лимиты `cgroup v2` (`memory.max`) и ARM64 `/proc/cpuinfo`.
- **Installers, Docs & CI/CD:** защита `-Purge` в `uninstall.ps1`, `WaitForExit` и фикс `Get-ConfigPort` в `install*.ps1`, перезапуск службы и валидация semver в `install-release.ps1`, нативные поля в `config.example.toml`, SHA-пиннинг Actions, `verify`-job и сборка `linux-x64.tar.gz` в `release.yml`, добавление `.codegraph/` в `.gitignore`.

## [0.9.3] - 2026-12-24

### Security
- **HTTP Proxy, Web UI, Backend & Installers (`src/proxy/routes.rs`, `src/supervisor/process.rs`, `src/doctor.rs`, `scripts/`)**:
  - Added DNS rebinding protection (`Host` header allowlist for `127.0.0.1`, `localhost`, `[::1]` on loopback/protected routes; rejects others with `403 Forbidden`).
  - Rejected `/admin/*` requests carrying `X-Forwarded-For` or `Forwarded` headers when `admin_localhost_only` is enabled (`403 Forbidden`).
  - Added CSRF protection on mutating `/admin/*` (and unauthenticated `/v1/*`) routes: validates `Sec-Fetch-Site` (`same-origin` / `none`), loopback `Origin` (matching port when `Host` specifies one), and `Content-Type: application/json` for JSON `POST /admin/*` endpoints (`415 Unsupported Media Type`).
  - Added Web UI security headers on `GET /`: `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and a strict `Content-Security-Policy` (retaining `'unsafe-inline'` for the self-contained dashboard).
  - Isolated the internal upstream `reqwest::Client` with `.no_proxy()` and `redirect::Policy::none()`, and enforced explicit `DefaultBodyLimit` caps (`64 MiB` on `/v1/*`, `1 MiB` on `/admin/*`).
  - Added `--api-key` probing and ephemeral 256-bit OS CSPRNG `--api-key` generation per `llama-server` launch (redacted from logs/Debug and `/admin/status`), attached as `Authorization: Bearer` on proxy, health, and benchmark requests.
  - Replaced unqualified `wscript.exe` / `powershell.exe` calls in `scripts/install.ps1`, `scripts/install-release.ps1`, and generated `run-hidden.vbs` with full `%SystemRoot%\System32\...` paths.

### Fixed
- **NVML Cache, CUDA Compute Visibility & Supervisor (`src/vram.rs`, `src/supervisor/process.rs`, `src/config.rs`, `src/doctor.rs`)**:
  - Cached the live `Nvml` handle process-wide (reinitializing only on fatal driver handle errors instead of calling `nvmlInit`/`nvmlShutdown` per query).
  - Merged `running_graphics_processes()` and `running_compute_processes()` deduplicated by PID (taking max memory and tagging `graphics`/`compute`/`both`), making PyTorch, ComfyUI, Blender Cycles CUDA, Whisper, and Ollama visible to `Auto-Yield`, `Game Lock`, `doctor`, and `/admin/status`.
  - Offloaded synchronous NVML/Win32 queries to `tokio::task::spawn_blocking` and added a `500 ms` telemetry cache for `/admin/status`.
  - Added a post-`check_and_calibrate_wddm()` TOCTOU guard that stops a freshly launched backend if `Game Lock` or shutdown triggered mid-load.
  - Excluded the orchestrator's own backend executable names from `Auto-Yield` during `Loading` (not only `Optimizing`).
  - Upgraded the Dekker atomic pair (`yield_pending` / `active_requests`) to `Ordering::SeqCst` to prevent missed `yield_notify` wakeups.
  - Replaced `BufReader::lines()` with `read_lossy_line()` (`from_utf8_lossy` + `64 KiB` line cap) for child `stdout`/`stderr`, logging routine `stderr` at `debug!` and reserving `warn!` for error/warning lines.
  - Aligned default thresholds so `auto_yield.min_free_vram_mb` (`320` MiB Windows / `192` MiB Unix) is strictly below `solver.safety_margin_mb` (`512` MiB Windows / `256` MiB Unix).
- **Solver v2 Accuracy (`src/solver.rs`, `src/doctor.rs`, `src/supervisor/process.rs`)**:
  - Applied `sliding_window` capping (`ctx_size.min(sliding_window + batch_size)`) for SWA layers (including Gemma 2/3 alternating patterns).
  - When `mtp_enabled = false`, emitted `blk\.(...)\..*=CPU` (e.g. `blk.40`) in `-ot` and counted `mtp_bytes` in `weights_cpu_bytes` so `weights_gpu_bytes + weights_cpu_bytes == total_weights_bytes`.
  - Accounted for `MTP_EXTRA_RESERVE_BYTES` (`128 MiB`) across all strategies when `mtp_enabled = true`, including `AllGpu`.
  - Probed `--cache-type-k-draft`, `--cache-type-v-draft`, and `--kv-unified`; passed draft KV flags when supported (otherwise conservatively priced draft KV as `f16`), fixed `-ngld` off-by-one to `999`, and emitted `--kv-unified` or multiplied KV by `parallel`.
- **BenchmarkEngine & PerformanceModel (`src/benchmark/`, `src/storage/schema.rs`, `src/performance/`)**:
  - Added optional `#[serde(default)]` fields (`baseline_vram_mb`, `vram_delta_mb`, `min_free_vram_mb`, `min_free_ram_mb`, `ram_thrashing_warning`) and computed VRAM residuals strictly from `vram_delta_mb`, eliminating spurious `+1200 MiB` bias from legacy `peak_vram_mb` entries.
  - Wrapped background monitoring in RAII `ResourceMonitorGuard`, propagated `backend_pid` immediately on spawn via `start_cancellable_with_pid`, honored `debounce_ticks`, and activated `BenchmarkFailure::WddmSpillover` and `ram_thrashing_warning` (`>= 97%` RAM or `< 256 MiB` free).
  - Downweighted `background_load_warning` / `ram_thrashing_warning` samples, added MAD outlier filtering + Huber IRLS (`WeightedRidgeModel::fit_robust`) with `.is_finite()` guards, fixed cross-strategy false positives in `compute_oom_risk`, and passed real `mmproj_bytes` from the launch plan.
- **Discovery, Downloader & ProfileStore (`src/discovery/`, `src/storage/store.rs`, `src/supervisor/wddm.rs`)**:
  - Enforced HTTPS-only SSRF validation on `hf_endpoint` (blocking loopback, link-local, and private IPs; retaining an explicit `HfClient::from_config_insecure_local` test constructor) and restricted `HF_TOKEN` (with `set_sensitive(true)`) to official `https://huggingface.co` unless `allow_token_on_custom_endpoint = true`.
  - Fixed `HfClient::inspect_repo` to sort `quants` before selecting `to_probe` indices, and disambiguated colliding discovered `slug` IDs in `local.rs` while keeping `config.toml` precedence.
  - Hardened `DownloadManager`: re-verifies SHA-256 on `already_final` files, warns when `sha256_oid` is missing, rejects `size_bytes == 0`, sets `read_timeout = 60s`, sends `If-Range`, strictly validates `Content-Range` on `206`, restarts once cleanly from byte `0` on `416`, and caps bytes read at `size_bytes`.
  - Hardened `ProfileStore` and `CalibrationStore` atomic writes with unique `.tmp.<pid>.<seq>` files, `sync_all()` before rename, snapshot+`save_seq` under one lock, advancing `written_seq` only on write success, quarantining corrupt JSON to `.corrupt.<timestamp>.bak`, and entering read-only fallback on transient I/O errors.

### Русский (v0.9.3)

#### Безопасность
- **HTTP-прокси, Web UI, `llama-server` и установщики:** защита от DNS Rebinding (валидация `Host`), отклонение `X-Forwarded-For` / `Forwarded` на `/admin/*` при `admin_localhost_only`, CSRF-защита (`Sec-Fetch-Site`, `Origin`, `Content-Type: application/json`), security-заголовки Web UI (`X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `CSP` с `'unsafe-inline'`), `.no_proxy()` + `redirect::Policy::none()`, `DefaultBodyLimit` (`64 MiB` на `/v1/*`, `1 MiB` на `/admin/*`), эфемерный 256-битный `--api-key` на каждый запуск `llama-server`, полные пути `%SystemRoot%\System32\...` в `install.ps1`, `install-release.ps1` и `run-hidden.vbs`.

#### Исправлено
- **NVML и `Supervisor`:** кэшированный handle `Nvml`, объединение `running_graphics_processes()` и `running_compute_processes()` (видимость PyTorch / ComfyUI / Blender Cycles / Ollama), `spawn_blocking` + кэш телеметрии `500 ms`, фикс TOCTOU после WDDM-калибровки, исключение своего бэкенда из `Auto-Yield` в `Loading`, `Ordering::SeqCst` на паре Dekker, устойчивый `read_lossy_line` с понижением штатного `stderr` до `debug!`, выровненные дефолты `safety_margin_mb` / `min_free_vram_mb`.
- **Solver v2:** учёт `sliding_window` в расчёте KV-кэша (включая Gemma 2/3), выгрузка `blk.40` (MTP) в `-ot ...=CPU` и в `weights_cpu_bytes` при `mtp_enabled = false`, резерв `MTP_EXTRA_RESERVE_BYTES` во всех стратегиях (в т.ч. `AllGpu`), передача `--cache-type-k-draft`/`-v-draft`, `-ngld 999` и `--kv-unified`.
- **Benchmark и `PerformanceModel`:** поправка VRAM строго по `vram_delta_mb`, RAII `ResourceMonitorGuard` + ранний `backend_pid` + `debounce_ticks`, активная детекция `WddmSpillover` и `ram_thrashing_warning`, робастная MAD/Huber IRLS регрессия, фикс `compute_oom_risk` и реальный `mmproj_bytes`.
- **Discovery, Downloader и `ProfileStore`:** SSRF-валидация `hf_endpoint` и привязка `HF_TOKEN` к официальному хосту с `set_sensitive(true)`, сортировка `quants` до `to_probe`, разрешение коллизий `slug` в `local.rs`, перепроверка SHA-256 на `already_final`, `read_timeout = 60s`, `If-Range` + валидация `Content-Range` + чистый рестарт на `416` + лимит потока, уникальные `.tmp.<pid>.<seq>` + `sync_all()` + карантин битого JSON в `.corrupt.<ts>.bak`.

## [0.9.2] - 2026-12-24

### Fixed
- **Win32 System Tray Safety (`src/tray.rs`)**:
  - Migrated tray window state from raw `&mut *ptr` to `Rc<RefCell<TrayState>>` (clearing `GWLP_USERDATA` before releasing in `WM_DESTROY` and holding a temporary `Rc` clone across each `wnd_proc` dispatch).
  - Eliminated re-entrant UB/UAF around `TrackPopupMenu()` (borrows released before opening the modal menu), `WM_TIMER` (`try_borrow_tray_mut()` skips occupied ticks safely), and `CMD_EXIT` (asynchronous `PostMessageW(WM_TRAY_QUIT)` instead of synchronous `DestroyWindow`).
  - Wrapped `extern "system" fn wnd_proc` in `std::panic::catch_unwind` with safe `NIM_DELETE` cleanup so Rust panics never unwind across FFI.
  - Added atomic `HwndSlot` (`swap(0)`) to prevent double `PostMessageW` between explicit `shutdown()` and `Drop`.
- **Supervisor Drain, Bounded Shutdown & Dead Child Detection (`src/supervisor/process.rs`, `src/main.rs`)**:
  - Made `wait_for_drain` interruptible via `drain_cancel` / `cancel_active_drain()` on `manual_unload(true)`, `manual_lock()`, emergency `Auto-Yield`, and `Supervisor::shutdown()`, preventing hung SSE streams from deadlocking `switch_lock`.
  - Bounded `axum::serve(...).with_graceful_shutdown(...)` to a 5-second drain timeout after shutdown signal so `tray_handle.shutdown()` and `supervisor.shutdown().await` always execute and free VRAM.
  - Added non-blocking `RunningBackend::check_exited()` (`Child::try_wait()` on `LlamaServerProcess`) checked across `acquire`, `admin_status`, and background watchers so a crashed `llama-server` resets `Ready` → `Idle` and respawns transparently on the next request.
- **Solver / Tuner `extra_args` & `ProfileKey` Consistency (`src/tuner/`, `src/storage/`, `src/supervisor/process.rs`, `src/main.rs`)**:
  - Expanded `SOLVER_MANAGED_FLAGS` (`--spec-type`, `--spec-draft-n-max`, `-ot`, `--override-tensor`, `--moe-cache-mib`, `--moe-cache-cpu-share`, `-c`, `--ctx-size`, `-np`, `--parallel`, `--mmproj`, `--no-mmproj-offload`, `--host`, `--port`) with arity-aware `--flag value` and `--flag=value` parsing, stripping conflicting flags in `TuningConfig::apply_to_launch_args` (with `tracing::warn!`) so user `extra_args` cannot silently override solver/tuner decisions.
  - Aligned `ProfileKey` lookup in `Supervisor::acquire` and `bench` to use `final_plan.ctx_size` (matching Auto-Tuner when context is trimmed), added backward-compatible `parallel: u32` (default `1`) and `draft_model_fingerprint: Option<String>`, and unified trimmed case-insensitive normalization across `ProfileKey::build`, `as_id()`, and `is_compatible_with()`.
- **Fast Buffered GGUF Parser, OOM DoS Guards, MTP `nextn` & Dense `-ngl` Math (`src/gguf.rs`, `src/discovery/local.rs`, `src/solver.rs`, `src/tuner/types.rs`)**:
  - Replaced unbuffered `BufReader::seek(SeekFrom::Current)` loops with `GgufReader` (in-buffer `consume()` + fast inline `skip_string`, `fill_buf()` for small skips, and `seek_relative()` for large skips), reducing 30 GiB GGUF header parse time from `~4258 ms` to `~4–6 ms`.
  - Added strict upper bounds against OOM DoS: `MAX_BLOCK_COUNT = 2048`, `MAX_SHARDS = 512`, `MAX_KV_COUNT = 1_000_000`, `MAX_TENSOR_COUNT = 200_000`, and remaining-byte checks prior to metadata string allocations.
  - Eliminated UTF-8 boundary panics in `parse_split_filename` / `shard_digit_width` / local scanner helpers, and canonicalized secondary shard paths (`*-00002-of-*`) to shard 1 in `GgufModelInfo::parse`.
  - Fixed MTP `nextn` layer classification so MTP blocks (`blk.<N>` such as `blk.40`) go to `mtp_bytes` without misclassifying the last regular layer (`blk.39`) or inflating `total_layers` / KV layer counts.
  - Fixed Dense `-ngl` off-by-one in `TuningConfig::build_plan` (including accurate GPU KV/recurrent recalculation) and zeroed GPU VRAM weight/KV/compute charges for `PartialLayers` when `fit_ngl == 0` so pure CPU candidates are not falsely pruned.
- **CLI & Regression Suite (`src/main.rs`, `tests/stage12_audit_p0.rs`)**:
  - Added `--model <id>` support to `dry-run` (applying per-model profile overrides and reporting `extra_args` conflict status).
  - Added 10 targeted P0 regression tests in `tests/stage12_audit_p0.rs`.

### Русский (v0.9.2)

#### Исправлено
- **Безопасность системного трея Windows (`src/tray.rs`)**: состояние окна переведено на `Rc<RefCell<TrayState>>` (с обнулением `GWLP_USERDATA` до освобождения в `WM_DESTROY`), устранены реэнтерабельные UB/UAF вокруг `TrackPopupMenu()` и `DestroyWindow` (переход на асинхронный `PostMessageW(WM_TRAY_QUIT)` и `try_borrow_tray_mut()` в `WM_TIMER`), тело `wnd_proc` защищено `catch_unwind` с безопасным `NIM_DELETE`, а `TrayHandle` получил атомарный `HwndSlot`.
- **Надёжность `Supervisor` и завершения работы (`src/supervisor/process.rs`, `src/main.rs`)**: `wait_for_drain` стал прерываемым при `force_unload`, `Game Lock`, экстренном `Auto-Yield` и `shutdown`; graceful shutdown HTTP-сервера ограничен 5-секундным таймаутом с гарантированным вызовом `supervisor.shutdown()`; добавлена автоматическая детекция упавшего в фоне `llama-server` (`Child::try_wait()`) с переводом `Ready` → `Idle` и перезапуском при следующем запросе.
- **Конфликты `extra_args` и согласование `ProfileKey` (`src/tuner/`, `src/storage/`, `src/supervisor/process.rs`, `src/main.rs`)**: расширен `SOLVER_MANAGED_FLAGS` и добавлена санитизация конфликтующих флагов с учётом арности и `--flag=value` (с `tracing::warn!`); поиск профиля переведён на фактический `final_plan.ctx_size`, добавлены обратно совместимые поля `parallel` и `draft_model_fingerprint`, а нормализация регистра унифицирована между `ProfileKey::build`, `as_id()` и `is_compatible_with()`.
- **Быстрый GGUF-парсер, защита от OOM DoS, MTP `nextn` и Dense `-ngl` (`src/gguf.rs`, `src/discovery/local.rs`, `src/solver.rs`, `src/tuner/types.rs`)**: буферизованный `GgufReader` ускорил парсинг 30 GiB GGUF с `~4258 мс` до `~4–6 мс`; добавлены лимиты `MAX_BLOCK_COUNT`, `MAX_SHARDS`, `MAX_KV_COUNT`, `MAX_TENSOR_COUNT` и проверки длины строк до аллокации; убраны UTF-8 паники на именах файлов и добавлен резолв 1-го шарда; исправлена классификация MTP `nextn` (`40` рабочих слоёв + `blk.40` без завышения KV); устранён off-by-one для Dense `-ngl` и обнулён GPU VRAM при `PartialLayers` с `fit_ngl == 0`.
- **CLI и тесты (`src/main.rs`, `tests/stage12_audit_p0.rs`)**: добавлен флаг `--model <id>` в `dry-run` (с отображением предупреждений `extra_args`) и 10 регрессионных тестов по P0-фиксам.

## [0.9.1] - 2026-12-24

### Fixed
- **Case-insensitive split GGUF shard discovery on Linux/ext4 (`src/gguf.rs`)**:
  - Added a `read_dir` fallback in `discover_shards()` matching sibling files via `parse_split_filename()` with both `prefix.eq_ignore_ascii_case(...)` and `cand_total == total` (preventing cross-model shard mixing), ordered canonically by shard index via `BTreeMap<u32, PathBuf>`.
  - Made `shard_digit_width()` handle `-OF-` and `.GGUF` case-insensitively.

### Русский (v0.9.1)

#### Исправлено
- **Регистронезависимый поиск split-шардов GGUF на Linux/ext4 (`src/gguf.rs`)**: в `discover_shards()` добавлен fallback по `read_dir` с проверкой совпадения и префикса (`eq_ignore_ascii_case`), и `total` (чтобы шарды разных моделей в одной папке не смешивались) и сортировкой по индексу через `BTreeMap<u32, PathBuf>`; `shard_digit_width()` также стал регистронезависимым.

## [0.9.0] - 2026-12-24

### Added
- **Live Progress Hooks (`src/benchmark/`, `src/tuner/`)**:
  - Added `BenchProgressStage` (`StartingBackend`, `Warmup`, `MeasuringRun { run, total }`, `StoppingBackend`) with `display_label()` and `BenchmarkEngine::run_with_progress(...)`, preserving existing `run(...)` signatures.
  - Added `TuningPhase` (alias for `CandidatePhase`), `OptimizeProgressEvent` (`Planned`, `TrialStarted`, `TrialStage`, `TrialFinished`), `AutoTuner::with_shared_store(..., Arc<ProfileStore>)`, and `AutoTuner::optimize_with_progress(...)`, persisting completed trials via `save_async()` even on cancellation.
- **`Optimizing` State & `OptimizeJobManager` in `Supervisor` (`src/supervisor/process.rs`, `src/supervisor/mod.rs`, `src/tray.rs`)**:
  - Added `RuntimePhase::Optimizing` (`"optimizing"`), `OptimizeJobMode` (`Optimize` | `Bench`), `OptimizeJobStatus` (`Idle` | `Running` | `Completed` | `CancelledByUser` | `CancelledByGameLock` | `Failed`), `OptimizeJobSnapshot`, and compact `AdminOptimizationSummary` in `GET /admin/status`.
  - Runs directly over the supervisor's shared `Arc<ProfileStore>`, gracefully unloads an idle `Ready` model before starting, rejects `404` (unknown model) / `503` + `Retry-After` (`Game Lock`) / `409` (active optimization, active inference leases, or `Loading`/`Unloading`).
  - Blocks `/v1/chat/completions` and `/v1/completions` with `503 Service Unavailable` + `Retry-After: 15`, and blocks `POST /admin/load`, `POST /admin/preset`, and duplicate `POST /admin/optimize/start` with `409 Conflict` while optimizing.
  - Preempts immediately on manual `POST /admin/lock` or `Auto-Yield` (`CancelledByGameLock`), waits for the test backend to exit, enters `Locked`, and skips false `Auto-Yield` self-conflicts from the backend binary during `Optimizing`.
  - Always restores state to `Idle`/`Locked` via RAII guard and runs `spawn_prediction_warmup()` so `TUNED` badges and `PerformanceModel` forecasts update live with zero restart.
  - Updated native Windows tray icon/tooltip/menu headers and `sample_status` helper for `RuntimePhase::Optimizing`.
- **Admin API Routes (`src/proxy/routes.rs`)**:
  - Added `POST /admin/optimize/start` (`202 Accepted`), `GET /admin/optimize/status` (`200 OK`), and `POST /admin/optimize/cancel` (`202 Accepted` / `409 Conflict`) under `auth_middleware` and fail-closed `admin_localhost_only`.
- **Embedded Offline Web UI (`src/assets/dashboard.html`)**:
  - Added pulsing amber-violet `OPTIMIZING: <model> (done/total)` status pill and disabled `Load`/`Preset` controls while running.
  - Added `Optimize` button on model cards and configuration modal (`Optimize`/`Bench`, `Quick`/`Deep` or `Runs: 2/3`, `Goal`, `Preset`, `Model-Guided Pruning`, `Auto-Apply Winner`, `Start`/`Cancel`).
  - Added live `Auto-Tuner / Benchmark` panel with `Elapsed`/`ETA`, progress bar, `extra_args_warnings`, real-time `Trials` table, winner/cancel/error summary banner, `Cancel Optimization`, and `Dismiss`.
  - Adaptive polling: `1.2 s` while running (paused when tab is hidden), returning to `2.5 s` with completion toast and refreshed `TUNED` cards. Zero external `http://`/`https://` links.
- **Tests (`tests/stage11_webui_tuner.rs`)**:
  - Added 6 integration tests on local mock backends covering full `Optimize` lifecycle + live `TUNED` visibility, active-lease rejection (`409`), `Bench` mode preserving existing `TunedProfile`, manual cancel preserving partial history on disk, manual `Game Lock` & `Auto-Yield` preemption, auth (`401`) / fail-closed localhost-only (`403`) / validation (`404`/`503`), and offline `dashboard.html` verification.

### Русский (v0.9.0)

#### Добавлено
- **Хуки живого прогресса (`src/benchmark/`, `src/tuner/`)**: добавлены `BenchProgressStage` (`StartingBackend`, `Warmup`, `MeasuringRun`, `StoppingBackend`), `BenchmarkEngine::run_with_progress(...)`, `OptimizeProgressEvent` (`Planned`, `TrialStarted`, `TrialStage`, `TrialFinished`), `AutoTuner::with_shared_store(..., Arc<ProfileStore>)` и `AutoTuner::optimize_with_progress(...)` без поломки существующих сигнатур CLI и тестов; завершённые до отмены попытки сохраняются через `save_async()`.
- **Состояние `Optimizing` и `OptimizeJobManager` (`src/supervisor/`, `src/tray.rs`)**: добавлены `RuntimePhase::Optimizing`, режимы `Optimize` и `Bench`, `OptimizeJobSnapshot`, компактное поле `optimization` в `GET /admin/status`, взаимное исключение (`404`/`503`/`409`), мягкая выгрузка простаивающей `Ready`-модели, блокировка инференса (`503` + `Retry-After: 15`), мгновенное вытеснение по `Game Lock` / `Auto-Yield` (`CancelledByGameLock`) и обновление прогнозов через `spawn_prediction_warmup()` поверх общего `Arc<ProfileStore>` без перезапуска службы. Обновлён системный трей Windows.
- **Новые Admin API маршруты (`src/proxy/routes.rs`)**: `POST /admin/optimize/start`, `GET /admin/optimize/status`, `POST /admin/optimize/cancel` под `auth_middleware` и fail-closed `admin_localhost_only`.
- **Офлайн Web UI (`src/assets/dashboard.html`)**: верхний индикатор `OPTIMIZING`, блокировка `Load`/`Preset`, кнопка `Optimize` и модалка настроек (`Optimize`/`Bench`, `Quick`/`Deep`/`Runs`, `Goal`, `Preset`, `Model-Guided Pruning`, `Auto-Apply Winner`), живая панель `Auto-Tuner / Benchmark` (`Elapsed`/`ETA`, прогресс-бар, `extra_args_warnings`, таблица `Trials`, `Cancel`/`Dismiss`), адаптивный поллинг `1.2 s` → `2.5 s` с toast и мгновенным появлением `TUNED`.
- **Тесты (`tests/stage11_webui_tuner.rs`)**: 6 интеграционных тестов по полному циклу `Optimize`, `Bench`, отмене, вытеснению `Game Lock`/`Auto-Yield`, безопасности `401`/`403` и офлайн-проверке `dashboard.html`.

## [0.8.0] - 2026-12-24

### Added
- **Model Discovery Config (`src/config.rs`, `config.example.toml`)**:
  - Added optional `[discovery]` section with `#[serde(default)]` defaults and 100% backward compatibility: `scan_dirs`, `download_dir` (falls back to `scan_dirs[0]`), `max_scan_depth` (`3`), `default_backend` (`"llama_cpp"`), `default_ctx` (`16384`), `hf_endpoint` (`"https://huggingface.co"`), `hf_token_env` (`"HF_TOKEN"` — env-only, never logged or returned in `/admin/status`), and `verify_sha256` (`true`).
- **Shared GGUF Header Reader (`src/gguf.rs`)**:
  - Extracted `parse_gguf_header_from_reader<R: Read + Seek>(reader, total_file_bytes, shard_count, mmproj_bytes)` returning `HeaderTruncated` (via `is_header_truncated`) on short buffers/seeks, sharing `assemble_model_info` with `GgufModelInfo::parse` without duplicating parsing logic. Added `parse_gguf_file`, `GgufMetadata`, and exported split/`mmproj`/`imatrix` filename helpers.
- **Local Auto-Scanner & Dynamic Catalog (`src/discovery/{mod.rs, types.rs, local.rs, catalog.rs}`)**:
  - Recursive scanner (`spawn_blocking`) ignoring `.part`/`.tmp`/hidden/`imatrix`, grouping case-insensitive split shards (`*-00001-of-0000N.gguf`) with `missing_shards` detection, auto-attaching `mmproj*.gguf` (sole projector or longest common prefix), caching metadata by `(canonical_path, modified_unix_sec, total_bytes)`, and enforcing `config.toml` precedence on ID or canonical path collision.
  - Thread-safe `ModelCatalog` (`Arc<RwLock<...>>`) integrated into `Supervisor`, `/v1/models`, `/v1/chat/completions`, `/admin/load`, `/admin/status`, `/admin/predict`, and CLI `bench` / `optimize` / `predict`.
- **Hugging Face Discover & Remote `Range` Inspection (`src/discovery/huggingface.rs`)**:
  - Offline-first curated recommendations (`Qwen`, `Gemma`, `Llama`, `DeepSeek`, `Mistral`, 4B–70B) sorted and highlighted for `HardwareProfile::primary_vram_tier()`.
  - Explicit-only HF search API (`15s` timeout, optional Bearer token from `hf_token_env`) and repo tree inspection grouping split shards and `mmproj` files.
  - Remote GGUF header probing via HTTP `Range` (`2 MiB` → single `8 MiB` retry on `HeaderTruncated`, 15-min in-memory TTL cache, streaming cap even on `200 OK`), proportional split-header weight scaling, `Solver v2` + `PerformanceModel` scoring, and honest size-based fallback (`estimated_without_header = true`).
  - `FitVerdict` (`AllGpu`, `HybridOptimal`, `PartialOffload`, `TightSwapRisk`, `TooLarge`): viable sparse MoE `PartialMoeOffload` / `HybridMoeCache` / `MoeDynamicCache` plans running via `mmap` with `headroom >= 0` and `ram_offload <= total_ram * 2.5` are reported as `TightSwapRisk` (`Swap Risk`) instead of `TooLarge`, while Dense and VRAM-exceeding/failed plans stay `TooLarge`.
- **Resumable Download Manager (`src/discovery/downloader.rs`)**:
  - Single-active sequential queue (`DownloadManager`) with strict path-traversal/symlink rejection, `canonicalize` containment inside `download_dir`, pre-flight free disk space check (`total_bytes + 2 GiB`, Windows `GetDiskFreeSpaceExW` / Unix `statvfs`) inside `spawn_blocking`, `.part` HTTP `Range` resume (`206` append / `200` restart), pure-Rust `sha2` SHA256 verification before atomic rename, immediate cancellation via `watch::Receiver<bool>`, lazy worker startup, and automatic `ModelCatalog::rescan_async()` on completion.
- **CLI, Admin API & Web UI `Discover` Tab (`src/main.rs`, `src/proxy/routes.rs`, `src/assets/dashboard.html`)**:
  - Added CLI subcommands `scan [--dir] [--json]`, `discover [--query] [--repo] [--limit] [--json]`, and `pull <org/repo> --quant <name> [--with-mmproj] [--dir]`.
  - Added `POST /admin/models/rescan`, `GET /admin/discover/recommended`, `GET /admin/discover/search`, `GET /admin/discover/inspect`, `GET /admin/downloads`, `POST /admin/downloads/start` (`202 Accepted`), and `POST /admin/downloads/cancel` under `auth_middleware` + fail-closed `admin_localhost_only`.
  - Extended `GET /admin/status` with `models[].source`, `models[].fit_verdict` (also populated during `predict_model_async` warmup), and `discovery: { scan_dirs_count, download_dir_configured, active_downloads }`.
  - Added `Dashboard` | `Discover` tab switcher (active DL counter), `Rescan Local` button, `AUTO` / `CONFIG` badges, offline-themed `Discover` tab (banner, search, family filters, expandable quant table with `FitVerdict`/VRAM/RAM/`tok/s`/`mmproj`/`Download`, and live `Active & Recent Downloads` progress + `Cancel` + toast). Zero external `http://`/`https://` links.
- **TLS Strategy (`Cargo.toml`)**: configured `reqwest` with `native-tls` on Windows (OS SChannel, no C compilation) and `rustls-tls` on Unix (no system OpenSSL dev dependency).
- **Tests (`tests/stage10_discovery.rs`)**: added 7 tests covering local scanner, `HeaderTruncated` reader, remote `Range` GGUF parsing + fallback, multi-shard SHA256 downloader + resume + path traversal + cancel, admin security (fail-closed `403` / `401`), and `FitVerdict` MoE `mmap` classification.

### Русский (v0.8.0)

#### Добавлено
- **Конфигурация `[discovery]` (`src/config.rs`, `config.example.toml`)**: опциональная секция с `#[serde(default)]` (`scan_dirs`, `download_dir`, `max_scan_depth`, `default_backend`, `default_ctx`, `hf_endpoint`, `hf_token_env`, `verify_sha256`), 100% обратная совместимость.
- **Общий парсер заголовков GGUF (`src/gguf.rs`)**: выделен `parse_gguf_header_from_reader<R: Read + Seek>` с ошибкой `HeaderTruncated` без дублирования логики `GgufModelInfo::parse`.
- **Локальный автосканер и динамический каталог (`src/discovery/`)**: группировка split-шардов с `missing_shards`, автопривязка `mmproj`, инкрементальный кэш по `mtime`/размеру, приоритет `config.toml`, интеграция `ModelCatalog` в `Supervisor`, `/v1/*`, `/admin/*` и CLI (`bench`, `optimize`, `predict`).
- **Hugging Face Discover и `Range`-инспекция (`src/discovery/huggingface.rs`)**: offline-first рекомендации под `VramTier`, поиск, дерево репозитория, чтение заголовка через HTTP `Range` (`2 MiB` → `8 MiB` retry, TTL 15 мин), оценка `Solver v2` + `PerformanceModel` и фолбэк `estimated_without_header = true`. Уточнён `FitVerdict`: рабочие разреженные MoE-планы `PartialMoeOffload` через `mmap` (до `total_ram * 2.5`) получают `TightSwapRisk` (`Swap Risk`) вместо `TooLarge`.
- **Возобновляемый `DownloadManager` (`src/discovery/downloader.rs`)**: очередь на 1 активную загрузку, защита от path traversal/симлинков, проверка места (`+ 2 GiB`, `GetDiskFreeSpaceExW` / `statvfs`), докачка `.part`, проверка SHA256 (`sha2`), мгновенная отмена и автообновление `ModelCatalog`.
- **CLI, Admin API и вкладка `Discover` в Web UI**: команды `scan`, `discover`, `pull`, маршруты `/admin/models/rescan`, `/admin/discover/*`, `/admin/downloads/*` под `auth_middleware` + fail-closed `admin_localhost_only`, поля `source`/`fit_verdict`/`discovery` в `/admin/status` и полная вкладка `Discover` в `src/assets/dashboard.html` (без внешних ссылок).
- **Тесты (`tests/stage10_discovery.rs`)**: 7 тестов на локальном моковом `axum`-сервере (вкл. проверку MoE `mmap` → `TightSwapRisk`).

## [0.7.0] - 2026-12-24

### Added
- **VRAM Tier Classification & 4–12+ GB Policies (`src/hardware.rs`, `src/tuner/tier_policy.rs`, `src/solver.rs`, `src/tuner/search_space.rs`)**:
  - Added `VramTier` (`cpu_only`, `entry_4gb`, `budget_6_to_8gb`, `mid_range_10_to_12gb`, `high_end_16_plus_gb`) with explicit `snake_case` serde names, `GpuProfile.vram_tier`, and `HardwareProfile::primary_vram_tier()`.
  - Added `TierTuningPolicy::for_tier(tier, is_windows_wddm, total_ram_mb)` controlling `batch_candidates`, `wddm_headroom_mb`, `max_safe_vram_ratio`, Dense PCIe offload windows (`ngl = 0` CPU-only check when GPU layer ratio `< 0.20` on 4 GB / `< 0.15` on 6–8 GB), MoE `-1/-2` layer offsets, `q4_0` KV prioritization on 4 GB, and `high_ram_pressure` (`[HIGH RAM]`) swap warnings on hosts with `<= 17000 MiB` RAM.
  - Enforced tier `wddm_headroom_mb` physical VRAM ceiling in `solver.rs` when sizing `moe_cache_mib` for `hybrid` and `dynamic_cache` strategies.
- **Pure-Rust `Performance Model` (`src/performance/{mod.rs, features.rs, similarity.rs, regression.rs, model.rs}`)**:
  - Zero C/BLAS/ONNX dependencies: pure `f64` math with `PerfFeatures` (`to_regression_vec() -> [f64; 10]`), weighted hardware/model/config kNN similarity, historical `OOM`/`WddmSpillover` risk estimation, and `11 × 11` weighted Ridge regression (Gaussian elimination with partial pivoting, unregularized bias).
  - Hybrid predictor selecting `ColdStartPrior`, `HistoricalSimilarity`, or `RidgeHybrid` with VRAM residual correction clipped to `[-1500, +1500] MiB`, calibrated `confidence` (`Low` / `Medium` / `High`), and human-readable `rationale`.
- **`ProfileStore` Schema `v1 → v2` Migration (`src/storage/schema.rs`, `src/storage/store.rs`)**:
  - Bumped `PROFILE_STORE_SCHEMA_VERSION` to `2` with seamless `migrate_v1_to_v2` (and `v0 → v1 → v2` chain), preserving all `best_profiles` and `benchmark_history` while backfilling `vram_tier` hints.
  - Added optional performance context fields on `StoredBenchmarkEntry` (`vram_tier`, `total_vram_mb`, `total_ram_mb`, `logical_cores`, `is_windows_wddm`, `features`, `predicted_*`, `prediction_confidence`) and `ProfileStore::history_snapshot()`.
- **`extra_args` Conflict Detector, Auto-Tuner Integration, CLI, Admin API & Web UI**:
  - Added `detect_extra_args_conflicts(extra_args)` warning in `doctor` and `optimize` when user flags override solver-managed options (`-t`, `--threads`, `-tb`, `--threads-batch`, `-b`, `--batch-size`, `-ub`, `--ubatch-size`, `-ngl`, `--n-gpu-layers`, `-ctk`, `--cache-type-k`, `-ctv`, `--cache-type-v`, `-fa`, `--flash-attn`).
  - Integrated `PerformanceModel` ranking, high-confidence Model-Guided Pruning (`TrialStatus::PrunedByModel`, `--no-model-prune`, Baseline `#0` never pruned), and `PredictionAccuracySummary` (`MAPE`/`MAE`) into `AutoTuner`.
  - Added `vram-orchestrator predict --model <id> [--preset <id>] [--store <path>] [--json]` and enriched `optimize --dry-plan` and `doctor` output.
  - Added `gpu.vram_tier` and cached `models[].prediction` in `GET /admin/status` (zero GGUF re-reads on 2.5s polls), `GET /admin/predict?model=<id>` under `auth_middleware` + fail-closed `admin_localhost_only`, and background `spawn_prediction_warmup()` in `serve`.
  - Added compact `Tier` badge in `GPU STATUS` and `Est: ~XX.X tok/s decode · conf: ... (N runs)` (+ OOM warning badge when `oom_risk >= 0.5`) on untuned model cards in `src/assets/dashboard.html`.
- **Tests (`tests/stage9_performance.rs`)**: added 6 integration tests covering tier policies, `v1 → v2` migration, cold-start/similarity/Ridge/OOM risk, Model-Guided Pruning & accuracy summary, `extra_args` conflicts, and `GET /admin/predict` auth/404/status cache.

### Русский (v0.7.0)

#### Добавлено
- **Классификация `VramTier` и тир-политика `4–12+ ГБ` (`src/hardware.rs`, `src/tuner/tier_policy.rs`, `src/solver.rs`, `src/tuner/search_space.rs`)**: добавлен `VramTier` (`cpu_only`, `entry_4gb`, `budget_6_to_8gb`, `mid_range_10_to_12gb`, `high_end_16_plus_gb`), `TierTuningPolicy::for_tier(...)`, проверка границы PCIe-оффлоада (`ngl = 0` на 4–8 ГБ при низкой доле GPU-слоёв), приоритет `q4_0` KV на 4 ГБ, отступы `-1/-2` слоя для MoE, потолок `wddm_headroom_mb` для `moe_cache_mib` в `hybrid`/`dynamic_cache` и предупреждение `[HIGH RAM]`.
- **Pure-Rust `Performance Model` (`src/performance/`)**: взвешенный kNN + `11 × 11` Ridge-регрессия (`f64`, Гаусс с частичным выбором главного элемента) без C/BLAS/ONNX; режимы `ColdStartPrior` / `HistoricalSimilarity` / `RidgeHybrid`, коррекция VRAM `[-1500, +1500] MiB`, оценка `OOM risk`, `confidence` и `rationale`.
- **Миграция `ProfileStore v1 → v2` (`src/storage/`)**: `PROFILE_STORE_SCHEMA_VERSION = 2`, бесшовная миграция `migrate_v1_to_v2` (и `v0 → v1 → v2`), опциональные поля для `PerformanceModel` и `history_snapshot()`.
- **Интеграция в `Auto-Tuner`, CLI, `doctor`, Admin API и Web UI**: `detect_extra_args_conflicts`, ранжирование и `PrunedByModel` (`--no-model-prune`), `PredictionAccuracySummary`, подкоманда `predict`, `GET /admin/predict?model=<id>` (fail-closed `admin_localhost_only` + `api_key`), `gpu.vram_tier` и кэшированный `models[].prediction` в `/admin/status`, бейджи `Tier` и строка `Est` в `dashboard.html`.
- **Тесты (`tests/stage9_performance.rs`)**: 6 интеграционных тестов по всем новым возможностям.

## [0.6.0] - 2026-12-24

### Added
- **Extended Hardware Profiler (`src/vram.rs`, `src/host.rs`, `src/hardware.rs`, `src/doctor.rs`)**:
  - Added NVIDIA CUDA Compute Capability (`compute_capability: Option<(i32, i32)>` via NVML `cuda_compute_capability()`), `vendor`, and `used_bytes` to `VramInfo`, plus `UnavailableVramProvider` for graceful degradation.
  - Added native CPU detection in `src/host.rs` without external subprocesses: `cpu_model` (Windows registry `HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0\ProcessorNameString` via `windows-sys` `Win32_System_Registry`; Linux `/proc/cpuinfo`), `base_freq_mhz`, and runtime `isa_features` (`AVX2`, `FMA`, `AVX512F`).
  - Added thin aggregator `src/hardware.rs` (`HardwareProfile`, `GpuProfile`, `CpuProfile`, `MemoryProfile`, `BackendProfile`, `HardwareFingerprint`) with soft CPU-only fallback when NVML or NVIDIA GPUs are absent.
  - Integrated `HardwareProfile` into `doctor` (text and `--json` outputs).
- **Empirical Benchmark Engine & `bench` CLI (`src/benchmark/`, `src/main.rs`)**:
  - Added modular `src/benchmark/{mod.rs, metrics.rs, runner.rs, engine.rs}` with deterministic prompt generation, `cache_prompt: false` + short `nonce` prefix, exact SSE TTFT tracking (until first non-empty `delta.content` or `delta.reasoning_content`), `SseTimingsInspector` reuse (extended with `prompt_n`), `spawn_blocking` background VRAM/RAM/conflict polling, stderr OOM classification, and guaranteed child cleanup on cancellation/errors.
  - Added `vram-orchestrator bench --model <id> [--preset <id>] [--runs 3] [--prompt-tokens 512] [--gen-tokens 128] [--no-warmup] [--json]`.
  - Tuned warmup (`prompt_tokens.max(128)`, `48` generated tokens) for CPU-offloaded MoE `mmap` stability and distinguished strict cold→warm `mmap` ramps on 2-run clean benchmarks (`cold_mmap_warmup_detected`) from real `background_load_warning` penalties.
- **Pure-Rust Versioned Profile Store (`src/storage/`)**:
  - Added `src/storage/{mod.rs, schema.rs, store.rs}` using pure-Rust versioned JSON (`vram_profiles.json`, `schema_version = 1`, zero C dependencies/`rusqlite`), safe read-only fallback for unknown future schema versions, `migrate_v0_to_v1`, strict `ProfileKey` compatibility matching (hardware fingerprint, GPU, driver, backend version, model fingerprint, context, `mmproj`), bounded 500-entry `benchmark_history`, and atomic writes with `PermissionDenied` retry inside `tokio::task::spawn_blocking`.
- **Coordinate 2-Phase Auto-Tuner & CLI (`src/tuner/`, `src/main.rs`)**:
  - Added `src/tuner/{mod.rs, types.rs, search_space.rs, engine.rs}` with unified Dense/MoE `TuningConfig`, `TuningBudget` (`quick` / `deep`), `TuningGoal` (`balanced` / `max-decode` / `max-prefill`), pre-flight VRAM/RAM checks, OOM/WDDM watermark early pruning, single-GPU serialization, and cancellation-safe history persistence.
  - Reserves at least 2 trial slots for Phase 2 (`threads` & `batch_size`) when `max_trials >= 4` (with unused Phase 1 slots carried over to Phase 2).
  - Added CLI subcommands `vram-orchestrator optimize` (`--model`, `--preset`, `--budget`, `--goal`, `--max-trials`, `--apply`/`--no-apply`, `--dry-plan`, `--store`, `--json`) and `vram-orchestrator profiles list|clear`.
- **Auto-Apply in `serve`, Admin API & Web UI (`src/config.rs`, `src/supervisor/process.rs`, `src/proxy/routes.rs`, `src/assets/dashboard.html`)**:
  - Added optional `[tuner]` config section (`auto_apply_profiles = true`, `profile_store_path = "vram_profiles.json"`).
  - `Supervisor` automatically applies compatible saved `TunedProfile` plans when live VRAM/RAM headroom permits, safely falls back to `solver.rs` when VRAM is tighter, and auto-disables profiles if `WddmGuard` detects spillover (`vram_check` or `speed_drop`).
  - Added `GET /admin/profiles`, `POST /admin/profiles/reset`, `models[].tuned` / `tuned_summary`, and `launch_plan.tuned_applied` / `tuned_profile_id` / `tuned_speedup_pct` (protected by existing `auth_middleware` and fail-closed `admin_localhost_only`).
  - Updated embedded `dashboard.html` with `TUNED` badge, measured speed summary, profile reset button, and `Tuned Profile Applied` banner.
- **Tests (`tests/stage7_benchmark.rs`, `tests/stage8_tuner.rs`)**: added integration tests covering CPU-only fallback, medians/cold-mmap ramp vs background load warning, OOM classification, mock SSE benchmarking/cancellation, `ProfileStore`, `SearchSpace` Phase 2 slot reservation, `AutoTuner` goal selection/OOM pruning/cancellation, `Supervisor` auto-apply/fallback/spillover-disable, and Admin API auth.

### Русский (v0.6.0)

#### Добавлено
- **Расширенный `HardwareProfile` (`src/vram.rs`, `src/host.rs`, `src/hardware.rs`, `src/doctor.rs`)**: сбор CUDA Compute Capability (`cuda_compute_capability()`), `vendor`, `used_bytes`, определение модели CPU (реестр Windows через `windows-sys` / Linux `/proc/cpuinfo`), базовой частоты и ISA-флагов (`AVX2`, `FMA`, `AVX512F`), стабильный `HardwareFingerprint` и мягкий фолбэк в CPU-профиль при отсутствии NVML/NVIDIA GPU; всё отображается в `doctor` (текст и `--json`).
- **Эмпирический `Benchmark Engine` и CLI `bench` (`src/benchmark/`, `src/main.rs`)**: детерминированный промпт + `cache_prompt: false` + `nonce`, точный замер TTFT по `delta.content` / `delta.reasoning_content`, переиспользование `SseTimingsInspector` (`prompt_n`), фоновый поллер через `spawn_blocking`, классификация OOM, гарантированная очистка `llama-server`. Увеличен прогрев для MoE/`mmap` (`>= 128` prompt, `48` gen tokens), а чистый холодный→тёплый `mmap`-разгон на 2 прогонах без чужих GPU-процессов помечается отдельным полем `cold_mmap_warmup_detected` без штрафа `* 0.97`.
- **Pure-Rust `Profile Store` (`src/storage/`)**: версионированный JSON (`vram_profiles.json`, `schema_version = 1`, без `rusqlite`/C-зависимостей), безопасный read-only фолбэк для будущих версий схемы, `migrate_v0_to_v1`, строгий `ProfileKey`, кольцевой буфер `benchmark_history` (500 записей), атомарная запись с retry `PermissionDenied` в `tokio::task::spawn_blocking`.
- **Координатный 2-фазный `Auto-Tuner` и CLI `optimize` / `profiles` (`src/tuner/`, `src/main.rs`)**: единый `TuningConfig` для Dense и MoE, бюджеты `quick`/`deep`, цели `balanced`/`max-decode`/`max-prefill`, резервирование минимум 2 слотов под Фазу 2 при `max_trials >= 4`, предпроверка VRAM/RAM, раннее отсечение по OOM/WDDM watermark, сохранение истории при отмене, `--dry-plan`, `profiles list|clear`.
- **Автоприменение в `serve`, Admin API и Web UI**: секция `[tuner]` в конфиге, автоприменение совместимых профилей в `Supervisor` (с безопасным откатом на `solver.rs` при нехватке живой VRAM и автоотключением при WDDM spillover), маршруты `GET /admin/profiles` и `POST /admin/profiles/reset` под `auth_middleware` + fail-closed `admin_localhost_only`, бейдж `TUNED`, кнопка сброса профиля и плашка `Tuned Profile Applied` в `dashboard.html`.
- **Тесты (`tests/stage7_benchmark.rs`, `tests/stage8_tuner.rs`)**: покрытие фолбэка без NVML, медиан/cold-mmap/warning, OOM, SSE/cancel, `ProfileStore`, резервирования Фазы 2, `AutoTuner`, автоприменения/отката/автоотключения и авторизации Admin API.

## [0.5.0] - 2026-12-24

### Added
- **Embedded Offline Web UI Dashboard (`src/assets/dashboard.html`, `src/proxy/routes.rs`)**:
  - Single self-contained dark obsidian/slate HTML/CSS/JS panel embedded directly into the binary via `include_str!` (zero Node.js, bundlers, external CDNs, or `http://`/`https://` references).
  - Served at `GET /` (`Content-Type: text/html; charset=utf-8`, `Cache-Control: no-store`) with `GET /ui` redirecting (`307`) to `/`.
  - Enforces fail-closed `admin_localhost_only` (rejects non-loopback IPs and missing `ConnectInfo<SocketAddr>` with `403 Forbidden`) without requiring `Authorization` on the static HTML; shows an API key modal on `401` from `/admin/status` (stored only in `sessionStorage`, sent as `Authorization: Bearer <token>`, with reset button in header).
  - Displays live GPU/VRAM SVG donut chart (driver version, temperature, GPU index, Auto-Yield badge), active model & preset switcher, host RAM/CPU & thread formula telemetry, 2-column available models grid with real `launch_plan` details, Game Lock & Auto-Yield controls (manual lock duration, live cooldown/TTL timer, NVML process chips), and WDDM Guard 2.0 calibration status & reset.
  - Auto-refreshes every `2.5s` (paused while tab is hidden via `document.visibilityState`), includes toast notifications, and preserves `<select>` values across polls.
- **Expanded `GET /admin/status` telemetry (`src/vram.rs`, `src/supervisor/autoyield.rs`, `src/supervisor/process.rs`, `src/proxy/routes.rs`)**:
  - Added `version`, `gpu.driver_version` (cached at startup), `gpu.temperature_c` (via NVML `TemperatureSensor::Gpu`, safe fallback to `None`), `host` (`ram_total_mb`, `ram_free_mb`, `physical_cores`, `logical_cores`, `auto_threads_t`, `auto_threads_tb`), `models` (`id`, `backend`, `desired_ctx`, `mmproj_enabled`, cached `file_size_gb` via `std::fs::metadata` / `discover_shards`), `auto_yield` (`min_vram_mb`, `release_cooldown_sec`, `force_lock_processes`), `wddm_guard` (`decay_after_clean_runs`, `decay_step_mb`), `launch_plan.strategy`, and `security` (`auth_enabled`, `admin_localhost_only`, never exposing secret values).
- **Detached `POST /admin/load` endpoint (`src/supervisor/process.rs`, `src/proxy/routes.rs`)**:
  - Protected by the same auth and `admin_localhost_only` middleware as other `/admin/*` endpoints.
  - Accepts JSON `{"model": "..."}` or query `?model=...`; returns `404` for unknown models, `503` + `Retry-After` when locked, `200 OK` (`already_ready`) when already loaded, or `202 Accepted` (`loading`) after spawning a detached `tokio::spawn` load that releases its `ModelLease` right after becoming ready.
- **System tray shortcut (`src/tray.rs`, `src/main.rs`)**: added **«Открыть Web UI»** menu item opening `http://127.0.0.1:<port>/` via WinAPI `ShellExecuteW("open")` without a console window flash.
- **Tests (`tests/stage6_webui.rs`)**: added integration tests covering `GET /` / `GET /ui` access control & offline HTML invariants, extended `GET /admin/status` telemetry without secret leaks, and `POST /admin/load` (`404`, `503`, `202` → `ready`, `200 already_ready`).

### Русский (v0.5.0)

#### Добавлено
- **Встроенный офлайн Web UI Dashboard (`src/assets/dashboard.html`, `src/proxy/routes.rs`)**:
  - Автономная тёмная панель (obsidian/slate) в одном HTML/CSS/JS-файле, вшитом через `include_str!` (без Node.js, сборщиков, CDN и внешних ссылок `http://`/`https://`).
  - Доступна по `GET /` (`Content-Type: text/html; charset=utf-8`, `Cache-Control: no-store`), `GET /ui` делает `307`-редирект на `/`.
  - Fail-closed проверка `admin_localhost_only` на `/` и `/ui` (отклоняет не-loopback IP и отсутствие `ConnectInfo` с `403 Forbidden`); статический HTML отдаётся без `Authorization`, при `401` от `/admin/status` открывается модальное окно ввода API-ключа (`sessionStorage`, `Authorization: Bearer <token>`, кнопка сброса ключа).
  - Карточки GPU/VRAM (SVG donut chart, драйвер, температура, индекс), активная модель и пресеты, телеметрия RAM/CPU/потоков, сетка моделей с реальным `launch_plan`, Game Lock & Auto-Yield (длительность ручной блокировки, живой таймер, чипы процессов NVML), WDDM Guard 2.0 со сбросом калибровки. Автообновление раз в `2.5 с` с паузой на скрытой вкладке и toast-уведомлениями.
- **Расширенная телеметрия `GET /admin/status` (`src/vram.rs`, `src/supervisor/autoyield.rs`, `src/supervisor/process.rs`, `src/proxy/routes.rs`)**: добавлены `version`, `gpu.driver_version` (кэш при старте), `gpu.temperature_c`, `host`, `models` (кэшированный `file_size_gb` через `std::fs::metadata` / `discover_shards`), расширенные `auto_yield` и `wddm_guard`, `launch_plan.strategy` и `security` (без значений ключей).
- **Эндпоинт `POST /admin/load` (`src/supervisor/process.rs`, `src/proxy/routes.rs`)**: принимает JSON или query `?model=...`, возвращает `404` / `503` + `Retry-After` / `200 already_ready` / `202 loading` с отвязанной загрузкой через `tokio::spawn` и освобождением lease после готовности.
- **Пункт «Открыть Web UI» в системном трее (`src/tray.rs`, `src/main.rs`)**: открывает `http://127.0.0.1:<port>/` через WinAPI `ShellExecuteW("open")` без окна консоли.
- **Тесты (`tests/stage6_webui.rs`)**: добавлены интеграционные тесты для `/`, `/ui`, расширенного `/admin/status` и `/admin/load`.

## [0.4.1] - 2026-12-24

### Fixed
- **`PartialLayers` `-ngl` output layer offset (`src/solver.rs`)**: kept `output.weight` (`output_bytes`) in the mandatory `fixed_non_layer` GPU budget and preserved `gpu_layers: fit_ngl` / `plan.ngl` for reports, while emitting `-ngl <fit_ngl + 1>` when `fit_ngl > 0` (`0` when `fit_ngl == 0`) to match `llama.cpp` counting the GPU-resident output layer in `-ngl`. Added unit test coverage for both `fit_ngl > 0` and `fit_ngl == 0`.
- **Fail-closed `admin_localhost_only` without `ConnectInfo` (`src/proxy/routes.rs`, `tests/stage5_v040.rs`)**: rejected `/admin/*` requests with `403 Forbidden` (`type: "permission_error"`) when `admin_localhost_only = true` and `ConnectInfo<SocketAddr>` is absent from request extensions. Updated direct `oneshot` admin tests to attach loopback `ConnectInfo` and added a regression test.
- **Preset ID case normalization (`src/config.rs`, `src/supervisor/process.rs`, `tests/stage5_v040.rs`)**: normalized `[[presets]]` IDs via `trim().to_ascii_lowercase()` during validation (rejecting case-variant duplicates such as `"Gaming"` / `"gaming"`), in `resolved_presets()`, and on preset lookup/switching in `set_preset` / `POST /admin/preset`. Added unit and integration tests.
- **Non-blocking WDDM calibration persistence (`src/supervisor/wddm.rs`, `src/supervisor/process.rs`)**: moved temp-file write and `PermissionDenied` retry `rename` (with `50ms` sleep) off Tokio async workers into `tokio::task::spawn_blocking` using snapshot serialization under a short lock and sequence-guarded serialized writes, while keeping synchronous `save_atomic()` for unit tests and adding `save_async()`.

### Русский (v0.4.1)

#### Исправлено
- **Учёт выходного слоя в `-ngl` для `PartialLayers` (`src/solver.rs`)**: вес `output.weight` (`output_bytes`) подтверждён в обязательном GPU-бюджете `fixed_non_layer` до цикла `fit_ngl`; в отчёте/плане сохраняется `gpu_layers: fit_ngl`, а во флаг `-ngl` передаётся `fit_ngl + 1` при `fit_ngl > 0` (`0` при `fit_ngl == 0`), как требует `llama.cpp`. Добавлен unit-тест для обоих случаев.
- **Fail-closed проверка `admin_localhost_only` без `ConnectInfo` (`src/proxy/routes.rs`, `tests/stage5_v040.rs`)**: при отсутствии `ConnectInfo<SocketAddr>` в extensions и `admin_localhost_only = true` запросы на `/admin/*` теперь отклоняются с `403 Forbidden` (`type: "permission_error"`). Существующие `oneshot`-тесты обновлены loopback `ConnectInfo`, добавлен отдельный регрессионный тест.
- **Нормализация регистра ID пресетов (`src/config.rs`, `src/supervisor/process.rs`, `tests/stage5_v040.rs`)**: нормализация `trim().to_ascii_lowercase()` добавлена при валидации `[[presets]]` (отклонение дубликатов вроде `"Gaming"` / `"gaming"`), в `resolved_presets()` и при переключении через `set_preset` / `POST /admin/preset`. Добавлены unit- и интеграционные тесты.
- **Неблокирующее сохранение калибровки WDDM (`src/supervisor/wddm.rs`, `src/supervisor/process.rs`)**: синхронные `std::fs::*` и `std::thread::sleep(50ms)` убраны с воркеров Tokio — снапшот сериализуется под коротким локом, а атомарная запись во временный файл с retry `rename` выполняется в `tokio::task::spawn_blocking` (с защитой от гонок и устаревших перезаписей). Синхронный `save_atomic()` сохранён для unit-тестов, добавлен `save_async()`.

## [0.4.0] - 2026-12-24

### Added
- **Network authentication & `/admin/*` protection (`src/config.rs`, `src/proxy/routes.rs`, `src/main.rs`, `src/doctor.rs`, `scripts/install.ps1`)**:
  - Added optional `[server]` fields with `#[serde(default)]`: `api_key`, `admin_api_key`, and `admin_localhost_only = true`.
  - Added `env:VAR_NAME` resolution for API keys and redacted `Debug` formatting so secrets never leak in logs, `/admin/status`, or `doctor`.
  - Added Axum `auth_middleware` accepting `Authorization: Bearer <token>` or `x-api-key: <token>` with constant-time comparison (`constant_time_eq`), OpenAI-compatible `401 Unauthorized` (`type: "authentication_error"`), `403 Forbidden` for non-loopback `/admin/*` access via `ConnectInfo<SocketAddr>`, and a minimal public `GET /health` (`{"status":"ok"}`).
  - Added startup and `doctor` warnings when `server.host` is non-loopback without `api_key`.
  - Updated `scripts/install.ps1` to gracefully fall back to stopping the scheduled task when `/admin/unload` returns `401 Unauthorized`.
- **Multimodal projector (`--mmproj`) support (`src/config.rs`, `src/gguf.rs`, `src/solver.rs`, `src/supervisor/process.rs`, `src/doctor.rs`, `src/main.rs`)**:
  - Added optional `[[models]]` fields: `mmproj_path: Option<PathBuf>` and `mmproj_offload_cpu: bool` (`false`).
  - Added `estimate_mmproj_bytes()` parsing GGUF tensor totals with file-size fallback.
  - Added `MMPROJ_VISION_RESERVE_BYTES` (`256 MiB`) and `MmprojSpec`: GPU-resident projectors reserve `mmproj_bytes + 256 MiB` **before** MoE layer split and KV cache choice; CPU-offloaded projectors add `mmproj_bytes` to `host_offload_bytes` and emit `--no-mmproj-offload`.
  - Exposed `mmproj_enabled`, `mmproj_vram_mb`, and `mmproj_offload_cpu` in `SolveResult`, `dry-run` (plus `--mmproj` / `--mmproj-offload-cpu` CLI flags), and `GET /admin/status` (`launch_plan`).
  - Extended `doctor` to verify `--mmproj` and `--no-mmproj-offload` backend flags and check `mmproj_path` existence (with `<USER_HOME>` redaction).
- **Quick context/mode presets (`src/config.rs`, `src/supervisor/process.rs`, `src/proxy/routes.rs`, `src/tray.rs`)**:
  - Added optional `[[presets]]` config section with 3 built-in defaults (`max_speed` 16k `q8_0`, `balanced` 32k `q8_0`, `long_ctx` 64k `q8_0`/`q4_0`) plus virtual `"default"`.
  - Added `active_preset` in `RuntimeSnapshot`, `Supervisor::set_preset(id, unload_active)`, `POST /admin/preset` (JSON or `?preset=...`, `400` on unknown ID), and `active_preset` / `available_presets` in `GET /admin/status`.
  - Added **«Пресет режима»** submenu with checkmarks in the Windows system tray (calls `set_preset` directly, bypassing HTTP auth) and displays non-default preset labels in the tooltip (within `127` UTF-16).
- **Tests (`tests/stage5_v040.rs`)**: added 7 tests covering auth middleware, `env:VAR` secrets, `admin_localhost_only`, `mmproj` GPU/CPU budgeting and fallback, preset switching/unloading/validation, `doctor` warnings, and tray tooltip formatting.

### Русский (v0.4.0)

#### Добавлено
- **Сетевая авторизация и защита `/admin/*` (`src/config.rs`, `src/proxy/routes.rs`, `src/main.rs`, `src/doctor.rs`, `scripts/install.ps1`)**:
  - Добавлены опциональные поля `[server]`: `api_key`, `admin_api_key`, `admin_localhost_only = true` с поддержкой `env:VAR_NAME` и маскировкой в `Debug`.
  - Реализован Axum `auth_middleware` (`Authorization: Bearer` и `x-api-key`, константное сравнение `constant_time_eq`, публичный минимальный `GET /health`, `401` `authentication_error`, `403` для не-loopback IP на `/admin/*` через `ConnectInfo<SocketAddr>`).
  - Добавлены предупреждения в `doctor` и при старте `serve` для non-loopback `host` без `api_key`.
  - Обновлён `scripts/install.ps1`: при `401` от `/admin/unload` корректный фолбэк на остановку задачи без падения деплоя.
- **Поддержка мультимодальности `--mmproj` (`src/config.rs`, `src/gguf.rs`, `src/solver.rs`, `src/supervisor/process.rs`, `src/doctor.rs`, `src/main.rs`)**:
  - Добавлены поля `mmproj_path` и `mmproj_offload_cpu` в `[[models]]`, парсер веса `estimate_mmproj_bytes()` (GGUF header → фолбэк на размер файла).
  - Учёт `mmproj_bytes + 256 MiB` в обязательном GPU-бюджете **до** MoE-сплита и выбора KV-кэша (или в `host_offload_bytes` с флагом `--no-mmproj-offload` при выносе на CPU).
  - Поля `mmproj_enabled`, `mmproj_vram_mb`, `mmproj_offload_cpu` в `SolveResult`, `dry-run` (плюс флаги `--mmproj` / `--mmproj-offload-cpu`) и `GET /admin/status` (`launch_plan`).
  - В `doctor` добавлены проверки флагов `--mmproj` / `--no-mmproj-offload` и существования `mmproj_path`.
- **Быстрые пресеты контекста и режима (`src/config.rs`, `src/supervisor/process.rs`, `src/proxy/routes.rs`, `src/tray.rs`)**:
  - Секция `[[presets]]` с 3 встроенными пресетами (`max_speed`, `balanced`, `long_ctx`) и виртуальным `"default"`.
  - `POST /admin/preset`, поля `active_preset` / `available_presets` в `GET /admin/status` и подменю **«Пресет режима»** в системном трее (локальный вызов в обход HTTP-авторизации, отображение активного пресета в tooltip).
- **Тесты (`tests/stage5_v040.rs`)**: 7 новых тестов для авторизации, `mmproj`, пресетов, `doctor` и tooltip трея.

## [0.3.1] - 2026-12-24

### Fixed
- **Detached model loading & RAII phase guards (`src/proxy/routes.rs`, `src/supervisor/process.rs`, `src/main.rs`)**:
  - Moved `acquire_with_options` into a detached `tokio::spawn` task so HTTP client disconnects or short timeouts during slow cold starts no longer drop the load future or leave the supervisor stuck in `state = "loading"`.
  - Added `shutting_down` + `Supervisor::request_shutdown()` wired into Axum's graceful shutdown handler so `Game Lock`, `POST /admin/lock`, `POST /admin/unload`, and server shutdown all cancel background loads immediately via `cancel_tx`.
  - Added RAII Drop guards (`LoadingPhaseGuard`, `SwitchingOutGuard`, `UnloadingToIdleGuard`) so sudden future cancellation or panic never leaves `state = "loading"`, `state = "unloading"`, or `switching_out = true` stuck.
- **Layer-wise KV cache in `PartialLayers` & MoE degradation priority (`src/solver.rs`)**:
  - Updated the `PartialLayers` fallback loop to account for KV cache and recurrent state per GPU layer (matching `llama.cpp`'s reverse output-side offload order) instead of requiring full-model KV cache in VRAM upfront.
  - Updated MoE solver priority to iterate `ctx_candidates` outside the strategy loop so preserving `target_context` (`desired_ctx`) in `PartialMoeOffload` (with preferred KV) takes precedence over shrinking context to `min_ctx` / `q4_0` solely for `AllGpu`.
- **Linux full process names (`src/supervisor/autoyield.rs`)**: on Linux, read `/proc/<pid>/exe` via `read_link` (taking `file_name()` and stripping any trailing `" (deleted)"` suffix) with fallback to `/proc/<pid>/comm`, preventing 15-byte truncation.
- **Port-race retry (`src/supervisor/process.rs`)**: retry up to 2 times with a new free local port if `llama-server` exits within the first 2 seconds due to a port-in-use bind error (never retries when cancelled via `cancel_rx`).
- **Proxy comment (`src/proxy/routes.rs`)**: corrected misleading `// Forward authorization/accept headers` comment (only `Accept` is forwarded; `Authorization` is intentionally withheld pending `api_key` support in `v0.4.0`).

### Added
- **WDDM calibration decay & manual reset (`src/config.rs`, `src/supervisor/wddm.rs`, `src/supervisor/process.rs`, `src/proxy/routes.rs`)**:
  - Added optional `[wddm_guard]` fields with `#[serde(default)]`: `decay_after_clean_runs = 5` and `decay_step_mb = 128`. Tracks consecutive clean sessions per key (reset to `0` on any `bump()`) and decays `extra_reserve_mb` down to `0` (removing the entry from `overrides_mb`).
  - Added `POST /admin/calibration/reset` (optional `?model=<id>` clears one model and its architecture override; without it clears all `overrides_mb`, `baseline_gen_tok_s`, and `clean_runs` and persists immediately).
  - Added up to 3 retry attempts (50 ms delay) on `std::fs::rename` `PermissionDenied` when saving `vram_calibration.json` on Windows.

### Русский (v0.3.1)

#### Исправлено
- **Отвязка загрузки модели от HTTP-запроса и RAII-гарды (`src/proxy/routes.rs`, `src/supervisor/process.rs`, `src/main.rs`)**:
  - Вызов `acquire_with_options` вынесен в отдельную задачу `tokio::spawn`, чтобы обрыв соединения или короткий таймаут HTTP-клиента во время холодного старта не отбрасывал future загрузки и не оставлял супервизор зависшим в `state = "loading"`.
  - Добавлены `shutting_down` и `Supervisor::request_shutdown()`, подключённые к graceful shutdown Axum (включая выход из трея): `Game Lock`, `POST /admin/lock`, `POST /admin/unload` и остановка сервера мгновенно отменяют фоновую загрузку через `cancel_tx`.
  - Добавлены RAII Drop-гарды (`LoadingPhaseGuard`, `SwitchingOutGuard`, `UnloadingToIdleGuard`), чтобы при внезапной отмене future или панике ни `state = "loading"`, ни `state = "unloading"`, ни `switching_out = true` не оставались зависшими.
- **Послойный KV-кэш в `PartialLayers` и порядок деградации MoE (`src/solver.rs`)**:
  - В fallback-цикле `PartialLayers` память KV-кэша и recurrent state теперь считается послойно (в обратном порядке с output-конца, как в `llama.cpp`), а не за все слои модели целиком.
  - Для MoE-моделей внешний цикл переставлен на `ctx_candidates`: сохранение целевого контекста `desired_ctx` в `PartialMoeOffload` (с предпочтительным KV) имеет приоритет над агрессивным урезанием контекста до `min_ctx` / `q4_0` ради `AllGpu`.
- **Полные имена процессов на Linux (`src/supervisor/autoyield.rs`)**: чтение `/proc/<pid>/exe` через `read_link` (`file_name()` с удалением суффикса `" (deleted)"`) и фолбэком на `/proc/<pid>/comm`, чтобы имена длиннее 15 байт не обрезались.
- **Защита от гонки порта (`src/supervisor/process.rs`)**: до 2 ретраев выбора нового свободного порта, если `llama-server` завершился в первые 2 с из-за занятого порта (не ретраится при отмене через `cancel_rx`).
- **Комментарий прокси (`src/proxy/routes.rs`)**: уточнён комментарий про пересылку заголовков (пересылается только `Accept`; `Authorization` намеренно не пробрасывается в локальный `llama-server` до внедрения `api_key` в `v0.4.0`).

#### Добавлено
- **Плавный спад калибровки WDDM и ручной сброс (`src/config.rs`, `src/supervisor/wddm.rs`, `src/supervisor/process.rs`, `src/proxy/routes.rs`)**:
  - Добавлены опциональные поля `[wddm_guard]` с `#[serde(default)]`: `decay_after_clean_runs = 5` и `decay_step_mb = 128`. Ведётся счётчик чистых запусков per-model (сбрасывается в `0` при любом `bump()`); при достижении `0` запись удаляется из `overrides_mb`.
  - Добавлен эндпоинт `POST /admin/calibration/reset` (опциональный `?model=<id>` сбрасывает одну модель и её архитектурный override; без параметра очищает все `overrides_mb`, `baseline_gen_tok_s` и `clean_runs` с сохранением файла).
  - Добавлен retry до 3 попыток с паузой `50 ms` при `ErrorKind::PermissionDenied` на `std::fs::rename` при сохранении `vram_calibration.json` на Windows.

## [0.3.0] - 2026-12-24

### Added
- **Game Lock & Cancel Mid-Load (`src/supervisor/gamelock.rs`, `src/supervisor/autoyield.rs`, `src/supervisor/process.rs`, `src/proxy/routes.rs`, `src/tray.rs`)**:
  - Thread-safe `GameLockState` (`Unlocked`, `AutoLocked`, `ManualLocked`) with `release_cooldown_sec` (default `15s`) against launcher → anti-cheat → game reload loops and optional TTL for manual lock.
  - `[auto_yield]` options: `lock_on_conflict = true`, `min_vram_mb = 250`, `release_cooldown_sec = 15`, `force_lock_processes = []` (checked via WinAPI `CreateToolhelp32Snapshot` on Windows, zero external tools), and `allow_force_header = true`.
  - Mid-load cancellation via `watch::channel` + `tokio::select!` in `LlamaServerRunner::start_cancellable`, killing `llama-server` immediately on Game Lock / `/admin/lock` / `/admin/unload` and unblocking waiting clients with `503`.
  - OpenAI-compatible `503 Service Unavailable` + `Retry-After` (`type`/`code: "gpu_locked"`, `mode`, `reasons`), `X-Force-Load: true` bypass (for `AutoLocked` only), `POST /admin/lock`, `POST /admin/unlock`, and `game_lock` in `GET /admin/status`.
  - Native tray **Locked** icon (purple `#9333EA`), **Game Lock** toggle menu item, and reason/cooldown tooltip.
- **WDDM Guard 2.0 & live `tok/s` telemetry (`src/proxy/routes.rs`, `src/supervisor/wddm.rs`, `src/supervisor/process.rs`, `src/tray.rs`)**:
  - Zero-buffering `SseTimingsInspector` for streaming SSE (handles lines split across TCP chunks) and JSON `timings` parser for non-stream responses (`prompt_per_second`, `predicted_per_second`, `predicted_n`).
  - `[wddm_guard]` options: `speed_drop_detection = true`, `speed_drop_ratio = 0.35`, `speed_drop_min_tokens = 32`, `speed_drop_consecutive = 2`.
  - Persistent per-model `baseline_gen_tok_s` (EMA, `alpha = 0.2`) in `vram_calibration.json` (backward-compatible with existing files). Triggers `spillover_suspected_on_current = true` (`spillover_reason = "speed_drop"`) and bumps `extra_reserve_mb` after consecutive slow responses.
  - Added `telemetry` (`last_prompt_tok_s`, `last_gen_tok_s`, `baseline_gen_tok_s`, `speed_drop_streak`) in `GET /admin/status` and live `{tok/s}` in the tray tooltip.
- **Background Preload (`src/config.rs`, `src/supervisor/process.rs`, `src/main.rs`)**: optional `server.preload_model` and `server.preload_delay_sec = 15`; skipped automatically when Game Lock is active or a model is already loading/loaded, cancellable mid-load.
- **Multi-GPU selection (`src/vram.rs`, `src/config.rs`, `src/supervisor/process.rs`)**: `solver.gpu_index: Option<u32>` defaults to auto-selecting the NVIDIA GPU with maximum total VRAM (`0` on single-GPU systems), propagates `CUDA_DEVICE_ORDER=PCI_BUS_ID` + `CUDA_VISIBLE_DEVICES=<idx>` on multi-GPU hosts, and exposes `gpu.index` in `GET /admin/status`.
- **Diagnostic CLI `doctor [--json]` (`src/doctor.rs`, `src/main.rs`)**: reports NVML driver/GPUs/processes, host RAM/CPU and `-t`/`-tb` formula, backend binary version and `--help` flag support, `config.toml` validation warnings, and per-model `dry-run` plans. Text output masks the user's home directory to `<USER_HOME>`.
- **Hygiene**: added `REPORT*.md` to `.gitignore`.

### Fixed
- Suppressed the `auto_yield.min_free_vram_mb` free-VRAM floor trigger during `Loading` / `Unloading` phases so the orchestrator never cancels its own `llama-server` mid-load while allocating VRAM (foreign named processes and `force_lock_processes` still cancel immediately).
- Added a startup and `doctor` warning when `auto_yield.enabled && auto_yield.min_free_vram_mb >= solver.safety_margin_mb`, and updated `config.example.toml` defaults to `min_free_vram_mb = 256` vs `safety_margin_mb = 512`.

## [0.2.0] - 2026-12-23

### Added
- **Built-in MTP / `nextn` layer separation (`src/gguf.rs`)**: added `has_mtp`, `mtp_layer_indices`, and `mtp_bytes` (full layer footprint including attention, projections, norms, and experts). Excluded MTP layers from `moe_layer_bytes` so `total_moe_layers` reflects main MoE blocks (`40` instead of `41` on Qwen4-35B-A3B) and active MTP heads are never overridden to CPU via `-ot`.
- **Host RAM & CPU telemetry (`src/host.rs`)**: added `HostTelemetry` (`RealHostTelemetry` via `GlobalMemoryStatusEx` + `GetLogicalProcessorInformationEx` on Windows and `/proc/meminfo` + sysfs topology on Unix; zero extra DLLs) and `MockHostTelemetry`.
- **Solver v2 MoE strategies & MTP budgeting (`src/config.rs`, `src/solver.rs`)**:
  - `moe_strategy = "auto" | "static_partial" | "dynamic_cache" | "hybrid"` (`auto` defaults to `static_partial`).
  - `moe_cache_cpu_share`, `moe_cache_mib`, `enable_mtp = "auto" | "on" | "off"`, `mtp_draft_n_max = 3`, `auto_threads = true`, and manual `threads` / `threads_batch` (all configurable globally and per model).
  - `enable_mtp = "auto"` enables MTP **only when `cpu_moe_layers == 0`** (avoids draft verification overhead on CPU-offloaded MoE layers; `"on"` still forces MTP).
  - Auto CPU thread tuning: `-tb = max(physical_cores, logical_cores - 2)` and `-t = min(tb, physical_cores + smt_bonus)` (`-t 8 -tb 10` on 6C/12T).
  - Host RAM Guard: computes `host_offload_bytes`, `host_active_moe_bytes`, `available_ram_bytes`, and `ram_warning` (thresholds `> available_ram` and `> 1.2x available_ram`).
- **Telemetry & CLI output (`src/main.rs`, `src/supervisor/process.rs`)**: exposed `mtp_enabled`, `mtp_draft_n_max`, `moe_cache_mib`, `moe_cache_cpu_share`, `threads`, `threads_batch`, `host_offload_mb`, `available_ram_mb`, and `ram_warning` in `dry-run` and `GET /admin/status`.

### Benchmarks (RTX 3080 Ti 12 GB, 16 GB RAM, 6C/12T CPU, `32k` ctx)
- `UD-IQ2_XS` (`f16` KV, `29/41` MoE GPU) vs `UD-Q3_K_XL` (`q8_0` KV, `19/40` MoE GPU): warm prefill `486.88` vs `263.86 tok/s`, warm gen `58.76` vs `41.46–46.41 tok/s`.
- 4-way test on `UD-Q3_K_XL` (`q8_0` KV): `static_partial` (MTP off) beat `static_partial` (MTP on), `dynamic_cache` (`share=0.50/0.95`), and `hybrid` (`share=0.50`) — **3.9×–9.6× faster prefill** and lowest SSD paging (`PageReads/sec = 1445.9` avg).
- Thread sweep on `UD-Q3_K_XL` (`static_partial`, MTP off): `-t 8 -tb 10` (**`274.93` prefill / `46.41` gen**) outperformed default (`176.79 / 45.97`) and `-t 6 -tb 10` (`259.23 / 45.07`).

## [0.1.1] - 2026-12-23

### Added
- **Per-layer MoE expert accounting (`src/gguf.rs`)**: added `moe_layer_bytes: BTreeMap<u32, u64>` indexing exact routed expert tensor byte sizes matching `blk.<N>.ffn_.*_exps.weight` (excluding shared experts `shexp`), plus `unindexed_moe_bytes()` maintaining the invariant `sum(moe_layer_bytes.values()) + unindexed_moe_bytes() == moe_expert_bytes`.
- **Per-layer partial MoE offload (`src/solver.rs`)**: added `PartialMoeOffload` strategy with greedy bottom-up GPU filling of `blk.<N>` routed expert layers after reserving base skeleton, KV cache, recurrent state, compute buffer, `+256 MiB` extra headroom (`PARTIAL_MOE_EXTRA_BUFFER_BYTES`), safety margin, and WDDM Guard overrides. Generates exact `-ot` rules (`blk.(...)\.ffn_.*_exps\.weight$=CPU` plus optional `per_layer_token_embd\.weight$=CPU`) paired with `-ngl 999`.
- **Offload priority `PerLayerEmbdCpu`**: MoE models now offload the nearly-free `per_layer_token_embd` table to CPU RAM *before* moving any routed MoE expert layers off GPU.
- **MoE telemetry fields**: exposed `gpu_moe_layers`, `total_moe_layers`, `gpu_moe_bytes`, and `cpu_moe_bytes` in `SolveResult`, `dry-run` output, and `GET /admin/status` (`launch_plan`).
- **Unit tests**: added 4 new tests covering non-uniform `moe_layer_bytes` parsing, `PerLayerEmbdCpu` priority, greedy `PartialMoeOffload` packing with the `+256 MiB` buffer, and full CPU fallback when zero MoE layers fit.

### Benchmarks (RTX 3080 Ti 12 GB, Qwen4-35B-A3B `UD-IQ2_XS`, 32k `f16` KV, `-fa on`, `-np 1`)
- `MoeAndPerLayerEmbdCpu` (`0 / 41` MoE GPU, `3277 MiB` VRAM): warm prefill `211.79 tok/s`, generation `26.14 tok/s` (avg `110.64` / `21.43 tok/s`).
- `PartialMoeOffload` (`30 / 41` MoE GPU, `10346 MiB` VRAM, `+7068.6 MiB` actual vs `+7092.0 MiB` predicted — `99.67%` accuracy, `1123 MiB` free, `WDDM spillover = false`): warm prefill **`526.70 tok/s` (`2.49×`)**, generation **`62.18 tok/s` (`2.38×`)** (avg `279.06` / `50.14 tok/s`).

## [0.1.0] - 2026-12-23

### Added
- Initial release of `vram-orchestrator`: fast GGUF v2/v3 header parser, NVML VRAM telemetry, VRAM Budget Solver, `llama-server` process supervisor with Windows Job Object (`KILL_ON_JOB_CLOSE`), OpenAI-compatible HTTP/SSE proxy, Auto-Yield watcher, WDDM Guard with atomic calibration persistence, native Windows system tray (`--tray`), and PowerShell background installer scripts (`scripts/install.ps1`, `scripts/uninstall.ps1`).
