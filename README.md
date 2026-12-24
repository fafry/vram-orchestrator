# vram-orchestrator

[![Latest Release](https://img.shields.io/github/v/release/fafry/vram-orchestrator?label=release)](https://github.com/fafry/vram-orchestrator/releases/latest)
[![CI](https://img.shields.io/github/actions/workflow/status/fafry/vram-orchestrator/ci.yml?branch=main&label=CI)](https://github.com/fafry/vram-orchestrator/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Windows | Linux](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-0078D6.svg)](#quick-start)

**English** | [Русский](#русский)

A lightweight, VRAM-aware local LLM orchestrator, `llama-server` supervisor, and OpenAI-compatible SSE proxy written in **Rust** for **Windows** (with Linux support), built for **6–12 GB NVIDIA GPUs** (RTX 20–30 series).

```mermaid
flowchart LR
    C["Client (IDE / Chat / Mobile)"] --> P["OpenAI Proxy + Auth"]
    P --> G["Game Lock (NVML + WinAPI)"]
    G --> S["Solver v2 (GGUF + VRAM/RAM + Presets + MMProj)"]
    S --> L["llama-server"]
    L --> W["WDDM Guard 2.0 (SSE timings + calibration decay)"]
```

---

## Why vram-orchestrator?

On Windows with 6–12 GB VRAM GPUs, naive local LLM launchers (like default Ollama configurations) often misestimate memory and silently push parts of the model or KV cache into system RAM through **Windows WDDM paging**. Inference speed collapses from tens of tokens/s to 1–2 tok/s with no clear error.

`vram-orchestrator` does **not** implement its own inference engine or CUDA kernels. It supervises an external `llama-server` binary (`llama.cpp` or `ik_llama.cpp`): it reads `.gguf` metadata directly, queries real free physical VRAM via **NVML**, computes the exact context window / KV cache quantization / MoE offload flags that fit on your GPU right now, and proxies OpenAI-compatible requests with honest SSE streaming.

## Key Features

- **Fast GGUF v2/v3 header parser** — reads metadata and tensor sizes without loading the tokenizer vocabulary into RAM (using `BufReader::seek_relative`). Handles multi-shard split `.gguf` sets, hybrid attention/recurrent layers, explicit `key_length`/`value_length`, per-layer MoE expert accounting (`moe_layer_bytes` via `blk.<N>.ffn_.*_exps.weight`), built-in **MTP / `nextn` layer separation** (`has_mtp`, `mtp_layer_indices`, `mtp_bytes` excluded from `moe_layer_bytes`), and full `ggml_type` block sizes.
- **VRAM Budget Solver v2** — block-accurate KV cache sizing (`f16`, `q8_0`, `q4_0`), recurrent/SSM state reserve, large-vocab and long-context compute buffer adjustments, enforced `-fa on` for RTX 20–30, explicit `-np 1`, nonlinear partial dense offload, draft-model compatibility checks (`tokenizer.ggml.model` + `vocab_size`), and **HostTelemetry + Host RAM Guard** (`host_offload_bytes`, `available_ram_bytes`, `ram_warning`, auto `-t` / `-tb` threads). For MoE models, prioritizes offloading `per_layer_token_embd` first (`PerLayerEmbdCpu`), then supports **`static_partial`** (default for `auto` — greedy bottom-up `blk.<N>` fill + `+256 MiB` buffer), **`dynamic_cache`** (`--moe-cache-mib` + `--moe-cache-cpu-share`), and **`hybrid`** (~50/50 split). Built-in MTP (`--spec-type draft-mtp`) is enabled in `auto` only when all MoE layers fit on GPU (`cpu_moe_layers == 0`).
- **Fail-Fast hot-swap & double-checked locking** — dry-checks incoming models with `reclaimable_vram_bytes` before stopping the active model; rejects impossible `strict_gpu` requests (`507`) without killing your working server.
- **Windows Job Object (`KILL_ON_JOB_CLOSE`)** — child `llama-server.exe` processes are bound to a Job Object and spawned with `CREATE_NO_WINDOW`, guaranteeing instant cleanup even on `taskkill /F`. (Uses `SIGTERM` → `SIGKILL` on Unix.)
- **Auto-Yield & Game Lock (v0.3.0 / v0.9.3)** — polls both NVML graphics and CUDA compute processes (`running_graphics_processes()` + `running_compute_processes()`, deduplicated by PID with max memory — catching PyTorch, ComfyUI, Blender Cycles CUDA, Whisper, and Ollama alongside 3D games and WDDM `UsedGpuMemory::Unavailable` entries) using a cached `Nvml` handle, case-insensitive `ignore_processes`, `min_vram_mb` threshold (`250` MiB default), and optional `force_lock_processes` (checked via WinAPI `CreateToolhelp32Snapshot`, zero external tools). On conflict, transitions to `AutoLocked`, **cancels any in-flight `llama-server` load mid-flight** (`tokio::select!`), unloads idle models (or defers via `yield_pending` during active SSE), and holds a `release_cooldown_sec` (`15s`) guard against launcher → anti-cheat → game reload loops. Blocked requests return **HTTP `503` + `Retry-After`** immediately; `X-Force-Load: true` bypasses only `AutoLocked` (when `allow_force_header = true`), never manual `/admin/lock` (optional TTL `minutes` and `reason`).
- **WDDM Guard 2.0 & live `tok/s` telemetry (v0.3.0)** — compares `free_before` vs `free_after` VRAM against the solver prediction **and** parses `timings` (`prompt_per_second`, `predicted_per_second`, `predicted_n`) from non-streaming JSON and streaming SSE chunks with zero full-response buffering. Maintains per-model EMA baseline speed (`alpha = 0.2`) in `vram_calibration.json`, flags `speed_drop` spillover after `speed_drop_consecutive` slow responses (`>= speed_drop_min_tokens` and `< baseline * speed_drop_ratio`), bumps `extra_reserve_mb`, and exposes live `telemetry` in `/admin/status` and the tray tooltip.
- **Background Preload & Multi-GPU selection (v0.3.0)** — optional `preload_model` + `preload_delay_sec` warms up a model after `serve` starts (automatically skipped if Game Lock is active or a model is already loading/loaded, supports cancel mid-load). Optional `gpu_index: Option<u32>` defaults to auto-selecting the NVIDIA GPU with the largest VRAM and passes `CUDA_DEVICE_ORDER=PCI_BUS_ID` + `CUDA_VISIBLE_DEVICES=<idx>` on multi-GPU hosts.
- **Diagnostic CLI (`doctor [--json]`) (v0.3.0 / v0.4.0 / v0.6.0)** — collects the extended **`HardwareProfile`** (GPU vendor, CUDA Compute Capability, NVML/driver/GPU list & active processes, CPU model via Windows registry / `/proc/cpuinfo`, base clock, `AVX2`/`FMA`/`AVX512F` ISA flags, RAM, `-t`/`-tb` formula, and stable **`HardwareFingerprint`**, with soft CPU-only fallback when NVML is absent), checks backend binary/version and `--help` flag support (`-ot`, `-fa`, `--moe-cache-mib`, `--spec-type`, `-t`, `-tb`, `--mmproj`, `--no-mmproj-offload`), validates `config.toml`, and shows per-model `dry-run` plans (redacting user home directories to `<USER_HOME>` in text output).
- **Empirical Benchmark Engine (`bench`) (v0.6.0)** — reproducible SSE benchmarks (`POST /v1/chat/completions`, `stream: true`, `temperature: 0.0`, `seed: 42`, `cache_prompt: false` + short `nonce`), exact TTFT tracking (`delta.content` / `delta.reasoning_content`), `SseTimingsInspector` reuse, background `spawn_blocking` VRAM/RAM/conflict polling, stderr OOM classification, guaranteed child cleanup on cancellation/errors, MoE/`mmap`-friendly warmup (`>= 128` prompt / `48` gen tokens), and cold→warm `mmap` ramp detection (`cold_mmap_warmup_detected`) without false background-load penalties.
- **Pure-Rust Profile Store & Coordinate Auto-Tuner (`optimize`, `profiles`) (v0.6.0 / v0.7.0)** — versioned JSON store (`vram_profiles.json`, `schema_version = 2` with seamless `v0 → v1 → v2` migration, zero C deps/`rusqlite`, atomic write + `PermissionDenied` retry inside `spawn_blocking`, strict `ProfileKey`, 500-entry `benchmark_history`, safe read-only fallback on future schema versions) paired with a 2-phase coordinate Auto-Tuner for Dense & MoE models (`--budget quick|deep`, `--goal balanced|max-decode|max-prefill`, `--dry-plan`, `--no-model-prune`, Phase 2 slot reservation, OOM/WDDM watermark early pruning, cancellation-safe history, and `Prediction vs Actual` MAPE/MAE summary). `serve` auto-applies compatible profiles when live VRAM allows, safely falls back to `solver.rs` under tighter memory, and auto-disables profiles if `WddmGuard` detects spillover. In the Web UI, tuned model cards display a **`TUNED`** badge, measured speed summary, reset button, and a **`Tuned Profile Applied`** banner in `launch_plan`.
- **Pure-Rust Performance Model (`predict`) (v0.7.0)** — zero C/BLAS/ONNX dependencies: combines cold-start tier priors, weighted hardware/model/config kNN similarity, and an `11 × 11` weighted Ridge regression (`f64`, Gaussian elimination with partial pivoting) over `benchmark_history` to forecast **Decode/Prefill TPS**, empirical **Peak VRAM correction** (`[-1500, +1500] MiB`), **`OOM risk`**, and calibrated **`confidence`** (`Low` / `Medium` / `High`). Powers candidate ranking and **Model-Guided Pruning** in `Auto-Tuner` (skips only when `confidence >= 0.70` and `oom_risk >= 0.75` or predicted score `< 0.65 * best_score`; never prunes Baseline `#0`; disable with `--no-model-prune`).
- **GPU VRAM Tier Policies (`4–12+ GB`) & `extra_args` Conflict Detector (v0.7.0)** — classifies GPUs into `VramTier` (`cpu_only`, `entry_4gb`, `budget_6_to_8gb`, `mid_range_10_to_12gb`, `high_end_16_plus_gb`). Tailors batch sizes, WDDM headroom reserves (preventing `moe_cache` from packing `hybrid`/`dynamic_cache` near 99% VRAM), Dense PCIe offload boundary windows (with `ngl = 0` CPU-only fallback checks on 4–8 GB when GPU layer share is low), MoE `-1/-2` layer offsets, `q4_0` KV prioritization on 4 GB, and **`[HIGH RAM]`** swap-risk flags (`<= 16 GiB` host RAM). `detect_extra_args_conflicts` warns in `doctor` and `optimize` when user `extra_args` override solver-managed flags (`-t`, `-tb`, `-b`, `-ub`, `-ngl`, `-ctk`, `-ctv`, `-fa`).
- **Network Auth, CSRF / DNS Rebinding & Backend Security (v0.4.0 / v0.9.3)** — optional `api_key` (protects `/v1/*` and `/admin/*`), optional separate `admin_api_key`, `admin_localhost_only = true` (rejects non-loopback clients and `X-Forwarded-For`/`Forwarded` headers on `/admin/*` with `403 Forbidden`), `Host` header validation against DNS rebinding, CSRF checks (`Sec-Fetch-Site`, loopback `Origin`, `Content-Type: application/json` for JSON `POST /admin/*`), Web UI security headers (`X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, strict `CSP`), `.no_proxy()` + `redirect::Policy::none()` on the upstream client, explicit `DefaultBodyLimit` (`64 MiB` on `/v1/*`, `1 MiB` on `/admin/*`), ephemeral 256-bit `--api-key` per `llama-server` launch (when supported), SSRF-validated HTTPS-only `hf_endpoint` (sending `HF_TOKEN` only to `https://huggingface.co` unless `allow_token_on_custom_endpoint = true`), `env:VAR_NAME` secret expansion, constant-time token comparison (`Authorization: Bearer` or `x-api-key`), and a minimal public `GET /health` (`{"status":"ok"}`). Secrets are never logged or exposed in `/admin/status` or `doctor`.
- **Multimodal Vision Support `--mmproj` (v0.4.0)** — optional per-model `mmproj_path` and `mmproj_offload_cpu`. Parses projector tensor sizes from the GGUF header (with file-size fallback). Reserves `mmproj_bytes + 256 MiB` in VRAM **before** MoE layer packing and KV cache selection (or counts it in `host_offload_bytes` and emits `--no-mmproj-offload` when CPU-offloaded).
- **Quick Context/Mode Presets (v0.4.0)** — optional `[[presets]]` section (or 3 built-in presets `max_speed` 16k, `balanced` 32k, `long_ctx` 64k plus virtual `"default"`). Switch at runtime via `POST /admin/preset` or the tray submenu (**"Пресет режима"**) without mutating `config.toml`; active preset unloads the current model cleanly when `unload_active = true` and shows in the tray tooltip.
- **Native Windows system tray (`--tray`)** — pure `windows-sys` tray icon running on a dedicated OS thread with procedurally drawn 32×32 RGBA status icons (no external `.ico`/`.png` files), distinct **purple `Locked` icon**, **«Открыть Web UI»** browser shortcut (opens `http://127.0.0.1:<port>/` via WinAPI `ShellExecuteW` without flashing a console), **Game Lock** toggle menu item, **preset submenu** (bypasses HTTP auth locally), live VRAM / `tok/s` / active preset tooltip, soft/force unload, status/log shortcuts, and unified graceful shutdown.
- **Embedded Offline Web UI Dashboard (v0.5.0 / v0.7.0 / v0.8.0 / v0.9.0)** — single self-contained HTML/CSS/JS panel compiled directly into the binary via `include_str!` (zero Node.js, bundlers, or external CDNs), served at `http://127.0.0.1:8080/` (`GET /ui` redirects to `/`). Shows live GPU/VRAM donut chart (driver version, temperature, GPU index, **`Tier`** badge), System RAM / CPU core & thread telemetry, available models grid with **`AUTO` / `CONFIG`** badges, **`Rescan Local`** button, `launch_plan` details (plus **`Est: ~XX.X tok/s decode · conf: ... (N runs)`** forecasts and OOM warning badges on untuned models), one-click model loading (`POST /admin/load`) & unloading, preset switching, Game Lock & Auto-Yield controls with live cooldown/TTL timer and NVML process chips, WDDM Guard 2.0 calibration reset, a dedicated **`Discover`** tab (with active download counter, hardware/disk banner, Hugging Face search, quick family filters, expandable quant inspection table with `FitVerdict`/VRAM/RAM/`tok/s`/`mmproj`, and live download progress + cancel + completion toast), and integrated **Auto-Tuner / Benchmark controls** (see below). Enforces fail-closed `admin_localhost_only` on `/` and `/ui`; when `api_key` or `admin_api_key` is enabled, prompts for the token via a modal stored only in `sessionStorage` (`Authorization: Bearer <token>`).
- **Web UI Auto-Tuner & Live Progress (v0.9.0)** — launch coordinate **Auto-Tuner (`Optimize`)** or a single **Benchmark (`Bench`)** directly from any model card inside the embedded Web UI without stopping the service. The launch modal configures `Mode` (`Optimize` / `Bench`), `Budget` (`Quick` 6 trials / `Deep` 14 trials) or measured `Runs` (`2` / `3`), `Goal` (`Balanced` / `Max Decode` / `Max Prefill`), `Preset`, **`Model-Guided Pruning`**, and **`Auto-Apply Winner`**. While running, a live **`Auto-Tuner / Benchmark`** panel switches polling to an adaptive **`1.2 s`** interval (paused when the tab is hidden), showing the active stage (`Starting backend` / `Warmup` / `Run X/Y` / `Stopping backend`), `Elapsed` / `ETA`, progress bar, `extra_args` conflict warnings, a real-time **`Trials`** table highlighting the leader and current trial, and a **`Cancel`** button. When finished, the supervisor shares its live `Arc<ProfileStore>` and triggers `spawn_prediction_warmup()`, updating the **`TUNED`** badge and `PerformanceModel` forecasts immediately with **no restart**. During the **`optimizing`** state (amber-violet pulsing pill in the top bar), idle `Ready` models are gently unloaded first, `/v1/chat/completions` and `/v1/completions` return **`503 Service Unavailable`** with **`Retry-After: 15`**, parallel `POST /admin/load`, `POST /admin/preset`, and `POST /admin/optimize/start` return **`409 Conflict`**, and manual **`Game Lock`** or **`Auto-Yield`** immediately preempts the job (`cancelled_by_game_lock`), stops the test backend, persists completed trials to `ProfileStore::benchmark_history`, and transitions to `locked`.
- **Local GGUF Auto-Discovery & Dynamic Catalog (v0.8.0)** — recursive scanner over `[discovery] scan_dirs` (up to `max_scan_depth`, skipping `.part`/`.tmp`/hidden/`imatrix`), case-insensitive split-shard grouping (`*-00001-of-0000N.gguf`) with incomplete-set detection (`missing_shards`), automatic `mmproj*.gguf` attachment (sole projector or longest common prefix match), incremental metadata cache by `(canonical_path, modified_unix_sec, total_bytes)`, and stable slug IDs where explicit `[[models]]` in `config.toml` always win on ID or canonical path collision. Backed by a thread-safe `ModelCatalog` (`Arc<RwLock<...>>`) wired into `Supervisor`, `/v1/models`, `/v1/chat/completions`, `/admin/load`, `/admin/status`, `/admin/predict`, and CLI `bench` / `optimize` / `predict` so discovered or newly downloaded models work immediately without editing `config.toml` or restarting `serve`.
- **Hugging Face Discover, Remote `Range` Inspection & Resumable Download Manager (v0.8.0)** — **strictly offline-first**: zero automatic background requests to Hugging Face on startup or `/admin/status` polling; network calls run only on explicit CLI (`discover` / `pull`) or `/admin/discover/*` / `/admin/downloads/*` requests. Includes an offline curated catalog filtered by `VramTier` (`Qwen`, `Gemma`, `Llama`, `DeepSeek`, `Mistral`), HF search API (`15s` timeout, optional Bearer token from `hf_token_env`), repo tree inspection grouping split shards + `mmproj`, HTTP `Range` GGUF header parsing (`2 MiB` → single `8 MiB` retry on `HeaderTruncated`, 15-min TTL cache, shared `parse_gguf_header_from_reader` with zero parser duplication), `Solver v2` + `PerformanceModel` scoring with `FitVerdict` (`AllGpu`, `HybridOptimal`, `PartialOffload`, `TightSwapRisk`, `TooLarge` — viable sparse MoE `PartialMoeOffload` via `mmap` is classified as `TightSwapRisk` up to `total_ram * 2.5`), and a single-active resumable `DownloadManager` with path-traversal/symlink protection, free disk check (`total_bytes + 2 GiB`), `.part` `Range` resume, pure-Rust `sha2` SHA256 verification before atomic rename, immediate cancellation, and auto-rescan into `ModelCatalog`.
- **Zero-console background install** — `scripts/install.ps1` and `scripts/uninstall.ps1` manage an interactive-session Scheduled Task (`AtLogOn + 10s`) with log rotation.

## Real-World Benchmarks (Anonymized)

Measured on an **RTX 3080 Ti (12 GB VRAM)** running a **24.5 GB split-GGUF 35B MoE model** (2 shards, 912 tensors, 41 layers: 11 KV-attn + 30 recurrent, 248,320 vocab):

| Metric | Result |
| :--- | :--- |
| GGUF metadata parse (24.5 GB split, vocab skipped) | **~15–38 ms** (187× faster than naive seeking) |
| 35B MoE @ 32k ctx (`f16` KV, `-ngl 999`, `-ot`) | Predicted `3012.9 MiB` vs actual **`2525.4–2599.9 MiB`** (zero WDDM spillover) |
| `/admin/status` latency during active cold load | **`18.7–61.6 ms`** (`< 65 ms`, non-blocking) |
| Fail-Fast unknown model / oversized `min_ctx` | `404` in `14.1 ms` / `507` in `43.2 ms` (active model stays alive) |
| Auto-Yield trigger (`debounce_ticks = 2`, WDDM `Unavailable`) | **`1.10 s`** to detect and unload cleanly |
| Windows Job Object (`taskkill /F` on orchestrator) | Child `llama-server.exe` exited within **1 s**, VRAM freed immediately |

### A/B Benchmark: `PartialMoeOffload` (v0.1.1)

Same **RTX 3080 Ti (12 GB VRAM)** and **Qwen4-35B-A3B (`UD-IQ2_XS`, 32k `f16` KV, `-fa on`, `-np 1`)**, `cache_prompt = false`, `temperature = 0.0`, `seed = 42`, `max_tokens = 256` (1 warmup + 2 runs):

| Strategy | MoE Layers on GPU | Actual VRAM | Prefill (warm / avg) | Generation (warm / avg) |
| :--- | :---: | :---: | :---: | :---: |
| `MoeAndPerLayerEmbdCpu` (v0.1.0) | `0 / 41` | `3277 MiB` | `211.79` / `110.64 tok/s` | `26.14` / `21.43 tok/s` |
| **`PartialMoeOffload` (v0.1.1)** | **`30 / 41`** | **`10346 MiB`** | **`526.70`** (`2.49×`) / `279.06 tok/s` | **`62.18`** (`2.38×`) / `50.14 tok/s` |

VRAM accuracy check: adding 30 MoE expert layers predicted `+7092.0 MiB` and consumed **`+7068.6 MiB`** (`99.67%` accuracy), leaving **`1123 MiB` free VRAM** with `WDDM spillover = false`.

### Solver v2 Benchmarks: `UD-IQ2_XS` vs `UD-Q3_K_XL` & 4-Way Strategy Matrix (v0.2.0)

Same **RTX 3080 Ti (12 GB VRAM)** + **16 GB RAM (6C/12T CPU)**, `32k` context, `cache_prompt = false`, `temperature = 0.0`, `seed = 42`, `max_tokens = 256` (1 warmup + 2 runs):

| Model / Config | MoE GPU / Cache | MTP / Threads | Actual VRAM (`free`) | Prefill (R1 / R2) | Gen (R1 / R2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `UD-IQ2_XS` (`f16` KV, 23.3 GiB) | `29/41` / — | off / default | `9851 MiB` (`1200`) | `27.12` / **`486.88 tok/s`** | `37.22` / **`58.76 tok/s`** |
| `UD-Q3_K_XL` (`f16` KV, 29.4 GiB) | `18/41` / — | off / default | `10276 MiB` (`948`) | `11.42` / `253.42 tok/s` | `21.76` / `41.81 tok/s` |
| `UD-Q3_K_XL` (`q8_0` KV, v0.1.1) | `19/41` / — | off / default | `10127 MiB` (`1122`) | `11.43` / `262.53 tok/s` | `23.48` / `45.22 tok/s` |
| **A**: `static_partial` (MTP off) | **`19/40`** / — | off / `-t 6 -tb 10` | `10212 MiB` (`1227`) | `7.93` / **`263.86 tok/s`** | `24.02` / **`41.46 tok/s`** |
| **B**: `static_partial` (MTP on) | `18/40` / — | `on (n=3)` / `-t 6 -tb 10` | `10533 MiB` (`926`) | `9.57` / `162.48 tok/s` | `16.99` / `34.02 tok/s` |
| **C**: `dynamic_cache` (`share=0.95`) | `0/40` / `6528 MiB` | `on (n=3)` / `-t 6 -tb 10` | `10588 MiB` (`827`) | `5.66` / `49.27 tok/s` | `15.25` / `37.70 tok/s` |
| **D**: `hybrid` (`share=0.50`) | `8/40` / `3520 MiB` | `on (n=3)` / `-t 6 -tb 10` | `10280 MiB` (`984`) | `6.23` / `67.43 tok/s` | `25.89` / `25.36 tok/s` |

CPU thread sweep on `UD-Q3_K_XL` (`static_partial`, MTP off, `q8_0` KV): default `176.79 / 45.97 tok/s`, `-t 6 -tb 10` `259.23 / 45.07 tok/s`, **`-t 8 -tb 10` `274.93 / 46.41 tok/s`** (warm prefill / gen).

**Why `auto` defaults to `static_partial` with MTP off on CPU-offloaded MoE (12 GB VRAM + 16 GB RAM):**
- **Prefill is 3.9×–9.6× faster** than `--moe-cache-mib` (`263.86` vs `67.43` `hybrid` / `49.27` `C2` / `27.45` `C1` tok/s), because prompt batches do not thrash the dynamic expert cache across all 40 layers.
- **Disabling MTP on CPU-offloaded MoE avoids multiplying CPU traffic**: verifying 3 drafted tokens runs batched matmuls through 22 CPU-offloaded layers at ~44% acceptance, slowing both prefill (`263.86 → 162.48`) and decode (`41.46 → 34.02 tok/s`).
- Zero WDDM spillover occurred across all runs (`827–1227 MiB` free VRAM).

### Real-World Auto-Tuner Benchmarks (v0.6.0)

Same **RTX 3080 Ti (12 GB VRAM, driver `610.88`)** + **16 GB RAM (Ryzen 5 5600, 6C/12T CPU)**, `llama-server 1.1.1-dev (build 12995)`, `vram-orchestrator optimize --budget quick --goal balanced --apply` (no overriding `-t/-tb` flags in `extra_args`):

| Model (ID & Quant) | Ctx | Baseline → Winner Strategy | Threads (`-t / -tb`) | Decode (`tok/s`) | Prefill (`tok/s`) | TTFT (`ms`) | Peak VRAM (`MiB`) | Startup (`ms`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen4-q3`** (`Qwen4-35B-A3B UD-Q3_K_XL`, `28.76 GiB`) | `32k` | `static_partial` (`19 → 17` MoE GPU) | `8/10 → 10/10` | `19.47 →` **`27.74`** (`+42.5%`) | `105.13 →` **`133.54`** (`+27.0%`) | `4209.7 →` **`3363.9`** (`-20.1%`) | `11233.6 →` **`10447.2`** (`-786.5`) | `168765 → 71722` |
| **`qwen4-q2`** (`Qwen4-35B-A3B UD-IQ2_XS`, `22.79 GiB`) | `64k` | `static_partial` (`30` MoE GPU, `#0` wins) | **`8/10`** (default) | **`47.74`** (`+0.0%`) | **`243.61`** (`+0.0%`) | **`1989.6`** | `12145.0` | `63871` |

**Key takeaways:**
- **`qwen4-q3`:** offloading 2 MoE layers (`19 → 17`) and bumping threads to `-t 10 -tb 10` freed `786.5 MiB` VRAM, boosting decode by **`+42.5%`**, prefill by **`+27.0%`**, and cutting TTFT by **`-20.1%`**. `hybrid` fell behind on prefill (`52.86 tok/s`, TTFT `7949.6 ms`).
- **`qwen4-q2`:** with duplicate `-t/-tb` removed, Phase 2 actually swept thread counts on `static_partial (gpu_moe=30)`. The solver's default **`-t 8 -tb 10`** (`#0`, score `1.0000`) outperformed both `-t 6 -tb 10` (`39.14 / 180.99 tok/s`, score `0.8085`) and `-t 10 -tb 10` (`46.47 / 191.03 tok/s`, score `0.9174`). Candidate `#2` (`gpu_moe=28`) hit slightly higher decode (`49.43 tok/s`) with `514 MiB` more VRAM headroom (`11631.1 MiB`), while cold `mmap` warmup pulled down its prefill median (`150.18 tok/s`; warm sample `242.54 tok/s`).

> **Note:** `qwen4-q2` was tested with `--spec-type draft-mtp --spec-draft-n-max 2` active in `extra_args` (explaining run-to-run variance from variable draft acceptance rates and `cold_mmap_warmup_detected` ramps). At `64k` context and `gpu_moe=30`, Peak VRAM sits close to the `12288 MiB` ceiling (`12145.0 MiB`, ~`143 MiB` headroom); lowering to `gpu_moe=28` leaves ~`657 MiB` free.

<details>
<summary>Full Auto-Tuner trials (`qwen4-q3` and `qwen4-q2`)</summary>

**`qwen4-q3` (`budget=quick`, 6 of 10 executed; `d6b917b3d8efe693`)**

| # | Phase | Diff vs Baseline | Decode (`tok/s`) | Prefill (`tok/s`) | TTFT (`ms`) | Peak VRAM (`MiB`) | Startup (`ms`) | Status | Score |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `#0` | Baseline | `baseline` (`gpu_moe=19, t=8/10`) | `19.47` | `105.13` | `4209.7` | `11233.6` | `168765` | `OK` (`cold_mmap`) | `1.0000` |
| `#1` | Phase 1 | `gpu_moe=18` | `26.05` | `94.25` | `4881.2` | `10832.1` | `84872` | `OK` (`cold_mmap`) | `1.2022` |
| `#2` | Phase 1 | `gpu_moe=17` | `28.29` | `121.08` | `3912.5` | `10454.7` | `78675` | `OK` (`cold_mmap`) | `1.3551` |
| `#3` | Phase 1 | `moe=Hybrid, gpu_moe=9, moe_cache=3712M` | `24.31` | `52.86` | `7949.6` | `11264.7` | `61771` | `OK` | `1.0273` |
| `#4` | Phase 1 | `moe=dynamic_cache, moe_cache=7040M` | `—` | `—` | `—` | `—` | `—` | skipped (P1 cap = 4) | `—` |
| `#5` | Phase 1 | `kv=q4_0/q4_0 (gpu_moe=20)` | `—` | `—` | `—` | `—` | `—` | skipped (P1 cap = 4) | `—` |
| `#6` | Phase 2 | `gpu_moe=17, t=6/10` | `17.68` | `90.59` | `4957.9` | `10453.6` | `104225` | `OK` (unpromising) | `0.8930` |
| **`#7`** | **Phase 2** | **`gpu_moe=17, t=10/10`** | **`27.74`** | **`133.54`** | **`3363.9`** | **`10447.2`** | **`71722`** | **`OK` (Winner, `cold_mmap`)** | **`1.3765`** |
| `#8` | Phase 2 | `batch=256` | `—` | `—` | `—` | `—` | `—` | skipped (quick cap = 6) | `—` |
| `#9` | Phase 2 | `batch=1024` | `—` | `—` | `—` | `—` | `—` | skipped (quick cap = 6) | `—` |

**`qwen4-q2` (`budget=quick`, 6 of 10 executed; `246cae2196f7e50c`)**

| # | Phase | Diff vs Baseline | Decode (`tok/s`) | Prefill (`tok/s`) | TTFT (`ms`) | Peak VRAM (`MiB`) | Startup (`ms`) | Status | Score |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **`#0`** | **Baseline** | **`baseline` (`gpu_moe=30, t=8/10`)** | **`47.74`** | **`243.61`** | **`1989.6`** | `12145.0` | `63871` | **`OK` (Winner, `cold_mmap`)** | **`1.0000`** |
| `#1` | Phase 1 | `gpu_moe=29` | `8.48` | `48.46` | `9992.5` | `11882.5` | `52022` | `OK` (unpromising, `cold_mmap`) | `0.1840` |
| `#2` | Phase 1 | `gpu_moe=28` | `49.43` | `150.18` | `4670.3` | `11631.1` | `37405` | `OK` (`cold_mmap`) | `0.8907` |
| `#3` | Phase 1 | `moe=Hybrid, gpu_moe=15, moe_cache=3648M` | `27.51` | `136.43` | `3053.6` | `12168.8` | `9964` | `OK` (unpromising; dec var `27.1%`) | `0.5631` |
| `#4` | Phase 1 | `moe=dynamic_cache, moe_cache=7104M` | `—` | `—` | `—` | `—` | `—` | skipped (P1 cap = 4) | `—` |
| `#5` | Phase 1 | `kv=q4_0/q4_0 (gpu_moe=31)` | `—` | `—` | `—` | `—` | `—` | skipped (P1 cap = 4) | `—` |
| `#6` | Phase 2 | `t=6/10` | `39.14` | `180.99` | `2311.9` | `12154.3` | `12190` | `OK` (`cold_mmap`) | `0.8085` |
| `#7` | Phase 2 | `t=10/10` | `46.47` | `191.03` | `2513.4` | `12144.8` | `9756` | `OK` (`cold_mmap`) | `0.9174` |
| `#8` | Phase 2 | `batch=256` | `—` | `—` | `—` | `—` | `—` | skipped (quick cap = 6) | `—` |
| `#9` | Phase 2 | `batch=1024` | `—` | `—` | `—` | `—` | `—` | skipped (quick cap = 6) | `—` |

</details>

## Quick Start

### Option 1: One-Line Install from GitHub Releases (Windows, no Rust required)

```powershell
irm https://raw.githubusercontent.com/fafry/vram-orchestrator/main/scripts/install-release.ps1 | iex
```

What this installer does:
- Fetches the latest Windows release (`vram-orchestrator-windows-x64.exe` + `SHA256SUMS.txt`) from GitHub Releases and verifies the **SHA-256** checksum before replacing anything.
- Gracefully stops an already running instance (handling `401 Unauthorized` when `api_key` is enabled).
- Installs the binary to `%LOCALAPPDATA%\vram-orchestrator\vram-orchestrator.exe`.
- Downloads `config.example.toml` as `config.toml` **only if it does not exist yet** (existing configs are never overwritten).
- Registers the interactive-session Windows Scheduled Task (`AtLogOn + 10s`) unless `-NoAutoStart` is passed.

Then edit **2 lines** in `%LOCALAPPDATA%\vram-orchestrator\config.toml` (`llama_cpp` path to `llama-server.exe` and `path` to your `.gguf` model) and verify:

```powershell
& "$env:LOCALAPPDATA\vram-orchestrator\vram-orchestrator.exe" --config "$env:LOCALAPPDATA\vram-orchestrator\config.toml" doctor
```

For local runs with custom options, download `scripts/install-release.ps1` and pass `-Version <tag|latest>`, `-InstallDir <path>`, or `-NoAutoStart`.

### Option 2: Build from Source (`cargo`)

If you prefer compiling locally (or running on Linux), see [Building from Source](#building-from-source) below, then run:

```powershell
Copy-Item config.example.toml config.toml
.\target\release\vram-orchestrator.exe --config config.toml dry-run "C:\path\to\model.gguf"
.\target\release\vram-orchestrator.exe --config config.toml serve --tray
```

## Configuration

See [`config.example.toml`](config.example.toml) for a fully commented template. Main sections:

- `[server]` — `host`, `port` (default `127.0.0.1:8080`), `idle_timeout_sec` (`300`), `startup_timeout_sec` (`180`), optional `preload_model` and `preload_delay_sec` (`15`), plus optional auth settings `api_key`, `admin_api_key` (both support `env:VAR_NAME`), and `admin_localhost_only` (default `true`).
- `[backends]` — named backend executables, e.g. `llama_cpp` and optional `ik_llama`.
- `[solver]` — optional `gpu_index` (`None` = auto-pick max VRAM GPU), `strict_gpu`, `safety_margin_mb` (alias `vram_reserve_mb`), `cuda_overhead_mb`, `kv_cache_preferences` (`["f16", "q8_0", "q4_0"]`), `target_context` (`desired_ctx`), `min_context` (`min_ctx`), `max_context`, `parallel`, `allow_moe_cpu_offload`, `allow_embedding_cpu_offload`.
- `[auto_yield]` — `enabled`, `poll_interval_sec`, `min_free_vram_mb` (keep below `solver.safety_margin_mb`), `debounce_ticks`, `ignore_processes`, `lock_on_conflict`, `min_vram_mb`, `release_cooldown_sec`, `force_lock_processes`, `allow_force_header`.
- `[wddm_guard]` — `enabled`, `danger_free_floor_mb`, `overrun_tolerance_mb`, `calibration_step_mb`, `max_extra_reserve_mb`, `calibration_file`, `speed_drop_detection`, `speed_drop_ratio`, `speed_drop_min_tokens`, `speed_drop_consecutive`, `decay_after_clean_runs` (`5`), `decay_step_mb` (`128`).
- `[tuner]` — optional `auto_apply_profiles` (default `true`) and `profile_store_path` (default `"vram_profiles.json"`, resolved relative to the config directory).
- `[tray]` — `enabled = false` (override via `--tray` / `--no-tray`).
- `[discovery]` — optional local auto-discovery, Hugging Face endpoint, and download settings (all fields `#[serde(default)]`, 100% backward compatible): `scan_dirs` (default `[]`), `download_dir` (default `None` → falls back to `scan_dirs[0]`), `max_scan_depth` (`3`), `default_backend` (`"llama_cpp"`), `default_ctx` (`16384`), `hf_endpoint` (`"https://huggingface.co"` — supports custom mirrors), `hf_token_env` (`"HF_TOKEN"` — read from env, never stored in TOML or exposed in `/admin/status`), `verify_sha256` (`true`).
- `[[presets]]` — optional quick context/mode presets (`id`, `label`, `desired_ctx`, `kv_cache_preferences`, `moe_strategy`). When omitted, 3 built-in presets are provided alongside virtual `"default"` (model config): `max_speed` (`16384`, `q8_0`), `balanced` (`32768`, `q8_0`), and `long_ctx` (`65536`, `q8_0`/`q4_0`).
- `models_dir` — optional directory for automatic `.gguf` discovery (ignores secondary shards `*-00002-of-*`, `mmproj`, `imatrix`).
- `[[models]]` — explicit model entries (`id`, `path`, `backend`, `desired_ctx`, `min_ctx`, `strict_gpu`, `draft_model`, `mmproj_path`, `mmproj_offload_cpu`, `extra_args`). Explicit entries override auto-discovered models with the same `id`.

## CLI (`dry-run` / `serve --tray`)

Global option: `--config <path>`

### `dry-run <path>` / `dry-run --model <id>`
Parses a `.gguf` file (or folder, or a configured model ID via `--model <id>`), queries NVML and host RAM/CPU telemetry, prints the memory breakdown (including `MTP / nextn`, `gpu_moe_layers` / `total_moe_layers`, `gpu_moe_bytes` / `cpu_moe_bytes`, `moe_cache_mib`, `mtp_enabled`, `threads` / `threads_batch`, `extra_args` conflict status, and `host_offload_bytes` vs `available_ram_bytes`), and outputs the exact `llama-server` command.

Useful flags:
- `--model <id>` — resolve a model profile from `config.toml` (or `scan_dirs`), apply its overrides, and check `extra_args` for solver-managed flag conflicts
- `--gpu <index>` — override GPU index
- `--mock-vram-mb <mb>` (alias `--vram-mb`) / `--total-vram-mb <mb>` — simulate VRAM without NVML
- `--reclaimable-vram-mb <mb>` — simulate VRAM freed by unloading a current model
- `--target-ctx <n>` / `--min-ctx <n>` / `--strict-gpu <true|false>`
- `--kv <f16|q8_0|q4_0>` — prioritize a KV cache quantization
- `--draft <path>` — test draft model compatibility (`-md` / `-ngld`)
- `--mmproj <path>` / `--mmproj-offload-cpu` — test multimodal projector VRAM reservation (`mmproj_bytes + 256 MiB`) or CPU offload (`--no-mmproj-offload`)
- `--llama-server <path>` — override binary path in the printed command

### `doctor [--json]`
Inspects NVML driver version, NVIDIA GPUs (and active selection), running GPU processes, host RAM/CPU and computed `-t`/`-tb` formula, backend binary version and `--help` flag support, `config.toml` validation warnings, and per-model `dry-run` plans. Text output redacts the user's home directory to `<USER_HOME>` for safe issue sharing; `--json` prints structured JSON.

### `bench`
Runs an isolated empirical benchmark on an ephemeral port (without touching a running `serve` instance):
```text
vram-orchestrator bench --model <id> [--preset <id>] [--runs 3] [--prompt-tokens 512] [--gen-tokens 128] [--no-warmup] [--json]
```

### `optimize`, `predict` & `profiles`
Runs the 2-phase tier-aware coordinate Auto-Tuner (Phase 1 coarse memory/offload + Phase 2 fine threads/batch size, reserving at least 2 slots for Phase 2 when `max_trials >= 4`, with `PerformanceModel` ranking, `--no-model-prune`, and `Prediction vs Actual` summary), forecasts performance directly, and manages saved profiles:
```text
vram-orchestrator optimize --model <id> [--preset <id>] [--budget quick|deep] [--goal balanced|max-decode|max-prefill] [--max-trials N] [--apply | --no-apply] [--dry-plan] [--no-model-prune] [--store <path>] [--json]
vram-orchestrator predict --model <id> [--preset <id>] [--store <path>] [--json]
vram-orchestrator profiles list [--store <path>] [--json]
vram-orchestrator profiles clear [--model <id>] [--store <path>]
```

### `scan`, `discover` & `pull` (v0.8.0)
Local auto-discovery, offline/online Hugging Face browsing, remote `Range` GGUF header inspection, and resumable verified downloads:
```text
vram-orchestrator scan [--dir <path>] [--json]
vram-orchestrator discover [--query <text>] [--repo <org/repo>] [--limit 10] [--json]
vram-orchestrator pull <org/repo> --quant <name> [--with-mmproj] [--dir <path>]
```
`discover` without flags prints the offline curated recommendations for your current `VramTier` without making any network requests.

### `serve`
Starts the OpenAI-compatible HTTP/SSE proxy with lazy loading:
- `--host <addr>` / `--port <port>` — override listen address
- `--tray` / `--no-tray` — enable or disable the native Windows system tray icon
- `--log-file <path>` — write logs to a file (also reads `VRAM_ORCHESTRATOR_LOG_FILE`; used by the tray **Open Logs** action)

## HTTP API & OpenAI Client Setup

| Method & Path | Description |
| :--- | :--- |
| `GET /` / `GET /ui` | Embedded offline Web UI Dashboard (`text/html; charset=utf-8`, `/ui` redirects to `/`); enforces fail-closed `admin_localhost_only` without requiring `Authorization` on the static HTML |
| `GET /health` | Public minimal health check (`{"status": "ok"}`, never requires auth) |
| `GET /v1/models` | OpenAI-format list of configured/discovered models |
| `POST /v1/chat/completions` | Proxied chat completions (lazy load, hot-swap, streaming SSE, client-disconnect cancellation) |
| `POST /v1/completions` | Proxied text completions |
| `GET /admin/status` | Non-blocking JSON snapshot (`version`, `state`, `active_model`, `launch_plan` incl. `strategy` and `mmproj_*`, `gpu` with `index`, `vram_tier`, `driver_version`, `temperature_c`, `host` RAM/CPU/threads, `models` with `file_size_gb`, `tuned`, `tuned_summary`, and cached `prediction`, `auto_yield`, `wddm_guard`, `telemetry`, `game_lock`, `active_preset`, `available_presets`, `security`) |
| `GET /admin/predict?model=<id>` | Full `PerformancePrediction` + `vram_tier` for a model (protected by `auth_middleware` + fail-closed `admin_localhost_only`; `404` on unknown model; caches metadata/forecast for `/admin/status`) |
| `POST /admin/load` | Detached background model load (JSON `{"model": "qwen4-q2"}` or query `?model=qwen4-q2`); returns `202 Accepted` (`loading`), `200 OK` (`already_ready`), `404` unknown model, or `503` + `Retry-After` when locked |
| `POST /admin/preset` | Switch runtime preset (JSON `{"preset": "long_ctx", "unload_active": true}` or query `?preset=long_ctx`; `"default"` / `null` resets; unknown ID → `400`) |
| `POST /admin/unload[?force=true]` | Graceful unload (or immediate kill with `?force=true`, also cancels mid-load) |
| `POST /admin/calibration/reset[?model=<id>]` | Reset WDDM calibration overrides, clean-run counters, and baseline speeds (single model or all) and save `vram_calibration.json` |
| `GET /admin/profiles` | List saved tuned profiles and their compatibility with the current `HardwareProfile` / backend version |
| `POST /admin/profiles/reset[?model=<id>]` | Delete saved tuned profile for a model (or all profiles) and persist `vram_profiles.json` |
| `POST /admin/lock` | Enable manual Game Lock (optional JSON `{"minutes": 120, "reason": "Gaming"}` or query `?minutes=120&reason=...`); cancels active load and unloads model |
| `POST /admin/unlock` | Remove manual Game Lock (returns `unlocked` or `auto_locked` if a conflicting GPU process is still running) |
| `POST /admin/models/rescan` | Rescan `[discovery] scan_dirs` asynchronously and return `ScanSummary` (`total_models`, `config_models`, `discovered_models`, `incomplete_models`, `cache_hits`, `parsed_count`) |
| `GET /admin/discover/recommended` | Offline curated recommendations tailored to the current `VramTier` plus disk space / `download_dir` status (no network calls) |
| `GET /admin/discover/search?q=<query>&limit=15` | Search GGUF repositories on Hugging Face |
| `GET /admin/discover/inspect?repo=<org/repo>&probe_top=4` | Inspect repository quants using HTTP `Range` GGUF header probes + `Solver v2` / `PerformanceModel` (`FitVerdict`, VRAM/RAM, `tok/s`, `mmproj`) |
| `GET /admin/downloads` | List active/recent download jobs, `download_dir`, and free disk space |
| `POST /admin/downloads/start` | Queue a resumable multi-shard download (JSON `{"repo": "org/repo", "quant": "...", "include_mmproj": true}` → `202 Accepted` or `400` if `download_dir` is unset) |
| `POST /admin/downloads/cancel` | Cancel a queued or active download job (JSON `{"id": "dl-1", "cleanup": false}`) |
| `POST /admin/optimize/start` | Start coordinate `Auto-Tuner` (`mode: "optimize"`) or single `Benchmark` (`mode: "bench"`) inside `Supervisor` (JSON `{"model": "...", "mode": "optimize", "budget": "quick", "goal": "balanced", "preset": null, "no_model_prune": false, "runs": null, "apply": true}`; returns `202 Accepted`, `404` unknown model, `409` conflict/busy, or `503` + `Retry-After` if locked) |
| `GET /admin/optimize/status` | Full `OptimizeJobSnapshot` (`status`, `elapsed_sec`, `eta_sec`, `current_stage`, `extra_args_warnings`, live `trials[]`, winner/speedup/accuracy summary, or `status: "idle"`) |
| `POST /admin/optimize/cancel` | Manually cancel the active optimization/benchmark job (`cancelled_by_user`), preserving completed trials in `ProfileStore` (`202 Accepted` or `409 Conflict` when idle) |

Point any OpenAI-compatible client (IDE agent, Python `openai` SDK, etc.) at:
- **Base URL**: `http://127.0.0.1:8080/v1`
- **API Key**: your configured `server.api_key` (sent via `Authorization: Bearer <token>` or `x-api-key: <token>`), or any non-empty string if auth is disabled
- **Model**: any `id` from `GET /v1/models`
- **Timeout**: set a generous client timeout (e.g. `180s+`) to cover cold starts of large MoE models.

Errors are returned in OpenAI JSON format (`400`/`404` `invalid_request_error`, `401` `authentication_error`, `403` `permission_error`, `507` `insufficient_vram`, `503` `backend_unavailable` / `gpu_locked`, `502` `bad_gateway`).

## Windows Background Install (`scripts/install.ps1` / `uninstall.ps1`)

The installer copies `target\release\vram-orchestrator.exe` to `%LOCALAPPDATA%\vram-orchestrator`, creates a zero-console launcher with log rotation running with `--tray --log-file`, and registers an **interactive-session** Scheduled Task (`AtLogOn` + 10s delay) so NVML accurately sees desktop WDDM graphics processes.

```powershell
# Install and start immediately (copies config.toml if present, otherwise config.example.toml)
.\scripts\install.ps1 -ConfigSource .\config.toml -StartNow

# Overwrite an existing installed config.toml
.\scripts\install.ps1 -ConfigSource .\config.toml -ForceConfig -StartNow

# Preview actions without modifying the system
.\scripts\install.ps1 -WhatIf

# Uninstall (preserves config.toml, vram_calibration.json, and logs)
.\scripts\uninstall.ps1

# Full removal including config and logs
.\scripts\uninstall.ps1 -Purge
```

## Building from Source

Requires Rust (stable, 2021 edition). On Windows, standard MSVC Build Tools (`x86_64-pc-windows-msvc`) or MinGW-w64 are recommended.

```bash
git clone https://github.com/fafry/vram-orchestrator.git
cd vram-orchestrator
cargo test
cargo clippy --all-targets -- -D warnings
cargo build --release
```

The release binary is placed at `target/release/vram-orchestrator.exe` (Windows) or `target/release/vram-orchestrator` (Linux).

## License

[MIT](LICENSE)

---

# Русский

[English](#vram-orchestrator) | **Русский**

Лёгкий локальный LLM-оркестратор на **Rust** с контролем VRAM, супервизором `llama-server` и OpenAI-совместимым SSE-прокси для **Windows** (с поддержкой Linux), рассчитанный на видеокарты **NVIDIA с 6–12 ГБ VRAM** (RTX 20–30 серии).

```mermaid
flowchart LR
    C["Client (IDE / Chat / Mobile)"] --> P["OpenAI Proxy + Auth"]
    P --> G["Game Lock (NVML + WinAPI)"]
    G --> S["Solver v2 (GGUF + VRAM/RAM + Presets + MMProj)"]
    S --> L["llama-server"]
    L --> W["WDDM Guard 2.0 (SSE timings + calibration decay)"]
```

---

## Зачем нужен vram-orchestrator?

На Windows с видеокартами до 12 ГБ VRAM обычные лаунчеры вроде Ollama при ошибке расчёта памяти не падают с OOM, а тихо вытесняют часть модели или KV-кэша в системную RAM через **WDDM-своп**. Скорость генерации падает до 1–2 tok/s без понятной причины.

`vram-orchestrator` **не** реализует свой движок инференса или CUDA-ядра. Он управляет внешним бинарником `llama-server` (`llama.cpp` или `ik_llama.cpp`): сам читает метаданные `.gguf`, узнаёт реально свободную физическую VRAM через **NVML**, подбирает оптимальный контекст, квантизацию KV-кэша и флаги оффлоада MoE, и прозрачно проксирует OpenAI-совместимые запросы с честным SSE-стримингом.

## Ключевые возможности

- **Быстрый парсер GGUF v2/v3** — читает метаданные и размеры тензоров без загрузки словаря токенов в RAM (`BufReader::seek_relative`). Поддерживает multi-shard split `.gguf`, гибридные attention/recurrent слои, явные `key_length`/`value_length`, послойный учёт MoE-экспертов (`moe_layer_bytes` по паттерну `blk.<N>.ffn_.*_exps.weight`), отделение встроенных **MTP / `nextn`-слоёв** (`has_mtp`, `mtp_layer_indices`, `mtp_bytes` исключены из `moe_layer_bytes`) и полную таблицу блоков `ggml_type`.
- **VRAM Budget Solver v2** — точный расчёт блоков KV-кэша (`f16`, `q8_0`, `q4_0`), резерв под SSM/recurrent state и compute buffer (большие словари и длинный контекст), обязательный `-fa on` для RTX 20–30, явный `-np 1`, нелинейный частичный `-ngl` для Dense-моделей, проверка совместимости draft-модели (`tokenizer.ggml.model` + `vocab_size`) и **HostTelemetry + Host RAM Guard** (`host_offload_bytes`, `available_ram_bytes`, `ram_warning`, автоподбор `-t` / `-tb`). Для MoE сначала выгружает `per_layer_token_embd` (`PerLayerEmbdCpu`), затем поддерживает **`static_partial`** (дефолт для `auto` — жадное заполнение `blk.<N>` снизу вверх + `+256 MiB` буфер), **`dynamic_cache`** (`--moe-cache-mib` + `--moe-cache-cpu-share`) и **`hybrid`** (~50/50). В `enable_mtp = "auto"` встроенный MTP (`draft-mtp`) включается только при `cpu_moe_layers == 0`.
- **Fail-Fast hot-swap и double-checked locking** — перед остановкой текущей модели прогоняет dry-check с `reclaimable_vram_bytes`. Если новая модель не влезает при `strict_gpu`, возвращает `507`, не убивая работающий сервер.
- **Windows Job Object (`KILL_ON_JOB_CLOSE`)** — дочерний `llama-server.exe` привязывается к Job Object и запускается с `CREATE_NO_WINDOW`, что гарантирует мгновенную очистку даже после `taskkill /F`. (На Unix используется `SIGTERM` → `SIGKILL`.)
- **Auto-Yield и Game Lock (v0.3.0 / v0.9.3)** — опрашивает как графические, так и CUDA compute процессы через кэшированный handle `Nvml` (`running_graphics_processes()` + `running_compute_processes()`, дедупликация по PID с `max` памяти — видны PyTorch, ComfyUI, Blender Cycles CUDA, Whisper и Ollama, а также WDDM `UsedGpuMemory::Unavailable`), с ignore-листом, порогом `min_vram_mb` (`250` MiB) и опциональным списком `force_lock_processes` (через нативный WinAPI `CreateToolhelp32Snapshot`, без внешних утилит). При конфликте включает `AutoLocked`, **мгновенно прерывает текущую загрузку модели** (`tokio::select!`), выгружает модель (или откладывает через `yield_pending` при активном SSE) и держит кулдаун `release_cooldown_sec` (`15с`) против петли «лаунчер → античит → игра». Запросы при блокировке сразу получают **HTTP `503` + `Retry-After`**; `X-Force-Load: true` обходит только `AutoLocked` (при `allow_force_header = true`), но не ручной `/admin/lock`.
- **WDDM Guard 2.0 и живая телеметрия `tok/s` (v0.3.0)** — проверяет расход VRAM **и** парсит `timings` (`prompt_per_second`, `predicted_per_second`, `predicted_n`) из JSON и SSE-потока без буферизации всего ответа. Хранит per-model EMA baseline скорости (`alpha = 0.2`) в `vram_calibration.json`, детектирует `speed_drop` при `speed_drop_consecutive` медленных ответах подряд (`>= speed_drop_min_tokens` и `< baseline * speed_drop_ratio`), повышает `extra_reserve_mb` и показывает `telemetry` в `/admin/status` и tooltip трея.
- **Фоновый прогрев `preload_model` и выбор GPU `gpu_index` (v0.3.0)** — опциональные `preload_model` + `preload_delay_sec` прогревают модель после старта `serve` (пропускается при активном Game Lock или уже загруженной/грузящейся модели, поддерживает cancel mid-load). Опциональный `gpu_index: Option<u32>` по умолчанию автоматически выбирает NVIDIA GPU с максимальной VRAM и передаёт `CUDA_DEVICE_ORDER=PCI_BUS_ID` + `CUDA_VISIBLE_DEVICES=<idx>` на multi-GPU системах.
- **Диагностическая команда `doctor [--json]` (v0.3.0 / v0.4.0 / v0.6.0)** — собирает расширенный **`HardwareProfile`** (vendor GPU, CUDA Compute Capability, список GPU и процессов через NVML, модель CPU из реестра Windows / `/proc/cpuinfo`, базовую частоту, ISA-флаги `AVX2`/`FMA`/`AVX512F`, RAM, формулу `-t`/`-tb` и стабильный **`HardwareFingerprint`**, с мягким фолбэком в CPU-профиль при отсутствии NVML), проверяет версию и поддерживаемые флаги бэкенда (`-ot`, `-fa`, `--moe-cache-mib`, `--spec-type`, `-t`, `-tb`, `--mmproj`, `--no-mmproj-offload`), валидность `config.toml` и `dry-run` для каждой модели (маскирует домашний каталог пользователя в `<USER_HOME>` в текстовом выводе).
- **Эмпирический `Benchmark Engine` (`bench`) (v0.6.0)** — воспроизводимые SSE-замеры (`stream: true`, `temperature: 0.0`, `seed: 42`, `cache_prompt: false` + короткий `nonce`), точный TTFT (`delta.content` / `delta.reasoning_content`), переиспользование `SseTimingsInspector`, фоновый `spawn_blocking`-поллер VRAM/RAM/конфликтов, классификация OOM, гарантированная очистка `llama-server`, прогрев под MoE/`mmap` (`>= 128` prompt / `48` gen tokens) и отдельная детекция холодного→тёплого `mmap`-разгона (`cold_mmap_warmup_detected`) без ложного штрафа за фоновую нагрузку.
- **Pure-Rust `Profile Store` и координатный `Auto-Tuner` (`optimize`, `profiles`) (v0.6.0 / v0.7.0)** — версионированное JSON-хранилище (`vram_profiles.json`, `schema_version = 2` с бесшовной миграцией `v0 → v1 → v2`, без `rusqlite`/C-зависимостей, атомарная запись + retry `PermissionDenied` в `spawn_blocking`, строгий `ProfileKey`, буфер `benchmark_history` на 500 записей, безопасный read-only фолбэк для будущих версий схемы) и 2-фазный тюнер для Dense/MoE (`--budget quick|deep`, `--goal balanced|max-decode|max-prefill`, `--dry-plan`, `--no-model-prune`, резерв слотов под Фазу 2, раннее отсечение по OOM/WDDM watermark, сохранение истории при отмене и блок `Prediction vs Actual` MAPE/MAE). В `serve` совместимые профили применяются автоматически, при нехватке живой VRAM происходит безопасный откат на `solver.rs`, а при WDDM spillover профиль отключается автоматически. В Web UI на карточках отображается бейдж **`TUNED`**, измеренная скорость, кнопка сброса и плашка **`Tuned Profile Applied`**.
- **Pure-Rust `Performance Model` (`predict`) (v0.7.0)** — без C/BLAS/ONNX-зависимостей: объединяет аналитический prior, взвешенный kNN по близости железа/модели/конфига и `11 × 11` Ridge-регрессию (`f64`, метод Гаусса с частичным выбором главного элемента) поверх `benchmark_history` для прогноза **Decode/Prefill TPS**, поправки **Peak VRAM** (`[-1500, +1500] MiB`), **`OOM risk`** и калиброванного **`confidence`** (`Low` / `Medium` / `High`). Используется для ранжирования кандидатов и **Model-Guided Pruning** (отсекает только при `confidence >= 0.70` и `oom_risk >= 0.75` либо скоре `< 0.65 * best_score`; Baseline `#0` не отсекается; отключается флагом `--no-model-prune`).
- **Тир-политика GPU `4–12+ ГБ` (`VramTier`) и детектор конфликтов `extra_args` (v0.7.0)** — классификация видеокарт в `cpu_only`, `entry_4gb`, `budget_6_to_8gb`, `mid_range_10_to_12gb`, `high_end_16_plus_gb`: подбор `batch_size`, WDDM-запас (чтобы `moe_cache` не забивал карту до `99%`), окна границы PCIe-оффлоада для Dense (с проверкой CPU-only `ngl = 0` на 4–8 ГБ при низкой доле GPU-слоёв), отступы `-1/-2` MoE-слоя, приоритет `q4_0` KV на 4 ГБ и пометка **`[HIGH RAM]`** (риск `mmap`-свопа при `<= 16 ГБ` RAM). `detect_extra_args_conflicts` предупреждает в `doctor` и `optimize` о флагах, перебивающих солвер/тюнер (`-t`, `-tb`, `-b`, `-ub`, `-ngl`, `-ctk`, `-ctv`, `-fa`).
- **Сетевая авторизация, CSRF / DNS Rebinding и защита бэкенда (v0.4.0 / v0.9.3)** — опциональные `api_key` (защищает `/v1/*` и `/admin/*`), отдельный `admin_api_key`, `admin_localhost_only = true` (блокирует не-loopback запросы и заголовки `X-Forwarded-For`/`Forwarded` на `/admin/*` с `403 Forbidden`), валидация `Host` от DNS Rebinding, CSRF-защита (`Sec-Fetch-Site`, loopback `Origin`, `Content-Type: application/json` на JSON `POST /admin/*`), security-заголовки Web UI (`X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, строгий `CSP`), `.no_proxy()` + `redirect::Policy::none()` на апстрим-клиенте, явные лимиты `DefaultBodyLimit` (`64 MiB` на `/v1/*`, `1 MiB` на `/admin/*`), эфемерный 256-битный `--api-key` на каждый запуск `llama-server`, SSRF-валидация HTTPS-only `hf_endpoint` (с отправкой `HF_TOKEN` только на `https://huggingface.co`, если не задан `allow_token_on_custom_endpoint = true`), поддержка `env:VAR_NAME`, сравнение токенов за константное время (`Authorization: Bearer` или `x-api-key`) и публичный минимальный `GET /health` (`{"status":"ok"}`). Ключи никогда не попадают в логи, `/admin/status` и `doctor`.
- **Мультимодальность `--mmproj` (v0.4.0)** — опциональные поля модели `mmproj_path` и `mmproj_offload_cpu`. Размер проектора определяется по заголовку GGUF (с фолбэком на размер файла). При GPU-размещении резервируется `mmproj_bytes + 256 MiB` **до** распределения MoE-слоёв и KV-кэша; при `mmproj_offload_cpu = true` вес учитывается в `host_offload_bytes` и передаётся `--no-mmproj-offload`.
- **Быстрые пресеты контекста и режима (v0.4.0)** — опциональная секция `[[presets]]` (если не задана, доступны 3 встроенных пресета `max_speed` 16k, `balanced` 32k, `long_ctx` 64k + виртуальный `"default"`). Переключаются через `POST /admin/preset` или подменю **«Пресет режима»** в трее без изменения `config.toml`; при `unload_active = true` активная модель выгружается перед следующим запросом, а активный пресет отображается в tooltip трея.
- **Нативный системный трей Windows (`--tray`)** — чистый `windows-sys` в отдельном OS-потоке, процедурные 32×32 RGBA иконки (без внешних `.ico`/`.png`), отдельная **фиолетовая иконка `Locked`**, пункт **«Открыть Web UI»** (открывает `http://127.0.0.1:<port>/` через WinAPI `ShellExecuteW` без окна консоли), переключатель **Game Lock**, подменю **«Пресет режима»** (работает напрямую, в обход HTTP-авторизации), живой tooltip по VRAM / `tok/s` / пресету, мягкая/принудительная выгрузка, открытие статуса и логов, единый graceful shutdown.
- **Встроенный офлайн Web UI Dashboard (v0.5.0 / v0.7.0 / v0.8.0 / v0.9.0)** — единый автономный HTML/CSS/JS-файл, вшитый в бинарник через `include_str!` (без Node.js, сборщиков и внешних CDN), доступный по адресу `http://127.0.0.1:8080/` (`GET /ui` редиректит на `/`). Отображает статус GPU/VRAM (SVG-кольцо, версия драйвера, температура, индекс GPU, бейдж **`Tier`**), телеметрию RAM/CPU/потоков, карточки моделей с бейджами **`AUTO` / `CONFIG`**, кнопкой **`Rescan Local`**, реальными деталями `launch_plan` (и строкой прогноза **`Est: ~XX.X tok/s decode · conf: ... (N runs)`** + предупреждение при `oom_risk >= 0.5` для не-тюненных моделей), загрузку (`POST /admin/load`) и выгрузку в один клик, переключение пресетов, управление Game Lock & Auto-Yield (живой таймер кулдауна/TTL и чипы процессов NVML), сброс калибровки WDDM Guard 2.0, отдельную вкладку **`Discover`** (счётчик активных загрузок, баннер GPU/`VramTier`/свободное место, поиск HF и быстрые фильтры, раскрываемая таблица квантов с `FitVerdict`/VRAM/RAM/`tok/s`/`mmproj`, живой прогресс загрузок + `Cancel` + toast) и встроенный запуск **Auto-Tuner / Benchmark** (см. ниже). На `/` и `/ui` действует fail-closed защита `admin_localhost_only`; при включённом `api_key` / `admin_api_key` на `401` открывается модальное окно ввода API-ключа (хранится только в `sessionStorage`, передаётся как `Authorization: Bearer <token>`).
- **Web UI Auto-Tuner и живой прогресс (v0.9.0)** — запуск координатного **Auto-Tuner (`Optimize`)** и одиночного **Benchmark (`Bench`)** прямо с карточки модели во встроенном Web UI без остановки службы. В модалке выбираются `Mode` (`Optimize` / `Bench`), `Budget` (`Quick` 6 попыток / `Deep` 14 попыток) или число повторов `Runs` (`2` / `3`), `Goal` (`Balanced` / `Max Decode` / `Max Prefill`), `Preset`, **`Model-Guided Pruning`** и **`Auto-Apply Winner`**. Во время прогона живая панель **`Auto-Tuner / Benchmark`** включает адаптивный поллинг **`1.2 s`** (с паузой при скрытой вкладке), показывает этапы (`Starting backend` / `Warmup` / `Run X/Y` / `Stopping backend`), `Elapsed` / `ETA`, прогресс-бар, предупреждения `extra_args`, таблицу **`Trials`** в реальном времени с подсветкой лидера/текущей попытки и кнопку **`Cancel`**. По завершении задача работает поверх общего `Arc<ProfileStore>` и вызывает `spawn_prediction_warmup()`, мгновенно обновляя бейдж **`TUNED`** и прогнозы `PerformanceModel` **без перезапуска службы**. В состоянии **`optimizing`** (пульсирующая янтарно-фиолетовая плашка сверху) простаивающая `Ready`-модель мягко выгружается перед стартом, `/v1/chat/completions` и `/v1/completions` возвращают **`503 Service Unavailable`** с **`Retry-After: 15`**, параллельные `load` / `preset` / `optimize` получают **`409 Conflict`**, а **`Game Lock`** / **`Auto-Yield`** мгновенно вытесняют задачу (`cancelled_by_game_lock`), останавливают тестовый бэкенд, сохраняют уже пройденные попытки в `ProfileStore::benchmark_history` и переводят службу в `locked`.
- **Локальное автосканирование GGUF и динамический каталог (v0.8.0)** — рекурсивный сканер по `[discovery] scan_dirs` (до `max_scan_depth`, игнор `.part`/`.tmp`/скрытых/`imatrix`), регистронезависимая группировка split-шардов (`*-00001-of-0000N.gguf`) с проверкой комплектности (`missing_shards`), автопривязка `mmproj*.gguf` (единственный в папке или по наибольшему общему префиксу), инкрементальный кэш метаданных по `(canonical_path, modified_unix_sec, total_bytes)` и стабильные slug ID с приоритетом ручных `[[models]]` из `config.toml` при коллизии ID или пути. Динамический `ModelCatalog` (`Arc<RwLock<...>>`) встроен в `Supervisor`, `/v1/models`, `/v1/chat/completions`, `/admin/load`, `/admin/status`, `/admin/predict` и CLI `bench` / `optimize` / `predict` — обнаруженные и только что скачанные модели доступны сразу без правки `config.toml` и перезапуска `serve`.
- **Hugging Face Discover, удалённая `Range`-инспекция и возобновляемый `Download Manager` (v0.8.0)** — **строго offline-first**: никаких фоновых сетевых запросов при старте или опросе `/admin/status`; обращения к HF выполняются только по явному вызову CLI (`discover` / `pull`) или `/admin/discover/*` / `/admin/downloads/*`. Включает офлайн курируемый каталог под `VramTier` (`Qwen`, `Gemma`, `Llama`, `DeepSeek`, `Mistral`), поиск по HF API (`15s` таймаут, опциональный Bearer-токен из `hf_token_env`), группировку split-шардов и `mmproj`, чтение удалённых GGUF-заголовков через HTTP `Range` (`2 MiB` → один повтор `8 MiB` при `HeaderTruncated`, TTL-кэш 15 минут, общий `parse_gguf_header_from_reader` без дублирования парсера), оценку `Solver v2` + `PerformanceModel` с `FitVerdict` (`AllGpu`, `HybridOptimal`, `PartialOffload`, `TightSwapRisk`, `TooLarge` — рабочие разреженные MoE-планы `PartialMoeOffload` через `mmap` получают `TightSwapRisk` до `total_ram * 2.5`) и однопоточную очередь загрузок с защитой от path traversal/симлинков, проверкой места (`total_bytes + 2 GiB`), докачкой `.part` по `Range`, проверкой SHA256 (`sha2`) до атомарного `rename`, отменой и автосканированием в `ModelCatalog`.
- **Фоновая установка без окна консоли** — `scripts/install.ps1` и `scripts/uninstall.ps1` настраивают задачу в Планировщике заданий Windows в интерактивной сессии (`AtLogOn + 10s`) с ротацией логов.

## Реальные замеры (обезличено)

Стенд: **RTX 3080 Ti (12 ГБ VRAM)**, **24.5 ГБ split-GGUF модель 35B MoE** (2 шарда, 912 тензоров, 41 слой: 11 KV-attn + 30 recurrent, словарь 248 320 токенов):

| Метрика | Результат |
| :--- | :--- |
| Парсинг GGUF (24.5 ГБ split, пропуск словаря) | **~15–38 мс** (в 187× быстрее наивного seek) |
| 35B MoE @ 32k ctx (`f16` KV, `-ngl 999`, `-ot`) | Прогноз `3012.9 MiB`, факт **`2525.4–2599.9 MiB`** (без WDDM-свопа) |
| Задержка `/admin/status` во время загрузки модели | **`18.7–61.6 мс`** (`< 65 мс`, без блокировок) |
| Fail-Fast: неизвестная модель / огромный `min_ctx` | `404` за `14.1 мс` / `507` за `43.2 мс` (активная модель продолжает работать) |
| Срабатывание Auto-Yield (`debounce_ticks = 2`, WDDM `Unavailable`) | **`1.10 с`** до чистой выгрузки модели |
| Windows Job Object (`taskkill /F` по оркестратору) | Дочерний `llama-server.exe` завершается в течение **1 с**, VRAM освобождается сразу |

### A/B-бенчмарк: `PartialMoeOffload` (v0.1.1)

Тот же стенд **RTX 3080 Ti (12 ГБ VRAM)** и **Qwen4-35B-A3B (`UD-IQ2_XS`, `32k` `f16` KV, `-fa on`, `-np 1`)**, `cache_prompt = false`, `temperature = 0.0`, `seed = 42`, `max_tokens = 256` (1 прогрев + 2 прогона):

| Стратегия | MoE-слоёв на GPU | Фактическая VRAM | Prefill (тёплый / среднее) | Генерация (тёплая / среднее) |
| :--- | :---: | :---: | :---: | :---: |
| `MoeAndPerLayerEmbdCpu` (v0.1.0) | `0 / 41` | `3277 MiB` | `211.79` / `110.64 tok/s` | `26.14` / `21.43 tok/s` |
| **`PartialMoeOffload` (v0.1.1)** | **`30 / 41`** | **`10346 MiB`** | **`526.70`** (`2.49×`) / `279.06 tok/s` | **`62.18`** (`2.38×`) / `50.14 tok/s` |

Точность расчёта VRAM: при добавлении 30 MoE-слоёв прогноз составил `+7092.0 MiB`, фактический прирост — **`+7068.6 MiB`** (точность `99.67%`), свободный остаток **`1123 MiB`**, `WDDM spillover = false`.

### Замеры Солвера v2: `UD-IQ2_XS` vs `UD-Q3_K_XL` и тест A / B / C / D (v0.2.0)

Тот же стенд **RTX 3080 Ti (12 ГБ VRAM)** + **16 ГБ RAM (6C/12T CPU)**, `32k` контекст, `cache_prompt = false`, `temperature = 0.0`, `seed = 42`, `max_tokens = 256` (1 прогрев + 2 прогона):

| Модель / Конфигурация | MoE GPU / Cache | MTP / Потоки | Факт VRAM (`free`) | Prefill (R1 / R2) | Генерация (R1 / R2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `UD-IQ2_XS` (`f16` KV, 23.3 GiB) | `29/41` / — | off / default | `9851 MiB` (`1200`) | `27.12` / **`486.88 tok/s`** | `37.22` / **`58.76 tok/s`** |
| `UD-Q3_K_XL` (`f16` KV, 29.4 GiB) | `18/41` / — | off / default | `10276 MiB` (`948`) | `11.42` / `253.42 tok/s` | `21.76` / `41.81 tok/s` |
| `UD-Q3_K_XL` (`q8_0` KV, v0.1.1) | `19/41` / — | off / default | `10127 MiB` (`1122`) | `11.43` / `262.53 tok/s` | `23.48` / `45.22 tok/s` |
| **A**: `static_partial` (MTP off) | **`19/40`** / — | off / `-t 6 -tb 10` | `10212 MiB` (`1227`) | `7.93` / **`263.86 tok/s`** | `24.02` / **`41.46 tok/s`** |
| **B**: `static_partial` (MTP on) | `18/40` / — | `on (n=3)` / `-t 6 -tb 10` | `10533 MiB` (`926`) | `9.57` / `162.48 tok/s` | `16.99` / `34.02 tok/s` |
| **C**: `dynamic_cache` (`share=0.95`) | `0/40` / `6528 MiB` | `on (n=3)` / `-t 6 -tb 10` | `10588 MiB` (`827`) | `5.66` / `49.27 tok/s` | `15.25` / `37.70 tok/s` |
| **D**: `hybrid` (`share=0.50`) | `8/40` / `3520 MiB` | `on (n=3)` / `-t 6 -tb 10` | `10280 MiB` (`984`) | `6.23` / `67.43 tok/s` | `25.89` / `25.36 tok/s` |

Контрольный замер потоков на `UD-Q3_K_XL` (`static_partial`, MTP off, `q8_0` KV): default `176.79 / 45.97 tok/s`, `-t 6 -tb 10` `259.23 / 45.07 tok/s`, **`-t 8 -tb 10` `274.93 / 46.41 tok/s`** (тёплый prefill / генерация).

**Почему в `auto` выбраны `static_partial` и отключение MTP при CPU-оффлоаде MoE (12 ГБ VRAM + 16 ГБ RAM):**
- **Prefill быстрее в 3.9×–9.6×**, чем с `--moe-cache-mib` (`263.86` против `67.43` `hybrid` / `49.27` `C2` / `27.45` `C1` tok/s), так как батч промпта не «вымывает» динамический кэш через все 40 слоёв.
- **Отключение MTP при CPU-оффлоаде MoE убирает лишний трафик на CPU**: проверка 3 draft-токенов гоняет батчи через 22 CPU-слоя при acceptance `~44%`, замедляя и prefill (`263.86 → 162.48`), и генерацию (`41.46 → 34.02 tok/s`).
- Ни одного срабатывания WDDM-свопа во всех прогонах (`827–1227 MiB` свободной VRAM).

### Реальные замеры Auto-Tuner (v0.6.0)

Тот же стенд **RTX 3080 Ti (12 ГБ VRAM, драйвер `610.88`)** + **16 ГБ RAM (Ryzen 5 5600, 6C/12T CPU)**, `llama-server 1.1.1-dev (build 12995)`, `vram-orchestrator optimize --budget quick --goal balanced --apply` (без перекрывающих флагов `-t/-tb` в `extra_args`):

| Модель (ID и квант) | Ctx | Стратегия: Baseline → Winner | Потоки (`-t / -tb`) | Decode (`tok/s`) | Prefill (`tok/s`) | TTFT (`ms`) | Peak VRAM (`MiB`) | Startup (`ms`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen4-q3`** (`Qwen4-35B-A3B UD-Q3_K_XL`, `28.76 GiB`) | `32k` | `static_partial` (`19 → 17` MoE GPU) | `8/10 → 10/10` | `19.47 →` **`27.74`** (`+42.5%`) | `105.13 →` **`133.54`** (`+27.0%`) | `4209.7 →` **`3363.9`** (`-20.1%`) | `11233.6 →` **`10447.2`** (`-786.5`) | `168765 → 71722` |
| **`qwen4-q2`** (`Qwen4-35B-A3B UD-IQ2_XS`, `22.79 GiB`) | `64k` | `static_partial` (`30` MoE GPU, `#0` лидирует) | **`8/10`** (по умолч.) | **`47.74`** (`+0.0%`) | **`243.61`** (`+0.0%`) | **`1989.6`** | `12145.0` | `63871` |

**Ключевые выводы:**
- **`qwen4-q3`:** вынос 2 MoE-слоёв в RAM (`19 → 17`) и `-t 10 -tb 10` освободили `786.5 MiB` VRAM, ускорив decode на **`+42.5%`**, prefill на **`+27.0%`** и снизив TTFT на **`-20.1%`**. Стратегия `hybrid` проиграла по prefill (`52.86 tok/s`, TTFT `7949.6 ms`).
- **`qwen4-q2`:** после удаления дублирующих `-t/-tb` Фаза 2 реально перебрала потоки на `static_partial (gpu_moe=30)`. Значения по умолчанию солвера **`-t 8 -tb 10`** (`#0`, score `1.0000`) обогнали и `-t 6 -tb 10` (`39.14 / 180.99 tok/s`, score `0.8085`), и `-t 10 -tb 10` (`46.47 / 191.03 tok/s`, score `0.9174`). Вариант `#2` (`gpu_moe=28`) показал чуть выше decode (`49.43 tok/s`) с запасом `+514 MiB` по VRAM (`11631.1 MiB`), но холодный `mmap` занизил его медиану prefill (`150.18 tok/s`; тёплый замер `242.54 tok/s`).

> **Примечание:** для `qwen4-q2` в `extra_args` активен `--spec-type draft-mtp --spec-draft-n-max 2` (что объясняет разброс скорости между сэмплами из-за переменного draft acceptance и детекции `cold_mmap_warmup_detected`). При `64k` контексте и `gpu_moe=30` Peak VRAM вплотную приближается к лимиту `12288 MiB` (`12145.0 MiB`, запас ~`143 MiB`); снижение до `gpu_moe=28` оставляет ~`657 MiB` свободными.

<details>
<summary>Полные таблицы попыток Auto-Tuner (`qwen4-q3` и `qwen4-q2`)</summary>

**`qwen4-q3` (`budget=quick`, выполнено 6 из 10; `d6b917b3d8efe693`)**

| # | Фаза | Diff от базы | Decode (`tok/s`) | Prefill (`tok/s`) | TTFT (`ms`) | Peak VRAM (`MiB`) | Startup (`ms`) | Статус | Score |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `#0` | Baseline | `baseline` (`gpu_moe=19, t=8/10`) | `19.47` | `105.13` | `4209.7` | `11233.6` | `168765` | `OK` (`cold_mmap`) | `1.0000` |
| `#1` | Phase 1 | `gpu_moe=18` | `26.05` | `94.25` | `4881.2` | `10832.1` | `84872` | `OK` (`cold_mmap`) | `1.2022` |
| `#2` | Phase 1 | `gpu_moe=17` | `28.29` | `121.08` | `3912.5` | `10454.7` | `78675` | `OK` (`cold_mmap`) | `1.3551` |
| `#3` | Phase 1 | `moe=Hybrid, gpu_moe=9, moe_cache=3712M` | `24.31` | `52.86` | `7949.6` | `11264.7` | `61771` | `OK` | `1.0273` |
| `#4` | Phase 1 | `moe=dynamic_cache, moe_cache=7040M` | `—` | `—` | `—` | `—` | `—` | не запускался (P1 cap = 4) | `—` |
| `#5` | Phase 1 | `kv=q4_0/q4_0 (gpu_moe=20)` | `—` | `—` | `—` | `—` | `—` | не запускался (P1 cap = 4) | `—` |
| `#6` | Phase 2 | `gpu_moe=17, t=6/10` | `17.68` | `90.59` | `4957.9` | `10453.6` | `104225` | `OK` (unpromising) | `0.8930` |
| **`#7`** | **Phase 2** | **`gpu_moe=17, t=10/10`** | **`27.74`** | **`133.54`** | **`3363.9`** | **`10447.2`** | **`71722`** | **`OK` (Winner, `cold_mmap`)** | **`1.3765`** |
| `#8` | Phase 2 | `batch=256` | `—` | `—` | `—` | `—` | `—` | не запускался (quick cap = 6) | `—` |
| `#9` | Phase 2 | `batch=1024` | `—` | `—` | `—` | `—` | `—` | не запускался (quick cap = 6) | `—` |

**`qwen4-q2` (`budget=quick`, выполнено 6 из 10; `246cae2196f7e50c`)**

| # | Фаза | Diff от базы | Decode (`tok/s`) | Prefill (`tok/s`) | TTFT (`ms`) | Peak VRAM (`MiB`) | Startup (`ms`) | Статус | Score |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **`#0`** | **Baseline** | **`baseline` (`gpu_moe=30, t=8/10`)** | **`47.74`** | **`243.61`** | **`1989.6`** | `12145.0` | `63871` | **`OK` (Winner, `cold_mmap`)** | **`1.0000`** |
| `#1` | Phase 1 | `gpu_moe=29` | `8.48` | `48.46` | `9992.5` | `11882.5` | `52022` | `OK` (unpromising, `cold_mmap`) | `0.1840` |
| `#2` | Phase 1 | `gpu_moe=28` | `49.43` | `150.18` | `4670.3` | `11631.1` | `37405` | `OK` (`cold_mmap`) | `0.8907` |
| `#3` | Phase 1 | `moe=Hybrid, gpu_moe=15, moe_cache=3648M` | `27.51` | `136.43` | `3053.6` | `12168.8` | `9964` | `OK` (unpromising; dec var `27.1%`) | `0.5631` |
| `#4` | Phase 1 | `moe=dynamic_cache, moe_cache=7104M` | `—` | `—` | `—` | `—` | `—` | не запускался (P1 cap = 4) | `—` |
| `#5` | Phase 1 | `kv=q4_0/q4_0 (gpu_moe=31)` | `—` | `—` | `—` | `—` | `—` | не запускался (P1 cap = 4) | `—` |
| `#6` | Phase 2 | `t=6/10` | `39.14` | `180.99` | `2311.9` | `12154.3` | `12190` | `OK` (`cold_mmap`) | `0.8085` |
| `#7` | Phase 2 | `t=10/10` | `46.47` | `191.03` | `2513.4` | `12144.8` | `9756` | `OK` (`cold_mmap`) | `0.9174` |
| `#8` | Phase 2 | `batch=256` | `—` | `—` | `—` | `—` | `—` | не запускался (quick cap = 6) | `—` |
| `#9` | Phase 2 | `batch=1024` | `—` | `—` | `—` | `—` | `—` | не запускался (quick cap = 6) | `—` |

</details>

## Быстрый старт (Quick Start)

### Вариант 1: Установка одной командой из GitHub Releases (Windows, без Rust)

```powershell
irm https://raw.githubusercontent.com/fafry/vram-orchestrator/main/scripts/install-release.ps1 | iex
```

Что делает установщик:
- Запрашивает последний релиз (`vram-orchestrator-windows-x64.exe` + `SHA256SUMS.txt`) через GitHub API и проверяет контрольную сумму **SHA-256** до замены файлов.
- Мягко останавливает уже запущенный оркестратор (учитывая возможный `401 Unauthorized` при включённом `api_key`).
- Устанавливает бинарник в `%LOCALAPPDATA%\vram-orchestrator\vram-orchestrator.exe`.
- Если `config.toml` ещё нет — скачивает `config.example.toml` как шаблон (существующий конфиг не перезаписывается).
- Регистрирует задачу Планировщика Windows в интерактивной сессии (`AtLogOn + 10s`), если не передан флаг `-NoAutoStart`.

После установки заполните **2 строки** в `%LOCALAPPDATA%\vram-orchestrator\config.toml` (путь к `llama-server.exe` в `llama_cpp` и путь к `.gguf`-модели в `path`) и запустите проверку:

```powershell
& "$env:LOCALAPPDATA\vram-orchestrator\vram-orchestrator.exe" --config "$env:LOCALAPPDATA\vram-orchestrator\config.toml" doctor
```

При локальном запуске скрипта поддерживаются параметры `-Version <tag|latest>`, `-InstallDir <path>` и `-NoAutoStart`.

### Вариант 2: Сборка из исходников (`cargo`)

Для локальной сборки (или Linux) выполните шаги из раздела [Сборка из исходников](#сборка-из-исходников-building-from-source), затем:

```powershell
Copy-Item config.example.toml config.toml
.\target\release\vram-orchestrator.exe --config config.toml dry-run "C:\path\to\model.gguf"
.\target\release\vram-orchestrator.exe --config config.toml serve --tray
```

## Конфигурация (Configuration)

Полный шаблон с комментариями находится в [`config.example.toml`](config.example.toml). Основные секции:

- `[server]` — `host`, `port` (по умолчанию `127.0.0.1:8080`), `idle_timeout_sec` (`300`), `startup_timeout_sec` (`180`), опциональные `preload_model` и `preload_delay_sec` (`15`), а также настройки авторизации: `api_key`, `admin_api_key` (поддерживают `env:VAR_NAME`) и `admin_localhost_only` (по умолчанию `true`).
- `[backends]` — карта исполняемых файлов бэкендов, например `llama_cpp` и опциональный `ik_llama`.
- `[solver]` — опциональный `gpu_index` (`None` = автовыбор GPU с макс. VRAM), `strict_gpu`, `safety_margin_mb` (алиас `vram_reserve_mb`), `cuda_overhead_mb`, `kv_cache_preferences` (`["f16", "q8_0", "q4_0"]`), `target_context` (`desired_ctx`), `min_context` (`min_ctx`), `max_context`, `parallel`, `allow_moe_cpu_offload`, `allow_embedding_cpu_offload`.
- `[auto_yield]` — `enabled`, `poll_interval_sec`, `min_free_vram_mb` (держите ниже `solver.safety_margin_mb`), `debounce_ticks`, `ignore_processes`, `lock_on_conflict`, `min_vram_mb`, `release_cooldown_sec`, `force_lock_processes`, `allow_force_header`.
- `[wddm_guard]` — `enabled`, `danger_free_floor_mb`, `overrun_tolerance_mb`, `calibration_step_mb`, `max_extra_reserve_mb`, `calibration_file`, `speed_drop_detection`, `speed_drop_ratio`, `speed_drop_min_tokens`, `speed_drop_consecutive`, `decay_after_clean_runs` (`5`), `decay_step_mb` (`128`).
- `[tuner]` — опциональные `auto_apply_profiles` (по умолчанию `true`) и `profile_store_path` (по умолчанию `"vram_profiles.json"`, разрешается относительно каталога конфига).
- `[tray]` — `enabled = false` (переопределяется флагами `--tray` / `--no-tray`).
- `[discovery]` — опциональные настройки локального автосканирования, зеркала Hugging Face и загрузок (все поля `#[serde(default)]`, 100% обратная совместимость): `scan_dirs` (по умолчанию `[]`), `download_dir` (по умолчанию `None` → берётся `scan_dirs[0]`), `max_scan_depth` (`3`), `default_backend` (`"llama_cpp"`), `default_ctx` (`16384`), `hf_endpoint` (`"https://huggingface.co"` — поддержка зеркал), `hf_token_env` (`"HF_TOKEN"` — читается из окружения, не хранится в TOML и не отдаётся в `/admin/status`), `verify_sha256` (`true`).
- `[[presets]]` — опциональные быстрые пресеты (`id`, `label`, `desired_ctx`, `kv_cache_preferences`, `moe_strategy`). Если секция отсутствует, доступны 3 встроенных пресета плюс виртуальный `"default"` («По конфигу модели»): `max_speed` (`16384`, `q8_0`), `balanced` (`32768`, `q8_0`), `long_ctx` (`65536`, `q8_0`/`q4_0`).
- `models_dir` — опциональная папка для автообнаружения `.gguf` (игнорирует не-первые шарды `*-00002-of-*`, `mmproj`, `imatrix`).
- `[[models]]` — явный список моделей (`id`, `path`, `backend`, `desired_ctx`, `min_ctx`, `strict_gpu`, `draft_model`, `mmproj_path`, `mmproj_offload_cpu`, `extra_args`). Ручные записи имеют приоритет над автообнаружением с тем же `id`.

## CLI (`dry-run` / `serve --tray`)

Глобальный флаг: `--config <path>`

### `dry-run <path>` / `dry-run --model <id>`
Парсит `.gguf` файл (или папку, либо модель из конфига через `--model <id>`), опрашивает NVML и телеметрию RAM/CPU хоста, выводит раскладку памяти (включая `MTP / nextn`, `gpu_moe_layers` / `total_moe_layers`, `gpu_moe_bytes` / `cpu_moe_bytes`, `moe_cache_mib`, `mtp_enabled`, `threads` / `threads_batch`, статус конфликтов `extra_args`, `host_offload_bytes` vs `available_ram_bytes`) и готовую команду `llama-server`.

Основные флаги:
- `--model <id>` — выбрать модель по ID из `config.toml` (или `scan_dirs`), применить её настройки и проверить `extra_args` на конфликты с солвером
- `--gpu <index>` — индекс видеокарты
- `--mock-vram-mb <mb>` (алиас `--vram-mb`) / `--total-vram-mb <mb>` — симуляция VRAM без NVML
- `--reclaimable-vram-mb <mb>` — учёт VRAM, освобождаемой при выгрузке текущей модели
- `--target-ctx <n>` / `--min-ctx <n>` / `--strict-gpu <true|false>`
- `--kv <f16|q8_0|q4_0>` — приоритетная квантизация KV-кэша
- `--draft <path>` — проверка совместимости draft-модели (`-md` / `-ngld`)
- `--mmproj <path>` / `--mmproj-offload-cpu` — проверка резерва VRAM под мультимодальный проектор (`mmproj_bytes + 256 MiB`) или выноса на CPU (`--no-mmproj-offload`)
- `--llama-server <path>` — путь к бинарнику в выводимой команде

### `doctor [--json]`
Проверяет версию драйвера NVML, список GPU (и выбранный индекс), активные GPU-процессы, RAM/CPU хоста и формулу `-t`/`-tb`, версию и поддерживаемые флаги бэкенда по `--help`, предупреждения валидации `config.toml` и краткий `dry-run` для каждой модели. В текстовом выводе домашний каталог пользователя маскируется в `<USER_HOME>`.

### `bench`
Запускает изолированный эмпирический бенчмарк на свободном эфемерном порту (не затрагивая работающий `serve`):
```text
vram-orchestrator bench --model <id> [--preset <id>] [--runs 3] [--prompt-tokens 512] [--gen-tokens 128] [--no-warmup] [--json]
```

### `optimize`, `predict` и `profiles`
Запускает 2-фазный тир-ориентированный координатный `Auto-Tuner` (Фаза 1 — раскладка памяти/offload, Фаза 2 — потоки и `batch_size`, с резервом минимум 2 слотов под Фазу 2 при `max_trials >= 4`, ранжированием `PerformanceModel`, флагом `--no-model-prune` и сводкой `Prediction vs Actual`), считает одиночный прогноз и управляет сохранёнными профилями:
```text
vram-orchestrator optimize --model <id> [--preset <id>] [--budget quick|deep] [--goal balanced|max-decode|max-prefill] [--max-trials N] [--apply | --no-apply] [--dry-plan] [--no-model-prune] [--store <path>] [--json]
vram-orchestrator predict --model <id> [--preset <id>] [--store <path>] [--json]
vram-orchestrator profiles list [--store <path>] [--json]
vram-orchestrator profiles clear [--model <id>] [--store <path>]
```

### `scan`, `discover` и `pull` (v0.8.0)
Локальное автосканирование GGUF (группировка split-шардов, автопривязка `mmproj`, приоритет ручного `config.toml`, динамический каталог без перезапуска `serve`), подбор совместимых квантов с Hugging Face через HTTP `Range` (`Solver v2` + `PerformanceModel` + `FitVerdict`) и возобновляемый менеджер загрузок с проверкой SHA256. **Offline-first:** никаких автоматических фоновых запросов в сеть без явного вызова CLI или вкладки **Discover** в Web UI.
```text
vram-orchestrator scan [--dir <path>] [--json]
vram-orchestrator discover [--query <text>] [--repo <org/repo>] [--limit 10] [--json]
vram-orchestrator pull <org/repo> --quant <name> [--with-mmproj] [--dir <path>]
```
Без флагов `discover` выводит офлайн курируемые рекомендации под текущий `VramTier`.

### `serve`
Запускает OpenAI-совместимый HTTP/SSE-прокси с ленивой загрузкой моделей:
- `--host <addr>` / `--port <port>` — адрес и порт прослушивания
- `--tray` / `--no-tray` — включить или отключить иконку в системном трее Windows
- `--log-file <path>` — запись логов в файл (также читается `VRAM_ORCHESTRATOR_LOG_FILE`; используется пунктом меню **Open Logs** в трее)

## HTTP API и подключение OpenAI-клиентов

| Метод и путь | Описание |
| :--- | :--- |
| `GET /` / `GET /ui` | Встроенный офлайн Web UI Dashboard (`text/html; charset=utf-8`, `/ui` редиректит на `/`); действует fail-closed защита `admin_localhost_only` без требования `Authorization` для статического HTML |
| `GET /health` | Публичная минимальная проверка живости (`{"status": "ok"}`, без авторизации) |
| `GET /v1/models` | Список доступных моделей в формате OpenAI |
| `POST /v1/chat/completions` | Прокси для chat completions (lazy load, hot-swap, SSE-стриминг, отмена при обрыве клиента) |
| `POST /v1/completions` | Прокси для text completions |
| `GET /admin/status` | Неблокирующий статус (`version`, `state`, `active_model`, `launch_plan` вкл. `strategy` и `mmproj_*`, `gpu` с `index`, `vram_tier`, `driver_version`, `temperature_c`, `host` RAM/CPU/потоки, `models` с `file_size_gb`, `tuned`, `tuned_summary` и кэшированным `prediction`, `auto_yield`, `wddm_guard`, `telemetry`, `game_lock`, `active_preset`, `available_presets`, `security`) |
| `GET /admin/predict?model=<id>` | Полный `PerformancePrediction` + `vram_tier` для модели (под `auth_middleware` + fail-closed `admin_localhost_only`; `404` для неизвестной модели; кэширует метаданные и прогноз для `/admin/status`) |
| `POST /admin/load` | Отвязанная фоновая загрузка модели (JSON `{"model": "qwen4-q2"}` или query `?model=qwen4-q2`); возвращает `202 Accepted` (`loading`), `200 OK` (`already_ready`), `404` для неизвестной модели или `503` + `Retry-After` при активном Game Lock |
| `POST /admin/preset` | Переключение пресета (JSON `{"preset": "long_ctx", "unload_active": true}` или query `?preset=long_ctx`; `"default"` / `null` сбрасывает; неизвестный ID → `400`) |
| `POST /admin/unload[?force=true]` | Мягкая выгрузка модели (или принудительная с `?force=true`, также отменяет загрузку mid-load) |
| `POST /admin/calibration/reset[?model=<id>]` | Сброс калибровки WDDM, счётчиков чистых запусков и baseline скорости (для одной модели или всех) с сохранением `vram_calibration.json` |
| `GET /admin/profiles` | Список сохранённых тюнинг-профилей и их совместимость с текущим `HardwareProfile` / версией бэкенда |
| `POST /admin/profiles/reset[?model=<id>]` | Удалить сохранённый профиль модели (или все) и сохранить `vram_profiles.json` |
| `POST /admin/lock` | Включает ручной Game Lock (опциональный JSON `{"minutes": 120, "reason": "Gaming"}` или query `?minutes=120&reason=...`), отменяет загрузку и выгружает модель |
| `POST /admin/unlock` | Снимает ручной Game Lock (возвращает `unlocked` или `auto_locked`, если конфликтующий GPU-процесс ещё запущен) |
| `POST /admin/models/rescan` | Пересканирует `[discovery] scan_dirs` в `spawn_blocking` и возвращает `ScanSummary` |
| `GET /admin/discover/recommended` | Офлайн курируемые рекомендации под текущий `VramTier` и статус `download_dir` / свободного места (без сетевых запросов) |
| `GET /admin/discover/search?q=<query>&limit=15` | Поиск GGUF-репозиториев на Hugging Face |
| `GET /admin/discover/inspect?repo=<org/repo>&probe_top=4` | Инспекция квантов репозитория через HTTP `Range` чтение GGUF-заголовков + оценка `Solver v2` / `PerformanceModel` (`FitVerdict`, VRAM/RAM, `tok/s`, `mmproj`) |
| `GET /admin/downloads` | Список активных и недавних загрузок, `download_dir` и свободное место на диске |
| `POST /admin/downloads/start` | Постановка возобновляемой загрузки в очередь (JSON `{"repo": "org/repo", "quant": "...", "include_mmproj": true}` → `202 Accepted` или `400` при незаданном `download_dir`) |
| `POST /admin/downloads/cancel` | Отмена задачи загрузки (JSON `{"id": "dl-1", "cleanup": false}`) |
| `POST /admin/optimize/start` | Запуск координатного `Auto-Tuner` (`mode: "optimize"`) или одиночного `Benchmark` (`mode: "bench"`) внутри `Supervisor` (JSON `{"model": "...", "mode": "optimize", "budget": "quick", "goal": "balanced", "preset": null, "no_model_prune": false, "runs": null, "apply": true}`; возвращает `202 Accepted`, `404` неизвестная модель, `409` конфликт/занято или `503` + `Retry-After` при `Game Lock`) |
| `GET /admin/optimize/status` | Полный снимок `OptimizeJobSnapshot` (`status`, `elapsed_sec`, `eta_sec`, `current_stage`, `extra_args_warnings`, живая таблица `trials[]`, итог победителя/ускорения/MAPE или `status: "idle"`) |
| `POST /admin/optimize/cancel` | Ручная отмена активной задачи оптимизации/бенчмарка (`cancelled_by_user`) с сохранением завершённых попыток в `ProfileStore` (`202 Accepted` или `409 Conflict`, если активной задачи нет) |

Настройки для любого OpenAI-совместимого клиента (IDE-агент, Python `openai` SDK и т.д.):
- **Base URL**: `http://127.0.0.1:8080/v1`
- **API Key**: ваш `server.api_key` (заголовок `Authorization: Bearer <token>` или `x-api-key: <token>`), либо любая непустая строка, если авторизация выключена
- **Model**: любой `id` из `GET /v1/models`
- **Timeout**: задайте с запасом (например, `180s+`) на случай холодного старта тяжёлой MoE-модели.

Ошибки возвращаются в формате OpenAI JSON (`400`/`404` `invalid_request_error`, `401` `authentication_error`, `403` `permission_error`, `507` `insufficient_vram`, `503` `backend_unavailable` / `gpu_locked`, `502` `bad_gateway`).

## Фоновая установка на Windows (`scripts/install.ps1` / `uninstall.ps1`)

Скрипт копирует `target\release\vram-orchestrator.exe` в `%LOCALAPPDATA%\vram-orchestrator`, создаёт скрытый лаунчер с ротацией логов (запуск с `--tray --log-file`) и регистрирует задачу в Планировщике заданий Windows в **интерактивной сессии** (`AtLogOn` + задержка 10 с), чтобы NVML корректно видел WDDM-процессы рабочего стола.

```powershell
# Установка и немедленный запуск (копирует config.toml или config.example.toml)
.\scripts\install.ps1 -ConfigSource .\config.toml -StartNow

# Перезапись уже установленного config.toml
.\scripts\install.ps1 -ConfigSource .\config.toml -ForceConfig -StartNow

# Пробный прогон без изменений в системе
.\scripts\install.ps1 -WhatIf

# Удаление бинарника и задачи (config.toml, vram_calibration.json и логи сохраняются)
.\scripts\uninstall.ps1

# Полное удаление вместе с конфигом и логами
.\scripts\uninstall.ps1 -Purge
```

## Сборка из исходников (Building from Source)

Требуется стабильный Rust (edition 2021). На Windows рекомендуются стандартные MSVC Build Tools (`x86_64-pc-windows-msvc`) или MinGW-w64.

```bash
git clone https://github.com/fafry/vram-orchestrator.git
cd vram-orchestrator
cargo test
cargo clippy --all-targets -- -D warnings
cargo build --release
```

Готовый бинарник появится по пути `target/release/vram-orchestrator.exe` (Windows) или `target/release/vram-orchestrator` (Linux).

## Лицензия

[MIT](LICENSE)
