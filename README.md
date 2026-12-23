# vram-orchestrator

[![CI](https://img.shields.io/github/actions/workflow/status/fafry/vram-orchestrator/ci.yml?branch=main&label=CI)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**English** | [Русский](#русский)

A lightweight, VRAM-aware local LLM orchestrator, `llama-server` supervisor, and OpenAI-compatible SSE proxy written in **Rust** for **Windows** (with Linux support), built for **6–12 GB NVIDIA GPUs** (RTX 20–30 series).

---

## Why vram-orchestrator?

On Windows with 6–12 GB VRAM GPUs, naive local LLM launchers (like default Ollama configurations) often misestimate memory and silently push parts of the model or KV cache into system RAM through **Windows WDDM paging**. Inference speed collapses from tens of tokens/s to 1–2 tok/s with no clear error.

`vram-orchestrator` does **not** implement its own inference engine or CUDA kernels. It supervises an external `llama-server` binary (`llama.cpp` or `ik_llama.cpp`): it reads `.gguf` metadata directly, queries real free physical VRAM via **NVML**, computes the exact context window / KV cache quantization / MoE offload flags that fit on your GPU right now, and proxies OpenAI-compatible requests with honest SSE streaming.

## Key Features

- **Fast GGUF v2/v3 header parser** — reads metadata and tensor sizes without loading the tokenizer vocabulary into RAM (using `BufReader::seek_relative`). Handles multi-shard split `.gguf` sets, hybrid attention/recurrent layers, explicit `key_length`/`value_length`, per-layer MoE expert accounting (`moe_layer_bytes` via `blk.<N>.ffn_.*_exps.weight`), built-in **MTP / `nextn` layer separation** (`has_mtp`, `mtp_layer_indices`, `mtp_bytes` excluded from `moe_layer_bytes`), and full `ggml_type` block sizes.
- **VRAM Budget Solver v2** — block-accurate KV cache sizing (`f16`, `q8_0`, `q4_0`), recurrent/SSM state reserve, large-vocab and long-context compute buffer adjustments, enforced `-fa on` for RTX 20–30, explicit `-np 1`, nonlinear partial dense offload, draft-model compatibility checks (`tokenizer.ggml.model` + `vocab_size`), and **HostTelemetry + Host RAM Guard** (`host_offload_bytes`, `available_ram_bytes`, `ram_warning`, auto `-t` / `-tb` threads). For MoE models, prioritizes offloading `per_layer_token_embd` first (`PerLayerEmbdCpu`), then supports **`static_partial`** (default for `auto` — greedy bottom-up `blk.<N>` fill + `+256 MiB` buffer), **`dynamic_cache`** (`--moe-cache-mib` + `--moe-cache-cpu-share`), and **`hybrid`** (~50/50 split). Built-in MTP (`--spec-type draft-mtp`) is enabled in `auto` only when all MoE layers fit on GPU (`cpu_moe_layers == 0`).
- **Fail-Fast hot-swap & double-checked locking** — dry-checks incoming models with `reclaimable_vram_bytes` before stopping the active model; rejects impossible `strict_gpu` requests (`507`) without killing your working server.
- **Windows Job Object (`KILL_ON_JOB_CLOSE`)** — child `llama-server.exe` processes are bound to a Job Object and spawned with `CREATE_NO_WINDOW`, guaranteeing instant cleanup even on `taskkill /F`. (Uses `SIGTERM` → `SIGKILL` on Unix.)
- **Auto-Yield for games & 3D apps** — polls NVML graphics processes (including Windows WDDM `UsedGpuMemory::Unavailable` entries) with case-insensitive `ignore_processes` and `debounce_ticks` hysteresis. Defers unloading via `yield_pending` while an SSE stream is active.
- **WDDM Guard with auto-calibration** — compares `free_before` vs `free_after` VRAM against the solver prediction, detects spillover risk or overruns, increases per-architecture `extra_reserve_mb` up to `max_extra_reserve_mb`, and persists calibration atomically (`vram_calibration.json`).
- **Native Windows system tray (`--tray`)** — pure `windows-sys` tray icon running on a dedicated OS thread with procedurally drawn 32×32 RGBA status icons (no external `.ico`/`.png` files), live VRAM tooltip, soft/force unload, status/log shortcuts, and unified graceful shutdown.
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

## Quick Start

1. Download `vram-orchestrator-windows-x64.exe` from Releases (or build from source below).
2. Copy `config.example.toml` to `config.toml` and fill in the paths to `llama-server.exe` and your `.gguf` model(s).
3. Test the memory layout and generated command without starting anything:
   ```powershell
   .\vram-orchestrator.exe --config config.toml dry-run "C:\path\to\model.gguf"
   ```
4. Start the proxy server (optionally with the Windows tray icon):
   ```powershell
   .\vram-orchestrator.exe --config config.toml serve --tray
   ```

## Configuration

See [`config.example.toml`](config.example.toml) for a fully commented template. Main sections:

- `[server]` — `host`, `port` (default `127.0.0.1:8080`), `idle_timeout_sec` (`300`), `startup_timeout_sec` (`180`).
- `[backends]` — named backend executables, e.g. `llama_cpp` and optional `ik_llama`.
- `[solver]` — `gpu_index`, `strict_gpu`, `safety_margin_mb` (alias `vram_reserve_mb`), `cuda_overhead_mb`, `kv_cache_preferences` (`["f16", "q8_0", "q4_0"]`), `target_context` (`desired_ctx`), `min_context` (`min_ctx`), `max_context`, `parallel`, `allow_moe_cpu_offload`, `allow_embedding_cpu_offload`.
- `[auto_yield]` — `enabled`, `poll_interval_sec`, `min_free_vram_mb`, `debounce_ticks`, `ignore_processes` (includes common Windows 11 shell hosts and desktop apps).
- `[wddm_guard]` — `enabled`, `danger_free_floor_mb`, `overrun_tolerance_mb`, `calibration_step_mb`, `max_extra_reserve_mb`, `calibration_file`.
- `[tray]` — `enabled = false` (override via `--tray` / `--no-tray`).
- `models_dir` — optional directory for automatic `.gguf` discovery (ignores secondary shards `*-00002-of-*`, `mmproj`, `imatrix`).
- `[[models]]` — explicit model entries (`id`, `path`, `backend`, `desired_ctx`, `min_ctx`, `strict_gpu`, `draft_model`, `extra_args`). Explicit entries override auto-discovered models with the same `id`.

## CLI (`dry-run` / `serve --tray`)

Global option: `--config <path>`

### `dry-run <path>`
Parses a `.gguf` file (or folder), queries NVML and host RAM/CPU telemetry, prints the memory breakdown (including `MTP / nextn`, `gpu_moe_layers` / `total_moe_layers`, `gpu_moe_bytes` / `cpu_moe_bytes`, `moe_cache_mib`, `mtp_enabled`, `threads` / `threads_batch`, and `host_offload_bytes` vs `available_ram_bytes`), and outputs the exact `llama-server` command.

Useful flags:
- `--gpu <index>` — override GPU index
- `--mock-vram-mb <mb>` (alias `--vram-mb`) / `--total-vram-mb <mb>` — simulate VRAM without NVML
- `--reclaimable-vram-mb <mb>` — simulate VRAM freed by unloading a current model
- `--target-ctx <n>` / `--min-ctx <n>` / `--strict-gpu <true|false>`
- `--kv <f16|q8_0|q4_0>` — prioritize a KV cache quantization
- `--draft <path>` — test draft model compatibility (`-md` / `-ngld`)
- `--llama-server <path>` — override binary path in the printed command

### `serve`
Starts the OpenAI-compatible HTTP/SSE proxy with lazy loading:
- `--host <addr>` / `--port <port>` — override listen address
- `--tray` / `--no-tray` — enable or disable the native Windows system tray icon
- `--log-file <path>` — write logs to a file (also reads `VRAM_ORCHESTRATOR_LOG_FILE`; used by the tray **Open Logs** action)

## HTTP API & OpenAI Client Setup

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Orchestrator health check (`status: "ok"`) |
| `GET /v1/models` | OpenAI-format list of configured/discovered models |
| `POST /v1/chat/completions` | Proxied chat completions (lazy load, hot-swap, streaming SSE, client-disconnect cancellation) |
| `POST /v1/completions` | Proxied text completions |
| `GET /admin/status` | Non-blocking JSON snapshot (`state`, `active_model`, `launch_plan` with `gpu_moe_layers`, `total_moe_layers`, `gpu_moe_bytes`, `cpu_moe_bytes`, `mtp_enabled`, `mtp_draft_n_max`, `moe_cache_mib`, `moe_cache_cpu_share`, `threads`, `threads_batch`, `host_offload_mb`, `available_ram_mb`, `ram_warning`, `gpu`, `auto_yield`, `wddm_guard`) |
| `POST /admin/unload[?force=true]` | Graceful unload (or immediate kill with `?force=true`) |

Point any OpenAI-compatible client (IDE agent, Python `openai` SDK, etc.) at:
- **Base URL**: `http://127.0.0.1:8080/v1`
- **API Key**: any non-empty string (e.g. `local`)
- **Model**: any `id` from `GET /v1/models`
- **Timeout**: set a generous client timeout (e.g. `180s+`) to cover cold starts of large MoE models.

Errors are returned in OpenAI JSON format (`400`/`404` `invalid_request_error`, `507` `insufficient_vram`, `503` `backend_unavailable`, `502` `bad_gateway`).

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

---

## Зачем нужен vram-orchestrator?

На Windows с видеокартами до 12 ГБ VRAM обычные лаунчеры вроде Ollama при ошибке расчёта памяти не падают с OOM, а тихо вытесняют часть модели или KV-кэша в системную RAM через **WDDM-своп**. Скорость генерации падает до 1–2 tok/s без понятной причины.

`vram-orchestrator` **не** реализует свой движок инференса или CUDA-ядра. Он управляет внешним бинарником `llama-server` (`llama.cpp` или `ik_llama.cpp`): сам читает метаданные `.gguf`, узнаёт реально свободную физическую VRAM через **NVML**, подбирает оптимальный контекст, квантизацию KV-кэша и флаги оффлоада MoE, и прозрачно проксирует OpenAI-совместимые запросы с честным SSE-стримингом.

## Ключевые возможности

- **Быстрый парсер GGUF v2/v3** — читает метаданные и размеры тензоров без загрузки словаря токенов в RAM (`BufReader::seek_relative`). Поддерживает multi-shard split `.gguf`, гибридные attention/recurrent слои, явные `key_length`/`value_length`, послойный учёт MoE-экспертов (`moe_layer_bytes` по паттерну `blk.<N>.ffn_.*_exps.weight`), отделение встроенных **MTP / `nextn`-слоёв** (`has_mtp`, `mtp_layer_indices`, `mtp_bytes` исключены из `moe_layer_bytes`) и полную таблицу блоков `ggml_type`.
- **VRAM Budget Solver v2** — точный расчёт блоков KV-кэша (`f16`, `q8_0`, `q4_0`), резерв под SSM/recurrent state и compute buffer (большие словари и длинный контекст), обязательный `-fa on` для RTX 20–30, явный `-np 1`, нелинейный частичный `-ngl` для Dense-моделей, проверка совместимости draft-модели (`tokenizer.ggml.model` + `vocab_size`) и **HostTelemetry + Host RAM Guard** (`host_offload_bytes`, `available_ram_bytes`, `ram_warning`, автоподбор `-t` / `-tb`). Для MoE сначала выгружает `per_layer_token_embd` (`PerLayerEmbdCpu`), затем поддерживает **`static_partial`** (дефолт для `auto` — жадное заполнение `blk.<N>` снизу вверх + `+256 MiB` буфер), **`dynamic_cache`** (`--moe-cache-mib` + `--moe-cache-cpu-share`) и **`hybrid`** (~50/50). В `enable_mtp = "auto"` встроенный MTP (`draft-mtp`) включается только при `cpu_moe_layers == 0`.
- **Fail-Fast hot-swap и double-checked locking** — перед остановкой текущей модели прогоняет dry-check с `reclaimable_vram_bytes`. Если новая модель не влезает при `strict_gpu`, возвращает `507`, не убивая работающий сервер.
- **Windows Job Object (`KILL_ON_JOB_CLOSE`)** — дочерний `llama-server.exe` привязывается к Job Object и запускается с `CREATE_NO_WINDOW`, что гарантирует мгновенную очистку даже после `taskkill /F`. (На Unix используется `SIGTERM` → `SIGKILL`.)
- **Auto-Yield для игр и 3D-приложений** — опрашивает графические процессы через NVML (включая WDDM `UsedGpuMemory::Unavailable`), поддерживает case-insensitive `ignore_processes` и гистерезис `debounce_ticks`. Во время активного SSE-ответа не обрывает генерацию, а выставляет `yield_pending` и выгружает модель сразу по завершении стрима.
- **WDDM Guard с автокалибровкой** — сравнивает реальный расход VRAM (`free_before - free_after`) с прогнозом, обнаруживает риск свопа/перерасхода, повышает поправку `extra_reserve_mb` для архитектуры (до `max_extra_reserve_mb`) и атомарно сохраняет её в `vram_calibration.json`.
- **Нативный системный трей Windows (`--tray`)** — чистый `windows-sys` в отдельном OS-потоке, процедурные 32×32 RGBA иконки (без внешних `.ico`/`.png`), живой tooltip по VRAM, мягкая/принудительная выгрузка, открытие статуса и логов, единый graceful shutdown.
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

## Быстрый старт (Quick Start)

1. Скачайте `vram-orchestrator-windows-x64.exe` из Releases (или соберите из исходников ниже).
2. Скопируйте `config.example.toml` в `config.toml` и укажите пути к `llama-server.exe` и вашим `.gguf` моделям.
3. Проверьте расчёт памяти и итоговую команду без запуска сервера:
   ```powershell
   .\vram-orchestrator.exe --config config.toml dry-run "C:\path\to\model.gguf"
   ```
4. Запустите прокси-сервер (при желании — с иконкой в системном трее Windows):
   ```powershell
   .\vram-orchestrator.exe --config config.toml serve --tray
   ```

## Конфигурация (Configuration)

Полный шаблон с комментариями находится в [`config.example.toml`](config.example.toml). Основные секции:

- `[server]` — `host`, `port` (по умолчанию `127.0.0.1:8080`), `idle_timeout_sec` (`300`), `startup_timeout_sec` (`180`).
- `[backends]` — карта исполняемых файлов бэкендов, например `llama_cpp` и опциональный `ik_llama`.
- `[solver]` — `gpu_index`, `strict_gpu`, `safety_margin_mb` (алиас `vram_reserve_mb`), `cuda_overhead_mb`, `kv_cache_preferences` (`["f16", "q8_0", "q4_0"]`), `target_context` (`desired_ctx`), `min_context` (`min_ctx`), `max_context`, `parallel`, `allow_moe_cpu_offload`, `allow_embedding_cpu_offload`.
- `[auto_yield]` — `enabled`, `poll_interval_sec`, `min_free_vram_mb`, `debounce_ticks`, `ignore_processes` (включая системные процессы Windows 11 и популярные десктопные клиенты).
- `[wddm_guard]` — `enabled`, `danger_free_floor_mb`, `overrun_tolerance_mb`, `calibration_step_mb`, `max_extra_reserve_mb`, `calibration_file`.
- `[tray]` — `enabled = false` (переопределяется флагами `--tray` / `--no-tray`).
- `models_dir` — опциональная папка для автообнаружения `.gguf` (игнорирует не-первые шарды `*-00002-of-*`, `mmproj`, `imatrix`).
- `[[models]]` — явный список моделей (`id`, `path`, `backend`, `desired_ctx`, `min_ctx`, `strict_gpu`, `draft_model`, `extra_args`). Ручные записи имеют приоритет над автообнаружением с тем же `id`.

## CLI (`dry-run` / `serve --tray`)

Глобальный флаг: `--config <path>`

### `dry-run <path>`
Парсит `.gguf` файл (или папку), опрашивает NVML и телеметрию RAM/CPU хоста, выводит раскладку памяти (включая `MTP / nextn`, `gpu_moe_layers` / `total_moe_layers`, `gpu_moe_bytes` / `cpu_moe_bytes`, `moe_cache_mib`, `mtp_enabled`, `threads` / `threads_batch`, `host_offload_bytes` vs `available_ram_bytes`) и готовую команду `llama-server`.

Основные флаги:
- `--gpu <index>` — индекс видеокарты
- `--mock-vram-mb <mb>` (алиас `--vram-mb`) / `--total-vram-mb <mb>` — симуляция VRAM без NVML
- `--reclaimable-vram-mb <mb>` — учёт VRAM, освобождаемой при выгрузке текущей модели
- `--target-ctx <n>` / `--min-ctx <n>` / `--strict-gpu <true|false>`
- `--kv <f16|q8_0|q4_0>` — приоритетная квантизация KV-кэша
- `--draft <path>` — проверка совместимости draft-модели (`-md` / `-ngld`)
- `--llama-server <path>` — путь к бинарнику в выводимой команде

### `serve`
Запускает OpenAI-совместимый HTTP/SSE-прокси с ленивой загрузкой моделей:
- `--host <addr>` / `--port <port>` — адрес и порт прослушивания
- `--tray` / `--no-tray` — включить или отключить иконку в системном трее Windows
- `--log-file <path>` — запись логов в файл (также читается `VRAM_ORCHESTRATOR_LOG_FILE`; используется пунктом меню **Open Logs** в трее)

## HTTP API и подключение OpenAI-клиентов

| Метод и путь | Описание |
| :--- | :--- |
| `GET /health` | Проверка живости оркестратора (`status: "ok"`) |
| `GET /v1/models` | Список доступных моделей в формате OpenAI |
| `POST /v1/chat/completions` | Прокси для chat completions (lazy load, hot-swap, SSE-стриминг, отмена при обрыве клиента) |
| `POST /v1/completions` | Прокси для text completions |
| `GET /admin/status` | Неблокирующий статус (`state`, `active_model`, `launch_plan` с полями `gpu_moe_layers`, `total_moe_layers`, `gpu_moe_bytes`, `cpu_moe_bytes`, `mtp_enabled`, `mtp_draft_n_max`, `moe_cache_mib`, `moe_cache_cpu_share`, `threads`, `threads_batch`, `host_offload_mb`, `available_ram_mb`, `ram_warning`, `gpu`, `auto_yield`, `wddm_guard`) |
| `POST /admin/unload[?force=true]` | Мягкая выгрузка модели (или принудительная с `?force=true`) |

Настройки для любого OpenAI-совместимого клиента (IDE-агент, Python `openai` SDK и т.д.):
- **Base URL**: `http://127.0.0.1:8080/v1`
- **API Key**: любая непустая строка (например, `local`)
- **Model**: любой `id` из `GET /v1/models`
- **Timeout**: задайте с запасом (например, `180s+`) на случай холодного старта тяжёлой MoE-модели.

Ошибки возвращаются в формате OpenAI JSON (`400`/`404` `invalid_request_error`, `507` `insufficient_vram`, `503` `backend_unavailable`, `502` `bad_gateway`).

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
