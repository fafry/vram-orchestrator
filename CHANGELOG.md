# Changelog

All notable changes to `vram-orchestrator` are documented in this file.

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
