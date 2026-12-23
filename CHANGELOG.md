# Changelog

All notable changes to `vram-orchestrator` are documented in this file.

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
