# Contributing to `vram-orchestrator`

Thank you for contributing! Here is a quick guide to running checks and navigating the codebase.

## Development Checks

Before opening a pull request, make sure tests and lints pass with zero warnings:

```bash
cargo test
cargo clippy --all-targets -- -D warnings
```

To build a release binary:

```bash
cargo build --release
```

CI runs `cargo test --locked` and `cargo clippy --all-targets -- -D warnings` on both `windows-latest` and `ubuntu-latest`.

## Module Structure

- `src/gguf.rs` — Fast GGUF v2/v3 header parser (skips tokenizer vocab), split-shard support, per-layer MoE accounting (`moe_layer_bytes`), MTP / `nextn` layer separation, and `mmproj` size estimation.
- `src/solver.rs` — VRAM Budget Solver v2: KV cache sizing, recurrent/SSM reserves, partial dense/MoE offload strategies (`static_partial`, `dynamic_cache`, `hybrid`), MTP auto-gating, Host RAM Guard, thread tuning (`-t` / `-tb`), and `--mmproj` budgeting.
- `src/supervisor/` — Child `llama-server` lifecycle (`process.rs`), Windows Job Object (`KILL_ON_JOB_CLOSE`), Auto-Yield polling (`autoyield.rs`), Game Lock state machine (`gamelock.rs`), and WDDM Guard 2.0 calibration + decay (`wddm.rs`).
- `src/proxy/` — Axum OpenAI-compatible HTTP/SSE proxy (`routes.rs`), constant-time API key / admin auth middleware, streaming `timings` parser, and `/admin/*` endpoints.
- `src/tray.rs` — Native Windows system tray icon (`windows-sys`), procedural status icons, Game Lock toggle, runtime preset submenu, and live tooltip.
- `src/doctor.rs` — Diagnostic CLI (`doctor [--json]`) checking NVML/GPUs, host RAM/CPU, backend `--help` flags, config warnings, and per-model `dry-run` plans.

Supporting modules: `src/config.rs` (TOML schema & `env:VAR_NAME` secrets), `src/vram.rs` (NVML & multi-GPU selection), `src/host.rs` (RAM/CPU telemetry).

## Privacy & Security Rules

- **Never commit or paste private paths, usernames, API keys, or tokens** in pull requests, issues, logs, or docs.
- Use `<USER_HOME>` or placeholder paths like `C:\path\to\model.gguf` in examples and test reports.
- `config.toml`, `vram_calibration.json`, logs, and `*.exe` files are ignored by `.gitignore` — keep them untracked.
