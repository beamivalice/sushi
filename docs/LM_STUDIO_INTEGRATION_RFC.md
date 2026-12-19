# LM Studio Runtime Extension Integration RFC

Status: Proposed (companion implementation: `sushi inspect [<pack>] --json`)  
Target: Sushi `1.11.0+` (`Sushi Cooler` / STQ / EXL3) on macOS `26.2+` (Apple Silicon)  
Reference host baseline: LM Studio `0.4.31+1` Engine Protocol (`manifest_version: "4"`)

## 1. Summary & Goals

LM Studio decouples inference runtimes into downloadable **Runtime Extension Packs** (`Settings > Runtime`) managed by the desktop app and its headless daemon (`llmster`), alongside engines such as `Splash (Metal)` and `oMLX`.

This RFC documents:
1. How Sushi already aligns with LM Studio's **Engine Protocol (`engine_protocol_server`)** surface (`sushi serve` over localhost HTTP/SSE).
2. Why Sushi is best integrated as a **native out-of-process Engine Protocol server** (zero Python, zero N-API bindings) — and how that compares to the existing zero-MLX `libsushi_engine.dylib` C-ABI table (`mlx_serve_engine_v1`).
3. A concrete, minimal host-readiness checklist for `beamivalice/sushi`, starting with `sushi inspect [<pack>] --json` (implemented alongside this RFC).

## 2. Current Host-Readiness Inventory

### 2.1 Binaries & Libraries
- **`sushi`** (`zig build -Doptimize=ReleaseFast`): native `arm64` Mach-O executable (`os_version_min = 26.2.0`), paired with `lib/sushi.metallib` (precompiled Metal shaders; zero runtime Metal source compilation). Resolved relative to the executable image via `dladdr` (`src/metallib_path.zig`).
  - Through `1.x`, the CLI still links `lib/libmlxc.dylib`, `lib/libmlx.dylib`, and `lib/mlx.metallib` for legacy MLX architectures; Sushi 2.0 removes MLX so the Cooler-only pack ships just `sushi` + `lib/sushi.metallib`.
- **`libsushi_engine.dylib`** (`zig build engine-dylib -Doptimize=ReleaseFast -Denable-mlx=false -Darchs=qwen4,dsv41,hy4flash`): zero-MLX, zero-`libc++` shared library exporting one symbol (`mlx_serve_engine_v1`, `src/engine_abi.zig`, `src/engine_dylib.zig`) for in-process embedding by `mlx-serve`. Only guest-marked Cooler architectures (`registry.guest_model_types`) are enabled.

### 2.2 Server & IPC Surface (`sushi serve`)
- **CLI parsing** (`src/flag_value.zig`, `src/cli_flags.zig`, `src/arch/flags.zig`): strict space-separated flags (`--flag value`). Host-relevant flags: `--host`, `--port` (`1..65535`; rejects `0`), `--model`, `--alias`, `--model-dir`, `--api-key-env`, `--api-key-strict`, `--admin-key-env`, `--ctx-size`, `--kv-quant`, `--memory-budget-gb`, `--ssd-prefetch`, `--wired`, `--wired-margin-gib`, `--max-concurrent`, `--vision`/`--no-vision`, `--vision-bf16`, `--mtp`/`--no-mtp`, `--mtp-min-depth`/`--mtp-max-depth`, `--drafter`/`--no-drafter`, `--prefix-cache-mem`/`--prefix-cache-disk`, `--kv-offload`, `--kv-offload-dir`, `--think`, `--timeout`, `--no-update-check`, `--no-metrics`, `--log-level`, `--log-file`.
- **HTTP endpoints** (`src/http_routes.zig`, `src/server.zig`):
  - OpenAI: `POST /v1/chat/completions`, `POST /v1/completions`, `POST|GET(WS) /v1/responses` (+ `/compact`, `/{id}`), `GET /v1/models`, `GET /v1/models/{id}`.
  - Anthropic & Gemini: `POST /v1/messages`, `POST /v1/messages/count_tokens`, `POST /v1beta/models/{model}:{generateContent,streamGenerateContent,countTokens}`.
  - Health, props & tokenizer: `GET /health` (auth-exempt: `200 {"status":"ok"}` or `503 {"status":"loading"|"error","reason"?}` via `src/boot_gate.zig`), `GET /props` (read-only status/memory/settings, never triggers cold load), `GET /metrics`, `GET /metrics.json`, `POST /tokenize`, `POST /detokenize`.
  - Lifecycle: `POST /v1/load-model`, `POST /v1/unload-model`, `GET /v1/models/load-preview`, `POST /v1/models/rescan`, `POST /v1/slots/cancel`, `GET|POST /v1/prefix-cache(/clear)`, `GET|POST /v1/settings`.
- **Streaming extensions**:
  - `"return_progress": true` on streaming `/v1/chat/completions` and `/v1/completions` emits SSE progress chunks carrying `"prompt_progress": {"total", "cache", "processed", "time_ms"}` (`src/stream_pump.zig`, `src/chat_completions.zig`).
  - Final replies and usage chunks (with `stream_options.include_usage: true`) emit `"timings"` (`prompt_n`, `cached_n`, `prompt_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`, `predicted_per_second`, `tokenize_ms`), `prompt_tokens_details.cached_tokens`, and `completion_tokens_details.reasoning_tokens`.
  - Supports `delta.reasoning_content`, multi-dialect tool calls (with 5 s empty-delta keepalives), `response_format` (`json_schema`/`json_object`), SSE `: keepalive` beats, disconnect cancellation (`TCP_CONNECTION_INFO`/`SO_ERROR`), and clean `SIGTERM`/`SIGINT` self-pipe shutdown.

### 2.3 Model Identification & Memory Accounting
- **Pack detection** (`src/model_discovery.zig`, `src/model_parse.zig`, `src/pack_state.zig`, `src/exl3/root.zig`):
  - `config.json` (fallback `params.json`), `model.safetensors.index.json` (fallback `consolidated.safetensors.index.json` or single shard), `generation_config.json`, `processor_config.json`.
  - Excludes `.gguf` (`ModelFormatUnsupported`) and DFlash2 sidecars (`block_size` + `mask_token_id` + `target_layer_ids` in `src/dflash.zig`).
  - Detects trunk quantization (`quantization.{mode,bits,group_size}`) and STQ/EXL3 routed experts (`expert_quant.{format, k, codebook, codebook_table, codebook_digest, window, tile_order}` and `.trellis_pm` / `.trellis` shard tensors).
  - Tokenizer resolution: `tokenizer.json` -> `tokenizer-compat/tokenizer.json` -> `tekken.json` -> `vocab.json` + `merges.txt`.
  - Speculative decoding: embedded heads (`mtp`, `dspark`, `dfly2`) or sidecar directory (`dflash2`).
- **Offline billing** (`src/memory_bill.zig`, `src/billing/machine.zig`, `src/billing/refusal.zig`):
  - Pure-Zig, MLX-free, zero-GPU planner computing resident/streamed splits, KV bytes/token, D97 cached `.plan.bin` or analytical arena bounds, `min_budget_gb`, and `max_fitting_context_tokens`.
  - Reads `iogpu.wired_limit_mb`, `vm.global_user_wire_limit`, and `vm.user_wire_limit` and produces the canonical `sudo sysctl ...` remediation command when limits bind.

## 3. Integration Strategy: Engine Protocol vs. C ABI

| Approach | Pros | Cons | Recommendation |
|---|---|---|---|
| **Engine Protocol (`sushi serve`)** | Matches LM Studio's `llama-server` driver pattern (`target_libraries: []`, zero Python, zero N-API); crash isolation; full feature set (vision, grammar, reasoning, tool calls, `return_progress`, `/v1/responses`) | Requires adding `"sushi"` / `"sushi-server"` to LM Studio's closed driver registry | **Primary path** |
| **In-process C ABI (`libsushi_engine.dylib`)** | Zero loopback HTTP overhead; links zero MLX / zero `libc++` today | Refuses vision, grammar, logprobs, tool-gate, think-budget; single model per process; `Open.memory_budget` and `Host.progress` not yet wired; requires Library Validation signing alignment | **Alternative for token-only hosts** (like `mlx-serve`) |

## 4. Host-Readiness Checklist for `beamivalice/sushi`

- [x] **1. `sushi inspect [<pack>] --json` (this PR, `src/inspect.zig`)**
  - MLX-free, GPU-free, architecture-agnostic host-tier subcommand (added to `firstCommandSkipsGpu` in `src/cli_dispatch.zig`).
  - With no `<pack>`, emits `system` readiness (macOS version vs `26.2`, Apple Silicon / GPU cores / M5 NAX, `sushi.metallib` resolution, `sysctl` wired limits and remediation) with `model: null` and `memory: null`.
  - With `<pack>`, adds structured `model` metadata (supported/refusal code, pack state & revision, arch/engine/guest status, STQ/EXL3 quantization, capabilities/tool dialect/reasoning efforts, speculative decoding, KV cache) and `memory` (delegating directly to `memory_bill.compute()`).
  - Accepts the same sizing flags as `sushi memory-bill` (`--ctx-size`, `--memory-budget-gb`, `--kv-quant`, `--vision`/`--no-vision`, `--mtp`/`--no-mtp`, `--max-concurrent`, `--wired-margin-gib`, etc.).
  - Always exits `0` when a valid report is emitted (even if `!supported`, `!fits`, or `sysctl.status != "ok"`) so hosts parse diagnostics without guessing from stderr; exits `1` only on CLI errors or unreadable paths (emitting a JSON error object on stdout when `--json` is set).

- [ ] **2. Structured startup error records (follow-up)**
  - Emit a single stderr line on fatal `serve` boot refusal when opted in (e.g., `--startup-errors lmstudio` or env/flag convention):
    ```text
    LMSTUDIO_STARTUP_ERROR:{"schemaVersion":1,"code":"model_load_failed","message":"..."}
    ```
  - Map Sushi's exact error names (`InsufficientMemory`, `SsdBudgetExceedsWiredLimit`, `SsdBudgetBelowResident`, `ModelBillPastBudget`, `ContextDoesNotFit`, `ArchitectureUnsupported`, `ModelFormatUnsupported`, `PackRevisionMixed`) to structured error messages.

- [ ] **3. Optional `--isolated` / `--no-settings-file` serve flag (follow-up)**
  - CLI equivalent of `ServerConfig.hosted` so external hosts spawning `sushi serve` never inherit user edits from `~/.sushi/model-settings.json` and default to no background update checks or log files outside host-managed paths.

- [ ] **4. Optional `POST /apply-template` and `GET /v1/health` alias (follow-up)**
  - Adds parity with `llama-server` / `splash-server` Engine Protocol drivers for hosts that wish to inspect rendered prompts without invoking `/v1/chat/completions`.

- [ ] **5. Optional `include/sushi_engine.h` C header (follow-up, only if C-ABI embedding is requested)**
  - Generate/commit a C header matching `src/engine_abi.zig`'s pinned `mlx_serve_engine_v1` layout, and wire `Open.memory_budget` and `Host.progress` in `src/engine_dylib.zig`.

- [ ] **6. Extension-pack packaging & signing alignment**
  - Verify the existing release tarball layout (`sushi`, `lib/sushi.metallib`, plus `lib/*.dylib` until Sushi 2.0 removes MLX) works when extracted under `~/.lmstudio/extensions/backends/sushi-mac-arm64-apple-metal-cooler-<ver>/`.
  - Keep Developer ID signing + notarization (`--options runtime`) consistent with `.github/workflows/release.yml`.

## 5. `sushi inspect --json` Schema (`schema_version: 1`)

```json
{
  "schema_version": 1,
  "sushi_version": "1.11.0",
  "git_describe": "v1.11.0-41-gef0869a1",
  "system": {
    "os": "macos",
    "macos_version": "26.4",
    "macos_min_version": "26.2",
    "macos_supported": true,
    "apple_silicon": true,
    "chip_brand": "Apple M5 Max",
    "gpu_arch": "applegpu_g17s",
    "gpu_cores": 40,
    "nax_available": true,
    "nax_status": "on (M5 neural accelerators)",
    "metallib_found": true,
    "metallib_path": "/path/to/lib/sushi.metallib",
    "total_ram_bytes": 137438953472,
    "working_set_bytes": 103079215104,
    "sysctl": {
      "iogpu_wired_limit_mb": 122880,
      "vm_global_user_wire_limit_bytes": 128849018880,
      "vm_user_wire_limit_bytes": 128849018880,
      "status": "ok",
      "binding_limit": null,
      "recommended_wired_limit_mb": null,
      "recommended_command": null
    }
  },
  "model": {
    "path": "/path/to/pack",
    "supported": true,
    "refusal_code": null,
    "refusal_reason": null,
    "kind": "chat",
    "pack_state": "sealed",
    "pack_revision": "2026-11-15",
    "arch": "dsv41",
    "model_type": "deepseek_v41",
    "engine": "sushi-cooler",
    "guest_dylib_supported": true,
    "vocab_size": 129280,
    "context_window": 1000000,
    "default_context": 1000000,
    "pack_disk_bytes": 175000000000,
    "shards": 42,
    "tensors": 1284,
    "quantization": {
      "trunk_mode": "fp8",
      "trunk_bits": 8,
      "trunk_group_size": 0,
      "expert_layout": "exl3_k4",
      "expert_format": "stq",
      "expert_bits_per_weight": 2.75,
      "codebook": "pair1",
      "codebook_table": "pair1-w16-v1",
      "tile_order": "pair_major"
    },
    "capabilities": {
      "chat": true,
      "vision": true,
      "vision_enabled_by_default": true,
      "video": false,
      "tool_use": true,
      "tool_dialect": null,
      "reasoning": true,
      "thinks_by_default": true,
      "reasoning_efforts": ["off", "low", "medium", "high"],
      "default_reasoning_effort": "high",
      "json_schema": true,
      "streaming_experts": true,
      "loop_capable": true,
      "tokenizer_format": "tokenizer.json",
      "chat_template_source": "pinned"
    },
    "speculative": {
      "kind": "dspark",
      "embedded": true,
      "enabled_by_default": true,
      "max_depth": 5,
      "sidecar_drafter_path": null
    },
    "kv_cache": {
      "default_quant": "kv8",
      "supported_quants": ["native"],
      "kv_bytes_per_token": 65536
    }
  },
  "memory": {
    "fits": true,
    "resident_experts": false,
    "effective_budget_bytes": 103079215104,
    "budget_source": "machine planning ceiling",
    "weights_resident_total_bytes": 32000000000,
    "expert_all_bytes": 140000000000,
    "expert_cache_bytes": 58000000000,
    "model_bill_bytes": 95000000000,
    "total_need_bytes": 101000000000,
    "min_budget_gb": 48.0,
    "effective_context_tokens": 131072,
    "max_fitting_context_tokens": 131072,
    "shortfall_bytes": 0,
    "refusal_reason": null
  }
}
```

### Enum Domains
- `system.sysctl.status`: `"ok" | "user_wire_low" | "wired_limit_unset" | "wired_limit_too_low" | "unreadable"`
- `model.kind`: `"chat" | "drafter" | "unsupported" | "invalid"`
- `model.engine`: `"sushi-cooler" | "mlx" | "unsupported"`
- `model.speculative.kind`: `"none" | "mtp" | "dspark" | "dfly2" | "dflash2"`
- `model.capabilities.chat_template_source`: `"pinned" | "chat_template.jinja" | "tokenizer_config.json" | "none"`
- `model.capabilities.tool_dialect`: reserved field (emits `null` offline in `schema_version: 1` so `inspect` avoids raw template text scanning and stays MLX-free/lean; exact compiled-fact dialect detection runs at serve load time via `chat.callDialect`)

### Error Envelope (Exit Code `1` with `--json`)
```json
{
  "schema_version": 1,
  "error": {
    "code": "FileNotFound",
    "message": "'/missing/pack' is not a readable model pack directory"
  }
}
```
