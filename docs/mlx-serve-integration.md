# mlx-serve integration: the engine dylib

mlx-serve consumes Sushi by loading `libsushi_engine.dylib` in-process as an engine. Nothing else couples the two repositories: mlx-serve vendors no Sushi source, spawns no `sushi` subprocess, and pins no Sushi commit; it downloads a release tarball and verifies its `.sha256`.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [mlx-serve-sync](mlx-serve-sync.md), [engine-own-forward](engine-own-forward.md).

## Build and release

- Build: `zig build engine-dylib -Doptimize=ReleaseFast -Denable-mlx=false -Darchs=qwen4,dsv41,hy4flash,mistral5` produces `zig-out/lib/libsushi_engine.dylib` and `zig-out/lib/sushi.metallib`. Building with MLX enabled is refused at configure time (`build.zig`).
- Packaging: the CLI release tarball ships `libsushi_engine.dylib` in `lib/` beside `sushi.metallib`, covered by the tarball's licenses, codesign signature, and notarization (`tests/test_release_workflow_gates.sh`).
- ABI export: `src/engine_dylib.zig` exports one C symbol, `mlx_serve_engine_v1` (`abi.entry_symbol`, version 1), implementing mlx-serve's v1 engine table whose C layouts are vendored and layout-pinned in `src/engine_abi.zig`.
- Shader discovery: the dylib resolves `sushi.metallib` beside its own loaded image (`metallib_path.imagePath`), not beside the host executable.

## Engine table contract (`src/engine_dylib.zig`)

| Entry | Behavior |
|---|---|
| `probe` | Rejects non-absolute `model_dir` (`ModelDirNotAbsolute`), parses `config.json`, checks `registry.guest_model_types` (`qwen4_exp`, `qwen4_moe`, `deepseek_v41`, `hy_v4_flash`, `mistral5`, `mistral_large5` — built archs with `guest = true`), and requires `cooler_side.sideOf(cfg) == .engine`. Non-guest archs (`glm5_next`, `mimo_v2`, `step5_vl`) and MLX-only packs return `unsupported` with the reason. |
| `load_bytes` | Returns `0`. Sushi bills its own load during `open` (`[preflight]`) against live available memory and refuses by name if it does not fit, so the host does not preemptively evict for it. |
| `open` | Validates `abi.Open.size`, absolute `model_dir`, process-wide single-engine claim (second `open` returns `busy`), and guest/Cooler eligibility (even if `probe` was skipped). Spawns a 32 MiB-stack serve thread running `sushi --serve --model <dir> --no-vision --timeout 0 [--ctx-size <context>] [--max-concurrent <n>] [--log-file ~/.sushi/logs/sushi-engine.log]` with `hosted = true` (no HTTP listener, host `SIGINT`/`SIGTERM` untouched, `~/.sushi/model-settings.json` ignored, stderr disabled). Populates `abi.Info` (`name = "sushi"`, `version`, `caps`, `threading = .own_thread`, `context_window`, `max_concurrent`, `embedding_dims = 0`, `eos`, `startup`). Load refusals return `error.RefusalLogged` pointing to `~/.sushi/logs/sushi-engine.log` without exiting the host. |
| `submit` | Validates `abi.Request.size` and required capabilities against `caps = .{ .penalties = true, .batches = true, .drafts = true, .prefix_cache = true }`; requests needing logprobs, logit bias, grammar, think budget, tool gate, or images are refused by name. Runs a token-id job (`completions.idsJob` + `stream_pump.submitSurfaceSlot`) on a detached thread, emitting `.prefilled`, `.tokens`, and `.finished` (with `abi.Stats` and `finish_details`) via `abi.Sink`. `no_drafts` disables drafter/MTP. Errors map `PromptExceedsContext` → `PromptPastServedContext` (quoting prompt/context counts) and `PrefillDoesNotFit` (quoting needed/available bytes). |
| `cancel` | Flags the request; the request thread polls every `cancel_poll_ms` (50 ms) during prefill and cancels its scheduler slot. |
| `close` | Cancels all active requests, waits until every request thread exits, triggers `server.requestShutdown()`, joins the serve thread, resets launch globals, and releases the process claim. |
| `status` | Reports `{ running, waiting }` from active requests (`running` = requests that have emitted `.prefilled`). |
| `memory` | Reports `{ active, cache, peak }` from `gpu_mem.{active,cache,peak}Bytes()`. |

## Open gaps

- A host with macOS library validation enabled can only `dlopen` `libsushi_engine.dylib` under its own team signature or with library validation disabled.
- `open` does not invoke `Host.progress` during load.
- Per-request `cache` hints are not read.
