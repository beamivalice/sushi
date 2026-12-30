# Server: lifecycle, loading, settings and scheduling

How a model moves from a directory on disk to an active serving slot and back: CLI entrypoints, startup boot order, discovery and pack validation, multi-model registry and residency policy, settings precedence, the scheduler's flat inference loop, `sushibar`, threads/shutdown, and media ownership. Read this before touching `src/main.zig`, `src/cli*.zig`, `src/server.zig`, `src/server_state.zig`, `src/model_registry.zig`, `src/model_discovery.zig`, `src/model_settings.zig`, `src/settings_schema.zig`, `src/model_load.zig`, `src/model_load/*`, `src/scheduler.zig`, `src/scheduler/*`, `src/sched_policy.zig`, or `src/billing/residency.zig`.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [server-http-apis](server-http-apis.md), [engine-memory-admission](engine-memory-admission.md), [engine-own-forward](engine-own-forward.md).

## Entry points and CLI

- **CLI dispatch**: `src/main.zig`, `src/cli_dispatch.zig`, `src/cli_flags.zig`, `src/cli_serve.zig`, `src/cli_offline.zig`, and `src/cli.zig` implement `run`, `pull`, `list`, `launch`, `kld`, `bench`, `repack`, `memory-bill`, `update`, and `serve` (model conversion lives in standalone `bento`).
- **Relative paths**: `--model <path>` and `sushi run <path>` canonicalize existing directories to absolute paths at launch (`cli.resolveRelativeDir`) because layout, discovery, and cache helpers require absolute paths.
- **Pulls**: `sushi pull` fetches top-level files and `mtp/` into `~/.sushi/models/<org>/<repo>` with checksum verification (`src/hf_pull.zig` via `hf_pull.hfUrl` over `hf_pull.endpoint()`).
- **Shared launch config**: headless and `--model` boots construct `ServerConfig` defaults from one `LaunchServe` struct (including sampling, context, timeout). Unknown or removed flags fail explicitly via `cli.classifyUnparsedArg` / `settings_schema.removedFlagRefusal` — never silently dropped.
- **Discovery classification**: every served `model_type` must appear in its arch's `discovery_types` (checked via `arch/config.discovers`); `config_types` also parses text-only twins (`qwen4_exp_text`, `qwen4_moe_text`).
- **Embedded REPL**: `sushi run` speaks in-process HTTP to the resident server (never forks `curl`).
- **One-shot prompts (`--prompt` / `-p`)**: executes a single request over an ephemeral loopback listener (verbatim prompt, honors `--think`, `--stream`, sampling/MTP/KV/context/settings precedence; one-shot defaults: 100 output tokens, temp 0, top-p 1, top-k 0; stdout = reply only with `<think>` tags, diagnostics on stderr). Conflicts with `serve`, `--serve`, `--host`, `--port`, and `--tool on` before loading (`tests/test_prompt_flags.py`).

<a id="self-update"></a>
## Self-update and pack-revision checks

- **`sushi update` (`src/update.zig`)**: queries `/repos/beamivalice/sushi/releases?per_page=100` for the highest SemVer carrying both tarball and `.sha256` assets (drafts skipped; prereleases require `--pre`). Refuses source builds (`zig-out/bin` or checkout with `build.zig`), app bundles, folders lacking `lib/`, unwritable installs, extra non-release files, and another running `sushi` from the install (`proc_pidpath`; `--force` overrides; `sushibar` never blocks because it self-restarts). Homebrew installs (`/Cellar/sushi/`, tap `beamivalice/homebrew-tap`) print `brew upgrade sushi` and exit 0 (`/v1/update` refuses naming brew).
- **Atomic install & rollback**: downloads via `curl` into `<parent>/.<install>.update`, verifies SHA-256, extracts, runs `codesign --verify --strict` (Developer ID enforces TeamIdentifier), swaps atomically via `renamex_np(RENAME_SWAP)` (3-rename fallback), and verifies `<install>/sushi --version` matches the tag before leaving `<install>.previous` for `--rollback`. Logs to stderr and `~/.sushi/logs/update.log` (redacting `--api-key`). All child processes spawn via `posix_spawn` (never `fork`, which duplicates Metal mappings).
- **Daily background checks**:
  - Release check: detached thread checks GitHub at most once/day using cached ETag (`~/.sushi/update-check.json`, hourly retry on failure). Precedence: `--no-update-check` > off for source builds > `server.update_check` > on. Settings toggles wake the condition variable immediately (`setAutoCheck`). Test seam: `SUSHI_UPDATE_API` (`tests/test_self_update.sh`).
  - Pack revision check (`src/pack_update.zig`): after each model load (`markReadyLocked`), checks the pack's Hugging Face `config.json` at most once/day per repo cached in `~/.sushi/pack-update-check.json`, gated by `--no-update-check` and `server.pack_update_check`. Exposed on `/v1/models` as `meta.pack_update`; cleared on finished download (`packPulled`). Test seam: `SUSHI_HF_ENDPOINT` (`tests/test_pack_update.sh`).
- **In-place restart (`/v1/update`, REPL `/update`)**: drains via SIGTERM path, then main's final `defer` replaces the process (`posix_spawn` with `SETEXEC | CLOEXEC_DEFAULT`, keeping fds 0–2) with `sushi update --relaunch -- <argv>`, preserving PID, terminal, and supervision. Failures land in `/props.update.error`.

<a id="startup"></a>
## Startup order

A `--model` boot (`server.serve`) opens its listener before weight loading finishes:

1. **FD limit & port check**: `fd_limits.raiseOpenFileLimit` raises the soft open-file limit up to `min(hard, kern.maxfilesperproc)`. `http.resolveBind` resolves `--port` > `server.port` > `12345` and `--host` (IPv4 literal, `0.0.0.0`, or `localhost`). `ensurePortFree` probes via connect + bind (`SO_REUSEADDR` only, `tests/test_port_conflict.sh`), then binds the listener.
2. **Pre-weight refusals**: `Scheduler.init` claims the launch model in `ModelRegistry` (`claimStartupLoad` → `.loading`) and spawns the inference thread to run the arch gate, launch-flag/KV refusals, streaming plan, and memory preflight. `init` returns at `model_load.signalPrechecked` right before weights load so refusals exit non-zero before serving anything.
3. **Early accept**: gauge sampler and `acceptLoop` start (`Server listening on …`). `/health` returns 503 `{"status":"loading"}`, while UI, `/v1/models`, `/props`, `/metrics*`, `/v1/settings`, `/v1/prefix-cache`, and `/v1/models/load-preview` answer immediately ([server-http-apis](server-http-apis.md#during-the-load)).
4. **Await load**: `awaitStartupLoad` waits for weights. Failure logs `[scheduler] model load failed: <name>`, answers queued waiters with that error, drains connections, and exits non-zero (`error: LoadFailed`).
5. **Open boot gate**: installs request hooks, idle eviction, SIGINT/SIGTERM handlers (omitted when `ServerConfig.hosted == true` in `libsushi_engine.dylib`), `on_ready`, pinned context, then `releaseStartupPin` and `boot_gate.process.open` (unblocking generation requests queued on the launch model). Headless boots (`--no-initial-load`) start accepting only after hooks are installed (`startAccepting`). `stopServing` fails the gate before draining so parked requests wake immediately.
- **FD exhaustion**: on `ProcessFdQuotaExceeded`/`SystemFdQuotaExceeded`, `acceptLoop` logs one descriptor census (`logFdQuota`) and pauses 100 ms (`fd_limits.acceptPauseMs`) rather than spinning.
- **Test seam**: `SUSHI_TEST_LOAD_DELAY_MS` holds the startup load after prechecks (`tests/test_early_listener.sh`).

## Model loading, registry, and residency

- **Process globals & layer DAG**: launch globals (`server_config`, `g_api_key`, `g_admin_key`, `global_scheduler`, `global_registry`, prefix-cache/KV/MTP settings, `max_concurrent`, `wired_margin_bytes`) live in `src/server_state.zig`. The HTTP/ingress/API stack follows a strict acyclic DAG enforced by lint `server-ingress-layer` (`http.zig`, `http_routes.zig`, `http_conn.zig`, `byte_budget.zig`, `request_model.zig`, `request_parse.zig`, `request_fields.zig`, `request_arm.zig`, `web_tools.zig`, `request_admission.zig`, `request_ingress.zig`, and surface modules).
- **Arch gate (`src/arch/registry.zig`)**: refuses any `model_type` outside the 4 registered architectures (`ArchitectureUnsupported` → 503) and unsupported checkpoint formats (`ModelFormatUnsupported` → 503):

  | Arch | `model_types` | `gate_rank` | `guest` (dylib) | Engine |
  |---|---|---|---|---|
  | `qwen4` | `qwen4_exp`, `qwen4_moe` | 0 | `true` | Sushi Cooler |
  | `dsv41` | `deepseek_v41` | 1 | `true` | Sushi Cooler |
  | `mistral5` | `mistral5`, `mistral_large5` | 2 | `true` | Sushi Cooler |
  | `hy4flash` | `hy_v4_flash` | 3 | `true` | Sushi Cooler |

- **Engine dylib images (`src/engine_dylib.zig`)**: every arch with a tower serves a host's images through the server's own request path, with no per-arch code in the dylib. The embedded serve runs `--vision-dynamic` (0 B at rest); `Caps.images` is on only when the pack's tower loaded. `media_rows` returns the arch's full run (break and end tokens included); the host fills that many placeholders, and `submit` collapses each run back to one so the arch lays the image out itself.
- **Single weight loader & revision check**: `model.loadWeightsForConfig` first verifies `pack_revision` across all shards (including MTP) before loading (`PackRevisionMixed` → 503), then dispatches one loader decision (streaming index > vision > plain). Missing tensors return `error.MissingWeight` → named 503; load errors cross from the inference thread by static `@errorName` (`LoadAttempt.Outcome`).
- **Discovery & `FolderId` (`src/model_discovery.zig`, `src/folder_identity.zig`)**: supports flat folders, two-level `org/name`, and opt-in read-only Hugging Face Hub cache (`models--<org>--<repo>/snapshots/<rev>`, enabled via `--hf-cache` or `server.hf_cache: true`). Repeatable `--model-dir` merges first-wins. `FolderId` compares filesystem identity (handling trailing slashes, symlinks, and APFS case; lint `folder-bytes-compare`). Discovery skips dot-folders and sub-folders named `tiny-models` or `test-fixtures` below a root (unless named directly as a root).

<a id="pack-state"></a>
- **Pack state (`src/pack_state.zig`, `pack_state.of`)**: single authority on whether a folder is loadable (lint `pack-state-seam`), returning one of five states:
  - `pulling`: `.pull-incomplete` exists (not loadable).
  - `sealed`: v2 `.sushi-pull.json` files stat as sealed (loadable without hashing).
  - `changed`: sealed file missing/modified or unreadable manifest (not loadable; `sushi pull` re-hashes).
  - `unsealed`: no manifest or v1 manifest; loadable if `config.json` + all indexed shards (or `.safetensors`) exist with no `.partial` files.
  - `not_a_pack`: missing `config.json`.
- **Registry, `LoadAttempt`, and failure recovery (`src/model_registry.zig`)**:
  - `default_source` tracks the `sushi` alias (explicit `--model` / `"default": true` pins it while loaded; promoted default follows latest chat-capable load).
  - Cold loads run as a caller-owned `LoadAttempt` carrying `settings_gen`, `claim_gen`, victim marks, and outcome. `tryBeginLoadLocked` pins the requester's refcount at claim so concurrent loads cannot evict the entry before the requester wakes.
  - Refusals determined by settings or memory (`ModelRegistry.refusals`: `InsufficientMemory`, `OutOfMemory`, `SsdBudget*`, `ExpertCacheDoesNotFit`, `ModelBillPastBudget`, `PrefillChunkDoesNotFit`, `ContextDoesNotFit`, `WarmChunkDoesNotFit`, `kv_quant_unsupported`) revert to `.unloaded` so the next attempt re-reads settings; other failures persist in `.error` until cleared by `POST /v1/load-model` (`ensureLoadedFresh`), a rescan, or saving a `reachesLoad` setting (which bumps `settings_gen`).
  - `POST /v1/models/rescan` refreshes facts (`arch_hint`, `bytes_on_disk`, `bytes_total`) monotonically by walk sequence (`facts_read`), drops unheld missing/invalid entries into `retired` (freeing retained CPU state under lock), and answers `{"added":N,"removed":M}`.
- **Multi-model residency policy (`src/billing/residency.zig`)**: host-tier module shared by `ModelRegistry` (`planEvictionsDetailedLocked`, `previewLoadLocked`, `memCapForRefusalLocked`, `idleEvictScanLocked`) and `model_load/cooler_lifecycle.cedeDonorsToFit`. Reads one consistent snapshot (`Ledger.cedeSnapshot`) per plan: prefers ceding idle Cooler ledger donor headroom (unparked surplus first, then parked state) before evicting LRU idle models, and prefers off-ledger victims over ledger donors. Distinguishes `count_cap` (`--max-resident-models`, 503 `resident_models_cap`) from `memory_cap` (`--max-resident-mem`, 503 `out_of_memory`, reporting pinned active-request blockers). Auto `--max-resident-mem` (80% of GPU working-set limit) bounds co-residence only; explicit `--max-resident-mem` binds sole models too.
- **Eviction & unload finalization**:
  - Cooler unload/eviction stops the victim job, drains retired stores (when healthy), trims unused pool buffers, commits residency, and waits up to 3 s (8 s above 10 GiB) for a 90% wired-memory drop (warning if shortfall > 2 GiB).
  - Entries flip to `.unloaded` in one place (`finalizeEvictionLocked`, under lock, after cache clear and unwire wait) so no concurrent load can double-claim during teardown. `/v1/models` reports `loaded: false` at `.evicting`; scripts measuring memory wait for `state == "unloaded"`.
  - `dropViewsOf` clears `current_model` after every unload/eviction so per-model views (`hotPrefixCache`, `currentDflash`) never dangle.

<a id="settings"></a>
## Settings precedence

- **Single comptime schema (`src/settings_schema.zig`)** drives `model_settings.zig`, `settings_api.zig`, `cli_flags.zig`, `memory_bill.zig`, and `help.zig`.
- **Precedence**:
  - Request field > launch CLI flag > `~/.sushi/model-settings.json` > built-in default (`settings_resolve.resolve` → `Setting(T) = { value, source: flag | model_settings | default }`). Omitted flags stay `null` (`?T`) across `LoadParams`, `Scheduler`, and cold-load `LoadRequest`.
  - Streaming budgets use `src/billing/budget.zig` (`resolveBudgetDual`: independent CLI > file precedence for `--memory-budget-gb` and `--weight-budget-gb` / alias `--ssd-budget-gb`, rejecting `W > M`).
  - Prefix cache uses a 4-tier ladder (`settings_resolve.resolvePrefixCache`): CLI flag > per-model key > `server.*` key > default (SSD auto up to 20 GiB; RAM off). `--prefix-cache-disk` / `--prefix-cache-mem` lock both server and per-model keys.
  - Launch-only flags (no `model-settings.json` key): `--mtp-min-depth`, `--mtp-max-depth`, `--mtp-lookup-max-depth`, `--no-mtp-lookup`.
- **A section's key (`model_settings.sectionKey`)** is the model's absolute path, or the repo id (`org/name`) of a Hugging Face cache snapshot (`<hub>/models--org--name/snapshots/<rev>`), whose path changes with every pack revision. The loader reads a path-keyed section first, then the repo id's; the editor edits the one it reads and keys a snapshot's new section by the repo id.
- **Per-model keys (`settings_schema.model_keys`)**:
  - Context/KV/batching: `ctx_size`, `max_kv_tokens` (0 = uncapped), `kv_quant` (`off|4|6|8`), `yarn_factor` (`"1"|"2"|"4"`, Qwen only — shapes `parseConfig` and discovery stubs; locked by `--config-overrides`), `prefill_chunk_max` / `prefill_chunk_min` (`512|1024|2048|4096|8192|16384`), `max_concurrent` (`1..64`, `sched_policy.MAX_BATCH_GROUP`).
  - Streaming & Engram: `memory_budget_gb` (`0.1..512.0`, 1 decimal), `weight_budget_gb` (`0.1..512.0`, 1 decimal; composable with `memory_budget_gb` when `W <= M`; mutually exclusive with alias `ssd_budget_gb` `1..512`), `ssd_prefetch` (`0..100` or `auto`), `expert_cache_bias` (`off|verylow|low|medium|high|max|auto` or `0..2`, unified `delta` scale `0.20/0.40/0.70/1.20/2.00`; legacy saved floats `> 2.0` clamp to `2.0` with a boot warning; `auto` starts at `medium` and walks strictly inside `[verylow, high]` on all 4 streamed MoE arches; live hot-swap via `BiasController.reconfigure` when no prefix cache layout key changes), `engram_cache_rows` (`off|256K|512K|1M|2M|4M|8M|16M`), `engram_resident_scales` (bool).
  - Features & sampling: `mtp` (bool; default on for `qwen4`, `dsv41` DSpark, `mistral5`), `vision` (bool), `preserve_thinking` (bool), `max_tokens`, `temperature` (`0..2`), `top_p` (`(0, 1]`), `top_k` (`0..1000`), `prefix_cache_disk_gb` (`0..1048576`), `prefix_cache_mem_gb` (`0..512`, 1 decimal).
  - Looped reasoning: `loop` (bool), `loop_depth` (`1..8`), `loop_cd_omega` (`0..4`), `loop_cd_ref` (`prev|first`), `loop_exit_cos` (`0.95..1`, up to 3 decimals; DeepSeek-V4.1 Cooler).
- **Context & fit validation**: `ctx_size` above the model's YaRN-adjusted window fails saves and loads (`ContextSizeAboveWindow` → 503 `context_size_above_window`); above `max_kv_tokens` returns `ContextSizeAboveKvTokens`. Unsupported arch flags/KV widths fail at `model_load/settings.launchRefusal` (`503 launch_flag_unsupported` / `kv_quant_unsupported`). `model_settings.Fit` (`arch_flags.settingsFit`) is the single source of truth for `applies`, `limit`, and `refuseEdits`.
- **Server-wide keys (`"server"` object, `settings_schema.server_keys`)**: `models_dir`, `prefix_cache_disk_gb`, `prefix_cache_mem_gb`, `update_check`, `pack_update_check`, `skip_mem_preflight`, `port` (`1..65535`, default `12345`), `mcp_port` (`0..65535`), `max_request_mb` (`1..1024`, default `128`), `wired_margin_gib` (`0..32`, default `0` = auto), `continue_after_thought` (default `true`), `max_concurrent` (`1..64`, default `1`), `hf_cache` (default `false`), `ban_script` (`off|cjk`, default `off`), `kv_offload` (`off|on`, default `off`), `kv_offload_dir`, `download_connections` (`1..16`, default `2`).
- **MCP Board keys (`"server"."board"`, `settings_schema.board_keys`)**: `enabled` (default `false`), `fast_model`, `workspace_root` (default `~/.sushi/workspace`), `default_compact_pct` (`0` or `50..98`, default `90`), `thinking_watchdog_chars` (`0..524288`, default `64000`; nudges once at half the limit, cancels on cap/loop; `0` disables nudge & cap while keeping loop detection), `default_max_turns` (`1..256`, default `96`), `default_access` (`read_only|full_access`).
- **Effort tables (`"effort:<family>"`)**: stored per family (`qwen4_exp`, `qwen4_moe`, `deepseek_v41`, `mistral5`, `hy_v4_flash`), loaded leniently at start, published live without reload ([server-http-apis](server-http-apis.md#effort-tables)).
- **Pipeline archive**: Cooler pipeline manifests and binary archives live in `~/.sushi/cache/pipelines/<scope>-<build>/{manifest,archive}.bin` (`pipeline_manifest.setRootFromHome` in `main.zig`; unset in tests).

<a id="scheduler-and-batching"></a>
## Scheduler and batching

- **Modular scheduler (`src/scheduler.zig` + 12 acyclic leaf modules in `src/scheduler/`)**:
  - `services.zig`: DI hook interfaces (`Services`, `StorageHooks`, `ThinkingHooks`, admission/disk/media callbacks).
  - `slot.zig` (host tier): `Slot`, `SubmitParams`, `CancelReason`, tagged `ExecPhase` (`.pending`, `.prefilling`, `.decoding`, `.terminated`), and idempotent `runFinalizeOnce`.
  - `prefill_driver.zig`: `SlotPrefill` state machine (`restore -> encode -> plan -> chunks`), chunk pricing, `SUSHI_PREFILL_INTERLEAVE`, and `QsaHistoryGap` retry teardown.
  - `control_plane.zig`: unified `AdminCmd` queue (`load_model`, `unload_model`, `prefix_admin`), hot-cache budget revision/publishing, SSD tier re-arming, `gpuWarmTick`, live-state flush.
  - `token_sink.zig`: decode token emission, stop checks (`checkBatchEntryStop`, `checkDispatchStop`), repetition/thinking guards (`runLoopGuards`, `closeThoughtOnLoopWith`).
  - `prefix_ops.zig`: prefix commit/write-through/restore bookkeeping, cull/cleanup orchestration.
  - `decode_tick.zig`: decode tick dispatch, batching/bucketing eligibility, single-slot and batched decode ticks.
  - `inference_loop.zig`: main inference-thread loop, prefill unit scheduling, decode share fairness (`LoopState`), hosted narrow decode ticks.
  - `model_lifecycle.zig`: on-demand cold loading, eviction planning, unload/idle-evict, disk re-arm signaling, prefix-cache admin RPCs.
  - `queue_ops.zig`: submission, continuation, completion, cleanup/pass synchronization, shutdown, gauge snapshots.
  - `slot_exit.zig`: explicit 3-stage slot exit pipeline (`commit` → `recordOutcome` → `recycleSlot`).
  - `test_harness.zig`: scheduler/slot test scaffolding.
  - Lint `scheduler-leaf-import` enforces that `src/scheduler/*` never imports `scheduler.zig`, `server.zig`, concrete arch folders, or arch-dispatch seams.
- <a id="scheduler-policy"></a>**Policy & model-load seams**:
  - `src/sched_policy.zig` (host tier, `MAX_BATCH_GROUP = 64`): batching verdicts, bucketing, stable pad-waste sorting (`MAX_PAD_WASTE = 1.5`), FIFO admission, `pickPrefill`, `DecodeShare`, `EpochClock`, `RESTORE_UNIT_BYTES` (256 MiB).
  - `src/arch/sched.zig`: arch-neutral dispatch (`batches`, `rowCap`, `streamedRowsCap`, `coolerRows`, `batchArm`, `batchedForward`, `tickClass`, `initRequest`, `commitsAtCull`, `thoughtGrid`). Per-slot booleans resolve once into `Slot.facts` at admission.
  - `src/model_load.zig` + `src/model_load/{settings,streaming,weights,prefix_attach,cooler_lifecycle,warmup}.zig`: 4-tier acyclic load DAG locked by `model-load-leaf-import`.
  - Supporting modules: `src/slot_admission.zig`, `src/mtp_tick.zig`, `src/slot_outcome.zig`, `src/vision_queue.zig`, `src/prefill_job.zig`, `src/generate.zig`, `src/text/decode_constraints.zig`, `src/degenerate.zig`.
- **Batching & side separation**:
  - Resident `qwen4` decodes plain slots as unpadded rows (`forwardQwen4DecodeRows`); resident Mistral 5 schedules up to `64` slots (`row_cap_override = 128` rows on resident NAX for variable-width MTP); streamed Cooler models (DeepSeek, Mistral 5) batch up to `arch/sched.streamedRowsCap` rows when the expert cache has ≥2-row working-set headroom (streamed DeepSeek stays exclusive at `--max-concurrent 1`). `qwen4`, `dsv41`, and `mistral5` also support packed multi-prompt prefill (`packedPrefillEligible` / `forwardPrefillRows`).
  - Co-resident models tick in per-model turns (`arch_handle.perSide` / `turnFor`, stack-reentrant) so each model's ops execute under its own budget turn.
  - Exclusive slots block admission while in `prefilling`, `decoding`, or `cleanup_head` (`heldExclusive`).

<a id="the-loop"></a>
### Flat inference loop and prefill interleaving

- **One unit per iteration (`scheduler.loopUnit`)**: cleanup → admit → run one unit (a decode tick of active streams, one prefill chunk, one media-encode step, or one SSD restore unit). Nothing called inside a unit recurses into the loop.
- **Multi-prefill interleaving (`sched_policy.pickPrefill`)**: among active prefills, selects cancelled prefills first, then unstarted prefills, then fewest remaining units (aging by 1 per waited unit; FIFO ties). A request claims its ledger/reserved rows in its first unit; admission waits while any admitted prefill has not started.
- **Shared prefill (`slot_admission.sharedPrefill`)**: a request sharing at least 2,048 reusable tokens with a compatible cache writer on the same model can wait for the shared span or prompt checkpoint, never for generation. A waiting follower keeps its place in FIFO slot, KV and memory checks. Later requests can use spare capacity but cannot take the follower's last slot. With interleaving disabled the handoff waits for prompt end. Cancellation releases the wait. See [prefix cache](engine-prefix-cache.md#basics).
- **Prefill/decode fairness (`--prefill-decode-share`, default `0.25`, clamped at `0.9`)**: after each prefill unit, decoding streams tick once and then until their wall time reaches `unit * S / (1 - S)`. Async GPU tail left by a prefill unit is attributed to prefill rather than synchronizing. `SUSHI_PREFILL_INTERLEAVE=0` drains started prefills serially (still ticking streams once per chunk).
- **Fixed interleave chunk width (`ModelConfig.interleave_prefill_chunk`)**: fixed at load (`bills.fixInterleaveChunk`, e.g. 2048 on Qwen/DeepSeek/Hy4-Flash) and warmed during Cooler bring-up so concurrent prefills never trigger unbilled/uncompiled shapes.
- **Resumable jobs**: `prefill_job.PrefillJob` steps one chunk per `step(cap)` (repriced immediately before each step) and finalizes into `Generator` in `finish`; `vision_queue.MediaEncode` steps one image or video frame group per unit, checking cancel between steps.
- **`EpochClock` (`Scheduler.work_epoch`)**: advances whenever non-decode work runs so speculative/serial round clocks automatically skip interrupted intervals.

<a id="restore-units"></a>
### Chunked SSD restore units

- On architectures restoring SSD state in place (Hy4-Flash, DeepSeek on Cooler), the lookup unit plans the restore and claims ledger seats without reading files; subsequent units read `RESTORE_UNIT_BYTES` (256 MiB) per unit in pack order, letting decoding streams tick between reads. The restoring prefill stays pinned first in `pickPrefillSlot` until installed or cancelled (`SlotPrefill.reset`).

### Slot cancellation, exit, and accounting

- **Detach vs `CancelReason`**: `Scheduler.complete` sets `Slot.detached` without marking `.cancelled` when the slot already finished or errored. True cancellations assign `CancelReason` (`.client_cancel`, `.stop_sequence`, `.shutdown`) and wait for `Slot.in_pass` to clear (`pass_cond`) before the handler frees stack-owned `think_bound`/`constraint` (`tests/test_cancel_mid_tick.sh`).
- **Single idempotent exit (`slot_exit.zig`, `prefix_ops.finalizeSlotOnce`)**: enforces `closePrefill → commit → releaseRequestState → enterTerminated` while latching `prefix_committed` and `state_released` independently. Shared-state slots (`commitsAtCull`: GLM, DeepSeek, `static_ledger`) commit at cull before releasing; non-shared slots commit at `cleanupSlot`. Pending tokens are counted once in the decoder that consumes them (`checkBatchEntryStop` vs `checkDispatchStop`; `tests/test_pad_run_replay.py`).

## `sushibar`

Pure-Zig macOS menu bar companion (`src/sushibar_main.zig`, `src/sushibar/`), linking AppKit/ObjC runtime only (no MLX/Jinja/server modules; shares `default_port.zig`).

- **Single-instance launch**: rejects SSH sessions (`SSH_CONNECTION`/`SSH_TTY`) and bad flags; holds `flock` on `~/.sushi/sushibar.lock` and records `~/.sushi/sushibar.pid`; detaches via `POSIX_SPAWN_SETSID`.
- **Status & menu**: custom `NSView` header card (`header_view.zig`, state logic in `sushibar_logic.zig`) displaying version, update/pack-update links, status pill, model/port/memory, `GEN TOK/S` / `PROMPT TOK/S` / `GPU` columns, and a 5-minute sparkline from `/metrics.json?since=`. Menu bar icon fills green proportionally during prompt reads (`READ XX%`) and blinks via GPU-composited `CAKeyframeAnimation` while generating (`TOK/S`).
- **Controls**: Start/Stop Server (`sushi --serve --port N [--host 0.0.0.0] [custom-args...]`, tracked via `~/.sushi/sushibar-server-<port>.pid`; Force Stop SIGKILL offered after 15 s; libproc listener scan verifies executable & port), Load/Unload last model (`sushibar.json`), `⋯` Launch Presets (`presets_view.zig`: 5 nameable accordion slots persisted in `sushibar.json`, live command preview + quote validation, and verbatim CLI `-- <args...>` override preserved across detach/relaunch), Port submenu (up to 16 saved ports + `Listen on LAN` toggle), Dashboard/Chat/Models/Settings shortcuts (`⌘1–⌘4`), Log viewer (`log_view.zig`, tailing up to 4000 lines from `--log-file` or `~/.sushi/logs/sushi-<port>.log`), Update (`POST /v1/update` or `sushi update`, auto-relaunch on sibling version change, Homebrew copies `brew upgrade sushi`), and Quit (Option → Quit & Stop).
- **Multi-monitor (`main_bar.zig`)**: uses `NSStatusItem` on single displays or unified Spaces; on multi-display separate Spaces uses a borderless `NSPanel` pinned to `NSScreen.screens[0]` (positioned via `CGWindowListCopyWindowInfo`, notch-aware, falling back cleanly to `NSStatusItem` when status items are unplaceable).
- **Hygiene & auth**: direct non-blocking POSIX HTTP client (`http_local.zig`), adaptive polling (1 s active / 5 s idle / 10 s offline), event-driven main thread (zero idle 1 Hz timer), `SushiBarReadoutView` (avoids macOS replicant layout loops), and automatic `Authorization: Bearer` discovery from the watched server's `KERN_PROCARGS2` (`--admin-key` / `--admin-key-env` preferred over `--api-key` / `--api-key-env`). Uses WebUI plain-language wording (`tests/test_sushibar.sh`, test seams `SUSHIBAR_TEST_POLLS` / `SUSHIBAR_TEST_ACTIONS` / `SUSHIBAR_RENDER_HEADER`).

## Logging, threads, and shutdown

- **Server log**: file sink prefixes lines with monotonic `S.mmm `; stderr is unstamped. Every per-request log line ends with `req=N` (`Scheduler.takeRequestId`). Slot errors log once at latch (`[slot] request <id> failed (<state>): <name>`). Queue waits log `[queue] waiting behind ...` / `[queue] started after ...`; stops log `[stop] reason=eos|tool-choice-none|pad-run|stop-seq ...`.
- <a id="threads"></a>**Threads & ownership**:
  - Per-connection threads detach immediately and drain before `scheduler.deinit` (up to `CONN_DRAIN_MS` = 35 s; if connections outlive shutdown, `serve` skips teardown and exits 1 with `ConnectionsOutliveShutdown`).
  - Downloads and catalog refreshes run on detached threads in `downloads.zig` guarded by `RegistryUse` (lint `detached-global-read`).
  - A loop adapter worker keeps its model folder reserved until staging cleanup finishes, then publishes its final status and releases the reservation under the same lock.
  - Failed submits hand abandoned slots (`Scheduler.abandoned`) and encoded vision arrays (`Scheduler.orphan_vision`) to the inference thread via allocation-free intrusive/fixed lists so GPU resources never free off-thread.
  - Decode tick errors fail only the offending unit (`scheduler.tickUnit`), not unrelated slots.
- **GPU warm window & idle wired pinning**:
  - `--gpu-warm-secs` (default 60, `0` = off) runs a 500 ms keep-warm op (`gpuWarmTick`) while idle after load/activity to avoid macOS's 0.6–1.0 s idle GPU wakeup penalty.
  - `--wired auto|on|off` (default `auto`, `src/wired_pin.zig`): pins owned weight regions, expert slabs, and Cooler static arenas via `mlock(2)` (unlocked via `munlock(2)` on borrow/unload/exit) so macOS's IOGPU collector does not evict idle resident models. `auto` degrades with a `sysctl` warning on `EAGAIN`/`ENOMEM`; `on` fails load; `off` disables pinning.
  - Grouped switch banks (`loadSwitchMlpBankIndexed` on Qwen) defer pinning to a worker joined at load settlement.
- **Shutdown gate**: `requestShutdown` sets `shutdown_requested`, wakes `ModelRegistry.beginShutdown` (unblocking state waits/unload drains), and signals the self-pipe (`wake_fd`) that `acceptLoop`, `Conn.awaitReadable`, and `Conn.close` poll (zero periodic idle wakeups; `idleEvictLoop` parks on `state_cond`). `beginShutdown` marks `draining` under `queue_mu`, cancels active `prefilling`/`decoding`/`pending` slots with `shutdown_cancelled` (answering 503 `http.shutting_down_type` / `http.shutting_down_message`, never a `length` finish), and refuses new submits/loads/unloads/downloads/cache jobs with `error.Shutdown`.
- **Connection read & framing caps**: `Conn.read` (`src/http_conn.zig`, lint `conn-read-unbounded`) enforces per-read deadlines and shutdown polling; `src/byte_budget.zig` bounds both `ChunkDecoder` and WebSocket messages against `server.max_request_mb` plus an 8 KiB allowance for zero-payload framing.

<a id="request-ownership-and-media"></a>
## Request ownership and media

- **Ownership**: `messages.deinit` frees only the `Message` array; media payloads are owned by one `request_media.RequestMedia` (`Message` borrows).
- **Placement across all surfaces**: `readOpenAiMessages`, `readAnthropicMessages`, `responses.parseInput`, and `gemini.parseRequest` decode media across every role (including tool results), recording text offsets (`Message.media_parts`). Templates render placeholders; `prepareRequestMedia` expands pads to block rows and verifies placeholder count matches block count (named 400 on mismatch). DeepSeek-V4.1 uses `ChatConfig.image_placeholder` expanded via `dsv41_vision.spanRows`.
- **Deferred tower encoding (`vision_queue.MediaEncode`)**: patch-grid images stay compressed (`ImageData.undecoded`, grid planned from JPEG/PNG/GIF/BMP/WebP headers via `stb_image` + pure-Zig `src/webp/`). `keyMedia` hashes decoded pixels across an 8-worker bounded window (`ImageDecodeWindow`); a request whose undecoded images fit one window keeps those pixels for the encode while process-wide `retained_decoded_budget` (`decode_window_max_bytes`, 128 MiB) has room, while wider or over-budget requests decode again. After prefix restore, the inference thread encodes only blocks not fully covered by the restored prefix (billed in `visionEncodeBill` and timed in `prefill_ns`).
- **Named media refusals**: unsupported tower (`mediaRejectReason`, naming `--vision` on streamed loads), undecodable image (400 naming message index), `input_audio` without audio support (400), >`chat.MAX_REQUEST_IMAGES` (1024, 400), context overflow (400), tower fit failure (`towerFitFault`, 400), encode failure (`MediaFault`, 500), or GPU OOM (`503`).
- **Arch seam (`src/arch/media.zig`)**: dispatches to per-arch `<arch>_media.zig` and towers (`qwen_vision`, `dsv41_vision`, `mistral5`) sharing `src/vision.zig`, `src/vision_common.zig`, and `src/mrope.zig`.

<a id="machine-state"></a>
## Machine state and config reading

- **Machine-state boundary**: during normal serving, Sushi reads only aggregate system memory/CPU/wired bytes (`status.zig`), its own expert I/O timings, its own open-descriptor census on EMFILE/ENFILE (`fd_limits.takeCensus`), and process paths strictly to protect its own install/shards during `update`/`repack`. It never names other applications, reads temperatures/per-process load, or writes telemetry files (`sushi bench` and `sushi-ubench` are explicit user-run measurement tools).
- **Config reading**: `generation_config.json` `eos_token_id` is additive; `text_config` is read before root per field; multi-shape HF fields (`chat_template` string or list) check JSON value tags before dereferencing (lint `json-unchecked-shape`, returning named load errors on wrong shape); `chat_config` reuses `parseConfig`'s parsed `model_type` rather than re-reading `config.json`.
