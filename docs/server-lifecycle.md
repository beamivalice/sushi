# Server: lifecycle, loading, settings and scheduling

How a model gets from a path to a serving slot and back: discovery, the arch gate, the one weight-loader decision,
load and unload on the inference thread, settings precedence, the scheduler's slots and batching, threads, and the
ownership rules that keep request data alive. Read this before touching `src/scheduler.zig` or its split files below, `src/model_registry.zig`,
`src/model_settings.zig`, `src/main.zig` or `src/cli.zig`.

Index: [CLAUDE.md](../CLAUDE.md#docs-index). Related: [server-http-apis](server-http-apis.md),
[engine-memory-admission](engine-memory-admission.md), [engine-mlx-gotchas](engine-mlx-gotchas.md).

## Entry points

- `src/main.zig`: entry, CLI flags + subcommands (`run/pull/list/launch/kld/bench/repack/memory-bill/update/serve`; conversion moved to standalone `bento`).
- `--model <path>` and `sushi run <path>` accept a relative path: `cli.resolveRelativeDir` makes an existing directory absolute (cwd at launch) before anything reads it, because the layout, discovery and cache helpers take absolute paths only.
- `src/cli.zig`: alias → HF repo, resumable pull into `~/.sushi/models/<org>/<repo>`, `list`, `run` REPL.
- `pull` takes top-level files, `mtp/` and GLM's `GLM-5.3-Flash-DFlash2/` assistant (the loader auto-detects that folder; a
  pull that skips it serves GLM with DFlash2 off, logged as `[glm-dflash] off: no assistant found`).
- Headless and `--model` boots build their `ServerConfig` defaults from one `LaunchServe` (sampling,
  context, timeout): a flag one mode parses and the other drops is the class. `--no-drafter`/`--drafter` reach both too.
- **The embedded REPL uses in-process HTTP**: never fork `curl` from the resident engine for readiness checks or chat
  turns. Test `run` on a real TTY; a serving-only smoke test does not exercise its client.
- **A served arch must be in its `arch.zig` `discovery_types`** (discovery asks `arch/config.discovers`): `run` refuses
  what `classifyModelPath` calls non-chat (guard test: every `model.served_model_types` entry classifies chat). The config
  parse also reads a text-only twin discovery has never listed (`config_types`: `qwen4_exp_text` is both, `glm5_next_text`
  only parses).
- **An arg loop with no else branch is a silent flag eater** (`cli.classifyUnparsedArg`): every `--flag` any script
  passes must be in main.zig's match list. Removed flags are rejected by name, never eaten.
- **`--parent-pid <pid>`** is for a host that runs sushi as its engine (`src/parent_watch.zig`): a thread watches the pid
  via `kqueue` `EVFILT_PROC`/`NOTE_EXIT` on macOS (0 wakeups/s, falling back to a 1 s poll on non-macOS or `EPERM`) and,
  once it is gone (or has reparented sushi), sends this process SIGTERM. Mid-load that ends the process; in the serve
  loop it is the ordinary graceful shutdown. Test: `tests/test_parent_pid.sh`.
- **`sushi --guest-manifest`** prints the JSON such a host checks before routing (`version.writeGuestManifest`):
  version, commit, `guest_api`, the mlx/mlx-c pins, `min_macos` from the binary's own target, `model_types`
  (`registry.guest_model_types`: the built archs whose registry line is marked `guest`, so not `mimo2` (unsupported) or `hy4flash` (`guest = false` in `src/arch/registry.zig`)) and the codebooks and window range the decoder
  accepts: `codebooks` under format `exl3`, `stq_codebooks` under format `stq` (the pairs `parseExpertQuant` admits).
  The release tarball ships it as `guest.json`, next to a `.sha256` of the tarball.

<a id="self-update"></a>
## Self-update

- **`sushi update`** (`src/update.zig`) reads `/repos/beamivalice/sushi/releases?per_page=100` and takes the highest
  SemVer carrying both assets (drafts never, prereleases by flag or by version only with `--pre`; `/releases/latest`
  is newest by date, so a 1.0.x hotfix published after 1.1.0 would be offered to 1.0.4). Never an equal or lower one.
- **Refused by name**: a source build (under `zig-out/bin`, or in a checkout holding `build.zig`), an app bundle, a
  folder without `lib/`, an unwritable install or parent, another process running from the install (`proc_pidpath`;
  `--force` skips it; a running `sushibar` does not count, it restarts itself on the new version), and an install folder holding anything the release does not ship (the swap would carry it off).
- **A Homebrew install** (real path under `/Cellar/sushi/`, any prefix; tap `beamivalice/homebrew-tap`) is brew's:
  `sushi update` and `--rollback` print `brew upgrade sushi` and exit 0, `/v1/update` and `/update` refuse naming it.
- **Steps**: curl into `<parent>/.<install>.update` (same volume; the tarball resumes), SHA-256 against the `.sha256`
  asset, `tar -x`, `codesign --verify --strict` (a Developer ID install takes only its own TeamIdentifier; an ad-hoc
  one takes either), `renamex_np(RENAME_SWAP)` (three self-undoing renames where the volume lacks it), then
  `<install>/sushi --version` and `--guest-manifest` must name the tag or the swap is undone; the old install becomes
  the one `<install>.previous`, which `--rollback` swaps back. One line per step to stderr and
  `~/.sushi/logs/update.log`; the `--relaunch` line redacts the `--api-key` value.
- **Every tool runs through `posix_spawn`**, never `std.process.spawn`: Zig 0.17's forks on macOS, and a fork of a
  server copies its whole MLX mapping.
- **Daily check**: a serving process (`serve`, `--serve`, `run`) asks GitHub at most once a day on a detached thread,
  with the in-process HTTPS client and the cached ETag (`~/.sushi/update-check.json`); a failure is one debug line and
  a retry an hour later. A newer release logs `sushi X is available: run \`sushi update\`` and shows in `/props` and the
  `run` banner. Boot logs `[update] daily check on|off (source)`: `--no-update-check` > off for a source
  build > `server.update_check` in `model-settings.json` > on. The loop waits on a condition variable signalled by
  `setAutoCheck` (parking while off, sleeping up to 1 h while on), so the Settings toggle takes hold immediately;
  `sushi update`, `/update` and `POST /v1/update` are never gated. `SUSHI_UPDATE_API` is a test-only hook (tests/test_self_update.sh).
- **Pack revision** (`pack_update.zig`): `--no-update-check` and `server.pack_update_check` gate a look at the loaded
  pack's `config.json` on Hugging Face (`SUSHI_HF_ENDPOINT` is the test-only base URL, `tests/test_pack_update.sh`)
  once after each load (`markReadyLocked` starts a detached thread per pack folder; each parks while off or sleeps up to
  1 h on a condition variable signalled by `setAuto`) and then daily, retrying hourly
  while there is no answer. Hugging Face is asked at most once a day per repo even across restarts and `sushi list`
  runs: each answer (repo, `checked_at`, revision) is kept in `~/.sushi/pack-update-check.json`, written beside and
  renamed over, and reused while under a day old. `sushi list` honors the key too; `sushi pull` is never gated. The
  repo comes from
  the pull manifest's `repo` or the folder name's match to an alias. `/v1/models` carries the result as
  `meta.pack_update`; a 401/403/404, a timeout or a bad body claims nothing. A finished pull of the pack drops the claim at once (`packPulled`, downloads.zig).
- **Update and restart** (`/v1/update`, the REPL's `/update`): the server shuts down through its SIGTERM path, then
  main's last defer REPLACES the process (`posix_spawn` with `SETEXEC | CLOEXEC_DEFAULT`, fds 0-2 kept) with
  `sushi update --relaunch -- <argv>`, which in turn replaces itself with `<install>/sushi <argv>`, new or restored.
  Same pid, same argv, same terminal and parent: host, launchd and `nohup` supervision carry through, and no socket
  outlives the server. An exec that cannot happen logs `[update] cannot run …` and exits 1; the outcome lands in the
  cache so `/props.update.error` names a failure after the relaunch; a later check that finds nothing newer than this
  install clears it.

## One-shot prompts

- `sushi --model <path> --prompt "text"` (shorthand `-p`) and `sushi run <model> -p "text"` execute one request
  and exit, even with redirected stdin. The prompt is passed verbatim, including leading/trailing whitespace.
- Explicit prompts use the normal scheduler and chat request policy through a private loopback listener on an OS-assigned
  port. They never connect to an existing server or enter the REPL; the client is joined and the listener closes on exit.
- `--think` enables thinking; `--think <word>` selects an effort the `--model` model's served effort table takes (built-in GLM low|high|max, with
  `medium` served as `high` and `xhigh` as `max` and logged; Hy4-Flash off|high|max, with `low` and `medium` served as `high` under 2048/16384 caps, `xhigh` as `max`, `minimal` → `low`, `on` → `high`; Step-5 low|medium|high|xhigh|max, default `high`, with thinking-off refused with 400; Qwen off|low|medium|xhigh, with `high` and `max` served as `xhigh` and logged; MiMo off or any level as on; `/think` alike); another word fails with the accepted list and a
  nonzero exit. Omission keeps the model default, one-shot and REPL alike. A model loaded on demand takes the word where it can, else keeps its own
  default ([server-http-apis](server-http-apis.md)).
- MTP/KV settings, context, timeout, reasoning budgets, and sampling flags follow the serving policy, including
  model-settings precedence. One-shot sampling retains its defaults: 100 output tokens, temperature 0, top-p 1, top-k 0.
- `--stream` flushes the same reply incrementally; otherwise it buffers until success. Stdout contains only the reply,
  with reasoning in `<think>` tags; diagnostics go to stderr. HTTP/decode errors and incomplete streams exit nonzero.
- `serve`, `--serve`, `--host`, `--port`, and `--tool on` conflict with explicit prompts and fail before loading.
  Use the REPL for client-side tools. Guard: `tests/test_prompt_flags.py`; `SUSHI_PROMPT_MODEL` enables live Qwen checks.

<a id="startup"></a>
## Startup order

A `--model` boot (`server.serve`) serves before its model is loaded:
1. `ensurePortFree` (main.zig, before the config is read), then the listener binds.
2. `Scheduler.init` claims the launch model's registry entry (`claimStartupLoad`: `loading`, the claim's reference,
   its gate estimate) and spawns the inference thread, which runs the load's refusals: arch gate, launch-flag and KV
   refusals, the streaming plan (`ExpertStreamingRequired`, the budget refusals), the memory preflight (context and
   weights). `init` returns at `model_load.signalPrechecked`, just before the weights, so a refusal still exits
   non-zero before anything is served, with the same message.
3. The gauge sampler starts, `Server listening on …` is logged and the accept thread (`acceptLoop`) starts. Requests
   are answered while the rest of the load runs ([server-http-apis](server-http-apis.md#during-the-load)).
4. `awaitStartupLoad`. A failure here logs `[scheduler] model load failed: <name>`, answers every waiting request
   with that error, stops the accept loop, drains the connection threads and exits non-zero (`error: LoadFailed`).
   The server never stays up without its launch model: scripts and the app read the exit as the load's verdict.
5. After the load, as before: the request hooks, idle eviction, the cache and `Concurrency:` lines, the SIGINT/SIGTERM
   handlers, `on_ready`, the pinned context, the route list and `chat in your browser:`. Then `releaseStartupPin` and
   `boot_gate.process.open`: a request that got the model earlier waits at the gate for this step, so it never runs
   before the context is pinned or the hooks are in.
   A headless boot (`--no-initial-load`) has no gate, so its accept thread starts only after the hooks are installed
   (`startAccepting`; guard `server: a headless boot starts accepting …`): a request never reaches admission without them.
   `stopServing` fails the gate before it drains (a boot that stops before it opened, on any error exit after the hooks, wakes the
   request parked there at once instead of holding the drain for `CONN_DRAIN_MS`; guard `server: a boot that stops before its gate opened …`).
- **`serve` first raises the soft open-file limit** (`fd_limits.raiseOpenFileLimit`, before the listener and the SSD
  tier): to the hard limit, capped at `kern.maxfilesperproc`, never lower, as Go does since 1.19. One line says what it
  did: `[limits] open files: soft 256 -> 245760 (hard unlimited)`, `soft N, unchanged (hard H)`, or `raising it to N
  failed (<error>); serving goes on`. Processes the server starts inherit the raised limit. Guards: `fd limits:`
  (`fd_limits.zig`).
- **Out of descriptors, the accept loop names the cause once and pauses** (`logFdQuota`, `fd_limits.acceptPauseMs`): on
  `ProcessFdQuotaExceeded` or `SystemFdQuotaExceeded` it logs `accept error: <error>: N descriptors open of a soft limit
  of S, K of them files under <dir>` (or sockets, pipes) and `accepts retried every 100 ms`, again only after an accept
  succeeds, and waits `fd_quota_pause_ms` (100 ms) before the next poll: the listener stays readable, so it would spin.
- The signal handlers stay after the load: until then SIGTERM (and `--parent-pid`) ends the process at once, as a
  load cannot be cancelled.
- `SUSHI_TEST_LOAD_DELAY_MS` holds the startup load after its refusals (test seam, [envvar](envvar.md)). Guard:
  `tests/test_early_listener.sh`.
- Headless (`--model-dir`, no `--model`) and the embedded bench client (no listener) take the same path with nothing to
  wait for.

## What loads

- The `sushi` alias is held by `ModelRegistry.default_source`, one state: an explicit default (`--model`, a load with `"default": true`) pins it while its model is loaded, stops pinning when that model is unloaded (the next chat-capable load takes it) and pins again when it is reloaded first; a promoted default follows the latest chat-capable load.
- A stored failure always has a way to start a fresh attempt without a restart; a new failure state ships with that way and a test (`a refused load is unloaded`, model_registry.zig).
- A cold load is one `LoadAttempt` (model_registry.zig), owned by the request that asked for it: the settings generation it read, its claim, the victims it marked and an outcome (pending, ok, failed with the error itself, shutdown). Its `end`, on that request's thread, stores the outcome or sets every mark back; the inference thread only hands the outcome over, and no load state rides a flag on the entry. The launch load is not one: its failure ends the process. A refusal that a setting or the memory limit decides (`ModelRegistry.refusals`: `InsufficientMemory`, MLX `OutOfMemory`, the three `SsdBudget*` refusals, `ExpertCacheDoesNotFit`, and a load on the ledger refused by its budget (`ModelBillPastBudget`, `PrefillChunkDoesNotFit`, `ContextDoesNotFit`) and a warm's chunk none fits (`WarmChunkDoesNotFit`), answered as `InsufficientMemory`; `LoadAttempt.isRefusal` is the one place that classes an error, a files read's as a load's) is not stored: the model goes back to `unloaded`, so the next load re-reads `model-settings.json`. Any other failure stays `error` in `/v1/models`, fails fast for inference requests, and keeps its name. A failed startup load stops the server.
- A load stores the failure of its own file read (`preloadCpuState`) only on an entry still `unloaded` or `error`: another request may have claimed or loaded it meanwhile, and that state is that request's.
- Every `POST /v1/load-model` on a stored failure runs a new attempt (`Scheduler.ensureLoadedFresh`): settings are read again, the preflight reruns, and the stored error is kept through the claim, its name owned by the attempt (the entry carries a name only while `error`), and ends only once the load is posted (`LoadAttempt.posted`), or when a setting saved meanwhile ended it: a refusal at the claim, the count cap or the queue decides nothing about the model and leaves the failure as it was.
- Saving a setting that a load reads (`reachesLoad` in settings_api.zig: context, KV, MTP, vision, SSD budget and read-ahead, models folder, prompt cache size, skip-memory-check) ends the stored failure of that model (of every id registered at its folder, which the file keys it by), or of every model for a server key, so the next request loads again; saved after a load read its settings (while it loads, or before it claims the model), it keeps that load's failure from being stored: the attempt takes the entry's `settings_gen` before it reads model-settings.json, every such save bumps it, and `end` stores a failure only at an unchanged generation and an unchanged `claim_gen` (no other load of the entry since a files read began; a rescan that ends a failure bumps the settings generation as a save does); a request with nothing changed still fails fast. A save is one path (`save` in settings_api.zig): one rewrite of the file, each key applied to the running server, then the failures forgotten and the generations bumped, and only for a key whose running value moved (a key a launch flag pins moves nothing); a write that fails applies nothing, and a save that moves the safety margin logs a new `[mem] ceiling` line.
- A rescan, and a finished download, refresh the folder's facts (`arch_hint`, `bytes_on_disk`, `bytes_total`, the streaming-index flag) of the entry whose path opens that folder (`FolderId`, whatever id registered it: a pack loaded by path as `P` and found as `org/P` is one entry) when no load holds it (an entry no root lists, registered by path or `--model`, is read from its own path by the rescan), so a pack listed while its pull was partial bills its full bytes and a folder replaced by another arch's pack lists that arch (`arch_hint` is one atomic pointer to a string the registry interns and keeps until it is freed, read through `archHint`: a refresh frees nothing a reader holds, and a read without the lock cannot tear); one with a failed load also becomes retryable. Live entries are never disturbed.
- A rescan drops an entry nothing holds (unloaded or failed, no reference) whose folder is gone (deleted, without its `config.json`, or holding one discovery skips: an unsupported `model_type` or quantization, a drafter, a half-written file, unless a pull is writing the folder (the load gate): its own rescan settles it; the rescan reads the folders no walk found outside the mutex, under the walk's number, and `reconcileLocked` applies those verdicts and reads no config.json itself, so the list is what a walk would list and no entry shows facts of a pack the folder no longer is, while a load by path still refuses it by name) or whose path now opens another entry's folder (one folder, one entry; the held copy stays), whatever root (or `--model`) listed it. An entry keeps no folder identity: its `FolderId` is derived from its path at every comparison (`peekByPathLocked`, the load gate, a rescan), and the download queue's from the job's `dest`, so a case rename or a retargeted models-folder link moves the entry onto the folder its path opens now instead of leaving a stale one the gates miss. The entry leaves `entries` but its memory is kept until the registry goes (`retired`), since `peek` pointers and `default_id` borrow it, and its CPU state of a past load (tokenizer, config, chat config, tokenize cache, token bytes, reasoning markers) is freed at the retire, under the mutex, since no reader reaches an unheld entry once it is out of `entries` (`releaseRetiredCpuState`: a holder of its pointer reads only `id`, `path`, `state` and the stub facts); a folder that returns is found again as a new entry. A load claims only an entry the registry still lists (`LoadAttempt.claimLocked`): one a rescan retired after the request resolved it is refused and the request resolves its id again, so no resident model is one the list does not hold and one folder never loads twice. Every read of the disk (a rescan's walk, one folder's probe, a register by path) takes a number before it reads, so two rescans at once never put the older walk's facts back: a walk older than the last one reconciled is dropped whole, and an entry's facts carry the read they came from (`facts_read`), which no older read overwrites. `POST /v1/models/rescan` answers `{"added":N,"removed":M}`.
- A qwen4_exp load that fails after the n-gram state or the MTP head exists frees both (`Qwen4Mtp.deinit`; the
  state's `deinit` joins the table's warm thread first). Guard: the `QWEN4_TEST_MODEL` FailingAllocator sweep over
  `loadQwen4Mtp`.
- A streamed load that fails after its expert engine exists deinits it (`initExpertStream`, both archs): freed
  alone, its I/O workers ran on in freed memory. Guard: a FailingAllocator sweep over `initExpertStream` with the
  imatrix collector armed.

- **Process globals**: every launch value the handlers, bills and scheduler read (`server_config`, `g_api_key`,
  `global_scheduler`, `global_registry`, `configured_mtp`, `configured_kv_quant`, the `prefix_cache_*` set, the SSD
  permit, the SSM checkpoint stride and cap, `max_concurrent`, the wired margin, the per-thread refusal slots) lives in
  `src/server_state.zig`. A Zig `var` cannot be re-exported, so a reader names `server_state`, never `server`.
  `server.zig` keeps `serve`, `handleConnection`, route dispatch and lifecycle/load handlers; the HTTP/ingress/API
  cluster obeys a strict acyclic layer DAG locked by lint `server-ingress-layer`: `src/http.zig` holds HTTP bind,
  error envelopes, HTTP/SSE logging and `jsonEscape`; `src/http_conn.zig` owns `Conn`, `SocketWriter`,
  `sendResponse*`/`sendErrorResponse`/`sendAnthropic*`/`sendResponsesEvent`, chunked/WS framing, `ROUTE_PATHS`, auth
  and `crossOriginRefusedForPeer`; `src/byte_budget.zig` enforces payload and idle-framing caps (`ByteBudget`);
  `src/request_parse.zig` and `src/request_fields.zig` validate and read requests; `src/request_arm.zig` arms
  decode-time `ThinkBound`, `CallForce` and `ReasoningProtocol` (`armThinkBound`, `armCallForce`, `loopCloseBound`,
  `resolveReasoningProtocol`); `src/web_tools.zig` serves `/v1/web-tools`; `src/request_admission.zig` owns
  `checkAttentionMemory`, `requestBillsMtpHead`, `defaultEnableMtp`, `pickStreamMode` and `batchVerdictFor`; and
  `src/chat_completions.zig` owns `/v1/chat/completions` and its SSE framing. The MLX-free leaves (`server_state.zig`,
  `http.zig`, `request_model.zig`, `request_parse.zig`, `request_fields.zig`, `request_arm.zig`, `web_tools.zig`,
  `byte_budget.zig`) run in the host tier (`zig build test-host`).
- **Bind**: `http.resolveBind` takes `--port`, else `server.port` of `model-settings.json`, else `127.0.0.1:12345`; `--host` takes an IPv4 literal, `0.0.0.0` or
  `localhost` (= 127.0.0.1; anything else is refused by name, never widened). Before any model loads,
  `ensurePortFree` probes the address with a connect AND a bind, so a listener or a bound-but-silent socket both refuse
  with "port N is already in use"; the listener binds with SO_REUSEADDR only, so a racing second sushi fails its bind
  with the same message instead of co-binding. Guard: `tests/test_port_conflict.sh`.
- The arch gate: the loader refuses any `model_type` outside `model.served_model_types` (the registry's list of every
  registered type, `-Darchs` or not: `qwen4_exp`, `mimo_v2`, `glm5_next`, `deepseek_v41`, `hy_v4_flash`, and experimental `step5_vl`) by name
  (`ArchitectureUnsupported` → 503). A registered type the build left out keeps its name in the refusal; the text lists
  the enabled archs in `gate_rank` order, each with its pack family from its `packs` slot. A checkpoint in an
  unsupported file format is refused by name (`ModelFormatUnsupported` → 503; `--model` exits); that text lists the
  enabled archs' types. A served arch off the supported list (MiMo, from 1.5.1) sets
  `ModelConfig.unsupported_note` at parse (and `guest = false` in `src/arch/registry.zig`), and the server logs that
  `[load]` warning on every load; `hy4flash` and `step5` also mark `guest = false`.
- The pack-revision check is the first thing `loadWeightsForConfig` does after the arch gate, for every arch: a config
  that names `pack_revision` and a shard (MTP shards included) that carries another revision or none is refused
  `PackRevisionMixed` (503 `pack_revision_mixed`; the log names each file) before any weight bytes load
  ([pack-format](pack-format.md#pack-revision)). `sushi pull` ([usage](usage.md)) compares checksums, not sizes
  (`src/hf_pull.zig`); the HF address is built in one place, `hf_pull.hfUrl`, over `hf_pull.endpoint()`.
- **The weight loader is ONE decision** (`model.loadWeightsForConfig`: streaming index > MiMo source trunk > vision >
  plain). A second site builds a model the server never serves — a MiMo pack read without its source trunk binds the
  raw FP8 fused QKV and its logits stop following the routed experts.
- `qwen4_exp` `trunk_quant` rides `config.trunk_quant`; `Transformer.init` binds each trellis projection per tensor and
  consumes the banks it stacks from the map ([qwen4-arch](qwen4-arch.md#trunk-rules)).
- **A missing tensor is a load ERROR, never `unreachable`** (`error.MissingWeight` → named 503 via
  `loadErrorFromName`); a load failure crosses the inference thread by NAME, in `LoadRequest.outcome` (`LoadAttempt.Outcome`, a failure's name a static `@errorName`): an answer never rides an allocation whose failure would read as success.
- Discovery (`src/model_discovery.zig` / `src/model_registry.zig`): flat, two-level `org/name`, and Hugging Face Hub
  cache (`models--<org>--<repo>/snapshots/<rev>`, selecting `refs/main` else the newest loadable snapshot), multi-root,
  streaming stubs, multi-model registry. **`--model-dir` is REPEATABLE** (`discoverModelsMany` / `discoverModelsWithHf`
  merge roots FIRST-WINS, by id and by folder). Hugging Face Hub cache discovery is **opt-in (default off)**: when
  `--hf-cache` or `server.hf_cache: true` is set, boot and `ModelRegistry.rescan` also scan the resolved HF Hub cache
  (`HF_HUB_CACHE` → `$HF_HOME/hub` → `$XDG_CACHE_HOME/huggingface/hub` → `~/.cache/huggingface/hub`) read-only after
  the models directories (toggling `server.hf_cache` off rescans and retires unheld HF-cache stubs immediately; downloads
  always land in the models directory, never in the HF cache; an explicit `--model-dir <hf-hub-cache>` also works directly).
  **A folder has ONE identity, `FolderId` (`src/folder_identity.zig`: what the filesystem says, so a trailing slash, `//`,
  a symlink and APFS case are one folder)**: the registry, the download queue, discovery and `--model` compare folders
  only by it (lint `folder-bytes-compare`), a folder registers once (`error.FolderRegistered`), and a path no entry is at
  names no model: never another folder's by its name (`registry.peekByPath`; a new folder whose name is taken takes
  `<parent>/<name>`, else `IdTaken` → 409).
<a id="pack-state"></a>
- **Pack state** (`src/pack_state.zig`, `pack_state.of`): the ONE answer to "is this folder a finished, loadable pack?",
  asked by the load gate, the boot, discovery, `sushi list` and `sushi run`; nothing else reads the pull's marker or
  record (lint `pack-state-seam`). A pull verifies each file's content, then seals its weights in `.sushi-pull.json`
  ([pack-format](pack-format.md#pack-revision)); five states:
  - `pulling`: `.pull-incomplete` is there (a pull running, stopped or failed); not loadable.
  - `sealed`: a v2 record's sealed files all still stat as recorded; loadable with no content read, whatever else the folder holds.
  - `changed`: a sealed file is missing or differs, or the record cannot be read (a torn file, a newer sushi's); not loadable, naming the cause; `sushi pull` re-hashes it.
  - `unsealed`: no record, or a v1 one (never fingerprinted) (a hand copy, `hf download`, a converter's output, an older pull); loadable by the
    content rule: `config.json`, every file the weights index names (else a `.safetensors`), no `.partial` of a file it needs.
  - `not_a_pack`: no `config.json`.
  Every refusal carries a reason that ends in what to do. Discovery skips a folder that is not loadable; a `--model`
  folder the gate refuses ends the boot with the reason (exit non-zero, before anything listens), as a failed startup load does.
- **Discovery never lists a dot folder or a folder named `tiny-models` or `test-fixtures` BELOW a root**, at either depth (`skipsBelowRoot`;
  one debug line per skipped fixtures folder). The repo's tiny test models live in `${SUSHI_MODELS_DIR}/tiny-models/<name>`
  (and the legacy `${SUSHI_MODELS_DIR}/test-fixtures/<name>`) and are not packs to serve. A root the user NAMES is always
  scanned (`--model-dir .../tiny-models` or `--model-dir .../test-fixtures` lists them), and `--model <path>` never goes
  through discovery; rescan shares the rule.
- **The auto `--max-resident-mem` (80% of the GPU working-set limit) bounds CO-RESIDENCE only**: a cold load evicts
  every other model first, and one that then loads alone is the load preflight's call (`mem_cap_binds_alone`); an
  explicit `--max-resident-mem` binds a sole model too. Before this the 2.3bpw MiMo pack could not cold-load through
  `/v1/load-model` (the app's path) on a 128 GB Mac at default flags.
- **Cooler eviction and explicit unload** end the victim’s job before polling wired memory. On a healthy queue,
  Cooler drains retired stores, trims unused pool buffers, commits residency changes and submits a short touch.
  A fault skips the drain. Cooler still trims safe buffers and commits residency, then attempts stall recovery before touching.
  The wait ends at a 90% drop or after 3 seconds (8 seconds above 10 GiB). A shortfall above 2 GiB at the
  deadline logs a warning.
- **A reload FREES the CPU state `unloadResident` retains** while the entry is `.loading` (`releaseRetainedCpuState`):
  a reader holding no refcount takes the mutex AND skips them while `.loading`.
- **Multi-model residency policy is ONE host-tier module (`src/residency_policy.zig`)**: `ModelRegistry` takes one consistent snapshot of active entries (reading each resident ledger once through `Ledger.cedeSnapshot`, so concurrent request activity cannot tear donor ordering or cede math) and delegates eviction planning (`planLoad` via `planEvictionsDetailedLocked` / `planEvictionsLocked`), dry-run pre-load preview (`previewLoadLocked`, zero registry or ledger mutation), refusal bounds (`refusalBounds` via `memCapForRefusalLocked`), donor ranking and two-pass headroom ceding (`rankDonors` / `planDonorCede` via `collectLedgerDonors` and `model_load/cooler_lifecycle.cedeDonorsToFit`), and idle sweeps (`scanIdleEvictable` via `idleEvictScanLocked`) to `residency_policy`. A cold load beside a resident Cooler (ledger) model counts its post-cede unseen budget (`post_cede_unseen`), preferring to cede idle donor headroom (first unparked surplus, then parked state) before evicting an LRU resident model, and preferring off-ledger victims over ledger donors when both can be evicted; when a load cannot fit, `planLoad` distinguishes count-cap vs memory-cap refusals directly with pinned active-request blockers. Under a memory cap of 0 the registry plans no memory evictions; a candidate that cannot fit alone is refused with its numbers.
- **An eviction turns the entry `.unloaded` in ONE place, `finalizeEvictionLocked`, under the mutex, after the cache clear
  and the unwire wait.** `unloadResident` frees without the mutex and leaves `state` alone: an `.unloaded` set before the
  wait let a request claim the load, and the finalize then overwrote its `.loading` — a second claim loaded the model again
  (44 GB leaked, the retained tokenizer freed under a live request: SIGSEGV). Guard: `an entry being unloaded cannot be
  claimed for a load until its eviction is finalized` (model_registry.zig), `tests/test_cold_load.sh` boot 3.
- **A model `retire` freed leaves no view behind**: the scheduler stores only `current_model`, which `dropViewsOf` clears
  after every unload AND every eviction; every per-model view (`hotPrefixCache`, `currentDflash`) derives from it on
  each read, so no view can name a model that is not the current one, or one already freed. Guards: `server: a load
  that fails after evicting`, `server: a model loaded beside the current one with no hot cache of its own`.
- **`loaded:false` in `/v1/models` is not "freed"**: the row turns false at `.evicting`, while the free, the MLX cache clear
  and the unwire wait still run on the inference thread (RSS reads GBs high until then). A script that samples memory
  after an unload waits for state `unloaded`.
- **A cold load pins its model at the claim** (`tryBeginLoadLocked` takes the requester's reference), so the entry cannot be another load's eviction victim between `markReady` and the requester waking; an unload that wins that window is a 503 (`NotLoaded`). A failed load drops the MLX error it latched (`failLoadRequest`), or the next request fails on it.

<a id="settings"></a>
## Settings precedence

- Native workers read `server.board.thinking_watchdog_chars` at the start of each turn. Board Settings
  accepts 0–524288. Clearing the field or setting it to `null` restores the default of 64000 UTF-8 bytes.
  For limits of at least two bytes, the worker queues “You're thinking too much, act now!” once at
  half the limit (32000 bytes by default, rounded down for odd limits) without interrupting the turn.
  Reaching the limit or detecting a loop cancels the turn and removes any pending automatic nudge
  before recovery or settlement. Zero disables both the nudge and the size cap and keeps both repetition and counting loop detection active.

- **An explicit launch flag outranks `model-settings.json`**, which outranks the default (`settings_resolve.resolve`,
  the one single-key resolver: `Setting(T) = { value, source: flag | model_settings | default }`; `--ctx-size 0` = not given). Applies to `--mtp/--no-mtp`, `--kv-quant`, `--ctx-size`,
  `--ssd-prefetch`, `--preserve-thinking`, `--vision/--no-vision`, `--max-tokens`; a request's own field still applies on top. Streaming budgets use `streaming_budget.resolveBudget` (the dedicated two-mode resolver for `--memory-budget-gb` / `--ssd-budget-gb` and `memory_budget_gb` / `ssd_budget_gb`, enforcing the same flag > `model-settings.json` > RAM-default precedence while letting an explicit flag switch modes cleanly over a saved setting). Design reviews reject "file beats
  flag".
- **`--mtp-min-depth` / `--mtp-max-depth` are launch-only**: the range is a property of the machine, so it has no
  `model-settings.json` key ([engine-mtp](engine-mtp.md#depth-range)).
- **`--no-mtp-lookup` is launch-only too** (no `model-settings.json` key): it turns off the prompt-lookup drafts in MTP
  rounds (Qwen, MiMo) and GLM DFlash2's lookup chains.
- **A flag the operator did not pass is null, never a value beside a "given" bit.** A flag that shapes a LOAD is retained
  as `?T` on `LoadParams`, the Scheduler and the cold-load `LoadRequest` (a SECOND site): `mtp: ?bool`,
  `kv_quant: ?KVQuantConfig`; read via `server.manualContext` / `kvCacheFor` / `mtpChoiceFor`. The process-wide one is
  `settings_resolve.prefill_chunk` (a `Setting`
  whose source is `.flag` once `--prefill-chunk-max` or `--prefill-chunk-min` is given); the per-model prefix-cache plan resolves on a 4-tier ladder (`flag > model_key > server_key > default`, `settings_resolve.resolvePrefixCache` → `ModelConfig.prefix_cache.plan`, reading `server_state.prefix_cache_disk_flag` / `prefix_cache_mem_flag` and atomic `serverDiskCacheGb` / `serverRamCacheTenths`). Each load logs its resolved value and source (`[kv-cache] kv8
  (source); ctx N (source)`, `[mtp] on|off (source)`; `/props settings.mtp.source`). Guard: `tests/test_cold_load.sh`.
  The table test in `settings_resolve.zig` pins flag, file and default for every key (host tier).
- The engine's pipeline manifests and binary archives live in `~/.sushi/cache/pipelines/<scope>-<build>/{manifest,archive}.bin`.
  `main.zig` gives the process that root at start (`pipeline_manifest.setRootFromHome`); nothing else derives one, so a
  process that was not given it (every test) reads and writes no manifest, and says so in its `[pipelines]` line. No
  flag, no env twin. Written after a complete Cooler warm (DeepSeek, Qwen4, Hy4-Flash), read at the next load of the
  same pack: [engine-own-forward](engine-own-forward.md#the-pipeline-manifest-and-binary-archive).
- MTP's default is ON for `qwen4_exp`, `mimo_v2`, `deepseek_v41` (`DSpark` when shipped, resident or on supported streamed layouts), and `hy_v4_flash` (`DFly2` when shipped, resident or on supported streamed layouts), whereas GLM has no MTP head (`no_mtp_head = true`, using optional DFlash2 sidecar via `--drafter`); source `default`; `/props settings.mtp.default_on` true; the flag and
  the file can only turn it off, or on for an SSD-streamed pack (an unsupported streamed pack drops the default head unless `--mtp` is forced). `settings.mtp.source` is that on/off choice's;
  `settings.mtp.depth_source` names `--mtp-min-depth/--mtp-max-depth` when they bound the depth, and `adaptive` is false
  while equal values pin one depth.
- A load refused by `--max-resident-models` (every resident model serving a request) is a 503 `resident_models_cap`
  naming that flag, with `Retry-After`; `--max-resident-mem` is a 503 `out_of_memory` naming its own flag. The count
  cap counts resident and evicting models (`countLoadedLocked`), and a cold load waits for another model's load in
  flight before it plans its evictions, so a model switch queues behind it; a model still pinned by its requests then
  refuses as above.
- Per-model settings live in `~/.sushi/model-settings.json` (`src/model_settings.zig`: `ctx_size`, `kv_quant`,
  `mtp`, `memory_budget_gb` (total RAM streaming budget in GiB, `0.1..512.0`, up to 1 decimal digit; mutually exclusive with legacy `ssd_budget_gb`), `ssd_budget_gb` (deprecated in 1.x, removed in Sushi 2.0: weights-only streaming budget in whole GiB `1..512`), `ssd_prefetch` (0..100; ignored with a log line on an arch with no expert prefetcher, whereas the flag is refused there), `preserve_thinking`, `vision`, `qwen_cooler` and `ds41_cooler` (bools, default `true` — Cooler-first: Qwen3.8 and DeepSeek-V4.1 decode on Sushi Cooler by default; `false` or `--qwen-mlx-engine` / `--ds41-mlx-engine` routes back to MLX; each arch reads only its own key via `arch_flags.coolerSettingOf` and another arch's key is ignored with a log line; disabled with its reason on the page for a pack or Mac Cooler cannot serve; these MLX opt-out controls are temporary in `1.x` through `1.9` before Sushi `2.0` becomes Cooler-only and removes MLX), `max_tokens`: the per-model twin of `--max-tokens`, a positive integer at most the model's context, the omitted-`max_tokens` budget of `ModelConfig.defaultMaxTokens`), `expert_cache_bias` (`off|low|medium|high|max` or a raw `0..2` number, `expert_cache_bias_max`: any other value is refused by name by the flag, the file and the API, never clamped; numeric `0` canonicalizes to `"off"`; the web UI renders an `Off / Low / Medium / High / Max` segmented bar with no checkbox or slider; the twin of `--expert-cache-bias`, which wins; `ModelConfig.expertCacheBias` resolves presets per architecture via `arch/admission.cacheBiasScale` and hands the native router penalty to its expert engine and its prefix namespace; offered to any streaming pack whose `ExpertStreamTraits.cache_bias` is true), `prefill_chunk_max` / `prefill_chunk_min` (`512|1024|2048|4096|8192`), `max_concurrent` (`1..32`, `sched_policy.MAX_BATCH_GROUP`; capped at `1` on exclusive-decode models like Hy4-Flash), `max_kv_tokens` (`0` = no cap), `prefix_cache_disk_gb` (whole GiB `0..1048576`; `0` = SSD off, `null` = inherit `server.prefix_cache_disk_gb`), and `prefix_cache_mem_gb` (`0..512`, up to 1 decimal digit; `0` = RAM off, `null` = inherit `server.prefix_cache_mem_gb`)), stamped at BOTH load construction sites and resolved
  ONCE in `doLoadOnInferenceThread` (`preserve_thinking` per render, where a request can override it, and logged as
  `[chat] preserve_thinking on|off (source)` at load); read via `server.manualContext(config)` / `configuredKvQuantFor(config)`, never the raw
  server config.
- **`yarn_factor` ("1", "2", or "4", Qwen only; `"1"` / `"off"` / `"native"` resets to native RoPE) shapes the config PARSE, not a stamp on it**: `model.parseConfig` and the
  discovery stub read it, so the load, the advertised context and the prefix-cache fingerprint agree
  ([qwen4-arch](qwen4-arch.md#context-extension-yarn)). `--config-overrides` outranks it and the API reports the key
  locked; another arch's file value is ignored with a log line and its save is refused.
- **A `ctx_size` is never above the model's window**: a settings save is refused when the file it leaves would hold a
  `ctx_size` above the window the model has under the resulting `yarn_factor` (removing or lowering `yarn_factor`
  included), naming both numbers; a hand-edited file already in that state fails the load with `[model-settings] ctx_size N
  is above the W-token window ...` and `ContextSizeAboveWindow` (`model_load/settings.contextWindowRefusal`). An explicit
  `--ctx-size` outranks the file and is judged the same way, under the `yarn_factor` and `--config-overrides` in force:
  `--ctx-size N is above the W-token window ...` ends a boot load with a non-zero exit before any weight loads, and
  answers an on-demand load with `503 context_size_above_window` carrying the same line. A context within the window but
  above `max_kv_tokens` is `ContextSizeAboveKvTokens` instead: the window is judged on `contextWindow`, never `contextCap`.
  A launch flag the model's arch cannot act on (`model_load/settings.launchRefusal`) is checked at the same two points and
  answers `503 launch_flag_unsupported` (a saved `kv_quant` the arch cannot store: `kv_quant_unsupported`) with the
  flag's line. Only the kv_quant refusal is in `ModelRegistry.refusals` (a hand-edited file decides it, so the next
  load re-reads the file); a flag against an arch is fixed until restart, so it is not a stored retry.
- **A save is judged against the resolved context**: a `max_kv_tokens` below the `--ctx-size` in force is refused naming the flag (`Fit.ctx_flag`, set from the launch lock in `settings_api.save`), as the next load would; so is a `yarn_factor` that leaves the window below it. The flag in force is judged before the file's `ctx_size` it outranks.
- **Effort tables live under `"effort:<family>"`** (`qwen4_exp`, `deepseek_v41`, `glm5_next`, `hy_v4_flash`, `step5_vl`): `default` and one
  object per effort word holding only the changed `offered`, `sends` and `cap` (shape, validation and precedence:
  [server-http-apis](server-http-apis.md#effort-tables)). Read once at start (`model_settings.loadEffortTables`, a bad
  field skipped with an `[effort]` line), replaced by a settings save at once, with no reload. Precedence: a request's
  own budget > the table's cap (a word with no cap has none); `--think` > the file's default word > the built-in one.
  No launch flag: `--reasoning-budget` is gone ([flags](flags.md#removed)).
- **Server-wide keys live under the file's `"server"` object** (a model's key is its absolute path, so they never meet):
  `prefix_cache_disk_gb` (the SSD tier's default size in whole GiB, 0 = off; `--prefix-cache-disk` > `<model>.prefix_cache_disk_gb` > `server.prefix_cache_disk_gb` > auto 20 GiB cap), `prefix_cache_mem_gb` (the RAM tier's default budget in GiB, `0..512` up to 1 decimal digit, 0 or absent = off; `--prefix-cache-mem` > `<model>.prefix_cache_mem_gb` > `server.prefix_cache_mem_gb` > off), `models_dir` (the discovery folder when no `--model-dir` is
  given, else `~/.sushi/models`) and the booleans `update_check` (the automatic sushi release check) and
  `pack_update_check` (the automatic pack revision check), both on by default; `--no-update-check` pins both off;
  `skip_mem_preflight` (off by default: load without the free-memory check; `--skip-mem-preflight` pins it on, locked;
  the Settings switch reaches the next load at once through an atomic in `scheduler.zig`, read at boot from the file
  when no flag is given); `max_request_mb` (1-1024 MiB, default 128: the HTTP request and `/v1/responses` WebSocket message cap, no flag; read at start and
  set at once by a Settings save, so the next request reads it); and `port`
  (1-65535, the bind when `--port` is absent, also read by `sushi launch` and sushibar; flag > file > 12345, read at start,
  so a running server keeps its port; `--port` pins it and the API reports it locked); and `wired_margin_gib` (0-32 GiB, default 0 = auto, optional extra safety margin under `iogpu.wired_limit_mb`: `--wired-margin-gib` > file > default through `server_state.wiredMarginBytes`, read where each plan is made, so a save applies to the next request and the next load); and `max_concurrent` (1 to the
  batch group, every model's default for requests at once: `--max-concurrent` > the model's key > this key > 1, read at
  each load, which names the source in its `[concurrency]` line; the flag pins this key and each model's). A load resolves
  `max_concurrent` again once its streaming plan sets residency, which a resident load's row cap reads, and logs the
  line once it is placed (`model_load.logConcurrency`); `continue_after_thought` (bool, default `true`; `--no-continue-after-thought` pins it off; applies at once); `hf_cache` (bool, default `false`; `--hf-cache` pins it on; saving rescans the Hugging Face Hub cache at once); and `ban_script` (choice `"off"|"cjk"`, default `"off"`; `--ban-script` pins it; read at each model load by `bindTokenizerRuntime` → `sampler.installSuppressMask` via `server_state.activeBanScript`).
  The order is the same: `--prefix-cache-disk` / `--model-dir` outrank the file, which
  outranks the default; a file value counts as the operator's own number (no formula sizing). `main.zig` records which
  flags were given (`model_settings.launch_locks`), and `GET /v1/settings` reports those keys locked. The web UI edits the
  file through `POST /v1/settings` (validated, temp file + rename, [server-http-apis](server-http-apis.md#ssd-prefix-cache-and-settings-v1prefix-cache-v1settings));
  `model_settings.model_keys` is the one list of editable per-model keys, and the loader applies exactly the values its `validate` accepts
  (one parse and one range: a hand-edited `ssd_budget_gb` over 512 is unset to both). The server SSD and RAM defaults (`server_state.serverDiskCacheGb` / `serverRamCacheTenths`, resolved per model via `bills_policy.diskAskFor(config)` and `services.storage.currentDiskAskFor(config)`) are atomic: the settings POST
  writes them from a connection thread, and every load, cold loads and their checkpoint stride included, reads them at load time rather than a boot snapshot.
  A key that does not apply to an arch (`model_settings.applies`) is logged as ignored at load and listed as not applying by `GET /v1/settings`;
  `ssd_prefetch` also logs that it is ignored on a DeepSeek, Hy4-Flash, or Step-5 pack whose layout does not support it. `model_settings.Fit` (built by `arch_flags.settingsFit` from a loaded config, by the settings API from a stub's files) is the one set of facts behind `applies`, `limit` and `refuseEdits`; add a gate there, never in the page (`Fit.prefetch` is the arch's `ExpertStreamTraits.prefetch`; the arch that has a prefetcher also keeps no KV cache). A `kv_quant` file value GLM's latent cannot store (4) is dropped at stamping with a warning, never a refused load. `SUSHI_MODELS_DIR` is a test variable the engine does not read.
- **Prefix-cache 4-tier resolution**: both SSD (`prefix_cache_disk_gb`) and RAM (`prefix_cache_mem_gb`) resolve per model through `settings_resolve.resolvePrefixCache` (`flag > model_key > server_key > default`), and `--prefix-cache-disk` / `--prefix-cache-mem` lock both the server key and every model's own key in `GET /v1/settings` ([engine-prefix-cache](engine-prefix-cache.md#defaults)). The SSD tier is on by default (auto-sized per model up to 20 GiB) and RAM retention is off by default; each loaded model holds its own resolved plan and runtime budget in `ModelConfig.prefix_cache`.
- A new per-model setting or launch flag follows this order, resolves through `settings_resolve`, carries its flag as
  `?T` through both load sites and cold loads, gets a row in the table test, and logs its resolved value with its
  source at load.
- Load-time context bills see explicit KV and MTP choices from the load's start (`serve` publishes them before `Scheduler.init`), including `--no-mtp`.

## Scheduler and batching

- `src/scheduler.zig`: thin coordinator owning the inference thread (executes **Sushi Cooler** and, until MLX is cut off in Sushi 2.0, remains the sole legacy MLX caller), queues (`pending`,
  `decoding`, `prefilling`, `admin_queue`, `cleanup_head`/`cleanup_tail`), tick orchestration, and `Slot`/`SlotPrefill`
  dependency wiring, delegating acyclic logic to the six leaf modules under `src/scheduler/`:
  - `src/scheduler/services.zig`: dependency-injection hook interfaces (`Services`, `StorageHooks`, `ThinkingHooks`,
    `AdmissionFitsFn`, `AdmissionNumbersFn`, `DiskAsk`, `MediaFault`).
  - `src/scheduler/slot.zig` (host tier, MLX-free): `SlotFor(Deps)`, `SubmitParamsFor(Deps)`, `CancelReason` /
    `Slot.detached` lifecycle, tagged `ExecPhaseFor` union (`.pending`, `.prefilling`, `.decoding`, `.terminated`)
    making cross-phase states unrepresentable at compile time, and the idempotent `runFinalizeOnce` core.
  - `src/scheduler/prefill_driver.zig`: `SlotPrefillFor(RestoreTarget, MediaEncode)`, prefill phase state machine
    (`restore -> encode -> plan -> chunks`), chunk-width pricing callbacks, `SUSHI_PREFILL_INTERLEAVE` kill switch,
    checkpoint/thought-point helpers, and prefill failure / `QsaHistoryGap` retry teardown.
  - `src/scheduler/control_plane.zig`: unified `AdminCmdFor` queue (`load_model`, `unload_model`, `prefix_admin`), `post`,
    `popSettledLocked`, `failQueuedWaiters`, `runCommand`, `coldLoadDisk` (reading `services.storage.currentDiskAsk()`),
    hot-cache budget revision/residency publishing (`reviseHotCacheBudgets`, `publishHotCacheResidency`),
    `rearmDeclinedTiers`, `gpuWarmTick`, and `flushLiveStates`.
  - `src/scheduler/token_sink.zig`: decode-time token emission, stop checks, and per-tick loop/thinking guards via
    `Target` (`emitSerialToken`, `emitBlock`, `emitSpeculativeResult`, `emitPipelineDrain`, `checkBatchEntryStop`,
    `checkDispatchStop`, `emitBatchedRow`, `loopRecoveryAction`, `runLoopGuards`) returning `EmitOutcome` / `GuardOutcome`
    (`FinishDecision`).
  - `src/scheduler/prefix_ops.zig`: prefix-cache commit, write-through, restore bookkeeping, cull/cleanup
    orchestration, and unified idempotent slot finalization (`finalizeSlotOnce` / `finalizeSlotWithoutCommitOnce`
    delegating to `slot.runFinalizeOnce` to enforce `closePrefill -> commit -> release -> enterTerminated` while latching
    `prefix_committed`/`state_released`, `commitsAtCull`, `postPrefillTerminalWith`, `cullDecodingWith`,
    `commitCancelledAtCleanup`, `cleanupSlot`).
  - AST lint rule `scheduler-leaf-import` (`scripts/lint/scheduler_leaf_import.zig`): enforces that no module under
    `src/scheduler/` ever `@import`s `src/scheduler.zig`, `src/server.zig`, scheduler-coupled callers
    (`slot_outcome.zig`, `slot_admission.zig`, `static_bill.zig`, `vision_queue.zig`, `mtp_tick.zig`), arch-dispatch
    seams (`arch/{sched,arch_state,registry,prefix,serve,load,cooler}.zig`), or any concrete architecture folder.
<a id="scheduler-policy"></a>
- `src/sched_policy.zig` (host tier, MLX-free, names no arch): the scheduler's decisions over flags, counts and lengths.
  Each has a host test; `scheduler.zig` and `slot_admission.zig` gather the facts from the slot and act on the answer.
  Callers name `sched_policy` for them; neither file re-exports any of it.
  - which slots join a tick and where: `batchVerdictOf` (the first reason in the gate's order), `bucketOf` (batch,
    MTP group, rows-in-company or serial; a full bucket sends the slot serial), `crowdFits` (a crowded MTP group drops to
    one plain tick), `rowsKept` (the arch's row cap), `specTickMode`, `specInitWiring`;
  - the batched group's cap: `sortByModel`/`modelRunEnd` (one run per model), `sortByKeyStable` (the pad-waste order
    is stable, since off a long-context trunk every key ties), `batchedKvKeepCount`, `groupKeepCount`;
  - admission order: `admitPendingTick` (single-flight FIFO), `headExclusiveFor`, `holdsAdmission`;
  - the slot's end: `finishState`/`errorLands` (a slot ends once), `joinsTick`, `cancelOpen`;
  - the loop's pick: `pickPrefill` (which prefill runs the next unit), `DecodeShare` (what the streams decoding are
    owed after a prefill unit), `interleaveChunkAt` (the width a chunk runs at beside them), `EpochClock`;
  - the arithmetic: the decode-share budget, `gpuWarm*`, `idleEvictTickMs`.
  - **The GLM KV-scheme rule** has one list in the arch's flags (`glm5_flags.kvQuantRequestRefusal`): the request check,
    the submit-time `checkKvQuant`, the load refusal and `applyModelSettings` read it. The settings page reads the
    same rule as `glm5_flags.kv_quant_choices` through `Fit.kv_choices` (empty = every width); a test pins the list
    to `latentBits`.
  - **A joined tick's width is decided after its filter**: the guards, the pipeline drain and the entry stops end rows, so
    the width the forward runs is what is left; an arch's `joined_rows_min` (its narrowest joined forward, default 1)
    sends a lone survivor to the single-slot tick (`joinedTickRows`), which runs the guards and counts its pending token.
  - The inference loop's per-tick work is allocation-free: the active list is kept across ticks, a batched tick builds
    its inputs in stack arrays of `MAX_BATCH_GROUP`, and admission scans nothing while `pending` is empty.
- **The scheduler names no arch.** What differs per arch is the `sched` decl of its `arch.zig` (`<arch>_sched.zig`),
  reached through `src/arch/sched.zig`; a hook an arch omits leaves the default stated on its dispatch function, and a
  test fails on a declaration no dispatch reads. It answers:
  - what batches (`batches`, `rowCap`, `rowCapOverride`, `modelBatches`, `padsBatch`; the row cap and whether a group pads are in
    `Slot.facts`). `src/arch/sched.zig` owns the single row-width & streamed-cap policy (`hwJoinedRowsMax`,
    `streamedRowsCap`, `joinedCoolerRows`, and `RowCapOverride` for arch-explicit caps such as GLM and MiMo's
    `row_cap_override` of 4). A Sushi Cooler load also answers through `coolerRows(config)`, the rows one forward of it carries
    or why one (no default for an arch on Sushi Cooler): it batches only past one row, under the smaller cap, and its
    load line says `[cooler] one forward carries ...`; and the kernel a group takes (`batchArm`,
    `batchedForward`: the arch's arm says whether rows are positioned by `moe_seq_offset` and whether the tick moves
    it, so a per-row forward and a padded one share the tick);
  - how a speculating slot ticks (`tickClass`: `mtp_group` joins the grouped verify or drops to a plain row when
    crowded, `rows_company` rides a plain grouped row when its model has company);
  - what a request owns beside its KV (`initRequest`, `commitsAtCull`, `modelStateBytes`, `parkedStateBytes`, `checkKvQuant`; the
    request's bytes, release and cull read the slot's own state, never a config) and how it commits, restores and writes through (`prepareCommit`,
    `commitOwn`, `publishLive`, `restoreTarget`, `writeThrough`, `mtpHeadCommit`, `handoffHistory`);
  - when a thought point is armed (`facts.thought_point`, `thoughtGrid`, `armThoughtPoint`, `afterSpecBlock`) and the
    cold-load bill (`coldLoadBill`).
  - `Slot.facts` holds the per-config booleans (`long_ctx`, `caps_ssm_checkpoints`, `bills_checkpoints`,
    `releases_checkpoints`, `always_write_through`, `thought_point`, `row_cap`, `pads_batch`), resolved once at admission, so no tick evaluates
    a `model_type` compare. Dispatch reads the arch tag of the slot's transformer config (its model config before a
    transformer exists), so a test slot needs a config, or `model.config = null` for an arch-less one.
  - `Slot.request`'s type is `sched.NativeRequest` (`arch_state.SlotRequest`, a member per arch that keeps one;
    `sched.initRequest` builds the slot's arch's), and the slot's context points that arch at it through
    `arch_state.ctxForSlot`.
- `src/model_load.zig` and `src/model_load/{settings,streaming,weights,prefix_attach,cooler_lifecycle,warmup}.zig`: top-level load coordinator over a strict 4-tier acyclic DAG (locked by `model-load-leaf-import` lint) covering host-tier launch settings/refusals (`settings.zig`), streaming geometry/RAM-default/cold-load billing (`streaming.zig`), trunk/drafter/vision weight init and closure-compile seam (`weights.zig`), prefix cache attach & disk re-arm (`prefix_attach.zig`), Cooler pipelines/ledger/donor ceding (`cooler_lifecycle.zig`), and served warmup & ubench drivers (`warmup.zig`) (`src/streaming_budget.zig` holds the MLX-free host-tier streaming budget parsers, fit checks, RAM-tier defaults, and total-memory solver); `src/slot_admission.zig`: slot and memory admission, batching
  policy; `src/mtp_tick.zig`: grouped MTP tick; `src/slot_outcome.zig`: slot end, finish outcome, loop-stop reasons;
  `src/vision_queue.zig`: vision encode queue, media deferral.
- Text slots BATCH-decode on `qwen4_exp` (`configBatchesDecode`); `--max-concurrent` sizes the submit queue. A resident
  `qwen4_exp` decodes plain slots as rows of one forward (`forwardQwen4DecodeRows`, up to eight, no padding, no cap):
  each row's recurrence, attention, PLE and KV append run as the slot's solo tick runs them, and the ops that read the
  same weights for every row (hyper-connection reads, projections, routed experts, lm_head) share one pass through
  kernels whose per-row arithmetic is the single-row one, so a slot's output does not depend on who shares its tick.
  A STREAMED load and the other GDN trunks keep the padded batch, capped by PADDING WASTE (`batchedKvKeepCount`,
  `MAX_PAD_WASTE` 1.5 < 2.0); the grouped MTP verify keeps both cap functions (`groupKeepCount` lifts the cap for a group
  billed <= 4096 rows whose longest true context is >= 131072,
  [qwen4-qsa-long-context](qwen4-qsa-long-context.md#small-sparse-groups-at-long-context)).
  Resident MiMo batches plain slots as rows of one forward, capped by `batchGroupCap` (4) with no padding
  ([mimo2-arch](mimo2-arch.md#batched-decode)); resident GLM does the same through `verifyGroups`, and a
  drafting GLM slot joins as a plain row when its model has company ([glm5-arch](glm5-arch.md#concurrency)).
- **Beside a Cooler model each side's slots are a decode tick of their own** (`arch_handle.perSide`): the slots of
  models on MLX run first inside a turn of MLX's, then the Cooler's inside a turn of the engine's, each in their
  order; with no Cooler model loaded the tick is one, as before. Slot cleanup, an orphaned image array's free, the
  GPU warm tick, prefill failure/QSA-gap retry (`failPrefill`, `retryQsaHistoryGap`), terminal commits/culls
  (`postPrefillTerminalWith`, `cullDecodingWith`), and `releaseRequestState` all take the turn of the model they serve
  (`arch_handle.turnFor`, stack-reentrant) so MLX/Cooler ops never run outside their side's turn ([engine-own-forward](engine-own-forward.md#the-seam)).
<a id="the-loop"></a>
- **The inference loop is flat: cleanup, admit, then one unit of work** (`scheduler.loopUnit`), and nothing it calls
  calls back into it. A unit is a tick of the streams decoding, or one unit of one request's prefill
  (`scheduler.SlotPrefill`): one chunk of its prefix (the first with its prefix-cache lookup and restore, the
  admission pass and the plan; the last with the final span and the handover), one step of its media encode, or
  one bounded part of its restore's reads from SSD ([below](#restore-units)). So
  a slot that finished or was cancelled is culled, its KV and its hold released and its end point written, and a
  waiting request admitted, between any two chunks of another request's prefill, where they waited for the whole
  of it.
  - **Several requests prefill at once, a unit at a time.** The next unit goes to the prefill with the fewest units
    left, each unit it waited through counting one off, ties to the earliest arrival (`sched_policy.pickPrefill`): a
    short turn is not behind a long prompt, and a prefill with n units left runs after at most n units of others.
    Units are counted at the interleave width. A request its client left runs first, its connection not kept
    waiting for the streams' ticks either; then one that has not started (`scheduler.pickPrefillSlot`). A request's
    tokens do not depend on what ran between its units (the contract test `requests that arrive while a long one
    prefills`), where a load's bytes do not follow the chunk width.
  - **A request takes its memory in its first unit, and admission waits for it.** The ledger lines, the reserved rows
    and the restore are that unit's, so no request is admitted while an admitted one has not started, and the caps
    and the memory sum count a prefilling request with the decoding ones (`slot_admission.memoryAdmitCount`,
    `heldExclusive`): what its bill holds, less what is resident.
  - **Nothing of another request runs between a request's restored state and its first rows**: the prefix cache's
    record of the last restore is per model. A media request's encode steps do come between, so its `SlotPrefill`
    keeps the record and puts it back (`HotPrefixCache.setLastRestored`) before the plan or a QSA-gap retry reads it.
  - <a id="restore-units"></a>**A restore from SSD that fills the state in place reads in units of its own**
    (Hy4-Flash, DeepSeek on Sushi Cooler; [engine-prefix-cache](engine-prefix-cache.md#restore-in-parts)). The
    lookup's unit plans the restore and reads nothing; each unit after it reads `Scheduler.restore_unit_bytes`
    (`sched_policy.RESTORE_UNIT_BYTES`, 256 MiB) in pack order; the unit that reads the last part installs the state
    and goes on to the admission pass, the plan and the first chunk. The reads touch only files and the bytes the plan
    named, so the streams tick between two units as after any prefill unit, where one read held every stream for
    its whole length.
    - The model is not lent to the request between two units (`sched.restorePause`, `restoreResume`), so a tick
      binds its own requests as ever.
    - The restoring request is the next prefill picked (`pickPrefillSlot`): no other request's lookup runs inside
      its restore, and one cache holds one pending restore.
    - The request is on its ledger lines from the lookup's unit (`prefillAdmit`), and its reserved rows are its own
      seat's: no seat pass (release, trim, flush) touches a held seat.
    - A request that leaves between two units ends its restore with the state empty (`SlotPrefill.reset`).
  - **A unit that fails leaves the prefill as before its first unit** (`SlotPrefill.reset`, called by name: an
    `errdefer` does not run for an error that leaves a block as a value). The QSA-gap retry depends on it.
  - **A prefill is a resumable job** (`prefill_job.PrefillJob`): `init` takes ownership of any restored MTP/DFlash cache at
    entry (freeing unadopted handles on error or disabled mode), reserves and plans, each `step(cap)` forwards
    one chunk of the prefix and says `.more` or `.done`, `finish` forwards the final span and makes the Generator,
    any error in `step` or `finish` moves `phase` to `.failed`, and `deinit` is idempotent from any phase and frees
    what the job still holds. A step calls nobody: its owner prices the next chunk's width right
    before the step (`repriceWidth` then `confirmWiden`), once whatever ran since the last chunk (ticks, other
    prefills' rows) has allocated, and passes the cap. `prefill_job.initWithOptions` is that loop run to its end at
    the admitted width, and `scheduler.runPrefill` is one request's prefill run whole with the loop's ticks between
    its units (harnesses).
  - **A media encode is a cursor too** (`vision_queue.MediaEncode`, `EncodeRun`): a step is one image or one frame
    group of a video, inside the encode's bill phase; between two steps the thread is the loop's, and the slot's
    cancel flag stops the encode before the next step, freeing what it made. A 60-frame 1080p video is 30 steps of
    about 4 s, where it held the thread 130 s.
  - **`--prefill-decode-share S`** (default 0.25) is the fraction of wall time the streams decoding get while
    another request prefills (`sched_policy.DecodeShare`). After each prefill unit they tick once at any share, then
    until their time reaches `unit*S/(1-S)` or none is left. Values above 0.9 clamp; negative values and NaN refuse.
    A unit may leave GPU work in flight, which the first tick after it waits out: the part of that tick past two clean
    ticks is counted as the unit's, in the budget and in the two requests' `prefill_ns`/`decode_ns`, so the loop
    synchronizes nothing to split them. When a cancelled sibling prefiller preempts owed decode ticks, `loop.paid_for`
    is preserved alongside `loop.share` (and cleared only when `paid_for` itself cancels, a unit finishes `.done`, or no
    prefillers remain) so the next decode tick still attributes the active prefiller's async GPU tail. `SUSHI_PREFILL_INTERLEAVE=0` runs a prefill that started to its end
    before another, at its own width, with one tick of the streams after each (the cleanup and the admission still
    run between its units).
  - **The interleave width is fixed at load** (`ModelConfig.interleave_prefill_chunk`, `bills.fixInterleaveChunk`): a
    chunk beside a decoding request is capped at the arch's `Facts.interleave_chunk` on Sushi Cooler, never above the
    chunk the load fixed, so it is inside that chunk's bill and the served warm runs one chunk of exactly that width
    (`cooler_warm.besideChunk`). The `[prefill]` load line names it. It is one fact per arch, 2048 on Qwen, DeepSeek
    and Hy4-Flash: DeepSeek's is measured ([dsv41-arch](dsv41-arch.md#interleave-width)), Qwen's and Hy4-Flash's are
    the width they ran before it was a fact. Never sized in flight: a width the load did not run is a late pipeline
    and an unbilled shape. A prefill with no stream decoding keeps its own width.
  - **One epoch says which clock intervals are a request's own** (`Scheduler.work_epoch`, `sched_policy.EpochClock`):
    the loop moves it whenever it ran something that is no request's decode (a prefill unit, a cleanup, a cull's
    commit, a load), each tick hands it to its requests (`Generator.enterEpoch`), and a decode clock read across a
    move has no sample; the round after a move is a transition. The serial cell's clock and the round clock are
    such clocks, so no site resets one by hand, and a new clock cannot miss a reset. The planner's publish gap needs
    none: it is a `Slot.decode_ns` delta, which only the slot's own ticks move ([engine-mtp](engine-mtp.md#batched-mtp)).
- **Serial ≠ exclusive**: only a slot driving a module-owned decode state is exclusive (`slotExclusiveDecode`);
  qwen4's state is read-only shared and batches freely. The batched-decode gate reads DISPATCH, not ARMED flags
  (`slotTicksRegular` asks `specTickMode`). A batched decode guard that only runs at N=1 pins nothing:
  `tests/test_batched_equivalence.sh` runs a real two-stream arm.
- **A GLM slot owns its `glm5_forward.Request`** (`Slot.request`, handed to the forward as
  `ForwardCtx.arch_ctx.glm5.request`; a GLM forward without one is `GlmRequestMissing`), so GLM requests share a model; only a
  streamed GLM load stays exclusive. Streamed DeepSeek, Hy4-Flash, and Step-5 Cooler loads whose expert cache holds
  working-set headroom for `>= 2` rows (`arch/sched.streamedRowsCap`, budgeting `top_k + (3 * top_k * ((experts -| slots) -| top_k)) / experts`
  slots per row) batch concurrently up to `streamedRowsCap` rows; tighter streamed budgets stay exclusive. Streamed
  DeepSeek-V4.1 also stays exclusive (`serves_rows = false`) at `--max-concurrent 1` (`single_request_streamed_one_row`),
  while streamed Hy4-Flash and Step-5 keep joined plans active (`serves_requests = true`). The boot line and
  `/props batching.reason` (`ok` vs `exclusive`) say which.
- **An exclusive slot blocks admission until the inference thread releases it** (`heldExclusive`: `prefilling`,
  `decoding` and `cleanup_head`; `complete()` keeps a slot in `decoding` until its pass is out): a disconnect must not let the next
  request prefill while the slot still owns the stream (`GlmStreamRequestBusy`).
- **Normal client detach is separated from `CancelReason`**: `Scheduler.complete` checks `Slot.finished` / `Slot.error_code`
  under `out_mu`, sets `Slot.detached`, and leaves `Slot.cancelled` false and `Slot.cancelReason() == .none` when the slot
  already finished or errored. True cancellations assign `CancelReason` (`.client_cancel` on `cancel()` or unfinished
  detach, `.stop_sequence` on `cancelOnStop()`, `.shutdown` on `cancelForShutdown()`) and set `cancelled` so in-flight
  work stops promptly before `waitPassesOut` drains `Slot.in_pass`, preserving `may_continue` / `record_held` accounting in
  `slot_outcome.cleanupOutcome`.
- **A cancelled slot commits at the cull when its state is not the slot's own** (`commitsAtCull`: GLM's native request,
  DeepSeek's live record, or a `static_ledger` load), and `prefix_ops.finalizeSlotOnce` latches `Slot.prefix_committed`
  so its cleanup drain skips committing again (`commitCancelledAtCleanup`). Non-shared slots leave `prefix_committed == false`
  through the cull (`state_released` latches independently) and commit once at `cleanupSlot` before pending-disk flush and
  `static_bill.syncParked`. The cull drops the slot from `decoding` before `complete()` queues it, so the next exclusive
  request is admitted in between; a DeepSeek commit run after that would publish onto the next request's state.
- **A plain batched tick stop-checks a slot with no pipeline state** (`token_sink.checkBatchEntryStop` / internal
  `batchEntryStops`) before forwarding its pending token: a fresh DFlash2 slot whose prefill sampled EOS finishes `stop`
  with nothing published, as solo does.
- **Count a pending token once, in the decoder that consumes it.** Planner preflight uses `checkDispatchStop`
  (budget/EOS only), never the stateful pad-run check. Batch sampling does not count the next token; batch entry
  does, including a new token sampled while draining a pipeline. `tests/test_pad_run_replay.py` replays a local
  `SUSHI_PAD_REPLAY_REQUEST` fixture in warm concurrent waves; private captures are never committed.
- **A slot the inference thread drops finalizes state once there** (`finalizeSlotOnce` / `releaseNativeState`: finish,
  error, cancel — also one landing after prefill, `postPrefillTerminal` — or failed prefill), closing any active
  `SlotPrefill`, committing before `releaseRequestState` (`sched.releaseState` + `static_bill.requestEnded` /
  `syncParked`), latching `Slot.state_released`, and entering `ExecPhase.terminated` so `cleanupSlot` never
  double-releases, rather than waiting for its connection thread to call `complete()`: an errored request's reserve once
  held 11 GB.
- `src/generate.zig`: generation, `commitForcedTokens`; `src/prefill_job.zig`: resumable `PrefillJob` and `initWithOptions`/`generate`; `src/text/decode_constraints.zig`: MLX-free `Constraint`, `SchemaConstraint`, `CallForce`, `ThinkBound`; `src/mtp_policy.zig` / `src/mtp_round.zig`: MTP policy and rounds; `src/sampler.zig`: sampling;
  `src/prefill_plan.zig`: prefill chunking; `src/degenerate.zig`: `StallClock`, loop-stop tiers. `src/text/tokenize_cache.zig`: per-LoadedModel LRU of rendered+encoded prompts, a hit matched by the key's bytes, never its hash alone; `src/text/segment_cache.zig`: per-model token ids of prompt segments.

## sushibar

`sushibar` (`src/sushibar_main.zig`, `src/sushibar/`) is a separate pure-Zig binary: the Objective-C runtime and AppKit, no MLX, jinja or server module (only `default_port.zig` is shared with `server.zig`).

- **Design rule**: a small binary with no new framework, bundle or dependency; refined, light motion (short Core Animation cross-fades, skipped under Reduce motion) instead of more features; convenience first, and everything else belongs in the web UI.

- **Launch**: bad arguments and an ssh login (`SSH_CONNECTION`/`SSH_TTY`) are refused by name before anything runs; a live `~/.sushi/sushibar.pid` (verified as a `sushibar` process) prints "already running" and exits 0. The detached copy holds an `flock` on `~/.sushi/sushibar.lock` for its life (an `exec` relaunch takes it again), so two launches at the same instant leave one sushibar. Otherwise the terminal copy spawns itself with `POSIX_SPAWN_SETSID` (a session leader is the detached copy), waits for it to take the pid file, prints one line and exits 0.
- **Menu**: a header card (a custom `NSView`, `header_view.zig`; strings, rows and sparkline points come from `sushibar_logic.zig`) over system-symbol items. The card shows the icon (colour online, outline offline), `sushi <version>` in the secondary colour with ` · server X` when the running server's version differs, and only when a release waits an accent ` · X available`, a status pill (Running, Loading, Starting, Stopped, No model, Port in use, No sushi, Not answering, Key needed, Metrics off, Updating…, Connecting… until the first poll of a newly chosen port) and two lines that give the cause or the next step instead of repeating the pill: the model with `Port N · X GB in use`; "Ready to start · port N" over the last model's name (the one Load brings back); "Another program holds this port" or "sushi is not beside sushibar" (why Start is off, in an orange pill); "Holds the port, does not answer" (a sushi that does not answer; Stop is offered); "The server requires an API key"; and, with no model and no last model, an accent line "Open Models to load one" that opens the web Models page (with a last model the card reads "Ready to load · port N" over its name). The accent "X available" tail opens the release page (`/props.update.url`, else the project's latest release) and the accent pack line opens the Models page (a click closes the menu first, `header_view.zig`). When the loaded model's `/v1/models` row has `meta.pack_update`, an accent line `Pack 2.0 available (you have 1.0)` under the model name, and, while a model is loaded, GEN TOK/S (LAST GEN TOK/S when idle; GENERATION TOK/S would not fit the tile), PROMPT TOK/S and GPU columns (`gpu_utilization_pct` as the value, `gpu_clock_mhz` in the label) over a five-minute generation-speed sparkline from `/metrics.json?since=` history, drawn in the accent colour over an area that fades downward, with a dotted baseline where the server was down or sent no history, and a caption with its peak and span. A speed reads one way in the title and the card: one decimal below 100 tok/s, whole numbers from 100. It refreshes in place while the menu is open (the timer runs in the common run-loop modes), redraws only when what it shows changed, and cross-fades over 0.2 s when it does. Below it: one row of two buttons (`button_row.zig`, same look as the bottom row), Start Server / Stop Server on the left (Stop Server… when sushibar did not start it, Starting…/Stopping… while it changes, Stopping… until the signalled sushi has exited since it closes its port first, Force Stop when a Stop has not taken after 15 s) and Load / Unload on the right (see Start/Stop below), with an inert grey line under them that says why Load is off, Port N with its submenu (the port rows, a separator, the checkable Listen on LAN, another separator, and the port field; when the LAN item is on, Start binds every interface so devices on the network reach the server, a running server keeps its current bind which the note after a click says, and the card names the bind `Port N · LAN`), Dashboard, Chat, Models, Settings (⌘1-⌘4, disabled while nothing answers), Copy Pull Command while a pack update waits (a pack is hundreds of GB, so the menu never pulls it; the command is its tooltip and the title reads Copied for ten seconds after a click), a note line that carries the last update, start, exit or model-load news (fitted to `header_view.width` with an ellipsis, the full text in its tooltip, so the menu keeps its width, and cleared when hidden; news, not a problem, is dropped when the menu opens a minute or more after it was given). A finished update check replaces only the notes about updates; a server note (exited, did not start, stopped at, did not stop) stays until a server answers on its port again or Start is pressed; a failed model-load/unload note stays until a new model operation starts on that port or that port's model state resolves (loading/loaded for a failed load, unloaded for a failed unload, or offline). A note that reports a problem (a failed update or check, a server that did not start, exited with a signal or exit status, or went away: "stopped at HH:MM" for one sushibar did not start) is orange and enabled, and a click opens the Log window; other notes are grey and inert. Then one row of three rounded buttons (`button_row.zig`, a custom menu-item view): Log, Update and Quit. A button is a symbol and a label, fills lighter under the pointer (a tracking area, cross-faded in 0.12 s and out in 0.2 s) and darker while pressed (at once); a new label cross-fades in 0.18 s; a disabled button (Checking…, Up to date) keeps its fill and dims its label; a click runs its action, closing the menu first for Log, Quit and an update that asks first. Update keeps the menu open and shows the answer live: Check shows a disabled Checking… with a spinning wheel at once, then a disabled Up to date, Retry (enabled, the check failed) or, when a release waits, Update in the brand orange (`#EE5A2F`), whose click shows a disabled Updating… until the bar relaunches into the new version or the update fails (the note says why and the button is Update again). With a model loaded the click first asks (an alert naming the model and the port, with Release Notes), since the update restarts the server mid-request. A Homebrew install gets one orange Upgrade button that copies the command and says Copied for ten seconds. An answer stays for a minute across closing and reopening the menu, then Check returns (`updateState`, `updateButton` and `shownResult` in `sushibar_logic.zig`). The button follows the main-thread timer, which runs in the common run-loop modes and so during menu tracking, and a click re-renders the menu at once instead of waiting for the next tick. Quit's ⌘Q lives on a hidden "Quit sushibar" item. Quit leaves the servers sushibar started running and its tooltip says so; while the menu is open a 0.1 s timer watches the Option key, and with Option held and such a server alive (one this sushibar started, or the watched port's verified `sushibar-server-<port>.pid`) the button reads Quit & Stop, which sends each the Stop of the menu and quits (`quitButton`). The app also installs a main menu (Quit, Edit, Window) that no one sees, since an accessory app has no menu bar: it is what carries ⌘C, ⌘A, ⌘F, ⌘W in the log window and ⌘V in the Port field. The menu bar icon follows the server and its model (`iconFor`, the same reading of `/v1/models` as the pill): the outline template while no server answers, once one answers, the colour box under a fish drawn as an outline: grey with no model, orange while a model loads (from Load or the web Models page), filled once a model is ready; a model replaced by another load stays ready until it goes, and no state animates. An orange badge (a layer-backed view on the status button, not tinted) marks the icon while a server is Not answering, wants a key, holds a port another program took, or exited on its own; the icon and the badge cross-fade when they change. The title shows only what runs now: the live generation speed, `generating…` before its first rate, `prompt…` while it reads a prompt; an idle server shows the icon alone and the card keeps the last speed. Light and dark are checked with `SUSHIBAR_RENDER_HEADER=<dir>` ([envvar](envvar.md)).
- **Log**: the Log button opens one reused window (`log_view.zig`) with the watched port's server log: its last 2000 lines, then every complete line the file grows by (polled twice a second while the window is open), in a monospaced read-only text view that follows the end only while it is scrolled to the bottom. A file that shrinks or is replaced (rotation) is read again from its start under a "log restarted" line; a window past 4000 lines drops its oldest lines in place (the scroll position shifts by what was removed, a follower stays at the end, a selection below the cut stays). The window follows the watched port and remembers its frame; Copy copies the selection, or the whole log with none, and says Copied for a moment (cross-faded); Find (and ⌘F) opens the text view's own find bar, which highlights as you type; when lines arrive while the view is scrolled up an accent "New lines" capsule fades in at its lower right, and a click on it (or scrolling to the end) follows the end again; Open in Console and Reveal act on the file shown and are disabled while there is none. Lines are not coloured by level: the server's log file carries no level, and a keyword guess would colour request text. The file is `~/.sushi/logs/sushi-<port>.log` unless the listening server's own argv (read by the poll thread from `KERN_PROCARGS2`, again only when the pid changes) carries `--log-file`: a path is followed, `off`/`none` and a relative path are said in the window, since the former has no file and the latter's folder is the server's working directory, which sushibar cannot read. With no server listening, or an argv that cannot be read, the default file is the guess and a missing file's notice names it and `--log-file`.
- **Title**: polled once a second off the main thread from `/metrics.json?since=<ms>`. Live = tokens added to the `decode` rows of `sessions` (same `request_id`) over the wall time between polls; the card's last speed = `generated_tokens / decode_seconds` of the newest finished row of `requests`; a prompt read is a `prefill` row's `prefill` object (`total`, `cache`, `processed`, `time_ms`): the ready icon's fish fills green to the measured share of the work, `(processed - cache) / (total - cache)`, in 50 steps (`readingSvg`, built at launch); of several reads, one under way before a queued one, then the one with the most tokens left. Right of the icon a stacked readout in diskglance's geometry (a 7.6 pt medium caption over an 11.5 pt semibold value with monospaced digits, the bar's text colour, 2 pt past the title's edge) over a clear title of five digit spaces, so a changing number never moves the icon: `READ` over that share as a whole percent, floored (`50%`; a prompt wholly restored is `100%`; `…` until the first report; never extrapolated between reports), else `TOK/S` over the live speed (`readout`, each line at most six characters); otherwise the icon stands alone and the item narrows to it. While a reply generates the ready icon's slot blinks (lit and dim, 0.5 s each; steady under Reduce motion), and a server that reports no `prefill` object shows the ready icon; 401/403 reads "key needed", 503 "metrics off", no answer (a poll times out after 4 s) is offline. A blue dot sits on the icon's upper right while an update waits, and the status line is the item's tooltip. The icon is an outline while offline and in colour once any server answers (`icon-offline.svg`, `icon-online.svg`, embedded; swapped only on a state change). AppKit runs only on the main thread, which renders the published snapshot from a run-loop timer.
- **Start/Stop and Load/Unload**: the left button reads Start Server or Stop Server (the header and the Port item name the port). Start and Load are two actions and never run together: Start brings the server up empty and Load is off until the server answers. Start and Stop re-render the menu at once, as Load and Update do. Start runs the `sushi` beside the executable as `--serve --port N` (`--host 0.0.0.0` too while `Listen on LAN` is on; no model flags, so the saved `server.models_dir` applies) in its own session and records `~/.sushi/sushibar-server-<port>.pid` (`pid port`), one file per port; the server comes up with no model. `sushibar.json` holds a `model` (the id the watched server last listed as ready, saved whenever it changes), the last model, and a `lan` key only while `Listen on LAN` is on. The right button is Load while no model is loaded: enabled only when the watched server answers (`.up` or metrics off), no load is running and a last model is known; its tooltip names that model and a click posts `{"model":<id>,"default":true}` to `/v1/load-model` with the page's Origin, as the Models tab does (an id the server does not know, such as a pack registered by path and not under the models folder, answers 404 and the note says so). It shows a spinning Loading… while the request blocks (also while the page loads a model), the request waits up to 30 minutes, and a server stopped under it reports through its exit note, not a load error. Off, it keeps the label Load and the grey line says why: "Start the server to load a model", "Waiting for the server to answer", "The server does not answer", "The server requires an API key", "No model to load yet: pick one in Models", and "Loading <model> on port N…" (or Unloading) while an operation runs on another port than the watched one, since only one model operation runs at a time. With a model loaded the button reads Unload (tooltip names the model, says the server keeps running) and posts `{"model":<id>}` to `/v1/unload-model`, showing Unloading… meanwhile; it never stops the server. Stop while a load runs stops the process. The last model is the only one either button acts on (`modelButton` in `sushibar_logic.zig`); an id is kept up to 512 bytes (`max_model`) and a longer one is not stored cut: a note says Load cannot bring it back. A server that exits before it ever answered shows "Port N: server did not start (exit 1)" and one that answered and then exits on its own "Port N: server exited (signal 11)" in an orange note (a started server counts as having answered once the watched poll or, whatever port is watched, a probe of its port during the process scan got a reply; sushibar reaps only the pids it started and reads each wait status, and after relaunching itself takes the ones it started before back from their pid files; an exit it reaped is not reported again as a stop); a server it did not start that stops answering shows "Port N: server stopped at HH:MM", unless Stop was just pressed; it is disabled while another program holds the port (a connect succeeds and no sushi listens) and when no `sushi` sits beside sushibar. Stop on a server sushibar started sends SIGTERM to its pid at once, while that pid is still a `sushi` whose argv has `--serve --port N`. Stop on any other sushi listening on the port asks first (an NSAlert naming the port and pid), then re-scans and signals that one verified pid; only an executable named `sushi` that listens on the watched port is ever signalled. When the pid a Stop signalled still serves the port 15 s later (`stopStuck`), an orange note says "Port N: the server did not stop" and the item reads Force Stop: SIGKILL to that same pid, re-verified by the same scan, never to another. The listener scan is libproc (`proc_listpids`, `proc_pidinfo` fd list, `proc_pidfdinfo` socket info: a TCP socket with a local port and no foreign port, and the address it is bound to), no sudo and no `lsof`. Every URL and Origin sushibar builds for a port (`originOf`) uses the address of the sushi listening there, so a server on `--host 100.x.y.z` is watched at that address; a wildcard or loopback bind, and a port with no sushi listener, use 127.0.0.1 (the Start path and the port-taken check stay on loopback; a server on a non-loopback bind refuses `POST /v1/update`, so sushibar's Update reports that refusal). Quit ends sushibar alone; Quit & Stop (Option) also stops the servers it started.
- **Port**: the Port submenu lists the default port first (`server.port` of `model-settings.json`, else 12345, re-read when the menu opens; it has no remove button), then the ports the user added, then the watched port if it is none of those (label "N — model", "not running" or "not answering", a check on the watched one). A sushi on any other port is not listed, whoever started it: a port appears when the user types or picks it. Each row is a custom view (`port_row.zig`): hovering a row that can be forgotten shows an x, and a click on it (or on the row) closes the menu and then runs. An added port is one the user typed or picked; it is kept in `sushibar.json` as `{"port":N,"ports":[…]}` (at most 16, the oldest dropped first; an older file with the one key `port` still reads) and can be forgotten unless it is the default; the watched port can always be, even when `--port` or a file from before added ports named it and it was never added. Forgetting a port drops its row even while a sushi still listens there; forgetting the watched port watches the default port. It never stops a server. Rows are custom views, so the arrow keys do not step through them; the row under the pointer is highlighted in the accent colour as a system menu item is, and the default port's row carries a "Default" tag where the others show the x. The watched port is polled on its own deadline; a listed port's sushi is asked for `/v1/models` only when the submenu opens (all in parallel, 1 s timeout, never on the poll thread), so a hung sushi elsewhere cannot slow the watched poll and sushibar does not keep hitting other servers; a sushi on an unlisted port is never contacted. A listener not yet asked reads "…", one that did not answer reads "not answering", never "no model" and, last, a field (`port_field.zig`, a custom menu-item view: label, text field, Switch button). Return or Switch on a valid number (1-65535) switches the watched port and closes the menu; anything else turns the text red with a "1–65535" hint and keeps the menu open. A click inside the field makes the menu window key so it takes typing. The choice is saved in `~/.sushi/sushibar.json`; an explicit `--port` beats it, which beats the default port. A server sushibar started on another port stays tracked by its own pid file.
- **Version and update**: the menu shows `sushi <version>` of the sibling binary (`sushi --version`, at launch and after an update) and the running server's version when it differs. A check is `/props.update` of a running server (once a day, never GitHub from sushibar) or `sushi update --check` (no server; at launch, then once a day, an hour after a failure; sushi's own ETag cache applies). The automatic one follows `server.update_check` (read from `model-settings.json` at each due check) and answers from `update-check.json` while that is under a day old, so a bar launch asks GitHub only when the cache is a day old; the Check button stays a forced check. A failure is the CLI's last `update:` or `error:` line, never a log header. A server update that does not finish is reported after two minutes, and following it stops when the watched port changes; the Check button always runs the CLI. A newer release turns the Update button orange (its tooltip reads "Update to sushi X") and adds a dot after the title. With a server on the watched port the update is `POST /v1/update` (Origin the server's own `http://<host>:<port>`, as the page sends) and sushibar reads the server's version first (an answer can only be called an update against it) and follows the page's flow (health down, back up, `/props.update.current`/`error`); with none it runs `sushi update` and shows the updater's own refusal (another sushi from the install folder blocks it by pid; a running sushibar does not). A Homebrew keg or `/props.update.command` makes the button Upgrade: it copies `brew upgrade sushi` (or the server's command), and nothing is run. Whenever the sibling's `sushi --version` differs from the one sushibar launched with (re-read at each check, after an update and when the server's version changes), whatever replaced it, sushibar re-executes itself (same pid, `--port N`). sushibar keeps the path it was started by and resolves it with `realpath` at each spawn, so a Homebrew `bin/sushibar` symlink finds the current keg's `libexec/sushi` (brew's `opt/sushi/libexec` link when the keg is gone), is recognised as a brew install, and survives `brew upgrade` deleting the keg it started in; the relaunch execs the same unresolved path. Each captured command writes its own file under `~/.sushi/`.
- **Multi-monitor**: on a single monitor, or when "Displays have separate Spaces" is off, `sushibar` uses a standard `NSStatusItem` (`main_bar.zig`). When multiple displays have separate Spaces (`NSScreen.screens.count > 1 && NSScreen.screensHaveSeparateSpaces`), macOS replicates every `NSStatusItem` across all displays' menu bars; `sushibar` instead hosts the status button in a borderless non-activating `NSPanel` at `NSStatusWindowLevel` pinned strictly to `NSScreen.screens[0]` (the primary display), positioned left of existing right-side status items via `CGWindowListCopyWindowInfo` (filtering out its own PID/window) while clearing the hardware notch (`auxiliaryTopRightArea`) and hiding automatically when the menu bar hides (full-screen / auto-hide). When the main menu bar is visible yet the window scan sees no right-side layer-25 status items (e.g., macOS 27 `MenuBarAgent` compositing), `mainBarPlacement` reports `.unplaceable` and `sushibar` falls back to `NSStatusItem` rather than painting over the clock/Control Center; launching while the menu bar is hidden stays safely on `NSStatusItem` and probes once the bar becomes visible. Display hotplug and Space changes switch or reposition automatically (`SUSHIBAR_TEST_MULTIMONITOR=1` exercises the multi-monitor path on one display).
- **CPU and wakeup hygiene**: requests use a direct non-blocking POSIX HTTP/1.1 client (`http_local.zig`, no thread-pool tasks per poll, `ECONNREFUSED` skips redundant `portInUse` probes; rejects control/CR/LF header injection, conflicting `Content-Length`, oversized headers, non-hex/signed chunk sizes, and truncated chunked terminators); the process scan reads one `sysctl(KERN_PROC_UID)` snapshot into a reused buffer and filters by `p_comm` in memory before calling `proc_pidpath` or `PROC_PIDLISTFDS`; the main thread is event-driven when `SUSHIBAR_TEST_POLLS` is unset (no idle 1 Hz tick timer, `logTick` runs only while the Log window is visible, menu-interior views update only while open, and `ownServer` is cached with `kill(pid, 0)` liveness checks); colored icons are lazily rasterized once to 2x `NSBitmapImageRep`s drawn in a `CALayer` subview, with loading sweep and generating blink driven by GPU-composited `CAKeyframeAnimation` (zero app timers and zero per-frame `NSStatusBarButtonCell` / `ControlCenter` XPC updates); the stacked menu-bar readout is drawn by a lightweight custom `NSView` (`SushiBarReadoutView`) rather than `NSTextField` subviews so macOS 27 multi-monitor `NSStatusItem` replicants never enter an `_updateReplicants` ↔ Auto Layout redraw loop.
- **Polling**: the poll thread waits `pollWaitMs` between polls: 1 s while a request decodes or prefills, the menu is open, a model loads, an update runs, or for 30 s after launch, Start, Stop, a port switch or Update; 5 s while the server idles; 10 s while nothing answers. Opening the menu wakes it at once and the menu shows that answer as it lands. `/v1/models` is asked each poll until a model is ready and while one loads, else every fifth poll (`modelsDue`); the process scan runs each poll until the server answers in full (offline, silent, or a 401 whose key is in its argv) or while the menu is open, else every fifth (`scanDue`); `/props` every fifth. Each request is a new connection: the server answers every one with `Connection: close`, so a kept-alive client would buy nothing.
- **API key**: the watched server's own argv (read with the log file, again only when its pid changes) gives its key: `--api-key <key>`, or `--api-key-env <VAR>` read from the server's environment, which follows argv in `KERN_PROCARGS2` (`argsApiKey`, the last flag wins as in the server). Every request to the watched port then carries `Authorization: Bearer <key>`; no other port ever gets it, and nothing is stored. With no key found a strict server still reads Key needed.
- Text reaches AppKit whole, through `objc.nsText` (a slice to an NSString): never through a fixed C-string buffer, whose cut loses a refusal's actions and, inside a character, blanks the whole string.
- Test seams: `SUSHIBAR_TEST_POLLS`, `SUSHIBAR_TEST_ACTIONS` ([envvar](envvar.md)); they print only what the menu shows (a hidden item is not printed), the tile labels and the spoken text included; sushibar uses the web page's words (Generation speed, Prompt speed: [server-webui](server-webui.md) copy rule), so `decode`, `prefill`, `prefix cache` and `guess` never reach the menu, and a poll line carrying one fails `tests/test_sushibar.sh`. No sushibar tooltip names a metric, so none carries a technical name.
- **PROMPT TOK/S** in the card is `(prompt_tokens - cached_tokens) / prefill_seconds` of the newest finished (`ok`) request; a request served wholly from the cache (or with a non-finite/out-of-range rate) shows none. `parseMetrics` skips non-finite or out-of-range `history.samples` floats, `Tracker.observe` re-anchors its baseline on a backward wall-clock jump, and `fitNote` respects `min(max, buf.len)` even below the 3-byte ellipsis width.

## The server log

- **The file's lines are stamped, stderr's are not**: the file sink leads each line with `S.mmm `, the monotonic time
  since the process's first log file opened (`log.writeToSink`); a write of several lines is stamped line by line, a
  line written in parts once. stderr, which the tests, the tapes and sushibar's tags anchor on, is as before.
- **A request's lines end with `req=N`**, its `request_id` in `/metrics.json` and `POST /v1/slots/cancel`. The handler
  takes the id as it reads the request (`Scheduler.takeRequestId`, atomic) and hands it to `submit`; each line names
  it explicitly (`POST ...`, `prompt=`, `<drafter>=enabled`, `[queue]`, `[admission]`, `[batched] slot serial`, the
  restore and seat lines, `[cancel]` via `generation_stream.logClientCancel`, `[thought]` (continuations inherit
  their head's id), `[think-bound]`, `[loop-recover]`, `[loop-stop]`, `[stop]`, `[short-gen]`, `[spec-stats]`,
  `[engine] GPU busy`, `[ledger] request end`, `<-`). There is
  no ambient current request: one tick serves several slots. A new per-request line takes the id the same way.
- `/v1/responses` logs the chat surface's lines: `prompt=N tokens, max_gen, ctx` and `<- N+M tokens [streamed]
  [prefill, decode] [finish]`.
- The load's `[suppress]` line counts the masked flagged specials against the flagged specials, and apart the ids only
  the template frames with or a media path places.
- `[disk-cache] wrote held restore point eN@P (X MB) as it left RAM` and the flush's `wrote N held restore points`
  sum carry every held point's bytes once, so the lines add up to `prefix_cache_writes`.
- An empty `Sequence` normalizer in `tokenizer.json` changes no text: the load names no unapplied normalizer for it.

## Threads

- Detach every per-connection `std.Thread` immediately; on teardown drain conn threads before `scheduler.deinit`.
- **Downloads run on `downloads.zig`'s own detached thread**, one pack at a time, spawning `curl` per file (on Darwin
  `std.process.spawn` is `posix_spawn`, so the resident engine is never forked); the catalog builds on another detached
  thread. Neither touches MLX. `stopServing` SIGTERMs a running curl and refuses new starts (`downloads.stop`); the partial stays to resume. `serve` opens the downloads at its boot (`downloads.start`), so a second serve in one process (the test binary) takes them again. A detached thread cannot be joined, so each of the two reaches the registry only through `RegistryUse` (the pack's registration after a pull, the catalog refresh's folder list): `downloads.stop` closes that gate and `stopServing` waits for `downloads.registryBusy` beside the connection threads, ending without the teardown when it stays set. The lint rule `detached-global-read` names a read of `server_state.global_registry`/`global_scheduler` in a file that detaches a thread.
- Sleep inhibition follows the inference-thread wait.
- **The inference loop re-arms a declined SSD tier between requests** (`rearmDeclinedTiers`): once a minute while a
  ready model's tier is declined (the idle wait is then timed instead of unbounded), and at once when
  `POST /v1/settings` saves `prefix_cache_disk_gb` or `ssd_budget_gb` (`Scheduler.requestDiskRearm`). It runs on this thread because the
  attach builds MLX-adjacent state; it skips a model a request holds. Detail:
  [engine-prefix-cache](engine-prefix-cache.md#defaults).
- **The first GPU submission after about a second of idle waits 0.6-1.0 s before any work runs** (M5 Max, MiMo
  2.3bpw, ~90 GB resident, measured on e2d5be76; even a one-element op pays it, and a tick every 2 s does not prevent
  it; [perf-baselines](mimo2-perf.md#mimo-ttft-idle)). For `--gpu-warm-secs` (default 60, 0 = off) after its
  last prefill or decode tick, and after a model load, the parked inference thread runs one synced element-op every 500 ms (`gpuWarmTick`),
  never while work is queued; an unload closes the window. Output is unchanged. Without the window after a load a DeepSeek
  pack's wired pages fell away while the server sat idle (~197 GB on 2.7bpw on the M5 Ultra), and the first 4k code
  prompt read 1,086 tok/s against 2,779 with it (1.75bpw 1,419 against 2,764; zero physical reads in both). Under a Sushi Cooler load the tick
  passes the engine's queue alone ([engine-own-forward](engine-own-forward.md)).
- **Grouped switch banks** keep transient sources outside shared slabs and skip pinning them. On Cooler,
  `loadSwitchMlpBankIndexed` (Qwen3.8-Flash-Next and MiMo-V2.6-Flash) releases each group after copying it.
  The Step-5 (`step5`) and Hy4-Flash (`hy4flash`) loaders release sources per layer. The combined bank defers
  pinning to one worker. Every fourth layer commits residency changes and requests a pin scan. Load settlement
  joins the worker and pins remaining regions.
- **Idle wired pinning (`--wired auto|on|off`, default `auto`, #790)**: macOS's IOGPU wired collector drops idle Metal residency sets within seconds after `--gpu-warm-secs` ends, exposing large resident models (~190 GB) to the VM compressor under background memory demand. `wired_pin.zig` pins owned weight regions (`MappedRegion`), owned expert slabs (`PageSlab`), and Cooler static arenas via POSIX `mlock(2)` on macOS (zero idle CPU/GPU wakeups; unlocked immediately on borrow, unload, or exit via `munlock(2)`). In `auto` mode an `EAGAIN`/`ENOMEM` from `vm.user_wire_limit`/`vm.global_user_wire_limit` retries after load-time temp weights drop and degrades with a warning naming the `sysctl` command; `--wired on` fails the load instead; `--wired off` disables pinning and MLX's wired limit.
- `Slot.deinit` runs on conn threads: it stores marks, the inference thread frees.
- **A `submit` that fails after its slot is built hands the slot to the inference thread** (`Scheduler.abandoned`, an
  intrusive list, so the handoff cannot fail for memory): its vision array is freed there, never on the conn thread.
- **A model load or unload runs only once `cleanup_head == null && abandoned == null`**: a queued slot's generator points into its
  model's transformer, and the inference thread drains 16 cleanup entries per pass (`complete()` appends to the
  intrusive FIFO `cleanup_head`/`cleanup_tail` list with zero allocation, so handoff never frees MLX state off-thread).
- **A slot's error is latched with a static name when the name cannot be copied** (`Slot.latchErrorLocked`):
  `error_code != null` is the terminal predicate for the consumers and the cull, so it must never be lost.
- **A decode tick's failure fails the unit that raised it, not the tick** (`scheduler.tickUnit`): a row, a joined
  group, a planner's round; the tick goes on to its next unit, and the error is settled at the unit.
- **Every slot failure logs `[slot] request <id> failed (<state>): <name>` once, at the latch** (`Slot.latchErrorLocked`, the one
  site every `markError` reaches); the client's "generation failed" 500 hides the name, so grep `[slot]` first.
- A `submit` that fails before a slot exists (`ModelNotReady`, `GlmKvQuantUnsupported`, `Slot.init`) parks the request's
  `vision_embeddings` in `Scheduler.orphan_vision` (fixed size, no allocation); the inference thread frees it.
- A handler frees no embeddings array itself: a request refused after its media was encoded (`PreparedMedia.deinit`, the
  sub-handlers' early returns) parks it through `Scheduler.orphanVision` in the same `orphan_vision` list.
- A request's sampling state (`think_bound`, `constraint`) lives in its handler's frame: `complete` waits out any
  inference pass holding the slot (`Slot.in_pass`, taken under `queue_mu` across decode ticks, `endPrefillPass`, and `cullDecodingWith`, woken via `pass_cond`) before the handler may free it.
  Guard: `tests/test_cancel_mid_tick.sh`.
- **A request the admission tick holds (single-flight arch, memory) logs `[queue] waiting behind N request(s); running: P+G of
  max M tokens (~S s at R tok/s)` once, and `[queue] started after X s` when it starts**; the ETA is the running request's
  remaining max, an upper bound. Visibility only: no priority, preemption or queue limit.
- **A turn that finishes `stop` on an EOS, a `tool_choice: "none"` call opener, or a pad run logs `[stop] reason=eos|tool-choice-none|pad-run token=<id> "<text>" after=<id> "<text>"
  completion=<n> path=serial|spec|batch`; a request's own stop sequence logs `[stop] reason=stop-seq match="..."`** (grep
  `[stop]`). The EOS is never pushed or counted, so `Generator.stop_token` (read through `Slot.stopToken`, set where
  the stop is decided) is the only record of it; a length finish or a disconnect logs nothing.
- **A slot whose prefill runs is in `Scheduler.prefilling`**, neither `pending` nor `decoding`, so a SIGTERM's
  `beginShutdown` stops it at the next chunk; it ran a MiMo 512k prefill on past 120 s until SIGKILL.
- **A shutdown is a gate, not a sweep**: `beginShutdown` sets `draining` under `queue_mu` in the same hold that cancels
  the slots, so a submit (one waiting for room too), a cold load, an image encode, an unload and a cache job after it
  are refused with `error.Shutdown`, and queued loads and encodes fail then, not at `deinit`; `arch_serve.uninstall` runs only after `stopServing` and `scheduler.deinit` finish; with a connection thread
  still alive past the drain bound `serve` skips the teardown (`scheduler.deinit`, `arch_serve.uninstall`, response store) that would free what it holds and returns
  `error.ConnectionsOutliveShutdown` (the CLI exits 1 on it before its own defers free anything). Every wait a connection
  thread can hold wakes on the shutdown: a send to a full socket (`SocketWriter.sendWithin`), and `close` skips the flush
  after a failed write; the registry's wait for a model's last user; queued unloads and cache clears; the vision orphan
  queue; the post-unload wire wait. `stopServing` joins an embedded client before it drains, and judges the drain from
  the counts its loop read.
- **A shutdown ends every read of a client's bytes**: `Conn.awaitReadable` is the one read wait, reads the flag first
  and polls the socket alongside the shutdown self-pipe (`wake_fd`, blocking until readable, deadline, or shutdown with
  no periodic wakeups; falling back to 100 ms slices only without a wake pipe), so an idle connection closes, a
  WebSocket between turns gets its 1001 close and a client that keeps bytes arriving is cut off at once; `acceptLoop`
  and `Conn.close` block on the same self-pipe, and `idleEvictLoop` waits on `ModelRegistry.state_cond` (parking at 0
  wakeups/s when no idle `.ready` model exists). A request whose line arrived gets the shutdown error (`Conn.readArrived`
  takes what is already there, bounded); only a request in flight holds the drain.
- **`Conn.read(buf, limit_ms)` (`src/http_conn.zig`) is the one read of a connection**: it waits first (`error.ReadStalled` past the limit,
  `error.Shutdown`), returns the bytes the reader holds alone and reads the socket only after it was seen readable,
  since a `readVec` past the held bytes blocks in the socket with no limit and no shutdown poll (a chunked upload sent
  whole got no answer); lint `conn-read-unbounded` keeps the reader and `takeReadable` inside it.
- **Every byte a decoder takes counts toward a cap**: one `ByteBudget` (`src/byte_budget.zig`) for `ChunkDecoder` (`src/http_conn.zig`) and the WebSocket reader
  charges decoded payload against the cap (a message of exactly the cap is read, in pieces of any size: a piece's own
  minimal size line and CRLFs, or frame head, ride free with its bytes) and framing that carries nothing (chunk
  extensions and padding, the last chunk and trailers, empty fragments) against a fixed 8 KiB allowance, refused by
  name (413; WebSocket 1009); a chunked body takes a CR only right before its LF.
- **The gate shuts when the shutdown is asked, not when it begins**: `refusingLocked` reads
  `server_state.shutdown_requested` too, since `beginShutdown` runs only when the accept loop next sees the flag (up to
  1 s later); a pending slot is neither admitted nor counted as work then, so the loop parks instead of spinning.
- **A shutdown ends every wait on a model's state**: `requestShutdown` (`stopServing` runs it too) calls
  `ModelRegistry.beginShutdown`, so `waitStateChangeLocked` (the one wait on a `loading`/`evicting` entry) and an
  unload's drain return `error.Shutdown`; a request behind an unload otherwise hung the shutdown to exit 1.
- **Every route asked after a shutdown answers the shutdown error**: `Scheduler.ensureLoaded`/`ensureLoadedFresh`
  and `unloadModelIfIdle` return `error.Shutdown` at their entry once one is asked, and on a model held or loaded as
  it came, for a resident model too; a load never stores a failure during a shutdown, and every route that holds or loads a model
  (generation, Responses WebSocket turns, `/v1/load-model`) answers through one map, `server.sendModelRefusal`.
- **A load's answer is its own outcome, returned, never left on the thread**: `ensureLoaded` fills the caller's
  `LoadReport` (the error, a check's text, a memory refusal's context, or the stored failure's name a fast answer was
  refused with, copied in the same registry hold) and the answer reads it; no answer reads the registry back.
- **A load or unload the inference thread never took undoes its marks**: a load's `LoadAttempt.end` returns its claimed
  entry and its `evicting` victims on every way out (a refusal at the queue, a shutdown), and an unload refused at the
  queue sets its model back to `ready`, or a request waiting on them waits forever.
- **A shutdown drain is an ERROR, never a finish reason**: `beginShutdown` marks `Slot.shutdown_cancelled`, so the
  reader gets `.err` (`error.ServerShutdown`, 503 "Server is shutting down") instead of `.done`, whose default
  `finish_reason` is `length` (a queued request logged `0+0 tokens [length]`).
- **One shutdown refusal, one type**: every path that refuses for a shutdown (a request the drain ended, an unload, a
  load, a download, a cache job) sends `http.shutting_down_type` with `http.shutting_down_message`.

## Request ownership and media

- **`messages.deinit(allocator)` frees the Message array and NOTHING it points at**: request media is owned by ONE
  `request_media.RequestMedia`; `Message` BORROWS. Ownership by PROVENANCE (`{slice, owned}` returns), never
  free-unless-equals-literal.
- **A media placeholder id occurs in ordinary TEXT**, so a media boundary is gated on the request CARRYING media
  (`firstMediaPlaceholder(has_media)`); media on a tower-less load is refused by NAME (`mediaRejectReason`; a streamed load that left the tower off by default names `--vision`).
- **Every message's media is decoded and placed where it was sent**: user parts, OpenAI `tool` messages, Anthropic
  `tool_result` blocks, Responses `input_image` (tool outputs too). The wire walk (`readOpenAiMessages`,
  `readAnthropicMessages`, `responses.parseInput`) records each part's offset in the joined text
  (`Message.media_parts`); the serializer hands the template a typed part list, so the TEMPLATE renders each
  placeholder; `prepareRequestMedia` expands every pad to its block's rows and keys each block for the prefix cache.
  The engine never inserts pads itself: a rendered prompt whose placeholder count differs from its blocks (fewer, or a
  stray id typed in text or carried by an earlier turn) is a named 400 before any row is spliced, so the splice's row
  count always equals the encoded rows.
  DeepSeek-V4.1's template reads `content` as a string, so `ChatConfig.image_placeholder` renders each image's atom at
  its offset instead, and `placeMedia` expands it to the image's whole span (`dsv41_vision.spanRows`: aligner rows,
  newlines, start and end), not a merged-grid count.
- **The tower runs after the prefix restore, on the inference thread** (`vision_queue.MediaEncode`, `DeferredMedia`):
  a leading block whose every placeholder row sits inside the restored prefix is not encoded (its KV is restored),
  the encode and its bill (`visionEncodeBill`) cover the blocks after it, and a block the restore cuts through is
  encoded whole. The slot's splice offset is the placeholder rows in the prefix less the rows skipped.
- **A patch-grid image is held as its file, never as f32 patches**: the connection thread base64-decodes the payload,
  reads the size from the JPEG/PNG/GIF/BMP/WebP header and plans the grid with the processor's resize rule (`planImage`), so
  the prompt places its rows and the request keeps the compressed bytes (`ImageData.undecoded`); a 1080p screenshot is
  19.8 MB of patches on DeepSeek-V4.1. The media key is unchanged, a hash of the decoded pixels: `keyMedia` decodes
  `decode_workers` (8) images at a time on that many threads (`ImageDecodeWindow`), feeds each to the chain and frees
  it, so keying holds at most 8 decoded images, and a file that will not decode is a 400 naming its place there.
  `MediaEncode` decodes again, only the images it encodes, through the same window, freeing each after
  its tower call; an image its restored prefix holds is decoded once, for its key. Qwen, MiMo and GLM take the same
  path; Gemma's fixed square and `x-mlx-pixels` decode on the connection thread. The `Multimodal: encoded N of M` line gives decode and
  encode ms (a failed encode logs `Multimodal: the encode of ... failed after N ms` instead), and the encode counts in
  the request's prefill time; the loop's ticks between its steps do not.
- **Media refusals are named**: an undecodable image is a 400 naming `messages[i]`/`input[i]` and the reason
  (`imageRejectReason`), an `input_audio` part a 400 unless the model encodes audio (`RequestMedia.accepts_audio`),
  more than `chat.MAX_REQUEST_IMAGES` (1024) a 400 with both counts, a prompt the media pushes past the context a 400
  naming the media's tokens, an encode that does not fit a 400 (`request_media.towerFitFault`), a failed encode a 500
  (`MediaFault`); both of the last two are raised after the restore as the slot's `MediaRefused`; never a text-only answer.
  An encode that MLX or the engine refused memory is the 503 a forward gets (`TransientCapExceeded`, or the memory
  503). Every failed encode takes the MLX error it raised (`mlx.settledErrorName`), so the next request starts clean.
- **Media is an arch seam** ([engine-arch-seam](engine-arch-seam.md)): `src/request_media.zig` (request shape, placement,
  keys, decode driver) and `src/vision.zig` (the resident tower) name no arch; `src/arch/media.zig` dispatches to each
  arch's `src/<arch>/<arch>_media.zig`. An arch's `media` declares its processor (`mode`, `claims`, `preproc`, `resize` +
  `normalizeChw`, or `planImage` + `decodeImage` when it decodes on its own), its `Tower`, `scratchBytes`, and optionally
  `maxImagePatches`, `imageRows`, `expandVideo`, `videoResize`, `mropePositions`. A config reaches the arch
  whose `claims` holds, a `VisionPreproc.mode` the arch that declares it; the media key is arch-neutral (a hash of the
  decoded pixels and the tower's bf16 or requantized form), so it stays in `request_media`.
- Media INPUT code: `src/vision_common.zig` (shared preprocessing), `src/mrope.zig` and each arch's tower:
  `src/qwen4/qwen_vision.zig` / `src/mimo2/mimo_vision.zig` / `src/glm5/glm5_vision.zig` (Qwen3-VL
  image/video tower, M-RoPE positions over every block; MiMo-ViT images, [mimo2-arch](mimo2-arch.md#vision));
  `src/dsv41/dsv41_vision.zig` (DeepSeek-V4.1 images, [dsv41-arch](dsv41-arch.md#image-input));
  `src/hy4flash/hy4_vision.zig` and `src/hy4flash/hy4_media.zig` (Hy4-Flash vision tower, merger, and processor);
  `stb_image` (JPEG, PNG, GIF first frame, BMP) + libwebp decode image input; `lib/stb_image_impl.c` names the formats compiled in.

<a id="machine-state"></a>
## Machine state

The engine runs on the user's machine and reads no more of it than the job needs:
- aggregate readings only: system memory and CPU percent for `/metrics` and the status bar, wired bytes to wait out a
  Metal free (`status.zig`);
- its own I/O timings (expert fills);
- its own open descriptors, grouped by directory or kind, only when they run out (`fd_limits.takeCensus`);
- other processes only to protect its own files, and only by path: `sushi update` refuses while a sushi binary runs from
  the install dir, `sushi repack` while any process holds a shard open.

A reading reaches the user only as a visible log or status line ("machine under heavy load" at most). The engine
never names another program, never reads temperatures or per-process load, and never writes a reading to a file of
its own. `sushi bench` and `sushi-ubench` are the exception: box-measurement tools the user starts, they read fans,
power, temperature and GPU jobs and print them in their report.

## Config reading

- `generation_config.json` `eos_token_id` is part of the stop set (additive). Read `text_config` FIRST, then root,
  PER FIELD. A config field HF allows in two SHAPES must be read as both (`chat_template` string OR list); `.string`
  on unchecked `std.json.Value` panics.
- One fact has one reader: the chat config takes the model type `parseConfig` read, never a second read of
  config.json with its own limits (a 4 MiB cap once served a DeepSeek pack its unpinned template).
- A pack file of valid JSON but the wrong shape (`[]` for `tokenizer_config.json`) is a named load error, and the
  settings page skips that row: check each tag before the read (lint `json-unchecked-shape`; it sees `.?.tag` and
  `parsed.value.tag`, and a value checked where it is built goes in the allowlist with that reason).
- When an arch's reference IGNORES a config field, that field is not the truth.
- A reference probe with SYNTHETIC dtypes proves the reference's SEMANTICS, not the checkpoint; parity fixtures for
  deep stacks are dumped fp32 on CPU.
