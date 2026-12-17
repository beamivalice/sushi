# Launch flags

A flag exists for a setting a user picks: a real tradeoff (`--kv-quant 4` for context at some quality cost, `--expert-pick-tolerance` for speed against exactness) or a fit to their own machine (`--mtp-min-depth` / `--mtp-max-depth` per Apple chip, `--qwen-gdn 16` for memory, memory and context limits). Operator settings qualify too: ports, API key, paths, logging. A flag that offers no real choice is bloat: a developer A/B switch, a kill switch for an adopted default, a rejected or never-measured experiment, a flag that does nothing, two flags that set the same thing, a flag whose every useful value is the default. A test that needs to force an arm gets a test seam or a temporary env knob ([envvar](envvar.md)), not a flag.

Precedence: an explicit flag outranks `model-settings.json`, which outranks the default ([server-lifecycle](server-lifecycle.md#settings)). A flag that mirrors a settings key adds the precedence and nothing else; that is not bloat by itself.

The map is the code's: every argument the parsers accept, at `main` 488b7573 less the flags listed under [Removed](#removed) (the parse-site line numbers below are 488b7573's). `main.zig` is the one parser for `run`, `serve` and the bare `sushi [options]` form, dispatching `arch_flags.parseOption` (`arch/flags.zig`): `shared_options` in `arch/flags.zig` declares `--drop-expert`, `--prefill-chunk-max` and `--prefill-chunk-min` (the chunk bounds apply to all 6 registered architectures: 5 shipped plus experimental Step-5); `cooler.opt_out` in `dsv41/arch.zig` and `qwen4/arch.zig` generates `--ds41-mlx-engine` and `--qwen-mlx-engine` via `coolerOffOption` in `arch/flags.zig` (legacy MLX opt-out flags kept through 1.9 before Sushi 2.0 removes MLX, with help text in `dsv41_flags.zig` / `qwen4_flags.zig`); `qwen4_flags.zig` (`options`) declares the Qwen-only flags `--mtp-head-kv-quant` and `--qwen-gdn`; `--help` is assembled in `help.zig`. `repack` is parsed as a top-level subcommand in `main.zig` → `repack.cmdRepack` → `repack_stamp.parseArgs` (not via `<arch>_flags.zig` / `arch/flags.zig`), `memory-bill` is parsed in `main.zig` → `memory_bill.cmdMemoryBill` → `memory_bill.parseArgs` (MLX-free, never wakes Metal), and `launch`, `update`, `kld`, and `bench` parse their own. Conversion moved to the standalone zero-MLX `bento` binary (`src/bento_main.zig` → `src/encoder/cli.zig`). `list` takes `--hf-cache` and `--include-fixtures` (plus `--help`/`-h`) and rejects extra arguments; `pull` takes only `<model>` (plus `--help`/`-h`) and rejects extra arguments.

**Reading the columns.** *default → effect* ends with the parse site. *who* is `user` (a tradeoff), `machine` (fits a Mac), `operator` (port, auth, paths, logging), `dev` (A/B, debug, bench), `test` (only a test needs it), `dead` (no effect left). *documented* names `help` (`sushi --help` or the subcommand's), `usage` (`docs/usage.md`), `README`, the topic docs, and how many `tests/` scripts pass it (`scripts/` counted apart); *hidden* means parsed but absent from `--help`. *recommendation* starts with `keep`, `cut`, `merge` (names the target) or `owner call` (the evidence that decides it is under [Owner calls](#owner-calls)).

**Summary.** 157 rows: 63 shared by `run`, `serve` and the bare form, 94 in `list`, `run`, `launch`, `update`, `repack`, `kld`, `bench`, and the standalone `bento` converter. By who: user 35, operator 42, machine 23, dev 57, dead 0. By recommendation: keep 149, cut 3, deprecated 2, owner call 3. Among the 63 shared rows: keep 57, cut 3, deprecated 1, owner call 2.

## Serving, network and auth

| flag | default → effect | who | documented | recommendation |
|---|---|---|---|---|
| `--serve` | off → HTTP server mode; the headless `--serve --model-dir` form is what the app launches (main.zig:413) | operator | help, server-lifecycle; 123 tests | keep: the app depends on it; overlaps the `serve` subcommand only in spelling |
| `--host` | `127.0.0.1` → bind address, `0.0.0.0` opens the LAN (main.zig:410) | operator | help, server-lifecycle; 52 tests | keep |
| `--port` | `12345`, or `server.port` of `model-settings.json` → bind port, 1..65535 (main.zig:404); pins that key, reported locked | operator | help, server-lifecycle; 139 tests | keep |
| `--api-key` | none → required on every request, loopback exempt; an empty value exits with an error (main.zig:504) | operator | help, server-http-apis; 2 tests | keep |
| `--api-key-strict` | off → also require the key from loopback (main.zig:512) | operator | help; 1 test | keep: embedders on shared machines |
| `--api-key-env` | none → read the key from a named env var so argv does not carry it; an unset or empty variable exits with an error before anything loads (main.zig:514) | operator | help, envvar; 0 tests | keep: the only way to keep the key out of the process table |
| `--no-metrics` | off → turns off Prometheus `/metrics` and `/metrics.json`, which are ON by default; `POST /metrics/enable` turns them back on at runtime (main.zig:502) | operator | help, server-http-apis, usage | keep |
| `--metrics` | accepted and does nothing (metrics are on by default); kept so existing launch lines still start (main.zig:500) | operator | help | keep as a no-op alias; cut at the next major version |
| `--max-concurrent` | unset → every model's `max_concurrent`: the requests of that model that run at once (the next waits in the queue), and the conversations its RAM prefix cache keeps; unset, the model's key, else the settings file's `server.max_concurrent`, else 1; given, it pins both keys; a value above a model's own batch width (`arch_sched.rowCap`) is held to it with a load line, and a model that owns its decode state serves one at a time whatever the value; outranks the `max_concurrent` settings key (main.zig:629) | user | help, usage, server-lifecycle | keep |
| `--timeout` | `300` → stall timeout in seconds, 0 = none (main.zig:477) | operator | help, server-http-apis; 1 test | keep |
| `--no-prevent-sleep` | off → allow idle sleep during inference (main.zig:486) | operator | help; 1 test | keep |
| `--gpu-warm-secs` | `60` → keep the GPU awake this long after a request (main.zig:668) | machine | help, server-lifecycle; 0 tests | keep: a power-against-latency choice |
| `--no-tool-autocorrect` | off → stop coercing tool-call arguments to the schema's types; a tag dialect's values then ship as strings (main.zig:492) | dev | help, server-tool-calling; 0 tests | cut: kill switch of an adopted default, no test, no measurement |
| `--no-update-check` | off → never ask GitHub for a newer release or Hugging Face for a pack revision; pins the settings keys `server.update_check` and `server.pack_update_check` off, reported locked (main.zig:570) | operator | help, server-lifecycle; 3 tests | keep |
| `--no-continue-after-thought` | off → a reply that ends its turn with only its thinking (no answer, no tool call) is returned as it is, not continued once after its closed think block; settings twin `server.continue_after_thought` (Settings › Replies, on by default), the flag pins it off, locked (main.zig:490) | operator | help, server-tool-calling; settings api and served tests | keep: owner's switch for 1.7.2 |

## Model, memory and context

| flag | default → effect | who | documented | recommendation |
|---|---|---|---|---|
| `--model` | `~/.sushi/models` default → model directory (main.zig:401) | operator | help, usage; 135 tests | keep |
| `--model-dir` | none → repeatable discovery root, up to 8 (main.zig:633) | operator | help, server-lifecycle; 27 tests | keep; the settings-file key `server.models_dir` is the default folder when no flag is given (a flag outranks it) |
| `--fast-model` | unset → optional model ID for background tasks such as agent context compaction; unset defaults to the active primary loaded model; if unloaded, only autoloads when headroom fits beside loaded models without evicting the primary model, otherwise falls back silently (`cli_flags.zig`); settings twin `server.board.fast_model` (Board Settings pane), the flag pins it locked | operator | help, `/props`, `/v1/settings`; unit tests | keep |
| `--mcp-legacy-tools` | off → advertise the legacy 14-tool MCP list (`board_*`, `agent_*`, `list_models`, `server_status`, `chat`) in `tools/list` instead of the default lean 2-tool (`board` + `fleet`) surface; legacy tool names remain callable on `tools/call` either way (`cli_flags.zig`, `mcp/stdio.zig`) | operator | help; unit tests | keep |
| `--hf-cache` | off → also discover models read-only from the Hugging Face Hub cache (`$HF_HUB_CACHE`, `$HF_HOME/hub`, `$XDG_CACHE_HOME/huggingface/hub`, or `~/.cache/huggingface/hub`) in `sushi serve`, `sushi run`, and `sushi list` (main.zig:572) | operator | help, usage, server-lifecycle, server-webui; unit tests | keep; persisted by `server.hf_cache` in `model-settings.json` (WebUI Settings and Models); flag locks it on |
| `--max-resident-models` | `3` → cap on loaded models, at least 1 (main.zig:650) | machine | help; 5 tests | keep |
| `--max-resident-mem` | `auto` = 80% of the wired limit → cap on summed resident bytes; `auto` wherever it stands means auto, `0` lifts the cap (main.zig:655) | machine | help, server-lifecycle; 0 tests | keep |
| `--idle-evict-secs` | off (`0` also means off) → unload a model idle this long (main.zig:674) | machine | help; 1 test | keep |
| `--ctx-size` | model max → context length; `0` is the same as leaving it out, the model's default (DeepSeek-V4.1: 1,000,000 when the bill admits it); a value above the model's window, under its `yarn_factor` and `--config-overrides`, is refused by name at load; also `ctx_size` in settings (main.zig:461) | machine | help, usage, README; 40 tests | keep |
| `--config-overrides` | none → JSON deep-merged into every model's `config.json`, e.g. YaRN extension (main.zig:464) | user | help; 0 tests | keep: the context-extension lever; add a test |
| `--vision-bf16` | off: a bf16 tower is requantized to affine 8-bit at load; set keeps it as stored, billed as stored (DeepSeek-V4.1 +0.47 GB, Qwen +0.30 GB) → users who want the stored tower's exact image quality; no effect with `--no-vision` or on a tower not stored bf16 (GLM); no settings key (main.zig:484) | machine | help; 4 tests | keep |
| `--vision` / `--no-vision` | tower loads on a resident model and on DeepSeek-V4.1, Hy4-Flash and Step-5 (`vision_on_streamed = true`), not on any other streamed one → force it on or save its memory; also `vision` in settings (main.zig:480) | machine | help, README, topic docs; 17 tests | keep |
| `--skip-mem-preflight` | off → bypass the free-RAM check before a load (main.zig:488); settings twin `server.skip_mem_preflight` (Settings › Memory), the flag pins it on, locked | machine | help, engine-memory-admission, server-lifecycle, qwen4-perf; unit tests | keep: the refusal text names it; the M2 Max runs need it |
| `--wired` | `auto` → keep loaded model weights, expert slabs, and static Cooler arenas pinned in wired RAM via `mlock(2)` on macOS so macOS's IOGPU wired collector cannot drop idle weights into the VM compressor (`auto`: pin best-effort and warn with `sysctl` limits if `vm.user_wire_limit` caps it; `on`: require pinning and fail load on `mlock` failure; `off`: disable `mlock` pinning and MLX wired limit); also accepted by `sushi kld` (`wired_pin.zig`, `cli_flags.zig`, `kld.zig`) | machine | help, server-lifecycle; unit tests | keep |
| `--wired-margin-gib` | `0` (auto: GPU floor + 512 MiB slack) → optional extra headroom under `iogpu.wired_limit_mb`, 0..32 (main.zig:608); settings twin `server.wired_margin_gib` (Settings › GPU memory), the flag outranks it, locked | machine | help, engine-memory-admission; unit tests | keep |
| `--memory-budget-gb` | none → total RAM budget (GiB, up to 1 decimal digit, `0.1..512.0`, e.g. `46` or `45.5`) for streaming experts from SSD: deducts the planned serving/KV/vision/warm overhead so resident weights + expert cache + streaming scratch + serving all fit inside `B` (zero gap between planner and preflight; stops at the resident cap when the whole pack + serving fits). Mutually exclusive with `--ssd-budget-gb`. Also `memory_budget_gb` in settings (main.zig:687) | machine | help, README, engine-expert-streaming, usage-streaming | keep (canonical streaming budget flag) |
| `--ssd-budget-gb` | [deprecated; removed in Sushi 2.0 — use `--memory-budget-gb`] none → weights-only SSD streaming budget (integers `1..512`): trunk, MTP head, vision tower and the routed experts with their stream buffers; the KV cache, prefill and the static bill's arena sit beside it. Emits a yellow deprecation warning on TTY stderr (plain text on non-TTY/log file). Mutually exclusive with `--memory-budget-gb`. (DeepSeek-V4.1 with no flag or setting: 80 on a 96 GB Mac, 96 on 128 GB (108 with `iogpu.wired_limit_mb` at 120000 or more), fully resident where memory holds it on 48, 64, 192, 256 and 512 GB, stepped down to the Mac's limits; any other RAM size requires it); also `ssd_budget_gb` in settings (main.zig:693) | machine | help, README, engine-expert-streaming; 9 tests | deprecated in 1.x; remove in Sushi 2.0 |
| `--engram-cache-rows` | `auto`, `off` / `0`, `256K`, `512K`, `1M`, `2M`, `4M`, `8M`, `16M` per table. Auto uses 1M on DeepSeek and Hy4 (off below 48 GiB on Hy4). Qwen PLE follows available RAM | machine | [usage](usage.md#engram-settings), launch, kld, memory-bill | keep |
| `--engram-resident-scales` | `auto`, `on` or `off` for DeepSeek e8m0 scales (Auto reads from SSD) | machine | [memory](dsv41-memory.md#engram-host-ram), launch, kld, memory-bill | keep |
| `--ssd-prefetch` | `0` (off) → the percent (0..100) of this Mac's maximum SSD read rate, measured at load, that a streamed DeepSeek-V4.1, Hy4-Flash or Step-5 (`bf16_split` / `exl3_k4`, `ExpertStreamTraits.prefetch = true`) load's expert reads (the misses a route waits for and the prefetch's together) may use; `0` = no prefetch (no probe, thread or pool); also `ssd_prefetch` in settings, ignored with a log line on other archs; every arch with `prefetch = false` refuses the flag at load (`archFlagRefusal`) ([dsv41-arch](dsv41-arch.md#stq), [hy4-flash-arch](hy4-flash-arch.md), [step5-arch](step5-arch.md)) (main.zig:699) | machine | help, usage, dsv41-arch, hy4-flash-arch, step5-arch, engine-expert-streaming; 6 tests, 1 script | keep: owner call; off by default, 65 is the tuned cap on a fast SSD (50–70 on M1 Max Hy4 STQ) |
| `--expert-pick-tolerance` | `0` exact → swap a missed streamed expert for a cached one within n, 0..0.6 (main.zig:614); engages on rate-grouped layers too (DeepSeek STQ, any group's pool); does nothing on streamed GLM | user | help, README, engine-expert-streaming; 2 tests | keep: a measured speed-for-exactness tradeoff |
| `--expert-cache-bias` | `off` exact → accepts a calibrated cross-model preset (`off`, `low`, `medium`, `high`, `max`) or a raw router-unit penalty (`0..2`) (refused by name outside those in the CLI, the settings file and the API; the web UI renders an `Off / Low / Medium / High / Max` segmented bar); `ModelConfig.expertCacheBias` translates presets via each arch's `cache_bias_scale` (DeepSeek-V4.1 STQ: `0.35 / 0.60 / 0.90 / 1.50`, Qwen4: `0.20 / 0.50 / 1.00 / 2.00`, Hy4-Flash STQ & Step-5: `0.05 / 0.15 / 0.35 / 1.00`); applies to packs with `ExpertStreamTraits.cache_bias = true` (another arch/layout's load keeps it 0), the weights stay unbiased and DeepSeek's chain stays queued; ignored (with a log line) under `--expert-pick-tolerance`; `sushi kld compare` takes it, `capture` refuses it; the settings twin is `expert_cache_bias` (the flag pins it and locks the field) (cli_flags.zig:409) | user | help, engine-expert-streaming, server-lifecycle, web UI; tests | keep: a speed-for-exactness tradeoff that keeps the queued chain |
| `--drop-expert` | `0` off → never load, bill, cache or pick the n least-used routed experts of every layer, ranked by the pack's `expert_usage.json`; a multiple of 8; a streamed quantized pack of DeepSeek-V4.1 or Qwen3.8 takes it, every other load refuses it (`archFlagRefusal`); a drop that would empty a rate group keeps its most-used expert and drops the next least-used, the load line says how many; `sushi kld compare` takes it, `capture` refuses it ([dsv41-arch](dsv41-arch.md#drop-expert)) (`arch/flags.zig:79`, `main.zig:705`) | user | help, dsv41-arch, qwen4-arch, engine-expert-streaming, pack-format; 19 tests | keep: frees expert bytes for re-routed picks; answers change, so score it with `sushi kld compare` |
| `--ds41-mlx-engine` | off (run DeepSeek-V4.1 on Sushi Cooler, the engine of our own, for every DeepSeek pack: STQ or the release's own) → DeepSeek-V4.1 runs decodes (one row, DSpark draft and verify rows, joined rows), prefill chunks, vision tower (`dsv41_vision.zig`), and sampling on MLX instead (`cooler_side.onEngine`); no value; the settings twin is `ds41_cooler` (default true; the flag pins it to false and locks the checkbox); a model of another arch loads as it would without it, its load saying the flag has no effect on it (`arch_flags.coolerOffIgnoredLines`; owner, 2026-11-15: each arch's opt-out applies to its own arch only); generated from `dsv41/arch.zig` `cooler.opt_out` via `arch/flags.zig:60` (`main.zig:705`); the load line names the side and why ([engine-own-forward](engine-own-forward.md#where-it-serves)) | user | help, usage, server-webui, server-lifecycle, dsv41-arch, engine-own-forward, README, CHANGELOG; 4 tests, 1 script | keep through 1.9 (owner, 2026-11-18: the MLX opt-outs stay through 1.7, 1.8 and 1.9; 2.0 is Sushi Cooler only), then cut with `ds41_cooler` at 2.0 |
| `--qwen-mlx-engine` | off → Qwen3.8 (`qwen4_exp`) decodes on MLX instead of Sushi Cooler; no value; the settings twin is `qwen_cooler` (default true; the flag pins it to false and locks the checkbox); a model of another arch loads as it would, its load saying the flag has no effect on it; only an STQ pack and the BF16 checkpoint run on Sushi Cooler (`qwen4_cooler.Format`), by default (`qwen4_cooler.coolerGap`); generated from `qwen4/arch.zig` `cooler.opt_out` via `arch/flags.zig:60` (`main.zig:705`); the load line names the side and why | user | help, usage, server-webui, server-lifecycle; 3 tests, 1 script | owner, 2026-11-16: the Qwen opt-out is this flag plus a web UI setting (temporary `1.x` legacy control kept through 1.9, cut with `qwen_cooler` at 2.0) |
| `--prefill-chunk-max` | the model's default rung (`settings_resolve.defaultChunkMax`: Qwen `4096`, Hy4-Flash `4096` (`hy4_config.default_chunk`), Step-5 `4096` (`step5_config.default_chunk`), GLM and MiMo `2048`, DeepSeek Cooler `8192` when unpinned via `ledgerWideChunkMax` stepping down along the rung ladder to fit memory, and legacy MLX `8192`; raised to a wider `--prefill-chunk-min`) → the widest prefill chunk on every model (all 6 registered architectures): 512, 1024, 2048, 4096 or 8192 rows, any other refused by name (the flag, the settings file and the API); a per-request model (`glm5_next`, `mimo_v2`, off-ledger MLX `qwen4_exp`/`deepseek_v41`) starts each request there and steps down to the min, a load-time width is capped by it, and every static-bill Cooler load (`ledgerArch`: `hy4flash`, `dsv41`, `qwen4` STQ/BF16, `step5`) takes the widest rung down to the min whose arena fits beside the context (`bills.fixStaticPrefillChunk`, D4); declared in `arch/flags.zig:80` (`shared_options`, `main.zig:705`); settings twin `prefill_chunk_max`, a list of the five in the web UI (the flag pins it and locks the field) | machine | help, usage, engine-memory-admission; tests | keep |
| `--prefill-chunk-min` | `512` → the narrowest chunk on every model (all 6 registered architectures), one of the same five rungs (any other refused by name); a request never steps below it, a load whose memory sizes its width below a given min refuses by name (`bills.loadChunkWithin`), and a named min above the width the arch can run (MiMo qk 192: 4096; non-long-context-gated hd-256 MoE: 4096) refuses the load by name (`settings_resolve.chunkBounds`), from the file a refusal the next load retries, and a settings save that would leave one is refused (`model_settings.Fit.prefill_chunk_ceiling`); equal to the max it pins the width and turns the adaptive width off; above the max exits with an error before anything runs; declared in `arch/flags.zig:81` (`shared_options`, `main.zig:705`); settings twin `prefill_chunk_min` | machine | help, usage, engine-memory-admission; tests | keep |
| `--prefill-decode-share` | `0.25` → target decode share of wall time during another request's prefill, 0..0.9 (main.zig:626) | user | help, server-lifecycle; 1 test | keep: latency of live streams against prefill speed |

## KV and attention

| flag | default → effect | who | documented | recommendation |
|---|---|---|---|---|
| `--kv-quant` | `8` → KV scheme 8, 6, 4 or 16 (`off` = BF16; GLM takes 8, 6 and 16/off; Hy4-Flash takes 8 and 16/off; Step-5 takes 8, 6, 4 (group 64) and 16/off); also `kv_quant` in settings and per request (main.zig:681); DeepSeek-V4.1 refuses it at load (a settings value is ignored with one log line) | user | help, usage, engine-kv-cache; 21 tests | keep |
| `--qwen-gdn` | `32` → GatedDeltaNet state width in bits, `32` (f32) or `16` (bf16), Qwen only (DeepSeek-V4.1 refuses `16` at load); the decay gate is f32 either way (`qwen4_flags.zig:10`, `arch_flags.parseOption` at `main.zig:705`) | machine | help, usage, engine-kv-cache, quality-kld; 3 tests (parse, config, boot line) | keep: the 32, 48 and 64 GB recipes pass `16` to halve the state per checkpoint (about 54 MB each); against the f32 default the bf16 state (arm b) is about 2% faster on 4-stream aggregate and its KLD is inside the noise ([qwen4-kld](qwen4-kld.md#gdn-f32-teacher), [qwen4-perf](qwen4-perf.md#gdn-f32-cost)) |
| `--mtp-head-kv-quant` | off → Qwen's MTP head KV follows `--kv-quant`; no effect on MiMo; DeepSeek-V4.1 refuses it at load (`qwen4_flags.zig:9`, `arch_flags.parseOption` at `main.zig:705`) | machine | help, usage, README, engine-mtp; 0 tests | keep: the long-context memory bills use it |

## Speculation (MTP, prompt lookup, drafter)

| flag | default → effect | who | documented | recommendation |
|---|---|---|---|---|
| `--mtp` / `--no-mtp` | passing both exits with an error; on for Qwen and MiMo, and for DeepSeek-V4.1's DSpark, Hy4-Flash's DFly2, and Step-5's MTP-3 (resident beside streamed `bf16_split` and `exl3_k4`), off for GLM → force the head on (required for a streamed pack) or off; also `mtp` in settings (main.zig:536) | user | help, usage, engine-mtp; 22 tests | keep |
| `--mtp-min-depth` | `1` → fewest tokens a round drafts, 1..8; loads refuse a value above the arch's draft cap (`arch/flags.zig:mtpDepthCap`: `8` on Qwen4, `dspark.block` on DeepSeek-V4.1, `dfly.draft`/verify window on Hy4-Flash, and `num_nextn_predict_layers` capped at `3` on Step-5); DeepSeek-V4.1 DSpark, Hy4-Flash DFly2 and Step-5 MTP-3 verify at least min + 1 rows (above 1 they take no plain step or back-off) (main.zig:540) | machine | help, engine-mtp; 5 tests | keep: depth range is a property of the chip; launch-only by design |
| `--mtp-max-depth` | adaptive, up to 8 on eligible M5 → most tokens a round drafts, 1..8; loads refuse a value above the arch's draft cap (`arch/flags.zig:mtpDepthCap`: `8` on Qwen4, `dspark.block` on DeepSeek-V4.1, `dfly.draft`/verify window on Hy4-Flash, and `num_nextn_predict_layers` capped at `3` on Step-5); DeepSeek-V4.1 DSpark, Hy4-Flash DFly2 and Step-5 MTP-3 clamp drafting before `draftMeasured`/`draftBatch` and cap verified rows at max + 1 (main.zig:540) | machine | help, engine-mtp; 5 tests | keep |
| `--max-mtp-ctx` | `0` no ceiling → MTP off past n context tokens (main.zig:549) | machine | help, `/props`; 0 tests | owner call |
| `--no-mtp-lookup` | off → drop prompt-lookup drafts inside MTP rounds and GLM DFlash2 chains (`cli.isNoMtpLookupFlag` at `cli.zig:1425`, `main.zig:494`) | dev | help, engine-mtp; 2 tests | cut: kill switch of an adopted default; one arm per boot is why a bench wants it |
| `--drafter` | none → path of a DFlash2 assistant stored elsewhere (GLM, Qwen3.8-Flash-Next); on Qwen3.8-Flash-Next it is the only way to run DFlash2, a drafter beside the pack is ignored and MTP stays the default (main.zig:496); a load on Sushi Cooler refuses it by name (DFlash2 runs on MLX only) | operator | help, usage, glm5-arch, qwen4-arch; 7 tests | keep |
| `--drafter-min-depth` / `--drafter-max-depth` | Qwen3.8-Flash-Next: `2` / `8` → the verifier rows (t1 plus drafts) a DFlash2 round may carry, the round choosing within them from the drafter's confidence; equal values pin one count. GLM-5.3-Flash: the same, `2` / `8`, chosen from the assistant's tree. Integers 2..16 (the load refuses a value past the arch's limit: 8 on GLM, the assistant's block, at most 9, on Qwen); a bad value or a min above the max exits before any load, a model without a drafter logs that they are ignored (main.zig:525) | machine | help, qwen4-arch, glm5-arch; 3 tests | keep: the best row count is a property of the chip's verify cost; mirrors `--mtp-min-depth`/`--mtp-max-depth` |
| `--no-drafter` | on when the assistant is found → never load it, saves its memory (main.zig:534) | machine | help; usage, glm5-arch; 9 tests | keep |

## Prefix cache

| flag | default → effect | who | documented | recommendation |
|---|---|---|---|---|
| `--prefix-cache-mem` | off → RAM retention with this byte budget, `0` or `off` keeps it off (`cli_flags.zig`); outranks both `<model>.prefix_cache_mem_gb` and `server.prefix_cache_mem_gb` and locks both in the web UI | machine | help, usage, engine-prefix-cache; 19 tests, 2 scripts | keep; also `server.prefix_cache_mem_gb` and per-model `prefix_cache_mem_gb` in `model-settings.json` |
| `--prefix-cache-disk` | min(sized + 2 GiB, 20 GiB, free - 4 GiB) → SSD tier budget, `0` or `off` disables (`cli_flags.zig`); outranks both `<model>.prefix_cache_disk_gb` and `server.prefix_cache_disk_gb` and locks both in the web UI | machine | help, usage, engine-prefix-cache; 16 tests, 2 scripts | keep; also `server.prefix_cache_disk_gb` and per-model `prefix_cache_disk_gb` in `model-settings.json` |
| `--ssm-checkpoint-max` | `16` → checkpoint states held in memory per entry (the SSD restore points are never thinned by it), `0` unlimited (main.zig:605) | dev | help; 2 tests, 2 scripts | cut: the scripts pass the default and the cache byte budget already bounds it |

## Sampling and reasoning defaults

| flag | default → effect | who | documented | recommendation |
|---|---|---|---|---|
| `--max-tokens` | at least 1; `100` offline; serve: default for requests that omit it, else the model's `max_tokens` setting, else the architecture's (DeepSeek-V4.1: 256,000), else 32768 (main.zig:442) | operator | help, usage; 9 tests | keep |
| `--temp` | 0 to 2; `0` offline; serve: default temperature before `generation_config.json` (main.zig:446) | operator | help, usage; 2 tests | keep |
| `--top-p` | above 0, at most 1; model config → serve default for requests that omit it (main.zig:452) | operator | help; 1 test | keep |
| `--top-k` | 0 to 1000; model config → serve default for requests that omit it (main.zig:458) | operator | help; 1 test | keep |
| `--preserve-thinking` | template default → keep every turn's thinking, `on` or `off`; also in settings (main.zig:599) | user | help, usage; 0 tests (settings test) | keep |
| `--ban-script <opt>` | `off` → suppress output tokens of a writing script at model load (`off` or `cjk`) via `xfm.suppress_mask` while leaving input tokenization unchanged; settings twin `server.ban_script` (Settings › Advanced), the flag pins it locked | user | help, server-http-apis, server-lifecycle; unit + Web UI tests | keep |
| `--kv-offload <on\|off>` | **Experimental.** `off` (default) → compressed/sparse KV stays in RAM; `on` → spill KV-cache pages to the SSD behind decode, the D97 memory bill sizes the RAM slab pool itself (`kv_slab` ledger line) and refuses the load (`KvOffloadSlabTooSmall`) when none fits; archs with no offloadable KV ignore it; settings twin `server.kv_offload` (WebUI Settings), the flag pins it locked | user | help, source-map; unit tests | keep |
| `--kv-offload-dir <path>` | **Experimental.** under the prefix-cache disk dir → directory for the offloaded KV page files (`kvp/`, opened `O_NOFOLLOW`; an unusable path refuses the load as `KvOffloadDirInvalid`); settings twin `server.kv_offload_dir` (absolute path) | user | help, source-map; unit tests | keep |

## Looped reasoning

| flag | default → effect | who | documented | recommendation |
|---|---|---|---|---|
| `--loop [<dir\|off>]` | off → enable looped-decoder recurrent core passes on Cooler-eligible loop-capable models (`arch_flags.supportsLoop`: STQ packs, Qwen3.8 BF16, and DeepSeek-V4.1 FP8+MXFP4 checkpoints), using the pack's baked `<model-dir>/loop/` adapter (`loop.json` or `loop_adapter_mlx.json`) when bare or `<dir>` when explicit; `--loop off` disables looping and overrides `model-settings.json` (`cli_flags.zig`, `loop_spec.zig`). Refused at load on non-loop architectures and legacy MLX packs/opt-outs (`arch_flags.archFlagRefusal`). Outranks per-model `loop` in `model-settings.json` and locks it in the Web UI | user | help, server-http-apis, server-webui; unit + HTTP + Web UI tests | keep |
| `--no-loop` | off → disable looped decoding and override any per-model `loop: true` in `model-settings.json` (`cli_flags.zig`, `loop_spec.zig`). Refused at load on non-loop architectures; locks `loop` in the Web UI | user | help, server-http-apis, server-webui; unit + Web UI tests | keep |
| `--loop-depth <T>` | export's trained pass count → recurrent pass count `1..8` (`loop_spec.max_depth`); `>= 2` requests baked `<model-dir>/loop/` even without bare `--loop` unless `--no-loop` / `--loop off` is set. Outranks per-model `loop_depth` in `model-settings.json` and locks it in the Web UI | user | help, server-http-apis, server-webui; unit + Web UI tests | keep |
| `--loopcd-omega <w>` | `0` (off) → LoopCD-Hidden extrapolation weight `0..4` (`loop_spec.max_cd_omega`), amplifying the delta between the final pass and `--loopcd-ref` at the final pass's RMS during thinking (`loop_spec.cdApplies`). Outranks per-model `loop_cd_omega` in `model-settings.json` and locks it in the Web UI | user | help, server-http-apis, server-webui; unit + Web UI tests | keep |
| `--loopcd-ref <r>` | `prev` → LoopCD-Hidden reference pass: `prev` (pass `T - 2`) or `first` (pass `0`). Outranks per-model `loop_cd_ref` in `model-settings.json` and locks it in the Web UI | user | help, server-http-apis, server-webui; unit + Web UI tests | keep |
| `--loop-exit-cos <0.95..1>` | `1` (off) → token-level adaptive early exit cosine threshold (`0.95..1`, at most 3 decimals; `1` = off, e.g. `0.98` balanced) on architectures with `supports_loop_exit` (DeepSeek-V4.1 on Sushi Cooler at pass depth `>= 3`). Refused on unsupported architectures or with explicit `--loop-depth < 3`; outranks `SUSHI_LOOP_EXIT_COS` and per-model `loop_exit_cos` in `model-settings.json` and locks it in the Web UI | user | help, usage-loop, server-http-apis, server-webui; unit + HTTP + Web UI tests | keep |

## Logging, diagnostics and info

| flag | default → effect | who | documented | recommendation |
|---|---|---|---|---|
| `--log-level` | `info` → error, warn, info or debug (main.zig:552) | operator | help; 81 tests | keep |
| `--log-file` | `~/.sushi/logs/sushi-<port>.log` → path, or `off` (main.zig:560) | operator | help; 16 tests | keep |
| `--version` | prints app, MLX, mlx-c and NAX status and exits (main.zig:363) | operator | help; 2 tests, 1 script | keep: the app and `update` parse it |
| `--help` / `-h` | prints usage (main.zig:398) | operator | help; 5 tests | keep |

## Subcommands

`pull <model>` takes no flags (`--help`/`-h` prints usage), `list` takes `--hf-cache` and `--include-fixtures` (`--help`/`-h` prints usage), `repack <pack>` takes `--help`/`-h` plus the four flags below, and `memory-bill <pack>` takes `--help`/`-h` plus the dry-load options below; each rejects any other argument (`HF_TOKEN` is read from the environment); `pull` accepts only the `beamster` org. `serve` and `run <model>` take every flag above.

| flag | default → effect | who | documented | recommendation |
|---|---|---|---|---|
| `list`: `--hf-cache` | off → also include models from the Hugging Face Hub cache (`cli.parseListArgs` at `cli.zig:237`, `cli_dispatch.zig:195`) | operator | help, usage, server-lifecycle | keep |
| `list`: `--include-fixtures` | off → also include local test-fixture folders (`tiny-models`, `test-fixtures`) (`cli.parseListArgs` at `cli.zig:237`, `cli_dispatch.zig:195`) | dev | help, usage | keep |
| `run`: `--think` | model default → reasoning effort, per model; outranks the effort table's default word (main.zig:416) | user | help, server-http-apis; 2 tests | keep |
| `run`: `--tool` | `off` → REPL tools: web, fetch, read files in the folder (main.zig:423) | user | help, server-http-apis; 1 test | keep |
| `run`: `--edit` | `off` → add `write_file` and `edit_file` inside that folder (main.zig:430) | user | help, server-http-apis; 2 tests | keep |
| `run`: `--prompt` / `-p` | none → one prompt and exit (`main.zig:242, 439`; `cli.isPromptFlag` at `cli.zig:3289`) | user | help; 4 tests | keep |
| `run`: `--stream` | off → stream tokens with `--prompt` (main.zig:437) | user | help; 1 test | keep |
| `launch`: `--model` | the server's default → model id (launch.zig:965) | operator | help, usage; 0 tests | keep |
| `launch`: `--url` | `http://127.0.0.1:<port>` → server base URL (launch.zig:969) | operator | help; test_launch_cmd, test_zcode_launch | keep |
| `launch`: `--port` | `12345`, or `server.port` of `model-settings.json` → server port for the default URL (launch.zig:973) | operator | help; 0 tests | keep |
| `launch`: `--think` | none → OpenCode only: explicitly request a server-advertised reasoning effort (`off` included when supported); refused for other agents (launch.zig:977) | user | help, server-http-apis; tests in launch.zig | keep |
| `launch`: `--persist` | off → OpenCode only: back up and merge into the global JSON/JSONC config under `XDG_CONFIG_HOME` or `~/.config`; refused for other agents (launch.zig:981) | user | help, server-http-apis; tests in launch.zig | keep |
| `launch`: `--print` | off → write configs and print the script instead of running (launch.zig:983) | user | help, usage; test_launch_cmd | keep |
| `launch`: `--` | none → everything after goes to the agent (launch.zig:962) | user | help, usage; test_launch_cmd | keep |
| `update`: `--check` | off → report only (update.zig:777) | user | help; 1 test | keep |
| `update`: `--pre` | off → consider prereleases (update.zig:779) | user | help; 0 tests | keep |
| `update`: `--force` | off → update while a sushi of this install runs (update.zig:781) | user | help; 0 tests | keep |
| `update`: `--rollback` | off → swap `<install>.previous` back (update.zig:783) | user | help; 1 test | keep |
| `update`: `--relaunch --` | internal: the updater restarts the server with its argv (update.zig:785) | dev | not in help (internal); 1 test | keep: plumbing, not a user flag |
| `repack <pack>` | no flag → pair-major rewrite in place, resumable ([pack-format](pack-format.md#repack)) (`repack.zig:784`, `repack_stamp.zig:526`) | operator | help, pack-format; tests in repack_stamp_test.zig, dsv41/repack_test.zig, hy4flash/hy4_repack_test.zig | keep: owner-approved subcommand |
| `repack`: `--pack-revision <id>` | none → stamp the pack with that revision: `config.json` `pack_revision` and `__metadata__["pack_revision"]` in every other shard; a pack-order STQ pack of an arch that declares `repack` is repacked first ([pack-format](pack-format.md#pack-revision-writer)) | operator | help, pack-format; repack_stamp_test.zig, test_repack_stamp.sh | keep: owner-approved |
| `repack`: `--shards <name-or-glob>` | all shards → stamp (or `--check`) only the matching ones; repeatable; a pattern matching nothing exits non-zero before a write | operator | help, pack-format; same tests | keep: owner-approved |
| `repack`: `--unstamped <shard>` | none → leave this shard without a stamp and list it in `config.json`; repeatable; a symlinked shard must be listed | operator | help, pack-format; same tests | keep: owner-approved |
| `repack`: `--check` | off → read only: every shard not unstamped carries the config's revision (and `--pack-revision`'s id when given) | operator | help, pack-format; same tests | keep: owner-approved |
| `memory-bill <pack>` | offline dry-load memory breakdown from `config.json`, safetensors headers, and optional cached `.plan.bin` envelope without waking MLX or allocating GPU weights (`memory_bill.zig`); exits 0 on fit, 1 on refusal (still printing the breakdown) | user | help, bill_redesign; `memory_bill.zig`, `tests/test_memory_bill.sh` | keep (Stage 8 / D6) |
| `memory-bill`: `--ctx-size`, `--memory-budget-gb`, `--ssd-budget-gb`, `--kv-quant`, `--mtp-head-kv-quant`, `--vision` / `--no-vision`, `--vision-bf16`, `--mtp` / `--no-mtp`, `--prefill-chunk-max`, `--prefill-chunk-min`, `--max-concurrent`, `--prefix-cache-disk`, `--prefix-cache-mem`, `--wired-margin-gib`, `--qwen-gdn`, `--drop-expert`, `--ds41-mlx-engine`, `--qwen-mlx-engine` | mirror the serve flags for offline bill sizing (`memory_bill.parseArgs`) | machine | help, bill_redesign; `memory_bill.zig`, `tests/test_memory_bill.sh` | keep |
| `memory-bill`: `--plan-envelope <path>` | none → inspect a specific checksum-verified `.plan.bin` D97 arena envelope instead of auto-discovering from the pipeline cache (`memory_bill.parseArgs`) | dev | help, bill_redesign; `memory_bill.zig` | keep |
| `memory-bill`: `--json` | off → emit machine-readable JSON breakdown (`memory_bill.writeJson`) | operator | help, bill_redesign; `memory_bill.zig`, `tests/test_memory_bill.sh` | keep |
| `kld`: `--model` | required → pack to score or capture (kld.zig:117) | dev | help, quality-kld | keep |
| `kld`: `--prompts` | required for capture → `standard4`, a fixture dir, `*.txt` dir or `.jsonl` (kld.zig:118) | dev | help, quality-kld | keep |
| `kld`: `--out` | required for capture → fixture output dir (kld.zig:119) | dev | help, quality-kld | keep |
| `kld`: `--fixture` | required for compare → teacher fixture dir (kld.zig:120) | dev | help, quality-kld | keep |
| `kld`: `--json` | none → compare writes the numbers here (kld.zig:121) | dev | help, quality-kld | keep |
| `kld`: `--label` | `sushi` → run label in the output (kld.zig:122) | dev | help, quality-kld | keep |
| `kld`: `--tokens` | `64` → greedy tokens captured per prompt (kld.zig:123) | dev | help, quality-kld | keep |
| `kld`: `--top-k` | `10` → top_k recorded in `baseline.json` (kld.zig:124) | dev | help, quality-kld | keep |
| `kld`: `--limit` | `0` all → first n prompts only (kld.zig:125) | dev | help, quality-kld | keep |
| `kld`: `--no-template` | off → feed raw prompt text (kld.zig:166) | dev | help, quality-kld | keep |
| `kld`: `--ctx-size` | model max → context override (kld.zig:126) | dev | help | keep |
| `kld`: `--kv-quant` | dense BF16 → KV scheme; the teacher adds no quantization of its own (kld.zig:127) | dev | help, quality-kld | keep |
| `kld`: `--qwen-gdn` | `32` → `16` scores a bf16-state student against the f32 teacher; a GLM capture refuses it (kld.zig:128) | dev | help, quality-kld; 2 tests | keep |
| `bench`: `--url` | none → `host:port` of the running server to drive; naming it selects the HTTP client mode (bench.zig `parseArgs`) | dev | help, process-measurement; 1 test | keep |
| `bench`: `--model` | none → a pack to load and bench in this process, with no server; every flag it does not own is a serve flag. With `--url`: the model id sent in each request (default the first id of `/v1/models`) | dev | help, process-measurement; 2 tests | keep |
| `bench`: `--out` | `~/.sushi/runs/bench-<UTC stamp>/` with `--model`, required with `--url` → directory for `bench.json`; with `--model` also the run's `server.log` and its private prefix cache, which is removed at the end unless `--out` named the run | dev | help, process-measurement; 2 tests | keep |
| `bench`: `--log` | required with `--url` → the server's log, read for `[spec-stats] mode=` and the restore line; refused with `--model`, where the engine reports both | dev | help, process-measurement; 1 test | keep |
| `bench`: `--report` | none → write the `docs/bench/v<ver>/<model>.md` report here | dev | help, process-measurement; 1 test | keep |
| `bench`: `--version` | this binary's version (`sushi --version`) → release version in the report title; bare or before another flag it is the default, `--version <ver>` overrides | dev | help, process-measurement; 1 test | keep |
| `bench`: `--stamp` | none → header lines for the report (`\n` separates), which `tests/bench.sh` fills | dev | help, process-measurement; 1 test | keep |
| `bench`: `--tokens` | `256` → tokens decoded per sample, at least 2; the prose arm decodes at most 128 | dev | help, process-measurement; 1 test | keep |
| `bench`: `--rungs` | `4k,8k,16k,32k,64k,128k` → the decode rungs, a comma list with an optional `k` (1024); each 4096 or a multiple of 8192 up to 131072. The ladder grows in 8192-token windows to the largest | dev | help, process-measurement; 2 tests | keep |
| `bench`: `--code-only`, `--prose-only` | both arms → run one arm; they exclude each other | dev | help, process-measurement; 1 test | keep |
| `kld`: `--drop-expert` | `0` → compare only, the student drops n experts a layer by the pack's usage list; a capture refuses it (the teacher is exact) (kld.zig:129) | dev | help, dsv41-arch; 1 test | keep |
| `kld`: `--memory-budget-gb` | none → total RAM budget (`0.1..512.0`, 1 decimal digit) for expert streaming (setting, else serve's RAM default); mutually exclusive with `--ssd-budget-gb`; never changes the KLD (kld.zig:130) | dev | help, quality-kld | keep |
| `kld`: `--ssd-budget-gb` | [deprecated; removed in Sushi 2.0 — use `--memory-budget-gb`] none → weights-only budget (setting, else serve's RAM default); mutually exclusive with `--memory-budget-gb`; never changes the KLD (kld.zig:131) | dev | help, quality-kld | deprecated in 1.x; remove in 2.0 |
| `kld`: `--ssd-prefetch` | none (0, off) → the same percent for the loaded pack; DeepSeek-V4.1, Hy4-Flash and Step-5 (kld.zig:132) | dev | help, dsv41-arch, hy4-flash-arch, step5-arch; 1 test | keep |
| `kld`: `--expert-pick-tolerance` | `0` → compare only, lossy swap of a missed expert (kld.zig:133) | dev | help, quality-kld; 1 test | keep |
| `kld`: `--expert-cache-bias` | `off` → compare only, lossy, DeepSeek-V4.1, Qwen3.8, Qwen4-35B-A3B, Hy4-Flash and Step-5: preset (`off|low|medium|high|max`) or raw router penalty (`0..2`) at decode widths (kld.zig:141) | dev | help, quality-kld; unit test in kld.zig | keep |
| `kld`: `--wired-margin-gib` | `0` (auto) → optional extra headroom under the wired limit (kld.zig:135) | dev | help | keep |
| `kld`: `--mtp` / `--no-mtp` | head not resident → keep the head loaded (kld.zig:168, 171) | dev | help; quality-kld | keep |
| `kld`: `--layer-major` | off → native GLM BF16 teacher, or DeepSeek-V4.1 / Hy4-Flash / Step-5 calibration capture, in batches, layer by layer, resumable (kld.zig:174) | dev | help, quality-kld, glm5-arch, hy4-flash-arch, step5-arch | keep |
| `kld`: `--batch-windows` | from the budget → windows per layer-major batch (kld.zig:136) | dev | help, quality-kld | keep |
| `kld`: `--imatrix-windows` | all → layer-major imatrix covers the first n windows (kld.zig:137) | dev | help, engine-expert-streaming | keep |
| `kld`: `--pause-file` | none → layer-major idles while the file exists (kld.zig:138) | dev | help, quality-kld | keep |
| `bento vision`: `--pack` (`--model` alias) | required → the encoded Hy4-Flash or Step-5 pack whose tower becomes affine 8 (encoder/cli.zig) | operator | help, encoder | keep |
| `bento vision`: `--out` | required → new folder on the pack's volume, refused when non-empty (encoder/cli.zig) | operator | help, encoder | keep |
| `bento quant` / `dequant` / `verify`: `--in`, `--out`, `--stq` | required (`--stq` for `verify`, `--out` for `quant`/`dequant`) → architecture-agnostic STQ quantize, dequantize, or verify over any `.safetensors` file or sharded directory (encoder/cli.zig, encoder/stq_tensor.zig) | user | help, encoder | keep |
| `bento quant` / `dequant`: `--k`, `--codebook`, `--codebook-table`, `--window`, `--tile-order`, `--pair1-i8-aware`, `--pin-pass`, `--hessians`, `--k-rule`, `--recipe`, `--include`, `--exclude`, `--min-numel`, `--no-transpose`, `--seed`, `--dtype` | defaults: `K=4`, `spec1` (`spec1-w16`, `pair1` also supported; retired `std1`/`mcg`/`mul1` refused), `window=16`, `tile-order=pair-major` (16 KiB aligned `.trellis_pm`), `pair1-i8-aware=blend` (`blend`\|`pure`\|`off`), `pin-pass=64`, fast `H=I` (or LDLQ when `--hessians <file\|dir>` gives `[in,in]` / `[E,in,in]` Grams), per-tensor overrides via `--recipe` / `--k-rule`, `min-numel=16384`, PyTorch `[out,in]` transpose, `dtype=bf16` on `dequant` (encoder/cli.zig, encoder/stq_tensor.zig) | user | help, encoder | keep |
| `bento fold loop` / `fold dspark`: `--pack`, `--loop`, `--adapter`, `--base-model`, `--calib`, `--grams`, `--out`, `--rate`, `--max-tokens`, `--block-size`, `--pin-pass` | fold a LoRA loop or DSpark adapter into STQ weights via calibrated LDLQ (encoder/cli.zig) | dev | help, encoder | keep |
| `bento pack`: `--model` | required → source checkpoint directory (encoder/cli.zig) | user | help, encoder | keep |
| `bento pack`: `--out` | required → new pack directory, refused when non-empty unless `--resume` (encoder/cli.zig) | user | help, encoder | keep |
| `bento pack`: `--experts-k` | `2.5` → routed-expert rate, 1.5 to 4 for `pair1` (up to 8 for `spec1`) in steps of 0.125 (encoder/cli.zig) | user | help, encoder | keep |
| `bento pack`: `--expert-codebook` | `pair1` → `pair1` (default) or `spec1` (`stq-pair1` / `stq-spec1` aliases accepted; retired `mcg`/`mul1`/`std1`/`exl3-*` refused); `pair1` is window 16 at K1.5 to K4 (encoder/cli.zig) | user | help, encoder | keep |
| `bento pack`: `--expert-codebook-table` | auto → named table (`pair1-w16-v1` for `pair1`, `spec1-w16` or `spec1-w15` for `spec1`) (encoder/cli.zig) | dev | help, encoder | keep |
| `bento pack`: `--trunk-k` | `4` (Hy4-Flash and Step-5 `6`) → with `--trunk stq`, the rate of the trunk banks, K4, K5 or K6; Hy4-Flash's embedding and head take it too, Step-5 keeps `lm_head`, `embed_tokens` and untied MTP `shared_head.output` at K6 while trunk and MTP linears take `--trunk-k`, and DeepSeek-V4.1's trunk banks follow it (encoder/cli.zig) | dev | help, encoder | keep |
| `bento pack`: `--drafter-k` | unset (the trunk's rate) → Hy4-Flash's DFly2 drafter banks, or DeepSeek-V4.1's DSpark trunk, at K4, K5 or K6; refused on Step-5 (`DrafterKUnsupported`, MTP linears follow `--trunk-k`) (encoder/cli.zig) | dev | help, encoder | keep |
| `bento pack`: `--drafter-experts-k` | unset (K2) → DeepSeek-V4.1 only: the rate of DSpark's routed experts on the PAIR1 grid, 1.5 to 4 in steps of 0.125 (encoder/cli.zig) | dev | help, encoder | keep |
| `bento pack`: `--trunk-codebook` | `spec1` → the codec of `--trunk stq`'s banks and `lm_head`; refused without `--trunk stq` and for any codec but `spec1` (encoder/cli.zig) | dev | help, encoder | keep |
| `bento pack`: `--trunk-codebook-table` | `spec1-w15` → the table of `--trunk stq`'s banks; refused without `--trunk stq` and for any table but `spec1-w15` (encoder/cli.zig) | dev | help, encoder | keep |
| `bento pack`: `--window` | `16` → trellis search window, 12 to 16 (`pair1` requires 16) (encoder/cli.zig) | dev | help, encoder | keep: the window is part of the pack's stamp |
| `bento pack`: `--calib` | built-in 64k mix → calibration text file (encoder/cli.zig) | user | help, encoder | keep |
| `bento pack`: `--calib-tokens` | `65536` → calibration tokens, at least 2048 (encoder/cli.zig) | user | help, encoder | keep |
| `bento pack`: `--calib-ids` | none → stored calibration token ids (little-endian u32), cut into the windows of `--calib-windows`; replaces `--calib` (encoder/cli.zig) | dev | help, encoder | keep |
| `bento pack`: `--capture` | none → the `calib/` directory of a layer-major calibration capture; required for DeepSeek-V4.1, one of three with `--identity-hessian` and `--synthetic-codes` for Hy4-Flash and Step-5, refused on any other arch (encoder/cli.zig) | dev | help, encoder | keep |
| `bento pack`: `--calib-windows` | none → JSON list of the window lengths `--calib-ids` is cut into; each of the two needs the other (encoder/cli.zig) | dev | help, encoder | keep |
| `bento pack`: `--rate-plan` | none → per-expert gate/up and down rates per layer, written as rate groups (encoder/cli.zig) | user | help, encoder | keep |
| `bento pack`: `--embed-bits` | 4 → DeepSeek-V4.1 affine embedding width, 4 or 8 bits per weight (encoder/cli.zig) | dev | help, encoder | keep |
| `bento pack`: `--fisher-swiglu` | off → DeepSeek-V4.1 local gate/up Fisher from captured routes and source weights. Combines with `--fisher-dir` only under `--fisher-down-only` | dev | help, encoder | keep |
| `bento pack`: `--fisher-power`, `--fisher-max-ratio`, `--fisher-down-only` | 0.25, unclamped, off → temper or bound the Fisher factor, or restrict directory scaling to down projections (encoder/cli.zig) | dev | help, encoder | keep |
| `bento pack`: `--fisher-dir` | none → per-layer output Fishers (`fisher-LL.npz`, including DeepSeek-V4.1 backbone); routed experts take Fisher-weighted output scales (encoder/cli.zig) | dev | help, encoder | keep |
| `bento pack`: `--trunk-from` | none → take every non-expert tensor from another pack of the same model; refuses `--trunk-bits`, `--trunk-group` and a rate-grouped pack (encoder/cli.zig) | user | help, encoder | keep |
| `bento pack`: `--pair1-i8-aware` | `blend` → PAIR1 search objective: `blend` (FP16/INT8 midpoint), `pure` (INT8 alone), or `off` (legacy FP16); changes the pack bytes and resume key (encoder/cli.zig) | user | help, encoder | keep |
| `bento pack`: `--pin-pass` | `64` → positions on each side of the wrap the search's first pass covers, 16 to 128 in steps of 16; changes the pack bytes (encoder/cli.zig) | dev | help, encoder | keep |
| `bento pack`: `--synthetic-codes` | off → Hy4-Flash and Step-5 only: random trellis codes and RMS-matched scales, no calibration; a dev pack stamped `synthetic` (encoder/cli.zig) | dev | help, encoder | keep: the loader and kernels are built against it while real packs quantize |
| `bento pack`: `--identity-hessian` | off → Hy4-Flash and Step-5 only: every bank rounded against an identity Hessian, no capture; a correctness fixture (encoder/cli.zig) | dev | help, encoder | keep: correctness fixture for own-writer archs |
| `bento pack`: `--resume` | off → continue an interrupted conversion in `--out` (encoder/cli.zig) | operator | help, encoder | keep |
| `bento pack`: `--batch` | `16` → routed experts quantized together per bank, 1 to 64; the pack bytes do not depend on it (encoder/cli.zig) | operator | help, encoder | keep |
| `bento pack`: `--target` | `none` → `compensated`: routed experts round the compensated target, its BF16 path carried in the run one boundary at a time; `--target-boundaries` gives stored boundaries instead, refused beside an explicit `--target none` (encoder/cli.zig) | dev | help, encoder | keep: owner-approved 2026-10-19 to free the stored boundaries |
| `bento pack`: `--target-boundaries` | none → the compensated target with the BF16 model's stored layer inputs (`boundary-LL.u16`) instead of the run's own; implies the target, refused beside an explicit `--target none` (encoder/cli.zig) | dev | help, encoder | keep |
| `bento pack`: `--layer-cooldown` | `0` → Qwen only (Hy4-Flash, DeepSeek-V4.1 and Step-5 refuse it): seconds of CPU and GPU idle after each written layer so the chassis cools; 0 is no rest, the pack bytes do not depend on it (encoder/cli.zig) | operator | help, encoder | keep |
| `bento pack`: `--cpu-threads` | all cores → cap on the CPU count the encoder's pools are sized from, at least 1, clamped to the core count; the pack bytes do not depend on it (encoder/cli.zig) | operator | help, encoder | keep |
| `bento pack`: `--factor-precision` | `64` → Hessian factor on the CPU in float64 (`64`) or on the GPU in float32 (`32`, changes the pack bytes; encoder/cli.zig) | operator | help, encoder | owner call |
| `bento pack`: `--trunk` | `gptq` → the trunk re-rounded by GPTQ along the quantized path (`gptq`), taken as stored from `--trunk-from` (`stored`), rounded to nearest (`rtn`), or rounded onto the trellis via `trunk_stq.zig` keeping `--trunk-from`'s experts (`stq`, `encoder/driver.zig:76`) (encoder/cli.zig) | user | help, encoder | keep: owner's call, gptq the default |
| `bento pack`: `--trunk-bits` | the model's served width → trunk affine bits 2, 3, 4, 5, 6 or 8; `--trunk gptq` rounds 2, 4 and 8 only (encoder/cli.zig) | user | help, encoder | keep |
| `bento pack`: `--trunk-group` | the model's served group → trunk affine group 32, 64 or 128 (encoder/cli.zig) | user | help, encoder | keep |

## Cut list

Delete the flag, its parse arm, its help line and the code only its off arm reaches. Where a test needs the arm, that test gets a temporary env knob or a test seam first ([envvar](envvar.md)).

- **Serving**
  - `--no-tool-autocorrect`: kill switch of the schema-coercion default, no test, no measurement.
- **Speculation**
  - `--no-mtp-lookup`: kill switch of an adopted default; a bench that wants one arm per boot needs an env knob, not a flag.
- **Prefix cache**
  - `--ssm-checkpoint-max`: the byte budget already bounds the cache; the two scripts pass the default `16`.

<a id="removed"></a>
## Removed

Landed; their rows are gone from the tables above. A removed flag now fails as `unrecognized argument` (`tests/test_serving_deps.sh`).

| flag | what replaced it |
|---|---|
| `--prefill-chunk` | `--prefill-chunk-max` and `--prefill-chunk-min` on every model; it now refuses by name, naming both |
| `--prefix-cache-entries` | a model's `max_concurrent`: the RAM hot cache keeps that many conversations, within `--prefix-cache-mem`; `--prefix-cache-mem off --prefix-cache-disk off` turns reuse off. It refuses by name |
| `--no-safety` | nothing; it was accepted and ignored |
| `--warmup-eager`, `--no-warmup-eager` | the boot warmup always runs; test boots no longer shorten it |
| `--kv-attn-mode` | nothing: no arm read it. The per-request `kv_attn_mode` field and the `SUSHI_KV_ATTN_*` env vars are gone with it; a request still sending the field is served as if it were absent |
| `--decode-attn-quant`, `--no-decode-attn-quant` | nothing: the whole int8 requantization of dense attention at decode is gone; it only engaged on the BF16 source checkpoint, which made the KLD teacher lossy |
| `--mtp-depth` | `--mtp-min-depth` / `--mtp-max-depth`; the tombstone message is gone |
| `--mtp-history-window` | full head history (the old default 0); the windowing code is gone |
| `--draft-block-size` | the machine's automatic block cap (`dflash.blockCapForMachine`) alone |
| `--tokenize-cache-entries` | a fixed 4 (`server.tokenize_cache_entries`) |
| `--prefill-trace` | `--log-level debug` writes the `[prefill-trace]` lines to the log |
| `launch --no-start` | nothing; it was accepted and ignored |
| `--hf-overrides` | `--config-overrides` (the same arm) |
| `--mtp-cascade` | nothing: `--mtp-tokenv3`, which replaced it, is removed too |
| `--no-prefix-cache-ram` | `--prefix-cache-mem off` (or `0`); the last `--prefix-cache-mem` on the line wins, where the old flag won in either order |
| `--fast` | the flags it set: `--mtp`, `--kv-quant 8` (its `--mtp-typical 0.2` and `--mtp-greedy-tail` are removed too); the `fast` source label and preset are gone |
| `--reasoning-budget` | the per-word cap of the effort table (Settings › Inference › Thinking effort, `effort:<family>` in `model-settings.json`); a word with no cap has none. A request's own `reasoning_budget_tokens` or Anthropic `budget_tokens` still applies |
| `--pld`, `--no-pld`, `--pld-draft-len`, `--pld-key-len` | nothing: standalone prompt lookup decoding, its request field `enable_pld` and `/props settings.pld` are gone; MTP's and GLM DFlash2's own lookups stay (`--no-mtp-lookup`) |
| `--ssm-checkpoint-stride` | a fixed 256 (`server_state.SSM_CHECKPOINT_STRIDE_DEFAULT`); only tests move it |
| `--expert-cache-gb` (also `kld`) | `--ssd-budget-gb` |
| `--embedding-max-length` | the model's window |
| `--parent-pid`, `--guest-manifest` | the engine dylib ([mlx-serve-integration](mlx-serve-integration.md)): a host loads Sushi into its own process, so its life is the host's, and `probe` names the model types it serves; `--version` reports the build |
| `--logit-bias-file` | nothing: logit biases and the `logit_bias_file` setting are removed; a `model-settings.json` holding `logit_bias_file` loads with one warning (`model_settings.removed_model_keys`) and a non-empty request `logit_bias` returns 400 |
| `--think-penalty` | nothing: the think penalty, its `think_penalty` setting and WebUI control are removed; a `model-settings.json` holding `think_penalty` loads with one warning (`model_settings.removed_model_keys`) and a non-zero request `think_penalty` returns 400 |
| `--mtp-typical`, `--mtp-tokenv3`, `--mtp-greedy-tail` | nothing: once drafts and verify rows draw at the position they predict, MTP has one acceptance rule, the exact one (argmax at temperature 0), and seeded sampled output repeats. The lossy typical and TokenV3 rules, the greedy tail, their settings keys `mtp_acceptance` and `mtp_greedy_tail` and their Settings controls are gone; a `model-settings.json` that still holds either key loads with one warning naming it (`model_settings.removed_model_keys`) |

## Owner calls

What would decide each.

- `--qwen-mlx-engine`: temporary `1.x` legacy MLX opt-out flag (plus `qwen_cooler` in `model-settings.json`, owner 2026-11-16); stays through `1.9` and is cut with `qwen_cooler` / `ds41_cooler` at `2.0` when MLX is removed.
- `--max-mtp-ctx`: whether the adaptive speculate-or-serial vote (on by default) already switches MTP off at the contexts a ceiling would, on the M1/M2/M5 long-context ladders. Run `--max-mtp-ctx n` against the default with the vote on; cut if the vote covers every chip.
- `bento pack`: `--factor-precision`: whether GPU float32 (`32`, faster Hessian factor that changes pack bytes) is worth keeping as a user-facing option alongside CPU float64 (`64`).

## Help and parse mismatches

Every flag the parsers accept is in `--help` (the subcommand's for `kld`, `update`, `launch`), except `update --relaunch`, which the updater passes to itself to restart the server and which is internal on purpose (a comment in `update.zig` says so). `kld` keeps its value flags in one table (`kld.value_flags`) that a unit test checks against its usage text; `main.zig` parses with an if-chain, so its help is checked by reading, not by a test.

A bad value for a numeric launch flag (`--port` outside 1..65535, `--temp` below 0, `--top-p` outside (0, 1], `--max-tokens` below 1 included), an unknown `--log-level`, an `--api-key` that is empty or an `--api-key-env` naming an unset or empty variable (a key that would leave the server open), `--mtp` together with `--no-mtp`, `--max-concurrent` below 1, `--prefill-decode-share` outside 0..0.9, and `--tool` outside `sushi run` or `--stream` without `--prompt` exit with an error naming the flag and the value, before any model loads. A value-taking flag never takes the next `--flag` as its value: it reports the flag as missing its value. A subcommand's parse failure is a sentence from `cli_error.describe`, never a raw Zig error name. Every error that ends a command prints a line: `describe` has a sentence for every error (never null), so a site that returns an error without logging first still exits with one, at the price of a short repeat after a logged refusal. `sushi pull`, `sushi list` (`--hf-cache`, `--include-fixtures`), `sushi run`, `sushi launch` and `sushi repack` print their usage on `--help`/`-h` and reject extra arguments.

### Adaptive DeepSeek-V4.1 serving

| Flag | Effect |
| --- | --- |
| `--adaptive-tp` | Prewarm TP1, TP2 and TP4 views on a DeepSeek-V4.1 load so the router can form and release groups. Disabled by default. |
| `--internal-key-file <path>` | Enable bearer-authenticated mode and health endpoints under `/v1/internal/`. |
| `--cache-transfer-key-file <path>` | Enable same-build Sushi HTTP and RDMA session transfer. Use a credential distinct from the serving and internal keys. |
| `--ablation-profiles-dir <path>` | Load directional ablation profiles for the served pack. |
| `--ablation-key-file <path>` | Authenticate requests selecting a profile through `X-Ablation-Key`. Requires a profiles directory. |

Each key file must be a regular file owned by the server user, mode `0600`, with at least 32 bytes of key material. An invalid credential disables its feature and the server continues startup.
