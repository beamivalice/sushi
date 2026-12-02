# Launch flags

A flag exists for a setting a user picks: a real tradeoff (`--kv-quant 4` for context at some quality cost, `--expert-pick-tolerance` for speed against exactness) or a fit to their own machine (`--mtp-min-depth` / `--mtp-max-depth` per Apple chip, `--qwen-gdn 16` for memory, memory and context limits). Operator settings qualify too: ports, API key, paths, logging. A flag that offers no real choice is bloat: a developer A/B switch, a kill switch for an adopted default, a rejected or never-measured experiment, a flag that does nothing, two flags that set the same thing, a flag whose every useful value is the default. A test that needs to force an arm gets a test seam or a temporary env knob ([envvar](envvar.md)), not a flag.

Precedence: an explicit flag outranks `model-settings.json`, which outranks the default ([server-lifecycle](server-lifecycle.md#settings)). A flag that mirrors a settings key adds the precedence and nothing else; that is not bloat by itself.

The map is the code's: every argument the parsers accept, at `main` 393228b9 less the flags listed under [Removed](#removed) (the parse-site line numbers below are 393228b9's and drift). `main.zig` is the one parser for `run`, `serve` and the bare `sushi [options]` form (`--drop-expert`, which two archs take, is declared in `arch/flags.zig`; the flags only one arch takes, `--qwen-gdn`, `--mtp-head-kv-quant`, `--ds41-mlx-engine`, `--prefill-chunk-max` and `--prefill-chunk-min`, and the `repack` subcommand are declared in that arch's `<arch>_flags.zig` and parsed through `arch/flags.zig`; `--help` is assembled in `help.zig`); `launch`, `update`, `kld`, `bench` and `convert` parse their own. `pull` and `list` take no flags and reject extra arguments.

**Reading the columns.** *default → effect* ends with the parse site. *who* is `user` (a tradeoff), `machine` (fits a Mac), `operator` (port, auth, paths, logging), `dev` (A/B, debug, bench), `test` (only a test needs it), `dead` (no effect left). *documented* names `help` (`sushi --help` or the subcommand's), `usage` (`docs/usage.md`), `README`, the topic docs, and how many `tests/` scripts pass it (`scripts/` counted apart); *hidden* means parsed but absent from `--help`. *recommendation* starts with `keep`, `cut`, `merge` (names the target) or `owner call` (the evidence that decides it is under [Owner calls](#owner-calls)).

**Summary.** 137 rows: 60 shared by `run`, `serve` and the bare form, 77 in `run`, `launch`, `update`, `kld`, `bench` and `convert`. By who: user 34, operator 33, machine 21, dev 48, dead 1. By recommendation: keep 130, cut 4, owner call 3. Among the 60 shared rows: keep 54, cut 4, owner call 2.

## Serving, network and auth

| flag | default → effect | who | documented | recommendation |
|---|---|---|---|---|
| `--serve` | off → HTTP server mode; the headless `--serve --model-dir` form is what the app launches (main.zig:620) | operator | help, server-lifecycle; 123 tests | keep: the app depends on it; overlaps the `serve` subcommand only in spelling |
| `--host` | `127.0.0.1` → bind address, `0.0.0.0` opens the LAN (main.zig:617) | operator | help, server-lifecycle; 52 tests | keep |
| `--port` | `12345`, or `server.port` of `model-settings.json` → bind port, 1..65535 (main.zig:614); pins that key, reported locked | operator | help, server-lifecycle; 139 tests | keep |
| `--api-key` | none → required on every request, loopback exempt; an empty value exits with an error (main.zig:728) | operator | help, server-http-apis; 2 tests | keep |
| `--api-key-strict` | off → also require the key from loopback (main.zig:732) | operator | help; 1 test | keep: embedders on shared machines |
| `--api-key-env` | none → read the key from a named env var so argv does not carry it; an unset or empty variable exits with an error before anything loads (main.zig:734) | operator | help, envvar; 0 tests | keep: the only way to keep the key out of the process table |
| `--no-metrics` | off → turns off Prometheus `/metrics` and `/metrics.json`, which are ON by default; `POST /metrics/enable` turns them back on at runtime | operator | help, server-http-apis, usage | keep |
| `--metrics` | accepted and does nothing (metrics are on by default); kept so existing launch lines still start | operator | help | keep as a no-op alias; cut at the next major version |
| `--max-concurrent` | unset → every model's `max_concurrent`: the requests of that model that run at once (the next waits in the queue), and the conversations its RAM prefix cache keeps; unset, the model's key, else the settings file's `server.max_concurrent`, else 1; given, it pins both keys; a value above a model's own batch width (`arch_sched.rowCap`) is held to it with a load line, and a model that owns its decode state serves one at a time whatever the value; outranks the `max_concurrent` settings key | user | help, usage, server-lifecycle | keep |
| `--parent-pid` | none → exit when that pid dies (main.zig:811) | operator | help, server-http-apis; 1 test | keep: for a host that embeds the engine |
| `--timeout` | `300` → stall timeout in seconds, 0 = none (main.zig:690) | operator | help, server-http-apis; 1 test | keep |
| `--no-prevent-sleep` | off → allow idle sleep during inference (main.zig:697) | operator | help; 1 test | keep |
| `--gpu-warm-secs` | `60` → keep the GPU awake this long after a request (main.zig:953) | machine | help, server-lifecycle; 0 tests | keep: a power-against-latency choice |
| `--no-tool-autocorrect` | off → stop coercing tool-call arguments to the schema's types; a tag dialect's values then ship as strings (main.zig:706) | dev | help, server-tool-calling; 0 tests | cut: kill switch of an adopted default, no test, no measurement |
| `--no-update-check` | off → never ask GitHub for a newer release or Hugging Face for a pack revision; pins the settings keys `server.update_check` and `server.pack_update_check` off, reported locked (main.zig:818) | operator | help, server-lifecycle; 3 tests | keep |
| `--no-continue-after-thought` | off → a reply that ends its turn with only its thinking (no answer, no tool call) is returned as it is, not continued once after its closed think block; settings twin `server.continue_after_thought` (Settings › Replies, on by default), the flag pins it off, locked | operator | help, server-tool-calling; settings api and served tests | keep: owner's switch for 1.7.2 |

## Model, memory and context

| flag | default → effect | who | documented | recommendation |
|---|---|---|---|---|
| `--model` | `~/.sushi/models` default → model directory (main.zig:611) | operator | help, usage; 135 tests | keep |
| `--model-dir` | none → repeatable discovery root, up to 8 (main.zig:916) | operator | help, server-lifecycle; 27 tests | keep; the settings-file key `server.models_dir` is the default folder when no flag is given (a flag outranks it) |
| `--max-resident-models` | `3` → cap on loaded models, at least 1 (main.zig:933) | machine | help; 5 tests | keep |
| `--max-resident-mem` | `auto` = 80% of the wired limit → cap on summed resident bytes; `auto` wherever it stands means auto, `0` lifts the cap (main.zig:939) | machine | help, server-lifecycle; 0 tests | keep |
| `--idle-evict-secs` | off (`0` also means off) → unload a model idle this long (main.zig:959) | machine | help; 1 test | keep |
| `--ctx-size` | model max → context length; `0` is the same as leaving it out, the model's default (DeepSeek-V4.1: 1,000,000 when the bill admits it); a value above the model's window, under its `yarn_factor` and `--config-overrides`, is refused by name at load; also `ctx_size` in settings (main.zig:663) | machine | help, usage, README; 40 tests | keep |
| `--config-overrides` | none → JSON deep-merged into every model's `config.json`, e.g. YaRN extension (main.zig:666) | user | help; 0 tests | keep: the context-extension lever; add a test |
| `--vision-bf16` | off: a bf16 tower is requantized to affine 8-bit at load; set keeps it as stored, billed as stored (DeepSeek-V4.1 +0.47 GB, Qwen +0.30 GB) → users who want the stored tower's exact image quality; no effect with `--no-vision` or on a tower not stored bf16 (GLM); no settings key | machine | help; 4 tests | keep |
| `--vision` / `--no-vision` | tower loads on a resident model and on DeepSeek-V4.1, not on any other streamed one → force it on or save its memory; also `vision` in settings (main.zig:693) | machine | help, README, topic docs; 17 tests | keep |
| `--skip-mem-preflight` | off → bypass the free-RAM check before a load (main.zig:699); settings twin `server.skip_mem_preflight` (Settings › Memory), the flag pins it on, locked | machine | help, engine-memory-admission, server-lifecycle, qwen4-perf; unit tests | keep: the refusal text names it; the M2 Max runs need it |
| `--wired-margin-gib` | `1` → headroom under `iogpu.wired_limit_mb`, 0..32 (main.zig:898); settings twin `server.wired_margin_gib` (Settings › GPU memory), the flag outranks it, locked | machine | help, README, engine-memory-admission; 0 tests | keep |
| `--ssd-budget-gb` | none → stream experts from SSD within a weights budget: trunk, MTP head, vision tower and the routed experts with their stream buffers; the KV cache, prefill and the static bill's arena sit beside it (DeepSeek-V4.1 with no flag or setting: 80 on a 96 GB Mac, 96 on 128 GB (108 with `iogpu.wired_limit_mb` at 120000 or more), fully resident on 192 and 256 GB, stepped down to the Mac's limits; any other RAM size requires it); also `ssd_budget_gb` in settings (main.zig:985) | machine | help, README, engine-expert-streaming; 9 tests | keep |
| `--ssd-prefetch` | `0` (off) → the percent (0..100) of this Mac's maximum SSD read rate, measured at load, that a streamed DeepSeek-V4.1 load's expert reads (the misses a route waits for and the prefetch's together) may use; `0` = no prefetch (no probe, thread or pool); also `ssd_prefetch` in settings, ignored with a log line on other archs; every other arch refuses the flag at load (`archFlagRefusal`) ([dsv41-arch](dsv41-arch.md#stq)) | machine | help, usage, dsv41-arch, engine-expert-streaming; 6 tests, 1 script | keep: owner call; off by default, 65 is the tuned cap on a fast SSD |
| `--expert-pick-tolerance` | `0` exact → swap a missed streamed expert for a cached one within n, 0..0.6 (main.zig:904); engages on rate-grouped layers too (DeepSeek STQ, any group's pool); does nothing on streamed GLM | user | help, README, engine-expert-streaming; 2 tests | keep: a measured speed-for-exactness tradeoff |
| `--expert-cache-bias` | `0` exact → score an expert the layer's cache lacks n lower in a decode-width pick, 0..2 (refused by name outside it, in the CLI, the settings file and the API; the web UI's toggle starts its slider at 0.2; each model's value is in their own router units); DeepSeek-V4.1, Qwen3.8 and Hy4-Flash STQ layers only (`ExpertStreamTraits.cache_bias`; Hy4 in sigmoid units) (another arch's load keeps it 0), the weights stay unbiased and DeepSeek's chain stays queued; ignored (with a log line) under `--expert-pick-tolerance`; `sushi kld compare` takes it, `capture` refuses it; the settings twin is `expert_cache_bias` (the flag pins it and locks the field), resolved per load by `ModelConfig.expertCacheBias` | user | help, engine-expert-streaming, server-lifecycle, web UI; 9 tests | keep: a speed-for-exactness tradeoff that keeps the queued chain |
| `--drop-expert` | `0` off → never load, bill, cache or pick the n least-used routed experts of every layer, ranked by the pack's `expert_usage.json`; a multiple of 8; a streamed quantized pack of DeepSeek-V4.1 or Qwen3.8 takes it, every other load refuses it (`archFlagRefusal`); a drop that would empty a rate group keeps its most-used expert and drops the next least-used, the load line says how many; `sushi kld compare` takes it, `capture` refuses it ([dsv41-arch](dsv41-arch.md#drop-expert)) | user | help, dsv41-arch, qwen4-arch, engine-expert-streaming, pack-format; 19 tests | keep: frees expert bytes for re-routed picks; answers change, so score it with `sushi kld compare` |
| `--ds41-mlx-engine` | off (decode on Sushi Cooler, the engine of our own, for every DeepSeek pack: STQ or the release's own) → DeepSeek-V4.1 decodes (one row, DSpark draft and verify rows, forwards of 16 rows or fewer, the sampled verdict) on MLX instead; no value; the settings twin is `ds41_cooler` (default true; the flag pins it to false and locks the checkbox); a model of another arch loads as it would without it, its load saying the flag has no effect on it (`arch_flags.coolerOffIgnoredLines`; owner, 2026-11-15: each arch's opt-out applies to its own arch only); the parser option comes from the arch's `cooler.opt_out`; the load line names the side and why ([engine-own-forward](engine-own-forward.md#where-it-serves)) | user | help, usage, server-webui, server-lifecycle, dsv41-arch, engine-own-forward, README, CHANGELOG; 4 tests, 1 script | keep through 1.9 (owner, 2026-11-18: the MLX opt-outs stay through 1.7, 1.8 and 1.9; 2.0 is Sushi Cooler only), then cut with `ds41_cooler` at 2.0 |
| `--loop <dir>`, `--no-loop`, `--loop-depth <T>` | auto-loads bundled adapter (`<exe-dir>/adapters/r5a-000300` or `<exe-dir>/loop-adapter`) at depth 2 when present, else off → DeepSeek-V4.1 runs a looped core (`sushi-dsv41-loop-v1` export: `loop.json`, `entry.safetensors`, `core/`, `coda/` LoRA) T passes (1..8; default 2 for bundled auto-load, else the trained passes; `--no-loop`, `--loop off`, or `--loop-depth 1` disables auto-load and runs the stock model); the load runs on MLX (`coolerGap`); route speculation, the expert prefetch and DSpark verifies run through every pass; `kld capture/compare` take both ([dsv41-arch](dsv41-arch.md#loop)) | research (looped-decoder evals) | help, dsv41-arch; 3 model tests, 4 host tests | experimental, branch `exp/dsv41-loop` |
| `--loopcd-omega <w>`, `--loopcd-ref first\|prev` | `0` off, `prev` → with `--loop` past one pass, LoopCD-Hidden: the coda reads `rms_match(m + w (m - r), m)` for the last pass's output `m` and the first pass's (`first`) or the one before the last (`prev`) `r`, per (row, stream) over `dim`; w in 0..4; only a thinking request's rows (`ForwardCtx.thinking`, the server's resolved `enable_thinking`), every row of `sushi kld`; a direct request runs the plain loop and neither restores nor stores a prefix-cache state, and the SSD namespace takes `-cd<w><ref>`; refused without `--loop` or below two passes ([dsv41-arch](dsv41-arch.md#loop)) | research (looped-decoder evals) | help, dsv41-arch; 3 model tests, 3 host tests | experimental, branch `loop-dsv41-181-loopcd` |
| `--dspark-join <n>` | `3` → on a DeepSeek-V4.1 load that joins rows (`serves_rows`: fully resident on Sushi Cooler, or `--loop` from `--max-concurrent 2`), a DSpark request decodes as a plain row of the joined forward while n of the model's requests decode, itself included (`dsv41_sched.rows_company_min`), else it drafts alone; 2..16, refused by name outside; the bytes are the same either way, only who drafts changes ([dsv41-arch](dsv41-arch.md#concurrency)) | machine | help, dsv41-arch; 2 tests | experimental, branch `loop-speed-joined`: the crossover from the gate's c = 2 arms |
| `--qwen-mlx-engine` | off → Qwen3.8 (`qwen4_exp`) decodes on MLX instead of Sushi Cooler; no value; the settings twin is `qwen_cooler` (default true; the flag pins it to false and locks the checkbox); a model of another arch loads as it would, its load saying the flag has no effect on it; only an STQ pack and the BF16 checkpoint run on Sushi Cooler (`qwen4_cooler.Format`), by default (`qwen4_cooler.coolerGap`); the load line names the side and why | user | help, usage, server-webui, server-lifecycle; 3 tests, 1 script | owner, 2026-11-16: the Qwen opt-out is this flag plus a web UI setting |
| `--prefill-chunk-max` | the model's start width (Qwen `4096`, GLM and MiMo `2048`, DeepSeek `8192`; Hy4-Flash `4096`, `hy4_config.default_chunk`; raised to a wider `--prefill-chunk-min`; `settings_resolve.defaultChunkMax`) → the widest prefill chunk on every model: 512, 1024, 2048, 4096 or 8192 rows, any other refused by name (the flag, the settings file and the API); a per-request model starts each request there and steps down to the min, a load-time width is capped by it, and a static-bill load (Hy4-Flash) takes the widest rung down to the min whose arena fits beside the context (`bills.fixStaticPrefillChunk`, D4); declared in `arch/flags.zig`; settings twin `prefill_chunk_max`, a list of the five in the web UI (the flag pins it and locks the field) | machine | help, usage, engine-memory-admission; tests | keep |
| `--prefill-chunk-min` | `512` → the narrowest chunk on every model, one of the same five rungs (any other refused by name); a request never steps below it, a load whose memory sizes its width below a given min refuses by name (`bills.loadChunkWithin`), and a named min above the width the arch can run (MiMo qk 192: 4096; non-long-context-gated hd-256 MoE: 4096) refuses the load by name (`settings_resolve.chunkBounds`), from the file a refusal the next load retries, and a settings save that would leave one is refused (`model_settings.Fit.prefill_chunk_ceiling`); equal to the max it pins the width and turns the adaptive width off; above the max exits with an error before anything runs; settings twin `prefill_chunk_min` | machine | help, usage, engine-memory-admission; tests | keep |
| `--prefill-decode-share` | `0.25` → target decode share of wall time during another request's prefill, 0..0.9 (main.zig:910) | user | help, server-lifecycle; 1 test | keep: latency of live streams against prefill speed |

## KV and attention

| flag | default → effect | who | documented | recommendation |
|---|---|---|---|---|
| `--kv-quant` | `8` → KV scheme 8, 6, 4 or 16 (`off` = BF16; GLM takes 8, 6 and 16); also `kv_quant` in settings and per request (main.zig:972); DeepSeek-V4.1 refuses it at load (a settings value is ignored with one log line) | user | help, usage, engine-kv-cache; 21 tests | keep |
| `--qwen-gdn` | `32` → GatedDeltaNet state width in bits, `32` (f32) or `16` (bf16), Qwen only (DeepSeek-V4.1 refuses `16` at load); the decay gate is f32 either way (main.zig:830) | machine | help, usage, engine-kv-cache, quality-kld; 3 tests (parse, config, boot line) | keep: the 32, 48 and 64 GB recipes pass `16` to halve the state per checkpoint (about 54 MB each); against the f32 default the bf16 state (arm b) is about 2% faster on 4-stream aggregate and its KLD is inside the noise ([qwen4-kld](qwen4-kld.md#gdn-f32-teacher), [qwen4-perf](qwen4-perf.md#gdn-f32-cost)) |
| `--mtp-head-kv-quant` | off → Qwen's MTP head KV follows `--kv-quant`; no effect on MiMo; DeepSeek-V4.1 refuses it at load (main.zig:762) | machine | help, usage, README, engine-mtp; 0 tests | keep: the long-context memory bills use it |

## Speculation (MTP, prompt lookup, drafter)

| flag | default → effect | who | documented | recommendation |
|---|---|---|---|---|
| `--mtp` / `--no-mtp` | passing both exits with an error; on for Qwen and MiMo, and for DeepSeek-V4.1's DSpark, off for GLM → force the head on (required for a streamed pack) or off; also `mtp` in settings (main.zig:754) | user | help, usage, engine-mtp; 22 tests | keep |
| `--mtp-min-depth` | `1` → fewest tokens a round drafts, 1..8; DeepSeek-V4.1: DSpark verifies at least min + 1 rows (above 1 it takes no plain step or back-off; past the 5-draft block it clamps) | machine | help, engine-mtp; 5 tests | keep: depth range is a property of the chip; launch-only by design |
| `--mtp-max-depth` | adaptive, up to 8 on eligible M5 → most tokens a round drafts, 1..8; DeepSeek-V4.1: caps DSpark at max + 1 verified rows (the block is 5 drafts, a larger `--mtp-min-depth` or `--mtp-max-depth` is refused at load naming the flag and the 5) | machine | help, engine-mtp; 5 tests | keep |
| `--max-mtp-ctx` | `0` no ceiling → MTP off past n context tokens (main.zig:790) | machine | help, `/props`; 0 tests | owner call |
| `--no-mtp-lookup` | off → drop prompt-lookup drafts inside MTP rounds and GLM DFlash2 chains (cli.zig:708) | dev | help, engine-mtp; 2 tests | cut: kill switch of an adopted default; one arm per boot is why a bench wants it |
| `--drafter` | none → path of a DFlash2 assistant stored elsewhere (GLM, Qwen3.8-Flash-Next); on Qwen3.8-Flash-Next it is the only way to run DFlash2, a drafter beside the pack is ignored and MTP stays the default (main.zig:719); a load on Sushi Cooler refuses it by name (DFlash2 runs on MLX only) | operator | help, usage, glm5-arch, qwen4-arch; 7 tests | keep |
| `--drafter-min-depth` / `--drafter-max-depth` | Qwen3.8-Flash-Next: `2` / `8` → the verifier rows (t1 plus drafts) a DFlash2 round may carry, the round choosing within them from the drafter's confidence; equal values pin one count. GLM-5.3-Flash: the same, `2` / `8`, chosen from the assistant's tree. Integers 2..16 (the load refuses a value past the arch's limit: 8 on GLM, the assistant's block, at most 9, on Qwen); a bad value or a min above the max exits before any load, a model without a drafter logs that they are ignored (main.zig) | machine | help, qwen4-arch, glm5-arch; 3 tests | keep: the best row count is a property of the chip's verify cost; mirrors `--mtp-min-depth`/`--mtp-max-depth` |
| `--no-drafter` | on when the assistant is found → never load it, saves its memory (main.zig:752) | machine | help; usage, glm5-arch; 9 tests | keep |

## Prefix cache

| flag | default → effect | who | documented | recommendation |
|---|---|---|---|---|
| `--prefix-cache-mem` | off → RAM retention with this byte budget, `0` or `off` keeps it off (main.zig:843) | machine | help, usage, engine-prefix-cache; 19 tests, 2 scripts | keep |
| `--prefix-cache-disk` | min(sized + 2 GiB, 20 GiB, free - 4 GiB) → SSD tier budget, `0` or `off` disables (main.zig:854) | machine | help, usage, engine-prefix-cache; 16 tests, 2 scripts | keep; also the settings-file key `server.prefix_cache_disk_gb`, edited from the web UI (a flag outranks it) |
| `--ssm-checkpoint-max` | `16` → checkpoint states held in memory per entry (the SSD restore points are never thinned by it), `0` unlimited (main.zig:895) | dev | help; 2 tests, 2 scripts | cut: the scripts pass the default and the cache byte budget already bounds it |

## Sampling and reasoning defaults

| flag | default → effect | who | documented | recommendation |
|---|---|---|---|---|
| `--max-tokens` | at least 1; `100` offline; serve: default for requests that omit it, else the model's `max_tokens` setting, else the architecture's (DeepSeek-V4.1: 256,000), else 32768 (main.zig:649) | operator | help, usage; 9 tests | keep |
| `--temp` | at least 0; `0` offline; serve: default temperature before `generation_config.json` (main.zig:653) | operator | help, usage; 2 tests | keep |
| `--top-p` | above 0, at most 1; model config → serve default for requests that omit it (main.zig:657) | operator | help; 1 test | keep |
| `--top-k` | model config → serve default for requests that omit it (main.zig:660) | operator | help; 1 test | keep |
| `--preserve-thinking` | template default → keep every turn's thinking, `on` or `off`; also in settings (main.zig:876) | user | help, usage; 0 tests (settings test) | keep |
| `--think-penalty` | `0` off → lower overthinking-marker logits inside the reasoning span; also in settings (main.zig:868) | user | help, server-http-apis; 2 tests | keep |

## Logging, diagnostics and info

| flag | default → effect | who | documented | recommendation |
|---|---|---|---|---|
| `--log-level` | `info` → error, warn, info or debug (main.zig:802) | operator | help; 81 tests | keep |
| `--log-file` | `~/.sushi/logs/sushi-<port>.log` → path, or `off` (main.zig:808) | operator | help; 16 tests | keep |
| `--version` | prints app, MLX, mlx-c and NAX status and exits (main.zig:573) | operator | help; 2 tests, 1 script | keep: the app and `update` parse it |
| `--guest-manifest` | prints the host-check JSON and exits (main.zig:592) | operator | help; 2 tests | keep: `update` and the release gate run it |
| `--help` / `-h` | prints usage (main.zig:608) | operator | help; 5 tests | keep |

## Subcommands

`pull <model>` and `list` take no flags and `repack <pack>` takes only the four below; each rejects any other argument (`HF_TOKEN` is read from the environment); `pull` accepts only the `beamster` org. `serve` and `run <model>` take every flag above.

| flag | default → effect | who | documented | recommendation |
|---|---|---|---|---|
| `run`: `--think` | model default → reasoning effort, per model; outranks the effort table's default word (main.zig:623) | user | help, server-http-apis; 2 tests | keep |
| `run`: `--tool` | `off` → REPL tools: web, fetch, read files in the folder (main.zig:631) | user | help, server-http-apis; 1 test | keep |
| `run`: `--edit` | `off` → add `write_file` and `edit_file` inside that folder (main.zig:637) | user | help, server-http-apis; 2 tests | keep |
| `run`: `--prompt` / `-p` | none → one prompt and exit (cli.zig:2354) | user | help; 4 tests | keep |
| `run`: `--stream` | off → stream tokens with `--prompt` (main.zig:644) | user | help; 1 test | keep |
| `launch`: `--model` | the server's default → model id (launch.zig:867) | operator | help, usage; 0 tests | keep |
| `launch`: `--url` | `http://127.0.0.1:<port>` → server base URL (launch.zig:871) | operator | help; test_launch_cmd, test_zcode_launch | keep |
| `launch`: `--port` | `12345`, or `server.port` of `model-settings.json` → server port for the default URL (launch.zig:875) | operator | help; 0 tests | keep |
| `launch`: `--print` | off → write configs and print the script instead of running (launch.zig:879) | user | help, usage; test_launch_cmd | keep |
| `launch`: `--` | none → everything after goes to the agent (launch.zig:864) | user | help, usage; test_launch_cmd | keep |
| `update`: `--check` | off → report only (update.zig:709) | user | help; 1 test | keep |
| `update`: `--pre` | off → consider prereleases (update.zig:711) | user | help; 0 tests | keep |
| `update`: `--force` | off → update while a sushi of this install runs (update.zig:713) | user | help; 0 tests | keep |
| `update`: `--rollback` | off → swap `<install>.previous` back (update.zig:715) | user | help; 1 test | keep |
| `update`: `--relaunch --` | internal: the updater restarts the server with its argv (update.zig:717) | dev | not in help (internal); 1 test | keep: plumbing, not a user flag |
| `repack <pack>` | no flag → pair-major rewrite in place, resumable ([pack-format](pack-format.md#repack)) | operator | help, pack-format; tests in repack_stamp_test.zig, dsv41/repack_test.zig, hy4flash/hy4_repack_test.zig | keep: owner-approved subcommand |
| `repack`: `--pack-revision <id>` | none → stamp the pack with that revision: `config.json` `pack_revision` and `__metadata__["pack_revision"]` in every other shard; a pack-order STQ pack of an arch that declares `repack` is repacked first ([pack-format](pack-format.md#pack-revision-writer)) | operator | help, pack-format; repack_stamp_test.zig, test_repack_stamp.sh | keep: owner-approved |
| `repack`: `--shards <name-or-glob>` | all shards → stamp (or `--check`) only the matching ones; repeatable; a pattern matching nothing exits non-zero before a write | operator | help, pack-format; same tests | keep: owner-approved |
| `repack`: `--unstamped <shard>` | none → leave this shard without a stamp and list it in `config.json`; repeatable; a symlinked shard must be listed | operator | help, pack-format; same tests | keep: owner-approved |
| `repack`: `--check` | off → read only: every shard not unstamped carries the config's revision (and `--pack-revision`'s id when given) | operator | help, pack-format; same tests | keep: owner-approved |
| `kld`: `--model` | required → pack to score or capture (kld.zig:99) | dev | help, quality-kld | keep |
| `kld`: `--prompts` | required for capture → `standard4`, a fixture dir, `*.txt` dir or `.jsonl` (kld.zig:100) | dev | help, quality-kld | keep |
| `kld`: `--out` | required for capture → fixture output dir (kld.zig:101) | dev | help, quality-kld | keep |
| `kld`: `--fixture` | required for compare → teacher fixture dir (kld.zig:102) | dev | help, quality-kld | keep |
| `kld`: `--json` | none → compare writes the numbers here (kld.zig:103) | dev | help, quality-kld | keep |
| `kld`: `--label` | `sushi` → run label in the output (kld.zig:104) | dev | help, quality-kld | keep |
| `kld`: `--tokens` | `64` → greedy tokens captured per prompt (kld.zig:105) | dev | help, quality-kld | keep |
| `kld`: `--top-k` | `10` → top_k recorded in `baseline.json` (kld.zig:106) | dev | help, quality-kld | keep |
| `kld`: `--limit` | `0` all → first n prompts only (kld.zig:107) | dev | help, quality-kld | keep |
| `kld`: `--no-template` | off → feed raw prompt text (kld.zig:143) | dev | help, quality-kld | keep |
| `kld`: `--ctx-size` | model max → context override (kld.zig:108) | dev | help | keep |
| `kld`: `--kv-quant` | dense BF16 → KV scheme; the teacher adds no quantization of its own (kld.zig:109) | dev | help, quality-kld | keep |
| `kld`: `--qwen-gdn` | `32` → `16` scores a bf16-state student against the f32 teacher; a GLM capture refuses it (kld.zig:107) | dev | help, quality-kld; 2 tests | keep |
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
| `kld`: `--drop-expert` | `0` → compare only, the student drops n experts a layer by the pack's usage list; a capture refuses it (the teacher is exact) (kld.zig:112) | dev | help, dsv41-arch; 1 test | keep |
| `kld`: `--ssd-budget-gb` | none → the load's own budget (setting, else serve's RAM default); optional, for a box outside the RAM tiers or a model with no RAM default; never changes the KLD (kld.zig:111) | dev | help, quality-kld | keep |
| `kld`: `--ssd-prefetch` | none (0, off) → the same percent for the loaded pack; DeepSeek-V4.1 only (kld.zig) | dev | help, dsv41-arch; 1 test | keep |
| `kld`: `--expert-pick-tolerance` | `0` → compare only, lossy swap of a missed expert (kld.zig:113) | dev | help, quality-kld; 1 test | keep |
| `kld`: `--wired-margin-gib` | `1` → headroom under the wired limit (kld.zig:114) | dev | help | keep |
| `kld`: `--mtp` / `--no-mtp` | head not resident → keep the head loaded (kld.zig:145) | dev | help; quality-kld | keep |
| `kld`: `--layer-major` | off → native GLM BF16 teacher, or the DeepSeek-V4.1 calibration capture, in batches, layer by layer, resumable (kld.zig:151) | dev | help, quality-kld, glm5-arch | keep |
| `kld`: `--batch-windows` | from the budget → windows per layer-major batch (kld.zig:115) | dev | help, quality-kld | keep |
| `kld`: `--imatrix-windows` | all → layer-major imatrix covers the first n windows (kld.zig:116) | dev | help, engine-expert-streaming | keep |
| `kld`: `--pause-file` | none → layer-major idles while the file exists (kld.zig:117) | dev | help, quality-kld | keep |
| `convert vision-affine8`: `--model` | required → the encoded Hy4-Flash pack whose tower becomes affine 8 (encoder/cli.zig) | operator | help, encoder | keep |
| `convert vision-affine8`: `--out` | required → new folder on the pack's volume, refused when non-empty (encoder/cli.zig) | operator | help, encoder | keep |
| `convert exl3`: `--model` | required → source checkpoint directory (encoder/cli.zig) | user | help, encoder | keep |
| `convert exl3`: `--out` | required → new pack directory, refused when non-empty unless `--resume` (encoder/cli.zig) | user | help, encoder | keep |
| `convert exl3`: `--experts-k` | `2.5` → routed-expert rate, 1.5 to 8 in steps of 0.125 (encoder/cli.zig) | user | help, encoder | keep |
| `convert exl3`: `--expert-codebook` | `exl3-mcg` → `exl3-mcg`, `exl3-mul1`, `stq-std1`, `stq-spec1` or `stq-pair1`; `stq-std1` and `stq-spec1` need `--expert-codebook-table`, `stq-pair1` is window 16 at K1.5 to K4 (encoder/cli.zig) | user | help, encoder | keep |
| `convert exl3`: `--expert-codebook-table` | none → the named table a `stq-std1` or `stq-spec1` pack decodes with; `stq-pair1` defaults to `pair1-w16-v1` (encoder/cli.zig) | dev | help, encoder | keep |
| `convert exl3`: `--trunk-k` | `4` (Hy4-Flash `6`) → the rate of `--trunk stq`'s banks, K4, K5 or K6; Hy4-Flash's embedding and head take it too, DeepSeek-V4.1's trunk banks follow it (encoder/cli.zig) | dev | help, encoder | keep |
| `convert exl3`: `--drafter-k` | unset (the trunk's rate) → Hy4-Flash's DFly2 drafter banks, or DeepSeek-V4.1's DSpark trunk, at K4, K5 or K6 (encoder/cli.zig) | dev | help, encoder | keep |
| `convert exl3`: `--drafter-experts-k` | unset (K2) → DeepSeek-V4.1 only: the rate of DSpark's routed experts on the PAIR1 grid, 1.5 to 4 in steps of 0.125 (encoder/cli.zig) | dev | help, encoder | keep |
| `convert exl3`: `--trunk-codebook` | `stq-spec1` → the codec of `--trunk stq`'s banks and `lm_head`; refused without `--trunk stq` and for any codec but `stq-spec1` (encoder/cli.zig) | dev | help, encoder | keep |
| `convert exl3`: `--trunk-codebook-table` | `spec1-w15` → the table of `--trunk stq`'s banks; refused without `--trunk stq` and for any table but `spec1-w15` (encoder/cli.zig) | dev | help, encoder | keep |
| `convert exl3`: `--window` | `15` → trellis search window, 12 to 16 (encoder/cli.zig) | dev | help, encoder | keep: the window is part of the pack's stamp |
| `convert exl3`: `--calib` | built-in 64k mix → calibration text file (encoder/cli.zig) | user | help, encoder | keep |
| `convert exl3`: `--calib-tokens` | `65536` → calibration tokens, at least 2048 (encoder/cli.zig) | user | help, encoder | keep |
| `convert exl3`: `--calib-ids` | none → stored calibration token ids (little-endian u32), cut into the windows of `--calib-windows`; replaces `--calib` (encoder/cli.zig) | dev | help, encoder | keep |
| `convert exl3`: `--capture` | none → the `calib/` directory of a layer-major calibration capture; required for DeepSeek-V4.1, one of three with `--identity-hessian` and `--synthetic-codes` for Hy4-Flash, refused on any other arch (encoder/cli.zig) | dev | help, encoder | keep |
| `convert exl3`: `--calib-windows` | none → JSON list of the window lengths `--calib-ids` is cut into; each of the two needs the other (encoder/cli.zig) | dev | help, encoder | keep |
| `convert exl3`: `--rate-plan` | none → per-expert gate/up and down rates per layer, written as rate groups (encoder/cli.zig) | user | help, encoder | keep |
| `convert exl3`: `--fisher-dir` | none → per-layer output Fishers (`fisher-LL.npz`); routed experts take Fisher-weighted output scales (encoder/cli.zig) | dev | help, encoder | keep |
| `convert exl3`: `--trunk-from` | none → take every non-expert tensor from another pack of the same model; refuses `--trunk-bits`, `--trunk-group` and a rate-grouped pack (encoder/cli.zig) | user | help, encoder | keep |
| `convert exl3`: `--pin-pass` | `64` → positions on each side of the wrap the search's first pass covers, 16 to 128 in steps of 16; changes the pack bytes (encoder/cli.zig) | dev | help, encoder | keep |
| `convert exl3`: `--synthetic-codes` | off → Hy4-Flash only: random trellis codes and RMS-matched scales, no calibration; a dev pack stamped `synthetic` (encoder/cli.zig) | dev | help, encoder | keep: the loader and kernels are built against it while the real pack quantizes |
| `convert exl3`: `--identity-hessian` | off → Hy4-Flash only: every bank rounded against an identity Hessian, no capture; a correctness fixture (encoder/cli.zig) | dev | help, encoder | keep until Hy4's calibration capture lands |
| `convert exl3`: `--resume` | off → continue an interrupted conversion in `--out` (encoder/cli.zig) | operator | help, encoder | keep |
| `convert exl3`: `--batch` | `16` → routed experts quantized together per bank, 1 to 64; the pack bytes do not depend on it (encoder/cli.zig) | operator | help, encoder | keep |
| `convert exl3`: `--target` | `none` → `compensated`: routed experts round the compensated target, its BF16 path carried in the run one boundary at a time; `--target-boundaries` gives stored boundaries instead, refused beside an explicit `--target none` (encoder/cli.zig) | dev | help, encoder | keep: owner-approved 2026-10-19 to free the stored boundaries |
| `convert exl3`: `--target-boundaries` | none → the compensated target with the BF16 model's stored layer inputs (`boundary-LL.u16`) instead of the run's own; implies the target, refused beside an explicit `--target none` (encoder/cli.zig) | dev | help, encoder | keep |
| `convert exl3`: `--layer-cooldown` | `0` → Qwen, GLM and MiMo only (Hy4-Flash and DeepSeek-V4.1 refuse it): seconds of CPU and GPU idle after each written layer so the chassis cools; 0 is no rest, the pack bytes do not depend on it (encoder/cli.zig) | operator | help, encoder | keep |
| `convert exl3`: `--cpu-threads` | all cores → cap on the CPU count the encoder's pools are sized from, at least 1, clamped to the core count; the pack bytes do not depend on it (encoder/cli.zig) | operator | help, encoder | keep |
| `convert exl3`: `--factor-precision` | `64` → Hessian factor on the CPU in float64 (`64`) or on the GPU in float32 (`32`, changes the pack bytes; encoder/cli.zig) | operator | help, encoder | owner call |
| `convert exl3`: `--trunk` | `gptq` → the trunk re-rounded by GPTQ along the quantized path (`gptq`), taken as stored from `--trunk-from` (`stored`) or rounded to nearest (`rtn`) (encoder/cli.zig) | user | help, encoder | keep: owner's call, gptq the default |
| `convert exl3`: `--trunk-bits` | the model's served width (Qwen and MiMo 8, GLM 6) → trunk affine bits 2, 3, 4, 5, 6 or 8; `--trunk gptq` rounds 2, 4 and 8 only (encoder/cli.zig) | user | help, encoder | keep |
| `convert exl3`: `--trunk-group` | the model's served group (Qwen and MiMo 64, GLM 128) → trunk affine group 32, 64 or 128 (encoder/cli.zig) | user | help, encoder | keep |

## Cut list

Delete the flag, its parse arm, its help line and the code only its off arm reaches. Where a test needs the arm, that test gets a temporary env knob or a test seam first ([envvar](envvar.md)).

- **Serving**
  - `--max-concurrent`: only sizes a submit queue (`n + 32`) and the RAM prefix cache's count; decode batching is decided by the model. 21 tests and 2 scripts pass it, so drop the argument there in the same landing; `/props max_concurrent` and the boot line go with it.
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
| `--ssm-checkpoint-stride` | a fixed 256 (`server.SSM_CHECKPOINT_STRIDE_DEFAULT`); only tests move it |
| `--expert-cache-gb` (also `kld`) | `--ssd-budget-gb` |
| `--embedding-max-length` | the model's window |
| `--logit-bias-file` | request `logit_bias`; the `logit_bias_file` key in `model-settings.json` stays (a settings twin, left alone) |
| `--mtp-typical`, `--mtp-tokenv3`, `--mtp-greedy-tail` | nothing: once drafts and verify rows draw at the position they predict, MTP has one acceptance rule, the exact one (argmax at temperature 0), and seeded sampled output repeats. The lossy typical and TokenV3 rules, the greedy tail, their settings keys `mtp_acceptance` and `mtp_greedy_tail` and their Settings controls are gone; a `model-settings.json` that still holds either key loads with one warning naming it (`model_settings.removed_model_keys`) |

## Owner calls

What would decide each.

- `--max-mtp-ctx`: whether the adaptive speculate-or-serial vote (on by default) already switches MTP off at the contexts a ceiling would, on the M1/M2/M5 long-context ladders. Run `--max-mtp-ctx n` against the default with the vote on; cut if the vote covers every chip.

## Help and parse mismatches

Every flag the parsers accept is in `--help` (the subcommand's for `kld`, `update`, `launch`), except `update --relaunch`, which the updater passes to itself to restart the server and which is internal on purpose (a comment in `update.zig` says so). `kld` keeps its value flags in one table (`kld.value_flags`) that a unit test checks against its usage text; `main.zig` parses with an if-chain, so its help is checked by reading, not by a test.

A bad value for a numeric launch flag (`--port` outside 1..65535, `--temp` below 0, `--top-p` outside (0, 1], `--max-tokens` below 1 included), an unknown `--log-level`, an `--api-key` that is empty or an `--api-key-env` naming an unset or empty variable (a key that would leave the server open), `--mtp` together with `--no-mtp`, `--max-concurrent` below 1, `--prefill-decode-share` outside 0..0.9, and `--tool` outside `sushi run` or `--stream` without `--prompt` exit with an error naming the flag and the value, before any model loads. A value-taking flag never takes the next `--flag` as its value: it reports the flag as missing its value. A subcommand's parse failure is a sentence from `cli_error.describe`, never a raw Zig error name. Every error that ends a command prints a line: `describe` has a sentence for every error (never null), so a site that returns an error without logging first still exits with one, at the price of a short repeat after a logged refusal. `sushi pull`, `sushi list`, `sushi run`, `sushi launch` and `sushi repack` print their usage on `--help`/`-h` and reject extra arguments.
