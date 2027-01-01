# Launch flags

A launch flag exists for a real user tradeoff (`--kv-quant`, `--expert-pick-tolerance`, `--expert-cache-bias`), a machine fit (`--memory-budget-gb`, `--weight-budget-gb`, `--mtp-min-depth`/`--mtp-max-depth`, `--qwen-gdn`, context and chunk bounds), or an operator control (bind address, auth, paths, logging). A flag that offers no real choice — a kill switch for an adopted default or a dead A/B knob — belongs on the [Cut list](#cut-list), not the CLI; test-only arms belong in a test seam or temporary env var ([envvar](envvar.md)).

**Precedence:** request body > explicit launch flag > `~/.sushi/model-settings.json` > built-in default ([server-lifecycle](server-lifecycle.md#settings)). Passing a flag that has a settings twin pins that key locked in `/v1/settings` and the Web UI.

**Parser & `--help` coverage:** `src/cli_flags.zig` parses `serve`, `run <model>`, in-process `bench --model`, and bare `sushi [options]` via an exhaustive switch over `flag_value.LaunchFlag` (`src/flag_value.zig`), delegating looped-decoder options to `src/loop_spec.zig` and architecture/shared options (`--drop-expert`, `--prefill-chunk-max`, `--prefill-chunk-min`, and arch-owned options) to `src/arch/flags.zig` across all 3 registered architectures (`qwen4`, `dsv41`, `mistral5`). `src/help.zig` verifies at compile time that every `in_help` `LaunchFlag`, every `arch_flags.options` entry, and every `settings_schema.zig` CLI flag appears in `--help`. Subcommands `pull`, `list`, `launch`, `mcp`, `update`, `repack`, `memory-bill`, `kld`, and `bench` have dedicated parsers; conversion lives in the standalone zero-MLX `bento` binary (`src/bento_main.zig` → `src/bento/cli.zig`).

---

## Serving, network, auth & MCP

| Flag | Default / range | Effect & settings twin | Status |
|---|---|---|---|
| `--serve` | off | Start HTTP server mode (also implied by `sushi serve` and `sushi run <model>`). | keep |
| `--host <ip>` | `127.0.0.1` | Bind address (`0.0.0.0` exposes LAN). | keep |
| `--port <n>` | `12345` (`1..65535`) | Bind port; falls back to `server.port`. Pins `server.port`. | keep |
| `--alias <name>` | none (`1..256` B) | Override the launch model's served ID in `/v1/models`, `/props`, `X-Sushi-Model`, and response `"model"` fields. Requires `--model` or `sushi run <model>` in serve mode; refused with `--prompt` or `bench --model`. | keep |
| `--mcp-port <n>` | `0` / `off` (`0..65535`) | Loopback HTTP MCP port on `127.0.0.1` (`POST /mcp`); falls back to `server.mcp_port` (`12346` when enabled). Must differ from `--port`. Pins `server.mcp_port`. | keep |
| `--mcp-root <dir>` | off | Workspace root enabling confined file reads and built-in Sushi coding workers on the HTTP MCP listener. Pins `server.board.workspace_root`. | keep |
| `--mcp-legacy-tools` | off | Advertise the legacy 14-tool list in MCP `tools/list` instead of the default 2-tool (`board` + `fleet`) surface; legacy names stay callable on `tools/call` either way. | keep |
| `--fast-model <id>` | primary model | Optional model ID for background tasks (e.g. agent context compaction); autoloads only if RAM headroom fits without evicting the primary model. Pins `server.board.fast_model`. | keep |
| `--api-key <token>` | none (non-empty) | Require auth on every request except `/health` (loopback exempt unless `--api-key-strict`). Empty value refused. | keep |
| `--api-key-env <VAR>` | none | Read `--api-key` from env var `VAR` so argv does not expose it; unset/empty `VAR` refuses startup. | keep |
| `--admin-key <token>` | none (non-empty) | Require auth on admin, settings, model-control, and download routes from every peer including loopback (also unlocks remote downloads) while keeping inference keyless unless `--api-key` is set. Empty value refused. | keep |
| `--admin-key-env <VAR>` | none | Read `--admin-key` from env var `VAR`; unset/empty `VAR` refuses startup. | keep |
| `--api-key-strict` | off | Require the key from loopback too. Refused at startup unless `--api-key`, `--api-key-env`, `--admin-key`, or `--admin-key-env` is set. | keep |
| `--no-metrics` | off (metrics on) | Disable `GET /metrics` and `/metrics.json` (`POST /metrics/enable` re-enables at runtime). | keep |
| `--metrics` | no-op | Accepted for backwards compatibility (metrics are on by default). | deprecated (cut in 2.0) |
| `--max-concurrent <n>` | `1` (`1..4096`) | Per-model concurrent request slots and RAM prefix-cache conversation slots; falls back to `<model>.max_concurrent`, then `server.max_concurrent`, then `1`. Clamped to the model's `arch_sched.rowCap` (settings file cap `64`). Pins both keys. | keep |
| `--timeout <n>` | `300` (`>= 0`, s) | Stall timeout: abort a request after `n` seconds with no token generated (`0` = none). | keep |
| `--no-prevent-sleep` | off | Allow macOS idle sleep during inference and model loads (display sleep is always allowed). | keep |
| `--gpu-warm-secs <n>` | `60` (`>= 0`, s) | Keep the GPU awake for `n` seconds after the last request (`0` = off). | keep |
| `--no-tool-autocorrect` | off | Disable schema-typed coercion of parsed tool-call arguments. | cut |
| `--no-update-check` | off | Disable GitHub release and Hugging Face pack-revision checks. Pins `server.update_check` and `server.pack_update_check` off. | keep |
| `--no-continue-after-thought` | off | Return a thinking-only turn as-is instead of closing `<think>` and continuing once. Pins `server.continue_after_thought` off. | keep |

## Model, memory, context & streaming

| Flag | Default / range | Effect & settings twin | Status |
|---|---|---|---|
| `--model <dir>` | none | Path to model directory (`sushi serve` defaults to discovery over `~/.sushi/models`). | keep |
| `--model-dir <dir>` | `~/.sushi/models` | Repeatable discovery root (up to 8 folders; scanned in order, first wins). Pins `server.models_dir` (first folder). | keep |
| `--hf-cache` | off | Also discover models read-only from the Hugging Face Hub cache (`$HF_HUB_CACHE`, `$HF_HOME/hub`, `$XDG_CACHE_HOME/huggingface/hub`, `~/.cache/huggingface/hub`). Pins `server.hf_cache`. | keep |
| `--max-resident-models <n>` | `3` (`>= 1`) | Cap on simultaneously loaded models (LRU eviction before exceeding). | keep |
| `--max-resident-mem <sz\|auto>` | `auto` (80% wired) | Summed resident-bytes cap across loaded models (`KB`/`MB`/`GB` binary, `auto`, or `0` = off). | keep |
| `--idle-evict-secs <n>` | off (`0` = off) | Unload idle `.ready` models with zero active requests after `n` seconds. | keep |
| `--ctx-size <n>` | `0` (model max) | Maximum context length (`0` = model default); values above the model's window (after YaRN / `--config-overrides`) are refused at load. Pins `<model>.ctx_size`. | keep |
| `--config-overrides <json>` | none | JSON object deep-merged into every model's `config.json` (e.g. YaRN extension). Locks `<model>.yarn_factor` when RoPE fields are overridden. | keep |
| `--vision` / `--no-vision` | arch-dependent | Force vision tower on or off (conflict if both given). Streamed loads enable vision by default on DeepSeek-V4.1, Mistral 5, and Hy4.1-Flash (`vision_on_streamed = true`). Pins `<model>.vision`. | keep |
| `--vision-dynamic` / `--no-vision-dynamic` | off | Load the vision tower on demand from SSD on uncached images/videos and detach deterministically after encode (`0 B` resident at rest across all 4 arches, resident or streamed). Implies vision on unless `--no-vision` is passed (conflicts with `--no-vision` and `--no-vision-dynamic`). Pins `<model>.vision_dynamic`. | keep |
| `--vision-bf16` | off | Keep a BF16 vision tower as stored instead of requantizing to affine 8-bit at load (exact quality, higher memory). | keep |
| `--skip-mem-preflight` | off | Bypass the conservative free-RAM preflight before model load (can OOM-crash if genuinely over-committed). Pins `server.skip_mem_preflight`. | keep |
| `--wired <auto\|on\|off>` | `auto` | Pin loaded weights, expert slabs, and static Cooler arenas via `mlock(2)` on macOS (`auto`: best-effort + warn; `on`: fail load on `mlock` error; `off`: no pinning). | keep |
| `--wired-margin-gib <n>` | `0` (`0..32` GiB) | Extra unplanned headroom under `iogpu.wired_limit_mb` (`0` = auto: GPU floor + 512 MiB slack). Pins `server.wired_margin_gib`. | keep |
| `--memory-budget-gb <n[.d]>` | none (`0.1..512.0`) | Total RAM budget (`M`) in GiB (<= 1 decimal) for SSD expert streaming: weights + expert cache + scratch + planned KV/vision/serving all fit within budget. Composable with `--weight-budget-gb` (or `--ssd-budget-gb`) when `W <= M` (e.g. `--memory-budget-gb 53 --weight-budget-gb 42` reserves `11 GiB` for KV, prefill chunks, and concurrency). Pins `<model>.memory_budget_gb` only. | keep |
| `--weight-budget-gb <n[.d]>` | none (`0.1..512.0`) | Caps resident weights + streamed expert cache + scratch (`W`) in GiB (<= 1 decimal). Composable with `--memory-budget-gb` (`W <= M`) so `M - W` stays free for KV cache, prefill chunks, and concurrency. Cannot be combined with its alias `--ssd-budget-gb`. Pins `<model>.weight_budget_gb` (cross-locks `ssd_budget_gb`). | keep |
| `--ssd-budget-gb <n>` | none (`1..512`) | Backwards-compatible whole-GiB alias for `--weight-budget-gb`; emits a preference warning. Composable with `--memory-budget-gb` (`W <= M`), mutually exclusive with `--weight-budget-gb`. Pins `<model>.ssd_budget_gb` (cross-locks `weight_budget_gb`). | alias |
| `--engram-cache-rows <opt>` | `auto` | Rows per Engram/PLE table: `auto`, `off`/`0`, `256K`, `512K`, `1M`, `2M`, `4M`, `8M`, `16M`. Auto uses `4M` on `>= 256 GiB` DeepSeek-V4.1 (`1M` below), `1M` on `>= 48 GiB` Hy4.1-Flash (`0` below); Qwen4 PLE tiers by available RAM. Pins `<model>.engram_cache_rows`. | keep |
| `--engram-resident-scales <opt>` | `auto` | Keep DeepSeek-V4.1 Engram e8m0 scales in RAM: `auto` (RAM on `>= 256 GiB`, SSD below), `on` (`1`/`true`), or `off` (`0`/`false`). Pins `<model>.engram_resident_scales`. | keep |
| `--ssd-prefetch <n\|auto>` | `0` (`0..100`% or `auto`) | Share of measured SSD read bandwidth for streamed expert reads + prefetch on `prefetch = true` packs (DeepSeek-V4.1, Hy4.1-Flash; refused on others). `0` = off; `65` is typical on fast SSDs; `auto` = adaptive credit (starts at 65, range 10..100) that follows observed hit/waste/late outcomes. Pins `<model>.ssd_prefetch` via launch lock for both `<n>` and `auto`. | keep |
| `--expert-pick-tolerance <n>` | `0` (`0..0.6`) | Deprecated (warns on CLI; prefer `--expert-cache-bias`). Lossy, streamed packs only: swap a missed expert for the best cached expert with probability `>= (1 - n) * p_missed`. | deprecate |
| `--expert-cache-bias <lvl\|n>` | `off` | Lossy decode-width cache bias on all 4 streamed MoE arches (DSv4.1, Qwen 4, Mistral 5 Nano/Flash, Hy4.1 Flash): unified dimensionless log-weight tolerance `delta in [0, 2.0]` via preset `off\|verylow\|low\|medium\|high\|max\|auto` (`0.20/0.40/0.70/1.20/2.00`) or raw `0..2`. Sigmoid+bias routers (`DSv4.1`, `Mistral 5 Nano`, `Hy4.1 Flash`) apply `q05`-centered shifted-origin multiplicative scaling (`fma(s, exp(-delta), b - (1 - exp(-delta))*b0)`); logit routers (`Qwen 4`, `Mistral 5 Flash`) shift uncached logits by `-delta`. Every active preset auto-calibrates per layer from router flip gaps (v4 normalized ratios cached under `~/.sushi/cache/bias-auto/`), and `auto` (mandatory on all `cache_bias` arches) starts at `medium` (`0.70`) and walks strictly inside `[verylow (0.20), high (1.20)]` (never `max`; disabled under TP). In draft rounds of up to 16 rows each verify row shifts its delta by the drafter's confidence (sure tokens up, open ones down; not under TP, nor where several Qwen 4 requests draft together). Prefix caches isolate under `-cbias3-`. Ignored under `--expert-pick-tolerance`. Pins `<model>.expert_cache_bias`. | keep |
| `--drop-expert <n>` | `0` (mult of 8) | Never load, bill, cache, or route the `n` least-used routed experts per layer from `expert_usage.json` on `drop_expert = true` streamed packs (DeepSeek-V4.1, Qwen4); refused elsewhere. | keep |
| `--prefill-chunk-max <n>` | arch default | Widest prefill chunk rung: `512`, `1024`, `2048`, `4096`, `8192`, or `16384` rows. Static-bill Cooler defaults (`settings_resolve.defaultChunkMaxForMem`): DSv4.1 `2048`, Qwen4 `4096`, Hy4.1-Flash `8192` (widened up to `min(static_chunk_max, prefillStartWidth)` on `>= 384 GiB` RAM); Mistral 5 `8192`. Pins `<model>.prefill_chunk_max`. | keep |
| `--prefill-chunk-min <n>` | `512` | Narrowest prefill chunk rung (same 6 rungs). Equal to max pins a fixed chunk; above explicit max exits before load. Pins `<model>.prefill_chunk_min`. | keep |
| `--prefill-decode-share <s>` | `0.25` (`0..0.9`) | Target decode wall-time share during another request's prefill (never narrows chunks). | keep |

## KV cache & attention

| Flag | Default / range | Effect & settings twin | Status |
|---|---|---|---|
| `--kv-quant <mode>` | `8` (`16\|off\|0`, `8`, `6`, `4`) | KV-cache scheme (`16`/`off`/`0` = dense BF16; `8` = `sym_i8` gs=16, FP16 scales, zero bias, 576 B/tok per KV head at D=256, 432 at D=192; `6`/`4` = affine gs=64). Supported choices per arch: Qwen4 `16,8,6,4`; Mistral 5 `8` only (`sym_i8_gs16` DSA); Hy4.1-Flash `8` (default `sym_i8_gs16`, `704 B/tok/L`) or `16/off` (BF16); DeepSeek-V4.1 defaults to stock NVFP4 when omitted, accepts explicit `8` (`sym_i8_gs16` compressed KV, `576 B/row`), and refuses `4/6/16/off`. Qwen4 page offload requires 4, 6, or 16. Overridable per request; pins `<model>.kv_quant`. | keep |
| `--kv-offload <on\|off>` | `off` | **Experimental.** Spill KV-cache pages to SSD behind decode (supported on Qwen4, DeepSeek-V4.1, Mistral 5); D97 sizes the RAM slab pool (`kv_slab`) and refuses load if none fits. Pins `server.kv_offload`. | keep |
| `--kv-offload-dir <path>` | `$SUSHI_PREFIX_CACHE_DIR/kv_offload` or `~/.cache/sushi/kv_offload` | **Experimental.** Absolute directory for offloaded `.kvp` pages (fallback `/tmp/sushi-kv-offload`). Pins `server.kv_offload_dir`. | keep |
| `--qwen-gdn <32\|16>` | `32` | Qwen4 only: GatedDeltaNet recurrent state width (`32` = f32, `16` = bf16, halving checkpoint state ~54 MB each; decay gate stays f32). Refused on DeepSeek-V4.1. | keep |
| `--mtp-head-kv-quant` | off (`sym_i8_gs16` default on Mistral 5) | Quantize Qwen4 MTP head's own KV cache with `--kv-quant` (default dense BF16). On Mistral 5, MTP head KV uses `sym_i8_gs16` by default. Refused on DeepSeek-V4.1. | keep |

## Speculation (MTP & block drafters)

| Flag | Default / range | Effect & settings twin | Status |
|---|---|---|---|
| `--mtp` / `--no-mtp` | arch-dependent | Force native MTP / speculative head on or off (conflict if both given). On by default for Qwen4, DeepSeek-V4.1 (DSpark), Mistral 5 (native MTP), and Hy4.1-Flash (DFly2.1). Streamed packs that cannot serve their head refuse `--mtp`. Pins `<model>.mtp`. | keep |
| `--mtp-min-depth <n>` | `1` (`1..8`) | Minimum tokens drafted per MTP round. Loads refuse values above the arch cap (`mtpDepthCap`: Qwen4 `8`, Mistral 5 `7`, Hy4.1-Flash `7`, DSv4.1 `dspark.block`). Must be `<= --mtp-max-depth` and `<= --mtp-lookup-max-depth`. | keep |
| `--mtp-max-depth <n>` | adaptive (`1..8`) | Maximum tokens drafted per MTP round (EV planner up to `8` on eligible M5 NAX, else `6`; `SUSHI_MTP_ADAPTIVE=0` caps at `3`). Subject to the same arch `mtpDepthCap`. | keep |
| `--mtp-lookup-max-depth <n>` | follows `--mtp-max-depth` (`1..8`) | Maximum tokens drafted by a prompt-lookup copy round on autoregressive MTP (`qwen4`), independent of `--mtp-max-depth`. Strong copy matches (`suffix >= 32`) draft up to `min(mtpLookupDraftCap, n)`; weaker matches stay at `--mtp-max-depth`. Must be `>= --mtp-min-depth`. | keep |
| `--max-mtp-ctx <n>` | `0` (no ceiling) | Disable MTP speculative decoding past `n` context tokens (inclusive; outranks request `enable_mtp: true`). | owner call |
| `--no-mtp-lookup` | off (lookup on) | Disable prompt-lookup drafts inside MTP rounds. | cut |

## Prefix cache

| Flag | Default / range | Effect & settings twin | Status |
|---|---|---|---|
| `--prefix-cache-mem <sz>` | off (`0`/`off` or `<n>{KB,MB,GB}`) | RAM retention byte budget for idle prefix-cache entries (binary units). Outranks and pins both `server.prefix_cache_mem_gb` and `<model>.prefix_cache_mem_gb`. | keep |
| `--prefix-cache-disk <sz>` | on: `min(32*ctx*bpt + 2 GiB, 20 GiB, free - 4 GiB)` | SSD tier byte budget under `~/.sushi/kv-cache` (`SUSHI_PREFIX_CACHE_DIR`); `0`/`off` disables. Outranks and pins both `server.prefix_cache_disk_gb` and `<model>.prefix_cache_disk_gb`. | keep |
| `--ssm-checkpoint-max <n>` | `16` (`0` = unlimited) | Max SSM checkpoint states held in memory per prefix-cache entry (never thins SSD restore points). | cut |

## Sampling & output control

| Flag | Default / range | Effect & settings twin | Status |
|---|---|---|---|
| `--max-tokens <n>` | `100` offline (`>= 1`) | Offline token cap; in serve mode, default for requests omitting `max_tokens` (else model default, else engine default `32768`). Pins `<model>.max_tokens`. | keep |
| `--temp <f>` | `0.0` offline (`0..2`) | Offline sampling temperature; in serve mode, default before `generation_config.json` (else `1.0`). Pins `<model>.temperature`. | keep |
| `--top-p <f>` | model config (`(0, 1]`) | Serve-mode default `top_p` before `generation_config.json` (else `1.0`). Pins `<model>.top_p`. | keep |
| `--top-k <n>` | model config (`0..1000`) | Serve-mode default `top_k` before `generation_config.json` (else `0` = off). Pins `<model>.top_k`. | keep |
| `--preserve-thinking <on\|off>` | template default | Keep every turn's thinking (`on`) or only the latest user turn's (`off`) in templates reading `preserve_thinking` (Qwen3.8). Pins `<model>.preserve_thinking`. | keep |
| `--ban-script <off\|cjk>` | `off` | Suppress output tokens of a writing script (`cjk` blocks CJK ideographs, Kana, Bopomofo, and CJK/fullwidth punctuation) at model load while leaving input tokenization unchanged. Pins `server.ban_script`. | keep |

## Looped reasoning

Supported on Sushi Cooler for loop-capable architectures (`supports_loop`: DeepSeek-V4.1 and Qwen4 STQ/BF16); refused on unsupported architectures and incompatible combinations (`src/loop_spec.zig`, `src/loop_bundle.zig`; see [usage-loop](usage-loop.md)).

| Flag | Default / range | Effect & settings twin | Status |
|---|---|---|---|
| `--loop [<dir\|off>]` | off | Enable recurrent core passes using baked `<model-dir>/loop/` (when bare) or explicit `<dir>`; `--loop off` disables. Outranks and pins `<model>.loop`. | keep |
| `--no-loop` | off | Disable looped decoding and run the stock model. Refused with `--loop-depth >= 2`, `--loopcd-*`, or `--loop-exit-cos`. Pins `<model>.loop`. | keep |
| `--loop-depth <T>` | `2` (Qwen4) / `3` (DSv4.1), capped at trained depth (`1..8`) | Recurrent pass count (`>= 2` implicitly requests baked `<model-dir>/loop/` unless `--no-loop` / `--loop off`). Pins `<model>.loop_depth` (and `<model>.loop`). | keep |
| `--loopcd-omega <w>` | manifest or `0.25` (Qwen4) / `0.15` (DSv4.1); `0` disables (`0..4`) | LoopCD-Hidden extrapolation weight applied at the final pass on thinking rows; requires `--loop` and depth `>= 2`. Pins `<model>.loop_cd_omega`. | keep |
| `--loopcd-ref <prev\|first>` | `prev` | LoopCD-Hidden reference pass: `prev` (`T - 2`) or `first` (`0`). Requires `--loop`. Pins `<model>.loop_cd_ref`. | keep |
| `--loop-exit-cos <c>` | `1` (`0.95..1`, `<= 3` decimals) | Token-level adaptive early-exit cosine threshold (`1` = off) on `supports_loop_exit` architectures (DeepSeek-V4.1 on Cooler at depth `>= 3`). Outranks `SUSHI_LOOP_EXIT_COS` and pins `<model>.loop_exit_cos`. | keep |

## LoRA adapters

Runtime non-recurrent (`T=1`) LoRA serving on Sushi Cooler (`supports_lora`: Qwen4 and Mistral 5); refused with `--loop*` flags and on unsupported architectures (`src/lora_spec.zig`, `src/lora_adapter.zig`, `src/lora_rt.zig`).

| Flag | Default / range | Effect & settings twin | Status |
|---|---|---|---|
| `--lora <dir>` | off | Load a LoRA adapter directory (`adapter_config.json` + `adapter.safetensors`, `adapters.safetensors`, or PEFT `adapter_model.safetensors`). Isolates prefix-cache and static-bill plan keys by adapter digest. | keep |
| `--mtp-lora <dir>` | off | Experimental (`supports_mtp_lora`: Mistral 5 on Cooler). Load an independent MTP-only LoRA adapter directory and merge it into the MTP head weights at load time (`FAST6-G1` by default via `SUSHI_M5_MTP_LORA_MERGE=fast6\|bf16\|0`, env fallback `SUSHI_M5_MTP_LORA_DIR`). Can be combined with `--lora` (distinct rank/dtype allowed); refused with `--loop*` and `--tp`; skipped cleanly when MTP is inactive (`--no-mtp`). Mixes digests into the SSD prefix-cache namespace per `(trunk_lora, mtp_lora)` pair. | experimental |

**MTP LoRA adapter contract (Mistral 5):**

- **Supported directory layouts:** LayerStream/Sushi native (`layerstream-sushi-wide1`: `adapter_config.json` + `adapter.safetensors`), Hugging Face PEFT (`adapter_model.safetensors`), or MLX-LM (`adapters.safetensors`).
- **Allowed targets (`mtp_linear` + `mtp_layers.0.*`):**
  - Core 7 dense projections (recommended for lightweight LoRA): `mtp_linear`, `mtp_layers.0.attention.qkv_proj` (or separate `wq` / `wk` / `wv`, fused on `FAST6-G1` packs), `mtp_layers.0.attention.wo`, `mtp_layers.0.shared_experts.w1`, `mtp_layers.0.shared_experts.w2`, `mtp_layers.0.routed_expert_down_proj`, `mtp_layers.0.routed_expert_up_proj`.
  - Optional: `mtp_layers.0.gate`, `mtp_layers.0.attention.indexer.{wq_b,wk,weights_proj}`.
- **Fail-closed validation:** rejects trunk/output keys (`output`, `blocks.*`) with `LoraUnsupportedTarget`, empty adapters with `LoraEmptyAdapter`, and overlapping MTP targets between `--lora` and `--mtp-lora` with `LoraDuplicateTensor`.
- **Distribution invariance:** Sushi verifies drafts with lossless rejection sampling (`exactPrefix`), so `--mtp-lora` affects draft acceptance speed only and preserves the base model's output distribution.

## Tensor parallelism & adaptive serving

| Flag | Default / range | Effect | Status |
|---|---|---|---|
| `--rank <n>` | env `MLX_RANK` (`>= 0`) | Tensor-parallel rank override. | keep |
| `--world-size <n>` | env `MLX_WORLD_SIZE` (`>= 1`) | Tensor-parallel world size override. | keep |
| `--tp-coord <ip:port>` | env `MLX_JACCL_COORDINATOR` | JACCL coordinator address override. | keep |
| `--ibv-devices <path\|json>` | env `MLX_IBV_DEVICES` | JACCL IBV device matrix JSON path or string override. | keep |
| `--tp-reconnect-ms <n>` | `5000` (env `SUSHI_TP_RECONNECT_MS`, `>= 0`) | Bounded static-TP reconnect window in ms on transport loss (`0` = immediate fail-fast exit). | keep |
| `--adaptive-tp` | off | Prewarm resident DeepSeek-V4.1 STQ views for TP1, TP2, and TP4 so the router can form and release groups. | keep |
| `--internal-key-file <path>` | env `SUSHI_INTERNAL_KEY_FILE` | Bearer-authenticated mode/health endpoints under `/v1/internal/`. | keep |
| `--cache-transfer-key-file <path>` | env `SUSHI_CACHE_TRANSFER_KEY_FILE` | Same-build HTTP/RDMA session transfer key (must differ from serving and internal keys). | keep |
| `--ablation-profiles-dir <path>` | env `SUSHI_ABLATION_PROFILES_DIR` | Directory of directional ablation profiles for the served pack. | keep |
| `--ablation-key-file <path>` | env `SUSHI_ABLATION_KEY_FILE` | Key authenticating `X-Ablation-Key` profile selection (requires profiles dir and distinct key material). | keep |

Key files (`src/ablation.zig`, `src/adaptive_config.zig`) must be non-symlink regular files owned by the server UID, mode `0600`, `< 4096` bytes, containing at least `32` bytes after trimming surrounding ASCII whitespace. An invalid or reused credential disables only its feature and logs a warning without aborting startup.

## Logging, diagnostics & info

| Flag | Default / range | Effect | Status |
|---|---|---|---|
| `--log-level <lvl>` | `info` | `error`, `warn`, `info`, or `debug`. | keep |
| `--log-file <path\|off>` | `~/.sushi/logs/sushi-<port>.log` | Log file path, or `off` to disable file logging. | keep |
| `--version` | — | Print app and NAX version info and exit. | keep |
| `--help`, `-h` | — | Print usage text and exit. | keep |
| `--guest-manifest` | hidden | Prints `{"version":"<ver>"}` and exits (`in_help = false` compat shim for older `sushi update` smoke checks; see `src/engine_dylib.zig`). | internal compat |

---

## Subcommands

`serve` and `run <model>` accept all shared launch flags above; `run` also adds the REPL/one-shot options below. Every subcommand accepts `--help` / `-h` and rejects unknown or extra arguments.

### `sushi pull` & `sushi list`

| Subcommand & flag | Default / range | Effect |
|---|---|---|
| `pull <model>` | required | Download a short-name or `beamster/<repo>` pack into the models directory (`HF_TOKEN` read from env). |
| `pull`: `--connections <n>` | `2` (`1..16`) | Parallel connections per large file; falls back to `server.download_connections`. |
| `list`: `--hf-cache` | off | Also include read-only models from the Hugging Face Hub cache. |
| `list`: `--include-fixtures` | off | Also include local test-fixture folders (`tiny-models`, `test-fixtures`). |

### `sushi run <model>` (REPL & one-shot)

| Flag | Default / range | Effect |
|---|---|---|
| `--think <value>` | model default | Reasoning effort word per arch: DeepSeek-V4.1 `off\|low\|medium\|high\|xhigh\|max` (default `high`); Qwen3.8 (`qwen4_exp`) `off\|low\|medium\|xhigh` (default `medium`); Qwen4 (`qwen4_moe`) `off\|low\|high\|xhigh` (default `high`); Mistral 5 `low\|high\|max` (default `high`); Hy4.1-Flash `off\|low\|medium\|high\|xhigh\|max` (default `high`). |
| `--tool <on\|off>` | `off` | Enable read-only REPL tools (web search, fetch, read files in cwd). Valid only with `sushi run <model>`; refused with `--prompt`. |
| `--edit <on\|off>` | `off` | Enable `write_file` and `edit_file` inside the cwd (also sets Web UI edit mode). |
| `--prompt`, `-p <text>` | none | Run a single prompt against a private local listener and exit. Refused with `serve`, `--serve`, `--host`, `--port`, `--alias`, or `--tool on`. |
| `--stream` | off | Stream tokens to stdout with `--prompt` (refused without `--prompt`). |

### `sushi launch <agent>`

Supported agents (`src/launch.zig`): `claude`, `pi`, `omp`, `opencode`, `dsh`, `codex`, `hermes`, `zcode`, `grok`, `agy`.

| Flag | Default / range | Effect |
|---|---|---|
| `--model <id>` | server default | Model ID to configure for the agent. |
| `--url <base>` | `http://127.0.0.1:<port>` | Server base URL. |
| `--port <n>` | `12345` or `server.port` (`1..65535`) | Server port for the default URL. |
| `--think <word>` | none | `opencode` and `agy` only (refused for others): request a reasoning effort (`opencode`: server-advertised word; `agy`: `--effort <word>`). |
| `--persist` | off | `opencode` only (refused for others): back up and merge into the global config under `XDG_CONFIG_HOME` or `~/.config`. |
| `--print` | off | Write configs and print the launch script instead of executing the agent. |
| `-- <args...>` | none | Pass remaining arguments verbatim to the agent CLI. |

### `sushi mcp`

Workspace-confined stdio JSON-RPC 2.0 MCP server backed by a running `sushi serve` instance (zero GPU wake; `src/mcp/stdio.zig`). Every value flag accepts both `--flag <val>` and `--flag=<val>`.

| Flag | Default | Effect |
|---|---|---|
| `--url <base>` | `http://127.0.0.1:12345` | Base URL of the running `sushi serve` instance. |
| `--root <dir>` | none | Confined workspace root for file reads and built-in Sushi coding workers. |
| `--api-key <key>` | env `SUSHI_API_KEY` | Bearer key forwarded to `sushi serve`. |
| `--mcp-legacy-tools` | off | Advertise the 14 legacy tools in `tools/list` instead of the lean `board` + `fleet` pair. |

### `sushi update`

| Flag | Default | Effect |
|---|---|---|
| `--check` | off | Report whether a newer GitHub release exists without installing. |
| `--pre` | off | Include prereleases. |
| `--force` | off | Update even while a `sushi` process from this install is running. |
| `--rollback` | off | Swap `<install>.previous` back in. |
| `--relaunch -- <argv...>` | internal | Hidden flag used by the updater to re-exec the server after replacement. |

### `sushi repack <pack>`

Pair-major in-place rewrite and pack-revision stamping (zero downloads; [pack-format](pack-format.md#pack-revision-writer)).

| Flag | Default | Effect |
|---|---|---|
| `--pack-revision <id>` | none | Stamp `config.json` and shard `__metadata__["pack_revision"]` (repacks pack-order STQ shards first if supported). |
| `--shards <name\|glob>` | all shards | Repeatable; stamp or `--check` only matching shards (unmatched pattern fails before writing). Requires `--pack-revision` or `--check`. |
| `--unstamped <shard>` | none | Repeatable; leave shard unstamped and list it in `config.json` (required for symlinked shards). Requires `--pack-revision` without `--check`. |
| `--check` | off | Read-only verification that every non-unstamped shard carries the config's (or `--pack-revision`'s) revision. |

### `sushi memory-bill <pack>`

Offline dry-load memory breakdown from `config.json`, safetensors headers, and optional cached `.plan.bin` without waking the GPU (`src/memory_bill.zig`, `src/settings_schema.zig`; exits `0` on fit, `1` on refusal; tested by [test_memory_bill.sh](../tests/test_memory_bill.sh)).

- **Mirrored sizing flags:** `--ctx-size`, `--memory-budget-gb`, `--weight-budget-gb`, `--ssd-budget-gb`, `--engram-cache-rows`, `--engram-resident-scales`, `--kv-quant`, `--kv-offload`, `--kv-offload-dir`, `--mtp-head-kv-quant`, `--vision` / `--no-vision`, `--vision-dynamic` / `--no-vision-dynamic`, `--vision-bf16`, `--mtp` / `--no-mtp`, `--prefill-chunk-max`, `--prefill-chunk-min`, `--max-concurrent` (`1..64`), `--prefix-cache-disk`, `--prefix-cache-mem`, `--wired-margin-gib`, `--drop-expert`, `--loop [<dir\|off>]`, `--no-loop`, `--loop-depth`, `--lora <dir>`, `--qwen-gdn`.
- **`--plan-envelope <path>`:** read a specific checksum-verified `.plan.bin` D97 arena envelope instead of auto-discovering from the pipeline cache.
- **`--json`:** emit machine-readable JSON instead of the text breakdown.

### `sushi kld capture|compare`

Teacher fixture capture and KLD/top-1/NLL comparison (`src/kld.zig`; see [quality-kld](quality-kld.md)).

| Flag | Default / range | Effect |
|---|---|---|
| `--model <dir>` | required | Pack or checkpoint to capture from or score. |
| `--prompts <src>` | required (`capture`) | `standard4`, captured fixture dir, `*.txt` dir, or `.jsonl`. |
| `--out <dir>` | required (`capture`) | Fixture output directory. |
| `--fixture <dir>` | required (`compare`) | Teacher fixture directory. |
| `--json <file>` | none | `compare`: write results as JSON. |
| `--label <s>` | `sushi` | Run label recorded in output. |
| `--tokens <n>` | `64` (`>= 1`) | Greedy tokens captured per prompt. |
| `--top-k <n>` | `10` | `top_k` recorded in `baseline.json`. |
| `--limit <n>`, `--max-windows <n>` | `0` (all) | Score/capture only the first `n` prompts/windows (`--max-windows` is an alias). |
| `--no-template` | off | Feed raw prompt text without chat templating. |
| `--think` / `--no-think` | off | Score with thinking on or off (passed to both chat template and `ForwardCtx.enable_thinking`). |
| `--no-logits` | off | `capture` only: omit `logits.f32` while recording NLL, PPL, entropy, and tokens. |
| `--ctx-size`, `--kv-quant`, `--qwen-gdn`, `--drop-expert`, `--memory-budget-gb`, `--weight-budget-gb`, `--ssd-budget-gb`, `--engram-cache-rows`, `--engram-resident-scales`, `--ssd-prefetch`, `--expert-pick-tolerance`, `--expert-cache-bias`, `--wired`, `--wired-margin-gib`, `--mtp` / `--no-mtp` | serve equivalents (`--kv-quant` defaults dense BF16; `--no-mtp` default) | Mirror serve flags; lossy flags (`--drop-expert`, `--expert-pick-tolerance`, `--expert-cache-bias`) are refused on `capture`. |
| `--loop [<dir\|off>]`, `--no-loop`, `--loop-depth`, `--lora <dir>`, `--loopcd-omega`, `--loopcd-ref`, `--loop-exit-cos` | serve equivalents | Looped-decoder options (see [Looped reasoning](#looped-reasoning)). |
| `--loop-sweep <spec>` | none (repeatable) | Load once and evaluate comma-separated loop arms (or `@<file>`) in-place (`stock` or `[label:]d=<1..8>[:w=<0..4>][:ref=<first\|prev>][:exit=<0.95..1>][:think=<0\|1>]`). Mutually exclusive with `--layer-major`, `--no-loop`, and individual `--loop-depth`/`--loopcd-*`/`--loop-exit-cos`. |
| `--layer-major` | off | Native GLM BF16 teacher or streamed/resident calibration capture (`--tokens 1`, resumable). |
| `--batch-windows <n>`, `--imatrix-windows <n>`, `--pause-file <path>`, `--no-head-rows` | auto (`<= 32`), all, none, off | Layer-major capture controls (refused without `--layer-major`; `--no-head-rows` refused on `compare`). |

### `sushi bench`

In-process (`--model <dir>`) or HTTP-client (`--url <host:port>`) release benchmark (`src/bench.zig`; see [process-measurement](process-measurement.md) and [bench.sh](../tests/bench.sh)). With `--model`, any unrecognized serve flag is forwarded to the launch parser (`--host`, `--port`, `--prompt`, `--alias` refused).

| Flag | Default / range | Effect |
|---|---|---|
| `--model <dir\|id>` | none | In-process pack directory; with `--url`, model ID sent in requests. |
| `--url <host:port>` | `127.0.0.1:8080` (client mode) | Drive a running server instead of loading in-process. |
| `--out <dir>` | `~/.sushi/runs/bench-<UTC>/` (`--model`); required (`--url`) | Directory for `bench.json` (and private prefix cache + `server.log` in `--model` mode). |
| `--log <path>` | required (`--url`); refused (`--model`) | Server log path parsed for `[spec-stats]` and restore timings. |
| `--report <path>` | none | Write Markdown benchmark report to `<path>`. |
| `--version [<ver>]` | binary version | Release version string in report title. |
| `--stamp <text>` | none | `\n`-separated header metadata lines for the report. |
| `--tokens <n>` | `256` (`>= 2`) | Tokens decoded per sample (prose arm capped at `128`). |
| `--rungs <list>` | `4k,8k,16k,32k,64k,128k` | Comma-separated decode rungs (`4096` or multiples of `8192` up to `131072`; `k` = 1024). |
| `--code-only`, `--prose-only` | both arms | Run a single arm (mutually exclusive). |

### `bento` (standalone zero-MLX converter)

Standalone Metal converter (`src/bento_main.zig` → `src/bento/cli.zig`; full reference in [encoder](encoder.md)). Top-level flags: `-h`/`--help`, `-V`/`--version`.

- **`bento pack`** (`--model`, `--out` required): `--experts-k` (`2.5`, `1.5..4` pair1 / `..8` spec1 in `0.125` steps), `--rate-plan`, `--expert-codebook` (`pair1`\|`spec1`), `--expert-codebook-table` (`pair1-w16-v1`\|`spec1-w16`\|`spec1-w15`), `--trunk` (`gptq`\|`stored`\|`rtn`\|`stq`), `--trunk-from`, `--trunk-bits` (`2,3,4,5,6,8`; `gptq` `2,4,8`), `--trunk-group` (`32,64,128`), `--trunk-codebook` (`spec1`), `--trunk-codebook-table` (`spec1-w15`), `--trunk-k` (`4`), `--drafter-k` (`4,5,6`), `--drafter-experts-k` (`2`), `--window` (`16`, `12..16`), `--pair1-window` (`16\|18\|16+18\|auto`), `--calib`, `--calib-tokens` (`65536`, `>= 2048`), `--calib-ids`, `--calib-windows`, `--capture`, `--fisher-dir`, `--fisher-swiglu`, `--fisher-power` (`0.25`), `--fisher-max-ratio`, `--fisher-down-only`, `--target` (`none`\|`compensated`), `--target-boundaries`, `--embed-bits` (`4`\|`8`), `--batch` (`16`, `1..64`), `--factor-precision` (`64` CPU f64 \| `32` GPU f32 — owner call), `--pair1-i8-aware` (`blend`\|`pure`\|`off`), `--pin-pass` (`64`, `16..128` step 16), `--layer-cooldown` (`0`, Qwen only), `--cpu-threads`, `--resume`, `--single-buffer` (DSv4.1).
- **`bento quant` / `dequant` / `verify`** (`--in`, `--out` / `--stq` required): `quant` adds `--k` (`4`), `--codebook` (`spec1`\|`pair1`), `--codebook-table`, `--window` (`16`), `--pair1-window`, `--tile-order` (`pair-major`\|`pack`), `--pair1-i8-aware` (`blend`), `--pin-pass` (`64`), `--hessians`, `--k-rule` (<= 32), `--recipe`, `--include` (<= 16), `--exclude` (<= 16), `--min-numel` (`16384`), `--no-transpose`, `--seed` (`0`); `dequant` adds `--dtype` (`bf16`\|`f16`\|`f32`).
- **`bento fold loop` / `fold dspark`**: `--pack` (`--model` alias), `--loop`, `--adapter` (`dspark`), `--base-model`, `--calib` (`loop`), `--grams` (`dspark`), `--out`, `--rate` (`80`), `--max-tokens` (`loop`), `--block-size` (`dspark`), `--pin-pass` (`64`), `--expert-cache-gb` (`16`, DSv4.1 `loop`).
- **`bento tune`**: `--pack`, `--source`, `--plan`, `--work`, `--out`, `--mode` (`run\|preflight\|probe\|write`), `--which` (`auto\|best\|final\|best-scored\|eigen-swa`), `--groups` (`ebn`), `--epochs`, `--max-steps`, `--evals-per-epoch`, `--seed`, `--lr`, `--trunk-lr`, `--norm-lr`, `--group-scale-lr`, `--router-lr`, `--weight-decay`, `--lr-schedule` (`cosine\|constant`), `--cotangent-target`, `--eigen-swa`, `--min-expert-tokens`, `--soft-coverage-tau`, `--coverage-stride`, `--batch-tokens`, `--eval-batch-tokens`, `--val-windows`, `--head-chunk`, `--checkpoint-every`, `--min-free-gb`, `--resident-codes-gb`, `--dp-world`, `--dp-rank`, `--dp-master`, `--dp-timeout`, `--probe-window`, `--json-out`.
- **Mistral 5 `bento` subcommands:** `pack-mistral5-stq` (`--model`, `--out`, `--capture`, `--workers`, `--resume`, `--embed-codec`, `--output-codec`, `--trunk-codec`, `--vision-codec`, `--target-bpw`, `--rates`, `--floor-max-frac`, `--w1-bonus`, `--scrub-floor`, `--layer-range`), `probe-mistral5-stq` (`--partial`, `--base`, `--ref`, `--capture`, `--sushi`, `--baseline-kld`, `--ctx-size`, `--out-json`, `--keep-tmp`), `pack-mistral5` (`--model`, `--out`, `--workers`, `--trunk-codec`, `--output-codec`, `--embed-codec`, `--vision-codec`), `backfill-mistral5-tokens` (`--model`, `--prompts`, `--capture`), `vision-mistral5` (`--model`, `--workers`).

---

## Cut list

Candidates to delete (parse arm, `--help` line, and dead off-branch code; tests needing an off arm use a test seam or temporary env var):

- **Scheduled for Sushi 2.0:** `--metrics` (no-op alias). (`--ssd-budget-gb` is kept as a backwards-compatible alias for `--weight-budget-gb`.)
- **Bloat cuts:** `--no-tool-autocorrect` (kill switch for schema coercion), `--no-mtp-lookup` (kill switch for adopted prompt-lookup default), `--ssm-checkpoint-max` (already bounded by prefix-cache byte budgets).

## Owner calls

- `--max-mtp-ctx`: confirm whether the adaptive speculate-or-serial planner already turns MTP off at long contexts across M1/M2/M5; cut if covered on every chip.
- `bento pack --factor-precision`: decide whether GPU float32 (`32`, faster but changes pack bytes) stays user-facing alongside CPU float64 (`64`).

<a id="removed"></a>
## Removed

Removed flags fail at parse time (most as `unrecognized argument`, verified in `src/cli_flags.zig` and [test_serving_deps.sh](../tests/test_serving_deps.sh)); `--prefill-chunk` and `--prefix-cache-entries` emit named migration refusals via `settings_schema.removedFlagRefusal`.

| Removed flag | Replacement |
|---|---|
| `--prefill-chunk` | `--prefill-chunk-max` and `--prefill-chunk-min` (named refusal). |
| `--prefix-cache-entries` | `--max-concurrent` + `--prefix-cache-mem` / `max_kv_tokens` (named refusal). |
| `--no-safety`, `launch --no-start` | None (were ignored no-ops). |
| `--warmup-eager`, `--no-warmup-eager` | Boot warmup always runs. |
| `--kv-attn-mode`, `--decode-attn-quant`, `--no-decode-attn-quant`, `--kv-offload-ram-gb` | Removed (D97 sizes the KV-offload slab pool automatically). |
| `--mtp-depth`, `--mtp-history-window`, `--mtp-cascade`, `--mtp-typical`, `--mtp-tokenv3`, `--mtp-greedy-tail` | `--mtp-min-depth` / `--mtp-max-depth`; full head history and exact MTP acceptance only. |
| `--draft-block-size` | Automatic chip block cap (`dflash.blockCapForMachine`). |
| `--pld`, `--no-pld`, `--pld-draft-len`, `--pld-key-len` | Standalone PLD removed; MTP/DFlash2 internal lookups remain. |
| `--tokenize-cache-entries`, `--ssm-checkpoint-stride` | Fixed internal defaults (`4` and `256`). |
| `--prefill-trace` | `--log-level debug`. |
| `--hf-overrides` | `--config-overrides`. |
| `--no-prefix-cache-ram` | `--prefix-cache-mem off` (or `0`). |
| `--fast` | Explicit flags (`--mtp`, `--kv-quant 8`). |
| `--reasoning-budget`, `--logit-bias-file`, `--think-penalty` | Per-effort caps in `model-settings.json` / request body; logit bias and think penalty removed. |
| `--expert-cache-gb` (also `kld`) | `--memory-budget-gb` and `--weight-budget-gb` (or alias `--ssd-budget-gb`). |
| `--embedding-max-length` | Model context window. |
| `--parent-pid`, `--guest-manifest` | Engine dylib (`src/engine_dylib.zig`); `--guest-manifest` stays only as a hidden compat shim. |
| `--ds41-mlx-engine`, `--qwen-mlx-engine`, `--glm-mlx-engine` | Removed in Sushi 2.0 (named refusals via `settings_schema.removedFlagRefusal`; Sushi Cooler is the sole Metal engine). |

## Validation & help coverage

- **Compile-time help parity:** `src/help.zig` checks at comptime that every `LaunchFlag` with `in_help = true` (plus short aliases `-h`, `-p`), every `arch_flags.options` entry, and every `settings_schema` CLI flag appears in `--help`. Only `--guest-manifest` (`in_help = false`) and `update --relaunch` (internal self-restart) are intentionally omitted. `kld` and `bench` enforce usage parity in unit tests.
- **Strict argument checks:** Every value-taking flag refuses a missing value or a following `--flag` (`flag_value.follows`). Out-of-range numbers, invalid JSON in `--config-overrides`, empty `--api-key`/`--admin-key`, unset/empty `--api-key-env`/`--admin-key-env`, `--api-key-strict` without any key, conflicting pairs (`--mtp`+`--no-mtp`, `--vision`+`--no-vision`, `--vision-dynamic`+`--no-vision-dynamic`, `--no-vision`+`--vision-dynamic`, `--weight-budget-gb`+`--ssd-budget-gb`, weight budget > memory budget, `--prefill-chunk-min > max`, `--mcp-port == --port`), and mode mismatches (`--tool` outside `run`, `--stream` without `--prompt`, `--alias` without `--model`/`run` or with `--prompt`) all fail before loading any model.
