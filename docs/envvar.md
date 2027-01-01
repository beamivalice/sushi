# Environment variables

Reference for environment variables read by Sushi `1.11.1` (`src/`, `scripts/test_runner.zig`, `scripts/test_memo.zig`, `build.zig`, `build/deps_check.zig`) across all three registered architectures (`qwen4`, `dsv41`, `mistral5`), `bento`, `sushibar`, and `litegpu`. Standard OS variables (`HOME`, `TMPDIR`), the variable named by `--api-key-env` / `--admin-key-env`, the `QWEN4_PROFILE_` prefix scan in `round_cost.zig`, and env vars written by `sushi launch` or exported to MCP worker subprocesses (`SUSHI_AGENT_NAME`, `SUSHI_URL`) are omitted.

A user-facing tradeoff or hardware fit belongs on a CLI flag ([flags](flags.md)), never an env twin ([AGENTS.md](../AGENTS.md)). Temporary A/B knobs leave with their losing arm; what stays is a diagnostic, a correctness-test seam, or a lever under active tuning. Most diagnostic switches read through `diagEnvOn` / `diagEnvOnCached` (`src/io_util.zig`), where unset, empty, and a leading `0` mean off.

**Columns.** *where* names the read site (`src/...`, served path first). *read* is `once` (cached on first use), `boot` / `load` (once at startup or model load), `per call` / `per chunk` / `per request` / `per prefill` (uncached), or `test` (never on the served path).

## User & runtime config

### Paths, credentials & session guards

| var | where | default → effect | read |
|---|---|---|---|
| `SUSHI_API_KEY` | `src/cli.zig`, `src/launch.zig`, `src/mcp/stdio.zig` | Fallback Bearer key for `sushi run`, `sushi launch`, and `sushi mcp` when `--api-key` / `--api-key-env` is not passed | per call |
| `HF_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME` | `src/pack_update.zig` (`HfEnv`) | Bearer token for `sushi pull` and `sushi list`: `HF_TOKEN`, else file `HF_TOKEN_PATH`, else `$HF_HOME/token`, else `~/.cache/huggingface/token` (passed to curl via a `0600` temp header file, never argv) | per call |
| `HF_HUB_CACHE`, `HF_HOME`, `XDG_CACHE_HOME` | `src/model_discovery.zig` (`hfHubCacheRoot`) | Read-only Hugging Face Hub cache root when `--hf-cache` or `server.hf_cache` opts in: `HF_HUB_CACHE`, else `$HF_HOME/hub`, else `$XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub` | boot / per call |
| `HF_ENDPOINT` | `src/loop_download.zig` (`endpoint`) | Fallback Hugging Face base URL for loop adapter downloads (`SUSHI_HF_ENDPOINT` wins over `HF_ENDPOINT`; default `https://huggingface.co`) | per call |
| `XDG_CONFIG_HOME` | `src/launch.zig` | Config root for `sushi launch opencode --persist` (`$XDG_CONFIG_HOME/opencode`, else `$HOME/.config/opencode`; must be absolute) | per call |
| `SUSHI_METALLIB` | `src/metallib_path.zig` (`forThisProcess`), `src/litegpu/harness.zig`, `src/ubench_main.zig` | Explicit `sushi.metallib` path overriding the search beside the binary (`lib/`, `../lib/`, flat); build test steps pass `zig-out/lib/sushi.metallib` | per load |
| `METAL_XRAY_PICK_CACHE` | `src/qwen4/qwen4_hc_pick.zig` (`resolveUserCachePath`), `src/arch/cooler_pipelines.zig` | Custom path for the Qwen4 HC-read kernel pick cache (default `~/.sushi/cache/qwen4_hc_picks.json`; keyed in Cooler pipeline digest) | load |
| `SUSHI_WORKER_LOG_DIR` | `src/mcp/worker_log.zig` | Override directory for `sushi mcp` worker logs (default `~/.sushi/logs/workers`; omitted in unit tests unless set) | per worker |
| `SSH_CONNECTION`, `SSH_TTY` | `src/sushibar_main.zig` | `sushibar` startup guard: if either is non-empty, `logic.guiSession` refuses to launch the menu bar over SSH | boot |
| `SUSHI_HIDDEN_OUT`, `SUSHI_HIDDEN_SPOOL_BYTES`, `SUSHI_HIDDEN_SPOOL_FIRST` | `src/hidden_capture.zig` | `<abs dir>` enables hidden-state block-boundary capture; optional byte budget and starting window index for spool mode | boot |
| `SUSHI_IMATRIX_OUT` | `src/imatrix.zig` | `<abs>.safetensors` enables expert-imatrix capture (also written by DeepSeek-V4.1 layer-major capture) | boot |
| `SUSHI_NGRAM_BF16_DIR` | `src/qwen4/qwen4_config.zig` | Serves a Qwen4 Flash-Next pack with the original BF16 n-gram table (KLD isolation) | load |

### Adaptive serving credentials

An explicit CLI path takes precedence over its environment fallback (`src/adaptive_config.zig`).

| var | corresponding flag |
|---|---|
| `SUSHI_INTERNAL_KEY_FILE` | `--internal-key-file` |
| `SUSHI_CACHE_TRANSFER_KEY_FILE` | `--cache-transfer-key-file` |
| `SUSHI_ABLATION_PROFILES_DIR` | `--ablation-profiles-dir` |
| `SUSHI_ABLATION_KEY_FILE` | `--ablation-key-file` |

### Flag twins that are not equivalents

Kept because the launch flag cannot express what the env var does.

| var | where | default → effect | read |
|---|---|---|---|
| `SUSHI_MTP_ADAPTIVE` | `src/spec_types.zig` | `0` selects the windowed depth controller (which can also disable MTP); `--mtp-min-depth` / `--mtp-max-depth` pin bounds but cannot select it | once |
| `SUSHI_PREFIX_CACHE_DIR` | `src/disk_placement.zig` | Absolute directory for the SSD prefix cache (default under `~/.sushi`); `--prefix-cache-disk` sets a byte budget, not a directory | boot |

## Runtime & tradeoff levers

Two arms trading speed, memory, exactness, or distributed transport on the serving path.

### Metal, Cooler & memory

| var | where | default → effect | read |
|---|---|---|---|
| `SUSHI_ENABLE_TF32` | `src/tensor/matmul.zig`, `src/qwen4/qwen4_qsa_select.zig`, `src/arch/cooler_pipelines.zig`, `src/{qwen4,dsv41}/*kld*` | Default on (legacy alias `MLX_ENABLE_TF32`; canonical wins): NAX FP32 matmuls and QSA score GEMMs may use TF32; `0` keeps IEEE FP32. Teacher KLD captures enforce `0` (refusing either var non-zero) and stamp `tf32` in `baseline.json` | once |
| `SUSHI_METAL_GPU_ARCH` | `src/device.zig` (`gpuArchEnv`), `src/arch/cooler_pipelines.zig` | Overrides the detected GPU architecture name for device profile gates (legacy alias `MLX_METAL_GPU_ARCH`; keyed in pipeline digest) | once |
| `SUSHI_METAL4` | `src/metal.zig` (`open`, `parseMetal4Env`) | Default `auto` (uses Metal 4 where supported); `0`/`off`/`false`/`no` forces Metal 3, `1`/`on`/`true`/`yes` forces Metal 4 probe | boot |
| `SUSHI_METAL4_ERR_FEEDBACK` | `src/metal.zig` (`metal4ErrorFeedbackEnabled`) | Default on: attaches commit error-feedback handler to latch non-hanging GPU faults; `0`/`off`/`false`/`no` disables for A/B overhead checks | once |
| `SUSHI_OFFLEDGER_POOL_KEEP_MB` | `src/tensor/pool.zig` (`offledgerPoolKeepBytes`), `src/mistral5/mistral5_forward.zig`, `src/prefill_job.zig`, `src/generate.zig` | Warm Cooler free-pool cap in MiB retained during active off-ledger (`mistral5`) prefill/decode chunks (`0..8192`, default `384`; `0` trims completed free buffers to `0 B`; full `trim()` still runs at request end / idle) | per call |
| `SUSHI_PREFIX_DISK_WRITE_THROUGH` | `src/prefix_policy.zig` (`DISK_WRITE_THROUGH_ENV`) | Default off (lazy on-eviction SSD persistence when RAM cache is active); `1`/`true`/`yes`/`on` forces eager write-through to the SSD prefix tier | load |
| `SUSHI_RESTORE_WORKERS` | `src/prefix_vfs_tensors.zig` (`Reader`) | Worker threads for parallel VFS pack-order scatter reads (`1..32`, default `8`; `<=1` runs single-threaded with zero thread spawn) | per step |
| `SUSHI_KV_OFFLOAD_RAM_MB` | `src/server_state.zig` (`kvOffloadRamOverrideBytes`) | Internal bench knob: `<n>` pins the KV offload slab pool to `n` MiB (still raised to the static admission minimum); unset/`0` lets D97 auto-size | load |
| `SUSHI_KV_OFFLOAD_DIRECT_LUT` | `src/dsv41/dsv41_offload.zig`, `src/mistral5/mistral5_offload.zig`, `src/qwen4/qwen4_offload.zig` | Default on: allows direct-LUT KV offload path; `0` (or `false` on Qwen4) forces Split-CB mode | per call |
| `SUSHI_QSA_LOOKAHEAD_K`, `SUSHI_QSA_LOOKAHEAD_ROWS` | `src/qwen4/qwen4_offload.zig` | Qwen4 QSA offload lookahead depth (`0..3`, default `0`) and minimum row count (`1..16`, default `1`) | per call |
| `SUSHI_LOOP_TRIM` | `src/scheduler/token_sink.zig` | Default on: trims displayed loop-stop tails; `0` preserves the full degenerate tail for strict byte comparisons | once |

### Experts, Engram, speculation & loops

| var | where | default → effect | read |
|---|---|---|---|
| `SUSHI_ENGRAM_CACHE_ROWS` | `src/engram_store.zig` (`envOverrides`) | Legacy `<n>[K\|M]` row cap for Engram/PLE row cache; CLI and saved settings take precedence ([usage](usage.md#engram-settings)) | load |
| `SUSHI_ENGRAM_RESIDENT_SCALES` | `src/engram_store.zig` (`envOverrides`) | Legacy DeepSeek `e8m0` scale residency switch (`1`/`0`); CLI and saved settings take precedence | load |
| `SUSHI_ENGRAM_THREADS` | `src/engram_store.zig` (`maxParThreads`) | Active worker thread cap for multi-part Engram/PLE reads (`1..64`, default `64`) | once |
| `SUSHI_ENGRAM_WARM`, `QWEN4_NGRAM_WARM` | `src/engram_store.zig`, `src/qwen4/qwen4_exp.zig` | Page-cache warm override (`0`/`off` disables, `1` forces) for Engram tables and Qwen4 n-gram tables | load |
| `QWEN4_PLE_PREFETCH_PREFILL` | `src/qwen4/qwen4_exp.zig` | Default on: pooled parallel `pread` via `BatchPool` + `RowCache` under `F_NOCACHE=1`; `0` forces serial `pread` walk | once |
| `SUSHI_BIAS_PROFILE` | `src/expert_stream.zig` (`biasProfileFromEnv`) | `<path>` to a whitespace/comma-separated list of per-layer `f32` values in `(0, 10.0]` replacing `cache_bias` in `cachePenaltyHost` | load |
| `SUSHI_EXPERT_CACHE_POLICY` | `src/expert_stream.zig`, `src/mistral5/mistral5_stream.zig` (`cache.policyFromEnv`) | Expert cache eviction policy: `slru` (default 2-segment SLRU, 75% protected / 25% probationary) or `lru` (pure LRU); unknown values warn and fall back to `slru` | load |
| `SUSHI_TRELLIS_INT8_MOE` | `src/trellis/expert_trellis_kernels.zig` (`int8MoeOverride`, `int8MoeEnabled`) | Default on for non-`Class.s` and `Class.s` pack-order banks at `nslots >= 32 * E`; `Class.s` pair-major (`tile_major`) prefill stays F16/bf16. `1` forces routed INT8 past the gate, `0`/`false` disables (legacy alias `SUSHI_EXL3_INT8_MOE`; keyed in Cooler pipeline manifest) | once |
| `SUSHI_TRELLIS_INT8_PREFILL` | `src/trellis/expert_trellis_kernels.zig` (`int8PrefillEnabled`) | Default on (`0`/`false` opts out; legacy alias `SUSHI_EXL3_INT8_PREFILL`): INT8 prefill quantization for Trellis kernels | once |
| `SUSHI_TRELLIS_ROUTED_NAX_OFF` | `src/trellis/expert_trellis_kernels.zig` (`routedNaxOff`), `src/arch/cooler_pipelines.zig` | `1` opts out of sorted NAX for wide verify without changing ordinary prefill (legacy alias `SUSHI_EXL3_ROUTED_NAX_OFF`) | once |
| `SUSHI_TRELLIS_M16_F16` | `src/trellis/expert_trellis_kernels.zig` (`m16F16KparForce`), `src/arch/cooler_pipelines.zig` | Default on for `Class.d` PAIR1 `tile_major` `nslots <= 16 * E` (legacy alias `SUSHI_EXL3_M16_F16`): routes sparse prefill to lossless F16 `16×32×32` `KPAR=8/4` (`GEMM_NAX_KPAR_TM_SOURCE`); `0` forces INT8 (keyed in pipeline digest) | once |
| `SUSHI_TRELLIS_PAIR_NSG`, `SUSHI_TRELLIS_DOWN_NSG`, `SUSHI_TRELLIS_PAIR_NSPLIT` | `src/trellis/rate_groups.zig` (`raggedOverrides`), `src/arch/cooler_pipelines.zig` | Override prepared Trellis decode `NSG` (`4`/`6`/`8`/`16`) and pair K-split count (legacy aliases `SUSHI_EXL3_*`; default `16`/`6`/`1` on DS4.1 `Class.d` `group <= 2`, `4`/`6`/`2` on `group == 4`, else `4`/`4`/`2`; keyed in pipeline digest) | once |
| `SUSHI_MOE_NAX_GATHER_MIN_ROWS` | `src/affine_int8_nax.zig` (`parseGatherFloors`) | `<n>` in `1..63` lowers sorted-gather INT8 NAX row floors (`min_total = n`, `min_avg = min(16, max(n/8, 1))`); unset/`0`/`>=64` keeps defaults `(64, 16)` | once |
| `SUSHI_LMHEAD_FULL` | `src/mistral5/mistral5_shortlist.zig` | `1` reads the full `lm_head` instead of the greedy top-k shortlist | once |
| `SUSHI_DECODE_ASYNC_LADDER` | `src/trunk.zig`, `src/qwen4/qwen4_state.zig` | Unset: batched Qwen4 decode ladders every 4th layer, other paths serial; `0`/`off` off, `auto` every 8th, `<n>` every `n`-th | load |
| `SUSHI_MTP_ADAPTIVE_SERIAL` | `src/mtp_policy.zig` | Default on; `0` disables the adaptive speculate-vs-serial vote at long KV | once |
| `SUSHI_MISTRAL5_MTP_INDIRECT` | `src/mistral5/mistral5_mtp.zig` | Set to `0` for host confidence checks between solo draft steps | once |
| `SUSHI_M5_MTP_LORA_DIR` | `src/mistral5/mistral5_lora_rt.zig` | Fallback directory path for `--mtp-lora <dir>` when the CLI flag is unset | load |
| `SUSHI_M5_MTP_LORA_MERGE` | `src/mistral5/mistral5_lora_rt.zig` | Load-time merge mode for Mistral 5 MTP LoRA: `fast6` (default, re-encode to `FAST6-G1`), `bf16` (merge to BF16), or `0`/`off`/`none` (keep unmerged runtime LoRA) | load |
| `SUSHI_MTP_INDIRECT` | `src/mtp_round.zig` | Set to `0` for the host decision between Qwen draft chunks | once |
| `SUSHI_QWEN4_MTP_FC_Q8` | `src/qwen4/qwen4_common.zig` | Set to `0` to retain dense embedding and hidden draft projections | load |
| `SUSHI_MTP_DRAFT_HEAD_BITS` | `src/mtp.zig` | Coarse rerank readout width (default `3`; `0`/`off` disables); verification is unchanged | load |
| `SUSHI_ROUND_COST_PERSIST` | `src/round_cost.zig` | `1` persists the measured MTP round-cost table across boots (default off) | once |
| `SUSHI_LOOP_LIVE` | `src/dsv41/dsv41_loop.zig`, `src/qwen4/qwen4_loop.zig` | `1` bypasses folded loop weights (`folded_trunk.safetensors`, and `folded_dspark.safetensors` on DSv4.1) to run live LoRA | load |
| `SUSHI_LOOP_DSPARK_OFF` | `src/dsv41/dsv41_loop.zig` | `1` disables `folded_dspark.safetensors` on DeepSeek-V4.1 while keeping folded trunk weights | load |
| `SUSHI_LOOP_EXIT_COS` | `src/dsv41/dsv41_loop.zig` | Float in `(0.0, 1.0)` enables token-level adaptive loop early exit (up to 32 rows); unset/`0`/`1` disables | load |
| `SUSHI_LOOP_RING_WINDOW` | `src/dsv41/dsv41_loop.zig`, `src/model.zig` | `<N>` caps the KV window for extra loop passes (`q >= 1`); `0`/unset keeps full-context behavior (hashed into TP config digest) | load |

### Per-architecture serving levers

| var | where | default → effect | read |
|---|---|---|---|
| `SUSHI_DSV41_ATTN_FULL_SPAN` | `src/dsv41/dsv41_mla.zig` (`attnFullSpanOn`) | Default on: wide chunk attention heads run as one `attnFused` launch across all spans; `0`/`off`/`false` launches per span | per chunk |
| `SUSHI_DSV41_I8_KEEP_FP4_QAT` | `src/dsv41/dsv41_flags.zig` (`configureKv`) | `1` keeps FP4 QAT before symmetric int8 compressed KV storage for comparisons. The indexer stays MXFP4 in both modes. | load |
| `SUSHI_DSV41_CED_CP_STRIDE` | `src/dsv41/dsv41_config.zig` (`cedCheckpointStride`), `src/model.zig` | Interior SSM checkpoint capture stride for DeepSeek-V4.1 CED prefills (default `32768`; `0` defers to base chunk stride; hashed in TP digest) | per prefill |
| `SUSHI_M5U_KERNEL_OPT` | `src/trellis/sources/policy.zig`, `src/dsv41/dsv41_kernels.zig`, `src/dsv41/dsv41_mla.zig`, `src/arch/cooler_pipelines.zig` | Default-ON (`0` opts out) M5 Ultra (`matrix_g17` `Class.d`) DeepSeek-V4.1 kernel & dispatch tuning umbrella: controls `SUSHI_TRELLIS_M5U_K6_TRUNK`, `SUSHI_DSV41_M5U_MARKOV_CAP`, and `SUSHI_DSV41_M5U_WO_PAIR` unless individually overridden | per launch |
| `SUSHI_TRELLIS_M5U_K6_TRUNK` | `src/trellis/sources/policy.zig`, `src/arch/cooler_pipelines.zig` | Default-ON (`0` opts out) M5 Ultra `Class.d` K6 (`n=96`) DeepSeek-V4.1 TP2 trunk & `lm_head` NAX table (`lm_head`/`wq_b` folded `nsplit=1`, `in_shared` `kph=2`/`NAX_K32`/`WIDE_EP`, `wo_a` `nsplit=4`, `wo_b` `nsplit=8`) | per launch |
| `SUSHI_DSV41_M5U_MARKOV_CAP`, `SUSHI_DSV41_M5U_MARKOV_TGS` | `src/dsv41/dsv41_kernels.zig`, `src/dsv41/dsv41_pipelines.zig` | Default-ON (`0` opts out) persistent contiguous-tile TG cap for `dsv41_markov_row*` on `matrix_g17` `Class.d` (default `gpu_cores * 2`, fallback `160` TGs = 16 SGs/core on 80-core M5U, under 18-SG/core bandwidth cliff) | per launch |
| `SUSHI_DSV41_M5U_WO_PAIR` | `src/dsv41/dsv41_mla.zig`, `src/dsv41/dsv41_pipelines.zig` | Default-ON (`0` opts out) extends `linearPair` (`wo_a`+`wo_b` fused partials) to `L = 2..6` on TP2 (`o_groups == 4`) on `Class.d` when `wo_a` resolves to `ga.nax && ga.nsplit <= 4` | per launch |
| `SUSHI_DSV41_DSPARK_EXACT` | `src/dsv41/dsv41_serving.zig`, `src/dsv41/dsv41_pipelines.zig` | Default on: DSpark trunk linears match across verify widths (NAX at 1 row, SIMD `lm_head`) so greedy bytes are width-invariant; `0` takes faster arms | load |
| `SUSHI_DSV41_STOCHASTIC_DRAFT` | `src/dsv41/dsv41_serving.zig` (`stochasticDraftEnabled`) | Default on: enables stochastic DSpark drafting; `0`/`false`/`off` disables | once |
| `SUSHI_DSV41_SURV_CUTOFF` | `src/dsv41/dsv41_config.zig` (`survCutoff`), `src/drafter_round.zig`, `src/dsv41/dsv41_sched.zig` | Opt-in (`(0, 1]`, default off `0`): truncates DSpark verify rows whose cumulative calibrated survival `prod(p_1..p_k) < tau` before verify dispatch (100% bit-exact at `T=0`, distribution-exact at `T>0`) | once |
| `SUSHI_DSV41_VERIFY_MASK_TAU` | `src/dsv41/dsv41_config.zig` (`verifyMaskTau`), `src/dsv41/dsv41_moe.zig`, `src/dsv41/dsv41_plan.zig`, `src/dsv41/dsv41_pipelines.zig`, `src/dsv41/dsv41_warm.zig`, `src/dsv41/arch.zig` | Strictly opt-in (`(0, 1]`, default off `0`): copies row `exact - 1`'s MoE expert picks onto dead-tail rows `exact..rows-1` in-graph across TP ranks and bounds acceptance to `0..exact-1`; row-copy multiplicity inflation introduces ~1-ULP EXL3 `p1PreparedArm` drift under `SGS > 4` (not bit-exact under `SUSHI_DSV41_DSPARK_EXACT=1`; use `SUSHI_DSV41_SURV_CUTOFF` for strict `T=0` bit-exactness; boolean-keyed in pipeline scope, plan envelope, warm marker, and TP config digest) | once |
| `SUSHI_DSV41_HC_EXPAND_FP32_NARROW` | `src/dsv41/dsv41_kernels.zig` (`hcExpandFp32NarrowOn`) | Default on: runs narrow HC-expand in FP32 when FP32 HC-expand is active; `0`/`false`/`off` disables on single-GPU | per call |
| `SUSHI_DSV41_MACRO_PREFILL` | `src/dsv41/dsv41_macro.zig` (`enabled`) | Default on: enables layer-major macro-streamed prefill for single-GPU streamed DeepSeek-V4.1 STQ loads; `0`/`false`/`off` disables | per chunk |
| `SUSHI_DSV41_MACRO_MAX`, `SUSHI_DSV41_MACRO_MOE_ROWS` | `src/dsv41/dsv41_macro.zig` | Macro-prefill max batch rows (`4096..32768`, default `16384`) and MoE sub-batch row cap (clamped to `[sub_max, min(raw_cap, 8192)]`) | per chunk |
| `SUSHI_DSV41_NON_BOS_GUARD` | `src/dsv41/dsv41_model.zig` | `0`/`false`/`off` disables the non-BOS expert mask (from `config.json` or the `layers.0.hc_attn_fn` SHA-256 fingerprint) | load |
| `SUSHI_DSV41_NO_DECODE_ENGRAM_AHEAD` | `src/dsv41/dsv41_serving.zig` | `1` disables decode-width lookahead Engram reads (reads at the layer instead) | load |
| `SUSHI_DSV41_PREFETCH_ROW1`, `SUSHI_DSV41_PREFETCH_EARLY`, `SUSHI_DSV41_PREFETCH_LEAD` | `src/dsv41/dsv41_moe.zig` | Streamed MoE prefetch overrides: 1-row P1 prefetch (default `!gemmNaxOn() or (cache_bias_on and tight_residency)`), early 1-row prefetch (default on), and lead distance (`1..12`) | per call |
| `SUSHI_DSV41_TP_MICROBATCH` | `src/dsv41/dsv41_model.zig`, `src/model.zig` | Default on: splits TP DeepSeek prefill chunks of 2,048+ rows into two encoder microbatches overlapping collectives with GPU work; `0` runs whole | per chunk |
| `SUSHI_DSV41_TP_SP_INDEXER` | `src/dsv41/dsv41_model.zig`, `src/dsv41/dsv41_mla.zig`, `src/model.zig` | Unset: auto (on for TP chunks starting at 8,192+ tokens); `1`/`on`/`true` always on; anything else off (sharded indexer scoring + single gather) | per chunk |
| `SUSHI_DS41_TP_LOGITS_DTYPE` | `src/dsv41/dsv41_mla.zig`, `src/model.zig` | TP logits dtype (`float32` default, `bf16`/`bfloat16`, `f16`/`float16`; note `DS41` spelling; hashed in TP config digest) | per chunk |
| `SUSHI_M5_GREEDY_HEAD` | `src/mistral5/mistral5_model.zig`, `src/mistral5/arch.zig` | Default on (`0` opts out): enables the fast greedy output head on non-MTP Mistral 5 (`fast6_g1`/`fast8`, vocab 262,144; keyed in pipeline digest) | load |
| `SUSHI_MISTRAL5_MACRO_PREFILL`, `SUSHI_MISTRAL5_MACRO_MAX_ROWS` | `src/mistral5/mistral5_macro.zig` (`eligible`, `chunkMaxFor`) | Default on (`0`/`false`/`off` opts out): wave-major grouped prefill for single-GPU streamed Mistral 5 loads without `--kv-offload on`; `SUSHI_MISTRAL5_MACRO_MAX_ROWS` caps grouped width (`base_step..base_step*4`) | per chunk |
| `SUSHI_M5_NAX_MIN_ROWS` | `src/mistral5/mistral5_lossless_kernels.zig` (`naxMinRows`), `src/mistral5/arch.zig` | Row threshold (`8..64`, default `25`) to switch Mistral 5 ragged MoE batches onto the sorted INT8 NAX path (keyed in pipeline digest) | once |
| `SUSHI_M5_P1_UP_NSG`, `SUSHI_M5_P1_DOWN_NSG`, `SUSHI_M5_P1_SPLITK` | `src/mistral5/mistral5_pair1_moe.zig` (`decodeSgs`, `decodeSplitK`), `src/mistral5/arch.zig` | Override Mistral 5 PAIR1 OT2 decode `NSG` (`4`/`8`/`16`, defaults `4` up / `16` down for `K >= 1024`) and legacy split-K (`1` enables `decode_splits`, default single-pass `1`; keyed in pipeline digest) | once |
| `SUSHI_QSA_SCORE_SHEET_MB` | `src/qwen4/qwen4_qsa_select.zig` | QSA block-score sheet budget in MiB (default `256`); mirrored by the memory bill and logged when moved | once |
| `SUSHI_PREFIX_CACHE_SEATS` | `src/hy4flash/arch.zig`, `src/hy4flash/hy4_config.zig` | Decoupled LRU parked-seat pool size for single-node multi-slot Hy4.1-Flash when `--prefix-cache-mem > 0` (default `16`, clamped to `[max_concurrent, 64]`; `0` disables decoupling) | load |
| `SUSHI_HY4_PACKED_PREFILL` | `src/hy4flash/hy4_flags.zig`, `src/hy4flash/hy4_packed_prefill.zig` | Experimental, off by default. Set to `1` to pack queued text spans on single-GPU resident Hy4.1 loads (up to 1,048,576 tokens with bounded live-seat prefix hints; keyed in pipeline digest and plan envelope). See [packed prefill](hy4-packed-prefill.md). | load |
| `SUSHI_HY4_MACRO_PREFILL`, `SUSHI_HY4_MACRO_MAX_ROWS` | `src/hy4flash/hy4_macro.zig` (`eligible`, `chunkMaxFor`) | Default on: enables wave/layer-major grouped prefill for single-GPU streamed Hy4.1-Flash STQ loads (`0`/`false`/`off` disables); `SUSHI_HY4_MACRO_MAX_ROWS` caps grouped rows within `[base_step, 4*base_step]` | per chunk |

### Tensor Parallel & JACCL transport

| var | where | default → effect | read |
|---|---|---|---|
| `MLX_RANK`, `OMPI_COMM_WORLD_RANK`, `RANK` | `src/tp/slice_plan.zig`, `src/tp/jaccl_test.zig` | Worker rank resolution order for TP launch (`MLX_RANK` → `OMPI_COMM_WORLD_RANK` → `RANK`) | boot |
| `MLX_WORLD_SIZE`, `WORLD_SIZE`, `SLURM_NTASKS` | `src/tp/slice_plan.zig`, `src/tp/jaccl_test.zig` | World-size resolution order for TP launch when not inferred from the devices JSON | boot |
| `MLX_JACCL_COORDINATOR`, `JACCL_COORDINATOR` | `src/tp.zig`, `src/adaptive_serving.zig` | Coordinator `host:port` for JACCL RDMA mesh formation (`MLX_` prefix wins) | boot |
| `MLX_IBV_DEVICES`, `JACCL_IBV_DEVICES` | `src/tp.zig`, `src/tp/slice_plan.zig`, `src/adaptive_serving.zig` | Path or inline JSON of IB/RDMA device topology (`MLX_` prefix wins) | boot |
| `MLX_JACCL_RING`, `JACCL_RING` | `src/tp.zig`, `src/tp/jaccl.zig`, `src/tp/slice_plan.zig`, `src/model.zig` | `1` selects ring collectives instead of all-to-all mesh (hashed in TP config digest) | boot |
| `JACCL_ORDERED_RS` | `src/tp.zig`, `src/model.zig` | Default on (`0`/`false` disables): enforces deterministic ordered reduce-scatter (hashed in TP config digest) | boot |
| `SUSHI_TP_COLLECTIVE_TIMEOUT_MS` | `src/tp/jaccl/common.zig` (`resolvedCollectiveTimeoutNs`) | Positive integer overrides JACCL collective wait timeout in ms | per call |
| `SUSHI_RDMA_CB_STRIDE` | `src/tp.zig` | Positive integer sets the RDMA command-buffer sync stride (`>= 1`) | boot |
| `SUSHI_INPUT_COHERENT` | `src/tp.zig` | Default off (`1`/non-`0`/`false` enables): enables input-coherent staging in the TP engine core | boot |

## Diagnostics & profiling

Off by default (except capture head-row flags and correctness kill switches noted below).

### Engine, timeline & kernel tracing

| var | where | default → effect | read |
|---|---|---|---|
| `SUSHI_TIMELINE_TRACE` | `src/timeline_trace.zig` | `<path>` opens a JSONL timeline trace file (truncating, mode `0600`) for host/GPU spans and enriched serving-phase `mem.snapshot` records | once |
| `SUSHI_TIMELINE_DISPATCH` | `src/timeline_trace.zig` | Enables per-dispatch Metal 4 GPU kernel tracing + live FC metadata (`relaxed` = coarse granularity, other truthy = fine) | once |
| `SUSHI_TIMELINE_CPU_SAMPLE_US` | `src/timeline_trace.zig` | `<us>` enables periodic CPU sampling at that microsecond interval (`0`/unset = off) | once |
| `SUSHI_TIMELINE_MEM` | `src/timeline_trace.zig` | `1` emits `mem.modules` ASLR header and slab/pool/weight/vision `mem.life` events (`all` also enables per-array `array_new`/`array_free`; requires `SUSHI_TIMELINE_TRACE`) | once |
| `SUSHI_TIMELINE_MEM_ARRAYS` | `src/timeline_trace.zig` | `1` enables per-array `array_new`/`array_free` `mem.life` events alongside `SUSHI_TIMELINE_MEM=1` (requires `SUSHI_TIMELINE_TRACE`) | once |
| `SUSHI_MEM_GUARD` | `src/timeline_trace.zig`, `src/tensor/{core,pool,storage,pass}.zig`, `src/metal.zig`, `src/model_weights.zig` | `0`/unset = off (zero overhead); `1` = fast runtime double-free and GPU async UAF guards; `2`/`deep` = deep corruption guards (+64 B pool redzone canaries `redzone_corrupt`, `0x7FC0DEAD` head/tail GPU WAF poison `waf_gpu`, Metal 4 `mem.bind` telemetry, and residency-set / `pin_busy` unmap race checks `residency_unmap_race`) | once |
| `SUSHI_METAL4_TIMING` | `src/metal.zig` (`metal4TimingEnabled`) | `1`/`on`/`true`/`yes` forces per-commit `MTL4CommitOptions` feedback timing even when `SUSHI_ENGINE_KERNEL_PROF` is off | once |
| `SUSHI_ENGINE_KERNEL_PROF` | `src/tensor/pass.zig` | `1` submits each engine op in its own command buffer (no wait between) and logs `[engine-prof]` GPU timings (top 40 by default; `all` prints every row) | once |
| `SUSHI_ENGINE_KERNEL_DOUBLE` | `src/tensor/pass.zig` (`doubleSwitch`) | `<substring>` encodes every matching engine pipeline dispatch twice behind a barrier so meter deltas isolate that kernel's cost (`0`/`off`/empty = off; bare numbers fail startup) | boot |
| `SUSHI_ENGINE_POOL_PEAK_TRACE` | `src/tensor/pool.zig` | `1` records call-site return addresses for engine pool allocations and logs `[engine-peak]` symbolized stacks at each high-water mark | once |
| `SUSHI_ENGINE_REFUSAL_TRACE` | `src/tensor/route.zig` | `1` dumps the stack trace of every op the Cooler engine refuses or fails | once |
| `SUSHI_VERIFY_PLAN` | `src/arch/cooler_pipelines.zig` | `1` forces full dry plan probes at Cooler load, bypassing cached `.same` verified plan envelopes | load |
| `SUSHI_TRANSIENT_PEAK` | `src/transient_peak.zig` | `1` logs `[transient-peak]` per forward phase across architectures (engine pool high-water, `held_gb`, free bytes, admitted bill) | once |
| `SUSHI_PREFILL_CHUNK_PEAK` | `src/prefill_job.zig` | With `--log-level debug`, resets GPU and engine pool peaks after each `[prefill-trace] mem` line so every chunk reports its own peak | per prefill |
| `SUSHI_KERNEL_RAW_SOURCE` | `src/tensor.zig` | `1` passes unminified Metal source/headers so compiler diagnostics keep original line numbers | once |
| `SUSHI_DECODE_PROFILE` | `src/forward_diag.zig` | `1` arms decode sub-block profiling; `=<rows>` also times verify widths | once |
| `SUSHI_LAYER_CAP` | `src/forward_diag.zig` | `<n>` executes only the first `n` layers to measure ms-per-layer slope (`tests/fwd_ubench.sh`) | once |
| `SUSHI_MOE_DUMP` | `src/forward_diag.zig` | `<dir>` writes one forward's MoE tensors as raw `f32` | once |
| `SUSHI_DISPATCH_PROBE` | `src/trunk_kernels.zig` | `<n>` injects `n` small dependent dispatches per MoE layer to measure dispatch overhead | once |
| `SUSHI_FORCE_GPU_FAMILY_FALLBACK` | `src/device.zig`, `src/arch/cooler_pipelines.zig` | `1` withholds matrix units from all Cooler kernels to rehearse M1–M4 paths on M5 | once |
| `SUSHI_RESTORE_TAPE` | `src/restore_tape.zig` | `<abs file>` appends JSONL hashes per prefix lookup, SSD flush, and finished request (`tests/diff_restore_tape.py`, `tests/replay_ssd_writes.py`) | once |
| `SUSHI_DUMP_RESTORE` | `src/restore_dump.zig` | `<dir>` dumps prefix-restore tensors | once |
| `SUSHI_RAW_DUMP_FILE` | `src/reply_stream.zig` | `<abs path>` appends the raw pre-parse buffer of every tool-calling request | per request |

### Speculation, Trellis, TP & per-arch diagnostics

| var | where | default → effect | read |
|---|---|---|---|
| `SUSHI_SPEC_STAGE_TIMES` | `src/round_meter.zig`, `src/spec_types.zig` | `1` logs per-stage `[spec-stage]` (or arch `meter_tag`) `wall_ns`, `wait_ns`, dispatches, and `verify ms by rows:` (`T=1..8`) on block-drafter/MTP rounds | per request |
| `SUSHI_MTP_STAGE_TIMES` | `src/spec_types.zig`, `src/mtp_policy.zig`, `src/mtp_round.zig` | `1` records and logs Qwen4 MTP `verify ms by rows:` (`T=1..8`) without requiring full `SUSHI_MTP_TRACE` | per request |
| `SUSHI_REP_STAGE`, `SUSHI_REP_N` | `src/rep_stage.zig`, `src/tensor/core.zig` | Opt-in inner dispatch repeats without host waits (`SUSHI_REP_STAGE=<stage[,...]|all>`, `SUSHI_REP_N=<1..64>`, default `1`) for a marginal time estimate `(T_Nx - T_1x)/(N-1)` (`dsv41`: `indexer`, `attn_sparse`, `routed`; `mistral5`: `dsa_index`, `dsa_attend`, `gdp`, `router`; `qwen4`: `qsa_index`, `qsa_select`, `qsa_attend`, `gdn`, `hc_prefill`, `router`) | once |
| `SUSHI_MTP_TRACE`, `SUSHI_MTP_TRACE_SYNC` | `src/mtp_policy.zig`, `src/round_cost.zig`, `src/mtp_round.zig` | `1` logs per-round MTP phase timings and disarms round-cost persistence; `_SYNC=1` drains the GPU before verify build while tracing | once |
| `SUSHI_TRELLIS_STAGE_PROFILE`, `SUSHI_TRELLIS_SWIGLU_MAXABS`, `SUSHI_TRELLIS_UNION_HIST` | `src/trellis/expert_trellis_kernels.zig` | `[trellis-stage]` synced stage timings, SwiGLU activation maxima (`f16` overflow check; keyed in Cooler manifest), and `[trellis-counts]` prefill histograms (legacy aliases `SUSHI_EXL3_*`) | once |
| `SUSHI_TP_OVERLAP_STATS` | `src/tp.zig` | `1` logs `[tp-overlap]` per wide chunk (RDMA jobs, GPU wait ms, wire ms, queue depth) | load |
| `SUSHI_TP_SUM` | `src/tp.zig`, `src/model.zig` | `off` skips TP layer all-reduce sums (timing-only; output wrong; hashed in TP config digest) | boot |
| `SUSHI_DSV41_COMPOSED` | `src/dsv41/dsv41_serving.zig`, `src/dsv41/dsv41_pipelines.zig`, `src/model.zig` | `1` runs DeepSeek-V4.1 on composed op chains instead of fused kernels (KLD teacher arm) | load |
| `SUSHI_DSV41_DSPARK_ROWS`, `SUSHI_DSV41_DSPARK_STAGE_TIMES` | `src/dsv41/dsv41_dspark.zig`, `src/dsv41/dsv41_drafter.zig`, `src/dsv41/dsv41_pipelines.zig` | `sweep` (cycles verify width `1..8`), `<n>` (forces width), or `log` (`[drafter-round]`); `_STAGE_TIMES=1` logs `[dspark-stage]` and `verify ms by rows:` | once / per req |
| `SUSHI_DSV41_PREFILL_PROFILE`, `SUSHI_DSV41_VERIFY_PROFILE`, `SUSHI_DSV41_ENGRAM_DIAG` | `src/dsv41/dsv41_serving.zig`, `src/dsv41/dsv41_moe.zig`, `src/model.zig` | Synced per-stage `[dsv41-prof]` lines for wide chunks, decode/verify chunks, and Engram sub-stages | load / once |
| `SUSHI_DSV41_READ_DIAG`, `SUSHI_DSV41_ROUTE_STATS`, `SUSHI_DSV41_REGION_SWEEP` | `src/dsv41/dsv41_serving.zig`, `src/dsv41/dsv41_model.zig`, `src/dsv41/dsv41_plan.zig` | Blocking host read counts per 64 forwards (`[dsv41]`), sync router multiplicity stats (4–32 rows), and `[dsv41-plan] region sweep` worst-start check | load |
| `SUSHI_MISTRAL5_MTP_ROWS`, `SUSHI_MISTRAL5_MTP_STAGE_TIMES` | `src/mistral5/mistral5_{mtp,drafter}.zig` | Mistral 5 drafter diagnostics (`sweep`, `<n>`, or `log`); `SUSHI_MISTRAL5_MTP_STAGE_TIMES=1` logs `[m5-mtp-stage]` and `verify ms by rows:` | once / per req |
| `SUSHI_HY4_DFLY2_ROWS`, `SUSHI_HY4_DFLY_PROBE`, `SUSHI_HY4_DFLY_PROBE_TEXT` | `src/hy4flash/hy4_{drafter,load}.zig` | Hy4.1-Flash DFly2.1 verify-width diagnostics (`sweep`, `<n>`, `log`) and load-time probe (`<tokens>[,<every>]` over optional text file) | once / load |
| `SUSHI_HY4_ABSORB_JOINED_NAX`, `SUSHI_HY4_ATTN_TRACE` | `src/hy4flash/hy4_{absorb,attn}.zig` | Hy4.1-Flash joined absorb NAX override (`0`/`1`) and attention trace logging | per call |
| `SUSHI_DSV41_HEAD_ROWS`, `SUSHI_DSV41_CAPTURE_LEAN`, `SUSHI_HY4_HEAD_ROWS`, `SUSHI_HY4_CAPTURE_LEAN` | `src/dsv41/kld_capture.zig`, `src/hy4flash/hy4_layer_major.zig`, `src/kld_capture_util.zig` | Layer-major capture mode: `*_HEAD_ROWS` defaults on (`0`/`false`/`off`/`no` or `--no-head-rows` disables); `*_CAPTURE_LEAN=1` writes only tokens/windows/fixture/layout/head rows and skips per-layer activations | once |
| `QWEN4_PROFILE_FWD`, `QWEN4_PROFILE_QSA`, `SUSHI_PROFILE_ATTN`, `QWEN4_OPCOUNT` | `src/qwen4/qwen4_{common,forward,exp,hc,attn,qsa}.zig` | Qwen4 synced block timings (`1` for `S=2..16`, `all` for every `S`), QSA laps, attention laps, and FFI op counts | once |
| `QWEN4_DEBUG_SCORES`, `QWEN4_DUMP_QSA_BLOCKS`, `QWEN4_GDN_CHECK`, `QWEN4_NO_POOLED`, `QWEN4_STANDIN`, `QWEN4_STREAM_F32`, `SUSHI_EXPERT_DEFER_SYNC` | `src/qwen4/qwen4_{qsa,qsa_select,gdn,common,forward,plan}.zig` | QSA score debug/dump, fused-vs-composed GDN check, pooled-key fallback test, block ablation stand-ins, `f32` residual math oracle, and sync expert verification | once |

### Parity & kill switches (correctness tests)

| var | where | default → effect | read |
|---|---|---|---|
| `SUSHI_TRELLIS_GEMM_WIN`, `SUSHI_TRELLIS_WIN_ALIGN` | `src/trellis/expert_trellis_kernels.zig`, `src/arch/cooler_pipelines.zig` | Prefill GEMM window rows (default `32`) and `0` unaligned mode for window-geometry parity tests (legacy aliases `SUSHI_EXL3_*`) | once |
| `SUSHI_TRELLIS_MOE_SHAPE_GRID` | `src/trellis/expert_trellis_kernels.zig`, `src/arch/cooler_pipelines.zig` | Default on (legacy alias `SUSHI_EXL3_MOE_SHAPE_GRID`): column tiles fastest for `>= 32768` padded window rows; `0` keeps windows fastest everywhere | once |
| `SUSHI_TRELLIS_SMAT_MIN_ROWS`, `SUSHI_TRELLIS_SHARED_SMAT_MIN_ROWS` | `src/trellis/sources/policy.zig`, `src/arch/cooler_pipelines.zig` | Non-NAX `ROWS_SMAT` row threshold for dense `project_rows` and ungated shared experts (`1..ROWS_SMAT_MAX + 1`, default `9` under `dspark_exact=true`, or `4` for non-exact `SUSHI_DSV41_DSPARK_EXACT=0` shared experts on non-NAX `Class.s/.c/.d` tile-major `isWideSgsGeometry`; legacy aliases `SUSHI_EXL3_*`; keyed in pipeline digest) | once |
| `SUSHI_MTP_COST_TABLE` | `src/mtp_policy.zig` | `0` uses priors only (no measured round costs); needed by `tests/test_mtp_equivalence.sh` | once |
| `SUSHI_MTP_HEAD_PERSIST` | `src/qwen4/qwen4_drafter.zig` | Default on: Qwen4 MTP head history rides the prefix cache; `0` disables | once |
| `SUSHI_PREFILL_INTERLEAVE` | `src/scheduler/prefill_driver.zig` | Default on: decode streams tick between prefill units; `0` runs each prefill to completion before ticking | once |
| `SUSHI_ADAPTIVE_INTERLEAVE` | `src/scheduler/prefill_driver.zig` | Opt-in (`1`/`true`/`yes`/`on`, default off): shrinks `interleave_prefill_chunk` by active decoder count (`<=1`: base, `2..4`: `<=512`, `5..8`: `<=256`, `>=9`: `<=128`) and clamps CED `ahead_min_rows` to that floor | once |
| `SUSHI_QSA_NAX` | `src/qwen4/qwen4_qsa_gather.zig` | `0` forces stock QSA gather instead of NAX (`tests/qwen4/test_qsa_nax_prefill.py` exercises default NAX) | once |
| `SUSHI_ROUTER_PF_NAX` | `src/router_pf_nax.zig`, `src/arch/cooler_pipelines.zig` | Default on (`matrix_g17`): shared Metal 4 NAX prefill router (`sushi_router_pf_nax`, FP32 logits across Qwen4, Mistral 5, DSv4.1); `0`/`false`/`off` falls back | once |
| `SUSHI_M5_GATE_NAX` | `src/mistral5/mistral5_moe.zig`, `src/mistral5/arch.zig` | Default on (`matrix_g17`, `T >= 64`): Mistral 5 wide router uses `sushi_router_pf_nax`; `0`/`false`/`off` falls back to `sushi_m5_gate_logits_mma` | per call |
| `SUSHI_VISION_CHUNKED` | `src/prefill_plan.zig` | `0` restores whole-prompt vision prefill and bill (`tests/test_vision_chunked_prefill.sh` tests both arms) | once |

### Encoder (`bento`) diagnostics & tuning

Public `src/bento/` switches (see [encoder](encoder.md) and [engine-trellis-encoder](engine-trellis-encoder.md)).

| var | where | default → effect | read |
|---|---|---|---|
| `SUSHI_NO_GPU` | `src/bento/core/metal_ctx.zig` | `1` disables encoder Metal backend (CPU fallback / skip GPU paths) | per call |
| `SUSHI_ENCODER_CPU_HESSIAN`, `SUSHI_ENCODER_CPU_DOWN_PCT`, `SUSHI_ENCODER_NO_NAX`, `SUSHI_ENCODER_EXACT_FP32_DOWN`, `SUSHI_ENCODER_ALLOW_TF32`, `SUSHI_ENCODER_HESSIAN_MAX_ROWS` | `src/bento/pipeline/hessians.zig` | Hessian Gram backend (`1` Accelerate default, `0` Metal, `hybrid` split with `0..100`% CPU down banks), skip MPP (`NO_NAX=1`), FP32 down (`EXACT_FP32_DOWN=1`), opt-in MXFP4→BF16 down fast path (`ALLOW_TF32=1`), and max rows cap (`0` unlimited) | per source |
| `SUSHI_ENCODER_PAIR1_INDIRECT_FB`, `SUSHI_ENCODER_PAIR1_LANES`, `SUSHI_ENCODER_PAIR1_SPHERE`, `SUSHI_ENCODER_PAIR1_WAVA`, `SUSHI_ENCODER_PAIR1_SCALE_FAST`, `SUSHI_ENCODER_PAIR1_FP16`, `SUSHI_ENCODER_PAIR1_BEAM`, `SUSHI_ENCODER_PAIR1_BEAM_COLD`, `SUSHI_ENCODER_SHARE_GATE_UP_SUH` | `src/bento/codecs/metal_search.zig`, `src/bento/arch/mistral5_stq_pack.zig` | PAIR1 search overrides: indirect fallback (default on), single lane (`1`), sphere-pruned Viterbi (W16 polar at `n=48..64`, W18 circular 2D-grid at `n=48..80`, default on), FP-WAVA warmup (`1` for the 32-pair default, `8..64` for pair steps, `0` off), fast scale (default on), FP16 parents (`1`), beam width (16, 32, 64 or 128 with `_BEAM_COLD` taking precedence for `n<=40`), and shared gate/up SUH (`1`). [New W18 rows](engine-trellis-encoder.md#optional-w18-shortcuts) use two passes unless you request WAVA or beam. | per search |
| `SUSHI_ENCODER_SPEC1_PULL`, `SUSHI_ENCODER_SPEC1_WAVA`, `SUSHI_ENCODER_SPEC1_SCALE_FAST` | `src/bento/codecs/metal_search.zig` | SPEC1 search overrides: 1D sorted pull (default on for `n>=96`), FP-WAVA warmup (`8..128` step 8, or `0` off), and fast scale (default on) | per search |
| `SUSHI_BENTO_SVH_REFIT`, `SUSHI_BENTO_GSCALE_V2` | `src/bento/codecs/quantize.zig`, `src/bento/codecs/metal_search.zig`, `src/bento/codecs/gpu_factor.zig`, `src/bento/codecs/stq_tensor.zig` | Both default on. Set either to `0`, `false`, `off` or `no` independently for A/B. `_SVH_REFIT` refits FP16 output scales in the damped LDLQ metric or identity metric. `_GSCALE_V2` enables distinct outlier tiles, coarse/fine search with a measured vertex, and the Cholesky `cond_sqrt <= 1e7` retry guard. | per call |
| `SUSHI_M5_PROFILE`, `SUSHI_M5_FULL_PIN`, `SUSHI_M5_F64_FACTOR` | `src/bento/arch/mistral5_stq_pack.zig` | Mistral 5 STQ pack diagnostics: per-layer timing (`1`), 2-pass `full_pin_pass` search (`1`), and CPU `f64` Cholesky factoring (`1`; last two change `v3` resume key) | per pack |
| `SUSHI_TUNE_PROFILE` | `src/bento/tune/tune_{dsv41,mistral5,trainer}.zig` | Non-null enables stage timing breakdowns in `bento tune` | per batch |
| `SUSHI_ENCODER_STQ_LAYERS`, `SUSHI_ENCODER_DSV41_LAYERS`, `SUSHI_ENCODER_HY4_LAYERS` | `src/bento/cli.zig` | Layer subsets for timing/sharded runs (`<N>` first layers for Qwen4 STQ; `<L,L,...>` comma list for DSv4.1 / Hy4.1-Flash; omits config/index) | once |

## Microbenches

Load-time meters run inside `sushi`; test-gated meters skip when unset.

| var | where | default → effect | read |
|---|---|---|---|
| `SUSHI_DECODE_FWD_UBENCH`, `SUSHI_DECODE_FWD_UBENCH_S`, `SUSHI_DECODE_FWD_UBENCH_KV`, `SUSHI_DECODE_FWD_UBENCH_PROFILE`, `SUSHI_DECODE_FWD_GRAPH` | `src/model_load/warmup.zig` | `<n>` decode forwards at load (resets KV after); `_S=<rows>[,...]` verify widths, `_KV=<tokens>` prefill, `_PROFILE=1` extra profiled pass, `_GRAPH=<path>` dumps primitive list | load |
| `SUSHI_DECODE_TICK_UBENCH` | `src/spec/decode_state.zig`, `src/trellis/expert_trellis_kernels.zig` | `<n>` times `n` end-to-end decode ticks | once |
| `SUSHI_PREFILL_UBENCH`, `SUSHI_PREFILL_UBENCH_ARMS`, `SUSHI_PREFILL_UBENCH_KV`, `SUSHI_PREFILL_UBENCH_LEVER`, `SUSHI_PREFILL_UBENCH_ROWS`, `SUSHI_PREFILL_UBENCH_TEXT` | `src/model_load.zig`, `src/model_load/warmup.zig` | `<n>` cold one-chunk prefill **iterations** per arm at load (set chunk width via `_ROWS`, default `2025`, capped at admitted chunk; `_KV` prefill prefix; `_LEVER=decoded` keeps sorted GEMM on arm 0; `_TEXT=<file>`) | load |
| `SUSHI_KV_OFFLOAD_BENCH_HYDRATE_TOKENS` | `src/qwen4/qwen4_forward.zig`, `src/qwen4/qwen4_attn.zig` | `<tokens>` synthetic KV offload hydration target (and lowers Qwen4 offload defer threshold to `256` tokens) | once |
| `SUSHI_AFFINE_INT8_BENCH` | `src/affine_int8_nax.zig` | Non-null runs the `affine_int8_nax` A/B/B/A microbench test | test |
| `SUSHI_VISION_Q8_REPORT` | `src/dsv41/dsv41_vision.zig`, `src/dsv41/dsv41_thought_point.zig` | Non-null prints requantized DeepSeek vision tower cosine/timing report | test |
| `SUSHI_DSV41_ENGRAM_REUSE` | `src/dsv41/dsv41_engram.zig` | `<u32 tokens file>` reports Engram row-cache hit rate by capacity over a token stream | test |
| `SUSHI_RUN_TUNE_BENCH` | `src/bento/tune/tune_{m5_nax,nax,ops}.zig` | `1` runs the print-only Bento tune GPU/NAX microbenchmark tests (skipped by default) | test |

## Test & build seams

### Test runner, build & memoization

| var | where | default → effect | read |
|---|---|---|---|
| `SDKROOT` | `build/deps_check.zig` | macOS SDK path override when checking Metal/system dependencies | build |
| `SUSHI_TEST_STEP`, `SUSHI_TEST_LOG` | `scripts/test_runner.zig`, `scripts/test_memo.zig`, `build.zig` | Run step name (`--env=` owned by build; conflicting invocation value fails) and `-Dtest-log=<abs path>` TSV log (`<UTC>\t<step>\t<PASS\|SKIP\|FAIL>\t<ms>\t<name>` + `DONE`); relative path or missing step panics | test |
| `SUSHI_TEST_SELECT`, `SUSHI_TEST_FILTER`, `SUSHI_TEST_SHARD` | `scripts/test_runner.zig`, `build.zig` | Build-owned prefix/exclusion selector (`<prefix>`, `*<substr>`, `!<prefix>`), runtime OR-substring filter (`-Dtest-filter`), and `idx/total` deterministic sharding | test |
| `SUSHI_TEST_SLOTS` | `scripts/test_runner.zig` | `0` disables the POSIX `flock` resource-lane throttle (`--lane=cpu\|gpu\|pso`) | test |
| `SUSHI_TEST_CACHE`, `SUSHI_TEST_CACHE_VERBOSE` | `scripts/test_memo.zig`, `scripts/test_runner.zig`, `src/litegpu/memo.zig` | `SUSHI_TEST_CACHE=0\|false` bypasses `.zig-cache/test-results/` step memoization (also bypassed when `SUSHI_FIXTURE_ENVS`, `SUSHI_TEST_LOG`, or fixture/model envs are set); `_VERBOSE=1` prints `[cached] <step>` | test |
| `SUSHI_TEST_FIXTURE_CUT` | `scripts/test_runner.zig` | Set by build (`1` with `-Dfixture-cut=true`, `0` otherwise); a `0` step fails before running if `QWEN4_TEST_MODEL` is set | test |
| `SUSHI_TEST_NO_GPU` | `src/tensor.zig`, `src/tensor/api.zig` | Test build treats Metal as unavailable so `requireGpu` tests skip | test |
| `SUSHI_LITEGPU_LOCK` | `src/litegpu/main.zig` | Path to POSIX `flock` file serializing `litegpu-test` GPU dispatches across workers | test |
| `ZIG_PROGRESS` | `scripts/test_runner.zig` | Zig build progress IPC fd kept open by `closeInheritedFds` across `[alone]` children | test |

### Server, sushibar & fault-injection seams

| var | where | default → effect | read |
|---|---|---|---|
| `SUSHI_TENSOR_FAULT_CHUNK`, `SUSHI_TENSOR_FAULT_STEP` | `src/tensor.zig` | `<n>` latches a synthetic Metal OOM on the `n`-th prefill chunk or decode step checkpoint, then disarms (legacy aliases `SUSHI_MLX_FAULT_{CHUNK,STEP}`) | once |
| `SUSHI_FORCE_BATCHED` | `src/scheduler.zig` | `1` routes single-slot ticks through the batched kernel (`tests/test_batched_equivalence.sh`) | boot |
| `SUSHI_TEST_CRASH_AFTER_LANDINGS` | `src/kv_disk_writer.zig` | `<k>` sends `SIGKILL` after `k` SSD tier file landings (`tests/replay_ssd_writes.py`) | once |
| `SUSHI_TEST_LOAD_DELAY_MS` | `src/model_load.zig` | `<ms>` pauses `--model` startup after refusals and before weight load (`tests/test_early_listener.sh`) | load |
| `SUSHI_HF_ENDPOINT` | `src/hf_pull.zig`, `src/loop_download.zig` | Replaces `https://huggingface.co` for `sushi pull`, `sushi list`, Web UI downloads, pack-update checks, and loop downloads (`tests/test_pull_integrity.sh`, `tests/test_pack_update.sh`, `tests/test_downloads.sh`) | per call |
| `SUSHI_PULL_PARALLEL_MIN_BYTES`, `SUSHI_PULL_CHUNK_BYTES` | `src/pull_chunks.zig` | Override 16 MiB defaults for parallel ranged download threshold (`>=2`) and chunk size (`>=1`) | per call |
| `SUSHI_UPDATE_API` | `src/update.zig` | Replaces `https://api.github.com` for self-update checks (`tests/test_self_update.sh`) | per call |
| `SUSHI_TEST_ENV_DUMP` | `src/test_env.zig` | `<abs path>` dumps process `SUSHI_*` `NAME=VALUE` lines for `tests/test_build_cache_env.sh` | test |
| `SUSHIBAR_TEST_POLLS`, `SUSHIBAR_TEST_TICK_MS`, `SUSHIBAR_TEST_ACTIONS`, `SUSHIBAR_TEST_MULTIMONITOR`, `SUSHIBAR_RENDER_HEADER` | `src/sushibar_main.zig` | `sushibar` headless test/render harness: quit after `N` polls, scale tick (`10..1000` ms), inject scripted actions (`start`, `stop`, `load`, `unload`, `check`, `update`, `menu`, `port<N>`, `models<N>`, `remove<N>`, `type<N>`, `lan`, `confirm` `@<poll>`), exercise multi-monitor panel path (`1`), or render 2× PNG gallery into `<dir>` (`tests/test_sushibar.sh`) | boot |

### Fixture, oracle & real-pack test inputs

All read only in `test` blocks (tests skip when unset).

| var | where | purpose |
|---|---|---|
| `SUSHI_MODELS_DIR` | `src/test_models.zig`, `src/bento/core/{calib,pack}.zig`, `src/bento/arch/qwen4_{capture,slice}.zig` | Real-pack root (`${SUSHI_MODELS_DIR:-~/.sushi/models}`); engine serving never reads it |
| `SUSHI_CONTRACT_FIXTURE` | `src/cooler_contract_test.zig` | Comma-separated fixture env filter (e.g. `QWEN4_STQ_TINY,DSV41_STQ_TINY`) for Cooler contract cells |
| `QWEN4_STQ_TINY`, `QWEN4_BF16_TINY`, `QWEN4_TEST_MODEL` | `src/qwen4/qwen4_contract.zig`, `src/cooler_*_test.zig`, `src/qwen4/qwen4_*_test.zig` | Tiny Qwen4 packs and real-pack cut (`QWEN4_TEST_MODEL` requires `-Dfixture-cut=true`) |
| `QWEN4_FIXTURE`, `QWEN4_FIXTURE_BF16`, `QWEN4_FIXTURE_VISION`, `QWEN4_FIXTURE_ROWS`, `QWEN4_ROWS_OLD`, `QWEN4_TEST_HF_MODEL`, `QWEN4_TEST_PREFIX_TOKENS`, `QWEN4_YARN_FIXTURES` | `src/qwen4/qwen4_fixture_test.zig`, `src/mrope.zig` | Qwen4 oracle fixtures, HF source dir, per-row cos/margin logging, and YaRN fixtures |
| `QWEN_VISION_TEST_MODEL`, `QWEN_VISION_FIXTURE`, `QWEN_PREPROCESS_FIXTURE`, `QV_GH`, `QV_GW`, `QWEN_MID_SYSTEM_MODEL_DIR` | `src/qwen4/qwen_vision.zig`, `src/chat_test.zig`, `build.zig` | Qwen vision/preprocess oracles and chat-template pack |
| `MTP_TEST_MODEL`, `MTP_LMHEAD_TEST_FILE` | `src/qwen4/qwen4_{fixture,forward,generate}_test.zig`, `src/verify_moe.zig` | MTP real-pack and `lm_head` blob tests |
| `DSV41_TINY`, `DSV41_STQ_TINY`, `DSV41_STQ_TINY_PM`, `DSV41_STQ_TINY_ADAPTIVE`, `DSV41_EPI_TINY`, `DSV41_INDEX_SCANS` | `src/dsv41/dsv41_{contract,generate_test,model_test,kernels_test}.zig`, `src/cooler_*_test.zig` | Tiny DeepSeek-V4.1 packs (`BF16`, `STQ`, post-move, adaptive, epilogue) and long-context index scans |
| `SUSHI_DSV41_REAL_PACK`, `SUSHI_DSV41_PROBE_AT`, `SUSHI_DSV41_PROBE_WIDTH`, `SUSHI_DSV41_PROBE_TEXT`, `SUSHI_DSV41_PROBE_VERBOSE`, `SUSHI_DSV41_REAL_USAGE` | `src/dsv41/dsv41_generate_test.zig`, `src/dsv41/dsv41_stream.zig` | Real-pack width parity probe (`AT` default `17`, `WIDTH` default `4`, `TEXT` file, `VERBOSE` prints diffs) and expert usage dir |
| `SUSHI_DSV41_STQ_ROUTER_SCALE`, `SUSHI_DSV41_CED_REPORT`, `SUSHI_DSV41_STQ_REPORT`, `SUSHI_DSV41_CENSUS_TRACE` | `src/dsv41/dsv41_{stream,pipelines,model_test,generate_test}.zig` | Router scale perturbation for near-tie parity tests (keyed in Cooler pipeline scope) and diagnostic test prints |
| `DSV41_STQ_SRC`, `DSV41_RT_PACK`, `DSV41_RT_SRC`, `DSV41_RT_PLAN`, `DSV41_RT_CAPTURE`, `DSV41_RT_LAYER`, `SUSHI_DSV41_CONVERT_OUT`, `SUSHI_DSV41_RT_REPORT` | `src/bento/arch/dsv41.zig`, `src/dsv41/dsv41_stq_real_test.zig` | DeepSeek-V4.1 encoder convert/round-trip fixtures, kept output dir, and report toggle |
| `MISTRAL5_TINY`, `SUSHI_MISTRAL5_NANO_REF_DIR`, `SUSHI_MISTRAL5_FLASH_REF_DIR` | `src/mistral5/mistral5_{contract,load}.zig`, `src/cooler_late_test.zig` | Tiny Mistral 5 consolidated checkpoint and optional reference index dirs |
| `SUSHI_TRELLIS_PARITY_TRACE`, `SUSHI_PLAN_AUDIT` | `src/trellis/trunk_gemm.zig`, `src/tensor/plan/` | Trellis parity trace prints (legacy alias `SUSHI_EXL3_PARITY_TRACE`) and TSV plan-audit output (`SUSHI_PLAN_AUDIT=<abs file>`) |
| `SUSHI_ENCODER_REAL_MODEL`, `ENCODER_SLICE_OUT`, `ENCODER_SLICE_LAYERS`, `ENCODER_SLICE_EXPERTS`, `SUSHI_ENCODER_STQ_KEEP_DIR`, `SUSHI_TEST_WIKITEXT_DIR`, `SUSHI_ENCODER_BF16_DIFF`, `SUSHI_ENCODER_TEST_LOG` | `src/bento/arch/qwen4_{capture,slice,trunk_stq}.zig`, `src/bento/core/calib.zig` | Encoder real-model test opt-in, slice generator inputs, offline wikitext cache, and test diagnostics |
| `SUSHI_MEMORY_AUDIT_MODEL`, `SUSHI_TOKENIZER_PARITY_FIXTURE`, `SUSHI_KV_OFFLOAD_FUZZ_ITERS` | `src/billing/bills_test.zig`, `src/model_load/streaming.zig`, `src/text/tokenizer_test.zig`, `src/kv_offload_gpu_test.zig` | Memory-bill audit pack, tokenizer parity fixture, and KV offload GPU fuzz iteration count (default `256`) |
| `SUSHI_TEMPLATE_DIFF`, `SUSHI_TEMPLATE_DIFF_START`, `SUSHI_TEMPLATE_ORACLE_DUMP` | `src/template/template.zig`, `src/template_oracle_test.zig` | Differential and oracle template corpus capture (`tests/template_differential.py`, `tests/dump_template_oracle.py`) |
| `SUSHI_VQMM_PARITY_DEBUG`, `REPLAY_DUMP_SOFT`, `SUSHI_NO_SUCH_DIAG_SWITCH_PROBE` | `src/verify_qmm.zig`, `src/tool_traffic_replay_test.zig`, `src/trunk_test.zig` | Extra unit-test debug prints and `diagEnvOnCached` self-probe |

## Tooling-only variables

Read by `scripts/` and `tests/` shell/Python harnesses, never by the Sushi binary.

| var | used by | meaning |
|---|---|---|
| `SUSHI_BINARY`, `SUSHI_BIN` | `tests/*.sh`, bench scripts | Binary under test (a control binary must sit in `zig-out/bin/` for its rpath) |
| `SUSHI_MODELS_DIR`, `SUSHI_TEST_PACK_<MODEL>` | `tests/AGENTS.md`, live/pack tests | Pack root (`${SUSHI_MODELS_DIR:-$HOME/.sushi/models}/<pack>`) and per-model pack override (`SUSHI_TEST_PACK_QWEN4`, `SUSHI_TEST_PACK_DSV41`, etc.) |
| `SUSHI_FIXTURE_ENVS` | `tests/lib/fixture_envs.sh`, `tests/gate.sh`, `tests/lib/test_keys.py`, `scripts/test_memo.zig` | Space-separated list of tiny-fixture env names hashed into gate keys (also bypasses step memoization when non-empty) |
| `SUSHI_GATE_DIR`, `SUSHI_GATE_MIN_TESTS`, `SUSHI_GATE_PYTHON` | `tests/gate.sh`, `tests/hermetic_guards.sh` | Gate record dir (default `~/.sushi/runs/gate`), minimum passed-test floor (default `1000`), and `python3` with PyYAML for hermetic guards |
| `SUSHI_TEST_EXTRA_ARGS` | `tests/test_mtp_equivalence.sh`, `tests/test_soak_24h.sh`, other live tests | Extra server flags appended to every boot |
| `GPU_LOCK_DIR`, `GPU_LOCK_OWNER`, `GPU_LOCK_POLL_S` | `scripts/gpu-lock.sh` and GPU test scripts | GPU lock directory, holder name, and poll interval |
| `SUSHI_RUNS_DIR`, `RUNS_DIR`, `BENCH_MODEL`, `BENCH_LABEL`, `QWEN4_MODEL`, `QWEN4_AB_PORT`, `QWEN4_AB_OUT` | Bench and live A/B scripts | Run output roots, model overrides, and ports |
| `MTP_FORCE_ENABLE`, `MTP_EXPECT_AUTO_DEPTH`, `MTP_EXPECT_AUTO_PROFILE`, `MTP_TEST_OUTPUT_DIR`, `SUSHI_PROMPT_MODEL`, `SUSHI_PROMPT_OUTPUT_DIR` | MTP and CLI live tests | Expected profile/depth assertions, live pack opt-in, and output dirs |
| `SUSHI_QSA_NAX_PRECISION`, `QWEN4_REF_DTYPE`, `QWEN4_TEACHER_FIXTURE`, `HF_HUB_OFFLINE`, `QWEN_PREPROCESS_MIN_PIXELS`, `QWEN_PREPROCESS_MAX_PIXELS` | `tests/dump_*_fixtures.py` and parity scripts | Oracle fixture dumpers and Python precision/preprocessing harnesses |
| `ZIG`, `ZIG_VERSION`, `GH_REPO` | `scripts/fetch-zig.sh`, `release.sh` | Zig toolchain and release plumbing |

## Notable removed variables

- `SUSHI_QWEN4_COOLER` / `SUSHI_DSV41_ENGINE`, `MLX_MAX_{MB,OPS}_PER_BUFFER`, `SUSHI_MLX_CALLS_TRACE`: removed in Sushi 2.0 (Sushi Cooler is the sole Metal engine; zero MLX).
- `SUSHI_PREFIX_FS`: removed with the legacy plain-file SSD prefix backend (SSD prefix cache uses the CAS store solely).
- `SUSHI_TEST_TIMES`: replaced by `-Dtest-log=<path>` (`SUSHI_TEST_LOG`, `SUSHI_TEST_STEP`).
- `SUSHI_DSV41_TRANSIENT_PEAK`: generalized to `SUSHI_TRANSIENT_PEAK` across all architectures.
