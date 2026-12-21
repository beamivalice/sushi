# Engine: expert streaming (`--memory-budget-gb` & `--weight-budget-gb`)

Serving MoE checkpoints whose routed experts exceed available memory by streaming experts from SSD: composable total-RAM and weight-cap budget solver, per-layer/rate-group LRU slabs, zero-copy SSD→Metal I/O, speculative route queuing, prefetch, cache bias, and imatrix/hidden capture.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [engine-exl3-experts](engine-exl3-experts.md), [engine-memory-admission](engine-memory-admission.md), [qwen4-arch](qwen4-arch.md), [mimo2-arch](mimo2-arch.md), [glm5-arch](glm5-arch.md), [hy4-flash-arch](hy4-flash-arch.md), [step5-arch](step5-arch.md), [mistral5-arch](mistral5-arch.md), [server-lifecycle](server-lifecycle.md#settings).

## Code map

| File | Role |
|---|---|
| `src/expert_plan.zig` | Host-tier cache plan (`CachePlan`, `BudgetLedger`), byte/bill math (`expertBytes`, `exl3ExpertBytes`, `mxfp4ExpertBytes`, `servedShape`, `makesGroupedUnion`), `CacheProfile`, `rankedWarm`/`unrankedGroupedWarm`, `substituteMisses`/`biasPenalty` |
| `src/billing/budget.zig` | Host-tier streaming budget parsers (`parseMemoryBudgetGbTenths`, `parseWeightBudgetGbTenths`, `parseSsdBudgetGb`), dual resolution (`resolveBudgetDual`, `resolveBudgetCheckedDual`), `RamTier` defaults (`ramDefaultBudget`, `ramDefaultAtLoadForPlan`), total-RAM solver (`SolveConstraints`, `evaluateWeightsBudgetWith`, `solveMemoryBudgetForPackWith`, `resolveStreamedColdLoadGateWith`, `resolveStreamedVision`, `resolveExpertCache`) |
| `src/expert_stream.zig` | Top-level `Engine` orchestrator, `Prepared`, `FillWaitHook`, public route/prefill/borrow/warm APIs |
| `src/expert_stream/cache.zig`, `src/expert_stream/metrics.zig` | Host-tier per-layer LRU (`GroupCache`, `RouteScratch`, `CacheUndo`, `specMatches`, `clampCacheToReady`) and timing/route telemetry (`Breakdown`, `BREAKDOWN_EVERY`) |
| `src/expert_stream/store.zig`, `src/expert_stream/slabs.zig`, `src/expert_stream/txn.zig` | Shard byte-span store (`profiledAllotForVisits`), zero-copy Metal slabs (`SlabOperand`, `GroupedLayer`, `KeptScales`, `LayerState`), RAII fill/staged/alias transactions (`FillTxn`, `Staged`, `AliasTransaction`) |
| `src/expert_stream/prepare.zig`, `src/expert_stream/spec.zig`, `src/expert_stream/borrow.zig`, `src/expert_stream/bulk.zig` | Host/dry/staged/split preparation; speculative cache maps, cache-bias penalties, drop masks; layer pool borrowing; bulk resident/warm loads |
| `src/expert_stream/prefetch.zig`, `src/expert_stream/prefetch_ctl.zig`, `src/expert_stream/decode_overlap.zig` | Background SSD `Prefetcher` + `PrefillTask` (`FILL_WORKERS = 4`, `SERVE_FILL_WORKERS = 8`, `COALESCE_MAX = 16 MiB`); credit/visit control & read-rate probe; non-speculative HIT/MISS async overlap (`DecodeOverlap`) |
| `src/expert_stream/bias_auto.zig` | Per-layer router-gap auto calibration (`samples_per_layer = 512`, `sample_stride = 8`, v3 cache `~/.sushi/cache/bias-auto/<key>.json`) |
| `src/expert_store.zig`, `src/expert_drop.zig`, `src/expert_usage.zig` | `QuantStore` per-expert byte spans (`src/expert_quant.zig` re-export, `src/exl3/pack.zig` STQ spans), `--drop-expert` set, `expert_usage.json` ranking |
| `src/expert_io.zig`, `src/prefetch_plan.zig`, `src/expert_stats.zig` | `F_NOCACHE`/`F_RDAHEAD=0` `FillPool` (`READ_COST_BYTES = 1 MiB`), `PageSlab` epoch leases, zero-copy `importSlab`, `PrefetchCredit`/`rankWanted`, process `/metrics` counters |
| `src/expert_bf16_kernels.zig`, `src/ngram_store.zig`, `src/cooler_warm.zig` | BF16 slab expert kernels, PLE `Bf16NgramStore`, `warmServed` cached-only clamping & dry pipeline discovery |
| `src/mistral5/mistral5_stream.zig` | Cooler-native MLX-free `StreamEngine` for Mistral 5 (dense/ragged MXFP4 & grouped PAIR1 W12) |
| `src/dsv41/dsv41_stream.zig`, `src/glm5/glm5_stream.zig`, `src/hy4flash/hy4_model.zig`, `src/step5/step5_model.zig` | Arch-specific streamed MoE dispatch, async speculative queuing, and split prefill overlap |
| `src/imatrix.zig`, `src/hidden_capture.zig` | GPU imatrix accumulator on streamed BF16 forwards and block-boundary residual capture |

## Supported architectures and layouts

Shared `expert_stream.Engine` (plus Mistral 5's Cooler-native `mistral5_stream.StreamEngine`) streams routed experts keyed by checkpoint layout, sized uniformly by `model_load/streaming.planExpertStreaming` for `serve`, `run`, cold-load admission, and `sushi kld`. Trunk weights (and MiMo's coarse `lm_head`) remain resident; without a budget, non-required packs load resident.

| Model | Checkpoint | Layout | `serve` / `run` / `kld compare` | `kld capture` |
|---|---|---|---|---|
| Qwen3.8-Flash-Next / Qwen4 | Sushi STQ pack | `exl3_k4` | streams (optional) | streams |
| Qwen3.8-Flash-Next / Qwen4 | BF16 source | `bf16_fused` | resident default (PLE on SSD); streams when budgeted | streams (teacher) |
| DeepSeek-V4.1 | Sushi STQ pack (PAIR1 `.gN`) | `exl3_k4` | streams | streams (`kld compare`) |
| DeepSeek-V4.1 | MXFP4 source | `mxfp4_w123` | streams (required) | streams (layer-major) |
| Hy4-Flash | Sushi STQ pack (PAIR1 `.gN`) | `exl3_k4` | streams | streams |
| Hy4-Flash | BF16 source | `bf16_fused` | streams (required) | streams (incl. `--layer-major`) |
| Step-5 | Sushi STQ pack (PAIR1 `.gN`) | `exl3_k4` | streams | streams (`kld compare`) |
| Step-5 | BF16 source (`last_moe_layer_excl = 91`) | `bf16_split` | streams (required) | streams (incl. `--layer-major`) |
| Mistral 5 (Nano-95B / Flash-422B) | MXFP4 / PAIR1 STQ | `mxfp4_w12`, `mxfp4_w12_ragged`, `pair1_w12` | streams (`mistral5_stream.StreamEngine`) | streams |
| MiMo-V2.6-Flash | Sushi EXL3 / MXFP4 source | `exl3_k4` / `mxfp4_individual` | streams (required for MXFP4) | streams (teacher) |
| GLM-5.3-Flash | Sushi EXL3 / BF16 / FP8 | `exl3_k4` / `bf16_individual` / `fp8_individual` | streams (required for BF16/FP8) | BF16 teacher only (FP8 refused) |

- **`bf16_split` & trailing dense layers**: `ExpertSource.split_bf16_banks` streams three 3D BF16 banks (`gate`/`up`/`down_proj.weight`); `ModelConfig` MoE bounds (`first_k_dense_replace..last_moe_layer_excl`) skip trailing dense layers cleanly.
- **Rate groups (`.gN`)**: stream on `qwen4`, `dsv41`, `hy4flash`, `step5` ([below](#rate-groups)); refused under streaming on `mimo2` (`Exl3RateGroupsStreamingUnsupported`) and unsupported on `glm5` (`Exl3RateGroupsUnsupported`).
- **Mistral 5 (`mistral5_stream.zig`)**: Cooler-native `StreamEngine` for dense/ragged MXFP4 and grouped PAIR1. Discovery accepts consolidated index when standard index is absent; resident expert bytes equal full arena plan minus trunk-only plan. Partial caches use per-layer [six column strides](pack-format.md#mistral-5-stq); misses read into shared storage; waves exceeding cache keep original token/rank shape with inactive ranks masked, summed in FP32 and normalized once. On G17, ragged batches switch to INT8 NAX at `>= 25` rows (override `SUSHI_M5_NAX_MIN_ROWS` clamped `8..64`) or `> 512` routed pairs.
- **GLM specifics (`glm5_stream.zig`)**: FP8 experts dequantize to BF16 per layer via `fp8_block` (scratch billed via `fp8ExpertScratchBytes`); streamed GLM refuses `--drafter` (`GlmStreamingSpecUnsupported`); `--layer-major` capture pins one layer at a time (`Stream.pin`).

<a id="vision"></a>
## Vision (`--vision`)

- Streamed loads default vision **off** (logging cost `+X GB, -N slots/layer`; image requests return 400 naming `--vision`), **except** `dsv41`, `hy4flash`, `step5`, and `mistral5` which declare `vision_on_streamed = true` and default vision **on** (`--no-vision` disables). Precedence: `--no-vision` > `--vision` / `vision: true` > default.
- Tower weights are billed resident inside the ledger (`vision` term, `resolveStreamedVision`), shrinking the expert cache; budgets unable to hold the tower plus 2 slots/layer fail with `SsdBudgetBelowVision` (503).
- Encode transient is not permanently reserved, but load admission proves `budget + planned_kv + largestImageEncodeBytes <= wired_limit` (`SsdBudgetExceedsWiredLimit`), and requests bill live via `towerFitFault`. `/props settings.vision` exposes `loaded`, `source`, tower, and encode bytes.

| Model | Tower billed | Largest image | Encode bill |
|---|---|---|---|
| `qwen4` | 597 MB (requantized; 898 MB BF16) | 1,003,520 px (3,920 patches) | 1.77 GB (Cooler D97 arena) |
| `dsv41` | 501 MB (requantized; 0.97 GB BF16) | `max_tokens = 1024`, `ds = 3` (9,198) | `dsv41_vision.encodeScratchBytes` (D97) |
| `hy4flash` | 0.93 GB BF16 / 0.63 GB affine-8 | 1536² cap (9,216) | `hy4_encode_plan.need` (D97) |
| `step5` | 3.69 GiB BF16 / 1.91 GiB affine-8 | 3024 px (`504²` crops + `728²` overview) | `step5_encode_plan` (D97) |
| `mistral5` | 3.34 GiB BF16 / 1.70 GiB FAST8 (Nano); 3.39 / 1.72 GiB (Flash) | 1540² cap (3,025 merged rows) | `arch/media.largestImageEncodeBytes` |
| `mimo2` | 1.46 GB | 1536² cap (9,216) | 2.26 GB |
| `glm5` | 493 MB affine / 1.13 GB BF16 | 8,000 merged tokens (32,000) | ~5.8 GB |

<a id="budget"></a>
## Budget and admission (`src/billing/budget.zig`)

- **`--memory-budget-gb <n[.d]>` (`M`, canonical total-RAM budget, `0.1..512.0` GiB in exact tenths)**: `solveMemoryBudgetForPackWith` deducts serving/KV/arena/vision-encode/warmup overhead and solves for the largest whole-slot weights budget `W <= min(M, max_weights_bytes)` passing all load/preflight checks. If resident weights + serving fit inside both `M` and any weight cap, it stops at `W_resident` (zero workspace/bounce) leaving extra room for context; otherwise refusal names the exact minimum `--memory-budget-gb <X.Y>` (or `--weight-budget-gb <X.Y>` via `refusal.weightBudgetBelowText` when `max_weights_bytes` binds).
- **`--weight-budget-gb <n[.d]>` (`W`, `0.1..512.0` GiB, 1 decimal) and backwards-compatible whole-GiB alias `--ssd-budget-gb <n>`**: caps resident weights (trunk + MTP + vision) + union workspace + selected slab + bounce + MLX pool + kept scales + expert cache (KV/arena sit beside it). Composable with `--memory-budget-gb` when `W <= M` (`M - W` stays reserved for KV cache, prefill chunks, and concurrency, e.g. `--memory-budget-gb 53 --weight-budget-gb 42`). Passing both `--weight-budget-gb` and `--ssd-budget-gb` (or both settings keys) is rejected (`ConflictingBudgetFlags`/`ConflictingBudgetSettings`); `W > M` is rejected (`WeightBudgetExceedsMemoryBudget`).
- **Monotonic chunk solver & off-ledger ceiling**: `legacy_mlx.streamedLedgerArenaChunk` / `streamedOffLedgerArenaChunk` walk candidate rungs ascending (`ascendStreamedArenaChunk`) so chunk arena reservations stay monotonic in `W`. On tail-aliasing loads (`canTailAliasNow`), `SolveConstraints.machine_room_bytes` guards against mount-room inversions (`unaliased_arena > room -| W -| kv_offload_slab_bytes`) for the reserved rung (`<= 4096` by default, or `b.min` when `--prefill-chunk-min` asks higher) so tight 64 GB budgets stay monotonic without sacrificing slots for an unaliased 8192-row arena on 128 GB (`M = 114`). Off-ledger models (`mistral5`, legacy MLX) enforce `M` per model via `policy.effectiveCeilingForConfig` (`otherModelsPromised` + `ModelRegistry.off_ledger_resident_bytes`), while `transferHeadroomNow` remains uncapped by `M`.
- **Resident mode**: when budget holds `StoreShape.all_bytes` beside trunk/MTP/vision, union workspace, selected slab, and bounce are omitted; all experts preload at boot (`[expert-stream] resident:`), and GPU `resident_map` routes with zero host picks reads (`Engine.residentRoute`).
- **Union-within-cache (`union_within_cache`)**: `hy4flash` and `step5` route within per-group pool capacities without allocating a union workspace on served loads (`makesGroupedUnion = false`; overflowing routes return `RouteWiderThanCache`).
- **Precedence & `RamTier` defaults**: CLI flag > `model-settings.json` > `ramDefaultBudget` (for archs setting `serve_defaults.ram_budget`: `dsv41`, `hy4flash`, `step5`, `mistral5`) > `ExpertStreamingRequired` (503):
  - `96 GB` Mac: 80 GiB; `128 GB` Mac: 96 GiB (108 GiB when `iogpu.wired_limit_mb >= 120000`).
  - `48 / 64 / 192 / 256 / 512 GB` Macs (plus `32 / 36 GB` Macs for Mistral 5 `pair1_w12`): target full resident need, stepping down to the largest fitting streamed whole-GiB budget (and shrinking `kv_offload_slab_bytes` down to `min_slab` when that preserves resident experts).
- **Fill-peak billing (`billing/policy.billedFillPeakBytes`)**: `qwen4`, `dsv41`, `hy4flash`, `step5`, and `mistral5` (`fills_slabs_in_place` or `longCtxGated`) bill zero per-request fill peak (`loadStagingBytes` bills preallocated `workspace_bytes` once at load); `mimo2` and `glm5` keep fill-peak billing.
- **MTP/drafters under streaming (`streamed_mtp_head`)**: resident by default on `qwen4` (`.exl3_k4`), `dsv41` (`.exl3_k4`, `.mxfp4_w123`), `hy4flash` (`.exl3_k4`, `.bf16_fused`), `step5` (`.exl3_k4`, `.bf16_split`), and `mistral5` (`.mxfp4_w12`, `.mxfp4_w12_ragged`, `.pair1_w12`). Other streamed packs/layouts refuse explicit `--mtp` (`ExpertStreamingMtpUnsupported`) and resolve off. Explicit `--drafter` on streamed `qwen4` bills DFlash2 beside trunk.
- **Imatrix headroom**: imatrix accumulators reduce available GPU headroom read by admission.

## Cache policy, warming, borrowing, and drops

- **LRU (`GroupCache`)**: per-layer LRU touching all route hits before admitting misses; surplus misses spill to union workspace. `Engine.route_scratch` reuses host scratch across synchronous routes (debug-guarded by `in_route`).
- **Profiled per-layer split**: `expert_cache_profile.json` lets `profiledAllotForVisits` redistribute uniform cache bytes across rate-grouped layers by hits/byte at unchanged total bill.
- **`--drop-expert n` (`src/expert_drop.zig`, `src/expert_usage.zig`)**: ranks by `expert_usage.json` (granularity 8, always preserving each rate group's most-used expert), masks dropped experts with `-inf` in router logits (`Engine.dropMask` / DeepSeek bias), and excludes them from ledger/pools/warm (`ExpertDropped` if routed).
- **Load-time warm**: fills `floor(0.8 * slots_per_layer)` lowest kept ids per MoE layer (`unrankedGroupedWarm` caps each rate group to `gl.slots[g]`), or 100% of slots ranked by `expert_usage.json` (`rankedWarm`, most-used last so they stay MRU).
- **Layer borrowing (`borrowLayer`/`restoreLayer`)**: releases a rate-grouped layer's pool slabs during heavy prefill (DeepSeek STQ) and serves its routes via the union workspace; publishes lendable bytes to `ModelConfig.expert_borrow_bytes`.
- **Warm clamping & dry discovery (`cooler_warm.warmServed`)**: clamps uncached warm picks to ready cached slots (`setWarmCacheOnly`) and runs `archWarmDryPipelines` (`prepareDrySplit` with `dry_makes = true`) to compile served Metal pipelines without SSD reads, leaving only the unclamped `longest` request (`WarmOverBill`) and sampler/image/edge probes live.

<a id="rate-groups"></a>
## Rate groups under streaming

- Each rate group owns a `GroupCache` and contiguous region inside the layer's 9 slabs (`GroupedLayer.sizePools` spends `slots_per_layer × mean_expert_bytes`, pinning small groups to `>= 1` slot). `Ragged.initPools` rebuilds the resident `Ragged` bank over global slot ids for bit-identical `moeRagged` execution.
- **Wide split & staged fills**: prefill routes (`prepareHostWide`) keep hits/admits in cache pools and spill only declined misses to union via `Ragged.initSplit` (zero host copies). `prepareHostStaged`/`fillStaged` reads stage 0 scales then group-by-group trellises, allowing `EarlyPlanes.start` to overlap group `g` gate/up GEMMs with group `g+1` SSD reads.
- **Kept host scales (`KeptScales`)**: DeepSeek STQ on Cooler caches each expert's small scale vectors in RAM on first miss (billed whole in ledger) so future misses read only trellises.
- **Failure atomicity**: before any slab byte is written, `CacheUndo` rolls back hit-only age logs (`touched`) or copied pools (`full`); once a write begins, failures empty only written slots (`invalidateUnready`).

<a id="decode-schedule"></a>
## Decode schedule, overlap, and prefetch

- **Speculative GPU map (`specRoute` / `specGrouped`)**: queues routed experts from a GPU copy of the cache map (kept in sync by `refreshSpec`) before reading router ids on host; discards and rebuilds on miss (`specMatches`). Qwen4 defers at most 1 GDN MoE layer (`SUSHI_EXPERT_DEFER_SYNC=1` forces sync); DeepSeek STQ (`dsv41_stream.StqStream`) settles 1 layer late, falling back to waiting schedule on unions, wide chunks, lossy picks, or high miss rates (`SUSHI_DSV41_READ_DIAG=1` logs read counts).
- **Non-speculative HIT/MISS overlap (`src/expert_stream/decode_overlap.zig`)**: `beginDecodeOverlap` starts an async `FillPool` read of misses into disjoint `grouped_union` slabs while the GPU immediately executes HITs on `cache_ragged`, then `finishDecodeOverlap` runs the miss redo (zero `ReadsFillingSlab` collision, Cooler D97 static-bill safe).
- **Overlapping split prefill (`startPrefillSplit` / `finishPrefillSplit`)**: `hy4_model.moeStqStreamed` overlaps SSD fills for layer `l` with prior GPU work (`lat_down`, `moeShared`, routed accumulation).
- **Background prefetch (`--ssd-prefetch <0..100|auto>`, default `0` = off; pins `<model>.ssd_prefetch` via launch lock for both `<n>` and `auto`; `auto` starts at 65 and adapts within 10..100 after an initial 10-forward window from observed hit/waste/late outcomes, skipping zero-activity forwards and logging each adjustment)**: predicts experts `d` layers ahead (`d >= 2`), ranks via `prefetch_plan.rankWanted` (aware of cache-bias penalty), and meters reads via `PrefetchCredit` (`pct × probed_rate × wall - demand`, calibrated by `probeReadRate`). Two-phase staging reads into worker-private buffers (Phase 1) before slab copy under `committing_layer` (Phase 2); `specGrouped` detaches Phase 2 so hits discard parked reads and misses harvest them.

## Lossy routing: pick tolerance and <a id="cache-bias"></a>cache bias

- **`--expert-pick-tolerance <0..0.6>` (default `0` = exact)**: at decode widths (`<= DECODE_ROWS_MAX = 16`, never prefill or imatrix), substitutes a missed expert with the best cached expert whose probability is `>= (1 - tol)` of the missed one (`substituteMisses`, unbiased log-sigmoid on MiMo, sqrt-softplus on DeepSeek), preserving the missed expert's routing weight. Capped at `PICK_STARVE_LIMIT = 3` consecutive swaps before forced fetch. One-row decode runs `expertPickGpu` verified by host. Ignored when all layers are resident or on GLM.
- **`--expert-cache-bias <off|low|medium|high|max|auto|0..2>` (default `off`; `auto` requires `cache_bias_auto = true`, starts at `medium`, and walks the target mean from the live decode-width hit rate, 97–99% band, ×0.5–×2 of the start; disabled under TP)**: subtracts a penalty from uncached experts' router selection scores at decode widths while keeping routing weights unbiased. Enabled where `ExpertStreamTraits.cache_bias` is true (`dsv41` STQ, `qwen4`, `mistral5`, `hy4flash` STQ, `step5` STQ/BF16); ignored when `--expert-pick-tolerance > 0` or on `kld capture`.
  - Per-arch preset scales (`cache_bias_scale`): `dsv41` `0.35 / 0.70 / 1.10 / 1.50`; `qwen4` `0.20 / 0.50 / 1.00 / 2.00`; `mistral5` / `hy4flash` / `step5` `0.05 / 0.15 / 0.35 / 1.00`. Raw floats (`0..2`) pass through as flat native scalars.
  - **Auto-calibrated per-layer profiles (`cache_bias_auto = true`: `dsv41` STQ, `qwen4`, streamable `mistral5`)**: `bias_auto.zig` collects `samples_per_layer = 512` decode-width top1-top2 score gaps (`sample_stride = 8`, staggered by layer), stores model-intrinsic normalized ratios `r_l = median_gap[l] / mean(median_gap)` in `~/.sushi/cache/bias-auto/<key>.json` (`cache_format_version = 3`), and scales to any preset clamped to `[0.25, 3.0] × target_mean`.
  - Both `--expert-pick-tolerance` and `--expert-cache-bias` isolate their SSD prefix-cache namespaces (`-pick`, `-cbias<hex>`).

<a id="io"></a>
## Zero-copy slab I/O (`src/expert_io.zig`)

- **`FillPool`**: `F_NOCACHE` + `F_RDAHEAD = 0` positioned `pread`s, fd cache validated by `(dev, ino, size, mtime)`, sorted/coalesced up to `COALESCE_MAX = 16 MiB`, split across workers by read cost (`READ_COST_BYTES = 1 MiB` per read via `partitionByMidpoint`). Serving pool uses `SERVE_FILL_WORKERS = 8` (P0 on `ssd_io_governor`); prefetch pool uses `FILL_WORKERS = 4` (P1, yields to P0, aborts on `CancelWatch`). `BOUNCE_BYTES = 12 × 16 MiB` bills both.
- **Pair-major direct reads**: pair-major packs store tile-major order on disk (`FillSpan.tile == null`), coalescing and landing directly into page-aligned slabs when `(offset, len, dst)` are page-aligned; legacy tile-order spans permute via bounce (`layout.tileMajor`).
- **Slab lifecycle & import**: `PageSlab` enforces `free → filling → ready → leased → readers_complete → reclaimable` (CPU writes only in `filling`). `importSlab` wraps via `mlx_array_new_data_managed_payload` (or Cooler engine stream) and verifies pointer identity (`ExpertSlabImportCopied` refuses copies). Because MLX runs payload deleters asynchronously after `mlx_array_free`, `SlabOperand.destroy` waits for the deleter and leaks safely rather than unmapping live buffers.
- **Diagnostics**: `[expert-stream] forward=` logs `hits`, `fill_ms`, `copy_ms`, `bounced_gb`, `reshuffled_gb`, `staged_routes` (debug-only when `Engine.allResident`).

<a id="imatrix"></a>
## Imatrix & hidden capture, and discovery

- **Imatrix (`SUSHI_IMATRIX_OUT=<abs>.safetensors`, `src/imatrix.zig`)**: accumulates per-layer per-expert `sum(x²)` and routed counts on GPU keyed by global expert ids during streamed BF16 forwards (`qwen4`, `mimo2` incl. `o_proj`/`lm_head`, `glm5` incl. `--imatrix-windows` and resumable `--layer-major`, `dsv41` layer-major); flushed on the inference thread.
- **Hidden capture (`SUSHI_HIDDEN_OUT=<abs dir>`, `src/hidden_capture.zig`)**: under `sushi kld capture`, appends raw bf16 block-boundary residuals (`boundary-XX.bin`) and `tokens.bin`. Output files are created exclusively (`O_EXCL`/`O_NOFOLLOW`, rejecting symlinks/hard-links).
- **Discovery**: unquantized MoE checkpoints with a complete streaming index register with `streaming: true`, `memory_budget_gb`, `weight_budget_gb`, and `ssd_budget_gb`. Archs with `Facts.resident_bf16` (`qwen4`, `mistral5`) omit `streaming_required` and exclude `Facts.ssd_tables` from `bytes_on_disk`; archs without `resident_bf16` (`mimo2`, `glm5`, `dsv41`, `hy4flash`, `step5`) emit `streaming_required: true` and `input_modalities: ["text"]` unless `vision_on_streamed`.

## Guards

`tests/test_exl3_streaming.sh`, `tests/test_streamed_vision.sh`, `tests/qwen4/test_bf16_streaming.sh`, `tests/test_cold_load.sh`, `zig build test-host` (`expert_plan.zig`, `billing/budget_test.zig`, `expert_stream/cache.zig`, `expert_stream/bias_auto.zig`, `prefetch_plan.zig`).
