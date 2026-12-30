# Engine: expert streaming (`--memory-budget-gb` & `--weight-budget-gb`)

Serving MoE checkpoints whose routed experts exceed available memory by streaming experts from SSD: composable total-RAM and weight-cap budget solver, per-layer/rate-group 2-segment SLRU slabs, zero-copy SSD→Metal I/O, speculative route queuing, prefetch, cache bias, and imatrix/hidden capture.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [engine-trellis-experts](engine-trellis-experts.md), [engine-memory-admission](engine-memory-admission.md), [qwen4-arch](qwen4-arch.md), [dsv41-arch](dsv41-arch.md), [mistral5-arch](mistral5-arch.md), [server-lifecycle](server-lifecycle.md#settings).

## Code map

| File | Role |
|---|---|
| `src/expert_plan.zig` | Host-tier cache plan (`CachePlan`, `BudgetLedger`), byte/bill math (`expertBytes`, `trellisExpertBytes`, `mxfp4ExpertBytes`, `servedShape`, `makesGroupedUnion`), `CacheProfile`, `rankedWarm`/`unrankedGroupedWarm`, `substituteMisses`/`biasPenalty` |
| `src/billing/budget.zig` | Host-tier streaming budget parsers (`parseMemoryBudgetGbTenths`, `parseWeightBudgetGbTenths`, `parseSsdBudgetGb`), dual resolution (`resolveBudgetDual`, `resolveBudgetCheckedDual`), `RamTier` defaults (`ramDefaultBudget`, `ramDefaultAtLoadForPlan`), total-RAM solver (`SolveConstraints`, `evaluateWeightsBudgetWith`, `solveMemoryBudgetForPackWith`, `resolveStreamedColdLoadGateWith`, `resolveStreamedVision`, `resolveExpertCache`) |
| `src/expert_stream.zig` | Top-level `Engine` orchestrator, `Prepared`, `FillWaitHook`, public route/prefill/borrow/warm APIs |
| `src/expert_stream/cache.zig`, `src/expert_stream/metrics.zig` | Host-tier per-layer 2-segment SLRU/LRU (`GroupCache`, `RouteScratch`, `CacheUndo`, `specMatches`, `clampCacheToReady`) and timing/route telemetry (`Breakdown`, `BREAKDOWN_EVERY`) |
| `src/expert_stream/store.zig`, `src/expert_stream/slabs.zig`, `src/expert_stream/txn.zig` | Shard byte-span store (`profiledAllotForVisits`), zero-copy Metal slabs (`SlabOperand`, `GroupedLayer`, `KeptScales`, `LayerState`), RAII fill/staged/alias transactions (`FillTxn`, `Staged`, `AliasTransaction`) |
| `src/expert_stream/prepare.zig`, `src/expert_stream/spec.zig`, `src/expert_stream/borrow.zig`, `src/expert_stream/bulk.zig` | Host/dry/staged/split preparation; speculative cache maps, cache-bias penalties, drop masks; layer pool borrowing; bulk resident/warm loads |
| `src/expert_stream/prefetch.zig`, `src/expert_stream/prefetch_ctl.zig`, `src/expert_stream/decode_overlap.zig` | Background SSD `Prefetcher` + `PrefillTask` (`FILL_WORKERS = 4`, `SERVE_FILL_WORKERS = 8`, `COALESCE_MAX = 16 MiB`); credit/visit control & read-rate probe; non-speculative HIT/MISS async overlap (`DecodeOverlap`) |
| `src/expert_stream/bias_auto.zig` | Per-layer router-gap auto calibration (`samples_per_layer = 512`, `sample_stride = 8`, v3 cache `~/.sushi/cache/bias-auto/<key>.json`) |
| `src/expert_store.zig`, `src/expert_drop.zig`, `src/expert_usage.zig` | `QuantStore` per-expert byte spans (`src/expert_quant.zig` re-export, `src/trellis/pack.zig` STQ spans), `--drop-expert` set, `expert_usage.json` ranking |
| `src/expert_io.zig`, `src/prefetch_plan.zig`, `src/expert_stats.zig` | `F_NOCACHE`/`F_RDAHEAD=0` `FillPool` (`READ_COST_BYTES = 1 MiB`), `PageSlab` epoch leases, zero-copy `importSlab`, `PrefetchCredit`/`rankWanted`, process `/metrics` counters |
| `src/expert_bf16_kernels.zig`, `src/ngram_store.zig`, `src/cooler_warm.zig` | BF16 slab expert kernels, PLE `Bf16NgramStore`, `warmServed` cached-only clamping & dry pipeline discovery |
| `src/mistral5/mistral5_stream.zig` | Cooler-native `StreamEngine` for Mistral 5 (dense/ragged MXFP4 & grouped PAIR1 W12) |
| `src/dsv41/dsv41_stream.zig` | Arch-specific streamed MoE dispatch, async speculative queuing, and split prefill overlap |
| `src/imatrix.zig`, `src/hidden_capture.zig` | GPU imatrix accumulator on streamed BF16 forwards and block-boundary residual capture |

## Supported architectures and layouts

Shared `expert_stream.Engine` (plus Mistral 5's Cooler-native `mistral5_stream.StreamEngine`) streams routed experts keyed by checkpoint layout, sized uniformly by `model_load/streaming.planExpertStreaming` for `serve`, `run`, cold-load admission, and `sushi kld`. Trunk weights remain resident; without a budget, non-required packs load resident.

| Model | Checkpoint | Layout | `serve` / `run` / `kld compare` | `kld capture` |
|---|---|---|---|---|
| Qwen3.8-Flash-Next / Qwen4 | Sushi STQ pack | `trellis_k4` | streams (optional) | streams |
| Qwen3.8-Flash-Next / Qwen4 | BF16 source | `bf16_fused` | resident default (PLE on SSD); streams when budgeted | streams (teacher) |
| DeepSeek-V4.1 | Sushi STQ pack (PAIR1 `.gN`) | `trellis_k4` | streams | streams (`kld compare`) |
| DeepSeek-V4.1 | MXFP4 source | `mxfp4_w123` | streams (required) | streams (layer-major) |
| Mistral 5 (Nano-95B / Flash-422B) | MXFP4 / PAIR1 STQ | `mxfp4_w12`, `mxfp4_w12_ragged`, `pair1_w12` | streams (`mistral5_stream.StreamEngine`) | streams |
| Hy4.1-Flash | Sushi STQ pack (PAIR1 `.gN`) / BF16 source | `trellis_k4`, `bf16_fused` | streams (optional; Engram on SSD) | streams (layer-major) |

- **Trailing dense layers**: `ModelConfig` MoE bounds (`first_k_dense_replace..last_moe_layer_excl`) skip trailing dense layers cleanly.
- **Rate groups (`.gN`)**: stream on `qwen4`, `dsv41`, and `hy4flash` ([below](#rate-groups)).
- **Mistral 5 (`mistral5_stream.zig`)**: Cooler-native `StreamEngine` for dense/ragged MXFP4 and grouped PAIR1. Discovery accepts consolidated index when standard index is absent; resident expert bytes equal full arena plan minus trunk-only plan. Partial caches use per-layer [six column strides](pack-format.md#mistral-5-stq); misses read into shared storage; ragged fills read `w1`/`w2` straight into their slot slabs and bounce only the scale runs, decoding Mode 1/2 four codes per byte in the common case; waves exceeding cache keep original token/rank shape with inactive ranks masked, summed in FP32 and normalized once. Wide prefill, cache-biased decode, and miss-heavy decode route before queuing latent/shared projections, so the router readback and SSD fill overlap that GPU work; unbiased narrow decode keeps the speculative slot map until a miss marks the layer miss-heavy. When a route overflows the layer's slots by less than one block and enough hits exist, the overflow misses refill the retired hit wave's slots while the rest of the hits compute, overlapping the overflow SSD fill without extra memory. On G17, ragged batches switch to INT8 NAX at `>= 25` rows (override `SUSHI_M5_NAX_MIN_ROWS` clamped `8..64`) or `> 512` routed pairs.

<a id="vision"></a>
## Vision (`--vision`, `--vision-dynamic`)

- Streamed loads default vision **off** (logging cost `+X GB, -N slots/layer`; image requests return 400 naming `--vision`), **except** `dsv41`, `mistral5`, and `hy4flash` which declare `vision_on_streamed = true` and default vision **on** (`--no-vision` disables). Precedence: `--no-vision` > `--vision-dynamic` (implies vision on) / `--vision` > `model-settings.json` `vision` > `vision_dynamic` > arch default (`vision_dynamic_default = false`).
- **Resident mode (default when vision is on)**: tower weights are billed resident inside the ledger (`vision` term, `resolveStreamedVision`), shrinking the expert cache; budgets unable to hold the tower plus 2 slots/layer fail with `SsdBudgetBelowVision` (503).
- **Dynamic mode (`--vision-dynamic` / `vision_dynamic: true`)**: excludes the tower from resident weight bills (`0 B` GPU RAM at rest) across all 4 architectures (`qwen4`/`qwen4_exp`, `dsv41`, `mistral5`, `hy4flash`), in both full-resident and streamed loads. Cold loads precompile vision PSOs via a zero-byte dry phantom tower (`init_dry_tower_for_plan`) before `core.seal(true)` (`0` late PSO compiles on first image). Uncached images/videos stream vision shards from SSD into unpinned `WeightArena` slabs (`F_NOCACHE`, zero `mlock`), reserve `Line.vision_attach` (`B_attach`) once across active interleaved `EncodeRun` leases, and tear down deterministically (`mlx.engine.close()` → `tower.deinit()` → `commitResident()` → `trim()`) as soon as `active_leases == 0`. Repeat cached images (`VisionEmbCache` hit) perform `0` attaches; missing vision weights degrade cleanly to text-only via zero-I/O `arch_media.hasVisionWeights`. Under streaming, `solveMemoryBudgetForPackWith` enforces `effective_serving_floor = max(serving_floor, vision_transient_floor)` so freed tower RAM converts directly into extra expert cache slots whenever serving headroom already covers `B_attach`. Under TP2, `dsv41` and `mistral5` (`tp_vision_rank0_only = true`) attach only on Rank 0 (while keeping DeepSeek's 60 KB `layers.*.ffn.gate.bias_vl` resident on all ranks).
- Encode transient is not permanently reserved, but load admission proves `budget + planned_kv + largestImageEncodeBytes <= wired_limit` (`SsdBudgetExceedsWiredLimit`), and requests bill live via `towerFitFault` (including `B_attach` when dynamic). `/props settings.vision` exposes `loaded`, `source`, `mode` (`off|resident|dynamic`), `dynamic`, `attached` (lock-free atomic), `tower_bytes`, `attach_bytes`, and `encode_bytes`.

| Model | Tower billed (resident / dynamic `B_attach`) | Largest image | Encode bill |
|---|---|---|---|
| `qwen4` | 597 MB (requantized; 898 MB BF16) / ~639 MB (`~898 MB` BF16) | 1,003,520 px (3,920 patches) | 1.77 GB (Cooler D97 arena) |
| `dsv41` | 501 MB (requantized; 0.97 GB BF16) / ~595 MB (`~970 MB` BF16) | `max_tokens = 1024`, `ds = 3` (9,198) | `dsv41_vision.encodeScratchBytes` (D97) |
| `mistral5` | 3.34 GiB BF16 / 1.70 GiB FAST8 (Nano); 3.39 / 1.72 GiB (Flash) | 1540² cap (3,025 merged rows) | `arch/media.largestImageEncodeBytes` |
| `hy4flash` | ~530 MB FAST8 / ~933 MB BF16 | `hy4_config.vision_max_pixels` | `hy4_media.scratchBytes` (D97) |

<a id="budget"></a>
## Budget and admission (`src/billing/budget.zig`)

- **`--memory-budget-gb <n[.d]>` (`M`, canonical total-RAM budget, `0.1..512.0` GiB in exact tenths)**: `solveMemoryBudgetForPackWith` deducts serving/KV/arena/vision-encode/warmup overhead and solves for the largest whole-slot weights budget `W <= min(M, max_weights_bytes)` passing all load/preflight checks. If resident weights + serving fit inside both `M` and any weight cap, it stops at `W_resident` (zero workspace/bounce) leaving extra room for context; otherwise refusal names the exact minimum `--memory-budget-gb <X.Y>` (or `--weight-budget-gb <X.Y>` via `refusal.weightBudgetBelowText` when `max_weights_bytes` binds).
- **`--weight-budget-gb <n[.d]>` (`W`, `0.1..512.0` GiB, 1 decimal) and backwards-compatible whole-GiB alias `--ssd-budget-gb <n>`**: caps resident weights (trunk + MTP + vision) + union workspace + selected slab + bounce + MLX pool + kept scales + expert cache (KV/arena sit beside it). Composable with `--memory-budget-gb` when `W <= M` (`M - W` stays reserved for KV cache, prefill chunks, and concurrency, e.g. `--memory-budget-gb 53 --weight-budget-gb 42`). Passing both `--weight-budget-gb` and `--ssd-budget-gb` (or both settings keys) is rejected (`ConflictingBudgetFlags`/`ConflictingBudgetSettings`); `W > M` is rejected (`WeightBudgetExceedsMemoryBudget`).
- **Monotonic chunk solver & off-ledger ceiling**: `ledger_plan.streamedLedgerArenaChunk` / `streamedOffLedgerArenaChunk` walk candidate rungs ascending (`ascendStreamedArenaChunk`) so chunk arena reservations stay monotonic in `W`. On tail-aliasing loads (`canTailAliasNow`), `SolveConstraints.machine_room_bytes` guards against mount-room inversions (`unaliased_arena > room -| W -| kv_offload_slab_bytes`) for the reserved rung (`<= 4096` by default, or `b.min` when `--prefill-chunk-min` asks higher) so tight 64 GB budgets stay monotonic without sacrificing slots for an unaliased 8192-row arena on 128 GB (`M = 114`). Off-ledger models (`mistral5`) enforce `M` per model via `policy.effectiveCeilingForConfig` (`otherModelsPromised` + `ModelRegistry.off_ledger_resident_bytes`), while `transferHeadroomNow` remains uncapped by `M`.
- **Resident mode**: when budget holds `StoreShape.all_bytes` beside trunk/MTP/vision, union workspace, selected slab, and bounce are omitted; all experts preload at boot (`[expert-stream] resident:`), and GPU `resident_map` routes with zero host picks reads (`Engine.residentRoute`).
- **Union-within-cache (`union_within_cache`)**: routes within per-group pool capacities without allocating a union workspace on served loads (`makesGroupedUnion = false`; overflowing routes return `RouteWiderThanCache`).
- **Precedence & `RamTier` defaults**: CLI flag > `model-settings.json` > `ramDefaultBudget` (for archs setting `serve_defaults.ram_budget`: `dsv41`, `mistral5`, `hy4flash`) > `ExpertStreamingRequired` (503):
  - `96 GB` Mac: 80 GiB; `128 GB` Mac: 96 GiB (108 GiB when `iogpu.wired_limit_mb >= 120000`).
  - `32 / 36 / 48 / 64 / 192 / 256 / 512 GB` Macs: target full resident need, stepping down to the largest fitting streamed whole-GiB budget (and shrinking `kv_offload_slab_bytes` down to `min_slab` when that preserves resident experts).
- **Fill-peak billing (`billing/policy.billedFillPeakBytes`)**: `qwen4`, `dsv41`, `mistral5`, and `hy4flash` (`fills_slabs_in_place` or `longCtxGated`) bill zero per-request fill peak (`loadStagingBytes` bills preallocated `workspace_bytes` once at load).
- **MTP/drafters under streaming (`streamed_mtp_head`)**: resident by default on `qwen4` (`.trellis_k4`), `dsv41` (`.trellis_k4`, `.mxfp4_w123`), `mistral5` (`.mxfp4_w12`, `.mxfp4_w12_ragged`, `.pair1_w12`), and `hy4flash` (`.trellis_k4`, `.bf16_fused`). Other streamed packs/layouts refuse explicit `--mtp` (`ExpertStreamingMtpUnsupported`) and resolve off.
- **Imatrix headroom**: imatrix accumulators reduce available GPU headroom read by admission.

## Cache policy, warming, borrowing, and drops

- **2-segment SLRU (`GroupCache`)**: per-layer/rate-group 2-segment SLRU (default; override `SUSHI_EXPERT_CACHE_POLICY=lru|slru`), splitting partial caches (`capacity >= 4`) into 75% protected / 25% probationary (`defaultProtectedCap`). Demand and prefetch admissions enter probationary (prefetches at LRU tail); a subsequent demand hit promotes ready probationary slots to protected (demoting the oldest protected slot to probationary MRU). Eviction drains probationary before protected, touching all route hits before admitting misses; surplus misses spill to union workspace. Tiny (`capacity < 4`) and full-residency pools degrade to pure LRU. `Engine.route_scratch` reuses host scratch across synchronous routes (debug-guarded by `in_route`).
- **Profiled per-layer split**: `expert_cache_profile.json` lets `profiledAllotForVisits` redistribute uniform cache bytes across rate-grouped layers by hits/byte at unchanged total bill.
- **`--drop-expert n` (`src/expert_drop.zig`, `src/expert_usage.zig`)**: ranks by `expert_usage.json` (granularity 8, always preserving each rate group's most-used expert), masks dropped experts with `-inf` in router logits (`Engine.dropMask` / DeepSeek bias), and excludes them from ledger/pools/warm (`ExpertDropped` if routed). `Engine.dropMask` caches one row per logits dtype (`float32`/`bfloat16`/`float16`, pre-built by `fixSpecMaps`) so wide prefill and decode never reallocate or escape D97 arenas.
- **Load-time warm**: fills `floor(0.8 * slots_per_layer)` lowest kept ids per MoE layer (`unrankedGroupedWarm` caps each rate group to `gl.slots[g]`), or 100% of slots ranked by `expert_usage.json` (`rankedWarm`, most-used last so they stay MRU).
- **Layer borrowing (`borrowLayer`/`restoreLayer`)**: releases a rate-grouped layer's pool slabs during heavy prefill (DeepSeek STQ) and serves its routes via the union workspace; publishes lendable bytes to `ModelConfig.expert_borrow_bytes`.
- **Warm clamping & dry discovery (`cooler_warm.warmServed`)**: clamps uncached warm picks to ready cached slots (`setWarmCacheOnly`) and runs `archWarmDryPipelines` (`prepareDrySplit` with `dry_makes = true`) to compile served Metal pipelines without SSD reads, leaving only the unclamped `longest` request (`WarmOverBill`) and sampler/image/edge probes live.

<a id="rate-groups"></a>
## Rate groups under streaming

- Each rate group owns a `GroupCache` and contiguous region inside the layer's 9 slabs (`GroupedLayer.sizePools` spends `slots_per_layer × mean_expert_bytes`, pinning small groups to `>= 1` slot). `Ragged.initPools` rebuilds the resident `Ragged` bank over global slot ids for bit-identical `moeRagged` execution.
- **Wide split & staged fills**: prefill routes (`prepareHostWide`) keep hits/admits in cache pools and spill only declined misses to union via `Ragged.initSplit` (zero host copies). `prepareHostStaged`/`fillStaged` reads stage 0 scales then group-by-group trellises, allowing `EarlyPlanes.start` to overlap group `g` gate/up GEMMs with group `g+1` SSD reads.
- **Kept host scales (`KeptScales`)**: DeepSeek STQ on Cooler caches each expert's small scale vectors in RAM on first miss (billed whole in ledger) so future misses read only trellises.
- **Failure atomicity**: before any slab byte is written, `CacheUndo` rolls back hit-only age/segment logs (`touched`) or copied pools (`full`); once a write begins, failures empty only written slots (`invalidateUnready`).

<a id="decode-schedule"></a>
## Decode schedule, overlap, and prefetch

- **Speculative GPU map (`specRoute` / `specGrouped`)**: queues routed experts from a GPU copy of the cache map (kept in sync by `refreshSpec`) before reading router ids on host; discards and rebuilds on miss (`specMatches`). Qwen4 defers at most 1 GDN MoE layer (`SUSHI_EXPERT_DEFER_SYNC=1` forces sync); DeepSeek STQ (`dsv41_stream.StqStream`) settles 1 layer late, falling back to waiting schedule on unions, wide chunks, lossy picks, or high miss rates (`SUSHI_DSV41_READ_DIAG=1` logs read counts).
- **Non-speculative HIT/MISS overlap (`src/expert_stream/decode_overlap.zig`)**: `beginDecodeOverlap` starts an async `FillPool` read of misses into disjoint `grouped_union` slabs while the GPU immediately executes HITs on `cache_ragged`, then `finishDecodeOverlap` runs the miss redo (zero `ReadsFillingSlab` collision, Cooler D97 static-bill safe).
- **Overlapping split prefill (`startPrefillSplit` / `finishPrefillSplit`)**: `hy4_model.moeStqStreamed` overlaps SSD fills for layer `l` with prior GPU work (`lat_down`, `moeShared`, routed accumulation).
- **Background prefetch (`--ssd-prefetch <0..100|auto>`, default `0` = off; pins `<model>.ssd_prefetch` via launch lock for both `<n>` and `auto`; `auto` starts at 65 and adapts within 10..100 after an initial 10-forward window from observed hit/waste/late outcomes, skipping zero-activity forwards and logging each adjustment)**: predicts experts `d` layers ahead (`d >= 2`), ranks via `prefetch_plan.rankWanted` (aware of cache-bias penalty), and meters reads via `PrefetchCredit` (`pct × probed_rate × wall - demand`, calibrated by `probeReadRate`). Two-phase staging reads into worker-private buffers (Phase 1) before slab copy under `committing_layer` (Phase 2); `specGrouped` detaches Phase 2 so hits discard parked reads and misses harvest them.

## Lossy routing: pick tolerance and <a id="cache-bias"></a>cache bias

- **`--expert-pick-tolerance <0..0.6>` (deprecated; prefer `--expert-cache-bias`; default `0` = exact)**: at decode widths (`<= DECODE_ROWS_MAX = 16`, never prefill or imatrix), substitutes a missed expert with the best cached expert whose probability is `>= (1 - tol)` of the missed one (`substituteMisses`, unbiased log-sigmoid on MiMo, sqrt-softplus on DeepSeek), preserving the missed expert's routing weight. Capped at `PICK_STARVE_LIMIT = 3` consecutive swaps before forced fetch. One-row decode runs `expertPickGpu` verified by host. Ignored when all layers are resident or on GLM.
- **`--expert-cache-bias <off|verylow|low|medium|high|max|auto|0..2>` (default `off`; unified dimensionless log-weight tolerance `delta in [0, 2.0]`, `CacheBiasScale.unified` = `0.20 / 0.40 / 0.70 / 1.20 / 2.00`)**: enabled where `ExpertStreamTraits.cache_bias` is true (`dsv41` STQ, `qwen4`, `mistral5` Nano/Flash, `hy4flash` STQ — comptime-latched via `ExpertBiasSpec` + `ExpertBiasToken` in `src/expert_bias/`); ignored when `--expert-pick-tolerance > 0` or on `kld capture`. Sigmoid+bias routers (`dsv41`, `mistral5` Nano, `hy4flash`) apply `q05`-centered shifted-origin multiplicative scaling (`fma(s, exp(-delta), b - (1 - exp(-delta))*b0)`); logit routers (`qwen4`, `mistral5` Flash) shift uncached logits by `-delta`, keeping routing weights unbiased.
  - **Auto-calibrated per-layer profiles & mandatory `auto` (`src/expert_bias/{bias_auto,controller}.zig`)**: every active preset collects `samples_per_layer = 512` decode-width critical-delta flip gaps (`sample_stride = 8`, staggered by layer, warmup-suppressed), stores normalized ratios `r_l = median_gap[l] / mean(median_gap)` in `~/.sushi/cache/bias-auto/<key>.json` (`cache_format_version = 4`, keyed by `RouterScoreKind`), and clamps scaled per-layer deltas to `[0.25, 3.0] × target_mean`. `auto` starts at `medium` (`0.70`) and walks strictly inside `[verylow (0.20), high (1.20)]` (never `max`; 97–99% hit-rate band; disabled under TP).
  - Both `--expert-pick-tolerance` and `--expert-cache-bias` isolate their SSD prefix-cache namespaces (`-pick`, `-cbias3-*` / `-cbias3-env<hex16>` for `SUSHI_BIAS_PROFILE`; `.off` emits nothing).

<a id="io"></a>
## Zero-copy slab I/O (`src/expert_io.zig`)

- **`FillPool`**: `F_NOCACHE` + `F_RDAHEAD = 0` positioned `pread`s, fd cache validated by `(dev, ino, size, mtime)`, sorted/coalesced up to `COALESCE_MAX = 16 MiB`, split across workers by read cost (`READ_COST_BYTES = 1 MiB` per read via `partitionByMidpoint`). Serving pool uses `SERVE_FILL_WORKERS = 8` (P0 on `ssd_io_governor`); prefetch pool uses `FILL_WORKERS = 4` (P1, yields to P0, aborts on `CancelWatch`). `BOUNCE_BYTES = 12 × 16 MiB` bills both.
- **Pair-major direct reads**: pair-major packs store tile-major order on disk (`FillSpan.tile == null`), coalescing and landing directly into page-aligned slabs when `(offset, len, dst)` are page-aligned; legacy tile-order spans permute via bounce (`layout.tileMajor`).
- **Slab lifecycle & import**: `PageSlab` enforces `free → filling → ready → leased → readers_complete → reclaimable` (CPU writes only in `filling`). `importSlab` wraps the mapped page slab zero-copy on Cooler (`ExpertSlabImportCopied` refuses copies), and `SlabOperand.destroy` waits for asynchronous payload release before unmapping.
- **Diagnostics**: `[expert-stream] forward=` logs `hits`, `fill_ms`, `copy_ms`, `bounced_gb`, `reshuffled_gb`, `staged_routes` (debug-only when `Engine.allResident`).

<a id="imatrix"></a>
## Imatrix & hidden capture, and discovery

- **Imatrix (`SUSHI_IMATRIX_OUT=<abs>.safetensors`, `src/imatrix.zig`)**: accumulates per-layer per-expert `sum(x²)` and routed counts on GPU keyed by global expert ids during streamed BF16 forwards (`qwen4`, `mimo2` incl. `o_proj`/`lm_head`, `glm5` incl. `--imatrix-windows` and resumable `--layer-major`, `dsv41` layer-major); flushed on the inference thread.
- **Hidden capture (`SUSHI_HIDDEN_OUT=<abs dir>`, `src/hidden_capture.zig`)**: under `sushi kld capture`, appends raw bf16 block-boundary residuals (`boundary-XX.bin`) and `tokens.bin`. Output files are created exclusively (`O_EXCL`/`O_NOFOLLOW`, rejecting symlinks/hard-links).
- **Discovery**: unquantized MoE checkpoints with a complete streaming index register with `streaming: true`, `memory_budget_gb`, `weight_budget_gb`, and `ssd_budget_gb`. Archs with `Facts.resident_bf16` (`qwen4`, `mistral5`) omit `streaming_required` and exclude `Facts.ssd_tables` from `bytes_on_disk`; archs without `resident_bf16` (`dsv41`) emit `streaming_required: true` and `input_modalities: ["text"]` unless `vision_on_streamed`.

## Guards

`tests/test_trellis_streaming.sh`, `tests/test_streamed_vision.sh`, `tests/qwen4/test_bf16_streaming.sh`, `tests/test_cold_load.sh`, `zig build test-host` (`expert_plan.zig`, `billing/budget_test.zig`, `expert_stream/cache.zig`, `expert_stream/bias_auto.zig`, `prefetch_plan.zig`).
