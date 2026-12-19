# Engine: expert streaming (`--memory-budget-gb` / `memory_budget_gb`; legacy `--ssd-budget-gb` / `ssd_budget_gb`)

How a checkpoint whose routed experts do not fit in memory is served from SSD: the budget ledger, the per-layer LRU,
the zero-copy slab I/O and the correctness bars. Read this before touching `src/expert_plan.zig`,
`src/streaming_budget.zig`, `src/expert_stream.zig`, `src/expert_stream/`, `src/expert_io.zig` or `src/glm5/glm5_stream.zig`.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [engine-exl3-experts](engine-exl3-experts.md),
[engine-memory-admission](engine-memory-admission.md), [qwen4-arch](qwen4-arch.md),
[mimo2-arch](mimo2-arch.md), [glm5-arch](glm5-arch.md), [hy4-flash-arch](hy4-flash-arch.md), [step5-arch](step5-arch.md), [server-lifecycle](server-lifecycle.md#settings).

## Code map

| File | Role |
|---|---|
| `src/expert_plan.zig` | Host-tier MLX-free cache plan (`Span`, `TensorLayout`, `CachePlan`), byte/bill math (`expertBytes`, `mxfp4ExpertBytes`, `exl3ExpertBytes`, `expertBillFor`/`expertBillFromCatalog`, `servedShape`, `makesGroupedUnion`), `BudgetLedger` (`--memory-budget-gb` / legacy `--ssd-budget-gb`), MTP-under-streaming policy/refusal, `CacheProfile`, warm ranking (`rankedWarm`/`unrankedGroupedWarm`), and pick-tolerance / cache-bias helpers (`substituteMisses`, `biasPenalty`) |
| `src/streaming_budget.zig` | Host-tier MLX-free budget parsers (`parseMemoryBudgetGbTenths`, `parseSsdBudgetGb`), conflict/deprecation checks, budget/fit admission (`expertCacheRefusal`, `expertCacheFitForLoad`, `streamedBudgetThatFits`), mode-switching precedence (`resolveBudget`, `resolveBudgetChecked`), RAM-tier defaults (`RamTier`, `ramDefaultBudget`, `ramDefaultAtLoad`, `limitsDefault`), pure pack/total-memory solver (`StreamingGeometry`, `packFromGeometry`, `planFromPack`, `evaluateWeightsBudget`, `solveMemoryBudgetForPack`, `resolveStreamedColdLoadGate`, `resolveStreamedVision`, `resolveExpertCache`, `applyStreamingPlan`) |
| `src/expert_stream.zig` | Top-level streaming orchestrator (`Engine`, `Prepared`, `FillWaitHook`/`FillWaitGuard`, `lent_total`/`lentReading`, `prepareHost*`, `prepareDrySplit`, `startPrefillSplit`/`finishPrefillSplit`, `borrowLayer`/`restoreLayer`, `warmCache`) |
| `src/expert_stream/cache.zig` | Host-tier MLX/IO-free per-layer LRU & spec-map core (`GroupCache`, `RouteScratch`, `CacheSnapshot`, `CacheUndo`, `refreshSpecMap`, `specMatches`, `specPickHeld`, `clampCacheToReady`) |
| `src/expert_stream/metrics.zig` | Host-tier MLX/IO-free timing & route telemetry (`Clock`, `RouteDetail`, `RouteClass`, `Breakdown`, `LayerStats`, `BREAKDOWN_EVERY`) |
| `src/expert_stream/store.zig` | Shard/safetensors byte-span store (`ExpertStore`, `SlabSpec`, `Component`, `profiledAllotForVisits`) |
| `src/expert_stream/slabs.zig` | Metal zero-copy slab lifecycle, rate-grouped pools, kept scales, and per-layer state (`SlabOperand`, `GroupedLayer`, `KeptScales`, `LayerState`, `FusedViews`, `slab_release_timeouts`) |
| `src/expert_stream/txn.zig` | RAII fill/staged/alias transactions & fill scratch (`FillScratch`, `Staged`, `FillTxn`, `AliasTransaction`) |
| `src/expert_stream/prefetch.zig` | Background SSD prefetch worker, read-rate probe, and async split prefill tasks (`Prefetcher`, `PrefillTask`, `AsyncTask`, `ProbeReading`, `FILL_WORKERS`, `SERVE_FILL_WORKERS`) |
| `src/expert_stream_fixtures_test.zig` | Test-only tiny safetensors expert and quantized pack checkpoint writers (`writeTinyExpertCheckpoint`, `TinyQuantPack`, `writeTinyQuantCheckpoint`, `writeTinyMxfp4Checkpoint`) |
| `src/ngram_store.zig` | `Bf16NgramStore`: BF16 safetensors n-gram embedding table reader used by Flash-Next PLE and model discovery |
| `src/expert_store.zig` | `QuantStore`: every routed bank of every layout as per-expert byte spans in the source shards, opened once per load from the safetensors index; `src/expert_quant.zig` re-exports it. EXL3/STQ key and span reading is `src/exl3/pack.zig`; the `--drop-expert` set it bills against is `src/expert_drop.zig` |
| `src/expert_usage.zig` | Per-layer routed-expert usage (`expert_usage.json`), `--drop-expert` ranking (`granularity = 8`), and ranked cache warm order |
| `src/expert_stats.zig` | process counters every engine's `finishForward` adds to (routes, hits, fill bytes and time, every SSD read, the live engines' cache bytes); `/metrics`, `/metrics.json` `expert_stream` and the dashboard's Expert streaming card read them ([server-http-apis](server-http-apis.md#expert-stream-counters)) |
| `src/expert_io.zig` | SSD→Metal I/O: F_NOCACHE positioned-read `FillPool`, `PageSlab` epoch leases, verified zero-copy `importSlab` (MLX wraps the slab, or the engine of our own when the stream that asks is the engine's: [engine-own-forward](engine-own-forward.md)) |
| `src/prefetch_plan.zig` | `PrefetchCredit` read-rate credit accounting and candidate ranking (`rankWanted`) for `--ssd-prefetch` |
| `src/expert_bf16_kernels.zig` | bf16 selected-expert kernels over a slab |
| `src/hy4flash/hy4_model.zig` | Hy4-Flash streamed STQ/BF16 expert routing (`moeStqStreamed`, cache-bias penalty, `hostPicksAsync`, `startPrefillSplit`/`finishPrefillSplit`) |
| `src/step5/step5_model.zig` | Step-5 streamed STQ (`exl3_k4`) and 3D split BF16 (`bf16_split`) expert routing (`moeStqStreamed`, `moeBf16Streamed`, trailing dense `last_moe_layer_excl`, cache-bias penalty, `fills_slabs_in_place`) |
| `src/dsv41/dsv41_stream.zig` | DeepSeek-V4.1 STQ (`StqStream`: async `specGrouped` queueing, late settle, prefetch) and MXFP4 (`mxfp4_w123`) slab streaming |
| `src/glm5/glm5_stream.zig` | GLM's routed experts over the engine (BF16, FP8 or EXL3 slabs), the native teacher's capture budget |
| `src/cooler_warm.zig` | Served warm driver (`warmServed`), `Engine.setWarmCacheOnly`, `archWarmDryPipelines`, and `warmSamplerPipelines` |
| `src/imatrix.zig` | imatrix capture on the streamed forward |
| `src/hidden_capture.zig` | block-boundary residual capture under `kld capture` |

## What streams

The shared engine (`expert_stream.Engine`) streams the models in the table below, keyed by the checkpoint's routed-expert layout, and
one plan (`model_load/streaming.planExpertStreaming`) sizes it for `serve`/`run`, the registry's cold-load gate and `sushi kld`.
Each forward runs its own resident expert kernels on slab-local ids, so a streamed forward is bit-identical to the
resident one; the ledger bills from the stored headers, a slot sized to the widest layer rate. The trunk (and MiMo's
coarse lm_head) stays resident; with no budget a pack loads resident.

Mistral 5 uses its own Cooler `StreamEngine` for dense and ragged MXFP4 and grouped W16 PAIR1 trunk experts. The MTP head stays resident when enabled.

For PAIR1, the RAM default also covers 32 and 36 GB Macs. Discovery accepts a consolidated index when the standard index is absent. The planner charges resident experts by subtracting the arena plan that skips trunk experts from the full plan. Both plans include the selected MTP and vision weights, coalesce columns in allocation order and round each slab to pages. Partial caches use each layer’s [six column strides](pack-format.md#mistral-5-stq). Misses read directly into shared storage. When a batch exceeds the cache, each wave keeps the original token and rank dimensions and marks inactive ranks with the slot count. The finish kernel skips those ranks. Cooler sums the weighted wave outputs in FP32 and normalizes once. The order of FP32 additions can differ from resident execution.

On G17, ragged batches use INT8 NAX at 25 rows or more, or whenever the batch exceeds 512 routed pairs. The development override `SUSHI_M5_NAX_MIN_ROWS` sets the row threshold once per process (clamped to 8–64). Short NAX waves group pairs on the host. FP32 waves split below the threshold so cache hits and misses preserve resident arithmetic.

| Model | Checkpoint | Layout | `serve`, `run`, `kld compare` | `kld capture` |
|---|---|---|---|---|
| Qwen3.8-Flash-Next | Sushi EXL3 pack | `exl3_k4` | streams | streams |
| Qwen3.8-Flash-Next / Qwen4 | BF16 source | `bf16_fused` | loads resident by default (PLE on SSD); streams when budgeted | streams (the teacher) |
| DeepSeek-V4.1 | Sushi STQ pack (PAIR1 `.gN`) | `exl3_k4` | streams | streams (`kld compare`) |
| DeepSeek-V4.1 | Original / MXFP4 source | `mxfp4_w123` | streams; required | streams (layer-major source capture, `dsv41/kld_capture.zig`) |
| Hy4-Flash | Sushi STQ pack (PAIR1 `.gN`) | `exl3_k4` | streams | streams |
| Hy4-Flash | BF16 source | `bf16_fused` | streams; required | streams (the teacher, incl. `--layer-major`, `hy4_kld_capture.zig`) |
| Step-5 (experimental) | Sushi STQ pack (PAIR1 `.gN`) | `exl3_k4` | streams | streams (`kld compare`) |
| Step-5 (experimental) | BF16 source (`1089 GiB` routed, layers `3..90`, `last_moe_layer_excl = 91`) | `bf16_split` | streams; required | streams (the teacher, incl. `--layer-major`, `step5_kld_capture.zig`) |
| MiMo-V2.6-Flash | Sushi EXL3 pack | `exl3_k4` beside the FP8 trunk | streams | streams |
| MiMo-V2.6-Flash | original checkpoint | `mxfp4_individual` | streams; required | streams (the teacher) |
| GLM-5.3-Flash | Sushi EXL3 pack | `exl3_k4` | streams | streams (a BF16-latent student reference) |
| GLM-5.3-Flash | BF16 source (643 GB) | `bf16_individual` | streams; required | native streamed teacher |
| GLM-5.3-Flash | FP8 release | `fp8_individual` beside its FP8 trunk | streams (hermetic proof only) | refused |

- **`bf16_split` and `last_moe_layer_excl`:** `ExpertSource.split_bf16_banks` / `Layout.bf16_split` (`src/expert_store.zig`) streams three separate 3D BF16 banks (`model.layers.{L}.moe.{gate,up,down}_proj.weight`, validated by dtype, rank 3, shape, and exact bytes). Generic `ModelConfig` MoE bounds (`first_k_dense_replace..last_moe_layer_excl`, with `last_moe_layer_excl = null` defaulting to `num_hidden_layers`) allow trailing dense layers (such as Step-5 layer `91`) to allocate zero expert slabs and skip store/pack-index validation cleanly.
- Rate-group (`.gN`) EXL3 packs stream on Flash-Next, DeepSeek-V4.1, Hy4-Flash, and Step-5 ([below](#rate-groups)); on MiMo, and for pruned layers, they are
  refused by name (`Exl3RateGroupsStreamingUnsupported`, `Exl3RaggedStreamingUnsupported`) and serve resident. GLM
  serves no rate groups at all (`Exl3RateGroupsUnsupported`).
- Vision is off under streaming unless asked for, except DeepSeek-V4.1, Hy4-Flash, and Step-5, which load it by default (`vision_on_streamed`, [below](#vision)); a streamed model without the tower serves text only.
- GLM's routed experts go through `glm5_stream.Stream`: BF16 source experts through the clamped `gather_mm`
  composite, EXL3 banks through the resident `routedExl3` dispatch; router ids become slot ids, scores, clamps and
  the FP32 reduction are untouched, and each layer completes before its slabs are reused.
- The FP8 release's experts stream as stored: e4m3 codes plus f32 block-128 scales. A layer's routed slots
  dequantize to bf16(code x scale) through `fp8_block` and run the BF16 composite; the copies and gathered codes (at
  most every expert of one layer, about 21.7 GB) are billed beside the trunk (`model_load/streaming.fp8ExpertScratchBytes`).
  Its capture is refused: the release is a block quantization of the BF16 source, which stays the only teacher.
- The FP8 release is verified by hermetic tests only, with no live boot, KLD or speed number: the checkpoint is no
  longer on the box.
- A streamed GLM keeps no speculative state: its DFlash2 assistant stays unloaded and an explicit `--drafter` is
  refused (`GlmStreamingSpecUnsupported`).
- A streamed GLM serves the kv8 or the BF16 latent; its request bill adds the fill peak, and its planned KV counts the
  latent at the KV width plus the pooled index.
- The native BF16 teacher capture (`glm5_kld_capture`) keeps its own budget (`glm5_stream.captureBudget`): trunk,
  request reserve (at least 8 GiB), the full union slab, bounce buffers and at least one slot per MoE layer, the lazy
  trunk bounded before any tensor is evaluated, one request, chunks of at most 512.
- Its layer-major mode ([quality-kld](quality-kld.md#layer-major)) pins one layer at a time: `Stream.pin` reads all
  of a layer's experts into the union workspace once (`prepareHost` over every id) and maps router ids through it
  for every window of the batch, so a batch reads each MoE layer once (GLM BF16: 14.50 GB per layer, 608.8 GB per
  batch). Slot position does not change the gather's result, so output stays byte-identical.

<a id="vision"></a>
## Vision (`--vision`)

- **A streamed load leaves the tower off by default (DeepSeek-V4.1, Hy4-Flash, and Step-5 excepted)** and logs what it would cost (`[vision] off under expert
  streaming; pass --vision to load the tower (+X GB, -N slots/layer)`); an image is then a 400 naming `--vision`.
  `--vision` or a per-model `vision: true` loads it (`--no-vision` > `--vision`/`vision` > default; both flags at
  once are refused). A resident load keeps its tower on by default and takes `--vision` as a no-op. DeepSeek-V4.1, Hy4-Flash, and Step-5 are
  the exceptions: all three declare `vision_on_streamed = true`, so their streamed default is ON (`visionChoiceFor`), billed in the same `vision` term, and a budget too small for
  it is refused (`SsdBudgetBelowVision`, naming `--memory-budget-gb`) until raised or `--no-vision` is passed.
- **The tower is resident and billed in the ledger** (`vision` term, `resolveStreamedVision`): the expert cache
  shrinks by its weights. A budget that cannot hold it beside two slots per layer is `SsdBudgetBelowVision` (503).
- **The encode transient is not reserved.** The load proves the largest single image the tower's processor admits
  (`arch_media.largestImageEncodeBytes`) beside the budget: `budget + planned KV + that encode <= wired limit`, else
  `SsdBudgetExceedsWiredLimit`. Every request is then billed live like a resident one (`request_media.towerFitFault`); its vision
  tokens ride the prompt's admission bill.
- The forward splices the rows the same way streamed or resident (the embedding step is shared): greedy bytes match.
- `/props settings.vision` reports `loaded`, `source` and the streamed tower and encode bytes.

| Model | Tower (stored) | Largest image (patches) | Encode bill |
|---|---:|---|---:|
| Qwen3.8-Flash-Next packs, BF16 source | 897,862,112 B (597,327,776 B billed, [requantized](qwen4-arch.md#vision-tower)) | 1,003,520 px default bound (3,920) | 1.77 GB (`D97` wide arena on Cooler) |
| DeepSeek-V4.1 packs / source | ~0.97 GB BF16 (501,303,296 B / 0.50 GB billed, [requantized](dsv41-memory.md#vision-requant)) | `max_tokens = 1024`, `downsample = 3` (9,198) | `dsv41_vision.encodeScratchBytes` (`D97` wide arena on Cooler) |
| Hy4-Flash STQ / BF16 | 0.93 GB BF16 / 0.63 GB affine 8 (`vision_quant`, [held as stored](hy4-flash-arch.md#vision-tower-and-merger)) | 1536² `ENGINE_MAX_PIXELS` cap (9,216) | `hy4_encode_plan.need` `D97` wide arena (`hy4_media.mediaBill` per request) |
| Step-5 STQ / BF16 | 3.690 GiB BF16 / 1.908 GiB affine 8 (`vision_quant`, [step5-arch](step5-arch.md)) | 3024 px cap (`504²` crops + `728²` overview) | `step5_encode_plan` `D97` wide arena |
| MiMo-V2.6-Flash 2.3bpw | 1,457,188,864 B | 1536² engine cap (9,216) | 2.26 GB |
| GLM-5.3-Flash 2.3/2.5bpw (affine tower) | 493,389,824 B | 8,000 merged tokens (32,000) | ~5.8 GB |
| GLM-5.3-Flash BF16 source | 1,127,254,016 B | 8,000 merged tokens (32,000) | ~5.8 GB |

## Budget

- **`--memory-budget-gb <n[.d]>` (canonical, total RAM budget)** (`streaming_budget.solveMemoryBudgetForPack`, `memory_budget_gb` in `model-settings.json`): accepts positive integers or 1-decimal-digit GiB values (`0.1..512.0`, stored as exact tenths `1..5120`, exact bytes `(tenths * GiB) / 10`). Given total RAM budget `B`, the solver deducts the exact non-weight load/serving overhead (planned KV/arena/static terms, vision encode, and warmup) and finds the largest whole-slot weights budget `W <= B` such that `planFromPack(W)` succeeds and all three checks (`W + expertStreamingBesideBudgetBytes`, `expertStreamingFitNeed` without `active`, and `loadRequirementBytes`) are `<= B` — eliminating the planner-vs-preflight gap. If the full resident pack + serving fits inside `B`, it stops at the exact resident weights need (`W_resident`, zero workspace/bounce) and leaves leftover room for context. If even the minimum viable plan exceeds `B`, it refuses naming the exact minimum `--memory-budget-gb <X.Y>` (rounded up to 0.1 GiB) with weights/scratch, expert cache floor, and serving/KV/arena breakdown.
- **A union workspace exists only where the served shape bills one** (`expert_plan.makesGroupedUnion`,
  `servedShape`): an arch that routes within its cache (Hy4 and Step-5, `union_within_cache` / `expert_union_within_cache`) makes none at the load, uniform or
  rate-grouped, and a route wider than a pool is `RouteWiderThanCache`. A streamed Hy4 STQ load once made the
  rate-grouped workspace of every kept expert on no bill; its prefill and decode now partition picks against each rate
  group's actual per-layer pool capacity (`Engine.layerPools`), so every batch fits inside every rate-group pool
  without a union workspace (including multi-rate packs, profiled cold layers, and page-padded pools). A resident pack
  still makes it for the layers it releases (`unionPending`).
- **`--ssd-budget-gb <n>` (deprecated in 1.x; removed in Sushi 2.0)**: preserves weights-only 1.x semantics bit-for-bit (`expert_plan.budgetLedger`: N GiB = trunk + MTP + vision tower + all-experts union workspace + selected slab + bounce + MLX pool + kept scales + expert LRU cache; KV cache, prefill, and static-bill arena sit beside it). Emits a yellow deprecation warning on TTY stderr (plain text on non-TTY and in the log file sink). Passing both `--memory-budget-gb` and `--ssd-budget-gb` (or setting both `memory_budget_gb` and `ssd_budget_gb` in `model-settings.json`) is rejected immediately.
- **Resident**: a budget that holds every routed expert (`StoreShape.all_bytes`, set when every routed layer is
  rate-grouped) beside the trunk, MTP and tower bills no union workspace, selected slab or bounce. The engine sizes
  every pool to its whole layer, reads all of them at load (`[expert-stream] resident:` line; no 80% warm) and maps
  each expert to its slot (`LayerState.resident_map`), so a DeepSeek STQ route takes its slots on the GPU with no
  host read of the picks (`Engine.residentRoute`). Same bytes out as the streamed path (tested on the tiny STQ pack).
- Precedence: explicit CLI flag (`--memory-budget-gb` or `--ssd-budget-gb`, switching modes cleanly over any saved setting via `streaming_budget.resolveBudget`) > `model-settings.json` (`memory_budget_gb` or `ssd_budget_gb`) > the RAM default (DeepSeek, Hy4-Flash, and Step-5, the archs whose `serveDefaults` set `ram_budget`: `streaming_budget.ramDefaultBudget`) > `ExpertStreamingRequired` 503 naming `--memory-budget-gb` / `memory_budget_gb`. The default is 80 GiB on a 96 GB Mac, 96 on 128 GB (108 with `iogpu.wired_limit_mb` at 120000 or more), the planner's resident need on 48, 64, 192, 256 and 512 GB (a 48 or 64 GB Mac that cannot hold the pack resident streams at the largest budget its limits and its preflight admit, and the load line says which limit stepped it down; a Mac of another size, 32 or 36 GB, has no default), each stepped down to the largest whole GiB that fits the lower of the residency limit and the user-wire cap beside a 1M request and an image encode. Every load path that takes a budget (serve, `kld`) resolves it through `model_load/streaming.withRamDefault`, never its own copy; the DeepSeek layer-major capture sizes its window batch from that budget.
  An explicit launch flag always beats `model-settings.json` ([server-lifecycle](server-lifecycle.md#settings)).
- The load's fit check prices serving at the per-request ladder's floor rung (512), since a request picks its own
  rung against free memory; a pinned chunk is priced as given; an explicit
  `--prefill-chunk-min` sets the floor the load proves.
- **Streamed Flash-Next, DeepSeek-V4.1, Hy4-Flash, and Step-5 bill no expert fill peak** (`bills.billedFillPeakBytes`); MiMo and GLM keep theirs. The
  fill peak (`fillPeakBytes`: two union workspaces, a cache layer, a batch) rode on top of a budget that already holds
  the union workspace and the bounce. DeepSeek-V4.1, Hy4-Flash, and Step-5 declare `fills_slabs_in_place = true` in their `arch.zig` `config_facts` because `expert_stream.Engine` fills their preallocated zero-copy Metal slabs in place (including Step-5's `bf16_split` and `exl3_k4` layouts); `bills.loadStagingBytes` bills `workspace_bytes` once at load (plus `expertPoolBytes()` where used — full union workspace on DeepSeek and Hy4/Step-5 `--layer-major` capture, ~0.64 MiB `union_meta_bytes` or 0 on served Hy4/Step-5 with `union_within_cache = true`). M1 Max, `--ssd-budget-gb 23`, kv8, lean: a cold 8k prompt peaked 1,224 MiB over
  the loaded weights and a 45k 1,683, the resident pack's own peak, against bills of 3,270 and 3,821 that carried it.
- Admission `budget + planned KV (+ the largest image encode under --vision) <= wired limit`; the refusal names the
  `iogpu.wired_limit_mb` that would admit.
  Planned KV is the session bill per token (KV at its width plus Qwen's QSA history or GLM's pooled index) times the
  planned context. Under `--no-mtp` the head is not loaded at all.
- An imatrix capture's accumulators live in GPU headroom that admission reads: budgets for capture runs drop
  (MiMo 100 → 94 GB; Flash-Next 96 → 80 GiB no longer admits higher under current bills).

## Cache policy

- `GroupCache`: plain per-layer LRU, prefill misses at MRU, every HIT of a route touched before any admit, surplus
  misses fall to the union workspace. Batched decode rides the union path.
- **Host-route scratch (`Engine.route_scratch`)**: `Engine` owns one `RouteScratch` (debug-guarded by `in_route`) reused across host routes (`prepareSlab`, `prepareGrouped`, `prepareSplit`, `prepareBorrowed`) via `GroupCache.resolveInto` (skipping `union_slots`/`remapped` when `!workspace`); `prefetchFill` and `bulkFillGrouped` keep the owning `GroupCache.resolve`.
- **MTP/drafters stay resident on supported streamed packs** (`admission.streamedMtpHead`, the arch's `streamed_mtp_head`): Qwen3.8 EXL3/STQ (`.exl3_k4`), DeepSeek-V4.1 STQ & MXFP4-W123 (DSpark), Hy4-Flash STQ & BF16 (DFly2), and Step-5 STQ & BF16 (MTP-3 on `.exl3_k4` and `.bf16_split`) keep their head/drafter resident (`ModelConfig.stream_mtp_head`, billed in the ledger and session bill) and verify on the streamed decode path (`--no-mtp` or `"mtp": false` loads without it, `[mtp] off`). Any other streamed model or layout (MiMo, GLM, Qwen BF16 fused) refuses an explicit `--mtp` (`ExpertStreamingMtpUnsupported`), drops a settings `mtp: true` with a warning, and resolves the default off; grouped multi-request verify on Qwen stays resident-only; `enable_mtp:true` without a loaded head is a named 400.
- **DFlash2 on a streamed Flash-Next**: a drafter named with `--drafter` loads resident and its bytes join the trunk in the ledger, so the expert
  cache is cut from the budget that remains (`planExpertStreamingWith`; Sushi-2.6bpw at 32 GiB: 342 -> 326 slots/layer). Its 2..8-row
  verify rides the same streamed decode path as an MTP verify (greedy bank byte-equal to serial, stream == non-stream).
- **Per-layer split from a profile**: a pack's [`expert_cache_profile.json`](pack-format.md#expert-cache-profile) lets
  `profiledAllotForVisits` move the uniform cache bytes between rate-grouped layers by decode hits per byte (same total, same
  bill). Without one, every layer gets the same bytes ([dsv41-memory](dsv41-memory.md)).
- **Dropped experts** (`--drop-expert n`, [dsv41-arch](dsv41-arch.md#drop-expert)): the plan, the ledger, the profile split, the per-group
  pools and the union bank count the kept experts only; a route that names a dropped id is `ExpertDropped`, and the warm skips them.
  The ranking keeps each rate group's most-used expert (a group's last is never dropped; the next least-used goes
  instead, so `n` stays exact), read from the pack by `expert_store.loadDrop`, which the plan and the engine share.
  An arch's router never picks one: DeepSeek's bias is -inf there, and a softmax router adds `Engine.dropMask` (0 or -inf
  in the logits' dtype) before its top-k, so the kept picks and their renormalized weights are the unmasked ones. The
  load line states the share of the list's routed rows the kept experts held (`DropSet.kept_share`); under half, its
  answers are a speed reading only. A layer past the list (an MTP head) keeps every expert.
- **Resident route.** A resident rate-grouped layer maps its picks to slots on the GPU (`Engine.residentRoute`), in
  DeepSeek's stream and the trunk's streamed MoE alike, so its decode reads no picks on the host; a lossy pick or an
  imatrix capture keeps the host route. The contract's drop cell holds a resident one-row request to no host route.
  On Sushi Cooler the route hands nothing over early: no host read follows it, the engine's kicks already start the
  GPU, and a pass per layer leaves the GPU idle at each boundary (the drop cell counts `Stats.handovers`).
- **Lending pools** (`Engine.borrowLayer`, `restoreLayer`, from `borrow_from` on): a whole rate-grouped layer's pool can be
  released (its bank dropped, its slabs unmapped once their holder lets go; the active bytes fall by the pool) and later
  rebuilt with the experts it held. A released layer's routes read every distinct pick into the union workspace and
  run on the union bank, the same bytes out. DeepSeek's STQ prefill borrows its decoder layers' pools for its working
  set ([dsv41-memory](dsv41-memory.md#borrow)); the engine publishes the bytes still lendable to
  `ModelConfig.expert_borrow_bytes`. A resident pack has no union workspace: its first release makes one (sized for
  the lendable layers, paid out of the pools the plan releases) and the last restore drops it.
- **A streamed layer's resident routed bank is empty, so a load-time read of it is a bug**: `routedShapeOf` returns null for it (a slab's copy already does), because reading the shape of an empty array latches an MLX error that the first request then fails on.
- **Load-time cache warm**: preload the lowest expert IDs into `floor(0.8 * slots_per_layer)` slots per MoE layer
  before kernel warmup and readiness, within the existing budget. These are ordinary LRU entries, not predicted
  routes; dense prefix layers are skipped. A rate-grouped pack with an `expert_usage.json` (`--drop-expert`'s list)
  instead fills every pool of every layer with its most used experts, the most used last so they leave the LRU last
  (`rankedWarm`). DeepSeek STQ 1.75bpw, `--no-mtp` serial, reqC (5.4k prompt) twice after the warm request: the first
  600 tokens rebuilt 2062 layers before and 1106 after, 43.4 -> 46.5 tok/s (80% of each pool by usage: 1315 rebuilds,
  45.6); the second pass, with no misses, is 50.2 either way. Greedy text byte-identical. The `cache warm complete` line's `slots=` is what the warm filled: every slot ranked by usage, 80% by lowest id.

<a id="rate-groups"></a>
## Rate groups under streaming

A layer whose experts carry several rates ([pack-format](pack-format.md#rate-groups-per-expert-rates-uneven-expert-counts))
has no single slot size, so it keeps one slot pool per rate group instead of one uniform LRU (supported on Qwen3.8-Flash-Next, DeepSeek-V4.1, and Hy4-Flash).

- **Pools.** Each group owns a `GroupCache` over its own experts and a slab region sized in its own rate; the layer's
  nine slabs hold the pools back to back (trellis flat per projection, one scale row per slot). The cache plan and the
  ledger are shared: a layer is billed `slots_per_layer` average experts (`QuantStore.expertBytes`, the pack's mean
  expert), and `GroupedLayer.sizePools` spends exactly that bill, never more, caching the same fraction of every
  group. A group too small to afford one expert of its share is pinned at one slot, paid first; a budget below one
  slot per group is refused by the ledger before the engine opens. The union workspace is one set sized for the widest
  grouped layer, billed as every expert at the mean; a pack that also has uniform streamed layers keeps a second set
  for them and bills both (`StoreShape.union_sets`). The ledger bills each slot's `Ragged` meta row and each grouped
  layer's union meta table (32 bytes per expert).
- **Compute.** The resident `Ragged` bank is rebuilt over the slabs (`Ragged.initPools`), so a streamed forward runs
  `moeRagged` on global slot ids: pool g's slots follow pool g-1's, and its meta table depends only on the pool
  structure, never on what is cached. The kernels, the zero-copy import and the epoch leases are the uniform
  path's; a streamed forward is bit-identical to the resident `Ragged` forward.
- **Resolve.** A route resolves against each group's cache separately (hits touched before admits, as in a uniform
  layer). One group overflowing its pool sends the whole layer through the union workspace: every group's experts are
  read into it at their group position, misses that fit are admitted into their pool, and the bank over the
  workspace serves the forward.
- **A wide route splits instead** (`prepareHostWide`, a route only the per-group prefill GEMMs read): every group
  keeps its hits and admitted misses in its pool, only the declined misses are read into the workspace, and
  `Ragged.initSplit` serves each overflowing group as two pools, its cache and its spill. No host copies, the same
  SSD reads, the same bytes out. The decode kernels index one trellis, so a decode-width route keeps the copying union.
- **A wide route's fill is staged** (`prepareHostStaged` + `fillStaged`, `Staged`): stage 0 reads every miss's scale
  pieces, stage 1 + g rate group g's trellis. The caller builds the whole MoE graph first and `fillStaged` calls it
  back after each stage, so it can queue group g's gate and up GEMMs (`rate_groups.EarlyPlanes.start`, `mlx_async_eval`)
  while group g+1 is read; mid, down and finish run after the last stage. Same kernels and inputs, so the bytes are
  unchanged, with or without the shared expert riding the routed launches (`moePrefillSharedFusedEarly`).
  `prepareHostWide` is the same route with a no-op callback; a borrowed layer's route is not staged. A route dropped
  before its last stage is aborted (`Prepared.deinit`), and the caller synchronizes the stream first. `staged_routes`
  (in the `[expert-stream] forward=` line) counts the routes.
  Measured on the STQ 1.75bpw pack (default SSD budget, M5 Max on AC, one boot per arm, a cold llmprobe code prompt):
  prefill 1383 / 1451 tok/s staged against 1242 / 1372 tok/s with the fill read whole, at 32k / 64k tokens.
- **An expert's scales are read from the SSD once** (`KeptScales`, `Engine.keepScales`; DeepSeek STQ on Sushi Cooler,
  `arch_config.expertKeepsScales`). A miss reads six scale vectors of a few kilobytes beside three trellis pieces of
  megabytes, and a small read costs its latency, not its bytes: stage 0 of a wide route took 0.14 ms a missed expert
  (9 ms on a layer with sixty misses) with nothing on the GPU, since every group's GEMM waits for the scales. The engine
  keeps the scales of each expert it has read (44.5 KB an expert on the 1.75bpw pack, 0.68 GB for all of them, billed
  whole in the ledger) and a later miss of that expert copies them and reads its trellis only. An expert the load's
  cache warm brought in is kept at its first miss. Same bytes in the slabs, so the same output.
- The breakdown line's `copy_ms` / `unions` time the host copies of a union route: cached hits copied into the
  workspace and admitted misses copied back. A read-ahead (the next router on this layer's rows) was measured and cut:
  it guessed about a quarter of a 1024-row chunk's picks and did not move cold prefill.
- **Grouped layers queue from their own map**: `specRoute` serves a uniform cache map only; a rate-grouped layer's map
  is `Engine.specGrouped` (the global slot of each ready expert of its pools, one GPU copy per layer, refreshed with
  its host copy), used by DeepSeek-V4.1 STQ ([dsv41-arch](dsv41-arch.md#stq)). The lossy pick reaches DeepSeek's grouped
  layers through `Engine.swapGroupedMisses` (below) and keeps the waiting schedule. The load-time warm of a pack without a usage file preloads the lowest kept expert ids per rate group, capped at each pool's `gl.slots[g]` and `floor(0.8 * slots_per_layer)` total (`unrankedGroupedWarm`), so no rate group overflows its pool.
- Rate groups on MiMo stay resident-only; GLM serves none.

## Decode schedule

- A streamed layer is latency-bound: one GPU→host read of the router ids per layer. The layer's expert compute is
  submitted with `mlx_async_eval` as soon as it is built, and at decode widths (<= 16 rows) the shared expert is
  submitted between the ids and the blocking read, so the GPU runs it during the host round trip. Same ops, same
  order; output is bit-identical.
- Hy4-Flash's streamed STQ layer (`moeStqStreamed`) waits for the GPU at its picks on wide prefill (`rows > DECODE_ROWS_MAX`, `hostPicks` with `evalPoint`, regardless of `use_split`) and frees each batch's host asks before waiting between batches (`gi + 1 < n_groups`), while narrow forwards (`hostPicksAsync`, `max_groups > 1`) declare `plan.choose` on `groupCount > 1` so dry recording covers both zero-wait single-batch and multi-batch paths without host-ring overflow. Its last batch is not waited for: the next layer's picks read or forward readout waits for it.
- **Overlapping wide split prefill (`startPrefillSplit` / `finishPrefillSplit`)**: in `hy4_model.moeStqStreamed`, when `prefillSplitAsync` holds (wide split route on engine stream, not dry, no `--drop-expert`, and not during `engine.warm_cache_only`), Hy4 waits on `last_moe_acc` (`mlx.engine.waitWritten`) / pending readers, calls `engine.startPrefillSplit` (`src/expert_stream.zig`) before reading router picks, and finishes with `engine.finishPrefillSplit`, overlapping SSD expert fills for layer `l` with earlier GPU work (`lat_down`, `moeShared`, and prior routed accumulation).
- DeepSeek-V4.1 STQ (`dsv41_stream.StqStream`) at decode widths queues each layer's routed chain from its GPU map
  (`Engine.specGrouped`) and the host settles it one layer late, after the next layer is submitted: it reads the picks,
  resolves them in the pools (`prepareHost`: fills, LRU and stats move here only) and keeps the queued chain when
  `specMatches` holds, else builds the exact chain and the successor is rebuilt from it. At most one layer is
  unresolved; a union route, a wide chunk, `sync_layers`, tracing/profiling, a lossy pick and a pass that has already
  rebuilt 3 layers plus a third of the layers built take the waiting schedule (picks submitted, shared expert queued behind them, one
  host read per layer). The breakdown line's `idswait_ms` is the settle's wait
  for a layer's picks, `compute_ms` the exact chain's build (miss only), `fill_ms` the SSD reads.
  `[dsv41] route-spec: N layers kept, M rebuilt` is the engagement line ([dsv41-arch](dsv41-arch.md#stq)).
  `SUSHI_DSV41_READ_DIAG=1` counts the blocking host reads of a decode forward by site (`settle`, `settle_last`,
  `picks_sync`, `engram`, `state`, `head`) and logs their mean per forward at debug level every 64 forwards.
- DeepSeek-V4.1 STQ also reads experts ahead (`Engine.prefetch`, `Prefetcher`): a layer's router input times the gate
  matrix of the layer `d` ahead (d = 3, for forwards of 2 or more rows only: at one row the GEMV and the waits cost more than the misses they save; `Model.prefetch_lead_rows`) ranks that layer's experts, the
  host passes each row's first uncached one of its top 12, with its predicted pick score, to a thread that reads them into the pool before the layer's
  chain is queued, so the miss becomes a hit. Rules: a job owns its layer's cache and slabs until `prefetchWait(layer)`
  returns (`specGrouped`, `prepareHost*`, `swapGroupedMisses`, `borrowLayer`, `restoreLayer` call it, `warmCache` and
  `deinit` drain the thread); only layers `d >= 2` ahead are targeted, so no queued chain reads a slot the job writes;
  the prefetch pool has its own fill workers (inside `BOUNCE_BYTES`, so no new bill; with `--ssd-prefetch 0` or a resident load it is never created and its share stays billed); it changes what is cached, never
  the arithmetic. The prefetch exists on every streamed load with `--ssd-prefetch` above 0 (default 0, off; `startExpertPrefetch`, decided at load; at 0 no probe, thread, pool or bounce buffer is created, [dsv41-arch](dsv41-arch.md#stq)).
  Its reads are metered (`prefetch_plan.PrefetchCredit`): `Engine.finishForward` refills a credit from the forward's wall time and its demand fill bytes
  only (`pct x max read rate x wall - demand`, the leftover carried at most one round's grant), each job spends its share of the grant (a round's grant over the
  layers a prediction can target) plus what earlier jobs left, and a read is one whole expert or none. A job ranks the distinct experts its rows want
  (`rankWanted`: rows that want it, then the predicted pick score, then the earlier row; under `--expert-cache-bias`, prediction ranks with the layer's host cache penalty over `top_k` candidates so uncached experts the biased router will skip are not queued) and reads down that order while the credit holds; the ones left over count in
  `experts_skipped`. `Engine.probeReadRate` pre-faults one layer's probe slots and measures `fill_ns` before the cache warm, clamping random picks per rate group to `gl.slots[g]` and leaving no trace in the caches or the engine's totals. A target that `Engine.canPrefetch` refuses is not predicted at all (when unreserved credit holds at least one expert but `slice + share` falls short, `nextAffords` carries the skipped layer's unspent share into `slice` so a later layer in the round can spend it, and queuing reserves `min_bytes` until the worker settles so consecutive layers do not burst-queue against the same credit), and a prediction whose candidates the pool already holds queues and wakes nothing while carrying its share forward (the line's `jobs queued` counts only jobs with something to read). `[expert-stream] prefetch: ...` is the engagement line (jobs queued, read, experts read, skipped for lack of credit). Measurements: [dsv41-arch](dsv41-arch.md#stq).
  Prefetch runs in two phases: Phase 1 reads uncached experts into worker-private staging without touching caches or slabs,
  and Phase 2 copies RAM to slab under `committing_layer`. `specGrouped` holds Phase 2 via `detachForEncode` without waiting
  on SSD reads so Phase 1 finishes into a parked slot; `tryConfirmSpecHit` drops parked/Phase-1 work on HIT and `prepareHost`
  harvests matching parked buffers pinned against current-batch hits on MISS, making 1-row prefetch net-positive (lead 7 on non-NAX; lead 6 on NAX when `--expert-cache-bias > 0`).
- A rate-grouped route (`prepareGrouped`) must be able to undo its cache moves when it fails before writing a slab: a group whose
  experts all sit ready logs the ages its resolve will touch (`CacheUndo.touched`, `Engine.age_log`), any group with a miss copies
  the pool first (`CacheUndo.full`, counted in `Engine.cache_snapshots`). A hit-only route copies nothing.
- **A fill that has written into a pool never puts the old map back.** Once a slot it took holds a new byte (a read
  begun, or a kept scale copied in), a failure empties the slots it took (`invalidateUnready`); only a failure before
  the first write restores the map. The route, the bulk warm (`bulkFillGrouped`) and a prefetch job all hold to it.
- **Cached-only warm clamping & dry Metal pipeline discovery** (`Engine.setWarmCacheOnly`, `cooler_warm.warmServed`): during `cooler_warm.warmServed` (except the billed
  `longest` request), `prepareSlab` clamps uncached expert occurrences on the host to ready cached experts inside the
  same rate-group pool (or layer cache for non-grouped layers), `Engine.prefetch` becomes a no-op (after quiescing
  in-flight jobs when enabled), and Hy4's `prefillSplitAsync` falls back to `prepareHostWide`. If a pool holds zero
  ready slots, its picks pass through unclamped.
  - **Dry pipeline discovery (`warmDryPipelines`)**: `cooler_warm.warmServed` calls `archWarmDryPipelines` (`src/cooler_warm.zig` -> `hy4flash/arch.zig` -> `hy4_plan.makeWarmPipelines`), which runs `coveringProbes` with `core.dry_makes = true` and `expert_stream.prepareDrySplit` (`src/expert_stream.zig`), compiling all served Metal pipelines without GPU execution or SSD expert reads. When dry discovery covers them (`dry_covered`), `warmServed` skips `narrow` (`1..narrow_max`), `wide`, `beside`, and `narrowAfterOn` warm forwards and executes only the unclamped `longest` request (`setWarmCacheOnly(false)`, checked by `WarmOverBill`), `warmSamplerPipelines`, sampled/penalized short requests, indexer boundary, joined rounds/rows, and `imageRequest`.
- At decode widths each layer's experts are queued from a GPU copy of the cache map (`Engine.specRoute`: expert →
  slot, -1 where not ready) before the host reads the router ids. The host keeps that result only when every routed
  id resolved to the slot the GPU gathered (`specMatches`), else rebuilds it; a union workspace always rebuilds. The
  host map and its GPU copy change together (`LayerState.refreshSpec`), or a stale GPU map could pass the check.
- Qwen4 single-token decode keeps at most one unresolved layer while submitting the next GDN MoE layer's router
  and cache-map expert compute. A cache miss discards that successor, restores its recurrent handles, and rebuilds
  from the preceding MLP's exact output; PLE and full-attention successors verify first. Cache resolution and its
  accounting occur only after the predecessor passes, so discarded routes never fill or touch LRU state.
- Deferred HC writes belong to the speculative stream: rollback restores the preceding MLP's stream and injection
  gate, then replaces the pending write with its exact result. Rollback transfers the saved HC handle, so a later
  MLX error leaves one valid cleanup owner. Profiling, dtype tracing, layer captures, stand-ins,
  imatrix collection and batched/wide forwards keep synchronous verification; a lossy pick defers only when the
  GPU made it (below).
- `SUSHI_EXPERT_DEFER_SYNC=1` selects synchronous verification for an exact schedule comparison: deferred
  verification overlaps host work on hits but spends an extra GDN build and speculative compute on misses.

## Lossy expert pick (`--expert-pick-tolerance <n>`, 0..0.6, default 0 = exact)

- On a cache miss at decode widths, a routed expert may be replaced by the best cached expert outside the row's top-k
  when its router probability is at least `(1-n)` times the missed one's (`ln(1-n)` on the logit difference). The substitute keeps the
  missed expert's routing weight. `expert_plan.substituteMisses`; skipped under imatrix capture.
- A sigmoid router (MiMo) feeds the pick log sigmoid(logit), unbiased (its correction bias only selects), so the
  same gap test reads sigma_sub >= (1-n) sigma_miss (`routerSwapLogits`; -logaddexp(0, -x), finite where sigmoid
  underflows). A raw sigmoid logit gap is not a probability ratio.
- A row's expert is swapped at most `PICK_STARVE_LIMIT` (3) times in a row, then fetched, so a hot expert cannot stay
  out of the cache. Misses are taken in descending logit order, and a missed expert another row is already fetching
  counts as loading, not as a swap target.
- At one-row decode the pick runs on the GPU (`expertPickGpu`, the same algorithm as `substituteMisses`, fed the
  layer's map and starvation counts) and the experts are queued from its slots; the picked ids ride the ids' command
  buffer. The host still makes its own pick and keeps the GPU result only when both agree.
- On a rate-grouped layer (DeepSeek-V4.1 STQ, `dsv41_stream.StqStream`, decode widths): a missed expert may take an
  expert held in any of the layer's pools, which its own group's pool serves; the scores compared are the router's
  sqrt-softplus scores, the weights' own scale. Same starvation limit; the `[expert-swap]` lines count it
  (`Engine.swapped_ids`). A resident layer never misses, so it never swaps: a load whose budget holds every expert
  (the Resident bullet above) logs `[expert-swap] --expert-pick-tolerance has no effect` at boot, and an identical
  KLD with no `[expert-swap] engaged` line means that. A DSpark verify block (2..16 rows) picks like a decode step;
  a span over `DECODE_ROWS_MAX` (16) rows, a prefill chunk, stays exact. `kld compare` takes the pick on the
  one-row steps that score the generated tokens; its prompt prefill is exact.
- A streamed GLM has no pick: `glm5_stream` always fetches a miss, so the flag does nothing there.

<a id="cache-bias"></a>
## Cache-favoring pick (`--expert-cache-bias <off|low|medium|high|max|0..2>`, default `off` = exact)

An arch takes it where `ExpertStreamTraits.cache_bias` says so (DeepSeek-V4.1 STQ, Qwen4 `qwen4_exp`/`qwen4_moe` STQ/affine/BF16, Mistral 5, Hy4-Flash STQ, Step-5 STQ/BF16); the settings page and
its reason read that trait. Named presets (`off`, `low`, `medium`, `high`, `max`) translate per architecture via `cache_bias_scale` (`arch/admission.cacheBiasScale`) into each router's native score units (DeepSeek-V4.1: `0.35 / 0.70 / 1.10 / 1.50`, Qwen4: `0.20 / 0.50 / 1.00 / 2.00`, Mistral 5, Hy4-Flash & Step-5: `0.05 / 0.15 / 0.35 / 1.00`), while bounded floats (`0..2`) pass through directly as a flat scalar override in native router units. Legacy `"auto"` is accepted in CLI and `model-settings.json` as an alias for `medium`.

On arches with `ExpertStreamTraits.cache_bias_auto = true` (DeepSeek-V4.1 STQ, Qwen4 `qwen4_exp`/`qwen4_moe`, and streamable Mistral 5), **every active named preset (`low`, `medium`, `high`, `max`) is per-layer auto-calibrated** from decode-width top1-top2 router score gaps (512 samples/layer, 1-in-8 staggered stride). Model-intrinsic normalized ratios `r_l = median_gap[l] / mean(median_gap)` (mean `1.0`; unsampled dense layers `1.0`) are cached once under `~/.sushi/cache/bias-auto/<key>.json` (format version `3`) and scaled to any bracket's target mean clamped to `[0.25 * target_mean, 3.0 * target_mean]`. Switching between `low`, `medium`, `high`, and `max` reuses the cached ratios instantaneously without recalibrating; explicit raw floats (`0..2`) bypass auto calibration.

- DeepSeek-V4.1 STQ and Qwen4 (`qwen4_exp`/`qwen4_moe`, any streamed layout including `bf16_fused`), decode widths (DSpark and MTP verify rows included, up to `DECODE_ROWS_MAX`): the pick
  scores an expert the layer's cache lacks `n` lower (`Engine.cachePenalty`, f32 `[experts]` rebuilt with the GPU cache
  map in `LayerState.refreshSpec`), so a cached near-tie wins. The weights stay the unbiased scores: a bias changes the
  pick, never a weight.
- DeepSeek adds the penalty to its router's bias, in sqrt-softplus score units, on the GPU, and the routed chain is
  still queued ahead of the host (`canQueue` stays true). Qwen's softmax router picks on logits plus the penalty
  (`trunk_moe.cachePenalizedRouting`, `moeRoutingChainOn`; `n` is in router logits, a probability factor of e^-n) and
  weights the picked experts by the plain softmax; it queues no chain of its own, so the gain is fewer SSD reads.
- Hy4-Flash STQ, decode widths (`hy4_model.moeStqStreamed`, rows up to `DECODE_ROWS_MAX`): the same penalty is added to
  `e_score_correction_bias` (`hy4_forward.cacheBiased`), the bias row `hy4_route.pick` reads, in sigmoid score units
  (0..1), so a bias near 1 or above makes every decode pick a held expert. The weights stay the unbiased sigmoids. The
  picks are read on the host as before. A prefill chunk routes exactly; an exact boot keeps the route's bytes. The SSD
  prefix namespace names a non-zero bias (`hy4_prefix.diskLayoutKey`, `cbias<hex>`).
- A tolerance above 0 swaps on the host and keeps nothing queued, so a boot with both ignores the bias (and says so).
- Prefill chunks, image rows and layers without a pooled map route exactly. `ExpertStreamTraits.cache_bias` names the
  archs whose router takes it; another arch's engine keeps the bias 0. The prefix-cache namespace names a non-zero bias
  (`-cbias`, and `-pick` for a tolerance: `dsv41_prefix.layoutKey`, `qwen4_prefix.diskLayoutKey`), so its states never mix with an exact boot's. A load whose arch has no such pick says so (`[expert-bias] ignored`).
  `kld compare` takes it; `capture` refuses the flag and ignores a model setting, with a log line.
- Per model: model-settings.json `expert_cache_bias` (the web UI's "Expert cache bias" segmented control: `Off / Low / Medium / High / Max`, offered to any streaming
  pack whose `ExpertStreamTraits.cache_bias` is true; also accepts legacy `"auto"` as an alias for `"medium"` and raw `0..2` floats as flat scalar overrides); the flag outranks it. `ModelConfig.expertCacheBias` resolves presets per load via `arch/admission.cacheBiasScale` and
  the load hands the translated native penalty to its own engine (`Options.cache_bias`) and prefix namespace (`-cbias<hex>`), so a second resident model never reads
  another's bias and each auto-calibrated preset keeps its own negative-tagged prefix layout key (strictly disjoint from every raw float in `0..2`).
- Output depends on cache state, so it is not reproducible across runs or prompt histories. `kld capture` refuses a
  non-zero tolerance: the teacher is exact routing. Numbers: [quality-kld](quality-kld.md#lossy-expert-pick).

## I/O

- `FillPool` = F_NOCACHE + F_RDAHEAD 0 positioned preads, fd cache validated by (dev, ino, size, mtime), spans sorted
  and coalesced to 16 MiB, page-aligned bounce otherwise. Serving fills claim P0 via `ssd_io_governor`; prefetch fills
  run at P1, yield to P0, and abort on `CancelWatch`.
- **A tile span** (`FillSpan.tile`, DeepSeek-V4.1 STQ pools) is read through the worker's bounce buffer and permuted
  into the slab by `layout.tileMajor`, in place of the direct read or the bounce copy. It is never coalesced with a
  neighbour, so a job is one projection of one expert (at most ~6 MB) and the bounce the ledger already bills
  (`BOUNCE_BYTES`) is the only scratch. A pool-to-union or union-to-pool copy stays a memcpy: both are tile-major.
- **A fill's reads split across workers by cost, not bytes** (`partitionByMidpoint`, `READ_COST_BYTES` = 1 MiB per
  read): a byte split in file-offset order piles a run of small scale reads onto the worker that also holds the last
  big trellis read. DeepSeek STQ 1.75bpw, budget 60, 1000 greedy tokens (base eba709e8, legacy layout): replay 1.484
  -> 1.394 ms/fill, fill_s 24.94 -> 24.04, prefetch job 27616 -> 26532 ms, host wait 5543 -> 4778 ms, second-half
  decode 25.52 -> 26.45 tok/s, output identical.
- **A pair-major pack** ([pack-format](pack-format.md#tile-order)) is stored in the pools' own tile-major order, so its
  spans carry no `tile`: they coalesce and, where the file offset, the length and the destination lie on pages, are read
  straight into the slab. Every rate-group pool of the layer starts on a page too (`LayerGroups.align_bytes`; slots inside a pool keep their packed stride, so a group whose expert is
  not a page multiple is direct only at the slots that land on pages). The padding is billed with the layer
  (`LayerGroups.padBytes` in `allBytes`, `floorBytes` and the union workspace). A pair-major pack needs tile-major
  pools (`Exl3TileOrderNeedsTileMajor` otherwise).
- **Direct reads on 4 KiB blocks** (495d6713, unmerged): a span lands straight in the slab when its offset, length and
  destination are on the volume's 4 KiB block instead of the 16 KiB page. On pack revision 2.0 it raised the direct
  share of a 17.9k new-text prompt's reads from 26% to 34% (`reads_direct`/`reads`) and moved neither the fill rate nor prefill
  (new text 1,370 against ~1,359 tok/s at 17.9k, 1,403 against ~1,404 at 31.5k, two boots, `--ssd-budget-gb 108`):
  the reads are bound by the SSD at ~8.5 GB/s, not by the bounce copy.
- **The fill rate is the SSD beside a working GPU, not the pool's width** (`256a6d4a`, pack revision 2.0, a 25.8k-token
  prefill, one load an arm): 10.2 to 11.8 GB/s a chunk at 4 workers, 10.4 to 12.0 at 8, 10.8 to 12.0 at 16. Uncached
  1 and 6 MiB reads on the same shards alone run 13.7 to 14.1 GB/s at 4, 8 and 16 threads, and the load's cache fill,
  with the GPU idle, 13.1 GB/s. `FILL_WORKERS` stays 4.
- **A small cache on a slower SSD wants more readers** (against `931b63c`, Qwen4-35B-A3B STQ 4bpw, M6 16 GB,
  ~7.1 GB/s SSD, `--memory-budget-gb 12`, `tests/bench.sh --rungs 4k,8k`, A B B A): every read went through the bounce
  (`reads_direct=0`), ~0.25 MB a read, where 4 uncached threads reach 6.3 GB/s and 8 to 16 reach 6.9 to 7.1. The serving
  pool reads with `SERVE_FILL_WORKERS` = 8, the prefetch pool keeps `FILL_WORKERS` = 4, and `BOUNCE_BYTES` bills both
  (98 slots a layer against 102). Prefill rose 5.6 to 8.7% in every cell (code 677 -> 715 and 640 -> 695 tok/s at 4k and
  8k), decode stayed within the arms' spread; exact greedy replies (`--no-mtp --expert-cache-bias off`) are identical.
- The `[expert-stream] forward=` line ends with `bounced_gb` (bytes read through the bounce buffer since boot) and
  `reshuffled_gb` (tile bytes the CPU permuted); a pair-major pack on aligned shards shows both falling to the share
  of reads that cannot be direct, `reshuffled_gb` at 0.
- The `[expert-stream] forward=` and `route forward=` lines (forwards 1, 2 and every `BREAKDOWN_EVERY`) print only while
  some layer streams: a load whose every active layer routes through its resident map (`Engine.allResident`) logs them
  at `--log-level debug` only, as their counters are all zero.
- `FillPool` workers park on their condition without broadcasting: `submit` signals after every push, and a
  broadcast before the wait makes idle workers wake each other forever.
- `PageSlab` epoch leases (`free → filling → ready → leased → readers_complete → reclaimable`, CPU writes only in
  `filling`).
- `importSlab` = `mlx_array_new_data_managed_payload` verified by pointer identity (`ExpertSlabImportCopied`
  refuses). Bench: the `expert io ssd microbench` test (`QWEN4_BF16_STREAM_MODEL=<pack>`), waiting to move into `sushi-ubench`.
- **MLX releases an IMPORTED host buffer asynchronously**: `mlx_array_free` returns BEFORE the payload deleter runs;
  wait for the deleter (`SlabOperand.destroy`), leak (counted, logged on the breakdown line) rather than unmap what
  MLX still holds.

## Compute

- bf16 checkpoint → `expert_bf16_kernels` (`downKernelPreferred(rows) = rows >= 2`: the in-dispatch k-reduction tail
  loses at one row; ticks past the kernels' row/top-k limits take the `gather_mm` composite).
- Quantized packs → the RESIDENT fused kernels over the slab with remapped ids, bit-identical to the resident load
  (bytes and top-20 logprobs on greedy prompts). A warm quantized forward pays the per-layer barrier, not the fills.

## Correctness bars

- Store-level same-expert byte identity (`real qwen expert store spans and source bytes are exact`); teacher replay
  via `kld compare` (the affine pack is the control); greedy determinism.
- Streamed logits equal resident logits bit for bit through eviction and the union (`GLM serving streams EXL3
  experts ...`, `GLM serving streams FP8 source experts ...`); `every real streamed pack and source on this box
  plans a streamed load` plans each pack on the box.
- Live (main `1e484c10` plus this change): GLM-5.3-Flash-Sushi-2.3bpw `kld compare --limit 1` on the 4x512 BF16
  teacher scores the same every field streamed with a 32 GiB cache (81 slots/layer) and resident, with the BF16
  latent (KLD 0.044647, top-1 489/512) and with `--kv-quant 8` (KLD 0.042316, top-1 492/512).
- Cross-day comparisons must match forwards on `hits` + `fill_bytes_per_row` (the SSD's delivered rate drifts).
- `SUSHI_NGRAM_BF16_DIR=<hf checkpoint>` serves any pack with the ORIGINAL bf16 n-gram table so `kld compare`
  isolates the PLE table's cost.

<a id="imatrix"></a>
## Imatrix capture

Imatrix capture rides the streamed bf16 forward (`SUSHI_IMATRIX_OUT=<abs>.safetensors`, `src/imatrix.zig`):
per-layer per-expert sum(x²) and routed counts accumulate ON the GPU keyed by GLOBAL expert ids (slab slots are
remapped), in the collector's contract the converter reads; the flush runs on the INFERENCE thread (loop exit or
`/v1/unload-model`), never on `Scheduler.deinit`'s caller thread. MiMo's o_proj and lm_head inputs ride the same
file as per-channel mean squares under their source weight names ([mimo2-arch](mimo2-arch.md)). The drivers that feed it a corpus live in the private
converter repo. Routed counts reconcile to
tokens x top-k exactly on every layer; the two load-time warmup forwards add a few tokens.

- **GLM**: the native BF16 teacher capture (`sushi kld capture --layer-major`, also window-major) accumulates the same file
  from `Stream.apply`: the MLP input and the clamped SwiGLU activation rows, keyed by the router's global expert ids,
  under the source names `model.language_model.layers.{L}.mlp.experts.*`. `--imatrix-windows N` counts only the first N
  windows (a batch never straddles the cut), so held-out windows can ride the same pass for the tune's boundaries.
  A layer-major run resumes with its sums: each committed batch leaves `imatrix-<windows>.safetensors` (raw
  accumulators) in `<out>.partial`, and a resume without the matching file is refused (`GlmLayerMajorImatrixStateMissing`).
  Only BF16 experts are observed; any other layout is refused (`GlmImatrixNeedsBf16Experts`).
- **DeepSeek-V4.1**: the layer-major capture ([quality-kld](quality-kld.md#dsv41-capture)) feeds the same collector from the
  router's global ids (`layers.{L}.ffn.experts.{gate_up_proj,down_proj}[.rows]`); `SUSHI_IMATRIX_OUT` names the file, else it is
  `imatrix.safetensors` in the capture's `calib/` directory. The down inputs carry the route weight, as the forward applies it.
- **Hidden capture** (`SUSHI_HIDDEN_OUT=<abs dir>`): `sushi kld capture` (no prefix cache, no warmup) appends every
  prompt token's residual at each block boundary (`boundary-XX.bin`, raw bf16 [tokens, hidden]; 00 = layer 0's input,
  b = layer b-1's output), then its ids (`tokens.bin`, u32); `forwardMoeWith` and the native GLM teacher (all four
  HC streams, `Request.boundaries`) only; logits bit-identical.
- Its output files are private: each is created exclusively without following a link, and an existing one is appended
  to only when it is a regular file with one link (a hard-linked or symlinked output is refused, its target untouched).

## Discovery

A dense unquantized MoE checkpoint with a complete streaming index registers as a streaming stub (`streamingStubMarker`)
carrying `streaming: true`, `memory_budget_gb` (when set), and `ssd_budget_gb` at top level. Architectures that support
native resident BF16 loads (`Facts.resident_bf16`, such as `qwen4_exp` / `qwen4_moe`) omit `streaming_required`, keep
vision modalities, and exclude pure SSD-only table shards (such as the PLE n-gram table) from `bytes_on_disk` via
`Facts.ssd_tables`; architectures without a resident BF16 loader (`!Facts.resident_bf16`, e.g. `mimo_v2`, `glm5_next`,
`step5_vl`, `deepseek_v41`, `hy_v4_flash`) emit `streaming_required: true` and `input_modalities: ["text"]` unless
`vision_on_streamed`. Guards: `tests/qwen4/test_bf16_streaming.sh`, `tests/test_cold_load.sh` [5].
