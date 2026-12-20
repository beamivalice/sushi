# Engine: memory, admission, and context sizing

How Sushi decides what fits on unified-memory Apple Silicon: the GPU ceiling, load-time preflight, streaming budgets, auto-context, prefill chunk sizing, static-bill ledgers, request admission, and multi-model residency.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [bill_redesign](bill_redesign.md), [engine-kv-cache](engine-kv-cache.md), [engine-prefix-cache](engine-prefix-cache.md), [engine-expert-streaming](engine-expert-streaming.md), [dsv41-memory](dsv41-memory.md).

## Where the bills live

Static-bill Cooler loads (`hy4flash`, `dsv41` Cooler, `qwen4` STQ/BF16 Cooler, `step5`) serve on **Sushi Cooler's exact static ledger** (`src/billing/static_bill.zig`, `src/billing/ledger.zig`, `src/billing/ledger_plan.zig`) backed by unified D97 measured arenas (`src/tensor/plan/`, see [bill_redesign](bill_redesign.md)). Off-ledger loads (`mistral5` Cooler-only pending D97 wiring; legacy MLX `glm5`, `mimo2`, and MLX opt-outs/gaps via `--ds41-mlx-engine`, `--qwen-mlx-engine`, affine/MXFP4 Qwen, or Qwen DFlash2 `--drafter`) route through `src/billing/legacy_mlx.zig`.

`src/billing/` forms a strict acyclic DAG locked by `scripts/lint/bills_leaf_import.zig` (zero upward/peer/arch imports, live Cooler modules never import `legacy_mlx.zig`, and `root.zig` carries zero forwarder shims). All leaves run in `zig build test-host` without linking MLX:

| Rank | Module (`src/billing/`) | Ownership |
|---:|---|---|
| 0 | `ledger.zig`, `residency.zig` | Pure `std`-only leaves: `Ledger` (11 lines, seqlock `Snapshot` & `CedeSnapshot`, `RequestTerms`, `contextFor`, `decide`, `unseenBeside`, `heldBudgetBeside`), and multi-model eviction/donor-cede/idle-sweep policy (`planLoad`, `planDonorCede`, `previewCedeShortfall`, `scanIdleEvictable`) |
| 1 | `machine.zig` | `Ceiling`, `RawMemoryReadings`, `FitReadings`, `wiredLimitFloor`, `gpu_floor_bytes`, `transfer_bytes`, S6 `billMarginFor`/`billMarginBytes()`, `promisedActive`, `wireLimitsCommand`, `mlxCacheLimitBytes`, `cadenceInflightBytes`, `settleAvailableBytes` |
| 2 | `refusal.zig` | `Mem` / `MemUnit`, `userWireWarning`, `LoadMemoryRefusal`, `loadMemoryRefusalText`, `sushiAvailableLine`, budget-below formatters (`weightBudgetBelowText`) |
| 3 | `policy.zig` | Hot-cache / SSD-first / auto-context policy (`auto_ctx_safety_pct`, `MIN_USEFUL_AUTO_CONTEXT`, `MEASURED_NET_MAX_TOKENS`), launch settings (`kvCacheFor`, `mtpChoiceFor`, `diskAskFor`, `ramAskFor`, `heldPointsBill`), `loadWarmupBytes`, `BILL_MARGIN_BYTES`, `WarmPrefix`, `CacheStorage`, `Headroom`, per-model off-ledger ceiling (`effectiveCeilingForConfig`, `effectiveCeilingForConfigWithOthers`, `otherModelsPromised`, uncapped `transferHeadroomNow`) |
| 4 | `ledger_plan.zig` | MLX-free static-bill chunk & reach planner (`ledgerArch`, `ledgerTermsAt`, `ledgerRequestBeforeLoad`, `planReach`, `recordReach`, `ledgerAutoWindow`, `ledgerWindow`, `chooseLedgerPrefillChunk`, `tailAliasesWideArena`, `tailAliasedMeasuredArenaBytes`, `refusedBeforePlans`, `chunkHoldingContext`, `streamedWiderChunkHint`) |
| 5 | `legacy_mlx.zig` | Isolated legacy dynamic / off-ledger MLX estimator (`prefillMemoryNeeded`, `requestPhases`, `prefillNeededAtChunk`, `prefillTransientReserve*`, `resolvePrefillChunk`, `adaptivePrefillWidth`, `contextNeed`, `maxSushiContext*`, `warmChunkPeakBytes`, ascending `streamedLedgerArenaChunk` / `streamedOffLedgerArenaChunk`, `ledgerArenaFloorBytesForChunk`) |
| 6 | `fixtures_test.zig` | Shared served-shape configs and bill-pin test helpers |
| 7 | `budget.zig` | `--memory-budget-gb` / `--weight-budget-gb` / alias `--ssd-budget-gb` parsers, dual resolution (`resolveBudgetDual`, `resolveBudgetCheckedDual`), `SolveConstraints`, `evaluateWeightsBudgetWith`, `expertCacheRefusal`, `RamTier` defaults, `solveMemoryBudgetForPackWith`, `resolveStreamedColdLoadGateWith`, `memoryBudgetThatFitsWith`, `streamedWeightBudgetTenthsThatFitsNeed`, `resolveRamDefaultWithKvOffload` |
| Top | `root.zig`, `static_bill.zig` | Admission/preflight orchestration (`AdmissionBill`, `prefillAdmissionBill`, `fixStaticPrefillChunk`, `pinAutoContext`, `prefixCacheMemForLoad`, `loadServingBill`, `warmRequestBill`, `resolveWarmChunk`) and live static-ledger lifecycle (`Before`, `open`, `seal`, `Reservation`, `check`, `holdBillProtecting`, `admitProtecting`, `cedeFromDonor`, `requestEnded`, `propsJson`) |

Supporting modules:
- `src/gpu_mem.zig`: live Metal/MLX counters (panics on `host_tier` so host tests never touch the GPU).
- `src/memory_bill.zig` & `src/arch/memory_bill.zig`: offline `sushi memory-bill <pack>` dry-load breakdown (MLX-free).
- `src/model_load/streaming.zig` & `src/model_load/cooler_lifecycle.zig`: load-time streaming planner, preflight settling, `LoadTransaction`, ledger open/seal, and donor-cede execution.
- Per-arch bills: `src/hy4flash/hy4_ledger.zig`, `src/dsv41/dsv41_bill.zig`, `src/qwen4/qwen4_bill.zig`, `src/step5/step5_bill.zig`, `src/mistral5/mistral5_bill.zig`, `src/glm5/glm5_bill.zig`, `src/mimo2/mimo_bill.zig`.

`--log-level debug` prints per-term bills (`[ledger] model bill ...` on static-bill loads, `[bill] prefill ...` on legacy MLX loads).

## Metal OOM

- **Metal OOM is uncatchable** (`kIOGPUCommandBufferCallbackErrorOutOfMemory`), and Metal near its working-set edge can return **all-zero logits** before aborting: zero logits on healthy inputs are a memory symptom.
- **One `Ceiling` per reading** (`src/billing/machine.zig`, enforced by `scripts/lint/ceiling_raw_read.zig`): `ceilingNow()` / `ceilingNowStatic()` reads `iogpu.wired_limit_mb` (cached once per process; any nonzero value declares, capped at `total_ram`), `total_ram`, `--wired-margin-gib` (`0..32` GiB, default `0` = auto; flag > `server.wired_margin_gib` setting, read live per load/request), `gpu_floor_bytes`, and Metal's `recommendedMaxWorkingSetSize`:
  - `unplanned = max(margin, gpu_floor + 512 MiB)` (`wiredUnplannedBytes`, `GPU_FLOOR_SLACK_BYTES = 512 MiB`).
  - `floor() = min(declared, total_ram) -| unplanned` (when `declared != null`). A declared limit leaving `floor() == 0` is refused at launch (`wiredMarginRefusal`).
  - `planning() = floor() orelse working_set` — never uses instantaneous free RAM, so load-time budgets and static ledgers stay deterministic boot to boot.
  - `runtimeWithFree(footprint, free)`: returns `floor()` when a wired limit is declared (macOS compresses/swaps other apps up to the user's declared limit); otherwise `min(working_set, footprint + free)` (physical free-RAM cap, falling back to `working_set` only if `free == null`).
- **Non-MLX GPU floor** (`gpu_mem.measureGpuFloor`, `refreshIdleGpuFloor`): measures `AGXAccelerator` system-wide `"In use system memory"` minus MLX active+cache once at startup before any model loads, and lowers (never raises) it on idle reloads.
- **User-wire sysctls** (`vm.global_user_wire_limit`, `vm.user_wire_limit`): independent of `iogpu.wired_limit_mb`; the lower cap binds silently and slows prefill. Once per process after weights/slabs map, `refusal.warnUserWireLimit` logs a `[mem] warning:` with `machine.wireLimitsCommand` (`sudo sysctl iogpu.wired_limit_mb=<M> vm.global_user_wire_limit=<B> vm.user_wire_limit=<B>`) whenever `ownedBytesTotal() + 1 GiB` exceeds the lower user-wire cap. Suggested limits cap at `total_ram - 12 GB` (`total_ram - 4 GiB` on `<= 36 GiB` Macs).
- **MLX command-buffer cadence & buffer-pool cap** (`gpu_mem.resolveMlxCadence`, `applyMlxCacheLimit`):
  - `MLX_MAX_MB_PER_BUFFER` defaults to `50 MB` on Max/Ultra (`.s`/`.d`) and `40 MB` elsewhere; values above `50 MB` add `(mb - 50) MiB * 9 / 8` to MLX prefill bills (`cadenceInflightBytes`).
  - Process-wide MLX cache / engine free-pool cap is clamped to `clamp(total_ram / 16, 2 GiB, 8 GiB)` (`mlxCacheLimitBytes`, never raising a tighter cap).

## Load-time preflight and streaming budgets

### Available memory & settling

- **`status.computeAvailableBytes`**: computes `reclaimable = (free -| speculative + external + purgeable) * page` capped by `outside = total -| (wired + compressor) * page` (`base = min(reclaimable, outside)`). Under normal macOS VM pressure (`kern.memorystatus_vm_pressure_level == 1`), credits 70% of unwired anonymous memory (`outside -| reclaimable`) up to `outside -| clamp(total / 16, 2 GiB, 6 GiB)`, floored at `base`; under Warning/Critical pressure falls back to strict `base`.
- **`FitReadings.preflightAvailable`**: takes the lesser of free RAM (per-process `os_proc_available_memory` jetsam headroom on iOS, else host `getAvailableMemBytes()` minus `lent + unseen + transfer`), `working_set - active`, and `declared_floor - active` (for all engines, Cooler and MLX alike). An exhausted `0` refuses by name; only an unread `null` admits.
- **Settle wait** (`machine.settleAvailableBytes`, `model_load/streaming.PreflightReader`): when free RAM (not a GPU limit) binds a short load reading, polls every `500 ms` while memory rises, stopping after `10 s` flat (`settle_stall_ms`), `60 s` total per load (`SettleBudget` shared across RAM-default and preflight), or immediately on shutdown (`SettleEnd.shutdown`).
- **Async unwire wait**: unloads and pre-load evictions wait (`waitForUnwire`, up to `3 s`) for macOS to finish unwiring freed Metal pages before re-reading available memory.
- **Aligned `F_NOCACHE` shard reads**: `expert_io.IoPool` / `expert_io.preadBatch` (`default_chunk = 16 MiB`, sequential offset-sorted, page-aligned `F_NOCACHE` descriptors, 1 shard open at a time) avoids filling the macOS file cache during multi-tens-of-GB loads and avoids hitting the 256-FD limit on heavily sharded checkpoints.

### Load bill & refusals

- **No flat load safety net**: `LOAD_SAFETY_NET_BYTES` was removed. A resident load requires `weights + max(loadWarmupBytes, serving_bill)` (`loadRequirementBytes`, shared by cold-load gates and preflight). A streamed load requires `resident + expert_cache + fill_peak + bounce + warm_need` (`streamedLoadRequirementBytes`).
- **Refusals** (`src/billing/refusal.zig`): `LoadMemoryRefusal` formats one consistent text for server logs, HTTP 503 bodies, and UI across `.preflight` (skippable via `--skip-mem-preflight` / `server.skip_mem_preflight`), `.fit`, and `.budget` checks, using one consistent unit per message (`MemUnit`: whole MB under 1 GiB, 1-decimal GB above; need rounded up, available rounded down, shortfall = printed difference). Failed loads reset the registry entry to `.unloaded` so retries re-check cleanly.

<a id="load-warmup"></a>
### Load warmup

`policy.loadWarmupBytes` adds each arch's measured load-time warmup transient (over billed resident weights) when larger than the serving context bill:
- Default / `qwen4`: `0.125 GiB` + `1.125 GiB` when native MTP is enabled + `dflash.load_transient_bytes` (for DFlash2 8-bit quantization transient beside resident weights).
- Per-arch hooks (`billing_traits.load_warmup`): `mimo2` (`0.25 GiB`), `glm5` (fixed KDA state/rings + first 1,024 latent rows + `0.375 GiB`), `mistral5` (`mistral5_bill.loadWarmup`).

### `--memory-budget-gb`, `--weight-budget-gb`, alias `--ssd-budget-gb`, and RAM tiers

- **`--memory-budget-gb <N[.d]>` (`M`, `memory_budget_gb` in `model-settings.json`, `0.1..512.0` GiB in exact tenths, `src/billing/budget.zig`)**: canonical **total RAM budget** covering resident weights, expert cache, streaming scratch, KV-offload slab, static-bill arena/margin/host points, and serving requests.
- **`--weight-budget-gb <N[.d]>` (`W`, `weight_budget_gb`, `0.1..512.0` GiB, 1 decimal place) and alias `--ssd-budget-gb <N>` (`ssd_budget_gb`, whole GiB)**: caps resident weights + streamed expert cache + streaming scratch.
  - **Composable dual resolution (`resolveBudgetDual`, `resolveBudgetCheckedDual`)**: `M` and `W` resolve independently with CLI > `model-settings.json` precedence. When both are set (`W <= M`), `M - W` stays reserved for KV cache, prefill chunks, and concurrency. Combining `--weight-budget-gb` and `--ssd-budget-gb` (or both settings keys) is refused (`ConflictingBudgetFlags` / `ConflictingBudgetSettings`); `W > M` is refused (`WeightBudgetExceedsMemoryBudget`).
  - **`solveMemoryBudgetForPackWith` & `SolveConstraints`**: accepts optional `max_weights_bytes` (`W`) and `machine_room_bytes`. Checks the exact resident cap first when uncapped or `w_resident <= max_weights_bytes` (shrinking an unpinned auto KV-offload slab down to `min_slab` if that keeps all experts resident). Otherwise binary-searches the largest whole-slot expert cache up to `max_weights_bytes` whose `evaluateWeightsBudgetWith` total need fits `M`. Budgets below the 2-slot floor refuse naming the exact minimum `--memory-budget-gb <X.Y>` — or `--weight-budget-gb <X.Y>` via `refusal.weightBudgetBelowText` when `max_weights_bytes` binds.
  - **Monotonic prefill chunk solver & mount-room guard**: `legacy_mlx.streamedLedgerArenaChunk` (and `streamedOffLedgerArenaChunk` for off-ledger streamed loads) walks candidate rungs **ascending** (`ascendStreamedArenaChunk`), accepting rung `c` only when `expert_cache_bytes >= streamedArenaCacheRatio(c) * total_delta` or `step_delta <= per_slot` and stopping at the first non-qualifying rung so prefill arena reservations are strictly monotonic in `W`. Inside `evaluateWeightsBudgetWith`, `SolveConstraints.machine_room_bytes` guards tail-aliasing streamed loads (`canTailAliasNow`) against mount-room inversions (`unaliased_arena > room -| W -| kv_offload_slab_bytes`) for the reserved rung (`<= 4096` by default, or `b.min` when `--prefill-chunk-min` asks higher), keeping tight 64 GB budgets monotonic without sacrificing expert cache slots to chase an unaliased 8192-row arena on 128 GB (`M = 114`).
  - `resolveStreamedColdLoadGateWith`: aligns Stage-1 registry eviction estimates with Stage-2 load requirements using the same `SolveConstraints`.
- **Per-model off-ledger ceiling (`policy.effectiveCeilingForConfig`)**: for off-ledger models (`static_ledger == null`, e.g. `mistral5` or legacy MLX) with `expert_memory_budget_tenths > 0`, `effectiveCeilingForConfig` caps the model's ceiling to `min(machine_ceiling, otherModelsPromised(config) + M)`. `otherModelsPromised` sums sibling static ledgers' full budgets (`ledger.heldBudgetBeside`) plus lock-free `ModelRegistry.off_ledger_resident_bytes` minus `config`'s own tracked residency (`setEntryOffLedgerResidentLocked` keeps `off_ledger_resident_bytes` synced to both `entry.config` and `arch_handle.trunk(h).config` across state transitions). Global cache-transfer staging (`policy.transferHeadroomNow`) stays uncapped by any single model's `M` (using `currentGpuMemoryCeiling` and `promisedActive(..., null)`).
- **RAM tiers** (`budget.RamTier`): when no budget flag or setting is given on a pack with `serve_defaults.ram_budget`, Macs within ±3% of `48, 64, 96, 128, 192, 256, 512 GiB` (plus `32, 36 GiB` for `pair1_w12` layouts) pick a default via `ramDefaultAtLoadForPlan` / `resolveRamDefaultWithKvOffload` (48/64/192/256/512 and 32/36 `pair1_w12` aim for resident first and step down to the largest fitting streamed budget; 96/128 stream by default, with 128 GiB stepping up when `iogpu.wired_limit_mb >= 120,000 MiB`). Untiered RAM sizes refuse with `ExpertStreamingRequired`.

## Context and chunk

### Static-bill chunk selection (`src/billing/ledger_plan.zig`)

- Static-bill loads fix their prefill chunk **once at load** on `settings_resolve.static_chunk_rungs`: **`16384, 8192, 4096, 2048, 1024, 512`** (`--prefill-chunk` is removed; `--prefill-chunk-max` and `--prefill-chunk-min` bound the search and refuse non-rung values or `min > max`).
- Default max (`settings_resolve.defaultChunkMaxForMem`): arch's `static_chunk_default` (`4096` on `hy4flash`, `qwen4`, `step5`; `2048` on `dsv41`, widened to `8192` via `dsv41_bill.ledgerWideChunkMax`), widening up to `min(static_chunk_max, prefillStartWidth)` on `>= 384 GiB` hosts.
- `chooseLedgerPrefillChunk`:
  - Probes `b.max` first when it differs from `b.min` to skip redundant `b.min` probes on roomy hosts.
  - Explicit/pinned context (`ctx.source != .auto`) sizes beside `max(1, max_concurrent) * terms.at(ctx)` (falling back to `b.min` if 1 request fits but fewer than `max_concurrent` fit).
  - Auto context preserves `auto_window` (and `max_concurrent * min(auto_window, AUTO_CONC_FLOOR_TOKENS)` with `AUTO_CONC_FLOOR_TOKENS = 65_536`).
  - Streamed auto-context loads prefer wider rungs up to `STREAMED_PREFERRED_CHUNK_MAX = 4096` (or `min(b.max, max(b.min, 4096))` via `streamedPreferredChunkCapFor`) when cache-to-extra-arena ratio holds (`STREAMED_ARENA_CACHE_RATIO = 8` for `<= 2048`, `STREAMED_WIDE_ARENA_CACHE_RATIO = 12` for `> 2048`). When a streamed load lands below `b.max`, `streamedWiderChunkHint` logs the reduced expert slots/layer that would fit the next wider rung.
  - **Tail-aliasing credit (`tailAliasedMeasuredArenaBytes`)**: sole-owner streamed loads with `expert_borrow_bytes > 0` (`dsv41` STQ/CED) credit steady-state slab replacement (capped at `7/8 * expert_borrow_bytes`, floored at `max(base_arena, 5/8 * base_arena + 1.25 * avg_layer)`) only up to `streamedPreferredChunkCapFor` (`4096` by default, or `b.min` when `--prefill-chunk-min` asks higher) while guarding transient `ArenaHost.mount` allocation against `open_mount_room` (`budgetFor(before) -| held`). Unaliased wider chunks (e.g. `8192`) still win automatically whenever they fit without credit, and `fixStaticPrefillChunk` stamps `ModelConfig.tail_alias_wide_arena = false` whenever the unaliased wide arena fits so `planBuild` skips mounting `.within_wide` tail-aliasing (avoiding decoder-layer eviction).
  - `fixInterleaveChunk` pins `interleave_prefill_chunk <= static_prefill_chunk` for co-tenant decode interleaving.

### Off-ledger / legacy MLX chunk & auto-context (`src/billing/legacy_mlx.zig`, `policy.zig`)

- `pinAutoContext` freezes auto-context once at load (`auto_ctx_safety_pct = 93%`, rounded down to `1024`-token boundaries, `MIN_USEFUL_AUTO_CONTEXT = 1024`; explicit `--ctx-size` outranks `model-settings.json` `ctx_size` and auto-context).
- On per-request chunking archs (`perRequestPrefillChunkEnabled`, off whenever `static_prefill_chunk != 0`), admission picks the widest rung whose full bill fits (`requestPrefillPick`) and `adaptivePrefillWidth` steps down across chunk boundaries against `prefillHeadroomNow` (widening only after `PREFILL_WIDEN_PROBES = 2` supporting probes and `adaptivePrefillWidenStillFits`).
- `mistral5` (Cooler-only, off-ledger) uses `mistral5_bill.prefillChunkCap` inside `resolvePrefillChunk` / `warmChunkAdmitted`.

### Prefix cache & SSD writer budgets

- **SSD-first default**: RAM retention is off by default (`--prefix-cache-mem` enables it) and SSD tier is on (`--prefix-cache-disk`, default sized for `default_disk_sizing_entries = 32` entries at pinned context via `disk_placement.resolveDiskBudget`).
- On static-ledger loads, `prefixCacheMemForLoad` leaves `--prefix-cache-mem` unclamped (as `ssd_idle_mem` under SSD-first), because parked RAM entries sit on the ledger's `.parked` line and admission evicts them as needed.
- **Writer permit**: `kv_disk_writer.permitForRam = clamp(total_ram / 128, 128 MiB, 1 GiB)`; pageable host bytes outside the GPU ceiling, not billed by MLX admission.
- **Held off-grid restore points** (`policy.heldPointsBill`): on archs with `holds_off_grid_points` (Qwen4 SSD-first), `max_concurrent * HELD_POINTS_PER_REQUEST + 1` points are billed on the static ledger's `.host` line (`0` on `hy4flash`, `dsv41`, `step5`).

<a id="bill-net"></a>
### Request bill net, phases, and regrow

- **Cooler vs MLX net (`policy.billUplift16ths`, `billMargin`)**:
  - Static-bill Cooler loads (`ledgerArch`) price requests via `RequestTerms.at(reach)` (no per-request uplift or forward estimator; Metal overhead lives once on the load's `.margin` line).
  - Off-ledger Cooler loads (`mistral5`, or non-ledger Cooler tests) use `uplift_16ths = 16` (no percentage uplift) plus `BILL_MARGIN_BYTES` (`256 MiB`) once.
  - Legacy MLX loads use `uplift_16ths = 20` (25% net), dropping to `16` for Qwen Flash-Next up to `MEASURED_NET_MAX_TOKENS = 86,016` tokens.
- **Two-phase max (`legacy_mlx.requestPhases`)**: an off-ledger request bills `max(prefill_phase, decode_phase)` rather than their sum. Cooler requests reserve their final row upfront (`decodeRegrowBytes = 0`), billing `commitTrimBytes` only when RAM prefix retention shrinks buffers on commit; MLX requests bill single-buffer synchronized `decodeRegrowBytes` (and `ringCompactionBytes` on MiMo's sliding rings).

<a id="bill-checkpoints"></a>
### Checkpoints in the bill

`policy.launchCheckpointStride` gates every checkpoint term (`0` when both RAM and SSD prefix tiers are off):

| Storage mode | Qwen4 held states / request | GLM5 held states / request |
|---|---:|---:|
| SSD tier up (with or without RAM tier; default) | `3` (write-through releases older states via `DiskTier.settleCheckpoints`) | `2` (`glm5_prefix.checkpoint_ram_held`, including media turns) |
| RAM tier only (no SSD tier) | up to `--ssm-checkpoint-max` | up to prefill capture peak (up to 9) |
| Both tiers off | `0` | `0` |

## The ledger: a load on the static bill

Applies whenever `static_bill.onLedger(config, warms)` is true (`warms and bills_ledger.ledgerArch(config)` — currently `hy4flash`, `dsv41` Cooler, `qwen4` STQ/BF16 Cooler, and `step5`). Offline tools (`sushi kld`, `sushi memory-bill`, single-prompt runs) do not open a serving ledger.

### Open, chunk, and seal (`src/billing/static_bill.zig`, `src/model_load/cooler_lifecycle.zig`)

1. **`static_bill.open(config, before)`**: trims temporary load-time Cooler pool buffers, reads `room = budgetFor(before) = ceilingNowStatic().planning() -| othersBytes(before)` (where `othersBytes` subtracts other models' `promisedActive`, MLX cache, surviving pre-load engine free pool, and active `transfer_bytes`), clamps `B = budgetWithin(room, config)` (`--memory-budget-gb`), records `open_mount_room` and `open_sole_arena`, and returns `B -| heldSince -| billMarginBytes -| heldPointsBill`.
2. **Pre-plan gate & D97 probes**: `refuseStaticChunkBeforePlans` fails fast if zero-arena `b.min` cannot fit; `planRecord` loads cached `.plan.bin` or runs dry probes; `fixStaticPrefillChunk` chooses the chunk and sets `Ledger.terms`; `planLoad` mounts `ArenaHost` before warmup.
3. **`static_bill.seal(config, before, arena)`**:
   - Commits all 8 `ModelBill` lines (`weights`, `slots`, `kv_slab`, `static`, `pipelines`, `arena`, `host`, `margin`) atomically via `bill.reserveOn(l)` or refuses with `ModelBillPastBudget`.
   - `margin` comes from `machine.billMarginBytes()` (S6: `128 MiB` on `applegpu_g17d`/`applegpu_g17s` with `> 32 GiB` RAM; `256 MiB` on `<= 32 GiB` or unmeasured GPUs).
   - Computes closed-form `Ledger.context = ledger.contextFor(room, terms, window)` (`ledgerAutoWindow` for auto; `ledgerWindow` up to `contextCap` when manual/pinned asks above `serve_defaults.context`). If warm `static` + `pipelines` push a fixed context over budget, refuses with `ContextDoesNotFit` and searches `chunkHoldingContext` to suggest `--prefill-chunk-max <rung>`.
   - Fixes the non-cedable seal floor `sealFloorBytes = min(B, model_bill + max(1, max_concurrent) * terms.at(served_ctx) + vision_headroom)` (where `vision_headroom = arch_media.largestImageEncodeBytes` if `keeps_tower`) and publishes `B` globally via `l.holdWhole`.

### Request admission & completion

- **KV width lock (`static_bill.kvRefusal`, D103)**: a ledger load serves only its loaded `--kv-quant` width; requests asking another width are refused by name.
- **`Reservation`**: `{ reach = terms.at(prompt + max_tokens), projection (ablation workspace if active), encode = arch_media.mediaBill(...), media = decoded f32 pixel bytes }`. `.state` reserves `reach + encode + projection`; `.media` reserves `media`.
- **Single decision rule (`ledger.decide`)**:
  - `committed + need <= B` -> `.admit`.
  - Fits after freeing `.parked` -> `.release_parked` (evicts arch parked seats / excess reserve, then RAM prefix-cache entries LRU-first with the waiting prompt last, protecting `protect_ids` held by live slots).
  - Fits after freeing `.parked + .state + .media` while `.state > 0` -> `.wait` (scheduler holds pending via `holdBillProtecting`).
  - Otherwise -> `.refuse` (connection-thread `static_bill.check` returns 400 naming `roomAfter(.running)`, maximum fitting context, and `fitting_max_tokens`).
- **Inference-thread admission (`admitProtecting`)**: syncs `.parked`, evaluates `decide`, runs `releaseParked` + `postReleaseRefusal` if needed, reserves atomically (`reserveMany`), and checks `ledger.freeRamBelowNeed(free_ram, total)` as an **advisory warning only** (never refuses an in-budget request, since macOS compresses/swaps idle apps). Static-ledger loads never run the legacy evict-to-admit pass or unload other models during request admission.
- **Request end (`requestEnded`)**: after `scheduler.releaseRequestState` frees GPU state and trims Cooler's pool (`restCap = 0`), `requestEnded` atomically drops `.state` + `.media` and updates `.parked` in one `Ledger.replaceLine` step, logging an error if parked bytes exceed `r.state() + previous_parked`.

### Multi-model residency & donor ceding (`src/billing/residency.zig`, `cooler_lifecycle.zig`)

- Every `.ready` ledger model exposes an atomic seqlock `Ledger.cedeSnapshot()` (`budget`, `floor`, `post_cede_limit`, `cedable_now`, `cedable_after_parked`, `post_cede_unseen`).
- **Eviction planning (`residency.planLoad`)**:
  - Explicit `--max-resident-mem` (`mem_cap_binds_alone = true`): `total_projected <= max_resident_mem` binds all models (including a sole model).
  - Auto 80% working-set cap (`mem_cap_binds_alone = false`): enforces both `non_ledger_projected <= max_resident_mem` and `total_projected <= max(max_resident_mem, static_ceiling_bytes)`, allowing ledger pairs to co-reside past 80% up to the planning ceiling while evicting idle LRU models cleanly when overflowing (and allowing a sole model to proceed to preflight once all others are evicted).
- **Two-pass donor ceding (`residency.planDonorCede`, `static_bill.cedeFromDonor`)**: when a new load needs room that surviving ledger donors can supply above their seal floors:
  1. **Pass 1**: cedes idle headroom (`cedable_now`) across ranked donors (largest `cedable_after_parked`, largest `cedable_now`, LRU) without touching parked state.
  2. **Pass 2**: flushes donor parked prefix state above floor (`releaseParked` + `syncParked`) and cedes the remainder atomically under the seqlock (`Ledger.cede`, preserving `context >= served_context`).
  3. All ceded `(ledger, bytes)` pairs are recorded in `LoadTransaction` so any load failure restores them atomically (`restoreCeded()`).
- `GET /v1/models/load-preview` uses the same `residency.zig` helpers (`planLoad`, `previewCedeShortfall`, `planDonorCede`) for read-only dry-run previews; `scanIdleEvictable` drives idle eviction sweeps.

### Vision and video media billing

- **Requantized towers billed as held**: Qwen (`qwen_vision.quantGroupAtLoad`) and DeepSeek-V4.1 (`dsv41_vision.quantizedBytes`) requantize eligible tower weights to affine 8-bit at load; both live preflight and offline `sushi memory-bill` bill the held quantized size (`0` under `--no-vision`).
- **Linear temporal-group video billing**: `forwardVideo` encodes and evaluates one temporal group at a time, so video encode bills grow linearly with group count (one group's scratch + all pixels + accumulated output rows), not quadratically.
- On static-bill loads, vision encode scratch lives in the wide D97 arena (probed when `keeps_tower` is set), while per-request output rows (`Media`) bill on `.state` and decoded f32 pixels bill on `.media`.

<a id="transient-cap-billed-for-deepseek-v41"></a>
## Transient cap (legacy `--ds41-mlx-engine` / off-ledger DeepSeek-V4.1)

Only on legacy `--ds41-mlx-engine` (`ds41_cooler: false`) or off-ledger (`static_ledger == null`) DeepSeek-V4.1 loads: `dsv41_borrow` installs an MLX transient memory cap (`active - imported + phase_bill + decode_pool`, lifting at request end), turning an overrun into a named 503 `TransientCapExceeded` (`SUSHI_TRANSIENT_PEAK=1` logs per-phase peaks). Default Cooler DeepSeek-V4.1 runs on D97 static arenas without MLX transient caps or MLX's 1 GiB decode pool.

## Observing memory

- **`/props`**: reports `memory.active_bytes`, `memory.peak_bytes`, `memory.cache_bytes`, `memory.process_active_bytes`, `memory.process_peak_bytes`, `memory.process_metal_bytes`, and `memory.ledger` (`{ lines: { weights, slots, kv_slab, static, pipelines, arena, margin, state, parked, host, media }, budget, committed }` on static-ledger loads, where `active_bytes`/`peak_bytes` reflect ledger committed/peak while `process_*` keep process-wide readings).
- **Offline inspection**: `sushi memory-bill <pack> [--json]` prints full pre-load weight splits, arena source (`cached_plan_envelope` / `analytical_preload_bound` / `mlx_transient_reserve`), S6 margin source, context, KV-offload spill, and fit/refusal details (`tests/test_memory_bill.sh`).

### GPU memory readers

All runtime GPU memory reads go through `src/gpu_mem.zig` (raw `mlx_get_*_memory` is reserved for MLX-only transient caps and MLX allocator tests):

- **`gpu_mem.engineHeld()`**: returns `{ pool, mapped, arena, free, aliased }` from Cooler's atomics (`total() = pool + mapped + arena`; `aliased` tracks `MTLBuffer.allocatedSize()` of live `wrapMappedAliased` buffers over already-counted backing pages and is excluded from `total()` so `Before.pipelinesSince` subtracts Metal's double-count).
- **`gpu_mem.activeBytes()`**: `mlx_get_active_memory + engineHeld().total()`.
- **`gpu_mem.cacheBytes()`**: `mlx_get_cache_memory + engineHeld().free`.
- **`gpu_mem.peakBytes()`**: `mlx_get_peak_memory + poolHeldPeak(.process) + mappedTotal + arenaTotal`.
- **`gpu_mem.metalAllocatedBytes()` / `metalAllocated()`**: reads `MTLDevice.currentAllocatedSize` safely from connection threads (e.g. `/props`) without waking MLX or Cooler's command queue.
- **`machine.promisedActive(active, reader)`** (enforced by `scripts/lint/promise_active.zig`): `active + lentBytes() + ledger.unseenBeside(reader.static_ledger)`. Counts lent off-ledger decoder pools and every other sealed ledger's full budget `B` (clamping active request GPU allocations via `Ledger.live_seen` so live state is never double-counted).
