# Engine: memory, admission and context sizing

How the engine decides what fits on a unified-memory Mac: the GPU ceiling, load-time preflight, auto-context,
prefill chunk width, the admission line for a long prompt, and why under-billing is fatal. Read this before touching
any `*Bytes` bill, `Scheduler.init`, the preflight, or the admission path.

Index: [CLAUDE.md](../CLAUDE.md#docs-index). Related: [engine-kv-cache](engine-kv-cache.md),
[qwen4-qsa-long-context](qwen4-qsa-long-context.md#admission-and-load-time-bills),
[engine-prefix-cache](engine-prefix-cache.md#budget), [engine-expert-streaming](engine-expert-streaming.md#budget),
[mimo2-arch](mimo2-arch.md#bills-the-bill-follows-the-storage-in-the-same-commit).

## Where the bills live

Every Cooler load on `hy4flash`, `dsv41`, and `qwen4` STQ/BF16 serves on **Sushi Cooler's exact static ledger** (`src/static_bill.zig`, `src/ledger.zig`, `src/bills_ledger.zig` `ledgerArch`; see [The ledger](#the-ledger-a-load-on-the-static-bill)) paired with unified D97 measured arenas (`src/tensor/plan/`). Dynamic MLX pool formulas (`glm5`, `mimo2`, and MLX-side opt-outs or gaps via `--qwen-mlx-engine`, `--ds41-mlx-engine`, affine/MXFP4 Qwen, or Qwen DFlash2 `--drafter`, until MLX is cut off in 2.0) are isolated in `src/bills_mlx.zig` so Sushi 2.0 can drop them cleanly without touching the static-bill ledger planner (`src/bills_ledger.zig`) or shared policy (`src/bills_policy.zig`).

The billing subsystem forms a strict acyclic DAG locked by `scripts/lint/bills_leaf_import.zig` (which also forbids live Cooler modules from importing `bills_mlx.zig` and forbids forwarder shims in `bills.zig`), with all seven leaf modules and the top coordinator running in `zig build test-host` (zero MLX link):
- Rank 0 — `src/bills_machine.zig`: machine limits, wired ceiling, GPU floor, `Ceiling`, `FitReadings`, cadence, per-GPU `billMarginBytes()`, available bytes, and settle waits.
- Rank 1 — `src/bills_refusal.zig`: `Mem`, user-wire warning, load refusal and budget-below formatters.
- Rank 2 — `src/bills_policy.zig`: hot-cache, SSD-first, auto-context pure math, launch settings (`defaultKvBits`, `diskAsk`, `heldPoints*`), per-token geometry (`sessionBytesPerToken`, `slotRingBytes`), shared Cooler/cache/regrow/headroom helpers (`BILL_MARGIN_BYTES`, `WarmPrefix`, `CacheStorage`, `Headroom`, `pooledCacheBytes`, `lastRegrowBytes`, `speculativeRowsPastEnd`), and load-sizing helpers (`billedFillPeakBytes`, `loadStagingBytes`, `gateEstimateBytes`, `residentWeightBytes`, `rerankCoarseBill`).
- Rank 3 — `src/bills_ledger.zig`: static-bill ledger sizing, chunk/stride/rung planner, and checkpoint billing (`ledgerArch`, `ledgerTermsAt`, `ledgerRequestBeforeLoad`, `ledgerWarmRequestBill`, `ledgerAutoWindow`, `ledgerWindow`, `ledgerContext`, `prefillChunkBounds`, `chunkBoundsOf`, `chooseLedgerPrefillChunk`, `chunkHoldingContext`, `planReach`, `recordReach`, `walkStride`, `requestForwardRows`, `widestServedRung`, `retainedSsmCheckpointBytes`, `ledgerBesideLoadBytesFor`, `ledgerDesiredBudgetFor`) with zero `bills_mlx.zig` dependency.
- Rank 4 — `src/bills_mlx.zig`: isolated legacy dynamic / off-ledger MLX bill estimator (`prefillMemoryNeeded`, `requestPhases`, `prefillTransientReserve*`, `prefillNeededAtChunk`, `contextNeed`/`maxSushiContext*`, `warmChunkPeakBytes`/`loadRequirementBytes`).
- Rank 5 — `src/bills_fixtures_test.zig`: served shape configs and shared bill pin test helpers.
- Rank 6 — `src/streaming_budget.zig`: streaming budget parsers, conflict/deprecation rules, fit checks, RAM-tier defaults, and pure total-memory budget solver (zero `bills.zig` import).
- Top — `src/bills.zig`: lean admission, refusal, warm-chunk (`warmRequestBill`, `resolveWarmChunk`), and load-preflight orchestration surface (`AdmissionBill`, `prefillAdmissionBill`, `prefixCacheMemForLoad`, `fixStaticPrefillChunk`, `pinAutoContext`, refusal formatters) with zero forwarder shims.

`gpu_mem.zig` holds the live GPU readers, so a host test that would read the device panics instead of guessing. An arch's own terms are in `src/<arch>/<arch>_bill.zig` or `hy4_ledger.zig` ([engine-arch-seam](engine-arch-seam.md)). `--log-level debug` prints every term of the bill it last computed (`[bill] prefill seq=… fwd=… envelope=… gross=…`, from `bills_mlx.prefillMemoryNeeded`, or `[ledger] model bill …` on static-ledger loads): read a bill's composition off a live boot instead of re-deriving it, the way [qwen4-perf](qwen4-perf.md#m1-max-64-gb-what-a-long-context-tool-calls-prefill-actually-costs-2026-11-20) did. Process globals live in `server_state.zig`; `requestBillsMtpHead` lives in `request_admission.zig`. The `bill pin:` tests hold every bill function's output on the committed fixture configs of all served packs: a bill change moves a pin, on purpose.

## Metal OOM

- **Metal OOM is UNCATCHABLE and Metal at the working-set edge returns ZEROS before it aborts**: all-zero logits from
  healthy inputs = MEMORY symptom.
- `currentGpuMemoryCeiling` must see EXTERNAL pressure; under-billing is a Metal OOM, so a bill goes down only where
  the bytes are gone.
- `--wired-margin-gib` (default 0 = auto: plans to the limit less the measured GPU floor and its 512 MiB slack; integers 0..32) is optional extra headroom kept unplanned under a raised `iogpu.wired_limit_mb`.
  `server.wired_margin_gib` (Settings > GPU memory, same range) saves it; the flag outranks it. Every reader asks
  `server_state.wiredMarginBytes()` as it plans, never a boot copy, so a save reaches the next request and the next load.
  It binds only under a declared GPU limit; with none set it only moves the default SSD budget, and the Settings row says so.
- Every message or doc that tells a user to raise `iogpu.wired_limit_mb` raises `vm.global_user_wire_limit` and
  `vm.user_wire_limit` with it, to the same amount in bytes (N MiB, `bills_machine.wireLimitsCommand`): the lower cap binds silently.
- The RAM default's room under the user-wire cap holds what stands beside the weights, as its room under the ceiling
  does (`streaming_budget.limitsDefault`: `user_wire` less its margin less `beside`).
- **A load whose owned bytes plus 1 GiB pass the lower of `vm.global_user_wire_limit` and `vm.user_wire_limit` logs one
  `[mem] warning:` with the `sudo sysctl` fix** (`userWireWarning`, read once after the load): the macOS user-wire cap
  is independent of `iogpu.wired_limit_mb` and default memsize less `vm.global_no_user_wire_amount` (116.82 GB here).
  Owned bytes are `ownedBytesTotal` (weight regions plus expert slabs); the 1 GiB is the MLX decode pool, the one ledger
  term outside them. Warning only. The suggested value is the need or the declared wired limit, rounded up to a GB,
  at most RAM less 12 GB; when even that is short the line says to shrink the pack or `--memory-budget-gb`.
  Measured slowdown past it: [dsv41-memory](dsv41-memory.md).
- **A command buffer fails (`kIOGPUCommandBufferCallbackErrorOutOfMemory`) once MLX's peak passes the wired limit less
  the GPU memory MLX does not own** (#61). The limit counts AGX "In use system memory", which is system-wide: other
  processes' Metal allocations (WindowServer, every app with a layer) count against it. Measured on an M1 Max 32 GB,
  `iogpu.wired_limit_mb=30000` (31.46 GB), Qwen3.8-Flash-Next Ternary, kv8, `--no-mtp`, sushi 1.2.4, 8k-35k prompts,
  30+ cold prefills: a 0.62 GB floor idle, MLX peaks of 30.57 GB and below passed, 30.85 GB and above failed.
  - **Non-MLX GPU floor**: under a declared limit the ceiling is the limit less the larger of `--wired-margin-gib` and
    floor + 512 MiB slack (`wiredUnplannedBytes`). The floor is read once, at startup, before MLX holds a model
    (`measureGpuFloor`), and again at a load with no model resident, lowered only (`refreshIdleGpuFloor`): other
    processes may have released their GPU memory since. Right after a load it read 0 and 407 MB (weights still being
    wired), and after an unload it lags high while freed pages unwire, so a reading never raises it.
  - Above the floor the counter is elastic: 1-op/1-MB command buffers drove it to the limit itself, with 1.85 GB of
    non-MLX share, and the prefill passed.
  - Other processes' memory is not the trigger here. A ballast of 1-4 GB touched incompressible RAM was swapped out
    and the prefill passed at the same speed. With the model resident, `mlock` of even 0.5 GB was refused (EAGAIN).
- **The bill counts MLX's command-buffer size** (`cadenceInflightBytes`, in `prefillNeededAtChunk` and
  `prefillTransientReserveAtKv`). MLX keeps each op's inputs alive until its command buffer completes, up to 10 in
  flight, and commits a buffer once its distinct inputs pass `MLX_MAX_MB_PER_BUFFER`. The prefill terms were fitted
  at 50 MB, MLX's Max/Ultra default, so the term is (MB per buffer - 50) MiB x 9/8 and 0 at the default.
  - Measured, same box: 1000 MB lifted MLX's prefill peak by 1.11 / 1.12 / 1.03 GB at 8k / 19k / 35k. 1000 ops at
    50 MB moved nothing.
  - At 1000/1000, 19k and the 35k edge failed inside admission, 3/3 and 2/2; the default passed at every length.
  - Startup logs the cadence MLX resolved from its arch table or the env: `[mem] MLX command buffers: 50 ops / 50 MB
    (default, applegpu_g13s); prefill bill +0 MB in flight`.
- The box: M5 Max 128 GB; the default wired limit admits about 120 GB; a resident MiMo EXL3 pack is over 90 GB, so two
  heavy GPU jobs at once risk an OOM for both (and concurrent conversions have died together in a GPU reset).

## Load-time preflight

- The preflight's available figure is free RAM CAPPED at Metal's working-set limit (`effectiveAvailableBytes`): a
  lowered `iogpu.wired_limit_mb` binds below free RAM, and a load past it failed warmup, then every request.
- **`status.getAvailableMemBytes` sums reclaimable pages plus a 70% compressor credit under normal macOS VM pressure, never total minus used**: `base` is free (less speculative), file-backed, and purgeable pages capped by `outside = total - (wired + compressor)` (Mach's classes overlap — a resident model's wired pages sit in `wired` and `internal`, so subtracting `wired + compressor + internal` double-charged them). Under normal VM pressure (`kern.memorystatus_vm_pressure_level == 1`), macOS's VM compressor (~2.5–3×) reclaims unwired anonymous app memory (`outside - reclaimable`), so we credit 70% of it up to `outside - os_reserve` (`clamp(total / 16, 2 GiB, 6 GiB)`), floored at `base` (zero loss on clean boxes); under Warning/Critical pressure it falls back to strict `base` (`computeAvailableBytes` tests carry the live counters).
- **The auto-context sizer bills the cache reserve at most half the room** (`ctxCacheShare`: the context is the primary claimant), and `safeContextForBudget` floors any fit under 1024 tokens at 1024; a Flash-Next or DeepSeek bill-derived context is advertised as the bill admits it, with no floor.
- **The file-backed share is grantable slowly, not at once.**
  - **Slow climb, clean:** MiMo's BF16 KV filled to 550K with no swap while the file cache drained to 3 GiB.
  - **Fast large load, swap:** a 24 GB streamed load beside an idle resident GLM read 32 GiB available, then swapped
    17 GB as macOS compressed the idle model.
  - Both runs: `e8c9c47e`, 2026-10-11.
  - Kept as is: under a declared `iogpu.wired_limit_mb` the wired-limit floor, not this figure, sets the request ceiling.
- **Under a declared `iogpu.wired_limit_mb` the ceiling IS the limit less `--wired-margin-gib`** (`gpuCeilingWithWiredFloor`),
  however much RAM is free. It was the larger of that and the free-RAM term, whose working set is the limit itself: a
  streamed load on a quiet 32 GB box saw 27,936 MiB of ceiling where its requests saw 26,976, and proved an 86k context
  each request then refused.
- **A load's served warm forwards at the widest width a served request takes** (`widestServedRung`, shared with the
  load line): the model's `--prefill-chunk-max` (its start width by default: DeepSeek's 8192), never a global default. The warm took the
  generic 8192 on DeepSeek, a width no DeepSeek request forwards at, and at `--ssd-budget-gb 108` it reset the Mac.
- **Every runtime ceiling is the wired limit alone, as on 1.6.0** (`currentGpuMemoryCeiling`, #110): under a declared
  `iogpu.wired_limit_mb` the limit less the unplanned margin, whatever free RAM other apps leave; with none declared,
  Metal's working set capped at the footprint plus free RAM (`physicalMemoryCeiling`, the #64 guard: no user contract
  there to respect). Admission, the prefill chunk's width, the served warm, an image encode, DeepSeek's borrow, the
  auto-context pin and the advertised context read it. The cost:
  GPU memory grows into other apps' pages and relies on macOS compressing or swapping them, so the declared limit and
  `--wired-margin-gib` are the user's contract for the room other apps keep. A live free-RAM bound (1.7.0-1.7.1) refused a
  64 GB M2 Ultra's 60k-token request with 2.5 GB "available" under a 55,296 MB ceiling; it also caught r-65, DeepSeek at
  `--ssd-budget-gb 108` on a 128 GB M5 with apps open, which after the revert only the declared limit protects.
- **One `bills_machine.Ceiling` per reading, the same for every load and arch** (owner ruling): `ceilingNow` reads the declared
  limit, the RAM, `--wired-margin-gib`, the GPU floor and the working set once, and a load's checks (`FitReadings`
  carries it; `defaultBudgetLimits`, every refusal and warm text) read that value. It is the only public source of
  them: their raw readers are private to it and the `ceiling-raw-read` lint flags any other read; `runtime()` is what live checks read, `planning()` (the floor, else the working set, never free RAM) what
  the load-time hot-cache budget and the SSD-first allowance plan against, so a `--prefix-cache-mem` never plans away the
  margin. Any nonzero `iogpu.wired_limit_mb` declares, at or under macOS's default 75% of RAM too: that rule read a
  lowered limit as none and admitted on free RAM. A Ceiling whose floor is 0 (the margin or the GPU floor at or past the
  limit, or the RAM a limit past it binds at) is refused at launch by name (`wiredMarginRefusal`); it booted and
  refused every load. A limit past the RAM binds at the RAM, and a refusal says so.
- A test that compares two live readings pins the free-RAM one (`status.available_mem_override`): other processes move
  the reclaimable pages between two reads, so equal formulas read unequal figures whenever free RAM binds.
  The pool MLX and the engine hold (`gpu_mem.cache_bytes_override`) is pinned too: a freed buffer reaches it when its command
  buffer completes, which adds to the room admission reads (`bills_live_test`'s `Machine` pins both).
- **One live headroom, one first width.** `bills.prefillHeadroomNow` (pure `liveHeadroomFrom`) is the ceiling less
  the active and staged bytes and what the arch parks (`parkedBytes`: DeepSeek's decode pool and the engine's free
  buffers); the chunk-width hook, the widen re-check, the served warm, an image encode and DeepSeek's borrow read it,
  and admission reads it plus only the parked bytes its bill holds itself (`admissionAvailableFor`, the arch's
  `billedParkedBytes`: DeepSeek's decode pool on MLX; none on Sushi Cooler, whose bill holds no pool term, so adding it
  back admitted an explicit `--prefill-chunk 512` prompt its last merged 1,003-row forward was then refused) and the
  engine's free buffers its forwards reuse (`reusable`, at `bound`, as each forward reads them). It is one
  value, `bills.Headroom` (`headroomFrom`, `headroomNow`): the live part, and the engine's free buffers DeepSeek parks,
  which a forward or an encode under its own cap reuses (`reusable`, up to its need: `forNeed`, compared at `bound`);
  the borrow, its read-back, an image encode, the warm and the chunk width read it. An encode read the live part alone
  and was refused at a size a forward ran at (free 2,427 MB: encode 7,812 MB, forward 10,240 MB, bill 8,836 MB). A
  DeepSeek chunk is priced as the forward it becomes (`chunkTransientAt`, at the position it ends), as the borrow
  prices it. **One rule for the forward a chunk becomes**: the loop's own cut (`prefill_plan.nextChunkEnd`, which
  absorbs a tail under `tailMergeMaxFor`), walked by `ForwardWalk`. A request's bill prices the widest forward any
  prompt of its unrestored length runs (`widestForward`, `bills.requestForwardRows`: every forward-width term, GLM's
  transient and DeepSeek's chunk cap), so it grows with the prompt and a context search admits every split; this
  prompt's own widest made the bill dip where a tail stops merging. The warm walks its exact forwards, and the
  chunk-width hook prices a candidate at the loop's end as the forward it runs there (`adaptiveForwardRows`,
  `AdaptiveWidthState.loop_end`). The reservation keeps the chunk. Priced at the chunk, a 1,024-token prompt at
  `--prefill-chunk 512` ran one 1,023-row forward 190 MB over its bill on the cut fixture on MLX. Each once priced its own way, and a 4k DeepSeek prompt admitted at one
  width was refused by the borrow at another. A cache that reserves (Qwen, MiMo) runs its first chunk at the width
  admission billed (`firstChunkWidth`): the reservation grows inside that chunk, out of the hook's sight, and a cold
  start at the widest held up to ~2 GB past the bill. DeepSeek and GLM grow row by row and keep the wide start, which
  the hook checks at the first position. The hook widens at the earliest at the third chunk, after
  `PREFILL_WIDEN_PROBES` (2) supporting probes.
- **A warm is billed as it runs**: every Cooler load's `warmNeedBytes` holds the warm's request bill, and a DSpark or DFly2
  warm is billed and keyed with drafting on.
- **A load's preflight proves its served warm** (`warmNeedBytes`, read by the resident and the streamed requirement and
  the cold-load gate): a resident Cooler load bills the larger of its warmup and that need beside its weights (a Flash-Next
  27.4 GB load admitted at its edge failed its warm).
  `streamedLoadRequirementBytes` adds the warm's dearest forward at the
  narrowest chunk with no pool lent (`warmFloorChunkBytes`, `warmChunkPeakBytes`: the warm's longest prompt walked as
  its prefill runs it, its merged tail and checkpoint stride included; Qwen's 2,348-token warm at 512 rows ends in an
  811-row forward at 1,536, dearer than the first chunk; the warm picks its width by the same function), and the fit bills the larger of that chunk and a request
  under the ceiling; a refusal names the ssd budget that fits. Without it a 32 GB Mac read every weight, then failed
  `WarmChunkDoesNotFit`.
- **Owner rule: under a declared `iogpu.wired_limit_mb`, if the free RAM is under the limit, every load's preflight uses the free RAM at that instant**, an MLX load's too (`FitReadings.preflightAvailable`, one reading for every engine, the BF16 DFlash2 fallback and the RAM default's at-load reader included: an MLX load once read free RAM under the working set alone, which tracks the sysctl, so it planned the whole limit and none of the active buffers beside it) (`sushiAvailable`: the lesser of the limit's floor, less `--wired-margin-gib` or the GPU floor and the resident buffers, and the free RAM `effectiveAvailableBytes` reads, the streamed preflight's reading; still under the working set). The `[preflight]` line names the bound in words, and its figures as terms that add up to the need: the weights, a streamed load's expert cache, the warmup and context (`bills_refusal.preflightLine`). A refusal (`loadMemoryRefusalText`) is one text for the log, the 503 body (`error.message`, which the web UI and Sushibar show whole) and the Models page. It gives a headline, then the need, the bound in words and the shortfall, then that bound's actions, most effective first: for free RAM, quit apps or unload a model (the retry re-reads free RAM); for the GPU limit, the `iogpu.wired_limit_mb` value that holds the load beside what is loaded and the unplanned margin, as the full command Settings builds (`wireLimitsCommand`, the GPU limit and both user wire limits; not offered past RAM less 12 GB). After those come the `--ctx-size` or `--ssd-budget-gb` that fits and a smaller pack. `--skip-mem-preflight` comes last. The `--ssd-budget-gb` that fits is the load's own planner's (`streamedBudgetThatFits` searches the planner, which rounds the cache to whole slots and refuses a budget below its fixed terms and two slots), never a GiB-for-GiB shrink. Every ssd budget a load refusal names (the fit's, the preflight's, a resident load's streaming offer) comes from one planner, `model_load/streaming.LoadPlanner`: it is named only when every check the load runs, in its order (the budget and the fit, then the preflight), admits its plan on the readings that refused (`bills_machine.FitReadings`, which the preflight reads too). The RAM default a load picks is held to the same planner on the readings at the load (`ramDefaultAtLoad`). The floor alone passed a load on a box whose RAM other apps held, which then failed its warm; free RAM above the floor still never raises it (a load whose every request would be refused, a 1-token context).
- A streamed load's two fit checks (the ssd budget with its planned KV against the GPU limit as a whole, and the cache with what serving needs beside it under the ceiling: `streaming_budget.expertCacheRefusal`) refuse in the same text (`LoadMemoryRefusal`, `check` `.budget`/`.fit`: no free-RAM action where RAM is not the bound, no `--skip-mem-preflight`, which does not skip them), naming the ssd budget those checks admit on the same readings; every sysctl a refusal or warning suggests comes from `wiredLimitMbThatFits`, never past RAM less 12 GB. The limit it names holds what the refusing check keeps beside the load: the unplanned margin for the budget, the active buffers and that margin for the fit (`LoadMemoryRefusal.wired_beside`, which has no default).
- A request refused on the connection thread on a bill that is not a Sushi pack's (`memoryRefusalMessage`) names the max_tokens its own bill admits (`fittingMaxTokensBy` over `prefillAdmissionBill`), or says the prompt alone does not fit.
- `--memory-budget-gb` on a load on the ledger leaves room for what that load commits beside its weights and is known
  before it loads (`bills.ledgerBesideLoadBytes`: the bill's margin, fixed held-restore-points host line, and the arena's lower bound, the narrowest chunk's
  forward — raised by `--prefill-chunk-min` when wider prefill chunks are preferred over extra cached experts, and floored on Hy4-Flash by `hy4_ledger.visionEncodeArenaFloor` when `keeps_tower` is set because D97 sizes the shared wide arena to `wide_need.max(p.encode)`; `TotalMemoryBreakdown.cooler_bytes`) plus `max(1, max_concurrent)` concurrent requests at the candidate slot count's resolved concurrency (`bills_mlx.expertStreamingPlannedKvBytes` / `expertStreamingServingBytes`, resolved via `applyStreamingPlan` -> `resolveConcurrency` so concurrency is reserved before filling remaining budget with expert cache slots). The Stage-1 registry cold-load eviction gate (`streaming_budget.resolveStreamedColdLoadGate`) reads `ev.breakdown.total_need_bytes` directly under `.total_memory` and applies the streaming plan to a config copy plus `bills.ledgerBesideLoadBytes` under `.weights_only` / RAM-default so Stage 1 never under-evicts relative to Stage 2. The pool's kept buffers and the pipelines are measured only by the
  load: the ledger, opened at the same budget, refuses a load whose measured bill is past it (`ModelBillPastBudget`).
- A `--memory-budget-gb` below what a streamed pack needs (weights + streaming scratch + 2-slot cache floor + serving/KV/arena) is refused naming the exact minimum `--memory-budget-gb <X.Y>` (rounded up to 0.1 GiB) and its component breakdown (`streaming_budget.solveMemoryBudgetForPack`, `bills_refusal.memoryBudgetBelowText`). Legacy `--ssd-budget-gb` below what a streamed pack holds beside two cache slots per layer (`SsdBudgetBelowResident`) is refused naming the smallest whole-GiB budget (`bills_refusal.smallestBudgetGb`, `ssdBudgetBelowText`).
- A RAM default the GPU memory limit leaves no room for (0 GiB) is that same refusal, never a 500 `ExpertCacheTooSmall`,
  on the registry gate and the load alike (`model_load/streaming.ssdBudgetBelowRefusal`, one text naming where the budget came from).
- A 48 or 64 GB Mac (`RamTier.gb48`, `.gb64`, within 3% of its size) wants the pack's resident need as its default, as 192, 256, and 512 GB (`.gb192`, `.gb256`, `.gb512`) do: the limits then the preflight step it down to the largest streamed budget they admit (`ramDefaultBudgetForPlan` / `ramDefaultAtLoadForPlan`, evaluating `plannedRamDefaultBeside` per candidate so streamed step-downs honor `streamedRowsCap` and explicit `--ctx-size`), so a load with no budget flag serves whenever some budget fits; only a Mac in no tier (32, 36 GB) refuses with `ExpertStreamingRequired`.
- A memory refusal resets its entry to `.unloaded`, so every later request to the model runs its checks again and gets
  the whole refusal they write, re-read (server test "every request to a model whose load is refused for memory").
- Every refusal a client reads, a fixed one included (a mid-request memory refusal, an image encode that does not fit, a model not loaded, a shutdown), says what can help its own bound, actions one per line: a setting by its Settings label and its flag, a launch-only flag said to be one, never an internal term (the engine's cap, a patch block) as the action.
- A refusal that asks to change a setting names it as the user can reach it: its Settings label with the flag, or, when the launch flag set the value (it outranks the setting), a restart with the flag (`LoadMemoryRefusal.Knob.from_flag`); a flag with no setting (`--max-resident-mem`) is said to be a launch flag.
- A refusal offers no action its bound cannot reach: no free-RAM action when this Mac can never give the GPU what the load needs (`wiredLimitThatFits` null), and points to the options below only when it lists one. A resident load of a pack that can stream names the `--memory-budget-gb` the streamed planner fits on the same reading (`LoadMemoryRefusal.stream_fits_tenths`, with legacy `stream_fits_gb` fallback).
- The ssd budget is admitted against the ceiling the preflight and admission read: a declared `iogpu.wired_limit_mb`'s floor (less the unplanned margin), else Metal's working set; never the raw declared limit. A refusal offers a smaller pack only when the build lists a smaller one of the model (`packs.smallerPack`), none for a pack it does not list, and a streaming budget that fits first. A request's refusal and an ssd budget refusal offer one only when the load's stamp of that fact (`ModelConfig.smaller_pack`) says one exists; one built without it offers none, and a fixed text that cannot know the pack (`PREFILL_NOFIT_MSG`, the fixed load messages, the user-wire warning) offers none: a text never names an action the server has not checked.
- Every refusal text and its log line print memory through `bills_refusal.Mem` in one unit per text (`MemUnit.of` its largest figure: GB of 2^30 bytes with one decimal, whole MB under 1 GB): a need rounded up, what is available down, a shortfall as their printed difference.
- **A bound read as exhausted is 0 and refuses a load; only a figure never read (null) admits it**: `sushiAvailable`,
  `effectiveAvailableBytes`, `memInsufficientForLoad` and `settleAvailableBytes` carry `?u64`, so buffers past a
  declared floor or the working set are refused by name (the bound in words), never waved through as an unknown 0.
- A short reading waits for a just-freed process's memory (`settleAvailableBytes`) while it keeps rising, and gives up
  once it has not risen for `settle_stall_ms` (10 s: a teardown returns memory in bursts with flat stretches between) or
  at `settle_total_ms` (60 s), with one `[preflight] waited …` line naming what it read, the figure it waited for and for how long;
  that bound is the LOAD's (`SettleBudget`): a DeepSeek default budget's check (`ramDefaultFor`, which logs its own lines) and the
  preflight spend one 60 s between them. It waits only while
  free RAM is the bound: a reading a GPU limit binds (the working set, a declared wired limit) is refused at once. A read
  that fails during the wait ends it on the last figure read, which still refuses: a short figure is never dropped for an
  unread one. A shutdown ends it within one poll (`SettleEnd.shutdown`, asked through the reader) and the load is refused
  as the shutdown: a wait never holds the inference thread past the connection drain.
- Preflight refusals → `InsufficientMemory` → 503 + entry reset to `.unloaded`. A refusal quotes the number it
  COMPARED (`loadRequirementBytes`) and the flag that would admit (`--wired-margin-gib`, `--skip-mem-preflight`,
  `iogpu.wired_limit_mb`). The client-facing preflight message also names the Settings switch "Skip the memory check
  before loading", the twin of `--skip-mem-preflight` (`server.skip_mem_preflight`, read per load, flag > file > off).
- **One bill, `loadRequirementBytes`**: the weights the loader bills (enabled tensors only: MTP head, vision tower,
  DFlash2 assistant and its runtime cache) + the larger of the arch's measured warmup transient
  and the requested context's admission bill (the warmup ends before any request allocates). No proportional term,
  no flat headroom. The cold-load registry gates (`residentColdLoadBillBytes`, `glmColdLoadBillBytes`) call the same
  function, so gate and preflight read one number.
- **The warmup transient is measured per arch** (`loadWarmupBytes`, [Load warmup](#load-warmup)): Flash-Next 0.125 GiB
  plus 1.125 GiB while MTP is on, MiMo 0.25 GiB, GLM its fixed KDA state, pool rings and first 1024 latent rows plus
  0.375 GiB. A new arch or layout adds its own measured figure here, never a percentage of its weights.
- **Flash-Next with a DFlash2 drafter bills the drafter as it is resident and as it loads**: `assistantLoadBytes` reads the
  safetensors headers and bills what the 8-bit gs64 quantize step leaves (0.71 GiB for the shipped drafter, not its 1.12
  GiB of BF16 file bytes: the codebooks and norms stay dense) plus a load transient, the dense linears the weight map keeps
  until the load ends (0.89 GiB), which `loadWarmupBytes` adds through `dflash.load_transient_bytes` (stamped with the
  other drafter terms). Measured on the real drafter: resident 760.8 MB, peak over before 1712.4 MB; the formula is
  never under either, within 0.04%.
- **An arch's own `requestBill` restates every term of `bills.requestTerms` that is not zero for it**: the shared bill is
  a struct of named terms (`RequestTerms`), and the arch's bill test walks its fields over the arch's configs, so a new shared
  term that is nonzero for the arch fails there by name instead of being dropped (`hy4 bill: every term the shared request
  bill sums ...`).
- **A request bills the MTP head only when it runs MTP** (`requestBillsMtpHead`, the `requestSpecModes` verdict): a
  DFlash2 request never builds the head's cache, state or QSA ring. `enable_drafter:false` hands the request back to MTP
  and bills the head. The head weights and coarse lm_head stay billed at load for that hand-back. The load-time and
  auto-context bills (`mtpHeadDefaultOn`, `sessionBytesPerToken`) drop the head terms when Qwen's default round is DFlash2.
- **The cold-load gate stamps the drafter's request terms before reading the serving bill** (`coldServingBillBytes`), the
  same config the load preflight reads after `stampDflashRequestTerms`; unstamped, the gate missed the DFlash2 per-request
  term (0.48 GB at chunk 4096).
- Qwen drops disabled native MTP tensors before the transformer binds them. An auto context bills no context term: it
  is pinned after the load from what the weights leave. Their default KV remains affine 8-bit.
- An explicit launch or model-settings context is checked before loading resident Sushi Qwen and MiMo EXL3 packs.
  `loadServingBill` uses `prefillNeededAtChunk`, including KV, rings, recurrent/history state, MTP and prefill scratch.
  It prices an explicit prefill width at that width after the architecture's cap; otherwise it proves the per-request
  floor. A refusal reports the largest context that fits the same bill and available memory, capped at
  the model's context limit. Both price the context on the preflight's reading less the weights (`preflightServing`),
  never above what admission reads once loaded, so a named or admitted `--ctx-size` is admitted at that length. Existing active MLX buffers are subtracted from the GPU working-set limit before this
  check. Cold-load HTTP 503 responses retain the numeric maximum through the transient unloaded reset; retry and
  successful load clear it.
- Request-time memory refusals for these packs also report a maximum context using the request's actual KV width,
  effective chunk, MTP choice and warm-prefix credits. The connection-thread 400 and a later scheduler refusal
  are one text (`memoryContextRefusalMessage`: the bill, what is available, the max_tokens and the context that fit);
  generation error mapping consumes the slot's diagnostic on its connection thread so it cannot leak into another
  request.
- **A streamed load bills what it holds** (`streamedLoadRequirementBytes`): resident trunk, MTP and vision + the expert
  cache + the whole-layer fill union + the bounce buffers + the MLX pool's decode cap (DeepSeek, `ModelConfig.expertPoolBytes`, 1 GiB); `expertCacheFitForLoad` separately proves the
  planned KV against the wired limit. GLM allocates KV row by row per request, so its load bill carries no context
  term; request admission bills it.
- GLM evicts its hot cache to admit (`admissionEvictsHotCache`), and its context sizer reserves no cache. With the
  prefix cache on, the inference thread's bill adds the KDA checkpoints a prefill holds (up to 9 x 147,619,840 bytes,
  from the capture schedule the generator runs; 2 where SSD-only storage writes them through and frees their RAM
  copy, `WarmPrefix.released`), one assistant window and the RAM tier's row copy (the SSD writer's
  host bytes are not billed, below), and keeps fewer checkpoints where they do not fit, never refusing for them
  ([engine-prefix-cache](glm5-prefix-cache.md#glm)).
- `modelDiskBytes` bills the shards the INDEX names; an index that names NO shard on disk is STALE (every shard
  loads, one warning). Every size sum stats THROUGH symlinks (HF-cache models).
- Load-time bills run in the load on the inference thread; the preflight's run before `Scheduler.init` returns, so a refusal ends a `--model` boot before it serves ([qwen4-qsa-long-context](qwen4-qsa-long-context.md), [server-lifecycle](server-lifecycle.md#startup)).
- **The kernel unwires a freed Metal buffer asynchronously** (~0.5 s for 50 GB): an unload and an eviction-before-load
  wait until most of the freed bytes left the wired set (`waitForUnwire`, bounded at 3 s), or the next preflight reads
  them as taken (45 GB free where 95 GB was a moment later).
- **An MTP head rides the checkpoint's shards**: the bill adds nothing for it beyond the coarse rerank copy. That copy
  (`rerankCoarseBill`) is built at the load's serve step from an affine head, and on Sushi Cooler from the engine's
  pool, so there its three buffers are billed at their size classes (`tensor/pool_class.zig`): the Qwen STQ 2.75 cut's
  coarse head holds 283.1 MB in the pool at rest against the 278.1 MB of its packed bytes. It is the whole of that
  cut's pool at rest; the STQ 4bpw cut's trellis head builds none and rests at 1 MB.
- **A Flash-Next trellis trunk is billed as stored**: `residentWeightBytes` sums the shard headers, so a trellis
  projection's `trellis`, `suh` and `svh` replace the affine triple's bytes; stacked banks are held once (the stored
  ones leave the weight map). A trellis lm_head (`ResidentSplit.stq_head`) builds no coarse rerank copy, so that term
  leaves the Sushi bill; drafts read the head whole. A chunk past eight rows runs the sorted GEMM, whose prepared input
  and f32 inner sum are transients of the prefill peak: not yet measured against the prefill bill.
- A ready entry's `bytes_resident` (the registry's resident-memory gate, `/v1/models`) is the weights the preflight
  billed (`residentWeightBytes`): a boot `--model` entry has no discovery `bytes_on_disk`, so it measures the shards.
- **A resident Sushi Qwen or MiMo cold load reserves its load preflight's own requirement** (`residentColdLoadBillBytes`:
  exact enabled weights and the same full-context admission callback), rather than the 1.1x disk-size guess. The auto resident cap bounds co-residence only ([server-lifecycle](server-lifecycle.md)).

<a id="load-warmup"></a>
### Load warmup

The warmup term of `loadRequirementBytes` is the pre-request `/props` `peak_bytes` less the bytes the load bills, at the
worst setting measured for each arch. Binary: `165c2d59` plus the margin and auto-context changes (before this bill),
ReleaseFast, M5 Max 128 GB, `taskpolicy -a`, one `wired-margin` GPU lock per boot, one boot per row, 2026-10-08.

| arch, pack, settings | billed weights (GiB) | peak (GiB) | peak - billed (GiB) |
|---|---:|---:|---:|
| Flash-Next 2.6bpw, `--mtp` (vision billed, tower not yet resident) | 44.20 | 44.53 | 0.32 |
| Flash-Next 2.6bpw, `--mtp --no-vision` | 43.37 | 44.53 | 1.16 |
| Flash-Next 2.6bpw, `--no-mtp` | 43.08 | 42.36 | -0.72 |
| Flash-Next 4bpw, `--mtp` | 63.94 | 64.26 | 0.32 |
| MiMo 2.3bpw, `--mtp` | 89.65 | 89.88 | 0.23 |
| MiMo 2.3bpw, `--mtp --no-vision` | 88.30 | 88.52 | 0.22 |
| GLM 2.4bpw, DFlash2 + vision | 89.76 | 90.16 | 0.40 |
| GLM 2.4bpw, `--no-drafter --no-vision` | 88.58 | 88.98 | 0.40 |

The peak is the same with `--ctx-size 1248` and with an auto context (the KV allocates at the first request).
Flash-Next's transient is its MTP head load: peak less resident bytes is 1.11 GiB with MTP and 0.08 without. GLM's 0.40
is its KDA state, rings and latent rows (0.15) plus 0.25 of activations.

The bill against the same peaks (this change; `--mtp` where the arch has it; the context row is the request-time
admission bill at 1248 tokens, which replaces warmup and net once it is larger):

| pack, settings | weights | warmup or context | net | bill | peak | slack |
|---|---:|---:|---:|---:|---:|---:|
| Flash-Next 2.6bpw, auto or `--ctx-size 1248` | 44.20 | 1.25 | 1.00 | 46.45 | 44.53 | 1.93 |
| Flash-Next 2.6bpw, `--no-vision` | 43.37 | 1.25 | 1.00 | 45.62 | 44.53 | 1.09 |
| MiMo 2.3bpw, auto | 89.65 | 0.25 | 1.00 | 90.90 | 89.88 | 1.02 |
| MiMo 2.3bpw, `--ctx-size 1248` | 89.65 | 1.79 | — | 91.44 | 89.88 | 1.56 |
| GLM 2.4bpw, auto or `--ctx-size 1248` | 89.76 | 0.52 | 1.00 | 91.28 | 90.16 | 1.12 |
| Flash-Next 2bpw streamed, `--ssd-budget-gb 18 --ctx-size 66000 --qwen-gdn 16` | 5.57 | 13.69 | 1.00 | 20.27 | 19.07 | 1.20 |

Flash-Next's extra slack is the vision tower: it is billed at load for the first image and not resident until then.
MiMo at 1248 tokens bills a request's prefill scratch (1.79) above its warmup. The streamed warmup is its cache, fill
union and bounce buffers. Every bill is above its peak; the 1 GiB net is what separates them where nothing else does.
The net does not stack on a context bill: no request allocates during the warmup. The 64 GB recipe (2.6bpw, kv8, 250000,
59,000 MB wired) runs `--qwen-gdn 16` and has 5.1 GiB of slack at load and 1.83 GiB for a cold 250k request at the 4096
width admission picks; the f32 default leaves 4.0 and 0.77 GiB (bill arithmetic on the shipped config fixture,
2927817e against 3adb8002). With the SSD tier up the request holds 3 checkpoints, not 16
([Checkpoints in the bill](#bill-checkpoints)): its 4096-width bill is 10,954 MiB at bf16 and 11,157 at f32, which
leaves 2.7 and 2.5 GiB.
Previous bills for the same boots: 46.20, 91.65, 91.91 and 7.27 GiB (the streamed one was 12 GiB under its peak).

**No load net (owner, 2026-11-27).** The 1 GiB net in the table above is gone: a load needs its weights plus the larger
of its warmup and its context bill free, and nothing flat beside them, so a 64 GB Mac with about 45 GiB free loads
Hy4-Flash 2.25bpw `--no-vision --no-mtp` resident (44.5 GiB held). The table's bills are 1 GiB lower where a net
stood; the slack beside a bill is now the arch's own transient margin.

Other expert layouts of these archs bill the same terms; their warmup is not measured on this box.

## Context and chunk

- **Auto-context is PINNED at load** (`pinAutoContext`, one 93% margin on the memory ceiling for every model, then
  capped at the checkpoint's own maximum, un-margined); ask `getEffectiveContextLength`. It bills KV at the CONFIGURED
  width and activations ONCE.
- **Flash-Next's auto-context is the largest context its request bill admits at the floor rung** (`memoryContextAtChunk`
  inverts `prefillNeededAtChunk` over the headroom admission reads: ceiling less resident bytes; `billedAdvertisedContext`). Within `MEASURED_NET_MAX_TOKENS` that is the advertised
  context, no 93% margin on top: the bill is the one reserve. Past it the 93% margin stays. Sizer and admission were
  two formulas: a 32 GB M1 Max advertised 71,680 tokens and refused past 20,549. The other archs keep `contextForBudget`.
- The prefill CHUNK is a machine decision (`resolvePrefillChunk`, ladder 8192→512 at ≤ a quarter of the serving
  budget). `--prefill-chunk-max` caps it and `--prefill-chunk-min` floors it (`bills.loadChunkWithin`: a given min the sizer cannot reach refuses the load by name); on the per-request ladder the max is the widest rung. A named min above the widest width the arch can run at a short prompt (`settings_resolve.chunkBounds` via `prefill_plan.boundedPrefillChunk`) refuses the load by name instead of letting every request run under it. `prefillMemoryNeeded` takes STORED and SCORED widths as two parameters.
- **A rate-grouped EXL3 MoE bills its combine** (`rateGroupedPrefillBytesPerRow`, the pack index's widest layer in
  `ModelConfig.expert_rate_groups`): at its down projection a layer holds one f16 plane per rate group, each as tall as
  every sorted row (rows x top_k), and the combined one, beside its gate and up inputs and planes; the MoE term is the
  larger of that and the fitted expansion. The STQ 2.75 pack's 11 groups hold 6.16 GB at 8162 rows, 1.98 GB past it.
- GLM's load-time pin, the width its advertised context is billed at, is the widest rung up to 2048 that advertises
  as much context as 512: the `max_safe_context` bill picks it, not a quarter of free memory
  ([glm5-arch](glm5-arch.md#memory)).
- RAM retention is off by default and the SSD tier on, so every model bills as SSD-first: a ringed arch with a disk tier
  bills its restore's coexistence (`oldBuffersInEvalWindow`) ([engine-prefix-cache](engine-prefix-cache.md#defaults)). Context sizing reserves nothing
  for an idle cache (`ctxSizingCacheReserve` is 0 with RAM off). A model whose tier did not come up bills as without one
  (`server.diskTierOn`).
- A ringed (MiMo) hot entry bills its ring checkpoints at their real bytes in `kv_bytes`: up to eight until its flush, the
  newest two after it when an SSD tier holds the rest ([engine-prefix-cache](engine-prefix-cache.md#basics)). The
  eight-checkpoint term in `oneSessionEntryBytes` sizes only a RAM tier with no SSD tier (a ringed arch with one sizes
  through `ssdFirstSessionKvBytes`: the session plus `slotRingBytes`, the slot's own six). SSD-only retains none, and
  the writer's ring files ride its permit, outside the wired limit (below).
- **Admission does not bill the SSD writers' host bytes** (`admissionAvailable` = ceiling less MLX's bytes): they are
  pageable host memory, outside the wired limit a Metal OOM is measured against, and the ceiling's 1 GiB margin under
  that limit is the one reserve. Billing them too took 1 GiB of context off every request for no crash it prevented.
- **A Qwen tier's held restore points are a fixed budget on the ledger's host line** (`DiskTier.held`,
  `bills.heldPointsBudget`, [engine-prefix-cache](engine-prefix-cache.md#held-points)): `max_concurrent` x 2 points x
  one point's file bytes, set at load, and one more point a commit holds until it settles (`bills.heldPointsBill`),
  which the held bytes never pass. A load on the static ledger takes the bill off the room it opens with and writes
  it on the sealed bill's host line (`static_bill.open`, `seal`); they are pageable host memory, and no longer part
  of the `.parked` line: admission never flushes them to make room, and a staged write never displaces them. A load
  off the ledger holds the same bytes unbilled, as before.
- **The writer's permit is a 128th of host RAM, 128 MiB to 1 GiB** (`kv_disk_writer.permitForRam`, set once at startup
  into `server.disk_writer_permit_bytes`, which arms every writer). A prefill stages one blob per chunk and the SSD
  drains it before the next, so a larger permit buys no speed and on a small Mac crowds macOS's share of RAM.
- The ungated hot-cache ask is zero when RAM retention is off or the model's hot cache
  never loads (`HotPrefixCache.shouldUse`); otherwise it is `--prefix-cache-mem`.
- A per-request arch (`perRequestPrefillChunk`, active only when `static_prefill_chunk == 0` — disabled by `bills.fixStaticPrefillChunk` on served `ledgerArch` Cooler loads `hy4flash`, `dsv41`, and `qwen4` STQ/BF16, so it runs only on `glm5_next`, the ringed `mimo_v2`, and off-ledger/legacy-MLX `qwen4_exp` or `deepseek_v41` loads via `--qwen-mlx-engine` / `--ds41-mlx-engine` / `qwen4_cooler.coolerGap` / un-warmed offline loads) prefills every
  request from its `--prefill-chunk-max` (default its start width, `prefillStartWidth`: 4096, 2048, 2048, 8192). Each
  chunk boundary steps down a rung, never up again, only where the next chunk's cost no longer fits the live
  headroom beside the KV (`adaptivePrefillWidth`). Admission bills the request's top at the widest rung whose whole
  bill fits (`chooseRequestPrefillChunk`), so a long prompt is never under-billed; the load-time pin is only the
  fallback and the width the advertised context is billed at.
- **The load line names a per-request arch's pin as the fallback** (`prefillChunkLoadLine`: "per request, up to N at
  a short prompt; load-time fallback M"; Flash-Next's bound narrows as the context grows). MiMo's pin swings 512-2048 between boots with the memory active at load (the ungated cap,
  (ceiling - active - hot-cache ask) / 4, is ~4 GiB beside a 3.6 GiB 2048 reserve), while every request up to 256k
  prefills at 2048 (bill 4.7 GiB at 64k, 7.5 GiB at 256k, against ~17.9 GiB available).
- An explicit `--ctx-size` outranks auto-context and `model-settings.json` `ctx_size`.
- Disconnect cancellation takes effect at the next prefill chunk boundary; a wall-time cancellation test must bound
  its chunk size rather than assume the auto-sized chunk fits a fixed deadline.
- Admission-bill tests pin synthetic contexts and use request shapes that fit them, never the test host's auto-context.

<a id="bill-net"></a>
### The request bill's net

- **On Sushi Cooler a request bill is its exact bytes plus `BILL_MARGIN_BYTES` (256 MB), once** (`requestHeldBytes`,
  `billMargin`): no net, and DeepSeek's request bill drops its quarter there too. The live 364k Turn A on an STQ pack
  bills 15,741 MB. Measured whole requests (33k-token prompt, 1,024 new tokens, on Cooler): tiny held 2,368 MB of a
  3,072 MB bill; the 2.75 cut 6,882 of 7,161; the stq4 cut 6,541 of 7,289. MLX and GLM keep the net below.
- **Two terms are billed at a named ceiling over their bytes, so a bill never falls as its prompt grows**: the QSA select
  sheet at its budget's cells (`qsaBilledSheetCells`), at most one sheet row over what is held (fused, about 1 MB at 1M
  tokens), and a fused sliding band at the 15-row sheet of the widest composed width (`slidingBandScoreBytes`).
- **Historical (pre-D97 Cooler pool estimator — replaced by `static_bill.zig` + `qwen4_bill.ledgerTerms` + `qwen4_plan.zig` shared wide/narrow D97 arenas):** Before Qwen4 STQ and BF16 Cooler migrated onto D97 arenas (`1442db7e`, `6c18dbc6`), a Cooler request's transient was priced as the larger of its prefill chunk's and its speculative round's (`roundTransientBytes`, `PrefillRequestTerms.round_bytes`, `qwen4_bill.PrefillRows`, `forwardMomentsBilled`, `coolerPrefillDecodeSiteRowBytes`, `coolerPrefillAttnRowBytes`, `coolerPrefillHeadAttnRowBytes`, `arch/cooler.forwardCap` — all removed from `src/`; `qwen4_bill.roundCaptureStates` remains). On live Cooler loads (`ledgerArch`), request transients are no longer estimated per-row in closed form: wide and narrow forwards execute inside fixed D97 first-fit arenas measured by dry probes at load. The historical row-breakdown notes and measured peaks below are preserved for reference:
  - A speculative round's captured recurrent states (`qwen4_bill.roundCaptureStates`: the fold's two at a two-row
    verify, the replay's one wider, two more a row where rows join) and verify cache (`speculativeRowsPastEnd`) remain part of the state design (`qwen4_store.zig` / `qwen4_bill.ledgerTerms`). Priced by the prefill
    alone, a 9-token speculative request held 3.3 recurrent-state sets past its bill, joined rows 5 a row.
  - Pre-D97 Flash-Next STQ chunk transient breakdown (`SUSHI_ENGINE_POOL_PEAK_TRACE` peak analysis, rows in f16 unless named):

  | kind | bytes a row |
  |---|---|
  | GatedDeltaNet | `2·qkv·2` (projection, prework copy) + `2·Hv·4` (decay, beta) + `4·Hv·Dv·2` |
  | full attention | `2·Hq·hd·2` (gated query) + `4·Hq·hd·2` + `2·hd·2` (rope angles) |
  | rate-grouped MoE | `rateGroupedPrefillBytesPerRow`: on the engine a resident bank's groups write one plane each for gate, up and down (`rate_groups.groupedGemm`), so `top_k·2·(3·hidden + 3·inter)` |
  | n-gram PLE | `9·hc·hidden·2` + `hidden·2` + `ple_embed_dim·2` |
  | MTP head, where it runs | its MoE + `4·hc·hidden·2` (the drafter history's forward over the chunk) |
  | in flight, beside any | `top_k·(hidden + inter)·2`: the down GEMM's input and output planes a MoE layer freed while the GPU binds them, so the next layer does not wait for the pass |
  | trunk, beside any | `hc·hidden·2` + `5·hidden·2` |

  Beside them, every linear layer's state replaced beside the old until its pass runs (`ssmCheckpointBytes`). The QSA
  block select ran at an attention layer's entry beside the trunk's rows alone (`rows·nb·4·(2·n_idx + 1) + fwd·min(nb, 512)·4`, measured to 16 KB at 8,192
  rows). Under the pre-D97 estimator, `forwardMomentsBilled` took the largest of the decoded STQ weight beside its matmul's rows,
  the dense KV rebuild (38 MB of codes at 78k keys, kv8) beside the attention rows and o_proj, and the MTP head's masked attention (`fused256KvChunkLen`, `FUSED256_DEFAULT_DISPATCH_BUDGET`, exceeding the trunk past ~20.8M rows x keys = 4,564 rows on the tiny pack's 8,192-row chunk). That estimator over-billed by the SSM checkpoint turnover and billed rope angles at 1,024 B/row vs 256 B measured (34 to 47 MB over the real peak at the head's moment on tiny; stq4 8,192-row attention chunk asked 1,933,856 KB with and without NAX, r-46; under 1 MB uncounted on tiny, up to 55 MB over-bill on tiny and 130 MB on the cuts at 512/2,048/8,192 rows). Today `qwen4_plan` sizes these exact transients via D97 dry probes inside `linear.GemmScope` rather than hand-fitted row formulas.
- **A Cooler chunk bills the cache it grows at the pool's size classes, from the capacity the cache holds** (`bills.chunkGrowthBytes`): a buffer the chunk outgrows is replaced by the rows the allocators' own rule makes of it (`KVCache.heldRows` from the capacity read at the boundary, `KVCache.roomAt`, the QSA history's `qsaPooledCapacity`; the +25% step, the reservation and the request's last row), held at its size class beside the old one, so a chunk part-way through a long prompt bills its regrow, not its own rows, and a cache with the rows to spare bills none, and so does a reserved request's first chunk, whose reservation's rows are its admission commit's (`cacheCommitBytes`): only a regrow past them is the chunk's. Admission-time asks (the served warm's walk, the ladder at a load) price a cold cache grown by the policy alone; the decode step's regrow is not a chunk's. An arch whose rows are not the KV cache's bills them by its own rule: DeepSeek's row stores grow by `dsv41_config.grownRows` from the rows each layer holds (`Room.rows`, read by `prefix_arch.rowCaps`), as `dsv41_bill.chunkGrowthBytes` prices them.
- **A request's bill is the larger of its two phases, never their sum** (`bills.requestPhases`, the one owner of the split; `prefillMemoryNeeded` and `requestHeldBytes` read its `peak`, and the debug `[bill]` line names both phases and which won): the cache at its last row, the out-of-cache state, the checkpoints, the rings, the MTP head's cache, DFlash2's window and MLX's runtime floor are held through both, the prefill phase adds what a chunk holds (the forward's envelope, scores, the dense KV rebuild, `grow_coexist_bytes`, the forward-width terms `requestHeldBytes` adds), and the decode phase adds the larger of the regrow (MLX) or the commit's trim copy (Cooler) and a decode forward (a speculative round or a one-row envelope, with the same forward-width terms, the dense KV rebuild among them, at the request's last key, `forwardWidthBytes`), which never hold each other's buffers (the trunk's regrow settles before the step's forward is built). The Cooler cells hold each phase's peak in use under its bill on the tiny pack (`a Cooler request's bill is its larger phase...`); the pool's free buffers beside them ride on the one margin.
- **A Cooler request reserves its last row and has no decode regrow** (`prefill_plan.reservedPrefillTokens`: `KVCache.requestEnd`, the prompt, the reply the context leaves and the speculative rows past it, whatever the prompt: no `RESERVE_MIN_TOKENS` floor and no chunk of slack, which are MLX's), so every buffer (the trunk's KV, the MTP head's, the QSA history's) is made once at its last row before the first chunk writes, `growToReservation` grows a restore to it (its old buffers are the prefill phase's `grow_coexist_bytes`), and `decodeRegrowBytes` is 0 at every prompt, reply and restored capacity. The bill is monotone in the prompt at every split (`on Sushi Cooler a request's bill never falls...`), so the max-context search prices the prompt alone (`bills.contextNeed`). The cell `a Cooler request reserves its last row...` holds that the load's own cache grows nothing in decode, plain and speculative.
- **A Cooler commit cuts the cache to the rows it holds when RAM prefix retention is enabled, and its copy is billed** (`KVCache.shrinkToRows`, called by `prefix_ops.shrinkForCommit` in `src/scheduler/prefix_ops.zig` and, for the MTP head's history, beside its truncate — both skipped under the default SSD-only setting `!hc.ram_enabled`; `bills.commitTrimBytes`, `PrefillRequestTerms.commit_trim_bytes`, a term of the decode phase and of the admission commit): a hot-cache entry bills the capacity of its buffers (`prefix_cache.snapshotBytes`), so a 1,000-token chat asking for 233K tokens kept ~233K rows (about 3.5 GB) after its reply. The cut rebuilds one buffer at a time, each evaluated and its old copy released before the next (as `growAhead` does), so the most alive past the cache is the widest buffer at a row short of its capacity, which the term prices at the pool's size class. A shared restore's buffers are the entry's and stay. The QSA history follows the same rule: the commit gives the newest checkpoint the history's own rows (`commitQsaHistoryToLatest`: a copy of the pooled banks cut to the checkpoint's blocks, one layer's at a time, or a view where the slot's buffer holds no more), never a view that pins the slot's reservation; the copy of every layer's bank is alive at once and is priced beside the cache's cut as `bills.commitQsaCopyBytes`, at the most rows a checkpoint keeps (the term takes the larger of the two, which run one after the other). A cancelled prefill commits through the same two. The cells `a request that stops far short of its reserved reply...`, `a commit hands its checkpoint the QSA history's own rows...` and `a prefill cancelled between two chunks...` hold the entry at its rows, the pool at the entry's bytes and the copy's peak under the term.
- **An MLX decode regrow bills the widest buffer's old copy and its zero tail beside the grown cache** (`bills.decodeRegrowBytes`, `PrefillRequestTerms.decode_regrow_bytes`, and the admission commit, which adds it beside the arch's hook from the same `WarmPrefix` and re-prices a restore's at `slot_admission.growthCommitAt`): `KVCache.growAhead` rebuilds one buffer at a time, so the grown cache is the request's storage at its last row (`cacheStorage`) and the peak holds one old buffer and its tail past it. The bill walks the cache's own rule (`KVCache.heldRows`) from the capacity the prefill leaves (read from `WarmPrefix.capacity_tokens` for a restore, else a cold cache) to the request's last row and prices the dearest event; a reservation that holds the whole reply (a prompt of `RESERVE_MIN_TOKENS` or more) has none, and a Cooler request, which reserves its last row, has none at any prompt. The MTP head's cache regrows inside its own forward's graph, so every buffer's old copy and tail are alive beside the new: its term is that whole cache (`mtpHeadKvBytesPerToken` a row), and the request's term is the larger of the trunk's and the head's, which never coexist. The QSA history's regrow, every layer's in one graph, holds one old buffer past the grown history (the score bank's, unfused), about a fifth of the trunk's widest KV buffer at the same position, so the term covers it (the cell `a layer's QSA history buffer, grown ahead...` holds that bound). Old copy and tail make up the new buffer whole, so the dearest regrow is a request's last and the term is one buffer of its final capacity, whatever prompt it starts from. **A longer prompt can bill up to that term less**: the term is 0 where the prompt's own capacity (a reservation, a restore, the last 256-row step) already holds the reply, which is also where the real peak falls. The prefill phase and the decode phase less its transient never fall with the prompt and the term alone falls, to 0, there; the max-context search prices the prompt alone, the longest prompt under the reservation edge and the longest that still regrows (`bills.contextNeed`), and a cell holds that no split is dearer.
- **On MLX the decode regrow is billed by the same term, on each layer's page grid, and `KVCache.growAhead` synchronizes after every buffer**: MLX releases an evaluated graph's inputs when the GPU's command buffer completes, a moment after the eval returns, so the next buffer's rebuild started beside the last one's old copy and tail (the peak read up to 2.0x the one-buffer figure in a third of the events); synchronized, every event's peak is the widest buffer's old copy and tail, to the byte. The cells `the dearest decode regrow of a request on MLX...` (Flash-Next and MiMo's global layers, kv8 and dense) and `...of the MTP head's cache on MLX...` hold the term against MLX's active-memory peak, with the layer's buffers after the widest as their only slack. The MLX bill's net (`uplift_16ths` 20) is fitted to other transients and is not what carries this.
- **A Qwen QSA history grows ahead of the forward, one buffer per eval, on MLX and the engine alike** (`growQsaHistoryAhead`, beside `KVCache.growAhead`, for the pooled block-key bank and the score bank): in the forward's lazy graph every layer's old buffer was alive beside its new one at once (12 layers at 1,024 blocks held 9.4 MB past the grown history, one layer's widest buffer being 0.66 MB), which no term carried. Ahead of it, one layer's old copy and tail is the most alive, and a history buffer is never wider than the layer's KV buffer the regrow term prices, so the history adds no term. Both loops pass over a layer that needs no growth without a sync: a request syncs only at growth events (3 for 4,096 + 4,096 rows, 10 for 4,096 + 32,768, none where its reservation holds the reply), per event a KV layer's buffers (2 dense, 6 quantized) and a QSA layer's 1 or 2.
- **MiMo's sliding rings bill their compaction at every prompt** (`bills.ringCompactionBytes`, inside `decodeRegrowBytes`'s maximum): a decode step past a ring's cap grows every sliding layer's buffer by the cache's rule, then compacts it into a fresh ring of its cap, in the forward's one graph, so the old ring, the grown buffer, the fresh ring and the kept rows (`KVCache.ringKeep`) are alive beside the live ring: 2,048 rows of 640 at kv16 (measured to 336 MB of the 409 MB bound over 14 runs on the Flash band geometry, kv8 81 MB of 217 MB; MLX frees a layer's old rings as its command buffers complete, so the bound is the most it can hold). It meets no KV regrow (that finishes before the forward), so the term is the larger of the two, and since the cap is passed every 512 rows whatever the prompt it never falls to 0; the regrow alone does. The cell `the compaction of a ringed arch's sliding layers...` holds it; the MLX net did not carry it (kv16 at 262,144: 285 MB against the net's 267 MB).
- **DeepSeek bills no decode regrow**: its request makes its row stores at its last row before its first forward (`dsv41_model.bindRequest`), so no forward grows one and its forward caps carry no growth term (`dsv41_config.forwardCap`/`mlxForwardCap`; on MLX only the page grid's step, `rowsGridBytes`); `decodeRegrowBytes` is 0 for it, and the stores are the request bill's state term (`Config.stateReservedBytes`, each buffer at its pool size class). GLM and MiMo run on MLX alone.
- **GLM's native decode grows each MLA layer's cache ahead of the forward, a buffer per eval, so one buffer's old copy and tail is the most alive past the grown cache, and the bill carries it in no term of its own** (`State.growAhead` from `Model.forwardLastWithEmbedding` on every one-row forward; the rebuild rule is `regrowRows`, shared with `Scope.appendRows`, and `mlx_pages.settleGrown` lets go of each old copy before the next rebuild). Left to the forward's graph, a step past the latent's 256-row page grid (4,096 rows at kv8) rebuilt each layer's latent, scales, biases and pooled index inside the layer's graph, and the staged decode evaluates a group of four layers per async eval, one MLA layer in each (layers 3, 7, ..., 43), with no host wait between groups, so up to all 11 layers' old copies were alive at once: 4 at once on the 44-layer tiny (up to 10.4 MB past the grown cache for 2.3 MB one buffer's). A rebuilt buffer's old copy and zero tail make up the new buffer whole, so the most a step holds past the cache is its widest buffer at the request's final rows: 1.07 GB at 1M kv16, 0.54 GB at 1M kv8, against what the bill holds beyond the cache and the slot's ring (4.4 GB at 1M kv16, 3.0 GB at kv8, a 16-token prompt and the whole context as reply: the cache's 5/4 and the prefill/commit maximum; the cell `a native GLM decode step's regrow...` holds it at every prompt and reply). DFlash2 reserves its capacity up front (`glm5_dflash_reserve`) and has no decode regrow. The cell `a native GLM decode step past the latent's page grid...` reads the peak of the 44-layer tiny's decode steps against one buffer and the step's own transient.
- **Qwen4 STQ & BF16 Cooler transients now size via D97 dry probes (`qwen4_plan`) rather than open fitted envelopes.** DeepSeek-V4.1's off-ledger wide forward is a shape sum
  ([dsv41-memory](dsv41-memory.md#wide-shape-sum)), while served Cooler loads (`hy4flash`, `dsv41`, `qwen4`) all size both narrow and wide transients via D97 dry probes into `ArenaHost`.
  `PREFILL_RUNTIME_FLOOR_BYTES`, `prefillDequantWeightBytes`, the 0.64 and 93% sizer margins, GLM's quarter and
  `GPU_FLOOR_SLACK_BYTES` are MLX-path (and off-ledger `bills.zig` / `bills_machine.zig`) and stay.
- **Under a cap the pool hands the open pass over rather than refuse** (`core.trimTo`): a buffer freed inside the open
  pass stays bound to it, so before the hand-over the pool could hold more than its tensors ask and refuse a buffer the
  bill covered. It still refuses between a dispatch's binds.
- **A Cooler load checks its bill at the served warm** (`cooler_warm.warmServed`): the widest chunk's request runs once,
  and a pool refusal, or more bytes in use at its peak than its request bill, fails the load with `WarmOverBill`,
  naming both. A load whose manifest holds the marker of a served warm of its shape (`engine-own-forward.md`) skips those
  requests, this measure with them: the bill and the manifest's scope are in the marker's key, so a bill that moved, or another pack, warms in full. Free buffers the pool keeps up to its cap are not billed; the debug line logs them beside the peak.
  The bill there lends no decoder pool (`bills.prefillNeededAtChunkUnlent`): admission nets out the pools a DeepSeek
  prefill may release, which a forward the headroom cannot hold releases first (`dsv41_borrow.beforeForward`, else
  `PrefillDoesNotFit`), but the warm's chunk fits the headroom, so it releases none and takes its whole cap from the
  pool. Against the lent bill a streamed load whose pools cover the chunk failed every warm (r-62: 13,248 MB against
  719 MB at `--ssd-budget-gb 95`).
- **A term is proven from the buffers alive at the peak**: `SUSHI_ENGINE_POOL_PEAK_TRACE=1` with `--log-level debug` logs
  the engine pool's asks in use at its fullest, by call site, after each request.

- For dynamic MLX / off-ledger bills (`--qwen-mlx-engine`, affine/MXFP4 Qwen, or DFlash2), `prefillMemoryNeeded` sums its terms and adds a net: a quarter (`uplift_16ths` 20) for every arch, none (16) for
  Flash-Next up to `MEASURED_NET_MAX_TOKENS` (86,016), where its summed terms alone measured at least 1.1x the live
  peak (the bracket test's floor). On Cooler (`cooler_side.onEngine`), `bills.billUplift16ths` returns `16` unconditionally, and served `ledgerArch` loads price requests via `ledgerTerms` (`qwen4_bill.ledgerTerms`, `dsv41_bill.ledgerTerms`, `hy4_ledger.ledgerTerms`). Past 86,016 tokens on MLX, the terms were fitted at 300k+ against measured
  steps (`the deployed pack's 8192 step...` and the 364k and 64 GB recipe tests), so the quarter stays; the README
  tables and recipes at 128k and above move only by the checkpoint share below.
- Within the range the summed terms ran 4% to 13% over the live peak, which is why a sixteenth is enough. **The SSD
  tier's checkpoints were real memory**: 34k tokens at the 512 rung peaked 2,284 MiB with the tier on and 1,318 off,
  the billed 897 MiB of checkpoints. A landed checkpoint now leaves RAM ([below](#bill-checkpoints)); the table's live
  peaks are from before that. Measure with the default tier; off is a dev-only reading.
- The forward is not at the gate's width: it starts at 2048, steps down by headroom, and its peak was flat at
  1,287 MiB from 2.8k to 16.9k tokens, while the engine priced that first chunk at 2,631 MiB.

A lean Flash-Next pack (27.4 GB resident), M1 Max 32 GB, `iogpu.wired_limit_mb=30000`, 4a1f1f1b plus the
preflight commit with the diagnostic counters, ReleaseFast, `taskpolicy -a`, GPU lock, no baseline rerun. `--qwen-gdn 16
--no-vision --no-mtp --prefill-chunk 512`, SSD tier on, one fresh prompt per boot, 16 new tokens; peak = `peak_bytes` less
`active_bytes`, MiB:

| tokens | live peak | summed terms | quarter net (before) | sixteenth net (now) |
|---:|---:|---:|---:|---:|
| 2,857 | 1,117 | 1,265 | 1,581 | 1,347 |
| 8,505 | 1,774 | 1,946 | 2,433 | 2,075 |
| 16,874 | 2,043 | 2,125 | 2,656 | 2,272 |
| 33,958 | 2,228 | 2,496 | 3,120 | 2,682 |
| 59,314 | 2,822 | 3,036 | 3,795 | 3,278 |

Final binary, no flags but `--no-vision --no-mtp --qwen-gdn 16` (1,842 MiB available): advertised 26,624 tokens, a
26,426-token prompt admitted at a bill of 1,781 and peaking 1,542 over the weights; `--kv-quant 4` advertised 32,768, a
32,556-token prompt billed 1,723 and peaking 1,430. A prompt past the advertised context is refused by name. The
tests `Flash-Next's request bill brackets the peaks measured...` and `the advertised Flash-Next context is the
largest one the request bill admits` hold both.

On 5cd9f946 (checkpoints leave RAM) the same five lengths peaked 935, 984, 1,196, 1,381 and 1,976 MiB against bills
of 1,168, 1,300, 1,497, 1,907 and 2,503 (the sixteenth net; the terms alone are 1.18x to 1.30x): the bracket test's
pins. On 5cd9f946 plus the unbilled writer, no net to 86,016 and no margin on top (2,866 MiB available), the same
recipe with no `--prefill-chunk` advertises 80,896 tokens; a cold 80,638-token prompt was admitted at a bill of 2,855
and peaked 2,189 over the weights (1.30x), the writer never waiting. A cold 74,734 peaked 2,112 against 2,722. Warm
turns extending a cached prefix to 70k, 84k and 90k added 1,270 to 1,300 MiB over their start against bills of 2,322
to 2,542. The bill's slack is in its transient terms (the QSA score sheet, 439 MiB at 75k, the KV dequant, the MLP
envelope, the 512 MiB floor), and grows with the prompt: 330 MiB at 59k, 600 at 75k.

<a id="bill-checkpoints"></a>
### Checkpoints in the bill

A Qwen request's GDN checkpoints are stored on the SSD tier once their file lands, so the bill counts the states the
request holds, not the ones it captures (`server.ssmResidentCap`, `ssm_cache.SSM_RESIDENT_MAX`):

| storage | held per request | why |
|---|---:|---|
| SSD tier up, with or without a RAM tier (the default) | 3 | a write-through prefill holds 2 (the previous newest until its file is written, and the one just taken); a request it cannot serve is thinned to 2 and holds a third while one is captured |
| RAM only, or the tier declined with RAM retention on (until it re-arms) | up to `--ssm-checkpoint-max` | nowhere else to restore from |
| no cache: RAM retention off with no SSD tier (declined included) | 0 | the prefill takes none |

**A bill holds a checkpoint only where the prefill takes it**: every checkpoint term (Qwen's prefill and thought point,
GLM's and DeepSeek's restore points) reads `bills.launchCheckpointStride`, the stride `main` hands the load, so a launch
whose cache never attaches bills none (`launch_state.ssm_checkpoint_stride` alone stays set with the cache off).

The write-through frees the older state the way GLM's does (`DiskTier.settleCheckpoints`: wait out its file, then
`release`), so the bound is hard, not "whatever has landed". The scheduler thins a request the write-through cannot
serve (a span under one disk chunk) to two listed checkpoints (`ssmCheckpointCap`) rather than
under-bill it. A RAM tier's hot entry keeps the newest two of those held states, so it adds nothing to the request's.

An image-bearing request arms the write-through like any other since media-aware persistence
([engine-prefix-cache](engine-prefix-cache.md#checkpoints-on-ssd)). Qwen's bill does not move -- it was already 3 --
but such a request now really holds two states instead of three. GLM's bill DROPS: `checkpointsRelease` rides the
same gate, so a media turn bills `glm5_prefix.checkpoint_ram_held` (2) KDA checkpoints where it billed the prefill's
peak (up to 9), about 1.2 GiB less at and above ~18,432 tokens once the branch's 5/4 is applied. No model's advertised
or auto context moves: context sizing bills checkpoints from an EMPTY `WarmPrefix`, where Qwen's term is the resident
cap already and GLM's is zero.

Bill at the 512 rung, kv8, 16 new tokens, no MTP, the lean Flash-Next geometry (`qwen4MeasuredTestConfig`), MiB, before
this change (RAM only is that bill: the main before it ignored the tier) against after (one scratch test, ReleaseFast). Stride is the default chunk, so a
prompt captures a checkpoint every 8192 tokens up to 16:

| tokens | `--qwen-gdn` | RAM only | RAM + SSD, SSD only |
|---:|---|---:|---:|
| 8,192 | 16 / 32 | 1,234 / 1,348 | 1,234 / 1,348 |
| 32,768 | 16 / 32 | 1,998 / 2,285 | 1,879 / 2,051 |
| 65,536 | 16 / 32 | 3,007 / 3,523 | 2,649 / 2,821 |
| 131,072 | 16 / 32 | 5,704 / 6,784 | 4,792 / 4,995 |

The advertised auto-context of the 32 GB recipe (wired 30,000 MiB, `--no-vision --no-mtp --qwen-gdn 16`, kv8, that lean
pack's 27,378,205,274 resident bytes) went from a raw 28,995 tokens to 31,532 (advertised after the 93% margin and the
1,024 step: 26,624 to 28,672). With the writer unbilled and no net or margin within the measured range it advertises
80,896 ([above](#bill-net)).

Measured on the M5 Max (Sushi-2.6bpw, `--qwen-gdn 16 --no-mtp --no-vision --prefill-chunk 512`, SSD tier on, one fresh
prompt per boot, 16 new tokens, `taskpolicy -a`, GPU lock; peak = the request's `peak_bytes` less idle `active_bytes`,
MB; 8k reads the sampled `active_bytes`, the load peak hiding the request's; the before column is one run of the main
before this change, not repeated): 8,227 tokens 1,629 before and 799 after, 36,152 tokens 2,259 and 1,371, 66,902
tokens 2,770 and 1,882. That is 830 to 888 MB, 14 to 15 checkpoints, more than the 13 the bill drops at those
lengths, so the bill's lower bracket against the live peaks holds after it (the bracket test subtracts only the billed
share from the M1 peaks). The upper bracket moves from a quarter to 30%: the freed share was billed exactly, so the
bill's fixed slack is a larger part of what is left. At the step-0 shape (`--prefill-chunk 256`, 11,402 tokens, 16
checkpoints captured) the request peaked 105 MB above a run with the SSD tier off, 988 MB before.

<a id="recipe-64gb"></a>
### The 48 GB and 64 GB recipe contexts

The README's 64 GB `--ctx-size` values are checked with the engine's own full-context admission bill
(`prefillNeededAtChunk` through the per-request ladder) at a 59,000 MB ceiling: a prompt that fills the context, MTP
on, `--mtp-head-kv-quant`, the 1 GiB hot cache pinned (not evictable). No live boot: the wired limit has only test
seams (`wired_limit_mb_override`, `static_ceiling_override`), so the bill is computed in a scratch test: here at `ed8fe174`,
`--qwen-gdn 16`, the SSD tier on, the largest admitted in 2000-token steps with 32000 new tokens, and
available = 59,000 MB less the pack's 49,784,531,962 resident bytes (trunk, vision tower, MTP head and its rerank copy)
less the hot cache.

| pack, KV | `--ctx-size` | bill (MiB) | width | available (MiB) | weights + bill (GiB) | largest admitted |
|---|---:|---:|---:|---:|---:|---:|
| Sushi-STQ-2.75bpw, kv8 | 250000 | 9135 | 2048 | 10497 | 55.3 | 392000 |
| Sushi-STQ-2.75bpw, kv4 | 450000 | 10004 | 2048 | 10497 | 56.1 | 654000 |

The 48 GB recipe is the same check at a 43,000 MB ceiling (probe at `eab60060`, weights 37,552,413,730 bytes):

| pack, KV | `--ctx-size` | bill (MiB) | width | available (MiB) | weights + bill (GiB) | largest admitted |
|---|---:|---:|---:|---:|---:|---:|
| Sushi-2bpw, kv8 | 131072 | 4993 | 512 | 6163 | 39.8 | 182000 |

The README memory table is the billed resident weights (trunk, vision tower, MTP head and its rerank copy; GLM with its
assistant) plus this full-context bill at the 512 rung (`--max-tokens 0`, `--ctx-size` the context); the prompt cache is
not counted. The bill is the same for every Flash-Next pack: 4993 / 7913 / 13113 / 23513 MiB at 128k / 256k / 512k /
1M tokens at `--qwen-gdn 16` (KV 2080 / 4160 / 8320 / 16640 of it), and 203 MiB more at each size at the f32 default;
with the tier up the request holds 3 checkpoints ([above](#bill-checkpoints)). Before that it was 5905 / 8825 / 14025 /
24425 and 1080 more (the probe at `eab60060`, reproduced at 4b919abb). Its max-context column is the largest multiple of 8192 tokens whose
weights + 512-rung bill + 256 MiB spare fits each wired limit, capped at 1M (kv8 and kv4); the 48 and 64 GB rows run at
`--qwen-gdn 16`, the 96 and 128 GB rows at the f32 default.
The Sushi-STQ-2.75bpw row (pack revision 2.0) is the 1.5.1 bill over its booted `active_bytes` (48,219,896,252); the
other rows predate that bill and on today's code would read slightly more context (revision 1.0: 432k / 720k at 64 GB).

The ladder widens the chunk until the bill nearly fills what is available, so the spare in a row is small by
construction; "largest admitted" (2000-token steps) is where even the 512 rung stops fitting. The ceiling assumes
the full limit is reachable: on a real 64 GB Mac the free-RAM term can bind lower (`currentGpuMemoryCeiling`).
Under a declared limit it does not: `a 64 GB Mac at a declared 59,000 MB serves the 2.75 pack at kv8 to 262,144` pins
the pack's 124K-token request at kv8 (9241 of 9473 MiB at the default 1 GiB margin), the advertised context and a 1536x1536 image encode (1633 MiB)
at 131,072 and 262,144 as admitted at every free-RAM reading, 5.8 GB to 256 MB (`gpu_mem.active_bytes_override` stands
in for the booted pack's bytes).

## The ledger: a load on the static bill

A load whose arch answers `ledgerTerms` (it plans its phases: every Hy4-Flash, DeepSeek-V4.1 Cooler, and Qwen3.8 STQ/BF16 Cooler load) and that warms is on
the ledger (`static_bill.onLedger`; docs/bill_redesign.md parts 4 and 9). Its bills read no allocator after the load.
- **Budget `B`**, read once (`static_bill.open`) with the weights resident, before the chunk is chosen: the planning
  ceiling (`Ceiling.planning`: a declared wired limit's floor, else the working set) less what the process held before
  the load (MLX at rest and its cache, the other resident models with the engine's free buffers, each load on the
  ledger at its whole budget, lent decoder pools). The load's `Ledger` owns it from there. `--memory-budget-gb` bounds
  it from above (`static_bill.budgetWithin`): it is the whole of what the user gave the model, so the load's bill and
  its requests stay under it, where the ledger once opened at the machine's room and a load ran past its budget by
  its arena, static, pipelines and margin.
- **Model bill** at the seal (`static_bill.seal`, after the warm and the plans), from the engine's own counts since the
  load began: `weights` (the regions the loader mapped, whole pages), `slots` (the expert slabs), `static` (what the
  pool keeps), `arena` (the plan's `G + D·H`), `pipelines` (what Metal allocated for the load past every buffer the engine and MLX
  count, after the warm compiled them), `host` (`bills.heldPointsBill(config)`: non-zero for Qwen4 SSD-first `held` points, `0` for Hy4-Flash and DeepSeek-V4.1), and
  `margin` (`bills_machine.billMarginBytes()`, S6/D7: 128 MiB on measured `applegpu_g17d`/`applegpu_g17s` Macs with > 32 GiB RAM, 256 MiB conservative default on `<= 32 GiB` Macs and unmeasured GPUs). Committed whole or the load refuses
  (`ModelBillPastBudget`).
- **Context, closed form**: `ctx = (B - model bill - fixed - points - forward) / per_token`, capped for auto-context by
  `bills_ledger.ledgerAutoWindow` (the model's `serve_defaults.context` where set, else its `contextCap`), and up to
  `bills_ledger.ledgerWindow` (honoring an explicit `--ctx-size`, `model-settings.json` `ctx_size`, or session-pinned
  context above `serve_defaults.context` up to the model's `contextCap` window, e.g. `--ctx-size 1048576` on
  DeepSeek-V4.1 whose default is `1,000,000` inside its `1,048,576`-token window, with `planReach` / `recordReach`
  probing and keying cached `.plan.bin` envelopes at that exact reach; `ledger.contextFor`, `bills_ledger.ledgerContext`).
  The arch states the terms as upper bounds of its request bill at every reach (`hy4_ledger.ledgerTerms`, `dsv41_bill.ledgerTerms`, `qwen4_bill.ledgerTerms`:
  every persistent and rotating/alt pool buffer `reserveFor` allocates — including Qwen4's `qsa_key_alt` and
  `qsa_pooled_alt` — priced at the passed `kv_bits`, with grow slack and pool size-class rounding). The seal computes the
  context once and keeps it on the ledger (`Ledger.context`, which `memoryContextAtChunk` returns, with `Ledger.window`
  set to `ledgerWindow` so donor `cede` preserves `next_ctx >= served_context`). An explicit `--ctx-size`,
  the model's `ctx_size` or a context a session pinned that the seal's lines no longer hold (the warm's static and pipelines
  were unknown to the chunk's choice) refuses the load there (`ContextDoesNotFit`), naming its source, the numbers, the
  context that fits and the widest narrower chunk that holds it (measured dry from the plans). The auto context is pinned
  at the seal. Contexts above the model's `contextWindow()` or `max_kv_tokens` are refused before the load reads a weight
  (`contextWindowRefusal` -> `ContextSizeAboveWindow`, `contextKvTokensRefusal` -> `ContextSizeAboveKvTokens` in
  `model_load/settings.launchRefusal`). Offline loads (`sushi kld` and single-prompt mode, `launchRefusalFor(.offline)`) are on no ledger.
- **Chunk** (D4): the context first at the narrowest candidate's terms, then the widest candidate up to `bills_ledger.effectiveLedgerChunkMax` (for static-bill Cooler loads, `settings_resolve.defaultChunkMax` — `4096` on Hy4-Flash and Qwen3.8, and widened to `8192` via `ledgerWideChunkMax` on DeepSeek-V4.1 whenever `--prefill-chunk-max` is unpinned, stepping down along `static_chunk_rungs` to fit smaller hosts) whose arena bound
  and `max(1, max_concurrent)` requests at that context fit the room (staying at `min` when `room` fits one full-context request but fewer than `max_concurrent`, keeping the choice monotonic in `room`; `bills.chooseLedgerPrefillChunk`, the arena priced in whole pages, as
  Metal allocates it); none refuses the load with the numbers.
- **The request terms live on the ledger** (`Ledger.terms`, set when the load fixes its chunk, at its KV width): every
  reader of a request's bill on a load takes them from there, never a chunk or a width passed in.
- **One `Reservation`** (`static_bill.reservation`): the terms at the request's reach (`reach`), the rows its images'
  encode writes (`encode`, device) and their decoded f32 pixels (`media`, host). `state() = reach + encode` goes on the
  `state` line, the pixels on the `media` line; `host` is the load's. Every reader prices a request through it, at the
  load's KV width (a request naming another is refused by name, `static_bill.kvRefusal`, D103), and one rule,
  `ledger.decide`, decides on the lines: `committed + bill <= B` admits; it fits once the parked state goes
  (`release_parked`: the model's live record reaches SSD and its state is released, `sched.releaseParked`); it fits once
  the running request ends (`wait`: it frees its `state` and `media`); else it is refused.
  - **A load that runs several requests parks one conversation a request** (`arch/seats.zig`: DeepSeek's joined rows
    and every served Hy4 load keep `max_concurrent` seats, Qwen's RAM tier `session_floor` sessions), all on the
    `parked` line at the bytes held, which admission reads afresh before it decides (`syncParked`). `release_parked`
    passes the shortfall and the waiting prompt (`sched.ParkedAsk`): a parked seat's
    reserve past its rows (Hy4), then whole conversations least recently used first, the one the prompt continues
    last, and the rest stay once the shortfall is covered. A conversation a request takes over leaves the line when its lookup ends
    (`sched.restoreEnd` -> `syncParked`), so until then a request is weighed beside the state it continues; `restoreEnd` resets stale deep state on lookup miss (`step == 0`) and trims oversized reserves on shorter rollback before `syncParked`, and `parkSeat` drops an unrun state (`pos/n == 0`) so pre-forward cancel never parks unbilled buffers.
  - **Admission** (`static_bill.admitProtecting`, inference thread, before the request allocates, its encode included): live slots' restored entries (`EntryIdSet.addLiveExcluding`) stay pinned on `.parked`, any post-release `.parked` shortfall while another request runs (`.state > 0`) that fits once running ends returns `wait` instead of `too_big`, and `wait` / `refuse` return 400 in different words; then the reservation is taken, and free RAM is checked as an advisory warning only (`ledger.freeRamBelowNeed`: logs a warning when instantaneous free RAM is below the reservation, without refusing a request that fits the ledger's budget, #109). A slot holds one reservation: a prefill run again (a retry) releases the first before it is admitted again.
  - **The connection thread** (`request_admission.checkAttentionMemory` takes the request's deferred media; `static_bill.check`):
    admit, release and wait proceed, the scheduler holds a wait (`slot_admission.memoryAdmitCount`, which prices a
    pending slot from the slot itself, `static_bill.holdBillProtecting`); a refusal names the room a wait would free
    (`Snapshot.roomAfter(.running)`), the maximum context that room holds past the encode and the pixels
    (`ledger.contextFor`) and the max_tokens that follows from it: a re-send at it is admitted or held.
  - The evict-to-admit pass (`slot_admission.admissionPassArmed`) never runs for a load on the ledger, and it unloads no
    idle model: unloading another model frees no ledger room (D90).
- **A request's end is one sequence** (`scheduler.releaseRequestState`: checkout released, state freed or parked,
  `static_bill.requestEnded`, and `syncParked` only when a checkout or state moved without a live ledger reservation),
  run by `releaseNativeState` / `releaseNativeStateWith` (finish, error, cull, cancel — never a standalone `releaseCheckout` ahead of it) and by `cleanupSlot` (before `sched.closeRequest`) for a
  slot none of them reached (a client that left mid-decode); a no-op second call on an already-ended slot touches no
  ledger line, so it never zeroes `.parked` while a subsequent request holds the model's state. The order is the
  bill's: `requestEnded` reads the parked bytes after the state moved, and `trimReserve` runs before
  `mlx.engine.close()`. The cleanup once billed first and let `Slot.deinit` park DeepSeek's decode state after it, on
  no line. Its reservation and the state it took over become what the model parks (`parked`, `sched.parkedStateBytes`)
  in one step (`Ledger.replace`); held past the bill is logged by name. A cancelled slot that flushes pending disk
  writes at cleanup syncs `.parked` right after the flush, mirroring `finishSlot`. Inside `arch/sched.releaseState`,
  before `requestEnded` returns the reservation, the slot eagerly frees its GPU-backed KV cache, SSM/QSA
  entries, `Generator` draft/hidden buffers, ring checkpoints, and vision embeddings, and trims Cooler's pool
  (`mlx.engine.close()` + `mlx.engine.trim()`), so queued requests never race with a draining slot's VRAM. The pool
  keeps no free buffer past the request (`cooler.restCap` is 0): what it kept would be held outside every line;
  `slot_outcome.finishSlot` and `flushCancelledDisk` trim Cooler's pool after post-finish disk flush/spill too.
- **C1**: on both Hy4 tinies the device lines equal the engine's own count of what the load holds (pool buffers free
  ones included, arena, mapped regions in whole pages, slabs) after the load and after each request
  (`hy4_ledger_test.zig`).
- **The budget is held whole** (D90): every reading outside the ledger (another model's preflight and its free RAM,
  an off-ledger admission or headroom, the max-context search) counts the load's `B` as taken through
  `bills_machine.promisedActive`, which adds `B` less what the active count holds of the load (its model bill as counted at
  the seal, its parked state; a running request's allocations err high, D91); the load's own readings read its lines.
  A new model loads only where it fits beside `B`, else its preflight refuses it by name. `B` counts MLX's cache and the
  engine's free buffers held before the load as other models'.
- **The registry's eviction and donor-cede policy is unified in `src/residency_policy.zig`** (MLX-free, host tier): `ModelRegistry` reads each resident ledger once via `Ledger.cedeSnapshot` (`budget`, clamped `floor`, `cedable_now`, `cedable_after_parked`, `post_cede_unseen`) so eviction planning (`planLoad`), donor ranking (`rankDonors` / `planDonorCede`, executed by `model_load/cooler_lifecycle.cedeDonorsToFit`), and read-only pre-load previews (`previewLoadLocked`, exposed via `GET /v1/models/load-preview`) apply the exact same post-cede unseen budget, LRU victim selection, and pinned-request refusal rules; a model off the ledger counts its bytes alone.
- Observability: `[ledger] budget …` at the chunk choice, `[ledger] model bill … context … chunk …` at the seal, one
  `[admission] needed=… committed=… budget=… verdict=…` line per decision; `/props` `memory.ledger`
  (`{"lines":{…},"budget":…,"committed":…}`) and `memory.active_bytes` is the ledger's sum.
- Its forwards run on the load's plans or in its measured region (D97, D98): the model bill's `arena`, never a request
  term, and no forward of the load runs under a pool cap. A request refused there for its connection thread's numbers is
  told the reply and the context its closed form fits (`static_bill.check`). Before the load, the
  preflight, the streamed fit and the RAM-tier default price a request by the same terms (D105); the arena is the
  ledger's, chosen with the chunk.

## Admission

- **One read says whether a retained entry serves a request** (`prefix_cache_index.servedSpan` + `findBestRestorableMatch`: not checked out, the
  same tools flag and KV layout, under another media key only the text before the first block the two do not
  share, and for hybrid / state-owning models a covering checkpoint under `clampLen(shared, prompt.len)`): the lookup and the `max_kv_tokens` credit (`restoreEntry`, asked with the slot's
  own key, `slot_admission.restoreKey`) share the same candidate pick and restorability check, so shed-checkpoint entries, terminal-only full matches, and entries shadowed by a longer partial match earn no credit.

- The generation bill uses the request's concrete `max_tokens` (the client's, else the filled default, never the
  rest of the window), cut to what the window leaves ([server-http-apis](server-http-apis.md)).
- One `[admission] needed=… lendable=… available=… reclaimable=… width=… verdict=…` line per decision.
- Two per-model gates pick the candidates memory admission then prices (`sched_policy.admitPendingTick`, then
  `memoryAdmitCount` on its picks), neither a bill; a candidate held by either holds later requests of its model: `max_concurrent` holds a
  request while its model runs that many; `max_kv_tokens` (a model-settings key, absent = no cap) holds one while the
  model's reserved tokens (each live request's prompt plus its `max_tokens`, and the RAM hot cache's retained entries)
  plus its own would pass the cap, evicting retained entries oldest-first before it waits (never one a live request uses or
  the candidate restores from). A request alone past the cap never reaches the gate: the cap holds the context, so it is
  a context limit (`max_tokens` clamped, a prompt past it the context's 400 naming `max_kv_tokens`). The gates
  reserve no bytes: on a Sushi Cooler load the ledger stays the one memory accountant.
- A context above `max_kv_tokens` is never billed: one the flag or `ctx_size` asks is refused by name at load
  (`ContextSizeAboveKvTokens`; `ContextSizeAboveWindow` only above `ModelConfig.contextWindow`, the model's own bound before
  the cap) and on a save (a `max_kv_tokens` save is judged against the `--ctx-size` in force,
  `Fit.ctx_flag`), and an auto context stays under the cap (`ModelConfig.contextCap`), a frozen one re-clamped where a
  load resolves the cap (`settings_resolve.resolveConcurrency`); a context 400 names `max_kv_tokens` only when the cap, not a smaller
  memory-sized context, holds it.
- `--prefill-chunk-max N` caps the per-request ladder and `--prefill-chunk-min M` floors it: N if it fits, else the
  widest rung below N that fits, down to M (default 512); refused only when that floor does not fit. The per-chunk
  adaptive width stays on within the bounds; equal bounds pin the width and turn it off. `requestPrefillPick` is the one rule for
  the bill and the scheduler, `prefill_plan.requestPrefillChunk` the width both run; the hot-cache clamp and a streamed
  load prove that floor (`perRequestFloorWidth`).
- A long prefill evicts the hot cache on the INFERENCE thread to be admitted (`evictLruToAdmit`) on every arch where
  `admissionEvictsHotCache` holds (qwen4_exp and the ringed mimo_v2; the connection thread's `creditedAdmissionBill`
  and the scheduler's `admissionPassArmed` read that one predicate), crediting only
  provably reclaimable bytes; `PrefillDoesNotFit` → 400 by name. A warm share that does not fit is first taken
  over (`checkoutRestored`: its append donates, so the restored rows are not billed twice).
- **A takeover is credited the capacity it takes over, up to its reservation** (`WarmPrefix.creditedRows`): its append
  writes in place past the shared rows, and the hot cache bills those buffers until the slot ends. A partial take
  too: its record keeps only the share, the slot keeps the buffers. A share is credited nothing.
- **A prompt that does not fit unloads idle resident models before it is refused** (`fitAfterUnloadingIdle`,
  `Scheduler.unloadLruIdleModel`): least recently used first, re-billed after each, never the request's own model and
  never one a request holds; the connection thread asks, the inference thread frees.
- **DeepSeek STQ on legacy `--ds41-mlx-engine` (`ds41_cooler: false`) / pre-D97 off-ledger (`static_ledger == null`) bills a request's state, not its prefill working set**: the working set comes out of decoder-layer
  expert pools each prefill forward releases (`dsv41_borrow.beforeForward`) when its need passes the live headroom, refused before anything is released
  where the pools cannot cover it; its transient cap (`Config.forwardCap` / `chunkCap`, the pool inside it) is that working set; admission bills that term only past the lendable bytes, plus a decode forward's
  working set and the decode pool parked in MLX's cache (`dsv41_pool_bytes`, 1 GiB, outside the active bytes admission reads; counted once, in the bill, and taken off the live headroom), and SSD-first its restore points' in-flight bytes ([dsv41-memory](dsv41-memory.md#borrow)). On default **Sushi Cooler** (`bills.ledgerArch`, `static_ledger != null`), DeepSeek instead bills on `dsv41_bill.ledgerTerms` inside pre-allocated D97 arenas (`dsv41_plan.Plans` with `.within_wide` tail-aliasing via `aliasEngineForServing` / `makeArenaWithBorrowBudget`), skipping `dsv41_borrow.beforeForward` and holding no 1 GiB MLX decode pool (`dsv41_bill.billedParkedBytes` = `0`, `cooler.restCap` = `0`).
- DeepSeek's resident bill (`dsv41_source.sumBytes`) is page-rounded per weight mapping: a tensor from 1 MiB, and a DSpark stage's nine ragged
  regions each ([dsv41-memory](dsv41-memory.md#owned-weights)). Qwen's (`model.indexedResidentSplit`) rounds every
  tensor on a Cooler load, which reads each into its own region.
- qwen4_exp bills a warm request AFTER its restore, so a disk-restored buffer is live memory at the bill. The SSD
  tier fills buffers the slot owns (`LookupResult.slot_owned`), so its rows are credited like a checkout's: the
  first append grows each layer and its old rows are freed at that layer's eval window, which is all the bill keeps
  (`grow_coexist_bytes`). MiMo's ring restore is not credited. The restore itself runs unbilled, so it holds the
  restored KV plus one chunk ([engine-prefix-cache](engine-prefix-cache.md#basics)).
- Measured (Sushi-3bpw, kv8, `--ctx-size 262144 --prefix-cache-disk 20GB --prefix-cache-entries 1`, MTP on, a
  140,565-token SSD restore, one boot, `taskpolicy -a`, lock held, 2026-10-01): the peak over live memory at the bill
  is 1,534 MiB with a 2,328-token tail and 3,072 MiB with 9,144, against a credited bill of 9,425 / 9,641 MiB (11,430
  / 11,647 MiB uncredited). The grown buffers alone exceed the restored rows' 1,750 MiB, so those rows were freed
  before the peak.
- A warm restore whose buffers hold the prompt but not the reservation (seq <= C < R) is grown to R before the
  prefill's first chunk (`KVCache.growToReservation`, `KVCache.preallocateGlobalLayer`, and
  `qwen4_store.ensureQsaLayerFixed`), settling each replaced payload/QSA/score buffer with `mlx_pages.settleGrown`
  (`mlx.engine.trim()` on Cooler) so replaced buffers return to Metal instead of parking in Cooler's free list across
  layers. Likewise `kv_disk_restore`, `qwen4_disk_qsa.loadQsaHistoryFile`, `prefill_driver.restore`,
  `prefix_cache_commit` write-through/flush/spill, and checkpoint thinning trim Cooler's pool on exit. At a 128k entry,
  kv8: +170 MiB on qwen4_exp and +212.5 MiB on mimo_v2 over the bill without the grow; growing at the first decode step
  instead held every layer's old rows at once.
- **A cold prefill grows the request's cache to its reservation inside its first chunk** (the KV of every attention
  layer and the MTP head, and the QSA history): those buffers are the request's commit, billed at admission, so the
  chunk's pool cap rises by their exact bytes as they are made (`engine.roomFor`, taken once by the `mlx_pages`
  constructor that makes each, lint `cache-room`), not by its transient bill. Billed as scratch, a 40,388-token cold turn reserving 256,000
  more (Qwen STQ 4bpw, kv8: 12 layers x 312 MiB of KV) outgrew its 4,096-row chunk's ~3.1 GB cap with `PoolOverBudget`
  (r-68). The contract cell `a served cold prefill past the reservation floor...` holds it on both cuts.
- **A per-request buffer the bill prices at the reservation is reserved at it** (`DraftCache.reserve` beside
  `reserveRequestCapacity`): the MTP head's KV, billed at the reserved tokens but grown by the +25% policy, raised the
  cap at every grow (`roomFor`) and held 6.3 MB over the bill at 33,792 tokens on the cut, 140 MB at 98,304 (H1-2).
- **Historical pre-D97 forward pool-cap behavior (`#106`, `#112`, `r-70`)**: On served `ledgerArch` Cooler loads (`hy4flash`, `dsv41`, `qwen4`), forwards now run uncapped inside fixed D97 arenas (`core.beginNarrow` / `core.beginNarrowOn` / `core.beginWide`, and `dsv41_serving.zig` skips `dsv41_borrow.beforeForward` when `static_ledger != null`). The older per-forward pool-cap machinery (`core.budget`, `route.budgetWide`, `route.liftWide`, `dsv41_borrow.enterForward`) remains in `src/` only for off-ledger / test paths (`static_ledger == null`); `enterJoined` was removed. The historical findings that motivated the D97 arena migration:
  - A wide chunk's cap previously lasted to the next narrow forward (`arch_cooler.enterForward` / joined decode rows / grouped verify); grouped ticks that bypassed the seam ran under the last prefill chunk's cap (~291 MB over what was in use on the cut) and hit `PoolOverBudget` (`#106`).
  - A wide chunk's cap belonged to its model slot (`route.budgetWide`, `route.liftWide`), and lifting it on an engine turn of no model previously left the chunk's cap on the model's slot (`#106`, `#112`).
  - A turn of no model runs under no cap (`route.turnToModel`), restoring its owner's gate/cap at `Turn.end`.
  - Under `core.budget`, a chunk's cap counts from buffers in use rather than raw tensor asks (a restored 58,180-of-58,334 turn held 9,366 MB for 9,109 MB of asks — 257 MB of size-class rounding — causing `r-70` `PoolOverBudget` at 58 MB inside a 564 MB cap).
- A decode or verify forward past its cache's capacity grows it before it builds (`KVCache.growAhead`, from
  `model_handle.forwardWith` for forwards of up to 64 rows): one buffer at a time, each the kept rows joined to a zero
  tail, evaluated, and its old copy released. The release is `mlx.engine.trim()` on the engine's stream:
  `mlx_clear_cache` clears MLX's cache only, and the engine's pool kept every old buffer as a free one. Grown inside
  the forward, the zeros buffer of the whole capacity, the copy and the old buffer of every layer were alive at once.
- The eviction pass drains the GPU stream before it reads live memory: a command buffer in flight holds its inputs'
  buffers, so an eviction read early frees nothing and trips the shared-entry stop.
- **Concurrent arrivals are each billed against the SAME free memory** on their connection threads. The gated arch
  (qwen4_exp) re-bills live memory before each prefill in `runPrefill`; an ungated one (mimo_v2) is re-billed at the
  pending drain (`admitsWithinMemory`: live requests plus this tick's earlier admits). One that does not fit beside
  company waits in `pending` (`[admission] held`, which names what this tick's earlier admits were promised beside
  the free memory); alone it proceeds. Company is every admitted request whose slot is
  not freed yet (`Scheduler.live_hold`): a finished one awaiting its cleanup still holds its memory.
- **The connection thread refuses only what does not fit once every running request is gone** (`fitsOnceAlone`: what
  is free, what the hot cache gives back and what the running requests' bills priced them to hold, counted from
  admission until the slot's free, whichever list it is in: `Scheduler.live_hold`). A
  prompt short only of what they hold is logged `deferring until N running requests finish` and waits in `pending`;
  alone, its prefill evicts or refuses it by name. Every surface and arch bills here (`request_admission.checkAttentionMemory`).
- **An admitted request keeps its unallocated cache growth promised across ticks** (`Slot.growth_commit`, the bill's
  `commit`, released as the slot's resident cache reaches it): a later admission subtracts every live slot's
  outstanding share from its headroom. A request still prefilling owes more, its prefill's peak too: what its bill
  holds (`Slot.admitted_held`) less what is resident, since admission runs between its chunks
  ([the loop](server-lifecycle.md#the-loop)). Native GLM MLA grows row by row, so two short-prompt requests with large output
  limits otherwise both admit and together outgrow the box; a DFlash2 request reserves its capacity after prefill and
  owes nothing. A Qwen request commits its whole cache and state at their allocated capacity (`bills.cacheCommitBytes`,
  the 256-row step and, on Sushi Cooler, the pool's size class), priced at the width the request is admitted and
  reserved at (`AdmissionBill.chunk`), re-priced when the post-eviction re-ask moves that width
  (`slot_admission.growthCommitAt`), drained as it becomes resident; MiMo's is zero. The
  drain reads only the slot's KV as resident (`slotOutstandingGrowth`): the histories and the MTP head stay promised to
  the request's end, an over-hold of at most those terms and never an under-bill.
- **A request's whole reply is billed** (`bills.cacheCapacityTokens`): on Cooler the cache at its last row (the
  reservation), on MLX a long prompt's reservation, else the cache its decode grows to by the +25% steps. An explicit `max_tokens` that does not fit is refused by name: the refusal gives
  the bill, what is available and the largest `max_tokens` that fits (`requestContextRefusal`, on EXL3 packs and every
  arch with its own request bill: DeepSeek, GLM). The live
  364k session's Turn A, admitted at 13,269 MB under the old 8192-token headroom, bills 20,845 MB on MLX.
- **A refusal names only values its own bill admits**: the maximum context is the request's prompt and the longest reply
  that fits (the longest prompt alone when the prompt does not fit), and the bill prices every cache row the same way,
  the prompt's at the pool's size class as the reply's (`prefillRequestTerms`), so it holds what `cacheCommitBytes` does.
- **Every context the server names is priced at its dearest prompt/reply split** (`contextNeed`): the advertised
  context, an explicit `--ctx-size` the preflight admits, a load refusal's `--ctx-size` and a request refusal's maximum.
  Priced as a prompt alone, a maximum of 16,383 tokens was refused at 12,288 + 4,095, and an advertised 175,713 at 175,679 + 34.
  On Cooler, whose bill never falls as the prompt grows, the prompt alone is the dearest split.
- **A request's prefill phase, and its decode phase less its transient, never fall as its prompt grows within a context**, so its dearest split is the
  prompt alone, the longest prompt under the reservation where the cache starts reserving, or the longest prompt that still
  regrows (`longestRegrowingPrompt`), and one binary search names the maximum. A term the forward steps down as the prompt
  grows is billed at a ceiling that does not (`qsaBilledSheetCells`).
- The hot-cache budget is clamped at load and follows residency ([engine-prefix-cache](engine-prefix-cache.md#budget)).
- Context-overflow 400s name BOTH counts.
- **A freed reserved-KV slot goes back to the OS, not MLX's pool** (`deinitSlotsReturningPool`, and the prefill-end
  clear, both on `reservesKvCapacity`): the request-end clear runs before the slot is freed, so its KV parked there
  (MiMo: 1.6 GiB after a 128k request, 3.2 after 256k) and the next admission read it as spent.
- MiMo MTP adds a constant per-request and load-time reserve (`mimo_mtp.State.billedBytes`) for all three sliding head KVs, retained hiddens, and catch-up/concatenation buffers; it is zero with MTP off and never scales with context.
- **A vision encode is billed before it runs** (`request_media.towerFitFault`, `request_media.visionEncodeBill`), for the blocks the prefix
  restore leaves to encode, never the whole history: the largest block's tower
  scratch (`qwen_vision.encodeScratchBytes`: on Sushi Cooler the pool's exact buffers and the margin, on MLX fitted
  >= 25% over the measured peak) plus every block's float32 pixels
  and three bf16 copies of its soft-token rows (group outputs, video concatenation, request concatenation); past what
  the GPU has left it is a named 400. The tower evaluates per block and scores 512 query rows at a time, so the peak is
  one block's [heads, 512, N] sheets and rows; table in [qwen4-arch](qwen4-arch.md#vision-tower).
- **A vision encode is checked on the inference thread** (`runVisionEncode`, `vision_encode_available`), right before
  the tower runs and after the restore: a prefill's cache growth or an earlier encode's resident output may have taken
  the headroom, and the refusal is a named 400 (`MediaRefused`).
- **A streamed `--vision` load bills its tower in the ssd budget and proves its largest image beside it**: the load
  admits `budget + planned KV + largestImageEncodeBytes <= wired limit`; requests are still billed live as above
  ([engine-expert-streaming](engine-expert-streaming.md#vision)). The reserve prices the arch's own most rows
  (`arch_media.maxImageRows`: Hy4's newline row per merged row, DeepSeek's delimiters), never the newline-free cell count.
- **Qwen's tower is billed as it is held**: the load requantizes the tower's big matrices to affine 8-bit
  ([qwen4-arch](qwen4-arch.md#vision-tower)), so `indexedResidentSplit` bills 597,327,776 B, not the stored 897,862,112 B,
  to a resident load and to a streamed `--vision` ledger alike (the rule is `qwen_vision.quantGroupAtLoad` on the shard headers).
- **DeepSeek-V4.1's tower is billed in that term**: `dsv41_source.visionBytes` sums the pack's `vision.*`, `aligner.*`,
  `image_*` and each layer's `bias_vl` as the load holds them (the 322 requantized matrices as affine 8-bit g128 codes, `dsv41_vision.quantizedBytes`, the rest bf16 as stored, plus 40 f32 biases of 1,536 bytes on an STQ pack), so the
  `[expert-stream] ssd budget` line reads `vision 0.50 GB` by default (`0.00` under `--no-vision`, or with `vision: false`);
  a load without the tower bills 0 and leaves those tensors unread. A request's encode is `dsv41_vision.encodeScratchBytes`
  (activations of the widest block, the 512-query score sheet and the aligner, a bound for the 9,198 patches a 1024-token
  span can hold) plus the f32 patches and three copies of the 5120-wide span rows.
- **A video's block is ONE temporal group**, never the whole video: `forwardVideo` encodes and evaluates each group
  alone, so the bill grows linearly with the group count (the old N^2 over all groups billed 79 GB at 8x46x82).
  Measured peak (pixel upload to evaluated output) = one group's scratch + all pixels + the earlier groups' rows:

  | video (t x h x w patches) | peak | old bill | bill | bill / peak |
  |---|---|---|---|---|
  | 1 x 46x82 | 1249 MB | 1626 MB | 1658 MB | 1.33x |
  | 2 x 46x82 | 1277 MB | 5.6 GB | 1696 MB | 1.33x |
  | 4 x 46x82 | 1333 MB | 20.6 GB | 1771 MB | 1.33x |
  | 8 x 46x82 | 1445 MB | 79.1 GB | 1922 MB | 1.33x |
  | 2 x 24x42 | 172 MB | 590 MB | 246 MB | 1.43x |
  | 8 x 24x42 | 217 MB | 6.3 GB | 306 MB | 1.41x |
  | 2 x 96x96 (1536² cap) | 6237 MB | 30.3 GB | 8270 MB | 1.33x |
  | 8 x 96x96 (1536² cap) | 6648 MB | 460 GB | 8822 MB | 1.33x |

  `qwen vision ubench` on `242a5545` plus this change, Sushi-3bpw tower, random pixels, 3 passes (the image rows'
  peaks reproduced to the MB), `taskpolicy -a`, GPU lock `video-bill`, 2026-09-25; pinned by `visionEncodeBill covers
  each measured video peak`.

GLM source-FP8 packs retain one byte per E4M3FN weight and four bytes per 128×128 tile
scale. The selected tensor payload bill includes those grids. They share MiMo's `fp8_block`
GEMV/dequantize path. Beyond its 16-row GEMV limit, `glmFp8DequantScratchBytes` charges
all FP8 projections in the largest pending layer, times the native evaluation window.
For GLM-5.3's default two pending layers this is 576 MiB; decode adds no dense weight copy.
Resident GLM also honors an explicitly raised `iogpu.wired_limit_mb` ceiling, retaining the
same configurable 8 GiB reserve as Qwen and MiMo. An unchanged system limit retains the
physical free-memory ceiling.

GLM uploads only indexed payloads from one shard at a time, preserving their stored
dtypes. It closes each shard before opening the next. Each tensor is read through a page-aligned
window on an `F_NOCACHE` descriptor (`model.readTensorArray`): file offsets, lengths and destinations
are page-aligned. `expert_io.IoPool` uses direct reads for aligned spans and reusable 2 MiB aligned scratch
per worker for unaligned spans, at most 16 MiB per pool. Strided coalescing keeps its separate bounce
buffers, and FP8 validation still runs on the final payload. EOF may shorten padding, never payload.
The mappings are imported without another full-weight copy. Historical measurements of the aligned reader,
same settings, H N H N per pack, sequential aligned reads → the
overlapped reader: GLM upload 13.6/13.9 → 9.0/8.8 s (listening 18.4/15.9 → 12.1/10.7 s), Qwen 4bpw 12.0/10.5 → 9.5/7.7 s
(14.8/12.3 → 11.9/9.3 s); no compression or swap in any arm.
Four workers instead of one read-ahead thread, file cache evicted before each arm: GLM upload 9.0/9.3 → 8.0/8.0 s
(listening 11.7/10.9 → 10.4/9.5 s); Qwen 4bpw against `mlx_load_safetensors` 6.7/6.7 vs 7.0/7.2 s (listening 8.3/8.2
vs 8.7/8.6 s), compressor +4.4/+5.5 GB vs 0. Read
through the file cache, the ~90 GB upload filled it and macOS compressed the weights already uploaded (not yet wired)
rather than drop it, then decompressed them when the wired limit applied: on a busier box, that compression is swap.
Sushi-2.4bpw, `serve` defaults, `taskpolicy -a`, lock held, 2026-10-08, ~90 GB free at start: compressor +59.0 GB →
+0.6 GB, file cache peak 64.2 → 21.7 GB, listening 22 → 15 s, warmup 5.6 → 0.16 s (the loader at `3f3ff7bc` → the aligned read). MiMo's
source trunk (`mimo_source.readTensor`) and every `model.loadSafetensorsFile` shard (Qwen, streamed trunks) read the
same way; the latter no longer goes through `mlx_load_safetensors`, whose descriptor cannot take `F_NOCACHE`. Qwen3.8-Flash-Next-Sushi-4bpw
(64 GB resident), same settings, A F A F: compressor +5.7/+4.3 GB → +0.0/+0.0 GB, no swap either way, listening 12/8 s →
13/10 s (`mlx_load_safetensors` → sushi's own aligned reader).

Landing A/B of the merged loader (`39e546a4` vs its base `d28a87ee`, first run then four reruns; `serve` defaults, `taskpolicy -a`,
one GPU lock per boot, M5 Max 128 GB, 2026-10-10). To `[kv-cache]` is the weight-upload phase, Listening the full
boot, Warmup the first-prompt weight warmup, Compressor the memory-compressor growth during the load:

| Pack        | Arm  | To `[kv-cache]` | Listening | Warmup  | Compressor |
| ----------- | ---- | --------------: | --------: | ------: | ---------: |
| Qwen 4bpw   | main | 5.36 s          | 8.30 s    | —       | +4.3 GB    |
| Qwen 4bpw   | PR   | 7.27 s          | 11.65 s   | 949 ms  | +0.2 GB    |
| GLM 2.4bpw  | main | 14.25 s         | 22.18 s   | 6219 ms | +57.3 GB   |
| GLM 2.4bpw  | PR   | 9.47 s          | 12.23 s   | 1427 ms | +6.7 GB    |
| MiMo 2.3bpw | main | 14.95 s         | 25.67 s   | 843 ms  | +56.1 GB   |
| MiMo 2.3bpw | PR   | 9.56 s          | 15.06 s   | 859 ms  | +4.6 GB    |

Qwen 4bpw, the four reruns: main 5.26/5.25/5.22/5.27 s to `[kv-cache]`, listening 10.00/9.28/8.99/9.14 s, warmup
543 then 80/81/80 ms, spec-warmup 3.04/2.73/2.67/2.66 s, compressor +3.5 to +4.0 GB; PR 6.66/6.74/6.58/6.69 s,
listening 10.67/9.96/9.72/9.89 s, warmup 683 then 88/85/86 ms, spec-warmup 2.82/2.63/2.55/2.61 s, compressor
+0.2 then 0. Qwen pays ~1.4 s of upload (per-tensor page-mapped reads instead of one bulk MLX read) for a
compressor at ~zero; GLM and MiMo win on time and compression alike, ~57 GB of load-time compression down to <7 GB.

MLX lazy safetensor Load nodes
kept one descriptor per shard alive until evaluation, so the 566-shard affine pack
exceeded macOS's default 256-handle terminal limit despite a successful memory
preflight. The bounded reader also reports descriptor exhaustion separately from
missing files. A 300-shard regression runs with a 128-descriptor soft limit.

<a id="transient-cap-billed-for-deepseek-v41"></a>
## Transient cap (legacy `--ds41-mlx-engine` / pre-D97 DeepSeek-V4.1)

On legacy `--ds41-mlx-engine` (`ds41_cooler: false`, cut in Sushi 2.0) and pre-D97 off-ledger (`static_ledger == null`) loads, MLX can be capped on the bytes it allocates itself, imported weights left out
([engine-mlx-gotchas](engine-mlx-gotchas.md#transient-cap)): no flag, off until a DeepSeek MLX phase installs it. Each
phase installs `active - imported + (its bill + the decode pool)` (`dsv41_borrow`) and the bill IS that cap: `Config.forwardCap` for a
prefill chunk or a decode and verify forward, `visionEncodeBill` for an image encode (`dsv41_flags.zig` `enterVision` / `leaveVision` / `unloadModel`)
([dsv41-memory](dsv41-memory.md#transient-caps)). A refused allocation fails the request as `TransientCapExceeded`,
a named 503. The pool is inside the cap, so a prefill's pool is no separate bill. A request's end lifts it.
`SUSHI_TRANSIENT_PEAK=1` logs the peak per phase, which the caps were sized from. On default **Sushi Cooler** (`bills.ledgerArch`, `src/dsv41/arch.zig`), `dsv41_flags.zig` skips `unloadModelMlx` / `enterVisionMlx` / `leaveVisionMlx` and forwards execute inside pre-allocated D97 static arenas without `TransientCapExceeded` or MLX's 1 GiB decode pool.

## Observing memory

`/props` reports `memory.active_bytes`, `memory.peak_bytes`, `memory.cache_bytes`, `memory.process_active_bytes`, `memory.process_peak_bytes`, `memory.process_metal_bytes`, `memory.ledger` (on static-ledger loads, where `memory.active_bytes`/`peak_bytes` reflect the ledger sum/peak while `memory.process_*` keep process-wide readings), and `batching`; RSS is blind to Metal.

### GPU memory readers

`gpu_mem.peakBytes` is MLX's peak plus the engine's pool at its fullest (`core.poolHeldPeak(.process)`), the mappings it wraps (`core.mappedTotal()`), and the static arena (`core.arenaTotal()`); `resetPeak` starts both again, each from what it has in use (MLX's own
reset starts from zero, so `mlx.mlx_get_peak_memory` reads at least MLX's active bytes). `/props`, `sushi kld`, the prefill trace
and `[fwd-ubench]` read it, and `[transient-peak]` adds the pool's high-water of the phase. The engine's pool keeps two
high-waters, in use (`poolPeak`) and held, free buffers included (`poolHeldPeak`, what Metal counts); `peakBytes` and the
line's `held_gb` read the held one.
`gpu_mem.activeBytes` is MLX's active bytes plus `gpu_mem.engineHeld().total()` (`EngineHeld.pool + EngineHeld.mapped + EngineHeld.arena`): the engine's pool buffers bound to live tensors (`core.poolTotal() -| core.poolFree()`), the mappings it wraps as buffers of its own (`core.mappedTotal()`: a Cooler load's weights and expert slabs, which MLX then no longer counts), and the static bill's arena (`core.arenaTotal()`, held from a planned load's end). `EngineHeld` (`gpu_mem.engineHeld()`) also tracks `.free` (`core.poolFree()`) and `.aliased` (`core.aliasedMappedTotal()`: `MTLBuffer.allocatedSize()` of live `wrapMappedAliased` buffers over already-counted backing pages, excluded from `.mapped` and `.total()` so `MTLDevice.currentAllocatedSize` deltas can subtract Metal's double-count). `gpu_mem.cacheBytes` is MLX's cache plus the engine's free buffers (`pool_free`). Not
`pool_asked`, which leaves out the size-class rounding the Metal buffer holds. A free engine buffer is held by the
process and reusable only by the engine, which gives it back under its budget (`core.budget` on off-ledger loads), as MLX gives back its
cache. Both are safe off the inference thread: the engine publishes `pool_bytes` and `pool_free` (plus `arenaTotal` / `mappedTotal`) via atomics where
the engine changes (`core.poolTotal`, `core.poolFree`), while `core.stats()` is a plain read of state the inference
thread writes. GLM, MiMo, Qwen and DeepSeek on MLX never make an engine buffer, so their readings are MLX's own. A
tensor lent to MLX is in both counters, so the sum errs high.

- **Through `gpu_mem`** (count the engine): every bill and admission read in `bills.zig` and `bills_machine.zig`, `dsv41Headroom` (it adds
  nothing of its own), `visionEncodeAvailable`, the load preflight, the gauge sampler (`mlx_active_bytes`,
  `mlx_cache_bytes`, the history ring), `/props` (`memory.active_bytes`, `memory.cache_bytes`, `memory.process_active_bytes`, `memory.process_metal_bytes`, `memory.ledger`), `sushi kld`'s memory report, the
  `[prefill-trace]` line, the GPU floor (`measureGpuFloor`, `refreshIdleGpuFloor`), and every peak through `peakBytes`
  (`/props` `memory.process_peak_bytes` and off-ledger `memory.peak_bytes`, the process's high-water since the load, never one request's; `[prefill-trace]` `peak_bytes`).
- **MLX direct, on purpose**: the DeepSeek transient cap (`mlxSetTransient`), which limits MLX's own allocator; `[transient-peak]` pool_gb, MLX's pool; tests
  that measure what an MLX op allocates.
- A new reader of the GPU's bytes goes through `gpu_mem`; a raw `mlx_get_*_memory` is for MLX's own allocator only.
- **A promise counts the lent decoder pools in use** (`gpu_mem.lentBytes`, `bills_machine.promisedActive`): DeepSeek's pools a
  prefill released leave the active bytes until their lessee's read-back takes them back, so admission (every
  model's), the live headroom, the load's fit, the hot-cache budget and the auto-context and prefill chunk a load pins
  (a pin outlives any lease) add them; only the lessee's own reading (`bills.leaseHolderHeadroomNow`, `dsv41Headroom`)
  counts them free, its own model's alone (`ModelConfig.expert_lent_bytes`); a request bill and a chunk's width cost both
  net the model's own lent pools (`bills.lendableBytes`) against that held-off reading. A promise reads the active bytes only through `promisedActive` (lint `promise-active`). Each
  engine publishes what its releases moved in admission's reading (`Engine.lentOutstanding`: the active bytes, MLX's
  and the engine's, as each pool leaves, on every exit that leaves it lent), a buffer parked in its free list twice,
  since the credit reads it and the read-back reuses it.