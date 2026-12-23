# The engine of our own (`src/tensor/`)

The engine of our own ships as **Sushi Cooler**: users see that name in Settings, `--help`, load logs, and release notes; code and internal docs keep their file and symbol names.

Sushi Cooler runs decode, prefill, vision, and sampling directly on our own Metal queue (`src/tensor/`), behind `src/tensor.zig` (and via native zero-MLX `src/tensor/api.zig`) so shared trunk and model code speaks one stream seam. Core implementation splits across `src/tensor/{types,core,pool,pass,storage,route,ops,kernel,stock,matmul,quantized,gather_mm,attention,reduce,sort,scan,random,chains,loop_ops,packed_copy,pipeline_cache,pipeline_registry}.zig` and `src/tensor/plan/`.

## Stage timing

`SUSHI_REP_STAGE` and `SUSHI_REP_N` repeat selected dispatches inside their existing pass. The scheduler orders copies with device barriers and holds input, output and arena dependencies through the last copy. There is no added host wait. The timing delta includes ordering costs and covers only the wired kernel paths. Avoid combining with `SUSHI_ENGINE_KERNEL_DOUBLE`. Repeats are suppressed during `.real`/`.dry` plan recording and while an indirect dispatch gate is open.

The GDP probe reuses the result buffer with state stores disabled by a Metal function constant. Only the last dispatch commits the recurrence. Dry discovery includes both pipelines with the same buffers and no repeated GPU work.

## Where it serves

Every supported architecture runs exclusively on Sushi Cooler with no per-forward fallback: a failed engine forward fails the request. `cooler_side.formatGap` (`src/cooler_side.zig`) delegates to an arch's optional `coolerGap` hook to reject unsupported checkpoint formats before loading weights.

| Architecture (`registry.zig`) | Engine side & forwards |
|---|---|
| **Qwen3.8-Flash-Next / Qwen4** (`qwen4`) | **Cooler-only**: STQ and BF16 checkpoints, decode, MTP draft/verify, prefill, Qwen3-VL vision, sampling; static ledger (`ledgerTerms`) |
| **DeepSeek-V4.1** (`dsv41`) | **Cooler-only**: STQ and release FP8/MXFP4 layouts, decode, DSpark draft/verify, every prefill chunk, vision, sampling; static ledger (`ledgerTerms`) |
| **Step-5** (`step5`) | **Cooler-only**: every forward (decode, MTP-3 draft/verify, prefill, vision, sampling); static ledger (`ledgerTerms`) |
| **Mistral 5** (`mistral5`) | **Cooler-only**: every forward (decode, draft/verify, prefill, vision, sampling; FAST6-G1/FAST8/PAIR1); per-hook `billing_traits` |

- **Quantized & gathered matmuls on Cooler:** `src/tensor/quantized.zig` runs `quantized_matmul` (`affine` 2–8 bit, `mxfp4`, `mxfp8` including 3D `mxfp8` `batch_1` for DeepSeek `wo_a`; `float32` delegates to `dequantize + matmul`) and `gather_qmm` (`m == 1` via `gatherQmv` or sorted `gatherQmmRhs`; `m > 1` and `float32` refused). `src/tensor/gather_mm.zig` runs dense `gather_mv` for `m == 1` and refuses `m > 1` and `gather_mm_rhs`.
- **Vision & image splicing:** Vision towers on Cooler loads run wholly on Cooler (DeepSeek/Qwen requantize BF16 towers to affine 8-bit g128 at load unless `--vision-bf16`; Step-5/Mistral 5 serve weights as stored). Image-row splicing runs on Cooler with zero MLX calls. An unported tower fails a Cooler load with `error.VisionTowerNotPorted`.

## A prefill chunk on the engine

Every prefill chunk width (including state-only `extendState`) runs on Cooler, with zero MLX ops: slabs, views, and spilled union workspaces are all engine tensors.

- **Staged fill & fill-mark safety (`src/tensor/pass.zig`):** Because Cooler encodes each op immediately into the open pass (unlike lazy MLX), streamed wide chunks cannot hand the GPU the whole pass before expert groups land. `fill_marks` marks each active write range (`PageSlab.tryBeginFill` / `Staged.marks`, up to 2,048 concurrent slabs) and `commitPass` rejects any pass binding marked bytes with `ReadsFillingSlab` (`refuseFillingReads` rewinds bound buffers' pass stamps so pool buffers do not deadlock). With no fill in flight, the check is one atomic load.
- **Rate-grouped streaming overlap (`rate_groups.moePrefillStaged`, `StqStream.applyScored`):** `Engine.stageScales` → `stageGroup(g)` → submit group `g` (`mlx.engine.submit`) before host reads group `g + 1` → `stageEnd`, overlapping GPU execution with SSD reads (`StqStream.held_at_read == 0`). Range-marked stages let passes bind landed groups while blocking unread ones.
- **Static plan arenas (`src/billing/ledger_plan.zig:ledgerArch`, `src/tensor/plan/`):** `dsv41`, `qwen4`, and `step5` serve on `ledgerArch` with pre-allocated narrow/wide/encode plan arenas (`restCap == 0` in `src/arch/handle.zig`; `dsv41_serving.zig` skips `dsv41_borrow` whenever plans or a static ledger are active). Shared plan primitives live in `src/tensor/plan/{fixed_ring,probe_driver,arena_host,sample_arena,sample_binding,encode_media,plan_api,plan_region}.zig` (`plan_region.Walk` uses a flat `[]Place` slice and `Fit.untake` is allocation-free). During dry planning, `core.holdDryStorePool` / `releaseDryStorePool` recycles dry `Store` structs (draining automatically on `core.endRecording` when unheld) and `core.zig` fast-paths `dry_on` in bind/dispatch; `dsv41_plan.zig` adds `DryStateCache` + `DryProbeAblation` (`envelope_arch = "dsv41-halves-v4"`) so cold sweeps stay fast and ablated narrow forwards stay on the D97 arena (`0 PlanEscape`). Served chunks set `skip_lm_head` so unread logits are never allocated; `sushi kld` reads full-chunk logits off the static ledger.

## The seam

- **Stream decides the side; refusals are named.** Ops on `engine.stream()` run on Cooler; unported ops or dtypes return `core.refusing` (`[engine] <op>: ...`, lint `refusal-unnamed`), never falling back to MLX. Dtype promotions follow `src/tensor/dtype_rule.zig`. While `engine.active` is set, any MLX stream is refused by name.
- **Tagged handles & host-array fallibility:** Engine handles carry a low-bit tag; streamless makers construct engine tensors while `active` is on. Unlike MLX, Cooler host makers (`mlx.newData`/`newInt`/`newFloat`/`newBool`, `host_side.made`) can fail with `error.HostArrayRefused` when the pool refuses allocation (lint `host-maker-unchecked`).
- **Ownership across `try` & hand-offs:** Every array populated by a checked call must have an owner (`errdefer` or slot) before the next `try` (lint `array-unowned-across-try`). Functions taking ownership of a handle must consume it on error paths too (`Trunk.spliceVisionRows`). Best-effort MLX fallbacks never silently decline on Cooler (lint `error-fallback`).
- **Scope ownership (`src/tensor/route.zig`, `src/arch/handle.zig`):** `enable`, `makers`, `unsealed`, `enter`, `turnTo`, `hold`, and `unhold` are RAII guards; no other file mutates `engine.active` / `engine.enabled` (lint `scope-state`). A Cooler load holds the engine scope via `arch_handle.LoadScope` (lint `engine-lifecycle`) and releases it via `arch_handle.engineHoldEnd` (lint `engine-hold-end`), which drops Trellis host arrays (`sushi_trellis.dropHostArrays`) and clears any active pool cap when the last hold ends.
- **Zero-MLX execution (`src/tensor.zig`, `src/tensor/route.zig`):** `mlx-extern` lint forbids any `extern fn mlx_*` / `@extern("mlx_*")`. Under a Cooler hold:
  - `arch_handle.turnFor` (`engine.turnToModel(true, &m.ptr.cooler_budget)`) installs each loaded Cooler model's pool budget slot and gate for its unit of work.
  - Per-side caches (`sushi_trellis.side_cache.SideCache`, `dsv41_projection.dir_cache` via `dropSide` / `arch.runtime_traits.drop_host_arrays`, `arm_trial.Verdict`, mirrored `Config.last` / 16-entry kernel instantiation cache) keep per-side state disjoint.
- **Kernel arm trials (`src/arm_trial.zig`):** `arm_trial.run` runs on the load's stream with host-generated inputs (`trialValues`). On Cooler, a failed trial launch fails the load. Verdicts are stored per side.
<a id="crossing-between-the-two"></a>
- **In-place ownership & aliasing:** `slice_update` writes in place when `core.sole` holds (never across broadcast axes or read-only mapped weights); non-sole or strided destinations copy before writing.

### Tensor Parallelism over Thunderbolt 5

- Direct JACCL transport posts receives for peer padded wire length, reserving fixed-size readiness receives per 2-payload window. On macOS, TB5 (`en3` / `rdma_en3`) runs RDMA cleanly while remaining in `bridge0`.
- All ranks hash `sysctl iogpu.wired_limit_mb`, `--wired-margin-gib`, and KV-offload settings into `tpConfigDigest`; mismatches fail immediately at startup handshake with `SushiTpConfigMismatch`.
- On 4 ranks, BF16 sums `<= 32 KiB` and single-buffer gathers run as one padded exchange (ARMv8.6 `FEAT_BF16` or bit-identical software path for non-NaN). Decode's 5,120-element hidden-row sum uses a dedicated fixed-slot second QP (two 10,240-byte receives per peer, no readiness credit), falling back to the credit mesh if any rank cannot open it.
- Verify on physical hardware with `zig build test-host -Doptimize=ReleaseFast -Dtest-filter="two TB5 ranks"` (`MLX_WORLD_SIZE=2`) or `"four TB5 ranks"` (`MLX_WORLD_SIZE=4`).

## Metal rules the engine follows

- **Eager execution:** Cooler runs every op immediately (unlike lazy MLX). Never build unread views (e.g. Qwen packed KV uses `KVCache.updatePacked` and materializes dense pairs only on arms reading `DenseKVView.dense`; served prefill sets `skip_lm_head`; deferred host leaves like `qwen4_hc.pleEmbedding` must be filled before dispatch).
- **Fused chains match MLX rounding (`src/tensor/chains.zig`):** Fused elementwise chains round every intermediate (`$0(float(a) * float(b))`) and take `bf16`/`f16` only (f32 could contract into FMA). Cooler compiles zero MLX closures.
- **Precise host synchronization (`core.hostRead` / `core.hostBytes`):** Host reads wait only for the pass that **wrote** the bytes (never the whole queue); host writes wait for every pass that **binds** them. Hand over a sampled token's writing pass before encoding the next forward (`qwen4_hc.handOverIdsWriter`).
- **Dependency-level barrier scheduling (`metal.Recorder`, `src/tensor/pass.zig`):** Dispatches are held with read (`bind`) and write (`bindOut`) sets, grouped by dependency level, and encoded level-by-level with one barrier per level. Disjoint row writes (`launchInto` / `launchDisjoint` / `bindOutDisjoint`) run concurrently and synchronize at the next reader. Untracked buffers synchronize across passes via fences.
- **Pass commit cadence & Metal 4 fault recovery (`src/tensor/pass.zig`, `src/metal.zig`):**
  - After a host wait, the first 4 dispatches submit immediately and subsequent kicks double without waiting for the GPU to drain (avoiding 60–70 us idle-queue start latency). Never submit a layer early via stray async evals.
  - Load and wide passes commit after 512 dispatches even on a busy queue. Open passes also commit once freed-but-still-bound bytes reach `pass_freed_cap` (64 MiB).
  - Metal 4 waits poll fault feedback every 250 ms if the shared event stalls, preserving diagnostics on the failed request. Timed-out passes whose `done_event` has not yet signaled cap `Scheduler.done` (`timeout_done_cap`) until `!metal.hasInFlightTimeout()`, preventing `drainRetired` / `Pool.evictFor` from freeing in-flight GPU buffers. Reuse requires full drain, empty quarantine, clean feedback, and a 2-second probe; otherwise Cooler probes a fresh Metal 4 queue, then falls back to Metal 3 once. Old queues retain residency sets until callbacks settle.
- **Last-arrival counter page (`core.counterPage`, `kernel.launchCounted`):** 8,192 zeroed words held outside the pool (first 256 words counters, rest scratch), bound read-write so counted launches serialize cleanly without cross-threadgroup spinning.
- **Residency & mapped weights (`src/metal.zig`, `src/tensor/storage.zig`):** Every buffer lives in a queue-attached `MTLResidencySet` (`addResidencySet:`, capped at 5% of working set, 64 MiB floor, max 32 sets; buffers above the cap get their own set). `.pool` sets (including `sets[0]` and Metal 4 param staging) never call `requestResidency`; static `.mapped`/`.arena` sets only call `requestResidency` within `wired_cap_bytes` (`min(recommendedMaxWorkingSetSize, iogpu.wired_limit_mb)` less `max(10%, 1 GiB)` headroom, also bounded by `currentAllocatedSize`) and spill overflow into queue-attached unwired sets. Pool buffers and wrapped weight/slab mappings (`core.wrapMapped`) never share a residency set (unless all 32 sets are saturated). Idle warm ticks run a 4-byte pass (`core.touch`) to prevent 30 s residency eviction; `freeAlias`, `releaseMappedSlab`, and batched `drainRetired` always call `metal.commitResident` before invoking `NoCopy` unmap callbacks. Unmapping a slab closes open passes first (`mlx.engine.close()`).
- **Pool allocator & budgets (`src/tensor/pool.zig`):** Whole-page size classes (16 per octave, `< 1/16` rounding), atomic `poolTotal`/`poolFree` published to `gpu_mem`, and a configurable `free_cap` (`applyPoolFreeCap`). Under `core.budget`, trims evict largest free buffers first and wait only for `pendingFrees` (the oldest pass needed to get under cap) rather than draining the whole queue; if still over cap, the op returns `PoolOverBudget`. Persistent allocations between forwards request space via `core.room` / `engine.roomFor` (or `uncapped`/`capped` for SSD restores). Each model keeps its own `cooler_budget` slot (`engine.turnToModel`).
- **Views, alignment, scalars, in-place ops:** Reshapes stay zero-copy views (`ops.viewStrides`); strided elementwise uses 32-bit indices `< 2^31` (`_g3` for `<= 3` axes). Packed `take` / `concatenate` require 8-byte aligned addresses including slab/view offsets. Float scalars are constructed on host in target dtype (`tensor_util.scalarOf`, zero dispatches). `matmulInto` and `launchInPlace` settle pending updates and copy shared/strided destinations before writing. `ops.zeros` skips zero-fill on fresh device buffers (`Store.known_zero`), and `ops.reserve` allocates unwritten row stores.
- **No dangling passes or stale config caches:** Every thread closes open passes before autorelease pool drain (`core.close`). Config caches build before replacing/freeing slots (lint `config-free-stale`).

## Load

- **Owned weights & parallel I/O:** Cooler loads wrap mapped weights (`model.wrapRegion`) and copy small/built tensors (`readTensorArray`, `ownBuiltWeights`) into owned regions so weights never consume the forward pool cap. Resident weights load in parallel via `expert_io.preadBatch` (up to 8 workers, 16 MiB chunks, zero bounce copies); rate-grouped expert engines fill via `expert_stream.bulkFillGrouped` overlapped with manifest settle and model init, followed by `mlx.engine.touchSync()` before serving. Every load logs `[load]` phase timings.
- **Warmup & sealing (`src/cooler_warm.zig`, `src/model_load/warmup.zig`):**
  - Cooler loads run zero MLX warm forwards (`warmKernelsFor` skips `scope == .mlx`).
  - `cooler_warm.warmServed` warms narrow/wide edges, billed `longest` (`WarmOverBill`, bounded by `bills.widestChunkAdmitted`), `archWarmPackedGather`, joined decode/drafter rows (`joinedRounds` / `joinedRows`), image splice / M-RoPE (`spliceAhead` / `imageRequest`), penalties/copies (`makeCopiesAhead`), and `warmSamplerPipelines` (native logits dtypes, `sampler_draw` on engine streams, `shiftRows` for `int32`/`int64`, `probsAtLastPos` / `probsAllPositions`). Arch warms also pre-compile `dsv41_markov_row_{only,masked}` (`warmOwnMarkovRow`), `dsv41_abl_proj` (`makeWarmPipelines`), and Mistral 5 `FAST8` / `FAST6-G1` / ragged MXFP4 pipelines (`warmFast8Pipelines`). On streamed loads, non-`longest` stages set `Engine.setWarmCacheOnly(true)` to avoid throwaway SSD reads.
  - `matmul.completeFamily` (keyed by `(dtype, use_nax)`) prepares every tile variant across all four layouts on worker threads before seal. Threshold-gated paths (e.g. long-context index scans, split-K attention steps) are warmed by temporarily lowering thresholds rather than waiting for long prompts.
  - A failed warm fails the load (`warmLoad`). Completed warms seal the engine and trim transients (`warmEnded`); teardown before warm completion restores `Trunk.warm_seal`.
  - **Late pipelines:** Any pipeline created after seal logs `[engine] compiled inside a request` (target: `0` on release packs) and fails unit tests (`core.noteLate` / `route.leftByTest`, unless `test_skip_warm` or `allowLatePipelines`).

<a id="dry-makes"></a>
- **Dry pipeline discovery (`core.dry_makes`):** Normal dry plan recordings make no pipelines (`core.dry_pipeline`). With `core.dry_makes = true`, kernel sites create and cache real PSOs while dropping GPU dispatches — used by `warm_dry_pipelines` (e.g. `dsv41_plan.makeGroupPipelines`) to warm covering shapes without running throwaway forwards or SSD fills. Caches must store real pipelines (`stock.kernelMade`), never the dry handle.

<a id="sushi-metallib"></a>
### Precompiled kernels (`sushi.metallib`)

Every Cooler kernel — stock Metal ops, generated `ops`/chains, and all shared, Trellis/STQ, and per-arch custom kernels — ships precompiled in `zig-out/lib/sushi.metallib` (`build/metallib.zig:addSushiMetallib`). Cooler never calls `newLibraryWithSource` at runtime and never loads `mlx.metallib`:

- **Layout (shipping units):** 16 lean stock units in `src/tensor/metallib/*.metal` (`-fno-fast-math`), 1 whole-file unit (`fence`), and generated shipping units emitted by `gen-metallib` (`src/metallib_gen_main.zig`, `-fmetal-math-mode=safe` with `mlx_bf16_math.metal` preamble): shared/Trellis/NAX/ops shards + per-arch `arch_{dsv41,mistral5,qwen4,step5}_simd` units. `build/metallib.zig` defers the 17 short stock `.metal` compiles behind `gen_run` (Wave-1 scheduling). Test/ubench kernels (`test_specs`) compile into a separate `test_kernels` unit stitched only into the test/ubench library (`with_tests`). See [metallib-trim-plan](metallib-trim-plan.md).
- **Catalog & function constants:** Register custom kernels in `src/tensor/metallib_shared.zig` (22 domain MSL leaf files in `src/kernels/msl/*.zig`), `src/tensor/metallib_trellis.zig`, or `src/<arch>/metallib.zig` (discovered via `src/arch/registry.zig`). Default to `fc_int` / `fc_bool` / `fc_dtype` / `fc_io_dtype` over `.ct_int` / `.ct_bool` ([function-constant design rules](engine-kernels.md#function-constant-design)); mark MPP/NAX specs `.nax = true`. Unregistered kernels fail with `error.MetalCompile`.
- **Completeness & codegen gating:** `stock metallib` in `src/tensor/stock_test.zig` walks `metallib_spec.visitOps` and `metallib_catalog.visitAll` to verify every kernel resolves. Each `.metal` unit compiles directly to its own `.metallib` in parallel and stitches via `xcrun metallib --split-module-without-linking`. Only `gen-metallib` sets `build_options.metallib_codegen = true`.
- **Discovery (`src/metallib_path.zig`):** Checks `SUSHI_METALLIB`, then `lib/sushi.metallib`, `../lib/sushi.metallib`, and `sushi.metallib` beside the resolved image (`dladdr` + `realpath`; test binaries also check `../../../zig-out/lib/sushi.metallib`). Never falls back to `mlx.metallib`.

<a id="the-pipeline-manifest"></a>
### The pipeline manifest and binary archive

Cooler persists warm state under `~/.sushi/cache/pipelines/` (`src/pipeline_manifest.zig`, `src/arch/cooler_pipelines.zig`, `src/tensor/pipeline_cache.zig`):

1. **Manifest (`<scope>-<build>/manifest.bin`, magic `SUSHIPLM`, v3, trailing SHA-256):** Records every `stock` / `stock_flags` recipe (`sushi.metallib` function + bool/int FCs; legacy `.source` recipes are rejected with `error.MetalCompile`) plus `marker` recipes (`served warm`, `vision tower`, `step5 arch warm`, `dsv41 arch warm`, `qwen4 trunk warm`, `qwen4 spec warm`) indicating completed warm scopes.
   - `scope` (16 hex): pack identity + runtime/quant/env knobs (`recipe_env` in `cooler_pipelines.zig`).
   - `build` (16 hex, `buildKeyForArch`): manifest version, per-arch deterministic `engine_digest` (`build/engine_digest.zig`, independent of Mach-O `LC_UUID` so unrelated rebuilds keep `.same` hits), `sushi.metallib` SHA-256, GPU arch, and OS build.
2. **Binary archive (`archives/<scope>-<archive_build>.bin`, `MTLBinaryArchive`, with per-build `archive.bin` fallback):** Persists compiled GPU machine code keyed by `addArchiveBuild` (archive version, `sushi.metallib` SHA-256, GPU arch, OS build — excluding `LC_UUID` and `engine_digest` so Zig-only rebuilds reuse compiled GPU machine code). Written atomically whenever missing or after `Report.archive_missed > 0` / recipe growth.
3. **Plan envelopes (`<scope>-<build>/<32-hex>.plan.bin`, magic `SUSHIPLN`, trailing SHA-256):** Shared across static-bill Cooler archs (`loadPlanEnvelope` / `savePlanEnvelope`) to persist narrow/encode/wide arena needs and arch-private payload (e.g. latched GPU kernel grants) on trusted warm loads (bypassed under `SUSHI_VERIFY_PLAN=1`). DeepSeek D97 envelopes can carry forward across builds when the host source/pack/GPU/OS digest matches and the prior build's manifest loads cleanly.
4. **Load lifecycle:** `beginPipelinesAsync` overlaps manifest/archive preload (up to 8 worker threads, skipping recipes already in `stock`) with weight I/O. Same-key loads install preloaded PSOs (`0` `[engine] compiled` lines) and skip warm forwards whose markers match. Different-build loads preload the newest sibling manifest from AIR, run the full warm, write the new directory, and prune stale builds/orphans (`orphan_grace_ns = 1 h`). Requests that compile a late pipeline rewrite the manifest on request end (`arch_cooler.endRequest`).

## Diagnostics & Profiling

- **Request-end GPU summary (info):** `[engine] GPU busy N ms, idle between passes M ms (P% busy)` timed from Metal `GPUStartTime`/`GPUEndTime` (union of spans since seal/last line).
- **Detailed stats (debug):** `[engine] since load:` reports dispatches, command buffers, waits, pool stats, and idle breakdown.
- **`SUSHI_ENGINE_KERNEL_PROF=1`:** Submits each op as its own command buffer (without waiting, preserving GPU clocks) and prints top-40 `[engine-prof]` sites with call-stack addresses (for `atos`) and read/write bytes.
- **`SUSHI_ENGINE_KERNEL_DOUBLE=<substr>`:** Runs matching dispatches twice behind a barrier (`stats.doubled`) to measure true in-forward cost including overlap and clocks (`0`/`off`/empty disables; invalid chars fail start).

## Proving a change

- **Op & edge grids (`src/tensor/route_test.zig`, `src/tensor/stock_test.zig`):** New ops add MLX-parity tests covering special floats, exponents, turned/strided/broadcast/empty views, `arange` FMA rounding, and named refusals (`Dims` bounds, lint `shape-offset-write`; `std.math.cast` for negative args; `kernel.max_inputs`).
- **TF32 alignment:** Tests read `SUSHI_ENABLE_TF32` (legacy `MLX_ENABLE_TF32`) via `matmul.tf32EnabledFromEnv()`; gate TF32 tolerances on `matmul.tf32Units()`, never `matrixUnits()`.
- **Exhaustive site-based fault sweeps:** Clean runs hash every checked call / pool ask site (`mlx.sweepPoints`, `mlx.sweepSites`); sweeps fail each site once (first and last call, `fault.armAt`) and assert clean recovery, zero pool leaks, zero `double_releases`, and refusal of use-after-free (`core.ready`).
- **Uninitialized-read poison (`mlx.engine.poison`):** Fills handed-out/free pool buffers with `0xFF`; served decodes, rollbacks, and unwritten row-store reserves must produce clean outputs.
- **Zero-late-pipeline & pool-hygiene gates:** Contract and census suites (`cooler_contract_test.zig`, `cooler_manifest_test.zig`, `dsv41_generate_test.zig`, `stock_test.zig`) verify `0` late pipelines across consecutive same-key loads and an empty pool after final unload.
- **Always compare wall time, not just decode tok/s:** The decode clock stops at the last token and misses request-end waits; compare `[spec-stats]` round mixes before attributing tok/s shifts to kernels.
