# Static Cooler Bill & D97 Arena Architecture

> [!NOTE]
> **Status: Shipped (Stages 1–8 via Unified D97 Arenas).** Static-bill accounting (`src/billing/static_bill.zig`, `src/billing/ledger.zig`) and unified D97 first-fit arenas (`src/tensor/plan/`) serve `dsv41`, `qwen4`, and `hy4flash`. Offline `sushi memory-bill <pack>` (`src/memory_bill.zig`) and S6 per-GPU margins (`src/billing/machine.zig`) are active.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [engine-memory-admission](engine-memory-admission.md#the-ledger-a-load-on-the-static-bill), [engine-own-forward](engine-own-forward.md), [engine-arch-seam](engine-arch-seam.md).

## Architecture billing matrix

Verified against `src/arch/registry.zig`, `src/arch/config.zig`, and `src/billing/ledger_plan.zig` (`ledgerArch = hasLedgerTerms and cooler_side.formatGap == null`):

| Arch (`model_types`) | Engine | Static-bill ledger (`ledgerArch`) | D97 planner & envelope tag | Static chunk rungs (default) | Notes |
|---|---|---|---|---|---|
| `dsv41` (`deepseek_v41`) | Cooler only | Yes | `dsv41_plan.zig` (`dsv41-halves-v4`) | `512..16384` (2048; widens to 8192 via `ledgerWideChunkMax`) | `dsv41_bill.zig`; tail-aliases wide arena on streamed STQ/CED; supports `--kv-offload` |
| `qwen4` (`qwen4_exp`, `qwen4_moe`) | Cooler only | Yes (STQ/EXL3 & BF16) | `qwen4_plan.zig` (`qwen4-v6`) | `512..16384` (4096) | `qwen4_bill.zig`; `qwen4_cooler.coolerGap` refuses unsupported pack formats at load; supports `--kv-offload` |
| `mistral5` (`mistral5`, `mistral_large5`) | Cooler only | **No** (off-ledger) | None yet | Dynamic (`prefillChunkCap`) | `mistral5_bill.zig` defines `ledgerTerms` internally, but `mistral5/arch.zig` routes via `request_bill` / `transient_reserve` on Cooler's pool (per-model `M` ceiling via `policy.effectiveCeilingForConfig` + `ModelRegistry.off_ledger_resident_bytes`); supports `--kv-offload` |
| `hy4flash` (`hy_v4_flash`) | Cooler only | Yes | `hy4_plan.zig` (`hy4flash-v6`) | `512..16384` (8192) | `hy4_ledger.zig`; `sym_i8_gs16` (`704 B/tok/L`) / BF16 latent cache, DFly2.1 verify reservations, chunked FAST8/BF16 vision encode arena, 128 MiB tiled indexer score sheet |

<a id="contract"></a>
## 1. Contract (C1–C5)

- **C1. The bill is the allocation.** Every byte of device memory a static-bill Cooler load holds belongs to one owner in `src/billing/ledger.zig`. At the seal (`static_bill.seal`), the model bill is computed directly from the engine's and Metal's own counters; request admission reserves closed-form upper bounds before allocating.
- **C2. Serving allocates at three moments only.** Load (weights, expert/KV slabs, static pool buffers, arenas), request admission (conversation state & media), and request release. Inside forwards, drafts, verifies, encodes, and draws, Cooler never asks Metal for memory; the pool closes per model turn at `warmEnded` (`PoolClosed`).
- **C3. Forwards execute inside fixed arenas.** Every transient scratch and host-ring buffer is placed inside pre-allocated Metal buffers (`NarrowArena` + shared wide arena) sized at load from dry probes.
- **C4. Overflows fail closed by name.** Exceeding an arena, forgetting a tail lease, leaking a transient, or writing into a non-sole fixed block refuses that execution by name (`WideFull`, `PlanNeedsLease`, `PlanEscape`, `PoolClosed`, `FixedBlocksHeld`)—never silent fallback to the pool or Metal OOM.
- **C5. No Cooler transient size is hand-written.** Transient scratch and host-ring sizes come exclusively from running the forward/sample/encode code in dry mode (`plan_api.Mode.dry`) through `plan_trace.Recorder` and `plan_region`.

<a id="as-built"></a>
## 2. D97 Evolution (As-Built vs Original Blueprint)

The original Stage 1–5 blueprint planned exact per-frame replay tables (`plan_frame.zig`, `plan_shape.zig`, `plan_pack.zig`, `plan_binder.zig`, `plan_book.zig`, `plan_soundness_test.zig`). When `dsv41` and `qwen4` joined `hy4flash`, those exact-trace modules and `hy4_bill.zig` were deleted and replaced uniformly across all static-bill Cooler architectures by **D97 Everywhere** (address-ordered first-fit arenas for both narrow and wide executions), per-model `NarrowArena` with suspend/resume, and `Fit.takePreferCold`:

| Subsystem | Live implementation (`src/`) |
|---|---|
| Billing & ledger DAG | `src/billing/`: `ledger.zig` (Rank 0), `residency.zig` (Rank 0), `machine.zig` (Rank 1), `refusal.zig` (Rank 2), `policy.zig` (Rank 3), `ledger_plan.zig` (Rank 4, host-tier), `fixtures_test.zig` (Rank 5), `budget.zig` (Rank 6), `root.zig` & `static_bill.zig` (top) |
| Offline dry-load bill | `src/memory_bill.zig` (`sushi memory-bill <pack>`) + `src/arch/memory_bill.zig` (arch-agnostic seam via `registry.Tag`, host-tier) |
| D97 plan & arena runtime | `src/tensor/plan/`: `plan_api.zig`, `plan_trace.zig`, `plan_region.zig`, `probe_driver.zig`, `arena_host.zig`, `dispatch.zig`, `cliffs.zig`, `envelope_hash.zig`, `fixed_ring.zig`, `sample_arena.zig`, `sample_binding.zig`, `encode_media.zig` |
| Cached plan envelopes | `<key_hex32>.plan.bin` beside `manifest.bin` (`src/pipeline_manifest.zig`, `src/arch/cooler_pipelines.zig`) |
| Persistent state owners | `src/row_store.zig`, `src/tensor/plan/fixed_ring.zig`, `src/tensor/plan/encode_media.zig`, plus per-arch `dsv41_store.zig`, `qwen4_store.zig` |
| Static lint guards | `scripts/lint/`: `bills_leaf_import.zig`, `ceiling_raw_read.zig`, `promise_active.zig`, `memory_bill_arch_seam.zig`, `errdefer_handover.zig`, `double_free.zig`, `cache_gpu_stream.zig`, `cache_room.zig` |

<a id="memory-map"></a>
## 3. Memory map: owners and the ledger

`src/billing/ledger.zig` (pure std-only, host tier) tracks thirteen `Line` owners (partitioned by `Line.class()` into `LineClass` `.model_fixed` / `.request_live` / `.parked`) under a single budget `B`, guarded by a seqlock (`Ledger.Mutable` cache-line-separated from `terms`/`context` and the atomic 32 B `PhaseSlot` encoding `Phase = union(enum) { open, sealed }`; `RequestLease` provides idempotent release):

| Line | Owner | Committed |
|---|---|---|
| `weights` | Page-rounded loader weight mappings (`model.owned_bytes`) and load-built resident weights (`ownInPlace` / `ownBuiltWeights`) | Seal (`ModelBill`) |
| `slots` | Expert-streaming slabs, bounce, union workspace, kept scales (`expert_io.slab_bytes`) | Seal (`ModelBill`) |
| `kv_slab` | SSD KV-offload slab pool (`kv_offload/types.zig` `slab_bytes`, pinned-tail + LRU frames) | Seal (`ModelBill`) |
| `static` | Pool buffers kept past the warm (`h.pool -| b.held.pool`: tables, maps, kernel config arrays, pre-filled caches) | Seal (`ModelBill`) |
| `pipelines` | Metal driver remainder (`Before.pipelinesSince`: `MTLDevice.currentAllocatedSize` delta minus counted engine and aliased buffers, crediting pre-load free buffers trimmed during warm) | Seal (`ModelBill`) |
| `arena` | Exact Metal arena delta (`h.arena -| b.held.arena`: own `NarrowArena` + any shared wide arena growth) | Seal (`ModelBill`) |
| `host` | Load-scoped host memory (`policy.modelHostBill`): SSD-first held restore points (`heldPointsBill`) + CPU Engram/N-gram host tables (`actualOrPlannedEngramHostBytes`, `0` when mmap-only) + deterministic host overhead (`hostOverheadBytes`: `256 MiB` base + `256 MiB` if `expert_streaming`) | Seal (`ModelBill`) |
| `margin` | Per-GPU S6 Metal driver/command-buffer margin (`machine.billMarginBytes()`: `128 MiB` on `applegpu_g17s`/`applegpu_g17d` with `> 32 GiB` RAM; `256 MiB` conservative default on `<= 32 GiB` or unmeasured GPUs) | Seal (`ModelBill`) |
| `state` | Running requests' reserved conversation state + vision encode `Media` rows (+ ablation workspace if active) | Admission |
| `parked` | Finished conversations' retained state (`sched.parkedStateBytes` / `parkedBesideLive`) + non-checked-out RAM prefix-cache entries (engine-resident: subtracted from `unseen`); evictable on admission or donor cede | Request end / sync |
| `parked_host` | Live `VisionEmbCache.total_bytes` (host RAM, `LineClass.parked`: evictable and cedable like `parked`, but not in the engine's active bytes so never subtracted from `unseen`); one shared sync (`static_bill.syncParked`, also behind the scheduler's `admitPending` flush) | Vision encode / sync |
| `media` | Running requests' decoded f32 image/video pixels (host) | Admission |
| `vision_attach` | Dynamic vision tower weights transiently attached during image/video encoding (single-charged, released on detach) | Encode attach |

```text
model bill   = weights + slots + kv_slab + static + pipelines + arena + host + margin
request bill = RequestTerms.at(reach) + encode + media + projection
  where RequestTerms.at(reach):
    s = per_token * reach + fixed
    if reach < persist_from: s
    else:                    s + points + min(s, copy_cap)
```

<a id="caches"></a>
- **Pool closure & pre-filled caches.** At `warmEnded`, Cooler sets the model's turn gate to `.refuse` (`PoolClosed`). Dynamic miss-filling caches (`trellis/side_cache.zig`, `trellis/linear.zig` input ring) refuse dry fills (`CacheFillDry`); served wide forwards scope GEMM inputs inside `trellis.linear.GemmScope`, and persistent static arrays are built before the seal.
- **Unseen & held-budget accounting (`unseenBeside`, `heldBudgetBeside`).** Once sealed (`Ledger.holdWhole`), a ledger publishes `unseen = limit -| seen -| parked -| min(live_seen, state)` (`.parked` only, never `.parked_host`) into `unseen_total` and its full `held_budget` into `held_budget_total` (kept in sync on `setBudget`/`cede`/`restore`/`letGo`) so other models' preflights and off-ledger `policy.otherModelsPromised` count every sibling ledger's full budget `B` lock-free without double-counting already-resident allocations (`live_seen`).

<a id="recorder"></a>
## 4. Unified D97 recording, probing, and envelope cache

### Dry mode & surface (`src/tensor/plan/plan_api.zig`, `plan_trace.zig`)

`plan_api.Mode` has five states: `.off` (pool), `.real` (pool + record), `.dry` (shape-only dry run), `.narrow` (per-model narrow arena), and `.wide` (shared wide arena).

- `plan_api.choose(@src(), T, real)` returns `real` outside `.dry` and lets `Driver` exhaustively explore every reachable branch arm (up to 64 values per site) during `.dry` passes.
- `plan_api.bound(real, max)` returns `max` in `.dry` and `real` everywhere else so data-sized asks (e.g. expert picks, distinct embedding id blocks) plan at their exact upper bound.
- `core.into`, `core.freshOut`, and `core.hostResult` separate state-owned destinations and shape-neutral readbacks from scratch asks; dry mode refuses unclassified GPU readbacks (`DryReadback`) and host writes into non-host stores (`DryHostWrite`).
- `plan_trace.Recorder` records a flat timeline of `Ask { bytes, host, external, death }` and `Event { ask, free, wait }`. Every eval inside a wide execution logs a `wait(deaths)` marker so `plan_region` reclaims dead host-ring bytes at the same points the live engine does (D100).

### Probing, cliffs, and two-fill verification (`probe_driver.zig`, `cliffs.zig`)

- **Two-fill parity (D99)**: `probe_driver.recordChecked` runs each probe under two distinct input fills (zeros vs spread token ramp) and verifies identical ask counts, sizes, host flags, and wait points (`sameWaits`), failing at load if an undeclared data-dependent size or branch leaks into the trace.
- **Shared hardware cliffs (`cliffs.zig`)**: single source of truth for row-width cliffs across all four static-bill archs: `PROJECT_ROWS_MAX` (`8 -> 9` non-NAX/SIMDmat cliff), `ROWS_NAX_BF16_MAX` (`16 -> 17` INT8 NAX cliff), `rows = 64` Split-K NAX partials cliff, TP4 `wo_pair` (`L = 6`), and INT8 NAX `MIN_M - 1` pre-thresholds.
- **Dry PSO discovery (`dryWarmEligible`)**: eligible unsealed Cooler loads can discover pipelines under `core.dry_makes = true` during dry probes without running full GPU warmup forwards.

### First-fit region sizing (`plan_region.zig`)

- `Need { scratch, host, low, band }` measures peak scratch and host-ring bytes directly by replaying the flat `Trace` through address-ordered first-fit (`Fit.take`, adjacent free gaps coalescing) or split-band first-fit (`Split`, placing small asks `<= band_limit` in a top band; `Need.withBranchHalves()` raises `scratch` to `max(scratch, low + band)` across `choose` branches).
- **Explicit fragmentation headroom**:
  - `withNarrowHeadroom`: scratch `+max(15%, min(50%, 32 MiB))`, host `+max(15%, min(50%, 4 MiB))`.
  - `withWideHeadroom`: scratch `+max(5%, min(25%, 16 MiB))`, host `+max(10%, min(25%, 4 MiB))`.
- **Mirrored cold band (`Fit.takePreferCold`)**: in narrow execution, small hot asks can divert into a mirrored top cold band `[cap - cold.high, cap)` while holding their exact primary first-fit shadow slot, avoiding intra-pass GPU barrier floors while guaranteeing `high + cold.high < cap` under `withNarrowHeadroom`.

### Cached `.plan.bin` envelopes (`envelope_hash.zig`, `pipeline_manifest.zig`, `arch/cooler_pipelines.zig`)

- Measured `(narrow, encode, wide[rung])` `Need` envelopes serialize as `<key_hex32>.plan.bin` beside `manifest.bin`.
- `envelope_hash.zig` hashes every field of each arch's `EnvelopeKey` struct recursively at comptime with SHA-256, compile-erroring on pointers, slices, or untagged unions, skipping struct padding bytes, and canonicalizing `-0.0`/`NaN`. Any config, quant, KV-offload, reach, or build change invalidates the key automatically.

<a id="arena"></a>
## 5. Runtime arenas (`ArenaHost`, `dispatch.zig`, `sample_arena.zig`, `encode_media.zig`)

`src/tensor/plan/arena_host.zig` (`ArenaHost`) manages two Metal buffer classes per planned load:

1. **Per-model `NarrowArena`**: `[H_narrow × 2 | G_narrow]`, dedicated to one loaded model (`Core.narrowArenaCreate` / `beginNarrowOn`). Holds decode, verify, draft, joined narrow rows, and sample draws (`sample_arena.zig`, 32 rotating token slots). When a streamed model suspends mid-execution after a route readback with no open Metal pass (`core.suspendExecution`), another resident model can run narrow decode ticks on its own `NarrowArena` with zero scratch or host-ring collisions.
2. **Process-shared wide arena**: `[H_wide × 2 | G_wide]` (2 host-ring replicas for 1-execution encode-ahead), sized to the max across co-resident planned models and grown only between executions. `ArenaHost.billedArenaBytes()` charges each load its exact `allocatedSize` delta (`own narrow_bytes + shared wide_delta`, which is `0` when an already-resident model's wide arena covers it).
3. **Dispatch & RAII guards (`dispatch.zig`)**: `narrowForwardFits` routes `(1 <= rows <= max_narrow, kv_matches, !has_vision)` to `.narrow` and everything else (prefill chunks, vision splices, vision encodes) to `.wide`. `WideGuard` and `NarrowGuard` unwind aborts and tail-alias leases deterministically via `defer guard.deinit()`.
4. **Ordering, pass bounds, and test checks**: arena bytes carry the last tenant's `(pass, level)` dispatch mark; reusing bytes in the open pass raises `core.dispatchLevel` above that mark, while older passes are ordered by the Metal fence chain. Executions cap pass length (512 dispatches) and in-flight passes (16 unfinished). Test builds append `test_guard` (256 B) canaries and poison recycled slots to catch out-of-bounds writes.

<a id="borrow"></a>
## 6. Expert slots and tail-aliased borrow

- **Resident-gated tail aliasing (`aliasEngineForServing`)**: only streamed loads (`!eng.plan.resident`) with borrowable decoder layers (`borrow_from < layers.len`), sole ownership of the shared wide arena (`wide_baseline == null`), and `ModelConfig.tail_alias_wide_arena == true` (stamped `false` by `fixStaticPrefillChunk` whenever the unaliased wide arena fits cleanly) alias decoder slabs into the wide arena's page-aligned tail `[H × 2 | keep | L]` (`BorrowMode.within_wide` aliases only whole layers fitting inside `wide_g - keep`). Currently used by streamed `dsv41` STQ/CED loads.
- **Lease lifecycle**: `beginWide()` acquires the tail lease (`acquireAliasLease`, draining passes that bind lent slabs and marking those layers empty) and keeps it across consecutive wide chunks/encodes; `beginNarrow()` (when not suspended), any wide abort/`endWide` error, or `deinit()` returns the lease and refills aliased layers from SSD. `beginWideBandWith(..., .unaliased)` enforces `Layout.keep` and raises `PlanNeedsLease` if an ask exceeds the unaliased prefix.
- **Co-resident safety**: if a second model mounts a shared wide arena and must grow it past a tail-aliased baseline, `unaliasSharedTail()` migrates the first owner back to owned pool slabs (`unaliasToOwnedPools()`) before resizing. Unaliased co-resident models sharing a tail-aliased wide arena automatically lease/release `shared_tail_owner` during their wide executions.
- **Pre-load solver & live reporting**: during `--memory-budget-gb` / `--weight-budget-gb` solving (`src/billing/budget.zig`), `ledger_plan.streamedLedgerArenaChunk` walks rungs ascending (`ascendStreamedArenaChunk`) up to `streamedPreferredChunkCapFor` (`4096` by default, or `b.min` when `--prefill-chunk-min` asks higher), pricing each rung before any plan exists through `billing_traits.transient_reserve` / `transient_reserve_env` (`qwen4_bill.streamedArenaBytes` for text-only, adapter-free streamed STQ loads: one layer's scratch, the sampler's narrow arena, and the fixed output blocks made beside them), and `SolveConstraints.machine_room_bytes` guards tail-aliasing mount room (`unaliased_arena > room -| W -| kv_offload_slab_bytes`) so tight 64 GB budgets stay monotonic without giving up expert slots for an unaliased 8192-row arena on 128 GB (`M = 114`). On `GET /v1/settings`, `streamingPlanFor` credits `aliased_credit = expert_cache_bytes -| snap.of(.slots)` when `tail_alias_wide_arena && tailAliasesWideArena && open_sole_arena` so aliased slabs display in weights/cache rather than serving headroom.

<a id="state"></a>
## 7. Persistent state

- **Append-only rows**: `src/row_store.zig` and per-arch stores (`dsv41_store.zig`, `qwen4_store.zig`) reserve capacity for the request's reach before forwards run and write appends eagerly in place (`tensor_pages.InPlace.landed`), eliminating lazy-update scratch escapes.
- **Fixed rings (`fixed_ring.zig`)**: logits, tokens, open groups, marks, handover, and restore-point slots are pre-allocated fixed blocks written in place. `plan_api.fixedWriteAction` forbids allocating or CoW-splitting a non-sole fixed block while `plan.arenaActive()` is true (`error.FixedBlocksHeld` instead of `PlanEscape`).
- **Media (`encode_media.zig`)**: per-request `[1, rows, out_dim]` page-aligned `Media` buffers written in place by wide vision encodes (`ArenaHost.beginWide`) and billed on `.state` beside host f32 pixels on `.media`.
- **Direct SSD restore**: `DiskTier.beginPoint` / `PointSink` reads persisted prefix points directly into reserved state blocks without staging copies.

<a id="admission"></a>
## 8. Load lifecycle & offline `sushi memory-bill`

### Serving load sequence (`src/model_load/cooler_lifecycle.zig`)

1. `LoadTransaction.init` snapshots `static_bill.Before.now()` (engine pool/mapped/arena/free/aliased, `owned_bytes`, `slab_bytes`, `kv_slab`, Metal allocated, GPU active+cache).
2. Weights, expert slabs, and KV-offload slabs load; `openLedger` calls `static_bill.open(config, before)` (trimming load-time pool scratch, computing `B = budgetWithin(budgetFor(before), config)`).
3. `bills.refuseStaticChunkBeforePlans` fails fast if even the narrowest chunk without an arena cannot fit `room` (D112).
4. `arch_cooler.planRecord` loads a cached `.plan.bin` envelope or runs dry probes to measure narrow/encode/wide needs. The fixed output blocks it makes come off `room`.
5. `bills.fixStaticPrefillChunk` picks the widest fitting rung in `static_chunk_rungs` (`chooseLedgerPrefillChunk`), counting beside each rung's arena the output blocks `planLoad` makes at that width (`billing_traits.chunk_block_bytes`), fixes `static_prefill_chunk` & `interleave_prefill_chunk`, and stamps `Ledger.terms`.
6. `arch_cooler.planLoad` mounts `ArenaHost` **before** the warm (D107), so warmup executes on the real arenas.
7. After warm, `sealLedger` calls `static_bill.seal`, committing all 8 `ModelBill` lines, fixing closed-form `Ledger.context` (`ContextDoesNotFit` names a narrower rung if warm static/pipelines pushed a fixed context over budget), setting `sealFloorBytes`, and calling `holdWhole`.
8. Any error before `LoadTransaction.commit()` runs deterministic reverse-order `rollback()`, restoring any ceded donor budgets (`restoreCeded()`).

### Offline dry-load bill (`src/memory_bill.zig`, `src/arch/memory_bill.zig`)

`sushi memory-bill <pack> [--json] [--ctx-size ...] [--memory-budget-gb ...] [--weight-budget-gb ...] [--ssd-budget-gb ...] [--kv-quant ...] [--kv-offload on|off] [--plan-envelope <file>] ...` computes the full weight split, streaming plan, arena need, margin, context, and fit/refusal breakdown **without starting a server or loading GPU weights**:
- Reads `config.json` and safetensors headers (`CheckpointCatalog`), dispatching arch-specific weight splits and CLI options through `src/arch/memory_bill.zig` (`BillEnv`, zero global mutation).
- Reuses a matching cached `.plan.bin` envelope (`cached_plan_envelope`) when found under the pipeline manifest root (or `--plan-envelope`), falling back to `analytical_preload_bound` (or `mlx_transient_reserve` on MLX packs).
- Supports all `--kv-offload`, `--loop`, `--drop-expert`, and per-arch flags, and runs in `zig build test-host` (`tests/test_memory_bill.sh`).

<a id="fixed"></a>
## 9. Non-negotiable invariants & key decisions

### Fixed invariants

1. **Dry probes are the only source of load-time Cooler transient sizes**; pre-load budget solving may price a `ledgerArch` through `billing_traits.transient_reserve` / `transient_reserve_env` (`qwen4_bill.streamedArenaBytes`) before plans exist, while chunk fixing and sealing read dry probes exclusively.
2. **Arenas are fixed at load and never grow mid-execution**; overflow refuses by name (`WideFull` / `PlanNeedsLease`), never falling back to the pool.
3. **The pool stays closed on planned model turns after `warmEnded`** (`PoolClosed`); only explicit pre-admission state allocations run outside executions.
4. **Owners reserve on `Ledger` before allocating**; `Ledger` never reads live GPU counters during admission.
5. **Strict DAG & Cooler isolation (`scripts/lint/bills_leaf_import.zig`)**: `src/billing/` leaves form a strict acyclic DAG (Ranks 0..6), live Cooler modules (`static_bill.zig`, `cooler_warm.zig`, `src/qwen4/`, `src/dsv41/`) never import removed legacy bridge paths, and `src/billing/root.zig` carries zero forwarder shims.

<a id="decisions"></a>
### Key settled decisions (D-log summary)

- **D4 / D106**: Static-bill prefill chunk is fixed once at load on `static_chunk_rungs` (`512, 1024, 2048, 4096, 8192, 16384`), bounded by `--prefill-chunk-max` / `--prefill-chunk-min` (`--prefill-chunk` is removed).
- **D6 / Stage 8**: Offline dry-load report is `sushi memory-bill <pack>` (`src/memory_bill.zig`); flat `LOAD_SAFETY_NET_BYTES` removed.
- **D7 / S6 / D109**: Static-bill margin is per-GPU (`machine.billMarginBytes()`): `128 MiB` on measured `applegpu_g17d`/`applegpu_g17s` (`> 32 GiB` RAM), `256 MiB` conservative default on `<= 32 GiB` and unmeasured GPUs.
- **D64 / D66 / D84**: Pool closes per model turn after warm; `pipelines` is the Metal allocated remainder at seal, crediting released pre-load free buffers and subtracting `aliased` double-counts.
- **D86 / D90 / D91**: Ledgers hold `B` whole via `unseenBeside` (with `live_seen` clamping active state); seal floor protects `model_bill + max(1, max_concurrent) * terms.at(ctx) + vision_headroom`; co-resident loads atomically cede idle then parked donor headroom above floor (`residency.zig` + `cooler_lifecycle.zig`), rolling back on failure.
- **D97 / D98 / D99 / D100 / D101**: Unified first-fit measured arenas for both narrow and wide executions, two-fill data-dependence check, eval-point host-ring reclamation, load-time kernel proofs, and chunk choice directly on measured arenas.
- **D103 / D105 / D107 / D108 / D112**: Static-bill loads serve only their loaded `--kv-quant` width (`kvRefusal`); pre-load request pricing uses closed-form `ledgerTerms` alone; arena mounts before warm; `RequestTerms.copy_cap` + `persist_from` bound staged checkpoint copies; fail fast before probing when zero-arena min chunk cannot fit.
