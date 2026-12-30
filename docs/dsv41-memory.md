# DeepSeek-V4.1 serving memory

How `deepseek_v41` accounts for unified memory, Engram host RAM, vision requantization, D97 static arenas, 1M-token state, and off-ledger caps.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [dsv41-arch](dsv41-arch.md), [dsv41-64gb-mac](dsv41-64gb-mac.md), [engine-expert-streaming](engine-expert-streaming.md), [engine-memory-admission](engine-memory-admission.md).

## Engram host RAM

Auto uses **1M rows per table with scales on SSD** below `256 GiB` host RAM (~**0.57 GB** across both tables, including inline scales; separate scale buffer = 0 GB) and **4M rows per table with RAM-resident packed scales** on `>= 256 GiB` hosts (~**3.76 GB** across both tables: 2.22 GB rows + 1.54 GB scales). Admission (`dsv41_bill.engramHostPlanForConfig`) and loading (`src/engram_store.zig`) use the same caps.

| Rows per table | Scale storage | Host RAM across both tables |
|---|---|---:|
| Off | SSD | 0 GB |
| 1M (Auto `< 256 GiB`) | SSD (Auto `< 256 GiB`) | 0.57 GB |
| 1M | RAM | 2.09 GB |
| 4M | SSD | 2.29 GB |
| 4M (Auto `>= 256 GiB`) | RAM (Auto `>= 256 GiB`) | 3.76 GB |

Use `--engram-resident-scales on|off` (or `engram_resident_scales` in `model-settings.json`) to override losslessly compressed RAM scales (~1.54 GB across both tables, omitting inline scales from cached rows), and `--engram-cache-rows` / `engram_cache_rows` to pick any row cap up to 8M or 16M rows (~5.98 or ~10.42 GB with resident scales).

**Scale sidecar compression (`ScaleBuf` in `src/engram_store.zig`):** The two release tables hold 384,006,168 and 384,016,682 rows of 8 E8M0 scale bytes. Each table keeps its 4 most frequent bytes in a 2-bit LUT (or 16-value 4-bit LUT when it fits the same bill), packing 8 bytes into 2 bytes per row, plus 1 exception-flag bit per 64 rows (`ceil(R/512)` bytes) and sorted `(u32 row_id, [8]u8)` exception records reserved at 1 per 4,096 rows:

```text
storage(R, D) = min(R * D, R * ceil(D/4) + ceil(R/512) + floor(R/4096) * (4 + D))
```

Release payload: `1,539,795,806 B` (plus two `ScaleBuf` structs = `1,539,796,014 B`). Tables `<= 4 KiB` stay raw. A table outside budget keeps scales on SSD and skips its row cache if inline scales exceed the released allowance. The `[engram]` load line reports allocated cache and scale RAM.

## Memory budget & Cooler static ledger (`static_bill`)

DeepSeek-V4.1 defaults to **Sushi Cooler** (`static_ledger != null`), billed through closed-form `dsv41_bill.ledgerTerms` (`src/dsv41/dsv41_bill.zig`) and executed inside pre-allocated D97 `ArenaHost` arenas (`src/dsv41/dsv41_plan.zig`):

- **Unified budget (`--memory-budget-gb`) + optional weight cap (`--weight-budget-gb`):** Single total-RAM budget covering resident trunk, DSpark stages, vision tower, Engram host RAM, expert cache, streaming workspace/bounce/kept scales, planned D97 narrow + wide arenas, and per-request KV/state (`solveMemoryBudgetForPackWith`). Pass `--weight-budget-gb <n[.d]>` alongside it (`W <= M`, e.g. `--memory-budget-gb 53 --weight-budget-gb 42` reserves `11 GiB` for KV and prefill chunks) to cap weights + expert cache; `--ssd-budget-gb` is kept as a backwards-compatible alias for `--weight-budget-gb`.
- **No dynamic pool tax on Cooler:** `dsv41_bill.billedParkedBytes` is `0` and `arch/cooler.zig` `restCap` is `0`. Streamed loads mount `.within_wide` tail-aliasing into the wide arena (`aliasEngineForServing` / `makeArenaWithBorrowBudget`) only when `fixStaticPrefillChunk` needed tail-aliasing credit to fit (`ModelConfig.tail_alias_wide_arena`), skipping runtime `dsv41_borrow.beforeForward` / `beforeRowsForward` layer unwiring.
- **Fixed static prefill chunk:** `bills.fixStaticPrefillChunk` fixes one chunk size at load (`perRequestPrefillChunk = false`), offering up to `ledgerWideChunkMax` (`8,192` when `--prefill-chunk-max` is unpinned, stepping down `8192 -> 4096 -> 2048 -> 1024 -> 512` to fit the static budget).
- **Row-store growth (`dsv41_store.Rows.growTo`):** a written grow evaluates only when rows are kept (both packed parts in one batch); a cold reserve that copies no rows skips the eval.
- **Live resident component sizes (STQ packs):**
  - Resident trunk: ~4.6–6.1 GB (1.75–2.7 bpw STQ, including 0.37 GB affine embedding and bf16 routers; ~11–12 GB on native FP8).
  - Resident DSpark (`dsv41_source.dsparkBytes`): ~7.9 GB on native MXFP4 stages (~4.8 GB on STQ packs; 0 with `--no-mtp`).
  - Vision tower (`dsv41_source.visionBytes`): 0.50 GB affine 8-bit g128 (0.97 GB with `--vision-bf16`; 0 with `--no-vision`).
  - Engram host RAM (`arch.residentExtra`): 0.57 GB default below 256 GiB (1M rows, SSD scales); 3.76 GB default on `>= 256 GiB` (4M rows, resident packed scales).
  - Streamed expert scratch (omitted when fully resident): union workspace (one widest layer's 384 experts: ~3.70 GB at 1.75 bpw, ~5.37 GB at 2.7 bpw, ~7.2 GB native FP4), bounce + selected (~0.60 GB), kept scales (~0.68 GB host RAM on STQ Cooler).
  - Expert cache: remaining budget split across the 40 layers. Without `expert_cache_profile.json`, every layer gets equal bytes split across rate-group pools; with a profile ([pack-format](pack-format.md#expert-cache-profile)), decode-hot layers (0, 1, 19, 23) receive more slots and steadier layers (16, 25) fewer at identical total bytes.
- **Per-request state:** `890 B/token` by default or `1610 B/token` with `--kv-quant 8` (2.5 compressed rows per token grow from 288 to 576 bytes each, with unchanged index keys), plus fixed window rings (`128 × 512 × 2 B` × 40 layers), open pooling groups, DSpark stage windows + `ring_slack`, and (when `--loop` is active) `loopExtraRingBytesWith`. Reported in `/props` (`memory.kv_cache_bytes` and `memory.ledger`) and `/metrics` (`state_bytes`).

### Automatic RAM-tier defaults (`src/billing/budget.zig`)

When neither `--memory-budget-gb`, `--weight-budget-gb` (nor alias `--ssd-budget-gb`), nor a `model-settings.json` budget is set, `RamTier` selects a default by physical RAM:

| Mac RAM | Default policy (`RamTier`) |
|---|---|
| `96 GB` | Streamed default: `80 GiB` |
| `128 GB` | Streamed default: `96 GiB` (`108 GiB` when `iogpu.wired_limit_mb >= 120000`) |
| `32`, `36`, `48`, `64`, `192`, `256`, `512 GB` | Try fully resident first; otherwise largest streamed budget admitted by limits and free RAM |
| Unlisted RAM sizes | Requires explicit `--memory-budget-gb` (`budget_required_message`) |

`ramDefaultAtLoad` bounds the default by `min(wired_limit or working_set, vm.global_user_wire_limit, vm.user_wire_limit)` minus margins, 1M request terms (`ledgerTerms`), image encode overhead, and live free RAM at load.

### macOS wired memory limits

Default `vm.global_user_wire_limit` on 128 GB Macs (~116.82 GB) throttles GPU prefill when wired bytes cross it even if `iogpu.wired_limit_mb` is raised. Always raise `iogpu.wired_limit_mb`, `vm.global_user_wire_limit`, and `vm.user_wire_limit` together (see per-tier values in [dsv41-64gb-mac](dsv41-64gb-mac.md#2-raise-macos-wired-memory-limits) and [engine-memory-admission](engine-memory-admission.md#metal-oom)).

## The 1M KV reserve & KV offload

- **Auto context:** Boots at `1,000,000` tokens (`defaultContext`) whenever `safeAutoContext` (93% of memory-admitted context, searching to ~1.08M) reaches it, capped by `max_position_embeddings` (1,048,576). Omitting `max_tokens` defaults to `256,000` with `8,192` reserved up front in admission.
- **Why 1M fits cheaply:** Streamed tiled index top-k (`indexStream`, 65,536-key tiles) keeps wide attention peak flat in context (44–113 MB instead of ~948 MB whole scores), stores pre-allocate to request end without mid-request growth (`bindRequest`), and SSD-first prefix write-through eliminates multi-copy RAM checkpoints.
- **SSD KV offload (`dsv41_offload.zig`, `dsv41_bill.kv_offload`):** Offloads compressed rows (`ls.comp`) of the 4 `isKvSource` layers into 16 KiB `dsv41_slab_layout` pages (`SlabLayout.init` uses 64-bit sizing up to `max_page_bytes = 1 GiB`; `offload_pinned_tail_slabs = 3`, `offload_max_pinned_windows = 2`), sizing pool capacity and admitted concurrency via `offloadRequiredPoolBytes` / `offloadAdmittedConcurrency` and spilling excess pages to SSD seamlessly under `kv_offload.Manager`.

## The prefill region's band & D97 dry planning (`dsv41_plan.zig`)

Wide prefill chunks execute with `ArenaHost.beginWideBand` at `plan.region.wide_band_limit` (**64 MiB**):
- Allocations `<= 64 MiB` (including span indexer temporaries peaking at 64 MiB) take first fit from the top of the region; larger long-lived prefill blocks (`>= 96 MiB`) take first fit from offset 0 (`plan_region.Split`). The two bands never share bytes inside a chunk, so total region size is the sum of their peaks (`plan_region.needSplit`).
- **Cold dry-planning fast paths:** `DryStateCache` allocates dry states/fixed buffers once per TP mode and reseeds across probes via `reseedDryState`; `core.holdDryStorePool` / `releaseDryStorePool` recycles dry `Store` structs; `core.zig` fast-paths `dry_on` in bind/dispatch; `plan_region.Walk` tracks placements in a flat `[]Place` slice (`Fit.untake` is allocation-free); `tp.zig` skips redundant `@memset` on OS-zeroed dry scratch; `effectiveHoistMaxNc` adds per-spec/SPAN FP4 hoist cutoffs in `sweepMode` and `sweepRange`; and threadlocal `dry_skip_greedy_choose` skips redundant `headLogits` forks during `recordSweepAt` (`vocab > 1024`).
- **Ablated narrow D97 arena (`envelope_arch = "dsv41-halves-v4"`):** `Probe.ablated` + `DryProbeAblation` (which always clears `st.ablation` / `reqs[i].ablation` before freeing direction slices) cover ablated solo, joined, draft, verify, finish, and `draftBatch` forwards inside the D97 arena (`0 PlanEscape`, `0` pool asks, `0` late pipelines with `warmDirection` and `dsv41_abl_proj` in `makeWarmPipelines`).
- `regionAt` sweeps every aligned chunk start below reach (plain and CED independently, for both text-only `sweepRegion` and vision-spliced `sweepVisionRegion` unsplit encoder paths) via structural boundaries, affine trace interpolation, and live-verified streaming periodicity so cold dry probes stay O(1) in context length while covering worst-case band fragmentation; it also folds `.ramp/.spread` routing probes at `lastDenseStarts`, near-chunk tails, and each mode's sweep worst start, and adds aligned `applyMovingAskSlack` displacement slack whenever a start-dependent ask exceeds `wide_band_limit`. Cached plan envelopes skip the sweep on subsequent loads. `SUSHI_DSV41_REGION_SWEEP=1` logs sweep deltas.
- **Known edge:** Unaligned starts after a mid-chunk prefix restore are not swept; a refusal logs rows, start, and recorded bound (`dsv41_plan.zig`).

<a id="vision-requant"></a>
## The vision tower, requantized

The pack stores the vision tower in bf16 (266 tensors, 0.971 GB). At load, `Dsv41Vision.init` (`quantizesAtLoad`) requantizes all 322 block (`wqkv`, `wo`, `w1`, `w2`) and aligner (`w1`, `w2`) matrices (483M of 485M parameters) to affine 8-bit group-128 and immediately frees each bf16 buffer, bringing resident tower bytes to **501,303,296 B (~0.50 GB)** (saving ~1–2 expert slots/layer; `--vision-bf16` skips requantization). Patch embedding (588-wide), norms, biases, and `bias_vl` stay bf16.

- Measured on the real tower (642 span tokens): final norm cosine `0.99906`, aligner span cosine `0.99957`, load requantization `~49 ms`, encode latency `+3%` (`303 ms` vs `294 ms`, compute-bound), identical transient encode peak (`~1.20 GiB`, billed by `visionEncodeBill`).
- On Cooler, vision encode scratch runs inside the engine pool under `visionEncodeBill` (`enterVision`) and trims after each pass.

<a id="owned-weights"></a>
## Weight memory sushi owns

Long-lived weights are loaded into sushi-owned mappings imported zero-copy by Cooler (`model.ownedRegion`, `wrapOwned`; refusal `OwnedImportCopied` prevents silent copies outside the ledger):
- **Cooler:** maps every weight regardless of size (`model.importFloor = 0`), keeping all static weights out of the engine forward pool (f32 widenings, expanded FP8 block scales, fused shared stacks, and DSpark stage expert banks — 9 regions for STQ trellis, 6 regions for native MXFP4 — are built host-side in owned regions).
- Reported separately in `/props` `memory.owned_bytes` and `[dsv41-mem]`. `dsv41_source.sumBytes` page-rounds each owned region to match exact held bytes (`dsparkHeldBytes` and trunk bill tests).

## Plans that lost

Replayed on real routing traces and verified live, two alternatives were dropped:
- **Pinning encoder experts resident (layers 0–19):** saves prefill SSD fill, but decode runs all 40 layers, so losing decoder cache slots hurts decode once a turn generates more than ~1/5 of its new prompt tokens. Live 32K prefill was also flat because sustained prefill is GPU-thermal bound rather than SSD-wait bound ([perf-gpu-power](perf-gpu-power.md)).
- **Swapping encoder/decoder halves between prefill and decode:** moves ~29.5 GB per flip (~3.3 s at 9 GB/s) and shifts decode misses onto encoder layers (0, 1, 19 are the hardest to cache), losing at every decode length whether bulk or background.

<a id="resident"></a>
## Fully resident loads

When the budget holds trunk, DSpark, vision, Engram, and every routed expert (e.g., 192–256 GB+ Macs for STQ 1.75/2.7 bpw, or 128 GB with `--drop-expert`), the pack loads fully resident ([engine-expert-streaming](engine-expert-streaming.md#budget)):
- Drops the union workspace (~3.70–5.37 GB), selected slab, and bounce buffers.
- Maps all experts to GPU slots at load so decode never stalls on host pick reads.
- Enables up to `64` joined decode slots (`192` verify rows) on NAX Cooler (`dsv41_sched.coolerRows`).
- `--drop-expert 8` / `16` frees ~2.1–2.5 GB / ~4.3–5.0 GB on a 1.75 bpw pack (119.6 GB experts) when fitting near a RAM boundary.

<a id="transient-caps"></a>
## Legacy MLX (`--ds41-mlx-engine`) transient caps & decoder-pool borrow

> [!NOTE]
> The transient cap and runtime decoder-pool borrow below apply **only** to the deprecated legacy `--ds41-mlx-engine` (`ds41_cooler: false`) opt-out (removed in Sushi 2.0). Default **Sushi Cooler** uses static `ArenaHost` arenas (`static_bill`, `restCap = 0`, `billedParkedBytes = 0`).

On legacy MLX, every forward and image encode runs under a per-phase allocation cap (`dsv41_borrow.enterForward` / `enterVision`; exceeding returns 503 `TransientCapExceeded`):
- **Pool cap (`dsv41_pool_bytes = 1 GiB`):** caps MLX's freed-buffer pool at 1 GiB during decode (`<= 17` rows) and lifts during prefill under the phase cap; `endRequest` restores the decode cap.
- **Forward caps (`Config.forwardCap`):**
  - Decode/verify (`<= 17` rows): `seq × 16 × 4 × 3 + 123 MiB (forward_held_bytes) + 256 MiB (BILL_MARGIN_BYTES)` (~0.40 GB at 9K, ~1.03 GB at 1M).
  - Prefill on MLX (`> 17` rows): `rows × dim × 480 + rowsGridBytes + 123 MiB + 256 MiB` (~5.4 GB at 2,048 rows; `chunkCap` adds `+511` tail rows).

<a id="wide-shape-sum"></a>
### Pre-D97 Cooler wide shape sum (`dsv41_wide_bytes.bytes`)

Analytical in-use peak at the fullest layer (Engram + KV source + index owner, layer 14) used by Cooler pre-D97 caps and bill assertions (`2 × rate_groups` pools streamed, `rate_groups` resident, plus `BILL_MARGIN_BYTES` 256 MiB):

| STQ-1.75bpw rows | Streamed shape sum (10 pools) | Resident shape sum (5 pools) | Resident cap (`seq = rows`) |
|---|---:|---:|---:|
| 363 | 0.500 GB | 0.433 GB | 0.702 GB |
| 2,048 | 2.696 GB | 2.327 GB | 2.597 GB |
| 4,096 | 5.391 GB | 4.653 GB | 4.923 GB |
| 8,192 | 10.775 GB | 9.299 GB | 9.571 GB |

Native FP8/MXFP4 shape sum at 2,048 rows: `1.333 GB`.

<a id="borrow"></a>
### Runtime decoder-pool borrow (`src/dsv41/dsv41_borrow.zig`)

On legacy MLX (where Cooler's `.within_wide` tail-aliasing is absent), `bills.prefillNeededAtChunk` nets out lendable decoder expert pools (`ModelConfig.expert_borrow_bytes`) so prefill scratch does not shrink admitted context:
- Before any forward `> 17` rows whose need exceeds live headroom (`dsv41Headroom`), `dsv41_borrow` releases whole decoder pools latest-first (layers 39 down to CED split 20), waits for kernel unwiring, and serves their 128-row CED tails through the union workspace (refusing `PrefillDoesNotFit` with nothing released if pools cannot cover need).
- Released pools are leased to the borrowing request (`Model.lessee`), held off from other models' headroom via `gpu_mem.lentBytes`, and eagerly restored before the borrower's first decode/verify forward (~0.3 s/layer at ~9 GB/s).
