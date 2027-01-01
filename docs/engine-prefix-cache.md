# Engine: prefix cache and SSD-first

Prompt-prefix KV reuse across the hot RAM cache, hybrid/whole-state restore points, the content-addressed SSD tier (`FORMAT_VERSION = 2`), SSD-first mode, checkouts/donations, and speculative state riding the cache.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [engine-kv-cache](engine-kv-cache.md), [engine-memory-admission](engine-memory-admission.md), [engine-mtp](engine-mtp.md).

## Code map

| File | Role |
|---|---|
| `src/prefix_cache.zig`, `src/prefix_cache_types.zig` | Hot prefix cache struct, public types/constants, lifecycle, and delegations |
| `src/prefix_cache_index.zig`, `src/prefix_cache_evict.zig`, `src/prefix_cache_commit.zig` | RAM lookup/restore & digests; takeover/checkout, trim math & eviction; commit, SSD spill/flush & donors |
| `src/prefix_policy.zig` | Pure host-tier rules: 4-tier settings resolution, `ThinPolicy`, `specAdoptPlan`, `ringMarkPositions`, `BestMatch`, `lruIndexExcluding`, `respellMatch`, restore lien |
| `src/scheduler/prefix_ops.zig` | Scheduler-level commit, `shrinkForCommit` (`hc.ram_enabled`), `finalizeSlotOnce`, state release |
| `src/ssm_cache.zig` | Shared GDN/SSM checkpoint capture/retention, type-erased `ReplaySlot`/`AuxSlot`/`AuxHooks`, and `SSMCheckpoint.TpSnapHooks` (`callconv(.c)`) mirror lifecycle hooks |
| `src/live_points.zig` | Live restore-point tracking (`onDisk`, `markOnDisk`, `anyUnflushedFrom`, `write`, `releaseOffGrid`, `flush`) |
| `src/arch/prefix.zig`, `src/arch/prefix_controller.zig` | Arch dispatch seam and unified restore-point/seat controller (`Lives`, `Seat`, `take`/`release`, write-through, flush, rollback, whole/stepped `DiskJob`) |
| `src/kv_disk_cache.zig`, `src/kv_disk_types.zig` | SSD tier struct, public types/constants, lifecycle, and delegations |
| `src/kv_disk_restore.zig`, `src/kv_disk_persist.zig`, `src/kv_disk_index.zig` | SSD lookup/restore; commit/chunk/sidecar/ring/held persistence & donor linking; manifest scan, poisoning, `.kvp` sidecars, budget/GC/cut |
| `src/disk_format.zig` | Host-tier SSD wire format (`META_VERSION_MAX = 13`): safetensors header, `IndexEntry`, `meta.json` render/version/parse |
| `src/disk_placement.zig` | Default SSD budget (`resolveDiskBudget`), cache roots, `kvOffloadDir`, volume space, model fingerprint, startup/usage lines |
| `src/prefix/store.zig`, `src/prefix_vfs.zig`, `src/prefix_vfs_tensors.zig` | Flat CAS blob store (`FORMAT_VERSION = 2`), compatibility re-export, and row-group/fixed tensor block codec directly into Cooler Metal buffers via `src/safetensors.zig` |
| `src/kv_disk_fs.zig`, `src/kv_disk_writer.zig` | SSD tier CAS file ops and background FIFO writer thread (byte permit, multi-part tickets, path fencing) |
| `src/prefix_cache_admin.zig` | Namespace listing, queued model clear, stale-root sweep, live `set_cap` |
| `src/cache_stats.zig`, `src/disk_write_stats.zig` | Process-wide tier hit/eviction/residency atomics and per-kind SSD write/stored byte counters |
| `src/restore_dump.zig`, `src/restore_tape.zig` | Restore diagnostics (`tests/diff_restore_dump.py`) and JSONL tape (`SUSHI_RESTORE_TAPE`, `tests/diff_restore_tape.py`) |
| `src/<arch>/*_prefix.zig` | Per-arch prefix adapters: `qwen4`, `dsv41`, `mistral5`, `hy4flash` (`hy4_prefix.zig`) |

<a id="policy-format"></a>
## Policy and wire format

Pure policy (`src/prefix_policy.zig`) and wire format (`src/disk_format.zig`) are host-tier (`zig build test-host`).

- **RAM entry cap**: equals the model's resolved `max_concurrent` (default 1; `--prefix-cache-entries` is removed and refused). `setMaxEntries` evicts immediately on shrink, sparing checked-out and live-restored entries. When `max_kv_tokens` is set, retained entries share that token pool and evict oldest-first; live/restored entries count once via `sched_policy.heldTokensFor`.
- **Per-request cache policy (`prefix_policy.PrefixCacheMode`, `SubmitParams.prefix_cache_mode`)**: `.read_write` (default), `.read_only` (`X-Sushi-Prefix-Cache: read-only|no-store`: restores shared prefixes without checkout/donation or seated live-seat capture and skips checkpointing, write-through, and commit), and `.bypass` (`bypass|off|false` or `"cache_prompt": false`: also skips lookup, prompt respelling, admission credit, and live-seat packed-prefill hints).
- **Manifest versions (`META_VERSION_MAX = 13`, `src/disk_format.zig`)**: `metaVersionFor` stamps the lowest version describing the entry so older binaries only drop records using unsupported features:
  - `v4`: base chunks + SSM checkpoints + `spec.safetensors` (`d{layer}.*` / `m{layer}.*`)
  - `v5`: MTP head QSA aux metadata (`SpecHeadMeta`)
  - `v6`: `inherited_chunks` (hard-linked donor chunks)
  - `v8`: `qsa.safetensors` history and head leftover marks (`HEAD_MARKS_MAX = 32`)
  - `v9`: ringed sliding-window restore points (`r{pos}.safetensors`)
  - `v10`: `vision_key` + `media_start` media-chain identity
  - `v11`: split row segments (`grown`: `g<n>.safetensors`, `span`, `inherited`)
  - `v12`: segmented sidecars (`spec.segs` -> `p<j>.safetensors`, `qsa_history.segs` -> `q<j>.safetensors`, each recording `{bytes, hash}`)
  - `v13`: SSD KV page-offload sidecars (`kvp_bytes`, `kvp_base` -> `<root>/kvp/e<id>.kvp` + `.kvi`), billed separately in `kvp_live_bytes`; base entries chained by live heirs cannot be evicted before them.
- **Safetensors encoding (`src/safetensors.zig`, `disk_format.encodeHeader`)**: single encoding for staged and synchronous writes; rejects non-UTF-8 tensor names (`DiskCacheBadTensorName`), non-plain ASCII `__metadata__`, reserved/duplicate keys, and offset overflow (`DiskCacheBadMetadata`).

<a id="arch-seam"></a>
## Arch seam and seat backing

`prefix_cache*.zig`, `kv_disk_*.zig`, and `ssm_cache.zig` name no architecture; `src/arch/prefix.zig` dispatches via `inline else` over enabled `registry.Tag`s:

- **`State` / `Rows` / `CacheState`**: arch restore target (`Recurrent.arch`), GLM MLA rows (`Entry.rows`), and per-cache live records (`HotPrefixCache.arch.<arch>`).
- **`arraysOn(config)`**: Cooler stream (`cooler_side.stream`) for cached tensors, overriding caller streams so `prefix_vfs_tensors.loadTensors` scatters verified CAS blocks directly into Cooler Metal buffers (`engine.hostFilled`).
- **`ramBacking(xfm)`**:
  - **`.snapshots`** (`qwen4`, `mistral5`, `dsv41`): detached snapshots in `HotPrefixCache.entries`, bounded by `max_kv_bytes`.
  - `dsv41` keeps RAM-only restore on snapshots. Published one-row and joined continuations share the remaining RAM cap after snapshots. Parking frees unused point slots and verify/undo scratch, then flushes and evicts excess state (all on SSD-only loads). The ledger counts parked owners separately from hot snapshots.
  - **`.seats`** (served `hy4flash` via `prefix_controller.ramBacking`): parks live request state in preallocated seats (`m.seats.len == config.max_concurrent`, per-seat `Lives` table) rather than copying into `HotPrefixCache.entries`. With RAM retention enabled (even with SSD off), `attachPrefixCache` enables `hc.seats_ram_enabled` under clamped `hc.seat_ram_cap`, enforced via `releaseSeats` and reported under `hot_bytes`. With both tiers off, `entry.prefix_cache` is `null` and parked seats reset cold.
- **Seat selection (`src/arch/prefix_controller.zig`)**: `take(views)` picks the free seat continuing the prompt furthest (`Turn.ownFrom`, ties to most recently used), else an unparked seat, else the LRU parked seat (flushed to SSD before reuse). `release(views, spare)` evicts the LRU parked seat, sparing the waiting prompt's continuation seat until last. Seated `group_sched.restoreEnd` defers its synchronous GPU drain (`syncAndTrim`) while another seat is held unless `restoreEnd` itself drops still-held state (`heldBytes > 0` on `step == 0` or a failed `reserveSlot` cold fallback); when no other seat is held it drains as before.
- **Whole-state split-row tiers (`setDiskGrownSpec`, `points_hold_state = true`)**:
  - `dsv41` / `hy4flash`: `row_span = 8192` (`g<n>.safetensors` append-only row segments + small per-point `s<pos>.safetensors`).
  - `mistral5`: `checkpoint_stride = 4096`, `points_hold_state = true`; a prefill holds `checkpointMax = 1` detached point + incoming, a RAM entry up to `entry_checkpoint_cap = 8` with [lean points](#lean-points).
  - When `--kv-offload on` is active, `dsv41`, `mistral5`, and `qwen4` set `disk.kvp_required = true`, zeroing offloaded KV row divisors in `g*` (keeping only RAM-resident indexer/state rows in `g*` / `s*`) and requiring a valid v13 `.kvp` sidecar for restore.

<a id="basics"></a>
## Core invariants

- **Strict clamp & empty on failure**: every restore clamps (`truncate(final_len)`); a failed restore returns an empty cache. A restore always leaves at least 1 token to forward (1-token prompts cold-prefill). All-pad generations decline commit (`commitDeclinesPadOnly`). Every eviction loop has a no-progress exit (checked-out entries are unevictable).
- **Concurrent prefill**: With a live SSD writer, producers publish the prompt checkpoint for waiting siblings even if RAM retention is enabled or a live seat would keep it private. An SSD checkpoint wins a tie with a temporary RAM loan. If a stepped read fails, the follower can borrow the still-active producer's checkpoint again. A mirrored lean checkpoint uses the matching row holder on both ranks. Each follower reserves its own cache, forwards the unmatched suffix and samples independently. No usable checkpoint means normal lookup or cold prefill.
- **Hybrid non-bit-identity**: hybrid restores can drift up to ~0.05 nats (QSA chunking up to ~0.3 nats top-5); byte-stable greedy / KLD scoring runs with `--prefix-cache-mem off --prefix-cache-disk off`.
- **Prompt-end backoff**: always-on SSM snapshot sits 30 tokens before prompt end (`prefill_plan.ssmSnapshotBackoff`), or at the arch's template boundary (`arch_config.snapshotBackoff`, e.g. DeepSeek-V4.1 before the last assistant opener).
- **Single log line per request**: `[prefix] reused N of M prompt tokens from RAM|SSD|nothing, prefilling K; lookup and restore X ms` (`[dsv41-prefix]` on DeepSeek); `prompt_ms` excludes lookup/restore time.
- **Media-chain identity (persisted, manifest v10)**:
  - Each `MediaSpan` Wyhashes preprocessed pixels, grid, position, vision-tower storage seed (`--vision-bf16` vs affine-8), and prior spans; stored as hex (`vision_key`) plus `media_start`.
  - Both tiers enforce `MediaRule` (`crossKeyBoundary`) in both directions: a text prompt matching image placeholder ids stops before `media_start`; an image turn appending block `k+1` reuses up to block `k+1` from a block-`k` record.
  - Commits only extend/supersede under an equal `vision_key` (or pre-media text, `commitShares`), while chunk/segment/checkpoint donors (`commitSharesWithChain`, `chunkShareDonor`, `segmentDonor`, `donorShared`) link shared prefixes up to the new image. Whole chunks and row segments below `CommitParams.restored` are also linked directly (`restoredSource`, `restoredSegmentSource`) instead of rewritten.
  - Truncated writes (write-through, budget cut, rollback, cancel) claim only covered blocks via `truncatedMediaKey`. `HotPrefixCache.commit_media_chain` is consumed on commit entry before any early return.
- **Live rollback & direct-into-state restore**:
  - `dsv41` rolls live seated state back via `prefix_arch.rollbackLive` before consulting SSD/RAM unless a stored point reaches further. Off-grid live points flush via `live_points.flush` on handover, unload, 300 s idle, or shutdown.
  - <a id="restore-in-parts"></a>**Whole vs stepped SSD restore (`DiskTier.beginPoint`, `PointJob.step`, `endPoint`)**: Cooler whole-state archs (`points_hold_state`) skip empty `c*` stubs and scatter point + `g*` segment blocks directly into destination request buffers in [pack order](#pack-order-reads) with zero staging arrays. Under `DiskArm.stepped`, the scheduler advances one bounded read unit per tick ([server-lifecycle](server-lifecycle.md#restore-units)). Files stay pinned (`DiskTier.restoring`) so GC/cuts defer (`budget_deferred`) until `finishRestore`; invalidation or poisoning mid-restore cancels cleanly (`DiskCacheNoCheckpoint`) and re-runs with `DiskArm.off`. `error.Cancelled` never poisons an entry.

<a id="candidate-ranking-and-trimming"></a>
## Candidate ranking, trimming, and eviction

- **Ranking**: hybrid entries rank by restorable checkpoint position (`findBestRestorableMatch` / `bestHybridMatch`), ringed entries by `ringRestore`. A 0-row lookup is not a use (preserves LRU recency and drops admission protection).
- <a id="lean-points"></a>**Lean points (`SSMCheckpoint.lean`, `PrefixTraits.lean_points`, `entry_checkpoint_max`)**: where a point holds its whole state, rows included (`mistral5`), scheduler-managed slots set `Request.defer_checkpoint_rows = true` so mid-prefill and decode-end checkpoints stay lean (`captureLeanRequest`) while `Request.cache` owns DSA rows once; SSD write-through lends zero-copy row views transiently (`mistral5_sched.writeThrough` / `lendRowsForWriteThrough`) and end-of-request commit attaches/donates rows once onto the newest point (`mistral5_sched.commitOwn` / `attachRowsForCommit` + `releaseBuffersKeepPos`) before `Request.reset()` eagerly frees GPU KV. Every commit strips rows off points below (`leanPointsCapAlloc`), which keep fixed state and restore with the first row holder above them (`mistral5_prefix.restoreEntry`); oversized incoming commits and idle RAM victims trim cleanly via `trimLenForRowHoldingBudget` / `trimRowHoldingVictim` + `sliceRowHolderOntoLean`. A RAM-only cache's prefill (`hc.disk == null and hc.ram_enabled`) keeps lean grid points (`prefill_plan.thinHeld`); with an SSD tier attached, prefill writes grid points to disk whole (`checkpointMax = 1`) and does not hold lean grid points.
  - A lean point with no row holder above it is freed, and one is never written to SSD (`kv_disk_persist.filterLean`).
  - Its rows may come from a later run than its fixed state: the hybrid non-bit-identity of [Core invariants](#basics) applies.
- **Longer tier wins**: SSD beats RAM when its restorable position exceeds RAM by `MIN_DISK_ADVANTAGE_TOKENS` (256).
- **Cooler commit shrink**: when `hc.ram_enabled` is true, `prefix_ops.shrinkForCommit` trims trunk KV (`KVCache.shrinkToRows`) and MTP head KV/QSA before QSA handoff so entries bill used rows, not reservations; skipped under default SSD-only (`!hc.ram_enabled`). QSA handoff (`attachQsaHistoryToLatestMode`) is all-or-nothing.
- **Trimming before eviction**:
  - Oversized incoming commits trim to `trimLenForBudget` via real copy (`KVCacheSnapshot.trimmedCopy`; ringed entries trim only to a ring checkpoint via `ringTrimLen`); RAM-budget declines spill to SSD (`spillDeclinedToDisk`).
  - Byte-budget eviction (`reclaimFromLru` / `trimVictim`) trims an idle LRU victim to its last restore point leaving enough room (when `>= MIN_TRIMMED_VICTIM_TOKENS = 512`, non-ringed, non-MLA-rows, with QSA bank present), dropping spec payloads and re-billing `kv_bytes` and checkpoints (`rebillCheckpoints`). Count-cap and `evictLruToAdmit` evict whole.
- **Workload-fair LRU**: `lruIndexExcluding` evicts the LRU entry from the `cache_key` (`prompt_cache_key` > `metadata.user_id` > system-prompt hash) holding the most eligible entries.
- **SSD point bequest**: on SSD eviction, `bequeathPoint` hard-links the victim's highest shared point to a survivor sharing the same chunk/`g*` inodes and QSA segment hashes when the survivor lacks a point that high.

<a id="budget"></a>
## RAM budget & checkouts

- **Hard clamped cap**: the RAM hot-cache budget is clamped at load to headroom under the GPU ceiling and tracked dynamically (`reviseHotCacheBudgets` for 10 s after load/unload). A commit declines (never panics) if checked-out entries block satisfying count or byte caps; byte caps are evaluated after checkpoint shedding (`retainNewEntry`).
- **Checkout/donation (`Entry.checkout`)**:
  - Single-owner state machine (`beginCheckout` → `donateCheckout` right before `Generator.initWithOptions` → release/replace/evict; enforced by lint `entry-checkout`). An undonated checkout returns intact via `releaseCheckout`; donation also frees the entry's MTP/DFlash snapshots. `findReplaceTarget` unconditionally reclaims `commit_slot`'s own donated checkout (trimming prior checkpoints, rings, and `disk_restored` to `replaceKeepLimit`), and `keepTakenPrefix` clears `media_start`/`vision_key` when cut at or before `media_start`.
  - `checkoutIfEligible` and `checkoutRestored` decline if sibling slots hold shared views (`EntryIdSet.addLiveShared`) or `Entry.snapshot_gen` changed.
  - Off SSD-first, a warm hit that does not fit takes over on demand (`checkoutRestored`: full hit first; partial hit only after evicting all other idle entries, keeping shared prefix + checkpoints; ringed entries take whole only).
  - `last_restored_*` is per-model and restored before media-interrupted resumes (`setLastRestored`).

<a id="defaults"></a>
## Defaults: SSD on, RAM off

Both tiers resolve per model at load via `settings_resolve.resolvePrefixCache` (`flag > model_key > server_key > default`), stored in `ModelConfig.prefix_cache` (atomic/seq-locked for live reads/updates):

- **RAM tier (default off)**: `--prefix-cache-mem <size|off>` > `<model>.prefix_cache_mem_gb` (`0..512`, 1 decimal) > `server.prefix_cache_mem_gb` > `0` (off).
- **SSD tier (default on, 20 GiB cap)**: `--prefix-cache-disk <size|off>` > `<model>.prefix_cache_disk_gb` (whole GiB `0..1048576`) > `server.prefix_cache_disk_gb` > auto formula.
- **Auto SSD formula (`disk_placement.resolveDiskBudget`)**: binary GiB (`1 GB = 1 GiB`),
  `min(32 × pinned_ctx × diskBytesPerToken + 2 GiB, 20 GiB, free_disk + tier_bytes - 4 GiB)`.
  `DISK_FREE_RESERVE = 4 GiB` governs load resolution, `refreshDiskBudget`, and admin reporting. `operator_cap` stores only the flag/formula/20 GiB cap (never transient free space), and the tier's own `diskBytes` count as free so restarts on full disks do not self-evict.
- **Attach & self-rearm**: `attachPrefixCache` (`src/model_load/prefix_attach.zig`) attaches SSD before sizing RAM/bills; failure sets `prefix_cache.disk_declined` (causing `billing/policy.diskTierOn` to return false). `scheduler.rearmDeclinedTiers` probes at most once per 60 s (`REARM_PROBE_NS`, 5 s if busy) or immediately on `prefix_cache_disk_gb`/`memory_budget_gb`/`weight_budget_gb`/`ssd_budget_gb` save, logging `[disk-cache] re-armed (<why>): <n> GB at <dir>` on recovery.
- **Root & logging**: default root `~/.sushi/kv-cache`, overridden by `SUSHI_PREFIX_CACHE_DIR`. Startup logs `Allocating <N> GB SSD for the prefix cache (...) at <dir>` (and RAM line only when RAM is on); each finished turn logs `[disk-cache] usage <used> / <budget> GB, <n> entries`.

<a id="ssd-first"></a>
## SSD-first, fingerprints, and restore-point lifecycle

- **SSD-first (`prefix_cache.ssdFirstActive`)**: active when SSD is on and either the arch is SSD-first capable or RAM retention is off. With RAM off, zero idle RAM snapshots are kept; with RAM on, SSD-first floors at 1 session (or `session_floor = max_concurrent` on ledger loads, parked bytes reclaimed via `HotPrefixCache.releaseSessions` sparing the waiting prompt's best match).
- **Fingerprints & namespaces**: hash model path, `config.json` size/mtime + overrides, sorted weight shards size/mtime, `ngram_table.bin` size/mtime (statted through symlinks, never content-hashed), plus arch layout tag:
  - `qwen4`: `gdn-f32-state-v1` (default) or `gdn-gate-f32-v1` (`--qwen-gdn 16`), plus `-loop-v2-t{T}-{digest}`, `-kvoff1`, `-pick`/`-cbias` when non-zero.
  - `dsv41`: includes `--drop-expert` digest, non-zero `-pick`/`-cbias`, drafter state, and kv-offload mode.
  - `mistral5`: `mistral5-gdp-dsa[-mtp][-i8gs16]-v3[-kvoff1]` + `-cbias` when non-zero.
  - `hy4flash`: `hy41-state-v2` (`sym_i8_gs16` / BF16, zero `c_biases`, interleaved M-RoPE). Each merged image row includes a newline column; text resumes after `max(rows, columns)` rotary positions while KV rows stay physical. Append `-cbias` when non-zero.
  - KV quant width is matched per manifest entry, not in the namespace.
- **Media chain (`request_media.zig`, `prefix_policy.mediaShareLimit`)**: multimodal prompts key each entry by the cumulative content hash of its covered image/video spans plus first placeholder start (`MediaStamp`), allowing follow-up turns to reuse KV across earlier images. For images that still fall past the restored KV prefix (e.g. rolling-window pruning of an earlier image), each loaded `VisionEncoder` maintains a bounded host-RAM LRU embedding cache (`src/vision_emb_cache.zig`, 64 MiB–512 MiB scaled by `@min(total_ram, model_mem_budget)`, `0` when `!config.visionEnabled()`, freed on unload) keyed by SHA-256 of the image payload + patch grid so unchanged images skip both encode-stage decode and GPU vision encoding. On static-ledger loads, live `emb_cache.total_bytes` is accounted on `Line.parked_host` (`static_bill.parkedBytes`), capped to `l.room()` on insert, and evicted under admission or donor pressure (`evictBytes`).
- **Stream discipline**: cache array ops run on `arraysStream` (Cooler engine stream when loaded on Cooler); lint `cache-gpu-stream` bans direct `gpuStream()` in `prefix_cache*.zig` and `ssm_cache.zig`.

<a id="thought-points"></a>
### Thought points & <a id="decode-end-points"></a>decode-end points

- **Thought point (`scheduler.armThoughtPoint`)**: armed on thinking + tools requests (`prompt >= 512` ending in `<think>`, speculative decode). Cuts the round carrying `</think>` at the closer (`mtp_plan.thoughtRound`), verifies edges survive template re-render (`thoughtEdgesSurvive`), and bills one extra checkpoint (`WarmPrefix.thought`). Superseded on Qwen by a decode-end point.
- **Decode-end point (`scheduler.takeDecodeEndPoint`, `arch_sched.takeDecodeEndPoint`)**:
  - **Qwen4**: armed with MTP + checkpoints enabled; taken on natural EOS when `Generator.trunk_stands_at == committed` (MTP round or joined plain tick, never serial finish) and `replyEdgesSurvive`. Hands over live state without copying (`handOverSsmCheckpoint`), supersedes the thought point, and appends the final head token row.
  - **Mistral 5 (`mistral5_sched.armDecodeEndPoint` / `takeDecodeEndPoint`, `mistral5_prefix.captureDecodeEndPoint`)**: armed whenever checkpoints and prefix cache are active; taken on natural EOS (including an accepted drafted `</s>`) when `Generator.trunk_stands_at == r.cache.pos == ctx.cache.step == committed`, `r.verify == null`, `gen.pending == null`, MTP handover hidden is live when MTP is on, and `mistral5_chat.replyEdgesSurvive` confirms `[THINK]`/`[/THINK]`, prose edges, and canonical `[TOOL_CALLS]`/`[ARGS]` JSON survive v15 re-rendering. Captures a lean point under `defer_checkpoint_rows = true` (avoiding a 3× EOS KV spike; rows are donated once in `mistral5_sched.commitOwn`, or omitted when `disk.kvp_required` so `.kvp` carries KV) while keeping the prompt-end point lean in RAM for diverging follow-ups.

<a id="respelling"></a>
### Prompt respelling

`prefix_policy.respellMatch` + `HotPrefixCache.respelledPrompt` (invoked once in `admitPendingLocked` before admission) aligns a prompt against the best matching stored/live record by comparing decoded text bytes between added tokens (`Tokenizer.isAddedId`). When the model previously emitted unmerged tokens that the client's tokenizer later merged, respelling adopts the record's token ids up to the match so every downstream lookup hits the reply-end point without forking. Skipped for explicit token-id prompts (`SubmitParams.keep_ids`), media prompts, cache-bypass requests, or when extra tokens would exhaust `max_tokens`.

<a id="held-points"></a>
### RAM-held off-grid points (Qwen)

Under SSD-first, `qwen4` sets `holds_off_grid_points = true`: on-grid points (`POINT_GRID = 8192`) write through to SSD, while off-grid points (prompt end, reply end) stay in RAM (`DiskTier.held`) as serialized safetensors bytes:

- **Fixed load-time budget (`billing/policy.heldPointsBudget`)**: `max_concurrent × HELD_POINTS_PER_REQUEST (2) × heldPointBytes` plus 1 point of commit slack (`DiskTier.held_slack`, settled in `settleHeld` after index insert so a write failure never leaves a dangling index entry).
- **Spares & spill**: extending commits keep the newest prior point as a spare (for regenerations); over cap, spares flush to SSD first, then oldest points (never dropped, sparing `restoringPos`). Remaining held points flush on model retire/unload, 300 s idle, or shutdown; `kill -9` loses only un-flushed held points (next scan falls back to the last grid point).

<a id="checkpoints-on-ssd"></a>
### Checkpoint grid and retention on SSD

- **Grid & caps**: restore points sit on an 8192-token grid (`POINT_GRID = 8192`, `mistral5` 4096) plus prompt/reply tip; SSD retains up to `SSM_DISK_MAX_PER_ENTRY = 160` points/entry (covers 1M tokens). `--ssm-checkpoint-max` (default 16) caps only in-RAM states (`thinHeldCheckpoints` skips released states). Mid-prefill write-through is grid-only (`live_points.Stage.tip`, `releaseOffGrid`) and waits for the first point above `MIN_PERSIST_TOKENS` (512).
- **Superseded & budget thinning**: `dropSuperseded` drops obsolete off-grid points below the request's restore point. Over budget, `thinOffGridPoints` drops off-grid points (LRU first, sparing MRU and held points) before evicting whole entries (`gcToBudget`). If a single entry still exceeds the budget, `pointBudget` drops oldest points, or `budgetTarget` cuts the entry to the highest fitting restore point.
- **RAM+SSD split**: when an SSD record holds older checkpoints, RAM keeps only the newest `CHECKPOINT_HOT_KEPT = 2` (`keepNewestCheckpoints`).

<a id="file-layer"></a>
## File layer: flat CAS blob store (`FORMAT_VERSION = 2`)

Every SSD tier file op runs through `DiskTier.fs` (`src/kv_disk_fs.zig`) onto `src/prefix/store.zig` at `<root>/v/` (sole SSD backend; `DiskTier.dropPlainRecords` deletes legacy plain `e<id>` directories once on attach):

- **On-disk format (`src/prefix/store.zig`)**:
  - `<root>/v/format`: 12-byte header (`FORMAT_MAGIC = "SUSHICAS"`, `FORMAT_VERSION = 2`). Missing or mismatched v1 POSIX-VFS directories cleanly reset on open (`Recovery.format_reset`).
  - Flat two-level `(namespace, key)` address space (e.g. `("e1", "c000000.safetensors")`) with explicit blob refcounts for zero-copy fork sharing.
  - Content-addressed blocks keyed by 128-bit `(xxh3, wyhash)` (`src/xxh3.zig`, ~30 GB/s vs stdlib 1.3 GB/s; lint `std-xxhash3`), appended to `<root>/v/packs/<id>.pack` (`pack_limit = 1 GiB`). Unstructured blobs (`tokens.bin`, `meta.json`) split at `BYTE_BLOCK = 16 KiB`.
  - **Durability & compaction**: checksummed metadata journal records are written before applying mutations and flushed via Darwin-safe `F_FULLFSYNC` (with `E.NOTSUP` → `fsync` fallback) when `Options.sync_journal = !build_options.test_seams` is enabled. Auto-compacts into an atomic snapshot when journal exceeds `max(compact_min_bytes = 4 MiB, 2 × snapshot_len)`. An empty compacted store keeps only `state_record_bytes = 45` bytes (excluded from `DiskTier.diskBytes`).
  - **Space reclamation**: dead pack runs coalesce in `DeadRuns` and reclaim via 4 KiB-aligned `F_PUNCHHOLE` (`Vfs.reclaim`) on GC, entry delete, sweep, and open; empty packs unlink.
  - **Bounded FDs & page-cache bypass**: `PackFiles` keeps at most `max_open_packs = 64` descriptors open across any number of packs (writer pack pinned; readers LRU-evict idle packs and shed idle FDs under `ProcessFdQuotaExceeded`). Every `.pack` descriptor applies Darwin `F_NOCACHE=1` and `F_RDAHEAD=0` (`configurePackFd`) to avoid UBC RAM bloat while metadata files (`format`, `journal`, `snapshot`) stay cached.
  - **Read-only admin open**: `Options.read_only = true` replays the journal and attaches packs read-only without mutating files (`AccessDenied` on writes).
- **Row-group tensor codec (`src/prefix_vfs_tensors.zig`)**:
  - Row-mapped tensors split on absolute `GROUP_TOKENS = 256`-token boundaries (KV/latent chunks axis 2 from `c0`; rings axis 2; `spec.safetensors` / `qsa.safetensors` / `g*` segments at their own row divisors); fixed tensors split at `FIXED_PART = 8 MiB`; header block last. Rewriting identical groups stores zero new pack bytes.
  - <a id="pack-order-reads"></a>**Pack-order scatter reads**: `Reader` (`Vfs.readRun` / `Vfs.readRunStaged`) sorts pinned block extents by `(pack, offset)`, splits large contiguous spans into bounded runs (`<= 8 MiB`, `<= 256` slices per run), and fans multi-run restores out across worker threads (`SUSHI_RESTORE_WORKERS`, `1..32`, default `8`; zero-spawn serial fallback for `<= 1` worker). Multi-slice runs `>= 64 KiB` read via 16 KiB-aligned `pread` into a reusable per-worker page-aligned staging buffer (`<= 2 MiB`, `<= 64 MiB` across 32 workers) to stay on Darwin's `F_NOCACHE` DMA fast path, falling back to coalesced `preadv` (capped at 1024 iovecs / 1 GiB) for small, single-slice, or unstaged runs, with no VFS lock held and in-place `(xxh3, wyhash)` verification. Corrupt/short blocks fail as `TensorError` and poison the entry (`poisonUnreadable`, skipped when `memoryRefusals()` moved).

<a id="disk-budget"></a>
### SSD byte budget & eviction

- **Physical accounting (`DiskTier.budgetBytes`)**: live CAS bytes (`Vfs.liveBytesBeyondEmpty`) + writer-staged bytes, capped at `total_bytes` minus RAM-held points so shared blocks between forks are billed once on volume, not per entry.
- **Eviction victim (`evictionVictim`)**: LRU entry (never MRU, which may have an in-flight commit, and never a `kvp_base` still referenced by live heirs) whose removal frees the shortfall or at least half its own bytes; falls back to largest freers, then plain LRU. With one entry left, `enforceBudget` cuts it to `budgetTarget` (or drops it if nothing fits or poisoned).

<a id="one-tier-per-root"></a>
## Concurrency, locking, and corruption handling

- **One live tier per root**: `DiskTier.root_lock` holds an `flock` on `<root>/.lock` (`init` → `deinit`, never unlinked). A second concurrent process opens a private root `<root>/p<pid>-<n>` (removed on `deinit`; crashed private roots reaped after 10 min by `reapPrivateRoots`). Namespace deletes hold `<base>/<fp>.gate` outside the deleted tree.
- **Token & integrity checks**: every restore re-reads `tokens.bin` up to restored length (`DiskCacheTokenMismatch` poisons). Missing/short/corrupt chunks or blocks poison the entry (`poisonUnreadable`, except memory refusals which log `e<id> kept`).
- **Lazy LRU touch**: read-only restores bump `last_used` in memory and set `IndexEntry.meta_dirty = true` without rewriting `meta.json`; flushed as a VFS `.touch` on shutdown.

<a id="ssd-flush"></a>
## Background SSD writer & flush

- **Whole post-response flush**: commits snapshot live state before RAM trim into `pending_disk`; after the response, `appendCommitWhole` stages it in `FLUSH_PIECE_BYTES = 2 GiB` pieces (max `MAX_FLUSH_PIECES = 64`; checkpoints/rings ride outside the piece bound) onto `kv_disk_writer.zig` (FIFO queue, host byte permit = `clamp(RAM/128, 128 MiB..1 GiB)`, files `> permit/2` split into multi-part tickets `Vfs.holdPart`).
- **Non-blocking inference**: the writer hashes (`hashBlocks`) and fills pack bytes (`fillBlocks`) outside the VFS lock; `Writer.fence(path)` waits only for in-flight ops on `path` (aborting multi-part tickets cleanly after the active part finishes). `tokens.bin` appends new tails; `meta.json` lands last so kills keep the prior valid length.
- **Chunk linking**: writer-armed tiers hard-link diverging turns' whole shared chunks (`chunkShareDonor`).

<a id="spec-state"></a>
## Speculative & QSA segmented sidecars

- **Adoption**: `Entry.mtp` / `DflashSnap` adopt only when `base + step == matched` (single owner; `runPrefill` clears locals before `initWithOptions`).
- **Segmented MTP (`p<j>.safetensors`) & QSA (`q<j>.safetensors`) (manifest v12, `SIDE_SEG_SPAN = 8192`)**: whole 8192-row segments store once and link/keep by Wyhash; `spec.safetensors` / `qsa.safetensors` carry only leftovers and the tail past the last segment. Write-through commits without spec remove `spec.safetensors` while keeping `spec.segs` billed (`"spec":{"bytes":0}`) for turn-end reuse.
- **Looped QSA extra KV**: under `--loop-depth >= 2`, QSA loop extra-pass K/V rides segmented `qsa` storage (`l{i}.xk`/`xv`...) instead of duplicating per checkpoint in `s<pos>.safetensors`.
- **Prefill QSA lend**: `writeThroughHybrid` lends live pooled QSA banks zero-copy (`lendQsaHistoryToLatest`, dropped before return) so write-through points never lag behind with `DiskCacheQsaHistoryGap`.

<a id="write-counters"></a>
## Write counters, <a id="tier-counters"></a>tier counters, and <a id="admin"></a><a id="listing-and-clearing-from-the-admin-api"></a>admin API

- **Write counters (`src/disk_write_stats.zig`)**: per-tier (`/props`) and process-wide (`/metrics`, `/metrics.json`) counts of filesystem-accepted `written` bytes vs CAS `stored` bytes (pack + journal delta) across kinds `kv` (`c*`), `ssm` (`s*`/`g*`), `qsa` (`qsa*`/`q*`), `spec` (`spec*`/`p*`), `ring` (`r*`), `meta` (`meta.json`/`tokens.bin`), plus separate `failed` bytes.
- **Tier counters (`src/cache_stats.zig`)**: relaxed atomics for `sushi:prefix_cache_tier_hits_total{tier=hot|held|ssd}` (counted on prefill completion via `recordKeptRestore`, never on discarded `QsaHistoryGap` retries), `*_evictions_total` / `*_evicted_bytes_total`, and `sushi:prefix_cache_hot_bytes` (per-model gauges `LoadedModel.hot_gauge` drive admission credits).
- **Admin API (`src/prefix_cache_admin.zig`)**: lists namespaces read-only (`Options.read_only`), queues model clears (`prefix_clear_queue` → `Writer.fence(null)` → `DiskTier.invalidateAll`, refused if `refcount > 0`) and live `set_cap` updates (`operator_cap` + `refreshDiskBudget`), and sweeps unheld stale roots via `.lock`. `disk_placement.cacheVolume` reports resolved mount/free space (null for nonexistent explicit `SUSHI_PREFIX_CACHE_DIR`).
- **Restore tape**: `SUSHI_RESTORE_TAPE=<abs>` writes `lookup`/`tier`/`gen` JSONL rows (`src/restore_tape.zig`, `tests/diff_restore_tape.py`); `tests/replay_ssd_writes.py` replays multi-turn/crash flows (`SUSHI_TEST_CRASH_AFTER_LANDINGS`).

## Guards

`tests/test_prefix_cache_disabled.sh`, `tests/test_prefix_cache_mem.sh`, `tests/test_prefix_cache_restart.sh`, `tests/test_prefix_cache_ssd_default.sh`, `tests/test_prefix_cache_tiers.sh`, `tests/test_prefix_cache_workloads.sh`, `tests/test_prefix_cache_admin.sh`, `tests/test_prefix_cache_rearm.sh`, `tests/test_prefix_reuse.sh`, `tests/test_vision_prefix_cache.sh`, `tests/qwen4/test_qwen4_mtp_head_persist.sh`, `tests/qwen4/test_qwen4_decode_end_point.sh`, `tests/test_restore_tape_diff.sh`, `tests/test_replay_ssd_writes.py`.
