# Engine: prefix cache and SSD-first

How prompt-prefix KV reuse works: the hot RAM cache, hybrid (GDN/QSA) restore points, the SSD tier and SSD-first
mode, checkouts and donations, spec state riding the cache, and GLM's native state. Read this before touching `src/prefix_cache.zig`,
`src/kv_disk_cache.zig`, `src/prefix_policy.zig`, `src/disk_format.zig`, `src/disk_placement.zig` or `src/kv_disk_writer.zig`.

Index: [CLAUDE.md](../CLAUDE.md#docs-index). Related: [engine-kv-cache](engine-kv-cache.md),
[engine-memory-admission](engine-memory-admission.md), [engine-mtp](engine-mtp.md),
[mimo2-arch](mimo2-arch.md#sliding-layers-the-ring).

## Code map

| File | Role |
|---|---|
| `src/prefix_cache.zig` | Hot prefix cache struct, public types, lifecycle, and method delegations (`--prefix-cache-mem`, `max_kv_tokens` eviction) |
| `src/prefix_cache_index.zig`, `src/prefix_cache_evict.zig`, `src/prefix_cache_commit.zig` | Hot prefix cache focused modules: RAM lookup/restore (resetting target cache on failed spec clamp or `QsaHistoryGap`) & digests; takeover/checkout, trim math (skipping released checkpoints on all arms, strict reclaim progress) & eviction; commit, SSD spill/flush & checkpoint donors |
| `src/scheduler/prefix_ops.zig` | Scheduler-level commit, SSD-only/Cooler `shrinkForCommit` guard (`hc.ram_enabled`), `finalizeSlotOnce`, and state release orchestration |
| `src/ssm_cache.zig` | Shared GDN/SSM checkpoint capture, RAM/disk checkpoint retention, and type-erased `ReplaySlot`/`AuxSlot`/`AuxHooks` seams (QSA accelerator state lives in `src/qwen4/qwen4_qsa_state.zig`) |
| `src/live_points.zig` | Live restore-point tracking (`onDisk`, `markOnDisk`, `anyUnflushedFrom`, `write`, `releaseOffGrid`, `flush`) shared by DeepSeek-V4.1, Hy4-Flash, and Step-5 |
| `src/arch/prefix_controller.zig` | Unified arch-agnostic restore-point & seat prefix controller (`Lives`, `Controller`, `EngineBridge`, pure cursor/point invariants, seat lifecycle, write-through, flush, rollback, and whole/stepped SSD restore `DiskJob`), host-tier tested |
| `src/kv_disk_cache.zig` | SSD tier struct, public types, lifecycle, and method delegations (`--prefix-cache-disk`) |
| `src/kv_disk_restore.zig`, `src/kv_disk_persist.zig`, `src/kv_disk_index.zig` | SSD tier focused modules: lookup & restore; commit/chunk/sidecar/ring/held persistence & donor linking; manifest/scan, poisoning & budget/GC/cut |
| `src/safetensors.zig` | Native Zig safetensors header/tensor reader and writer directly to/from Cooler Metal buffers (`arraysOn` primary) or legacy MLX arrays |
| `src/prefix_policy.zig` | The cache's rules on positions, lengths and byte counts, host tier: the checkpoint drop index and `ThinPolicy`, `specAdoptPlan`, the ring mark positions, the shed simulation, the lookup's `BestMatch`, the eviction victim (`lruIndexExcluding`), the shared-return stop and the restore lien. [Policy and format](#policy-format) |
| `src/disk_format.zig` | The SSD record's wire format, host tier (`META_VERSION_MAX = 12`): the safetensors header, `IndexEntry` and the `meta.json` manifest (render, version stamp, parse). [Policy and format](#policy-format) |
| `src/disk_placement.zig` | The SSD tier's default budget (`resolveDiskBudget`), cache roots and model fingerprint, and the startup/usage lines |
| `src/kv_disk_writer.zig` | Background CAS op writer thread (FIFO queue, byte permit, path fencing, allocation-free broken multi-part ticket tracking) |
| `src/kv_disk_fs.zig` | Every file operation of the SSD tier on the content-addressed CAS layer ([file layer](#file-layer)) |
| `src/prefix_vfs.zig`, `src/prefix_vfs_tensors.zig` | The content-addressed layer: blocks, packs, journal, snapshot; tensor files as row-group blocks decoded directly through `safetensors.zig` ([file layer](#file-layer)) |
| `src/arch/prefix.zig` | The seam: dispatch over the arch's `prefix` module (restore target `State`, per-entry `Rows`, per-cache `CacheState`, the hooks below, the QSA-history `disk` section, the SSM-entry `aux` accelerators). The three files above name no arch. [Arch seam](#arch-seam) |
| `src/cache_stats.zig` | Process-wide relaxed atomics for tier hits (`hot`/`ssd`/`held`), evictions, hot residency, and token cache counters |
| `src/disk_write_stats.zig` | Cumulative write bytes by file kind, per tier and per process ([write counters](#write-counters)) |
| `src/restore_dump.zig`, `src/restore_tape.zig` | Prefix-cache restore diagnostics (`tests/diff_restore_dump.py`) and deterministic JSONL restore/tier/gen tape (`SUSHI_RESTORE_TAPE`, `tests/diff_restore_tape.py`) |
| `src/glm5/glm5_prefix.zig` | GLM restore points and the `HotPrefixCache` arms and tests that serve them: KDA checkpoints, MLA rows, their SSD layout ([GLM](glm5-prefix-cache.md#glm)) |
| `src/dsv41/dsv41_prefix.zig` | DeepSeek-V4.1 restore points and the `HotPrefixCache` arms and tests that serve them: the whole request state as one checkpoint, both tiers ([DeepSeek](dsv41-arch.md#prefix-cache)) |
| `src/hy4flash/hy4_prefix.zig` | Hy4-Flash restore points (`row_span = 8192`, `setDiskGrownSpec`), per-seat `Lives` / `rollbackLive`, `ramBacking` (`.seats` when served), `parkedSeatBytes`, and direct-to-`Rows` SSD restore (`[hy4-prefix]`) |
| `src/step5/step5_prefix.zig` | Step-5 restore points (`row_span = 8192`, `setDiskGrownSpec`, namespace `step5-state-v1`), per-seat `Lives` / `rollbackLive` (5 snapshot pairs/layer: SWA-512 rings, full-layer KV, FP8 E4M3fn summaries, pending tails; [Step-5](step5-arch.md)) |
| `src/qwen4/qwen4_prefix.zig` | Flash-Next: the QSA-history section of a hybrid SSD record (`qwen4_disk_qsa.zig`), the QSA / GDN-replay accelerators of an SSM entry, the in-checkpoint MTP head's adoption |
| `src/mimo2/mimo2_prefix.zig` | MiMo: no state of its own; the sliding ring is a cache kind the hot cache and the SSD tier serve ([ring](#basics)) |

<a id="policy-format"></a>
## Policy and format

The rules and the bytes sit apart from the arrays they act on, so the host tier tests them on recorded position lists
and golden strings (`zig build test-host`, no GPU, no lock).
- **`prefix_policy.zig`**: no function reads an MLX array. `prefix_cache.zig`, `ssm_cache.zig` and the arch bodies keep
  the old names (`ThinPolicy`, `positionDropIndex*`, `ssmCheckpointDropIndex`, `SpecAdopt`, `specAdoptPlan`,
  `ringMarkPositions`, `HotPrefixCache.shedSurvivorBytes`, `restoreWouldPinEntry`, ...) as re-exports or one-line
  wrappers. The walks over `entries` stay in `HotPrefixCache` and ask the policy for the decision: the winner of a
  lookup (`BestMatch.offer`, ties to the longer raw match, then the earlier entry), the victim (`lruIndexExcluding`:
  the LRU of the `cache_key` holding the most eligible entries), the newest entry (`newestIndex`, which side wins a tie
  is named at the call), and whether an eviction handed back too little to go on (`evictionWasShared`).
- **`disk_format.zig`**: the record's bytes do not change with a refactor, only with a manifest version.
  `encodeHeader` writes the 8-byte length and the header JSON in one buffer; `renderMeta` and `metaVersionFor` write the
  manifest and stamp the lowest version that describes the entry; `parseManifest` reads a manifest into scalars and
  borrowed lists, and `loadEntry` then checks files against it (a record whose `media` block names no boundary is
  refused before any file is read). `META_VERSION_MAX = 12` (`disk_format.zig`): the golden strings in the file's tests pin a plain entry and a v11 entry (`full_manifest`), while v12 segment manifests (`spec.segs`, `qsa_history.segs`) are pinned separately; the SHA-256 pins of the three entry directories stay in `kv_disk_cache.zig`.
  `HEAD_MARKS_MAX` (the marks a head sidecar records) is the format's constant; the QSA code takes `QSA_HEAD_MARKS_MAX`
  from it, so the file imports no arch.
- Entry walks in `HotPrefixCache` are bounded by the entries its memory holds and none grows with the context, so
  they stay walks.
- **The RAM hot cache's entry count is the model's resolved `max_concurrent`** (default 1; `--prefix-cache-entries` is
  removed and refused by name): past it the oldest conversation goes, and the `--prefix-cache-mem` budget and admission's
  reclaim can drop one sooner. A load sets the count, so a reload takes a changed `max_concurrent`; the SSD tier keeps
  its byte budget. A smaller count evicts at once through `setMaxEntries`, sparing checked-out and live-restored entries.
  Where a model sets `max_kv_tokens`, its retained entries count in that token pool and a request
  that needs the room evicts them oldest-first; an entry a live request holds or restores from counts once, in that
  request's reservation. A `[queue]` wait line's held count uses the same once-only tally as the cap decision
  (`sched_policy.heldTokensFor`), never a second count of a sibling's restored entry.

<a id="arch-seam"></a>
## Arch seam

The hot cache, the SSD tier and `ssm_cache.zig` name no arch. What is an arch's own is declared by its
`src/<arch>/<arch>_prefix.zig` (the arch's `prefix` declaration) and reached through `src/arch/prefix.zig`, `inline else`
over the enabled archs:
- **`State`** (GLM: the request; DeepSeek, Hy4-Flash: the model): `Recurrent.arch`. A lookup with one restores through the hooks
  `rollbackLive` (DeepSeek-V4.1 and Hy4-Flash), `restoreDisk` (the SSD arm; null is a cold prefill, never the dense chunks),
  `restoreEntry` (the RAM arm; returns the position installed) and `handover` (the state is about to be replaced),
  and `reset`.
- **`Rows`** (GLM's MLA rows): `Entry.rows` / `PendingDiskFlush.rows`, billed in `rows_bytes`. The commit hands each tier
  its own (`TierRows`), trims and shares them through the wrapper, and the SSD flush writes them with the arch's own
  layout (`persistRows`); `keepThrough` drops the checkpoints past the rows.
- **`CacheState`**: `HotPrefixCache.arch.<arch>` (DeepSeek's `dsv41_prefix.Lives` and Hy4-Flash's `hy4_prefix.Lives` live-state records).
- **`arraysOn(config)`**: the stream a load's cached state lives on when it is not MLX's: a Sushi Cooler load's
  (`cooler_side.stream`), the engine's. The load sets it on the hot cache and the SSD tier as it arms them (`arrays_on`); from then it
  outranks the stream a caller passes, and the tier's reads build directly on it via `safetensors.zig` (`makeArrayFilled`) and
  `prefix_vfs_tensors.loadTensors` straight from verified CAS blocks into Cooler Metal buffers (primary Cooler path) or legacy MLX arrays (`mlx.newData`), with zero `mlx_{load,save}_safetensors` calls.
- **`checkpointsRequired(config)`**: `shouldUse` is off without SSM checkpoints for an arch whose request state is one.
- **`adoptSpecHead`**: the in-checkpoint MTP head's snapshot adopted by the model's own head (Flash-Next), with its log lines.
- **`disk`** and **`aux`** (Flash-Next): the `qsa.safetensors` section of a hybrid record (`DiskTier.persistQsaHistory`
  and its siblings) and the QSA / GDN-replay accelerators `SSMCacheEntry` carries. A build without that arch gets
  inert stand-ins, so no record carries the section.

Bytes on disk are the arch bodies' own and have not moved: `DiskTier: the bytes of a dense, a hybrid-with-QSA and a
head-sidecar record are pinned` holds the SHA-256 of each entry directory.

The scheduler, the server and the arch tests still call GLM's and DeepSeek's entry points by their old names on
`HotPrefixCache` (the compat block at its top); each owner moves to the dispatch and the block goes with the last.

## Basics

- KV reuse via prompt-prefix matching; invalidated after tool calls + pad-only gens (`commitDeclinesPadOnly`: only an
  ALL-pad generation declines); hot cache spills to SSD; RAM invalidation propagates to disk.
- Restore ALWAYS clamps (`truncate(final_len)`); a failed restore hands back an EMPTY cache; every eviction loop has
  a no-progress exit (checked-out entries are unevictable). A restore leaves a token to forward: a one-token prompt
  prefills cold (its full hit restored everything and the empty prefill crashed upstream).
- **Media keys are a CHAIN** (`MediaSpan`: per block, a hash of its pixels, its position and every block before it;
  the entry key is the last). An entry keyed by a request's block k restores up to block k+1, so a turn that appends
  a screenshot reuses everything before it; any other key mismatch shares only the text before the first media row
  (`crossKeyBoundary`). The splice resumes at the placeholder count inside the restored prefix.
- **BOTH tiers apply that one rule, and the SSD tier stores the identity to apply it to** (`vision_key` +
  `media_start` per record, manifest v10). `prefix_cache.MediaRule` closes over the request's chain and the tier asks
  it per candidate (`kv_disk_cache.MediaLimits`), so the tier never learns what a pixel is. The rule is load-bearing
  in BOTH directions: placeholder ids are ordinary vocabulary entries, so a TEXT prompt can match a media record's
  tokens past its first image row while the rows there are that record's pixels — a text request is held to the
  record's pre-media text, never given its image rows.
- **A commit reuses a record only under its own media key** (`DiskTier.commitShares`, the rule with no chain): it is
  superseded by, extends or tops up a record only where that record's rows are its rows, an equal key or text wholly
  below both sides' first media row. Two same-size images render the same placeholder ids, so a token-only match let
  image B's commit extend image A's record and restore A's state. A turn that appends a second image gets a fresh record
  (not an extend, so earlier branches keep their key), while its chunk and row-segment donors (`commitSharesWithChain`,
  `chunkShareDonor`, `segmentDonor`) and RAM checkpoint donors (`donorShared`) apply the request's `media_chain` to
  hard-link chunks and row segments and inherit checkpoints up to the new image's start.
- **Past the donor's share, a record links the whole chunks and row segments below its restored rows**
  (`CommitParams.restored`, `LookupResult.disk_restore`, `restoredSource`, `restoredSegmentSource`): the slot read
  those rows from that entry's files, and re-serialized they are the same bytes (the re-serialization test), so the
  record holds what it would have written. A row the request recomputed (past its restore point) is written, never
  linked. An image turn used to rewrite its whole restored prefix past the first image: 66 MB a turn of a 100k-token
  conversation with a screenshot every other turn, and ~170 MB of row segments per image turn on DeepSeek-V4.1.
- **`HotPrefixCache.commit_media_chain` is a borrow of the slot's chain**: the commit takes it first
  (`prefix_cache_commit`), before any return, so a path that writes nothing never leaves it for the next request's
  consumer to apply.
- **A record claims only the media blocks its rows cover** (`truncatedMediaKey`): a write-through chunk, a budget cut,
  a live rollback/flush, or a cancelled prefill that stops between two blocks claims the chain up to the last block
  inside it. Key 0 means no media row at all, which is what lets a text prompt share a record whole. Overclaiming is
  safe (an equal key is clamped by `kv_len`, a different one falls to the pre-media text) but costs the reuse of the
  blocks the record does hold.
- **The media key is a PERSISTED format.** It is `mediaChain`'s Wyhash over each block's preprocessed pixels, grid and
  position (`request_media.zig`), stored as hex because a u64 key runs past JSON's i64. Changing what it hashes without
  changing the hash would make a stale record match a prompt it does not describe; a changed hash only costs misses.
  The tier fingerprint (model dir + `config.json`) covers the tower's weights, and `ImageData.pixels` is already
  post-preprocessing, so a preprocessing change rolls the key by itself. The tower's storage is in the key's seed
  (`--vision-bf16` or the requantized affine-8 tower give other rows for the same pixels); text records stay shared.
- **A restore is not bit-identical on a HYBRID** (≤ 0.047 nats; the chunking class ~0.3 nats top-5 for QSA state) ⇒
  byte-stable greedy needs the prefix cache off (`--prefix-cache-mem off --prefix-cache-disk off`). On Sushi Cooler a restore at the request's own point says the
  cold bytes; one from another prompt's record (every multi-turn append) reaches the tail in two spans where cold
  forwards one, so it is deterministic but not cold's bytes (tiny flips at token 0, the stq4 cut at 6). The contract
  holds both. Open (R2): chunked against one forward can select a different QSA block set exactly at the indexer
  budget (kv 2049). A hybrid cache hit moves the top logprob ~0.2 nats, so any
  scorer boots with the cache off.
- Every request logs one `[prefix] reused N of M prompt tokens from RAM|SSD|nothing, prefilling K; lookup and restore X ms` line (`[dsv41-prefix]` on DeepSeek); `prompt_ms` is the prefill's compute and holds none of that time ([server-http-apis](server-http-apis.md#single-truth-gauges)).
- The always-on SSM snapshot sits 30 tokens BEFORE prompt end; a restored tail inside that window forwards as ONE
  span (`prefill_plan.ssmSnapshotBackoff`). Guard: `tests/test_prefix_reuse.sh`. An arch whose template says where
  the next turn stops re-rendering places it there instead (`arch_config.snapshotBackoff`; DeepSeek-V4.1: before the
  last assistant opener, [dsv41-arch](dsv41-arch.md#prefix-cache)).
- A speculative Qwen turn also leaves a point right behind its reply ([decode-end points](#decode-end-points)), so the
  next turn re-prefills none of it; a serial finish keeps only the prompt-end point. DeepSeek keeps the same point in
  its live record ([dsv41-arch](dsv41-arch.md)), whatever decoded the reply.
- **A ringed (sliding-window) entry restores at its end or at one of its ring checkpoints**
  (`KVCache.ringCheckpoint`, `Entry.ring_cps`, up to `RING_CHECKPOINT_MAX` = 8): each ringed layer's
  window + 30 rows at a position (down to the window when the ring holds no more, as one restored off a checkpoint
  does); the slot's own are its restore point, its prompt end and its message marks (`SlotRingCps`). A reply longer than the
  ring's slack compacts it past where the next turn diverges (the previous reply re-renders); the checkpoint's rows
  go under the ringed layers (`restoreRing`) and the usual clamp follows.
  A checkpoint restore of fewer than `RING_RESTORE_MIN_TOKENS` (64) cold-prefills: below it a restore cost more than
  the cold prefill it replaced.
  Below both, `SlidingRingRewindPastWindow` → cold prefill, and the declined entry keeps its recency: promoted, a
  header-only match made the entry a later turn needed the next count-cap victim.
- **A ringed prefill marks the message starts it forwards** (`ringMarkPositions`: `<|im_start|>` past the restored
  prefix and short of the prompt end's reach, at most `RING_MARKS_MAX` = 4, thinned keeping the first and the last):
  each ringed KV write fills a mark it reaches before its compaction drops the rows (`KVCache.ring_marks`), so no
  chunk is split and the forward is unchanged. A new session sharing only another's system prompt and tools
  diverges inside its first user message, below every fork and prompt end, and restores at that mark.
  Measured (MiMo 2.3bpw, kv8, MTP and prefix cache at their defaults, a 12,042-token tools + system prefix, a
  ~300-token first task, 12,346-token prompts, `taskpolicy -a`, lock per boot, busy box, 2026-10-01). One boot of
  63476cd1: the first session cold-prefills in 9,876 ms; the second and third restore 12,037 / 12,042 tokens and
  prefill in 434 / 420 ms. One boot of main 819b4751: the first session cold in 15,682 ms, and the second and third
  cold again (`cached_n` 0) in 14,970 / 14,582 ms. Splitting a chunk at the boundary instead would cost ~0.4 s per
  split on MiMo (the fixed per-chunk cost the 2025- and 4096-row prefill meter rows imply).
- **Ring checkpoints thin span-preserving** (`thinRingCps`, on merge, inheritance and shed): the lowest (a shared
  preamble's mark) and the newest stay longest; kept highest-first, a conversation's later turns pushed the preamble's
  mark out after two turns.
- **The SSD tier restores a ringed entry only at a ring file** (`bestRingMatch`, `restoreIntoRinged`): chunks hold the
  global layers, `r{pos}.safetensors` each restore point's ringed rows (the RAM entry's checkpoints plus its end,
  `RING_DISK_MAX_PER_ENTRY` = 8 kept, thinned as in RAM, salvaged per file at scan; manifest v9, which an older reader
  drops; a media-bearing record stamps v10 for the same reason) ([mimo2-arch](mimo2-arch.md#sliding-layers-the-ring)).
- **A tier can split a restore point's growing rows into one store per entry** (`DiskTier.setGrownSpec`, armed for
  DeepSeek-V4.1 and Hy4-Flash via `setDiskGrownSpec` with `row_span = 8192`; [dsv41-arch](dsv41-arch.md#prefix-cache)): every `span` tokens of rows go once into `g<n>.safetensors`
  (append-only, never rewritten), and a point's `s<pos>.safetensors` holds its fixed arrays plus the rows past its last
  whole span, naming the segments it leans on in its `grown` metadata. A point written whole (no spec, or no growing
  array) keeps the layout every other arch reads. Retention and a thinned point never delete a segment; the store stays
  as long as the longest point ever kept until the entry is evicted. An extending commit writes only the segments
  past the store. The manifest lists the segments' bytes (`grown`, v11, which an older reader drops); a scan keeps the
  contiguous valid segments and drops each point that leans on a lost one. Segment bytes ride the entry's bill
  (`nonChunkBytes`, `bytesFreedByRemoving`, `billChunksOnce`) and the pre-write estimate (`entryBytesAt`). A poisoned
  entry (`poisonEntry`) keeps its recorded chunk sizes, so dropping it credits every byte its commit billed: a chunk
  whose write failed does not stay in `total_bytes`.
- **A new entry inherits row segments from the entry holding the most** (`segmentDonor`, `linkInheritedSegments`, SSD-first
  or a writer; not the chunk donor, which may be a later turn that crossed no grid point and holds none): the segments
  whose whole span lies inside the prefix donor and heir share, which a point of the commit leans on,
  are hard-linked (rows are append-only, so the bytes are the heir's own; a failed append unwinds every link it made), and the heir writes the rest. The first
  `inherited_grown` of its `grown` list (the manifest's `grown.inherited`) are billed by the donor, like
  `inherited_chunks`; the filesystem is the refcount (`nlink`), so evicting either entry frees only the last link and a
  scan bills an inode once. `entryBytesAt` still assumes none is shared. A turn that drops its predecessor's thinking
  rewrote all of a 500k-token conversation's ~440 MB of rows into every new entry; it now writes the rows past the
  divergence. Only a segment whose span ends at or before `DiskTier.rows_base` is linked (DeepSeek sets it to the request's
  restore or rollback point, `Live.base`): a span holding rows the heir recomputed is written fresh, so a restore of the
  heir is its live state's bytes.
- **DeepSeek rolls its live state back before any stored restore** (`prefix_arch.rollbackLive` into
  `dsv41_prefix.rollbackLive`, `dsv41_prefix.Live` as `HotPrefixCache.arch.dsv41`; [dsv41-arch](dsv41-arch.md#prefix-cache)): the slot's last request keeps the fixed arrays of its
  deepest 8 points in RAM, and a prompt sharing its history rolls the model's state back to the deepest one it reaches
  unless a stored point reaches further. Valid only while the model runs the `State.id` the record was published on and a request finished over it.
  Its off-grid points (prompt end, thought) are not written through; `flushLiveDsv41` writes them when the state is about to
  be lost (handover, unload, 300 s idle, shutdown). A crash restores from the last grid point. Hy4-Flash's record
  does the same; both write through `live_points` (`write`, `releaseOffGrid`, `flush`), the arch giving only how a point
  captures and the rows marker it needs. Hy4-Flash, and DeepSeek on Sushi Cooler, read a point back with no array made
  (`DiskTier.beginPoint`): each tensor of the point's file and of its row segments goes straight into the state
  block its caller names, at the row it starts from, so a restore at any depth stages nothing beside the state.
- <a id="restore-in-parts"></a>**That restore is three parts, and a served one pauses between its reads**
  (`DiskTier.beginPoint`, `PointJob.step`, `endPoint`; `planDiskRestore` and `DiskJob` in `hy4_prefix.zig` and
  `dsv41_prefix.zig`). The plan readies the state (`restoreBegin`), names every destination (`restoreDest`) and pins
  the files; a step reads a bounded part in [pack order](#pack-order-reads), writing only the bytes the plan named
  and calling nothing of the model; the end installs
  (`restoreEnd`) and records what the request stands on. A lookup asked for `DiskArm.stepped` leaves the planned
  restore on the cache (`HotPrefixCache.pending_restore`, `LookupResult.pending`), and the scheduler steps it a unit
  at a time ([server-lifecycle](server-lifecycle.md#restore-units)); `DiskArm.whole` runs the three in the lookup.
  - The files stay pinned from the plan to the end, so what was planned is read whatever the tier commits
    between two steps, and the byte budget neither evicts nor cuts the entry while it is read (`DiskTier.restoring`,
    in `gcToBudget` and `enforceBudget`): any over-budget cap change or commit deferred by `restoring` sets
    `DiskTier.budget_deferred`, and `HotPrefixCache.finishRestore` re-runs `enforceBudget` as soon as the restore ends
    or cancels. The entry is found again by id at the end: one an invalidation still took, or one poisoned meanwhile,
    does not install (`DiskCacheNoCheckpoint`), and the lookup runs again past the SSD tier (`DiskArm.off`).
  - On a `points_hold_state` tier (Hy4-Flash, DeepSeek on Cooler), `restoreKvInto` validates config, range, and
    `tokens.bin` (still poisoning on mismatch), resets `cache.entries`, sets `cache.step = limit` and
    `chunks_loaded_last = 0`, and returns without reading the empty `c*.safetensors` stub chunks or opening a wide phase.
  - A restore that does not install leaves the state empty, as a whole one that fails does; one its request left
    (`error.Cancelled`) blames no entry.
  - Guards: `a restore from SSD reads the point's files straight into the request's state` (whole, stepped and
    left, `hy4_points_test.zig`), `a turn restored from the SSD tier beside a decoding request` (including mid-step
    bit-rot poisoning and cold fallback, `cooler_held_requests_test.zig`).
- **With both tiers on, a flushed ringed entry keeps only its newest two ring checkpoints in RAM**
  (`RING_CHECKPOINT_RAM_KEEP`, `releaseRingCpsToDisk` at the end of every `flushPendingDisk`): each older one the SSD
  tier holds a ring file for (`DiskTier.ringPointsHeld`: an unpoisoned entry whose tokens agree through the point) leaves
  the entry and its `kv_bytes`, and a lookup needing it restores from the file (the SSD tier wins past
  `MIN_DISK_ADVANTAGE_TOKENS`, bit-identical rows). A staged file counts: its bytes are the writer's, billed by its
  permit, and a restore drains them first. A point with no file in the index (a cut or failed staging) stays in RAM.
  A donor's released points are not inherited into a fork's RAM entry or record; they stay on the donor's SSD entry.
  A RAM tier with no SSD tier keeps all eight; SSD-only holds none (its commit is a `disk_only` record the flush stages
  and frees). Limits: a staged write that later fails poisons its entry (`harvestWriteFailures`), and the released
  points go with it; points under `MIN_DISK_ADVANTAGE_TOKENS` have no file and stay, so a lookup whose only SSD
  candidate lies within 256 tokens of such a RAM point takes the RAM one.
  Measured (MiMo-V2.6-Flash-Sushi-2.3bpw, kv8, `--prefix-cache-mem 4GB`, a 46,223-token prompt of four messages, binary
  stamp 09:38 of this change vs 20f6068d, `taskpolicy -a`, GPU lock per boot, QUIET, 2026-10-13): `/props` hot-cache bytes
  after the cold turn 684 -> 636 MiB, after the append 1378 -> 1250, after two more 1890 -> 1759; a turn diverging at an
  old message mark restores 15,518 tokens from SSD in 25 ms (`ring@15518`) where it was a RAM checkpoint. Default
  SSD-only: `/props` active bytes after every turn equal the boot figure (91,806 MiB) with the SSD tier on or off, so
  nothing is retained; peak during the cold turn +1.9 GiB either way (live KV and prefill).
- **A disk restore fills its buffers chunk by chunk** (`restoreKvInto`): each chunk is evaluated into buffers
  allocated at the restored length, on MLX's page grid (`restoredRows`, or every chunk's write could copy the whole
  buffer), before the next file opens. A lazy `mlx_load_safetensors` holds its file open until
  eval (one eval at the end failed past the soft limit of 256 files), and a concatenation at the end held every chunk
  beside the result, twice the restored KV before any bill saw it. Each chunk's eval is drained before the next chunk
  writes: undrained, a write that beat the command buffer's release copied the whole buffers instead of donating, up
  to three copies of the restored KV at once on CI's M1 VM. The restore entry points drop the MLX latch they
  raised, or the cold fallback's prefill fails on it. Measured on a 150k-token Sushi-3bpw entry (147 chunks; b9dbbf53
  plus this change, `--ctx-size 262144 --prefix-cache-disk 20GB --prefix-cache-entries 1`, arms O P M M P O, 4
  restores per boot, `taskpolicy -a`, fans max, a lock per boot, 2026-09-27): a warm restore takes 170-177 ms with the
  fill, 185-188 ms with a per-chunk eval and the final concatenation, 183-187 ms on b9dbbf53; the first restore of a
  process takes 611-618 ms with the fill, 642-917 ms without it, 307-326 ms on b9dbbf53 (one eval per chunk).
- **A commit that forked off another entry inherits that entry's ring checkpoints below the fork** (`bestRingDonor`,
  refcount-shared and billed per entry like SSM checkpoints): a request appending to the conversation (a client's
  side request: the chat + a reminder) otherwise holds only its own prompt end, and once the count cap evicts the
  main entry the next main turn, diverging where the reminder was appended, cold-prefilled every turn. The slot's
  own checkpoint at its restore covers a donor that another slot's commit evicts before this one commits.

## Candidate ranking and trimming

- **Hybrid candidates rank by RESTORABLE checkpoint position, not raw match** (`findBestRestorableMatch` RAM,
  `bestHybridMatch` disk). Ringed candidates rank by `ringRestore`; an un-restorable one stays eligible at 0, so a
  lookup with nothing better still declines by name.
- **A lookup that restores 0 rows is not a use**, SSD-first or not (a hybrid with no usable checkpoint, the QSA
  history decline): the entry keeps its recency and its admission protection drops, else the count cap's next
  victim is an entry that can serve.
- Checkpoint retention thins the INTERIOR with a dense newest quarter (`spanPreservingDropIndex`, `ThinPolicy`).
  Checkpoint merges (`mergeDiskCheckpoints`, `mergeRingCps`) deduplicate duplicate positions in a single pass
  (keeping the latest on ties), `thinRingCps` tracks survivors by index (returning `null` on empty lists without
  aliasing empty entry slices), `cloneCheckpointsUpTo` skips released checkpoints, and `live_points.flush` guards
  absent disk tiers, clamps positions to `min(covered, tokens.len)`, and sorts/deduplicates points before writing.
- **An evicted SSD record hands its highest point inside a survivor's shared prefix to that survivor**
  (`bequeathPoint`, by hard link, its bytes moved to the survivor's bill): only when the survivor holds the same
  chunk inodes (and on a split-row tier, the same row-segment inodes `g*`, on-grid past `commitShares`) and equal QSA
  segment hashes below it, and has no point as high there. An heir keeps points only past where it diverged, so once
  the oldest record went, a client that changed an early image (the newest-24-images window) found no point below it
  and prefilled about 300k tokens cold.
- **A Sushi Cooler commit with RAM retention enabled holds the rows a request used, not its reservation**: when `hc.ram_enabled` is true (`prefix_ops.shrinkForCommit` in `src/scheduler/prefix_ops.zig` and `commitSlotIfApplicable` / `finalizeSlotOnce`), the slot's cache (and the MTP head's history: its KV via `head_kv.shrinkToRows`, and its pooled QSA bank by `qwen4MtpShrinkToRows` in the head's commit hook) is cut to its rows and settled before `handoffHistory` copies the trunk's pooled QSA banks and before the commit snapshots it (`KVCache.shrinkToRows`), so the head's cuts never coexist with the trunk's QSA handoff copies; the peak is billed by `bills.commitTrimBytes`. Under the default SSD-only setting (`!hc.ram_enabled`), `prefix_ops.shrinkForCommit` and the MTP head's `own_rows` shrink are skipped and commits slice `0..step` directly.
- **QSA history handoff is all-or-nothing**: `attachQsaHistoryToLatestMode` checks `mlx_eval` and rolls back every pooled bank on the latest checkpoint on any copy or eval failure (preserving older checkpoints' history), and its best-effort callers (`qwen4_sched.handoffHistory`, cancelled-prefill salvage) settle the MLX error latch before committing history-less.
- An oversized candidate is TRIMMED to the longest restorable prefix that fits (`trimLenForBudget`,
  `KVCacheSnapshot.trimmedCopy` is a REAL copy); a QSA trim bills the bank on the final retained checkpoint.
- **A ringed candidate trims only where it restores** (`ringTrimLen`): its end, dropping the reservation's spare
  capacity, or a ring checkpoint whose rows become its ring (`trimmedCopy`'s `ring_cp`). Its ringed layers are a
  constant, not a per-token price: priced per token, every MiMo target fell below the ring and every entry declined.
- A decline carries its `TrimDecline` reason; a RAM-budget decline spills to SSD (`spillDeclinedToDisk`).
- **A byte-budget eviction trims an idle victim before it evicts it** (`reclaimFromLru`, `trimVictim`; `retainNewEntry`,
  a replacement that outgrows the cap, and `setBudget`). The LRU victim is cut to its last restore point whose bill leaves the room needed
  (`victimTrimLen`: rows at the entry's own row price plus the checkpoints at or below it, none shed or added), as a REAL
  copy (`trimmedCopy`, `truncateCheckpoints`, shared with the incoming candidate's trim), so the dropped rows free their
  buffers and `kv_bytes` is re-billed from the new storage. Spec payloads go, and the QSA history is sliced onto the
  last kept checkpoint. One `[hot-cache] trimmed idle entry (...): N -> M tokens, freed X MB` line per trim.
  - **Evicted whole instead** (the eviction line carries `; not trimmed: <reason>`): no restore point fits, the point
    is under `MIN_TRIMMED_VICTIM_TOKENS` (512: a restore under it saves about a quarter second of prefill, Qwen STQ 2.75bpw at ~1,900 tokens/s, and the
    remnant would still hold an entry slot), the room needed is the entry's whole bill, the entry is ringed or holds state the trim
    does not bill (GLM's MLA rows), a QSA arch's newest checkpoint holds no bank, or a copy fails. A checked-out entry is never a victim.
  - The count cap and `evictLruToAdmit` (a live prefill's GPU room, judged on freed live bytes) still evict whole. The
    SSD tier has no such trim: a record is a directory of chunks, hard-linked inherited chunks, a QSA history file
    sized to the full prefix and sidecars, so a cut needs the history rewritten and the freed bytes depend on link
    counts. Its one-entry cut to a restore point is `budgetTarget`.

## Budget

- An in-place SSD commit keeps the bill for an owned QSA history file when no new QSA checkpoint arrives; sidecar-only commits bill the change in all retained non-chunk files, including rings.

- A commit declines and frees its incoming snapshot when checked-out residents prevent satisfying either the entry-count or byte cap; the request continues and one `[hot-cache]` line names the limiting cap.
  The byte cap is judged AFTER the new entry sheds checkpoints (`retainNewEntry`): a qwen4_exp trim is priced against
  its shed survivors, and judging it unshed declined every session past the budget, so each turn cold-prefilled.

- **The hot-cache budget is CLAMPED at load** to what the weights leave under the GPU ceiling and is a HARD cap; it
  FOLLOWS residency (`reviseHotCacheBudgets` after every load/unload, repeated for 10 s because the OS returns pages
  lazily).
- **A RAM tier with no named size holds one session at the working context** (`oneSessionFor`, >= 2 GB, both arms; only
  reachable below the CLI now that RAM retention is opt-in)
  where the ceiling holds it beside the weights, any arch page-cache claims (`bills_policy.pageCacheClaims`) and a cold full-context
  prompt's bill (MiMo refuses rather than evicts); else that room, at most half the bill, so an outgrown session's
  trim copy fits beside it. A flag stands, `2GB` too; context sizing and the chunk pin still read the raw ask.
- A replacement over the budget sheds ring checkpoints (thinned as above) before the entry goes (`shedRingCheckpoints`).
- **A cut of an entry's checkpoints bills what they hold after it, on every arm** (`rebillCheckpoints`): a shed or a
  trim moves the QSA bank onto a kept checkpoint, and a failed cut (`truncateCheckpoints`) may have moved it already.
- Measured (b9dbbf53 plus this change, Sushi-3bpw, auto context 1M, kv8, MTP on; a ~200k-token three-turn session; `taskpolicy -a`,
  fans max, GPU lock per boot; 2026-09-27): unset, the budget is 11516 MB and turns 2-3 prefill in 0.35 s (199.7k
  reused); `--prefix-cache-mem 2GB` keeps a 139k-147k prefix and prefills in 36.0 / 31.3 s (turn 1: 114-115 s cold). The
  n-gram table stayed 100% resident (mincore) in both arms.
- Eviction is WORKLOAD-fair (`cache_key`: `prompt_cache_key` > `metadata.user_id` > system-prompt hash;
  `lruIndexExcluding`).

<a id="defaults"></a>
## Defaults: SSD tier on, RAM tier off

- **Per-model 4-tier resolution (`flag > model_key > server_key > default`).** Both tiers resolve per model at load (`settings_resolve.resolvePrefixCache` → `ModelConfig.prefix_cache.plan`) so co-loaded models never cross-talk:
  - **RAM tier (opt-in, default off)**: `--prefix-cache-mem <size|off>` > `<model>.prefix_cache_mem_gb` (`0..512`, up to 1 decimal place; `0` = explicitly off, `null` = inherit) > `server.prefix_cache_mem_gb` > default off (`0` bytes).
  - **SSD tier (default on, auto formula capped at 20 GiB)**: `--prefix-cache-disk <size|off>` > `<model>.prefix_cache_disk_gb` (whole GiB `0..1048576`; `0` = off, `null` = inherit) > `server.prefix_cache_disk_gb` > default auto formula (`20 GiB` cap).
  With RAM off and SSD on, a model runs SSD-first (`prefix_cache.ssdFirstActive`).
- **The SSD tier is sized per model at load** (`bills.prefixCacheDiskForLoad` through
  `LoadParams.prefix_cache_disk_resolver`, the pure `disk_placement.resolveDiskBudget`):
  `min(32 x context x bytes_per_token + 2 GB, 20 GB, free disk - 4 GB)`. **Sizes are binary: 1 GB = 1 GiB and 1 KB = 1 KiB**, as
  `--prefix-cache-disk 20GB` is read; every `GB` and `KB` in the lines, the logs and the page is that unit.
  - 32 is a sizing term (`bills.default_disk_sizing_entries`, the old default entry count), not a retention limit; context = the model's PINNED served context (`diskContextForLoad` runs the
    idempotent `pinAutoContext`), so the line, `/props` and `/v1/models` name one number; free disk =
    `disk_placement.volumeSpaceNear` of the cache dir (`SUSHI_PREFIX_CACHE_DIR` or `~/.sushi/kv-cache`).
  - bytes_per_token = `server.diskBytesPerToken`, from the SERIALIZED geometry: KV rows at the served width, the one
    pooled QSA history an entry writes, the MTP head's KV and history where the head is on, and a recurrent state's
    share of the point kept on every 8192 tokens (`ssmCheckpointBytes / POINT_GRID`). The QSA score bank is
    execution state and never counts, so no QSA switch moves it. DFlash2's window and MiMo's ring files are fixed per
    entry, not per token; the 2 GB slack is all the formula leaves them.
  - **The tier's own bytes on disk count as free** (`disk_placement.tierBytes` is added to the volume's free space at
    resolution, as `refreshDiskBudget` adds `DiskTier.diskBytes` live), and `DiskTier.operator_cap` is only the flag or the
    formula / 20 GB cap, never a free-space number; else a restart on a full volume evicts what the last boot stored.
  - A result of zero or less turns the tier off and one line says why. `--prefix-cache-disk <n>` is the budget as
    given (an operator's cap: the tier still stores no more than the volume leaves) and `0`/`off` disables.
  - It is a budget, not a preallocation, and ONE reserve governs it: free space less 4 GB (`disk_placement.freeDiskRoom`,
    `DISK_FREE_RESERVE`) at resolution, before every store (`refreshDiskBudget`) and in the report. A budget under 1 GB
    still stores.
  - **The tier comes up before anything is sized for it.** `doLoadOnInferenceThread` resolves and attaches it first; a
    tier that was wanted and did not come up (no room, a fingerprint or init failure) sets
    `ModelConfig.prefix_cache.disk_declined`, and `bills_policy.diskTierOn(config)` then answers as `--prefix-cache-disk off`
    for the RAM sizing (`ssdFirstBudgetForLoad`, `reviseHotCacheBudgets`), GLM's writer and checkpoint bills, MiMo's
    restore coexistence and checkpoint capture. With no tier and no RAM the model gets no cache object at all.
    `attachPrefixCache` (`src/model_load/prefix_attach.zig`) is the one function that brings the tier and its cache up, with the
    settings in `CacheAttach`; the load and the re-arm below call it alike.
  - **A declined tier re-arms by itself** (`model_load/prefix_attach.rearmDiskTier`, run by `scheduler.rearmDeclinedTiers` at the top
    of the inference loop, between requests): when `statfs` of the cache volume shows free space above the reserve (a
    non-explicit ask only; an explicit `--prefix-cache-disk` or `prefix_cache_disk_gb` is a size, not a bound by free
    space), or the moment a `prefix_cache_disk_gb` or `ssd_budget_gb` save lands (`settings_api.reachesSsdTier`; the first changes the ask). The look happens at most once a minute while
    some ready model is declined (`sched_policy.REARM_PROBE_NS`; the parked loop wakes for it), and never otherwise;
    a model a request holds is looked at again after 5 s. A check that fails is silent (the resolver runs `quiet`, a
    fingerprint or init failure logs at debug); one that succeeds logs `[disk-cache] re-armed (<why>): <n> GB at <dir>`
    and clears `prefix_cache.disk_declined` in the same step as the tier and cache come up, so every bill (they read
    the flag, `diskTierOn`) rises with the storage. A model whose load built a RAM cache keeps it and its entries and
    gains the tier (SSD-first on an arch that takes it); one that built none gets the cache, writer, sweep and
    checkpoint caps a load would give it. The context pinned at load is not re-derived.
- **Startup prints one line per tier in use**, each starting `Allocating`: `Allocating 20.0 GB SSD for the prefix cache
  (32 entries x 1048576 tokens x 15.5 KB + 2 GB; bound: 20 GB cap) at <dir>` (bound: the formula, `20 GB cap`,
  `free disk - 4 GB` or `the flag`), and `Allocating 2.0 GB RAM for the prefix cache (--prefix-cache-mem)` only when RAM
  retention is on.
- **Each finished turn logs `[disk-cache] usage <used> / <budget> GB, <n> entries`** from the FINISHING model's own
  tier (`slot_outcome.logDiskUsage`), and `/props settings.prefix_cache` carries that model's `disk_bytes` (the budget),
  `disk_used_bytes` and `disk_entries` ([server-http-apis](server-http-apis.md)). `publishDiskStats` writes them onto each
  `LoadedModel.disk_stats` (a sequence-locked snapshot, so the four numbers come from one publish) after every commit,
  load and unload; `/props?model=A` reads A's, whatever model loaded last.
- **Measured at the defaults** (GLM-5.3-Flash-Sushi-2.5bpw, a 146,795-token prompt of source files, greedy, 16 tokens,
  streamed TTFT, tokens reused; binary 80b97a28, the code of the SSD-default commit, a private cache dir per boot, a lock
  per boot, `taskpolicy -a`, 2026-10-05). The `Allocating` line reads `32 entries x 1048576 tokens x 6.5 KB + 2 GB;
  bound: 20 GB cap`; the disk holds 2.05 GB after turn 1.

  | setup | cold | repeat | append | append 2 | after a restart (append) |
  |---|---|---|---|---|---|
  | defaults (RAM off, SSD on) | 315 s | 0.46 s, 146,764 | 0.72 s, 146,764 | 0.56 s, 146,768 | 0.92 s, 146,772 (restore 409 ms) |
  | `--prefix-cache-mem 1GB` + SSD | 233 s | 0.46 s, 146,764 | 0.73 s, 146,764 | 0.55 s, 146,768 | 0.91 s, 146,772 |
  | `--prefix-cache-mem 2GB` + SSD | 224 s | 0.34 s, 146,764 | 0.64 s, 146,764 | 0.44 s, 146,768 | 0.93 s, 146,772 |

  The 2 GB setup serves repeats from RAM; the others restore from SSD. The cold times are the box's load, not the
  cache. MiMo-V2.6-Flash-Sushi-2.3bpw at the defaults (148,898 tokens; line `32 entries x 946176 tokens x 12.0 KB
  + 2 GB; bound: 20 GB cap`): 0.45 / 0.47 / 0.46 s from SSD, 0.67 s after a restart (restore 492 ms), 1.73 GB on disk.
  Qwen3.8-Flash-Next-Sushi-2.6bpw: `tests/test_prefix_cache_ssd_default.sh`.
- Bytes per token at kv8 (`diskBytesPerToken`, before the point share above): Qwen3.8-Flash-Next 13,824 for the trunk
  rows and the pooled history, plus the MTP head's KV and history when the head is on (about 15.5 KB deployed);
  MiMo-V2.6-Flash 12,240 (global layers only; the head is a fixed window); GLM-5.3 6,688 (BF16: 11,968). With 32 entries
  the formula is past the cap at any context over about 40K tokens, so all three get 20 GB: one 1M-token Qwen entry (16.7 GB at 15.5 KB) fits, or four of
  260K tokens, not 32. Fixed state is on top (a Qwen GDN checkpoint is 58.8 MB, a GLM KDA checkpoint 147.6 MB, a MiMo
  ring about 128 MB): a 20K-token Qwen turn measured 0.46 GB on disk against 0.32 GB of per-token bytes.

## SSD-only storage

`--prefix-cache-mem off --prefix-cache-disk 10GB` (the default arrangement, with a sized budget) keeps reusable text
prefixes on SSD without retaining idle KV snapshots in the RAM cache. The live request still needs KV memory, and queued disk writes can hold
buffers temporarily. No reuse at all is `--prefix-cache-mem off --prefix-cache-disk off`.
A served restore-point model chooses its RAM backing via `prefix_arch.ramBacking(xfm)` (`.snapshots` vs `.seats`):
- **`.snapshots`** (Qwen3.8, GLM-5.3, MiMo, DeepSeek-V4.1): stores detached prompt snapshots in `HotPrefixCache.entries` bounded by `max_kv_bytes`.
- **`.seats`** (served Hy4-Flash): keeps reusable state parked in its preallocated live seats (`m.seats.len == config.max_concurrent`, per-seat `Live` records with `record_point_cap = 8`, `Model.live_point_cap = 4`) rather than duplicating into `HotPrefixCache.entries`. When RAM caching is enabled (even with the SSD tier off: `--prefix-cache-disk off --prefix-cache-mem <size>` or per-model `prefix_cache_disk_gb: 0, prefix_cache_mem_gb: <n>`), `attachPrefixCache` enables `hc.seats_ram_enabled = true` with clamped `hc.seat_ram_cap`, `hy4_sched.parkState` enforces `seat_ram_cap` via `hy4_prefix.releaseSeats`, `reviseHotCacheBudgets` re-clamps `seat_ram_cap`, and `/props` + dashboard telemetry report parked-seat residency under `hot_bytes` without double-counting in `resident_live_kv_bytes`. When both SSD and RAM tiers are off, `entry.prefix_cache` is `null` and `parkState` resets seats cold.
With RAM and disk disabled, SSM checkpoint capture is disabled too. `/props` reports
`settings.prefix_cache.ram_enabled=false` and `mem_bytes=0` when RAM retention is off for that model.
Context and prefill-chunk sizing also reserve zero idle-cache bytes in this mode, regardless
of `--prefix-cache-mem`; live KV and temporary SSD write buffers still consume memory.

Qwen prefill chunks write through continuously in SSD-only mode (no env turns it off; a turn with under one chunk of new tokens skips it), image-bearing turns included. GLM's
prefill writes through too and frees each checkpoint's RAM copy once it is staged ([GLM](glm5-prefix-cache.md#glm)). Hybrid SSM checkpoints, MiMo ring
restore points and GLM state ([GLM](glm5-prefix-cache.md#glm)) survive restart. Image-bearing entries persist whole, keyed by their media
chain, so a text -> image -> text conversation restores past its images after a restart (issue #47;
`tests/test_prefix_cache_restart.sh` runs that on every arch). RAM+SSD is the opt-in
`--prefix-cache-mem` arrangement. `SUSHI_PREFIX_CACHE_DIR` can select an absolute cache directory; unset, the root stays
`~/.sushi/kv-cache`. Live tests use a separate root without changing home settings.

Ported from [mlx-serve #680](https://github.com/ddalcu/mlx-serve/pull/680), with Sushi's ring checkpoint handling.

<a id="thought-points"></a>
### Thought points: a restore point behind a generated `</think>`

Prefill saves only the grid and the prompt end, so a tool loop on Qwen (MTP) or GLM (DFlash2) re-prefilled the previous
reply every turn. A thinking request with tools now takes one more point mid-decode, DeepSeek's
([dsv41-arch](dsv41-arch.md#prefix-cache)) on a recurrent state.

- **The closer is what every turn shares** (`replay` tests in `chat.zig`, pack tokenizer and real template): Qwen re-renders
  `<think>\n` + trimmed thought + `\n</think>\n\n`, GLM `<think>` + thought + `</think>`, and both repeat the whole reply. A thought
  starting in whitespace or ending in any the template does not write is re-rendered (`mtp_plan.thoughtEdgesSurvive`) and
  its point dropped; a client must send `reasoning_content` back as delivered. A call value the schema types (an array
  spelled `["a","b"]`) comes back in the template's own `tojson` spelling, so reuse ends at that value.
- **Armed** by `scheduler.armThoughtPoint` for thinking + tools, a prompt of 512 tokens or more ending in `<think>`, and a
  speculative round; a thought under 512 tokens takes none, and serial decode (state one token ahead) none either. On
  Qwen a [decode-end point](#decode-end-points) supersedes it.
- **On Qwen the point needs no grid**: the trunk's QSA leftover is stored at any position. The head's is marked only
  where its history stands exactly at the point; without a mark a restore that clamps the head below its ring starts
  it blind (`MtpHeadQsaRingGap`), never wrong, and every path to a commit truncates the head below a stale mark.
- **The round carrying the closer ends on it** (`mtp_plan.thoughtRound`): Qwen's verified round accepts only through the
  closer and the next accepted draft is pending (`mtp_plan.cutMtpRound`), so the stream is the whole round's byte for byte; GLM's
  budget is cut to the pool position at or below the closer, and a closer in the round's first rows can leave none.
- **The state is the newest checkpoint, held from the closer to the commit and billed to a request that takes one** (`WarmPrefix.thought`, `server.qwenThoughtPointBytes`,
  `glmThoughtPointBytes`: 58.8 or 110 MB, 147.6 MB). Both tiers treat it as any checkpoint under the cap of 160; an
  over-budget conversation drops its oldest points first, so the newest stays.

<a id="decode-end-points"></a>
### Decode-end points: the reply's own end

Turn 2 of a conversation is turn 1 + its reply + a follow-up, and the Qwen template renders the reply back token for
token (`qwen4 replay` in `chat.zig`). The prompt-end point left every reply to be re-prefilled (issue #83:
restores at the previous prompt less 31).

- **Taken at a natural finish of an MTP request** (`scheduler.takeDecodeEndPoint`, armed by `armDecodeEndPoint` for
  Qwen with the head on and checkpoints on): the request's stop token is an end-of-turn id, not a length cut, a stop
  string or a cancel (`not-eos`).
- **The point sits before the end token**, at prompt + generated: MTP never forwards the token it leaves pending, and
  the next prompt repeats `<|im_end|>` there. A round that accepts an end-of-turn draft is cut before it
  (`mtpStopPrefix`, as a planner round is), so the state stands exactly at the committed tokens.
- **A joined plain tick leaves the same state**: it forwards the token the tick before sampled and samples the next,
  so a row that samples its end of turn stops with nothing forwarded past its reply, as most turns of concurrent
  requests end. A resident load's rows each run on their own entries. A streamed load pads its rows into one forward
  and keeps their recurrent state in the group's merged arrays: there the finish gives the row its own back first
  (`arch_state.releaseGroup`, the step a row takes whenever it leaves its group), and a row still in the group after
  it takes no point (`failed`).
- **Serial decode takes none** (`serial-finish`, `mtp_plan.endPointStands`): its trunk forwards the token it samples
  before it commits it, two past the reply at EOS. The guard is the position a path last left the trunk at with
  nothing forwarded past the committed tokens (`Generator.trunk_stands_at`, written by an MTP round's end and a joined
  plain tick's end) against the committed length and the trunk; no per-token check. A switch to serial with the end
  token already pending stops before the serial block forwards it, and takes the point.
- **The state is handed over, not copied** (`ssm_cache.handOverSsmCheckpoint`): each live array is re-materialized with
  its handle dropped, so MLX donates a tight buffer, and a view of a verify capture gets a tight copy that lets the
  parent go. The slot decodes no further, so nothing is billed during decode; the entry bills the point's real bytes.
- **It supersedes the thought point**, which is dropped: a thinking request with tools stores no more states than
  before. A request with no thought stores one more (58.8 MB at `--qwen-gdn 16`), under the hot-cache byte budget
  and the checkpoint cap like any point.
- **The edges must come back as generated** (`mtp_plan.replyEdgesSurvive`, plus `thoughtEdgesSurvive` on a thought):
  the template trims the thought and the answer and writes `\n</think>\n\n` between them, so a reply that starts or
  ends in whitespace takes none (`edges`) and keeps its thought point.
- **The MTP head reaches the point**: the finish applies the round's pending history and appends the row that reads
  the token AT the point when the stop token is `<|im_end|>`, so a restore adopts the head whole
  (`[qwen4] MTP head restored`). Another stop leaves it one row short and the head starts blind, never the trunk, as
  does a turn whose last tokens decoded on plain ticks, which grow no head history.
  The row's token is a host id the head's own append writes into the ids the load planned (`Drafter.appendHistory`):
  on Sushi Cooler the pool is closed at a commit, and an array made there is refused (`PoolClosed`).
- **The SSD tier carries it unchanged**: the point is the record's newest checkpoint, so `highestSsmPosAtOrBelow`
  restores at it after the RAM entry is gone, head included.
- **Measured** (Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw-v2.0, kv8, MTP on, greedy; this change against main
  29f2c2bd; eight two-turn conversations, four with tool calls and four with a thought; turn 2 rendered by the pack's
  template and scored over 16 greedy tokens with top-20 logprobs up to the first argmax split; one boot per arm,
  `taskpolicy -a`, GPU lock per boot, QUIET; 2026-11-05). KL of turn 2's next-token distribution from a cold prefill:

  | arm | restores at | first token, mean / max | every compared token, mean | top-1 |
  |---|---|---|---|---|
  | main, RAM | prompt - 31 | 0.0485 / 0.179 nats | 0.0100 | 102/104 |
  | decode-end, RAM | the reply's end | 0.0479 / 0.216 nats | 0.0101 | 104/106 |

  The SSD-only arm restored at the reply's end with the RAM arm's exact KL on the seven turns over the tier's 512-token
  floor. The two restores drift from cold alike; the per-turn differences between them are of the same size as each one's
  distance from cold. Turn 2 prefilled 2,662 fewer tokens over the eight turns (the reply plus the 31-token backoff,
  333 a turn); on the six turns not first after a boot it took 245 ms less prompt time on average (single runs).
- **Measured on the eight-category fixture's prompts** (same binaries and settings; turn 1 the fixture's own prompt ids
  to EOS, at most 4096 tokens, as 512 cut every reply; turn 2 adds "Summarize the above in two sentences.", wikitext a
  paragraph break). End points were taken on 12 of 16 turns (3 hit the cap, 1 raw text ended in whitespace). KL from
  cold, first token / every compared token: main 0.0284 / 0.0071, decode-end 0.0286 / 0.0072, decode-end against
  main 0.0034 / 0.0019; the only top-1 splits are exact first-token ties in story, which main splits too. Turn 2
  prefilled 16,154 fewer tokens (29,909 -> 13,755): code 2,650, math 3,814, reasoning 4,021, design 2,043, story
  2,246, stem 1,380, wikitext and multilingual 0.
- **A reply the model tokenized off the tokenizer's own split is matched by its bytes**
  ([respelling](#respelling)): the next prompt is respelled as the record that holds the reply before any lookup, so
  it restores at the reply's end. A reply whose rendered text differs from what was generated (a template that
  rewrites it) still diverges and restores at the prompt end (`lost N: no-point`).
- Diagnostics: `[prefix] decode-end restore point at N` or `[prefix] no decode-end restore point: <why>` at the
  commit; a RAM restore logs `lost L: <why>` (the entry's own reason, or `no-point` when the prompt diverges inside the
  entry), an SSD one `matched M, lost L`. Guards: `qwen4 decode-end point` (qwen4_generate_test.zig, pack),
  `handOverSsmCheckpoint` (ssm_cache.zig), `endPointStands`/`replyEdgesSurvive` (mtp_plan.zig),
  `tests/qwen4/test_qwen4_decode_end_point.sh` (RAM-only and SSD-only).

<a id="respelling"></a>
### A prompt is respelled as its conversation's record spells it

A model writes tokens its tokenizer would merge: `.` then two newlines where the encoder has one token, two single
backticks where it has a pair. The next prompt renders the reply as text and encodes it, so token for token it left
the stored record inside the reply: the turn missed its reply-end point, restored at the prompt end and forked a new
SSD entry (seen most on Hy4 tool loops, and on DeepSeek at a pair of backticks).

- **The rule is bytes, never tokens re-derived and never hashes** (`prefix_policy.respellMatch`, host tier): where
  prompt and record differ, the run of text tokens between the added tokens on each side is decoded on both, and
  equal bytes continue the match. An added token (`Tokenizer.isAddedId`: a role marker, a think tag, a tool tag) is
  only ever matched as a token and bounds every run. A record that ends inside a run stops the match where the
  tokens do: the run's end is not known.
- **It is applied once, before admission** (`scheduler.respellPrompt` in `admitPendingLocked`, on the inference
  thread, for the requests the pass reads): `HotPrefixCache.respelledPrompt` takes the record the prompt follows
  furthest among those the request can restore from (same `has_tools` and KV width): the RAM entries, a commit
  waiting for the SSD tier, the tier's entries and the arch's live records (`prefix_arch.liveRecord`). The slot's
  prompt becomes the record's tokens up to the match and its own from there. Admission, the lookup, the
  live states and the commit then read one token vector, and every `commonPrefixLen` site matches as if the client
  had sent the generated ids. No cache is added: the records are the tier's own `tokens.bin` and the entries'
  tokens, so a restart changes nothing, and `SegmentCache` stays a pure function of the text.
- **The model then reads the ids it generated**, not the encoder's, for that span: the same context a client that
  returned the ids would give, and the one the restored state was computed from.
- **Left as sent**: a prompt the client sent as token ids (`SubmitParams.keep_ids`: `/v1/completions` with an id
  array, `completeIds`), a request with media (its rows are named by prompt position) and a cache-bypassing request.
- **A longer spelling never asks for more**: where the request's `max_tokens` already filled the context (or
  `max_kv_tokens`), the tokens the spelling adds come out of `max_tokens`; a spelling that would leave none is not
  applied.
- **`usage.prompt_tokens` is the count of the prompt as forwarded**, the respelled one: a token or two off the
  tokenizer's count where a reply was respelled, and so dependent on what the cache holds. `prompt_progress.total`
  is the count as sent.
- **Its cost is what the records share with the prompt**: two runs are decoded in step and the compare stops at the
  first byte that differs (`sameText`), and a waiting prompt is read again only when the cache's records moved
  (`HotPrefixCache.recordsStamp`), since the record it needs may be a commit that had not landed.
- Guards: `respelling: a reply the model wrote in two tokens`, `respelling: one backtick token against two`
  (prefix_policy.zig), `speller:` (tokenizer.zig), `a prompt that renders the last reply in the tokenizer's merged
  tokens` (prefix_cache_index_test.zig), `hy4 request: a next turn whose history came back through the tokenizer`.

<a id="held-points"></a>
### A Qwen conversation keeps its newest restore points in RAM

Each Qwen turn's prompt-end point is a whole GDN state (about 56 MiB on the real pack), new at every position, so it
never dedups; and the next turn restores exactly it. Written through, every turn wrote it and read it straight back:
on a served six-turn conversation (2.75 cut, SSD-first) it was 82% of the bytes each turn stored. Under SSD-first an arch
that sets `holds_off_grid_points` (Qwen) keeps its off-grid points (a prompt end, a reply end) in RAM instead:

- **The tier lists the point and holds its file's bytes** (`DiskTier.held`, the `serializeSafetensors` encoding a staged
  write would land). A restore decodes those bytes (`prefix_vfs_tensors.loadBytes`), so it loads what the file would
  hold; a flush stages them as the file. Grid points (`hold_stride`, the checkpoint grid) are written through as before.
- **The cap is fixed at load: `max_concurrent` x `HELD_POINTS_PER_REQUEST` (2) x one point's file bytes**
  (`bills.heldPointsBudget`, `DiskTier.held_cap`; `bills.heldPointBytes` is the pack's GDN state, its n-gram
  window, its QSA leftover rows and the file's headers): a prompt end and a reply end for each conversation the load
  serves at once. It moves with nothing at run time: not the writer's permit, not a staged write, not admission.
  Past it held points are written, never dropped: a spare first, then the oldest.
- **A commit holds at most one point past the cap** (`DiskTier.held_slack`), until the commit is in the index and
  the cap is fitted (`settleHeld`); a point that would pass both is written as a file (`holdPoint`). Before holding
  new points, `persistSsmCheckpoints` prunes orphan and superseded extended held points (skipping lower off-grid points
  superseded within the same commit) and flushes other already-installed entries' oldest spares then oldest non-spares
  when room is still needed (sparing any point protected by `restoringPos` across prune, hold, and `fitHeld`), so
  multi-point commits stay in RAM without exceeding the bill. The static
  ledger's host line is the cap and that point (`bills.heldPointsBill`,
  [engine-memory-admission](engine-memory-admission.md)), so the held bytes never pass what the load billed. Guard:
  `DiskTier held points: a commit holds no more than the cap and its one point of headroom`.
- **A point a newer one extends is kept as a spare, the newest such point only**: a commit whose points extend held
  ones (one whose entry's tokens contain them) keeps the newest of them, so a regenerate of the turn restores from its
  own prompt end, live and after a flush, which writes the spare like any other; the older ones go unwritten. A spare
  is the first point written over the cap (owner): where the newest two do not fit (an agent turn past ~40k tokens on
  4bpw), the turn writes its spare, so a prompt that re-renders the reply's tail (a thought point under a coerced tool
  call) restores from it, not from the grid point up to 8,191 tokens back. Ordinary turns still write no point. Any
  other point leaving RAM (another conversation's, the cap) is written, never dropped. A rewind past the points held
  restores from the last written point (a grid point, at most 8,191 tokens back) and re-prefills the gap. Guard: `a
  regenerated Qwen turn restores from its own prompt end, live and after a flush`.
- **Every point the index names restores from where it lives, its held bytes or its file**: the cap is fitted
  (`fitHeld`) only once the index holds the commit (`settleHeld`), so a point whose write fails leaves the record that
  names it. Fitted inside the commit, it left the record the commit replaced, and the commit listed a point with no
  bytes: a prompt that re-rendered the reply after it restored nothing (`DiskCacheNoCheckpoint`, a cold 40k-token
  prefill). Guards: `a Qwen prompt that re-renders an earlier reply restores from that turn's own point`, `held Qwen
  restore points are the load's own budget`.
- **They are written where the process's copy is about to go**, on DeepSeek's triggers (`sched.flushResident`):
  another model's load or an unload (`retire`), 300 s idle (`live_unflushed`), shutdown. A crash or `kill -9` loses
  them: the manifest names the point with no file, and the next scan drops it, as it drops any point whose file is
  missing; the conversation then restores from its last written point.
- Measured (the same served six-turn conversation, 2.75 cut, SSD-first, M1 Max): a turn off the grid stored 11.7 MB
  (KV 2.0, the point 9.6, QSA 0.1) and now 2.3 MB (KV 2.0, QSA 0.29); the turn crossing 8192 writes only its grid point;
  each turn restores from the same point as before. The QSA history stores about 180 KB more a turn (285 against
  105 KB of the same 461 KB written): its leftover rows used to dedup against the same bytes in that turn's point file,
  which is no longer stored, so they are stored once under the QSA kind instead of inside the point. Guards:
  `cooler contract: a served Qwen conversation keeps its newest off-grid restore points in RAM ...`, `... another
  conversation pushes out of RAM is written, not dropped`, `... restores the same tokens as its file after a flush`,
  `... are the load's own budget`, `a rewind past a Qwen conversation's held restore points ...`.

<a id="checkpoints-on-ssd"></a>
### Qwen's GDN checkpoints live on the SSD

Qwen takes GLM's mechanism ([glm5-prefix-cache](glm5-prefix-cache.md#glm)): `SSMCheckpoint.release` keeps a position and
frees its state, and `DiskTier.settleCheckpoints` releases every checkpoint but the newest once its file left the writer.

- **A hybrid write-through waits for the prefill's first SSM restore point** (`writeThroughHybrid`): a chunk before
  one (the 4096-token chunk under the 8192 grid) is written with the next record, so a cancel there leaves no entry
  nothing can restore.
- **A checkpoint leaves RAM as the next one is taken.** The write-through (`HotPrefixCache.writeThroughHybrid`) persists
  the chunk with its checkpoints, then settles them; a prefill holds two states (the previous newest until its file is
  written, and the one just taken) where it held every one it captured (up to 16: 897 MiB at `--qwen-gdn 16`, 1.76 GiB
  at f32). Below `MIN_PERSIST_TOKENS` nothing is written, so nothing is released. The floor is the point's own
  position: a prompt whose end point the prefill's backoff leaves under it (a Hy4 prompt of 512 to 542 tokens) persists
  none, and its exact repeat prefills again. A failed write is released too: not a
  restore point, and the entry is poisoned at the next commit (`harvestWriteFailures`).
- **Restore points sit on an 8192-token grid and at each prompt's end, to 1M tokens, on every arch** (Qwen: the
  checkpoint stride is `prefill_plan.effectiveSsmCheckpointStride(256, prefill chunk)`, 8192 unless a named `--prefill-chunk-max` sets it, which
  coarsens the grid; GLM: `glm_capture_stride`, [glm5-prefix-cache](glm5-prefix-cache.md); DeepSeek and Hy4-Flash:
  `row_span`, [hy4-flash-arch](hy4-flash-arch.md#the-state-and-the-prefix-cache)). The SSD
  tier keeps 160 per entry (`SSM_DISK_MAX_PER_ENTRY`), so no count thins a conversation below 1M tokens.
  `--ssm-checkpoint-max` (16) caps only the states held in memory (`prefill_plan.thinHeldCheckpoints` skips released ones);
  it never thins what a write-through has put on disk.
- **An entry holds its grid points and one point off the grid below where its last request restored**
  (`DiskTier.dropSuperseded`, in `ssmTargetPositions`): a turn that restored at its conversation's reply end has
  passed the prompt-end point under it, which no later prompt restores from, so the commit drops that point's file. A
  turn that restored at the prompt end (its reply re-rendered) keeps it: it is the tip. Points at or above the
  restore stay, as does every point of a cold request. The grid is `DiskTier.pointGrid`: a row-segment tier's span,
  else the load's checkpoint stride. Guard: `DiskTier points: below where a request restored`.
- **Mid-prefill writes are grid-only on every arch and in every mode** (`live_points.Stage.tip`,
  `live_points.releaseOffGrid`): a chunk's write-through takes no point off the grid to the tier, whether or not the
  request holds a live record, and a load that fixed a chunk narrower than the grid still walks and checkpoints at
  the grid (`bills.walkStrideBase`), so no arch splits its row segments below 8192. A request with no live record
  writes one point off the grid, its tip (the prompt's end, then the reply's). Guards: `a write-through takes a point
  off the row-segment grid to the tier only as the tip`, `a load that fixed a chunk narrower than the SSD tier's hold
  grid`, `DeepSeek SSD tier split: a request with no record`.
- **A tier over its budget gives up points off the grid before any record** (`DiskTier.thinOffGridPoints`): least
  recently used first, every point off the grid but an entry's newest and those held in RAM, until the budget is met;
  the most recently used record, the conversation being served, is left whole, and a thinned record's `meta.json`
  follows at once. A conversation thinned this way restores from its newest point or a grid point, at most 8,191
  tokens back. Guard: `DiskTier points:
  a turn that restored at a point`.
- **One conversation over the SSD budget drops its oldest points first.** Other conversations go whole
  (`gcToBudget`, [the budget](#disk-budget)). When one entry alone outgrows the tier, `DiskTier.pointBudget` prices the rows plus the
  newest point and the newest grid point; if those fit, `ssmTargetPositions` drops the oldest other points until the
  rest fit and logs one line naming `--prefix-cache-disk`. If the rows alone overflow, the old rule applies: the record
  is cut back to the highest restore point that fits (`budgetTarget`).
- **Every position stays listed.** The commit, the thinning and the hot entry read positions from the same list; a
  released one is skipped as a source of state (`ssmTargetPositions`, `highestCheckpointAtOrBelow`) and priced at the
  bytes it held (`released_bytes`). A restore at any position reads its file.
- **A request the write-through cannot serve** (a span under one disk chunk) releases nothing, so its list is thinned
  to two (`scheduler.ssmCheckpointCap`) and it holds three states while one is captured. The thinning is
  span-preserving whatever the prompt carries (`prefill_plan.checkpointDropIndex`): a media record persists whole, so
  there is no boundary to protect, and protecting one dropped every checkpoint ABOVE the image — exactly the state
  the next image-bearing turn restores from. The byte-budget trim never lands on a released checkpoint.
  `ssm_cache.SSM_RESIDENT_MAX` is the number the admission bill counts
  ([engine-memory-admission](engine-memory-admission.md#bill-checkpoints)).
- **A RAM tier keeps its entry's newest two** (`keepNewestCheckpoints`, on commit, merge and inheritance), after the
  byte-budget trim, and only where the commit's SSD record carries the rest: a checkpoint past the record's text prefix
  has no other copy and stays. Older positions restore from the SSD (`lookupImpl` takes the disk checkpoint when it beats
  the RAM one by `MIN_DISK_ADVANTAGE_TOKENS`). A RAM tier with no SSD tier keeps every checkpoint. A fork's record
  inherits only the checkpoints its donor holds in RAM; the donor's older ones stay in the donor's own SSD entry.
- Guards: `Qwen SSD-only: a prefill holds at most two checkpoint states...` and `with an SSD tier the RAM entry keeps only
  its newest two checkpoints` (prefix_cache.zig), `an SSD tier bounds the checkpoints a Qwen prefill holds` (server.zig).

<a id="admin"></a>
## Listing and clearing from the admin API

- `src/prefix_cache_admin.zig` lists the cache root's namespaces and clears them
  ([server-http-apis](server-http-apis.md#ssd-prefix-cache-and-settings-v1prefix-cache-v1settings)). A model's clear is a job on
  the scheduler's `prefix_clear_queue`, run by the inference thread between ticks (`runClear` → `HotPrefixCache.clearDisk`):
  the tier has one owner, so nothing races the index, and the writer is fenced (`Writer.fence(null)`) before
  `DiskTier.invalidateAll` deletes the entries, which keeps the queue, `total_bytes` and the files consistent and the tier writable.
  A model with a request holding it (`refcount > 0`) is refused, not queued. The tier's namespace is published beside its
  numbers (`DiskStats.namespace`, the fingerprint directory as a number), which is how the listing names the owner without
  touching the tier from a connection thread. The stale delete takes each root's `.lock` like `sweepBase`, so a root another
  process owns is skipped. A new `prefix_cache_disk_gb` runs the same way (`set_cap`: `operator_cap` then
  `refreshDiskBudget`, which cuts or drops a sole resident over the new cap).
- The cache volume (`disk_placement.cacheVolume`, on the connection thread): the cache root resolved through symlinks,
  its free and total bytes and its mount's name. A `SUSHI_PREFIX_CACHE_DIR` that does not exist is unavailable (null
  name and space), never its parent's volume; the default root, made on first write, reports the volume it will land
  on. The page warns below 10% free and near the 4 GiB reserve. It reports the destination; it does not stop a write
  after the volume goes away.

<a id="one-tier-per-root"></a>
## One live tier per root

- **A root has one live tier** (`DiskTier.root_lock`: an flock on `<root>/.lock` from `init` to `deinit`; the file is
  never unlinked). Two processes on one pack (`sushi run X` beside `sushi serve --model X`) used to share the root, both
  numbered entries from `e1`, and one restored the other's KV for its own prompt with an HTTP 200.
- **A second tier keeps a private root** `<root>/p<pid>-<n>` and logs one `[disk-cache] ... private SSD tier` line. It
  reuses its own turns, never the shared root's entries, has its own budget, and is removed at `deinit`. A crashed
  one's is reaped (`reapPrivateRoots`) by the next tier or sweep on that fingerprint once its lock is free and its
  files are 10 minutes old.
- **A lock never lives inside the tree it guards the deletion of**: a clear of a namespace holds `<base>/<fp>.gate` (never unlinked), and `DiskTier.init` takes it while it creates and locks its root, so a tier cannot open in a namespace mid-delete (the root's own `.lock` dies with the tree). A private root's reap and `deinit` delete a path only its owner can open, so they need no gate.
- A new entry claims its id by creating `e<id>` (an existing directory is never adopted); staging files are
  `<file>.<pid>.tmp`.
- **A restore re-reads `tokens.bin` up to the restored length**: a record that differs from the index poisons the
  entry and the request prefills cold (`DiskCacheTokenMismatch`).
- `scan` drops an index-less entry with no age bar: the lock keeps every other writer out of the root. `sweepBase`
  holds each sibling root's lock while it sweeps it and skips one a live tier holds (`rootIsLive`); `tierBytes`
  counts nothing of a live tier's root. The skip is flock-based, so a second tier in the same process is skipped too.
- **A byte is counted once per inode** in `sweepBase` and `tierBytes` (`dirBytes` + `InodeSet`): chunk sharing
  hard-links one chunk into several entries. The tier's own `total_bytes` already bills it once.
- **A restore that finds a chunk file missing or short poisons the entry** (`restoreKvInto`), so the request prefills
  cold and the next commit of that prompt stores fresh instead of seeing it as superseded.
- **A restore that fails on an unreadable or corrupt file poisons its entry on every arm** (`poisonUnreadable`: `MlxError`, `DiskCacheCorrupt*`), so a same-size rotted chunk is not retried on each lookup; a coverage miss (no checkpoint, QSA gap) leaves the entry, since a shorter prefix can still serve.
- **A restore refused for memory keeps its entry** on every arm: `poisonUnreadable` poisons only when
  `mlx.memoryRefusals()` (MLX's memory-class raises and the engine's pool refusals) did not move during the restore, read
  by count because the restore drops its latch before the caller sees the error; it logs `[disk-cache] e<id> kept`.
- A binary older than the lock takes none, so beside a newer one it still shares the root; only the token check
  covers that.

<a id="file-layer"></a>
## The file layer: content-addressed CAS VFS

- **Every file operation of the tier goes through `DiskTier.fs`** (`src/kv_disk_fs.zig`) on the content-addressed layer
  at `<root>/v/` (`prefix_vfs.zig`: packs, journal, snapshot), which is the sole SSD backend.
- **One call is one CAS VFS operation.** A staged file is
  one writer op (FIFO, permit, fence and `isPending`), made visible when its publish lands. A file past the writer's part size goes as
  parts of one ticket (`Vfs.holdPart`), each its own op that appends its blocks, the last
  journaling and publishing, so the inference thread only reads back and copies. A synchronous call (a delete, a link,
  `tokens.bin`, the synchronous save, a manifest without the writer) lands on the calling thread.
- **The inference thread never waits behind a pack append.** The writer lands a part in steps: `hashBlocks` (no lock),
  `appendBlocks` (places the new blocks at the pack end, under `land_mutex` and the Vfs lock), `fillBlocks` (writes
  them, no lock; a block indexed meanwhile by another file is shared and the placed copy is dead bytes), then the journal
  record and publish. A synchronous call waits only for a placing or a journal record. `Writer.fence(path)` waits for a
  write in flight on `path` only, never another file's; when a multi-part file's tail is fenced while an earlier part is
  in flight, its ticket is aborted only once that part finishes (avoiding spurious `UnknownTicket` write failures), and
  permit waits exit cleanly if the writer stops. Guards: `the inference thread reads and writes the layer
  without waiting` (`kv_disk_fs.zig`, the writer held at each step), `a fence waits out only the op in flight on its own
  path`, `fencing a multi-part file while its first part fills waits before aborting the ticket`, and `stopping the
  writer wakes a producer parked on the permit and drops its op` (`kv_disk_writer.zig`).
- **A block's address is XXH3-64 plus Wyhash of its bytes, and the XXH3 is `src/xxh3.zig`.** The standard library's
  `std.hash.XxHash3` gives the same values at 1.3 GB/s on an M5 Max (its long-input loop compiles to byte shuffles
  through general registers on arm64); `xxh3.zig` runs at about 30 GB/s, so a block's two hashes cost 16 GB/s, not
  1.3. Over the release bench (Qwen STQ-2.75bpw rev 2.0, `tests/bench.sh --tokens 512 --rungs 4k,8k,16k,32k,64k`, M5 Max,
  base 5755e311 / new / new / base, 2026-11-10) the server's CPU fell from 72.1 / 71.6 s to 66.5 / 67.9 s, with
  prefill, decode and restore times level. Guards: `the same value as the standard library at every length class`,
  `pieces hash as their concatenation` (`xxh3.zig`), lint rule `std-xxhash3`.
- **A persist hashes every file it rewrites.** Whole chunks below the restored rows are hard-linked and never read; the
  open tail chunk, the ring, `spec.safetensors` and the checkpoint state are read back, copied and hashed whole, and
  their 256-token row groups dedup only after the hash.
- **A load decodes directly from verified CAS blocks via native Zig `safetensors.zig`.** `prefix_vfs_tensors.loadTensors`
  pins the file's extents (`Vfs.pinFile`), releases the VFS lock, verifies each block's XXH3+Wyhash digest, and scatters
  each tensor's bytes directly into a Cooler Metal buffer (`mlx.engine.hostFilled`) or MLX array (`mlx.newData`) with no
  safetensors byte-stream reconstruction and zero `mlx_load_safetensors` / `mlx_map_string_to_array` calls. A corrupt or
  short block fails that load cleanly as `MlxError`. Guards: `a flipped byte in any block of a file ... refuses its load`,
  `a load reads its blocks with no layer lock held` (`prefix_vfs_tensors_test.zig`), `a rotted tensor block of an SSD
  chunk refuses the restore` (`prefix_cache_index_test.zig`).
- <a id="pack-order-reads"></a>**A file's blocks are read in pack order, one read for each run of neighbours**
  (`prefix_vfs_tensors.Reader`, `Vfs.readRun`). Each block's read is queued with where its bytes land (a row block's
  heads each at their rows), the queue is sorted by pack and offset, and the blocks that sit one after another on
  the volume are one `preadv` straight into their destinations (a run past 1024 destinations or 1 GiB takes a call
  for each such part): no staging copy, and a block is checked against its hash where it landed, so the sinks keep
  their destinations disjoint. `loadTensors` plans a tensor at a time. `readInto` and a planned read (`Reader.add`, then
  `step`) plan every tensor of every file added, so a restore point's own file and its row segments are one pass
  over the packs (`DiskTier.planPoint`). A read per block and per outer index, in tensor order, was a syscall count
  that bounded the restore far below the volume: the file of the guard below took 8 reads where it now takes 2.
  `Vfs.pinned_reads` counts the calls. Guards: `a file's blocks are read in pack order`, `a planned read of two
  files takes its blocks a bounded step at a time` (`prefix_vfs_tensors_test.zig`).
- **A file's token rows are stored by absolute position** (`NamedTensor.rows`, 256-token groups): a rewrite stores its
  header and the groups the old file did not hold whole, a rewrite of identical bytes stores nothing. The save sites:
  - a KV chunk (and GLM's latent chunk): axis 2 from `c0`; a ring file: axis 2 from `pos - rows`;
  - `spec.safetensors`: the DFlash and MTP KV from their bases, the head's pooled bank a row per ratio tokens from the
    head's base; its ring and marks are fixed;
  - `qsa.safetensors`: the pooled banks, a row per ratio tokens from 0; the raw leftovers are fixed;
  - DeepSeek's `g*` segments and a point's growing arrays: axis 0, a row per `divs[layer]` tokens.
- **A slice keeps its rows' positions** (`rowsFrom`): a `p*`/`q*` segment cut from the tail shares the groups the tail
  held whole, and a DeepSeek point past a segment maps the rows past it. Every other tensor is whole-file blocks.
  MiMo's ring files (window + 30 rows) hold no whole group, so they store as before. Guards: `DiskTier row groups:`
  (`kv_disk_index_test.zig`, `qwen4_disk_qsa.zig`) and `every row-mapped kind` (`prefix_vfs_tensors_test.zig`).
- **One safetensors encoding everywhere** (`disk_format.encodeHeader` / `safetensors.zig`): both staged and synchronous
  saves produce the same header and byte layout. A tensor's name is its checkpoint's, so it is written as a JSON
  string, escaped where it needs it (non-UTF-8 is refused as `DiskCacheBadTensorName`); `encodeHeader` refuses
  non-plain JSON ASCII `__metadata__` pairs, reserved (`__metadata__`) or duplicate tensor and metadata keys, and
  offset overflow (`DiskCacheBadMetadata`). `prefix_vfs_tensors.rowLayout` refuses zero-byte or overflowing
  row-tagged blocks as `VfsCorrupt`.
- **The budget sees physical CAS space accurately**: `refreshDiskBudget` reads the volume's free bytes plus the
  layer's own (`DiskTier.diskBytes`) and compares the cap with `budgetBytes` ([the budget](#disk-budget)); `tierBytes` counts a layer's pack, journal and snapshot bytes; the sibling sweep reads a
  layer's entries (manifest mtime, a shared inode once) and deletes through it. The admin listing reads a layer
  read-only (`Options.read_only`: it replays the journal, attaches packs read-only so data reads/pins and physical
  accounting work without mutating or deleting any file, and refuses mutations/compactions with `AccessDenied`) and
  lists its entries, file bytes and newest manifest.
  Journal replay rejects corrupt directory unlinks before detaching, cyclic/mismatched renames, and zero-length or
  `u32`-overflowing block refs without leaving 0-ref orphan blocks; `markGaps` clamps spans to each on-disk pack's
  size, accounting saturates under truncated packs, and `readPlaced`/`splice` guard `u64` offset overflows.
- **The layer holds at most `max_open_packs` (16) pack descriptors, whatever the tier's size** (`Vfs.usePack`,
  `PackFiles`). The pack being written stays open; any other opens for the one call that reads, writes or punches it
  and keeps its slot until the least recently used idle pack makes room. A call holds a descriptor only while it runs,
  so a closed pack leaves no handle behind; a pack opened while every slot is in use closes at its release. An open
  past the process's descriptor quota closes that idle pack and tries once more, then fails with the quota error. An
  open layer keeps no pack open (`attachPacks` checks and trims each pack, one at a time). One descriptor per 1 GiB
  pack once filled the soft limit of 256 a Terminal or launchd start inherits, and the server stopped accepting
  connections. Guards: `the open pack descriptors stay bounded whatever the number of packs`, `a layer of more packs
  than the soft descriptor limit`, `a pack open past the descriptor quota` (`prefix_vfs.zig`).
- **A dead block's whole pages go back to the volume** (`Vfs.reclaim`: `F_PUNCHHOLE`
  over a pack's merged dead runs; a pack still goes with its last live block). The tier reclaims at every GC and entry
  delete, the sibling sweep before it closes a layer, and an open queues every pack byte outside a live block, so a
  crash between a record and its punch only defers them. A pack's dead runs (`DeadRuns`, keyed by start and by end)
  hold each dead byte once: a block that dies beside a run joins it, and the joined run's old keys go from both maps.
  Past GC, the layer holds its journal, snapshot and the partial pages beside live blocks, all of which `disk_used_bytes`, the
  usage line (`DiskTier.diskBytes`) and `tierBytes` (allocated blocks) count. Guards: `DiskTier budget:`
  (`kv_disk_index_test.zig`), `reclaim gives the volume`, `a crash before, between or after a reclaim`, `a block that dies
  just before a dead run` (`prefix_vfs.zig`).
<a id="disk-budget"></a>
- **The byte budget is measured in bytes on the volume, by one reading** (`DiskTier.budgetBytes`, read by
  `gcToBudget`, `enforceBudget` and `refreshDiskBudget`): what the tier's live files hold in the layer
  (`Vfs.liveBytesBeyondEmpty`) plus what the writer has staged, and never more than the on-disk files' own sizes
  (`total_bytes` minus RAM-held points; `cutBytes` excludes RAM-held points likewise so a sole survivor cuts cleanly). The files'
  sizes (`total_bytes`) count a block two records share once per record, so a fork was billed twice and a tier of
  forks evicted at half its budget. Free space is credited with `diskBytes`, which still counts a deleted file's
  pages until they are punched.
- **Room is made by the least recently used record whose removal makes room** (`DiskTier.evictionVictim`,
  `bytesFreedByRemoving`): one that frees the shortfall, or at least half of its own bytes. A donor whose chunks an
  heir links frees little, so evicting it first cost a conversation and made no room: it goes only where no other
  record makes room (then the one that frees most, then plain least recently used). The most recently used record
  is never the victim: a commit in flight is writing it, and its unlanded files would read as room. With one record
  left, `enforceBudget` cuts it. Guards: `DiskTier budget: the cap is measured in bytes on the volume`, `DiskTier budget: room
  is made by the least recently used record whose removal frees it`, `DiskTier budget: a commit that takes the tier
  over its cap by more than any older record frees keeps the record it wrote`.
- **Not counted**: a deleted file's pages the volume has not taken back yet (holes queued, or a volume that refuses
  them) are outside `budgetBytes` while `refreshDiskBudget` credits them as room, as the files' sizes did before;
  staged writes count at their full size, before the layer stores a shared block once.
- **An emptied tier reports zero on every count** (`DiskTier.invalidateAll`, the model-scope clear): it compacts the
  layer, so the journal of the deletes goes and only the snapshot's state record stays (`prefix_vfs.state_record_bytes`,
  45 bytes: next inode, last mtime, last sequence, so a reopened layer reuses neither). `DiskTier.diskBytes` leaves that
  one named record out. Guard: `prefix cache admin: clearDisk` (`prefix_cache_admin.zig`).
- **Attach deletes any legacy plain-file `e<id>` records under its root** (`DiskTier.dropPlainRecords`), once, under
  the root lock and before its scan, with one `removed N plain-file entries` line: the CAS layer would neither restore
  nor free them, so they would sit beside it, up to a second budget on disk. Nothing is converted; the root's `v/` and
  every other name are left alone.
- `SUSHI_TEST_CRASH_AFTER_LANDINGS` counts an op's publish as a landing, letting restart crash tests cut cleanly at any
  file boundary.
- **Tests exercise the CAS layer directly**: a test reads or damages a record's files through `kv_disk_fs.test*` (a live
  tier's layer, or one opened for the call); the SHA-256 pins hash each file's canonical safetensors image (`regenerate`);
  `random commits, restores, evictions and restarts keep the CAS index and files consistent` (`kv_disk_index_test.zig`)
  fuzzes the full CAS lifecycle.

<a id="ssd-flush"></a>
## The SSD flush

- **A commit lands whole on disk after its response, whatever the RAM tier keeps.** Every disk tier arms the
  background writer. A commit records the live state before the RAM budget trims it (`pending_disk`: the rows, every
  restore point, the drafter window, the MTP history), and the flush after the response writes it in
  `FLUSH_PIECE_BYTES` (2 GiB) pieces until it is whole (`DiskTier.appendCommitWhole`). A piece's checkpoints and
  ring files ride outside its byte bound. Nothing is written on the response path: a RAM decline, a checked-out
  resident's included, rides the same record.
  - Before, a RAM-on tier that was not SSD-first (GLM, MiMo) flushed the entry its RAM budget had trimmed,
    synchronously, one 512 MB piece per turn: 58K of a 147K GLM prompt per turn, from a RAM entry trimmed to 117K.
  - An SSD-first flush stopped at 2 GiB with its checkpoints counted, so turn 1 of the same prompt in SSD-only mode
    ended 1.4K tokens short of its prompt-end checkpoint.
  - A tier whose writer failed to start writes the record whole synchronously when it is SSD-first (its source, a
    finished request's buffers, is gone after the flush), and otherwise keeps the legacy path: the RAM entry, one
    piece per turn, a declined candidate spilled synchronously.
- **The record carries the restore points the RAM entry inherits**: a donor's SSM or ring checkpoints below the
  shared prefix (`bestCheckpointDonor`, `bestRingDonor`; a ringed donor with an SSD tier holds its newest two), taken
  before the RAM tier sheds any. Chunk sharing links a
  fork's chunks, never its donor's checkpoint or ring files, so without them a fork restored only above the fork
  once the donor left the SSD tier.
- **A second commit before the flush flushes the first** (`capturePendingDisk`): the cull pass commits every
  cancelled GLM slot before any flush, and the second capture used to discard the first.
- **A sole entry never outgrows the tier** (`DiskTier.budgetTarget`, `DiskTier.enforceBudget`): a record whose chunks,
  checkpoints, ring files and sidecar would pass the byte budget alone is cut to the highest checkpoint or ring restore
  point that fits (any length on plain attention), without its spec state; nothing fits, nothing is written. The same
  cut applies whenever the budget moves under a resident (a restart at a lowered budget, `set_cap`): the tier cuts its
  last entry to the same restore point (clamping chunk/grown slices for chunkless recurrent entries and removing inherited `p*.safetensors` segments when dropping spec state), or drops it whole when none fits (a poisoned entry is dropped, never cut). GLM picks its SSD rows the
  same way (`glmDiskLen` prices every checkpoint at or below them): a 1 GiB tier and 131K rows with eight checkpoints
  is 1.9 GiB, which used to land whole.
- **The writer's permit bounds the staged host bytes** (`Writer.waitForRoom` runs before a blob's buffer exists, and
  a file larger than half the permit goes in parts that append to one `tmp`, the last renaming it). A file's header
  and the manifest (a few KB) are built before their room is reserved. At most the permit (a 128th of host RAM, 128 MiB to 1 GiB) beside the GPU,
  pageable host memory that admission does not bill. A flush that outruns the writer waits on it after the response, which delays the next request and any
  concurrent decode, not this one.
- **The spec sidecar is written once per commit**, by the piece that completes the rows, and staged like any file;
  an earlier piece keeps what the entry had. Each piece used to rewrite it synchronously.
- **Nothing is fsynced.** A file lands as `tmp` + `rename` and the manifest last, so a crash of the process leaves
  whole entries; a power loss can leave a manifest naming bytes the disk never kept. A failed restore cold-prefills.
- **`tokens.bin` is append-only**: an extension writes only its new tail, at the old record's end (a whole record when the file is shorter than the old count). The
  manifest, which lands last, names the count; `scan` drops a record SHORTER than it and reads the first `tokens` of a longer one, so a kill between the append and
  the manifest keeps the entry at the old count instead of losing it, and a torn append only leaves bytes past the count that the next extension overwrites.
- **GLM hands the SSD tier the request's own rows** (`MlaRows.shareLive`, `HotPrefixCache.glmDiskLen`): every row
  through the newest checkpoint that fits the tier's budget, never copied. The share holds the request's buffers
  from its commit to the flush, when nothing writes them. The RAM tier copies only what its budget keeps.
- **A writer-armed tier hard-links a diverging turn's whole shared chunks** (`chunkShareDonor`), as SSD-first did, so
  each turn of a RAM+SSD conversation writes its new rows, not the conversation again.
- **The longer tier restores.** A lookup takes the SSD entry when its restorable position beats the RAM entry's by
  `MIN_DISK_ADVANTAGE_TOKENS` (256), else the RAM one.
- **A flush costs the inference thread its readback alone**: 2,054 MB in 207-225 ms with 0 ms waiting on the
  writer, whose `write` lands in the page cache faster than the readback fills it (`[disk-cache] persisted ...
  ms waiting on the writer`).
- **Measured** (GLM-5.3-Flash-Sushi-2.5bpw, kv8, a 146,795-token prompt of source files, `/v1/chat/completions`,
  greedy, 16 tokens, `reasoning_effort` low; streamed TTFT with wall in brackets, cached tokens after; `taskpolicy -a`,
  a lock per boot, busy box, 2026-10-05). Before is de867e94, non-streamed wall; after is this change on 42504add
  before its review fixes (binary stamp 625fe7e8); those add inherited checkpoints to a fork's record and write
  the spec sidecar once, and leave the lookup and restore path these TTFTs time unchanged.
  The cold turn (245-297 s) runs the same code in every arm.

  | arm | turn 1 on disk | repeat | append | append 2 | after a restart |
  |---|---|---|---|---|---|
  | SSD-only, before | 145,408 | [3.80 s] 145,408 | [1.23 s] 146,764 | [1.15 s] 146,768 | |
  | SSD-only, after | 146,764 | 0.51 s [0.84] 146,764 | 0.77 s [1.16] 146,764 | 0.61 s [1.12] 146,768 | 2.36 s [2.87] 146,772 |
  | 1 GiB RAM + SSD, before | 58,368 | [61.4 s] 116,736 | [30.1 s] 131,072 | [30.2 s] 131,072 | |
  | 1 GiB RAM + SSD, after | 146,764 | 0.49 s [0.83] 146,764 | 0.77 s [1.17] 146,764 | 0.59 s [1.05] 146,768 | 3.11 s [3.62] 146,772 |
  | 2 GB RAM, no SSD, before | | [0.68 s] 146,764 | [1.06 s] 146,764 | [0.93 s] 146,768 | |
  | 2 GB RAM + SSD, after | 146,764 | 0.34 s [0.66] 146,764 | 0.61 s [1.02] 146,764 | 0.43 s [0.93] 146,768 | |

  - With 1 GiB of RAM the RAM tier keeps 116,736 tokens and one checkpoint, so every warm turn restores from SSD in
    147-165 ms; at 2 GB it keeps the whole prompt and restores from RAM.
  - The first restore after a restart took 382 ms and 1,215 ms against 121-165 ms warm. It allocates every restored
    buffer anew beside a busy box: the files themselves read at 7.8 GB/s with the page cache dropped, and read-ahead
    advice made no difference. The first forward after a boot adds about 1.5 s.
- **Qwen3.8-Flash-Next-Sushi-2.6bpw**, a 157,678-token prompt, same driver and conditions:
  - SSD-only on 42504add: cold 82.9 s; repeat, append and append 2 0.43 / 0.58 / 0.52 s TTFT, 157,647-157,652 reused
    from SSD; after a restart 2.40 s, 157,656 restored in 666 ms. Its prefill write-through already landed every turn
    whole.
  - The default RAM tier plus SSD, this change: cold 105 s; 0.19 / 0.40 / 0.28 s from RAM. Turn 1's write-through
    banked one chunk per prefill chunk (39,936 tokens), and the flush after the response landed the rest in one piece
    (1,523 MB, 202 ms, 19 ms waiting on the writer). After a restart 2.46 s, 157,656 restored from SSD in 707 ms.
- **MiMo-V2.6-Flash-Sushi-2.3bpw**, a 148,898-token prompt, same driver and conditions:
  - SSD-only on 42504add: cold 260 s; turn 1 whole on disk in one 1,771 MB flush; repeat, append and append 2 0.43 /
    0.46 / 0.45 s TTFT from SSD (ring restore points); after a restart 0.85 s, 148,902 restored in 506 ms.
  - The default RAM tier (6.3 GB) plus SSD, this change: turn 1 whole on disk after the response (1,771 MB, 139 ms,
    0 ms waiting), where it used to persist one synchronous 512 MB piece per turn; 0.28 / 0.32 / 0.29 s from RAM;
    each later turn hard-links 145 chunks and writes one. After a restart 0.87 s, 148,902 restored from SSD in 524 ms.

<a id="write-counters"></a>
## Write counters

Cumulative bytes the SSD tier wrote to the filesystem, by file kind (`src/disk_write_stats.zig`): one `Stats` per tier
(`/props` per model) chained into the process total (`/metrics`, `/metrics.json`; [server-http-apis](server-http-apis.md)).
They count what the filesystem accepted, never what was submitted, and run from process start whatever turns `--metrics` on.
`written` is the files' bytes; `stored` is what the active content-addressed CAS VFS layer (`<root>/v/`, the sole SSD file layer)
added to its packs and journal to hold them (`0` on plain files only historically/structurally), so `stored` is what the SSD took.

| kind | counts | written by |
|---|---|---|
| `kv` | `c*.safetensors` KV chunks | `writeChunkFile` |
| `ssm` | `s*.safetensors` restore points and `g*.safetensors` row segments (every arch's restore point, GLM's and DeepSeek's included) | `writePoint`, `writeGrownSegment` |
| `qsa` | `qsa.safetensors` history and its `q*.safetensors` segments | `writeQsaHistoryFile` (`persistQsaHistory`), `writeSegments` |
| `spec` | `spec.safetensors` draft state and its `p*.safetensors` segments | `writeSpecSidecar`, `writeSegments` |
| `ring` | `r*.safetensors` ring restore points | `writeRingFile` |
| `meta` | `meta.json` manifests and `tokens.bin` records | `writeMeta`, the token record in `appendCommitWithSpecBounded` |

- **Every safetensors file goes through `DiskTier.saveNamed(..., kind, ...)`**, which takes the kind: staged through the
  writer thread (`kv_disk_writer.zig` counts at the landing, per part of a file staged in parts; an op of the
  content-addressed layer counts its file's size as written and the pack and journal bytes it added as stored) or
  written synchronously (counted at the return, the file's size). `meta.json` and `tokens.bin` are the only other writers. A new file kind is a
  new `Kind` variant and a column here, never a filename test.
- **A rewrite counts its full bytes again**: the partial tail chunk of an extended entry, a longer `qsa.safetensors`
  history, a replaced `spec.safetensors` and every `meta.json` rewrite (including the LRU re-index after a restore).
  A hard-linked chunk or QSA history (`linkInheritedChunks`, `linkInheritedQsa`) is not a write, and a commit
  that finds its prefix already stored writes nothing.
- **The `[disk-cache] persisted ... MB` line is the commit's own writes** (`DiskTier.last_persist_bytes`): its chunks,
  points, QSA history and spec sidecar, all but `meta.json` and `tokens.bin`. It used to leave out the history and the
  sidecar, which at 100k+ tokens were most of a Qwen turn's write.
  Its trailing `on SSD=` is the sum of the records' file sizes (`total_bytes`), never RAM; the budget is measured in
  bytes on the volume (`budgetBytes`), which is smaller wherever records share blocks.
- **`failed` is apart from `written`**: a blob the writer could not write (a failed `open`/`write`/`rename`), dropped for
  a broken multi-part file or a stale epoch, discarded by a fence (the entry was deleted before it landed), or refused
  at `submit`; a synchronous write that raised counts its tensor payload. A part that landed before its file broke stays
  in `written`, since the filesystem took it. These are filesystem bytes, not NAND wear.
- `/props settings.prefix_cache.disk_written_bytes` is the tier's own total, so a model that unloads takes its figure with
  it while the process counters keep it.
- Guards: `disk_write_stats.zig` (accounting and both renderings), `kv_disk_writer.zig` (`landed bytes count under their
  kind`, `a failed, dropped or fenced blob`, `a file staged in parts`), `DiskTier write counters:` in `kv_disk_cache.zig`
  (on the layer, `stored` equals what it appended) and `qwen4_disk_qsa.zig`, `both feeds carry the SSD prefix cache
  write counters` in `metrics.zig`.

## Restore tape and write replay

`SUSHI_RESTORE_TAPE=<abs file>` (`src/restore_tape.zig`, `src/restore_dump.zig`) appends one JSON line per event; off, nothing runs and the engine's output is the
same bytes. Two tapes of the same flow on equal code are equal, and `tests/diff_restore_tape.py A B` names the first row
and field that differ, so a change to the cache's storage is proved against a baseline tape.

| row | written | holds |
|---|---|---|
| `lookup` | in the scheduler, after the restore and the speculative adoption | request, prompt length and SHA-256, `matched`, tier (`none`, `ram`, `ssd`, `live`), source record id and its token count, the DFlash and MTP bases and whether the request adopted them, a SHA-256 per KV layer over rows `[0, matched)`, one per SSM entry, the DFlash context, the MTP head's KV and aux half, and the arch state (`prefix_arch.stateDigest`: GLM's request, DeepSeek's model state) |
| `tier` | after the flush of each finished request | every `IndexEntry` (tokens length and SHA-256, `kv_len`, points, rings, QSA rows, spec meta, inherited chunks, `bytes`), `total_bytes`, and the ids in eviction order |
| `gen` | at each finish | SHA-256 of the generated ids |

- A digest covers an array's dtype, shape and bytes, only the logical rows of a buffer that holds spare capacity, and none
  of the accelerators a restore rebuilds. A digest that cannot be computed is null or zero, never a failed request.
- `tests/replay_ssd_writes.py FLOW` drives one flow (agent loop, retry, fork, far divergence, image chain, restart, crash,
  budget, RAM tier, four GLM conversations, DeepSeek live state, MiMo ring) against private servers, greedy with a fixed
  seed and one request in flight, and prints the bytes written by kind per request. `--twice` fails unless two runs write
  one tape; `--max-later-turn-mb` fails when a later turn's mean writes more (on the content-addressed layer, its mean
  `stored`). The `crash` flow kills the server with `kill -9`
  once the writer is idle and after the k-th landing (`SUSHI_TEST_CRASH_AFTER_LANDINGS`, counted at the writer's rename
  or an op's publish).
- Baselines live in `~/.sushi/runs/pcr-tapes/<commit>/<flow>.tape`, recorded on the tree whose behaviour is the reference.

## Tier counters

Beside the write counters, `src/cache_stats.zig` keeps process-wide relaxed atomics for the two tiers, rendered by
`/metrics` and `/metrics.json` ([server-http-apis](server-http-apis.md#speculative-and-tier-counters)); they run from
process start whatever turns `--metrics` on.

- **Hits by tier** (`sushi:prefix_cache_tier_hits_total{tier}`): one per request whose lookup restored tokens, counted in
  the scheduler where the `[prefix] reused ... from <tier>` line is built. `hot` is the RAM tier or the live state a
  request keeps by move; `held` a restore point the SSD tier still had in RAM (`last_restored_held`); `ssd` only when `last_restored_disk_id` is set and the live state did not serve it
  (`HotPrefixCache.lastRestoredTier`). Every disk arm of `lookupImpl` that restores rows sets it, the plain-KV arm included.
  A hit is counted when the prefill completes (`recordKeptRestore`, beside `slot.cached_tokens`), so a restore thrown
  away (a `QsaHistoryGap` retry that re-prefills cold, a cancelled or failed prefill) is no hit: hits never exceed the
  request-log rows with `cached_tokens > 0`. On a `QsaHistoryGap` cold retry, `discardRestore` and `retryQsaHistoryGap`
  also clear `slot.restored_entry`, `slot.restored_disk`, `sp.restored`, `slot.prefill_progress`, `slot.cache.ring_marks`,
  and free `slot.ring_cps` (`fork`/`marks`) so nothing from the dropped restore leaks into the cold commit or sibling checks.
- **Evictions by tier** (`..._evictions_total`, `..._evicted_bytes_total`): entries a tier dropped for room. The RAM
  tier counts every drop through `evictForSpace`: its budget or entry cap (`evictOneLru`), a prefill being admitted
  (`evictLruToAdmit`) and an SSD-first idle-allowance drop of an entry with no SSD copy; the SSD tier counts `gcToBudget`.
  An invalidation (a failed QSA check, a merge failure), an idle spill to disk and `clear` are not evictions.
- **`sushi:prefix_cache_hot_bytes`**: the RAM tiers of every ready model, republished with `publishHotCacheResidency`
  (and `/props`' KV cache memory with them).
- **A hot-cache figure is one model's, read for that model**: `publishHotCacheResidency` publishes each model's
  `LoadedModel.hot_gauge` (residency, what an eviction can prove it returns, the entry digests) from its own cache, and
  every admission reader (`bills.prefillAdmissionBill`'s credits, so the warm deferral and the evict-to-admit verdict,
  the refusal text) reads the requested model's: a prefill evicts only its own model's cache. No process-wide
  hot-cache number stands for one model. Guard: `server: a request for the model that is not current is credited`.
- Guards: `cache_stats.zig`, `tier hits:` in `scheduler.zig`, `a capacity eviction is counted`, `the tier that served a restore` in `prefix_cache.zig`,
  `DiskTier: byte budget evicts LRU entries` in `kv_disk_cache.zig`.

## SSD-first

- Disk fingerprints include the model path, config size/mtime and overrides, plus sorted indexed weight-shard (or unindexed safetensors) names and size/mtime and `ngram_table.bin` size/mtime; payloads are statted through symlinks, never content-hashed. A Qwen GDN model adds a layout tag
  (`ModelConfig.cacheLayoutNamespace`): `gdn-f32-state-v1` for the default f32 state, `gdn-gate-f32-v1` for
  `--qwen-gdn 16`, so the two widths never restore each other's checkpoints and entries written under the old bf16
  gate are never restored (`sweepSiblings` collects the orphaned directory). GLM and MiMo hash as before. DeepSeek's tag (`dsv41_prefix.layoutKey`) also names `--drop-expert`'s dropped list (count and a digest of the per-layer ids) and a non-zero `--expert-pick-tolerance` or `--expert-cache-bias` (decode-width picks read the cache, so the states built on them are not an exact boot's); a boot with neither keeps the plain tag. A streamed Qwen's tag (`qwen4_prefix.diskLayoutKey`), Hy4-Flash's (`hy4_prefix.diskLayoutKey`), and Step-5's (`step5-state-v1`, `step5_prefix.diskLayoutKey`) name the same lossy cache settings (`-pick` where supported, `-cbias`) when non-zero. KV width is not in the namespace: `bestMatch` skips an
  entry whose manifest quant differs from the live one.

- `prefix_cache.ssdFirstActive` = a disk tier AND (capable arch OR RAM retention disabled), mirrored onto `HotPrefixCache.ssd_first` +
  `DiskTier.ssd_first`: with RAM enabled it floors at ONE session, `--prefix-cache-mem` = the IDLE allowance.
  SSD-only storage retains no idle RAM entry.
  - **On a load on the ledger the floor is one session a request** (`HotPrefixCache.session_floor` =
    `max_concurrent`, `keptFrom`): `spillIdleEntries` still writes every idle entry, and evicts only those older than
    the newest `session_floor`, so each conversation's next turn takes its entry by move with no read. They are the
    ledger's `parked` bytes, which admission takes back in the cache's eviction order (`lruIndexExcludingIds`: the
    least recently used of the workload holding the most entries, skipping live slots' protected `Entry.id`s), the session matching `has_tools`, `kv`, and `media_limits` that the waiting prompt shares most with evicted last by immutable `Entry.id`, until its shortfall is covered (`HotPrefixCache.releaseSessions`, from `static_bill.releaseParked`). The byte budget stays `--prefix-cache-mem`'s.
    RAM retention is still opt-in: with it off a Qwen turn reads its KV back from the tier.
- Spill and EVICT are two decisions (`PersistOutcome`: only `.persisted` + an agreeing index + landed files license
  discarding RAM); writes ride `kv_disk_writer.zig` (FIFO, `meta.json` last, epoch fence at the ONE removal site);
  per-chunk write-through; a diverging turn hard-links the donor's LANDED chunks; a full-prefix hit CHECKS the entry
  OUT so the first append donates.
- **The free-space probe runs only before an actual store** (after the superseded check): the idle spill commits every
  idle entry at each request finish, so a copy already on disk must cost no probe; below the store floor it still
  counts as persisted. The probe's budget GC swap-removes entries, so the extend/SSM-only candidate is selected
  AGAIN after it (`selectStoreTarget`); an index held across a probe names another entry.
- **The cache's array work runs on its arrays' stream** (`arraysStream`: the engine's on Sushi Cooler): a checkpoint
  trim, an inheritance or a shed that moves the QSA history on MLX's stream inside an engine forward is refused, and
  the request or the commit fails with it. An SSM snapshot or restore takes its caller's stream for the same reason;
  lint `cache-gpu-stream` refuses `gpuStream()` in `prefix_cache*.zig` and `ssm_cache.zig` outside `arraysStream`.
- **A restore never patches a live SSM group row**: `prefillSteps` releases the slot from the group before its lookup,
  and a streamed Qwen load on Sushi Cooler carries one row per forward, so no group is live there at all.
- **A checkout is a PROMISE until the append DONATES** (`donateCheckout` right before `Generator.initWithOptions`,
  below every refusal; `releaseCheckout` hands an undonated entry back intact). The donation also frees the record's
  MTP and DFlash history: the slot restored its own, and nothing reads a checked-out record.
- **A checkout is one value with one owner** (`Entry.checkout`: the slot, `whole` or `partial` with its keep, the
  bytes donated): a take begins it (`beginCheckout`), only `donateCheckout` advances it, and only the release, the
  replacing commit or eviction ends it, so no piece of one take outlives it; lint `entry-checkout` refuses any other
  writer. A whole take and a partial one keep separate rules (`wholeTakeEligible`, `partialTakeEligible`).
  Both `checkoutIfEligible` and `checkoutRestored` decline whenever a sibling slot still holds shared views of the
  entry (`EntryIdSet.addLiveShared`) or `Entry.snapshot_gen` moved (in-place replace or `trimVictim`), and
  `dropLastRestored` skips any checked-out or superseded entry; ended slots drop un-written `shared_view` handles in
  `releaseRequestState`.
- **A full-entry hit is taken whole whatever the prompt's length**, up front or on demand: a prompt that is exactly the
  entry (a cut reply continued) re-forwards its last token from below the share, and its commit extends the entry.
- **The record of the last restore is per model, read only by the request that made it** (`last_restored_*`): a
  request restores, admits and forwards its first chunk in one unit of the loop, and one whose media encode comes
  between puts its own record back first (`HotPrefixCache.setLastRestored`). A reader that trusted the field after
  another request's lookup would check out, protect or drop that request's entry.
- **Off SSD-first, a warm share that does not fit is taken over, not refused** (`checkoutRestored`, qwen4_exp's
  admission pass): a full-entry hit is checked out on demand and billed as donated. The tradeoff: a request that
  fails after donating loses the entry. A partial hit is taken over too (a long conversation's next turn re-renders
  the last reply's tail, #109), but only once evicting every other entry left no room: its donation keeps only the
  shared prefix and the checkpoints inside it, so the turn's commit replaces the entry as a full hit's does; a ringed
  entry is taken whole only. Its slot appends from a restore point at or below the share, so a partial take needs
  only a share: a prompt no longer than the entry (a regenerate, a turn that drops more than it adds) qualifies. Disk checkpoints come off the TOP of
  the flush budget; the disk tier serves the pre-media text prefix only.
- **A media commit persists its text to the SSD tier, never a media row** (`diskTextLen`): the record stops at the
  first item (none when the boundary is unknown), a hybrid at its last checkpoint at or below it (`hybrid`, set at
  load; the QSA bank is sliced onto that checkpoint), a ringed cache only where a ring checkpoint sits at or below
  it. Spec snapshots (DFlash window, MTP history) are not persisted with a cut record. Idle spill still skips media
  entries: the commit already wrote their text.
- **"Free disk" is what the OS will GRANT** (`sushi_volume_free_for_use`, statfs fallback): purgeable space is released
  on demand; `sushi_volume_free_for_use` drains its own `@autoreleasepool` on non-Cocoa threads and returns `0` on
  empty or non-UTF-8 paths instead of raising an Objective-C exception. The `volumeSpace` test must not race the OS's purgeable answer.

<a id="spec-state"></a>
## Spec state rides the cache

`Entry.mtp` + `restoreSpecSnap`, adopt only on `base + step == matched`; MTP trims to `mtpCommittedLen`; survives the
SSD tier (`spec.safetensors`). An adopted spec cache has ONE owner at a time (`runPrefill` clears its locals BEFORE
`initWithOptions`).

- **The MTP history is written in segments** (`SIDE_SEG_SPAN` = 8192 rows, `writeSegments`, manifest v12, which an older
  reader drops): each whole segment's rows of the head's KV and pooled bank go to `p<j>.safetensors`, and
  `spec.safetensors` keeps the head's ring, leftovers and the rows past the last segment. A segment is written only when
  its file image (a Wyhash in the manifest's `spec.segs`) differs from the entry's own segment j or, in a leading run, the
  donor's, which is hard-linked; so an extension writes its new segments and the tail, never the history again. A restore
  concatenates the segments and the tail (`joinSegments`); a missing or short segment drops the spec (the head starts
  blind), never the entry. The sidecar used to be rewritten whole per commit: 210-280 MB a Qwen turn at 100k-130k tokens.
- **A commit with no spec payload leaves the entry spec-less and its segments spare** (a prefill write-through): it
  deletes `spec.safetensors` as before, so a restore drafts blind, and the manifest lists the segments under
  `"spec":{"bytes":0}`, billed, for the turn's end to keep on an equal hash. An extension holding fewer segments than
  the record it grew from links that record's (`chunkShareDonor` minus itself). Deleting them made each turn's end
  write the history whole again.
- **The QSA history is written in segments the same way** (`qsaGrowth`, `q<j>.safetensors`, the manifest's
  `qsa_history.segs`): the pooled banks' whole segments go once, `qsa.safetensors` keeps the raw leftovers and the rows
  past the last segment, and an heir that links the donor's history (`linkInheritedQsa`) links its segments too. Under
  `--loop-depth >= 2`, QSA layers' loop extra-pass K/V (`splitExtraKvForDisk` -> `l{i}.xk`/`xv`/`xks`/`xkb`/`xvs`/`xvb`,
  axis `1`, `div = 1` in `qsaGrowth`) rides the same segmented `qsa` store and is sliced back to `cp.pos` on load
  (`loadQsaHistoryFile`, `applyQsaHistoryAt`), while `encodePoint` (`snapshotHasLoopExtraKv`) and `checkpointFileBytes`
  (`isLoopExtraQsaPointLayer`) omit the packed loop K/V payload from `s<pos>.safetensors` and held points instead of
  duplicating `[0..cp.pos)` per checkpoint (`O(N^2)` SSD/held bloat), isolated under the `-loop-v2-t{T}-{digest}`
  layout namespace. It used to be rewritten whole per commit: 80-100 MB a Qwen turn at 100k-130k tokens.
- **A prefill write-through lends the live QSA history to its newest point** (`writeThroughHybrid`'s `live_ssm`,
  `lendQsaHistoryToLatest`, dropped before `writeThroughHybrid` returns, followed by `mlx.engine.trim()` on Cooler
  streams): because staging copies bytes synchronously and drops the borrowed view immediately, `.lend` views the live
  pooled bank zero-copy regardless of reserved capacity slack instead of allocating an unbilled full-history copy per
  write-through chunk. A prefill point carries no bank of its own, so without lending, the history stayed at the
  record's donor while its points ran past it, failing later restores with `DiskCacheQsaHistoryGap`.

## GLM-5.3 (`glm5_next`)

Moved to [glm5-prefix-cache](glm5-prefix-cache.md).

## Guards

`tests/test_prefix_cache_*.sh` (disabled, mem, restart, ssd default, tiers, workloads), `tests/test_prefix_reuse.sh`,
`tests/mimo2/test_mimo_ring_reuse.sh`, `tests/mimo2/test_mimo_ring_fork_ssd.sh`, `tests/qwen4/test_qwen4_mtp_head_persist.sh`,
`tests/glm5/test_glm_prefix_reuse.sh`, `tests/test_prefix_cache_tiers.sh`. Grep the log for `[cache]`, `[hot-cache]`,
`[disk-cache]`.
