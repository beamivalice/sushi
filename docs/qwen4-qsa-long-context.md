# Engine: QSA sparse attention and long context (qwen4_exp)

How Qwen3.8-Flash-Next attends past 2048 tokens: the QSA indexer, block selection, the gather/split-K arms per query
width, the indexer history, and the long-context admission and load-time bills. Every mechanism here is gated by ONE
predicate, `ModelConfig.longCtxGated()`. Read this before touching any `qsa*` function in `src/qwen4/qwen4_qsa_*.zig`, `src/attn_kernels.zig` or `src/nax_gate.zig`.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [qwen4-arch](qwen4-arch.md),
[engine-kv-cache](engine-kv-cache.md), [engine-memory-admission](engine-memory-admission.md),
[engine-mtp](engine-mtp.md), [perf-baselines](qwen4-perf.md#qsa).

## Attention arms by query width

- **QSA GATHERS selected blocks, never a dense `[S, kv]` mask** on a packed cache.
- Selection = the exact radix-select `sushi_qsa_select` on both arms, SPLIT across 16 threadgroups at decode widths.
- **On Sushi Cooler a block budget's first select, before the seal, makes the select at every row class**
  (`makeSelectAhead`: each threadgroup and radix width the selectors pick, and the split): a chunk's remainder takes
  any row count, and no warm request reaches every class.
- Rows 1..15 (decode and verify) = the fused split-K `qsaSparseAttn` on dense and packed caches alike
  (`qsaAlignedSparseAttn`). When it declines, decode falls to
  `qsaDecodeGatherAttn` and rows 2..15 to the union gather `qsaVerifyGatherAttn`.
- **A PACKED (kv8/kv6/kv4) cache never takes the dense-mask arm and never rebuilds whole per layer**
  (`qsaSparseAttnServes`): split-K serves up to `QSA_ATTN_PACKED_MAX_S` = 40 rows; past that
  `gatherQsa256Packed` gathers the packed rows in place while each cache row is staged at most
  `QSA_PACKED_GATHER_MAX_REUSE` = 4 times (`qsaPackedGatherServes`), else a gather over ONE rebuild
  (on non-NAX at `S=4096`, `kv = 4k..32k`, one dense rebuild + dense tiled gather empirically beats per-tile TG dequant
  by 22–55 ms/chunk because each cached row is staged ~137× across tiles, while `sushi_attn_qsa256_tiled_packed` engages
  automatically on low-reuse tails and past 64k).
  `kvDequantScratchBytes` bills the rebuild per forward width (`qsaDenseRebuildRows`).
- Prefill = `gatherQsa256`; on NAX it rides `sushi_qsa_nax_precise` / `sushi_qsa_nax_packed`, and off-NAX (`q_len >= 4`,
  `gqa in 1..16`, `32 % ratio == 0`) it pairs `sushi_qsa_tile_union` with `sushi_attn_qsa256_tiled[_packed]` (`4q × gqa`,
  `NSG = ceil(4*gqa/8)`). Batched slots keep the dense mask up to the gather floor: (top-512 + 1) x 4 = 2052 keys
  where the NAX gather serves (`qsaPrefillGatherMinKv`), 8192 elsewhere; decode and verify floors are unchanged.
- **Verify gather kv floor is per KV SCHEME** (`qsaVerifyGatherMinKvFor`: dense 32768, quantized 16384).

## Small sparse groups at long context

A batched group is never split by the pad-waste cap when its longest BILLED length is at most `PAD_FREE_KV` (4096) and
its longest TRUE context is at least `PAD_FREE_MIN_CTX` (131072) (`groupKeepCount`, decode tick and `runMtpGroups`; the MTP
planner gate keeps the plain cap). Under the gather arm every long slot bills at the indexer budget (2052 rows), so a
short sub-agent beside a long session read as a 2x pad and sent a slot through a whole serial forward every tick. Below
131072 tokens that serial forward is cheap and the plain cap still splits. The group runs the batched path that
already ships, so its output differs from the serial one only by the documented batched-versus-solo Qwen tolerance.
This floor now serves the grouped MTP verify and a streamed load only: a resident plain decode batch pads nothing.

- Measured (this change on d3c65fc6, Sushi-2.6bpw, kv8, one ~134k-token session beside two ~200-token requests, 256
  tokens each, decode-only tok/s of the aggregate, `taskpolicy -a`, GPU lock held, boot-interleaved old/new arms): `--no-mtp
  --no-pld` 59 -> 97-99 (96.8-99.4 floor on, 59.1-62.1 off); default MTP on 65.1-66.0 -> 95.6-96.2.
  Engagement: the old arm logs `[batched] pad-waste cap: kept 0 of 2 slots (waste 1.97x, kv_len 32..2052)`, the new arm does not.

## Batched image and text streams

M-RoPE slots use the same batched QSA gather as text slots. Queries are rotated before attention, cached keys
already carry their positions, and batched RoPE offsets include each slot's M-RoPE delta. Keeping an image slot's
selected blocks avoids forcing the whole group onto a dense mask over the full KV cache. The scheduler bills
pad waste using the selected length whenever the gather for that query width is enabled; its existing switches
and KV floors still apply.

Ported from [mlx-serve #668](https://github.com/ddalcu/mlx-serve/pull/668). The regression test compares the same
batched attention inputs with and without M-RoPE metadata and requires identical output. The scheduler test
checks that a 300k/1k pair remains grouped under sparse billing. This does not change MTP-head batching's
separate M-RoPE guard.

## Selection semantics

- **The always-visible tail is PER QUERY** (tokens at/after `ratio·floor((p+1)/ratio)`), scores in f32 like the
  reference, `torch.topk` keeps the LOWER block index on exact-zero ties.
- QSA caps attended keys at top-512 blocks x 4 = 2048 per query: decode attention reads ~25 MB/token at kv8, under
  1% of the weights, which is why generic kv8 attention kernels never engage on this arch.

## Indexer

- The score sheet is ONE fused kernel (`HD in {128, 256}`): `sushi_qsa_score` on NAX (bit-identical to the stock tf32
  chain) and pure-SIMD `sushi_qsa_score_simd` off-NAX (`simdgroup_float8x8` FP32 MMA for `S >= 16` + warp arm for
  `S = 1..15`, exact bitwise BF16→FP32 unpack, `qsaScoreBankBytesPerToken == 0` on both NAX and non-NAX Apple GPUs).
- The prefill gather rides NAX cooperative tensors on its own predicate (`qsaNaxEligible`: G17 + macOS 26.3 + bf16 +
  hd 256 + gqa 12 + q_len ≥ 16; bar = per-element error vs float64 no worse than stock,
  `tests/qsa_nax_precision.py`, never bytes). The packed NAX variant joins the NAX probe.
- The dense NAX gather is oMLX's occupancy-tuned kernel (mlx-serve #636): one (query, KV head) per threadgroup, the
  12 grouped heads as rows of a 16-row tile, no K/V staging, P as fp16 hi+lo, reading `blocks_shape[2]` dynamically
  for any valid `block_topk >= 1`; packed kv4/kv8 gathers keep the old kernel. `SUSHI_PROFILE_ATTN=1` logs synced
  indexer / projection / QSA / tail laps once per forward (`[qwen4-attn]`).
- One effective YaRN mscale on every indexer arm; the indexer ropes with the SAME M-RoPE table as attention.
- The pooled block keys are ONE kernel (`sushi_qsa_pool_rope`, from mlx-serve #556): block mean, key norm and
  partial RoPE, bit-identical to the MLX chain. It serves text turns, bf16, `128 | 256`-wide keys and ratios up to 8; M-RoPE
  turns and other shapes keep the chain. No env lever; A/B'd in one process on the forward meter
  ([perf-baselines](qwen4-perf.md#qsa-pool-rope)). The indexer Q path likewise fuses `slice + RMSNorm + transpose + partial RoPE + YaRN mscale`
  in `sushi_qsa_idx_q_norm_rope` for both `HD = 128` (`qwen4_exp`) and `HD = 256` (`qwen4_moe`).

## Indexer history

- Cooler can append BF16 keys for two to eight slots in one dispatch per bank. Pooling reads the old ring first,
  then each lane shifts its own four columns before appending. The same pipeline writes both dense KV heads.
  Shared snapshots, growth, unsupported layouts and larger groups use the existing append paths.

- ONE copy per (slot ∪ entry); the newest snap holds the history's own rows at commit (`commitQsaHistoryToLatest`: a view of the
  live buffer only where it holds no more blocks than the snap keeps, else a cut copy; `handoffQsaHistoryToLatest` views
  it while capacity slack stays within `QSA_HANDOFF_MAX_SLACK_ROWS` and copies past that; synchronous prefill
  write-through uses `lendQsaHistoryToLatest`, which borrows a zero-copy slice view unconditionally and drops it before
  returning); none
  after restore = MISS; the f32 score bank is billed; raw keys are a 32-row ring billed once per slot
  (`qsaRingBytes`), held at those rows from a fresh layer's first append (`qsaInstallRing`), never grown by the cache's
  256-row step.
- Per-request state outside conv/ssm rides `SSMCacheEntry.aux_state` + `ple_prev`, freed only through
  `ssmFreeQsaState`. Never hand a null `mlx_array` to the spec tensor-map insert (a pooled-only head arrives with
  `aux_state.ctx == null`). `applyQsaHistoryAt`, `qsaResliceToKeep`, `qsaInstallRing`, and `qsaAppendPooled` keep
  `qsa_key_rows` / `qsa_pooled_blocks` synced with the published view (zeroing them when truncated to null or on slice
  failure), and `qsaBatchedAttn` only deinits the initialized prefix of its `DenseKVView` slice on error.
- A cache keyed on a POINTER is invalidated by an ATOMIC MARK (`markQsaPooledRopeStale`), never an off-thread free.
- The MTP head reserves its own QSA history inside `qwen4_drafter.Cache.reserve` relative to `mtp_position_base`;
  `PrefillJob.init` reserves only `ctx.ssm_entries`, so a non-MTP slot never clobbers another slot's active head, and
  `qwen4MtpStateNew` builds a fresh `SSMCacheEntry` carrying only `qsa_ratio` so a new slot never inherits the active
  slot's `qsa_reserve_rows` or `qsa_end_rows`.

## Admission and load-time bills

- **Sushi Cooler (default for STQ packs and the BF16 checkpoint, `bills.ledgerArch == true`)**:
  - **Static ledger & context**: `static_bill.seal` (`src/static_bill.zig:178-190`) solves served context on the closed-form
    ledger (`qwen4_bill.ledgerTerms`); `resolvedContextForLoad` reads `l.context` (`src/bills.zig:2501`), and
    `prefixCacheMemForLoad` returns `requested` (`src/bills.zig:2339-2342`).
  - **Load-fixed chunking**: prefill width is fixed once at load (`model_load/cooler_lifecycle.zig:92` sets `static_prefill_chunk`,
    returned directly by `bills.requestPrefillPick` at `src/bills.zig:3703`, bypassing `chooseRequestPrefillChunk` and
    `adaptivePrefillWidth`).
  - **Upfront KV & admission**: `prefill_plan.reservedPrefillTokens` (`src/prefill_plan.zig:411-413`) reserves
    `KVCache.requestEnd` up front at **all** prompt lengths (`KVCache.reservedTokens` past 32k is MLX-only), and
    `scheduler.zig:4403` admits via `static_bill.admitProtecting` (`bills.prefillFitsNow` at `src/bills.zig:4239` returns
    `true` when `static_ledger != null`, bypassing `evictLruToAdmit` at `scheduler.zig:4756`).
- **Legacy MLX (`--qwen-mlx-engine` / `qwen_cooler: false`, cut in Sushi 2.0, and non-STQ affine packs)**:
  - Past 32k a request RESERVES its KV capacity up front (`KVCache.reservedTokens`).
  - A long prefill EVICTS the hot cache to be admitted on the INFERENCE thread (`evictLruToAdmit`, credits only
    PROVABLY reclaimable bytes, refuses by NAME `PrefillDoesNotFit` → 400, defers a warm prompt to the `WarmPrefix`
    bill); ONE `[admission]` line.
  - The prefill width is per-REQUEST and re-chosen per CHUNK (`chooseRequestPrefillChunk`, `adaptivePrefillWidth`).
  - The select sheet is billed at the score-sheet budget's cells where that budget bounds its rows (`qsaBilledSheetCells`):
    the forward's rows x blocks falls as the history grows past a row of the budget, which a bill may never do.
  - **Load-time bills** run in the load, on the inference thread (the preflight before `Scheduler.init` returns): KV width
    from `configuredKvQuantFor(config)`, context from `resolvedContextForLoad` with the CONSTANT
    `CTX_SIZING_CACHE_RESERVE`, and the hot-cache clamp reserves the ladder FLOOR.
- **Shared KV & stream rates**: a KV bill is per CACHING LAYER (`kvBytesPerToken` via `attnCacheLayerCount`);
  `prefillStreamBytesPerToken` adds the arch's own streams (GDN chunk-wide q/k/v, MoE `top_k` replication); the
  chunk-independent part is a RUNTIME floor.
- The general admission and memory rules: [engine-memory-admission](engine-memory-admission.md).
