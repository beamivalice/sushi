# Engine: QSA sparse attention and long context (`qwen4_exp` / `qwen4_moe`)

How Qwen4 attends past 2048 tokens: the QSA indexer, block selection, gather/split-K arms per query width, indexer
history, and long-context admission and bills. Every mechanism here is gated by `ModelConfig.longCtxGated()`. Read this
before touching `src/qwen4/qwen4_qsa*.zig`, `src/attn_kernels.zig`, or `src/nax_gate.zig`.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [qwen4-arch](qwen4-arch.md),
[engine-kv-cache](engine-kv-cache.md), [engine-memory-admission](engine-memory-admission.md),
[engine-mtp](engine-mtp.md), [qwen4-perf](qwen4-perf.md#qsa).

## Attention arms by query width

- **QSA gathers selected blocks, never a dense `[S, kv]` mask** on a packed cache.
- **Selection**: exact radix-select `sushi_qsa_select` on both arms, split across `QSA_SELECT_SPLIT_G = 16`
  threadgroups at decode/verify widths (`rows <= QSA_SELECT_SPLIT_MAX_ROWS = 15`, `nb >= QSA_SELECT_SPLIT_MIN_NB = 24576`).
  On Sushi Cooler, `makeSelectAhead` compiles every threadgroup/radix width and split variant before the seal so
  arbitrary chunk remainders compile zero late pipelines.
- **Decode & verify (`rows 1..15`)**: fused split-K `qsaSparseAttn` on both dense and packed caches
  (`qsaAlignedSparseAttn`). When declined, decode falls back to `qsaDecodeGatherAttn` and rows `2..15` to union gather
  `qsaVerifyGatherAttn`.
- **Packed caches (`kv8`/`kv6`/`kv4`) never take the dense-mask arm and never rebuild whole per layer**
  (`qsaSparseAttnServes`): split-K serves up to `QSA_ATTN_PACKED_MAX_S = 40` rows; past 40 rows, `gatherQsa256Packed`
  gathers packed rows in place while each cache row is staged at most `QSA_PACKED_GATHER_MAX_REUSE = 4` times
  (`qsaPackedGatherServes`), otherwise gathers over one dense rebuild (on non-NAX at `S = 4096`, `kv = 4k..32k`, one
  rebuild + dense tiled gather beats per-tile TG dequant by 22–55 ms/chunk because each cached row is staged ~137×,
  while `sushi_attn_qsa256_tiled_packed` engages automatically on low-reuse tails and past 64k). `kvDequantScratchBytes`
  bills `qsaDenseRebuildRows` (`max(span, min(reuse_term, QSA_DENSE_REBUILD_MAX_KV))` with `QSA_DENSE_REBUILD_MAX_KV = 65,536`,
  or `null` when packed arms are disabled).
- **Prefill (`gatherQsa256`)**: on NAX rides `sushi_qsa_nax_precise` / `sushi_qsa_nax_packed`; off-NAX (`q_len >= 4`,
  `gqa in 1..16`, `32 % ratio == 0`) pairs `sushi_qsa_tile_union` with `sushi_attn_qsa256_tiled[_packed]` (`4q × gqa`,
  `NSG = ceil(4 * gqa / 8)`). SSD KV-offload loads (`src/qwen4/qwen4_offload.zig`) use the slab-backed per-row gather
  (`sushi_qsa_nax[_packed]_slab` on NAX, `sushi_attn_qsa256[_packed]_slab` off-NAX). Batched slots keep the dense mask
  up to the gather floor: `(top-512 + 1) × 4 = 2052` keys where NAX gather serves (`qsaPrefillGatherMinKv`), `8192`
  elsewhere.
- **Verify gather KV floor is per KV scheme** (`qsaVerifyGatherMinKvFor`): dense `32768`, quantized `16384`.

<a id="small-sparse-groups-at-long-context"></a>
## Small sparse groups at long context

A batched group is never split by the pad-waste cap when its longest billed length is at most `PAD_FREE_KV = 4096` and
its longest true context is at least `PAD_FREE_MIN_CTX = 131072` (`sched_policy.groupKeepCount`, called from
`slot_admission.zig` and `mtp_tick.zig`). Under the gather arm, long slots bill at the indexer budget (2052 rows), so a
short request beside a long session otherwise looked like a ~2× pad waste and forced a solo forward. This floor serves
grouped MTP verify and streamed loads; resident plain decode batches pad nothing.

- Measured (Sushi-2.6bpw, kv8, one ~134k session beside two ~200-token requests, aggregate decode tok/s): `--no-mtp
  --no-pld` 59–62 → 97–99 tok/s; default MTP 65–66 → 96 tok/s.

## Batched image and text streams

M-RoPE slots share the batched QSA gather with text slots: queries rotate before attention, cached keys carry their
positions, and batched RoPE offsets include each slot's M-RoPE delta. Keeping an image slot's selected blocks avoids
forcing the group onto a dense mask over full KV. The scheduler bills pad waste by selected length whenever the gather
is enabled for that query width (MTP-head batching retains its separate M-RoPE guard).

## Selection semantics

- The always-visible tail is per query (tokens at/after `ratio · floor((p + 1) / ratio)`), scored in f32 like the
  reference; ties on exact-zero scores keep the lower block index.
- QSA caps attended keys at `top-512 blocks × 4 = 2048` per query (~25 MB/token at kv8, under 1% of weights), so
  generic kv8 attention kernels never engage on this arch.

## Indexer

- **Score sheet**: one fused kernel (`HD in {128, 256}`): `sushi_qsa_score` on NAX (bit-identical to the stock TF32
  chain) and pure-SIMD `sushi_qsa_score_simd` off-NAX (`simdgroup_float8x8` FP32 MMA for `S >= 16`, warp arm for
  `S = 1..15`, exact bitwise BF16→FP32 unpack). `ModelConfig.qsaScoreBankBytesPerToken` returns `0` whenever fused
  scoring is eligible (`arch_config.scoreFusedFor`), and bills `n_cache_layers * indexer_head_dim * 4 / compress_ratio`
  on fallback/composed shapes.
- **NAX prefill gather**: gated by `qsaNaxEligible` (G17 + macOS 26.3 + BF16 + `hd 256` + `gqa 12` + `q_len >= 16`;
  accuracy bar vs f64 pinned by `tests/qsa_nax_precision.py`). Dense NAX gather (`sushi_qsa_nax_precise`) runs one
  `(query, KV head)` per threadgroup, 12 grouped heads in a 16-row tile, P as fp16 hi+lo, reading `blocks_shape[2]`
  dynamically. `SUSHI_PROFILE_ATTN=1` logs synced indexer/projection/QSA/tail timings (`[qwen4-attn]`).
- **RoPE & pooling**: one effective YaRN mscale across every indexer arm, sharing attention's M-RoPE table. Pooled
  block keys run in `sushi_qsa_pool_rope` (block mean, key norm, partial RoPE for text BF16 `HD in {128, 256}`,
  `ratio <= 8`; M-RoPE and other shapes compose; [qwen4-perf](qwen4-perf.md#qsa-pool-rope)). Indexer Q fuses
  `slice + RMSNorm + transpose + partial RoPE + YaRN mscale` in `sushi_qsa_idx_q_norm_rope` for `HD = 128`
  (`qwen4_exp`) and `HD = 256` (`qwen4_moe`).

## Indexer history

- **Batched append**: Cooler appends BF16 keys for 2..8 slots in one dispatch per bank (pooling reads the old ring
  first, then each lane shifts its four columns and writes both dense KV heads); shared snapshots, growth, unsupported
  layouts, and wider groups take the existing paths.
- **Snapshot ownership & rings**: one copy per `(slot ∪ entry)`. `commitQsaHistoryToLatest` views the live buffer only
  when it holds no excess blocks (else cuts a copy); `handoffQsaHistoryToLatest` views within
  `QSA_HANDOFF_MAX_SLACK_ROWS`; synchronous prefill write-through borrows zero-copy via `lendQsaHistoryToLatest`.
  Missing history after restore is a cache miss. Raw keys live in a 32-row ring billed once per slot (`qsaRingBytes`,
  `qsaInstallRing`), never grown by the 256-row cache step.
- **State invariants**: per-request state outside conv/SSM rides `SSMCacheEntry.aux_state` + `ple_prev`, freed only via
  `ssmFreeQsaState`. Never pass a null `mlx_array` to the spec tensor map (`aux_state.ctx == null` on pooled-only
  heads). `applyQsaHistoryAt`, `qsaResliceToKeep`, `qsaInstallRing`, and `qsaAppendPooled` keep `qsa_key_rows` /
  `qsa_pooled_blocks` synced with the published view. Pointer-keyed caches invalidate atomically
  (`markQsaPooledRopeStale`), never by off-thread free.
- **MTP head isolation**: the MTP head reserves its own QSA history inside `qwen4_drafter.Cache.reserve` relative to
  `mtp_position_base`; `PrefillJob.init` reserves only `ctx.ssm_entries`, and `qwen4MtpStateNew` creates a fresh
  `SSMCacheEntry` carrying only `qsa_ratio`.

<a id="admission-and-load-time-bills"></a>
## Admission and load-time bills

- **Sushi Cooler (default for STQ/EXL3 packs and BF16, `ledgerArch == true` in `src/billing/ledger_plan.zig`)**:
  - **Static ledger & context**: `static_bill.seal` (`src/billing/static_bill.zig`) solves served context on the
    closed-form ledger (`qwen4_bill.ledgerTerms`); `resolvedContextForLoad` (`src/billing/policy.zig`) reads
    `l.context`, and `prefixCacheMemForLoad` (`src/billing/root.zig`) returns `requested`.
  - **Load-fixed chunking**: prefill width is fixed once at load (`model_load/cooler_lifecycle.zig` sets
    `static_prefill_chunk`, returned directly by `requestPrefillPick` in `src/billing/legacy_mlx.zig`, bypassing
    per-request chunkers).
  - **Upfront KV & admission**: `prefill_plan.reservedPrefillTokens` (`src/prefill_plan.zig`) reserves
    `KVCache.requestEnd` up front at all prompt lengths, and `scheduler.zig` admits via `static_bill.admitProtecting`
    (`prefillFitsNow` in `src/billing/root.zig` returns `true` when `static_ledger != null`).
- **Legacy MLX (`--qwen-mlx-engine` / `qwen_cooler: false`, removed in Sushi 2.0, and affine/MXFP4 packs)**:
  - Reserves KV up front past 32k (`KVCache.reservedTokens`), evicts hot cache on the inference thread
    (`evictLruToAdmit`, refusing by `PrefillDoesNotFit` → 400), and picks chunk width per request/chunk
    (`chooseRequestPrefillChunk`, `adaptivePrefillWidth`).
  - Select sheet is billed at the score-sheet budget's cells (`qsaBilledSheetCells`), with selection priced from `indexer_budget / compress_ratio` (`qsaPrefillTransientBytesFor` / `qsaPrefillTransientBytesEngineFor`); load-time bills run on the
    inference thread before `Scheduler.init` returns (`CTX_SIZING_CACHE_RESERVE`, hot-cache ladder floor).
- **Shared KV & stream rates**: KV bills per caching layer (`kvBytesPerToken` via `attnCacheLayerCount`);
  `prefillStreamBytesPerToken` adds GDN chunk-wide q/k/v and MoE `top_k` replication; the chunk-independent portion is
  a runtime floor. General rules: [engine-memory-admission](engine-memory-admission.md).
