# DeepSeek-V4.1-Flash (`deepseek_v41`)

The fourth served architecture: the release's own checkpoint (FP8 trunk, FP4 routed experts, Engram tables), or an STQ
pack of it, served with the experts streamed from SSD. What it loads, how it is billed, what is proven against the reference and
what is not.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [engine-expert-streaming](engine-expert-streaming.md),
[engine-memory-admission](engine-memory-admission.md), [quality-kld](quality-kld.md).

## Scope

- It serves `deepseek_v41` from the ORIGINAL checkpoint (`config.json`, `model-*.safetensors`, the index). Text in,
  text out; a fully resident Cooler load joins up to `maxJoinedRows` (16 on NAX, 8 on SIMD) requests as rows of one
  decode forward, and a multi-request streamed Cooler load (`--max-concurrent > 1`) whose expert cache holds working-set
  headroom (`arch/sched.streamedRowsCap`) joins up to `streamedRowsCap` requests while preserving cross-tick expert
  cache reuse; single-request streamed loads (`--max-concurrent 1`), tighter streamed budgets, and MLX opt-out loads
  serve one request at a time
  (`ownsModuleDecodeState`, [below](#prefix-cache)). Joined decode shares batched hyper-connections, projections,
  Engram gathers (inline `RowCache.tryReadCached` fast path when hot), fused per-row RoPE + KV-ring updates
  (`ropeKvRingInPlace`), deferred logit evaluation (`forwardRowsDeferred`), and overlapped `route_spec` + partial redo
  + lookahead prefetch up to `DECODE_ROWS_MAX` (16) rows (`passLayerRows`).
- Joined MLA accepts up to 64 verify rows in one output. Each unpacked NAX MS4 split and merge handles up to
  four slots and 32 rows. Eight slots of eight rows use two dispatch pairs with separate FP32 partials.
  A lone tail slot and incompatible chunks use per-slot spans. The scheduler sets admission separately.
- Off, by name: `--kv-quant` (the state is the activation dtype;
  `kvCacheFor` answers dense; a launch `--kv-quant`, `--qwen-gdn 16` or `--mtp-head-kv-quant` refuses the load, a settings `kv_quant` is ignored with one line). The prefix cache reuses a prompt's prefix ([below](#prefix-cache)). Speculative decoding is DSpark
  ([below](#dspark)), the checkpoint's own drafter, on by default like every served MTP head; `--no-mtp` turns it off.
- Every pack's forwards, STQ or the release's own FP8 trunk and MXFP4 experts, run on the engine of our own (shipped
  as Sushi Cooler) on all GPUs, using SIMD arms where there are no matrix units, and on legacy MLX only when the user opts out
  with `--ds41-mlx-engine` or the model's `ds41_cooler: false` (flag, then file, then on; legacy opt-out removed in Sushi 2.0);
  the load line says which and why ([engine-own-forward](engine-own-forward.md#where-it-serves)). Side selection is decided in `cooler_side.sideOf` / `sideFor`
  (`.mlx_by_flag`, `.mlx_by_setting`). The
  no-matrix-unit path is proven on an M5 dispatching as an M1 Max (`tests/dsv41/test_g13_rehearsal.sh`); no real
  M1 to M4 run (thread grants, speed, host CPU) is recorded yet.
- Routed experts always stream on smaller boxes: 289 GB of FP4 against a 128 GB box. `--memory-budget-gb` (total unified RAM budget, or `memory_budget_gb` in `model-settings.json`; `--ssd-budget-gb` is deprecated and removed in 2.0) sets the cap, with auto-selected defaults on `48`, `64`, `96`, `128`, `192`, `256`, and `512 GB` Macs (`streaming_budget.RamTier`; only unlisted RAM sizes require an explicit budget, failing with `budget_required_message`).
- Thinking: `low` 50, `medium` 62, `high` 75, `xhigh` 87, `max` 100 on the encoder's 1-100 effort scale (its own
  words are low/high/max; medium and xhigh reach it as numbers), default `high`; the DeepSeek effort table
  (`effort:deepseek_v41`, [server-http-apis](server-http-apis.md#effort-tables)) can send any 1-100 value, cap or refuse each word; a request that names no thinking or effort thinks, at `high` (`ModelConfig.defaultEnableThinking`; an explicit field wins, `enable_thinking: false` or effort `off` is a `chat` render). The template is [src/fixtures/dsv41_chat_template.jinja](../src/fixtures/dsv41_chat_template.jinja),
  pinned byte for byte to the release's `encoding/encoding.py` ([below](#oracle)).
- Tool calls: DSML with V4.1's leading-space tag names (`<｜DSML｜ invoke name=…>`); the parser takes both spellings.
- Tool results: inside one user turn (consecutive user and tool messages) the encoder writes the results in the order
  of the calls the assistant made, whatever order the client sent them, an unknown id first. The server orders the
  messages themselves as they are read (`dsv41_chat.orderMessages`, through `chat.orderMessages` on all three APIs), so
  a result's image keeps its place too. A call with no arguments is an invoke with one empty line.
- Standing reminder: a `latest_reminder` turn renders as `<｜latest_reminder｜>` behind the turn's `<｜Assistant｜><think>`
  header, so in thinking mode the reminder stands INSIDE the thought the model generates from; its text is never a
  turn of its own and never advances `last_user_index` (`find_last_user_index`, `encoding.py`). The server therefore
  reads an unclosed opener as open reasoning however far back it sits (`promptOpensThink` walks back to the last
  opener, closer, or turn/task boundary, not a fixed window), and a reminder turn that carries a quick instruction is
  answered by that instruction: its task token is the turn's tail, so the block the reminder sits inside is cut.
- Quick instructions: a message's `task` (`action`, `query`, `authority`, `domain`, `title`, `read_url`) replaces the
  assistant turn with the instruction's own token, and only this arch's chat face declares them (`arch_chat.taskNames`;
  every other arch refuses the field by name, `ChatTaskUnsupported`). `action` is the one that keeps the
  `<｜Assistant｜><think>` header and drops the thought; the other five write the token alone with no header and no
  reasoning. A task closes the merged turn, so it absorbs tool results but no further user turn, and a tool result
  renders the task its user turn carries. Pinned to `encoding/encoding.py` by
  `tests/dsv41/dump_dsv41_template_cases.py` ([server-http-apis](server-http-apis.md) for the request side).

## Checkpoint geometry

| Part | Shape |
|---|---|
| Trunk | 40 layers, hidden 5120, vocab 129280, `max_position_embeddings` 1,048,576 |
| Attention | 64 heads, ONE KV head, `head_dim` 512, rope 64 (YaRN ×16 over 65536 for the compressed layers), q LoRA 1280, grouped output LoRA 1024 × 8 groups, per-head sink, window 128 |
| Compression | `compress_ratios` per layer: 0 (window only), 2 (layers 2–19), 1 (layers 20–39). KV sources 2, 8, 14, 20 write the compressed rows every compressed layer below the next source reads; index sources 2, 8, 14, 20, 24, 28, 32, 36 pick the top-512 rows; owners (a layer that is both) keep index keys. Layer 20 is the candidate source (2048 blocks of 8) |
| FFN | every layer MoE: 384 routed experts, top-6, width 2304, one shared expert; `sqrtsoftplus` scores, the f32 bias picks only, normalized, ×1.5; gate clamp 10 |
| Hyper-connections | 4 streams, 20 Sinkhorn iterations, `hc_eps` 1e-6; two collapses and expansions per layer |
| Engram | layers 1 and 14: 384M rows × 256 FP8 each (~100 GB per table), 8 heads, 4-grams over a 99092-entry compressed vocabulary, hashed with numpy-seeded multipliers and primes |
| Loaded by default, skippable | the vision tower (`vision.*`, `aligner.*`, `image_*`, bf16 on disk, 0.97 GB; held as affine 8-bit, 0.50 GB) and each layer's `bias_vl`, unless `--no-vision` ([image input](#image-input)); the 3 DSpark stages (`mtp.*`) only without `--no-mtp` |

Storage in the checkpoint: trunk linears `F8_E4M3` with `F8_E8M0` scales on 32×32 blocks; routed experts `I8` holding
two e2m1 nibbles (low first) with `F8_E8M0` scales per 32 columns; `embed`, `head`, gate bf16; hyper-connection
mixes, sinks and the gate bias f32. Each backbone layer sits in its own shard (~7.4 GB, of which ~170 MB is trunk).

## What loads

- **Resident trunk** (`src/dsv41/dsv41_source.zig`, ONE decision in `model.loadWeightsForConfig`): every tensor but the experts,
  the Engram rows, the MTP/DSpark tensors and (under `--no-vision`) the vision/aligner/image tensors and `bias_vl`, read by name from the shard headers. FP8
  linears become MLX `mxfp8`: the u8 codes viewed as u32 and each 32-row scale row repeated down its 32 rows. FP4 experts
  are MLX `mxfp4` exactly (the int8 viewed as u32, low nibble first; proven bit for bit against a numpy decode of a real
  expert). The head is widened to f32; a dense embedding stays bf16. An affine embedding (an STQ pack's 4-bit g64 triple, `embed.weight/scales/biases`) loads with the trunk, [resident](#embed-resident).
<a id="embed-resident"></a>
- **Token embedding, resident**: a pack's affine triple (`embed.weight` u32, `embed.scales`, `embed.biases`; 0.37 GB on the
  STQ pack) is loaded and billed with the trunk like a dense table, and `Embed.rows` gathers and dequantizes the rows of
  its ids on the GPU, so the ids may be an array still being computed (`extendLazy`). The rows equal the ones the table
  read by row from the shard gave (`dsv41 embed: a row gathered on the GPU ...`, host and lazy ids, bf16/f16/f32
  scales). The cache gives back the 0.37 GB the SSD read had freed (at most one slot a layer). The DSpark draft embeds
  `[t1, noise_id...]` through the same table; MTP stages, the head and the vision tower never touch it.
- **Routed experts** (`src/dsv41/dsv41_stream.zig`): the shared expert cache reads each layer's picked experts from the shards
  into slabs (layout `mxfp4_w123`, `layers.L.ffn.experts.E.w1|w3|w2.{weight,scale}`; w1 gate, w3 up, w2 down) and the
  layer gathers them as `mxfp4`. The slab path gives the resident path's logits bit for bit on a tiny pack, with a cache
  that holds every expert and one that does not.
- **Engram tables** (the shared `src/engram_store.zig` + `src/engram.zig`: hash, table reader, row cache, read-ahead; DeepSeek's table names and
  token map in `src/dsv41/dsv41_engram.zig`): the weights stay on disk. An uncached miss `pread`s its rows from the shard that holds the
  table via `engram_store.openUncachedFd` (`F_NOCACHE=1`, `F_RDAHEAD=0`) and dequantizes them
  as `mxfp8`. A row cache per table (`RowCache`, 8-way set-associative, least recent out; `EMPTY = maxInt(u32)` is never matched or inserted) defaults to [1M rows with disk scales, about 0.57 GB across both tables](dsv41-memory.md#engram-host-ram). On 1M
  tokens of documents in turn it serves 31% of reads at 64k rows, 42% at 1M and 47% at 4M
  (`SUSHI_DSV41_ENGRAM_REUSE=<tokens>` replays a u32 token file). Every pass, decode included, reads its rows on a persistent `ReadPool` worker (`Prefetch.startWithPool`, which validates non-empty tables/span/id length and wakes waiters under `item_mu` on stop or pool shutdown so `Prefetch.take` never hangs or crosses layer boundaries) from
  `beginPass` (`prefetchEngram`): a decode token's layer-1 rows hide behind layer 0, its layer-14 rows behind layers 0-13. `Prefetch.take` waits in 5 s slow-read diagnostic heartbeat slices (`[engram] slow read: layer=… offset=… len=…`) up to a 30 s deadline (`error.EngramReadTimeout`); on timeout (in `take` or `finish`), `ReadPool` quarantines and detaches its ref-counted `PoolCore`, swaps in a fresh core for subsequent passes, and stops the detached worker from touching `Table`, `RowCache`, or `fd` if the kernel-blocked `pread` later returns. A batch reads each
  distinct row id once and copies it to every place it sits (`Table.read`). A prefill chunk's pass is told the prompt tokens after it
  (`ForwardCtx.ahead_ids`) and reads the next chunk's rows while it runs (`aheadEngram`, one chunk of host rows, ~13 KB a token, unbilled);
  the next pass takes them when its row ids are the same, else reads its own. A read takes up to `maxParThreads()` (default 64) threads
  (`readPartsFor`): on the release table a cold batch of random rows reads 29% sooner at 64 threads than at 16 and no sooner past that
  (3,072 rows 17.2 to 12.3 ms, 49,152 rows 254 to 180 ms; `2877a95e`, the read pattern replayed on the layer-1 table, arms interleaved).
  At creation, `RowCache` writes one byte per OS page of its budgeted weight and scale buffers so cold fills avoid first-touch faults.
  On Darwin, uncached batches of at least 4,096 distinct misses (`WIDE_READ_ROWS`) start at the configured reader cap.
  Page-cached `pread` starts with up to 4 readers and widens to `readPartsFor` at the first physical read (`readWide`). 172,203 cached prose rows took 167 ms and 0.67 CPU s on
  4 threads against 605 ms and 17.8 CPU s on 64, while 4.66 GB cold took 5.54 s on 4 against 1.55 s on 64. The n-gram hash and the compressed-vocabulary map
  are the reference's (`engram.py`); the map ships embedded (`src/dsv41/fixtures/dsv41_engram_token_map.bin`) and a pack's own
  `engram_token_map.json` outranks it. `tests/dsv41/dump_dsv41_token_map.py --check` re-derives it from `tokenizer.json`.
- **Forward & module split** (`src/dsv41/dsv41_model.zig` over strict acyclic modules, locked by `scripts/lint/arch_model_leaf_import.zig` with zero facade re-exports):
  - Tier 0 leaf: `src/dsv41/dsv41_weights.zig` (weights, `Lin`/MXFP8/`Stq`/`Embed`/`Bank`, HC helpers, async eval, loaders, memory audit).
  - Tier 1 disjoint leaves: `src/dsv41/dsv41_mla.zig` (MLA attention, streamed/packed/NAX indexer, candidate blocks, DSpark attention, vocab gather) and `src/dsv41/dsv41_moe.zig` (router, routed/STQ/shared experts, speculative settle, async pipeline drain, Engram write).
  - Tier 2 coordinator: `src/dsv41/dsv41_model.zig` (`Model`/`Request` lifecycle, seats/lending, single-pass `beginPass`/`passLayer`/`finishPass` and thin `init`/`extend`/`dsparkCalibrate`).
  - Tier 3a disjoint orchestrators: `src/dsv41/dsv41_forward.zig` (joined rows `extendRows`, lazy decode `extendLazy`, CED `extendState`, DSpark draft/verify) and `src/dsv41/dsv41_snapshot.zig` (`captureState`, `restoreState`/`restoreBegin`, `rollbackState`, `captureLiveShared`).
  - Tier 3b warmup orchestrator: `src/dsv41/dsv41_warm.zig` (`warmKernels`, `warmOwn*`, `warmLentRoutes`, `warmBudget`; owns `dsv41_borrow` + `dsv41_plan` warm wiring).
  - Unit & fixture tests: `src/dsv41/dsv41_model_test.zig` (rooted in `src/dsv41/arch_tests.zig`).
  - bf16 activations, f32 where the reference is f32 (head, compressor, hyper-connection
    mixes, attention scores and sink, router). Prefill runs in spans of 256 rows; the window is a ring, the compressed and
    index rows are made at the request's last row before its first chunk (`dsv41_model.bindRequest`; a store no request bound grows by a sixteenth, `rows_grow_div`); decode is the one-row case of the same code.
- **Indexer top-k, streamed** (`indexStream`): a wide span (more than 16 rows) with more index keys than one tile
  (`index_stream_tile`, 32768) scores one tile of keys at a time with the matrix kernel (unpacking only that tile) and folds
  each tile's top-k into a running top-k, so no `[rows, keys]` scores exist. The candidate source folds its block maxima
  the same way into its mask, and later layers mask each tile with theirs. The picks are the whole row's, order and ties
  included: the running ids precede the tile's, so the merged row's ties go to the lower id as `sushi_topk` does. A
  tile scores the bits of the whole list's columns (`indexScoresTile` takes the tile's key offset, a multiple of the
  kernel's key tile; the non-NAX `sushi_index_tile` path scores 8 query rows per 256-thread threadgroup across two
  padded `KT / 2` key sub-tiles with register-only head reduction). A decode-width block (up to 16 rows) scores the
  packed index keys directly (`indexScoresPacked`), with no unpacked copy. A trace run keeps the whole scores.
- **Decode indexer cost, by context** (`sushi-ubench run dsv41.index_decode`): the
  score pass is one thread a key and linear in keys AND rows (the FMAs and threadgroup loads of q, not the key reads, bound
  it); the top-k is one threadgroup a row. A plain step at 209k tokens cost ~4 ms more than at 5k (serial `--no-mtp`, 46079949:
  40.0 against 47.8 tok/s), nearly all of it the eight index sources. A decode block's later index sources (layers 24-36)
  score only the candidate source's picked blocks (`indexScoresGather` over the block ids `candidateBlockIds` hands down,
  then `candidateKeys` maps the picks back): the picks are the masked whole scan's, ties included, while the blocks hold
  more reachable keys than a query keeps (05779ced: 42.0 tok/s at 209k, 47.6 at 4.7k, the same 600 greedy tokens).
  The packed and gathered score kernels read q four channels a load (each head adds the channels in the same order):
  262144 keys, 1 row 0.74 to 0.44 ms, 4 rows 2.35 to 1.27 ms per eval (about 0.2 ms of each is the eval floor); live serial b349f67e 42.8 tok/s at 209k, 47.8 at 4.7k, the same 600
  greedy tokens (one boot, GPU lock, QUIET, fans max, die 49 C, taskpolicy -a). Ruled out
  on the ubench: a 512-thread score threadgroup and a replicated top-k histogram (both unchanged).
- **Top-k threadgroup width** (`sparse_select.topk_tg`, `sparse_select.probeTopk` at load): 1024 threads, halved by
  powers of two (`32..1024`) where the GPU caps a kernel lower (`TOPK_BODY` runs 11+11+10 radix select with
  threadgroup candidate compaction, ~16.4 KiB static TG SRAM); the picks are width-independent (`dsv41 topk: the
  picks do not depend` test).
- **Decode top-k, split** (`topkIndicesSplit`, `topkSplits`): a decode block (up to 16 rows) of at least 131072 scores (262144 past
  one row) with k <= 512 splits each row over 8 chunks; each chunk's threadgroup selects its own top-k and one merge
  threadgroup selects over the chunks' picks, which are ascending in row index, so the indices, their order and the ties
  (lower index) are the one-threadgroup kernel's (`dsv41 topk split` test: random, 8-level tied and -inf rows, n to
  262144). `sushi-ubench run dsv41.topk`, per row of work with eight scans in one eval,
  best of 15, splits 1 to 8: n 262144 1 row 0.065 to 0.041 ms, 16 rows 0.186 to 0.149; n 524288 1 row 0.127 to 0.051
  (16 rows 0.413 to 0.279); n 131072 1 row 0.055 to 0.042, 4 and 16 rows a tie. n up to 65536 and the k = 2048 block maxima
  tie or lose a little at any split (the merge costs what the split saves); 32 splits lose everywhere. Output is
  bit-identical, so the gate is the unit test (47f5d3c1's timing run, 487ecb62's kernel; GPU lock, QUIET, fans max, die
  under 50 C, `taskpolicy -a`, server down). Eight chunks is the best count at every size that splits; 16 is 5-10% slower.
  The f32 matrix-tile decode index score kernel that the same run timed (20-30% slower than the scalar one) is ruled out.
- **Decode index scan on the matrix units** (`indexScoresPackedNax`, `indexScoresGatherNax`, `Model.index_nax`, `indexNaxProbe`
  at load; QAT on, 32 heads x 128, UE8M0 scales over 32): q and a packed key are, per group of 32 channels, a small integer
  times a power of two (|n| <= 12 for the doubled E2M1 code, <= 16 for q), so with each group scaled to its head's (q) or key's
  largest the 128-term dot is a sum of products n n' 2^-d that half operands with f32 accumulation hold exactly while the four
  groups span at most 9 binades (128 x 192 x 2^9 < 2^24); any summing order is then the scalar loop's dot, and the head sum keeps
  the scalar kernel's order (a power of two moved into the head weight leaves each product's value alone). A key past the span,
  a scale byte outside +-40 binades, or a q off the FP4 grid (the prep kernel flags the row) takes the scalar loop inside the
  kernel, so the scores are the scalar kernel's bits for every input. On the saved live scans (layers 2/8/14/20, 4k to 512k
  positions) the span peaks at 7 and every key stays on the matrix path. Served from 131072 keys on one row and from 2 rows
  (the extra q launch loses at 32768 keys on one row); the gather from 5 rows (ties at 4, loses at 1). `sushi-ubench run
  dsv41.index_decode`, db5920f3, GPU lock, QUIET, fans max, die 49 C, `taskpolicy -a`, 9 rounds, server down, us per scan,
  scalar to matrix: 131072 keys 1 row 290 to 218, 4 rows 767 to 369, 16 rows 2387 to 799; 524288 keys 1 row 737 to 410, 4 rows
  2422 to 859, 6 rows 3510 to 1187, 16 rows 9104 to 2653; 1048576 keys 1 row 1301 to 603, 4 rows 4631 to 1565, 6 rows 6849 to
  2148, 16 rows 17968 to 5048. Gather of 2048 blocks, scalar to matrix: 1 row 177 to 225 (loses), 6 rows 305 to 247, 16 rows
  500 to 294 (1M keys). The matrix units' f16 GEMM rate bounds it (about 21 TFLOPS of the ~33 an MLX GEMM reaches); the tiling
  (rows and simdgroups per threadgroup, steps per simdgroup) is flat. Live, STQ 1.75bpw code arm, contexts restored from
  a kept prefix cache, cooled under 50 C per rung, 1581-1620 MHz, median of 3, against f472204f: one-row decode 53.3, 51.1,
  49.5 to 53.1, 53.3, 52.2 tok/s at 128k, 256k, 512k; DSpark 77.6, 70.1, 69.1 to 79.2, 74.3, 76.9. Tests: `dsv41 index scores: the integer matrix kernel
  gives the packed scalar kernel's scores bit for bit` (spans 0-11, partials at the integer bound, a q off the grid, a 15-binade
  row, rows 1/4/6/16, the gather) and the saved scans (`DSV41_INDEX_SCANS`, all 20, against the live kernel's own scores).

- **Tile-major expert pools**: the streamed STQ pools hold each trellis projection per output tile pair
  (`layout.tileMajor`, [engine-exl3-experts](engine-exl3-experts.md#rate-groups)), filled through the bounce buffers and
  read by the decode GEMVs and the three prefill GEMM bodies with a new first tile and k stride; the pack on disk and every
  plane's bytes are unchanged. The chain is 1.6-3.3% faster than pack order, not the ~25% the no-trellis-loads ablation
  allowed: the scatter of the 96-192 B chunks was not the limit (`SUSHI_DSV41_REPACK_UBENCH=1`, a since-removed exl3 test meter, pack order
  against tile-major interleaved per round: 1 row 130.2 to 128.1 us at L2, 134.0 to 130.6 at L23, 4 rows 464 to 449 us at
  L23; GPU lock, QUIET, fans max, die 49 C, `taskpolicy -a`, e4c87be5). Live, ba4abafc, serial `--no-mtp` at 4.7k, the same
  600 greedy tokens: 48.3 tok/s against 47.9 (d57f8ea8, one boot each); the first request's first prefill chunk and
  last-token step ran 0.5 s and 0.7 s longer (595.6 against 700.9 tok/s; chunks 2 and 3 equal at 2508 and 1019 ms; not
  isolated, likely the new kernels' first compile); a cold prefill fill reads 6.9-8.8 GB/s against 7.5-9.3. Adaptive DSpark 61.0 against 62.5 with a
  different row mix (1.46 against 1.71 tokens a round), inside the boot-to-boot spread.
- **HC partials** from `hcStageFast` and `hcStageFastEx` use 25 five-float records per row. `hcSplitZ` uses packed
  loads for the four partials in every record because a row slice can start at any multiple of four bytes.
- **Hyper-connection folds** (a narrow block whose attention does not fold; the [fold stack](#fused-kernels) moves the split onto the attention launch): the FFN stage (`sushi_hc_stage_z`) splits the attention's mixes itself, one simdgroup in each
  threadgroup, so the attention side has no `sushi_hc_split` dispatch (a layer less; on e4c87be5 serial `--no-mtp` 47.9
  tok/s at 4.7k against 47.8, the same 600 greedy tokens: a tie that removes 40 dispatches; one boot, GPU lock, QUIET,
  fans max, die 48 C, taskpolicy -a). The FFN-side split and expand stay: the FFN output's `hcExpand` is the MLX op chain,
  whose f32 matmul is TF32-class (rms error 7.6e-4 against the f64 truth, the `_x` kernel's arithmetic 4.6e-8; 9% of bf16
  and every f32 element differ), so folding it into the next stage's decode kernel changes output bytes and needs the KLD
  gate. A wide block instead runs the chain's own arithmetic in one pass (`sushi_hc_expand`: operands truncated to 10
  mantissa bits, exact products, `(p0 + p1) + (p2 + p3)`, bit-identical), which is why it is not a KLD matter.
  Measured on c5fec957 plus this change (kernel bench, quiet box, AC, `taskpolicy -a`, 9 rounds): the expand of 2048 rows 3.4 ms to 0.6, the
  FFN stage (expand + mix + norm) 5.1 to 2.2; at 512 rows 2.1 to 0.4 and 1.7 to 0.7. End to end, resident 32K stage profile
  (`--drop-expert 128 --ssd-budget-gb 94`, one boot each, A c5fec957, B the same plus this change, GPU lock, QUIET, fans
  max): the 2048 chunk ending at 30,720 ran `hc_ffn` 132.7 + 10.4 (encoder + decoder) to 50.1 + 6.6 ms and `expand` 95.2 + 8.6
  to 12.4 + 4.2, total 2,000.6 to 1,854.2 ms; the 32,768-token prefill 1,015.6 to 1,107.7 tok/s. What is left of the stage
  (mix and norm, 1.6 ms of the 2.2 per layer) keeps its reduction order, so it is not fused further.
  The wide mix (`sushi_hc_mix`, 1.5 of that stage's 1.7 ms at 2048 rows, the rest norm 0.2 and split 0.1) took the
  largest share of the stage, and its tile, not a fold, was the lever: every (row, mix) dot keeps its order whatever tile
  runs it, so the tile (`hc_mix_tile`) moves only time. Quiet and contended ubench rungs of `dsv41.hc_stages` at 2048
  rows: 4 rows x 6 mixes 1.5 ms, 2 x 12 1.0, 2 x 24 1.2, 3 x 12 1.2, 1 x 12 1.6, 4 x 12 1.4, 8 x 6 2.0, 16 x 3 3.6; with
  the dot loop skipped 0.1 ms, with the reduction skipped 1.1, so the loop is the cost. A kernel that also took the
  stage's norm (the first mix tile of a row also collapses `h`, the stream read once) gave the pair's bytes but ran 3x
  slower (register pressure at 1024 threads), and the norm is only 0.2 ms, so it was dropped.
  Landed as 2 x 12 (`dsv41.hc_stages`, quiet, AC, `taskpolicy -a`, 9 rounds, e7a7571c plus this change, bytes of every
  tile checked equal): mix 1.5 to 1.0 ms and the attention stage 1.7 to 1.2 at 2048 rows, the FFN stage 2.0 to 1.9, 512
  rows within 5%. End to end, resident 32K stage profile (`--drop-expert 128 --ssd-budget-gb 94`, one boot each, A e7a7571c, B
  this change, GPU lock, QUIET, fans max): the 2048 chunk ending at 28,672 ran `hc_attn` 40.1 to 31.7 ms and `hc_ffn` 50.8
  to 42.3, total 1,342.4 to 1,327.3 ms; the 32,768-token prefill 1,458.0 to 1,486.2 tok/s.
  The mix then moved to the matrix units (`sushi_hc_mix_nax`): it is a `[rows, 20480] x [24, 20480]` product, which the
  ALU kernel ran as strict-order FMAs. The mix weights are f32 and not bf16 values, so they reach the unit times 1024 as a
  high and a low half part (two `32 x 16` products a step, about 22 bits kept); the sum of squares stays on the ALUs. The
  order of the sum is not the stage kernel's, so a wide block's mixes differ from the same rows at decode width in
  the last bits: output changes at rounding level, it went through the KLD gate, and the SSD namespace moved with it
  ([prefix cache](#prefix-cache)). `dsv41.hc_stages` at 2048 rows (clean tree, quiet, AC,
  `taskpolicy -a`, 9 rounds, arms interleaved): mix 1.0 to 0.2 ms, the attention stage 1.2 to 0.4, the FFN stage 2.0 to 1.0;
  512 rows 0.3 to 0.1, 0.3 to 0.1 and 0.4 to 0.3. Fast bench and the KLD reading: [perf-baselines](perf-baselines.md), [quality-kld](quality-kld.md).
  `sushi_hc_expand` runs one thread an output element (grid z = copy, same expression and order per element, bytes equal
  the one-thread-a-column grid at 1 to 512 rows, D 40 to 5120, stream magnitudes 1e-3 to 400). `dsv41.hc_expand_decode`, one
  decode row x 40 chained calls (quiet, AC, `taskpolicy -a`, 31 rounds, 76583044 plus this change): 9.14 us a call to 8.90 (paired 0.973,
  23 of 31 rounds), a chain of `x + 1` 7.76 us, so the kernel body above dispatch is about 1.4 us and the grid recovers
  0.24 of it: about 10 us a token over 40 layers, not the 0.2 ms the stage trace's 10.5 us a layer suggested.

### Where a load goes (`[load]`)

A DeepSeek load ends with one line from `src/load_clock.zig`, each phase timed where it runs:
`[load] headers A ms, read B ms (X GB, Y GB/s), build C ms, pipelines D ms (compiled M), warm forwards E ms, wired F ms,
expert cache G ms, other H ms, total T ms`. The build includes its view evals; the warm forwards include MLX's own
kernel compiles (MLX's side cannot be timed from outside); `other` is what the phases leave uncounted. A phase that
holds others is charged what they were not (`load_clock.outer`): the build less an arch's kernel warm and a resident
pack's expert read inside it (`expert cache`), and the whole of the load's warm (`warmLoadWith`) less the arch's own,
so a millisecond is in one phase and `other` is the load's bookkeeping alone.

One run, M5 Max, AC, STQ 1.75bpw, `sushi bench --model <pack> --code-only --rungs 4k --tokens 64 --ssd-budget-gb 108
--ctx-size 1000000 --max-tokens 128000 --log-level debug` under `taskpolicy -a` and the GPU lock, fans max, on 7c239177
with a temporary second warm in-process (removed) to price the forwards alone. Warm system shader cache, single-warm
values (the run's line minus the second warm's 7.6 s): headers 1 ms, read 1251 ms (9.4 GB, 7.5 GB/s), build 554 ms,
pipelines 95 ms (compiled 435), warm forwards 19.4 s, wired 4 ms, expert cache 3222 ms, other 837 ms, total 25.4 s.

Where the warm goes, by region of `warmKernels` (wall ms of the first pass; the second in-process pass, which compiles
nothing, is the forwards' own cost). R1 MLX decode widths and DSpark rounds, R2 `warmOwn`, R3 MLX prefill path, R4
`warmOwnFills`, R5 `warmOwnBlocks` (an MLX prefill of the context, then engine rounds), R6 `warmOwnLong`, R7 `warmSplit`:

| region | warm cache, first / second pass | first run of a binary path, first pass | cold copy of the binary, first pass |
|---|---:|---:|---:|
| R1 (MLX) | 8446 / 2083 | 36309 | 8533 |
| R2 (engine) | 3402 / 2415 | 24221 | 15054 |
| R3 (MLX) | 3899 / 748 | 7297 | 7488 |
| R4 (engine) | 581 / 579 | 590 | 597 |
| R5 (mixed) | 3034 / 1712 | 3748 | 3608 |
| R6 (engine) | 19 / 19 | 153 | 160 |
| R7 | 95 / 64 | 217 | 216 |
| engine `newLibraryWithSource` (435 pipelines) | 65 | 15695 | 9382 |
| engine pipeline state | 21 | 57 | 28 |

Decode forwards of 16 rows or fewer run on the engine (a short prefill included; the wide chunks have their own warm, `warmWide`), so with the engine on the load skips
R1 and the 1-, 6- and block-wide forwards of R3. The same command on one pack, one load each, both the first run of a
new binary (a cold system shader cache: 16.5 and 15.2 s of engine pipelines, so the gap is mostly MLX's cold compile of R1,
not the warm-cache gain): 35383538 `kernels warmed ... in 74721 ms` (warm forwards 58264 ms, total 82417 ms); this change
`in 40656 ms` (warm forwards 25409 ms, total 46933 ms); `compiled inside a request` 0 in both, 4k code decode 80 tok/s in both.
The warm-cache gain is R1's 8.4 s from the table, not measured again.

MLX's regions are 63% of the warm cache's 19.5 s; the historical table above predates full `sushi.metallib`
precompilation (runtime `newLibraryWithSource` has since been removed — every Cooler kernel now ships precompiled in
`sushi.metallib` and persists compiled GPU pipeline binaries in `archive.bin`).

### The pipeline manifest (`[pipelines]`)

The first load of a pack on a build leaves `~/.sushi/cache/pipelines/<scope>-<build>/manifest.bin`, `archive.bin`
(`MTLBinaryArchive`), and (on D97 Cooler loads) `<32-hex>.plan.bin` static plan envelopes (`dsv41_plan.envelopeKeyFor`; key, format and cases:
[engine-own-forward](engine-own-forward.md#the-pipeline-manifest-and-binary-archive)). `dsv41_pipelines.scopeKey` keys the
scope purely over `config` so `model_load/cooler_lifecycle.beginPipelinesAsync` overlaps Metal pipeline loading with trunk weight reads.
The next load makes the engine's pipelines from `archive.bin` on 8 threads in ~130–260 ms (0 `[engine] compiled` lines)
and skips the engine's warm forwards (`warmOwn`, `Fills`, `Blocks`, `Long`, the sampled verdict, the wide prefill chunks,
plus `dsv41_plan.GroupTicks.covering` dry executions with `core.dry_makes`). On the legacy `--ds41-mlx-engine` opt-out
(cut in 2.0), MLX's prefill warm and the spilled route's prefill chain (`warmSplit`), which no manifest covers, stay.
One `[pipelines]` line says which case ran: `made N pipelines from the manifest ... (binary archive)`, `manifest of
another build, recompiled N on T threads`, `no manifest`, or `manifest unreadable (<reason>)`; the manifest and archive are written only
after a warm that returned without error, and the older builds of the scope but the newest other one are removed and named in the log. The key costs
8 ms (the binary's SHA-256 included).

One load per case, M5 Max, STQ 1.75bpw, `--serve` with `--ssd-budget-gb 108 --ctx-size 1000000`, `taskpolicy -a`, GPU lock,
QUIET set for the load, on this change over 76565aaa. The first load is the first run of the binary (a cold system shader
cache) and writes the manifest; the second is the rerun that reads it:

| case | pipelines | warm forwards | total |
|---|---:|---:|---:|
| no manifest, first run of a binary | 16224 ms (compiled 480) | 26392 ms | 50694 ms |
| same key, rerun | 25 ms (480 from the manifest) | 5881 ms | 13602 ms |

Up to the end of one 48-token greedy request the same-key load runs 56961 engine dispatches in 3570 command buffers, the
no-manifest load 192341 in 13458: the engine's warm forwards are about 135000 dispatches and 9900 command buffers, and
GPU busy time falls from 7100 ms to 1120 ms (the request included in both). The manifest holds 480 recipes, among them
the three decode glue kernels (`dsv41_route_split_slots`, `dsv41_rope_kv_ring`, `sushi_topk_below`).

A manifest of another build recompiles its recipes on 8 threads first: 464 recipes in 2507 ms on a new binary's cold
cache, against 17568 ms in one thread's order, and the full warm that follows then took 21.2 s (an earlier step of this
change). Open: the expert cache phase is 3.5 s after a full warm and 5.1 s on a same-key load, the same 100.87 GB, cause
not isolated.

First request, one each, a 961-token greedy prompt after an earlier pair of loads of this change (before the spilled
route's chain was put back on the same-key load, which costs the load 0.1 s): no manifest `prompt_ms` 1790, time to first
token 1.87 s; same key 1142 and 1.23 s. Earlier pairs on this change (same key against a full-warm rerun: 2285 against
1960, 2587 against 2518, 1926 against 2605) put the run-to-run spread above these differences, so the manifest costs the
first request nothing measurable. Every run gave the same 48 tokens, and `kernels compiled after the load` was 0 in all
of them.

### QAT round trips

The reference fake-quantizes at five places and the forward applies each (`src/dsv41/dsv41_qat.zig`, Metal, round-half-even,
the reference's f32 reciprocal constants): the window KV after rope (FP8, ue8m0, 32), the compressed latent (FP4, e4m3
scale, 16), the indexer key and query (FP4, ue8m0, 32) and the attention output (FP8, ue8m0, 32). They are bit-exact
against the reference's own kernels on a midpoint-rich fixture.

## Tokenizer

The release's pre-tokenizer is a `Sequence` of three isolating Splits (`\p{N}{1,3}`, a CJK class, a punctuation grammar)
and a ByteLevel that does not split. `src/text/tokenizer_deepseek.zig` (shared: Hy4-Flash spells the same grammar) runs it exactly, each Split on the pieces the one before
left, so a whitespace run at a piece's edge stays whole; it is selected (`pretokenizer` in `src/dsv41/dsv41_chat.zig`) only when the tokenizer.json spells those three
regexes verbatim. It needs `\p{P}` and `\p{S}`, which `scripts/gen-tokenizer-unicode.py` now emits beside letters, marks and
numbers. Pinned to HF `tokenizers` by `deepseek pre-tokenizer` (21 inputs, hermetic) and by the real-pack parity in
`tests/test_tokenizer_reference.sh`. The embedded Engram token map matches the real tokenizer (129280 tokens to 99092 ids).

## Memory and bills

A bill follows the storage in the same commit; every term below is an ESTIMATE until the first real load measures it.

| Term | Bill |
|---|---|
| Resident trunk | `dsv41_source.residentBytes`: stored bytes of every kept tensor, ×2 for the head (f32), ×32 for each scale grid; ~11–12 GB |
| Expert cache | `--memory-budget-gb` (total unified RAM budget; deprecated `--ssd-budget-gb` is removed in 2.0) less trunk, workspace, selected slab, bounce, planned arena, and state overhead: the ledger of every streamed arch. One expert is 18.8 MB (a layer's 384: 7.2 GB, the prefill union workspace) |
| State per token | `Config.stateBytesPerToken`: 890 B, the release's own: each KV source's compressed rows as FP4 with an E4M3 scale per 16 (288 B a row) and each owner's index keys as MXFP4 (68 B), at their ratio. Stored as the QAT round trips left them (`qat_mod.packFp4`) and unpacked on read bit for bit: a span's picks only, the index keys a tile at a time for a wide span and not at all for a decode block. With the round trips off (tests) the rows stay in the activation dtype. ~0.93 GB at 1M tokens |
| State per request | `Config.stateFixedBytes`: the 40 window rings in the activation dtype (128 x 512 x 2 B each) and the open pooling groups (up to ratio - 1 rows of kv and gate, f32); with DSpark the stage windows and the rings' verify slack |
| Forward arena (Cooler) / transient (MLX) | **Cooler default (`static_bill`)**: forwards execute inside a load-measured D97 `ArenaHost` (`dsv41_plan.Plans`: per-model narrow arena + shared wide arena with optional `.within_wide` tail-aliasing of streamed decoder layers via `aliasEngineForServing` / `makeArenaWithBorrowBudget`, skipping runtime `dsv41_borrow.beforeForward` / `beforeRowsForward`; `restCap = 0`, `billedParkedBytes = 0`). **Legacy `--ds41-mlx-engine` / pre-ledger**: `Config.forwardCap(rows, seq)` / `chunkCap(chunk, seq)` bills the transient cap ([dsv41-memory](dsv41-memory.md#transient-caps)); 2.3 MiB a prefill row, the decode block's scores per context token (the row stores are made whole at the request's last row, no growth), a quarter over, 256 MiB slack |
| Fill peak | none: slabs are filled in place, the union workspace (a layer's 384 experts) is billed once at load beside the cache and bounce (`bills.loadStagingBytes`) and sits in active memory after |
| Indexer peak by context | `sushi-ubench run dsv41.index_peak`, `dsv41.index_block_peak`, `dsv41.rows_growth`: MLX `peak - active` of one span at the release shapes (32 heads x 128, top-512, blocks of 8). 256 rows at ratio 2: whole scores 12 / 58 / 211 / 415 / 823 MB at 16k / 64k / 256k / 512k / 1M context, streamed 13 / 58 / 81 / 81 / 81 MB. The 128-row CED tail at ratio 1: whole 13 / 62 / 239 / 476 / 948 MB, streamed 13 / 44 / 44 / 44 / 44 MB. A 16-row decode block over the packed keys: 4 / 16 / 32 / 64 MB, 9 / 36 / 72 / 144 MB with a candidate mask. A row store's growth holds 1.06 x its bytes beyond them (306 MB for 1M compressed rows, 72 MB for 1M index keys; 1.25 x at the old quarter). Synthetic keys, no model; the live per-chunk peak on the pack is the check |
| Measured transient | Per-chunk MLX `peak - active` (`SUSHI_PREFILL_CHUNK_PEAK`) of the CED prefill on an STQ pack: 2.63 GB at 512 rows, 3.56 GB at 1024, 4.05 GB at a 1507-row last chunk, nearly flat in the context (512 rows: 2.64 GB at 18k, 2.60 GB at 108k, about 0.6 KB a context token). The bill uses `chunk + 511` rows, 400 B a row per hidden channel (2.0 MB a row) and 3 score copies per context token; the bracket test pins bill >= 1.1x each measurement and <= 4x. Before the per-span scopes and CED: ~6.2-6.9 MB a row and 33 KB a context token. These per-chunk numbers predate the streamed top-k; the bill is refitted from the indexer table above, so re-measure the live peak before trusting a margin |
| Engram | `residentExtra` bills [row caches and resident scales](dsv41-memory.md#engram-host-ram) beside the trunk for resident and streamed loads |

On default **Sushi Cooler** (`static_ledger != null`), `dsv41_bill.ledgerTerms` bills closed-form request terms and
`bills.fixStaticPrefillChunk` fixes one prefill chunk at load (`perRequestPrefillChunk` returns `false` when
`static_prefill_chunk != 0`). On legacy **`--ds41-mlx-engine` (`ds41_cooler: false`)**, `kvBytesPerToken`,
`sessionBytesPerToken`, `slotRingBytes`, `prefillTransientReserveAtKv` and `bills.prefillNeededAtChunk` drive dynamic
auto context, the per-request prefill chunk ladder, and admission.

<a id="ced"></a>
## CED prefill (the decoder runs the tail only)

Resident Cooler can pack two to eight eligible cold text prompts of up to 2,048 tokens each into one forward
per prefix or suffix. Each forward fits the smallest of the planned wide region, static chunk and 16,384-token
ID buffer. With `--prefill-chunk-max 16384` and a plan that admits that width, eight 2,048-token spans fit together.
The unpinned 8,192-token maximum fits four such spans or eight 1,024-token spans.

Each request keeps its own Engram history, attention and loop rings, CED replay floor and DSpark targets.
A single prompt keeps its solo path. Mixed narrow and wide spans run separately,
as do narrow spans whose combined width would cross the eight-row projection boundary. A checkpoint taken before
a packed suffix owns its ring data until write-through, including when the prefix ends on the checkpoint grid.

DeepSeek-V4.1 is a causal encoder-decoder. Layers 0 to 19 encode every prompt row. The split layer (20, the last KV
source) compresses every row. Layers 20 to 39 decode only the last `window` (128) rows of each prefill chunk, and
their attention band is floored at the tail's start. This is the architecture as defined, not an approximation;
there is no full-forward arm. Port of mlx-serve's `cedSplit`/`cedTail`/`cedReplayIn`.

A prefill chunk runs on Sushi Cooler, the engine of our own, wherever decode does ([engine-own-forward](engine-own-forward.md#a-prefill-chunk-on-the-engine)):
the same state and logits as MLX's, the experts of a streaming chunk read group by group while the GPU runs the
previous group. `--ds41-mlx-engine` and `ds41_cooler: false` put it on MLX.

When it engages:
- `Config.cedSplit` picks the split from the config, or returns null. The split must be an index source with ratio-1
  layers after it. Engram layers must sit below it. DSpark targets and the candidate source must sit at or above it.
- A prefill pass engages CED when it wants only the last row's logits, has no verify, and is wider than the window
  (`Model.planCed`).
- A tap (calibration capture) never engages it. The layer-major KLD capture forks the tail as its own pass at the
  split (`cedFork`), so its served logits are the CED logits.
- Load line: `[dsv41] CED: layers 20..39 run the last 128 rows of a prefill chunk`. Each chunk logs
  `[dsv41] CED prefill: N rows encoder-only, replay 128 rows` at debug.
- Single-GPU streamed STQ loads (`dsv41_macro.zig`, `kv_offload == null`) widen cold multi-chunk prefills layer-major across
  `K` sub-batches (`<= 2,048` rows each inside the existing wide arena), reading each encoder layer's split bank once from SSD
  while overlapping with embeddings/Attention and merging sub-batch MoE dispatches (`[dsv41-macro]`).

<a id="prefill-width"></a>
A row's result does not depend on the rows beside it:
- **The forward's kind picks its arms** (`Model.Forward`: `prefill`, `step`, `verify`; `Model.arm(kind)` is the one
  writer of the EXL3 row mode and of the deferred head, and gives back what it found).
- **The router's dense product runs in fixed tiles of 2,048 rows** (`gateLogitsWide`, `cfg.gate_tile_rows`). MLX's
  kernel choice for that product follows the row count
  ([engine-mlx-gotchas](engine-mlx-gotchas.md#what-mlxs-bytes-depend-on)), so 1,024-row and 2,048-row chunks routed
  on logits that differed in rounding and a near-tie pick could move with `--prefill-chunk`. The per-row gate kernel
  was measured and not taken: 2.97 ms against 0.50 ms for 2,048 rows (release shape, min of 6).
  - On the engine a short tile is launched as a full one over its own rows (`matmul.matmulRowsAs`: the kernel, its
    tile and its k split are chosen for 2,048 rows, the grid covers the rows there are): the padded product's bits at
    every width from 1 to 2,047, with no pad.
  - MLX offers no such launch: on its stream the short tile is padded with zero rows, 42 MB of f32 at the release's
    width, inside the forward cap's slack.
  - A prompt shorter than 1,707 rows took MLX's split-K arm before the tiles and takes the fused arm now: its router
    logits differ by f32 summation order (about 1e-6 relative), neither arm the more exact. The KLD gate's prompts are
    282 to 338 rows, so its reading moved with it ([quality-kld](quality-kld.md)).
- Pinned on `DSV41_STQ_TINY`: a prompt's tokens and the logits after them at chunk widths from 1,024 down to 33
  (`a prompt's tokens and the logits after them do not depend on the width its prefill was cut at`), every row of a
  verify at every width against the serial step on both routes, and the release's one-pass attention kernel span by
  span (`dsv41 fused attention: a row's heads are the same bits in one span and in any two the span is cut into`).
- What differs by definition: a last chunk of `window` rows or fewer is a full pass that reads the previous tail's
  rings, where a wider one replays the window (the production tail merge keeps the last chunk at 512 rows or more).

Proofs (`DSV41_TINY`, CPU stream, f32, QAT off):
- The encoder's state slots are bit-identical to the full forward's.
- The decoder's compressed rows equal the full forward's.
- The same prompt in other chunkings gives the same state, logits within 1e-4, and the same argmax (measured 6e-6).
- DSpark and decode continue after a CED prefill.
- The reference-oracle tests (decode after prefill, DSpark QAT off) compare against the reference's full forward,
  so they set `ced_split = null`.

State-only chunks (a chunk another chunk follows runs no decoder tail):
- A chunk's decoder tail only fills the decoder's and DSpark's window rings (`window` rows), and the next chunk's tail
  overwrites them before any query reads one. `dsv41_forward.extendState` runs the encoder layers and the split layer's
  compressor over every row and stops: no decoder, no DSpark rows, no head, no logits. Port of CommunityServe/plugins
  #11 by @STRML ([NOTICE](../NOTICE)).
- The chunk loop engages it (`ForwardCtx.ahead_min_rows` and `holds_point`, `dsv41_serving.tailUnread`) for a chunk of
  more than `window` rows that takes no restore point at its end and is followed in the loop by a chunk of more than
  `window` rows, at the narrowest width the width hook can step down to (`prefill_plan.PREFILL_CHUNK_FLOOR`, 512).
  The loop's last chunk keeps its tail (the prompt-end point and the final span read those rings), so does a chunk
  that ends on a restore point (a ring left stale there is restored and read by a short continuation), and so does
  a chunk before one of `window` rows or fewer (a stride-boundary cut or a merged tail: a full pass reads the ring).
- With DSpark on, a decoder layer's ring holds `ring_slack` rows beyond the window that no query reads. A state-only
  chunk leaves them as an earlier pass wrote them, so a restore point's raw ring bytes can differ from the full
  pass's there; every row a pass reads is the same bits, so a test holds a ring to its last `window` positions only.
- The release's tail (128 rows) is wider than a decode-width pass (`narrow_rows`, 16); the tiny fixture's window (8) is
  not, so its replay takes the decode kernel, which reads the ring below the tail's first row. The tests raise the
  window to 20 so the replay takes the span path the release takes.
- Proofs (`DSV41_TINY`): `dsv41 state-only chunks:` (model level: logits, every state slot and the decode after, bf16
  GPU with and without DSpark and QAT, and an image prompt cut by skipped chunks on the CPU stream; a skip before a
  window-sized chunk gives other logits) and `dsv41 generator: a prefill that skips the decoder tails` (a cold
  prefill with and without the skip: tokens, restore points, and the logits of a five-row continuation and three
  decode steps after each point restored; engagement counted by `Model.state_only_used`). A predicate that ignores the
  restore point fails the continuation compare at the first point. What only the release shapes reach: the 2048-row
  chunks and the 128-row window over the span path at 32k+; the CPU-stream f32 tests prove the bits, the 32k run the
  per-chunk saving.
- Measured at 19b5ae9d against ea8941a7 (resident 32k, STQ 1.75bpw, `--drop-expert 128 --ssd-budget-gb 94`,
  `SUSHI_DSV41_PREFILL_PROFILE=1`, code prompt of 32768 tokens, AC, `taskpolicy -a`, GPU lock, fans max, one A then one B):
  prefill 1137.0 -> 1239.7 tok/s (+9.0%; 28.82 s -> 26.43 s), the same first token. Of the 16 chunks, 12 left state only
  (the three ending on an 8192 point and the last kept their tails). The decoder stage lines of the chunk ending at 30,720: 205.8 ms
  in A (encoder 1,589.1 ms), none in B (encoder 1,600.7 ms); the decoder lines of the whole prefill summed 5,018.6 ms in
  A and 2,231.8 ms in B. The profile syncs each stage, so the gain with the profile off is the decoder tail's share of an
  unsynced chunk.

Prefill width:
- **On Sushi Cooler (default, `static_bill`)**: `bills.fixStaticPrefillChunk` fixes one prefill chunk once at load (`ModelConfig.static_prefill_chunk`; `perRequestPrefillChunk` returns `false`, `dsv41_bill.prefillChunkLoadLine` prints `Prefill chunk: {d} tokens ...`) up to `bills_ledger.effectiveLedgerChunkMax` (`8192` via `ledgerWideChunkMax` whenever `--prefill-chunk-max` is unpinned, stepping down along `static_chunk_rungs` on smaller hosts; `static_chunk_max = 16384` in `src/dsv41/arch.zig`), sized so the measured D97 `ArenaHost` (with `.within_wide` tail-aliasing of streamed decoder layers via `aliasEngineForServing` / `makeArenaWithBorrowBudget`) and context terms fit beside the load. Runtime `dsv41_borrow.beforeForward` / `beforeRowsForward` layer-unwiring is skipped whenever `m.plans != null` / `static_ledger != null`. Interior CED checkpoint capture stride defaults to `32,768` (`SUSHI_DSV41_CED_CP_STRIDE`, resolved per prefill in `dsv41_config.cedCheckpointStride`; prompts under `32,768` tokens keep their prompt-end checkpoint and interior `8,192`-row chunks skip decoder layers `20..39`).
- **On legacy `--ds41-mlx-engine` (`ds41_cooler: false`, cut in 2.0)** (and historical pre-ledger runs): DeepSeek picks its chunk per request: 8192 (`dsv41_config.prefillWidthFor`, the start width by the GPU's name, the
  arch's `Facts.prefill_start_width_of`) while that request's bill fits, then 4096, 2048, 1024 and 512. Load line:
  `Prefill chunk: per request, up to 8192 at a short prompt (...); load-time fallback N`. On an STQ pack the lendable
  decoder pools cover the working set, so every request takes the start width and a chunk that does not fit releases
  pools instead of narrowing ([borrow](dsv41-memory.md#borrow)); the rungs below are the FP4 release's, measured at
  the earlier 2048 start. One width serves every chip until a chip measures another; a per-chip row goes in
  `prefillWidthFor` with its numbers here.
  - M5 Ultra, STQ 1.75bpw resident, 29,006-token code prompt, second request, `--ctx-size 200000`, one boot a width,
    `taskpolicy -a`, GPU lock, at `c995c297` (the same bytes at every width): 2048 3,027 tok/s, peak 131.6 GB; 4096
    3,097, 134.9 GB; 8192 3,241 (+7.1%), 139.6 GB. Against mlx-serve's sushi_ds41 plugin on the same box and prompts
    (2 samples a rung): 32k 3,232 / 3,256 against 2,987, 64k 3,132 / 3,186 against 2,958; at 2048 they were level.
  - The restore-point grid stays at 8192 (a 16384 grid read 3,326 at 8192 rows): a restore at a mid-prompt divergence
    would re-prefill up to 8k more tokens, and restores come every turn where a cold prefill comes once.
  - The advertised context is priced at 512, so the wider start leaves it unchanged (701440 at budget 96).
  - At 8k and longer a 2048 bill is the 1024 bill plus 2500 MiB (1024 more rows at 400 B a channel, x 5/4). At
    budget 96 (13020 MiB to serve) prompts up to ~413k take 2048, up to ~642k take 1024, and the rest take 512.
  - Measured transient at 2048 rows: 4.35 GB, and 5.15 GB on a 2524-row last chunk (8.7k prompt), inside the bill.
    Measured before the Engram gate kernel served wide rows, whose op chain the bill no longer carries (2.70 GB at 2048
    rows, 10.78 GB at 8192 on the STQ pack's shape sum, from 4.08 and 16.31).
- The tail's routed experts stay on the prefill sorted GEMM. `sushi-ubench run dsv41.tail_routed` (c5fec957 + the bench, ReleaseFast,
  AC, `taskpolicy -a`, quiet box, 5 rounds, synthetic uniform top-6 routes over the plan's layers 2, 5 and 23) times it
  against the multi-row decode chain per layer: the chain wins to 32 rows (0.50-0.72 of the GEMM) and 64 (0.82-0.90),
  and loses at the tail's 128 rows (1.38-1.45x: 13.2-13.5 ms against 9.4-9.6 ms) and 256 (2.4x). It scales with slots
  (768 exceed `DECODE_GROUP_MAX_SLOTS`, so expert reads stop being shared), the GEMM with experts touched; two grouped
  64-row halves (~12 ms) lose too. Bytes were not compared: the chain is slower, so the lever is closed.
- Its attention scores only each row's picked keys, so the dense score-sheet narrowing (`prefill_plan.boundedPrefillChunk`) never
  applies (`prefillScoreHeadDim` is 0). Before this change, every prompt past ~32k ran at 512.
- The advertised context is the longest prompt its own request bill admits at the fallback width
  (`memoryContextAtChunk` on MLX; closed-form `dsv41_bill.ledgerTerms` on Cooler). Past the indexer's scores (now streamed) the bill grows with 0.9 KB of state, 0.6 KB of
  growth and decode scores, and (SSD-first) the restore points in flight to the tier, so historical `--ssd-budget-gb 96` (now `--memory-budget-gb`; 13020
  MiB to serve) advertised 974848 (1M raw, less the auto margin) where the whole-scores bill advertised ~740k. With the
  borrow on MLX, budget 117 still advertises it on wired 124000 ([borrow](dsv41-memory.md#borrow)).
- A named `--prefill-chunk-max` / `--prefill-chunk-min` outranks both.
- A wider chunk does not pay on an STQ pack: the GPU time of a prompt row is flat in the width (a7242135, `sushi bench`
  4k-32k, one boot each, `--drop-expert 128 --ssd-budget-gb 108` resident: 623 / 628 / 641 ms per 1k rows at 2048 / 4096 / 8192,
  code windows within 3%), since the routed trellis GEMM is bound per row, not by its weight decode (wider windows lose, [engine-exl3-experts](engine-exl3-experts.md)). Streamed at
  the default budget, 4096 rows peak at 118.8 GB of 128 and the first chunk of a boot took 17-22 s against 1.7 s at 2048.

<a id="prefill-pipeline"></a>
Prefill pipeline (`Model.pipe_depth`, 2; load line `[dsv41] prefill pipeline: 2 layers in flight`):
- A wide layer is submitted, not waited on: no evaluation at the routed sum or the layer's end, the host waits only on
  the oldest of more than 2 layers in flight. A state-only chunk (`extendState`) on resident experts returns with its
  last layers and its split compressor still queued, so the host builds the next chunk while the GPU finishes them
  (`streamsExperts` false: no route writes a slab); every reader of the state drains first (`finishPass`,
  `captureInto`, `resetState`), and a streamed load drains at the chunk's end, so a slab refill never races a queued
  reader. Streamed experts keep the router readback, which orders every slab refill after the layer
  before it. Same graphs, so the same bytes (proven at 2291e1b0 against depth 0; the test went once proven).
- Measured on 59e7a562 + caee00fe against 59e7a562 (pack revision 2.0, `--ssd-budget-gb 108`, debug log,
  `taskpolicy -a`, GPU lock, AC, fans max and under 50 C before each boot, one boot an arm, six pipelined boots and six
  unpipelined boots of the same prefill code interleaved in three rounds; a cold 16,020-token code prompt, then
  17,890 and 31,524 tokens of new code text): new text 1389 against 1347 tok/s at 17.9k and 1429 against 1394 at 31.5k
  (means; the last A B B A +1.0% and +1.4%). The cold prompt's steady chunks did not move (9.47 against 9.48 s for
  chunks 2-8). Greedy tokens and top-5 logprobs of all four requests matched every unpipelined boot.
- Transient: a 2048-row chunk's `peak - active` rose 3.57 to 3.82 GB (`SUSHI_PREFILL_CHUNK_PEAK`), inside the chunk
  bill (`chunk + 511` rows at `cap_row_bytes_per_dim`).

Other pieces:
- A wide chunk's Engram rows are read ahead on a host thread over the whole chunk (`prefetchEngram`). They are
  dequantized at their layer, bit-identical to rows read there.
- The next chunk's Engram rows are read during this one, once this chunk's own are in RAM, so layer 1 of the next chunk
  finds its rows already read; a repeated row id in a batch is read once. Both are bit-identical to reading at the layer.
  Measured at bf21aa5e against 646ec552 (sushi bench, STQ 1.75bpw, `--ssd-budget-gb 108`, debug log, one A then one B): the prose
  arm's Engram wait per 2048-row chunk fell from 225 ms to 1.2 ms (median), its 0-128k cold prefill from 770 to 815 tok/s
  (8k windows +5-10%); code, whose n-grams hit the row cache, waited 1 ms before and is unchanged (911 vs 909 tok/s).
- Engram reads in prose prefill: a 2048-token chunk misses the row cache for 38-45k of its 49k row ids a table (code: 5-15k),
  and those rows are never neighbours (45,473 rows, 45,463 runs of adjacent ids; 45,306 distinct 16 KB pages), so
  coalescing neighbours or sharing pages saves nothing. The cost was syscalls: `F_RDADVISE` took ~60 us of system CPU a row
  against ~12 us for the two `pread`s, and 16 threads with the preads alone read the same 45k rows in the same wall time
  (random rows of the real shard, C microbench). Measured at 84f901ad against the change (M5 Max, AC, STQ 1.75bpw,
  `sushi bench --prose-only --rungs 4k,16k,32k --tokens 16 --ssd-budget-gb 108 --ctx-size 1000000 --max-tokens 128000`,
  one A then one B, GPU lock): process system CPU 92.4 to 41.1 s (81.8 to 31.0 s from the first prefill to the exit), user CPU
  6.2 to 5.3 s; prefill 1014/1214/1336/1392/1286 to 1136/1302/1469/1467/1403 tok/s at 4k/8k/16k/24k/32k; decode token
  counts equal.
- Attention runs each span and each attention or FFN block in its own scope, so MLX frees the f32 gathers and logits
  copies between spans.

Measured on `dsv41-stq-d4`, M5 Max, `--ssd-budget-gb 94 --prefill-chunk 1024`, one A then one B after 180 s idle:

| prompt | fe360c53 (full forward) | 174e2863 (CED) |
|---|---|---|
| 8.7k tokens, cold | 179 tok/s | 286 tok/s |
| 8.7k tokens, warm | 258 tok/s | 482 tok/s |
| 26k new tokens after an 8.7k cached prefix (admission ran 512-row chunks) | 208 tok/s | 355 tok/s |

- A steady warm 1024-row chunk took 3.7 s before and 2.0 s after.
- The prefill transient (`peak - active`) fell from 7.08 to 3.56 GB at 1024 rows, and from 10.05 to 4.05 GB at a
  1500-row last chunk: about 6.2 MB a row before, 1.0 MB after.

Where a chunk's time went before CED, from the synced `SUSHI_DSV41_PREFILL_PROFILE` stage profile at 512 rows:
routed experts (fill and grouped GEMM) 52-55%, attention core 16%, Engram host reads 8%, `attn_out` 5%, indexer
3.5-9%, the rest under 3% each. The trellis trunk GEMM runs at the speed of MLX's mxfp8 and affine4 GEMMs at 512 rows
([engine-exl3-experts](engine-exl3-experts.md#dsv41-stq)).

After CED and the fused gather-attention (5ce8d3a1, budget 96, chunk 1024, synced stage profile, ms per chunk):

| stage | warm encoder (rows 0-19, 1024 rows) | cold encoder | decoder (rows 20-39, 128 rows) |
|---|---|---|---|
| expert fill (SSD reads ~190, union host copies ~175, rest waits) | ~600 | 850-1090 | ~30 |
| routed grouped GEMM | ~560 (~15.5 TFLOP/s, ~77 GB/s of expert bytes) | 700-900 | ~140 (~7.8 TFLOP/s) |
| attention core (fused) | ~205 | | ~28 |
| `attn_out` / Engram / indexer / HC FFN | ~90 / ~86 / ~64 / ~64 | | ~16 / - / ~12 / - |
| expand / q / shared expert / HC attn / `attn_in` / router | ~47 / ~46 / ~41 / ~19 / ~15 / ~8 | | |

- A warm 1024-token chunk is ~1.85 s encoder plus ~0.29 s decoder. The routed experts (fill and GEMM) are ~55% of it.
- A 2048-token chunk ran warm 8.7k at 553 tok/s against 419 at 1024 (same profile, `--prefill-chunk 2048`): each
  expert is read and run once per 2048 rows.
- A layer-ahead read of the next layer's experts (its router on this layer's rows) guessed ~28% of what it read and
  ~24% of the picks; a cold novel 10k prompt ran 294 tok/s without it and 296 with it, so it was cut.
- A same-layer read-ahead (the layer's router on the stream before attention, its predicted misses read during attention)
  named 85% of the missed bytes but read 2.5x the fill bytes; live 4k-32k code prefill ran 1-7% slower (on 61daded0, pair-major
  STQ, default budget, one boot each; the fill fell 202 -> 158 ms a 2048-row chunk, the GPU tail rose 601 -> 749), so it was not merged.
- A pool read-ahead (the next layer's router on the stream entering it, riding this layer's evaluation; the experts
  at least `max(2, rows/256)` rows name read straight into that layer's pool on a thread, capped at the bytes the last
  attention window reads) cut a request's misses 9% and read 22% more bytes: 17,890 tokens of new text missed 2,878
  experts against 3,164 with 999 read ahead (7.7 GB); new-text prefill 1,364 against ~1,359 tok/s at 17.9k and 1,392
  against ~1,404 at 31.5k (two boots against five of 59e7a562, interleaved, 59e7a562 + 14b4dd2d, pack revision 2.0,
  `--ssd-budget-gb 108`, `taskpolicy -a`, GPU lock, AC, fans max and under 50 C before each boot; a cold 16,020-token
  code prompt, then 17,890 and 31,524 tokens of new code text). Same bytes, no gain: not merged.
- What a 16k prompt reads: on pack revision 2.0 at `--ssd-budget-gb 108` (262 slots a layer of 384) a cold
  16,020-token code prompt misses 3,356 experts (26.2 GB, 3.1 s of fill at ~8.5 GB/s) and 17,890 tokens of new text
  3,164 (24.5 GB, 2.8 s), against 0.48 ms a row for the rest of a state-only chunk. Of those misses 2,677 and 2,407
  are distinct (layer, expert) pairs: a chunk re-reads only ~20-25% of them (the rest each enter the pool once), so a
  layer-major order that reads each layer's experts once per prompt caps at that share. The other ~2.3 s is the
  pool's first read of experts it does not hold; the lever there is overlap with compute, not fewer reads.
- Resident experts first (bde81972 + ccccde10, unmerged): a wide route's experts already in the pool ran their gate
  and up GEMMs as soon as the misses' scales landed, the pending experts as planes and window segments of their own
  (`rate_groups.HitSplit`, same bytes: greedy tokens and top-5 logprobs of all four requests in six boots). Before it,
  each rate group's GEMMs started once that group's misses landed, so they already overlapped the reads of the groups
  after it; the change only adds the first group's read window. Against 49960372 (pack revision 2.0,
  `--ssd-budget-gb 108`, one boot an arm, A B B A plus a warm-up pair, `taskpolicy -a`, GPU lock, AC, fans max and
  under 50 C before each boot): 17,890 tokens of new text 1,405 against 1,391 tok/s (means of three), 31,524 tokens
  1,439 against 1,417; the A B B A alone +0.6% and +1.4%; the cold prompt's chunks 2-8 9.35 against 9.42 s. Inside
  the run-to-run spread, and each pending pool doubles its gate and up planes (`[n, inter]` each): not merged. During
  a layer's fill (~12 ms of reads a state-only 2048-row chunk) the GPU has only that layer's routed GEMMs to run, so
  overlap inside the layer hides little; reads started before the layer's own route (a read-ahead that names the
  misses) are what is left.
- First boot of a binary: Metal compiles the custom kernels on a boot whose system shader cache does not hold them
  (seen as `[dsv41] kernels warmed ... in` 22-43 s against 10.5-10.8 s when cached). On such a boot the first
  request also pays up to ~1.3 s in chunk 1 and ~0.47 s in the 31-row pass (655-686 ms against 179-212); a cached boot
  pays neither, so cold-request comparisons need the same cache state in every arm.
- A prefill-width load warm (`warmPrefill`: a 2048-row chunk state-only and with its tail, then 31 and 64 rows, on
  16 distinct token ids; 1f0d3987) removed the 31-row pass's share on an uncached boot (686 -> 212 and 670 -> 202
  ms) but not chunk 1's: 7 kernel builds of the sorted-route path (`sushi_exl3_sorted_inverse_reduce`, `_rg_combine`,
  `_mid_swiglu`, `_token_pair_prepare`, `_prepare_h128`, `_finish_h128`) still land in the first request
  (`SUSHI_KERNEL_BUILD_LOG`), likely because 16 distinct ids never route more experts than a pool holds. It added 3.7-4.0 s to a cached
  boot's load (14.5 against 10.5-10.8 s). Not merged; the spilled-route warm below replaced it.
- A process-wide `MLX_MAX_MB_PER_BUFFER=500` (decode included) read 1,366 against ~1,359 tok/s at 17.9k and 1,408
  against ~1,404 at 31.5k (two boots, 59e7a562): inside the noise.

<a id="oracle"></a>
## Oracle and what is proven

`tests/dsv41/dump_dsv41_fixtures.py` runs the release's `inference/model.py` on the CPU in f32 over a TINY random model (8
layers, hidden 128, ratios 0,0,2,2,2,1,1,1, 8 experts top-3, window 8, Engram at layers 1 and 2) written in the
ORIGINAL checkpoint layout, and dumps logits, per-layer streams and sub-module captures (`fixture.safetensors`, QAT on;
`fixture_noqat.safetensors`, off). The reference's GPU kernels are stubbed on the CPU. `DSV41_TINY=<dir>` points the Zig
tests at the output.

`DSV41_TINY` takes the DEFAULT-geometry dump (no `--geometry`); a `--geometry stq` dump there fails `dsv41 fused: prefill ...` at `attn_2` (diff 0.39, bar 0.010). `DSV41_STQ_TINY` takes the STQ PACK built from the `--geometry stq` dump, not the dump itself.

`DSV41_EPI_TINY` takes the `--geometry epilogue` dump (16 heads x 256, hidden 256; the default geometry's 4 heads and the STQ one's 2 are below the fused attention kernel's 16-head tile, so only this one prefills through `attnEpilogueFits`). `dsv41 attention epilogue: a prefill ...` runs two wide chunks on and off `Model.attn_epilogue` and compares every logit row and the captured state bytes.

| Test | Bar |
|---|---|
| prefill, whole and in 13-row chunks over 5-row spans, QAT off, CPU stream | every layer's trace within 1e-4 of its peak, logits 2e-3 |
| decode one token at a time after a prefill | logits 2e-3 |
| QAT on | layers 0–1 within 1e-3 of the reference, logits cosine ≥ 0.99 (a rounding flip is a jump, so only the first layers are tight) |
| QAT kernels, hyper-connection split kernel, rotary | bit-exact against the reference / the op chain |
| Engram hash, table, prefetch, token map | the reference's multipliers, primes, row ids; the table dequantizes as `mxfp8` |
| slab experts vs resident experts | identical logits |
| DSpark draft: ids, Markov-biased logits, confidence, main rows | QAT off 1e-4 / 2e-3 of the peak; QAT on cosine > 0.99 from the reference's rows |
| DSpark verify rollback at every accepted count, a second round, the next draft | serial logits 2e-3, serial draft |
| `nextDrafterRound` through the Generator on the GPU in bf16 | the budget, the stats and the first token; the later tokens may break a near-tie against a `--no-mtp` load's serial decode (DSpark rows are the same at every width; a serial step beside a drafter takes the rounds' arm, one without a drafter the SIMD one-row arm) (the exact-stream rows above pin the identity) |
| DSpark bills | resident bytes equal the held arrays; window and slack bytes equal the bill |
| `Transformer.forward` through the shell | identical to the model's own, across prefill and decode chunks |
| chat template | 14 cases byte for byte with `encode_messages` |

The tight bar runs on the CPU stream (`dsv41_weights.exact_matmul`, dequantize plus a plain matmul): MLX's GPU f32 `matmul`
keeps about 11 bits (3e-3 absolute on values of 4) and its `quantized_matmul` with an f32 input is only ~5e-4 relative.
Serving is bf16, where neither matters.

## Non-BOS expert guard

A pack can reserve BOS-spine experts by setting `non_bos_expert_mask` in `config.json`, for example
`{"15":[355],"29":[18,243],"35":[282,316,364]}`. The root key takes precedence over the one in `text_config`.
Keys are decimal backbone layer indices. Each list can name up to 16 distinct in-range experts. A nonempty
mask requires a valid `bos_token_id`. An explicit empty mask `{}` leaves routing unchanged and suppresses
built-in auto-detection.

When `non_bos_expert_mask` is absent from `config.json`, `dsv41_model.init` hashes the first 4,096 bytes of
layer 0's already-loaded `hc_attn_fn` (`f32`) with SHA-256 (zero extra disk reads, no folder-name heuristics).
If it matches the `DeepSeek-V4.1-Flash-1214` checkpoint (`5204b5e0...`, 40 layers, 384 experts), it resolves
each of the 22 BOS-spine experts across `19` layers (`L15..L37`) by matching the SHA-256 (low 64 bits LE) of
the first 128 BF16 bytes of each `layers.<L>.ffn.gate.weight` row. Because mixed-rate STQ packs permute expert
indices per layer by rate group while keeping unquantized `gate.weight` rows intact, row-hash matching
automatically resolves the exact permuted expert IDs across raw FP4/FP8 and every STQ pack.

At load, each listed layer gets a copy of its f32 pick bias for text and, when available, vision. Listed slots
become `-10000` while dropped experts stay at negative infinity. Non-BOS chunks use these vectors directly.
BOS is identified by token ID at any position. Mixed chunks share one boolean mask and select the original
text bias for BOS rows, bypassing fused FFN entry only on listed layers. DSpark stages keep their original biases.
Set `SUSHI_DSV41_NON_BOS_GUARD` to `0`, `false` or `off` before loading to disable the guard.

<a id="fused"></a>
## Fused kernels

At one-row HC entry, the first mix group for each stream accumulates its sum of squares alongside the two weight dots. The norm group computes the collapsed activation. Both paths preserve the FP32 lane and threadgroup reduction order.

At one-row FFN entry, eight SIMD groups share one expanded and normalized activation. Each SIMD group scores one expert, reduces the two halves of its dot product independently in FP32, then adds them in order. The 384-expert gate expands the activation in 48 router threadgroups per layer.

`src/dsv41/dsv41_kernels.zig` holds Metal kernels, each replacing a chain of MLX ops of `dsv41_model.zig`; the chain stays as
the reference of its test and as the arm for a scope off the GPU stream or `Model.fused = false`. They are ported from
mlx-serve's `deepseek_v41.zig` (49bb6be0) and adapted to the original layout: experts are separate `mxfp4` gate, up and
down banks (upstream fuses affine ones), the shared expert and trunk are `mxfp8`, rotary takes sushi's `freqs` and the
exp/cos/sin are MLX's (`precise`), so an elementwise kernel is bit-identical to its chain.

| Kernel | Replaces | Engages | Proof |
|---|---|---|---|
| `dsv41_moe_gu`, `dsv41_moe_dn` | routed gate/up/SwiGLU/down, sum, shared expert, hyper-connection expand | one token (decode) | no further from an f64 truth than the chain; bf16 within 2 ulps of its peak |
| `dsv41_moe_act`, `dsv41_moe_combine` | the SwiGLU x weight and the unsort/sum/shared add of the sorted-gather MoE | many rows (prefill) | bit for bit |
| `dsv41_gate`, `dsv41_route`, `sushi_topk`, `sushi_topk_chunk`, `sushi_topk_merge` | router logits (the router read as stored, bf16, and widened in the kernel), softplus scores/top-k/normalize, the indexer's top-k (a decode block over 131072+ scores splits each row over 8 chunks and merges their picks) | route: always; gate: <= 16 rows; topk: GPU | gate vs f64 truth; route experts equal, best first, an equal score to the lower expert, weights within 2e-6; topk the same set, ties to the lower index, the split the one-threadgroup picks in the same order |
| `dsv41_dense_f32x` | the f32 matmul of the compressor projections and of the indexer's head weights | decode rows | vs f64 truth; a row keeps its bytes at every width (`a row's head weights`) |
| `dsv41_rope_tail`, `dsv41_kv_row` | `rotate` plus the QAT round trip (q, indexer q/k, compressed latent, inverse rotation of the heads); the window row's rms norm, rotation and fp8 round trip | every width | bit for bit (rms in MLX's accumulation order) |
| `dsv41_rope_kv` | `dsv41_kv_row` and the query's `dsv41_rope_tail` as one launch (the window rows in the first threadgroups, the rotation after) | the attention sublayer when the query and the window row share a dtype and the profiler is off | bit for bit both kernels (`dsv41 rope kv`) |
| `dsv41_route_split` | `dsv41_route` and the FFN stage's `sushi_hc_split`: the grid's second threadgroup of a row is the split | a narrow FFN stage whose mixes are still unsplit (`HcMix.z`) | bit for bit both kernels (`dsv41 route split`) |
| `dsv41_route_split_slots` | `dsv41_route_split` and the `take` of a layer's slot map by its picks (the cache map of a queued layer, the resident map of a resident one): the picks' slots leave beside them as `Routes.local` | a decode FFN stage whose layer has such a map | bit for bit (`dsv41 route split: with a slot map ...`) |
| `dsv41_rope_kv_ring` | `dsv41_rope_kv` and the `slice_update` that writes the window row into the ring: the launch gives the ring after the write (rows copied 16 bytes a thread, the written slots `pos % cap` skipped) | a decode block whose heads read the ring, the ring in the activation dtype | bit for bit, wrapped slots included (`dsv41 rope kv ring: ...`) |
| `sushi_topk_below` | `sushi_topk` and the `where(picks < lens, picks, -1)` mask of the index scan's picks (2 dispatches) | the index scan's top-k in one threadgroup a row (`topkSplits` 1) | bit for bit (`dsv41 topk below: ...`) |
| `dsv41_unpack_picks` | a decode block's picks of the packed store: the id clamp, two gathers, FP4 unpack, mask and row numbering (7 dispatches a layer) | `packedPicks` when the picked rows are handed over unpacked (decode, narrow blocks) | bytes: rows and ids of `packedPicksOps` over both FP4 stores, clamped and masked ids |
| `dsv41_attn_decode`, `_split`, `_merge`, `_decode_ride`, `_split_ride` | one token's window and selected-row attention with the sink and the folded inverse rotation (1..8 splits of 160 rows; with `ratio` a row splits its own `min(K, (pos + 1) / ratio)` picks, so it is its one-row step's bytes in a verify block); with `OG` the heads leave grouped `[og, L, H / og * D]`; `_ride` also splits the attention stage's hc mixes in one more threadgroup a row | one token or a verify block | every split no further from the f64 truth than the chain; the folded rotation bit for bit; the attention output's fp8 round trip (`qat_fp8`, QAT on) folded into the kernel is the separate round trip's bytes |
| `dsv41_attn_fused` (`_fp4`) | a wide span's whole `attnCore`: window band and picked rows read by index (`_fp4`: straight from the packed FP4 store), online f32 softmax with the sink, no gathered rows or logits | wide chunks (more than 16 rows) on the GPU stream, bf16 activations, 16 divides the heads | 4e-6 to 1.3e-5 of peak against the CPU f32 `attnCore`, where the GPU `attnCore` is 3.5e-4 to 7e-4; the tiny oracle (4 heads) never engages it |
| `dsv41_attn_nax` (`_fp4`) | `dsv41_attn_fused`'s two products on NAX `matmul2d` fragments (arm `Model.attn_nax`, on where `attnNaxFits` and the load's trial pass); the same tiling, f32 softmax, sink, high + low bf16 P, epilogue store and packed rows; the scores take the keys as the left operand, so a tile's key fragments are read once for both products | the fused kernel's wide chunks on an M5 (`attnNaxFits`: heads multiple of 16, width a multiple of 256) | 3.0e-6 to 6.6e-6 of peak against the CPU f32 `attnCore` (the fused kernel 3.1e-6 to 1.3e-5 on the same cases); packed rows and the epilogue store equal the NAX gather and op chain byte for byte |
| `dsv41_attn_softmax` | the f16 arm of a wide span (`Model.attn_f16`, off) | wide spans, window + picks <= 1024 columns | within 1/64 of peak of the f32 chain (bf16 outputs); f16 scores change output, so it waits for a KLD run |
| `sushi_index_scores`, `dsv41_index_scores_fp4`, `sushi_index_tile` (`_fp4` also as `dsv41_index_scores_nax`, `_nax_gather` on the matrix units) | the indexer's relu-weighted scores over key tiles, with the unseen groups at -inf | scalar up to 16 rows (`_fp4` reads the packed keys), matrix tiles when 8 divides the heads and the width | scalar and tile no further from the f64 truth than the chain; `_fp4` the unpacked keys' scores bit for bit; a tile scored at its key offset the whole list's columns bit for bit |
| `sushi_hc_stage`, `sushi_hc_stage_x`, `sushi_hc_stage_z`, `sushi_hc_split` | `hcMixes`, the previous-mix collapse and rms norm, and (`_x`) the `hcExpand` that feeds the FFN stage; the Sinkhorn split on one simdgroup; `_z` takes the attention's mixes and splits them in every threadgroup (no `sushi_hc_split` dispatch after the attention stage) | up to 16 rows | mixes and normed collapse no further from the f64 truth than the chain; the expanded stream likewise; the split to 2e-6 of the thread-per-row split; `_z` bit for bit the split kernel plus `_x` (1, 3, 16 rows, bf16 and f32) |
| `sushi_hc_mix`, `sushi_hc_norm` | the same for a wide block (a tile of rows and mixes a threadgroup; split + collapse + norm) | more than 16 rows; the mix where `sushi_hc_mix_nax` does not serve | bit for bit the stage's z, split and normed collapse |
| `sushi_hc_mix_nax` (`Model.hc_mix_nax`) | the wide mix on the matrix units: 16 rows a threadgroup, 16 simdgroups each summing a sixteenth of the stream, the f32 mix weights as two half parts | more than 16 rows, a bf16 stream whose width times copies 256 divides, at most 32 mixes, where the load's trial against `sushi_hc_mix` passes | within 2e-6 of the peak of the f64 truth (the ALU kernel is within 1e-6); a row's bytes are the same wherever it sits in a block |
| `sushi_hc_expand` | `hcExpand`'s op chain (post x y + comb^T x) on a wide block: the stream in one pass, one thread an output element (grid z = copy) | any rows, GPU stream, 4 copies, where `probeHc` finds the GPU's f32 matmul TF32-class and the kernel equal to the chain | bit for bit the chain (bf16 and f32; 1 to 4096 rows; D 40 to 5120) |
| `dsv41_engram` | the Engram gate chain after `wkv`, one threadgroup a (row, copy) | any rows on the GPU stream (the op chain's f32 copies of the stream were ~670 MB each at 8192 rows) | bit for bit (MLX's row-reduction order), up to 2048 rows on MLX's stream and the engine's |

`dsv41_unpack_picks` (decode picks glue, 7 dispatches to 1): `sushi-ubench run dsv41.picks_glue` (62f2245d code, quiet, 9 rounds of 40 dependent layers, `taskpolicy -a`, AC, GPU lock; 512 picks of 512-wide FP4 rows with holes, median us a layer including a 4 us link): op chain 26.7 / 23.0 / 18.6 / 23.0 to kernel 16.1 / 14.9 / 12.2 / 15.1 at 1024 and 16384 rows x 1 and 4 query rows; 27.1 to 23.3 at 262144 rows. One kernel a layer; bytes equal to the chain.
The unpacked NAX attention and DSpark kernels select each key row once per tile, then load both halves of the matrix fragment from it. A masked row contributes zeros.

On TP2 and TP4, the NAX producer writes 16 partials per head at the 128-row window and at 512 selected rows. The merge unrolls those 16 reads so the GPU can issue them together while accumulating the softmax denominator and output in split order.

Decode attention core, `sushi-ubench run dsv41.attn_decode` (`dsv41_attn_decode`/`_split`/`_merge`, 40 dependent calls, 15 rounds, quiet, `taskpolicy -a`, GPU lock, AC, 85ec48c1): 36.8 us a call at 512 picks over 4k compressed rows, 35.9 over 250k, 22.7 at 64 picks over 4k. Scoring RB of a simdgroup's rows (their dots) ahead of the serial recurrence, same expressions and bytes, was slower: RB 1/2/4/8 at 512 picks over 4k 39.2/42.0/42.0/46.0 us (a variant keeping the rows in registers 57 to 92 us). The serial walk is not what bounds the kernel.

**Fewer launches a token** (a custom-kernel launch costs host CPU on the Super cores, which share the die and its heat with the GPU: MLX builds the
primitive, its output array and graph node, and hashes the source on every launch; a serial decode token ran ~965 of them). A fusion lands where the
output bytes are the unfused kernels' and the GPU time is no worse (`sushi-ubench run dsv41.launch_fusions`, `dsv41.reduce_expand`).
- **Glue ops folded into the kernel before them** (the one-row forward on the real pack at 4096 keys, dispatches a forward: 1140 to 1043; three rows
  1292 to 1154): the slots of the picks (`sushi_take`, -40), the window row's ring write (`sushi_copy_into`, -40; at three rows the 3,900 copied
  slice updates a forward are gone as well), the index picks' mask (`sushi_bin_less` + `sushi_where`, -16). What the code does not allow:
  `rmsbfloat16` of the query latent sits between two EXL3 launches, `sushi_copy_into` of the compressed rows appends into a store that grows to
  the context (a copy of it per layer is not an option), and `attn_merge` and `unpack_picks` read what other threadgroups wrote.
- **Router + FFN hc split** (`dsv41_route_split`, -1 launch a layer): the two share no data, so the split rides the router's launch. Putting it in
  the router's own threadgroup (simdgroup 0, after the picks) was 3 to 5% slower than the two launches, which overlap; a second threadgroup per row
  runs it beside the picks as two launches did. The split arrays are now outputs of the router, so they leave with the picks' submit unchanged
  (`ride` is a no-op there). The router is made in `block`'s scope, not `moe`'s, so the split outlives the FFN scope.
- **Window row + query rotation** (`dsv41_rope_kv`, -1 a layer): the window row's norm (three barriers) takes the first threadgroups, so it starts
  with the rotation, not after it (put last it was 5% slower than the pair).
- **Routed reduce writes the stream** (`rate_groups.moeDecodeClampedSharedFusedExpand`, `StreamExpand`; -1 custom launch and the bf16 cast of the sum a
  layer): on the route-spec queue the finish reduce rounds the sum to the stream's dtype and applies `hcExpand`'s TF32-class arithmetic
  (operands truncated to 10 mantissa bits, `(p0 + p1) + (p2 + p3)`, uncontracted) in the simdgroup that stores it, its stream operands loaded before the
  barrier. It engages only where `hcExpand` is the kernel (`foldsExpand`: `hcExpandServes`, no trace, tap or profile, a backbone layer at decode
  width); a settle that finds a missed pick runs the sum and `hcExpand` as before, so the rebuilt stream is the same bytes
  (`dsv41 stq: queueing the routed chains ...` counts `expands_folded` and compares the queued packs with the waiting
  schedule's).

Microbenches (commit 551d6122, ReleaseFast, GPU lock, QUIET, `taskpolicy -a`, AC, median of rounds of 40 dependent layers, us a layer, link included):
`dsv41.launch_fusions` router + split 24.0 -> 20.1 (4 rows), window row + rotation 18.3 -> 16.4 (1 row) and 14.7 -> 13.6 (4 rows), with the
1-row router pair bimodal on the unfused arm (61.4 median, 31.7 to 69.8); `dsv41.reduce_expand` (layer 2 chain with the shared expert, 11 rounds of 16)
157.1 (cast + expand kernel) against 157.5 at 1 row, 293.1 against 293.5 at 2, 543.0 against 542.3 at 4 and 1043.9 against 1043.0 at 8: a tie
(the expand costs ~3.5 us either way) that removes two dispatches.

**The fold stack of a decode layer** ([numbers](perf-baselines.md#decode-fusions)): seven bytes-equal folds, sized
and measured as one set. A one-row forward goes from 998 to 918 dispatches, a three-row one from 1,120 to 1,000.
- The stacked attention-input launch norms `wq_a`'s rows in its finish (`attnQuery`, every decode width).
- At one row `wo_b` reads `wo_a`'s partials in place of its finished rows (`attnOutGrouped`).
- The attention stage's hc split rides the attention launch as one more threadgroup a row (`dsv41_attn_decode_ride`,
  `dsv41_attn_split_ride`). The carrier must outlast the 9 us split: on the 7 us rotation launch it added 0.9 us.
- `wo_b`'s finish expands the stream with that split (`sushi_exl3_rows_finish_expand`, the `_x` stage's fma chain), so
  the FFN stage is the plain `sushi_hc_stage` over it: no expand rebuilt in 25 threadgroups (14.5 against 10 us at one
  row, 27.6 against 12.9 at three). A block whose attention does not fold (a DSpark stage, a tapped or traced run, a
  verify block whose rows take different split counts, an output projection that is not a trellis) keeps
  `sushi_hc_stage_z`.
- The heads leave the attention kernels grouped (`OG`), as `wo_a`'s banks read them, and from two rows `wo_a`'s
  finish lays its banks side by side in each row (`linearGroupedRows`): the two transposed copies of a verify block
  are gone.
- The router's top-k takes two threadgroup barriers in place of twelve: each simdgroup hands over its k best, and a
  candidate's place among them all is its pick (`dsv41 route: the picks leave best first ...`).

Rejected: folding `sushi_exl3_rows_finish` (~140 a token) into the rows kernel, the last-arriving threadgroup of a tile summing the split partials in
the same order. It needs a device counter that is zero when a launch starts; MLX zeroes only through `init_value` (one fill dispatch per output,
the partials included), and a persistent self-resetting counter races with the duplicate launch of a layer the route-spec rollback rebuilds while the
discarded build is still in flight. A geometry without the split changes the f32 summation order, so it is a KLD matter. Gate + router in one threadgroup:
one threadgroup would read the 384 x 5120 router weight alone. `dsv41_unpack_picks` into the attention kernel: 64 heads would each unpack the picked rows.

**Attention core on the matrix units (landed).** `Model.attn_nax` is on by default: a wide span's attention runs on `dsv41_attn_nax` wherever
`attnNaxFits` holds (an M5 with NAX, 16 divides the heads, width a multiple of 256) and the load's trial passes
(`kernels.attnNaxProbe` at the model's head shape: the plain kernel in f32 within 3e-5 of the SIMD kernel's peak, and the packed epilogue
store within 5000 x that, the fp8 rounding being allowed a quantum). A trial that fails, a launch that fails or any other GPU leaves the SIMD
kernel serving and logs the decline at debug level; `SUSHI_FORCE_GPU_FAMILY_FALLBACK=1` rehearses it. The load logs
`[dsv41] attention kernel on the matrix units`. The output bytes change at rounding level (only the sum order inside the two
products), so the SSD namespace tag moved to `dsv41-state-v3`. Landed at the commit that carries this text; measured at edf5e283 (the same
kernels), AC, pack `DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw`:
- Kernel (`sushi-ubench run dsv41.picks_span`, quiet, 9 rounds, median ms): packed span 256 3.2 to 1.7, span 128 1.7 to 1.0
  (`dsv41.attn_span`, bf16 rows: 256 x 512 picks 3.3 to 2.2, 128 x 512 1.9 to 1.1, window only 1.1 to 0.9).
- Resident 32K prefill (`--drop-expert 128 --ssd-budget-gb 94`, one boot an arm, same binary, `taskpolicy -a`, fans max, QUIET): profiled
  1294.1 to 1494.2 tok/s, last full chunk (pos 28672) `core` 536.4 to 320.2 ms and total 1530.3 to 1335.1 ms (mean of the 12 full chunks
  `core` 482.7 to 278.8); unprofiled 1407.6 to 1604.4 tok/s (+14.0%).
- KLD (`sushi kld compare`, 8-category fixture, `--tokens 512 --ctx-size 8192`,
  `MLX_ENABLE_TF32=0`): to-first-EOS 0.18575 (88.51% top-1, 7775 positions) against the recorded 0.1843 (published) and
  0.1853 (same-binary live check); per category code 0.0352, math 0.0593, reasoning 0.1158, design 0.1651, wikitext 0.2815,
  multilingual 0.2736, story 0.4878, stem 0.0963.
- Pack revision 2.0 (8-category fixture, the settings above, release binary `62184462` at `75996eda`): to-first-EOS 0.15760
  (89.13% top-1, 7775 positions); code 0.0284, math 0.0480, reasoning 0.0897, design 0.1468, wikitext 0.2545,
  multilingual 0.2349, story 0.4052, stem 0.0786.

`SUSHI_DSV41_COMPOSED=1` (a diagnostic, read at load) runs the op chains instead and the load logs
`[dsv41] fused kernels on|off`: the teacher arm of the KLD A/B. The hyper-connection kernels run at 1024 threads a
threadgroup and halve it at load where the GPU caps them lower (`probeHc`), which also compares `sushi_hc_expand` with the
chain on random streams and leaves it off where they differ.

The f32 matmul and `quantized_matmul` of MLX carry noise the kernels do not (about 3e-5 of the peak on a decode FFN), so
"closer to the f64 truth than the chain" is the bar wherever the sum order differs; a kernel that changes f32 sums
changes output at rounding level and rides the KLD gate with the first real checkpoint run. On the tiny model the
fused and composed GPU arms agree to the GPU matmul noise in the first layers; past them a routing near-tie flips an
expert, so only the logits' direction is held (`dsv41 fused`).

## Gaps against the reference

- The reference fake-quantizes the INPUT of every linear (`act_quant`); the forward does not. Upstream mlx-serve skips it
  too. Whether it moves KLD is unmeasured.

<a id="dspark"></a>
## DSpark

The release's drafter: three sliding-window stages (`mtp.0..2`, window 128, rope theta 10000 and no YaRN, 128 routed
experts top-3 and a shared expert each) that draft a block `[t, noise x 4]` in one pass. A request drafts unless it carries a forced call
(`dsv41_dspark.drafterEligible`, MTP's rule); those decode serially (`gen.drafter_on` is false and its ticks are plain). A grammar or JSON schema drafts too
([below](#dspark-grammar)). A repeat or
presence penalty shifts the verify rows by the ids before them (`penaltyShiftRows`). A thinking bound
(Anthropic `budget_tokens`, `reasoning_budget_tokens`) is checked between rounds, and a round verifies at most the thought
room left, so it fires at the token serial decode fires at; the closer is committed and DSpark rounds go on for the answer.
A sampled request verifies the same block: the drafts are argmax tokens, a point mass, so each is kept with probability
p of the temperature/top-k/top-p filtered row and the first reject draws from the residual (the bonus draw on a full
accept), the serial sampler's distribution (`Generator.dsparkSampledVerdict`, MTP's `mtpBatchedAcceptGraph` and
`exactPrefix`).

- **Inputs.** The mean over the 4 hyper-connection copies entering layers 37, 38 and 39 (after Engram), concatenated,
  goes through `main_proj` (fp8) and `main_norm`; each stage projects that stream through its own `wkv`, key norm, rotary
  and fp8 round trip into a 128-row ring of committed positions. A stage attends over its ring and the 5 block rows,
  with no causal mask inside the block (`dsparkAttention`: `attnCore` under an all-true band).
- **Heads.** The last stage's collapse is normed and read through the TRUNK head; each position adds the Markov bias
  `embed[prev] @ head^T` (rank 256, f32) and its argmax is the next position's `prev`; the confidence head reads
  `[collapsed stream, markov embedding]`. `draft(m, t1, with_heads)` returns the picks, and the biased logits and
  confidence when asked; both are pinned to the reference (`ds_*` in the fixture, QAT off to 1e-4/2e-3 of the peak, QAT on
  to a cosine over the reference's own main rows).
  On a GPU stream a position is one kernel and a small reduce (`kernels.markovStep`): a thread a vocabulary row reads
  the head as stored (bf16, 66 MB a position where the f32 copy a matmul took was 132 MB), adds the trunk row, and
  each threadgroup keeps its first maximum; threadgroup 0 also writes the confidence logit. The previous pick stays on
  the GPU from position to position. `sushi-ubench run dsv41.markov_chain` (block of 5, release geometry, arms
  interleaved in one process, `7f726d0d` plus this change): the op chain 1,505 us (1,421 to 3,128), the kernel 894 us (848 to 2,083). The
  fast bench on the same tree against `7eb2da99`'s cells: code 8k, the same round mix, draft 2.9 to 3.1 ms a round
  against 2.6, 96.6 / 97.0 against 99.4 / 99.5 tok/s; prose 4k 52.5 against 53.3, 8k 57.5 against 58.3. A draft is a
  proposal: its scores differ from the op chain's in the last bits (another sum order), the text does not.
- **State and entries.** The model and its expert streams are `dsv41_state.State`, `Trunk.arch_state.dsv41`; shared code
  reads them through `dsv41_state.modelOf` and `stqExpertsOf`. A round calls `dsv41_serving.dsv41DraftImpl`, `VerifyImpl`
  and `FinishImpl` directly: the trunk has no DeepSeek method. `State.deinit` calls `Model.deinit`, which frees the model
  itself, and destroys the streams without a `deinit` of their own (a `Stream` holds no resource; the engine is the
  trunk's `expert_stream`): both are intended. DeepSeek has no draft head: `lmHeadForDraft` refuses by name, and no
  caller reaches it (DFlash2 is not one of its drafters).
- **A round** (`Generator.nextDrafterRound`): draft from the pending token, verify `[t1, drafts]` as one chunk through the
  normal forward and the streamed experts (`dsv41_forward.verify`), keep the longest prefix the trunk's own masked argmax
  agrees with plus the argmax after it (`finishVerify`). The chunk is cut to the tokens the budget still allows.
- **Rollback** (the model's own state, no capture): the backbone rings hold 16 rows of slack (`ring_slack`), so a rejected
  row never overwrites a row a later query reads; the compressed rows and index keys roll back by their row count; an open
  pooling group is re-cut from the concatenation the verify saved; Engram history is truncated; the stage rings take the main rows of the
  kept positions only. The tests check every accepted count 0..block against serial decode, then a second round, then the next draft.
- **Grouped DSpark** (`group_sched.Runtime` bound by `dsv41_sched.zig`, `dsv41_forward.draftBatch`, `finishVerifyJoined`): when two or more
  slots decode together (`rows_company_min = 2`), eligible DSpark slots draft in one batched stage + shared LM-head
  pass (`draftBatch`, using NAX `attnDsparkNax` + `linearRope` + `kvRow` in `dsparkAttention` and batched Markov
  `kernels.markovStepBatch` / `dsv41_markov_row_batch` for `M = 2..8`, `R <= 256` to stream the Markov head once per step across active slots), verify rows are allocated across slots by calibrated marginal-gain confidence knapsack
  (`group_spec_policy.allocateGroupWidthsWithCensus`, pruning low-confidence or non-finite-confidence slots to 1 plain row with zero rollback overhead while concentrating
  rows on high-confidence slots), all slots verify in one joined trunk forward and one joined `finishVerifyJoined`
  main-row commit (disarming verify rollback on completion), guarded by per-model `dsv41_state.State.group_sched`
  (`group_spec_policy.GroupSchedState` uses base, row and draft priors of `24 / 2 / 4.5` ms resident and
  `35 / 5 / 5` ms streamed, plus per-concurrency `gates[n]` with `observePlainBatch`,
  `.plain`-episode `reprice`, zero-token verify guard, and `resetGateOnBatchChange`). Cooperative fill-wait hosting runs via `dsv41_sched.allowsHostedNarrow` in the per-model narrow
  arena without releasing tail lease, `group_sched.batchAllowsLmHeadNax` opts into NAX LM head projections when eligible
  (NaN-safe for `temperature`/`top_p`/`min_p`, paired with `lm_head_nax` plan probes in `dsv41_plan`), and `group_sched.Runtime.evalGroupVerdicts`
  (exported via `dsv41_sched.evalGroupVerdicts`) evaluates all verifying
  slots' verdicts in one batched scope + single `mlx_eval` wait (`dsv41.joined_decode`, `dsv41.joined_shape`, and
  `ubench_experts.zig` in `src/dsv41/ubench.zig` cover the joined/expert microbenches).
  - Resident loops scale base and row priors by layer visits divided by backbone layers. Resident row samples
    are capped at 2.5 times the larger of the prior and current estimate. After 16 plain observations without a
    dense verify fit, inflated row costs drift toward their priors by 8% per plain tick. Final width selection
    includes a completed draft's elapsed time in both alternatives while keeping measured plain timings intact.
  - **On the plans a grouped tick is narrow executions on the arena** (`dsv41_plan.groupPlanned`: the plans measured
    the load's joined rows, and a block's verify rows fit a request's logits blocks): the batch draft
    (`runDraftBatch`), the joined forward with each request's rows in its own logits block (`runJoined`, as a plain
    joined tick), each verifying request's verdict as one execution of the sample plan its mix names (as a serial
    round's; the first waits on the forward), and the joined finish (`runFinishVerifyJoined`). The tick enters no
    wide phase and asks the dynamic pool nothing, where it ran whole before. A tick the plans do not hold still
    takes the wide region, with one batched verdict eval (`verdictBegin` + one `mlx_eval`).
  - **One description of a tick sizes the region and makes the pipelines** (`dsv41_plan.GroupTicks`, bounded as the
    scheduler bounds a tick: a block beside another request, a draft that leaves every request a row).
    `widest` measures the narrow region (`record`): at every count of verify blocks the joined rows split evenly and
    front first, the finish keeping one row and every row, and the widest draft at every count of drafting requests,
    at the deepest position and at the one whose pending rows fill a compress group. `covering` is the load's warm
    of grouped ticks (`makeGroupPipelines`, from `warmOwnRows`): dry executions with `core.dry_makes`, which make
    each pipeline a dispatch names and run no forward ([engine-own-forward](engine-own-forward.md#dry-makes)). A
    kernel is made by a count of the tick, so it takes every total of rows at every count of requests, every count
    of kept rows at every count of blocks and every total of draft tokens at every count of drafting requests, at
    both depths and at a window not yet full. The load logs it: `[dsv41-plan] grouped DSpark warm: N pipelines from
    M dry executions in T ms`. It replaced a hand-written warm of one two-request verify, which left the first
    served grouped tick to compile inside a request.
  - **Dry probes do no SSD Engram prefetch, cap `st.hist` to `max_ngram`, and seed verify finish state directly**
    (`prefetchEngram`/`prefetchJoinedEngram`/`aheadEngram` return early in `.dry`, `dryState` sizes `st.hist` to
    `@min(n, max_ngram)`, and `seedDryVerify` binds `v.pend_*`/`v.mh` from dry fixed owners instead of running a
    full trunk forward in `prep_rec`).
  - Guards: `a warmed DeepSeek load runs grouped DSpark rounds of three requests on its plans and compiles nothing
    in them`; `three DeepSeek DSpark requests decoding at once` (tokens equal solo's, every tick on the plans);
    `dsv41 plans: the pipelines made for grouped DSpark ticks from the plans cover every way a tick splits` (every
    split, kept count and draft, at 3 to 7 joined rows and the load's own, on the tiny fixture: the oracle for
    `covering`, which a new kernel keyed by another count of the tick must be added to).
- **Memory.** Resident, always (`dsv41_source.dsparkBytes`): 3 x 128 mxfp4 experts are 7.2 GB, the stages' trunk tensors
  0.58 GB and the two Markov tables 0.13 GB (both as stored, bf16), about 7.9 GB out of the `--memory-budget-gb` budget's expert cache. The state bill adds the
  stage windows and the backbone slack (`Config.stateFixedBytes(true)`). The load is exact against the arrays the model holds
  (`dsparkHeldBytes` test), so the earlier "3.7 GB" figure of the audit was low by the experts' scales and half the experts.
- **Wiring.** The checkpoint's DSpark is the model's MTP head: `MtpHeadRef.dsv41`, kept under streaming
  (`admission.streamedMtpHead`, its `streamed_mtp_head`) when the pack ships the stages (`dsv41_source.shipsDspark`), so the engine-default MTP
  is on and `--no-mtp` / `mtp: false` drop it. `--mtp-min-depth` / `--mtp-max-depth` bound the verify width (below); the block is fixed at 5 drafts.
  The boot line reads `[spec] DeepSeek-V4.1-Flash decodes with DSpark (...)` or `... plain ticks (...)`, and a request that
  drafted logs `[spec-stats] mode=dspark` with acceptance, draft and verify ms.

- <a id="dspark-grammar"></a>**Grammar** (`row_grammar.zig`, `dsv41_dspark.drafterConstrainedEntry`). Each verify row takes the mask serial decode builds
  after the drafts before it (`row_grammar.plan` walks a scratch copy of the JSON grammar and reasoning state over the drafts), so the
  masked argmax of a row is the serial token and a greedy request emits serial's tokens; a sampled one draws from the masked, filtered
  row. A draft its row's mask forbids ends the chunk there, and so does one serial decode answers by forcing the boundary (EOS or pad
  inside the reasoning). While a schema waits behind the reasoning close the rows carry only the reasoning mask (it excludes the
  tokens that would close with a payload the schema rejects); past the close, the JSON mask. The pending token is judged at the next
  round's start as serial decode judges a sampled one (`drafterJudgePending`), and a serial tick (`next`, the loop guard's forced
  boundary) first emits it (`drafterEmitPending`). `[spec-stats]` adds the host `mask_ms` per round and the serial ticks. A channel-header
  protocol or an opener choice keeps the request serial (`Constraint.rowsDraftable`).

- **Verify width** (`src/drafter_rows.zig`, `spec_dispatch.nextDrafterRound`, bound by `arch/spec_dispatch.zig` to DeepSeek's `spec_rounds` in `dsv41_dspark.zig`). A round verifies the first R rows of its 6-row block (t1 and R-1
  drafts; the draft is greedy, so a shorter verify keeps exactly the tokens a longer one would have kept up to R) and R=1 is a plain
  step with no draft. R maximizes expected tokens per ms, `E[tokens(R)] = 1 + sum_i prod_{j<=i} p_j`, over the cost of the round
  (`dflash_policy.chooseRows`). `p_j` is the confidence head's logit through a sigmoid and the per-bin calibration of
  `dflash_policy.Calibration`, seeded with the identity (the head is a calibrated probability: bins of it measured 0.26 for
  0.1-0.2, 0.61 for 0.5-0.6, 1.00 for the 287 positions above 0.9, and the conditional rate is flat across positions, so one
  calibration serves all five). The cost is `plain + step * (R-1) + draft` for every R, the one-row round included: `rows` runs on
  a block already drafted, so the draft is spent whatever R is and a dismissed block is not a free plain step (a break-even second
  row then needs `p > (draft + step) / plain` only against drafting at all, which the back-off below judges). Plain and step come from
  the request's own rounds, each moving a bounded share per sample (a cold expert cache cost 100-250 ms for a one-row step and 2 s
  for a first wide verify, and the unbounded fit it replaced never chose a wide verify again), the step drifting back to its prior
  (9 ms a row, plain 28 ms) while unmeasured. On streamed loads (`prior >= 5 ms`), drafts that lose back the next ones off: `Policy.edge`, a decayed mean of
  `(1 + accepted) * plain - (draft + verify)` ms per drafted round, turns negative and the next drafts owe plain steps 1, 2, 4 .. 16,
  cleared by a round that pays; resident loads (`prior < 5 ms`, shared across DSV41, Hy4-Flash, and Step-5 resident priors) disable `fast_backoff` (`resident_gate_cfg`) so bimodal prose miss streaks do not spiral into plain rounds while `EpisodeGate`'s 8-round window verdict + `episode_reprice` still gates genuinely unprofitable regimes off cleanly. PLD-extended stage rounds (`rows > 1 + stage_conf_len`) skip `CopyBackoff.observeStage` (avoiding stage-price contamination) and never count toward `draft_ladder` demotion when all neural prefix drafts are accepted (promotion and hold-band streak reset still apply). One dismissed block does not back off: blocks are bimodal (on the sweep prompt 26% accept
  nothing and 24% all five), the next block pays whatever happened between, and the earlier per-block rule (R=1 owes the next
  `period` plain steps) turned 25% dismissals into 55% one-row rounds once the verify got cheap (replay of the sweep's 68 blocks
  through the policy: 44.8 tok/s with it, 50.4 without; the gate ended 12-18 ticks of 3000 either way). Live (the shipped STQ pack, budget 110, `--ctx-size 65536`, one A then one B, die under 50 °C, commit c42b60a5): the 5.4k harbour prompt 45.1 -> 47.9 tok/s, a novel story 44.0 -> 47.6 (the old rule made 590 of 595 rounds plain there, the new one drafts a third). On an STQ pack greedy text is the same at every round-width mix (exact greedy, below): a row has the same bytes at every verify width. The stop switch is GLM's
  (`spec_cost_gate.zig`: 8-round windows against a probed plain step, 5% margin); the plain step is the 1-row round, so the state
  is the engine's and no other drafter runs. The probe prices the plain step once, from three ticks at rounds 8 to 10, and goes stale within a request when the streamed experts of a new text load and every forward slows: on the first run of a prompt rounds paying 16 to 20 ms a token read as losing against a stale 18 ms and the switch sent 64 tokens to plain steps (195 rounds, 71 plain; 1158 mJ a token against 916 for the same text a request later). A trip now prices the step afresh from the stretch's own second and third plain steps (`Policy.reprice`, fields of the gate only) and ends the stretch there when the window that tripped pays against that price; a window that loses keeps the full stretch. Greedy text and a seeded sampled request's text are unchanged by the mix (hashes cb93dccdc327442f and 7c4c6064b1a58645; the seeded one was measured with MLX's keys, and on Sushi Cooler a seed gives another text). `erun` by position, 1.75bpw STQ, budget 108, M5 Max, AC, GPU lock, 11:35 binary on 2146f69b: the first greedy request 195 rounds / 71 plain / 55.5 tok/s / 1158 mJ a token becomes 151 / 9 / 59.1 / 1105; the cached repeats are 135-136 rounds, 3 plain, 69.0-69.8 tok/s, 915-927 mJ against 69.6-71.2 and 891-916 on main (the same code spreads 878-939 between loads there). What remains of that request's gap to its repeats is the cold experts (verify 36.9 ms against 34.6), not the switch. Sampled requests use the same choice and the acceptance rule above (a 1-row round draws
  its token from the filtered row). `--mtp-max-depth n` caps R at n+1 and `--mtp-min-depth n` floors it at n+1 with no plain step or back-off below it (equal values pin R; a depth past the 5-draft block is refused at load by name; `--mtp-min-depth 1` is the default). `model-settings.json` has no depth keys. `SUSHI_DSV41_DSPARK_ROWS` forces or sweeps R. The adaptive R follows measured ms. On the MLX
  route (`--ds41-mlx-engine`) the shipped pack's draws are not byte-exact at every width, so a seeded sampled request there
  (and a greedy or seeded one on the release's FP8/FP4 layout on either route) verifies at a fixed R=3 (clamped to the
  depth flags), and a seeded sampled one draws each row with the key of the position it predicts: its text is
  the same on every repeat and streamed or not (live, STQ 1.75bpw: three runs byte-identical with and without a reasoning
  budget; 52-60 tok/s against 52-63 adaptive, which repeated nothing). On Sushi Cooler with an STQ pack (`Model.widthExact`) a row is the same bytes at every width
  and the key is the engine's own (`random.drawKey`, a host mix of the seed and the position; an unseeded request
  takes one root from the OS, `SamplingParams.draw_root`), and the request's first token and every serial step draw it too, by
  the same kernel as a DSpark row (`sampler.engineDraws`, [the rule](server-http-apis.md#sampled-draw)), so a position has one
  key and one draw whoever makes it: a seeded request there keeps the adaptive R and the copy rounds, and its text is the same
  at every round mix (live, STQ 1.75bpw, budget 108, M5 Max, AC, GPU lock, a captured 28k agent turn with thinking and tools at
  temperature 1, seed 7, main a954450b against the change: one hash, b22d70501b065947, from the fixed width twice, the adaptive
  policy twice, a forced R=6 and the width sweep; 653 rounds of 3 rows against 793 and 757 adaptive ones, which is 43.2 against
  46.1 and 46.8 tok/s when each run's rounds are priced with one boot's verify ms by width, the second boot having run every
  identical forward 26% slower). A serial request and a round request of one seed are two texts, because a one-row decode and
  a one-row verify differ in the last bits of their logits on the tiny fixture; each repeats at every mix of its own kind. A
  seed gives another text than on the MLX route, which keeps MLX's keys. Unseeded and greedy requests keep the adaptive R on
  either route.
- **Verify cost** (an STQ pack, M5 Max, `taskpolicy -a`, budget 88, one boot, attention arms interleaved, trimmed means, ms per
  verify): `v(R) = v(1) + step * (R-1)`, v(1) 37 / 42 / 53 and step 12.5 / 13 / 13.5 at 1k / 4k / 16k of context; the 6-row verify
  of today's fixed block is 106 / 106 / 110 ms against a 37-53 ms serial step. The routed experts are most of the step: a pick is its
  own GEMV (26 ms of a profiled one-row layer stack to 69 ms at six rows), the shared expert and the engram add ~1.5, and
  the trunk linears and the router do not grow. Rows 2..16 take the decode attention kernel (it already read a row per
  position and picks); against the composed ops that saves 0-6 ms at 1k-4k and 10-13 ms at 16k for 3-6 rows (a boot-to-boot A/B said
  10-60 ms and was the boots; interleave).
- **Speed** (same prompts and boot class, warm second pass, decode tok/s; `--no-mtp` serial / fixed 6 rows / adaptive): copy 1k
  27.5 / 41.0 / 48.9, copy 4k 27.4 / 45.5 / 47.8 (verbatim copy of the first 60 lines of a document), thinking 4k 27.6 / 35.0 / 45.6,
  novel story 1k 27.6 / 17.3 / 28.4, story 4k 28.1 / 19.2 / 27.3. The fixed block loses a third on novel text because it pays six rows
  for about 1.3 accepted tokens; the adaptive round matches serial there (the drafts of a novel text are worth about what their rows
  cost) and takes 70-90% of the rounds as 1-row steps. A one-row step through the verify path decodes at 32 tok/s warm at 1k, 4k and
  16k, above the 27.5 of `--no-mtp` (different boots: unconfirmed).
- **Exact greedy costs nothing measurable** (base `1aececf3` + the exact route, the knob on against off in one binary; the shipped
  STQ 1.75bpw, `--ssd-budget-gb 108 --ctx-size 65536`, `taskpolicy -a`, GPU lock, QUIET, fans max, die under 50 C at each boot, one
  boot per arm and kind, A then B; a ~4.9k-token code prompt (a Zig source review) and a ~4.0k-token prose prompt, 600 greedy
  tokens, second pass of each; forced `SUSHI_DSV41_DSPARK_ROWS=sweep`, verify ms trimmed means of `[drafter-round]`, ~30-40 rounds a
  width). A = arms that sum by width (`SUSHI_DSV41_DSPARK_EXACT=0`), B = exact (the default):

| R | code A | code B | delta | prose A | prose B | delta |
|---|---|---|---|---|---|---|
| 1 (plain step) | 22.4 | 22.7 | +0.3 | 22.1 | 22.2 | +0.2 |
| 2 | 32.0 | 31.6 | -0.4 | 31.3 | 31.3 | 0.0 |
| 3 | 38.0 | 38.2 | +0.2 | 36.6 | 36.4 | -0.2 |
| 4 | 46.3 | 45.7 | -0.5 | 43.5 | 42.9 | -0.6 |
| 5 | 53.1 | 53.4 | +0.2 | 49.3 | 49.2 | -0.2 |
| 6 | 60.9 | 59.8 | -1.1 | 56.1 | 56.0 | -0.2 |
| 8 | 77.6 | 74.3 | -3.3 | 68.6 | 68.6 | 0.0 |

  The plain step costs +0.3 ms (1.3%) with NAX at one row; the wider rows are unchanged to within noise (the head's SIMD arm
  gains a little at 2 to 5 rows). Adaptive decode, warm second pass: code 60.7 / 64.5 tok/s (A / B), prose 46.9 / 46.5; the texts
  differ, so each arm's acceptance differs (code 84% / 88% of drafts), and the numbers are within what the text moves. Text: B is
  byte-identical over three repeats of a request and equal between the forced-width sweep boot and the adaptive boot; A differs
  between its own repeats and between its sweep and adaptive boots. `--no-mtp` serial: 49.4 tok/s code, 48.7 prose (20.2 and
  20.5 ms a token), text identical over repeats and not equal to DSpark's. The plain DSpark step is 22.4 ms, 2 ms above serial.
- **A one-row round is the serial step.** It opens no verify (nothing to give back), and the stage windows' commit
  (`commitMain`, per row, never batched across rows: the 1-row and multi-row `main_proj` arms may differ in bits) is left
  lazy and submitted when the next pass begins, instead of a second host wait after the verdict. Greedy text of a forced
  one-row run is byte-identical to `--no-mtp` over 600 tokens with `SUSHI_DSV41_DSPARK_EXACT=0`; by default its trunk takes the NAX arm
  (exact greedy, below) and can part from `--no-mtp` at a near-tie. Measured on `353f8f79` (shipped STQ 1.75bpw, `--ssd-budget-gb 108
  --ctx-size 1000000`, 4754-token prompt, 600 greedy tokens, first request of a cold boot, lock, QUIET, fans max, die 49.5 C,
  `taskpolicy -a`): forced one-row 21.8 -> 21.2 ms a token (verify median 21.4 -> 21.0) against 20.9 serial (`d57f8ea8`, other
  boots, so unpaired); adaptive 62.5 -> 63.8 tok/s. What is left (~0.3 ms) is the commit's own GPU time plus the 7.9 GB
  DSpark residency taken out of the expert cache, which `--no-mtp` does not pay (not separated).
- **Queued routed chains and paired verify rows** (the shipped STQ 1.75bpw pack, M5 Max, budget 110, `--ctx-size 65536`,
  `taskpolicy -a`, one A then one B per boot, die under 50 °C, a 5.4k-token prompt, 600 greedy tokens; base main `0e165e29`):
  `--no-mtp` serial 31.7 -> 39.8 tok/s (28-32 -> 22-24 ms a token), greedy text byte-identical. A Metal trace of the
  serial step before: GPU busy 61%, one idle gap of ~280 us per layer (~110 us host turnaround, ~170 us from commit to
  GPU start on an empty queue); with the queued chains 72% and ~16 gaps a token (38.4 tok/s), and with the head, Engram
  layers, DSpark commit and rebuild cap no longer settling first, 39.8. Verify ms by forced R (DSpark
  sweep, same prompt, text byte-identical across arms) before / after: R1 36.8 / 24.9, R2 47.5 / 36.4, R3 53.8 / 44.0,
  R4 63.2 / 53.5, R5 72.0 / 61.9, R6 80.5 / 68.2, R8 97.6 / 84.9. Pairing rows that share an expert gives 3-7% of that at
  2-8 rows. 200 MLX ops per command buffer instead of 50 changed nothing (28.3 vs 27.8 tok/s).
- **Serial decode 39.8 -> 46.5 tok/s** (same pack, settings and prompt as above, base `4132a1db`, lock, QUIET, fans max, die
  under 50 °C, `taskpolicy -a`; the 600-token request twice after the warm request, greedy text byte-identical in every
  arm). A Metal trace of a plain layer puts it at ~508 us of GPU: routed chain 160 (48 MB, ~300 GB/s, ALU-bound by the PAIR1
  decode), shared expert 54 (17.7 MB), wq_b 48 (21 MB, ~450 GB/s), wo_a + wo_b 89 (38 MB, ~410 GB/s), attention core 41, gate
  18, the hyper-connection stages ~40, the rest under 20 each. Three changes: the one-row routed chain prepares its pair input
  and SwiGLU mid once (-23 us a layer); the attention output's fp8 round trip rides the attention kernel (-10 us a layer,
  one dispatch fewer); the load-time warm fills each pool with its most used experts (above). First request 40.8 -> 43.3
  from the first two, 43.4 -> 46.5 from the warm; the second request, with no cache misses, runs 46.8 -> 50.2. What is left
  is the misses of a first request (each rebuilds the layer and the successor: +1.0 to 1.7 ms) and kernels at their
  floor: the attention core is bound by its per-row softmax (unrolling the row loads or reading the packed fp4 rows in place
  ran 2x slower), trunk weight prefetch under the small stages gained nothing in a process bench, and the rows geometry
  policy is within 2-5% of the best of a sweep.

- **Copy rounds** (`nextDrafterRound`, `mtp_lookup.matchBest` / `copyLen` / `CopyBackoff`, the MTP lookup's index): when the committed tail
  plus t1 matches 16 or more tokens earlier in the prompt or output (the best of the last 8 occurrences) and the continuation
  outruns the stage block, the round verifies the copy and skips the stage draft. A copy round is as wide as the widest
  verify whose rows are the one-row step's bits (`Model.exactVerifyRows`): 16 rows on a machine with matrix units
  (`Model.arm(.verify)` takes the wide exact arm past `PROJECT_ROWS_MAX`; [a row alone](#prefill-width)), 8 without. A
  round past 8 rows does not queue its routed chains (`route_spec_rows`, below): with them queued a 16-row round gained
  nothing over two 8-row rounds. Release pack, `--ssd-budget-gb 108 --ctx-size 1000000`, greedy, no thinking, 800 tokens,
  each load from a box under 50 C, main `148c4059` (8 rows) against this change: echo of a 2.4k-token doc 104.5 / 107.5 /
  103.8 against 114.8 tok/s, an identifier rename over a 4.4k-token file 106.6 / 106.6 / 105.2 against 117.1; 48 of 55
  rounds at 16 rows, every draft accepted, the text's hash equal. The greedy request after them keeps its round mix
  (52.3 against 52.0 tok/s). A backoff skips copies that lose to the stage rounds on ms per token, a doubling stretch
  up to 16 matches, and sizes a copy to what copies have landed plus 2.
  A round goes past 8 rows only after copy rounds landed whole in a row (`CopyBackoff.wide_after`: 2, doubled to at
  most 16 by a wide round that missed, back to 2 by one that landed whole). A row costs about the same in either
  pass, so a wide round saves one pass's fixed cost when it lands whole and loses about a narrow pass when it misses:
  on the release bench's code corpus a 16-row round landed whole one time in three even after two whole 8-row rounds
  (114 to 132 ms a 16-row round against 59 to 64 ms an 8-row one), and "the cap after one whole round" cost its 8k
  cell 86.4 / 89.4 tok/s against 95.5 / 94.7 under this rule (main `771cbaca` against the rule, each load cooled
  under 50 C, `sushi bench --code-only --rungs 4k,8k`; 4k 91.9 / 92.4 against 92.3 / 92.4, one 16-row round a request
  where there were five). The echo and the rename keep their 16-row rounds (47 of 55): 117.3 and 119.9 tok/s, the
  text's hash equal. The rule reads acceptance only, never a clock, so a request's round mix repeats.
  Greedy text is byte-identical on and off. Design after
  CommunityServe/plugins #15 (@STRML, MIT). Pack `DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw`, `--ssd-budget-gb 108`, greedy, no
  thinking, 800 tokens, main + copy arm `aacdc607` ReleaseFast, GPU lock, fans max, `taskpolicy -a`, arm off by a temporary env knob
  (since removed), decode tok/s off (two boots) vs on: echo a 2.0k-token file 64.0 / 68.1 vs 80.6 (+22%), rename an identifier in a
  4.1k-token file 81.1 / 79.6 vs 96.3 (+20%), free prose 46.4 / 46.0 vs 46.6 (flat, no copy round), echo of a 9.6k-token tool result
  78.3 / 79.2 vs 89.1 (+13%). The copy rounds were 95-97 of ~104 rounds a request at 8 rows, 665-679 of 665-679 drafts accepted;
  the text md5 is equal on and off for all four prompts. The stage rounds already accepted 98% of drafts on those echoes (2.9-3.8
  tokens a round at 6 rows), so the gain is the wider verify, not a better draft.

- **Expert prefetch** (forwards of 2 to 16 rows, i.e. DSpark verify; a one-row step does nothing extra): a missed expert
  rebuilds its layer (~1.9 ms), and 6-9 of 40 layers did per R4 round. A layer's router input (V1) times the gate matrix of
  the layer `d` = 3 ahead ranks its experts, and the first uncached of each row's top 12 is read ahead of the layer. On the
  diag build (perf/dspark-picker `c42b60a5`, forced R4, reqC, 600 tokens) the first uncached of each row's top 8 at d=2
  covered 40-49% of the experts that missed at 1.0-1.3 reads a layer, but the experts it reads also serve the next passes:
  layers with a miss fell 43-46% with the reads completed ahead (0.7 reads a layer). The layer's output stream as the
  predictor is only 3 points better for ~8 more ops; recency and frequency of the uncached experts cover 1-4%. Timed on that
  base, 4 fill workers: forced R4 round 59.0 -> 53.2 ms (46.4 -> 51.5 tok/s) at d=3, top 12 (d=2..4 and top 8 within 1 ms;
  2 workers 55.8 ms, more than 4 nothing). The predictor costs ~0.9 ms a round at R4 (a 7.9 MB f32 gate read a layer). At one
  row it measured 41.0 -> 42.4 tok/s on a cold cache but lost on a warmed one (46.6/49.8 -> 46.0/46.1 on main `d810c50c`), so
  a one-row forward is left alone.
  Off by default (owner call): it paid only at `--ssd-budget-gb 90` on the M5 (+6.6% P2); it ties at 75 and 108, and at 60 demand
  fills leave it no credit; 65 is the tuned cap to turn it on.
  Metered by `--ssd-prefetch N` (0..100, default 0; `dsv41_serving.startExpertPrefetch`, decided once at load). At N > 0 on a
  streamed load, before the cache warm, `Engine.probeReadRate` reads random uncached experts through the serving pool, k = 2, 4 and
  8 a layer across the layers for ~50 ms each (~150 ms), restores the caches and counters, and takes the best rate as this Mac's
  maximum; the load logs `[dsv41] expert prefetch on: N% of X.X GB/s (probe k2/k4/k8 a/b/c GB/s)`. N = 0 creates nothing (no probe, hook,
  workers or buffers) and logs `expert prefetch off (--ssd-prefetch 0)`. The prefetch spends a credit (`prefetch_plan.PrefetchCredit`):
  each forward grants `N% x max rate x wall - demand fill bytes` (never negative), the unspent grant carries at most one round, each
  job (a layer's prediction) may spend its share of the grant over the target layers plus what earlier jobs left, and a read is one
  whole expert. A job reads the experts its rows want in the order of `rankWanted` (rows wanting it, predicted router score, earlier
  row) until the credit stops, and while the credit cannot cover one whole expert no prediction runs at all; `[expert-stream] prefetch:` counts the skipped. Why: uncapped, the prefetch adds reads that compete with
  the misses a route waits for, and where the SSD is the bottleneck it loses. Sweep on scratch `87a5b11a` (main `bd59796c`; adaptive
  DSpark, legacy STQ-1.75bpw pack, ReleaseFast, `taskpolicy -a`, GPU lock a boot, greedy md5 equal in 32 requests), P2 (rename in a
  4129-token file, 800 tokens), `--ssd-budget-gb 90`: prefetch off 75.95 / 74.27 tok/s, uncapped 71.32 (-5.0%), a cap of 2 experts a
  layer (the scratch's stand-in for the credit) 80.60 / 79.46 (+6.6%); a read budget at 0.80 of the rate loses, 0.50-0.65 wins; at 108 every arm is within +-2%, at 75 the cap of 2
  ties. The earlier forced on/off numbers (60: -8.5%, 75: -13.7%, 90: -6.7%, 108: +3.8% for P2) were uncapped. Probe on that box:
  k=8 reads 9.3-9.7 GB/s (k=2 about 9.2, k=1 7.3-7.9), which the cap 65 was calibrated against. The shipped credit, code `adb62d21`
  (same pack, adaptive DSpark, `--ssd-prefetch 65`, then the default, ReleaseFast, `taskpolicy -a`, GPU lock, fans max, one boot each, greedy md5 equal
  to the scratch runs): at `--ssd-budget-gb 90` the probe read 8.9 / 8.8 / 9.2 GB/s at k=2 / 4 / 8 (65% of 9.2), P1 35.32 and P2 79.25 tok/s
  (rows a forward 1.09 / 7.28; prefetch 509 jobs, 635 experts read and 1602 skipped for lack of credit by the end of P2); at 60 the probe read
  8.7 / 9.0 / 9.1 (die 57 C at the start), P1 28.37 and P2 37.97 tok/s, only 141 jobs queued over P2's ~110 rounds because demand fills
  the budget and no prediction runs. Another binary and boot than the scratch rows (P2 off 75.95 / 74.27 at 90, 38.40 at 60). Lost, kept out: one-row prefetch
  (-4 to -12% at 60, the host waits), LOWAGE (reads doubled), CANCEL (never fires), d=2, a wider set; skipping when warm and a cheaper
  predictor are worth under 0.5%.

Differences from mlx-serve: the attention-output fp8 round trip stays (upstream drops it), the verify block takes the same
masked argmax as serial decode, and a verify is not split from the draft with a host sync per Markov step (the chain is
one lazy graph). Gaps: a verify row is its own routed-expert GEMV where a third of the picks of five neighbouring rows
(30-40% by the `[expert-stream]` distinct-pick counts) repeat an expert (decoding each distinct expert once for all its rows is the
lever on the 13 ms step).

<a id="stq"></a>
## STQ packs

A pack with `expert_quant` and `trunk_quant` ([pack-format](pack-format.md#dsv41-stq)) serves its routed experts as
PAIR1 rate groups streamed through the expert cache (`dsv41_stream.StqStream`: each group a slot pool, the picks on the
grouped trellis chain with the clamped SwiGLU, `exl3.rate_groups`), its DSpark stage experts as resident ragged banks,
its trunk linears and head as SPEC1 banks (`dsv41_weights.Stq`, [dense linears](engine-exl3-experts.md#dense-linears)),
and its embedding through the affine row gather. The FP4 fused kernels do not engage on it (the shared expert is a
trellis bank); the FFN is the routed sum plus the shared expert, which at decode width (<= 16 rows) is one expert of the fused
trellis chain (`sharedFused`: pair GEMV, fused mid and down, reduce; the clamped SwiGLU stays in f32) and over more rows the
three linears and the SwiGLU ops; the routed decode reduce adds it in f32 (`stqRouted`), the byte-equal of a separate add.
On the route-spec queue and in the DSpark stage layers the shared expert rides the routed chain's own launches (5 fewer
launches a layer, byte-identical; [engine-exl3-experts](engine-exl3-experts.md#dsv41-shared-fused)), and so does a resident
layer's at decode widths, whose reduce also writes the new stream (`residentLayer`: its picks map to slots on the GPU, so no
host read waits for a chain to hide behind); the waiting schedule of a streamed layer keeps it a chain of its own. A wide chunk (resident or streamed) hands `stqRouted` the layer, not the finished expert: its token
prepare, SwiGLU middle and finish ride the routed prefill launches ([engine-exl3-experts](engine-exl3-experts.md#dsv41-shared-prefill)).
Trunk linears take the multi-row kernel up to 8 rows. Up to 8 rows, `wq_a` and `wkv` (and a ratio-1 KV source's compressor
`wkv`) run as one stacked launch, as do a pooling compressor's `wkv` and `wgate` (`Layer.in_shared`, `CompW.shared`,
stacked at load; each linear keeps a view of the stack for wider chunks). `dsv41 real` holds both stacks of layer 2's own
bytes to the 2e-3 bar.

Decode schedule (<= 16 rows, any pack): a layer's output, state rows and DSpark targets are submitted, not waited on,
so the host builds the next layer while the GPU runs this one. On an STQ pack the router's picks are submitted first and
the shared expert is queued behind them (the GPU runs it while the host reads the picks and fills the misses). The next
layer's picks depend on this layer, so their read is the one host wait per layer and no union slab is refilled under a
reader. `Model.sync_layers` waits at every layer instead; the two schedules gave the same bytes through hits, misses
and the union (the test went once proven).

STQ decode also queues the routed chain before the picks are read (`Model.route_spec`, `Experts.Spec`, the Qwen schedule
of [engine-expert-streaming](engine-expert-streaming.md#decode-schedule)): `StqStream.queue` takes the slot of each pick
from the layer's GPU map (expert to global slot of its rate group's pool, -1 as slot 0 where not cached) and builds the
chain at once, so the host is a layer ahead of its reads. `passLayer` settles the previous layer after submitting the
current one (`settleRecord`): `StqStream.settle` reads the picks, resolves them in the pools and returns null when every
pick sat in the slot the GPU read, else the exact sum. A miss rebuilds the layer's output (`hcExpand` over the saved
stream, `Unresolved`), restores what the successor's pass changed (`Undo`: the open pooling group, the verify copies, the
compressed/index row counts and, over several rows, the window ring, because a later row's write can land on a slot an
earlier row still reads; a one-row pass's ring slot and appended rows are written again at the same places) and runs the
successor again. Where only some picks left their slot, the settle recomputes only those (`model.stqRoutedRedo`): `queue`
keeps the chain's per-pick down planes and the shared expert's (`rate_groups.Kept`, `Unresolved.kept`, references, no
copy), each bad pick runs alone as a row of a smaller chain (prepare, pair, mid, down at its resolved slot), and the
reduce reads each slot's plane from the kept ones or the new ones and sums in the same order, so the bytes are the whole
recompute's: a plane depends on its expert and its row's input only. A settle with every pick off, or over the union
workspace (a group spilled its pool), recomputes everything. `model.spec_redone`, `spec_redo_picks` and `spec_rebuilt_picks`
count them, and the 4096th-settle log line reports the picks recomputed. Live (the served adaptive DSpark, 400 tokens of the lighthouse prompt, `--ssd-budget-gb` 108 / 60, prefetch at its default): 723 / 3539
rebuilt layers recompute 1634 of 22872 / 6057 of 39006 picks (7% / 16% of the work a whole recompute did); the text md5 equals
the whole recompute's. Decode tok/s, base `c1f23a44` vs `c8543034`, one boot an arm, GPU lock, fans max, die under 50 C at
boot, `taskpolicy -a`, fresh prefix cache: branch vs main 42.3 vs 41.7 at 108 and 25.8 vs 25.9 at 60 (a hot-box 108 pair, 69 and 75 C at boot, read 36.4 vs 40.1 and is not used), so inside the run-to-run noise (process CPU seconds were not measured; the launch count is unchanged at five): the
settle's expert work is a small part of a rebuild, whose cost is the successor layer run again. The settle itself drops from 150 to 40 us at one pick and one row
([engine-exl3-experts](engine-exl3-experts.md#dsv41-shared-fused)). The settle keeps its pick and slot buffers between layers (`StqStream.picks`, `slots`), and the layers of a pass share
the position and group-count arrays they have in common (`Shared.index`, one build per distinct key). Only the settle touches the cache, so a discarded route moves no LRU or stat. The picks of a layer
are verified against the pool before any later layer's, so a DSpark target, a verify round's rows and the state arrays
of a kept layer never come from a wrong sum. An Engram layer is rebuilt from the rows its pass read once
(`Pass.engram_rows`). A layer the stream cannot queue (resident, released, lossy pick) settles its predecessor first; a
pass that rebuilt 3 layers plus a third of those built (`Model.route_spec_rebuilds`) stops queueing. A pass wider than
`route_spec_rows` (8) queues none: each row brings six picks, and a layer's queue pays only when every pick is in the
map. Verify ms by width (release pack, budget 108: 264 of 384 experts a layer cached; forced widths over the rename
request, each load from a box under 50 C, A C C A, the repeats within 1%), queued against waiting: 20.4 / 26.8 at one
row, 28.0 / 35.1 at two, 42.8 / 49.1 at four, 57.2 / 63.4 at six, 72.9 / 76.6 at eight; a 16-row copy round 134 to 141
ms queued, 122 to 126 ms waiting. The gain is the wait a layer saves, about 6 ms a pass, and it is gone between 8 and
16 rows; the crossing was not placed more finely. A decode pass does
not wait for its embedding, and queues the head from the last layer's queued sum before settling it (a rebuild builds the
head again), so the GPU's only idle points are the logits read and the host's sampling. A pipelined one-row greedy
decode (`ForwardCtx.lazy_logits`, set by the Generator when the request reads only the argmax) takes the logits back
unevaluated, so the sampler's argmax rides the head's wait (`Model.heads_deferred`); penalties, grammar and every
wider pass keep the waited head. A DSpark verify defers its head the same way (`verify` sets `defer_head`: the round's
verdict is a value built on the logits), and neither it nor `finishVerify` waits on anything else: the stage-window rows
`v.mh` and a rolled-back open group stay lazy for the next pass's layer evaluation, so the argmax is the round's only
wait besides the layers' pick reads (`dsv41 DSpark: a verify round waits on neither ...`, `readsAt`). On the same gate (text, no tap/trace/profile, layer 0 not an Engram
layer) the forward queues the argmax, the embedding gather and layer 0 before the host reads the token
(`dsv41_forward.extendLazy`, `Model.lazy_starts`); the host then reads the token, hashes it for the Engram rows and runs
layer 1 on; the token read first or still on the GPU, the forward gives the same bytes (`dsv41 generator: a one-row decode
that hands its logits back unevaluated and queues layer 0 ahead of its token ...`, tokens and logits bit for bit, an image
id the model emitted included). The FFN's hc split
(`sf`: pre, post, comb) is a second threadgroup of the router's launch (`dsv41_route_split`) and leaves with the picks (`submitWith`,
`Spec.queue`'s `ride`), so the one-simdgroup Sinkhorn runs beside the picks and not in a buffer of its own behind the routed chain; same bytes
(`dsv41 submit`, `dsv41 route split`). Together with the picks kernel and the hc expand grid, serial `--no-mtp` decode at 4.7k went
52.65 / 51.85 -> 54.42 / 53.53 tok/s (r2 / r3, A B B A, one boot an arm, b95886f8 vs this stack, AC, GPU lock, fans max,
die < 50 C at boot, `taskpolicy -a`), same text. The bytes equal the waiting schedule's (`dsv41 stq: queueing the routed chains ...`). Kernel shapes, arms and timings:
[engine-exl3-experts](engine-exl3-experts.md#dsv41-stq).

A submit costs host CPU (a Metal command buffer), so two with no host wait between them are one: the prefetch
prediction rides the picks' `submitWith`, and the routed `out` and a DSpark target leave with the layer's end-of-layer
`async_eval`. A decode layer queues 3 command buffers when the host reads its picks (picks with the hc split, shared expert,
layer) and 1 when its chain is queued from the map: the host reads those picks only after the next layer is submitted, so they
leave with the layer's own `async_eval`. A prefetch prediction keeps the picks' early submit (2 buffers), so the prefetch is not
issued a layer's GPU time later (`dsv41 stq: a queued decode layer is one command buffer ...`, `async_evals`).
A submit stays where the host waits next: the picks and the shared expert before `apply`'s read, the exact stream of a rollback, the queued head.

| Proof (`DSV41_STQ_TINY`, a pack made from the `--geometry stq` fixture) | Bar |
|---|---|
| served vs its dense twin (every bank decoded on the host, the MLX op chains, QAT off, f32) | layers 0–1 cosine > 0.9999, logits > 0.99, prefill and decode chunks of 1, 3 and 5 rows, a cache that holds every expert and one that streams |
| vs the FP4 model it was made from | first attention cosine > 0.95 (random weights at K1.5–K4 move the experts by tens of percent) |
| greedy DSpark rounds | the serial greedy tokens (f32, QAT off) |

The GPU forward is not batch-invariant: a verify chunk and a serial row differ in the last bits (MLX's matmuls at 1 and
at 5 rows, the one-row SIMD and the multi-row NAX trunk kernels), which QAT round trips and the indexer's top-k turn into jumps on the random tiny
model, FP4 and STQ alike; the exact greedy bar therefore runs in f32 with QAT off, and a kept row that left its serial row
is accepted only where a selection of compressed rows (the candidate blocks or the index top-k, traced as `cand_*` and
`index_*`) at or before the first diverging layer differs, each side picked its own top-k, and the last pick ties to 2e-2
of the score scale on one side (the GPU twin's own f32 matmul noise is ~1e-2 of a stream by layer 4; the served path stays no
farther from the f32 CPU truth than the twin, `the served path is no farther from the f32 CPU truth`); a router flip is held to its own margin the same way. Either ends the comparison, so on
the tiny pack the test covers the rounds before the first tie.

<a id="host-queries"></a>
**Host queries a decode token** (`mlx.query_count`: shape, size and dtype reads, each an FFI call; test builds only;
`dsv41_query_count_test.zig`, ReleaseFast on the tiny fixtures, one decode row, every expert resident; 0d621106; the bound
column is the test's pins):

| path | 0d621106 | bound (`dsv41_query_count_test.zig:237`) |
|---|---|---|
| a token, `DSV41_TINY` (mxfp8 trunk, FP4 experts, 8 layers) | 1169 / 1218, alternating | 1142 / 1191 |
| a token, `DSV41_STQ_TINY` (trellis trunk, 8 layers) | 2703 / 2774, alternating | 2266 / 2322 (`folds=true`), 2186 / 2242 (`folds=false`) |
| mxfp8 trunk linear (`Lin.apply`) | 0 | 0 |
| trellis trunk linear (`Stq.apply`), 1 row (plain decode) / 5 rows (verify, exact mode) | 22 / 22 | 7 / 22 |
| grouped trellis `wo_a` (`applyGrouped`), 1 / 5 rows | 19 / 19 | 19 / 19 |
| one layer's routed chain with the shared expert riding it (`stqRouted`, `rate_groups` forced to DeepSeek's prepared geometry) | 18 | 12 |

- The mxfp8 trunk reads nothing off its weight: `Lin` is the kind and `mlx_quantized_matmul` takes its constants.
- A one-bank trellis linear holds `Stq.geo` (`linear.Geo.get(trellis, null, .{})`, the non-exact mode a plain decode
  and prefill run) and launches a bf16 input through `linearGeo`; a verify's exact rows, a grouped bank and any other
  dtype read their operands' shapes per call (`linearWith`, `projectRows`). Bytes are unchanged.
- A layer holds its trellis shared bank's lane shapes (`Layer.shared_lane`, `rate_groups.SharedLane.of` at load), which
  `sharedBank` hands the chain; `sharedRate` checks them against `rb.hidden` and `rb.inter`. Bytes are unchanged.
- A shared kernel's wrapper reads each operand fact once and hands it down (`hck.stage` takes `x`'s dtype, which the wrapper read to
  cast `y`: one dtype query a stage), and a row write (`row_store.put`) reads its shape once, not a dim a side: two queries a write.
- A gate added to a per-layer step reads the shapes the step already reads: the router reads its row count once for
  the cache-bias gate and the logits kernel, where a second read cost 16 queries a token on the 8-layer fixtures.
- At 43 layers what is left is a few thousand queries a token, an estimate of tens of microseconds against a GPU-bound
  token ([engine-kernels](engine-kernels.md)).

<a id="drop-expert"></a>
## Expert drop (`--drop-expert n`)

The pack's optional `expert_usage.json` ([pack-format](pack-format.md#expert-usage)) counts how often each routed expert was
picked per layer. `--drop-expert n` (a multiple of 8, 0 = off; a streamed Qwen3.8 quantized pack takes it too, [qwen4-arch](qwen4-arch.md#drop-expert))
drops the `n` least-used experts of every backbone layer (ties by expert id): they are never read, billed, cached or picked.
A drop that would empty a rate group keeps that group's most-used expert and drops the next least-used instead (the load
line counts them); one that leaves every group an expert is the plain ranking's set, bit for bit.

- **Router.** The dropped experts' `gate_bias` entries are -inf, so the pick (score plus bias, before top-k) goes to the
  next-best kept expert, and the weights are the unbiased scores of the kept picks, normalized and scaled as the normal
  path: only the candidate set shrinks. The fused router kernel and the generic path share the mask. DSpark's stage experts
  are not dropped.
- **Bills.** Every expert count in the plan is the kept count: the cache slot cap, the union workspace, the ledger's
  workspace term, the profile split, the per-group pools and the union bank (`LayerGroups.dropped`, `GroupedLayer.union_base`).
  The expert ids and the shard spans keep the pack's numbering; a route that names a dropped id is `ExpertDropped`.
  A drop that would empty a rate group of some layer is refused by name (`DropEmptiesRateGroup`).
- **Resident mode.** `StoreShape.all_bytes` counts the kept experts and their meta rows only, so a budget that holds every
  kept expert engages the resident mode (pools of the kept count, the GPU expert-to-slot map carries -1 for a dropped id).
  On the 6p pack at `--ssd-budget-gb 116` the whole pack is not resident; with `--drop-expert 8` or `16` it is (plan only,
  headers read, no weights).
- **Why a multiple of 8.** No kernel needs a multiple: the route kernel pads to 32 lanes with a bound check, the ragged pools
  and meta table take any slot count, and the window kernel holds up to 512 experts. The one expert-count tile left is the
  router GEMV, 8 experts a threadgroup, so a multiple of 8 keeps the kept width on whole threadgroups; 16 is one. The pack's
  rate groups are not aligned (12, 30, 80 and 262 experts in one layer), so alignment cannot come from them.
- **Log line.** `[expert-drop] n=16 per layer, 640 experts, 4.27 GB not loaded, list from <source>`.
- **Proof** (`DSV41_TINY`, `DSV41_STQ_TINY`; `-Dtest-filter="drop"`): the masked router picks the top-k of the kept set and
  weights as the normal path, bit for bit on the CPU stream, and within the kernel's rounding on the GPU; the STQ pack with
  experts dropped gives the logits of the full-pool engine under the same mask bit for bit, caches no dropped expert and
  refuses one by name; greedy DSpark rounds emit the serial tokens of the same mask; the transformer loads the list, the
  plan bills the smaller set. KLD capture refuses the flag; `sushi kld compare --drop-expert n` scores a pruned student.
- **Measured on the tune corpus** (245,760 tokens of the 6p corpus, `coverage.npy` of the DeepSeek tune): n=8 re-routes
  0.18% of picks and frees 2.1 GB of expert trellis; n=16 re-routes 0.52% (worst layer 0.78%) and frees 4.3 GB. No rate
  group of the tuned pack empties at either.

<a id="prefix-cache"></a>
## Prefix cache

A turn that extends an earlier prompt restores the request's state and prefills only the suffix. It follows the
engine default ([engine-prefix-cache](engine-prefix-cache.md#defaults)): the SSD tier on at its formula size, RAM
retention off unless `--prefix-cache-mem` names a size. With no flags every turn restores from SSD (SSD-first); with
`--prefix-cache-mem` the RAM tier serves the active session and the SSD tier backs it.

- **A restore point is the whole state at one position** (`dsv41_snapshot.captureState`): each layer's window ring and open
  pooling group, the compressed and index rows through the position, the DSpark stage windows. The Engram history is
  rebuilt from the prompt's token ids. It is stored as an `SSMCheckpoint` (`src/dsv41/dsv41_prefix.zig`): each slot's four
  arrays ride two snapshot layers' conv and ssm fields (the aux and pooled fields mean a QSA history to the cache, so
  they stay empty; an absent array is a one-byte placeholder), so the cache's checkpoint list, thinning, merge, byte bill
  and the SSD tier's `s<pos>.safetensors` files serve it unchanged. A restore shares the checkpoint's arrays and never
  writes them. The cache reaches the arch's restore, rollback and live record through its `State` and `CacheState`
  ([arch seam](engine-prefix-cache.md#arch-seam)): `dsv41_prefix.restoreDisk`, `restoreEntry`, `rollbackLive`, `handover`,
  and `HotPrefixCache.arch.dsv41` (the `Live` record).
- **The SSD tier indexes by KV rows and this arch has none**: before a commit `dsv41_prefix.markRows` gives layer 0 of
  the slot's cache one zero byte per token, so the tier's chunk files, sizes, scan and eviction cover the entry
  (about 2 B a token); the forward never reads it. A restore (`DiskTier.restoreCheckpointInto`) loads the checkpoint
  file and its row segments and proves the chunks cover its position. SSD-first, a prefill's points on the row-segment grid go to the tier as it takes them
  (`HotPrefixCache.writeThroughDsv41`, armed whatever the new span): a point at or past the tier's 512-token floor shares
  the request's rows (`dsv41_prefix.captureShared`), is staged into the writer's bounded host buffers and released before
  the next forward appends. A point off the grid (the prompt-end snapshot, a thought point) is kept in `Live` only: staging
  it would copy the rows past its last whole segment into its own file, again for every point, and a follow-up turn rolls
  back to it from RAM instead of reading it. Each logs `[dsv41-prefix] restore points to
  SSD at P: X GB staged, prefill held T ms` (X: the point files and row segments the call staged). With a RAM tier they wait for the commit's flush after the response.
  A prompt under the floor stages nothing and keeps its points in `Live` too, so it rolls back as a longer one does.
- **Namespace**: `dsv41_prefix.layoutKey` (through the `dsv41_prefix.diskLayoutKey` hook that `model_load/prefix_attach.diskLayoutKey` asks) is `namespaceTag` (`dsv41-state-v6`, or
  `dsv41-state-v6-dspark` when the stages are resident; the tag moves whenever the default boot's bytes or the layout do, last
  when the wide hyper-connection mix moved to the matrix units, and no reader of an old tag exists), then `-simd` when the SIMD attention kernel serves, `-hcalu` when the ALU mix kernel serves, `-composed` for a
  `SUSHI_DSV41_COMPOSED=1` boot, `-dsparkinexact` for `SUSHI_DSV41_DSPARK_EXACT=0` with DSpark, then the drop list and
  lossy pick, and last `-map` with a digest of the Engram token map the load runs (`diskLayoutKey`: the pack's
  `engram_token_map.json` or the built-in table, as `loadTokenMap` picked it), which no shard stamp covers. The key reads `Model.attn_nax` and `Model.hc_mix_nax` after the load's trials, so a declined trial, `SUSHI_FORCE_GPU_FAMILY_FALLBACK=1`
  or a GPU without NAX never writes into the namespace the matrix-unit boots read (their key is unchanged). It is hashed
  into the tier's fingerprint beside the pack's shard names, sizes and mtimes and `config.json`: another pack, another
  slot set, another arm or a bumped tag never reads these entries. Any change to what a stored state means bumps the
  tag, or adds a key part, in the same landing.
- **Checkpoints** come from the Qwen schedule: absolute multiples of the stride (at least the prefill chunk, 8192 by
  default) and the prompt-end snapshot, where the next turn's re-rendered generation prefix still matches. On a chat
  prompt that is right before its last `<｜Assistant｜>` (`dsv41_prefix.snapshotBackoff` through the
  `arch_config.snapshotBackoff` seam): the pinned template renders everything before that opener the same once the
  turn is history, and the last forward is then the opener and its think tag, two rows on the decode-width kernels,
  where the shared 30-token tail made it 31 rows on the wide ones. On a MoE every row of a short wide block brings
  its own six experts a layer, so a cached turn's prefill went from 154 ms to 34 ms (59-66 at 8 rows, 37-46 at 4). The
  shared 30 tokens stay when the opener is more than 16 tokens from the end (a forced prefix, a continued partial
  reply) or the prompt has none (`/v1/completions`). What the opener gives up: a prompt that differs from the previous
  one only inside its last ~27 tokens before the opener (the same document with another short question in one
  message) no longer restores from the prompt-end point and falls back to the grid. A request's reply moves once at
  rounding level where its tail rows change kernels; cold equals restored. In RAM (a RAM entry, a prefill's list) at most 4 (`dsv41_prefix.checkpoint_cap`): each is a full copy,
  about 890 B a token plus the fixed rings. An SSD entry keeps up to 160 (`disk_checkpoint_cap`): the 8192-token grid
  to 1M tokens with room for earlier turns' prompt ends and thought points. The thinning drops the interior point whose
  neighbours are closest and always keeps the oldest and the newest, so the newest point written (below) survives until
  a later turn adds one.
- **An SSD entry stores the rows once** (`dsv41_prefix.row_span` = 8192, `rowDivisors`, `DiskTier.setGrownSpec`): the
  compressed rows and index keys of every 8192 tokens are one `g<n>.safetensors` segment, appended as the entry grows;
  a point's `s<pos>.safetensors` keeps the window rings, open pooling groups, DSpark windows and the rows past its last
  whole span (a point the write-through stages is on the grid, so none). A restore reads the point and its first `pos / 8192`
  segments and joins them into the arrays a full capture holds, byte for byte. A grid point costs about 6 MB; the
  store about 890 B a token (`diskBytesPerToken` = rows plus the rings' share per span). Thinning a point never touches
  a segment, and the store is not trimmed when the point that reached furthest goes. A new entry hard-links the
  donor's segments that lie wholly inside the prefix they share ([engine-prefix-cache](engine-prefix-cache.md)),
  so a turn that drops its predecessor's thinking writes only the rows past the divergence. An entry at 393k tokens holds the
  48 spans (350 MB) and 49 points (about 300 MB), against four full copies of 28 to 357 MB.
- **A follow-up turn rolls the live state back instead of reading SSD** (`dsv41_prefix.Live`, `dsv41_snapshot.rollbackState`):
  rows are append-only, so a point at `p` is the fixed arrays at `p` (window rings, open pooling groups, DSpark
  windows, about 6 MB) plus each row buffer's `used = p / ratio`. A request keeps those arrays for its deepest 8 points
  (`live_point_cap`; those it writes through and the point it restored from) and publishes them at its commit with its
  tokens. The next prompt rolls back to the deepest point at or below its shared prefix (under the prompt's end, the
  media rule's ceiling, equal `has_tools`) unless a stored point reaches further; the result is byte-identical to an
  SSD restore of that point. It is skipped when the state was replaced (the record's `State.id`) or the request never
  finished. A row buffer larger than what the prompt's own state is billed with its quarter (`liveRowsFit`: a reply
  longer than about a quarter of the prompt grew it) is cut to the rows the point keeps with their slack as the rollback
  ends, as a restore sizes them, so a regenerate after a long reply still rolls back. The fit is judged on MLX's page
  grid (`Rows.fitsBill`, the same `pagedCap` the stores grow by): at served geometry a store cut to its own rows holds
  up to a 512-row grid step past the bill's rows and still fits. The admission reserve adds 8 sets of fixed rings
  (`dsv41CheckpointReserve`). Log: `[dsv41-prefix] reused N of M prompt tokens from the live state`.
  The rollback keeps the record's tokens up to the point (`Live.open`): a follow-up cancelled or failed before it
  publishes leaves the last turn's points, which its retry rolls back to again and a handover flushes to SSD.
- **One decode state is resident, and the slot running holds it** (`dsv41_model.Request`, `bind`, `dsv41_store`): a slot's first
  forward takes the state the model parked, the slot's request bills it (`sched.requestBytes`), and its end parks it
  again (`Request.reset`), where the model bills it (`dsv41StateBytes`); on a one-row Cooler load (`!serves_rows` and `onEngine()`), `dsv41ModelStateBytes` and `Request.residentBytes` bill `dsv41_store.heldBytes` plus record token ids rather than unrounded `stateBytes + liveBytes`. The rollback above runs on the parked state
  before the next slot takes it; a miss resets that same storage. On Cooler, `dsv41_store` validates fixed-owner writes
  (`writeFixed`, `storeFixed`), checkpoint slot copies (`copyCheckpointIntoFixedSlot`), ring reads wider than 512 rows,
  and direct SSD restore targets (`restoreDest`, with `restoreEnd` validating all layer/stage counts before mutating
  state).
- **Requests joined as rows of one decode forward** (`dsv41_forward.extendRows`, `dsv41_serving.forwardRows`): each
  request keeps its own pass (embedding, Engram rows, DSpark targets, head, its state's advance), and a layer joins
  the rows for everything but the attention, which runs per request over its own state, the hc split's ride on its
  slice. A row is its request's one-row step bit for bit: the `.rows` arm is exact and wide, a load that joins rows
  steps one row on the exact arm too (`serves_rows`), and a forward joins at most `joinedRows` (`maxJoinedRows` on resident
  loads, or `arch/sched.streamedRowsCap` on multi-request streamed Cooler loads with working-set headroom). Both
  resident and qualifying streamed Cooler loads must be width-exact (`Config.widthExactLayout`, `Model.widthExact`): the
  release's FP8/FP4 layout and tighter streamed caches serve one row.
  Only the initial `cpre` seed is identical across rows. Later splits retain the joined tensor before releasing its
  handles. When every request commits on Cooler without fixed pass storage, DSpark rejoins rows per target before
  joining features. Route replay skips the window copy when each ring fits its own chunk plus `window - 1` prior rows.
  The warm runs one `.rows` forward at every width the load joins (`warmOwnRows`, 2 to `maxJoinedRows`): past 8 rows
  an exact, wide forward's pipelines carry its row count, and without DSpark's verify rounds no other warm runs one.
  An Engram layer with an STQ table gathers every request's ids at once and projects them in one launch
  (`joinedEngram`), the bytes each request's lookup gives; a tap, a profile or a DSpark target layer keeps its own.
  The joined rows' head is one vocabulary projection and one wait for all of them, and the engine joins up to 16
  concurrent requests (`dsv41_store.max_joined_slots = 16`, `dsv41_sched.rowCap <= 16`) spanning up to `maxJoinedRows`
  total rows (`32` on M5 NAX, `8` on SIMD-only). At `1..16` rows, every projection takes its exact single-launch arm
  (bit-exact with solo); at `17..32` joined rows (grouped DSpark verify & `draftBatch`, e.g. `c = 8` × 4 rows/slot),
  contiguous dense EXL3 projections (`wq_b`, `wo_a`, `wo_b`, `lm_head`, `ds.main_proj`, `engram.wkv`, indexer) route
  through precompiled `projectRowsI8` (`sushi_exl3_dense_row32_i8`, 0 new `sushi.metallib` functions) unless
  `exact_matmul = true`, stacked `attnIn` / `comp.shared` chunk cleanly via `projectRowsSegmented` (`2×16` BF16), and
  MoE runs `moePrefillSharedFusedEarly` (INT8 NAX without per-layer GPU sync on resident Cooler layers). `PassFixed`
  decouples per-slot arrays (`max_joined_slots = 16`, per-slot width `slot_row_cap = 17`) from 32-row narrow stream
  buffers (`narrow_cap = 32`), and per-request `logits_fixed` stays at `ring_slack` (`16`) rows while `dsv41_plan.GroupTicks`
  sizes `p.narrow` and warms all `17..32`-row joined/draft/finish pipelines with 0 late compilations. A
  single request's DSpark verify takes the exact 16-row projection up to its widest copy round (`ring_slack = 16` rows), so an adaptive
  stream equals serial decode there too (before 1.7.4 it parted at token 8,293 of an 8k code reply on 2.7bpw, 8,303 on
  1.75bpw).
- **A load that joins rows keeps each conversation's state live on a seat** (`serves_rows`, `Model.seats`,
  `arch/seats.zig`, on resident and multi-request streamed Cooler loads): the load fixes `max_concurrent` seats (`setSeats`), each the state a finished request left and,
  in the cache, its live record (`dsv41_prefix.Lives`, by the seat's index). A request takes a seat before its lookup
  (`seatRequest`): the one whose conversation its prompt continues furthest, else one that parks nothing, else the
  least recently used. A prompt is a seat's own when the seat's state serves it from where its last request landed, or
  from that request's own prompt-end point (`arch_seats.Turn.ownFrom`): a reply continued, regenerated, its last
  message edited. A conversation that only shares a prefix with it (one system prompt, two chats) is not, and takes
  another seat. A seat given up to another conversation has its record's points written to SSD first, so the request
  may roll the state back to a prefix the two share or start it over, and the conversation restores from the tier. The state is the slot
  request's for the span of the request and the seat's again at its end (`takeSeat`, `Request.reset` / `Request.deinit` -> `trimReserve` then `parkSeat`), so
  the rollback, the points, the write-through and the idle flush are the one-row load's, per seat; `seatRequest` holds the pending turn on `Request` until `publishLive` commits `seat.turn`, so a failed or cancelled take leaves a surviving parked conversation's `seat.turn` intact. A forward runs a
  state only for its own span (`bind`, `unbindRows`); off a forward a hook reads a state only where it lends one
  (`lend`, `lendFor`: the restore through `restoreTarget`/`restoreEnd`, a write-through, a thought or end point, a
  prefill's checkpoint, a parked seat's flush); an unlent read is `Dsv41StateNotLent` and a lookup refuses before it
  touches anything (`prefix_arch.checkLent`).
  - **Parked seats are the ledger's `parked` line** at the bytes the pool holds for them (`dsv41_store.heldBytes`,
    each buffer at its size class: the rows as the request's end trimmed them, the rings, every point slot), plus the
    record's tokens. A record whose state a failed tick freed goes at the request's end (`dropOrphanRecord`). A taken seat
    leaves the line once its lookup ends (`restoreEnd`), and its request's reservation covers it from there: on lookup miss (`step == 0`) or unshrinkable cold fallback `restoreEnd` clears the live record (`liveFor`, in seated and one-row modes alike) and resets stale deep state before `syncParked`, on hit/rollback it cuts oversized `Rows` to this request's bill via `reserveRequest`, and `Request.parkSeat`/`park` drop unrun `st.n == 0` states rather than parking them. Non-reusable states dropped at `parkState` sync the engine queue before trimming freed buffers and clear any newly latched MLX error across `dropState`/`parkSeat`/`park`.
  - **Admission that needs room releases seats** least recently used first and the waiting prompt's own last, until
    its shortfall is covered (`releaseSeats`): each record reaches SSD, then the state goes. A request weighed beside
    the seat it continues counts both until its lookup, so a prompt near the budget can give up its own seat and
    restore from SSD. On Cooler, `restoreEnd` shrinks a live in-place rollback to the request's own `storeRows`, or resets the state and zeroes `slot.cache.step` / `slot.moe_seq_offset` for cold prefill when an unshrinkable reserve exceeds the request's bill (measured via `currentState`, so one-row `dec_state` is checked even with a non-null empty `slot.request`) or `storesExceed`.
  - **A request that finds every seat held runs unseated** (`[dsv41-prefix] every live seat is held`): it keeps no
    record, its grid points go to the SSD tier as each chunk takes them, the prompt's end as its one point off the
    grid (`live_points.Stage.tip`; a chunk's write takes none off it), the point behind the reply at its end
    (`writeEndPoint`), and its state is freed at its end (`Request.reset`). It keeps its restore position
    (`Request.rows_base`), so its write-through links the stored entry's row segments below it. The tier keeps no
    point under `MIN_PERSIST_TOKENS` (512), so its next turn reuses nothing shorter than that.
  - **A state carries `point_slots` (12) point slots** at one row and on a seat alike, and the bill counts them
    (`dsv41_bill`).
<a id="interleave-width"></a>
- **A prefill chunk beside a decoding request is 2,048 rows** (`dsv41_config.interleave_chunk`, fixed at load:
  [server-lifecycle](server-lifecycle.md#the-loop)). A chunk's time is a fixed part plus its rows: every routed expert
  and the trunk are read whatever the width, so a narrower chunk pays that part more often. Measured on the M5 Max
  (STQ 1.75bpw, `--drop-expert 128`, fully resident, `8ac6bd44d`, `taskpolicy -a`, GPU lock held, 20 chunks of 70 to
  2,048 rows restored at 299k): `chunk_ms = 234 + 0.818 * rows`, the same at a prefill's first chunk and its later
  ones. At 512 rows a chunk is 653 ms and prefill falls 27% (1,073 to 784 tok/s) while the other streams still wait
  more than half a second, so the width is not sized to a pause target.
<a id="concurrency"></a>
- **A resident or qualifying streamed Cooler load joins rows** (`dsv41_sched.coolerRows`, on Sushi Cooler only, so the
  legacy MLX opt-out — cut in 2.0 — keeps one request at a time): when the expert plan holds every routed expert
  (`ModelConfig.expert_resident`, from `CachePlan.resident`; only an STQ pack's rate-grouped store can), or when a
  streamed STQ load holds working-set headroom for `>= 2` rows (`arch/sched.streamedRowsCap > 1`) with `--max-concurrent > 1`, one forward carries up to `min(joinedRows, 16)` concurrent
  requests spanning up to `joinedRows` total rows (`maxJoinedRows`: 32 with matrix units, 8 without; or
  `streamedRowsCap` streamed), each its
  solo step's bytes at `<= 16` rows and INT8 row-32 NAX (`projectRowsI8`) across `17..32` grouped DSpark rows; single-request streamed loads (`--max-concurrent 1`) and tighter streamed caches stay at 1. The load
  sets `serves_rows` (`dsv41_serving.applyRows`), is no longer one
  request at a time (`ownsModuleDecodeState`), and the scheduler's plain decode tick joins the slots
  (`dsv41_sched.batchedForward` over `forwardRows`, each slot's position moved as its solo step would). A slot joins
  once its prefill made its state (`readyToBatch`), an image prompt's too (its decode rows carry no image rows); with
  `rows_company_min = 2`, DSpark slots in company run Grouped DSpark (`dsv41_sched.tickClass` `.rows_company` ->
  `groupForward`, [above](#dspark)) on both resident and multi-request streamed loads, while a lone DSpark slot drafts
  solo. Historical pre-grouped-DSpark measurements on the M5 Ultra (`d35144e3`, STQ 1.75bpw, when `rows_company_min` was
  3 and DSpark slots rode joined ticks as plain rows, aggregate tok/s, DSpark against joined plain): 2 slots 95.3 / 92.2
  greedy, 3 slots 94.0 / 107.5, 4 slots 87.1 / 116.7;
  each request keeps its solo DSpark text, greedy and seeded (`three DeepSeek DSpark requests decoding at once`). Admission bills each request's state as growth
  after admission (`dsv41_bill.commitBytes`). Decode rows take no lazy first layer, layer pipelining or CED, none of
  which runs at a resident load's decode anyway. A forward with no slot request (a warm, a test) runs the state lent
  around it, else the model's own (`lendOwn`). Load line: `[cooler] one forward carries N rows; steps run the exact
  arm (+~0.6 ms a step on NAX); a conversation's state stays live for its next turn`. The Cooler contract's rows test runs on the
  STQ fixtures (`cooler_contract.greedyRows`).
- **Write cost of an agent conversation** (`DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw-repack-test`, default flags, `--log-level debug`,
  30 turns of a tool-result chat from a 72k-token prompt to 176k, thinking on, greedy, max_tokens 512, `taskpolicy -a`, GPU lock, M5 Max;
  main 543c25fd against the branch head 3a867948): staged restore points 3.63 GB over 51 writes (29 of them 0.07-0.16 GB) against
  0.30 GB (one write over 0.05 GB) plus a 0.21 GB shutdown flush of 6 points; device bytes written during the run (`ioreg`
  `Bytes (Write)`, all drivers, the debug log included) 3.79 GB against 0.79 GB, the cache directory 3.59 GB / 4228 files against
  0.58 GB / 3985; the write stall inside the prefill (`prefill held`) 2.6 s against 2.1 s over the 30 turns. The first-turn and early-turn
  speed of the two runs is not comparable (a cold page cache slowed the branch's first 7 turns). After a clean shutdown and a boot
  the last prompt restored 176113 of 180308 tokens from SSD on both; after `kill -9` the branch restored the same point (the
  shutdown flush's), main its prompt-end point.
- **Write cost in daily agent use** (one server's log, default flags, `[dsv41-prefix] ... GB staged` summed per boot): 1.4.x
  wrote 120.2 GB over 1215 turns (101 MB a turn, prompt median 219k; 150-376 MB a turn in sessions at 230-420k), 1.5.0-dev1
  (`f7da31aa`) 2.7 GB over 331 turns (9 MB a turn, median 107k). The contexts differ; the A/B above is the matched reading.
- **The live record reaches SSD only when the state is about to be lost** (`HotPrefixCache.flushLiveDsv41`, inference
  thread): another conversation's lookup that does not roll back, a model unload (an unload request or an eviction by
  another model's load: both go through `model_load.retire`), an idle queue for 300 s
  (`live_flush_idle_secs`) and a clean shutdown write every point of the record that is not on SSD yet (up to 8: the
  prompt-end and thought points; a grid point was written through), as one commit over the record's tokens with rows that
  are views of the live ones (`dsv41_snapshot.captureLiveShared`), before the new prefill touches them. A point a later
  prefill overwrote was popped from the record by its rollback and is not written. A record with images is written under its vision key (a hash of the pixels), so only a prompt with the same images restores past its first image row.
  "On SSD" is the tier's answer, never the record's memory: a point keeps the id of the entry it was written to or
  restored from (`LivePoint.disk_id`, set once the commit took it) and counts as on SSD only while that entry holds it
  (`DiskTier.holdsPoint`), since the tier's budget, a cache clear, a poisoned read or a thinning removes points without
  telling the record. A crash flushes nothing: the cache restores from the last grid point (at most 8192 tokens of re-prefill). Log:
  `[dsv41-prefix] live points to SSD (why): N points to P, X GB staged, held T ms`. The flush needs no bill of its own: the
  points are the record's, the rows views, and the writer's bounded buffers take the bytes.
  A cancelled request (stop sequence, disconnect) publishes where the scheduler lets go of it through
  `scheduler/prefix_ops.finalizeSlotOnce` (with idempotent `Slot.prefix_committed` and `Slot.state_released` guards
  across `postPrefillTerminalWith`, `cullDecodingWith`, `commitCancelledAtCleanup`, `cleanupSlot`, and `finishSlot`;
  `commitsAtCull` also returns `true` whenever `static_ledger != null`), not at the cleanup drain alone: the next request is admitted
  over the model's state before `complete()`, and a later publish would pair this request's tokens with that request's
  points and epoch. The publish itself checks: the state names the request whose forward last moved it (`State.owner`,
  cleared by a rollback), and a publish by any other request writes nothing (`Dsv41StateNotOwned` in the log).
- **A finished request leaves a point right behind its reply** (`dsv41_prefix.keepEndPointDsv41`, at the commit): the
  next prompt repeats the reply token for token (the thought with tools, the answer, the call block), so the state as it
  stands is the deepest point the turn shares and the turn prefills only what is new, where it prefilled the whole reply
  again (a 9,000-token file write, 8.6 s). Taken when the state stands exactly on prompt + generated, so a DSpark round
  ends on an end-of-turn draft (`mtp_plan.rowsThroughAny`: nothing past it is published, and the state would stand past
  the reply). It is a live point like the prompt-end snapshot: its fixed arrays alone (about 6 MB), under
  `live_point_cap` and the admission reserve, written to SSD by the idle flush. A request with no live record (a RAM
  tier, checkpoints off) keeps none. The rollback to it changes nothing, so the turn continues as the state itself
  would: the reply's rows are the decode's own, not a prefill's (as a thought's have been since its point). A prompt
  that parts from the last turn inside it (a reply delivered trimmed at an edge, an edited history) falls back to an
  earlier point and logs `[dsv41-prefix] the prompt leaves the last turn's N tokens at S`. Log:
  `[dsv41-prefix] restore point behind the reply at N`. Guards: `a finished request's state is the next turn's deepest
  point` and `a DSpark round verifies an end-of-turn draft and nothing past it` (dsv41_generate_test.zig),
  `tests/test_prefix_reuse.sh` D.
- **A thinking request with tools writes one more point mid-decode, right behind its `</think>`**
  (`dsv41_thought_point.writeDsv41ThoughtPoint`; DSpark rounds and an SSD-first tier only). With tools the template re-renders an
  earlier assistant turn as `reasoning_content</think>content` plus the call block, so the next prompt repeats the
  generated tokens through the closer and the 5-20k tokens of a long thought need no re-prefill. A round that would
  commit past the closer is cut to end on it (`Generator.drafter_round_ends_at`: fewer verify rows, the pending token
  still the trunk's own), so the state stands exactly behind it; the point is taken like an SSD-first prefill point
  (`HotPrefixCache.writeDecodePointDsv41`: shared rows, released before the next forward) and, being off the segment
  grid, is kept live and written only by the flush below (`[dsv41-prefix] restore points to SSD at P: 0.00 GB staged, decode held T ms`).
  Its bill is the prefill's (`dsv41CheckpointReserve`: one set of fixed rings, held by the request's admission bill), so it
  needs a prompt of the SSD floor (512 tokens) and checkpointing on. It is skipped for a thought under 512 tokens (the
  prompt-end snapshot's re-prefill is cheaper) and for one whose first or last token is `\n` or a space, which the
  server trims off the delivered `reasoning_content`. A client must send `reasoning_content` back verbatim, as the
  server delivered it. A reasoning budget (or loop-recovery close) keeps DSpark on for the answer: a round before the bound
  verifies at most the thought room, and after the forced closer `Generator.drafterResumeAfterForced` publishes the closer
  and samples its successor (the stage windows already hold the forced rows, since every forward commits its main rows), so
  the next round enters as after prefill; a thought point is not written behind a forced close. Serial decode (no DSpark) leaves the state one
  token ahead of the emitted ones and a RAM tier keeps points on the commit's list, so neither writes it.
  What a later prompt repeats of a generated turn (`dsv41 replay` test, the pack's `tokenizer.json`, the real template,
  `splitThinkBlock` and `parseToolCalls`):

  | turn | generated tokens the next prompt repeats |
  |---|---|
  | thinking, tools: content, a call with string parameters (code, quotes, backslashes included), a plain answer | all |
  | thinking, tools: a call with a JSON array parameter | through the call's first parameter; `tojson` spaces the items |
  | thinking, tools: the thought ends in `\n` | up to the `\n`, one token short of the closer |
  | thinking, no tools | none: the earlier turn is opened `</think>`, not `<think>` |
  | chat mode | all |

  So the closer is the one position every tools turn shares. The end of the generation is no second point: a tail
  that differs voids the whole point (a restore cannot pass the first differing token), whether it differs depends on
  the call's parameter types, the server's argument coercion and the client, and under the cap of 4 the end point
  would thin the thought point out (the smallest span), turning a miss into the loss of the whole thought.
  A round that finished the request (`length` on the closer) writes none: its commit published the live record, and
  `Live.keep` would clear it.
- **Equal to cold** means bit for bit when both run the same chunks from the restore point on: the tiny pack's logits
  (bf16, QAT on and off) over odd-width prefill chunks, decode, a verify round and its rollback, and the state they end
  in, are identical bytes, from RAM and from an SSD file written by one tier and read by a fresh one. A restore off the
  cold run's chunk grid differs from cold at rounding level, as on every arch (the GPU forward is not
  batch-invariant); the Generator test restores at the prompt-end snapshot. On Sushi Cooler a restore can change whole
  tokens, by design: a restored prompt prefills its rest as other chunks (CED's split and the decode-width rows a
  short rest takes are not the cold run's), so a test of a restore holds it to a twin restored the same way, not cold.
- **A point's file is not byte-stable across round mixes; its continuation is**: `captureStateShared` keeps the
  whole window ring and the draft stage rings, dead slots too, so the rows a verify cut back stay in them. Of 1,768
  (lead, width, accepted) combinations on the tiny pack, 1,664 gave another state digest and all 1,768 the same
  logits for the next 24 steps (the dead slots are never read). Zeroing them is the change if equal files are wanted.
- **Bills.** The RAM tier's residency is the checkpoints' bytes (`kv_bytes`), released on eviction and unload. A prefill
  holds its list while it runs: the connection-thread and admission bill add `server.dsv41CheckpointReserve`, with a
  RAM tier the capped list plus the copy taken before a thin (each at most the request's state), SSD-first the writer's
  permit (or one point, when smaller) and one point's fixed rings. An SSD restore holds in RAM only what the model then owns: the checkpoint's arrays become the request's state
  (the state bill), and its file read is transient. The disk budget formula prices an entry at the cap of full states
  (`diskBytesPerToken`).
- Every request logs `[dsv41-prefix] reused N of M prompt tokens from RAM|SSD|nothing, prefilling K; lookup and restore X ms`; every other arch logs the same line tagged `[prefix]`.

**Real pack.** `DeepSeek-V4.1-Flash-1017`, M5 Max, `--ssd-budget-gb 76` (historical pre-`--memory-budget-gb` bench; 100, 92 and 84 are refused with `ExpertCacheDoesNotFit`: the
stages' 8 GB sit beside the serving bytes the load check adds), bf16 KV, binary 6e4ddf08, 160 greedy tokens, no GPU lock held by
another job:

| prompt | per-draft acceptance | accepted per round | DSpark tok/s | serial tok/s | bytes vs serial |
|---|---|---|---|---|---|
| prose | 36% | 1.76 | 4.6-5.4 | 4.4 | differ from char 524 (a near-tie) |
| code | 69% | 3.44 | 5.8-6.2 | 4.2 | differ from char 449 (a near-tie) |
| copy | 100% | 4.93 | 12.2-13.0 | 5.5 | identical |

On an STQ pack (`Model.widthExact`: trellis trunk and experts) greedy DSpark text is the same at every round-width mix on the same hardware (exact greedy): the same request gives the same
bytes whatever plain and drafted rounds the policy (`drafter_rows.Policy`) picks from measured timings, and at any forced width
(`SUSHI_DSV41_DSPARK_ROWS`). The release's own layout (FP8 trunk, MXFP4 experts) is not width-exact: MLX's quantized products
pick their plan by row count, so a greedy or seeded DSpark request there verifies at the fixed R=3 on either route
(`drafterFixedRows`; the `[spec] ... decodes with DSpark` boot line ends `fixed width: this layout is not width-exact`):
the same request gives the same text whatever the timings, at the cost of the adaptive width's speed and the copy rounds
on the release checkpoint (STQ packs keep both). An unseeded sampled request repeats nothing and keeps the adaptive width. A row's bytes depend on the arm of each linear it passes through, so each linear has one arm at
every width. In the trunk linears (`projectRows`), the one-row step used to take the SIMD
rows arm and 2 or more rows the NAX arm, whose k sums differ. A DSpark round now runs the NAX arm at one row too
(`project_rows.Mode.exact`, carried by the scopes `verify` opens), except the lm_head, whose SIMD rows arm equals its one-row launch bit for bit and
is the faster one up to 5 rows, so it takes the SIMD arm at every width. Exact rows use the one-row shared-expert
reduction at every width. Prefill and inexact rows can use the multi-row shared NAX reduction. A verify commit
uses the verify mode for the surviving rows' DSpark window projections. The expert-grouped routed chain, the router
and the indexer's top-k split preserve each row's result across widths. The indexer's head weights were not: a dense `[32, 5120]` weight on MLX's matmul, which runs
one row on its vector kernel and two or more on its matrix kernel, so a weight sometimes rounded to the other bf16 value and
moved an index pick (seen at 25.8k context, layer 8). At decode width `indexWeights` sums them in `dsv41_dense_f32x`. The decode attention is not width-invariant by itself: it splits a row's window and picked columns
across threadgroups, and a block's pick width is its last row's, so a row sat in a wider block would split elsewhere than its
one-row step and sum in another order. Each row therefore splits its own `min(K, (pos + 1) / ratio)` picks (`DecodeArgs.ratio`) at
its own `attnSplits` count, and the rows of a round that take different counts run as separate launches (only a round straddling a
split step makes more than one). The real-pack probe (`SUSHI_DSV41_REAL_PACK`, `testsuite.md`) compares every verify row with its
one-row round layer by layer. Where there is no NAX the arms are the same and nothing changes. A serial step of a load
that has a drafter (the rounds a stop switch turns plain) is a round of one row by another
road and takes the round's arm (`Model.arm(.step)`), so a token's logits do not depend on which of the
two fed it; it pays the exact arm's one-row cost (41.6 against 46.8 tok/s on a serial-only request, STQ 1.75bpw).
`--no-mtp` has no drafter and no rounds: its serial step keeps the SIMD one-row arm, so its text can part from a
DSpark load's at a near-tie (it is itself the same at every repeat). `SUSHI_DSV41_DSPARK_EXACT=0`
restores the arms that sum by width (SIMD one-row step, NAX head at 2..8 rows); text then depends on the round mix. What holds
either way is that a generation's stream and non-stream responses carry the same bytes.
`--max-mtp-ctx` ends drafting for the rest of a request once prompt + generated passes it (plain 1-row rounds), as it does
for MTP. A drafted image id rides the verify chunk as the plain token it is ([image input](#image-input)).
A round (draft 12-17 ms, verify 450-750 ms) costs about 2.6 serial
decode steps, since five rows route to more streamed experts than one, so only acceptance above that pays.

**Batch invariance.** The GPU forward is not row-count invariant: a 5-row verify and the serial rows differ in the last bits,
so greedy DSpark equals serial only until a near-tie, and the exact proofs run on the CPU stream. On the tiny model in f32
with the composed ops, the first op to differ is the hyper-connection mix projection (an f32 matmul whose reduction order
depends on the row count); with the kernels on, the decode attention kernel differs from the span core as well, and the
attention-output fp8 round trip turns a last-bit difference into a whole fp8 step. A bitwise fix is row-count-invariant
kernels for the trunk matmuls, the hyper-connection mixes, the indexer and the MoE (one reduction order for any number of rows,
as the GLM and Qwen verify kernels have); it is not in this port.

<a id="image-input"></a>
## Image input

Images are served by default: the tower loads on every DeepSeek-V4.1 load, streamed or resident, unlike MiMo and GLM
whose streamed loads leave it off. `--no-vision` (or `vision: false` in model-settings) skips it and saves its 0.50 GB,
and an image without it is a 400; an explicit flag outranks the setting, which outranks the default. One image is `[start] + ([n_w aligner rows] +
[newline]) * n_h + [end]`, every position of which is `image_token_id` (`<｜deepseek_image｜>`) in the prompt.

- **Processor** (`src/dsv41/dsv41_vision.zig`, the release's `inference/image_processor.py`): `planGrid` picks the canvas
  (14 px patches, 3x3 aligner cells, at most `max_image_tokens` 1024 span tokens, scaled up to `min_pixels`), `letterbox`
  is Pillow's `ImageOps.pad` (bicubic `contain` clamped to `[1, w]` / `[1, h]`, gray 127, half-to-even margin; `vision_common.resizeRgbU8` is
  Pillow's two-pass uint8 resize), `preprocess` validates `rgb.len == src_h * src_w * 3` before the no-resize fast path, pixels are `(x/255 - 0.5)/0.5` in f32 in `(c, py, px)` order. Equal to the
  reference to the bit after the bf16 round, and `plan.json` pins the geometry of twelve sizes. The prompt needs only
  the grid, so a request holds each image as its file and `planGrid` runs on the size read from the header; the
  patches are built for the media key and again when the tower reaches the image, a window at a time ([server-lifecycle](server-lifecycle.md#request-ownership-and-media)).
- **Tower** (`Dsv41Vision`, `vision.py`): 32 blocks of pre-norm attention (16 heads, 2-D rope: row angles in the first
  half of each rotate-half pair, column angles in the second, f32) and a SwiGLU MLP, then `Aligner`
  (zero-pad to multiples of 3, unfold channel-major, `w2(gelu(w1(x)))`). It returns the whole span including the three
  learned delimiter rows. Queries run in chunks of 512; `encodeScratchBytes` bills the worst block.
  **On the engine**: a load that decodes on Sushi Cooler (`cooler_side.onEngine`) runs the whole tower there
  (`Dsv41Vision.useEngine`), byte for byte what MLX's stream gives: the requantized linears, the fused attention and the
  aligner's erf are MLX's own kernels launched by the engine (`quantized.zig`, `attention.zig`, `stock.erf`), and
  a pass adds no MLX op and no lend (the weights are imported). `--ds41-mlx-engine` or `ds41_cooler: false` keeps the
  tower on MLX. Every plan MLX picks for the requantized linears is ported; the attention's shapes are checked at the
  load (`engineGap`): the images the release processor admits give the tower 1,084 to 9,198 patches and 164 to 1,022
  aligner cells. A pack whose vision config admits an image of fewer keys than a vector attention chunk, or a head
  dimension but 64, refuses a Cooler load by name (`VisionTowerNotPorted`, with what was found); the MLX route serves it. In a request
  the engine's pool runs under the encode's bill (`visionEncodeBill`, installed by `dsv41_borrow.enterVision`) from the
  first pass to the image queue's join of the spans, as MLX's transient cap does on the MLX route; a pass outside a
  request (the load's warm) runs under the pool budget of `encodeScratchBytes`. Each pass trims the pool at its end.
  The load runs one block over seven patch counts so that each pipeline an image reaches (query chunks whole or
  short of a 64, keys whole 32s or not, a last chunk of 8 rows or fewer over at most 8,192 keys or more) is made then,
  on a Max and on an Ultra (a test checks every patch count the processor reaches against `attention.planOf`),
  `[vision] engine tower warmed` reports them, and their recipes ride the pipeline manifest: a same-key load makes them with the rest and runs no
  tower warm ([engine-own-forward](engine-own-forward.md#the-pipeline-manifest)). The span stays the engine's tensor; the
  image queue joins several spans there too.
- **Requantized at load** (`Dsv41Vision.init`, `quantizesAtLoad`): the pack keeps the tower bf16, and the load turns every
  block `wqkv`, `wo`, `w1`, `w2` and the aligner's `w1`, `w2` (322 matrices, 483M of the 485M parameters) into MLX
  affine 8-bit, group 128, run through `mlx_quantized_matmul`, and frees each bf16 copy as its codes exist (on a Sushi
  Cooler load the engine quantizes, with MLX's own kernel and so MLX's bytes: `stock.quantize`). The patch
  embedding (588 wide), norms, biases and delimiters stay bf16. One `[vision] tower requantized at load: ...` line
  reports it. Against the bf16 tower on house.jpeg at 642 tokens: cosine 0.99906 after the final norm, 0.99957 on the
  span; the tower runs ~3% slower (a quantized matmul over 5,394 rows is compute-bound, [measured](dsv41-memory.md#vision-requant)).
  The reference-parity tests build the tower with `initWith(.., false)`.
- **Trunk** (`dsv41_model.beginPassWith`): the chunk's image positions take the span rows in order
  (`VisionRows.offset` = rows earlier chunks consumed, so a prompt chunks anywhere); they pick experts by the layer's
  `gate_bias_vl` instead of `gate_bias` (the route kernel reads a `[L, E]` bias row by row; `--drop-expert` masks it
  too); `engramWrite` leaves their stream untouched; their Engram id is `Hash.DEAD`, so no n-gram spans an image
  (`compressedId`, also on a restored history). A one-row chunk holding an image position skips the fused decode FFN.
  The CED replay slices the image mask with its rows. DSpark's draft is text and reads the target layers' streams, which
  already hold the image rows, so an image request keeps DSpark. An image id with no row behind it (in a request
  without images, or after a request's last row: one the model emitted, or a prompt wrote as text) is a plain token,
  as the release's forward has no image mask without image spans: its own embedding, the text bias, DSpark verifies it
  like any id. One difference from the release: its Engram id stays `Hash.DEAD`, so its n-grams read as the pad's and
  no n-gram spans it, since a restored prefix rebuilds the history from the ids alone (`dsv41 vision: an image id with
  no row behind it is a plain token ...`). A span longer than its rows is refused by name (`Dsv41VisionRowsShort`).
- **Prefix cache**: the lookup takes the request's media key and boundary (`lookupAndRestoreDsv41`), so ids that
  repeat under another image restore only the text before it, and a write-through point lands only in a record of its
  own key ([engine-prefix-cache](engine-prefix-cache.md)); the splice resumes at the image rows inside the restored
  prefix; the tower encodes only the images the restored prefix does not hold whole, so a 450k-token history of
  screenshots costs no tower pass.
- **Chat**: the template reads `content` as a string, so `ChatConfig.image_placeholder` renders each image as the atom
  where it sat, blank-line joined with its text (the release's `process_image_messages`); `placeMedia` expands the atom
  to `spanRows` tokens.
- **Bill**: the tower as requantized and the image biases (0.50 GB) are the budget line's `vision` term (`dsv41_source.visionBytes`,
  `streamingResidentSplit`), a request's encode is billed by `visionEncodeBill`, and a load with the tower keeps
  `largestImageEncodeBytes` beside the budget ([engine-memory-admission](engine-memory-admission.md)).

Proof: `python3 tests/dsv41/dump_dsv41_vision_fixtures.py --ref-dir <release>/inference --pack <pack>` runs the release's
`image_processor.py` and `vision.py` on CPU in bf16 (its default dtype) on two fixed images, with the pack's tensors,
and writes the patches, tower, aligner and span (and an fp32 run of the same tower) under
`$SUSHI_MODELS_DIR/kld-teacher/dsv41-vision`. `zig build test -Dtest-filter="dsv41 vision"` holds the patches to the
reference bit for bit, the embedding to cosine 0.999998 and block 0 to 0.99999, and the 32-block tower and span to cosine
0.9957..0.9986 and 0.9984..0.9995 against the reference's bf16 run. That drift is bf16, not the port: the reference's own bf16
tower sits at cosine 0.9942..0.9982 from its fp32 run and ours at 0.9939..0.9975, and the test asserts ours is within 0.002 of
the reference's distance. The trunk's splice, routing, Engram and chunking proofs run on the tiny pack
(`DSV41_TINY`, `-Dtest-filter="dsv41 vision"`); `tests/test_media.sh` is the live check.

## Looped reasoning (`--loop`)

DeepSeek-V4.1 supports Cooler-native recurrent-depth looped reasoning (`--loop [<dir|off>]`, `--no-loop`, `--loop-depth T`, `--loopcd-omega`, `--loopcd-ref`), running a contiguous span of ratio-1 consumer layers `[core_start, core_end)` past the CED split for `T` passes:

- **Default OFF / `T = 1` zero-overhead invariant:** When `--loop` is not requested (`!config.loop.spec.isRequested()`), `config.loop.active = false`, `extra_rings = &.{}`, zero adapter bytes are allocated, and every forward/bill/prefix-cache path stays byte-identical to stock. When a non-control export runs at `T = 1`, it also reproduces stock logits bit-for-bit.
- **One-time fused upload & shared-input LoRA stacking (`dsv41_model.attachLoop`):** At load time on Sushi Cooler (`dsv41_serving.initDsv41`, refusing `--ds41-mlx-engine` and JACCL TP cleanly), `dsv41_loop.resolveDir` resolves an explicit `--loop <dir>` or baked `<model-dir>/loop/loop.json`, verifies SHA-256 checksums and shapes (`dsv41_loop.load`), pre-bakes `tanh(gs)` in `f32` (`gs_is_tanh = true`), pre-transposes all LoRA/entry `A` matrices once via `loop_ops.prepareLoraAT`, skips all-zero `B` sites, and pre-stacks shared-input pairs (`wq_a`+`wkv` on `attn_in`, `shexp_w1`+`shexp_w3` on `ffn_in`) into one `loop_ops.loraDown` + slice + `loop_ops.loraUpAddInto` (0-B in-place writes when sole-owned and same dtype).
- **Fused forward, joined 32-row decode & `LoopCD-Hidden` (`dsv41_model.runLayers`, `dsv41_forward.runLayersRows`):** Prelude `0..core_start` runs stock; at the core boundary, `anchor_x`, `anchor_pre`, and the indexer `Selection` are saved (in dedicated `PassFixed` slots under D97 narrow plans). Each pass `q > 0` runs `loop_ops.entryApply`, swaps core window rings with `State.extra_rings` (`(depth - 1) * core_len` heap-allocated rings with DSpark `ring_slack`), clears unpacked KV caches, and enables `core` LoRAs (`8` sites including grouped 3D `wo_a`); coda `core_end..layers` enables `coda` LoRAs when `depth > 1` or `control`. Before the coda, `loop_ops.loopCdHidden` runs in one vectorized dispatch with a per-row `thinking_mask: u32` built from each slot's `enable_thinking` state (and short-circuits with 0 dispatches when `cd_omega == 0` or `thinking_mask == 0`).
- **DSpark verify, per-visit expert prefetch & D97 warm:** `beginVerifyState` snapshots `extra_rings` via `State.initVerifyExtra`, `abortVerifyReq` restores them via `State.rollbackVerifyExtra`, and `dropVerify` releases them. When `depth > 1`, `engine.setVisitSchedule` receives the per-visit physical layer schedule (`dsv41_loop.visits` / `visitLayer`) and `dsv41_moe.prefetchTarget` + `StqStream.prefetchVisitOpaque` prefetch by logical visit without colliding across core re-entry. `loop_ops.warmLoopPipelines` runs during Cooler warm and D97 plan warm (`dsv41_plan`, `dsv41_warm`, `dsv41_serving`) so `0` late pipelines fire after `core.seal()` and `0` `PlanEscape` occur.
- **Billing & prefix-cache isolation (`dsv41_bill`, `dsv41_prefix`, `dsv41_sched`):** `arch.residentExtra` adds `loopResidentBytes`, `dsv41_bill` adds `loopExtraRingBytesWith` across `ledgerTerms`, `requestBill`, `commitBytes`, `slotRing`, `checkpointReserve`, and `diskTokenBytes` only when `config.loop.active`. `dsv41_prefix.diskLayoutKey` salts SSD/RAM namespaces with `LoopKey{ digest, depth, cd_omega_bits, cd_ref }` (`depth > 1` or `control`), `setDiskGrownSpec` passes `loop_extra_layers`, and `dsv41_prefix` captures/restores/rolls back `extra_rings` beside backbone slots across multi-turn conversations (while `dsv41_sched.restoreTarget` sets `skip_prefix_cache` on non-thinking slots when `cd_omega > 0`).

## Not done

The f16 attention arm's KLD run (the kernel is in, `Model.attn_f16` off); the linear-input fake-quant arm.

## Lessons

- A resident-weight scan by `*.safetensors` swept the fixture files in the same directory: a duplicate tensor name
  leaked its key and replaced its value. The scan is `model*.safetensors` and a duplicate is refused.
- `I8` and `F8_E8M0` are byte payloads to the expert reader (`WireDtype.isRawByte`); before, they parsed as `other` and
  every DeepSeek expert tensor was refused.
- The "slow state" (half-speed decode that came and went, blocked waits at layers 2 and 20) was Metal compiles on
  the inference thread: the index top-k width, the packed-KV and QAT row counts, the rope tail's element count and
  the attention split count were template args, so a context under 512 tokens (the ratio-1 layers' top-k width grows
  every token) or a new prompt length built new libraries. They are read at run time now. Row counts of 1..16 stay
  template args of the row kernels (register tiles), so on the legacy `--ds41-mlx-engine` warm path (and pre-D97 Cooler) the load runs every decode width and DSpark verify width once,
  then a CED chunk of 256 rows, a 42-row chunk and the 31-row held-back span, on a throwaway state
  (`dsv41_warm.warmKernels`, logged `[dsv41] kernels warmed ... in N ms`), then a spilled route's prefill chain at
  the prefill width over one layer's own pools on rows of zeros (`StqStream.warmSplit`: no read, no cache change); after
  it nothing compiles but the streamed index top-k past 32k keys (`dsv41 kernels:` tests, `SUSHI_KERNEL_BUILD_LOG=1`).
  On default **Sushi Cooler** (`D97` static plans), `dsv41_plan` instead measures worst-case narrow/wide envelopes into
  `<32-hex>.plan.bin`, discovers pipelines via `dsv41_plan.GroupTicks.covering` dry executions (`core.dry_makes`), and
  preloads `archive.bin` overlapped with weight I/O (`dsv41_pipelines.scopeKey` + `model_load/cooler_lifecycle.beginPipelinesAsync`).
- On a historical boot (`f000eb90`, pre-`sushi.metallib` / D97) whose shader cache does not hold the kernels, the first long prompt compiled 11 libraries before the
  spilled-route warm and the 31-row span (the 7 of the spilled chain in chunk 1, 4 sorted GEMMs in the 31-row pass)
  and none after it. Historical `f000eb90` + this warm against `49960372` (pack revision 2.0, `--ssd-budget-gb 108`, `taskpolicy -a`,
  GPU lock, AC, fans max and under 50 C before each boot, uncached boots): a cold 16,020-token code prompt 1,357 tok/s
  against 1,179-1,313 (six boots, mean 1,243), chunk 1 2,026 ms against 2,081-3,382, the 31-row pass 188 ms against
  646-664; the same greedy tokens and top-5 logprobs on all four requests. The warm adds 0.2-0.5 s on a cached boot
  (10.9 s against 10.4-10.8 s, one cached boot) and the same on an uncached one (38.9 against 37.6-38.1 s).

### Adaptive TP and session migration

A loaded adaptive trunk can rebind its resident projections between TP1, TP2 and TP4. DSpark drafts on rank zero using its full-width local views. The leader sends each request's ablation selection to followers during target execution. Directional projection applies to the embedding after image substitution, attention outputs, the added FFN contribution and the Engram value.

An adaptive load sizes one shared arena to the largest scratch and host requirements measured across TP1, TP2 and TP4, and caches it under a separate envelope digest. It measures DSpark drafts at full width. Sharded views route experts synchronously. A vision-capable follower holds one billed input block for the image rows in the current prefill chunk.

### TP prefill: microbatches and row-sharded indexer

A TP chunk of 2,048+ rows on static-ledger Cooler loads with resident experts runs its encoder (`0..ced_split`) as two microbatches (`runEncoderMicrobatch`), so each microbatch's collective crosses RDMA while the GPU runs the other's attention or experts; off-ledger loads whose pools may be borrowed (`static_ledger == null`) stay on whole chunks across every rank. Only GPU work queued behind a collective's fence waits for it. An arena scratch gap freed while a collective still reads it records that collective's sequence number, and a reuse of those bytes waits for that collective alone. Under TP a MoE layer no longer commits its own pass, because the collective that follows commits it with its RDMA signal. `SUSHI_TP_OVERLAP_STATS=1` logs `[tp-overlap]` per chunk.

The row-sharded indexer (`SUSHI_DSV41_TP_SP_INDEXER`) scores only the rank's row shard of each 256-row span, and one gather per layer joins every span's picks. A shard scores the whole span's keys, so each row gets the same picks the whole span's scan gives it. A candidate source's blocks stay with the shard's rows, which are the only rows later index layers score. Auto mode starts at 8,192 tokens. A GPU parity test (`dsv41 microbatch: 2-microbatch encoder pass matches unsplit output`) verifies microbatching and row-sharded index picks against the unsplit path. The collective path is in the envelope key (`tp prefill rev`, microbatch, SP indexer, engram shard, defer expand, and the attention q-tile and wide-index arms), so a cached plan never replays another path's host asks.

Sushi-to-Sushi transfer serializes the committed token IDs and compressed KV state of a parked text session. Import validates the pack, KV settings and ablation profile, stages the state, then publishes it as a live prefix for the next request. Media and Loop extra-ring snapshots are unsupported.
