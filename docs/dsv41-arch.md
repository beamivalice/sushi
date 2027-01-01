# DeepSeek-V4.1-Flash (`deepseek_v41`)

Served architecture for the DeepSeek-V4.1-Flash checkpoint (FP8 trunk, MXFP4 routed experts, Engram SSD tables) and its STQ packs, running on **Sushi Cooler** by default with routed experts resident or streamed from SSD.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [dsv41-memory](dsv41-memory.md), [dsv41-parity](dsv41-parity.md), [dsv41-64gb-mac](dsv41-64gb-mac.md), [engine-expert-streaming](engine-expert-streaming.md), [engine-memory-admission](engine-memory-admission.md), [engine-own-forward](engine-own-forward.md), [quality-kld](quality-kld.md).

## Scope

- **Engine:** Every pack (STQ or native FP8/MXFP4) runs exclusively on **Sushi Cooler** across all Apple Silicon GPUs, using SIMD arms where matrix units (NAX) are absent (`tests/dsv41/test_g13_rehearsal.sh` rehearses non-NAX dispatch).
- **Concurrency:** Resident Cooler loads join up to `joinedSlotsCap()` concurrent slots (`64` on NAX, `16` on SIMD; `dsv41_store.max_joined_slots = 64`) and up to `JOINED_NARROW_ROWS` (`192` verify rows on NAX via sorted MoE + dense GEMM, `16` on SIMD). Multi-request streamed Cooler loads (`--max-concurrent > 1`) on width-exact STQ packs join up to `arch/sched.streamedRowsCap` slots when cache headroom permits. Single-request streamed loads (`--max-concurrent 1`), tighter streamed budgets, and non-width-exact FP8/MXFP4 checkpoints serve one request at a time.
- **Memory budget:** `--memory-budget-gb` (total unified RAM cap; `memory_budget_gb` in `model-settings.json`) composes with `--weight-budget-gb` (weight + expert cache cap, e.g. `--memory-budget-gb 53 --weight-budget-gb 42` reserves `11 GiB` for KV and prefill chunks; `--ssd-budget-gb` is kept as a backwards-compatible alias for `--weight-budget-gb`), with automatic defaults on `32`, `36`, `48`, `64`, `96`, `128`, `192`, `256`, and `512 GB` Macs via `billing/budget.zig` (`RamTier`).
- **KV flags:** Stock loads (no `--kv-quant`) keep NVFP4 compressed KV (`288 B/row`, FP4 QAT). Explicit `--kv-quant 8` (or `model-settings.json` `kv_quant: "8"`) switches compressed KV to `sym_i8_gs16` (`576 B/row`, f16 scales, skipping FP4 QAT on `comp` KV unless `SUSHI_DSV41_I8_KEEP_FP4_QAT=1`; indexer `idx_k` remains MXFP4, prefill hoisting disabled, incompatible with SSD KV offload); `dsv41_adaptive.stampIdentity` isolates prefix caches across NVFP4 / `sym_i8` / `KEEP_FP4_QAT`. `--kv-quant 4/6/16/off`, `--qwen-gdn`, and `--mtp-head-kv-quant` are refused before weight load.
- **Speculation & prefix cache:** Built-in **DSpark** (`mtp.*`) is enabled by default (`--no-mtp` disables it). Prefix caching is SSD-first by default (`--prefix-cache-mem` enables RAM retention). Vision is loaded by default (`--no-vision` skips it).
- **Chat, thinking, tools & quick instructions:**
  - Effort scale (`src/dsv41/dsv41_chat.zig`, `effort:deepseek_v41`): `low` 50, `medium` 62, `high` 75 (default), `xhigh` 87, `max` 100 on the encoder's 1–100 scale. Requests omitting thinking/effort think at `high`; `enable_thinking: false` or effort `off` selects chat mode. Template: [src/fixtures/dsv41_chat_template.jinja](../src/fixtures/dsv41_chat_template.jinja), pinned byte-for-byte to the release encoder (`tests/dsv41/dump_dsv41_template_cases.py`).
  - Tool calls use DSML with V4.1's leading-space tags (`<｜DSML｜ invoke name=…>`); the parser accepts both spellings. Within a user/tool turn, `dsv41_chat.orderMessages` orders tool results to match the assistant's call order (unknown IDs first), keeping attached images aligned.
  - `latest_reminder` renders inside `<｜Assistant｜><think>` without advancing `last_user_index`.
  - Quick-instruction `task` values (`action`, `query`, `authority`, `domain`, `title`, `read_url`; refused on other architectures) replace the assistant turn with their task token (`action` keeps `<｜Assistant｜><think>` and drops the thought; the other five emit the task token alone).

## Checkpoint geometry

| Part | Shape |
|---|---|
| Trunk | 40 layers, hidden 5,120, vocab 129,280, `max_position_embeddings` 1,048,576 |
| Attention (MLA) | 64 query heads, 1 KV head, `head_dim` 512, RoPE dim 64 (YaRN ×16 over 65,536 on compressed layers), q LoRA 1,280, grouped output LoRA 1,024 × 8 groups, per-head sink, sliding window 128 |
| Compression & indexer | `compress_ratios`: 0 (layers 0–1, window only), 2 (layers 2–19), 1 (layers 20–39). KV sources: layers 2, 8, 14, 20. Index sources: layers 2, 8, 14, 20, 24, 28, 32, 36 (top-512 rows, 32 heads × 128). Owners (both KV and index source) retain index keys. Layer 20 is the candidate source (2,048 blocks of 8) |
| FFN (MoE) | All 40 layers MoE: 384 routed experts, top-6, intermediate 2,304, 1 shared expert; `sqrtsoftplus` scores, f32 pick bias (selection only), normalized ×1.5; gate clamp 10 |
| Hyper-connections | 4 streams, 20 Sinkhorn iterations, `hc_eps` 1e-6; two collapse/expand stages per layer |
| Engram | Layers 1 and 14: ~384M rows × 256 FP8 each (~100 GB/table on disk), 8 heads, 4-grams over a 99,092-entry compressed vocabulary, numpy-seeded multipliers and primes |
| Optional resident parts | Vision tower (`vision.*`, `aligner.*`, `image_*`, `bias_vl`: 0.97 GB bf16 on disk, requantized to 0.50 GB affine 8-bit unless `--vision-bf16` or `--no-vision`); 3 DSpark stages (`mtp.*`, skipped under `--no-mtp`) |

Native checkpoint storage: trunk linears `F8_E4M3` with `F8_E8M0` scales on 32×32 blocks; routed experts `I8` (two E2M1 nibbles, low first) with `F8_E8M0` scales per 32 columns; `embed`, `head`, and router `gate` bf16; hyper-connection mixes, sinks, and gate biases f32. `dsv41_config.parse` enforces hard geometry caps (`max_layers = 64` with `layers + n_mtp <= max_layers`, `max_head_dim = 65_536`, `max_rope_dim = 512`, `max_window = 1<<24`, `max_index_head_dim = 65_536`, `max_index_topk = 1<<20`, `max_cand_span = 1<<24`, unique `dspark_target_layer_ids`, and finite f32 RoPE/YaRN divisors).

<a id="what-loads"></a>
## What loads

- **Resident trunk** (`src/dsv41/dsv41_source.zig`): loads every non-expert, non-Engram tensor (omitting `mtp.*` under `--no-mtp` and vision/`bias_vl` under `--no-vision`). Native FP8 linears load as `mxfp8` (32-row scale rows expanded down 32 rows), `head` widens to f32, dense embeddings stay bf16.
- <a id="embed-resident"></a>**Resident affine embedding:** On STQ packs, the 4-bit g64 affine triple (`embed.weight/scales/biases`, ~0.37 GB) loads and bills with the trunk. `Embed.rows` gathers and dequantizes on GPU, allowing lazy token IDs (`extendLazy`); DSpark embeds `[t1, noise_id...]` through the same table.
- **Routed experts** (`src/dsv41/dsv41_stream.zig`): streamed through the shared expert cache into slabs (`mxfp4_w123` for native checkpoints, `trellis_k4` PAIR1 rate-grouped tile-major pools for STQ packs).
- **Engram tables** (`src/engram_store.zig`, `src/engram.zig`, `src/dsv41/dsv41_engram.zig`): weights stay on SSD and uncached misses read via `openUncachedFd` (`F_NOCACHE=1`, `F_RDAHEAD=0`) and dequantize as `mxfp8`.
  - Per-table `RowCache` is an 8-way set-associative cache with a 2-hit Bloom/doorkeeper admission filter (`EMPTY = maxInt(u32)` never matched/inserted), pre-faulted per OS page at init, defaulting to **4M rows with RAM-resident packed scales** (~3.76 GB) on `>= 256 GiB` hosts and **1M rows with SSD scales** (~0.57 GB) below `256 GiB` (details in [dsv41-memory](dsv41-memory.md#engram-host-ram)).
  - Every pass prefetches rows on a persistent `ReadPool` worker (`Prefetch.startWithPool`) from `beginPass` so layer-1 hides behind layer 0 and layer-14 behind layers 0–13; prefill passes also read ahead the next chunk (`ForwardCtx.ahead_ids`). `Prefetch.take` emits 5 s slow-read heartbeats up to a 30 s timeout (`error.EngramReadTimeout`), quarantining a wedged `PoolCore` so late kernel returns never touch live buffers.
  - Distinct row IDs are deduplicated per batch (`Table.read`). Uncached Darwin batches of `>= 4,096` distinct misses (`WIDE_READ_ROWS`) fan out up to `maxParThreads()` (default 64, override `SUSHI_ENGRAM_THREADS`); page-cached `pread` starts at 4 readers and widens on physical reads.
  - The compressed-vocabulary token map ships embedded (`src/dsv41/fixtures/dsv41_engram_token_map.bin`); a pack's `engram_token_map.json` overrides it (`tests/dsv41/dump_dsv41_token_map.py --check` verifies it against `tokenizer.json`).

### Module layout (`src/dsv41/`)

Strict acyclic layering enforced by `scripts/lint/arch_model_leaf_import.zig` (zero facade re-exports):

| Tier | Modules | Responsibility |
|---|---|---|
| 0 | `dsv41_weights.zig` | Weight containers (`Lin`, `Stq`, `Embed`, `Bank`), HC helpers, async eval, loaders, memory audit |
| 1 | `dsv41_mla.zig`, `dsv41_mla_joined.zig`, `dsv41_moe.zig`, `dsv41_projection.zig` | MLA attention, streamed/packed/NAX indexer, candidate blocks, DSpark attention, joined MLA; router, routed/STQ/shared experts, speculative settle, Engram write; fused ablation projection (`dsv41_abl_proj`) + side-partitioned `dir_cache` |
| 2 | `dsv41_model.zig` | `Model`/`Request` lifecycle, seats/lending, single-pass `beginPass`/`passLayer`/`finishPass` |
| 3a | `dsv41_forward.zig`, `dsv41_snapshot.zig` | Joined rows (`extendRows`), lazy decode (`extendLazy`), CED (`extendState`), DSpark draft/verify; state capture, restore, rollback |
| 3b | `dsv41_warm.zig`, `dsv41_plan.zig`, `dsv41_pipelines.zig` | D97 static arena measurement (`<32-hex>.plan.bin`, `dsv41-halves-v4`, `DryStateCache`, `DryProbeAblation`), `GroupTicks` dry pipeline discovery (`core.dry_makes`), binary archive loading |
| Serving | `arch.zig`, `dsv41_serving.zig`, `dsv41_sched.zig`, `dsv41_bill.zig`, `dsv41_prefix.zig`, `dsv41_offload.zig`, `dsv41_macro.zig`, `dsv41_packed_prefill.zig`, `dsv41_loop.zig`, `dsv41_vision.zig`, `dsv41_transfer.zig` | Arch registration, serving init, scheduler/Grouped DSpark, static ledger billing, prefix cache, SSD KV-offload, macro & packed prefill, looped reasoning, vision, session migration |

### Pipeline manifest & binary archive

First load of a pack on a build compiles precompiled `sushi.metallib` functions into `~/.sushi/cache/pipelines/<scope>-<build>/manifest.bin`, `archive.bin` (`MTLBinaryArchive`), and (on D97 Cooler loads) `<32-hex>.plan.bin` static plan envelopes (`dsv41_pipelines.scopeKey` keys purely on `config`, allowing `beginPipelinesAsync` to overlap Metal pipeline loading with trunk weight reads). Subsequent loads materialize pipelines from `archive.bin` on 8 threads and skip engine warm forwards (`warmOwn*`, `GroupTicks.covering` dry probes, vision tower warm). See [engine-own-forward](engine-own-forward.md#the-pipeline-manifest-and-binary-archive).

### QAT round trips & tokenizer

- **QAT** (`src/dsv41/dsv41_qat.zig`, round-half-even with reference f32 reciprocal constants): applied at five points — window KV after RoPE (FP8 UE8M0 g32), compressed latent (FP4 E4M3 g16), indexer key and query (FP4 UE8M0 g32), and attention output (FP8 UE8M0 g32). Compressed latents and index keys are stored packed (`qat_mod.packFp4`) and unpacked bit-identically on read.
- **Tokenizer** (`src/text/tokenizer_deepseek.zig`, shared with Hy4-Flash): matches the release's 3-Split + ByteLevel pre-tokenizer verbatim when `tokenizer.json` spells those regexes (`tests/test_tokenizer_reference.sh`).

### Indexer & top-k

- **Wide spans (`> 16` rows):** `indexStream` tiles keys in `65,536`-key chunks (`index_stream_tile`), running matrix-tiled scoring (`sushi_index_tile` / `sushi_index_tile_nax`) and merging running top-k + candidate block maxima without materializing `[rows, keys]` scores.
- **Decode & verify (`<= 16` rows per slot):** scores packed FP4 index keys directly (`indexScoresPacked`, or `indexScoresPackedNax` / `indexScoresGatherNax` on NAX hardware when QAT is active). Later index sources (layers 24–36) gather only layer 20's picked candidate blocks (`indexScoresGather` -> `candidateKeys`). NAX integer-exact dot products stay bit-identical to the scalar loop within 9 binades and fall back per-key to the scalar loop outside bounds.
- **Top-k** (`src/sparse_select.zig`): 11+11+10 radix select with threadgroup width probed down by powers of two (`32..1024`). For decode blocks over `>= 131,072` scores (1 row) or `>= 262,144` (>1 row) with `k <= 512`, `topkIndicesSplit` splits across 8 chunks and merges in ascending index order (bit-identical tie-breaking to lower index). For wide `k = 2048` (Mistral DSA), a solo launch splits 8 ways from `262,144`; a shared launch (`topkIndices`, several queued calls) splits `<= 4` rows from `262,144`, `5..7` from `524,288`, `12..16` four ways from `524,288`, and every `<= 16` row 8 ways from `1,048,576`; single rows below `262,144` keep the legacy up-to-4 split from `16,384`. The indexer's `topkIndicesBelow` path runs only where `topkSplits` leaves one threadgroup a row; split rows take `topkRows` and mask in the same graph.

## Memory and bills

Full memory accounting, Engram RAM math, vision requantization, prefill band geometry, and off-ledger caps live in [dsv41-memory](dsv41-memory.md). Summary of key terms:

| Term | Contract |
|---|---|
| Resident trunk | `dsv41_source.residentBytes` (~11–12 GB native FP8; ~4.6–6.1 GB STQ depending on bpw) |
| Resident DSpark | `dsv41_source.dsparkBytes` (~7.9 GB native MXFP4 stages; ~4.8 GB STQ; 0 under `--no-mtp`) |
| Vision tower | `dsv41_source.visionBytes` (0.50 GB affine 8-bit g128; 0.97 GB with `--vision-bf16`; 0 with `--no-vision`) |
| Engram host RAM | `arch.residentExtra` (~3.76 GB default 4M rows + RAM scales on `>= 256 GiB`; ~0.57 GB 1M rows + SSD scales below; [dsv41-memory](dsv41-memory.md#engram-host-ram)) |
| State per token | `Config.stateBytesPerToken`: **890 B/token** (~0.93 GB at 1M tokens) for packed FP4 compressed rows (288 B) and MXFP4 index keys (68 B) at their compression ratios |
| State per request | `Config.stateFixedBytesWith`: 40 window rings (`(128 + verify_slack) × 512 × 2 B`), open pooling groups (f32), and DSpark stage windows (`verify_slack` = `burst_ring_slack` 64 on resident single-node NAX when spec is on, else `ring_slack` 16) |
| Forward arena (Cooler) | **Static bill (`static_ledger != null`):** closed-form `dsv41_bill.ledgerTerms`, load-fixed `static_prefill_chunk`, D97 `ArenaHost` (per-model narrow + shared wide arena with optional `.within_wide` tail-aliasing of streamed decoder layers), `restCap = 0`, `billedParkedBytes = 0` |

<a id="ced"></a>
## CED prefill (causal encoder-decoder)

DeepSeek-V4.1 is a causal encoder-decoder by architecture definition:
- **Layers 0–19 (encoder):** process every prompt row; layer 20 (the CED split, last KV source) compresses every row.
- **Layers 20–39 (decoder):** run only the last `window` (128) rows of each prefill chunk, with attention floored at the tail's start. On post-CED split re-entry (`li > 0`), `dsv41_forward` concatenates per-pass `cpre` slices across active passes rather than broadcasting `ps[0].cpre`.
- **Engagement (`Model.planCed`):** activates when `Config.cedSplit` is valid (index source, ratio-1 layers above, Engram below, DSpark targets and candidate source at/above), logits are requested for the last row only, no verify is active, and chunk width exceeds `window`. Calibration taps skip CED; KLD capture forks the tail at the split (`cedFork`).
- **State-only chunks (`dsv41_forward.extendState`):** interior chunks (`> window` rows, not taking a restore point, followed by another `> window` chunk) run encoder layers 0–19 plus layer 20's compressor and skip decoder layers 20–39, because the next chunk's tail overwrites the decoder window rings. Interior CED checkpoint stride defaults to `32,768` (`SUSHI_DSV41_CED_CP_STRIDE`, `dsv41_config.cedCheckpointStride`), so prompts under 32K skip decoder tails on every interior chunk and retain the prompt-end checkpoint.
- **Packed cold prefill (`dsv41_packed_prefill.zig`):** resident Cooler can pack 2–8 eligible cold text prompts (`<= 2,048` tokens each) into one forward up to `min(planned wide region, static_prefill_chunk, 16,384)`, preserving per-request Engram history, rings, CED replay floor, and DSpark targets.
- **Macro layer-major prefill (`dsv41_macro.zig`):** on single-GPU streamed STQ loads without KV offload, widens cold multi-chunk prefills layer-major across `K` sub-batches (`<= 2,048` rows each inside the existing wide arena, trailing remainder either `0` or `> max(window, 16)`), reading each encoder layer's split bank once from SSD while merging sub-batch MoE dispatches without crossing the `preferM16F16Kpar` FP16/INT8 boundary (`[dsv41-macro]`). DSpark drafts are allowed (`m.dspark != null`) when `dspark.n_targets > 0` and every `dspark.targets` layer lies in `ced_split..layers`: interior sub-batches are state-only (`extendState` contract) and the final `window`-row `dec_pass` commits the exact DSpark ring rows via `advancePass`/`commitMain`. `makeWarmPipelines` dry-warms merged encoder MoE widths above `wide_chunk` (`dryWarmMergedMoe`). Sub-Phase C (both unmerged and merged Band 2) writes `hcExpand` directly into the sole fixed `tmp_x` buffer via `hcExpandIntoFixed` before swapping into `sb.x_buf` (bit-exact fallback to `hcExpand` + `storeFixed` otherwise), skipping the arena-to-fixed copy. Verify, ablation and KV offload still fall back to chunked CED.

<a id="prefill-width"></a>
### Prefill width & row independence

- **Cooler static chunking:** `bills.fixStaticPrefillChunk` fixes one chunk size at load (`default_chunk = 2,048`, auto-eligible up to `ledgerWideChunkMax = 8,192` when budget permits, hard ceiling `widest_chunk = 16,384`; `--prefill-chunk-max` / `--prefill-chunk-min` override).
- **Fixed router tile (`gate_tile_rows = 2,048`):** wide BF16 router projections (`rows > NARROW_ROWS`) dispatch shared `sushi_router_pf_nax` on `matrix_g17` (`SUSHI_ROUTER_PF_NAX=0` disables), keeping bit-exact width invariance across `L`; non-NAX fallback (`gateLogitsWide`) launches with the 2,048-row tile/k-split (`matmulRowsAs`).
- **Attention span (`attn_span = 256`):** attention scores only each row's picked keys (`prefillScoreHeadDim = 0`), so dense score-sheet narrowing never applies.

<a id="prefill-pipeline"></a>
### Prefill pipeline (`prefill_pipe_depth = 2`)

Wide layers submit asynchronously with at most 2 layers in flight (`[dsv41] prefill pipeline: 2 layers in flight`). On resident loads, state-only chunks return with their trailing layers queued and drain before any state reader (`finishPass`, `captureInto`, `resetState`); streamed loads drain per chunk so slab refills never race active GPU readers.

<a id="oracle"></a>
## Oracle and test proofs

`tests/dsv41/dump_dsv41_fixtures.py` runs the reference `inference/model.py` in f32 on CPU over a tiny 8-layer model (hidden 128, ratios `0,0,2,2,2,1,1,1`, 8 experts top-3, window 8, Engram at layers 1 and 2) in native checkpoint layout, producing `fixture.safetensors` (QAT on) and `fixture_noqat.safetensors` (QAT off).

- `DSV41_TINY`: default-geometry dump (no `--geometry`).
- `DSV41_STQ_TINY`: STQ pack built from the `--geometry stq` dump.
- `DSV41_EPI_TINY`: `--geometry epilogue` dump (16 heads × 256, hidden 256) exercising `attnEpilogueFits`.

| Proof | Bar |
|---|---|
| Prefill (whole & chunked) and serial decode, QAT off, CPU stream (`exact_matmul`) | Layer traces within 1e-4 of peak, logits within 2e-3 |
| QAT on | Layers 0–1 within 1e-3, logits cosine >= 0.99 |
| QAT, HC split, rotary, Engram hash/dequant, slab vs resident experts | Bit-exact against reference / op chain |
| DSpark draft (IDs, Markov logits, confidence, main rows) & verify rollback (all accepted counts 0..block) | QAT off 1e-4 / 2e-3; QAT on cosine > 0.99; rollback matches serial decode |
| STQ served vs dense twin (`DSV41_STQ_TINY`, f32, QAT off) | Layers 0–1 cosine > 0.9999, logits > 0.99; greedy DSpark matches serial |
| Chat template (`tests/dsv41/dump_dsv41_template_cases.py`) | Byte-exact across all reference encoder cases |

## Non-BOS expert guard

A pack may specify `non_bos_expert_mask` in `config.json` (root overrides `text_config`; decimal layer keys, up to 16 experts/layer, requires valid `bos_token_id`; `{}` explicitly disables). When absent, `dsv41_model.init` SHA-256 hashes the first 4,096 bytes of layer 0's `hc_attn_fn` (`f32`). If it matches `DeepSeek-V4.1-Flash-1214` (`5204b5e0...`), it resolves all 22 BOS-spine experts across 19 layers (`L15..L37`) by matching low-64-bit SHA-256 of the first 128 bf16 bytes of each `layers.<L>.ffn.gate.weight` row — working automatically across native and expert-permuted STQ packs. Listed slots receive `-10000` pick bias on non-BOS tokens (dropped experts stay `-inf`); BOS rows keep original text bias. Set `SUSHI_DSV41_NON_BOS_GUARD=0` (or `false`/`off`) before load to disable.

<a id="fused"></a>
## Fused kernels

`src/dsv41/dsv41_kernels.zig` and `src/kernels/dsv41/*.metal` implement precompiled Metal kernels (`SUSHI_DSV41_COMPOSED=1` falls back to composed Cooler op chains for KLD A/B).

| Group | Kernels | Role |
|---|---|---|
| Attention (wide) | `dsv41_attn_nax[_fp4_kt32\|_kt32]`, `dsv41_attn_fused[_fp4]`, `dsv41_dequant_comp_fp4`, `dsv41_attn_softmax` | Online f32 softmax + sink over window + picked/packed FP4 rows; NAX `matmul2d` default when `attnNaxFits` and load probe pass. For `fp4_e4m3` NVFP4 (`MODE == 2`), `dsv41_attn_nax_fp4_kt32` uses zero-hoist inline `unpack_f16` (`DSV41_E2M1_PAIR_LUT` + `DSV41_E4M3_LUT`, bit-exact in f16) 1-pass `half × half` `KT=32` with `QSAFE` prologue rescale (`max(abs(Q)) > 16384` folded into softmax scale) and `KSAFE` window-tile power-of-2 rescale (`max(abs(u)) > 32768 -> <=16384`, `10,560 B` TG, `3 TG/slice`, `1w` banks, zero `128 MiB` BF16 hoist buffer); non-NAX Macs and `fp4_ue8m0` (`MODE == 1`) retain BF16 hoisting (`dsv41_dequant_comp_fp4`) and SIMD `_fused` fallback |
| Attention (decode/verify) | `dsv41_attn_dec_nax*`, `dsv41_attn_decode*`, `dsv41_attn_split*`, `dsv41_attn_merge*`, `dsv41_attn_dspark_nax*` | Per-row window + selected attention with folded inverse RoPE, optional FP8 QAT epilogue, grouped output (`OG`), and `_ride` HC-split piggybacking; for `fp4_e4m3` NVFP4 (`MODE == 2`), packed NAX decode/split/span kernels run the zero-alloca `unpack_f16` `KT=32` `QSAFE`/`KSAFE` path (`17,472 B` TG; split-K scales `pacc` by `1/128` so `pl` merges with `sink` identically); `MODE != 2` retains `KT=16` bfloat; joined NAX MS4 split/merge handles up to 4 slots / 32 rows per dispatch pair (64 verify rows per output) |
| Indexer & picks | `dsv41_index_scores_fp4`, `_gather`, `_nax`, `_nax_gather`, `sushi_index_tile[_nax]`, `dsv41_index_qprep`, `dsv41_unpack_picks[_slab\|_unique]`, `sushi_topk[_below\|_chunk\|_merge]` | Packed FP4 / NAX integer-exact index scoring, tile scoring, pick unpack (direct or KV-offload slab LUT), radix/split top-k |
| Hyper-connections | `sushi_hc_stage[_x\|_z]`, `dsv41_hc_stage_fast[_ex]`, `sushi_hc_mix[_nax]`, `sushi_hc_norm`, `sushi_hc_expand`, `dsv41_hc_expand_v4[_fp32]` | Narrow/wide Sinkhorn collapse/mix/norm/expand; `hc_mix_nax` runs wide `[rows, 20480] × [24, 20480]` on NAX (two-half f32 weights) when load trial passes |
| RoPE, KV ring & Engram | `dsv41_rope_tail[_ip]`, `dsv41_kv_row[_ring_ip\|_batch]`, `dsv41_rope_kv[_ring\|_ring_ip]`, `dsv41_engram`, `dsv41_pack_fp4`, `dsv41_unpack_fp4`, `dsv41_qat`, `dsv41_append_comp_slab` | Fused query rotation + window norm/QAT + in-place ring write; fused Engram gating; FP4 pack/unpack |
| Router, MoE, Ablation & DSpark | `dsv41_gate`, `dsv41_route[_split\|_split_slots]`, `dsv41_moe_gu`, `dsv41_moe_dn`, `dsv41_moe_act`, `dsv41_moe_combine`, `dsv41_dense_f32x`, `dsv41_abl_proj`, `dsv41_markov_row[_only\|_masked\|_batch]` | Router GEMV, 2-barrier top-k + FFN HC split + GPU slot map lookup; native FP4 decode/prefill MoE; width-exact f32 dense matmul; single-dispatch vec4 ablation projection (`bf16`/`f16`/`f32`, scalar fallback); single-slot, row-only/mask-fused (`dsv41_markov_row_{only,masked}.metal`), and batched-slot Markov step (`MARKOV_PACK_SOURCE` translates `0x7fffffff` sentinel to `0xffffffffu` before adding `v_off`) |

Packed NAX NVFP4 rounds the shifted softmax weights once to half. Indexed and gathered packed rows must agree bit for bit. Unpacked NAX uses two BF16 terms for each probability, so its output can differ even with identical K and V. Normalization uses dead score storage after the two RoPE tables, keeping the last tile’s corrections live for slower SIMD groups.

Decode layer fold stack (bytes-equal): `wq_a` norm in finish, `wo_b` reading `wo_a` partials at 1 row, attention `_ride` carrying HC split (`RideSplit.allow_expand` decouples `hcExpand` folding from `pa.mix.z` split riding so ablated TP1/TP2/TP4 decode keeps `dsv41_attn_dec_nax_ride` + `segFfnIn` while projecting `o_sum` before expand), `wo_b` finish expanding the stream (`sushi_trellis_rows_finish_expand`), grouped head outputs (`OG`), routed reduce writing the expanded stream (`moeDecodeClampedSharedFusedExpand`), and router + FFN HC split + slot lookup (`dsv41_route_split_slots`). `dsv41_projection.zig` caches immutable GPU direction vectors (`hash != 0`) in a side-partitioned `[2][8]` threadlocal `dir_cache` (freed via `dropSide` / `arch.runtime_traits.drop_host_arrays`), pre-warmed via `warmDirection` for read-only hits inside `.narrow`/`.wide` arenas (`0 PlanEscape`).

<a id="gaps-against-the-reference"></a>
## Gaps against the reference

- **Linear-input fake quantization (`act_quant`):** skipped (matching upstream mlx-serve).
- **F16 attention arm (`Model.attn_f16`):** kernel compiled (`dsv41_attn_softmax`), disabled pending KLD gating.

<a id="dspark"></a>
## DSpark (built-in speculative drafter)

Three sliding-window stages (`mtp.0..2`, window 128, RoPE theta 10,000, no YaRN, 128 routed experts top-3 + 1 shared expert each) draft a 5-token block `[t1, noise × 4]` in one parallel pass.

- **Inputs & heads:** Concatenated mean over the 4 HC streams entering layers 37–39 (after Engram) feeds `main_proj` + `main_norm` into each stage's 128-row committed ring. Stages attend over ring + 5 block rows without an intra-block causal mask. The final stage reads through the trunk `lm_head`; each position adds the rank-256 f32 Markov bias (`dsv41_markov_row` / `dsv41_markov_row_batch`, reading bf16 head directly; sampled GPU drafting fuses `suppress_mask` into `dsv41_markov_row_only` / `dsv41_markov_row_masked`, pre-warmed by `warmOwnMarkovRow` for 0 late pipelines) and emits a confidence logit. `draftPass` queues `writeFixed` before settling `all`/`view`/`conf` in a single `evalAll` call and skips unused `markov_pick` dispatches in stochastic verify.
- **Eligibility & controls:** Enabled by default when the pack ships `mtp.*` (`dsv41_source.shipsDspark`); `--no-mtp` / `mtp: false` drops it. Forced tool calls decode serially (`dsv41_dspark.drafterEligible`). `--mtp-min-depth` / `--mtp-max-depth` clamp verify width to `depth + 1` (refused past the block size). `--max-mtp-ctx` ends drafting past the configured context length.
- **Sampled, penalties & thinking bounds:** Sampled requests treat greedy drafts as a point mass or run GPU Leviathan rejection sampling via `sampler_draw.rejectionVerdict` (5-kernel parallel `REJ_P1..P5`, `G = 16` TGs, `4096 <= vocab <= 2_097_152`, with deferred fallback to `sushi_sampler_reject`; single-row draws use 64-TG `SD1_P1..P5`, `4096 <= vocab <= 8_388_608`). Repeat/presence penalties shift verify rows (`penaltyShiftRows`). Thinking budgets (`budget_tokens` / `reasoning_budget_tokens`) cap verify width to remaining thought room and resume DSpark for the answer after closing.
- **Rollback:** Backbone window rings carry `verify_slack` rows (`64` on resident single-node NAX when spec is on via `dsv41_config.verifySlackFor`, else `ring_slack = 16`) so rejected verify rows never overwrite live reads; compressed/index stores rewind by row count, open pooling groups re-slice from saved concatenations, Engram history truncates, and stage rings commit only kept main rows.
- <a id="dspark-grammar"></a>**Grammar / JSON schema (`row_grammar.zig`):** walks a scratch copy of the grammar and reasoning state over the draft tokens to build per-row masks, stopping the verify block at the first forbidden draft or forced boundary (`Constraint.rowsDraftable`).
- **Adaptive verify width (`src/drafter_rows.zig`):** chooses verify rows `R` maximizing expected tokens/ms using calibrated confidence probabilities `p_j` (`dflash_policy.chooseRows`) against bounded online estimates of `plain` and `step` ms. On streamed loads (`prior >= 5 ms`), negative `Policy.edge` backs off `1, 2, 4..16` plain steps; resident loads (`prior < 5 ms`) disable `fast_backoff` (`resident_gate_cfg`) and rely on `EpisodeGate` 8-round windows + `Policy.reprice`. `SUSHI_DSV41_DSPARK_ROWS` overrides width for sweeps.
- **Copy & BurstEdit rounds (`mtp_lookup`, `drafter_round.resolveBurstArm`):** when the committed tail + `t1` matches `>= 16` tokens earlier in context (or OpenAI Predicted Outputs) and outruns the stage block, the round skips stage drafting and verifies up to `exactVerifyRows` (`16` on NAX, `8` without) for greedy/seeded/strict-exact requests (`burstStrictExact`) or streamed/TP/non-NAX loads; on resident single-node NAX loads with unseeded sampled requests (`burstArm`), `BurstController` widens copy verify up to `64` rows (`burst_ring_slack`) in `.wide`. Copy rounds step past 8 rows only after `CopyBackoff.wide_after` consecutive full-hit rounds (doubling up to cap on misses).
- **Width exactness (`Model.widthExact`):** On STQ packs, every trunk linear runs the same arm across verify widths (`project_rows.Mode.exact`; `lm_head` stays SIMD; `dsv41_dense_f32x` for index head weights; per-row attention split counts), so greedy and seeded sampled replies (via `random.drawKey` / `sampler.engineDraws`) are invariant to the adaptive round mix (`SUSHI_DSV41_DSPARK_EXACT=0` trades exactness for width-specialized arms). Native FP8/MXFP4 checkpoints are not width-exact and verify greedy/seeded requests at fixed `R = 3`.
- **Grouped DSpark (`dsv41_sched.zig`, `group_sched.Runtime`, `dsv41_forward.draftBatch`):** When `>= 2` slots decode concurrently (`rows_company_min = 2`), eligible slots draft in one batched pass (`attnDsparkNax` + `dsv41_markov_row_batch`), allocate verify widths via marginal-gain confidence knapsack (`group_spec_policy.allocateGroupWidthsWithCensus`, pruning low/non-finite confidence slots to 1 plain row), verify in one joined trunk forward, evaluate verdicts in one batched wait (`evalGroupVerdicts`), and commit in `finishVerifyJoined`. `dsv41_plan.GroupTicks` sizes the narrow arena and warms every grouped split/draft/finish pipeline via `core.dry_makes` with zero late compiles.
- **Expert prefetch (`--ssd-prefetch N|auto`, default 0):** For 2–16-row streamed verify forwards when enabled (`N > 0`, or `auto` for the adaptive credit), `Engine.probeReadRate` measures NVMe bandwidth at load (pre-faulted probe slots, `k = 2/4/8`), and `PrefetchCredit` meters lead-3 (`d = 3`) router predictions (with fractional-share carry and cache-bias-aware scoring under `--expert-cache-bias`) up to `N%` of SSD rate minus demand fills.

## Head-less lookup speculation (`--no-mtp`)

On a width-exact (`widthExactLayout()`, STQ) `--no-mtp` load (no DSpark stages loaded), head-less lookup speculation is enabled by default (`Model.lookup_spec`, `Model.hasVerifySlack()`; `SUSHI_LOOKUP_SPEC=0` disables it) without allocating DSpark stage rings (`st.ds` stays empty, `verify_mh` and `PassFixed.targets` stay unallocated, and prefix checkpoints write main KV rings only—restoring cleanly across `--no-mtp`, lookup-only, and `--mtp` loads). `dsv41_drafter.headOf` wires the trunk as a lookup-only drafter (`Drafter.isLookupOnly()`), so `drafter_round.measuredRound` drafts solely from `lookup_spec.zig` (4-gram request lookup + 3-gram/2-gram consensus fallback scanning the prompt slice directly in 8-lane chunks + adaptive per-width cost model) with zero stage drafts (`--no-mtp-lookup` disables lookup drafts at runtime). At `c >= 2` concurrent slots, grouped DSpark stays off (`m.dspark == null`) and slots fall back cleanly to `plainBatchedForward`. On streamed verify rounds, `EV-ZMSC` (`StqStream.clampVerifyTailOnMiss`, default on, `SUSHI_EV_ZMSC=0` to disable) clamps low-survival miss-heavy dead tail rows to an unused cached expert (`map[e] >= 0` absent from live rows `0..exact-1`), keeping live rows bit-exact with zero dead-tail SSD fills. Greedy text matches serial decode with expert-cache bias off; non-width-exact layouts keep lookup speculation off.

Knobs: `SUSHI_LOOKUP_SPEC` (`0`/`1`, default `1`), `SUSHI_LOOKUP_WIDTH` (`2..16`, default `8` verify rows), `SUSHI_LOOKUP_GLOBAL_TOKENS` (default `0` = cross-request corpus off; opt-in token cap), `SUSHI_EV_ZMSC` (`0`/`1`, default `1`). Memory overhead is backbone ring slack (`layers * 16 * head_dim * 2` bytes) plus `verify_pend_*` buffers (no `st.ds` stage rings and zero global `.bss`).

<a id="stq"></a>
## STQ packs

Packs carrying `expert_quant` and `trunk_quant` ([pack-format](pack-format.md#dsv41-stq)) serve:
- Routed experts as tile-major PAIR1 rate-group pools (`dsv41_stream.StqStream`, clamped SwiGLU).
- DSpark stage experts as resident ragged banks.
- Trunk linears and `lm_head` as SPEC1 banks (`dsv41_weights.Stq`), with `wq_a`+`wkv` (and ratio-1 compressor `wkv`, or pooling `wkv`+`wgate`) stacked at load for decode widths `<= 8` rows.
- Shared expert fused onto the routed chain at decode width (including waiting BF16 STQ layers through the queue width, DSpark stages, and resident layers) and into routed prefill launches on wide chunks.
- **Speculative route queueing (`Model.route_spec`, up to `route_spec_rows = 8` rows):** queues each layer's routed chain from the GPU expert-to-slot map before reading picks on the host, then settles (`StqStream.settle`) after submitting the next layer. On partial misses, `stqRoutedRedo` recomputes only missed picks while reusing kept down planes (`rate_groups.Kept`) and rebuilds only the invalidated successor; a pass exceeding `Model.route_spec_rebuilds` (3 + 1/3 built) stops queueing.
- Through eight rows, unadapted BF16 STQ layers that fold the hyper-connection expand use the same shared expert and rounding when queued, replayed or waiting for picks. The v7 SSD namespace isolates states computed before this change. Cache-biased routing can still change the picks.
- **Deferred head & lazy start:** One-row greedy decode (`ForwardCtx.lazy_logits`, `dsv41_forward.extendLazy`) and DSpark verify defer logits evaluation so the GPU stays queued through embedding + layer 0 while the host reads the previous token and hashes Engram IDs.

<a id="drop-expert"></a>
## Expert drop (`--drop-expert n`)

Uses the pack's `expert_usage.json` (`src/expert_usage.zig`, [pack-format](pack-format.md#expert-usage)) to drop the `n` least-used routed experts per backbone layer (`n` a multiple of 8 to align with the 8-expert router threadgroup; `0` = off). Dropped experts receive `-inf` in `gate_bias` (and `gate_bias_vl`), are never loaded, billed, or cached, and never empty a rate group (retaining the group's most-used expert if needed, or refusing with `DropEmptiesRateGroup`). DSpark stage experts are never dropped. `sushi kld compare --drop-expert n` scores pruned students; `capture` refuses it.

<a id="prefix-cache"></a>
## Prefix cache

SSD-first by default (`--prefix-cache-disk`); `--prefix-cache-mem` enables RAM retention ([engine-prefix-cache](engine-prefix-cache.md)).

- **State layout (`src/dsv41/dsv41_prefix.zig`, `dsv41_snapshot.zig`):** A restore point captures window rings, open pooling groups, compressed/index rows, and DSpark stage windows (~6 MB fixed + 890 B/token); Engram history rebuilds from prompt token IDs. SSD entries store compressed/index rows once in 8,192-token segments (`g<n>.safetensors`, `row_span = 8,192`, hard-linked across sibling entries sharing a prefix) and per-point fixed state in `s<pos>.safetensors` (up to `disk_checkpoint_cap = 160` points/entry; RAM keeps `checkpoint_cap = 4`).
- **Namespace (`dsv41_prefix.diskLayoutKey` / `layoutKeyWithLoopOffload`):** Base tag is **`dsv41-state-v7`** shared across both DSpark on and off (window slack remaps on cross-mode restore), suffixed with any active numerical/layout variant: `-simd`, `-hcalu`, `-composed`, `-dsparkinexact`, `-drop<n>-<digest>`, `-pick<hex>`, `-cbias2-<hex>`, `-tp<N>`, `-kvoff2` (when KV offload is on), `-loop<digest>-T<depth>` (plus `-cd`, `-ee`, `-rw` when active), and `-map<xxh64>` (Engram token map digest).
- **Live rollback & seats (`dsv41_prefix.Live`, `arch/seats.zig`):** Append-only rows allow multi-turn follow-ups to roll back in RAM to any of the deepest `live_point_cap` (8) live points (grid points, prompt-end snapshot right before `<｜Assistant｜>` via `snapshotBackoff`, post-`</think>` thought point on thinking+tools turns via `dsv41_thought_point.zig`, and reply-end point via `keepEndPointDsv41`) without reading SSD (`point_slots = 12` pre-allocated per state). Unflushed live points write to SSD only on eviction, conversation switch, model unload, clean shutdown, or 300 s idle (`flushLiveDsv41`). On multi-row Cooler loads (`serves_rows`), `max_concurrent` seats track per-conversation live states; admission evicts LRU seats to SSD when headroom is needed, and unseated overflow requests stream grid/end points straight to SSD.
- **Row-store sizing:** Stores allocate to the request's final length at `bindRequest` (`storeRows`, no mid-request growth) and trim back to used + 1/16 (`rows_grow_div = 16`) on `Request.reset` (`src/row_store.zig`).

<a id="interleave-width"></a>
## Prefill/decode interleave & concurrency

- **Interleave chunk:** `dsv41_config.interleave_chunk = 2,048` rows when a prefill runs alongside decoding requests (narrower chunks pay the fixed per-chunk weight read overhead more frequently).
- <a id="concurrency"></a>**Joined decode (`dsv41_sched.coolerRows`, `dsv41_forward.extendRows`):**
  - **Resident NAX Cooler (`!exact_matmul`):** joins up to `64` concurrent request slots (`joinedSlotsCap() = NAX_ROWS_MAX = 64`; `16` on SIMD via `simd_joined_slots = 16`) and up to `192` total verify rows (`JOINED_NARROW_ROWS = NAX_WIDE_JOINED_MAX = 192`).
  - **Streamed Cooler (`--max-concurrent > 1`):** joins up to `arch/sched.streamedRowsCap` slots on width-exact STQ packs when expert cache headroom supports multi-row reuse; `--max-concurrent 1` stays 1-row (`single_request_streamed_one_row = true`).
  - **Projection arms by total joined rows:** `1..16` rows take exact single-launch BF16 NAX / SIMD arms (bit-exact with solo); `17..32` rows route contiguous dense Trellis projections (`wq_b`, `wo_a`, `wo_b`, `lm_head`, `ds.main_proj`, `engram.wkv`, indexer) through `projectRowsI8` (or 2×16 BF16 fallback) with stacked `attnIn`/`comp.shared` via `projectRowsSegmented` and `moePrefillSharedFusedEarly`; `33..64` chunk in 2–4 passes; wider grouped verify up to `192` rows uses sorted MoE + dense GEMM.
  - Attention runs per slot (or batched in joined NAX MS4 split/merge up to 4 slots / 32 rows per dispatch pair, 64 verify rows per output); Engram gathers and projects across joined requests in one launch (`joinedEngram`); `PassFixed` allocates per-slot buffers (`max_joined_slots = 64`, `slot_row_cap = 17`) decoupled from narrow stream buffers (`narrow_cap = 192`).

<a id="image-input"></a>
## Image input

Enabled by default on all loads (`--no-vision` or `vision: false` skips it, saving 0.50 GB; images then return 400). Each image expands `<｜deepseek_image｜>` (`image_token_id`) into `[start] + ([n_w] + [newline]) * n_h + [end]` tokens.

- **Processor (`src/dsv41/dsv41_vision.zig`):** `planGrid` chooses the 14 px patch / 3×3 aligner canvas (`<= 1,024` span tokens), Pillow-exact bicubic `letterbox` (gray 127), normalized `(x/255 - 0.5)/0.5` in `(c, py, px)`. Bit-exact to reference `image_processor.py` after bf16 rounding.
- **Tower (`Dsv41Vision`):** 32 pre-norm blocks (16 heads, 2-D RoPE, SwiGLU) + 3×3 `Aligner`, query chunks of 512. Loaded bf16 on disk (0.97 GB) and requantized at load to affine 8-bit g128 (0.50 GB, 322 matrices; `--vision-bf16` keeps bf16; [dsv41-memory](dsv41-memory.md#vision-requant)). Runs natively on Sushi Cooler (`Dsv41Vision.useEngine`, checked by `engineGap`) with pipelines cached in the manifest.
- **Trunk & prefix cache:** Image rows splice into embeddings (`VisionRows.offset`), route experts via `gate_bias_vl`, skip Engram writes, and hash as `Hash.DEAD` (no n-gram crosses an image). Unbacked image IDs in text act as plain tokens (keeping `Hash.DEAD`). Prefix lookups key on pixel hash and only encode images past the restored prefix.
- **Proof:** `tests/dsv41/dump_dsv41_vision_fixtures.py` (`zig build test -Dtest-filter="dsv41 vision"`), live check `tests/test_media.sh`.

## Looped reasoning (`--loop`)

Cooler-native recurrent-depth execution (`--loop [<dir|off>]`, `--no-loop`, `--loop-depth T`, `--loopcd-omega`, `--loopcd-ref`, `--loop-exit-cos`; `src/dsv41/dsv41_loop.zig`, `src/loop_bundle.zig`) running a contiguous core of ratio-1 decoder layers `[core_start, core_end)` for `T` passes:

- **Defaults & zero-overhead off:** Off by default (`config.loop.active = false`, zero bytes allocated, byte-identical to stock; non-control `T = 1` also matches stock bit-for-bit). When enabled without overrides: `default_depth = 3` (clamped to `meta.passes`), `default_cd_omega = 0.15`, `default_cd_ref = .prev`.
- **Bundle loading & safety (`dsv41_loop.zig`, `dsv41_serving.zig`):** Resolves `--loop <dir>` or baked `<model-dir>/loop/loop.json`, verifies SHA-256 checksums and checkpoint compatibility (`isIncompatible1017AdapterForModel` blocks loading the official `1017` adapter on `1214` checkpoints via layer-0 `hc_attn_fn` SHA-256), pre-bakes `tanh(gs)` in f32, pre-transposes LoRA `A` matrices, stacks shared-input pairs (`wq_a`+`wkv`, `shexp_w1`+`shexp_w3`), and supports optional pre-folded `folded_trunk.safetensors` (`spec1-w15` LDLQ) and TP1 `folded_dspark.safetensors` (up to `folded_dspark_max_block = 15`), both bound to the checkpoint via unquantized `hc_{attn,ffn}_fn` anchor SHA-256 (`v2`, invariant across `pack_revision` and STQ bitwidths, with legacy `v1` compatibility), plus `delta_rms_match`.
- **Forward, early exit, DSpark & billing:** Pass `q > 0` applies `loop_ops.entryApply`, swaps core window rings with `State.extra_rings` (`(T - 1) * core_len` rings with `ring_slack`), and enables `core` LoRAs; coda enables `coda` LoRAs and runs `loop_ops.loopCdHidden` (per-row `thinking_mask`, 0 dispatches when inactive). Optional token-level unanimous early exit (`--loop-exit-cos` / `SUSHI_LOOP_EXIT_COS`, requires `T >= 3`, up to `early_exit_max_rows = 32`) stops further core passes when cosine exceeds threshold. `arch.reconfigLoopParams` pre-allocates `visit_sched` and rolls back loop/config state atomically on OOM. DSpark snapshots/rolls back `extra_rings` and prefetches streamed experts by logical visit (`setVisitSchedule`). Billing adds `loopResidentBytes` + `loopExtraRingBytesWith`, and prefix namespaces salt with `-loop<digest>-T<T>[-cd...][-ee...][-rw...]`.

## SSD KV offload (`dsv41_offload.zig`)

Host-predictive exact SSD KV offload (`dsv41_bill.kv_offload.policy = .host_predictive_exact`) stores compressed KV rows (`ls.comp`) of the 4 `isKvSource` layers in 16 KiB `dsv41_slab_layout` pages (`SlabLayout.init` uses 64-bit sizing with `max_page_bytes = 1 GiB` and `ceilPowerOfTwo`; `offload_pinned_tail_slabs = 3`, `offload_max_pinned_windows = 2`):

- **Direct LUT (zero-event):** While the slab pool has not evicted, appended pages stay pinned in GPU-visible `page_lut[slot, kv_src, page]` and `dsv41_unpack_picks_slab` reads them directly with zero events or SSD I/O.
- **Split-CB SSD:** Once the pool fills (`free_slabs <= headroom` or eviction occurs), `transitionDirectToSsd` flushes GPU writes, pushes sealed pages to `kv_offload.Manager`, and resolves subsequent picks on the CPU listener thread via dual-path `MTLSharedEvent` sync (`ev_gpu_step` -> dedup fetch -> `ev_cpu_ready`).
- Prefix-cache entries use `.kvp` sidecars and the `-kvoff2` namespace tag so offloaded and all-RAM entries never collide.

## Tensor parallelism, adaptive TP & session migration

- **Adaptive TP (`dsv41_adaptive.zig`):** Rebinds resident projections across TP1, TP2, and TP4 while sizing one shared arena to the worst-case envelope across all three world sizes. DSpark drafts on rank 0 using full-width local views; ablation selections replicate to followers; vision-capable followers hold one billed input block per chunk.
- **TP prefill overlap & SP indexer:** On static-ledger resident TP loads, chunks of `>= 2,048` rows split encoder layers `0..ced_split` into two microbatches (`runEncoderMicrobatch`) to overlap RDMA collectives with GPU attention/MoE (`SUSHI_TP_OVERLAP_STATS=1`). The row-sharded indexer (`SUSHI_DSV41_TP_SP_INDEXER`, auto from 8,192 tokens) scores each rank's row slice of each 256-row span over all span keys and gathers picks once per layer, matching unsplit picks bit-for-bit. TP completion prompts use `completion_backoff = 1` (vs 30 on TP1) to avoid 30-token RDMA tail prefills.
- **Session transfer (`dsv41_transfer.zig`):** Serializes committed token IDs and compressed KV state of a parked text session for Sushi-to-Sushi migration, validating pack/KV/ablation compatibility before publishing as a live prefix. Media and loop `extra_rings` snapshots are unsupported.
