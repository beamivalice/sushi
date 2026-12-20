# Architecture: MiMo-V2.6-Flash (`mimo_v2`)

> [!WARNING]
> **Unsupported from 1.5.1 / legacy MLX only (`cutoff in 2.0`):** `mimo_v2` has `guest = false` (`gate_rank = 1`, `default_arch = true`) in `src/arch/registry.zig`, `packs.published = false` (`packs.aliases` empty), no active tests/benchmarks/tuning, and no `cooler` hook in `src/mimo2/arch.zig` (legacy MLX only until removal in Sushi 2.0).

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [engine-exl3-experts](engine-exl3-experts.md), [engine-expert-streaming](engine-expert-streaming.md), [engine-kv-cache](engine-kv-cache.md), [engine-memory-admission](engine-memory-admission.md), [quality-kld](quality-kld.md), [perf-baselines](perf-baselines.md).

## Product policy

- **MCG EXL3 target:** served historically via `MiMo-V2.6-Flash-Sushi-2.3bpw` (K2.25 experts, last layer K4; `packs.published = false`).
- **Thinking defaults ON** (`thinks_by_default = true`): `mimo_chat.zig` (`effort.Offer`) and `mimo2_flags.zig` only toggle `.off` and `.on` (`off` disables thinking; any other word maps to `.on`, no tiered budget levels).

## Checkpoint & storage

- **Geometry:** 48 layers (layer 0 dense MLP, `first_moe_layer = 1`), hidden `4096`, `256` routed experts (`top-8`, intermediate `2048`, 302.8 B params stored MXFP4), ~8 B dense (`qkv_proj` + layer-0 MLP FP8 E4M3 with 128×128 F32 block scales, `o_proj` / `lm_head` / `embed_tokens` BF16 untied). `9` global layers (`4` KV heads, K `192`, V `128`) and `39` sliding layers (`128`-token window, `8` KV heads, learned softmax sinks).
- **Loaded components:** text trunk + vision tower (`MiMo-ViT`, 364 BF16 tensors, `1.457 GB`, skipped under `--no-vision`) + 3 MTP heads (`model.mtp.*`, ~396 MB each, loaded under `--mtp`, [mimo2-mtp](mimo2-mtp.md#mimo)). Audio encoder, speech embeddings, video, and the checkpoint's DFlash drafter are not loaded.
- **Original checkpoint (teacher):** `.mxfp4_individual` streams per-expert U8 payloads into U32 slabs unchanged; FP8 trunk runs as stored via `fp8_block.zig` (plain SIMD Metal for 1–16 rows, billed BF16 dequant scratch + matmul wider; on NAX, serving forwards of 9–128 rows take the matrix-unit tile, never used during `kld capture`). Packed QKV is rank-local (`tp = 4` solved from geometry).
- **Served EXL3 pack:** resident experts (`mimo_config.usesSourceTrunk`, `mimo2_load.weights`), stored affine-8 (`g64`) for `o_proj`, `lm_head`, and `embed_tokens`; FP8 linears stay FP8. Load holds one 2-bit coarse copy of `lm_head` (~0.19 GB, billed via `mimo_bill.coarseHead`) in `Trunk.arch_state.mimo2` (`mimo2_state.zig`) for both MTP drafting and greedy shortlist readout (`mimo2_shortlist.zig`).
- **Arch isolation:** `mimo2/arch.zig` provides `moe` hooks (`mimoRouterLogits`, `computeMimoRouting`, `widensRouter`) and `mimo2_state.State` so `src/trunk.zig` imports no `src/mimo2/` file. `model.loadWeightsForConfig` is the single loader decision.

## Geometry and math

- `hybrid_layer_pattern`: `0` = global, `1` = sliding. Partial RoPE rotates the first `64` dims (`head_dim * partial_rotary_factor`); V is multiplied by `attention_value_scale` **before** caching; attention scale uses the `192`-wide key; two RoPE bases.
- **Routing & sinks:** F32 inputs/weights (`moe_scores_f32 = true`, router widened to F32 once at load on source trunks), sigmoid scores with selection-only correction bias and unbiased normalization (`1e-20` eps). Softmax sinks apply to sliding layers only (extra denominator column, not a key).
- `attention_chunk_size` is unused; sliding layers mask a query against the `127` preceding keys (`mimo v2 fixture`).

## Expert streaming and imatrix

- `first_moe_layer = 1` excludes layer 0 from expert slabs and cache budgets. MXFP4 uses 6 operands across 9 component slots (absent biases acquire no slab). MTP is refused while streaming; `--expert-pick-tolerance` compares sigmoid probabilities.
- Imatrix (`imatrix.Arch.mimo_v2`) taps `model.layers.{L}.mlp.experts.*` (forcing the sorted expert arm) plus dense inputs `o_proj` and `lm_head` via `Collector.observeLinear`.

## Sliding layers: the ring

- Sliding layers ring (`ModelConfig.swaRingTokens`, `KVCache.setSwaRing`): store `sliding_window + SWA_RING_SLACK` (`128 + 512 = 640`) rows, compacting when slack fills. `KVCache.handOffRingViews` / `ringCompact` immediately release pre-compaction buffers.
- Ringed `offset` is local (`absSeqLen = base + offset`); rewinding below the retained window fails with `SlidingRingRewindPastWindow` and falls back to cold prefill.
- **Prefix cache:** hot entries hold only retained rows (`snapshotRetained`), never full ring capacity, plus a prompt-end ring checkpoint (`window + 30 = 158` rows: `30 MiB` BF16, `16 MiB` kv8). Slots bill `SLOT_RING_CHECKPOINTS = 6` copies; hot entries keep up to `8` (or `2` beside an SSD tier, `RING_CHECKPOINT_RAM_KEEP`). SSD tier persists global-layer chunks plus per-point `r{pos}.safetensors` ring files (manifest v9).
- Per-token KV: BF16 `288 -> 22.5 KiB`, kv8 `153 -> 12.0 KiB`; ring per slot: `122 MiB` BF16, `65 MiB` kv8.

## Attention kernels

- **Prefill (fused on all layers):** `sushi_attn_pd` (SIMD) / `sushi_attn_pd_nax` (M5 matrix units, ~3× faster on global layers) handles `qk 192 / v 128` with template flag `SINK` for sliding layers, reading quantized caches directly (`fusedSdpaPrefillKv`). Global forwards `< 16` rows run row-by-row (`MimoAttnArm.prefill_rows`) to match serial decode without unbilled score sheets.
- **Global-layer decode (`mimoGlobalDecodeArm`, chosen per step from live key count):**
  - M5 (`matrix_g17`): `sushi_qkv_mpp` (`>= 4096` keys, 4 simdgroups with register-prefetched words).
  - M1–M4 / `SUSHI_FORCE_GPU_FAMILY_FALLBACK=1`: QSA split-K (`qkvAttnSplitKKernel`, `>= 4096` keys, 512 keys/split, 64–128 splits).
  - `< 4096` keys: dense rebuild (billed via `kvDequantScratchBytes`).
- Long-prompt TTFT is dominated by global-layer attention (~26% at 64K, ~43% at 128K, ~62% at 256K at chunk 2048; [mimo2-perf](mimo2-perf.md#mimo-longctx-prefill-attn)).

## Decode dispatches

- **QKV:** single FP8 `gemv3` per layer with `RowSplit.v_scale` folded in. Direct arm (`<= 8` rows, `MIMO_VERIFY_ROWS_MAX`, 2 rows/simdgroup past 4 rows) keeps exact per-row decode sums; staged arm (9–16) and NAX tile (9–128) reassociate.
- **Fused norm & prep:** `fusedAddRmsNormUngated` / `fusedAddRmsNormRouted` fuse residual add + RMSNorm; `mimoDecodeQkvPrep` (`<= 8` rows, kv8, FP8 QKV) fuses Q/K RoPE + K/V kv8 quantization into one dispatch (~380 fewer primitives/forward, bit-identical). Custom kernels always write fresh outputs to preserve MLX copy-on-write for prefix snapshots.

## Batched decode

- Concurrent plain slots decode as rows of one forward (`forwardMimoBatchedDecode`, up to `rowCap = 4` slots, no padding, per-slot attention/compaction via `mimoAttnCore`), bit-identical to solo ticks (`tests/mimo2/test_mimo_batched_equivalence.sh`).
- `mimo2_sched.tickClass` returns `.mtp_group` for eligible MTP slots: crowded groups (`>= mtpCrowdThresholdFor`, 3–4 slots) drop to plain batched decode while retaining hidden state so solo MTP resumes when uncrowded ([mimo2-perf](mimo2-perf.md#mimo-batched-decode)).

## Prompt lookup decoding

- Lookup verification reuses MTP's `verify_rows` path (up to `MIMO_VERIFY_ROWS_MAX - 1 = 7` drafts) inside MTP rounds ([mimo2-mtp](mimo2-mtp.md#mimo)); greedy output is byte-identical to serial. Standalone `--pld` is removed.

<a id="vision"></a>
## Vision (MiMo-ViT)

- **Tower (`src/mimo2/mimo_vision.zig`):** Conv3d patch embed (`2×16×16` as `[1280, 1536]` Linear), `28` blocks (RMSNorm, GQA `32` Q / `8` KV heads `head_dim = 64`, SwiGLU `4608`, 2D RoPE), LayerNorm + `5120 -> 5120 -> GELU -> 4096` 2×2 merger (no merger biases).
- **Attention:** blocks `0, 9, 18, 27` full; others band `|i - j| <= 64` (row- or column-major merge units) with a per-head sink bias on **key 0** (matching checkpoint/vLLM, not SGLang's extra column).
- **Preprocessing & positions:** 1-D text positions (`<|vision_start|>` + N `<|image_pad|>` + `<|vision_end|>`), `processor_config` bounds (`8192..8,388,608`, capped at `1536²`), `smart_resize`, bilinear resize, ImageNet mean/std ×255.
- **Precision & billing:** FP32 residual/norm/RoPE/attention around BF16 matmuls (evaluated per block to cap scratch: `57 / 1645 / 1686 MB` at `196 / 8160 / 9216` patches; cos `0.99945` vs FP32 reference; `498 ms` for 1080p screenshot). Tower adds `1,457,188,864 B` resident (`mimo2_load.sourceResidentBytes`); scratch uses `mimo_vision.encodeScratchBytes` (`request_media.towerFitFault`). Streamed loads include vision only with `--vision`. Video and audio are unwired.

## Bills (the bill follows the storage in the SAME commit)

- Implemented across `src/mimo2/mimo_bill.zig`, `src/billing/root.zig`, and `src/billing/legacy_mlx.zig`:
  - `kvBytesPerToken` counts the 9 global layers; `swaRingBytes` + `SLOT_RING_CHECKPOINTS` + `ringAppendCopyBytes` (`7.3 MiB`/slot at kv8) + `batchedDecodeRowsBytes` live in `slotRingBytes`; `swaStreamBytesPerToken` bills staged prefill chunks; `kvDequantScratchBytes` bills dense rebuilds below `4096` keys; `growCoexistBytes` bills restored global-layer first-grow coexistence under disk tier.
  - `mimo_source.countResidentBytes` bills each MoE router twice (BF16 stored + F32 copy, ~0.2 GB).
  - Prefill chunk is chosen per request up to `2048` (`--prefill-chunk-max` up to `4096`), evicting the hot cache on admission (`admissionEvictsHotCache`), and reserves KV capacity up front (`reservesKvCapacity`).
  - Admission bills at kv8: `64K` `2.75 GiB`, `128K` `3.69 GiB`, `512K` `9.29 GiB` (chunk 512), `1M` `16.76 GiB` (`12.83 GB` KV alone). Resident MiMo uses the wired-limit floor (`iogpu.wired_limit_mb` minus `--wired-margin-gib`).

## Evidence

- Independent HF oracle: `tests/mimo2/dump_mimo_v2_fixtures.py` (`MIMO_V2_SOURCE`). Quality: 16×512 KLD in [mimo2-kld](mimo2-kld.md#mimo). Test commands: [tests/AGENTS.md](../tests/AGENTS.md).
