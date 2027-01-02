# Mistral 5 (`mistral5` / `mistral_large5`) Architecture & Sushi Implementation

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [pack-format](pack-format.md), [engine-arch-seam](engine-arch-seam.md), [engine-prefix-cache](engine-prefix-cache.md), [engine-expert-streaming](engine-expert-streaming.md).

> Constraints: **Sushi Cooler only** (`cooler = .{ .opt_out = null }`, no MLX fallback; `87` precompiled Metal kernel specs in `src/mistral5/metallib.zig`), **`kv_quant = 8` only** (`sym_i8_gs16` DSA cache), and **`pair_major` W16 `PAIR1` only** for STQ packs (`reads_pack_order = false`).

---

## Status & Registry

- **Registry (`src/arch/registry.zig`):** `mistral5`, `model_types = { "mistral5", "mistral_large5" }`, `gate_rank = 2`, `guest = true`, `metallib = src/mistral5/metallib.zig`, `config = src/mistral5/mistral5_config.zig`.
- **Published Pack Aliases (`src/mistral5/arch.zig`):**
  - `nemochonk-nano:2bpw` — `beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2bpw` (`32 GB` tier/rec, streamed)
  - `nemochonk-nano:2.75bpw` — `beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2.75bpw` (`48 GB` tier/rec, streamed)
  - `nemochonk-nano:lossless` *(default)* — `beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi` (`64 GB` tier/rec, streamed)
  - `nemochonk-flash:2.4bpw` — `beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw` (`128 GB` tier/rec, streamed)
  - `nemochonk-flash:lossless` *(default)* — `beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi` (`128 GB` tier / `256 GB` rec, streamed)
- **Defaults (`serveDefaults`):** `.ram_budget = true`; `--expert-cache-bias` uses `CacheBiasScale.unified` (`verylow` `0.20`, `low` `0.40`, `medium` `0.70`, `high` `1.20`, `max` `2.00`) plus `auto` (walks strictly inside `[0.20, 1.20]`, disabled on `hybrid_probe`) via shared `BiasController` with dual-router dispatch (`positive_score_with_bias` `q05`-centered packed `[2*E]` on Nano; `signed_logit_with_bias` shifted `[E]` on Flash) and v4 per-score-kind calibration profiles.

---

## 1. Architecture Specification

Mistral 5 checkpoints use consolidated Megatron-style sublayer indexing (`params.json` + `consolidated.safetensors.index.json`), parsed by `src/mistral5/mistral5_config.zig`. `hybrid_layer_pattern` maps each sublayer to a block: `M` (GDP mixer) or `*` (NoPE DSA full attention) opens a block, optionally followed by `-` (dense FFN) or `E` (shortcut latent MoE). Blocks without a trailing FFN (`ffn = .none`) are valid (all DSA blocks in Nano and Flash are mixer-only).

| Parameter | NemoChonk Nano-95B-A7B | NemoChonk Flash-422B-A24B |
|---|---|---|
| `dim` / `hidden_dim` / `vocab_size` | `3072` / `12288` / `262144` | `5632` / `22528` / `262144` |
| `n_layers` (sublayers) -> `n_blocks` | `72` -> `40` (`32` GDP, `8` DSA) | `92` -> `52` (`40` GDP, `12` DSA) |
| FFN blocks | `4` dense (`0, 1, 38, 39`), `28` MoE (`3..37`), `8` none | `4` dense, `36` MoE, `12` none |
| `max_position_embeddings` / `norm_eps` | `1,048,576` / `1e-5` | `1,048,576` / `1e-5` |
| Attention (DSA, NoPE MQA) | `16` Q / `1` KV, `head_dim = 256` | `32` Q / `1` KV, `head_dim = 256` |
| DSA Indexer (`fp8_indexer = true`) | `4` heads × `128`, `topk = 2048`, `eps = 1e-6` | `8` heads × `128`, `topk = 2048`, `eps = 1e-6` |
| GDP Mixer (`qk=128`, `v=64`, `conv=4`, `hh=3`) | `24` QK/V heads, `lower_bound = null` | `40` QK/V heads, `lower_bound = -20.0` |
| MoE (`512` experts, `top_k = 10`, `1` shared) | `latent = 768`, `expert_h = 4096`, `bias = score` | `latent = 1536`, `expert_h = 7168`, `bias = logit` |
| Upstream trunk quantization | `fp8_e4m3` block `1×32` (`fp8_trunk = true`) | BF16 (`fp8_trunk = false`) |
| MTP head (`n_layers = 1`, `depth = 3`, MoE+DSA) | `shortcut_moe = true`, `4` idx heads | `shortcut_moe = false`, `8` idx heads |

### 1.1 Wide Residuals (`mistral5_wide_res.zig`)
- Three FP32 residual streams per token (`num_streams = 3`, `max_forget = 0.1`, `dim <= 8192`).
- **Read:** weighted sum with `sigmoid(read_logit)` across the 3 streams, rounded to **BF16** before RMSNorm (`wide.readRotated` and fused `sushi_mistral5_wide_write_read` optionally fuse a dual mixer+shortcut read, `ROT_EXTRA` bitmask `0..3` extra H128 rotation for `FAST6-G1` decode, or INT8 pre-quantization for `FAST6-G1` NAX prefill; when `api.maxThreads < readThreads(D)` such as M1 Max `576 < 768` at `D = 5632, DUAL = true`, `writeReadRotated` falls back bit-identically to unfused `wide_write` + `wide_read`, and `wide_read` itself clamps via `clampedReadThreads` for multi-pass widths `D > 3072` or odd `D` while keeping 4-aligned `D <= 3072` on the compile-time single-pass path).
- **Write:** `s[k] = s[k] * (1 - max_forget * sigmoid(-retention_logit[k])) + (update + extra) * 2 * sigmoid(write_logit[k])` in FP32.
- Final readout combines the 3 streams via `wide_residual_readout.read_logit` before `model.norm` and FP32 `lm_head` (`unemb_logits_in_fp32 = true`).

### 1.2 Gated Delta Product (GDP) Mixer (`mistral5_gdp.zig`, `mistral5_gdp_prefill.zig`)
- Recurrent linear attention with `qk_head_dim = 128`, `v_head_dim = 64`, `conv_kernel_size = 4`, and `num_householder = 3` sequential Householder delta updates per token.
- Depthwise causal `conv4` + SiLU across `channels = n_heads * (128 + 3 * (128 + 64)) = n_heads * 704`; L2-normalized Q (scaled by `1/sqrt(128)`) and K (`l2_eps = 1e-6`).
- Softplus log-decay `g = -exp(A_log) * softplus(decay + dt_bias)` clamped by optional `lower_bound` (`-20.0` on Flash); per-update `sigmoid(beta)`. Prefill (`gdp_step_prefill`) uses parallel preload, 16B guarded `conv_filter`, and hoisted `dt_bias`.
- Mamba2-style gated RMSNorm (`norm_before_gate = false`: multiply by `silu(gate)` before RMSNorm).
- State per GDP block: FP32 recurrent matrix `[n_heads, 64, 128]` + FP32 3-row conv history `[3, channels]` (`31.65 MB` total on Nano, `65.95 MB` on Flash).
- Speculative verify trace (`mistral5_gdp_trace.zig`): fused `sushi_m5_gdp_step_trace_fused` writes a `T`-row `hist_seq` (`t=0..T-1`) plus a standalone `post_hist` (`t=T`) buffer and zero-copy swaps `post_hist` into `cache.hist` on full accept (`0` extra VRAM); `rows = 1..4` uses the 4-token tile (`12.1 KiB` TG), while `rows = 5..16` uses the register-resident 8-token `TILE8` specialization (`24.1 KiB` TG, opt-out via `SUSHI_M5_GDP_TRACE_TILE8=0`). Both `sushi_m5_gdp_step1` (warmed across `COLD=true/false` at load) and `sushi_m5_gdp_step_trace_fused` clamp their `{1024, 512, 256}` threadgroup size upfront to `api.maxThreads` so `< 1024`-grant GPUs (M1/M2) dispatch directly without `ThreadGroupTooLarge` refusals.

### 1.3 NoPE MQA + DSA Sparse Attention (`mistral5_attn.zig`, `mistral5_index.zig`)
- Pure NoPE MQA (`n_kv_heads = 1`, `head_dim = 256`, scale `1/16 = 0.0625`).
- Contiguous byte caches: quantized DSA stores `sym_i8_gs16` K+V with per-16-element FP16 scales (`576 B/tok` = `2 × (256 + 16×2)`) plus a `132 B/tok` FP8 E4M3 indexer key (`128 + 4`). Total trunk KV+index: **`708 B/tok`** per DSA layer (`5,664 B/tok` Nano, `8,496 B/tok` Flash).
- The writer zeroes nonfinite channels and clamps finite values to ±65,468.5 so even a code of 127 unpacks to a finite half. It rounds codes to nearest even using the stored half scale. A zero scale produces zero codes.
- Dense attention for `visible <= 2048`; sparse top-2048 selection (`dsa.topk = 2048`) via causal FP8 indexer beyond 2048 tokens. Long decode merges FP32 split numerators before single BF16 output rounding.
- The FP8 index scores normally use up to 32 MiB of FP32 scratch. Above 524,288 keys through 1,048,576, the G17 eight-head scorer groups 16 query rows on aligned prefill blocks with at least 4,096 rows. The largest score matrix fits the existing 4,096² float term in the DSA bill. The last 1–7 scalar rows, when present, stay on the scalar path. The top-2048 result stays in causal index order.
- **Wave 1/2 kernel paths:** `sushi_m5_sparse_mqa` runs `BK = 8` (`6,848 B` TG <= 8 KiB) with direct `gs=16` lane-to-group unpack; `sushi_m5_sparse_mqa_mma` runs 8-SG `16×32×32` register-unpack `half × half` NAX (1-pass `half` PV, `v_shift = 128`, direct `bfloat` Q prologue cast, `half2` V-scale load, zero scale shuffles, `8 KiB` TG) and loads V directly from L1 via the 4 shuffled K row IDs. Resident waves (`1..8` slots; `len == 1` delegates to `attentionInto`) dispatch batched DSA wave kernels (`attentionWave` / `selectWave`: `sushi_m5_kv_write_batch`, `sushi_m5_quant_batch`, `sushi_m5_score_batch`, `sushi_m5_sparse_mqa_batch`, `sushi_m5_sparse_mqa_split_batch`), and `dispatchCausal` splits batches straddling `p0 = 255` (`t < 16`, `n_heads % 16 == 0`) so each side matches single-token precision.

### 1.4 Dense FFN & Shortcut Latent MoE (`mistral5_mlp.zig`, `mistral5_moe.zig`, `mistral5_mxfp4_nax.zig`, `mistral5_pair1_moe.zig`)
- **Activation:** `squared_relu` with tanh clamp (`scale = 16.0`): `y = max(0, bf16(16 * tanh(bf16(x) / 16)))`, output `bf16(y * y)`. The INT8 pre-quantized path (`activateScaledQuantized`) clamps its threadgroup width to `api.maxThreads` (`relu2QuantThreads`) whenever `float4 rot[5]` still covers `D`.
- **Shortcut Latent MoE:** reads the pre-attention residual stream via `shortcut_wide_residual` + `shortcut_norm` (`shortcut_moe_pos1 = true`), projects into `latent_dim` (`768` Nano / `1536` Flash) with latent RMSNorm, routes `top_k = 10` of `512` experts (`NORMALIZED_SIGMOID`, `routed_scale = 3.16`, finite zero weights when `sum == 0` under sigmoid underflow, load-balancing bias in `.score` space on Nano and `.logit` space on Flash; fused bit-exact `sushi_m5_gate_logits_router` handles `T * E <= counter_page_words - counter_words` (`T <= 15` at `E = 512`; `T <= 62` at `E = 128`) skipping the `[T, E]` DRAM roundtrip and separate `sushi_m5_router` launch; wider `T < 64` uses multi-SG `sushi_m5_gate_logits` `rows=8, cols=1`, while `T >= 64` dispatches shared `sushi_router_pf_nax` on `matrix_g17` (`SUSHI_M5_GATE_NAX=0` / `SUSHI_ROUTER_PF_NAX=0` or non-NAX falls back to `sushi_m5_gate_logits_mma`)), runs 2-matrix experts (`w1`: `latent -> expert_h`, `w2`: `expert_h -> latent`), adds 1 shared expert, and projects back to `dim`. `mixNormRotated` passes `norm_eps` as the `EPS` function constant instead of uploading a scalar tensor per MoE layer.
- **Expert backends:**
  - **Raw MXFP4** (`mxfp4_w12`): FP4 E2M1 + UE8M0 block-32 scales; NAX INT8-activation path on M5 (`matrix_g17`, `rows >= 16` and 64-aligned dims), FP32-hidden SIMD path otherwise.
  - **Lossless Ragged MXFP4** (`mxfp4_w12_ragged`, `mistral5_lossless_kernels.zig`): zero-row-trimmed ragged MXFP4 banks (`sushi_mistral5_pack.format = "mistral5_lossless_v1"`). Uses a 16-entry `constant half` LUT (`m5_fp4_lut_h`, bit-exact including `-0.0h` / `0x8000`) for `m5_fp4_vec` / `m5_fp4_pair`, hoisting a `meta.mode == 0` raw E8M0 scale fast path (`m5_scale`) with unrolled `j=0..3` inner steps in `m5_mxfp4_ragged_decode` / `m5_mxfp4_ragged_decode_grouped`. Enters NAX when sorted (`rows >= 25` via `nax_min_rows`, overridable with `SUSHI_M5_NAX_MIN_ROWS` clamped `8..64`, or `pairs > 512`). Below that cutover, `m5_mxfp4_ragged_decode_grouped` provides an `ns==1` uniform fast path plus compile-time `fc_bool ACT_ALIGNED16` 16B BF16 activation loads. The sorted NAX prefill (`m5_mxfp4_ragged_nax_i8_gemm`) runs four SGs of `16x64x32` MPP tiles (128 threads, 64x64 tile) with `int8` weights unpacked into double-buffered TG slabs, `float` UE8M0 weight scales precomputed in TG, and per-32-block FP32 scale fma in the same K order (bit-exact epilogue and per-32-column dynamic quantization); every host launcher uses `naxGemmConfig` so thread counts and threadgroup geometry never diverge.
  - **STQ `PAIR1`** (`pair1_w12`, `mistral5_pair1_moe.zig`): `pair_major` W16 `pair1-w16-v1` codebook (`m5_p1_meta[21]` covers all 21 `rates` `24..64` in steps of 2; `sushi_mistral5_pack.format = "mistral5_stq_v1"`, `clamp_scale == 16`, `top_k <= 16`). `sushi_m5_p1_decode` runs a 4-group OT2 (32 cols/TG) multi-SG `block2` decode (`DOWN`/`SINGLE`/`NSG in {4, 8, 16}`, bank-free coalesced FP32 epilogue with deferred `*4096.0f`; `w2` defaults to single-pass `NSG = 16` for `K >= 1024` with `decodeSplitK = 1`, `w1` to `NSG = 4`; env overrides `SUSHI_M5_P1_{UP_NSG,DOWN_NSG,SPLITK}`). On M5 (`matrix_g17`), `decodeTokensG17(expert_hidden)` selects exact FP32 `.decode` up to `m <= 16` for `<= 4096` (Nano STQ) and up to `m <= 4` for `> 4096` (Flash STQ), switching to zero-shuffle 21-rate INT8 NAX above: cooperative 4-SG `BM=64 BN=32` `8 KiB` `uint4` TG weight-shared prefill (`rows > 512`, `WIN = 64`, `grid_yx = 1`, 1 barrier/`K=128`) and register-direct `KPAR=4/8` single-pass small-batch (`rows <= 512`, `WIN = 16`, `parts = 1`), plus 8-SG `mid_int8` (`prep_group = 256`) and 8× parallelized `p1_finish`.
  - **Hybrid Probe (`hybrid_probe = true`):** STQ metadata allowing mixed `PAIR1` + MXFP4 banks in a single resident-only probe (`expertStream` forces `.resident_only = true`).

---

## 2. Pack Formats & Dense Codecs (`mistral5_config.zig`, `mistral5_weights.zig`)

`params.json` optionally carries `sushi_mistral5_pack` (`pack_version = 1`):

| Pack Format | `expert_format` | `trunk_codec` | `output_codec` / `embedding_codec` | `vision_codec` |
|---|---|---|---|---|
| Raw upstream | `mxfp4` (dense) | `mxfp8` (Nano) / `bf16` (Flash) | `bf16` | `bf16` |
| `mistral5_lossless_v1` (`lossless`) | `mxfp4` (ragged) | `fast6_g1` (default) or `fast8` | `fast8` (default), `bf16`, or `fast6_g1` | `fast8` (`bento` default) or `bf16` (omitted-field fallback) |
| `mistral5_stq_v1` (`2bpw`/`2.75bpw`/`2.4bpw`) | `pair1` (W16 `pair_major`) | `fast6_g1` (default) or `fast8` | `fast8` (default), `bf16`, or `fast6_g1` | `fast8` (`bento` default) or `bf16` (omitted-field fallback) |

- `FAST6-G1` packs weights as INT32 + F32 scales (`fast6_dense.zig`), supports shared multi-projection dispatch (`fast6.linearShared`), fused H128 rotation / pre-quantization in `mistral5_forward.zig`, single-pass multi-row greedy head `sushi_fast6_g1_greedy_multi` (`BM_V = 2..8`, 131k/262k vocab), width-exact `splitk` (`N <= 1024`, uniform `NSG = 8`, `0 B` alloca), NAX BF16 `sg8x8` (`N > 1024, N % 8 == 0, K >= 512 and (K <= 4096 or N <= 4096)`), and 8-SG `gemv` (remaining `N > 1024`, TG-staged FP16 LUT + `meta_u32` prefetch, `0 B` alloca) across `BM_V = 1..8`, and `regnax16`/`regnax32` `uint2` + `SPLITS = 4`. When `shared` and `shortcut` alias the same unrotated `.fast6_g1`/`.fast8` tensor (Flash MTP), `canShareExpertInput` deduplicates `rotateA16Rows`/`quantizeRowsG1` via `projections()`.
- `FAST8` stores INT8 weights + F16 per-128 scales (`fast8_dense.zig`), with wide W8A16 GEMV (`BM_V = 1..8`, `NR in {1, 2, 4}`), single-pass multi-row greedy head `sushi_fast8_greedy_rows` (`BM_V = 2..8`, `NR in {2, 4}`; `greedyVerifyEligible` supports `1..8` rows on both `fast8` and `fast6_g1`), 16B `uint4` `rotate_a16`, and load-time `warmFast8Pipelines`. Vision `fast8` quantizes all `213` eligible 2D matrices (`3.34 GiB -> 1.70 GiB` Nano; `3.39 GiB -> 1.72 GiB` Flash).
- Widened scalar control tensors (`.read_logit`, `.write_logit`, `.retention_logit`, `.A_log`, `.dt_bias`) are promoted from BF16 to FP32 at load and billed `2×` in `heldTensorBytes`.

---

## 3. Speculative Decoding (MTP-1 Recurrent Drafter)

Implemented in `src/mistral5/mistral5_mtp.zig`, `src/mistral5/mistral5_drafter.zig`, and `src/mistral5/mistral5_shortlist.zig` on the shared `drafter_round.Rounds` loop (`head_kind = .mtp`):

- **Single shared layer reused recurrently (single-cmdbuf):** checkpoint trains `n_layers = 1` to `checkpoint_depth = 3` (MoE + NoPE DSA, `shortcut_moe = true` on Nano / `false` on Flash). Sushi reuses the layer up to `depth = 7` (`max_rows = 8`, single command buffer per draft step with no intermediate `asyncEval` split), halting early with device-aware thresholds: `cum_p < 0.20` (`early_stop_cum_p`) or step `i >= 1` `p < 0.28` (`early_stop_step_p`) on NAX (`matrix_g17`), and `0.30` / `0.38` (`non_nax_early_stop_*`) off-NAX.
- **Stays resident beside streamed experts:** `streamed_mtp_head` supports `.mxfp4_w12`, `.mxfp4_w12_ragged`, and `.pair1_w12`; skipped completely when `--no-mtp` (`skips_mtp_weights_when_off = true`).
- **MTP KV precision:** `applyRuntimeFlags(true)` enables `sym_i8_gs16` KV (`708 B/tok`) on the MTP head by default (`--mtp-head-kv-quant` is a no-op alias on Mistral 5); BF16 MTP KV is `1,156 B/tok`.
- **Greedy & sampled shortlist drafting:** both greedy and unseeded sampled requests (`stochasticDraftEnabled = false`) draft from the persistent coarse-2 sign-bit + row-mean shortlist (`mistral5_shortlist.zig`, `draftTableBytes`, 64-bit `size_t` row/scale offsets so `coarseGeometry` admits `v * d >= 2^32`) and check sampled drafts via position-keyed draws instead of evaluating full FP32 `lm_head` + host copy per token. `coarse2_topk_batch` streams 1 vocab row/iter with TG-resident `peaks`/`winners`/`bias` (`WIDTH in {24, 44, 64}`) to stay below Apple10's 96/128-GPR cliffs.
- **Width exactness, copy & burst arm (`exactVerifyRows`, `stageBlock`, `copyArm`, `burstArm`):** `FAST6-G1`, `FAST8`, and raw MXFP4 (`pack == null`) keep bit-exact dot order across `1..8` rows (`exactVerifyRows = 8`). On M5 (`matrix_g17`), `PAIR1` caps at `decodeTokensG17(expert_hidden_dim)` (`4` on Flash `7168`, `8` on Nano `<= 4096`), and ragged MXFP4/hybrid packs additionally cap at `exactLosslessRowsG17(naxMinRows(), top_k) = min(8, nax_min_rows -| 1, 512 / max(top_k, 1))` (with default `nax_min_rows = 25` and `top_k = 10`, still `8`; lower when `SUSHI_M5_NAX_MIN_ROWS` or `top_k` triggers sorted INT8 NAX). `stageBlock` = `exactVerifyRows -| 1`, and `copyArm` / `drafterFixedRows` share the same limit. On resident single-node loads, `Hooks.burstArm` widens Flash G17 `PAIR1` unseeded sampled copy/Predicted-Outputs verify from `4` to `8` rows (zero extra RAM; Nano stays `8`, streamed/TP and greedy/seeded stay at `exactVerifyRows`).
- **Device-aware cost priors (`soloCostPriors`, resident loads only, `streamed = false`):**
  - NAX (`matrix_g17`): Nano (`dim <= 4096`) `plain 7.8 / step 0.7 / draft 0.8 ms`; Flash (`dim > 4096`) `plain 20.5 / step 2.2 / draft 1.0 ms`.
  - Non-NAX: Nano `16.0 / 3.0 / 3.5 ms`; Flash `42.0 / 7.5 / 4.5 ms` (`streamed = false` keeps high-`step_ms` resident models on resident gating).
  - `SUSHI_MISTRAL5_MTP_ROWS` configures diagnostic row sweeps.
- **Concurrency, cliff-aware MTP & packed prefill (`mistral5_sched.zig`):** schedules up to `64` concurrent slots (`max_concurrent_slots`, `row_cap_override = 128` rows) for joined plain decode, variable-width batched MTP drafting/verification (`draftBatch` with zero-copy contiguous compaction fast path; `verifyGreedyBatchEligible` routes `.fast6_g1` all-verifying batches (`2 <= total <= 8`, `scope_greedy_ok`, `greedyHeadSupported()`) through `Model.forwardGroupsGreedy`), and packed multi-prompt text prefill (disabled when `cache_bias != 0`). On G17 PAIR1 loads, `costPolicyFor` models the kernel cliff at `cliff_rows = decodeTokensG17` (`16` Nano, `4` Flash), `cliffAwareDraftWidth` caps drafts when staying below the cliff wins, and `shouldSkipPredraft` gates unprofitable batches with periodic exploration probes (`DraftScope.predraftGated`).

---

## 4. Vision (`Pixtral`) & Chat Template (`Tekken v15`)

- **Vision (`mistral5_vision.zig`, `mistral5_media.zig`):**
  - `30`-layer Pixtral ViT: `hidden = 2048`, `intermediate = 6144`, `16` heads (`head_dim = 128`), `patch = 14`, `spatial_merge = 2`, `max_image_size = 1540` (`110×110` patches -> max `3,025` merged rows), 2D RoPE `theta = 10000`, pre-projector LayerNorm + `patch_merge` (`8192 -> 2048`) + 2-layer tanh-GELU adapter (`2048 -> dim -> dim`, no bias).
  - Preprocessing matches `mistral_common`: scale longest side to `<= 1540`, round dimensions up to multiples of `28` (`patch * merge`), float32 **bicubic (`INTER_CUBIC`, `a = -0.75`)** resize, CLIP normalization (`mean = [0.48145466, 0.4578275, 0.40821073]`, `std = [0.26862954, 0.26130258, 0.27577711]`).
  - Token expansion: each merged row emits `(w/2)` copies of `[IMG]` (`10`) followed by `[IMG_BREAK]` (`12`), or `[IMG_END]` (`13`) on the final row. Video is not served (`serves_video = false`).
- **Chat Template & Effort (`mistral5_chat.zig`, `mistral5_flags.zig`):**
  - Pinned `mistral_common` v15 template (`renders_own_chat_template = true`, `tests/dump_mistral5_template.py` 29-case oracle): `<s>`, `[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS]`, `[INST]`/`[/INST]`, `[TOOL_RESULTS]`, `</s>` (EOS `2`).
  - `reasoning_effort`: `low`, `high` *(default)*, `max`; thinking-off is refused with HTTP 400.
  - Thinking tags: `[THINK]` / `[/THINK]`. Tool calls: Tekken dialect `[TOOL_CALLS]name([CALL_ID]id)?[ARGS]{...}` or `[TOOL_CALLS][{...}, ...]` (parallel calls supported; `orderMessages` reorders tool-result runs to match call order because v15 prompts omit call IDs).
  - Sampling defaults: `temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`.

---

## 5. Memory Bill, Prefix Cache & SSD KV-Offload

- **Per-Token & Fixed State (`mistral5_bill.zig`, `mistral5_state.zig`):**
  - **Billing mode:** runs off-ledger on Cooler's pool via `billing_traits` (`request_bill`, `prefill_chunk_cap`, `session_bytes`, `slot_ring`, `transient_reserve`); `mistral5_bill.ledgerTerms` exists internally, but `src/mistral5/arch.zig` does not wire `billing_traits.ledger_terms` or a D97 `ArenaHost` planner yet. Offloaded ledger terms keep the MTP gate scratch in fixed bytes like the resident terms.
  - **Forward cap & wave-major grouped prefill (`mistral5_macro.zig`):** the bill counts bytes in use, Metal also counts the pool's free buffers. Every wide forward or large pool allocation (`forwardTrunk` and `mistral5_macro.forwardWithWidth` via `ScopedWideCap` before `r.reserve`, `forwardPrefillRows` via `ScopedLiveCap` before `g.req.reserve`, `bindRows`, `captureCheckpoint`, and `Tower.encodeInto`) runs under `engine.budgetWide` at the live headroom, unwound with `defer` via `engine.liftWide(..., maxInt(u64))` on every exit (normal return, error, or cancellation) so neither KV reservation, mid-prefill checkpoint capture, nor vision encode can stack new allocations on top of an earlier wide chunk's in-flight `pool_free`, and MTP draft / joined decode never inherit a stale cap. Single-GPU streamed loads without `--kv-offload on` group `2..16` sub-chunks (`>= 512` tok base width) through `MacroPrefill(Mistral5Hooks)` so `StreamEngine.routedLatentGrouped` runs the fixed-slab multi-wave expert loop once per MoE layer across all chunks (`SUSHI_MISTRAL5_MACRO_PREFILL=0` opts out; `SUSHI_MISTRAL5_MACRO_MAX_ROWS` caps grouped width). A group holds at most four chooser widths and halves its sub-chunk down to 1024 rows while headroom then holds more rows; every forward reads each routed expert again, so the trunk also declares `macro_prefill_windowless` and a group keeps a short last sub-chunk (`> 16` tok). The width pick, admission, load-time off-ledger sizers, and the cap read one ceiling (`policy.liveCeiling`: off the ledger, the working set less other processes' GPU memory plus 512 MiB where no wired limit is declared, ignoring `--wired-margin-gib`). `bindRows` reserves the request's rows before the first chunk is priced (rejecting mid-request position drift or open verify), and `row_caps` / `chunk_growth_bytes` / `room_after` report reserved capacity and offload-aware growth so `chunkRoom` never double-counts `r.cache`. `requestBill` includes `checkpointReserve`.
  - **Nano:** `5,664 B/tok` trunk (`8 × 708 B`) + `708 B/tok` `sym_i8_gs16` MTP (`1,156 B/tok` BF16); fixed GDP state `31,653,888 B` (`30.19 MiB`).
  - **Flash:** `8,496 B/tok` trunk (`12 × 708 B`) + `708 B/tok` `sym_i8_gs16` MTP (`1,156 B/tok` BF16); fixed GDP state `65,945,600 B` (`62.89 MiB`).
  - Prefill chunk cap (`prefillChunkCap`): allows up to `free / 2` for chunk scratch while reserving `ctx_kv_bytes + 512 MiB` safety floor, bounding `resolvePrefillChunk`, `chooseRequestPrefillChunk`, `adaptivePrefillWidth`, and `warmChunkAdmitted` above the floor rung; `prefillScratchBytesFor` charges `gdp_peak + moe_peak` with `raw + raw / 2` when both GDP and MoE blocks exist (`raw + raw / 4` over `@max` otherwise), keeps the non-NAX tail peak for shorter tails, and `requestBill` bounds `fwd` by `seq -| warm.matched_tokens`.
- **Prefix Cache (`mistral5_prefix.zig`, `mistral5_sched.zig`, `arch.zig`):**
  - Detached restore points on `checkpoint_stride = 4096`; a prefill holds `checkpointMax = 1` (+ replacement), a RAM entry up to `entry_checkpoint_cap = 8` (the newest with the rows, the older ones [lean](engine-prefix-cache.md#lean-points): fixed GDP state and handover alone), SSD keeps `disk_checkpoint_cap` (`default_disk_checkpoint_cap`).
  - [Decode-end restore point](engine-prefix-cache.md#decode-end-points): `armDecodeEndPoint` / `takeDecodeEndPoint` captures a detached GDP/DSA/MTP restore point at exact committed decode end on natural EOS (including accepted drafted `</s>`) across solo/grouped drafter rounds and joined plain decode when `mistral5_chat.replyEdgesSurvive` passes, avoiding `lost N: no-point` re-prefill of previous assistant output on append-only turns while keeping the prompt-end point lean in RAM.
  - Cache layout namespaces (`cacheLayoutNamespace`, `diskLayoutKey`):
    - RAM/SSD KV: `"mistral5-gdp-dsa-v3"`, `"mistral5-gdp-dsa-mtp-v3"`, `"mistral5-gdp-dsa-mtp-i8gs16-v3"` (`v3` isolates `sym_i8_gs16` 576 B/tok caches from legacy `v2` FP8 528 B/tok entries).
    - With `--kv-offload on`: appends `"-kvoff1"` (e.g. `"mistral5-gdp-dsa-mtp-i8gs16-v3-kvoff1"`).
    - Under TP (`tp_size > 1`): appends `"-tp{tp_size}"` to the namespace/cache-bias key; `initRequest` disables `defer_checkpoint_rows` so rank-0 and follower RAM mirrors stay lockstep via `SSMCheckpoint.TpSnapHooks` (`callconv(.c)`). SSD prefix capture gathers follower GDP slices via `allGatherBytes` into `cp.layers[1].aux_state` and broadcasts them + DSA rows back on restore (`leadDiskRestore`).
- **Tensor Parallelism (`mistral5_tp.zig`, `arch.zig`):**
  - 4-wire TB5 RDMA TP2/TP4 (`tpShardSpec`, `ShardInfo`, `tpConfigDigest`): shards Q heads, GDP heads, dense FFN `hidden_dim`, and shared expert hidden across ranks via strided `tp/codec_slice.zig` reads (zero full-tensor `tmp` buffers); shards routed experts by expert ID `[expert_lo..expert_hi)` (`TpShardSpec.moe_sharding = .expert_id`, router emits non-local sentinel `local_num_experts` with weight `0.0` skipped across MXFP4/ragged/PAIR1 kernels); fuses shared+routed MoE output into a single BF16 AllReduce; runs 2-microbatch GPU‖RDMA ping-pong (`tp/flight.zig` `AsyncFlight`) on wide single-request prefill (`T >= 256`); seeds K-sliced `FAST6-G1`/`FAST8` activation rotation (`K_OFFSET`) natively via type-enforced `KGrainOffset` on `DenseLin` (`rotateA16Rows`, `quantizeRows*`, `activateScaled{Rotated,Quantized}` — zero extra dispatches on `rank > 0`); connects followers through the mandatory `tp.runFollower(FollowerContract)` gateway in `expert_io_tp.o` and commits grouped verify batches in one `.finish_group` RPC via `GroupVerifyGuard`; keeps MTP drafter and Pixtral vision tower on rank 0 (`tp_vision_rank0_only = true`, slicing only chunk-referenced image rows in `leadForward`).
  - MTP DSA cache trails trunk position by `1` token (`pos - 1`), plus the `1 × dim` BF16 handover `hidden`.
- **SSD KV-Offload (`mistral5_offload.zig`, `mistral5_slab_layout.zig`, `bill.kv_offload`):**
  - Policy: `.host_predictive_exact`. Keeps GDP state, FP8 DSA index keys (`132 B/tok/layer`), and the `u32` page index (`pageIndexBytesPerToken`) resident in RAM; offloads only DSA KV (trunk + optional MTP) to a unified `16 KiB` (`16,384 B`) `MTLStorageModeShared` slab pool.
  - One `16 KiB` slab packs **`28` `sym_i8_gs16` rows** (`16,128 B`, 98.4% density) or **`16` BF16 rows** (`16,384 B`, 100% density); GPU addressing uses bit-packed `phys_row = (slab_id << 5) | sub_row`.
  - Two runtime read paths: zero-event **Direct-LUT** while pages fit in the RAM slab pool, transitioning seamlessly to **Split-CB SSD** (`MTLSharedEvent`, `W_INFLIGHT = 32`, `ssd_io_governor` coordination with expert streaming) when pool headroom tightens.
  - Prefix cache persistence under offload writes DSA KV to `<tier.root>/kvp/e<id>.kvp` sidecars instead of copying KV rows back into RAM (retaining offloaded KV under RAM-only prefix cache too), with per-cache sidecar/restore bindings guarded by `slot_req_gen`. `kvp_required` and `spillBytesPerRequestFor` check `pageGeometryFor(&c, mtp_on).offloaded_layers > 0`, covering MTP-only attention configs; `setRowSpan` bills `indexBytesPerToken(c, false)` when `kvp_required`.
  - Pipeline cache scope (`coolerPipelineScope` in `arch.zig`) hashes geometry, codecs, resolved `expert_cache_slots`, float specialization constants (`norm_eps`, `max_forget`, `dsa.norm_eps`, `routed_scale`, `mtp.dsa.norm_eps`), `SUSHI_M5_GREEDY_HEAD`, `SUSHI_M5_NAX_MIN_ROWS`, and `SUSHI_M5_P1_{UP_NSG,DOWN_NSG,SPLITK}`.

---

## 6. Calibration Capture, Module Tree & Tests

- **Calibration (`mistral5_calib_capture.zig`):** resident capture backing `arch.kld` with resumable `calib_meta.json` (Fisher statistics, token/window offsets, per-bank binary streams).
- **Module Tree (`src/mistral5/`):**
  - **Host-tier:** `mistral5_config.zig`, `mistral5_chat.zig`, `mistral5_flags.zig`, `mistral5_bill.zig`, `mistral5_slab_layout.zig`, `mistral5_fixtures.zig`.
  - **Cooler Kernels (`metallib.zig`, 87 specs):** `mistral5_wide_res.zig`, `mistral5_gdp.zig`, `mistral5_gdp_prefill.zig`, `mistral5_gdp_trace.zig`, `mistral5_attn.zig`, `mistral5_index.zig`, `mistral5_mlp.zig`, `mistral5_moe.zig`, `mistral5_mxfp4_nax.zig`, `mistral5_lossless_kernels.zig`, `mistral5_pair1_moe.zig`, `mistral5_shortlist.zig`.
  - **Runtime & Serving:** `arch.zig`, `mistral5_model.zig`, `mistral5_forward.zig`, `mistral5_macro.zig`, `mistral5_tp.zig`, `mistral5_weights.zig`, `mistral5_store.zig`, `mistral5_load.zig`, `mistral5_state.zig`, `mistral5_stream.zig`, `mistral5_mtp.zig`, `mistral5_drafter.zig`, `mistral5_sched.zig`, `mistral5_prefix.zig`, `mistral5_offload.zig`, `mistral5_vision.zig`, `mistral5_media.zig`, `mistral5_contract.zig`, `mistral5_calib_capture.zig`, `arch_tests.zig`, `mistral5_batch_test.zig`, `mistral5_offload_test.zig`, `mistral5_pack_load_test.zig`.
- **Tests & Oracles:** `tests/dump_mistral5_template.py`, `tests/dump_mistral5_tiny.py`, `tests/test_mistral5_prompt_tokens.sh`.
