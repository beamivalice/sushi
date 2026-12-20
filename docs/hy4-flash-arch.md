# Hy4-Flash (`hy_v4_flash`): Architecture on Sushi Cooler

Tencent's Hy4-Flash (`hy_v4_flash`) has been served since Sushi 1.8.0 (current `main`: `1.11.x`) on **Sushi Cooler
only** (`arch_config.Cooler = .{ .opt_out = null }`; no MLX route exists). Text, images, and the DFly2 drafter are
served on `hy4-flash:4bpw` (default, 96 GB tier) and `hy4-flash:2.25bpw` (64 GB tier / 48 GB recommended); video is
refused.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [hy4-parity](hy4-parity.md),
[engine-arch-seam](engine-arch-seam.md), [engine-own-forward](engine-own-forward.md),
[engine-memory-admission](engine-memory-admission.md), [dsv41-arch](dsv41-arch.md),
[qwen4-arch](qwen4-arch.md#vision-tower), [engine-prefix-cache](engine-prefix-cache.md),
[pack-format](pack-format.md).

## Sources & references

| Source | Role |
|---|---|
| [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) | Geometry, tensor names, chat template, special tokens, image processor bounds |
| [huggingface/transformers#50903](https://github.com/huggingface/transformers/pull/50903) (`c2ec8505`) | Math reference (`modeling_hy_v4_flash.py`, `conversion_mapping.py`) |
| [ggml-org/llama.cpp#32517](https://github.com/ggml-org/llama.cpp/pull/32517) (`0a054d0b`) | Runnable reference (`hy-v4-flash.cpp`, `llama-memory-idx-iswa`, `mtmd`) |
| [Tencent/AngelSpec](https://github.com/Tencent/AngelSpec) (`0505773a`, [arXiv 2607.25852](https://arxiv.org/abs/2607.25852)) | DFly2 drafter training & forward reference (`DFly2DraftModel`) |

Where transformers and llama.cpp#32517 disagree, Cooler follows llama.cpp#32517 ([where the references differ](#where-the-references-differ));
for DFly2, Cooler follows AngelSpec.

## Checkpoint geometry & tensor census

| Part | Shape / Details |
|---|---|
| Trunk | 42 layers, hidden 3072, vocab 120,832 (tokenizer 120,818), `max_position_embeddings` 1,048,576, `rms_norm_eps` 1e-5 |
| Layer pattern | 12 sparse layers (`0, 1, 5, 9, …, 41`) and 30 sliding-window layers (`2 sparse`, then `10 × (3 sliding, 1 sparse)`) |
| Attention (MLA) | q LoRA 1024, KV latent 512, qk head 192 nope + 64 rope, v head 256, gated output, learned sink per head. Sparse: 32 heads, θ = 1e7. Sliding: 64 heads, θ = 1e4, window 512 (511 prior + self) |
| Compressed indexer | Sparse layers only: 16 heads × 128, groups of 4 tokens, gated pooling + intra-group position bias (`ape`), top-511 groups + own group (2048 keys), `skip_fine_select = true` |
| FFN | Layer 0 dense SwiGLU (13,824). Layers 1–41 MoE: 512 routed experts, top-16, 1 shared expert (`3072 → 1536 → 3072`); routed experts run in 1536-wide latent (`routed_expert_hidden_size = 1536`, width 1536) |
| Routing | Sigmoid scores; f32 `e_score_correction_bias` picks only; picked scores normalized × `3.998`; SwiGLU clamp 10 on routed experts only |
| Hyper-connections | iHC, 4 streams, identity comb (no Sinkhorn), `hc_eps` 1e-6, post magnitude `2.0`, f32 streams between sublayers |
| Engram | 4 modules at 0-based layers `1, 11, 21, 31` (1-based config ids `2, 12, 22, 32`); bigrams + trigrams, 8 heads/order × 96 dims, 16 prime buckets (~10.31M rows each/module; 660,006,416 total rows) |
| Vision | SigLIP2-derived: 27 blocks × 1152, MLP 4304, 16 heads, patch 16, learned 128×128 position table, 2×2 two-conv merger + per-row `image_newline` |
| Drafter | DFly2: 5 layers (`model.dfly_layers.*`), sharing target KV & indexer picks at layers `25, 29, 33, 37, 41`; `num_nextn_predict_layers = 0` |

- **Tokenizer**: byte-level BPE (120,000 merges, 832 added) using DeepSeek-V4.x's exact pre-tokenizer grammar
  (`src/text/tokenizer_deepseek.zig`).
- **BF16 checkpoint storage** (148 shards, 1,964 tensors, 440,520,833,910 B; pinned by `src/hy4flash/hy4_census.zig`
  against `src/hy4flash/fixtures/hy4_tensors.txt`): routed experts 297.16 GB (fused `gate_up_proj` `[512, 3072, 1536]`
  + `down_proj` `[512, 1536, 1536]`), Engram tables 126.72 GB, sliding attn 8.22 GB, sparse attn 1.70 GB, DFly2 1.69 GB,
  shared experts 1.16 GB, vision tower 0.93 GB, latent down/up 0.77 GB, embedding 0.74 GB, `lm_head` 0.74 GB (stored
  BF16, computed f32), dense FFN 0.25 GB, small/f32 tensors 0.42 GB. Sushi reads checkpoint tensor names directly.

## Module DAG (`src/hy4flash/`)

Strict acyclic downward DAG enforced by `scripts/lint/arch_model_leaf_import.zig`:
- **Tier 0 leaf**: `hy4_weights.zig` (`AttnW`, `DenseW`, `MoeW`, `Layer`, `EngramW`, `Host`).
- **Tier 1 leaves**: `hy4_kv.zig` (`LayerState`, sliding ring, sparse latent/indexer pool, `Point`/`Mark`, rollback) and
  `hy4_moe.zig` (`MoeEnv`, dense/MoE routing, streamed STQ pipelining, prefetch prediction).
- **Tier 2 coordinator**: `hy4_model.zig` (`Model`, `Request`, `residentBytes`, seats, single-stream forward).
- **Tier 3 orchestrators**: `hy4_joined.zig` (`extendRows`, `extendGroups`) and `hy4_warm.zig` (`warmKernels`, `hy4_plan`
  + `hy4_dfly` warmup). Unit tests live in `hy4_model_test.zig` (rooted in `arch_tests.zig`).

<a id="the-forward-component-by-component"></a>
## Forward pass & component map

Notation: `x` is the 3072-wide sublayer input, `h_c` (`c = 0..3`) are the four f32 hyper-connection streams,
`RMS(v) = v · rsqrt(mean(v²) + ε)`, `RMSNorm_w(v) = w ⊙ RMS(v)`.

### Token embedding
- `e_t = E[id_t]` (BF16); image rows splice at placeholder positions (`spliceVisionRows`); all 4 streams initialize to `e_t`.
- On STQ packs, the K6 embedding bank ([pack-format](pack-format.md#hy4-stq)) gathers on the GPU on every Mac
  (`hy4_embed`: `trunk_gemm.decodeDense` on 128-id blocks + two Hadamard/scale kernels in host f32 order, avoiding
  5 CPU waits per DFly2 draft). Host fallback keeps a 64 MiB LRU block cache (`EmbedGather.block_cache_bytes`).

### Engram (layers 1, 11, 21, 31)
- Runs before attention pre-mix and adds into all 4 streams.
- **Hash & lookup** (shared `src/engram.zig`, [R2](#r2)): history `(t, t-1, t-2)` padded with `pad_id = 120002` (image
  tokens map to pad via `Model.historyId`; ids `>= 120,818` map by identity; others map via `lookup_table`).
  Multipliers `m_k = 2·d_k + 1` drawn from `default_rng(engram_seed + 10007·L)` with 1-based `L ∈ {2, 12, 22, 32}`;
  wrapping 64-bit XOR mod per-head primes. Tables (126.7 GB BF16, or 63.4 GB plain e4m3) stay on SSD, served via
  `Table` + async `Prefetch` (`forwardSpliced` wires `startEngramPrefetch`; dry probes use `Table.dequantDry` with
  zero SSD I/O) and a headroom-gated `RowCache` (64 rows / 12 KB per decode token).
- **Gate & delta**: per-head `RMSNorm` (`ε = 1.19e-7`), `u = concat(g_j)` (1536), `k_c = RMSNorm(W_c u + b_c)`,
  `v = W_v u + b_v`, `d_c = <k_c, RMSNorm(h_c)> / sqrt(3072)`, `a_c = sigmoid(sign(d_c)·sqrt(max(|d_c|, 1e-6)))`,
  `y = γ ⊙ RMS(v)`, `h_c ← h_c + (a_c + σ_c) ⊙ y` (zeroed on image/video/pad positions). Fused to 21 launches/module
  via `hy4_engram_gate.headNorms` + `hy4_norm` + single stream-write kernel.

### Hyper-connections (iHC)
- `f = concat_c h_c` (12,288), `μ = rsqrt(mean(f²) + 1e-5)`, `m = (F·f)·μ` (`F` `[8, 12288]` f32).
- `pre_c = sigmoid(m_c·s_0 + b_c) + 1e-6`, `post_c = 2·sigmoid(m_{4+c}·s_1 + b_{4+c}) + 1e-6`.
- Input `x = Σ pre_c·h_c`; post-sublayer `h_c ← h_c + post_c·y` (identity comb, no Sinkhorn). Head uses `F_h`
  `[4, 12288]` → collapse → `RMSNorm_{model.norm}`.
- Order per layer: `[Engram] → attn pre-mix → input_layernorm → attn → post → FFN pre-mix → post_attention_layernorm → FFN → post`.

### MLA attention (30 sliding + 12 sparse) & compressed indexer
- **Projections**: `q_r = RMSNorm(W_qa x)` (1024) → `q = W_qb q_r` (`H × (192 nope + 64 rope)`);
  `[c_kv | k_pe] = W_kva x` (`512 + 64`), `c = RMSNorm(c_kv)`, `k_pe` rotated. `W_qa`, `W_kva`, and `W_g` stack into
  one launch.
- **Absorbed core**: `K = [c | rope(k_pe)]` (576), `V = c` (512); head query `[W_kb,h^T q_nope,h | rope(q_pe,h)]`;
  score `q·K / 16`; f32 softmax over visible keys + per-head learned sink (sink share dropped) → `o_h` (512) →
  `u_h = W_vb,h o_h` (256) → `u ⊙ sigmoid(W_g x)` → `RMSNorm(W_o u)` (`post_proj_norm`).
- **RoPE**: consecutive pairs (GPT-J / ggml `NORM`) on trailing 64 dims in f32 (no YaRN); θ = 1e4 sliding, θ = 1e7
  sparse & indexer; image rows take consecutive 1-D positions.
- **Sliding layers (30)**: 512-row ring written in place at `pos % 512` (`writeRing`); chunk reads last 511 keys in
  order before its own rows.
- **Sparse layers (12) & compressed indexer**:
  - Token key `k_t = RMSNorm(W_k x_t)` (128). Complete 4-token groups pool in f32: `v = W_v k`, `a = W_g k + ape[slot]`,
    `K_g = RMSNorm(Σ softmax(a) ⊙ v)` (stored f32 to avoid rounding flips on selection), rotated at group's first slot.
  - Query `Q = W_q q_r` (`16 × 128`, rotated at token pos), weights `w = (W_w x) / sqrt(16·128)`, score
    `S(t, g) = Σ_h w_h · relu(Q_h · K_g)` over `g < floor(slot_t / 4)`.
  - Selects top-511 groups + own group (≤2048 keys, causally masked in own group; dense below slot 2048; ties to lower
    index via `src/sparse_select.zig` [R4](#r4)).
- **Wide-span attention** (`hy4_attn.zig`, >8 rows; [R5](#r5)):
  - NAX (`matrix_g17`): single launch over 576-wide K / 512-wide V, f32 query split into 3 BF16 parts (avoids f16
    outlier collapse onto sinks) and P into 2 BF16 parts, 9 simdgroups, 32-key tiles (~65 TFLOP/s).
  - Non-NAX (M1–M4): `sushi_hy4_attn_simd_{range,picks}` (`V1-half`, 16 SGs, bitwise BF16→f32, exact f32
    `simdgroup_float8x8` MMA; `1.6e-7`–`3.2e-6` f64 parity).
  - Spans run 256 rows (sliding) / 32 rows (sparse gathered, widened to 256 in chunk glue); KV8 stores unpack to BF16
    once per layer/chunk (`hy4_latent.rangeBf16`). Prefill indexer scores use `wideScoresNax` (2-part BF16 split,
    `<1e-4` rel parity) on NAX and `wideScoresSg` off-NAX.

### MoE (layers 1–41), dense layer 0, and f32 LM head
- **Router**: `ℓ = W_r x` (f32), `s = sigmoid(ℓ)`, top-16 of `s + b`, weights `s_e / (Σ s + 1e-20) × 3.998`. GPU
  selection (`hy4_route.pick`) uses a 2-barrier shuffle-select for 257–512 experts (bit-identical to full 64-bit
  bitonic sort).
- **Latent routed experts**: `z = W_down x` (`3072 → 1536`), `[g | u] = W_gu,e z`, `g ← min(g, 10)`,
  `u ← clamp(u, -10, 10)`, `y_e = W_d,e (silu(g)·u)`, `R = W_up Σ w_e y_e` (`1536 → 3072`). Shared expert reads `x`
  (`3072 → 1536 → 3072`, unclamped, so no shared-expert rider fold); output `RMSNorm(R + shared)`. Layer 0 is dense
  SwiGLU (`13,824`) + `post_fc2_norm`.
- **Streamed experts (`hy4_moe.moeStqStreamed`)**: pair-major STQ rate groups (`fills_slabs_in_place = true`, zero union
  workspace — picks route in cache-sized groups via `placeExperts`). Wide prefill (`rows >= 512`, no `--drop-expert`)
  overlaps layer `l` SSD fills with GPU attention (`startPrefillSplit`/`finishPrefillSplit`); decode submits `route(l)`
  first to overlap `hostPicksAsync` with `lat_down` + `moeShared`. `--ssd-prefetch <0..100|auto>` predicts layer `l + 1`
  logits with `prefetch_m = 1`. `--expert-cache-bias n` adds `-n` (sigmoid units) to uncached experts at decode widths.
  BF16 checkpoints stream via `hy4_expert_mv` (`gather_mm` semantics, `gate_up` split by view).
- **LM head**: `logits = W_lm · RMSNorm(x_head)` in f32 (`enable_lm_head_fp32`), BF16 weights widened in 64 MB row
  blocks (or STQ trellis bank computed in f32). Every f32 product runs inside `exactF32` (off TF32 on NAX).

<a id="drafter-dfly2"></a>
### Drafter: DFly2 & grouped DFly2
- **Activation**: enabled by default when `mtpChoiceFor` is on and the pack ships `model.dfly_layers.*`
  (`hy4_load.shipsHead`, `stream_mtp_head`); `--no-mtp` disables it.
- **Architecture** (0.85B, 1.69 GB BF16): 5 MLA layers (32 heads, `q_a` 1024, `kv_a` 576, `kv_b` `[14336, 512]`,
  dense MLP `3072 → 9216 → 3072`) sharing target KV and indexer picks at target layers `25, 29, 33, 37, 41` (adds zero
  KV bytes). Surrounded by `mtp_fusion` (at slot 0), sequential `hidden_correction` (`6144 → 3072 → 3072`),
  `confidence_head`, and `final_norm`; reads target's f32 LM head.
- **Block forward** (`hy4_dfly.Drafter.forwardBlock`): block `[x_a, mask × 5]` (mask token `120009`, causal within
  block); slot 0 fuses `E(x_a)` with `final_norm(h)`; each layer attends shared target rows + block's own `kv_a`;
  sequential hidden correction chains slots `1..5` (`prev` = `x_a`, then prior argmax) into 5 head passes + confidence.
- **Grouped DFly2 & joined decode** (`hy4_sched.zig`, `hy4_joined.zig`, `hy4_dfly.draftBatch`, `hy4_plan.zig`):
  - **Row ceilings**: `joinedRowsMax()` = `hwJoinedRowsMax()` = **`NAX_ROWS_MAX = 64`** on M5 NAX and
    **`ROWS_SMAT_MAX = 16`** on SIMD (resident, or streamed loads with `streamedRowsCap > 1`; tighter streamed caches
    stay at 1). Concurrent request slots (`hy4_config.max_concurrent_slots = 16`, `plainRowsCap`, per-request
    `logits_fixed <= 16`, solo `hy4_sample_plan` `mixes <= 16`) stay decoupled from the 64-row grouped verify ceiling.
  - **Drafting & verify**: `2..min(joined / 2, Drafter.max_batch_slots = 16)` handover-ready slots draft in one batched
    5-layer pass (`hy4_plan.runDraftBatch`, `total <= 64`, per-slot drafts bounded by `groupDraftWidth` and
    `slotMaxDrafts`). Verify widths are allocated by marginal-gain confidence knapsack
    (`group_spec_policy.allocateGroupWidthsWithCensus` + descending `groupWidthTemplates`, `max_group_templates = 64`).
    Online cost/gating runs in `hy4_state.State.group_sched` (`cost_policy`: resident `12.4 / 2.5 / 4.5` ms, streamed
    `35.0 / 5.0 / 5.0` ms, `reprobe_scale = n`). Grouped verdicts widen up to `NAX_ROWS_MAX = 64`
    (`hy4_sample_plan.zig`), sliding layers past the window batch in 3 launches (`ringWindows` +
    `attendJoinedLatentStacked`), dense EXL3 projections route `17..32` rows through `sushi_exl3_dense_row32_i8`
    (chunking `33..64`), `linearF32` chunks across `16`-row `hy4_row.rowF32` dispatches, and `hy4_absorb` tiles in
    `8`-row chunks up to `joined_max_rows = 64`.
- **In-place verify rollback** (`Model.keepRows`): 2..8-row verifies journal HC streams and sparse token keys so
  partial accepts restore rejected slots in place without replaying accepted rows.

<a id="vision-tower-and-merger"></a>
### Vision tower and merger
- **Patches & processor**: smart resize to 32-px cells (`4,096` to `4,194,304` px, engine cap `1536²`, bicubic,
  rescale `1/255`, mean/std `0.5`), Conv2d `16×16` (`3 → 1152`), bilinear-resampled `128×128` position table
  (`scale = (n + 0.1) / 128`, `align_corners = false`, row 0 unused).
- **Blocks & merger**: 27 blocks (LayerNorm + bias, 16×72 MHA without 2-D RoPE, MLP `1152 → 4304 → 1152` with tanh
  GELU), then `RMSNorm(1152) → Conv2d 2×2 (1152→4608) → tanh GELU → Conv2d 1×1 (4608→3072)` + `image_newline` per row
  (`(H/2)·(W/2 + 1)` tokens, wrapped in `<｜hy_image▁start:opensource｜>` / `120120` / `<｜hy_image▁end:opensource｜>`).
- **Served format & billing**: shipped STQ packs store the tower pre-quantized to MLX affine 8 (**0.63 GB**,
  `vision_quant` stamp; 4304-wide `fc2` stays BF16; no load-time requantization); BF16 checkpoint keeps 0.93 GB.
  Attention scores `512` query rows at a time; on static-bill Cooler, encodes execute on the static arena
  (`hy4_encode_plan.run`, pre-sized at load with `visionEncodeArenaFloor` ~2.88 GiB at 9,216 patches when
  `keeps_tower` is set; `--no-vision` drops it). `Tower.warmEngine` + 1-row splice warmup keep image requests at 0 late
  compiles.

### Chat template, effort words, and tool calls
- Turns use `<｜hy_start:opensource｜>role<｜hy_middle:opensource｜>…<｜hy_end:opensource｜>` (BOS `120000`, EOS
  `120025`, pad `120002`); leading system turn carries `<｜reasoning_mode:opensource｜>reasoning_effort:<e>`.
- **Effort mapping** (`src/hy4flash/hy4_chat.zig`, default `high`; `minimal → low`, `on → high`, `max → xhigh`):
  `off` → `no_think` (no budget); `low` → `high` (2,048 cap); `medium` → `high` (16,384 cap); `high` → `high`
  (uncapped); `xhigh` → `max` (uncapped).
- **Tool calls & defaults**: GLM `arg_key` family with `:opensource` spelling and `<tool_calls:opensource>` wrapper
  (normalized by tokenizer to plain `<think>`/`<tool_call>` tags; `preserved_thinking` keeps prior reasoning with
  tools). Sampling defaults: temperature `0.9`, `top_p 1.0`, default `max_tokens = 65,536`.

<a id="where-the-references-differ"></a>
### Where the references differ (Cooler follows llama.cpp#32517)

| Item | transformers#50903 | llama.cpp#32517 (followed) |
|---|---|---|
| Engram FP8 round-trip | Per-row FP8 round-trip | Not applied (rows read as stored) |
| Engram RMSNorm ε | Dtype default | fp32 machine ε (`1.19e-7`) |
| Engram history across images | Image id hashed normally | Image positions read as `pad_id` |
| Engram ids `>= 120,818` | Read `pad_id` entry | Identity mapping |
| Image RoPE positions | Interleaved 3-D M-RoPE | 1-D consecutive `NORM` positions |
| Residual stream dtype | Rounded to BF16 | Kept f32 between sublayers |
| Vision GELU | erf GELU | tanh GELU |
| Drafter | DFly2 keys ignored | 1-layer MTP (not in checkpoint) → Cooler follows AngelSpec DFly2 |

<a id="decode-on-cooler"></a>
## Decode & prefill kernels on Sushi Cooler

- **Through-BF16 & self-finished trunk launches** (`hy4_stq.zig`, `trunk_stq.matmulThruBf16`, `project_rows.launchRowsCounted`):
  at `1..3` rows, trunk linears round inputs/outputs in-register and finish their own k-split partials via relaxed
  atomic counters (fusing `q_a`/`o`/dense-down norms at 1 row, and pairing SwiGLU `gate + up` into `launchRowsPair`),
  cutting ~460+ dispatches per decode token while keeping exact 1-row bytes. `W_lat_down` emits BF16 directly into
  routed experts.
- **Fused iHC** (`hy4_hc.zig`, `src/hc_kernels.zig`): at decode/verify widths, `mix + split + collapse + norm` (and
  attention write-back or prior MoE combine norm via `backMixNorm` across 37/41 MoE layers) runs in one launch, spread
  across `2·HC` threadgroups (`launchCounted`, probed at load via `probeForms` for M1/M2 threadgroup caps).
- **Direct KV8/BF16 attention & front fusion**: `hy4_front.runInto` (`sushi_hy4_front_into[_kv8]`) fuses latent
  RMSNorm, affine-8 group-64 quantize, and `k_pe` RoPE directly into the ring/sparse store; `hy4_chain.steelDirectScores`
  / `steelDirectValues` (`rows = 1..16` sliding, `2..16` sparse) read KV8/BF16 directly in registers with exact f32
  accumulation (single-row sparse decode stays on SLC-resident `hy4_latent.gather + steelScores + steelValues`).
  `hy4_chain.sinkSoftmaxCausal`/`_mask` fuses scale, mask, sink, and softmax; `hy4_absorb` runs bit-exact f32
  `simdgroup_float8x8` kernels (`v_sg_prepared_into`) for wide prefill spans, fusing output gate + Hadamard-128 `W_o`
  prepare.
- **Exactness predicate (`fwd.isVerifyBlock`, `2..8` rows)**: every row-sensitive op (`hy4_gemv`, `hy4_row`, `hy4_absorb`,
  `hy4_route`, `hy4_index.scores`, `hy4_chain.ringKeys`) preserves exact 1-row bytes; `hy4_kcfg.Cache` caches launch
  configs per shape.
- **Wide prefill glue**: `W_g`, `W_o`, and indexer prepare run once per chunk; wide trunk banks past
  `decoded_max_weights` decode to f16 for NAX GEMM (`applyWideDecoded`); trellis SwiGLU fuses finish + prepare
  (`swigluFinishPrepare`); `hy4_warm` + `hy4_plan` warm all span tails, sort widths, joined widths, and dry probes
  (`core.dry_makes`) before `core.seal()`, persisting `manifest.bin` + `archive.bin` + `<32-hex>.plan.bin`.

<a id="the-state-and-the-prefix-cache"></a>
## State, KV width, and prefix cache

<a id="kv-width"></a>
- **KV width (`--kv-quant 8` default, or `16`/`off`)**: 4-bit and 6-bit are refused (`hy4_flags.kv_quant_choices`).
  Affine kv8 (group 64) stores 512 codes + 8 BF16 scales/biases (544 B) + 64 BF16 rope dims (128 B) = **672 B/row**
  (vs 1,152 B at BF16). Pooled indexer keys stay f32 (128 B/token amortized across 4-token groups).
- **Per-token & fixed state**:
  - Per token (12 sparse layers): **9,600 B/token** at kv8 (`10.1 GB` at 1M), **15,360 B/token** at BF16 (`16.1 GB` at
    1M), stored in in-place growing `row_store.Store` buffers (`hy4_kv.rows_grow_div = 1/16`, min 64 rows).
  - Fixed per request: 30 sliding 512-row rings (`10.32 MB` kv8 / `17.69 MB` BF16), 12 sparse open groups (≤3 keys,
    18.4 KB), and last 2 Engram token ids.
- **Live points & SSD tier (`hy4-state-v2`)**:
  - `Model.point_slots = 12` fixed pre-allocated slots (`live_point_cap = 4` + `record_point_cap = 8`; ~10.34 MB each
    at kv8, staying under the 250 MB RAM tier cap) copy only small state (rings, open blocks, drafter hidden) so
    rollback cuts `row_store` length with zero pool allocations.
  - SSD tier splits checkpoints into per-point small-state files + hard-linked `row_span = 8,192`-token row segments;
    KV widths never cross on restore. Finished requests keep a point behind their reply (`publishLive` / `flushLive`
    on eviction, handover, unload, 300 s idle, or shutdown).
- **Live seats (`Model.seats`, `arch/seats.zig`)**: served loads allocate `max_concurrent` seats, parking each finished
  conversation's state on the ledger (`parkedBytes`) so multi-turn chats continue in place with zero SSD reads;
  admission trims parked stores first (`trimSeat`), then flushes LRU seats to SSD (`releaseSeats`).

## Static memory bill (`src/hy4flash/hy4_ledger.zig`)

Every Hy4 load runs on the static ledger (`src/billing/static_bill.zig`, `restCap = 0`, zero free buffers held past a
request; non-warming loads refuse with `StaticBillLoadDoesNotWarm`):

| Term | Billing rule |
|---|---|
| Resident trunk | BF16 checkpoint streamed: **14,016,920,660 B** (`hy4_load.residentLoadBytes`); STQ packs bill stored bank bytes |
| Expert cache | `--memory-budget-gb` minus trunk, slabs, bounce, arena, and state/vision overhead (no union workspace; `fills_slabs_in_place = true`, so `billedFillPeakBytes == 0`) |
| Engram cache | Auto: 1M rows/table (~0.84 GB total) at ≥48 GiB RAM (0 below 48 GiB); explicit overrides up to 8M rows ([engram settings](usage.md#engram-settings)) |
| State / token | `9,600 B` (kv8) or `15,360 B` (BF16) × `17/16` growth slack (`heldRate`), plus fixed rings/open groups/points/marks (and DFly2 `verify_rows_max` scratch + `pickBytes`/`hiddenBytes` when drafting) |
| Arena & chunk | Prefill chunk fixed once at load (`bills.fixStaticPrefillChunk`) from `--prefill-chunk-max` (default `4096`, max `hy4_config.widest_chunk = 16384`) down to `--prefill-chunk-min` (512) so the measured D97 arena (`hy4_plan` + `hy4_encode_plan`, floored at `visionEncodeArenaFloor` ~2.88 GiB when vision is enabled) fits beside context |

## STQ pack contract

Hy4-Flash serves **STQ packs** only (BF16 checkpoint loads as internal KLD teacher / calibration capture source; no
affine or GGUF serving path). Consumer contract: [pack-format](pack-format.md).
- **Routed experts**: 41 × 512 STQ rate groups, `gate_up` split into gate/up, router/bias in group order,
  `swiglu_limit = 10`, **pair-major only** (`…trellis_pm`, `tile_order = pair_major`; pack-order refused with
  `Exl3TileOrderUnsupported` naming `sushi repack`). DFly2 dense banks stay in pack order.
- **Trunk & head**: trellis banks on the 128-grid (all Hy4 dims divide by 128); `lm_head` trellis or BF16 (computed
  f32); embedding K6 trellis or BF16; vision matrices pre-quantized MLX affine 8 (4304-wide `fc2` BF16).
- **Kept in stored precision**: norms, sinks, iHC `fn`/`base`/`scale` (f32), router bias (f32), indexer pooling
  weights + `ape` (f32) + `head_weight_projection`, Engram biases/`γ`/`σ_c`/lookup norms/`lookup_table` (int32), and
  Engram tables (BF16 lossless or e4m3).

<a id="seams"></a>
## Shared Cooler seams (R1–R5)

Landed shared seams keeping arch-specific logic out of shared code:
- <a id="r1"></a>**R1** (`arch_config.Cooler = .{ .opt_out = null }`): Cooler-only archs resolve directly to `.engine` in `cooler_side.sideOf`.
- <a id="r2"></a>**R2** (`src/engram.zig`): shared Engram hash (`engram.Geometry`), SSD `Table`, `RowCache`, and async `Prefetch`.
- <a id="r3"></a>**R3** (`src/hc_kernels.zig`): shared hyper-connection mix/stage kernels + identity-comb (`normIdentity`, `headIdentity`, `expandIdentity`).
- <a id="r4"></a>**R4** (`src/sparse_select.zig`): shared ReLU-weighted index score and radix top-k kernels (`TOPK_BODY`, ties to lower index).
- <a id="r5"></a>**R5** (`src/hy4flash/hy4_attn.zig`): arch-local 576-K / 512-V sink-softmax MLA kernels (NAX + SIMD) leaving DeepSeek's kernels untouched.

## Speed & KLD baselines

### Sushi 1.10.0 release ladder (M5 Ultra 256 GB, `Hy4-Flash-Sushi-STQ-4bpw`)

ReleaseFast (`462ee6e1`), shipping defaults (resident, kv8, DFly2 on, `--tokens 256` code / `128` prose; `0` late PSO
compiles, `0` `PlanEscape`; [v1.10.0 summary](bench/v1.10.0/summary.md)):

| Hy4-Flash-Sushi-STQ-4bpw (v1.10.0) | | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **code** | Prefill (tok/s) | 2,208 | 2,165 | 2,200 | 2,186 | 2,091 | 1,939 |
|  | Decode (tok/s) | 162.2 | 158.8 | 134.9 | 116.5 | 129.3 | 82.5 |
| **prose** | Prefill (tok/s) | 1,917 | 1,933 | 2,063 | 2,039 | 2,014 | 1,895 |
|  | Decode (tok/s) | 69.0 | 93.2 | 66.8 | 67.0 | 64.6 | 61.0 |

- **Spec OFF vs ON reference** (`75a20f8b`, M5 Ultra, STQ 4bpw, kv8): plain decode (`--no-mtp`) holds `66.4 → 62.1`
  tok/s from 4k to 128k; DFly2 lifts code decode ~1.8–2.6× (`108–175 tok/s`) and prose decode ~1.0–1.5×.
- **8-category 16×512 KLD** (`Hy4-Flash-Sushi-STQ-4bpw`, `--kv-quant 8 --no-mtp`, `MLX_ENABLE_TF32=0`, against BF16
  teacher): **`0.019938`** to first EOS, **`96.14%` top-1**.

## Parity & verification

- **Tiny oracle**: `tests/dump_hy4_fixtures.py` runs transformers patched to llama.cpp#32517's choices on a 6-layer tiny
  model (hidden 128, 2 sparse / 4 sliding heads, latent 64, rope 16, window 8, 8 experts top-2, 1 Engram module, 2-block
  vision tower). CPU f32 bars: layer traces `≤ 1e-4` of peak, logits `≤ 2e-3`, exact row ids and router/indexer picks
  (ties held to reference margins). On NAX GPUs, tiny f32 oracle tests require `MLX_ENABLE_TF32=0`.
- **Teacher & calibration**: BF16 checkpoint (experts streamed) via `sushi kld capture|compare` (`hy4_kld_capture.zig`);
  layer-major calibration writes `calib/head-in.f32` (`[tokens, 3072]` f32) by default (`--no-head-rows` opts out).
<a id="dfly2-parity"></a>
- **DFly2 parity & probe**: `hy4_contract.specIsGreedy` (`HY4_STQ_TINY`) pins greedy & seeded-sampled round exactness
  (text + image) and partial-accept rollback. On real packs, `SUSHI_HY4_DFLY_PROBE=<tokens>[,<every>]` (optional
  `SUSHI_HY4_DFLY_PROBE_TEXT=<path>`) runs teacher-forced acceptance scoring and logs `[dfly-probe]` per-slot
  acceptance and confidence.
