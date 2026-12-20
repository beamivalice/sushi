# Step-5 (`step5_vl` / `step5`) Architecture & Sushi Implementation

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [pack-format](pack-format.md#step5-stq), [encoder](encoder.md#step5), [quality-kld](quality-kld.md#step5-kld), [engine-arch-seam](engine-arch-seam.md), [engine-own-forward](engine-own-forward.md), [engine-prefix-cache](engine-prefix-cache.md).

> Constraints: **Sushi Cooler only** (`cooler = .{ .opt_out = null }`, no MLX fallback), **`pair_major` STQ tile order only** (`trellis_pm`, pack-order `.trellis` refused), and **Static Bill only** (`src/billing/static_bill.zig`, `src/billing/ledger.zig`, D97 `ArenaHost` / `NarrowArena` / `SampleArena` / `EncodeMedia`).

---

## Status

**Experimental / unshipped (`guest = false`).** Step-5 (`step5_vl`, `gate_rank = 5` in `src/arch/registry.zig`) is wired across the Cooler runtime, static memory bill, SSD KV-offload runtime, encoder, and KLD harness, but **no published STQ pack exists yet** (`packs.aliases` is empty, `packs.published = false`).

- **Verified today:** host tests (config, 2,449-tensor census, chat template oracle, flags, static bill), per-kernel Metal tests, tiny BF16 oracle / vision / MTP-3 / prefix-cache / SSD-restore / SSD KV-offload / late-kernel tests (`STEP5_BF16_TINY`, `STEP5_BF16_TINY_MTP`), and end-to-end tiny STQ pack conversion and serving (`STEP5_BF16_TINY_STQ` -> `STEP5_STQ_TINY`).
- **Pending:** full-scale STQ pack quantization, full-checkpoint KLD verification, and real-hardware tok/s measurements. All byte counts in §1 and §3 are derived from upstream `stepfun-ai/Step-5-Preview-BF16` checkpoint headers (`config.json`, `model.safetensors.index.json`).
- **License:** `stepfun-ai/Step-5-Preview-BF16` ships under **StepFun Model License 1.0** (Apache-2.0-style model license permitting redistribution and quantized derivatives with attribution and commercial conditions).

---

## 1. Upstream Checkpoint Inventory

Derived from `stepfun-ai/Step-5-Preview-BF16` (**2,449** tensors, `1,208,684,168,984` B; pre-tokenizer byte-identical to `src/text/tokenizer_deepseek.zig`):

- **Non-routed text trunk (`92` layers + globals, `1,467` tensors):** `13.824 B` params = **`25.753 GiB`** BF16/F32.
- **Routed experts (`88` MoE layers `3..90` × `352` experts, `264` 3D `bf16_split` tensors):** `584.652 B` params = **`1089.000 GiB`** (`12.375 GiB`/L, `36.00 MiB`/expert). Main text total (`92L`): `598.476 B` params (`26.583 B` active/tok).
- **Vision + Projector (`47`-layer `perception_encoder` + 2 downsamplers + `vit_large_projector`, `667` BF16 tensors):** `1.981 B` params = **`3.690 GiB`** BF16 (`1.908 GiB` affine-8 `g128`).
- **MTP-3 (`layers 92..94`, `51` tensors):** **`4.686 GiB`** BF16 (loaded when present and `--mtp` is on; skipped otherwise via `skips_mtp_weights_when_off = true`).

---

## 2. Architecture Specification

### 2.1 Text Trunk (`model_type = "step5_vl"` / `text_config.model_type = "step5"`)
- **Core Dimensions:** `hidden_size = 4096`, `num_hidden_layers = 92`, `vocab_size = 128896`, `max_position_embeddings = 1048576`, `torch_dtype = "bfloat16"`, `norm_dtype = "float32"`, `fp32_residual_connection = true`.
- **FP32 Residual + Zero-Centered RMSNorm (`eps = 1e-5`):**
  - Residual stays **FP32** across all 92 layers (`embed_tokens(ids).float()`).
  - `input_layernorm` and `post_attention_layernorm` consume FP32 (`narrow_in = false`) and emit BF16; only final `model.norm` narrows to BF16 before normalizing (`narrow_in = true`).
  - `Step5RMSNorm` stores `F32` weights centered at `0.0`: `(x.float() * rsqrt(mean(x.float()^2) + eps) * (w.float() + 1.0)).to(bf16)`.
- **Attention (`3 sliding : 1 full`, GQA on all 92 layers):**
  - `64` Q heads, `4` KV heads (GQA `16`), `head_dim = 192` (`q_size = 12288`, `kv_size = 768`).
  - **Pre-`o_proj` Head Gate** (`use_head_wise_attn_gate = true`): `g_proj` (`BF16 [64, 4096]`), `o_in = attn_out * sigmoid(g_proj(hidden_normed))`.
  - **QK-Norm + NeoX Partial RoPE:** per-head `Step5RMSNorm(192)` -> BF16 barrier -> NeoX half-split RoPE in FP32 with BF16-rounded `cos/sin` -> BF16.
    - **69 Sliding layers:** `sliding_window = 512`, `partial_rotary_factor = 1.0` (`rotary_dim = 192`), `rope_theta = 10000.0`, `SLIDING_PREFILL_CHUNK = 2048`.
    - **23 Full DSA layers** (`4i + 3`, `i = 0..22`): `partial_rotary_factor = 1/3` (`rotary_dim = 64`), `rope_theta = 10000000.0` (`llama3` scaling `factor = 1.0`).
- **DSA Sparse Attention (23 Full Layers):**
  - Indexer: `proxy_dim = 256`, `sparse_indexer_num_heads = 16` (`4` indexer heads per KV group across `4` provider groups), `1` K head, `sparse_indexer_rope_dim = 32`, `topk = 512` regions, `region_block_size = 8`.
  - `sparse_indexer_q` (`4096->4096`): `Step5RMSNorm(256)` (`1+w` F32) -> BF16 -> NeoX 32-dim RoPE -> BF16.
  - `sparse_indexer_k` (`4096->256`): standard `LayerNorm` (`F32` `weight` + `bias`, **no `+1`**) -> BF16 -> NeoX 32-dim RoPE -> BF16.
  - `sparse_indexer_z` (`4096->256`): unnormalized; `sparse_indexer_w` (`F32 [16, 4096]`, pre-cast to BF16 at load as `Indexer.w_bf16`); `ssmax_s` (`F32 [64]`) is all zeros in the checkpoint and skipped at load.
  - **CSA 8-Token Compression:** per-dim softmax across 8-row block of `z`, weighted sum of `k` -> BF16 -> **`float8_e4m3fn`** `summary` (`< 8` tail kept in BF16 `pending_key`/`pending_z`).
  - **Scoring & Selection:** rounds `index_q` and `summary` through `e4m3fn -> f32`; accumulates `sum_{h=0..3} max(q_{4g+h} · k_r, 0) * (w_{4g+h} * 0.5)` in FP32 per KV group `g in 0..3`; selects `4` independent top-512 region lists (+ current region = `<= 513` regions = `<= 4,104` tokens per KV group). Multi-split GPU top-k scales to 1M context.

### 2.2 Precision Contract
- **Attention (`step5_attn.zig`):** `Q · K^T` and online softmax run in **FP32** on both arms. NAX (`sushi_step5_attn_nax`, M5 `matrix_g17`) splits `P` into two BF16 halves (`ph`/`pl`) for `16×32×16` `matmul2d`; SIMD (`sushi_step5_attn_simd`, M1–M4) runs IEEE FP32 `simdgroup_float8x8` MMA for both `Q · K^T` and `P · V`.
- **DSA indexer (`step5_index.zig`):** `sushi_step5_idx_score` is a single FP32 kernel; `index_q` and CSA summaries round through exact OCP FP8 E4M3fn (saturating `> 448` to `0x7E`, `NaN` to `0x7F`); `w_lin` is a BF16 matmul cast to FP32 and scaled by `hpg_idx ** -0.5`.
- **Router & MoE FFN (`step5_forward.zig`, `step5_model.zig`):** `routeLayer` and FFN run under `mlx.engine.exactF32()` so multi-row forwards (`rows >= 2`) never downcast to TF32 on NAX. Resident (`moeStqRouted`) and streamed (`moeStqStreamed`) STQ MoE accumulate routed outputs in slot-order FP32, round once to BF16, and add ungated `share_expert` in FP32 — byte-identical to BF16 MoE.
- **KLD capture & encoder Hessians:** enforce `MLX_ENABLE_TF32=0`.

### 2.3 MLP, MoE & MTP-3
- **4 Dense Layers (`0, 1, 2, 91`):** `[13824, 4096]`, post-SiLU `clamped_swiglu` (`limit = 7.0`: `(silu(gate.float()).clamp(max=7.0) * up.float().clamp(-7.0, 7.0)).to(bf16)`).
- **88 MoE Layers (`3..90`):**
  - Router: `moe.gate` (`BF16 [352, 4096]`), `moe.router_bias` (`F32 [352]`); `scores = sigmoid(logits.float())`; top-8 on `scores + bias`, normalized `((s + b) - b) / (sum + 1e-20) * 3.0`.
  - Routed (`352`, `top_k = 8`): `[1536, 4096]`, post-SiLU `clamped_swiglu` limit `7.0` (`POST_SILU_CLAMP_BIAS = 256`, `FC_I41 = 256 + L` in `sushi_exl3`), slot-order FP32 accumulate -> BF16.
  - Shared (`1` per layer): `[1536, 4096]`, post-SiLU `clamped_swiglu` limit `7.0`, ungated, added in FP32.
  - Cache-bias presets (`cache_bias_scale`, `expertStream.cache_bias = true`): `low = 0.05`, `medium = 0.15`, `high = 0.35`, `max = 1.00`.
- **MTP-3 (`num_nextn_predict_layers = 3`, layers `92..94`):**
  - Wired in `step5_mtp.zig` and `step5_drafter.zig` on shared `drafter_round.Rounds` (`head_kind = .mtp`, `max_verify_rows = 4`, up to 3 drafts) and `group_sched.Runtime`.
  - Backbone emits un-normed FP32 residual `h_target` before `model.norm`; each layer `k` applies `enorm` (`1+w`) to `embed_tokens(tok)` and `hnorm` (`1+w`) to `prev_hidden`, concatenates `[2*H]` BF16, projects via `eh_proj` to FP32 residual, runs a sliding-window (`512`) dense `step5_forward.Layer` on `MtpRequestState` (BF16 / `kv8` / `kv6` / `kv4`), and projects `shared_head_norm` -> `shared_head_out` (or tied `lm_head`). Checkpoints without MTP load cleanly with `drafter == null`.

### 2.4 Vision (`perception_encoder`), Video & Chat Template
- **Vision Tower (`667` BF16 tensors):** `47` layers, `width = 1536`, `16` heads (`head_dim = 96`), `mlp = 8960`, `patch = 14`, `image_size = 728` (`52×52 = 2704`), `quick_gelu` (`x * sigmoid(1.702 * x)`), LayerScale `0.1`, 2D interleaved RoPE (`dim = 48`), no CLS token, no `ln_post`, two Conv2d `3×3 s=2 p=1` downsamplers (`1536 -> 3072 -> 6144`) + `vit_large_projector` (`6144 -> 4096`, no bias).
- **Image Layout (`Step3p7ImageProcessor` parity):**
  - Special tokens: `<im_start>` (`128000`), `<im_patch>` (`128001`), `<im_end>` (`128002`), `<patch_start>` (`128003`), `<patch_newline>` (`128004`), `<patch_end>` (`128005`).
  - Expands **local crops first, then overview**: each `504×504` crop emits `<patch_start>` + `81 × <im_patch>` + `<patch_end>` (plus `<patch_newline>` between crop rows), followed by `<im_start>` + `169 × <im_patch>` + `<im_end>` (`728×728` overview). Only `<im_patch>` positions are spliced with vision embeddings.
  - Preprocessing: extreme-aspect pad (`min < 32 && max > 4*min`), global cap at `3024`, window selection (`0` if `long <= 728 && long/short <= 1.5`, `short` if `long <= 728`, `min(short, 504)` if `long/short > 4`, else `504`), crop snap (`> 0.2*window`), bilinear resize, OpenAI CLIP normalization (`mean = [0.48145466, 0.4578275, 0.40821073]`, `std = [0.26862954, 0.26130258, 0.27577711]`).
  - `detail: "low"` skips local crops and emits only the `728×728` overview (`169` tokens); `"high"` and `"auto"` run full local crops + overview.
- **Video (`video_url`):** accepts pre-sampled frame arrays (`frames`) and inline base64 containers (`data:video/<mp4|quicktime|x-matroska>`, `<= 128 MiB`; remote HTTP/HTTPS URLs refused with HTTP 400). Native macOS AVFoundation (`lib/video_frames.m`, no external `ffmpeg`) extracts evenly-spaced RGB frames encoded as `728×728` overview tiles (`169` tokens/frame). `step5_chat.videoTemplate` rewrites `item.type == 'image'` to include `'video'` at template compile time.
- **Chat Template & Tokenizer:** EOS `[1, 2]` + `<|im_end|>` (`128007`), `bos_token_id = 0` (`bos_id = null`), `Dialect.function_tag` tools, `<think>` reasoning, `| fromjson` Jinja filter, `reasoning_effort` `low`/`medium`/`high`/`xhigh`/`max` (default `high`; thinking-off refused with HTTP 400).

---

## 3. Pack Contract, Static Memory Bill & SSD KV-Offload

### 3.1 STQ Pack Contract (`pack-format.md#step5-stq`)
- **Routed experts (`exl3_k4`, `pair_major` only):** separate `gate_proj`, `up_proj`, `down_proj` banks (`trellis_pm` + `suh` + `svh`), with `moe.gate.weight` and `moe.router_bias` reordered to match rate groups. Pack-order `.trellis` is refused (`Exl3TileOrderUnsupported` / `Step5PackOrderRefused`); whole-number `swiglu_limits` (`7.0`) are enforced (`SwigluLimitNotWhole`).
- **Trunk & optional MTP-3 (`SPEC1` pack-order):** `--trunk-k` (`K4`/`K5`/`K6`, default K6) on `H128`-divisible linears (`q/o_proj`, dense `mlp.*`, `share_expert.*`, MTP `eh_proj`/`q`/`o`/`mlp.*`); always `K6` on `lm_head`, `embed_tokens`, and untied MTP `shared_head.output`. Kept BF16/F32: `k/v/g_proj`, all `sparse_indexer_*`, `moe.gate`, `moe.router_bias`, and all norms.
- **Vision (`vision-affine8`, `g128`):** all `191` eligible matrices quantize (`1.908 GiB` vs `3.690 GiB` BF16).
- **BF16 checkpoint (`bf16_split`):** loads directly as lossless KLD teacher, calibration source, and tiny oracle format.

### 3.2 Ledger Rates & Fixed Per-Request Terms (`src/step5/step5_bill.zig`)
`head_dim = 192` is an exact multiple of `64` (`3` affine groups/head for `kv8`/`kv6`/`kv4`). `heldRate` adds both row-store growth slack (`rows_grow_div = 16`) and pool-class slack (`pool_class.steps = 16`):

| KV Mode | Raw (`stateBytesPerToken`) | Single-Slack (`d97BytesPerToken`) | Ledger `per_token` (`heldRate`) | Ledger MiB / 1k tok | SSD (`diskBytesPerToken`) |
|---|---:|---:|---:|---:|---:|
| **BF16 (`off`/`16`)** | `71,392 B/tok` | `75,854 B/tok` | **`80,595 B/tok`** | `78.71 MiB` | `84,663 B/tok` (`82.7 KiB`) |
| **`kv8` (default)** | `38,272 B/tok` | `40,664 B/tok` | **`43,206 B/tok`** | `42.19 MiB` | `45,333 B/tok` (`44.3 KiB`) |
| **`kv6`** | `29,440 B/tok` | `31,280 B/tok` | **`33,235 B/tok`** | `32.46 MiB` | `34,845 B/tok` (`34.0 KiB`) |
| **`kv4`** | `20,608 B/tok` | `21,896 B/tok` | **`23,265 B/tok`** | `22.72 MiB` | `24,357 B/tok` (`23.8 KiB`) |

| Fixed Term (Pool-Classed) | BF16 | `kv8` | `kv6` | `kv4` | Notes |
|---|---:|---:|---:|---:|---|
| `swaRingBytes` (`69` SWA-512 rings) | `103.50 MiB` | `56.06 MiB` | `43.12 MiB` | `30.19 MiB` | Fixed per-slot sliding history |
| `pendingBytes` (`23` `[8,1,256]` BF16 pairs) | `736 KiB` | `736 KiB` | `736 KiB` | `736 KiB` | Uncompressed DSA tail |
| `pointBytes` (`1` fixed restore point) | `104.22 MiB` | `56.78 MiB` | `43.84 MiB` | `30.91 MiB` | `swaRingBytes + pendingBytes` |
| `pointsBytes` (`point_slots = 7` slots/req) | `729.53 MiB` | `397.47 MiB` | `306.91 MiB` | `216.34 MiB` | `3` live + `4` record slots |

- `fixed` also adds 64-row store floors, double-buffered FP32 logits, and (with MTP-3) `drafterStateBytes`, `drafterHandoverBytes`, and `4 * per_token` verify slack.
- `fills_slabs_in_place = true` (`billedFillPeakBytes = 0`). Prefill chunk is fixed once at load (`default_chunk = 4096`, `widest_chunk = 8192`, `--prefill-chunk-min` default `512`).

### 3.3 SSD KV-Offload (`step5_offload.zig`, `step5_slab_layout.zig`, `step5_bill.kv_offload`)
- Policy: `.host_predictive_exact`. Offloads the `23` sparse DSA layers' K+V to a contiguous `MTLStorageModeShared` slab pool while keeping SWA-512 rings, FP8 CSA summaries (`736 B/tok`), pending tails, and a `u32` page index (`12 B/tok`) in RAM.
- **Slab geometry (`SlabLayout`):** one slab = one 8-token DSA region (`page_tokens = 8`), K+V interleaved: **`8 KiB`** (`kv4`), **`16 KiB`** (`kv6`/`kv8`), or **`32 KiB`** (`BF16`). Max unique slabs per attention window = `G * topk + 1 = 2,049`.
- **Runtime sync:** persistent CPU `SharedEventListener` (`ev_gpu_step` / `ev_cpu_ready`, `W_INFLIGHT = 32` indirection ring, `ExternalEventAbort` watchdog guard) deduplicates logical region IDs, fetches misses via `kv_offload.Manager`, and triggers host-predictive prefetch unless `ssd_io_governor` reports active `expert_io`. Keeps `>= 2` unsealed tail frames (16 tokens) pinned so unaccepted MTP-3 drafts never spill. `reconfigSeats` enforces the slab pool's statically admitted concurrency (`offloadAdmittedConcurrency`).

---

## 4. Prefix Cache & Restore Points (`step5-state-v1` / `step5-state-v1-kvoff1`)

Uses shared `prefix_controller.Controller` (`src/arch/prefix_controller.zig`) with `state_beside_kv = true` and `ssd_first_capable = true`.

- **Layout namespace (`arch.cacheLayoutNamespace`):** `"step5-state-v1"` (all-RAM KV) or `"step5-state-v1-kvoff1"` (when `kv_offload_active`). **Bump rule:** any change to CSA compression, E4M3fn summary packing, or snapshot row layout must bump the namespace tag in the same commit.
- **Restore point layout (`per_layer = 5` pairs in `step5_prefix.zig`):** `0: (k, v)`, `1: (k_scales, k_biases)`, `2: (v_scales, v_biases)` (raw 512-row ring on sliding layers; `[0, pos)` on full/DSA layers), `3: (summary, null)` (`[0, pos/8)` FP8), `4: (pending_k, pending_z)` (`[8, 1, 256]` BF16). MTP-3 state and `hidden_fixed` are cleared on restore/rollback.
- **Segments & caps:** `row_span = 8192`, `disk_checkpoint_cap = 160`, `record_point_cap = 4`, `live_point_cap = 3` (`point_slots = 7`, `ram_tier_max_bytes = 800_000_000`). Handover/eviction flush keeps all unflushed on-grid points plus at most `2` newest off-grid points (`flush_off_grid_cap = 2`). Corrupted SSD entries are poisoned and fall back to cold prefill.

---

## 5. Seams & Module Tree

Guarded by `tests/test_arch_drop.sh` (`step5` in `DROPPABLE`) and AST lints (`memory-bill-arch-seam`, `bills-leaf-import`, `arch-model-leaf-import`).

- **Host-tier (MLX-free):** `step5_config.zig`, `step5_census.zig`, `step5_chat.zig`, `step5_flags.zig`, `step5_bill.zig`, `step5_slab_layout.zig`, `step5_fixtures.zig`.
- **Cooler Kernels (`metallib.zig`):** `step5_norm.zig`, `step5_rope.zig`, `step5_index.zig`, `step5_attn.zig`, `step5_route.zig`, `step5_kv.zig`, `step5_expert_mv.zig`, `step5_vision.zig`.
- **Runtime & Static Bill:** `arch.zig`, `step5_model.zig`, `step5_forward.zig`, `step5_stq.zig`, `step5_embed.zig`, `step5_store.zig`, `step5_state.zig`, `step5_load.zig`, `step5_media.zig`, `step5_plan.zig`, `step5_sample_plan.zig`, `step5_encode_plan.zig`, `step5_held.zig`, `step5_prefix.zig`, `step5_offload.zig`, `step5_sched.zig`, `step5_mtp.zig`, `step5_drafter.zig`, `step5_drafter_head.zig`, `step5_contract.zig`, `ubench.zig`, `arch_tests.zig`, `step5_*_test.zig`.
- **Calibration, KLD & Encoder:** `step5_layer_major.zig`, `step5_kld_capture.zig`, `src/bento/arch/step5.zig`, `src/bento/codecs/vision_affine.zig`, `tests/test_step5_pack_recipe.sh`.

---

## 6. Known Gaps & Next Steps

- **No published STQ pack yet:** `packs.aliases` is empty; full-scale STQ quantization, full-checkpoint KLD, and measured tok/s ladders remain pending.
- **High-concurrency restore-point footprint:** every seat eagerly reserves `point_slots = 7` fixed restore-point slots (`397 MiB` at `kv8`, `730 MiB` at BF16), billed honestly in `RequestTerms.points`; lazy per-slot allocation is a future optimization.
- **Full Cooler contract sweeps:** live HTTP matrix and full `cooler_*_test.zig` sweep against a full-scale pack remain next steps.
