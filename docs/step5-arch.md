# Step-5 (`step5_vl` / `step5`) Architecture & Sushi Implementation

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [pack-format](pack-format.md#step5-stq), [encoder](encoder.md#step5), [quality-kld](quality-kld.md#step5-kld), [engine-arch-seam](engine-arch-seam.md), [engine-own-forward](engine-own-forward.md), [engine-prefix-cache](engine-prefix-cache.md).

> Constraints: **Sushi Cooler only** (`cooler = .{ .opt_out = null }`, no MLX fallback), **`pair_major` STQ tile order only** (`trellis_pm`, pack-order `.trellis` refused), and **Static Bill only** (`src/static_bill.zig`, `src/ledger.zig`, D97 `ArenaHost` / `NarrowArena` / `SampleArena` / `EncodeMedia`).

---

## Status

**Experimental / unshipped.** Step-5 (`step5_vl`) is registered in the runtime, encoder, KLD harness, and static memory bill, but **no published STQ pack exists yet** (`packs.aliases` is empty, `packs.published = false`, and `sushi pull` / `sushi list` offer no Step-5 pack).

- **Verified today:** host tests (config, 2,449-tensor census, chat template oracle, flags, static bill), per-kernel Metal tests, tiny BF16 oracle / vision / MTP-3 / prefix-cache / SSD-restore / late-kernel tests (`STEP5_BF16_TINY`, `STEP5_BF16_TINY_MTP`), and end-to-end tiny STQ pack conversion and serving (`STEP5_BF16_TINY_STQ` -> `STEP5_STQ_TINY`).
- **Pending:** full-scale STQ pack quantization, full-checkpoint KLD verification, and real-hardware tok/s measurements. Every byte count in §1 and §3 below is derived from the upstream `stepfun-ai/Step-5-Preview-BF16` checkpoint headers (`config.json` and `model.safetensors.index.json`), not measured on a shipped STQ pack.
- **License:** `stepfun-ai/Step-5-Preview-BF16` ships under the **StepFun Model License 1.0** (`Copyright (c) 2026 StepFun AI`, an Apache-2.0-style model license permitting redistribution and quantized derivative works with attribution and commercial-license conditions; see `NOTICE` and the upstream `LICENSE.txt`).

---

## 1. Upstream Checkpoint Inventory

- Verified from `stepfun-ai/Step-5-Preview-BF16`: `config.json`, `chat_template.jinja`, `model.safetensors.index.json` (all **2,449** tensors, `1,208,684,168,984` B), `tokenizer.json` (pre-tokenizer byte-identical to `src/text/tokenizer_deepseek.zig`), `tokenizer_config.json`, `special_tokens_map.json`, `LICENSE.txt`, and `inference/{model,kernel,vision_encoder,convert,generate,validate_vision,test_vision}.py`.
- **Checkpoint Breakdown (2,449 tensors, derived from `model.safetensors.index.json`)**:
  - Non-routed main text trunk (`92` layers + globals, `1,467` tensors): `13.824 B` params = **`25.753 GiB`** BF16/F32.
  - Routed experts (`88` MoE layers `3..90` × `352` experts, `264` 3D `bf16_split` tensors): `584.652 B` params = **`1089.000 GiB`** (`12.375 GiB`/L, `36.00 MiB`/expert).
  - Vision + Projector (`47`-layer `perception_encoder` + 2 downsamplers + `vit_large_projector`, `667` BF16 tensors): `1.981 B` params = **`3.690 GiB`** BF16 (`1.908 GiB` affine-8 `g128`).
  - MTP-3 (`layers 92..94`, `51` tensors in `model-mtp3-full-00001.safetensors`): `4.686 GiB` BF16 (loaded when present and `--mtp` is enabled; skipped when absent or `--no-mtp` via `skips_mtp_weights_when_off = true`).

---

## 2. Architecture Specification

### 2.1 Text Trunk (`model_type = "step5_vl"` / `text_config.model_type = "step5"`)
- **Core Dimensions**: `hidden_size = 4096`, `num_hidden_layers = 92`, `vocab_size = 128896`, `max_position_embeddings = 1048576`, `torch_dtype = "bfloat16"`, `norm_dtype = "float32"`, `fp32_residual_connection = true`.
- **FP32 Residual + Zero-Centered RMSNorm (`eps = 1e-5`)**:
  - Residual stream stays **FP32** across all 92 layers (`residual = embed_tokens(ids).float()`).
  - `input_layernorm` and `post_attention_layernorm` take the **FP32** residual directly (`narrow_in = false`) and cast their normalized output to BF16; only the final `model.norm` narrows the residual to BF16 before normalizing (`narrow_in = true`, matching `inference/model.py:2199`).
  - `Step5RMSNorm` stores **`F32`** weights centered at `0.0`: `(x.float() * rsqrt(mean(x.float()^2) + eps) * (w.float() + 1.0)).to(bf16)`.
- **Attention Schedule (`3 sliding : 1 full`, GQA on all 92 layers)**:
  - `64` Q heads, `4` KV heads (GQA `16`), **`head_dim = 192`** (`q_size = 12288`, `kv_size = 768`).
  - **Pre-`o_proj` Head Gate** (`use_head_wise_attn_gate = true`): `g_proj.weight` (`BF16 [64, 4096]`), `o_in = attn_out * sigmoid(g_proj(hidden_normed))`.
  - **QK-Norm + NeoX Partial RoPE**:
    - Per-head `Step5RMSNorm(192)` -> **BF16 barrier** -> NeoX half-split RoPE in FP32 with BF16-rounded `cos/sin` -> BF16.
    - **69 Sliding layers**: `sliding_window = 512`, `partial_rotary_factor = 1.0` (`rotary_dim = 192`), `rope_theta = 10000.0`, `SLIDING_PREFILL_CHUNK = 2048`.
    - **23 Full DSA layers** (`4i + 3`, `i = 0..22`): `partial_rotary_factor = 1/3` (`rotary_dim = 64`), `rope_theta = 10000000.0` (`llama3` scaling `factor = 1.0`).
- **DSA Sparse Attention (23 Full Layers)**:
  - Indexer: `proxy_dim = 256`, `sparse_indexer_num_heads = 16` (`4` indexer heads per KV group across `4` provider groups), `1` K head, `sparse_indexer_rope_dim = 32`, `topk = 512` regions, `region_block_size = 8`.
  - `sparse_indexer_q` (`4096->4096`): `Step5RMSNorm(256)` (`1 + w` F32) -> BF16 -> NeoX 32-dim RoPE -> BF16.
  - `sparse_indexer_k` (`4096->256`): **standard `LayerNorm` (`F32` `weight` + `bias`, NO `+1`)** -> BF16 -> NeoX 32-dim RoPE -> BF16.
  - `sparse_indexer_z` (`4096->256`): unnormalized; `sparse_indexer_w` (`F32 [16, 4096]`, pre-cast to BF16 at load as `Indexer.w_bf16`); `ssmax_s` (`F32 [64]`) is all zeros in the checkpoint and **unused** by upstream deployed kernels (accepted by `step5_census` for checkpoint compatibility and skipped at load).
  - **CSA 8-Token Compression**: per-dim softmax across 8-row block of `z`, weighted sum of `k` -> `bf16` -> **`float8_e4m3fn`** `summary` (`< 8` tail kept in BF16 `pending_key`/`pending_z`).
  - **Scoring & Selection**: rounds `index_q` and `summary` through `e4m3fn -> f32`; accumulates `sum_{h=0..3} max(q_{4g+h} · k_r, 0) * (w_{4g+h} * 0.5)` in FP32 per KV group `g in 0..3`; selects **`4` independent** top-512 region lists (+ current region = `<= 513` regions = **`<= 4,104` tokens per KV group**). Multi-split GPU top-k handles up to 1M context without overflowing threadgroup memory.

### 2.2 Precision Contract
- **Residual & norms:** FP32 residual across all layers; `input_layernorm` / `post_attention_layernorm` take FP32 (`narrow_in = false`) and emit BF16; only final `model.norm` narrows to BF16 (`narrow_in = true`).
- **Attention (`step5_attn.zig`):** `Q · K^T` accumulates in **FP32** with an **FP32** online softmax on both arms.
  - **NAX arm (`sushi_step5_attn_nax`, M5 `matrix_g17`):** multiplies `P · V` with `P` split into two BF16 halves (`ph`/`pl`, 16-bit precision via `16x32x16 matmul2d`), matching Hy4-Flash's NAX attention contract.
  - **SIMD arm (`sushi_step5_attn_simd`, M1–M4 / `simdOnly()`):** IEEE **FP32** `simdgroup_float8x8` MMA for both `Q · K^T` and `P · V`.
- **DSA indexer (`step5_index.zig`, `step5_forward.zig`):**
  - Score kernel `sushi_step5_idx_score` is a single **FP32** kernel (no BF16/NAX downcast arm).
  - `index_q` and block-8 CSA summaries round through exact OCP **FP8 E4M3fn** (round-to-nearest-even, saturating `> 448` to `0x7E`, `NaN` to `0x7F`).
  - Head-weight projection `w_lin` runs as a **BF16** matmul (`normed @ sparse_indexer_w.to(bf16)^T`, using `Indexer.w_bf16`) cast to FP32 and multiplied by `hpg_idx ** -0.5` (matching `inference/kernel.py:1977-1979`).
- **Router & MoE FFN (`step5_forward.zig`, `step5_model.zig`):**
  - Router gating (`routeLayer`) and FFN execute under `mlx.engine.exactF32()` so multi-row calls (`rows >= 2` during prefill, MTP verify, and joined decode) never downcast FP32 matmuls to TF32 on NAX, staying bit-consistent with `rows == 1` decode.
  - Both resident (`moeStqRouted`) and streamed (`moeStqStreamed`) STQ MoE accumulate routed expert outputs in slot-order FP32 and round the routed sum once to **BF16** before adding the ungated `share_expert` output in FP32, matching BF16 MoE (`forwardMoe` / `moeBf16Resident` / `moeBf16Streamed`) so resident and streamed STQ serving produce identical bytes.
- **KLD teacher capture & encoder Hessians:** both `step5_kld_capture` and `convert exl3` enforce `MLX_ENABLE_TF32=0` so neither teacher logits nor recomputed expert Grams suffer TF32 truncation on NAX.

### 2.3 MLP, MoE & MTP-3
- **4 Dense Layers (`0, 1, 2, 91`)**: `[13824, 4096]`, post-SiLU `clamped_swiglu` (`limit = 7.0`: `(silu(gate.float()).clamp(max=7.0) * up.float().clamp(-7.0, 7.0)).to(bf16)`).
- **88 MoE Layers (`3..90`)**:
  - Router: `moe.gate` (`BF16 [352, 4096]`), `moe.router_bias` (`F32 [352]`); `scores = sigmoid(logits.float())`; top-8 on `scores + bias`, normalized `((s + b) - b) / (sum + 1e-20) * 3.0` (exact f32 under `exactF32()`).
  - Routed (`352`, `top_k = 8`): `[1536, 4096]` (`36.00 MiB`/expert BF16), post-SiLU `clamped_swiglu` limit `7.0` (`POST_SILU_CLAMP_BIAS = 256`, `FC_I41 = 256 + L` in `sushi_exl3`), slot-order FP32 accumulate -> BF16.
  - Shared (`1` per layer): `[1536, 4096]`, post-SiLU `clamped_swiglu` limit `7.0`, **ungated**, added in FP32.
- **MTP-3 (`num_nextn_predict_layers = 3`, checkpoint layers `92..94`)**:
  - Implemented end-to-end in `src/step5/step5_mtp.zig` and `src/step5/step5_drafter.zig` on the shared `drafter_round.Rounds` loop (`head_kind = .mtp`, `max_verify_rows = 4`, up to 3 drafts) and grouped speculative scheduler (`group_sched.Runtime`).
  - Matches vLLM `vllm/models/step5/nvidia/mtp.py`: backbone emits un-normed FP32 residual `h_target` before `model.norm`; each layer `k` applies `enorm` (`1+w` RMSNorm) to `embed_tokens(tok)` and `hnorm` (`1+w` RMSNorm) to `prev_hidden`, concatenates `[2*H]` BF16, projects via `eh_proj` to FP32 residual, runs a sliding-window dense `step5_forward.Layer` (`window = 512`) on per-request `MtpRequestState` (BF16 / `kv8` / `kv6` / `kv4` with pre-allocated rollback marks), and projects `shared_head_norm` -> `shared_head_out` (or tied `lm_head`).
  - Checkpoints without MTP weights load cleanly with `drafter == null` (`keep_hidden = false`, zero overhead).

### 2.4 Vision (`perception_encoder`), Image Layout & Chat Template
- **Vision Tower (`vision_model`, 667 BF16 tensors)**: `47` layers, `width = 1536`, `heads = 16` (`head_dim = 96`), `mlp = 8960`, `patch = 14`, `image_size = 728` (`52x52 = 2704`), `quick_gelu` (`x * sigmoid(1.702 * x)`), LayerScale `0.1`, 2D **interleaved** RoPE (`dim = 48`), no CLS token, no `ln_post`, two Conv2d `3x3 s=2 p=1` downsamplers (`1536 -> 3072 -> 6144`) + `vit_large_projector` (`6144 -> 4096`, no bias).
- **Image Layout & Preprocessing (`Step3p7ImageProcessor` / `ImagePatcher` parity)**:
  - Upstream `config.json` sets `use_im_start_end = "true"`, `im_start_token = "<im_start>"` (`128000`), `im_patch_token = "<im_patch>"` (`128001`), `im_end_token = "<im_end>"` (`128002`), `image_token_len = 169` (`728×728` overview), and `patch_token_len = 81` (`504×504` crop), with tokenizer special tokens `<patch_start>` (`128003`), `<patch_newline>` (`128004`), `<patch_end>` (`128005`).
  - `chat_template.jinja` emits one `<im_patch>` placeholder per image. At media placement (`request_media.zig` + `step5_media.zig`), each image expands with **local crops first, then overview** (matching `inference/model.py:2381-2448` and `vllm/transformers_utils/processors/step3_vl.py`):
    - For each crop `0..nx*ny-1` (row-major): `<patch_start>` + `81 × <im_patch>` + `<patch_end>`, plus `<patch_newline>` after the last crop of every row except the final row.
    - Followed by the overview (`728×728`): `<im_start>` + `169 × <im_patch>` + `<im_end>`.
    - Only `<im_patch>` (`128001`) positions are spliced with vision embeddings (crops first, then overview); delimiter tokens (`<im_start>`, `<im_end>`, `<patch_start>`, `<patch_newline>`, `<patch_end>`) remain ordinary text embeddings.
  - **Tiling, resize & normalization:**
    - Extreme-aspect pad: if `min(w, h) < 32` and `max(w, h) > 4 * min(w, h)`, zero-pad to square (`max × max`, image at top-left `(0, 0)`).
    - Global scale cap: if `max(w, h) > 3024`, uniformly downscale longest side to `3024`.
    - Window size (`image_size = 728`, `patch_side = 504`): if `long <= 728`, `window = short` when `long/short > 1.5` else `0` (overview-only); else if `long/short > 4`, `window = min(short, 504)`; else `window = 504`.
    - Crop snap (`window > 0`): dimensions `>= window` snap to `window * (dim/window + (dim%window > 0.2*window))`; extract `nx × ny` tiles, **bilinear**-resize each crop to `504×504` (`36×36` grid -> `81` tokens) and overview to `728×728` (`52×52` grid -> `169` tokens), and normalize with **OpenAI CLIP** (`mean = [0.48145466, 0.4578275, 0.40821073]`, `std = [0.26862954, 0.26130258, 0.27577711]`).
  - **Image `detail` (`"low"` / `"high"` / `"auto"`):**
    - `image_url.detail` (Chat Completions) and `input_image.detail` (Responses API) accept `"low"`, `"high"`, or `"auto"` (omitted / `null` defaults to `"auto"`; invalid non-string or unknown values are refused with HTTP 400).
    - On Step-5, `detail: "low"` skips sliding-window local crops (`num_patches_x = 0, num_patches_y = 0`) and emits only the global overview tile (`728×728` -> `169` tokens wrapped in `<im_start><im_patch>×169<im_end>`). `detail: "high"` and `"auto"` preserve the full local-crops + global-overview pipeline.
  - **Video (`video_url`):**
    - Supports both Sushi's pre-sampled frame-array wire format (`video_url: { frames: [...], fps: ... }`) and inline base64 container data URLs (`video_url: { url: "data:video/<mp4|quicktime|x-matroska>;base64,...", fps?: ... }`).
    - Remote `http://` / `https://` video URLs are strictly refused with HTTP 400 (no server-side remote fetch), container payloads are capped at `128 MiB`, and frames are capped by `MAX_VIDEO_FRAMES` / `MAX_REQUEST_VIDEO_FRAMES` and the request decoded pixel budget. Inline containers extract evenly-spaced RGB frames via a native macOS **AVFoundation** (`AVAssetImageGenerator`) helper (`lib/video_frames.m`, linked only against Apple system frameworks `AVFoundation`, `CoreMedia`, and `CoreGraphics` with zero external `ffmpeg` or Homebrew dylib dependencies).
    - Each sampled frame is encoded as a global overview tile (`728×728` -> `169` tokens, no sub-crops) in prompt order (`<im_start><im_patch>×169<im_end>` per frame), billed accurately in `visionEncodeBill` / `towerFitFault` before GPU encode, and spliced cleanly into `<im_patch>` rows on the D97 static-bill `Media` buffer (`step5_encode_plan` / `step5_model`). Step-5's chat face rewrites `render_message_content` at template compile time so `video` parts emit `<im_patch>` even against unmodified upstream `chat_template.jinja` files on disk.
- **Chat Template & Tokenizer**:
  - EOS: `[1, 2]` + tokenizer EOS `<|im_end|>` (`128007`); `bos_token_id = 0` (`bos_id = null` for this vocab, no double BOS).
  - Tool calling uses `Dialect.function_tag` (`src/tool_syntax.zig`); thinking uses `<think>` (`src/think_tags.zig`).
  - `| fromjson` Jinja filter in `src/template/builtins.zig`, native `step5_vl` `reasoning_effort` routing (`low`/`medium`/`high`/`xhigh`/`max`, default `high`; thinking-off is refused with HTTP 400 because Step-5's template always opens `<think>`) in `src/effort.zig`, `src/step5/step5_chat.zig`, & `src/chat.zig`, and `tokenizer_deepseek.zig` pre-tokenizer.

---

## 3. Weight Footprint, Pack Contract & Static Memory Bill

### 3.1 Upstream BF16 Parameters & Bytes
- **Non-routed text trunk (`1,467` tensors)**: `13.824 B` params = **`25.753 GiB`** BF16/F32.
- **Routed experts (`88L × 352 = 30,976` experts, `264` tensors)**: `584.652 B` params = **`1089.000 GiB`** (`12.375 GiB`/L, `36.00 MiB`/expert).
- **Main text total (`92L`)**: `598.476 B` params = **`1114.753 GiB`** (`26.583 B` active/tok).
- **Vision + Projector (`667` tensors)**: `1.981 B` params = **`3.690 GiB`** BF16 (`1.908 GiB` affine-8 `g128`).
- **MTP-3 (`51` tensors)**: **`4.686 GiB`** BF16 (optional).

### 3.2 STQ Trunk & Vision Policy (`H128` Divisibility)
- **STQ `SPEC1` at `--trunk-k` (`K4`/`K5`/`K6`, default K6)**: large trunk linears `self_attn.{q,o}_proj` (`12288×4096`), dense `mlp.{gate,up,down}_proj` (`13824×4096`), MoE `share_expert.{gate,up,down}_proj` (`1536×4096`), and MTP-3 `eh_proj` / `self_attn.{q,o}_proj` / `mlp.{gate,up,down}_proj` in `model-mtp-LL.safetensors`.
- **STQ `SPEC1` at `K6`** *(always K6 even under `--trunk-k 5`, with `trunk_quant.k` stamped to the ceiling `6`)*: `lm_head`, `model.embed_tokens` (`128896×4096`), and MTP `shared_head.output` (when untied).
- **Kept BF16 / F32**: `self_attn.{k,v}_proj` (`768×4096`), all DSA `sparse_indexer_*` (`q`, `k`, `z` BF16; `w`, `q_norm`, `k_norm` F32), `self_attn.g_proj` (`64×4096`), `moe.gate` (`352×4096`), `moe.router_bias` (F32), `ssmax_s` (unused), and all norms (F32). Off-grid trunk linears stay BF16.
- **Vision (`vision-affine8`)**: all 191 affine-eligible matrices (47×4 resblock linears, 2 3×3 downsamplers flattened `[out, C*9]`, and `vit_large_projector`) quantize cleanly at `group_size = 128` (`0` matrices kept BF16; `conv1`, positional embedding, biases, norms, and LayerScale gammas stay BF16) — **`1.908 GiB`** vs `3.690 GiB` BF16.

### 3.3 What a Quantized Pack Needs
The consumer contract is [pack-format](pack-format.md#step5-stq). Pack creation, per-layer rate allocation, and codebook selection live in sashimi, the private converter repo; published pack sizes, memory tiers, and quality figures will be added here once an official Step-5 STQ pack ships.

A Step-5 STQ pack has these structural parts:
- **Routed experts (`exl3_k4`, `pair_major` only):** STQ rate groups across layers `3..90` (`88 × 352` experts) split into separate `gate_proj`, `up_proj`, and `down_proj` banks (`trellis_pm` + `suh` + `svh`), with `moe.gate.weight` and `moe.router_bias` reordered to match group order. Pack-order `.trellis` is refused by name at parse (`Exl3TileOrderUnsupported`) and load (`Step5PackOrderRefused`). Whole-number `swiglu_limits` (`7.0`) are enforced at STQ load (`SwigluLimitNotWhole`).
- **Trunk, globals & optional MTP-3 (`model-mtp-LL.safetensors`):** dense STQ `SPEC1` trellis banks (pack-order) for the large `H128`-divisible linears listed in §3.2, with norms, routers, `k/v/g_proj`, and DSA indexers kept in their stored BF16/F32 precision.
- **Vision tower:** affine 8-bit (`group_size = 128`) for the 191 eligible matrices (or BF16 if kept unquantized).
- **Original BF16 checkpoint (`bf16_split`):** loads directly as the lossless KLD teacher, calibration capture source, and tiny oracle fixture format.

### 3.4 Ledger Billed Rates & Memory Bill (`src/step5/step5_bill.zig`)
Step-5 is **Static-Bill-only** (`src/static_bill.zig`, `src/ledger.zig`). Note `head_dim = 192` is an exact multiple of `64` (`3` affine groups/head for `kv8`/`kv6`/`kv4`).

#### Per-Token State Rates (`23` Full/DSA Layers + `736 B/tok` E4M3fn Block-8 Summary)
`stateBytesPerToken` is the raw byte rate; `d97BytesPerToken` adds one engine-pool size-class slack (`+ceil(raw / 16)`); and **`ledgerTerms` (`heldRate`)** counts **both** growable row-store slack (`rows_grow_div = 16`) and pool-class slack (`pool_class.steps = 16`) so `per_token * reach + fixed >= stateBytes(reach) + logitsBytes(joined)` holds at every reach:

| KV Mode | Raw (`stateBytesPerToken`) | Single-Slack (`d97BytesPerToken`) | Ledger `per_token` (`heldRate`) | Ledger MiB / 1k tok | SSD (`diskBytesPerToken`) |
|---|---:|---:|---:|---:|---:|
| **BF16 (`off`/`16`)** | `71,392 B/tok` | `75,854 B/tok` | **`80,595 B/tok`** | `78.71 MiB` | `84,663 B/tok` (`82.7 KiB`) |
| **`kv8` (default)** | `38,272 B/tok` | `40,664 B/tok` | **`43,206 B/tok`** | `42.19 MiB` | `45,333 B/tok` (`44.3 KiB`) |
| **`kv6`** | `29,440 B/tok` | `31,280 B/tok` | **`33,235 B/tok`** | `32.46 MiB` | `34,845 B/tok` (`34.0 KiB`) |
| **`kv4`** | `20,608 B/tok` | `21,896 B/tok` | **`23,265 B/tok`** | `22.72 MiB` | `24,357 B/tok` (`23.8 KiB`) |

#### Fixed Per-Request Terms (Pool-Classed)
| Term | BF16 | `kv8` | `kv6` | `kv4` | Notes |
|---|---:|---:|---:|---:|---|
| `swaRingBytes` (`69` SWA-512 rings) | `103.50 MiB` | `56.06 MiB` | `43.12 MiB` | `30.19 MiB` | Fixed per-slot sliding history |
| `pendingBytes` (`23` `[8, 1, 256]` BF16 pairs) | `736 KiB` | `736 KiB` | `736 KiB` | `736 KiB` | Uncompressed DSA tail (`pending_key` + `pending_z`) |
| `pointBytes` (`1` fixed restore-point snapshot) | `104.22 MiB` | `56.78 MiB` | `43.84 MiB` | `30.91 MiB` | `swaRingBytes + pendingBytes` |
| `pointsBytes` (`point_slots = 7` slots/request) | `729.53 MiB` | `397.47 MiB` | `306.91 MiB` | `216.34 MiB` | `3` live + `4` record slots (`RequestTerms.points`) |

- **Additional `RequestTerms` components:**
  - `fixed` adds growable-store 64-row minimum floors, double-buffered FP32 logits (`logitsBytes` at `@max(joined, max_verify_rows)` when MTP is active), and—when MTP-3 is enabled—`drafterStateBytes` (active + mark SWA-512 rings and tail hidden slots for 3 MTP layers), `drafterHandoverBytes` (`hidden_fixed [1, H]`, `verify_hiddens_fixed [4, H]`, and backbone pre-verify mark snapshot), and `4 * per_token` verify-width slack.
  - `copy_cap` (`checkpointCap`) bills `disk_writer_permit_bytes` when SSD-first write-through is active, or `0` otherwise.
- **Expert streaming fill peak (`fills_slabs_in_place`):** Step-5 fills preallocated zero-copy Metal slabs in place on both `bf16_split` and `exl3_k4` (`fills_slabs_in_place = true` in `src/step5/arch.zig`), so `bills_policy.billedFillPeakBytes` is `0` and no phantom fill-peak surcharge is billed.
- **Prefill chunk:** fixed once at load (`default_chunk = 4096`, `widest_chunk = 8192`, `--prefill-chunk-min` default `512`) over the D97 measured arena, identical to Hy4-Flash.

---

## 4. Prefix Cache & Restore Points (`step5-state-v1`)

Step-5 uses the shared `prefix_controller.Controller` (`src/arch/prefix_controller.zig`) with `state_beside_kv = true` and `ssd_first_capable = true`, mirroring Hy4-Flash's seat, live-record, and SSD-first write-through architecture.

- **Layout namespace (`arch.cacheLayoutNamespace`):** `"step5-state-v1"`.
  - **Bump rule:** this tag is a hand-bumped constant (no kernel digest is hashed into it). **Any change to the CSA compression kernel, E4M3fn summary packing, or snapshot row layout must bump the namespace tag** (`step5-state-v2`, …) in the same commit so stale on-disk entries are never restored into an incompatible layout.
- **Cache key contents:** model directory path, `config.json` size and mtime, shard filenames/sizes/mtimes (covering pack revision, MTP, and vision shards), `ngram_table.bin` (if present), raw `--config-overrides`, YaRN factor, layout tag `"step5-state-v1"`, and `-cbias<f32>` when `--expert-cache-bias > 0`. KV quant width is filtered separately via `e.quant` plus shape/dtype checks at restore; drafter on/off is state-neutral.
- **What a restore point holds (`per_layer = 5` snapshot pairs in `src/step5/step5_prefix.zig`):**
  - `0: (k, v)`, `1: (k_scales, k_biases)`, `2: (v_scales, v_biases)` — on the 69 sliding layers, the complete 512-row ring copied raw (`start_slot = start_pos % window`, byte-exact across wraps); on the 23 full/DSA layers, growable rows `[0, pos)`.
  - `3: (summary, null)` — FP8 E4M3fn summary rows `[0, pos / 8)` on sparse layers.
  - `4: (pending_k, pending_z)` — fixed `[8, 1, 256]` BF16 tail buffer holding the `pos % 8` uncompressed rows on sparse layers.
  - **Not stored:** MTP-3 state (`mtp_state`) and backbone hidden state (`hidden_fixed`); `restorePoint` and `rollbackPoint` clear them (draft warm-up cost only; text is verified against the trunk). Vision rides `vision_key`, `media_chain`, and `media_cap`.
- **Segment grid, slots & seat lifecycle:**
  - `row_span = 8192` tokens per append-only SSD segment (`g<n>`), `disk_checkpoint_cap = 160` restore points per SSD entry, `record_point_cap = 4` live points in RAM, and `live_point_cap = 3` running request points (`point_slots = 7` pre-allocated slots in `Model.point_fixed`, `ram_tier_max_bytes = 800_000_000`).
  - On handover / eviction / idle / shutdown flush (`live_points.flush` via `prefix_controller.shouldFlushPoint`), all unflushed on-grid points always flush while off-grid points strictly below the highest grid point or strictly below `base_tip` (the highest off-grid point `<= live.base`) are skipped and remaining off-grid points are capped to the newest `2` (`flush_off_grid_cap = 2`, preserving prompt-end + reply-end fallback without multi-turn SWA write amplification).
  - `parkState` refuses reuse and clears the live record + resets the model whenever a seat has `error_code != null`, an open `verify != null`, or `marked`; static-ledger loads commit checkpoints on client disconnect (`cancelledNeedsCheckpoints = true`); `diskRestoreFailed` poisons corrupted SSD entries and falls back to cold prefill with a warning log.

---

## 5. Seams & Shared Platform

Step-5 follows the architecture seam ([engine-arch-seam](engine-arch-seam.md)): one folder (`src/step5/`) plus one registry line (`src/arch/registry.zig`, `gate_rank = 5`, `guest = false`, `// arch:step5`), guarded by `tests/test_arch_drop.sh` (`step5` in `DROPPABLE`) and the AST lint suite (`memory-bill-arch-seam`, `bills-leaf-import` strict `bills_mlx`-free on `src/step5/`, and `arch-model-leaf-import` cross-arch isolation).

- **Format-level shared additions** (all arch-agnostic):
  - `arch_config.ExpertSource.split_bf16_banks` and `expert_store.Layout.bf16_split` for 3D separate BF16 banks (`model.layers.{L}.moe.{gate,up,down}_proj.weight`) across `src/expert_stream/{store,slabs,cache,txn,prefetch}.zig`.
  - Generic `ModelConfig` MoE bounds (`last_moe_layer_excl`, `moe_layer_count`) set by `parseFamily` so trailing dense layer `91` is skipped without naming Step-5 in shared code, and `PackLayout.router_suffix = "moe.gate.weight"`.
  - Post-SiLU clamped SwiGLU in `src/exl3/` (`POST_SILU_CLAMP_BIAS = 256`, `FC_I41 = 256 + L`, zero extra `.ct_*` functions; existing archs keep `limit >= 0` unchanged).
  - `| fromjson` Jinja filter in `src/template/builtins.zig`, `reasoningHeader` / `Family.step5_vl` effort routing in `src/effort.zig` & `src/chat.zig`, `.mtp` on shared `src/arch/spec_dispatch.zig` + `group_sched.Runtime`, and `packs.published = false` for unshipped archs.
- **Module Tree (`src/step5/` + `src/encoder/`)**:
  - **Host-tier (MLX-free):** `step5_config.zig`, `step5_census.zig`, `step5_chat.zig`, `step5_flags.zig`, `step5_bill.zig`, `step5_fixtures.zig`.
  - **Cooler Metal 4.0 Kernels (`metallib.zig`):** `step5_norm.zig`, `step5_rope.zig`, `step5_index.zig`, `step5_attn.zig`, `step5_route.zig`, `step5_kv.zig`, `step5_expert_mv.zig`, `step5_vision.zig`.
  - **Serving Runtime & D97 Static Bill:** `arch.zig`, `step5_model.zig`, `step5_forward.zig`, `step5_stq.zig`, `step5_embed.zig`, `step5_store.zig`, `step5_state.zig`, `step5_load.zig`, `step5_media.zig`, `step5_plan.zig` (`fixed_ring` & `probe_driver`), `step5_sample_plan.zig` (`sample_arena`), `step5_encode_plan.zig`, `step5_held.zig`, `step5_prefix.zig` (`prefix_controller`), `step5_sched.zig` (`group_sched.Runtime`), `step5_mtp.zig`, `step5_drafter.zig`, `step5_contract.zig`, `step5_late_test.zig`, `ubench.zig`, `arch_tests.zig`, `step5_oracle_test.zig`, `step5_mtp_test.zig`, `step5_prefix_test.zig`, `step5_plan_test.zig`.
  - **Calibration, Teacher, Memory-Bill & Encoder:** `step5_layer_major.zig` (single FP32 residual stream, `batch_cap = 128`, `mlp-in-LL.{bf16,f32}`, `route-LL.u16`, `route-w-LL.f32`, `trunk-LL.safetensors`, `trunk-head.safetensors`, default-on `head-in.f32`, `layer-major.json` resume), `step5_kld_capture.zig` (`arch.kld` hooks, `MLX_ENABLE_TF32=0`), `src/encoder/step5.zig`, `src/encoder/vision_affine.zig`, and `tests/test_step5_pack_recipe.sh`.

---

## 6. Known Gaps & Next Steps

- **No published STQ pack yet:** `packs.aliases` is empty and no full-scale STQ pack is hosted on Hugging Face. Once quantized and KLD-verified, pack aliases, tier table rows (`README.md`, `docs/usage.md`), and measured tok/s + KLD figures will be added.
- **No full-checkpoint tok/s or KLD numbers yet:** all current tests run against tiny BF16 (`STEP5_BF16_TINY*`) and tiny STQ (`STEP5_STQ_TINY`) fixtures.
- **Restore-point memory footprint on high-concurrency loads:** every seat eagerly reserves `point_slots = 7` fixed restore-point slots (`397 MiB` at `kv8`, `730 MiB` at BF16; tightened from `12` slots). The ledger bills this honestly in `RequestTerms.points`; lazy per-slot allocation is a future capacity optimization.
- **Shared Cooler contract sweeps:** Step-5 has its own prefix, MTP-3, grouped, and late-kernel tests; full Cooler contract fault/load sweep parity across all `cooler_*_test.zig` cells and live HTTP matrix runs against a real pack remain next steps.
