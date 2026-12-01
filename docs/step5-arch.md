# Step-5-Preview (BF16 + STQ) Architectural Analysis & Sushi v2.0 Blueprint

> Constraints: **Sushi Cooler only** (no MLX fallback / no legacy `Trunk`), **`pair_major` STQ tile order only**, and **Static Bill only** (`src/static_bill.zig`, `src/ledger.zig`, D97 `ArenaHost` / `NarrowArena` / `SampleArena` / `EncodeMedia`).

---

## 1. Upstream Checkpoint Inventory

- Verified files inspected from `stepfun-ai/Step-5-Preview-BF16`: `config.json`, `chat_template.jinja`, `inference/{model,kernel,vision_encoder,convert,generate,validate_vision,test_vision}.py`, `inference/README{,.zh}.md`, and safetensors headers of `model-00001.safetensors` (`16.30 GB`) and `model-00010.safetensors` (`54.21 GB`).
- **HF Remote Tree Totals**:
  - 24 main shards (`model-00001..00024.safetensors`): `1,199,690,207,296` B (`1117.30 GiB`)
  - Vision: `model-vit-00001.safetensors` (`3,962,113,720` B)
  - MTP-3: `model-mtp3-00001.safetensors` (`2.092 GiB`), `model-mtp3-full-00001.safetensors` (`4.686 GiB`) — **not loaded** by upstream `inference/convert.py` / `Step5Model`.
  - Not yet inspected in full: shards `00002..00009`, `00011..00024`, `model-vit-00001.safetensors`, `model-mtp3-*.safetensors`, `model.safetensors.index.json`, and `tokenizer*.json` (and note no `preprocessor_config.json` is listed in the upstream HF tree JSON).

---

## 2. Architecture Specification

### 2.1 Text Trunk (`model_type = "step5_vl"` / `text_config.model_type = "step5"`)
- **Core Dimensions**: `hidden_size = 4096`, `num_hidden_layers = 92`, `vocab_size = 128896`, `max_position_embeddings = 1048576`, `torch_dtype = "bfloat16"`, `norm_dtype = "float32"`, `fp32_residual_connection = true`.
- **FP32 Residual + Zero-Centered RMSNorm (`eps = 1e-5`)**:
  - Residual stream stays **FP32** across all 92 layers; narrowed to BF16 before every `input_layernorm`, `post_attention_layernorm`, and final `model.norm`.
  - `Step5RMSNorm` stores **`F32`** weights centered at `0.0`: `(x.float() * rsqrt(mean(x.float()^2) + eps) * (w.float() + 1.0)).to(bf16)`.
- **Attention Schedule (`3 sliding : 1 full`, GQA on all 92 layers)**:
  - `64` Q heads, `4` KV heads (GQA `16`), **`head_dim = 192`** (`q_size = 12288`, `kv_size = 768`). Fuses `q/k/v` to `[13824, 4096]`.
  - **Pre-`o_proj` Head Gate** (`use_head_wise_attn_gate = true`): `g_proj.weight` (`BF16 [64, 4096]`), `o_in = attn_out * sigmoid(g_proj(hidden_normed))`.
  - **QK-Norm + NeoX Partial RoPE**:
    - Per-head `Step5RMSNorm(192)` -> **BF16 barrier** -> NeoX half-split RoPE in FP32 with BF16-rounded `cos/sin` -> BF16.
    - **69 Sliding layers**: `sliding_window = 512`, `partial_rotary_factor = 1.0` (`rotary_dim = 192`), `rope_theta = 10000.0`, `SLIDING_PREFILL_CHUNK = 2048`.
    - **23 Full DSA layers** (`4i + 3`, `i = 0..22`): `partial_rotary_factor = 1/3` (`rotary_dim = 64`), `rope_theta = 10000000.0` (`llama3` scaling `factor = 1.0`).
- **DSA Sparse Attention (23 Full Layers)**:
  - Indexer: `proxy_dim = 256`, `sparse_indexer_num_heads = 16` (`4` indexer heads per KV group across `4` provider groups), `1` K head, `sparse_indexer_rope_dim = 32`, `topk = 512` regions, `region_block_size = 8`.
  - `sparse_indexer_q` (`4096->4096`): `Step5RMSNorm(256)` (`1 + w` F32) -> BF16 -> NeoX 32-dim RoPE -> BF16.
  - `sparse_indexer_k` (`4096->256`): **standard `LayerNorm` (`F32` `weight` + `bias`, NO `+1`)** -> BF16 -> NeoX 32-dim RoPE -> BF16.
  - `sparse_indexer_z` (`4096->256`): unnormalized; `sparse_indexer_w` (`F32 [16, 4096]`); `ssmax_s` (`F32 [64]`) per-head scalable softmax multiplier.
  - **CSA 8-Token Compression**: per-dim softmax across 8-row block of `z`, weighted sum of `k` -> `bf16` -> **`float8_e4m3fn`** `summary` (`< 8` tail kept in BF16 `pending_key`/`pending_z`).
  - **Scoring & Selection**: rounds `index_q` and `summary` through `e4m3fn -> bf16`; accumulates `sum_{h=0..3} max(q_{4g+h} · k_r, 0) * (w_{4g+h} * 0.5)` per KV group `g in 0..3`; selects **`4` independent** top-512 region lists (+ current region = `<= 513` regions = **`<= 4,104` tokens per KV group**).

### 2.2 MLP, MoE & MTP
- **4 Dense Layers (`0, 1, 2, 91`)**: `[13824, 4096]`, `clamped_swiglu` (`limit = 7.0`: `(silu(gate.float()).clamp(max=7.0) * up.float().clamp(-7.0, 7.0)).to(bf16)`).
- **88 MoE Layers (`3..90`)**:
  - Router: `moe.gate` (`BF16 [352, 4096]`), `moe.router_bias` (`F32 [352]`); `scores = sigmoid(logits.float())`; top-8 on `scores + bias`, normalized `top8_scores / (sum + 1e-20) * 3.0`.
  - Routed (`352`, `top_k = 8`): `[1536, 4096]` (`36.00 MiB`/expert BF16), `clamped_swiglu` limit `7.0`, slot-order FP32 accumulate -> BF16.
  - Shared (`1` per layer): `[1536, 4096]`, `clamped_swiglu` limit `7.0`, **ungated**, added in FP32.
- **MTP (`num_nextn_predict_layers = 3`)**: Excluded in `inference/` and Phase 1 (`no_mtp_head = true` / `skips_mtp_weights_when_off = true`); revisit once `model-mtp3-*.safetensors` headers are inspected.

### 2.3 Vision (`perception_encoder`) & Chat Template
- **Vision (`vision_model`, 667 BF16 tensors)**: `47` layers, `width = 1536`, `heads = 16` (`head_dim = 96`), `mlp = 8960`, `patch = 14`, `image_size = 728` (`52x52 = 2704`), `quick_gelu` (`x * sigmoid(1.702 * x)`), LayerScale `0.1`, 2D **interleaved** RoPE (`dim = 48`), no CLS token, no `ln_post`, two Conv2d `3x3 s=2 p=1` downsamplers (`1536 -> 3072 -> 6144`) + `vit_large_projector` (`6144 -> 4096`, no bias). Crops (`504x504` -> `81` tokens) placed before overview (`728x728` -> `169` tokens) at `<im_patch>` (`128001`).
- **Chat Template & Tokenizer**:
  - EOS: `[1, 2]` + tokenizer EOS `<|im_end|>`; `bos_token_id = 0`.
  - Tool calling already matches `Dialect.function_tag` (`src/tool_calls.zig:180`); thinking matches `<think>` (`src/think_tags.zig`).
  - **Required additions**: `| fromjson` filter in `src/template/builtins.zig` (for `chat_template.jinja:70`), verify `{%- generation %}`/`{%- endgeneration %}` handling, and add `step5` `reasoning_effort` routing (`low`/`medium`/`high`, default High) in `src/effort.zig` & `src/chat.zig`.

---

## 3. Weight Footprint, EXL3 Divisibility & KV Cache Math

### 3.1 Parameters & Bytes
- **Non-routed text trunk (`1,467` tensors)**: `13.824 B` params = **`25.753 GiB`** BF16/F32.
- **Routed experts (`88L × 352 = 30,976` experts, `264` tensors)**: `584.652 B` params = **`1089.000 GiB`** (`12.375 GiB`/L, `36.00 MiB`/expert).
- **Main text total (`92L`)**: `598.476 B` params = **`1114.753 GiB`** (`26.583 B` active/tok).
- **Vision + Projector (`667` tensors)**: `1.981 B` params = **`3.690 GiB`**.

### 3.2 EXL3 (`16/64/128`) & `H128` Divisibility
- **EXL3-ready (`% 128 == 0`)**: `hidden = 4096`, `vocab = 128896`, `q_proj` (`12288`), `k/v_proj` (`768`), `o_proj` (`12288 -> 4096`), `dense` (`13824`), `moe` & `share_expert` (`1536`), `sparse_indexer_{q,k,z}` (`4096`, `256`), and ViT linear projections (`1536`, `4608`, `8960`, `3072`, `6144`).
- **Keep BF16/F32**: `g_proj` (`[64, 4096]`), `moe.gate` (`[352, 4096]`), `sparse_indexer_w` (`F32 [16, 4096]`), `F32` norms/router biases/`ssmax_s`, and `vision.conv1` (`3*14*14 = 588`).

### 3.3 STQ `pair_major` Sizes (K6 Trunk `10.355 GiB` + ViT `3.690 GiB`)
| Config | Routed Size | Total Resident | Streamed (32 slots/L) | 128G / 256G / 512G Fit |
|---|---:|---:|---:|---|
| **BF16** | `1089.00 GiB` | `1118.44 GiB` | `~79.0 GiB` (16/L) / `~128.4 GiB` (32/L) | Streamed 16/L on 128G; 32/L on 192G/256G |
| **K1.75 (`n=28`)** | `120.08 GiB` | `134.13 GiB` | `~24.9 GiB` | Resident on 192G/256G; streamed on 64G/128G |
| **K2.25 (`n=36`)** | `154.12 GiB` | `168.16 GiB` | `~28.1 GiB` (`+~3.5G` arena = `~31.6G`) | Streamed **1M ctx** on 128G; resident on 256G |
| **K2.50 (`n=40`)** | `171.13 GiB` | `185.18 GiB` | `~29.6 GiB` | Resident **`~912K` (`kv8`) / `1M` (`kv4`)** on 256G |
| **K3.00 (`n=48`)** | `205.16 GiB` | `219.21 GiB` | `~54.9 GiB` (at 64/L) | Streamed 64/L **1M ctx** on 256G; resident on 512G |
| **K4.00 (`n=64`)** | `273.23 GiB` | `287.27 GiB` | — | Resident **1M ctx** BF16/kv8 on 512G |

### 3.4 KV Cache + DSA Summary Rates (`23` Global Layers + `69` SWA `512` Rings)
- Note `head_dim = 192` is exact `% 64 == 0` (`3` groups/head for `kv8`/`kv6`/`kv4`).
- **Per-token rate (`23` full layers + `736 B/tok` E4M3 `summary`)**:
  - BF16: `71,392 B/tok` raw -> **`75,854 B/tok`** D97 billed
  - `kv8`: `38,272 B/tok` raw -> **`40,664 B/tok`** D97 billed (`38.78 MiB` / 1k tok)
  - `kv6`: `29,440 B/tok` raw -> **`31,280 B/tok`** D97 billed
  - `kv4`: `20,608 B/tok` raw -> **`21,896 B/tok`** D97 billed (`20.88 MiB` / 1k tok)
- **Fixed per-slot**: `69` SWA rings (`512` tok) = `103.50 MiB` (BF16) / `56.06 MiB` (`kv8`) / `30.19 MiB` (`kv4`) + `23` pending `[8, 1, 256]` = `736 KiB`.

---

## 4. Cooler + `pair_major` + Static-Bill-Only Implementation Blueprint

1. **Module Tree (`src/step5/`)**: `arch.zig`, `step5_config.zig`, `step5_chat.zig`, `step5_flags.zig`, `step5_source.zig`, `step5_load.zig`, `step5_stq.zig`, `repack.zig`, `step5_norm.zig`, `step5_rope.zig`, `step5_index.zig`, `step5_attn.zig`, `step5_route.zig`, `step5_front.zig`, `step5_kv.zig`, `step5_store.zig`, `step5_state.zig`, `step5_prefix.zig`, `step5_sched.zig`, `step5_vision.zig`, `step5_media.zig`, `step5_encode_plan.zig`, `step5_model.zig`, `step5_forward.zig`, `step5_plan.zig`, `step5_sample_plan.zig`, `step5_bill.zig`, `step5_held.zig`, `step5_serving.zig`, `metallib.zig`, `arch_tests.zig` + `src/encoder/step5.zig`.
2. **Kernel Gaps to Implement**:
   - `head_dim = 192, v_dim = 192` SDPA prefill (`steel_attention{,_nax}.metal`, `sushi_attn_pd` in `src/attn_kernels.zig`) & decode (`sdpa_vector.metal` incl. `gqa=16`) + `(96, 96)` non-causal ViT SDPA. Check NAX register pressure (`WN=2` `dsplit` likely optimal at `BD=192, BV=192`).
   - `step5_idx_norm_rope` (RMSNorm `1+w` on Q + standard bias `LayerNorm` on K), `step5_csa_compress` (FP8 E4M3fn block-8 summary), `step5_idx_score_4grp` (FP8 E4M3fn activation round + 4-group top-512 radix select), `step5_sparse_sdpa` (`head_dim = 192` + `ssmax_s`).
   - Unlock `limit == 7` in `src/exl3/fold_clamped.zig:163` and `src/exl3/prefill_grid.zig:80` (Metal shader `CLAMP_LIMIT` parameter already supports any limit!).
   - `step5_qknorm_rope` (`1+w` RMSNorm + BF16 barrier + NeoX partial RoPE), `g_proj` head gate (`y * sigmoid(g)`), `QuickGelu` + `im2col_3x3_s2_p1` + `step5_vit_rope2d` (`traditional = true`).
3. **Top Verification Risks**:
   - Mixing up `1+w` RMSNorm vs DSA `k_norm` standard LayerNorm, or dropping FP32 residual / BF16 barriers.
   - Omitting FP8 E4M3fn rounding or collapsing the 4 independent per-KV-group top-512 masks in DSA.
   - Missing HF `preprocessor_config.json` (image mean/std/tiling thresholds) and uninspected `model-00024` remainder (`2.73 GB`) / `model-mtp3-*` until download finishes.
