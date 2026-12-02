# Step-5 (`step5_vl` / `step5`) Architecture & Sushi Implementation

Index: [CLAUDE.md](../CLAUDE.md#docs-index). Related: [pack-format](pack-format.md#step5-stq), [encoder](encoder.md#step5), [engine-arch-seam](engine-arch-seam.md), [engine-own-forward](engine-own-forward.md).

> Constraints: **Sushi Cooler only** (`cooler = .{ .opt_out = null }`, no MLX fallback), **`pair_major` STQ tile order only** (`trellis_pm`, pack-order `.trellis` refused), and **Static Bill only** (`src/static_bill.zig`, `src/ledger.zig`, D97 `ArenaHost` / `NarrowArena` / `SampleArena` / `EncodeMedia`).

---

## 1. Upstream Checkpoint Inventory

- Verified from `stepfun-ai/Step-5-Preview-BF16`: `config.json`, `chat_template.jinja`, `model.safetensors.index.json` (all **2,449** tensors, `1,208,684,168,984` B), `tokenizer.json` (pre-tokenizer byte-identical to `src/text/tokenizer_deepseek.zig`), `tokenizer_config.json`, `special_tokens_map.json`, `inference/{model,kernel,vision_encoder,convert,generate,validate_vision,test_vision}.py`, and completed shards `model-00001.safetensors` (`15.18 GiB`) and `model-00010.safetensors` (`50.49 GiB`).
- **Checkpoint Breakdown (2,449 tensors)**:
  - Non-routed main text trunk (`92` layers + globals, `1,467` tensors): `13.824 B` params = **`25.753 GiB`** BF16/F32.
  - Routed experts (`88` MoE layers `3..90` × `352` experts, `264` 3D `bf16_split` tensors): `584.652 B` params = **`1089.000 GiB`** (`12.375 GiB`/L, `36.00 MiB`/expert).
  - Vision + Projector (`47`-layer `perception_encoder` + 2 downsamplers + `vit_large_projector`, `667` BF16 tensors): `1.981 B` params = **`3.690 GiB`** BF16 (`1.908 GiB` affine-8 `g128`).
  - MTP-3 (`layers 92..94`, `51` tensors in `model-mtp3-full-00001.safetensors`): `4.686 GiB` BF16 (loaded when present and `--mtp` is enabled; gracefully skipped when absent or `--no-mtp` via `skips_mtp_weights_when_off = true`).

---

## 2. Architecture Specification

### 2.1 Text Trunk (`model_type = "step5_vl"` / `text_config.model_type = "step5"`)
- **Core Dimensions**: `hidden_size = 4096`, `num_hidden_layers = 92`, `vocab_size = 128896`, `max_position_embeddings = 1048576`, `torch_dtype = "bfloat16"`, `norm_dtype = "float32"`, `fp32_residual_connection = true`.
- **FP32 Residual + Zero-Centered RMSNorm (`eps = 1e-5`)**:
  - Residual stream stays **FP32** across all 92 layers; narrowed to BF16 before every `input_layernorm`, `post_attention_layernorm`, and final `model.norm`.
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
  - `sparse_indexer_z` (`4096->256`): unnormalized; `sparse_indexer_w` (`F32 [16, 4096]`); `ssmax_s` (`F32 [64]`) is all zeros in the checkpoint and **unused** by upstream deployed kernels (accepted by `step5_census` for checkpoint compatibility and skipped at load).
  - **CSA 8-Token Compression**: per-dim softmax across 8-row block of `z`, weighted sum of `k` -> `bf16` -> **`float8_e4m3fn`** `summary` (`< 8` tail kept in BF16 `pending_key`/`pending_z`).
  - **Scoring & Selection**: rounds `index_q` and `summary` through `e4m3fn -> bf16`; accumulates `sum_{h=0..3} max(q_{4g+h} · k_r, 0) * (w_{4g+h} * 0.5)` per KV group `g in 0..3`; selects **`4` independent** top-512 region lists (+ current region = `<= 513` regions = **`<= 4,104` tokens per KV group**). Multi-split GPU top-k handles up to 1M context without overflowing threadgroup memory.

### 2.2 MLP, MoE & MTP-3
- **4 Dense Layers (`0, 1, 2, 91`)**: `[13824, 4096]`, post-SiLU `clamped_swiglu` (`limit = 7.0`: `(silu(gate.float()).clamp(max=7.0) * up.float().clamp(-7.0, 7.0)).to(bf16)`).
- **88 MoE Layers (`3..90`)**:
  - Router: `moe.gate` (`BF16 [352, 4096]`), `moe.router_bias` (`F32 [352]`); `scores = sigmoid(logits.float())`; top-8 on `scores + bias`, normalized `top8_scores / (sum + 1e-20) * 3.0`.
  - Routed (`352`, `top_k = 8`): `[1536, 4096]` (`36.00 MiB`/expert BF16), post-SiLU `clamped_swiglu` limit `7.0` (`POST_SILU_CLAMP_BIAS = 256`, `FC_I41 = 256 + L` in `sushi_exl3`), slot-order FP32 accumulate -> BF16.
  - Shared (`1` per layer): `[1536, 4096]`, post-SiLU `clamped_swiglu` limit `7.0`, **ungated**, added in FP32.
- **MTP-3 (`num_nextn_predict_layers = 3`, checkpoint layers `92..94`)**:
  - Implemented end-to-end in `src/step5/step5_mtp.zig` and `src/step5/step5_drafter.zig` on the shared `drafter_round.Rounds` loop (`head_kind = .mtp`, `max_verify_rows = 4`) and grouped speculative scheduler (`group_sched.Runtime`).
  - Matches vLLM `vllm/models/step5/nvidia/mtp.py`: backbone emits un-normed FP32 residual `h_target` before `model.norm`; each layer `k` applies `enorm` (`1+w` RMSNorm) to `embed_tokens(tok)` and `hnorm` (`1+w` RMSNorm) to `prev_hidden`, concatenates `[2*H]` BF16, projects via `eh_proj` to FP32 residual, runs a sliding-window dense `step5_forward.Layer` (`window = 512`) on per-request `MtpRequestState` (BF16 / `kv8` / `kv6` / `kv4` with pre-allocated rollback marks), and projects `shared_head_norm` -> `shared_head_out` (or tied `lm_head`).
  - Checkpoints without MTP weights load cleanly with `drafter == null` (`keep_hidden = false`, zero overhead).

### 2.3 Vision (`perception_encoder`) & Chat Template
- **Vision (`vision_model`, 667 BF16 tensors)**: `47` layers, `width = 1536`, `heads = 16` (`head_dim = 96`), `mlp = 8960`, `patch = 14`, `image_size = 728` (`52x52 = 2704`), `quick_gelu` (`x * sigmoid(1.702 * x)`), LayerScale `0.1`, 2D **interleaved** RoPE (`dim = 48`), no CLS token, no `ln_post`, two Conv2d `3x3 s=2 p=1` downsamplers (`1536 -> 3072 -> 6144`) + `vit_large_projector` (`6144 -> 4096`, no bias). Crops (`504x504` -> `81` tokens) placed before overview (`728x728` -> `169` tokens) at `<im_patch>` (`128001`).
- **Chat Template & Tokenizer**:
  - EOS: `[1, 2]` + tokenizer EOS `<|im_end|>`; `bos_token_id = 0`.
  - Tool calling uses `Dialect.function_tag` (`src/tool_syntax.zig`); thinking uses `<think>` (`src/think_tags.zig`).
  - `| fromjson` filter in `src/template/builtins.zig`, `step5_vl` `reasoning_effort` routing (`low`/`medium`/`high`, default High) in `src/effort.zig` & `src/chat.zig`, and `tokenizer_deepseek.zig` pre-tokenizer.

---

## 3. Weight Footprint, STQ Trunk Policy & KV Cache Math

### 3.1 Parameters & Bytes
- **Non-routed text trunk (`1,467` tensors)**: `13.824 B` params = **`25.753 GiB`** BF16/F32.
- **Routed experts (`88L × 352 = 30,976` experts, `264` tensors)**: `584.652 B` params = **`1089.000 GiB`** (`12.375 GiB`/L, `36.00 MiB`/expert).
- **Main text total (`92L`)**: `598.476 B` params = **`1114.753 GiB`** (`26.583 B` active/tok).
- **Vision + Projector (`667` tensors)**: `1.981 B` params = **`3.690 GiB`** BF16 (`1.908 GiB` affine-8 `g128`).
- **MTP-3 (`51` tensors)**: **`4.686 GiB`** BF16 (optional).

### 3.2 STQ Trunk Policy & `H128` Divisibility
- **STQ `SPEC1` at `--trunk-k` (`K5` or `K6`, default K6)**: large trunk linears `self_attn.{q,o}_proj` (`12288×4096`), dense `mlp.{gate,up,down}_proj` (`13824×4096`), and MoE `share_expert.{gate,up,down}_proj` (`1536×4096`).
- **STQ `SPEC1` at `K6`** *(always K6 even under `--trunk-k 5`, with `trunk_quant.k` stamped to the ceiling `6`)*: `lm_head` and `model.embed_tokens` (`128896×4096`).
- **Kept BF16 / F32**: `self_attn.{k,v}_proj` (`768×4096`), all DSA `sparse_indexer_*` (`q`, `k`, `z` BF16; `w`, `q_norm`, `k_norm` F32), `self_attn.g_proj` (`64×4096`), `moe.gate` (`352×4096`), `moe.router_bias` (F32), `ssmax_s` (unused), and all norms (F32).
- **Vision (`vision-affine8`)**: all 191 affine-eligible matrices (47×4 resblock linears, 2 3×3 downsamplers flattened `[out, C*9]`, and `vit_large_projector`) quantize cleanly at `group_size = 128` (`0` matrices kept BF16; `conv1`, positional embedding, biases, norms, and LayerScale gammas stay BF16) — **`1.908 GiB`** vs `3.690 GiB` BF16.

### 3.3 STQ `pair_major` Sizes (Default Policy: `q/o/share/dense mlp` K5/K6, `lm_head`/`embed` K6, `k/v` + indexers BF16, Vision Affine-8 `1.908 GiB`)
| Config | Routed Size | Trunk + Head/Emb + ViT8 | Total Resident | Active Weights Read (`T=1`) | 128G / 256G / 512G Fit |
|---|---:|---:|---:|---:|---|
| **BF16** (ViT BF16) | `1089.00 GiB` | `29.44 GiB` | `1118.44 GiB` | `~49.5 GB` | Streamed 16/L on 128G; 32/L on 256G |
| **K5 trunk + 2.60 bpw** | `177.94 GiB` | `11.58 GiB` | **`189.52 GiB`** | `14.34 GB` (`+0.21 GB` kv8 @ 4k) | Streamed on 128G; **resident 1M (`kv8`) on 256G** |
| **K6 trunk + 2.70 bpw** | `184.74 GiB` | `12.94 GiB` | **`197.68 GiB`** | `15.95 GB` (`+0.21 GB` kv8 @ 4k) | Streamed on 128G; **resident ~800k (`kv8`) / 1M (`kv6`) on 256G** |
| **K6 trunk + K3.00 (`n=48`)** | `205.16 GiB` | `12.94 GiB` | `218.10 GiB` | `16.45 GB` | Streamed 64/L on 256G; resident on 512G |
| **K6 trunk + K4.00 (`n=64`)** | `273.23 GiB` | `12.94 GiB` | `286.17 GiB` | `18.12 GB` | Resident **1M ctx** BF16/kv8 on 512G |

### 3.4 KV Cache + DSA Summary Rates (`23` Global Layers + `69` SWA `512` Rings)
- Note `head_dim = 192` is exact `% 64 == 0` (`3` groups/head for `kv8`/`kv6`/`kv4`).
- **Per-token rate (`23` full layers + `736 B/tok` E4M3 `summary`)**:
  - BF16: `71,392 B/tok` raw -> **`75,854 B/tok`** D97 billed
  - `kv8`: `38,272 B/tok` raw -> **`40,664 B/tok`** D97 billed (`38.78 MiB` / 1k tok)
  - `kv6`: `29,440 B/tok` raw -> **`31,280 B/tok`** D97 billed
  - `kv4`: `20,608 B/tok` raw -> **`21,896 B/tok`** D97 billed (`20.88 MiB` / 1k tok)
- **Fixed per-slot**: `69` SWA rings (`512` tok) = `103.50 MiB` (BF16) / `56.06 MiB` (`kv8`) / `30.19 MiB` (`kv4`) + `23` pending `[8, 1, 256]` = `736 KiB`.
- **MTP-3 fixed per-slot (`drafterStateBytes` + `drafterHandoverBytes`)**: `3` SWA `512` rings + `3` rollback mark rings + tail/verify hidden fixed buffers.

---

## 4. Landed Cooler + `pair_major` + Static-Bill Implementation

1. **Module Tree (`src/step5/` + `src/encoder/`)**:
   - **Host-tier (MLX-free)**: `step5_config.zig`, `step5_census.zig`, `step5_chat.zig`, `step5_flags.zig`, `step5_bill.zig`, `step5_fixtures.zig`.
   - **Cooler Metal 4.0 Kernels (`metallib.zig`)**: `step5_norm.zig`, `step5_rope.zig`, `step5_index.zig`, `step5_attn.zig`, `step5_route.zig`, `step5_kv.zig`, `step5_expert_mv.zig`, `step5_vision.zig` + stock SDPA `(192,192)` & `(96,96)` in `src/tensor/metallib/` + post-SiLU clamped SwiGLU (`POST_SILU_CLAMP_BIAS = 256`, `FC_I41 = 256 + L`, zero extra `.ct_*` functions) in `src/exl3/`.
   - **Serving Runtime, Track 1–5 Platform Spines & D97 Static Bill**: `arch.zig`, `step5_model.zig`, `step5_forward.zig`, `step5_stq.zig`, `step5_embed.zig`, `step5_store.zig`, `step5_state.zig`, `step5_load.zig`, `step5_media.zig`, `step5_plan.zig` (using `fixed_ring` & `probe_driver`), `step5_sample_plan.zig` (using `sample_arena`), `step5_encode_plan.zig`, `step5_held.zig`, `step5_prefix.zig` (using `arch/prefix_controller`), `step5_sched.zig` (using `arch/cooler.sampleJoinedRows`, `arch/sched.joinedCoolerRows`, `group_sched.Runtime`), `step5_mtp.zig`, `step5_drafter.zig`, `step5_contract.zig`, `step5_late_test.zig`, `ubench.zig`, `arch_tests.zig`, `step5_oracle_test.zig`, `step5_mtp_test.zig`.
   - **Calibration, Teacher, Memory-Bill & Encoder**: `step5_layer_major.zig` (single FP32 residual stream, `batch_cap = 128`, `mlp-in-LL.{bf16,f32}`, `route-LL.u16`, `route-w-LL.f32`, `trunk-LL.safetensors`, `trunk-head.safetensors`, `layer-major.json` resume), `step5_kld_capture.zig` (`arch.kld` hooks, `MLX_ENABLE_TF32=0` enforcement), `sushi memory-bill` (`src/memory_bill.zig`), `src/encoder/step5.zig`, `src/encoder/vision_affine.zig`, and `tests/test_step5_pack_recipe.sh`.
2. **Shared Engine Prerequisites**:
   - `arch_config.ExpertSource.split_bf16_banks` & `expert_store.Layout.bf16_split` for 3D separate BF16 banks (`model.layers.{L}.moe.{gate,up,down}_proj.weight`) across the acyclic `src/expert_stream/{store,slabs,cache,txn,prefetch}.zig` leaves, plus `last_moe_layer_excl` for trailing dense layer `91`.
   - `| fromjson` Jinja filter in `src/template/builtins.zig`, `Family.step5_vl` effort routing in `src/effort.zig` / `src/chat.zig`, and `.mtp` support in `src/arch/drafter_rounds.zig`.
