# Engine: custom Metal kernels

The inventory, gating rules, parity bars, and Metal/NAX pitfalls for custom kernels across Sushi. On **Sushi Cooler** (`dsv41`, `qwen4` STQ/BF16 without `--drafter`, `hy4flash`, `step5`, and `mistral5`), custom kernels are registered in `src/tensor/metallib_shared.zig`, `src/tensor/metallib_exl3.zig` (backed by `metallib_exl3_{common,dense,moe,rg}.zig`), or `src/<arch>/metallib.zig`, resolved by name through `src/metallib_catalog.zig`, and precompiled at build time into `sushi.metallib` (`build/metallib.zig`). Runtime `mlx_fast_metal_kernel` source compilation applies only to legacy MLX-side paths (`glm5`, `mimo2`, and `1.x` opt-outs/gaps until MLX removal in Sushi 2.0) and `ubench`.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [engine-own-forward](engine-own-forward.md), [engine-exl3-experts](engine-exl3-experts.md), [engine-mlx-gotchas](engine-mlx-gotchas.md), [qwen4-qsa-long-context](qwen4-qsa-long-context.md), [engine-kv-cache](engine-kv-cache.md), [perf-baselines](perf-baselines.md).

## Decode & Fusion Rules

- **Fold small steps into small kernels, never into heavy input staging.** A dependent dispatch costs ~3.4–4.4 us, but work folded into a heavy kernel's input staging repeats in every threadgroup on its critical path. Conversely, move work repeated across every threadgroup into the small preceding finish kernel.
- **Independent work rides a longer launch as extra threadgroups.** Avoid extra dispatch boundaries for short independent ops; pair them with a carrier launch that outlasts the rider.
- **Keep reduction order when splitting work.** Mistral 5 router logits assign one expert per threadgroup and rows `sg`/`sg + 4` per SIMD group (`sushi_m5_gate_logits`, or fused bit-exact `sushi_m5_gate_logits_router` when `T * E <= counter_page_words - counter_words` — Flash `T <= 15`, Nano `T <= 62` — skipping the `[T, E]` DRAM roundtrip); splitting K across groups changes FP32 rounding and can reorder close experts. Singleton tiles with `K % 8 == 0` keep two alternating accumulators per lane.
- **Avoid single-thread-per-row kernels at decode.** Split each row over lanes in deterministic order (`hy4_index.scores` assigns 16 lanes per key, one per head, with lane 0 summing heads in order for bit-exact output).
- **Size single-threadgroup vocabulary walks by pass count.** A 1024-thread walk over ~129k vocab costs ~24–33 us/pass. `sampler_draw.zig` keeps three exact paths:
  - **Batched or small-vocab draws:** 3 walks (max, whole-nat bucket counts, <=1,024-id shortlist + in-group rank, ~115–121 us) with a 5-bit/round radix fallback on shortlist overflow.
  - **Single-row draws (`rows == 1`, `4096 <= vocab <= 8_388_608`):** fixed 5-kernel 64-threadgroup parallel `SD1_P1..P5` pipeline (`sushi_sd1_p1..p5`) with full Neumaier tie-prefix parity, compensated `(tot_s, tot_c)` handoff (`2 * sd1_g`) from `SD1_P4` to `SD1_P5`, `metal::precise::exp`, `1e-4f` `SD1_P3` pad, and exact `SD1_NUCLEUS_DESCENT` fallback.
  - **GPU Leviathan rejection sampling (`rejectionVerdict`):** 5-kernel parallel `REJ_P1..P5` pipeline (`sushi_rej_p1..p5`, `G = 16` TGs × `256` threads, `4096 <= vocab <= 2_097_152`, `REJ_CE2 = 1024u` TG buffer, Neumaier tie-prefix nucleus summation), with deferred fallback to single-kernel `sushi_sampler_reject`.
  - Hash-to-uniform precision: `(float(h >> 9) + 0.5) * 2^-23` stays strictly inside `(0, 1)` (the 24-bit form rounds to `1.0` at top hash, giving `+inf` Gumbel).
  - Sanitize non-finite logits once at read (`sushi_draw_val`: `+inf -> FLT_MAX`, `NaN -> -inf`) so `exp(v - max)` and nucleus mass stay finite.
- **Row-width generalization:** Kernels keyed on `batch * seq == 1` decline verify rows and batched slots; carry rows on the grid (`HC_FUSED_MAX_ROWS` / `GDN_FUSED_MAX_ROWS = 16`).
- **Qwen4 GDN & HC decode/verify:**
  - `gdn_decode.step` fuses prework + recurrence at `B = 1` (`S = 1` decode and `S = 2..9` capturing verify), followed by norm-gate. At `B = 1, S = 2` (separate projections), `sushi_gdn_verify_fold` folds norm-gate and rollback conv history into the recurrence; M1/M2 threadgroup limits fall back cleanly to the 2-dispatch path.
  - Carry per-step store rounding (`StT` and `GT` template/FC params; f32 state default, `--qwen-gdn 16` stores bf16). Every gate producer rounds `g` at `ModelConfig.gdnGateDtype()` (`f32` on Qwen, adding `a + dt_bias` in f32).
  - `qwen4` fused HC read groups verify rows (`HC_ROW_GROUP = 8`), caches configs by `(rows, inject, pending_write)` with row count specialized, and defers `hcWrite` into the next read.
  - Batched Qwen4 `S = 1` forwards submit residual + pending MLP every 4th layer (`SUSHI_DECODE_ASYNC_LADDER` overrides stride; skips ladder if a deferred host PLE leaf lacks token IDs).
- **Split-K loader simdgroups & GPU grants:** Small grids (`QSA` decode: 32 TGs) add staging-only loader simdgroups (only at decode widths). Because M1/M2 grant `sushi_attn_qsa256_qsplit` (`BK = 16`) 384 threads while 16 SGs ask 512, `attn_kernels.grantedNsgt` probes and halves loader SGs to what the GPU grants (`qwen4_qsa_attn.settleQsaAttnWidth` settles before `qwen4_plan.record`).
- **Two kernels in one launch (`exl3/fuse.zig`):** Runs part A's threadgroups then part B's in one launch with isolated inputs/outputs/helpers (exact standalone bytes). DeepSeek's shared expert rides the routed decode chain this way (5 launches/layer fewer; [engine-exl3-experts](engine-exl3-experts.md#dsv41-shared-fused)). At `M = 1`, the shared-expert gate dot also rides idle router simdgroups in MLX `dot_product` order (`E > 32`, `K % 8 == 0`, `K <= 16384`).
- **Judge decode kernels on the forward meter, not isolated microbenches:** Chained in-graph GEMV/matmul microbenches hide dispatch-gap and cache interactions; verify with `SUSHI_DECODE_FWD_UBENCH` and `process CPU` (all threads + Metal submit/completion queues).

## Trunk Linears & Dense Quantized Projections

- **`src/linear.zig` (`Linear`):** Weight kind (`dense`, `affine`, `fp8_block`, `trellis`) is bound once in `layer_weights.bindLayer` / `initTrunk` (`Trunk.qmatmul` does a single tag switch with zero per-call weight dtype queries). `Linear` borrows weight arrays; unbound calls fail with `LinearUnbound`. Per-model mutable state lives behind owned pointers (`TrunkCells`, affine param cell, `Geo`), never `@constCast` or module globals.
- **Trellis `linear.Geo`:** Shared per `(shape, rate)` across banks; caches launch geometry and pinned configs for multi-row bf16 activations (`trunk.matmulGeo`, `linear.linearSharedGeo`), cutting FFI metadata queries from 16–21 down to 3 per projection.
- **FAST8 (`src/fast8_dense.zig`) and FAST6-G1 (`src/fast6_dense.zig`, `src/fast6_g1_tables.zig`):** Registered in `src/tensor/metallib_shared.zig` and used by Mistral 5:
  - **FAST8:** Signed `int8` rows with FP16 scales per 64 or 128 columns. Wide W8A16 GEMV covers `BM_V = 1..8` (`NR in {1, 2, 4}` rows/SG, 0 B TG, 0 barriers); single-pass multi-row `sushi_fast8_greedy_rows` (`BM_V = 2..8`, `NR in {2, 4}`, pre-warmed by `warmFast8Pipelines`) matches `sushi_fast8_greedy` bit-for-bit; `rotate_a16` widens BF16/F16 FWHT loads/stores to 16B `uint4` (8B fallback); `linearF32Out` emits FP32 logits directly; `gatherDequantRows` (128-col groups) takes 1D `uint32` IDs and returns BF16 embeddings (each SG rescales + inverts one H128 block; OOB IDs return zero rows).
  - **FAST6-G1:** Packed `int32` rows + one FP32 scale per output channel; recover input width via `inDimFor` (row stride includes padded block metadata). GEMV splits K for `N <= 1024` (and `M <= 3` split-K through `N <= 4096` with FP32 dot). Single-pass `sushi_fast6_g1_greedy_multi` (`BM_V = 2..8`) serves 131k and 262k vocab greedy heads. NAX uses register tiles (`regnax16`/`regnax32` with `uint2` loads and `SPLITS = 4`) through 64 rows and TG tiles above; for BF16 `M = 2..8`, NAX uses native `8x8` SGs (`splits = 8`, TG LUT reusing the partial buffer `<= 7,168 B`) when `K >= 768`, `N > 1024`, `N % 8 == 0`.
  - Non-NAX `M >= 512` FP16 GEMM dequantizes up to 128 MiB of weights at a time, splitting `N` at 64-channel boundaries (Cooler writes tiles directly into output and warms both FP16/BF16 inputs).
  - Mistral 5 fuses H128 rotation + INT8 row quantization into residual read / MLP activation only on NAX at `M > 8` (widths through 16,896; 24,576-wide Flash activation uses standalone quant; non-NAX uses W6A16).
  - Mistral 5 PAIR1 uses exact FP32 SIMD decode through `decodeTokensG17(expert_hidden_dim)` on M5 (`<= 4096` -> `16` on Nano, `> 4096` -> `4` on Flash; up to `M = 24` off-NAX), switching to double-buffered INT8 NAX above; `W2` splits into 4 FP32 planes (`width >= 4096`, `<= 80` routed rows) or 2 (`width >= 256`, `<= 160` rows); multi-token NAX uses 1 SG through 512 routed rows and 2 `W2` planes (`width >= 256`).

## MoE Kernels (Affine & Dense BF16)

- **Affine MoE:** Fused gate+up makes `gatherQmv` the decode default (`useGatherQmvDecode`); down+reduce is one 8-lane dispatch with hoisted packs; 3-bit packs byte triples (`sushi_qpack`); prefill uses `_gather_sort`. Grouped-expert NAX tiles at verify widths measured slower and stay off.
- **Dense BF16 MoE (`src/expert_bf16_kernels.zig`, `src/trunk_moe.zig`, `src/moe_stream_compute.zig`):** All precompiled with `fc_int` in `src/tensor/metallib_shared.zig` (0 late Cooler pipelines):
  - Resident decode/verify (`rows = 1..16`, `silu` SwiGLU, zero-copy transposed `[E, in, out]` with `strides[1] == 1`) runs `residentMoeFused`:
    - `rows * topk < 40`: 2-dispatch direct path (`sushi_expert_bf16_res_gateup_swiglu` + `sushi_expert_bf16_down_reduce_reg`, 32-lane `vec<bfloat, 4>` loads, FP32 accumulators; `SSG` splits top-k at `rows <= 2`, zero-barrier `SSG = 1` at `rows >= 3`).
    - `rows * topk >= 40`: 4-dispatch GPU worklist (`sushi_expert_bf16_route_pack` sorts `M <= 512` pairs into <=4-token chunks → `res_gateup_grouped` → `res_down_grouped` → `weighted_sum`).
  - Streamed BF16 (`DOWN_KERNEL_MIN_ROWS = 1`): `downReduceStreamed` runs `sushi_expert_bf16_down_reduce_reg` directly on contiguous `[U, H, I]` slabs (`EXPERTS = 0` so normal and overflow union slabs share one PSO).
- EXL3/STQ expert kernels: [engine-exl3-experts](engine-exl3-experts.md).

## Prefill kernels

### Attention (`src/attn_kernels.zig`, `src/kernels/attn_pd_nax.metal`)

- **`sushi_attn_pd`:** Serves `(qk, v) = (256, 256)` and `(192, 128)` (`q_len >= 16`; band always fused). Every prefill site at a width listed in `prefillHeadDimFused` must dispatch it.
- **`sushi_attn_pd_nax` (192/128 on NAX):** 16 query rows/SG, `16x32x16` `matmul2d`, K/V read from device via 8-byte `SushiNax::load2` (rows must be 8-byte aligned), branch-free clamped tail loads, `ATTN_PD_NAX_DISPATCH_BUDGET` (4x chunk budget), and single-pass f16 `P` (11-bit precision; float `P` into relaxed matmul truncates to ~1e-3, while 2-pass `P` costs ~20%). Causal walks keys in lockstep with barriers; band walks per-SG with no barriers. Gate `attnPdNaxServes`: NAX + macOS 26.3 + one-tile causal/band probe vs f32 ref.
- **hd-256 on NAX:** Stock `steel_attention_dsplit` (`naxSdpaPreferred`, `force_fused` for causal `> 8` rows) serves hd-256 causal prefill (3.2x faster than a 256/256 `attn_pd_nax` register-heavy tile). MLX SDPA has a width wall at hd-256 (`q = 6..9` ride `splitCausalSdpa`; array masks ride `splitMaskedSdpa256`).
- **Off-NAX QSA (`src/qwen4/qwen4_qsa_select.zig`, `qwen4_qsa_gather.zig`):**
  - `sushi_qsa_score_simd` (`ARM = 0` decode/verify 4 SGs, `ARM = 1` prefill 8 SGs `simdgroup_float8x8` over 9.0 KiB transposed BF16 tile) replaces the 4-dispatch FP32 composed chain off-NAX (`0 B/tok` `score_bank`), leaving `sushi_qsa_score` untouched on NAX.
  - `sushi_qsa_idx_q_norm_rope` fuses QSA indexer Q slice + RMSNorm + transpose + partial RoPE + YaRN mscale into one pure-SIMD kernel (`HD in {128, 256}`, `RD in {32, 64, 128, 256}`).
  - `sushi_qsa_tile_union` + `sushi_attn_qsa256_tiled{,_packed}` (`q_len >= 4`, `gqa in 1..16`, `head_dim == 256`, `32 % ratio == 0`) fuse 4-way deduplicated block union and tiled `4q x gqa` gather attention off-NAX.
- **GDN prefill (`S >= 64`):** `GdnRoute` selects stock, blocked-seq (MiMo/GLM), or software-pipelined (`src/kernels/gdn_pipelined.metal`, 8 lanes/value row, 12-token prefetch, pure SIMD — default on `qwen4_exp`).
- **Multi-row BF16 router/gate verify (`src/mtp_dense_rows.zig`, `src/mtp_qmv.zig`):** `mtp_dense_router_rows` shares weight loads across up to 4 rows (bit-exact to 1-row `gemv` for `16 <= N < 4096`, `N % 16 == 0`, `K >= 128`, `K % 128 == 0`, `K < 16 * N`); `mtp_dense_gate_rows` generalizes `dot_product` to `K <= 16384`, `K % 8 == 0`.
- **Dilated depthwise conv1d (`src/tensor/stock.zig`, `stock_small_a.metal`):** Uses `depthwise_conv_1d_*` with `strides[3] = stride_t * dilation` instead of `implicit_gemm_conv_2d_*`.

### Zero-Copy INT8 NAX Prefill & Producer Fusion (`src/fp8_int8_nax.zig`, `src/affine_int8_nax.zig`)

Replaces BF16 weight materialization + GEMM (`fp8_block`) and stock `mlx_quantized_matmul` (`mxfp8`) on NAX GPUs (`int8 x int8 -> int32` `matmul2d(16, 64, 32)`, double-buffered `BK = 128` TG `int8_t`, `BM = 64` 4 SGs for `M < 128`, `BM = 128` 8 SGs for `M >= 128`, exponent-cancelled `half2` E4M3 LUT with FP32 fallback for `mcode < 0x30`, `#pragma clang loop unroll(disable)` on inner `mxfp8` loop):

- **Default routing bounds (`src/fp8_int8_nax.zig`):** `fp8_block` dense `M >= 129` (`fp8_block` BF16 tile owns `9..128` on MiMo), `fp8_block` sorted gather `total_rows >= 64` and `avg_rows >= 8`, `mxfp8` dense `M >= 64` with `K >= 1024`, `mxfp8` batched `M >= 512` with `K >= 1024`, `mxfp8` gather off by default (`mxfp8_gather_max_avg_rows = 0`). Bypassed under `reference_route`, `reference_numerics`, `teacher`, and `exact_matmul`.
- **Producer → `int8` activation fusion (`src/affine_int8_nax.zig`, `src/fp8_int8_nax.zig`, `src/qwen4/metallib.zig`, `src/glm5/glm5_kda_fused.zig`):** Eliminates intermediate BF16 activation buffers and standalone `quantizeRows` launches before INT8 NAX GEMMs (`Linear.sharedPreQuantPlan` / `Linear.applyPreQuant`):
  - `SwiGLU → int8` (`sushi_{affine,fp8}_swiglu_int8_quant`, optional `CLAMP` FC) for dense/shared/routed MoE `down_proj`.
  - `RMSNorm → int8` and `Add + RMSNorm → (sum, int8)` (single-pass register-resident for `K <= 4096`, multi-pass above).
  - GLM-5 KDA norm-gate → `int8` (`sushi_glm_kda_post_int8`, 1 SG per 128-dim head = 1 `GS=128` group).
  - Qwen4 prefill producers (`sushi_gdn_normgate_int8`, `sushi_qwen4_attn_gate_int8`, `sushi_qwen4_hc_mix_int8`, keyed via `int8_nax_flags` in `qwen4_plan.zig`).

### DeepSeek-V4.1 & Hy4-Flash Wide-Span Attention / Absorb

- **`dsv41_attn_fused` / `_fp4` / `dsv41_attn_nax` (`src/dsv41/dsv41_kernels.zig`):** 1 TG per `(query row, 16 heads)`, 8 SGs × 64 channels = 512, online f32 `exp2` softmax with sink, optional fused `Epilogue` (`attnEpilogueFits`: head width multiple of 256 — activation round, inverse tail RoPE, FP8/ue8m0 round-trip, `[og, L, H*D/og]` layout).
  - `_fp4` decodes picked FP4 rows directly into register fragments; when `L > 16` rows reuse picks `>= 4x`, `attnFusedPacked` dequantizes live rows once (`dsv41_dequant_comp_fp4`) and runs the bf16 kernel.
  - `dsv41_attn_nax` (gated by `attnNaxFits` + `arm_trial.run` `attnNaxTrial`) puts keys as scores' left operand so key fragments load once and reuse in `P * V`, splitting `P` into hi+lo bf16 parts (~16 bits; single bf16 is `2^-9`).
- **`hy4_attn` (`src/hy4flash/hy4_attn.zig`):**
  - NAX arm: 576-wide key (512 value + 64 rope), 8 value SGs + 1 rope SG, 32-key tiles. Splits f32 query into **3 bf16 parts** (2 parts drifted KLD; **never use an f16 part for an activation** — absorbed queries reach `|q| >= 32,752` and overflow onto the sink) and `P` into 2 bf16 parts. KV8 keys dequantize to bf16 once per layer/chunk (`hy4_latent.rangeBf16`).
  - Off-NAX SIMD arm (`sushi_hy4_attn_simd_{range,picks}`): `NSG = L / 32` (16 SGs at `L = 512`), `DT = 4`, `KT = 16`, rope folded into SGs `0..R/8-1`, exact IEEE f32 `simdgroup_float8x8`. **Apple M1 (`G13`) caveat:** `metal::simdgroup_barrier` does not fence `simdgroup_load` from TG memory on G13 — use `threadgroup_barrier(mem_flags::mem_threadgroup)`.
- **`hy4_absorb` (`src/hy4flash/hy4_absorb.zig`):** FP32 `simdgroup_float8x8` kernels (`sushi_hy4_absorb_q_sg`, `v_sg`, `v_sg_gated`, `v_sg_prepared_into` with double-buffered `BM=64, BN=128, BK=16` tile and 2-pass H128 epilogue); exact FP32 accumulation (3-part bf16 NAX absorb failed real-pack KLD and was reverted).
- **M1–M4 EXL3 specialization (`src/exl3/kernels_source_{f16,fused}.zig`, `src/exl3/policy.zig`):** `SMAT_RUN(MB_R)` hoisted-base GEMM, halved `acc[...][4]` + `half4` loads + 32-bit pointer offsets in decode funnels, and `SIMD_SCALAR_TUNED` (`tgrp = 4, kph = 2`, 128 cols/TG) for dense trunk scalar SIMD (`!nax and !smat`) lift M1 Max PSO `maxThreads` and decode throughput without touching M5 NAX paths.
- **DFly2 attention note:** On M5 Ultra, DFly2's 4.2 MB shared keys fit in SLC; custom direct-BF16/KV8 drafter attention kernels regressed vs stock `steel_gemm` and were not landed.

## Verify Lanes & Row-32 INT8 NAX

- **`vqmmLaneFor`:** Split-K `M = 2..7` / wide tile `N >= 100K` / NAX `m16` `M = 8..64` (`naxMinMForBits`: `M >= 7` for q8, `M >= 8` for packed q4/q6). Parity is vs fp32-dequant per width (`VerifyQmmParity`), never byte-identical to stock. Sub-4-bit weights stay outside it.
- **STQ row-32 INT8 NAX (`sushi_exl3_dense_row32_i8[_columns]`, `src/exl3/kernels_source_i8.zig`, `src/exl3/project_rows_i8.zig`, `src/exl3/project_rows.zig`):** `NAX_ROWS_MAX = 64`, single-launch `ROW32_I8_MAX = 32` (`ROWS_NAX_BF16_MAX = 16` kept trim). Routes `17..64`-row dense EXL3 projections (`17..32` across any group count, `33..64` for `groups == 1`) with `Mode.i8_row32 = true` (DeepSeek-V4.1 and Qwen3.8 Cooler joined decode/verify/`lm_head`, unless `exact_matmul = true`) through `prepareIndexedI8` (L2-resident `32 x idim` pre-quantized `(x, xs)`) + `sushi_exl3_dense_row32_i8` (8 SGs, `BN = 128`, `16x16x32` / `32x16x32` INT8 NAX `matmul2d`, 0 K-loop barriers, 8 KiB TG memory, fused `H128 * svh` epilogue at `NSPLIT == 1`, `Row32ScopeList` via `beginRow32Scope`/`endRow32Scope` slot caching). Exact-BF16 / non-INT8 calls fall back to `2x16` BF16 NAX or `ceil(rows / 8)` SIMD.

## The device profile

`src/device.zig` (module `sushi_device`) reads the GPU, RAM, GPU core count, and OS version once; every kernel gate reads `device.current()` and nothing else reads GPU arch, OS version, or the fallback switch (lint rule `device-probe`):

- **`Unit` & `unit_rows`:** `simd` (every Apple GPU) and `matrix_g17` (gen >= 17 desktop / >= 18 phone, macOS >= 26.2). `unit_rows` is the only place chip generations are named; generations past `newest_known` (17) inherit the newest row (`Profile.untested()`).
- **`Profile.chip` vs `Profile.units`:** `chip` is hardware capability; `units` drops units whose OS floor is unmet or withheld by `SUSHI_FORCE_GPU_FAMILY_FALLBACK=1`. `nax_gate.zig` reads `device.current()` (`verifyQmmNaxAvailable`, `naxSdpaPreferred`, `qsaNaxOsOk` requiring macOS 26.3 for cooperative input tensors, `naxStatus` for `--version`/Settings).
- **`ThreadLadder`:** Register-heavy kernels whose threadgroup width M1/M2 may cap below 1024 step down rung by rung (`sampler_draw.settle`, `sparse_select.probeTopk`, `hy4_index.probeTopk`, `hy4_hc.applyNarrow`). Settle ladders before recording plans; tests outside a load must settle them too. Probes expecting size refusal set `mlx.expected_refusal`.
- **Testing & rehearsals:** Override the active profile via `device.withProfile(p)` / `device.simdOnly()` / `device.forceMatrix(on)` (never set env vars in tests). Gate hardware-specific byte pins on `device.systemChip()`. Rehearse SIMD arms on M5 with `MLX_METAL_GPU_ARCH` (`tests/dsv41/test_g13_rehearsal.sh`), noting that `MLX_METAL_GPU_ARCH` does not emulate M1's real PSO `maxTotalThreadsPerThreadgroup` grants.

## NAX and Metal Pitfalls

- **Dynamic counts must not be compile-time template args:** Speculative joined totals vary per round, so `project_rows.dyn_rows` reads row count at runtime (2 pipelines: `<= 8` and cap); fixed plain-group row counts stay specialized because warmup covers every count.
- **Build-time vs legacy compile errors:** Cooler kernels compile at build time (`zig build sushi-metallib`) with full diagnostics. On legacy MLX paths, compile errors truncate at 400 chars and `exit(255)` at first eval — test snippets offline with `xcrun -sdk macosx metal -std=metal4.0 -c`. Zig `\\` strings omit trailing newlines, so join MSL snippets with `"\n"` so `#define`/`#pragma` does not swallow the next line.
- **Cooler vs legacy NAX probing:** On Cooler, `prepareGemmNax` proves the precompiled NAX GEMM on the engine's stream (`gemm_nax_worked` latches first success; subsequent failures return errors instead of silently falling back) and `arm_trial.run` fails the load on an engine-stream launch error. On legacy MLX paths, optional NAX arms probe once (`gemm_nax_failed`) and fall back on failure.
- **MPP cooperative-tensor rules:**
  - Use `metal::remove_addrspace_t<decltype(t)>`, never `decltype(t)` (macOS 27 MPP headers reject the `thread` qualifier).
  - Read cooperative layouts via `get_multidimensional_index`; strict f32 changes all three layouts and runs ~1.4x slower than two bf16 ops (emulated).
  - Cooperative-only `matmul2d` requires `M, N, K in {16, 32}` with at least one `32` (for fp16/bf16; INT8 NAX uses `16x64x32` / `16x16x32` / `32x16x32` with `int8` activations).
  - MSL forbids arrays of cooperative tensors (expand per-row macros, e.g. `sushi_qkv_mpp_rows` in `src/mimo2/mimo_forward.zig`), and `matmul2d::run` / `store` require lvalue tensors (bind `slice<...>(...)` first).
  - Never use a Metal type name (`half`) as a loop variable.
- **Register & threadgroup traps:**
  - `simdgroup_matrix` arrays indexed by a runtime loop bound spill registers (loop to a compile-time cap and predicate stores).
  - Per-row FMA loops over `> 4` rows spill on M5 SIMD multi-row kernels (split into `<= 4`-row passes over decoded weights).
  - M1/M2 cap `maxTotalThreadsPerThreadgroup` by GPR use (1024 up to 52 GPRs, down to 384 at 128); M3+ grant 1024.
  - `uint4` K/V staging loads require 16-byte aligned **base** addresses, not just strides (`attn256Base16Aligned`).
- **Device-wide last-arrival counters:** Metal does not guarantee forward progress across threadgroups spinning on each other. Use relaxed atomic partial stores + `atomic_thread_fence(mem_device, seq_cst, thread_scope_device)` before/after `atomic_fetch_add`, with the last threadgroup finishing ([counter page](engine-own-forward.md#metal-rules-the-engine-follows)). On dual-die M5 Ultra, keep each counter's threadgroups in one die half (e.g. even row grid in `hy4_hc`).

<a id="function-constant-design"></a>
## Function-Constant (`fc_int` / `fc_bool` / `fc_dtype`) Design Rules

New and refactored Cooler kernels default to Metal `[[function_constant]]` specialization instead of `.ct_int` / `.ct_bool` build-time sweeps ([sushi.metallib](engine-own-forward.md#sushi-metallib)):

- **Shallow leaf arms:** Dispatch rates/modes as shallow `if (N == ...)` / `if (MODE == ...)` leaf arms on FCs (`exl3_lane_fc`, `smat_group_fc`, `nax_wfrag_fc`, `FC_I46/47` rate bitfields) so PSO specialization constant-folds shifts/masks and eliminates dead arms.
- **Keep inner K-loop loads branch-free:** Replacing a 3-way lane-divergent `PAIR1` branch in `nax_wfrag_fc` with aligned `uint2 + uint` loads recovered ~2.1x NAX GEMM throughput; reuse existing sorted NAX prefill chains (`policy.routedNaxPrefillOn`) before adding new kernel families.
- **Unroll fixed-cap register loops for SROA:** Use a compile-time upper bound with `#pragma clang loop unroll(full)` + `if (i >= FC) break;` and hoist small lookup tables outside inner loops so Metal SROAs register arrays instead of spilling.
- **Never `break` across a `threadgroup_barrier`:** Predicate work per thread or exit outside the barriered region so every thread reaches every barrier.
- **Enforce static caps in Zig:** Every fixed static `threadgroup` or register cap replacing a `.ct_int` size must be bounds-checked (plus `>= 1` and alignment) in every Zig entry point and startup probe (`probeForms`).
- **Verify PSO occupancy and TG SRAM:** Keep static TG memory `<= 16 KiB` (or use small `.ct_int` capacity buckets like `CAP in {2, 4, 9}`), verify `maxTotalThreadsPerThreadgroup = 1024` on M3+/M5, and check real M1/M2 grants against each launch's threadgroup width.

## Proving, Reproducing & Timing Kernels

- **Parity:** Compare against an FP32/FP64 ground-truth oracle at **real model activation magnitudes** (never synthetic unit scale only, never kernel-vs-kernel), asserting finiteness before diffing. Include an FP32 floor when comparing against a composed chain (M1's true-FP32 matmul is stricter than M5's TF32).
- **Math modes:** Stock MLX units compile with `-fno-fast-math`; generated Cooler custom units compile with `-fmetal-math-mode=safe` to match MLX `fast::metal_kernel` transcendentals bit-for-bit (`swigluSigTable` sweeps all 16-bit inputs).
- **Reproducing MLX ops:** Match MLX's reduction tree and accumulator:
  - Non-last-axis mean sums in row order only for `R <= 8` (`col_reduce_small`).
  - M5 NAX f32 `matmul` is TF32-class (operands truncated to top 10 mantissa bits; `K = 4` sums `(p0 + p1) + (p2 + p3)` — gate TF32-matching fused arms with a load probe so true-f32 GPUs like M1 stay exact).
  - Virtual-lane mapping (`tid + r * TG`) reproduces MLX single-row `simd_sum` order across different threadgroup sizes (`hy4_hc`).
  - `mlx_fast_rope` rounds once from f32 cos/sin; composed RoPE rounds each bf16 step.
- **Timing discipline:** Interleave A/B arms in one process (separate boots drift 15%+); time decode kernels on dependent chains as well as independent launches; size probe/config caches for all A/B arms; attribute decode via `QWEN4_STANDIN` ablations under `SUSHI_DECODE_FWD_UBENCH` (shader profilers under-sample short kernels). Use `SUSHI_PREFILL_UBENCH=<iters>` (`_ROWS`, `_KV`, `_TEXT`, `_ARMS=0,1,0,1`) for prefill chunks and `sushi-ubench` for isolated microbenches. Take the GPU lock and restore QoS for every timing run ([AGENTS.md](../AGENTS.md#team-process)).
