# `sushi.metallib` Audit & Trim Record

> **Status: Completed (Phases 1–7 landed; Track 4 Metallib Hygiene added on top of `0cd2b69d`).** Phases 1–3 landed in `fd057a97`, Phases 4–6 landed in `58d07c04`, post-Phase-6 affine function-constant folding landed in `1eda681a`, and Phase 7 (Track 4 Metallib Hygiene) trimmed `sushi.metallib` from **55,714,950 B (53.13 MiB, 2,930 funcs, 54 units)** at `0cd2b69d` down to **50,197,936 B (47.87 MiB, 2,855 funcs, 39 units)** (`-5.26 MiB / -9.90%`, `-75` funcs, `-15` compilation units). `build.zig:addSushiMetallib` now compiles **39 units**: **17** lean stock MLX units in `src/tensor/metallib/*.metal`, **1** whole-file MLX unit (`fence`, which uses `#pragma METAL internals : enable`), and **21** generated units from `gen-metallib` (18 shared/EXL3/NAX/`ops` shards plus 3 per-arch `arch_{dsv41,hy4flash,qwen4}_simd` units).

Quantitative audit of `zig-out/lib/sushi.metallib` (measured at commit `8643088f`: **92,276,557 B / 88.00 MiB**, **5,362** Metal functions across **54** compilation units; **92,844,301 B / 88.54 MiB** at the pre-Phase-1 baseline before `fd057a97`) and the completed phased implementation that removed **27.05 MiB (30.6%)** of dead, mathematically unreachable, and unused-in-production GPU bitcode in Phases 1–6 (before post-Phase-6 affine FC folding) without dropping any supported model format or benchmark seam.

## Policy & Constraints

All completed work packages followed these rules:

- **Keep full model-format coverage:** keep all affine bit-widths (`2, 3, 4, 5, 6, 8`-bit), `mxfp4`, and `mxfp8` in both `bfloat16` and `float16`.
- **Keep `mxfp8` `batch_1`:** used in production by DeepSeek-V4.1's grouped `wo_a` projection (`src/dsv41/dsv41_model.zig:3113`, `[8, N, K]` batched weight).
- **Keep `float32` `quantize` / `dequantize`:** small (~0.1 MiB) and used by KV cache, verification, and calibration paths.
- **Keep active bench/reference kernels:** keep `sushi_exl3_k4_gemm_nax_ref_*` (`src/exl3_ubench/ubench.zig`, `src/model_load/warmup.zig`) and `dsv41_ubench_*` (`src/dsv41/ubench.zig`). Unreachable `exl3_rg_simd` `g4`/`g8`/`g16` variants (never emitted by production `rate_groups.zig:groupFor`, while `sushi-ubench` runs on legacy MLX and only routes `--opt group=` to `fz_*`) were trimmed in Phase 7.
- **Update synthetic unit tests instead of shipping dead kernels:** replace unused `float32` quantized matmul / `gather_qmm` test cases with `float16` + explicit refusal tests, and replace test-only kernels/tables with real shipping equivalents where practical.

---

## Baseline Breakdown (`8643088f`, `sushi.metallib`, 88.00 MiB)

- **AIR bitcode:** 91,109,168 B (**86.89 MiB**) across **5,362** functions (0 unmapped)
- **MTLB headers / function table / metadata:** 1,167,389 B (**1.11 MiB**)
- **54 baseline compilation units** (`build.zig:addSushiMetallib` at `8643088f`; now **53 units** post-Phases 1–6: **24** lean stock, **25** generated, and **4** whole-file MLX units):
  - 19 lean stock MLX units (`src/tensor/metallib/*.metal`): **3,535 funcs, 53.68 MiB (61.8%)**
  - 25 generated Sushi units (`gen-metallib`): **1,703 funcs, 32.44 MiB (37.3%)**
  - 10 whole-file MLX units (`lib/mlx-src/mlx/backend/metal/kernels/*.metal`): **124 funcs, 0.71 MiB (0.8%)**

| Category | Logical Unit (Shards) | Funcs | Bitcode MiB | % Bitcode |
|---|---|---:|---:|---:|
| `stock_lean` | `quantized_nax` | 648 | 20.054 | 23.08% |
| `stock_lean` | `quantized` | 1,458 | 14.123 | 16.25% |
| `generated` | `exl3_rg_simd` (6 shards) | 28 | 7.252 | 8.35% |
| `generated` | `exl3_rows_nax` (3 shards) | 143 | 5.490 | 6.32% |
| `stock_lean` | `steel_gemm_fused_nax` | 60 | 4.320 | 4.97% |
| `generated` | `exl3_fz_nax` (5 shards) | 20 | 3.268 | 3.76% |
| `generated` | `shared_simd` | 375 | 3.027 | 3.48% |
| `generated` | `arch_hy4flash_simd` | 300 | 2.735 | 3.15% |
| `generated` | `exl3_fz_simd` (3 shards) | 24 | 2.423 | 2.79% |
| `stock_lean` | `steel_gemm_splitk_nax` | 48 | 2.379 | 2.74% |
| `stock_lean` | `steel_gemm_splitk` | 195 | 2.316 | 2.66% |
| `stock_lean` | `fp_quantized_nax` | 72 | 2.195 | 2.53% |
| `generated` | `nax_small` (shared + exl3_gemm + arch NAX) | 87 | 2.032 | 2.34% |
| `generated` | `exl3_simd` | 179 | 1.611 | 1.85% |
| `stock_lean` | `fp_quantized` | 174 | 1.528 | 1.76% |
| `generated` | `arch_dsv41_simd` | 159 | 1.483 | 1.71% |
| `stock_lean` | `sort` | 225 | 1.355 | 1.56% |
| `stock_lean` | `steel_gemm_fused` | 48 | 1.191 | 1.37% |
| `generated` | `ops_all` | 221 | 1.140 | 1.31% |
| `generated` | `exl3_rows_simd` | 92 | 1.095 | 1.26% |
| `stock_lean` | `gemv` | 128 | 1.023 | 1.18% |
| `stock_lean` | `steel_gemm_gather` | 48 | 0.983 | 1.13% |
| `generated` | `arch_qwen4_simd` | 75 | 0.883 | 1.02% |
| `stock_lean` | `binary` | 161 | 0.581 | 0.67% |
| `stock_lean` | `sdpa_vector` | 48 | 0.416 | 0.48% |
| `stock_lean` | `scan` | 72 | 0.387 | 0.45% |
| `stock_lean` | `unary` | 90 | 0.310 | 0.36% |
| `stock_lean` | `reduce` | 48 | 0.277 | 0.32% |
| `mlx_whole` | `conv` | 36 | 0.185 | 0.21% |
| `stock_lean` | `steel_attention_nax` | 6 | 0.170 | 0.20% |
| `mlx_whole` | `arg_reduce` | 24 | 0.146 | 0.17% |
| `mlx_whole` | `rope` | 18 | 0.115 | 0.13% |
| `mlx_whole` | `layer_norm` | 12 | 0.082 | 0.09% |
| `mlx_whole` | `rms_norm` | 12 | 0.078 | 0.09% |
| `mlx_whole` | `softmax` | 10 | 0.052 | 0.06% |
| `stock_lean` | `steel_attention` | 3 | 0.044 | 0.05% |
| `mlx_whole` | `logsumexp` | 6 | 0.030 | 0.03% |
| `stock_lean` | `steel_conv` | 3 | 0.027 | 0.03% |
| `mlx_whole` | `dot` | 3 | 0.014 | 0.02% |
| `mlx_whole` | `random` | 2 | 0.009 | 0.01% |
| `mlx_whole` | `gather_mm_offsets` | 1 | 0.003 | 0.00% |

---

## Phased Work Packages (Landed)

### Phase 1 — Strictly Dead / Zero-Caller or Mathematically Unreachable (**118 funcs, ~0.92 MiB; 133 funcs / 1.23 MiB including Phase 4's 15 dead `steel_gemm_gather` tiles, zero risk**)

These kernels had zero callers anywhere in `src/` (not even unit tests, except the metallib completeness test) or were mathematically unreachable from their dispatchers:

1. **Unreachable `steel_gemm_fused` tile combos (15/48 funcs, 381.0 KiB)**
   - `src/tensor/matmul.zig:gemmTile` (L902) can never return:
     - `bm64_bn32_bk32_wm2_wn2` for `float16`/`bfloat16` with `nn`, `tn`, `tt` (6 funcs)
     - `bm32_bn64_bk16_wm1_wn2` for `float16`/`bfloat16` with `nt` (2 funcs)
     - `bm64_bn64_bk16_wm1_wn2` for `float32` with `nn`, `nt`, `tn`, `tt` (4 funcs)
     - `bm32_bn64_bk16_wm1_wn2` for `float32` with `nn`, `tn`, `tt` (3 funcs)
   - **Landed:** Replaced the full 4×4×3 Cartesian macro expansion in `src/tensor/metallib/steel_gemm_fused.metal` with only the 33 reachable `(dtype, transpose, tile)` instantiations.
2. **Whole-file MLX units → lean wrappers (64 funcs, ~391.0 KiB)**
   - Replaced 6 of the 10 whole-file MLX units from `lib/mlx-src/mlx/backend/metal/kernels/*.metal` with lean wrappers in `src/tensor/metallib/` (leaving 4 `mlx_whole_files` in `build.zig`):
     - `conv.metal` → kept only `depthwise_conv_1d_{float32,float16,bfloat16}` (3/36 funcs; drops 33 funcs / **177.2 KiB**: `naive_unfold*`, `winograd_conv_2d*`, `depthwise_conv_2d*`, `*_large`; `src/tensor/stock.zig:378` refuses `> maxInt(i32)`).
     - `arg_reduce.metal` → dropped all 12 `argmin_*` (**74.5 KiB**; `src/tensor/reduce.zig:361-371` only calls `argmax_*`).
     - `rms_norm.metal` & `layer_norm.metal` → dropped all 12 backward-pass `vjp_rms*` and `vjp_layer_norm*` (**92.9 KiB**; inference-only engine).
     - `rope.metal` → dropped all 6 `rope_*_large_*` (**41.4 KiB**; `src/tensor/stock.zig:391-450` refuses `> maxInt(i32)` and never formats `"large_"`).
     - `random.metal` → dropped `rbits` (**5.0 KiB**; `src/tensor/random.zig` only calls `rbitsc`).
   - *(Note: upstream `conv.metal`, `arg_reduce.metal`, `rms_norm.metal`, `layer_norm.metal`, `rope.metal`, and `random.metal` have no separate `.h` headers. `arg_reduce`, `rms_norm`, `layer_norm`, and `rope` suppress `instantiate_kernel` before `#include`ing upstream `.metal` and instantiate only the kept kernels; `conv` and `random` adapt only the kept MIT-licensed kernel bodies.)*
3. **`sort.metal`: unused `searchsorted_*` (17/18 funcs, 65.4 KiB)**
   - `src/tensor/sort.zig:186` (`searchSorted`) has only one caller in the repo: `src/tensor/random.zig:212` (`float32`, `right = true`).
   - **Landed:** Kept only `searchsorted_float32_right` in `src/tensor/metallib/sort.metal` (dropping 9 `*_left` + 8 non-`float32` `*_right`), and refused other dtypes or `right == false` in `sort.searchSorted`.
4. **`unary.metal`: duplicate float `Abs` & `Floor` (12/90 funcs, 41.8 KiB)**
   - `src/tensor/route.zig` sends all float `.abs`/`.floor` to `ops_all` (`UnSameOp.abs`, `UnSameOp.floor`) and only non-float to `stock.unaryOf`.
   - **Landed:** Switched `Abs` and `Floor` in `src/tensor/metallib/unary.metal` from `instantiate_sushi_unary_all` to non-float dtypes only.
5. **`gemv.metal`: unreachable `nv2_kl16` (4/128 funcs, 37.9 KiB)**
   - In `src/tensor/matmul.zig:608-686` (`gemvWide` / `gemvTile`), `vecs == 2` only occurs at `m == 2`, where `passes == 1`, forcing `lanes == 32` (and `src/tensor/gather_mm.zig` now has 138 lines and refuses `m > 1` at `L30`).
   - **Landed:** Dropped `gemv_wide{,_gather}_{float16,bfloat16}_nv2_kl16` in `src/tensor/metallib/gemv.metal`.
6. **`fp_quantized.metal`: `nvfp4_dequantize_*` (6/174 funcs, 23.3 KiB)**
   - `nvfp4` is rejected by `src/model_discovery.zig:1921` and `src/tensor/route.zig:1618,1667,1838` (and `mlx_dequantize` drops `.nvfp4` from `stock.QuantMode`).
   - **Landed:** Removed `nvfp4_dequantize_*` instantiations from `src/tensor/metallib/fp_quantized.metal` and dropped `.nvfp4` from `stock.QuantMode`.

*(The 15 unreachable `steel_gemm_gather` tiles — 314.6 KiB — were also strictly dead and were removed in Phase 4 when the whole `steel_gemm_gather` unit was dropped.)*

---

### Phase 2 — Drop `float32` Quantized Matmul / QMV / Gather-QMM (**744 funcs, 12.34 MiB**)

Largest single win, zero production impact:

- **Breakdown:**
  - `src/tensor/metallib/quantized_nax.metal`: 216 `float` funcs (**6.56 MiB**)
  - `src/tensor/metallib/quantized.metal`: 450 `float` funcs (**4.55 MiB**)
  - `src/tensor/metallib/fp_quantized_nax.metal`: 24 `float` funcs (**0.72 MiB**)
  - `src/tensor/metallib/fp_quantized.metal`: 54 `float` funcs (**0.50 MiB**)
  - *(Kept `float` `quantize` and `dequantize` kernels in `quantized.metal` and `fp_quantized.metal`.)*
- **Landed dispatcher and test updates:**
  - Production serving uses `.bfloat16`/`.float16` activations exclusively, while `src/hy4flash/hy4_vision.zig:542-543` calls `mlx_quantized_matmul` with `.float32` activations when `fwd.products == .f32` (used by `src/hy4flash/hy4_vision_test.zig:449` in `test-hy4-core` on Sushi Cooler, plus mixed-dtype float promotion in `src/tensor/route.zig`).
  - In `src/tensor/quantized.zig`:
    - `quantizedMatmul` serves `.float32` by dequantizing the weight to `.float32` (`stock.dequantize`) and delegating to dense `float32` `matmul.matmul` (zero metallib cost, zero production overhead, preserves `hy4_vision` f32 oracle tests and mixed-dtype promotion).
    - `gatherQmm` refuses `.float32` via `core.refusing(..., error.TensorDtype)` (zero callers outside synthetic `route.zig` tests).
  - Updated `src/tensor/route.zig` (`expectMx` / `expectGather` `.float16`/`.bfloat16` exact-byte parity + `.float32` `quantized_matmul` numerical parity + `expectRefused` for `.float32` `mlx_gather_qmm`).

---

### Phase 3 — Drop Unused Quantized `batch_1` and Multi-Row `gather_qmm_t*` (**~10.55 MiB incremental after Phase 2**)

1. **`affine` & `mxfp4` `batch_1` kernels (~7.0 MiB incremental after Phase 2; kept `mxfp8` `batch_1`)**
   - **Evidence:** All Sushi Cooler `mlx_quantized_matmul` calls use 2D weights (`w.ndim == 2`) **except** `src/dsv41/dsv41_model.zig:3113` (`ly.wo_a`, 3D `mxfp8` `[8, N, K]`). *(GLM-5 uses 3D affine weights only on legacy MLX, never on Sushi Cooler.)*
   - **Landed:**
     - Kept `mxfp8` `batch_1` in `fp_quantized.metal` and `fp_quantized_nax.metal`.
     - Removed `batch_1` instantiations from `quantized.metal`, `quantized_nax.metal`, and `mxfp4` in `fp_quantized{,_nax}.metal`.
     - In `src/tensor/quantized.zig`: when `w.ndim == 2`, `x` is made contiguous (`ops.contiguous`) so non-contiguous 3D+ `x` never sets `batch_1`; `w.ndim > 2` for `affine` and `mxfp4` is refused via `core.refusing`. Updated parity and batched refusal tests in `src/tensor/route.zig`.
2. **Quantized `gather_qmm_t` + `gather_qmm_t_nax` (`m >= vectorLimit`) (240 funcs gross / 160 funcs after Phase 2, ~3.55 MiB incremental)**
   - **Evidence:** Every production `mlx_gather_qmm` caller (`src/dsv41/dsv41_model.zig:171,3569`, `src/moe_stream_compute.zig:547`) passes `m == 1`, hitting `gatherQmmRhs` (sorted) or `gatherQmv`, never `gatherQmmTiles`.
   - **Landed:** Removed `gather_qmm_t` and `gather_qmm_t_nax` from `quantized{,_nax}.metal` and `fp_quantized{,_nax}.metal`. In `src/tensor/quantized.zig`, refused `m > 1` with `core.refusing`, removed dead `gatherQmmTiles`, and updated the synthetic `m > 1` `gather_qmm` parity tests in `src/tensor/route.zig`.

---

### Phase 4 — Drop Dense `m > 1` Gathered Matmul (`steel_gemm_gather` + `gemv_wide_gather`) (**64 funcs, 1.13 MiB**)

- **Evidence:** Every production `mlx_gather_mm` caller (`src/dsv41/dsv41_model.zig:166,169`, `src/expert_bf16_kernels.zig:613,616,645`, `src/glm5/glm5_stream.zig:371`, `src/hy4flash/hy4_forward.zig:988,999`, `src/moe_stream_compute.zig:545`) passes `m == 1`, so `src/tensor/gather_mm.zig` always takes `gatherMv` in production.
- **Landed:**
  - Deleted `src/tensor/metallib/steel_gemm_gather.metal` (48 funcs, **0.98 MiB**, including its 15 dead tiles from Phase 1) and removed it from `build.zig` and `src/tensor/stock.zig`.
  - Removed `gemv_wide_gather_*` (16 funcs gross / 14 funcs after Phase 1, **~0.14 MiB**) from `src/tensor/metallib/gemv.metal`.
  - In `src/tensor/gather_mm.zig:30-31`, refused `m > 1` and `gather_mm_rhs` via `core.refusing` and updated `src/tensor/route.zig` test cases.

---

### Phase 5 — Trim Unused `sort.metal` & `scan.metal` Variants (**~220 funcs, ~1.33 MiB**)

1. **`sort.metal` (~150 funcs, ~0.95 MiB)**
   - Production only sorts contiguous axis `-1` (or 1D axis `0`) over `float32`, `bfloat16`, `float16`, `uint32`, `int32`.
   - **Landed:** Dropped `uint8`, `uint16`, `int8`, `int16` (100 funcs, **0.60 MiB**) and non-contiguous `nc_block_sort_*` / `ncarg_block_sort_*` (90 funcs, **0.59 MiB**, overlapping on the 4 dropped dtypes) from `src/tensor/metallib/sort.metal`. In `src/tensor/sort.zig`, materialized non-contiguous single-block inputs via `ops.contiguous` before sorting and refused the 4 narrow integer dtypes; updated `route.zig` sort parity tests.
2. **`scan.metal` (70/72 funcs, 0.38 MiB)**
   - Production call sites (`src/tensor/random.zig`, `src/sampler.zig:1607`, `src/seen_penalty.zig:128`): forward contiguous `float32` exclusive and `int32` inclusive scans.
   - **Landed:** Dropped all 36 `reverse` scans, all 36 `strided` scans (materializing non-contiguous/non-last-axis forward scans via transpose + `ops.contiguous` in `src/tensor/scan.zig`), and narrow integer dtypes (`u8/u16/i8/i16`), keeping the 5 active forward contiguous dtypes (`f32`/`i32`/`bf16`/`f16`/`u32`); updated `route.zig` scan parity tests.

---

### Phase 6 — Replace Test-Only Codebook Table & Optional Test Kernels (**~0.1–0.2 MiB + leaner mixed-rate EXL3**)

1. **Removed synthetic `spec1-test-per-rate` (`tid == 4`, digest `a2f2fe40`)**
   - `emitMixedHashTables` in `src/tensor/metallib_exl3.zig` previously emitted a 57-case `if (tid == 4) { switch (n) { ... } }` inlined into every scalar mixed-rate EXL3 kernel (~8.5 MiB of scalar mixed-rate bitcode).
   - **Landed:** Switched the GPU tests in `src/exl3/expert_exl3_kernels.zig:7491`, `src/exl3/rate_groups.zig:3705`, `src/exl3/prefill_grid.zig:263`, and `src/encoder/metal_search.zig:1862,2033` to shipping per-rate tables (`spec1-w15` or `spec1-w16`), and removed `tid == 4` from `src/tensor/metallib_exl3.zig` (asserted absent in `src/tensor/stock.zig:1329-1336`).
2. **Replaced 4 `sushi_test_*` / `sushi_engine_bfloat_math` specs in `src/tensor/metallib_shared.zig` (kept 6 tiny contract self-tests)**
   - **Replaced by existing shipping kernels (4 of 10 specs):**
     - `sushi_test_scale_f32` (`src/metal.zig:825`, `src/metal_mlx.zig:43`) → dispatches `sushi_ops_bin_same_v_f32` (`FC_OP=multiply`, `FC_B1=true`).
     - `sushi_test_scale`, `sushi_test_native_probe`, `sushi_engine_bfloat_math` → removed (asserted absent in `src/tensor/stock.zig:1157-1160`), callers switched to real `shared_simd` / `ops_all` kernels.
   - **Kept contract-specific self-tests (`src/tensor/metallib_shared.zig:1822-1896`, 6 specs):**
     - `sushi_test_wide_targs`, `sushi_test_counted_sum`, `sushi_test_range_copy`, `sushi_test_engine_probe`, and `sushi_test_add` (`k`/`kl`).

---

### Phase 7 — Track 4 Metallib Hygiene (**-5.26 MiB, -75 funcs, 54 → 39 units**)

Measured against `origin/main` baseline `0cd2b69d` (**55,714,950 B / 53.134 MiB**, **2,930** functions, **54,996,112 B** AIR bitcode, **54** units):

1. **Trim unreachable `exl3_rg_simd` `g4`/`g8`/`g16` variants & rebalance shards (`-4.764 MiB`, `-12` funcs, `6 → 2` shards)**
   - Production `rate_groups.zig:groupFor` only returns `0` or `GROUP_BUCKETS[0]` (`2`), and `single_simd_specs` / `fz_simd_specs` already shipped only `g0`/`g2`. `sushi-ubench` runs on legacy MLX and only routes `--opt group=` to fused (`fz_*`) kernels, leaving the 12 `g4`/`g8`/`g16` `rg_simd_specs` functions unreachable in Cooler.
   - **Landed:** Removed `g4`/`g8`/`g16` from `rg_simd_specs` and `buildMixedRateBody` in `src/tensor/metallib_exl3.zig`, collapsed `exl3_rg_simd` from `6` shards (`7,597,352 B` / 28 funcs) to `2` shards (`2,601,992 B` / 16 funcs) in `build.zig`, and asserted `g4`/`g8`/`g16` refusal in `src/tensor/stock.zig`.
2. **Fold `sushi_hy4_rms` `64 → 1` via Metal function-constant dtypes (`-516.9 KiB`, `-63` funcs)**
   - `sushi_hy4_rms` previously instantiated all `2^6 = 64` combinations of `(T, TY, TZ, OT, TW, THP) ∈ {f32, bf16}` (`539,136 B` inside `arch_hy4flash_simd`).
   - **Landed:** Added `.fc_dtype` and `.fc_io_dtype` parameter kinds to `src/tensor/metallib_custom.zig` (erasing Metal buffer signatures to `uint8_t*` while keeping runtime dtype validation, distinct `hashKey`s for `manifest.bin`/`archive.bin`, and `SUSHI_DT_{F16,F32,BF16}` constexprs), updated `src/hy4flash/hy4_norm.zig` with hoisted row pointers (`xr_{bf,f32}`, `o_{bf,f32}`) to preserve scalar-base addressing in AGX, and switched `sushi_hy4_rms` in `src/hy4flash/metallib.zig` to emit 1 function (`sushi_k_sushi_hy4_rms__u8_u8_u8_u8_u8_u8__u8`, `9,840 B`).
   - **Same-process A/B/B/A GPU verification (Apple M5 Ultra, `baseline.metallib` vs FC-folded `sushi.metallib`, 10×2 paired batches × 200 dispatches):** bit-exact (`memcmp == 0`), identical PSO `maxTotalThreadsPerThreadgroup = 1024` and `staticThreadgroupMemoryLength = 144 B` across all tested shapes (`decode_plain R=1 D=3072`: `4.98 → 5.14 us`, `prefill_plain R=64`: `4.66 → 4.36 us`, `prefill_plain R=2048`: `27.47 → 27.47 us (-0.01%)`, `verify_expand R=6 HC=4`: `5.62 → 5.49 us`, `prefill_expand R=512 HC=4`: `45.96 → 45.58 us (-0.82%)`).
3. **Relocate arch-only GDN & DSv41 kernels out of `shared_simd` / `nax_small` (`-126` SIMD funcs / `-958.4 KiB` from `shared_simd`)**
   - Moved the 4 GDN step specs (`gated_delta_step{,_vec,_seq,_seq_vec}`, 104 funcs / `752.6 KiB` bitcode) from `src/tensor/metallib_shared.zig` to `src/qwen4/metallib.zig` (Qwen4 is the sole Cooler GDN caller; GLM-5 runs on legacy MLX).
   - Moved the 9 DSv41-only HC/index specs (`dsv41_hc_mix_nax`, `dsv41_hc_stage{,_x,_z}`, `dsv41_hc_split` `2in`, `dsv41_hc_norm`, `dsv41_hc_expand`, `dsv41_index_tile{,_nax}`, 22 SIMD + 6 NAX funcs / `268.0 KiB`) from `src/tensor/metallib_shared.zig` to `src/dsv41/metallib.zig`, keeping genuinely shared kernels (`dsv41_hc_mix`, `hc_ident_*`, `dsv41_topk*`, `dsv41_index_scores`, `sushi_attn_qsa256_*`) in `shared_simd`.
   - Moved arch-only resolution/OOB/PSO tests out of `src/tensor/stock.zig` into `src/dsv41/dsv41_kernels.zig` and `src/qwen4/gdn_decode.zig` so `-Darchs=...` subset builds and `tests/test_arch_drop_self.sh` hold cleanly.
4. **Consolidate 13 tiny stock compilation units into 2 balanced units (`54 → 39` total units, `-11` stock `xcrun metal` + `air-lld` launches)**
   - Merged 9 tiny `src/tensor/metallib/*.metal` units plus 4 small `mlx_whole_files` (`dot`, `gather_mm_offsets`, `logsumexp`, `softmax`) totaling `571,088 B` (76 funcs) into `src/tensor/metallib/stock_small_a.metal` (`371,548 B`, 51 funcs: `rope`, `arg_reduce`, `rms_norm`, `softmax`, `dot`, `gather_mm_offsets`, `steel_conv`, `conv`, `random`) and `src/tensor/metallib/stock_small_b.metal` (`201,896 B`, 25 funcs: `layer_norm`, `logsumexp`, `scan`, `steel_attention`), split cleanly around the `rms_norm`/`layer_norm` `function_constant(20)` and `steel/gemm/mma.h` vs `steel/attn/mma.h` conflicts. Only `fence` remains in `mlx_whole_files` (`#pragma METAL internals : enable`).

---

## Measured Total Impact

| Phase | Scope | Bitcode Saved | Risk |
|---|---|---:|---|
| Phase 1 | Strictly dead / unreachable stock & whole-file MLX kernels (118 funcs; +15 `steel_gemm_gather` in Phase 4) | **~0.92 MiB** *(1.23 MiB w/ gather)* | Zero |
| Phase 2 | Drop `float32` quantized matmul / qmv / gather_qmm (`quantizedMatmul` f32 via dequant+matmul; `gatherQmm` f32 refused) | **12.34 MiB** | Low (`hy4_vision` f32 preserved; `route.zig` updated) |
| Phase 3 | Drop `affine`/`mxfp4` `batch_1` + quantized `gather_qmm_t*` (`m > 1`) | **~10.55 MiB** | Low (keeps `mxfp8` `batch_1` for DSV4.1 `wo_a`) |
| *Phases 1–3 measured (`fd057a97`)* | *5,362 → 3,844 funcs (`92,844,301` B → `67,121,975` B, 0 Metal warnings)* | **24.53 MiB (27.7%)** | *Implemented & verified* |
| Phase 4 | Drop dense `steel_gemm_gather` + `gemv_wide_gather` (`m > 1`) | **~1.13 MiB** | Low |
| Phase 5 | Trim `sort.metal` (unused dtypes/`nc_`) + `scan.metal` (62/72 unused; keep 5 active forward contig dtypes) | **~1.30 MiB** | Low |
| Phase 6 | Replace `spec1-test-per-rate` (`tid == 4`) + 4 replaceable `sushi_test_*` specs | **~0.10 MiB** | Low (also simplifies mixed-rate EXL3 AIR) |
| *Phases 4–6 measured (`58d07c04`)* | *3,844 → 3,573 funcs (`67,121,975` B → `64,475,624` B, 0 Metal warnings)* | **2.52 MiB (-271 funcs)** | *Implemented & verified* |
| **Total (Phases 1–6 measured)** | **5,362 → 3,573 funcs (`92,844,301` B / 88.54 MiB pre-Phase-1 → `64,475,624` B / 61.49 MiB)** | **27.05 MiB (30.6%, -1,789 funcs)** | **Zero impact on shipping models or benches** |
| **Post-Phase-6 (`1eda681a` → `0cd2b69d`)** | Affine FC folding (`828 → 32 affine_*_fc_*` funcs) and subsequent feature waves (`54` units: 24 stock, 5 whole-file, 25 generated) | **55,714,950 B (53.13 MiB), 2,930 funcs** | *Pre-Track-4 baseline on `0cd2b69d`* |
| **Phase 7 (Track 4 Metallib Hygiene)** | Trim `exl3_rg_simd` `g4`/`g8`/`g16` (`6→2` shards), fold `sushi_hy4_rms` `64→1` via `.fc_dtype`/`.fc_io_dtype`, relocate GDN + DSv41-only kernels, consolidate 13 tiny stock units into 2 (**39 units**: 17 stock, 1 whole-file, 21 generated) | **-5.26 MiB (-9.90%, -75 funcs, -15 units) → 50,197,936 B (47.87 MiB), 2,855 funcs** | **Bit-exact, 0 Metal warnings, 0 perf regression** |

### Explicitly Kept (Non-Goals)

- All affine bit-widths (`2, 3, 4, 5, 6, 8`-bit) and `mxfp4` / `mxfp8` in `bfloat16` and `float16`.
- `mxfp8` `batch_1` (`dsv41_model.zig:3113`).
- `float32` `quantize` / `dequantize` and dense `float32` `steel_gemm_*` / `gemv`.
- Active bench/reference kernels (`sushi_exl3_k4_gemm_nax_ref_*` — 62 KiB, `dsv41_ubench_*` — 42 KiB).
- `ops_all` (already function-constant folded; 221 funcs / 1.39 MiB).

---

## Verification Suite (Regression Gates)

1. Build `zig-out/lib/sushi.metallib` via `.zig-toolchain/zig build -Doptimize=ReleaseFast` (or `.zig-toolchain/zig build sushi-metallib -Doptimize=ReleaseFast`, with `SUSHI_METALLIB` unset) and confirm 0 Metal compiler warnings.
2. Metallib completeness, tensor kernel, and Cooler tests (completeness assertions live in `src/tensor/stock.zig:1126-1170,1329-1336`):
   - `.zig-toolchain/zig build test -Doptimize=ReleaseFast -Dtest-step=test-kernels -Dtest-filter="stock metallib"`
   - `.zig-toolchain/zig build test -Doptimize=ReleaseFast -Dtest-step=test-kernels -Dtest-filter="engine quantized"`
   - `.zig-toolchain/zig build test -Doptimize=ReleaseFast -Dtest-step=test-kernels -Dtest-filter="engine gather"`
   - `.zig-toolchain/zig build test -Doptimize=ReleaseFast -Dtest-step=test-kernels`
   - `.zig-toolchain/zig build test -Doptimize=ReleaseFast -Dtest-step=test-cooler`
3. EXL3 & Cooler model tests (`test-deepseek-core`, `test-qwen`, `test-hy4-core`, and `test-exl3-*`).
4. Repo guards:
   - `.zig-toolchain/zig build lint`
   - `ZIG=./.zig-toolchain/zig bash tests/test_lint.sh`
   - `python3 tests/suite_guards.py`
   - `./tests/test_doc_links.sh`
   - `./tests/test_no_local_paths.sh`
5. Real-model smoke checks across the Sushi Cooler architectures (`DeepSeek-V4.1` incl. `MXFP8` `wo_a`, `Qwen3.8-Flash-Next`, `Hy4-Flash`) confirming zero missing-function errors and unchanged KLD/output (`GLM-5` runs on legacy MLX and does not use `sushi.metallib`).
