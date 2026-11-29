# `sushi.metallib` Audit & Trim Proposal

Quantitative audit of `zig-out/lib/sushi.metallib` (measured at commit `8643088f`, **92,276,557 B / 88.00 MiB**, **5,362** Metal functions across **54** compilation units) and a phased implementation plan to remove ~**26.4 MiB (~30%)** of dead, mathematically unreachable, and unused-in-production GPU bitcode without dropping any supported model format or benchmark seam.

## Policy & Constraints

Every work package below follows these rules:

- **Keep full model-format coverage:** keep all affine bit-widths (`2, 3, 4, 5, 6, 8`-bit), `mxfp4`, and `mxfp8` in both `bfloat16` and `float16`.
- **Keep `mxfp8` `batch_1`:** used in production by DeepSeek-V4.1's grouped `wo_a` projection (`src/dsv41/dsv41_model.zig:2956`, `[8, N, K]` batched weight).
- **Keep `float32` `quantize` / `dequantize`:** small (~0.1 MiB) and used by KV cache, verification, and calibration paths.
- **Keep bench-only kernels:** keep `exl3_rg_simd` `g4`/`g8`/`g16` (`src/exl3_ubench/ubench.zig:153`), `sushi_exl3_k4_gemm_nax_ref_*` (`src/exl3_ubench/ubench.zig:1526`, `src/model_load.zig:3472`), and `dsv41_ubench_*` (`src/dsv41/ubench.zig:700,1141`).
- **Update synthetic unit tests instead of shipping dead kernels:** replace unused `float32` quantized matmul / `gather_qmm` test cases with `float16` + explicit refusal tests, and replace test-only kernels/tables with real shipping equivalents where practical.

---

## Baseline Breakdown (`sushi.metallib`, 88.00 MiB)

- **AIR bitcode:** 91,109,168 B (**86.89 MiB**) across **5,362** functions (0 unmapped)
- **MTLB headers / function table / metadata:** 1,167,389 B (**1.11 MiB**)
- **54 compilation units** (`build.zig:addSushiMetallib`):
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

## Phased Work Packages

### Phase 1 — Strictly Dead / Zero-Caller or Mathematically Unreachable (**133 funcs, 1.23 MiB, zero risk**)

These kernels have zero callers anywhere in `src/` (not even unit tests, except the metallib completeness test) or are mathematically unreachable from their dispatchers:

1. **Unreachable `steel_gemm_fused` tile combos (15/48 funcs, 381.0 KiB)**
   - `src/tensor/matmul.zig:gemmTile` (L892–912) can never return:
     - `bm64_bn32_bk32_wm2_wn2` for `float16`/`bfloat16` with `nn`, `tn`, `tt` (6 funcs)
     - `bm32_bn64_bk16_wm1_wn2` for `float16`/`bfloat16` with `nt` (2 funcs)
     - `bm64_bn64_bk16_wm1_wn2` for `float32` with `nn`, `nt`, `tn`, `tt` (4 funcs)
     - `bm32_bn64_bk16_wm1_wn2` for `float32` with `nn`, `tn`, `tt` (3 funcs)
   - **Action:** Replace the full 4×4×3 Cartesian macro expansion in `src/tensor/metallib/steel_gemm_fused.metal` with only the 33 reachable `(dtype, transpose, tile)` instantiations.
2. **Whole-file MLX units → lean wrappers (58 funcs, 323.5 KiB)**
   - Currently 10 MLX files are compiled wholesale from `lib/mlx-src/mlx/backend/metal/kernels/*.metal`. Replace the bloated ones with lean wrappers in `src/tensor/metallib/` (like `src/tensor/metallib/steel_conv.metal`):
     - `conv.metal` → keep only `depthwise_conv_1d_{float32,float16,bfloat16}` (3/36 funcs; drops 33 funcs / **177.2 KiB**: `naive_unfold*`, `winograd_conv_2d*`, `depthwise_conv_2d*`, `*_large`; `src/tensor/stock.zig:353-355` refuses `> maxInt(i32)`).
     - `arg_reduce.metal` → drop all 12 `argmin_*` (**74.5 KiB**; `src/tensor/reduce.zig:352` only calls `argmax_*`).
     - `rms_norm.metal` & `layer_norm.metal` → drop all 12 backward-pass `vjp_rms*` and `vjp_layer_norm*` (**92.9 KiB**; inference-only engine).
     - `rope.metal` → drop all 6 `rope_*_large_*` (**41.4 KiB**; `src/tensor/stock.zig:393-404` refuses `> maxInt(i32)` and never formats `"large_"`).
     - `random.metal` → drop `rbits` (**5.0 KiB**; `src/tensor/random.zig:46` only calls `rbitsc`).
3. **`sort.metal`: unused `searchsorted_*` (17/18 funcs, 65.4 KiB)**
   - `src/tensor/sort.zig:184` (`searchSorted`) has only one caller in the repo: `src/tensor/random.zig:209` (`float32`, `right = true`).
   - **Action:** Keep only `searchsorted_float32_right` in `src/tensor/metallib/sort.metal` (drops 9 `*_left` + 8 non-`float32` `*_right`), and assert/refuse other dtypes or `right == false` in `sort.searchSorted`.
4. **`unary.metal`: duplicate float `Abs` & `Floor` (12/90 funcs, 41.8 KiB)**
   - `src/tensor/route.zig:1123` sends all float `.abs`/`.floor` to `ops_all` (`UnSameOp.abs`, `UnSameOp.floor`) and only non-float to `stock.unaryOf`.
   - **Action:** Switch `Abs` and `Floor` in `src/tensor/metallib/unary.metal` from `instantiate_sushi_unary_all` to non-float dtypes only.
5. **`gemv.metal`: unreachable `nv2_kl16` (4/128 funcs, 37.9 KiB)**
   - In both `src/tensor/matmul.zig:606-611` and `src/tensor/gather_mm.zig:169-174`, `vecs == 2` only occurs at `m == 2`, where `passes == 1`, forcing `lanes == 32`.
   - **Action:** Drop `gemv_wide{,_gather}_{float16,bfloat16}_nv2_kl16` in `src/tensor/metallib/gemv.metal` and narrow `gather_mm.zig:177` warm-up list accordingly.
6. **`fp_quantized.metal`: `nvfp4_dequantize_*` (6/174 funcs, 23.3 KiB)**
   - `nvfp4` is rejected by `src/model_discovery.zig:1596` and `src/tensor/route.zig:1510,1559`.
   - **Action:** Remove `nvfp4_dequantize_*` instantiations from `src/tensor/metallib/fp_quantized.metal`.

*(The 15 unreachable `steel_gemm_gather` tiles — 314.6 KiB — are also strictly dead and are covered in Phase 4 below if the whole `steel_gemm_gather` unit is dropped.)*

---

### Phase 2 — Drop `float32` Quantized Matmul / QMV / Gather-QMM (**744 funcs, 12.34 MiB**)

Largest single win, zero production impact:

- **Breakdown:**
  - `src/tensor/metallib/quantized_nax.metal`: 216 `float` funcs (**6.56 MiB**)
  - `src/tensor/metallib/quantized.metal`: 450 `float` funcs (**4.55 MiB**) — *zero callers in prod OR tests*
  - `src/tensor/metallib/fp_quantized_nax.metal`: 24 `float` funcs (**0.72 MiB**)
  - `src/tensor/metallib/fp_quantized.metal`: 54 `float` funcs (**0.50 MiB**)
  - *(Keep `float` `quantize` and `dequantize` kernels in `quantized.metal` and `fp_quantized.metal`.)*
- **Dispatcher change:** In `src/tensor/quantized.zig:420`, restrict `quantizedMatmul` and `gatherQmm` input dtype to `.float16` and `.bfloat16` (refusing `.float32` via `core.refusing(..., error.TensorUnsupported)`, matching how `transpose_w == false` and `nvfp4` are refused).
- **Test updates (only 3 lines in the entire repo):**
  - `src/tensor/route.zig:6096-6097`: change `expectMx("mxfp8", 8, ..., .float32)` → `.float16`.
  - `src/tensor/route.zig:6200`: change `expectGather(..., .float32)` → `.float16`.
  - `src/tensor/route.zig:6333-6337`: add `expectRefused` checks confirming `.float32` is cleanly refused by `mlx_quantized_matmul` and `mlx_gather_qmm`.

---

### Phase 3 — Drop Unused Quantized `batch_1` and Multi-Row `gather_qmm_t*` (**~10.55 MiB incremental after Phase 2**)

1. **`affine` & `mxfp4` `batch_1` kernels (~7.0 MiB incremental after Phase 2; keep `mxfp8` `batch_1`)**
   - **Evidence:** All production `mlx_quantized_matmul` calls use 2D weights (`w.ndim == 2`) **except** `src/dsv41/dsv41_model.zig:2956` (`ly.wo_a`, 3D `mxfp8` `[8, N, K]`).
   - **Action:**
     - Keep `mxfp8` `batch_1` in `fp_quantized.metal` and `fp_quantized_nax.metal`.
     - Remove `batch_1` instantiations from `quantized.metal`, `quantized_nax.metal`, and `mxfp4` in `fp_quantized{,_nax}.metal`.
     - In `src/tensor/quantized.zig`: when `w.ndim == 2`, ensure `x` is contiguous (via `ops.contiguous`) so a non-contiguous 3D+ `x` never sets `batch_1`; refuse `w.ndim > 2` for `affine` and `mxfp4` with `core.refusing`.
2. **Quantized `gather_qmm_t` + `gather_qmm_t_nax` (`m >= vectorLimit`) (240 funcs gross / 160 funcs after Phase 2, ~3.55 MiB incremental)**
   - **Evidence:** Every production `mlx_gather_qmm` caller (`src/dsv41/dsv41_model.zig:188,189,192,3160,3161,3168`, `src/qwen4/trunk.zig:4339,4346,4377,4426,4433,4446`) passes `m == 1`, hitting `gatherQmmRhs` (sorted) or `gatherQmv`, never `gatherQmmTiles`.
   - **Action:** Remove `gather_qmm_t` and `gather_qmm_t_nax` from `quantized{,_nax}.metal` and `fp_quantized{,_nax}.metal`. In `src/tensor/quantized.zig:205`, refuse `m > 1` (or fall back via `gatherQmv` per row / explicit refusal), and update the synthetic `m > 1` `gather_qmm` parity test in `src/tensor/route.zig:6202-6210`.

---

### Phase 4 — Drop Dense `m > 1` Gathered Matmul (`steel_gemm_gather` + `gemv_wide_gather`) (**64 funcs, 1.13 MiB**)

- **Evidence:** Every production `mlx_gather_mm` caller (`src/dsv41/dsv41_model.zig:165,168`, `src/exl3/expert_bf16_kernels.zig:613,616,645`, `src/glm5/glm5_stream.zig:352,371`, `src/hy4flash/hy4_forward.zig:982,993`, `src/moe_stream_compute.zig:371..470,545`) passes `m == 1`, so `src/tensor/gather_mm.zig:49` always takes `gatherMv` in production.
- **Action:**
  - Remove `src/tensor/metallib/steel_gemm_gather.metal` (48 funcs, **0.98 MiB**, including its 15 dead tiles from Phase 1) from `build.zig` and `src/tensor/stock.zig`.
  - Remove `gemv_wide_gather_*` (16 funcs, **0.15 MiB**) from `src/tensor/metallib/gemv.metal`.
  - In `src/tensor/gather_mm.zig`, refuse `m > 1` (or loop `gatherMv`) and update `src/tensor/route.zig:6283-6286` (the synthetic `m > 1` `expectGatherMm` test cases).

---

### Phase 5 — Trim Unused `sort.metal` & `scan.metal` Variants (**~220 funcs, ~1.33 MiB**)

1. **`sort.metal` (~150 funcs, ~0.95 MiB)**
   - Production only sorts contiguous axis `-1` (or 1D axis `0`) over `float32`, `bfloat16`, `float16`, `uint32`, `int32`.
   - **Action:** Drop `uint8`, `uint16`, `int8`, `int16` (100 funcs, **0.60 MiB**) and non-contiguous `nc_block_sort_*` / `ncarg_block_sort_*` (90 funcs, **0.59 MiB**, overlapping on the 4 dropped dtypes) from `src/tensor/metallib/sort.metal`. In `src/tensor/sort.zig`, materialize non-contiguous inputs via `ops.contiguous` (or transpose-to-last-axis + contiguous) before sorting and refuse the 4 narrow integer dtypes; update `route.zig` sort parity tests.
2. **`scan.metal` (70/72 funcs, 0.38 MiB)**
   - Only 4 production call sites exist across the entire repo:
     - `float32`, `reverse=false`, `inclusive=false`, contiguous (`src/tensor/random.zig:201`, `src/sampler.zig:1597`)
     - `int32`, `reverse=false`, `inclusive=true`, contiguous (`src/qwen4/trunk.zig:1825`, `src/seen_penalty.zig:128`)
   - **Action:** Drop all 36 `reverse` scans, all 36 `strided` scans (materialize contiguous in `src/tensor/scan.zig`), and unused dtypes (`u8/u16/i8/i16/f16/bf16/u32`), keeping the active contiguous forward `f32`/`i32` (plus `bf16`/`f16` if desired — each dtype is only ~5 KiB). Update `route.zig` scan parity tests.

---

### Phase 6 — Replace Test-Only Codebook Table & Optional Test Kernels (**~0.1–0.2 MiB + leaner mixed-rate EXL3**)

1. **Remove synthetic `spec1-test-per-rate` (`tid == 4`, digest `a2f2fe40`)**
   - `src/tensor/metallib_exl3.zig:263-272` emits a 57-case `if (tid == 4) { switch (n) { ... } }` inside `emitMixedHashTables`, which is inlined into every scalar mixed-rate EXL3 kernel across `exl3_rg_simd`, `exl3_fz_nax`, and `exl3_fz_simd` (~8.5 MiB of scalar mixed-rate bitcode).
   - **Action:** Switch the tests in `src/exl3/expert_exl3_kernels.zig:7446`, `src/exl3/rate_groups.zig:3592`, `src/exl3/prefill_grid.zig:263`, and `src/encoder/metal_search.zig:1862,2033` to an existing shipping per-rate table (`spec1-w15` or `spec1-w16`), then remove `tid == 4` from `emitMixedHashTables` and `src/tensor/metallib_exl3.zig:3465-3482`.
2. **Replace or isolate `sushi_test_*` / `sushi_engine_bfloat_math` in `src/tensor/metallib_shared.zig:1780-1915` (11 funcs, 49.2 KiB)**
   - **Easily replaced by existing shipping kernels (4 of 10 specs):**
     - `sushi_test_scale_f32` (`src/metal.zig:770`, `src/metal_mlx.zig:43`) → dispatch `sushi_ops_bin_same_v_f32` (`FC_OP=multiply`, `FC_B1=true`).
     - `sushi_test_scale`, `sushi_test_native_probe`, `sushi_engine_bfloat_math` → reuse existing real `shared_simd` / `ops_all` kernels.
   - **Contract-specific self-tests (6 of 10 specs, ~25–30 KiB):**
     - `sushi_test_wide_targs` (17 `fc_int` args boundary), `sushi_test_counted_sum` (device-scope atomic fence + counter reset), `sushi_test_range_copy` (in-place sub-range output aliasing), `sushi_test_engine_probe` (multi-output + scalar + implicit `_shape`/`_strides`/`_ndim` + `ct_dtype`), and `sushi_test_add` `k`/`kl` (same-name `disambig` lookup).
     - **Options:** keep just those 6 tiny kernels (~25–30 KiB), or compile them into a test-only metallib / runtime Metal source exclusively under `zig build test`.

---

## Expected Total Impact

| Phase | Scope | Bitcode Saved | Risk |
|---|---|---:|---|
| Phase 1 | Strictly dead / unreachable stock & whole-file MLX kernels | **1.23 MiB** | Zero |
| Phase 2 | Drop `float32` quantized matmul / qmv / gather_qmm | **12.34 MiB** | Low (3 test lines → `f16` + refusal test) |
| Phase 3 | Drop `affine`/`mxfp4` `batch_1` + quantized `gather_qmm_t*` (`m > 1`) | **~10.55 MiB** | Low (keeps `mxfp8` `batch_1` for DSV4.1 `wo_a`) |
| Phase 4 | Drop dense `steel_gemm_gather` + `gemv_wide_gather` (`m > 1`) | **0.82 MiB** *(1.13 MiB gross)* | Low |
| Phase 5 | Trim `sort.metal` (unused dtypes/`nc_`) + `scan.metal` (70/72 unused) | **~1.33 MiB** | Low |
| Phase 6 | Replace `spec1-test-per-rate` (`tid == 4`) + replaceable `sushi_test_*` | **~0.1–0.2 MiB** | Low (also simplifies mixed-rate EXL3 AIR) |
| **Total** | **88.00 MiB → ~61.6 MiB** | **~26.4 MiB (~30%)** | **Zero impact on shipping models or benches** |

### Explicitly Kept (Non-Goals)

- All affine bit-widths (`2, 3, 4, 5, 6, 8`-bit) and `mxfp4` / `mxfp8` in `bfloat16` and `float16`.
- `mxfp8` `batch_1` (`dsv41_model.zig:2956`).
- `float32` `quantize` / `dequantize` and dense `float32` `steel_gemm_*` / `gemv`.
- All bench-only kernels (`exl3_rg_simd` `g4`/`g8`/`g16` — 4.78 MiB, `sushi_exl3_k4_gemm_nax_ref_*` — 62 KiB, `dsv41_ubench_*` — 42 KiB).
- `ops_all` (already function-constant folded to 221 funcs / 1.14 MiB).

---

## Verification Checklist for Implementers

1. Run `.zig-toolchain/zig build -Doptimize=ReleaseFast` and verify `zig-out/lib/sushi.metallib` size drops as expected with 0 Metal compiler warnings.
2. Run metallib completeness & Cooler tests:
   - `.zig-toolchain/zig build test -Doptimize=ReleaseFast -Dtest-step=test-cooler -Dtest-filter="stock metallib"`
   - `.zig-toolchain/zig build test -Doptimize=ReleaseFast -Dtest-step=test-cooler -Dtest-filter="engine quantized"`
   - `.zig-toolchain/zig build test -Doptimize=ReleaseFast -Dtest-step=test-cooler -Dtest-filter="engine gather"`
   - `.zig-toolchain/zig build test -Doptimize=ReleaseFast -Dtest-step=test-cooler -Dtest-filter="sort|scan|unary|binary|conv|rope|arg_reduce"`
3. Run EXL3 & model tests (especially after Phase 6 `tid == 4` removal):
   - `.zig-toolchain/zig build test -Doptimize=ReleaseFast -Dtest-step=test-exl3`
4. Run full repo guards:
   - `.zig-toolchain/zig build lint`
   - `python3 tests/suite_guards.py`
   - `./tests/test_doc_links.sh`
   - `./tests/test_no_local_paths.sh`
5. Smoke-test a real model forward on each active arch (including DeepSeek-V4.1 MXFP8 `wo_a`, Qwen4, GLM-5, Hy4-Flash) to confirm zero missing-function errors and unchanged KLD/output.
