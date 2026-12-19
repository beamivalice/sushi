# `sushi.metallib` Layout, Rules & Trim Record

> **Current state:** `build/metallib.zig:addSushiMetallib` compiles **34 shipping units** into `zig-out/lib/sushi.metallib` (**44,444,441 B / 42.39 MiB**, **1,671** Metal functions, 0 compiler warnings), down from the pre-trim baseline of **88.54 MiB / 5,362 functions / 54 units** (**-52.1% size, -68.8% functions**). Test-only and ubench-only kernels (`test_specs`) compile into a separate `test_kernels` unit stitched only into the test/ubench library (`with_tests`), never shipped in `zig-out/lib/sushi.metallib`.

## Current Compilation Layout (`build/metallib.zig`)

| Group | Units | Compiler flags | Contents |
|---|---:|---|---|
| Lean stock MLX (`src/tensor/metallib/*.metal`) | 16 | `-fno-fast-math` | `quantized`, `quantized_nax`, `steel_gemm_splitk`, `steel_gemm_fused_nax`, `steel_gemm_fused`, `steel_gemm_splitk_nax`, `fp_quantized_nax`, `fp_quantized`, `sort`, `gemv`, `steel_attention_nax`, `stock_small_a`, `sdpa_vector`, `reduce`, `stock_small_b`, `rdma_coherent` |
| Whole-file MLX (`lib/mlx-src`) | 1 | `-fno-fast-math` | `fence` (uses `#pragma METAL internals : enable`) |
| Generated shared / EXL3 / NAX / ops (`gen-metallib`) | 12 | `-fmetal-math-mode=safe` | `exl3_fz_simd` (2), `exl3_fz_nax` (2), `exl3_rows_nax` (2), `exl3_rg_simd` (1), `nax_small` (1), `shared_simd` (1), `ops_all` (1), `exl3_simd` (1), `exl3_rows_simd` (1) |
| Generated per-arch SIMD (`src/<arch>/metallib.zig`) | 5 | `-fmetal-math-mode=safe` | `arch_dsv41_simd`, `arch_hy4flash_simd`, `arch_mistral5_simd`, `arch_qwen4_simd`, `arch_step5_simd` |
| **Shipping total (`sushi.metallib`)** | **34** | — | **1,671 functions (42.39 MiB)**, stitched via `xcrun metallib --split-module-without-linking` |
| Test/ubench-only (`with_tests`) | +1 | `-fmetal-math-mode=safe` | `test_kernels` (`shared.test_specs` + arch `test_specs`), excluded from `zig-out/lib/sushi.metallib` |

- `gen-metallib` also writes `zig-out/lib/sushi.metallib.manifest.json` (16 stock units, compiler flags, 1,083 generated kernel entries) for `insight air` and build tooling.
- `build/metallib.zig:addLiteMetallib` compiles only the custom units needed by `litegpu-test` (`all`, `shared`, `dsv41`, `qwen4`), skipping all 16 heavy stock MLX units.
- Only `gen-metallib` builds with `build_options.metallib_codegen = true`; `sushi`, `sushi-ubench`, and test binaries set it `false` so build-time Metal codegen closures are not analyzed or linked.

## Policy & Invariants

- **Function-constant-first (`fc_int` / `fc_bool` / `fc_dtype` / `fc_io_dtype`):** Specialize numeric, mode, rate, and high-arity dtype selectors via Metal `[[function_constant]]` so PSO creation constant-folds them and persists machine code in the binary archive (`archiveKeyPath`). Reserve `.ct_int` / `.ct_bool` strictly for typed buffer signatures, MSL/MPP `constexpr` template literals, or small static `threadgroup` capacity buckets. See [function-constant design rules](engine-kernels.md#function-constant-design).
- **Keep full production format coverage:** Retain all affine bit-widths (`2, 3, 4, 5, 6, 8`-bit), `mxfp4`, and `mxfp8` in `bfloat16` and `float16`; keep `mxfp8` `batch_1` (DeepSeek-V4.1 grouped `wo_a`); keep `float32` `quantize`/`dequantize` and dense `float32` `steel_gemm_*`/`gemv`.
- **No dead test/bench bloat in shipping bitcode:** Put contract self-test and ubench-only specs in `test_specs` (so they land in `test_kernels`, never `sushi.metallib`), and update synthetic unit tests instead of keeping unreachable GPU variants.
- **Zero compiler warnings and completeness by construction:** Every `.metal` unit builds with `-Wall -Wextra -Wmetal-addr-spaces`. `stock metallib` in `src/tensor/stock_test.zig` walks `metallib_spec.visitOps` and `metallib_catalog.visitAll` to verify every registered function resolves in `sushi.metallib` and unknown names fail cleanly.

## Completed Trim Record

| Milestone | Key changes | Result (`sushi.metallib`) |
|---|---|---|
| Baseline (`8643088f` / pre-Phase 1) | Unpruned stock + whole-file MLX + un-folded custom units | **88.54 MiB**, 5,362 funcs, 54 units |
| Phases 1–3 (`fd057a97`) | Dropped unreachable `steel_gemm_fused` tiles, 6 whole-file MLX units → lean wrappers, unused `searchsorted`/float `unary`/`nv2_kl16`/`nvfp4`; dropped `float32` quantized matmul/qmv/gather (`quantizedMatmul` f32 delegates to `dequantize + matmul`, `gatherQmm` f32 refused); dropped `affine`/`mxfp4` `batch_1` and quantized `gather_qmm_t*` (`m > 1`) | **64.01 MiB**, 3,844 funcs (`-24.53 MiB`) |
| Phases 4–6 (`58d07c04`) | Deleted `steel_gemm_gather` and `gemv_wide_gather` (refused `m > 1` and `gather_mm_rhs` in `src/tensor/gather_mm.zig`); trimmed unused `sort.metal` narrow-int/`nc_` and `scan.metal` reverse/strided variants (materializing non-contiguous inputs via `ops.contiguous`); removed synthetic `spec1-test-per-rate` (`tid == 4`) and 4 replaceable `sushi_test_*` specs | **61.49 MiB**, 3,573 funcs (`-2.52 MiB`) |
| Post-Phase-6 affine FC folding (`1eda681a` → `0cd2b69d`) | Folded `affine_*` stock kernels (`828 → 32` `affine_*_fc_*` funcs) via `src/tensor/metallib/affine_fc*.h` | **53.13 MiB**, 2,930 funcs, 54 units |
| Phase 7 / Track 4 hygiene | Trimmed unreachable `exl3_rg_simd` `g4`/`g8`/`g16` variants; folded `sushi_hy4_rms` (`64 → 1`) via `.fc_dtype`/`.fc_io_dtype`; relocated arch-only GDN & DSv41 specs out of `shared_simd`; consolidated 13 tiny stock units into `stock_small_{a,b}.metal` (leaving only `fence` in `mlx_whole_files`) | **47.87 MiB**, 2,855 funcs, 39 units |
| Post-Phase-7 FC folding & 5-arch layout (current) | Added `fc` folding across `fp_fc*`, `gemv_fc`, `sort_fc`, `steel_gemm_splitk_fc`, `ops_all`, and EXL3 (`FC_NHW` / `OTPT` / `sushi_rg_fold`); dropped standalone `unary.metal` and `binary.metal` into `ops_all`; split `test_kernels` out of shipping `sushi.metallib`; added `rdma_coherent`, `arch_step5_simd`, and `arch_mistral5_simd`; rebalanced EXL3 shards | **42.39 MiB**, 1,671 funcs, 34 shipping units |

## Verification Gates

1. Build `zig-out/lib/sushi.metallib` with `.zig-toolchain/zig build sushi-metallib -Doptimize=ReleaseFast` (`SUSHI_METALLIB` unset) and confirm 0 Metal compiler warnings.
2. Run metallib completeness, tensor kernel, and Cooler checks (`src/tensor/stock_test.zig` + `src/tensor/route_test.zig`):
   - `.zig-toolchain/zig build test -Doptimize=ReleaseFast -Dtest-step=test-kernels -Dtest-filter="stock metallib"`
   - `.zig-toolchain/zig build test -Doptimize=ReleaseFast -Dtest-step=test-kernels`
   - `.zig-toolchain/zig build test -Doptimize=ReleaseFast -Dtest-step=test-cooler`
3. Run repo guards: `.zig-toolchain/zig build lint`, `ZIG=./.zig-toolchain/zig bash tests/test_lint.sh`, `python3 tests/suite_guards.py`, `./tests/test_doc_links.sh`, and `./tests/test_no_local_paths.sh`.
