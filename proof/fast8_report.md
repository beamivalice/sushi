# Track 3 (`lean-fast8-bits`): Lean 4 Formal Verification & Optimization Report for Sushi `FAST8` (`exp/feat/fast8`)

**Scope audited (read-only on `exp/feat/fast8`, cross-checked against `exp/research/dsv41-fast8-sspd1`):**
- `src/fast8_dense.zig` (1,874 lines)
- `src/fast8_moe.zig` (2,273 lines)
- `src/kernels/hc_prefill_norm_fast8.metal` (144 lines) & launcher `src/hc_prefill.zig`
- `src/kernels/hc_prefill_upmix_fast8.metal` (140 lines) & header `src/kernels/hc_prefill_nax_header.metal`

> **Format note:** `FAST8` (`I8-H128-B128H` `G=128` / `FAST8-B64` `G=64`) is pure `int8` weights (`[-127, 127]`) + `float16` weight scales (`[K/G, N]`) + `float32` activation scales (`[M, K/128]`) + `bf16`/`fp16`/`fp32` activations, plus `4/5/6/8`-bit affine up-projection weights (`uint32` packed, `bf16` scales/biases) in `hc_prefill_upmix_fast8.metal`. There is no `MXFP8` or `e8m0` scale path inside the `FAST8` files on `exp/feat/fast8`.

---

## 1. Machine-Checked Verification Output (`Lean 4.37.0`)

All three proof modules compile with **0 errors, 0 warnings, 0 `sorry`, 0 custom axioms** (**79 public theorems**, **91 theorems total** including private lemmas):

```text
$ lean --version
Lean (version 4.37.0, arm64-apple-darwin24.6.0, commit 8ace68f13a4e75a6379035dc8cb6366221ca8c1d, Release)

$ lean proof/fast8/Fast8BitLayout.lean
OK: Fast8BitLayout.lean (exit=0)

$ lean proof/fast8/Fast8BoundsAndSchedule.lean
OK: Fast8BoundsAndSchedule.lean (exit=0)

$ lean proof/fast8/Fast8ArithmeticAndFWHT.lean
OK: Fast8ArithmeticAndFWHT.lean (exit=0)
```

| File | Public Theorems | Total Theorems | Techniques |
| --- | ---: | ---: | --- |
| [Fast8BitLayout.lean](./fast8/Fast8BitLayout.lean) | 32 | 32 | `bv_decide` |
| [Fast8BoundsAndSchedule.lean](./fast8/Fast8BoundsAndSchedule.lean) | 26 | 31 | `omega`, `decide`, induction |
| [Fast8ArithmeticAndFWHT.lean](./fast8/Fast8ArithmeticAndFWHT.lean) | 21 | 28 | `bv_decide`, `omega`, `decide`, induction |
| **Total** | **79** | **91** | **0 `sorry`, 0 `axiom`, 0 errors** |

---

## 2. Real Bugs & Counterexamples Found (Machine-Checked)

### Bug 1 — Misaligned 8-Byte `*(const device half4*)` Loads on Non-4-Aligned `N` (UB / Alignment Fault)
- **Locations:**
  - `src/fast8_dense.zig:367` (`fast8_load_half4_safe`)
  - `src/fast8_dense.zig:390, 397, 550` (`fast8_fold_32x32` / `NAX_PREFILL_SOURCE`: `full_n = ALIGNED_N || (cols == 32)`)
  - `src/fast8_moe.zig:459, 468, 516` (`fast8_fold_tile` / `fast8_nax_sg_run`: `full_n = aligned_n || (cols >= 32)`)
- **What happens:** On every K-group iteration, `sc_ptr += N`. When `N > 32` and `N % 4 ≠ 0` (e.g., `N = 65` or `N = 5133`), interior tiles have `cols = 32` so `full_n` is `true`, and `fast8_load_half4_safe` also hits `c + 4 <= cols`. At `g = 1`, `sc_g + fn` is at 2-byte offset `2 * (N + n_col + fn)`, which is **not 8-byte aligned** for `const device half4*` (MSL `alignof(half4) == 8`). Note that the author *did* guard output `vec<T, 4>*` stores with `fast_col = ALIGNED_N || (cols == 32 && (N & 3) == 0)` (`fast8_dense.zig:628`, `fast8_moe.zig:654`), and `exp/research/dsv41-fast8-sspd1:1272` independently had to patch `fast8_dense.zig` with `aligned_sc`, while `exp/feat/fast8` (`fast8_dense.zig` & `fast8_moe.zig`) still omits it.
- **Lean proofs:** `half4_scale_misaligned_counterexample` (explicit `N = 65` & `N = 5133` counterexamples) and `half4_scale_aligned_iff` (proves alignment for all `g` iff `N % 4 = 0`).
- **Fix:** Guard `half4*` loads with `aligned_sc = ALIGNED_N || (cols == 32 && (N & 3) == 0)` (and gate `fast8_load_half4_safe` on `(N & 3) == 0`), or load via `packed_half4`.

### Bug 2 — `fast8_dense.zig` CPU Reference `roundToDtypeF32(.bfloat16)` Silently Corrupts NaNs into `+0.0` and `±Inf`
- **Location:** `src/fast8_dense.zig:1369-1371` (`const bf: u16 = @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);`)
- **What happens:** While exact for all non-NaN IEEE-754 `f32` values (`bf16_rne_exact_non_nan`), wrapping `u32` addition (`+%`) overflows negative quiet NaNs (`0xffff_8000..0xffff_ffff`) to `0x0000` (`+0.0f`), and truncates signaling NaNs such as `0x7f80_0001` / `0xff80_0001` to `0x7f80` / `0xff80` (`±Inf`).
- **Lean proofs:** `bf16_rne_neg_nan_wraps_to_pos_zero` (`0xffff_ffff ↦ 0x0000`, `0xffff_8000 ↦ 0x0000`) and `bf16_rne_pos_snan_becomes_inf` (`0x7f80_0001 ↦ 0x7f80`, `0xff80_0001 ↦ 0xff80`).
- **Fix:** Check `(bits & 0x7fff_ffff) > 0x7f80_0000` first and return quiet NaN `((bits >> 16) | 0x0040)`.

### Bug 3 — Silent NaN Swallowing in Dense & HC-Prefill Activation Quantizers (Inconsistent with `fast8_moe.zig`)
- **Locations:** `src/fast8_dense.zig:120-123` (`QUANT_A8_SOURCE`), `src/fast8_dense.zig:162-165` (`SWIGLU_QUANT_A8_SOURCE`), `src/kernels/hc_prefill_norm_fast8.metal:84-86, 140-142`, `src/kernels/hc_prefill_upmix_fast8.metal:134-136`.
- **What happens:** Unlike `fast8_moe.zig:95-104` (`fast8_quantize128_store`), which explicitly runs `simd_any(isnan(...))` and writes `scale = NAN`, the dense and HC-prefill quantizers omit the NaN guard. Under Apple GPU `maxNum` semantics, a single `NaN` lane is ignored by `simd_max` (or if all 128 values are `NaN`, `amax > 0.0f` is false and emits `scale = 0.0f, q = 0`), silently masking NaNs instead of propagating them. (Also minor: `hc_prefill_norm_fast8.metal:102` indexes `wi[token * HC + h]` in 32-bit `int` rather than `(long)token * HC + h` as used on every other address in the file.)

---

## 3. Concrete Optimization Insights Certified by Lean 4 Proofs

### Opt 1 — **Eliminate 2-Way Quarter-Warp Bank Conflicts in MoE Stage-1 TG Epilogue (`fast8_moe.zig:706-766`)**
- **Location:** `src/fast8_moe.zig:706-707, 711-712, 717, 751-754, 758-761, 766` (`FAST8_STAGE1_EPILOGUE_HEADER`).
- **Discovery:** The comment at `fast8_moe.zig:777` claims `"preserving 0 bank conflicts"`, but `moe_s1_swiz_current_has_quarter_warp_conflict` proves via `bv_decide` that `col4 ^ r0` suffers a **2-way bank conflict in every 8-lane quarter-simdgroup** (128 B TG transaction on 16-byte `float4` elements): lanes `(0,3)`, `(1,2)`, `(8,11)`, `(16,19)`, `(24,27)` collide on the same 4-bank group for every `n_grp` and `hi`!
- **Certified fix:** Change `col4 ^ r0` → `col4 ^ (r0 << 1)` on writes/RMWs and `simd_lid ^ (simd_gid & 7u)` → `simd_lid ^ ((simd_gid & 7u) << 1)` on reads.
- **Lean proofs:** `moe_s1_swiz_shift1_involutive`, `moe_s1_swiz_shift1_16rows_match`, `moe_s1_swiz_shift1_write_conflict_free`, `moe_s1_swiz_shift1_read_conflict_free` — proves exact bijection on `Fin 32` **and 0 bank conflicts across every 8-lane quarter-warp on both writes/RMWs and reads** (halving TG SRAM transactions in the fused Stage-1 epilogue!).

### Opt 2 — **Save 5 GPRs + 4 Clamps in `NAX_PREFILL` Inner K-Loop (`fast8_dense.zig:549-562`)**
- **Location:** `src/fast8_dense.zig:549-562` (`NAX_PREFILL_SOURCE`).
- **Certified proof:** `dense_rpad_props` + `prefill_full_m_and_clamps_redundant` prove that because every `QuantizedActivation` producer pads `RPAD` to a multiple of 64 with `RPAD ≥ M`:
  1. `full_m` (`row_base + 32 <= RPAD`) is **statically `true`** for every active tile (eliminating `r_lim` and the dynamic `tA` extent in `else`).
  2. All four `min(row_base + int(fm) + 8*k, RPAD - 1)` clamps (`lines 555-558`) are **dead code** (never clamp).
  3. The 4 separate 64-bit `xs0..xs3` pointers (**8 GPRs** live across the entire K-loop!) collapse to 1 base pointer `xs_base` + 1 stride `s8 = 8 * KG128` (**3 GPRs**), **saving 5 GPRs** across the K-loop (matching `fast8_moe.zig:528-531`!).

### Opt 3 — **Disable MPP `check_bounds` (`false`) on Full Tiles in `NAX_PREFILL` & MoE `fast8_nax_sg_run`**
- **Locations:** `src/fast8_dense.zig:565-570` (`if (full_m && full_n)` branch) and `src/fast8_moe.zig:498-503` (`if (full_n)` branch).
- **Certified proof:** `prefill_bounds_safe_general` (for dense `RPAD % 64 = 0`) and `moe_rpad_strictly_in_bounds` (for MoE `paddedRowsForNax`: `row_base + 32 ≤ moeRpad M` for all `row_base < M`) formally prove that **both `tA` and `tB` are 100% strictly in-bounds** on the full-tile fast paths. Passing `check_bounds = false` (6th arg of `matmul2d_descriptor`, already used in `NAX_VERIFY` at `fast8_dense.zig:443` and adopted in `exp/research/dsv41-fast8-sspd1:1254`) removes hardware/software edge-check overhead on every `32×32×32` NAX MMA.

### Opt 4 — **Replace 4× 64-bit SplitMix64 Hashes/Lane with 1 KiB `constant uint fast8_signs[256]` LUT**
- **Locations:** `src/fast8_dense.zig:47-53`, `src/fast8_moe.zig:38-44`, and both `hc_prefill_*_fast8.metal` kernels via `HAD128_HEADER`.
- **Certified proof:** `sm64_metal_eq_zig` + `sm64_lut_1kib_bijection_{left,right}` certify exact equivalence of a 1 KiB (`256 × u32`) constant-memory bit-packed LUT for all `k < 8192` (covering DeepSeek-V4.1 `K ∈ {2304, 5120}` and Qwen `H ∈ {2048, 2560, 4096}`), eliminating 4 × 64-bit SplitMix64 hashes per lane on every row (already validated in `exp/research/dsv41-fast8-sspd1:55-76`).

### Opt 5 — **Halve `xs` Loads on `G = 64` (`FAST8-B64`) & Remove Inner Branch in MoE Decode K-Loops**
- **`G = 64` (`fast8_dense.zig:586-587`, `fast8_moe.zig:527-531`):** `group64_to_act128_exact` (`(k/64)/2 = k/128`) shows consecutive even/odd weight groups `(2*g128, 2*g128+1)` reuse identical `xs0..xs3[g128]`. Pairing two `G = 64` steps per `g128` iteration halves `xs` memory loads (4 loads instead of 8 per 128 K).
- **MoE decode K-loops (`fast8_moe.zig:256-258, 312-314, 359-361`):** `moe_decode_loop_equiv` certifies replacing `for (k_blk = 0; k_blk < K; k_blk += 256) { k = k_blk + lane_k; if (k < K) ... }` with `for (int k = int(lane) * 8; k < K; k += 256)` — removing 1 inner branch and 1 live GPR (`k_blk`) per iteration.
- **MoE `grid_y` launch slack (`fast8_moe.zig:1137, 1189`):** `moe_total_tiles_tight_bound` proves `min(M, E) + (M - min(M, E)) / BM` is strictly tighter than `min(M, ceil(M/BM) + E - 1)` (eliminating up to `E / BM` empty TGs without ever dropping a tile).
- **Redundant bitmasks in `hc_prefill_nax_header.metal`:** `hcn_4bit_top_mask_redundant` (line 227, 231: `& 0xfu` on `uint16 >> 12`), `hcn_5bit_redundant_masks` (5 masks at lines 69-75 & 350-357), and `hcn_6bit_redundant_masks` (3 masks at lines 86-88 & 370-372) prove 9 byte-extract masks are provable no-ops.

---

## 4. Complete Theorem Inventory

### `Fast8BitLayout.lean` (32 public theorems)
1. `verify_eq_prefill_frag_coord` — `NAX_VERIFY` `(dy, dx)` ≡ `NAX_PREFILL` `(fm, fn)` bit-for-bit (`BitVec 5`).
2. `frag_coord_bounds` — `fm < 8`, `fn ≤ 12`, `fn % 4 = 0`.
3. `frag_coord_left_inv`, `frag_coord_right_inv` — exact bijection `BitVec 5 ↔ BitVec 3 × BitVec 2`.
4. `nax_16x32_bijection_left`, `nax_16x32_bijection_right` — exact bijection onto `16 × 32` tile (`NAX_VERIFY` / MoE `SG_M=16`).
5. `nax_32x32_bijection_left`, `nax_32x32_bijection_right` — exact bijection onto `32 × 32` tile (`NAX_PREFILL` / MoE `SG_M=32`).
6. `moe_s1_col4_left_inv`, `moe_s1_col4_right_inv` — exact bijection of 4 gate/up SGs onto 32 `float4` cols (128 elements).
7. `moe_s1_swiz_16rows_match`, `moe_s1_swiz_current_involutive` — writer-reader address agreement for `8rows`/`16rows`.
8. `moe_s1_swiz_current_has_quarter_warp_conflict` — **counterexample** proving 2-way quarter-warp bank conflict in `col4 ^ r0`.
9. `moe_s1_swiz_shift1_involutive`, `moe_s1_swiz_shift1_16rows_match`, `moe_s1_swiz_shift1_write_conflict_free`, `moe_s1_swiz_shift1_read_conflict_free` — **certified zero-conflict fix** `col4 ^ (r0 << 1)`.
10. `upmix_tg_idx_bijection_left`, `upmix_tg_idx_bijection_right` — exact bijection of `hc_prefill_upmix_fast8` `tile_tg[32 × 32]` (8,192 B).
11. `upmix_ht_loop_disjoint` — **data-race freedom** of omitting second barrier in `for (ht = 0..7)` loop.
12. `upmix_write_half_warp_conflict_free`, `upmix_read_half_warp_conflict_free` — 0 half-warp bank conflicts on both write/RMW and read.
13. `unpack4_bijection`, `hcn_4bit_top_mask_redundant` — 4-bit nibble packing bijection + redundant top mask.
14. `unpack5_bijection`, `hcn_5bit_redundant_masks` — 5-bit (40-bit ↔ 8×5b) bijection + 5 redundant masks.
15. `unpack6_bijection`, `hcn_6bit_redundant_masks` — 6-bit (24-bit ↔ 4×6b) bijection + 3 redundant masks.
16. `unpack8_bijection` — 8-bit `uint32` ↔ `uchar4`/`char4` bijection.
17. `bf16_rne_exact_non_nan` — exact IEEE-754 RNE for all non-NaN `f32` bit patterns (`≤ 0x7f80_0000`).
18. `bf16_rne_neg_nan_wraps_to_pos_zero`, `bf16_rne_pos_snan_becomes_inf` — **bug counterexamples** in `fast8_dense.zig:1370`.

### `Fast8BoundsAndSchedule.lean` (26 public theorems + 5 private lemmas)
1. `strip_h_pos`, `strip_swizzle_in_bounds`, `strip_swizzle_left_inv`, `strip_swizzle_right_inv` — complete bijection & zero div-by-zero proof of `SWZ=64` strip swizzle (`fast8_dense.zig:530-535`) for all `n_tiles, m_tiles ≥ 1` including non-64-aligned tail strips.
2. `dense_rpad_props`, `prefill_full_m_and_clamps_redundant` — proves `full_m` always true and `r0..r3` clamps dead code.
3. `verify_bounds_safe`, `prefill_bounds_safe_general`, `dsv41_and_tail_dims_valid` — zero-OOB proofs for all `M, N, K` + explicit DeepSeek-V4.1 (`5120×2304`, `2304×5120`, `1280×5120`, `512×5120`) and tail `N ∈ {1, 33, 37, 63, 65, 5133}`.
4. `half4_scale_misaligned_counterexample`, `half4_scale_aligned_iff` — **real bug proof** & exact alignment condition `N % 4 = 0`.
5. `gemv_w8a16_group_uniform`, `gemv_w8a16_partition`, `stride8_group_uniform`, `group64_to_act128_exact`, `moe_decode_loop_equiv` — W8A16/W8A8 group uniformity, K-partitioning, and decode branch elimination.
6. `moe_rpad_strictly_in_bounds`, `moe_total_tiles_le_M`, `moe_grid_y_never_drops_tiles`, `moe_total_tiles_tight_bound`, `moe_schedule_tile_valid`, `moe_bm64_multipass_partition`, `moe_stage1_pad_zero_bijection` — complete MoE padding, scheduler, tile-count upper bound, multi-pass, and pad-zeroing proofs.
7. `hc_norm_fast_path_bounds`, `hc_norm_slow_path_addr_equiv`, `hc_upmix_fast8_bounds` — complete bounds & alignment proofs for `hc_prefill_norm_fast8.metal` and `hc_prefill_upmix_fast8.metal`.

### `Fast8ArithmeticAndFWHT.lean` (21 public theorems + 7 private lemmas)
1. `i8_mul_bounds`, `i8_wire_mul_bounds`, `macSum_i8_bounds`, `macSum_wire_bounds` — exact signed `int8` (incl. `-128 * -128 = 16384`) and wire-contract (`[-127, 127]`) MAC bounds.
2. `nax_acc_int32_safe_and_fp32_exact`, `nax_acc_wire_tight_bounds`, `w8a8_fallback_dot8_safe` — proves `|acc| ≤ 2,097,152 = 2^21` (1024× below `INT32_MAX` AND strictly inside `[-2^24, 2^24]`, certifying **0-ULP bit-exact `int32 → float32` conversion**!).
3. `int16_acc_overflow_counterexample` — proves `int16` overflows on just 3 MACs (`48,387 > 32,767`).
4. `quant_fp32_rounding_never_hits_128` — exact integer proof (`2·127·(2^24+1) < 255·(2^24-1)`) that finite FP32 quantization never emits `int8(-128)`.
5. `denseInLane4_eq_stage2_stage1`, `fwht128_dense_eq_moe` — algebraic identity of Dense & MoE 128-point SIMD FWHT butterflies.
6. `fwhtStage_involution`, `fwhtStage_scale`, `fwhtStage_comm`, `fwht128_involution`, `fwhtStage_dot_preserve`, `fast8_rotation_exact_dot_and_inverse`, `fwht128_basis_eq_hadamard` — exact Walsh-Hadamard matrix equivalence (`H[i,j] = (-1)^popcount(i & j)`), involution (`H128² = 128·I`), Parseval dot-product preservation (`⟨R x, R w⟩ = 128⟨x, w⟩`), and `DEQUANT_ROWS_SOURCE` exact inverse (`S·H128·H128·S = 128·I`).
7. `sm64_metal_eq_zig`, `sm64_lut_1kib_bijection_left`, `sm64_lut_1kib_bijection_right` — bit-exact SplitMix64 Metal↔Zig agreement and 1 KiB LUT bijection for `k < 8192`.
