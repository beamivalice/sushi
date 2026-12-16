# Track 2 (`lean-spec1-bits`) — `SPEC1-W15` Codec Bit-Unpack, Hash-Mask LUT, FP16 Bounds & Hadamard Butterfly Formal Verification Report

**Target snapshot:** `sushi` `origin/main` (`c64dbc6b7b`, inspected strictly read-only)  
**Verifier:** Lean `4.37.0` (`arm64-apple-darwin24.6.0`, `lean`, pure core + `Std.Tactic.BVDecide`)  
**Totals:** **98 machine-checked theorems** across **3 `.lean` modules** — **`0` errors, `0` warnings, `0` `sorry`, `0` `admit`, `0` custom axioms**.

---

## 1. Machine Verification Summary

Exact `lean` run output:

```text
=== Verifying TrellisBits.lean ===
real 2.64
user 5.25
sys 0.24
exit=0
=== Verifying HashMaskTable.lean ===
real 0.93
user 1.36
sys 0.20
exit=0
=== Verifying Hadamard.lean ===
real 0.94
user 1.51
sys 0.29
exit=0
=== Sorry/Admit/Axiom Check ===
CLEAN: 0 sorry, 0 admit, 0 axiom
```

| File | Theorems | Scope |
|---|---|---|
| `TrellisBits.lean` | 33 | 15/16-bit trellis shift-register extraction (`W15`, all 57 even rates `N ∈ [16..128]`), `packStates` inverse, `exl3_pair_window` / `exl3_lane` / `nax_wfrag_k` / `smat_group` bounds, 2-adic shift bound, `layout.zig` `tileMajor` bijection, W15 optimization certificates |
| `HashMaskTable.lean` | 22 | `Decode.hashMask`, `spec1-w15` 57-row LUT indexing & bounds, 2 proved bug/contract counterexamples, odd-multiplier injectivity, exact IEEE-754 FP16 value semantics (zero NaN/Inf, `< 4.0` bound, exact `EXL3_FOLD4096`), `suh`/`svh` `xor 0x8000` sign-flip, `bf16PreScaled` simplification, `nax_pack_i8_4` magic-bias INT8 packing (`0.375h` vs `1536.0h`) |
| `Hadamard.lean` | 43 | General Sylvester $H_{2^k}$ symmetry & orthogonality (`H16^T * H16 = 16 * I`, `H128^T * H128 = 128 * I`), exact Metal `simd_shuffle_xor` butterfly equivalence (`H16`, `exl3_h128`, `exl3_finish4`), `project == reconstructPublic` bilinear identity, `LANE_ORDER_SLOT` / `tensorCorePerm` / 3 threadgroup XOR swizzle bijections |

---

## 2. Bugs & Contract Counterexamples Found (Machine-Checked)

### Bug B-1 — Guaranteed Null-Unwrap Panic in `expert_exl3.zig:1066-1076`
- **Theorem:** `Sushi.Spec1.HashMaskTable.bug_expert_exl3_1069_as_spec1_returns_none` (`HashMaskTable.lean:287`)
- **Location:** `src/exl3/expert_exl3.zig:1066-1076` (`test "exl3 std1 decodes as spec1 does with the same pair at every rate"`) vs `expert_exl3.zig:237-243` & `codebook_tables.zig:261-274`.
- **Root Cause:**
  ```zig
  const std1 = Decode.tabled(.std1, .w15); // table = indexOf("std1") = 3
  const as_spec1: Decode = .{ .codebook = .spec1, .window = .w15, .table = std1.table };
  ...
  try t.expectEqual(hm, as_spec1.hashMask(.{ .n = n }).?); // <-- PANIC: null unwrap!
  ```
  `Decode.hashMask` calls `codebook_tables.tabledPairFor(3, .spec1, rate)` → `tableAt(3, .spec1)`, which checks `tables[3].codebook == .spec1`. Since `tables[3].codebook == .std1 ≠ .spec1`, `as_spec1.hashMask` returns **`null` for every rate `n`**, causing `.?` at line 1074 to trap whenever that test runs.
- **Fix:** Either test `Decode.hashMask` with a `spec1` table (or compare `decodeHashMask(cw, hm)` directly) rather than passing `std1.table` under `.codebook = .spec1`.

### Contract Gap B-2 — `Rate.in` Accepts Odd Rates Rejected by `Table.row`
- **Theorem:** `Sushi.Spec1.HashMaskTable.bug_rate_in_accepts_odd_rate_17` & `rate_in_iff_rowIdx_when_even` (`HashMaskTable.lean:295-307`)
- **Location:** `src/exl3/expert_exl3.zig:282-285` (`Rate.in`) vs `src/exl3/codebook_tables.zig:51-66` (`Table.row`, `Table.rates`).
- **Root Cause:** `Rate.in` tests `(rates >> @intCast(self.n / 2)) & 1 == 1` without checking `self.n % 2 == 0` (or `self.n < 256`, where `@intCast` to `u7` traps). For every odd `n ∈ {17, 19, ..., 129}` (e.g., `n = 17`), `Rate.in(spec1_w15.rates())` returns **`true`** even though `spec1_w15.row(.{ .n = 17 })` returns **`null`**. Currently masked in `Layout.add` (`layout.zig:106-108`) only because `kFromPackedDim` checks `packed_hw % 2 == 0` first.
- **Fix:** Guard `if (self.n % 2 != 0 or self.n >= 256) return false;` inside `Rate.in`.

---

## 3. Concrete Metal / Zig Optimization Opportunities (Machine-Certified)

| ID | Target `file:line` | Certified Theorem(s) | Concrete Optimization & Impact |
|---|---|---|---|
| **O-1** | `src/exl3/kernels_source_f16.zig:87-88, 139-140, 347-348`; `src/exl3/project_rows_source.zig:294, 450`; `src/exl3/kernel_source.zig:290, 342, 379`; `src/tensor/metallib_exl3_common.zig:372, 458` | `double_mask_w15_redundant`, `double_mask_all_narrow_windows_redundant` | **Eliminate double codeword masking:** Call sites mask `cw & uint2(EXL3_WIN_MASK_N(N))` (`0xFFFFu`), and `exl3_unscaled_n` immediately masks `cw &= uint2(0x7FFFu)` (for `W15`, or `FC_I` for all windows in metallib). Removing the outer mask at callers (or defining `EXL3_WIN_MASK` to `win.mask()` and dropping the inner mask when `EXL3_WIN_MASK` is exact) eliminates redundant `AND` ops in the inner weight-decode loop and prevents missed folding if inlining heuristics change. |
| **O-2** | `src/exl3/kernels_source_f16.zig:534` (`nax_wfrag_k`) | `w15_n60_fits_3word_nax`, `w15_exact_boundary_rates` | **Extend 3-word / 2-funnel NAX fast path to `N = 60` (K = 3.75 bpw) under `W15`:** `N <= 58u` is forced by `W + s0 + 16 = 65 > 64` at `N = 60`. Under `W15`, `W + s0 + 15 = 64 ≤ 64` for both `b ∈ {0, 1}`! Changing the cutoff to `W + max(s0) + EXL3_ACTUAL_WIDTH <= 64` upgrades `N = 60` from 4 loads + 3 funnels to **3 loads + 2 funnels** per tile per lane. |
| **O-3** | `src/exl3/kernel_source.zig:206` (`exl3_pair_kind` / `exl3_lane`) | `w15_n38_fits_u32_lane`, `w15_exact_boundary_rates` | **Upgrade `exl3_lane` at `N = 38` (K = 2.375 bpw) from `ulong` to `uint` under `W15`:** `exl3_lane_sh(38, 0) + 16 = 33 > 32`, but `+ 15 = 32 ≤ 32`. Using actual window width `15` cuts `exl3_lane_bits<38>` from 64-bit `ulong` to **single 32-bit `uint`** (halving register width and using 32-bit shifts). |
| **O-4** | `src/exl3/kernel_source.zig:222` (`exl3_lane`) & `src/exl3/kernels_source_f16.zig:214` (`smat_group`) | `w15_n110_n112_fit_u64_lane`, `w15_exact_boundary_rates` | **Upgrade `N = 110` (K = 6.875) AND integer `K = 7` (`N = 112`) from `uint3` to `ulong` under `W15`:** Both have `sh0 = 49`, so `sh0 + 16 = 65 > 64` (`wide = true`, `uint3`), whereas `sh0 + 15 = 64 ≤ 64` fits cleanly in **64-bit `ulong`** (saving a 3rd word register and branchy `sh <= 48` word select per codeword). |
| **O-5** | `src/exl3/kernel_source.zig:225` (`exl3_lane`) & `src/exl3/kernels_source_f16.zig:221` (`smat_group`) | `w15_drop_4th_word_rates`, `lane_shift_2adic_bound` | **Eliminate 4th L1 word load & 3rd 64-bit funnel at `N = 114, 116, 120` (K = 7.125, 7.25, 7.5) under `W15`:** `sh0 + 15 ≤ 64 + min(low, 32)` holds at all three rates while `sh0 + 16` exceeds it, flipping `full` / `need4` from `true` to **`false`** (3 loads + 2 funnels instead of 4 loads + 3 funnels). |
| **O-6** | `src/exl3/kernels_source_f16.zig:149, 204` (`smat_split`, `smat_group`) | `w15_smat_rate_savings` | **Single-window `smat_group` at `N = 38` & 2-window at `N = 86` under `W15`:** Parameterizing the `<= 16u` threshold by `32u - EXL3_ACTUAL_WIDTH` (`17u` for `W15`) sets `L = 7` at `N = 38` (eliminating the second `exl3_window` call `hi` completely — **50% fewer loads/funnels**) and keeps `N = 86` in the 2-window branch instead of the 3-word branch. |
| **O-7** | `src/exl3/kernels_source_i8.zig:279-282, 360-363, 457-460`; `src/exl3/rate_groups_kernels.zig:1359` (`bf16PreScaled`) | `bf16_prescale_opt_and_exact` | **Simplify BF16 `2^64` pre-scale normal branch from 5 ops to 2 vectorizable ops:** Under `a = u & 0x7FFF < 0x0E00`, `((u & 0x8000u) << 16u) | ((a + 0x2000u) << 16u)` is **bit-identical** to `(u + 0x2000u) << 16u` (zero carry into sign bit 15, exact `+64` exponent shift). Saves 3 integer ALU ops per lane element (12 ops per `float4`) and vectorizes directly over `uint4`. |
| **O-8** | `src/exl3/kernels_source_f16.zig:897-945, 1034-1060, 1107-1360` (`PREPARE_SOURCE`, `MID_SOURCE`, `MID_MULTI_SOURCE`, `REDUCE_SOURCE`) | `metal_h128_strided_eq_contiguous`, `metal_exl3_h128_eq_H128`, `metal_exl3_finish4_eq_H128` | **Vectorize strided `H128` kernels to coalesced `half4`/`float4` `exl3_finish4` layout + hoist `sc` into cached `shg`/`shu`/`svh`:** Since `H_4 ⊗ H_{32} = H_{32} ⊗ H_4 = H_{128}` identically, switching strided `(lane, lane+32, lane+64, lane+96)` loads + 4x scalar `simd_shuffle_xor` to contiguous `lane * 4 + {0..3}` `half4`/`float4` loads + `float4` `simd_shuffle_xor` (as `FINISH_SOURCE` and `PREPARE_I8_SOURCE` already do) preserves the exact linear operator while coalescing memory transactions. Furthermore, in `MID_MULTI_SOURCE` (`1226-1270`) and `FINISH_SOURCE` (`1082-1093`), hoisting `* sc` into the `if (eid != prev_eid)` scale cache eliminates 4–8 FP32 multiplies per row (exact over $\mathbb{R}$, $\le 1$ ULP FP32 reassociation). |

---

## 4. Complete Verified Theorem Inventory

### A. `TrellisBits.lean` (33 theorems)
- **Rate geometry & disjoint bit partition:** `totalBits_eq_32_words`, `bitEnd_mono`, `bitEnd_255`, `freshBits_bounds` (`1 ≤ freshBits ≤ 8`), `bitEnd_strict_mono`, `sumFresh_eq_bitEnd`, `sumFresh_256` (`∑ freshBits = 16*n`), `bitEnd_add_16`, `bitEnd_add_8`.
- **Exact `packStates` ↔ `unpackTile` / `exl3_pair_window` inverse:** `packStates_bit_pos`, `wordFromStream_getLsbD`, `packStates_reassembled_eq_wordFromStream`, `funnel32_getLsbD`, `pairWindow_bounds` (`i0 < W`, `i1 < W`, `sh < 32`, `1 ≤ fresh ≤ 8`, `j1 - j0 ∈ {0, 1}`), `stream_word_bit`, `unpackTile_exact_inverse` (universally quantified over all valid rates `n`, all `thread < 128`, all `w ≤ 16` including `w = 15`, and arbitrary tile bitstreams `bs`).
- **GPU lane / NAX / SMAT bit-extraction safety across all 57 even rates:** `lane_shift_2adic_bound` (via `bv_decide`), `allRates_valid`, `exl3_lane_end_identity`, `exl3_lane_all_57_rates_safe`, `nax_wfrag_k_all_57_rates_safe` (covering specialized `N ∈ {32, 64, 80, 96, 128}` and all 3 generic funnel tiers `N ≤ 58`, `58 < N ≤ 98`, `98 < N ≤ 126`), `smat_group_all_57_rates_safe`.
- **W15 optimization certificates:** `double_mask_w15_redundant`, `double_mask_all_narrow_windows_redundant`, `w15_n60_fits_3word_nax`, `w15_n38_fits_u32_lane`, `w15_n110_n112_fit_u64_lane`, `w15_drop_4th_word_rates`, `w15_smat_rate_savings`, `w15_exact_boundary_rates`.
- **`layout.zig` `tileMajor` / `tileMajorInverse`:** `tileMajor_bounds` (zero OOB), `tileMajor_injective` (exact bijection & mutual inverse).

### B. `HashMaskTable.lean` (22 theorems)
- **Window & LUT indexing:** `window_bits_fromBits_roundtrip`, `window_w15_mask`, `w15Pairs_length` (`57`), `spec1_w15_lut_bounds`, `spec1_w15_rowIdx_lt_57`, `decodeHashMask_spec1_bounds`.
- **Proved bug & contract counterexamples:** `bug_expert_exl3_1069_as_spec1_returns_none`, `bug_rate_in_accepts_odd_rate_17`, `rate_in_iff_rowIdx_when_even`.
- **All 57 `spec1-w15` row invariants:** `spec1_w15_all_57_mult_odd`, `spec1_w15_all_57_masks_exp_le_3`, `odd_mult_injective` (algebraic `Nat.Coprime` proof: zero pre-mask collisions across all $2^{15}$ states), `hashMask_zero_cw`.
- **Exact IEEE-754 FP16 value & `EXL3_FOLD4096` proofs:** `masked_halves_exp_le_3` (zero NaN/Inf across all $2^{15}$ / $2^{32}$ states), `f16_exp_le_3_mag_bound` (`|h| ≤ 2047 · 2^-22 < 2^-11`), `spec1_w15_universal_weight_bound` (`|lo + hi| < 2^-10`, `|4096*(lo + hi)| < 4.0`), `fold4096_exact_normal_fp16` (100% zero-rounding, zero-overflow, normal output with `3 ≤ exp ≤ 16`).
- **Sign-flip, BF16 pre-scale & magic-bias INT8 packing:** `f16_xor_sign_fields`, `f16_xor_sign_negates`, `f16_suh_sign_xor`, `bf16_prescale_opt_and_exact` (`bv_decide`), `nax_pack_i8_magic_bias_exact` (universally quantified over all `r ∈ [-127, 127]`, proving `0.375h` folded and `1536.0h` unfolded produce identical exact two's-complement `int8(r)` low bytes).

### C. `Hadamard.lean` (43 theorems)
- **Sylvester Hadamard orthogonality & involution:** `hadEntry_symm`, `sylvester_orthogonality` (general $H_{2^k}^T H_{2^k} = 2^k I$), `H16_transpose_mul_self` (`H16^T * H16 = 16 * I`), `H128_transpose_mul_self` (`H128^T * H128 = 128 * I`), `hadMulVec_involution`, `H16_involution`, `H128_involution`.
- **Metal `simd_shuffle_xor` butterfly proofs:** `and_two_pow_eq_zero_iff_testBit`, `butterflyStage_shift`, `butterflySeq_shift`, `butterflySeq_eq_hadMulVec`, `butterflyStage_comm`, `metal_h16_eq_sylvester`, `inRegH4_eq_stages_5_6`, `inRegH4_eq_stages_0_1`, `metal_exl3_h128_eq_H128`, `butterflyStage_stride4`, `metal_exl3_finish4_eq_H128`, `metal_h128_strided_eq_contiguous`.
- **EXL3 bilinear reconstruction:** `exl3_project_eq_reconstructPublic_gen`, `exl3_project_eq_reconstructPublic`.
- **Permutations & threadgroup XOR swizzles:** `laneOrderSlot_bijective`, `tensorCorePerm_bijective`, `tg_xor_swizzles_exact_involutions` (covering `denseI8FastFusedSource`, `ROWS_NAX_CHUNK_OPEN`, and `ROWS_NAX_BODY` write-slot vs read-lane inverses).
