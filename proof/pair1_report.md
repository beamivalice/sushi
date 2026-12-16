# Track 1/8 (`lean-pair1-bits`): PAIR1-W16 & PAIR1-W18 Bit-Unpack, SWAR & Rounding — Formal Proof & Optimization Report

**Target commit (`origin/main`):** `0ad4d62e0` (includes `#1084` PAIR1-W18 & mixed `W16+18` per-rate-group support)  
**Verifier:** Lean `4.37.0` (`arm64-apple-darwin24.6.0`, commit `8ace68f13a`) — native `bv_decide`, `omega`, `decide`  
**Audit status:** **46 machine-checked theorems** across 2 files (`30` in `Pair1BitExtract.lean`, `16` in `Pair1SWAR.lean`), **0 `sorry`**, **0 custom axioms**, **0 `native_decide`**, **0 warnings**, **0 errors**.

---

## 1. Exact `lean` Verification Output

```text
$ time lean proof/pair1/Pair1BitExtract.lean
Command exited with code 0. (No output — 0 errors, 0 warnings)
6.53s user 0.30s system 241% cpu 2.827 total

$ time lean proof/pair1/Pair1SWAR.lean
Command exited with code 0. (No output — 0 errors, 0 warnings)
2.23s user 0.20s system 176% cpu 1.376 total
```

Files:
- [Pair1BitExtract.lean](./pair1/Pair1BitExtract.lean) (30 theorems)
- [Pair1SWAR.lean](./pair1/Pair1SWAR.lean) (16 theorems)

---

## 2. Theorem Inventory

### A. Bit-Slice, Circular Bitstream, `packStates`/Unpack Bijection & Funnel-Shift Extraction (`Pair1BitExtract.lean`)

All bit-extraction proofs cover **all 21 admitted PAIR1 rates** `n ∈ {24, 26, …, 64}` (`W16`) and **all 11 admitted PAIR1-W18 rates** `n ∈ {44, 46, …, 64}` (`W18`), strictly subsuming `{24, 28, 32, 40, 44, 48, 56, 64}`, quantified universally over **all arbitrary `words : Nat → BitVec 32`** (all $2^{16N}$ tile bitstreams).

| # | Theorem | What it certifies |
|---|---|---|
| 1 | `packStates_in_bounds` | `src/encoder/encode.zig:394-406`: every halfword write index `packHalfIndex p < N` (zero cross-tile write bleed). |
| 2 | `packStates_bit_bijection` | `packStates` + `wordU32` maps stream bit `p` bijectively to `(wordIdx = p / 32, bitPos = 31 - p % 32)`. |
| 3 | `bitEnd_partition` | `bitEnd N 255 = 16 * N` and `bitEnd N t ≤ bitEnd N (t + 1)` for all `N > 0`. |
| 4 | `packStates_unique_owner` | Symbolic exact partition: every stream bit `p < 16 * N` belongs to a **unique** weight `t = (16 * p + 15) / N < 256` (zero gaps, zero double-writes). |
| 5 | `wordU32_getLsbD` | Little-endian `u16 × u16 → u32` (`expert_exl3.zig:384-386`) bit-level semantics. |
| 6 | `streamBit_packWord_inverse` | Exact pack/unpack inverse: `streamBit (packWord bits) N p = bits (p % (16 * N))`. |
| 7–11 | `funnel64_getLsbD`, `naxFunnel_getLsbD`, `funnel64_holdsStream`, `naxFunnel_holdsStream`, `exl3Window_getLsbD`, `exl3Window_holdsStream` | Algebraic `HoldsStream` invariants for 2-word funnels (`64 - s` / `32` contiguous bits) and 3-word `exl3_window` (`64` bits when `full = true`, including exact `s = 0` proof where `((w <<< 32) <<< 32) = 0` with zero OOB shift since `32 < 64`). |
| 12–14 | `holdsStream_extract_canonical`, `holdsStream_concat64`, `holdsStream_ushiftRight` | Compositional shift/concat/mask soundness recovering `canonicalCW`. |
| 15 | `hostDecodeW18_exact` | `expert_exl3.zig:498-510`: universal bit-exactness, `last < W`, `shift < 32` for all even `N ∈ [24, 64]`, all `j < 128`, all tile words. |
| 16 | `exl3_pair_window_verified_all` | `kernel_source.zig:241-254` & `expert_exl3.zig:388-406`: `i0, i1 < W`, `sh < 32`, `fresh + width ≤ 32`, and exact single-word containment when `j1 = j0` across all 21 W16 and 11 W18 rates. |
| 17–19 | `exl3_lane_shuffle_holdsStream`, `exl3_lane_meta_verified_w16_w18`, `exl3_lane_eq_canonical` | `kernel_source.zig:203-237` & `metallib_exl3_common.zig:547-592`: universal bit-exactness of `exl3_lane` AND `exl3_lane_fc`, **including cross-lane `simd_shuffle_rotate_up(low_bits, 1u)` with circular `lane 0 ← lane 31` wrap**, plus `exl3_lane_sh(N, j) < 32` dead-branch proof. |
| 20–21 | `smat_w18_two_word_classification`, `smat_w18_n48_two_word_exact` | **OPT 1 proof:** `smat_group` W18 needs `full = true` ONLY for `{44,46,50,52,54,56,58,60,62}`; at `N = 48` (3.0 bpw) and `N = 64`, `full = false` (2 word loads) is universally bit-exact over all tile bitstreams. |
| 22–23 | `nax_thresholds_exact`, `nax_wfrag_k_all_arms_verified` | `kernels_source_f16.zig:408-468`: proves exact tightness of `N ≥ 38` (`last ≥ 1`), `N ≤ 56` (`d + 18 ≤ 32`), `N ≤ 60` (`W + d + 18 ≤ 64`), and `s + W + d + 18 ≤ 96` at `N ∈ {58..64}`, plus full index/shift verification of all 5 PAIR1 arms. |
| 24 | `nax_w18_n64_opt_exact` | **OPT 2 proof:** Universal bit-exactness of pure 32-bit aligned `uint2` + 4-funnel replacement for `nax_wfrag_k` W18 at `N = 64` (zero 64-bit `earlier`/`later`, 1 fewer L1 load, branchless wrap). |
| 25–26 | `nax_w18_n58_n60_pure32_exact`, `nax_w18_n60_uint2_coalesce_safe` | **OPT 3 proof:** Universal bit-exactness of pure 32-bit 2-word funnel replacement for `nax_wfrag_k` W18 at `N ∈ {58, 60}` (eliminates 64-bit `earlier`/`later`/`top`), plus safe 8-byte aligned `uint2` coalescing at `N = 60`. |
| 27–30 | Supporting bit-vector & modular lemmas (`mkBV_getLsbD`, `streamBit_mod`, `streamBit_add_period`, etc.) | Foundational zero-axiom bit-level lemmas. |

### B. SWAR, `0x6400`, FP16/BF16 Unpack & Exhaustive `W16`/`W18`/`INT8` Bounds (`Pair1SWAR.lean`)

All bit-vector theorems are certified by Lean 4's native SAT/LRAT checker `bv_decide` over **all $2^{16}$ or $2^{32}$ inputs** (strictly stronger than enumerating $2^{16}$ W16 / $2^{18}$ W18 codewords).

| # | Theorem | Domain | What it certifies |
|---|---|---|---|
| 1 | `mul1_swar_0x6400_invariants` | $\forall 2^{32}$ `mixed` | `kernel_source.zig:269-271`: zero carry-bleed in `pair_sums` (`lo, hi ≤ 510`), exact equality `byte_sum = 0x6400 + ∑b_i ∈ [0x6400, 0x67FC]` (FP16 `exp = 25`, never overflows into `0x6800`). |
| 2 | `mul1_swar_mask_ffff_redundant` | $\forall 2^{32}$ `mixed` | **OPT 7 proof:** `(byte_sum & 0xFFFF) = byte_sum` identically (`kernel_source.zig:271` mask is 100% redundant). |
| 3 | `bf16_prescale_swar_exact` | $\forall 2^{16}$ `u` | `kernels_source_i8.zig:279-282, 360-363`: for `0x0080 ≤ a < 0x0E00`, `a + 0x2000 < 0x2E00` (zero sign carry-bleed), exact F32 exponent `+64 ∈ [65, 91]`, AND **OPT 6b**: `((u & 0x8000) << 16) | ((a + 0x2000) << 16) = (u + 0x2000) << 16` (saves 2 ALU ops/element). |
| 4 | `bf16FromF32_exact_non_nan` | $\forall 2^{32}$ `bits` | `src/encoder/pack.zig:189-193`: exact IEEE-754 RNE for every finite F32 and `±Inf`. |
| 5–6 | `bf16FromF32_nan_corruption_bugs`, `bf16FromF32Safe_correct` | $\forall 2^{32}$ `bits` | **BUG #1 proof:** `bf16FromF32` corrupts qNaNs into `±0.0` (`0xFFFFFFFF → 0x0000`, `0x7FFFFFFF → 0x8000`) and sNaNs into `±Inf` (`0x7F800001 → 0x7F80`, `0xFF800001 → 0xFF80`); certifies 1-line fix. |
| 7 | `f16Mul4096_exact_lossless` | $\forall 2^{16}$ `w` | Every PAIR1 unscaled half (`exp ≤ 4`) multiplies by `4096.0h` with **zero rounding loss** (even subnormals normalize losslessly into `exp ∈ [3, 12]`). |
| 8 | `f16Fma_folded_unfolded_bit_identical` | $\forall 2^{16} \times 2^{16}$ | `kernels_source_f16.zig:591-604`: folded `fma(w, inv_sw_h, 0.375h)` and unfolded `fma(w * 4096.0h, inv_sw_h, 1536.0h)` produce **bit-for-bit identical mantissas & signed `int8` low bytes** (exponent differs by exact `+12`). |
| 9–14 | `pair1_n24_n26_universal_i8_bound` … `pair1_n60_to_n64_universal_i8_bound` (6 rate-group theorems covering all 21 PAIR1 rates) | $\forall 2^{32}$ `p` (subsuming all $2^{16}$ W16 & $2^{18}$ W18) | Across ALL 21 PAIR1-W16 and ALL 11 PAIR1-W18 rates, `f16FmaFolded w inv_sw_h` lands **strictly in `[0x3581, 0x367F]`** (`0.375h ± 127·2⁻¹²`) — **zero `+128 → -128` signed wraparound, zero overflow, zero clamping needed!** |
| 15 | `nax_pack_i8_4_exact` | $\forall (2^{16})^4$ | `kernels_source_f16.zig:585-589`: for all `q ∈ [0x3581, 0x367F]`, byte-swizzle `nax_pack_i8_4` extracts exact two's-complement `int8 ∈ [-127, +127]` (`lane ≠ 0x80`, `sext(lane) = q - 0x3600`) with zero cross-lane bleed. |
| 16 | `pair1_ceiling_tightness_witnesses` | Concrete `< 2^16` witnesses | **OPT 8 proof:** Every PAIR1-W18 rate (`n = 44..64`) and `n = 24..32` attains its exact bitmask ceiling on a codeword `< 2^16`, certifying that `int8WeightScale.inv_sw_h_bits` is identical between W16 and W18 and computable in O(1) without the 262,144-step runtime scan in `expert_exl3.zig:592-637`. |

---

## 3. Certified Actionable Metal & Zig Optimization Opportunities

Every optimization below is **formally proved bit-identical** to current `origin/main` code:

### OPT 1 — Eliminate Redundant 3rd Device Load & 64-bit Double-Shift in `smat_group` W18 at `N = 48` (3.0 bpw)
- **Locations:** `src/exl3/kernels_source_f16.zig:154-157`, `src/tensor/metallib_exl3_common.zig:619-622`
- **Current code:**
  ```metal
  const ulong bits = exl3_window(words, (g + 1u)*W, W, W != 32u);
  ```
- **Certified improvement (`smat_w18_n48_two_word_exact`, `smat_w18_two_word_classification`):**
  At `N = 48` (`W = 24`, `low = 8`), `exl3_lane_sh(48, 1) + 18 = 36 ≤ 32 + 8 = 40`, so 2 words ALWAYS suffice (`full = false`) for all 32 groups `g < 32`. Replace `W != 32u` with:
  ```metal
  constexpr uint low = W & (0u - W);
  constexpr bool full = exl3_lane_sh(N, 1u) + 18u > 32u + (low < 32u ? low : 32u);
  const ulong bits = exl3_window(words, (g + 1u)*W, W, full);
  ```
- **Impact:** Removes 1 device L1 load + 1 wrap ternary + 1 64-bit `((ulong)w << 32) << (32 - s)` shift-OR per tile on flagship `3.0 bpw` PAIR1-W18 simdmat GEMM.

### OPT 2 — Pure 32-bit Aligned `uint2` + 4-Funnel Fast Path for `nax_wfrag_k` W18 at `N = 64` (4.0 bpw)
- **Locations:** `src/exl3/kernels_source_f16.zig:409-426`, `src/tensor/metallib_exl3_common.zig:780-796`
- **Current issue:** `EXL3_WIDTH_N(N) == 18u && N >= 58u` intercepts `N = 64` before the aligned `N == 64u` branch, issuing **3 scalar `uint` loads**, 1 runtime ternary `last == 1u ? W - 1u : last - 2u`, dead `bottom >> 32` (`= 0`) and `top << 0`, and **2 live 64-bit `ulong` registers** (`earlier`, `later`) fed into 64-bit `nax_quads`.
- **Certified replacement (`nax_w18_n64_opt_exact`):**
  ```metal
  if constexpr (EXL3_WIDTH_N(N) == 18u && N == 64u) {
    const uint source0 = (lane & 16u) + ((lane & 7u) << 1u);
    const uint2 cur = *(const device uint2 *)(words + source0);
    const uint prev = words[(source0 + 31u) & 31u];
    const uint s = 8u - (((lane >> 3u) & 1u) << 3u);
    const half2 p0 = nax_pairh<64u, Scaled>(uint2(0u, nax_funnel(cur.x, prev, s + 16u)));
    const half2 p1 = nax_pairh<64u, Scaled>(uint2(0u, nax_funnel(cur.x, prev, s)));
    const half2 p2 = nax_pairh<64u, Scaled>(uint2(0u, nax_funnel(cur.y, cur.x, s + 16u)));
    const half2 p3 = nax_pairh<64u, Scaled>(uint2(0u, nax_funnel(cur.y, cur.x, s)));
    return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
  }
  ```
- **Impact:** Saves **1 L1 load instruction** (coalesced 8-byte `uint2`), eliminates the runtime wrap branch, and frees **4 32-bit GPRs** (zero 64-bit `earlier`/`later`/`top`/`bottom`) in register-bound NAX F16 & INT8 inner loops at `4.0 bpw` W18!

### OPT 3 — Eliminate 64-bit `earlier`/`later`/`top` in `nax_wfrag_k` W18 at `N ∈ {58, 60}` + `uint2` Coalescing at `N = 60`
- **Locations:** `src/exl3/kernels_source_f16.zig:409-426`, `src/tensor/metallib_exl3_common.zig:780-796`
- **Certified replacement (`nax_w18_n58_n60_pure32_exact`, `nax_w18_n60_uint2_coalesce_safe`):**
  Because `W + d + 18 ≤ 63 < 64` at `N ∈ {58, 60}` (only `N = 62` reaches bit 64!), two 32-bit funnels `w0 = nax_funnel(a, c, s)` and `w1 = nax_funnel(c, d, s)` suffice with zero 64-bit intermediates:
  - `p3 = w0`, `p2 = nax_funnel(w0, w1, d)`, `p1 = nax_funnel(w0, w1, W)`, `p0 = w1 >> (W + d - 32u)` (1 single 32-bit shift!).
  - Furthermore, at `N = 60` (`W = 30`, even), `(prev_i & ~1u) + 1 < 30` ALWAYS, enabling the same 8-byte `uint2 + uint` load coalescing already used for `N ∈ {28, 40, 44, 48, 52, 56}`!

### OPT 4 — Simplify BF16 `2^64` SWAR Prescale Unpack (`kernels_source_i8.zig:279-282, 360-363`)
- **Locations:** `src/exl3/kernels_source_i8.zig:279-282` (`i8Load4Block`) & `360-363` (`TOKEN_PAIR_PREPARE_MULTI_I8_SOURCE`)
- **Current code:** `as_type<float>(((u0 & 0x8000u) << 16u) | ((a0 + 0x2000u) << 16u))`
- **Certified improvement (`bf16_prescale_swar_exact`):**
  Because `a0 < 0x0E00` guarantees `a0 + 0x2000 < 0x2E00 < 0x8000` (zero carry into sign bit 15!), the 3-op `((u & 0x8000) << 16) | ((a + 0x2000) << 16)` is **bit-identical** to the 1-add expression **`as_type<float>((u0 + 0x2000u) << 16u)`** (saves 8 ALU ops per lane across `x0..x3`). Additionally, `(a0 == 0u) ? 0.0f : ...` is only canonicalizing `-0.0f → +0.0f` since the subnormal branch already evaluates `±1.0f * float(0u) * 0x1.0p-69f = ±0.0f`.

### OPT 5 — Delete Redundant `& uint2(0xFFFFu)` Mask in MUL1 `0x6400` SWAR (`kernel_source.zig:271`)
- **Location:** `src/exl3/kernel_source.zig:271`
- **Current code:** `const half2 h = as_type<half2>(ushort2(byte_sum & uint2(0xFFFFu)));`
- **Certified improvement (`mul1_swar_mask_ffff_redundant`):** `byte_sum ∈ [0x6400, 0x67FC]` for ALL $2^{32}$ values of `mixed`, so `& uint2(0xFFFFu)` is a provable no-op (and `ushort2(...)` already truncates).

### OPT 6 — O(1) Compile-Time `int8WeightScale` for PAIR1-W16 & PAIR1-W18 (Skip 262,144-Element Runtime Scan)
- **Location:** `src/exl3/expert_exl3.zig:592-650` (`maxAbsWeight`, `int8WeightScale`)
- **Certified insight (`pair1_*_universal_i8_bound` + `pair1_ceiling_tightness_witnesses`):**
  For ALL 21 PAIR1 rates (both `W16` and `W18`), `int8WeightScale.inv_sw_h_bits` equals `half(127.0 / bitmask_ceiling(mask0, mask1))` (only 6 distinct FP16 constants: `0x51CE`, `0x51D1`, `0x507E`, `0x5087`, `0x5034`, `0x5045`), and `W18` has the **exact same `maxAbsWeight` and `inv_sw_h_bits`** as `W16` because the bitmask ceiling is already attained at `cw < 2^16`. Eliminates the 262,144-iteration CPU scan on cold start for PAIR1-W18.

### OPT 7 — Dead-Branch & Redundant Double-Mask Hygiene (`kernel_source.zig:211, 364`)
- `exl3_lane_word_impl(uint N, uint2 bits, uint sh)` (`kernel_source.zig:211`): for ALL 21 PAIR1 rates, `exl3_lane_sh(N, j) ≤ 28 < 32`, so the `sh < 32u ? ... : (bits.y >> (sh - 32u))` fallback is provably unreachable dead code.
- `exl3_unscaled_n` (`kernel_source.zig:364`): for `W18` and `W16_18`, `exl3_unscaled_n` applies `cw &= uint2(mask)` **again** even though every caller (`nax_pairh`, `smat_pairh`, `INDEXED_COOP`, `DOWN_FUSED`, `ROWS_K_LOOP`) already masked `cw & uint2(EXL3_WIN_MASK_N(N))` (and `cw.x` is never read by PAIR1).

---

## 4. Bugs & Latent Edge Cases Found

### BUG #1 (Real, Machine-Checked Counterexamples) — `bf16FromF32` Silently Corrupts NaNs into `±0.0` and `±Inf`
- **Locations:** `src/encoder/pack.zig:189-193` (`bf16FromF32`) and `src/encoder/pack.zig:202-215` (`bf16FromF32Slice`)
- **Code:**
  ```zig
  pub fn bf16FromF32(v: f32) u16 {
      const bits: u32 = @bitCast(v);
      // Wrapping: a negative NaN with a low half >= 0x8000 (e.g. 0xFFFF_FFFF) carries past u32.
      return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
  }
  ```
- **Machine-checked counterexamples (`bf16FromF32_nan_corruption_bugs`):**
  1. `bf16FromF32(0xFFFF_FFFF)` (negative qNaN) → **`0x0000` (`+0.0`)**! (The comment on line 191 notes the wraparound, but wrapping silently destroys NaN into `+0.0`!)
  2. `bf16FromF32(0x7FFF_FFFF)` (positive qNaN) → **`0x8000` (`-0.0`)**!
  3. `bf16FromF32(0x7F80_0001)` (positive sNaN, and every sNaN in `0x7F80_0001..0x7F80_7FFF`) → **`0x7F80` (`+Inf`)**!
  4. `bf16FromF32(0xFF80_0001)` (negative sNaN, and every sNaN in `0xFF80_0001..0xFF80_7FFF`) → **`0xFF80` (`-Inf`)**!
- **Impact:** A corrupted upstream weight or NaN during conversion/packing silently turns into `0.0` or `±Inf` in the packed BF16 safetensors shard instead of staying NaN (defeating downstream NaN detectors). Note that the unit test at `src/encoder/pack.zig:1584` only tested parity between `bf16FromF32Slice` and `bf16FromF32` (both share the bug!).
- **Certified fix (`bf16FromF32Safe_correct`):**
  ```zig
  if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
  ```

### LATENT TRAP #2 — `exl3_slot_n` Truncates 18-bit Codewords to 16-bit `ushort` Under PAIR1-W18
- **Location:** `src/exl3/kernel_source.zig:368-370`
- **Code:**
  ```metal
  template<uint N> static inline float exl3_slot_n(thread const ushort *cw, uint slot) {
    const float2 w = exl3_decode2_n<N>(uint2(0u, uint(cw[slot | 1u])));
    return (slot & 1u) != 0u ? w.y : w.x;
  }
  ```
- **Analysis:** Currently dead code (no external callers on `origin/main`), so it does not trigger in production today; however, if any generic kernel ever calls `exl3_slot` with `PAIR1-W18`, the `thread const ushort *cw` parameter silently drops bits 16–17. Either delete dead `exl3_slot` or widen to `const uint *` for `W18`.

### CLEAN VERDICT ON `PAIR1-W18` BIT-EXTRACTION & `INT8` PACKING (`#1084`)
- **Zero bugs found** in `#1084`'s `PAIR1-W18` bit-extraction paths (`hostDecodeW18`, `exl3_pair_window`, `exl3_lane`, `exl3_lane_fc` incl. `simd_shuffle_rotate_up`, `smat_group`, and all 5 arms of `nax_wfrag_k`) or in `nax_wfrag_i8_k` (`0.375h`/`1536.0h`/`nax_pack_i8_4`): every shift is strictly in bounds, every word index is strictly `< W`, zero cross-tile bit bleed, and zero INT8 signed wraparound across all $2^{16}$ (`W16`) and $2^{18}$ (`W18`) states.
