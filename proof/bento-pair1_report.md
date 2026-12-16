# Track 7/8 (`lean-bento-pair1`): Formal Verification & Optimization Report

**Target snapshot:** `sushi` `origin/main` (`c64dbc6b7b`, strictly read-only)  
**Files inspected:** `src/encoder/pair_kernel.zig`, `src/encoder/pair_search.zig`, `src/encoder/encode.zig`, `src/encoder/quantize.zig`, `src/encoder/metal_search.zig`, `src/encoder/metal_ctx.zig`  
**Verifier:** Lean 4.37.0 (`lean`), native `bv_decide`, `omega`, `grind`, `decide`  
**Verification result:** **3 files · 75 public theorems · 0 `sorry` · 0 `axiom` · 0 errors · 0 warnings**

| Lean 4 Proof File | Public Theorems | Scope |
|---|---:|---|
| [TrellisHorizon.lean](./bento-pair1/TrellisHorizon.lean) | 26 | `FP-WAVA` / `pin_pass` exact de Bruijn forgetting horizons (`W=16` & `W=18`) |
| [PolarSphereViterbi.lean](./bento-pair1/PolarSphereViterbi.lean) | 28 | Polar `24×24` binary search, `(θ+d) mod 24` wrap-around, ring lower bounds & top-K distortion bounds |
| [IEEE754AtomicMin.lean](./bento-pair1/IEEE754AtomicMin.lean) | 21 | IEEE-754 `f32 → u32` & packed `f16 → u16` `atomic_fetch_min` order-preservation & hazard audit |

---

## 1. Exact State-Forgetting Horizon (`W = 16` & `W = 18`) — `TrellisHorizon.lean`

### Main Theorems Proved
- **`bitsShifted_eq_closed` & `bitsShifted_ge_phase0`**: For PAIR1's period-8 fractional step schedule `k(j) = ⌊(j+1)n/8⌋ - ⌊jn/8⌋` (`src/encoder/pair_search.zig:16-20`), the cumulative fresh bits shifted over `t` pair steps from phase `p` telescopes to `B(p, t, n) = ⌊(p+t)n/8⌋ - ⌊pn/8⌋`, whose global minimum over all starting phases `p` is ALWAYS attained at `p = 0`: `⌊tn/8⌋ ≤ B(p, t, n)`.
- **`shiftLeft_or_eq_mul_add` & `runReg_eq`**: The `W`-bit shift-register transition `s' = ((s << k) | u) & ((1 << W) - 1)` rolls out exactly to `((s_0 · 2^{B(p,t,n)}) + inputAccum) mod 2^W`.
- **`runReg_independent_of_s0` & `runReg_depends_on_s0_below_W` & `debruijn_reachable_of_ge` / `debruijn_unreachable_of_lt`**: Exact de Bruijn graph diameter — full `W`-bit codeword state `s_t` is 100% independent of `s_0` (and every `target < 2^W` is reachable from every `s_0`) **if and only if** `B(p, t, n) ≥ W`. Below that threshold, `s_0 = 0` and `s_0 = 1` strictly separate for every input sequence and state `2^{B(p,t,n)}` is unreachable from `s_0 = 0`.
- **`edgeState_independent_of_s0` / `edgeState_depends_on_s0_below`**: In `pair_search.zig:131, 159-160`, the Viterbi DP edge state entering step `p + t` holds only `W - k(p + t)` bits (`cw & ((1 << (W - kn)) - 1)`). Since `B(p, t, n) + k(p + t) = B(p, t + 1, n)`, the DP edge state forgets `s_0` **one full pair step earlier** than the full `W`-bit codeword!
- **`horizon_full_iff` & `horizon_edge_iff` (Universal Closed Form)**: For ALL `W ≥ 1`, `n ≥ 1` (with `k(j) ≤ W`):
  $$H_{\text{full}}(W, n) = \left\lceil \frac{8W}{n} \right\rceil, \qquad H_{\text{edge}}(W, n) = \left\lceil \frac{8W}{n} \right\rceil - 1.$$

### Exact Horizon & `pin_pass` / `FP-WAVA` Table (`pair1_W16_named_horizons`, `pair1_W18_named_horizons`)

> **Important rigor note:** `H_edge` is the exact **topological forgetting horizon** (exact and tight for tail-biting reachability / closure tails). For **Viterbi survivor-path convergence** (`FP-WAVA` `warm_steps` and 2-pass `pin_pass`), `H_edge` is a strict lower bound; empirically `bento` already calibrates `n = 24` (`W16`) at `warm_steps = 24 = 4.0 × H_full` (`metal_search.zig:944`).

| Rate `n` | `ks[0..7]` (`pair_search.zig:16`) | `W16` `H_edge` / `H_full` | `W16` Current `FP-WAVA` `warm_steps` (`metal_search.zig:944`) | `W16` Ratio `warm / H_full` | `W16` Tight `4×H_full` `warm_steps` | `W18` `H_edge` / `H_full` | `W18` Current Pass-0 pairs (`encode.zig:14`, `metal_search.zig:1631`) | `W18` Tight `pin_pass` (scalar / pairs-per-side) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **24** | `[3,3,3,3,3,3,3,3]` | **5 / 6** | 24 | 4.00× | 24 (baseline) | 5 / 6 *(n/a)* | *(W18 ≥ 44)* | — |
| **28** | `[3,4,3,4,3,4,3,4]` | **4 / 5** | 24 | 4.80× | 20 | 5 / 6 *(n/a)* | *(W18 ≥ 44)* | — |
| **32** | `[4,4,4,4,4,4,4,4]` | **3 / 4** | 24 | 6.00× | **16** | 4 / 5 *(n/a)* | *(W18 ≥ 44)* | — |
| **40** | `[5,5,5,5,5,5,5,5]` | **3 / 4** | 24 | 6.00× | **16** | 3 / 4 *(n/a)* | *(W18 ≥ 44)* | — |
| **44** | `[5,6,5,6,5,6,5,6]` | **2 / 3** | 24 | **8.00×** | **12** | **3 / 4** | 64 (`32+32`, 2-pass!) | `32` (`16+16`, 4.0×) |
| **48** | `[6,6,6,6,6,6,6,6]` | **2 / 3** | 16 | 5.33× | **12** | **2 / 3** | 64 (`32+32`, 2-pass!) | `16` (`8+8`, 2.67× `H_full` / 4× `H_edge`) |
| **56** | `[7,7,7,7,7,7,7,7]` | **2 / 3** | 16 | 5.33× | **12** | **2 / 3** | 64 (`32+32`, 2-pass!) | `16` (`8+8`, 2.67× `H_full` / 4× `H_edge`) |
| **64** | `[8,8,8,8,8,8,8,8]` | **1 / 2** | 16 | **8.00× (16× `H_edge`!)** | **8** | **2 / 3** | 64 (`32+32`, 2-pass!) | `16` (`8+8`, 2.67× `H_full` / 4× `H_edge`) |

*(All 21 even rates `n ∈ [24, 64]` are verified in `TrellisHorizon.lean`: for `W16`, `(H_edge, H_full)` drops to `(3, 4)` at `n=32..42`, `(2, 3)` at `n=44..62`, and `(1, 2)` at `n=64`; for `W18`, `(3, 4)` at `n=44..46` and `(2, 3)` at `n=48..64`.)*

---

## 2. Polar `24×24` Sphere-Pruned Viterbi Bounds & Wrap-Around — `PolarSphereViterbi.lean`

### Main Theorems Proved
1. **Modular Wrap-Around & Zero-OOB Indexing (`thetaWrap_lt`, `cellIdx_lt`, `cellIdx_wrap_lt`, `c_signed_mod_negative_hazard`, `gpu_u32_theta_wrap_safe`, `circDist24_le_iff_ring`)**:
   - Explicitly proves the C/Metal signed `%` trap (`Int.tmod (-1) 24 = -1 < 0`).
   - Proves via `bv_decide` that unsigned 32-bit `(θ + k) % 24` and `(θ + (24 - k)) % 24` (for `θ < 24`, `k ≤ 24`) NEVER underflow/overflow `u32`, ALWAYS land in `[0, 23]`, are exact inverses, and match Euclidean `(θ ± k) mod 24` (`u32_bwd_eq_thetaWrap`, `u32_fwd_eq_thetaWrap`).
   - Proves `circDist24` is a metric on `ℤ/24ℤ` bounded by `12`, matching signed ring offsets `d ∈ [-Δθ, Δθ]` iff `circDist24 a b ≤ Δθ`.
2. **`polar_cell` Binary Search Verification (`polarBSearch_correct`, `polarBSearch_probe_range`)**:
   - Directly models `pair_kernel.zig:1239-1244` & `1450-1455` (`lo = 0, hi = 23`).
   - Proves exact termination in `≤ 5` iterations (`23 < 2^5`), output `ir ∈ [0, 23]`, exact bracketing `(ir > 0 → bounds[ir] < r) ∧ (ir < 23 → r ≤ bounds[ir + 1])`, AND every memory probe `mid + 1 ∈ [1, 23]` (so `radial_bounds[0]` and `radial_bounds[24]` are **never accessed**!).
3. **Exact Polar Ring Exclusion Lower Bounds (`radial_sqDist_lb`, `radial_ring_outer_lb`, `radial_ring_inner_lb`, `polar_law_of_cosines`, `angular_cone_lb`, `angular_obtuse_lb`, `polar24_sin2_algebraic_bounds`)**:
   - Outside radial ring `|ir_w - ir_t| > Δr`: `‖w - t‖² ≥ (R_{ir_t + Δr + 1} - R_{ir_t + 1})²` (outer) and `‖w - t‖² ≥ (R_{ir_t} - R_{ir_t - Δr})²` (inner).
   - Outside angular ring `circDist24(θ_w, θ_t) > Δθ` (minimum angular gap `k = Δθ` sectors = `k · 15°`): completing the square in `r_w` yields the **radius-independent** lower bound `‖w - t‖² ≥ r_t² · sin²(k · π / 12)` for ALL `r_w ≥ 0`!

| Angular Gap `k = Δθ` bins | Min Angle `k · 15°` | Exact `sin²(kπ/12)` | Machine-Checked Bound (`polar24_sin2_algebraic_bounds`) | Lower Bound on `‖w - t‖²` (∀ `r_w ≥ 0`) |
|---:|---:|---|---|---|
| 1 | 15° | `(2 - √3) / 4` | `> 0.0669` (`< 0.0670`) | `> 0.0669 · r_t²` |
| 2 | 30° | `1 / 4` | `= 0.2500` (exact) | `≥ 0.2500 · r_t²` |
| 3 | 45° | `1 / 2` | `= 0.5000` (exact) | `≥ 0.5000 · r_t²` |
| 4 | 60° | `3 / 4` | `= 0.7500` (exact) | `≥ 0.7500 · r_t²` |
| 5 | 75° | `(2 + √3) / 4` | `> 0.9330` (`< 0.9331`) | `> 0.9330 · r_t²` |
| ≥ 6 | ≥ 90° | `1` (obtuse) | `= 1.0000` (`angular_obtuse_lb`) | `≥ r_w² + r_t² ≥ r_t²` |

4. **Top-K Centroid-Ball Exactness & Distortion Certificates (`triangle_ineq_2d`, `centroid_ball_pruning_exact`, `centroid_ball_distortion_bound`)**:
   - Directly models `buildSphereScatterTable` (`pair_kernel.zig:1309-1356`, `K = 2048`) and `buildSpherePullTables` (`pair_kernel.zig:1361-1444`, `M = 8/12`) around cell centroid `m_c` with ball radius `R_K(c)` and cell-offset `δ = ‖t - m_c‖`:
   - **Provably Exact Pruning**: Whenever kept codeword `w_best` satisfies `‖w_best - t‖ + δ ≤ R_K(c)`, no pruned codeword `w` (`‖w - m_c‖ ≥ R_K(c)`) can beat `w_best` (`‖w_best - t‖ ≤ ‖w - t‖`).
   - **Worst-Case Distortion Bound**: Any kept codeword `w_kept` (`‖w_kept - m_c‖ ≤ R_K`) is within `‖w_kept - t‖ ≤ ‖w_opt - t‖ + 2δ` of the global optimum `w_opt`.

---

## 3. IEEE-754 `f32 → u32` & Packed `f16` `atomic_min` Audit — `IEEE754AtomicMin.lean`

### Main Theorems Proved (all bit-exact via `bv_decide` + IEEE-754 value bridge)
- **Value Bridge (`ieeeMag32_le_iff_packed_le`, `ieeeMag16_le_iff_packed_le`)**: Proves that the exact `2^150`-scaled (`f32`) / `2^25`-scaled (`f16`) IEEE-754 real magnitude across subnormals (`e = 0`) and normals (`e ≥ 1`) matches packed integer magnitude `e · 2^p + m`.
- **Non-Negative Order-Preservation (`f32_le_iff_u32_le_nonneg_finite`, `f32_lt_iff_u32_lt_nonneg_finite`, `f32_le_iff_u32_le_nonneg_with_inf`, `f16_le_iff_u16_le_nonneg`)**: Exact iff `f32_le a b ↔ u32_le a b` and `f32_lt a b ↔ u32_lt a b` for ALL non-negative finite floats (`sign = 0, exp < 0xFF`) AND `+Inf` (`0x7F800000`).
- **Exact Hazard Characterizations**:
  1. **`-0.0` (`0x80000000` / `0x8000h`, `negZero32_hazard`, `packKey16_negZero_gt_EMPTY`)**: Mathematically `-0.0 ≤ a` for every non-negative float `a` (even `+0.0` and `+Inf`), yet in unsigned order `a < 0x80000000` ALWAYS! In `pair_kernel.zig`, `packKey16(-0.0h, p) > EMPTY (0x7C000000)`, so `-0.0h` would lose to EVERY finite cost AND lose to `EMPTY` (marking an exact zero-error state as DEAD!).
  2. **`+Inf` (`0x7F800000` / `0x7C00h`, `posInf32_separates_finite_and_posNaN`, `packKey16_finite_lt_EMPTY`)**: Strictly greater than every non-negative finite float and strictly less than every positive `NaN`. Because `EMPTY = 0x7C000000u` (`+Inf_f16 << 16`) and finite costs are clamped to `INF = 65504.0f` (`0x7BFF`), every finite cost strictly beats `EMPTY`.
  3. **`NaN` (`nan32_unordered_and_above_posInf`, `packKey16_nan_gt_EMPTY`)**: Every `NaN` (both positive and negative!) has unsigned bits strictly `> +Inf` (`> EMPTY`). Thus `EMPTY = 0x7C000000u` automatically rejects any `NaN` in `atomic_fetch_min_explicit` (safe when competing against `EMPTY` or finite costs!).
  4. **Negative Finite Floats (`neg32_order_reversed`, `neg32_above_nonneg32`)**: Unsigned order is completely reversed among negatives (`f32_lt a b ↔ b < a`) and every negative is `> +Inf`.
- **Packed `f16` Lexicographic Tie-Breaking (`packKey16_lex_order`, `packKey16_unpack`, `beam_select_hist_bin_safe`)**: Proves `pair_kernel.zig`'s `(uint(as_type<ushort>(half(err))) << 16u) | payload` minimizes cost AND deterministically breaks ties by lowest payload, and `BEAM_SELECT`'s `(hb - min_h) >> 3` never underflows or OOBs `tg_hist[64]`.

### Site-by-Site Safety Audit of `src/encoder/pair_kernel.zig` (all compiled with `safe_math = true` / `MTLMathModeSafe`, `metal_search.zig:897, 1199`)

| Site in `pair_kernel.zig` | `-0.0` Safe? | `+Inf` Safe? | `NaN` Safe? | Notes |
|---|---|---|---|---|
| `sphereScatterWavaSource` (`1497-1526`) | **YES** (`fma(d.y,d.y,fma(d.x,d.x,pv))` with `pv ≥ +0.0` in RNE produces `+0.0`, never `-0.0`; `cv - sub` for `cv ≥ sub` in RNE yields `+0.0`) | **YES** (`isinf` sets `tile_dead = true`, clamped to `INF=65504.0f = 0x7BFF < 0x7C00`) | **YES** (`isnan` sets `tile_dead = true` → exact fallback; `EMPTY` also beats `NaN`) | Fully guarded. |
| `sphereScatterScaleSource` (`1630-1663`) | **YES** (same RNE `fma` non-negativity) | **PARTIAL** (no `tile_dead` guard; `min(+Inf, 65504.0f) = 65504.0f` saturates `shift_acc`!) | **HAZARD / EDGE CASE** (see Finding #5 below: no `isnan` guard at line 1630; `min(NaN, INF)` returns `INF = 65504.0f` under `MTLMathModeSafe`, polluting `shift_acc += 65504.0f` per NaN step instead of rejecting!) | Missing `isnan`/`isinf` guard vs `sphereScatterWavaSource:1497`. |
| `beamSource` (`2563-2701`) | **YES** (RNE `fma` from `active_cost ≥ +0.0`) | **YES** (`clamp(in_t[pi], -120, 120)` + `MAX_COST = 65472.0h = 0x7BFE < 0x7C00`) | **HAZARD / EDGE CASE** (see Finding #6 below: `clamp(in_t[pi], -120, 120)` at lines 2563, 2587, 2642, 2668, 2690 has NO `isnan` guard — contrast `fallbackPinnedSource:927, 967`!) | Also no re-centering of `active_cost[b]` across 123 steps (`2682-2705`). |

---

## 4. Concrete `bento` Speedup Opportunities & Edge-Case Findings

1. **[HIGH IMPACT — `W18` 16.7%–27% Free Speedup] `W18` disables `FP-WAVA` and over-provisions Pass 0 (`metal_search.zig:1631`, `pair_kernel.zig:651, 669, 807`, `encode.zig:14`)**:
   - Currently `metal_search.zig:1631` forces `wava_warm = 0` for `W18` (`fpWavaSource` rejects `W18` at `pair_kernel.zig:651`), running 2-pass `sourceEx` with `default_pin_pass = 64` (= 64 Pass-0 pair steps + 128 Pass-1 steps = **192 steps**, 33.3% overhead!).
   - **Proved (`w18_admitted_horizons_bounded`)**: Every admitted `W18` rate (`n = 44..64`) has `H_full ≤ 4` (`H_edge ≤ 3`), and every `n ≥ 48` has `H_full = 3` (`H_edge = 2`) — identical to `W16` at `n = 44..62`!
   - **Quick win (zero new kernels):** Rate-adaptive `pin_pass` for `W18` using already-valid `encode.validPinPass` values (`encode.zig:16-18`): `pin_pass = 32` (`16+16` pairs, `4× H_full`) for `n = 44..46` (**16.7% fewer steps**, `192 → 160`) and `pin_pass = 16` (`8+8` pairs, `4× H_edge`) for `n = 48..64` (**25.0% fewer steps**, `192 → 144`)!
   - **Full win:** Generalize `16 - shape.ks[0]` (`pair_kernel.zig:669, 894`) and `16u - kn` (`pair_kernel.zig:807, 984`) to `plan.window.bits()` to enable `FP-WAVA` on `W18` with `warm_steps = 16` (`n=44..46`) / `12` (`n=48..64`), cutting steps `192 → 140..144` (**25–27% speedup**) and eliminating Pass-0 device writes.

2. **[MEDIUM IMPACT — 2.8%–5.6% Free Speedup] Rate-Adaptive `FP-WAVA` `warm_steps` (`metal_search.zig:944`)**:
   - `metal_search.zig:944` currently returns `if (n <= 46) 24 else 16`, leaving `n = 32..42` at `6× H_full`, `n = 44..46` at `8× H_full` (threshold misplaced at `46` instead of `42`!), and `n = 64` at `8× H_full` (**`16× H_edge`**!).
   - Matching `n = 24`'s proven `4.0 × H_full` ratio (`warm_steps = 4 * H_full(16, n)`):
     - `n = 24..30`: `24` (or `20` for `26..30`)
     - `n = 32..42`: `16` (**5.3% fewer total steps**, `152 → 144`)
     - `n = 44..62`: `12` (**7.9% fewer** at `44..46`, **2.8% fewer** at `48..62`)
     - `n = 64`: `8` (**5.6% fewer steps**, `144 → 136`, applying directly to `sphereScatterWavaSource` AND dense `fpWavaSource`!).

3. **[CLEAN KERNEL WIN] `beamSource` Phase 1 Backward DP Overshoot (`pair_kernel.zig:1923, 2623-2657`) & `warpBeamSource` Strict `<=` (`pair_kernel.zig:1955`)**:
   - **Proved (`beamSource_tail4_surplus`)**: `beamSource` hardcodes `beam_tail_len = 4` backward DP steps for `n = 40..64`, whereas exact full-state reachability into `pin` only needs `H_edge(16, n)` steps: **`3`** at `n = 40..42`, **`2`** at `n = 44..62`, and **`1`** at `n = 64` (saving 1–3 full-trellis `SM`-wide backward DP sweeps per tile!).
   - In `warpBeamSource` (`pair_kernel.zig:1955`), `while (total_tail_bits <= sb_pin)` triggers one extra tail step at exact-divisible rates (`n = 32` where `4+4+4 = 12 = sb_pin`, `n = 64` where `8 = sb_pin`, inflating `n_free` to `16` and `256`!). Changing `<=` to `<` (making `free_bits = 0, n_free = 1`) collapses the join at `n = 32, 64` to direct deterministic closure with zero branching.

4. **[MICRO-OPT] `polar_cell` 5-Step Branchless Unroll + `constant` Cache (`pair_kernel.zig:1447-1460`)**:
   - **Proved (`polarBSearch_probe_range`)**: `polar_cell` reads ONLY `radial_bounds[1..23]` (23 floats = 92 bytes, constant across every tile and step) via a 5-iteration `while` loop from `const device float*`. Putting those 23 floats in `constant` (or loading once into threadgroup/registers per TG) and unrolling the 5 branchless `lo = (r > b[mid+1]) ? mid+1 : lo` steps eliminates 5 dependent device-memory stalls per tile step on lane 0.

5. **[EDGE-CASE FINDING] Missing `isnan`/`isinf` Guard in `sphereScatterScaleSource` (`pair_kernel.zig:1630`)**:
   - Unlike `sphereScatterWavaSource` (`pair_kernel.zig:1497`), `sphereScatterScaleSource` does not guard `in_t[pi]` for `NaN`/`Inf`/`|t| > 56`. Under `MTLMathModeSafe`, `min(NaN, INF)` evaluates to `INF = 65504.0f` (`0x7BFF < EMPTY`), silently adding `65504.0f` to `shift_acc` for every step with a `NaN` target instead of flagging/clamping cleanly.

6. **[EDGE-CASE FINDING] Unchecked `NaN` & Unrecentered `active_cost` in `beamSource` (`pair_kernel.zig:2563, 2587, 2642, 2668, 2690, 2699`)**:
   - `beamSource` uses `clamp(in_t[pi], -120.0f, 120.0f)` without `isnan` guard (contrast `fallbackPinnedSource:927, 967` which uses `select(clamp(...), 0.0f, isnan(...))`), and never re-centers `active_cost[b]` across steps `0..122`, allowing cumulative SSE on high-variance tiles to saturate against `MAX_COST = 65472.0h` (`0x7BFE`) so all candidates tie on cost.
