# Track 8/8 (`lean-bento-spec1`): Formal Lean 4 Proofs & Optimization Report

**Target codebase:** `origin/main` (`0ad4d62e0`, including `#1072`, `#1085`, `#1086`), **read-only**.  
**Toolchain:** Lean 4.37.0 (`arm64-apple-darwin24.6.0`), standalone `lean <file.lean>`.  
**Verification Status:** **3 Lean 4 modules, 137 public theorems, 0 errors, 0 warnings, 0 `sorry`, 0 custom `axiom`.**

| Module | File | Public Theorems | Status |
|---|---|---:|---|
| 1 | [Spec1WavaForgetting.lean](./bento-spec1/Spec1WavaForgetting.lean) | 33 | 0 errors, 0 `sorry` |
| 2 | [Spec1PullQuantile.lean](./bento-spec1/Spec1PullQuantile.lean) | 37 | 0 errors, 0 `sorry` |
| 3 | [LdlqFisherInvariance.lean](./bento-spec1/LdlqFisherInvariance.lean) | 67 | 0 errors, 0 `sorry` |

---

## 1. Exact `SPEC1-W15` (and `W16`) Forgetting Horizons & Minimum `pin_pass` / Warmup Bounds

### Theorem Summary (`Spec1WavaForgetting.lean`)
- **`freshBits_periodic_8`**: For every even rate `n`, `Rate.freshBits(n, t + 8) = Rate.freshBits(n, t)` (`src/exl3/expert_exl3.zig:273-279`, `src/encoder/spec1_kernel.zig:65-69,289`).
- **`assembleCw_bounds`, `predState_lt`, `bv_spec1_w15_k{4,6,8}_roundtrip`** (`bv_decide`): Bitwise codeword assembly `cw = (a <<< (W - kn)) ||| e` is a bijection onto `[0, 2^W)` and `pred = cw >>> kc < 2^(W - kc)`.
- **`reachable_integer_iff`, `deBruijn_full_connectivity_of_ge_horizon`, `deBruijn_incomplete_of_lt_horizon`, `horizonInt_exact`**:
  Proves **both sufficiency AND necessity** of the exact de Bruijn state-forgetting horizon
  $$H(W, K) = \left\lceil \frac{W - K}{K} \right\rceil = \left\lceil \frac{W}{K} \right\rceil - 1$$
  At `m = H(W, K)` every target state is reachable from every start state; for any `m < H(W, K)`, state `0` cannot reach state `2^(m·K)`.
- **`spec1_w15_horizons`, `spec1_w16_horizons`, `all_runnable_rates_horizon_and_warmup`, `tightest_pin_pass_and_warmup_w15`**:
  Exhaustively verified over all 53 runnable even rates `n ∈ {24, 26, ..., 128}`:

| Rate `K` (`n`) | State bits `15 - K` | Exact `H(15, K)` | Exact `H(16, K)` | Tightest mult-8 warmup `> H(15, K)` | Shipped `defaultWarmup(n)` (`spec1_kernel.zig:87-92`) | Tightest `validPinPass` (`encode.zig:16-18`) | Shipped `default_pin_pass` (`encode.zig:14`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1.5` (`n=24`) | 13–14 | **9** | **10** | 16 | 48 (`5.3× H`) | 16 | 64 |
| `2` (`n=32`) | 13 | **7** | **7** | 8 | 32 (`4.6× H`) | 16 | 64 |
| `3` (`n=48`) | 12 | **4** | **5** | 8 | 32 (`8.0× H`) | 16 | 64 |
| `4` (`n=64`) | 11 | **3** | **3** | 8 | 24 (`8.0× H`) | 16 | 64 |
| `5` (`n=80`) | 10 | **2** | **3** | 8 | 16 (`8.0× H`) | 16 | 64 |
| `6` (`n=96`) | 9 | **2** | **2** | 8 | 16 (`8.0× H`) | 16 | 64 |
| `7` (`n=112`) | 8 | **2** | **2** | 8 | 16 (`8.0× H`) | 16 | 64 |
| `8` (`n=128`) | 7 | **1** | **1** | 8 | 16 (`16.0× H`) | 16 | 64 |

- **`bellman_oscillation_bound`**: Over any trellis with diameter `H` and edge costs in `[0, M]`, after `H` steps from ANY finite initialization `V_0`, `max_v V_H(v) - min_v V_H(v) ≤ H · M`.
- **`spec1_fp16_overflow_freeness`**: Proves that every `SPEC1` HashMask weight satisfies `|q| ≤ 2·2047/1024 < 4` (`expert_exl3.zig:15-16,358-360`), and proves why `spec1_fb256`'s `clamp(raw, -56.0f, 56.0f)` (`spec1_kernel.zig:1084,1114`) is the **exact tightest integer clamp** guaranteeing zero F16 overflow even for worst-case `W=16, K=1.5` (`H=10`):
  - `(10 + 8) · (56 + 4)^2 = 64,800 < 65,504 = F16_MAX`, while `57` gives `66,978 > 65,504`!
  - For `fpWavaSource` / `pullWavaSource` (`|t| ≤ 20`, 64-step recenter): `(10 + 64) · (20 + 4)^2 = 42,624 < 65,504`.
- **`multihop_merge_valid_cycle`** (`spec1_kernel.zig:976-1004,1693-1717`): Proves the non-trivial loop invariant of 8-hop merge-closure (`if (hop >= 2u && edge == sh_saved[ri]) { merged = true; break; }`): splicing hop `h`'s suffix `[r*+1..255]` onto hop `h-1`'s prefix `[0..r*]` ALWAYS produces a 100% valid tail-biting cycle with wrap state `cur_start`.
- **`fallback_pinned_traceback_finite_and_closes`** (`spec1_kernel.zig:1029-1172`): Proves `spec1_fb256` never visits an invalid predecessor and ALWAYS closes at `pin0` whenever `c_end[pin0] < INF`.
- **`splitFallbackSelect_invariant`**: Proves that Split-Fallback (pruned window vs exact fallback when pruned cost `> τ` or empty) ALWAYS selects a valid predecessor `a ∈ Fin kk`, satisfies `0 ≤ cost_split - cost_exact ≤ max(0, τ - cost_exact)`, and achieves `cost_exact` whenever fallback triggers.

---

## 2. 128-Bin Sorted Quantile Pull (`K = 5..8`, Default `K ≥ 6`) Exactness & Bounds

### Theorem Summary (`Spec1PullQuantile.lean`)
All ordering/distance theorems are proved over an abstract linearly ordered commutative ring `OrdCommRing R` (zero axioms; applies to `ℝ`, `ℚ`, `ℤ`).

- **`binOff_eq_mul`, `binOff_partition_exact`, `binOff_w15_w16_concrete`**: The 128 equal-mass global quantile buckets `bin_off[b] = (b · 2^w) / 128` partition `[0, 32768)` (`w15`, exact width `256`) and `[0, 65536)` (`w16`, exact width `512`) with zero empty buckets, zero gaps, and unique membership `b = idx / 2^(w - 7)`.
- **`bsearchStep_spec`, `spec1Bin128Raw_eq_bsearchStep`, `spec1Bin128_exact`, `bsearchStep_mono_target`**:
  Formalizes `spec1_bin128` (`spec1_kernel.zig:1456-1470`) and `buildPullTables` (`spec1_kernel.zig:1428-1435`) verbatim:
  - Every probe index is statically `< 127` (`q_bounds[127] = +inf` is **never even read**!).
  - Raw accumulator `b` ALWAYS satisfies `b ≤ 127` (`min(b, 127u)` at `spec1_kernel.zig:1466` is provably dead code).
  - Exact lower bound: `∀ i < b, q_bounds[i] < t`, and for `b < 127`, `t ≤ q_bounds[b]` (so interior bins `1 ≤ b ≤ 126` satisfy `q_bounds[b - 1] < t ≤ q_bounds[b]`).
  - Monotonic in `t`, hence `bstarts[b * edges + e]` is monotonic in `b`.
- **`pullWindowM_bounds`, `pullWindowStart_mono_and_bounded`, `pull_soa_zero_oob`, `pull_soa_bijection`, `pull_tg_sram_fits`**:
  - Window sizes `M ∈ {8, 12, 24}` (`K = 5/6, 7, 8`) are always non-empty (`M ≥ 8`) and `start ≤ kk - M` (so `min(uint(bstarts[e]), max_start)` at `spec1_kernel.zig:1496` is also provably redundant!).
  - Every SOA memory load `tab[(start + i) * edges + e]` is strictly `< 2^w` (`< 32768` for `w15`, `< 65536` for `w16`), with `(r, e) ↦ r * edges + e` an exact bijection onto `[0, 2^w)`.
  - TG SRAM fits `2 * max(sm, 512) * 2 + 4 ≤ 32768` across all `w ∈ {15, 16}`, `k_min ∈ {5..8}`.
- **Exact 1D Distance Lower Bounds & Optimality Certificates:**
  - **`dist_sq_lower_bound_left`, `dist_sq_lower_bound_left_endpoint`, `dist_sq_lower_bound_right`, `dist_sq_lower_bound_right_endpoint`**:
    For sorted `w[0..kk-1]`, any `r < s` with `w[s] ≤ t` satisfies `(w[s] - t)² ≤ (w[r] - t)²`; any `r ≥ s + M` with `t ≤ w[s + M - 1]` satisfies `(w[s + M - 1] - t)² ≤ (w[r] - t)²`.
  - **`window_contains_global_1d_nearest`**: Whenever `(s = 0 ∨ w[s] ≤ t)` and `(s + M = kk ∨ t ≤ w[s + M - 1])`, the pruned window `[s, s + M)` is **100% guaranteed to contain the exact global 1D nearest codeword**!
  - **`window_viterbi_exact_certificate`**: **Zero-extra-load Viterbi optimality certificate** — using ONLY `w[s]` (`i = 0`) and `w[s + M - 1]` (`i = M - 1`) already in registers plus `p_min`, if `best_win ≤ p_min + min((w[s] - t)², (w[s + M - 1] - t)²)` (clamped at array ends), then the `M`-entry pruned window is **100% guaranteed to equal full `kk`-entry exact Viterbi**!
  - **`window_viterbi_excess_error_bound`**: Even without firing the exact certificate, any bracketing window has per-step Viterbi excess error bounded by `p_max - p_min = osc(prev)`.

---

## 3. LDLQ Block-Cholesky, GPTQ, & Fisher / Gram Scale-Invariance

### Theorem Summary (`LdlqFisherInvariance.lean`)
All theorems are proved over an abstract ordered field `OrdField F` (instantiated concretely on `Rat` with zero axioms).

- **`cholesky_scale_homogeneity`, `cholesky_unique`**: Lower Cholesky `C Cᵀ = H` (`PosDiag C`) is unique, so scaling `H' = (s²)·H` (`s > 0`) scales the unique Cholesky factor to `C' = s·C`.
- **`ldlq_upper_scale_invariant`, `block_inv_scale`, `ldlq_block_L_scale_invariant`**:
  - Scalar form `L = I - diag(R)⁻¹ R` is **exact scale-invariant** under `R' = s·R`.
  - 16×16 block-Cholesky LDLQ (`quantize.zig:784-800`): `L = C · D_blk(C)⁻¹ - I` is **exact scale-invariant** under `H' = α·H` (`α > 0`), formally justifying mean-diagonal normalization in `dsv41_dspark_fold.zig:241-242,334-395`.
- **`gptq_scale_invariant`**: For flipped Cholesky `M = J H J = C Cᵀ`, `R = J C J`, `U = R⁻¹` (`gptq.zig:81-160,364-370`), `U' = s⁻¹·U`, so `U'[j,c] / U'[j,j] = U[j,c] / U[j,j]` and every GPTQ column update is **exact scale-invariant** when no dead channels exist.
- **`meanDiag_scale`, `dampMat_scale_homogeneous`, `damped_psd_is_pd`, `quadForm_congruence`, `congruence_preserves_psd`, `congruence_preserves_pd`**:
  - With all live diagonals, `H + (σ · meanDiag H) I` and `retryBump` (`2σ · damped_mean`) are exact degree-1 homogeneous.
  - Congruence `H_rot = A H Aᵀ` (`quantize.zig:480-492`, `A = H_L · diag(suh)`) preserves PSD always, and preserves strict PD iff every `suh[i] ≠ 0`.
  - Adding `δ I` (`δ > 0`) to any PSD matrix guarantees strict PD (`xᵀ(H + δ I)x ≥ δ ‖x‖² > 0`).
- **`fisher_damped_pos`, `fisher_scales_exact_invariance`, `cauchy_schwarz`**:
  - Damped Fisher `f_j + damp · mean(f)` (`fisher.zig:175,197`) is strictly positive for ALL channels (including zero-Fisher channels) whenever `∑ f_j > 0`.
  - Geometric-mean-1 normalized output scales `t_j` are **exact scale-invariant** under BOTH Fisher rescaling `f' = α·f` (`α > 0`) and weight rescaling `W' = β·W` (`β > 0`, above the `1e-30` floor).
  - Cauchy-Schwarz `(∑ u_j v_j)² ≤ (∑ u_j²)(∑ v_j²)` certifies that `t_j ∝ (c_j / F_j)^(1/4)` (`fisher.zig:4`) is the exact global minimizer of `(∑ F_j t_j²)(∑ c_j / t_j²)`.

---

## 4. Concrete Edge-Case Bugs Discovered (Machine-Checked!)

### Bug 1: Dead-Channel `1.0` Replacement Breaks Scale Invariance & Over-Damps Small-Scale Layers
- **Locations:** `src/encoder/quantize.zig:724` (`if (h[i * n + i] == 0) h[i * n + i] = 1;`) and `src/encoder/gptq.zig:90` (`hd[i] = if (dead[i]) 1 else h[i * n + i];`).
- **Lean 4 Counterexample:** `dead_channel_breaks_scale_invariance` (`LdlqFisherInvariance.lean`).
  For `H = diag(0, 1)`, `σ = 0.01`, rescaling by `α = 0.01` inflates the live channel's relative damping from **1%** (`1.01`) to **50.5%** (`0.01505 = 301/20000` vs expected `0.0101`)!
  On real models where rotated Hessians `H_L diag(suh) H diag(suh) H_L` have typical diagonal `O(RMS(W)²) ≈ 10⁻⁴..10⁻²`, a single dead channel injects an unscaled `1.0` into `diag_sum`, inflating `damp` by `10²–10⁴×`!
  In `dsv41_dspark_fold.zig:334-395`, mean-diagonal normalization before `quantizeDense` also subtly *changes* the effective damping compared to unnormalized `H` whenever any dead channel exists.
- **Machine-Checked Fix (`dead_channel_fix_restores_invariance`):** Compute `mean_live` over strictly positive diagonals (`h[i,i] > 0`), set dead diagonals to `mean_live` (falling back to `1.0` only if all channels are dead), then add `σ * mean_live`. Restores **100% exact scale invariance** and strict PD.

### Bug 2: Additive `+ 1e-10` on Signed Scales Can Cancel to Exact `0.0` (Div-by-Zero / Singular `diag(suh)`)
- **Locations:** `src/encoder/quantize.zig:411` (`s.* = s.* * (...) + 1e-10;`) and `src/encoder/quantize.zig:439` (`suh[r] = sign_in[r] * in_scale / -codebook_scale + 1e-10;`).
- **Lean 4 Counterexample:** `regularize_additive_eps_zero_bug` (`LdlqFisherInvariance.lean`).
  When `sign_out[j] == -1` and `o == 1e-10`, `svh[j] = -1e-10 + 1e-10 = 0.0`, causing division by zero at `quantize.zig:419` (`row[c] /= svh[c]` → `NaN`/`±Inf`). Similarly when `sign_in[r] == +1` and `in_scale == 1e-10 * codebook_scale`, `suh[r] = 0.0`, causing division by zero at `quantize.zig:449` and making `diag(suh)` singular (destroying positive-definiteness of `H_rot`).
- **Fix:** Apply the epsilon to the positive magnitude *before* multiplying by the sign (e.g., `sign_out * (o + 1e-10)` or `std.math.copysign(1e-10, s)`), which is strictly non-zero for both signs.

### Minor Edge Case 3: `scaleScoreSource` / `pullScaleSource` Outlier Overflow (`spec1_kernel.zig:1249,1792`)
- `scaleScoreSource` and `pullScaleSource` recenter every 32 steps without the `fabs(t) > 20.0f` guard (`fpWavaSource:882`). A sample tile with sustained outliers `|t| > 46` saturates all costs to `INF = 65504` (`32 * 46² > 65504`), causing `sv >= INF` → `mv = 0` and returning `shift_acc + 65504` instead of true MSE. Clamping `t` (or recentering every 16 steps for scale probes) prevents silent F16 saturation during `globalScaleBatch`.

---

## 5. Concrete `bento` Optimization Opportunities (with `file:line` Citations)

1. **Tighter Rate-Adaptive `FP-WAVA` Warmup for `K ≥ 3` (`spec1_kernel.zig:87-92`):**
   `defaultWarmup` currently runs `32` steps at `K = 3` (`8× H(15,3) = 4`), `24` steps at `K = 4` (`8× H(15,4) = 3`), and `16` steps at `K = 5..8` (`8×–16× H(15,K) ∈ {1,2}`). Because `H(15, K) ≤ 2` for `K = 5..8` and `H(15, 8) = 1`, testing `W = 8` for `K ≥ 5` (especially `K = 6, 7, 8`, where `8` is already `4×–8×` the exact de Bruijn forgetting horizon!) cuts warmup steps in half (`272 → 264` total DP steps, ~3% kernel time savings) while staying strictly above `4 × H(15, K)`. Similarly, for `K = 3..4` (`H = 4, 3`), `W = 16` is `4×–5.3× H` (saving 16/8 steps vs 32/24).
2. **Eliminate Provably Dead ALU Ops & `q_bounds[127]` in Lever 2 Pull (`spec1_kernel.zig:1466,1496`):**
   - `spec1Bin128_exact` proves `b ≤ 127` ALWAYS and `q_bounds[127]` is NEVER read: remove `return min(b, 127u);` at `spec1_kernel.zig:1466` (just `return b;`).
   - `pullWindowStart_mono_and_bounded` proves `bstarts[e] ≤ max_start` ALWAYS by construction in `buildPullTables`: remove `min(uint(bstarts[e]), max_start)` at `spec1_kernel.zig:1496` (saves 1 `min` ALU instruction per state per step in the hot inner loop!).
3. **Zero-Extra-Load Adaptive Window Expansion / Optimality Check (`spec1_kernel.zig:1495-1528`):**
   By `window_viterbi_exact_certificate`, `w[start]` (`i = 0`) and `w[start + M - 1]` (`i = M - 1`) are already in registers during `emitPullLutScan`. Comparing `best_win` against `min((w[start] - t)², (w[start + M - 1] - t)²)` (right after recentering when `p_min = 0`) certifies 100% exact Viterbi optimality with **0 extra memory loads**. For `K = 8` (`M = 24`) and `K = 7` (`M = 12`), this enables a **2-stage adaptive pull** (scan `M_fast = 8` first; only scan the extra `4` or `16` neighbors on the rare states where the zero-load certificate fails), potentially giving a **1.5×–2.5× speedup at `K = 7, 8`** with strictly *zero* quality loss!
4. **Tighter `pin_pass` for Non-WAVA 2-Pass Fallback / Exact Mode (`encode.zig:14-18`):**
   `tightest_pin_pass_and_warmup_w15` proves `pin_pass = 16` already exceeds `2 × H(15, K)` for ALL `K ∈ {2..8}` (and `> H(15, 1.5) = 9` and `> H(16, 1.5) = 10`). For `K ≥ 4` (`H ≤ 3`), `default_pin_pass = 64` runs `128` pass-0 steps (`> 42× H`), where `pin_pass = 32` (`64` pass-0 steps, `> 21× H`) or `16` (`32` steps, `> 10× H`) cuts pass-0 work by `2×–4×` on CPU/legacy GPU paths.
