import Std.Tactic.BVDecide

/-!
# Polar `24×24` Sphere-Pruned Viterbi: Containment, Distortion Bounds, & Modular Arithmetic

Formal verification (Lean 4.37.0, zero `sorry`, zero `axiom`) of the polar `24×24` spatial grid,
binary search, wrap-around modular arithmetic, Euclidean ring lower bounds, and top-K centroid-ball
exactness / distortion certificates for Sushi's `bento` PAIR1 encoder
(`src/encoder/pair_kernel.zig:1186-1462`).

Proves:
1. **Exact Wrap-Around Modular Arithmetic (`θ_bin` mod 24) & Zero-OOB Indexing**:
   - Euclidean wrap `thetaWrap θ d < 24` and `cellIdx r θ = r * 24 + θ < 576` (bijective).
   - Explicit proof of the C/MSL signed `%` negative-mod hazard (`tmod (-1) 24 = -1 < 0`),
     plus `bv_decide` verification of the GPU-safe unsigned `BitVec 32` wrap `(θ + (24 - k)) % 24`.
   - Circular angular distance `circDist24`: symmetry, bound `≤ 12`, zero iff equal, triangle
     inequality, and exact equivalence with ring offsets `d ∈ [-Δθ, Δθ]`.
2. **`polar_cell` Binary Search Correctness (`pair_kernel.zig:1239-1244, 1450-1455`)**:
   - Exact termination in `≤ 5` iterations (`23 < 2^5`), zero OOB (`mid + 1 ∈ [1, 23]`, proving
     `radial_bounds[0]` and `radial_bounds[24]` are never read), output `< 24`, and exact
     bracketing invariant `(ir > 0 → bounds[ir] < r) ∧ (ir < 23 → r ≤ bounds[ir + 1])`.
3. **Exact Euclidean Distance Lower Bounds Outside Polar Ring `(Δr, Δθ)`**:
   - 2D Cauchy-Schwarz & reverse triangle inequality `‖w - t‖² ≥ (r_w - r_t)²`.
   - Radial exclusion lower bounds (outer & inner rings) for arbitrary monotone quantile boundaries.
   - Exact polar law of cosines AND sharp radius-independent angular cone lower bound
     `S² ‖w - t‖² ≥ r_t² (S⁴ - C²)` (i.e. `‖w - t‖² ≥ r_t² sin²(Δφ)` for all `r_w ≥ 0`), plus
     obtuse-angle bound (`Δθ ≥ 6` bins ⇒ `‖w - t‖² ≥ r_w² + r_t²`) and exact rational `sin²(kπ/12)`
     table for `G = 24`.
4. **Top-K Centroid-Ball Exactness & Distortion Certificates (`buildSphereScatterTable` /
   `buildSpherePullTables`, `pair_kernel.zig:1309-1444`)**:
   - 2D triangle inequality proved from scratch over `Int`.
   - **Provably-Exact Pruning Certificate**: `‖w_best - t‖ + δ ≤ R_K ∧ ‖w - m‖ ≥ R_K → ‖w_best - t‖ ≤ ‖w - t‖`.
   - **Worst-Case Distortion Bound**: `‖w_kept - m‖ ≤ R_K ≤ ‖w_opt - m‖ ∧ ‖t - m‖ ≤ δ → ‖w_kept - t‖ ≤ ‖w_opt - t‖ + 2δ`.
-/

namespace BentoPair1.PolarSphere

/-! ## Part 1: Polar `24×24` Grid Indexing & Modular Wrap-Around Arithmetic -/

def G : Nat := 24
def numCells : Nat := G * G  -- 576

def cellIdx (r θ : Nat) : Nat := r * G + θ

theorem cellIdx_lt {r θ : Nat} (hr : r < G) (hθ : θ < G) :
    cellIdx r θ < numCells := by
  unfold cellIdx numCells G at *; omega

theorem cellIdx_div_mod {r θ : Nat} (hθ : θ < G) :
    cellIdx r θ / G = r ∧ cellIdx r θ % G = θ := by
  unfold cellIdx G at *; omega

/-- Exact mathematical wrap-around `(θ + d) mod 24` using Euclidean modulus (`%` on `Int`). -/
def thetaWrap (θ : Nat) (d : Int) : Nat :=
  (((θ : Int) + d) % 24).toNat

/-- `thetaWrap θ d` is ALWAYS strictly in `[0, 23]` (zero negative values, zero OOB!). -/
theorem thetaWrap_lt (θ : Nat) (d : Int) : thetaWrap θ d < 24 := by
  unfold thetaWrap
  omega

/-- Cell index after any angular offset `d : Int` is ALWAYS `< 576`. -/
theorem cellIdx_wrap_lt {r θ : Nat} (hr : r < 24) (d : Int) :
    cellIdx r (thetaWrap θ d) < 576 :=
  cellIdx_lt hr (thetaWrap_lt θ d)

/--
**Signed C/Metal `%` Hazard Witness**:
In C / Metal Shading Language, `(-1) % 24` uses truncated division (`Int.tmod`), yielding `-1 < 0`,
which causes negative array indexing / OOB UB if used directly as an angular bin offset!
-/
theorem c_signed_mod_negative_hazard : Int.tmod (-1 : Int) 24 = -1 ∧ Int.tmod (-1 : Int) 24 < 0 := by
  decide

/--
**GPU-Safe Unsigned `u32` Wrap-Around (`bv_decide`)**:
For `θ < 24` and step magnitude `k ≤ 24`:
- Forward wrap `(θ + k) % 24` never overflows `u32` and lands in `[0, 23]`.
- Backward wrap `(θ + (24 - k)) % 24` never underflows or overflows `u32`, lands in `[0, 23]`,
  and equals exact Euclidean `(θ - k) mod 24`!
-/
theorem gpu_u32_theta_wrap_safe (θ k : BitVec 32) (hθ : θ < 24#32) (hk : k ≤ 24#32) :
    let fwd := (θ + k) % 24#32
    let bwd := (θ + (24#32 - k)) % 24#32
    fwd < 24#32 ∧ bwd < 24#32 ∧
    ((bwd + k) % 24#32 = θ) ∧ ((fwd + (24#32 - k)) % 24#32 = θ) := by
  bv_decide

/-- Unsigned `u32` backward wrap equals mathematical `thetaWrap θ (-k)`. -/
theorem u32_bwd_eq_thetaWrap (θ k : Nat) (hk : k ≤ 24) :
    (θ + (24 - k)) % 24 = thetaWrap θ (-(k : Int)) := by
  unfold thetaWrap
  omega

/-- Unsigned `u32` forward wrap equals mathematical `thetaWrap θ (+k)`. -/
theorem u32_fwd_eq_thetaWrap (θ k : Nat) :
    (θ + k) % 24 = thetaWrap θ (k : Int) := by
  unfold thetaWrap
  omega

/-- Circular angular bin distance on `ℤ / 24ℤ`. -/
def circDist24 (a b : Nat) : Nat :=
  min ((a + 24 - b % 24) % 24) ((b + 24 - a % 24) % 24)

theorem circDist24_symm (a b : Nat) : circDist24 a b = circDist24 b a := by
  unfold circDist24; omega

theorem circDist24_le_12 (a b : Nat) : circDist24 a b ≤ 12 := by
  unfold circDist24; omega

theorem circDist24_eq_zero_iff {a b : Nat} (ha : a < 24) (hb : b < 24) :
    circDist24 a b = 0 ↔ a = b := by
  unfold circDist24; omega

theorem circDist24_triangle (a b c : Nat) :
    circDist24 a c ≤ circDist24 a b + circDist24 b c := by
  unfold circDist24; omega

/--
**Exact Ring-Membership Equivalence**:
For `a, b < 24` and angular ring radius `Δ ≤ 12`, `b` is within circular distance `Δ` of `a`
iff `b = thetaWrap a d` for some signed offset `d ∈ [-Δ, Δ]`.
-/
theorem circDist24_le_iff_ring {a b Δ : Nat} (ha : a < 24) (hb : b < 24) (hΔ : Δ ≤ 12) :
    circDist24 a b ≤ Δ ↔ ∃ d : Int, -(Δ : Int) ≤ d ∧ d ≤ (Δ : Int) ∧ b = thetaWrap a d := by
  unfold circDist24 thetaWrap
  constructor
  · intro h
    by_cases h1 : (b + 24 - a % 24) % 24 ≤ Δ
    · refine ⟨((b + 24 - a) % 24 : Nat), by omega, by omega, by omega⟩
    · have h2 : (a + 24 - b % 24) % 24 ≤ Δ := by omega
      refine ⟨-(((a + 24 - b) % 24 : Nat) : Int), by omega, by omega, by omega⟩
  · rintro ⟨d, hlo, hhi, heq⟩
    omega

/-! ## Part 2: Exact `polar_cell` Binary Search Correctness (`pair_kernel.zig:1450-1455`) -/

/--
Exact model of `polar_cell`'s binary search loop (`pair_kernel.zig:1239-1244, 1450-1455`):
```c
uint lo = 0u, hi = 23u;
while (lo < hi) {
    const uint mid = (lo + hi) >> 1u;
    if (r > radial_bounds[mid + 1u]) lo = mid + 1u;
    else hi = mid;
}
```
-/
def polarBSearchLoop (bounds : Fin 25 → Int) (r : Int) : Nat → Nat → Nat → Nat
  | 0, lo, _ => lo
  | fuel + 1, lo, hi =>
    if lo < hi then
      let mid := (lo + hi) / 2
      if hmid : mid + 1 < 25 then
        if r > bounds ⟨mid + 1, hmid⟩ then
          polarBSearchLoop bounds r fuel (mid + 1) hi
        else
          polarBSearchLoop bounds r fuel lo mid
      else lo
    else lo

/-- Top-level binary search with exactly 5 iterations (`⌈log₂ 24⌉ = 5`). -/
def polarBSearch (bounds : Fin 25 → Int) (r : Int) : Nat :=
  polarBSearchLoop bounds r 5 0 23

/-- Loop invariant for `polarBSearchLoop`. -/
theorem polarBSearchLoop_spec (bounds : Fin 25 → Int) (r : Int)
    (fuel lo hi : Nat)
    (hle : lo ≤ hi) (hhi : hi ≤ 23)
    (hspan : hi - lo < 2 ^ fuel)
    (hleft : ∀ _ : 0 < lo, bounds ⟨lo, by omega⟩ < r)
    (hright : ∀ hhi' : hi < 23, r ≤ bounds ⟨hi + 1, by omega⟩) :
    ∃ hres : polarBSearchLoop bounds r fuel lo hi ≤ 23,
      (∀ _ : 0 < polarBSearchLoop bounds r fuel lo hi,
        bounds ⟨polarBSearchLoop bounds r fuel lo hi, by omega⟩ < r) ∧
      (∀ h23 : polarBSearchLoop bounds r fuel lo hi < 23,
        r ≤ bounds ⟨polarBSearchLoop bounds r fuel lo hi + 1, by omega⟩) := by
  induction fuel generalizing lo hi with
  | zero =>
    have heq : lo = hi := by simp at hspan; omega
    subst heq
    simp only [polarBSearchLoop]
    exact ⟨hhi, hleft, hright⟩
  | succ fuel ih =>
    simp only [polarBSearchLoop]
    by_cases hlt : lo < hi
    · simp only [hlt, ite_true]
      have hmid_lt : (lo + hi) / 2 + 1 < 25 := by omega
      simp only [hmid_lt, dite_true]
      have hpow : 2 ^ (fuel + 1) = 2 ^ fuel + 2 ^ fuel := by rw [Nat.pow_succ]; omega
      by_cases hcmp : r > bounds ⟨(lo + hi) / 2 + 1, hmid_lt⟩
      · simp only [hcmp, ite_true]
        apply ih ((lo + hi) / 2 + 1) hi (by omega) hhi (by omega)
        · intro _; exact hcmp
        · exact hright
      · simp only [hcmp, ite_false]
        apply ih lo ((lo + hi) / 2) (by omega) (by omega) (by omega)
        · exact hleft
        · intro _; omega
    · simp only [hlt, ite_false]
      have heq : lo = hi := by omega
      subst heq
      exact ⟨hhi, hleft, hright⟩

/--
**Theorem 2a (`polar_cell` Binary Search Exact Postcondition)**:
For ANY `radial_bounds[0..25]` and ANY target radius `r`:
1. `polarBSearch` terminates in `≤ 5` iterations with `ir ∈ [0, 23]` (i.e., `ir < 24`).
2. Every probe index `mid + 1` lies strictly in `[1, 23]` (so `radial_bounds[0]` and
   `radial_bounds[24]` are NEVER accessed, and no OOB read is possible).
3. If `ir > 0`, then `r > radial_bounds[ir]`.
4. If `ir < 23`, then `r ≤ radial_bounds[ir + 1]`.
-/
theorem polarBSearch_correct (bounds : Fin 25 → Int) (r : Int) :
    ∃ hlt : polarBSearch bounds r < 24,
      (∀ _ : 0 < polarBSearch bounds r, bounds ⟨polarBSearch bounds r, by omega⟩ < r) ∧
      (∀ h23 : polarBSearch bounds r < 23, r ≤ bounds ⟨polarBSearch bounds r + 1, by omega⟩) := by
  have ⟨hres, h1, h2⟩ := polarBSearchLoop_spec bounds r 5 0 23 (by decide) (by decide) (by decide)
    (by intro h0; omega) (by intro h23; omega)
  exact ⟨by unfold polarBSearch; omega, h1, h2⟩

/-- Probe safety: whenever `0 ≤ lo < hi ≤ 23`, `mid + 1` is strictly in `[1, 23]`. -/
theorem polarBSearch_probe_range (lo hi : Nat) (hlt : lo < hi) (hhi : hi ≤ 23) :
    1 ≤ (lo + hi) / 2 + 1 ∧ (lo + hi) / 2 + 1 ≤ 23 := by
  omega

/-! ## Part 3: Exact Euclidean Distance Lower Bounds Outside Polar Ring `(Δr, Δθ)` -/

/-- Exact squared Euclidean distance in 2D (`Int`-scaled coordinates). -/
def sqDist (wx wy tx ty : Int) : Int :=
  (wx - tx) * (wx - tx) + (wy - ty) * (wy - ty)

/-- Algebraic 2D Lagrange / Cauchy-Schwarz identity:
`(wx*tx + wy*ty)² + (wx*ty - wy*tx)² = (wx² + wy²)(tx² + ty²)`. -/
theorem lagrange_2d (wx wy tx ty : Int) :
    (wx * tx + wy * ty) * (wx * tx + wy * ty) +
    (wx * ty - wy * tx) * (wx * ty - wy * tx) =
    (wx * wx + wy * wy) * (tx * tx + ty * ty) := by
  grind

private theorem sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have hn : 0 ≤ -x := by omega
    have hm : 0 ≤ (-x) * (-x) := Int.mul_nonneg hn hn
    have heq : (-x) * (-x) = x * x := by grind
    omega

/-- 2D Cauchy-Schwarz inequality: `(wx*tx + wy*ty)² ≤ (wx² + wy²)(tx² + ty²)`. -/
theorem cauchy_schwarz_2d (wx wy tx ty : Int) :
    (wx * tx + wy * ty) * (wx * tx + wy * ty) ≤
    (wx * wx + wy * wy) * (tx * tx + ty * ty) := by
  have h := lagrange_2d wx wy tx ty
  have hsq : 0 ≤ (wx * ty - wy * tx) * (wx * ty - wy * tx) := sq_nonneg _
  omega

/-- Helper: if `a² ≤ b²` and `0 ≤ b`, then `-b ≤ a ∧ a ≤ b`. -/
private theorem abs_le_of_sq_le {a b : Int} (hb : 0 ≤ b) (hsq : a * a ≤ b * b) :
    -b ≤ a ∧ a ≤ b := by
  constructor
  · by_cases h : -b ≤ a
    · exact h
    · exfalso
      have h1 : a + b < 0 := by omega
      have h2 : a - b < 0 := by omega
      have hmul : 0 < (-(a + b)) * (-(a - b)) := Int.mul_pos (by omega) (by omega)
      have heq : (-(a + b)) * (-(a - b)) = a * a - b * b := by grind
      omega
  · by_cases h : a ≤ b
    · exact h
    · exfalso
      have h1 : 0 < a - b := by omega
      have h2 : 0 < a + b := by omega
      have hmul : 0 < (a - b) * (a + b) := Int.mul_pos h1 h2
      have heq : (a - b) * (a + b) = a * a - b * b := by grind
      omega

/--
**Theorem 3a (2D Reverse Triangle Inequality — Exact Radial Lower Bound)**:
For any `w = (wx, wy)` with radius `rw ≥ 0` (`rw² = wx² + wy²`) and `t = (tx, ty)` with radius
`rt ≥ 0` (`rt² = tx² + ty²`):
`‖w - t‖² ≥ (rw - rt)²`!
-/
theorem radial_sqDist_lb (wx wy tx ty rw rt : Int)
    (hrw0 : 0 ≤ rw) (hrt0 : 0 ≤ rt)
    (hrw : wx * wx + wy * wy = rw * rw)
    (hrt : tx * tx + ty * ty = rt * rt) :
    (rw - rt) * (rw - rt) ≤ sqDist wx wy tx ty := by
  have hcs := cauchy_schwarz_2d wx wy tx ty
  rw [hrw, hrt] at hcs
  have hsq_eq : rw * rw * (rt * rt) = (rw * rt) * (rw * rt) := by grind
  rw [hsq_eq] at hcs
  have hdot := (abs_le_of_sq_le (Int.mul_nonneg hrw0 hrt0) hcs).2
  have hexp : sqDist wx wy tx ty = (wx * wx + wy * wy) + (tx * tx + ty * ty) - 2 * (wx * tx + wy * ty) := by
    unfold sqDist; grind
  have hrhs : (rw - rt) * (rw - rt) = rw * rw + rt * rt - 2 * (rw * rt) := by grind
  rw [hexp, hrw, hrt, hrhs]
  omega

/--
**Theorem 3b (Exact Radial Ring Exclusion Lower Bounds — Outer & Inner Rings)**:
For monotone `bounds : Fin 25 → Int`, if `w` is in radial bin `ir_w` and `t` is in radial bin `ir_t`:
1. **Outer ring (`ir_w ≥ ir_t + Δr + 1`)**: `‖w - t‖² ≥ (bounds[ir_t + Δr + 1] - bounds[ir_t + 1])²`.
2. **Inner ring (`ir_t ≥ ir_w + Δr + 1`)**: `‖w - t‖² ≥ (bounds[ir_t] - bounds[ir_t - Δr])²`.
-/
theorem radial_ring_outer_lb (bounds : Fin 25 → Int)
    (hmono : ∀ i j : Fin 25, i.val ≤ j.val → bounds i ≤ bounds j)
    (ir_w ir_t Δr : Nat) (h_out : ir_t + Δr + 1 ≤ ir_w) (hw_lt : ir_w < 24)
    (wx wy tx ty rw rt : Int)
    (hrw0 : 0 ≤ rw) (hrt0 : 0 ≤ rt)
    (hrw : wx * wx + wy * wy = rw * rw)
    (hrt : tx * tx + ty * ty = rt * rt)
    (hw_bin : bounds ⟨ir_w, by omega⟩ ≤ rw)
    (ht_bin : rt ≤ bounds ⟨ir_t + 1, by omega⟩) :
    let gap := bounds ⟨ir_t + Δr + 1, by omega⟩ - bounds ⟨ir_t + 1, by omega⟩
    gap * gap ≤ sqDist wx wy tx ty := by
  have hbase := radial_sqDist_lb wx wy tx ty rw rt hrw0 hrt0 hrw hrt
  have hm1 : bounds ⟨ir_t + 1, by omega⟩ ≤ bounds ⟨ir_t + Δr + 1, by omega⟩ :=
    hmono ⟨ir_t + 1, by omega⟩ ⟨ir_t + Δr + 1, by omega⟩ (by dsimp; omega)
  have hm2 : bounds ⟨ir_t + Δr + 1, by omega⟩ ≤ bounds ⟨ir_w, by omega⟩ :=
    hmono ⟨ir_t + Δr + 1, by omega⟩ ⟨ir_w, by omega⟩ (by dsimp; exact h_out)
  have hgap_nonneg : 0 ≤ bounds ⟨ir_t + Δr + 1, by omega⟩ - bounds ⟨ir_t + 1, by omega⟩ := by omega
  have hgap_le : bounds ⟨ir_t + Δr + 1, by omega⟩ - bounds ⟨ir_t + 1, by omega⟩ ≤ rw - rt := by omega
  have hsq_le : (bounds ⟨ir_t + Δr + 1, by omega⟩ - bounds ⟨ir_t + 1, by omega⟩) *
                (bounds ⟨ir_t + Δr + 1, by omega⟩ - bounds ⟨ir_t + 1, by omega⟩) ≤
                (rw - rt) * (rw - rt) :=
    Int.mul_le_mul hgap_le hgap_le hgap_nonneg (by omega)
  omega

theorem radial_ring_inner_lb (bounds : Fin 25 → Int)
    (hmono : ∀ i j : Fin 25, i.val ≤ j.val → bounds i ≤ bounds j)
    (ir_w ir_t Δr : Nat) (h_in : ir_w + Δr + 1 ≤ ir_t) (ht_lt : ir_t < 24)
    (wx wy tx ty rw rt : Int)
    (hrw0 : 0 ≤ rw) (hrt0 : 0 ≤ rt)
    (hrw : wx * wx + wy * wy = rw * rw)
    (hrt : tx * tx + ty * ty = rt * rt)
    (hw_bin : rw ≤ bounds ⟨ir_w + 1, by omega⟩)
    (ht_bin : bounds ⟨ir_t, by omega⟩ ≤ rt) :
    let gap := bounds ⟨ir_t, by omega⟩ - bounds ⟨ir_t - Δr, by omega⟩
    gap * gap ≤ sqDist wx wy tx ty := by
  have hbase := radial_sqDist_lb wx wy tx ty rw rt hrw0 hrt0 hrw hrt
  have hm1 : bounds ⟨ir_w + 1, by omega⟩ ≤ bounds ⟨ir_t - Δr, by omega⟩ :=
    hmono ⟨ir_w + 1, by omega⟩ ⟨ir_t - Δr, by omega⟩ (by dsimp; omega)
  have hm2 : bounds ⟨ir_t - Δr, by omega⟩ ≤ bounds ⟨ir_t, by omega⟩ :=
    hmono ⟨ir_t - Δr, by omega⟩ ⟨ir_t, by omega⟩ (by dsimp; omega)
  have hgap_nonneg : 0 ≤ bounds ⟨ir_t, by omega⟩ - bounds ⟨ir_t - Δr, by omega⟩ := by omega
  have hgap_le : bounds ⟨ir_t, by omega⟩ - bounds ⟨ir_t - Δr, by omega⟩ ≤ rt - rw := by omega
  have hsq_le : (bounds ⟨ir_t, by omega⟩ - bounds ⟨ir_t - Δr, by omega⟩) *
                (bounds ⟨ir_t, by omega⟩ - bounds ⟨ir_t - Δr, by omega⟩) ≤
                (rt - rw) * (rt - rw) :=
    Int.mul_le_mul hgap_le hgap_le hgap_nonneg (by omega)
  have hsym : (rt - rw) * (rt - rw) = (rw - rt) * (rw - rt) := by grind
  omega

/--
**Theorem 3c (Exact Polar Law of Cosines)**:
For polar-factored vectors `w = (rw * cw, rw * sw)` and `t = (rt * ct, rt * st)` with scaled
unit directions `cw² + sw² = S²` and `ct² + st² = S²`:
`‖w - t‖² = S² (rw - rt)² + 2 rw rt (S² - (cw*ct + sw*st))`.
-/
theorem polar_law_of_cosines (S rw rt cw sw ct st : Int)
    (huw : cw * cw + sw * sw = S * S)
    (hut : ct * ct + st * st = S * S) :
    sqDist (rw * cw) (rw * sw) (rt * ct) (rt * st) =
    S * S * (rw - rt) * (rw - rt) + 2 * rw * rt * (S * S - (cw * ct + sw * st)) := by
  unfold sqDist
  grind

/--
**Theorem 3d (Sharp Radius-Independent Angular Cone Lower Bound)**:
If the scaled direction inner product `dot = cw*ct + sw*st` satisfies `dot ≤ C` with `0 ≤ C ≤ S²`
(where `C / S² = cos(Δφ)` for minimum angular separation `Δφ = Δθ · π / 12` outside angular
ring `Δθ`), then for **ALL** `rw ≥ 0` and `rt ≥ 0`:
`S² · ‖w - t‖² ≥ rt² · (S⁴ - C²)` — i.e., dividing by `S⁴`, `‖w - t‖² ≥ r_t² · sin²(Δφ)`!
Proof: completes the square in `rw`: `S² ‖w - t‖² ≥ (S² rw - C rt)² + rt² (S⁴ - C²)`.
-/
theorem angular_cone_lb (S rw rt cw sw ct st C : Int)
    (hrw : 0 ≤ rw) (hrt : 0 ≤ rt)
    (hC0 : 0 ≤ C)
    (huw : cw * cw + sw * sw = S * S)
    (hut : ct * ct + st * st = S * S)
    (hdot : cw * ct + sw * st ≤ C) :
    rt * rt * (S * S * (S * S) - C * C) ≤
    S * S * sqDist (rw * cw) (rw * sw) (rt * ct) (rt * st) := by
  have hloc := polar_law_of_cosines S rw rt cw sw ct st huw hut
  have h2rr : 0 ≤ 2 * rw * rt := by
    have hrr := Int.mul_nonneg hrw hrt
    have hmul : 2 * rw * rt = 2 * (rw * rt) := by grind
    omega
  have hdiff : S * S - C ≤ S * S - (cw * ct + sw * st) := by omega
  have hmono : 2 * rw * rt * (S * S - C) ≤ 2 * rw * rt * (S * S - (cw * ct + sw * st)) :=
    Int.mul_le_mul_of_nonneg_left hdiff h2rr
  have hstep1 : S * S * (rw - rt) * (rw - rt) + 2 * rw * rt * (S * S - C) ≤
      sqDist (rw * cw) (rw * sw) (rt * ct) (rt * st) := by
    rw [hloc]; omega
  have hS2 : 0 ≤ S * S := sq_nonneg S
  have hstep2 := Int.mul_le_mul_of_nonneg_left hstep1 hS2
  have hcomp :
      S * S * (S * S * (rw - rt) * (rw - rt) + 2 * rw * rt * (S * S - C)) =
      (S * S * rw - C * rt) * (S * S * rw - C * rt) + rt * rt * (S * S * (S * S) - C * C) := by
    grind
  have hsq_nonneg : 0 ≤ (S * S * rw - C * rt) * (S * S * rw - C * rt) := sq_nonneg _
  have _ := hC0
  omega

/--
**Theorem 3e (Obtuse-Angle Cone Bound — `Δθ ≥ 6` bins, i.e., `Δφ ≥ π / 2`)**:
Whenever `cw*ct + sw*st ≤ 0` (`Δθ ≥ 6` angular bins out of 24), for ALL `rw, rt ≥ 0`:
`‖w - t‖² ≥ S² (rw² + rt²) ≥ S² rt²`!
-/
theorem angular_obtuse_lb (S rw rt cw sw ct st : Int)
    (hrw : 0 ≤ rw) (hrt : 0 ≤ rt)
    (huw : cw * cw + sw * sw = S * S)
    (hut : ct * ct + st * st = S * S)
    (hdot : cw * ct + sw * st ≤ 0) :
    S * S * (rw * rw + rt * rt) ≤ sqDist (rw * cw) (rw * sw) (rt * ct) (rt * st) := by
  have hloc := polar_law_of_cosines S rw rt cw sw ct st huw hut
  have hrr : 0 ≤ 2 * rw * rt := by
    have hprod := Int.mul_nonneg hrw hrt
    have hmul : 2 * rw * rt = 2 * (rw * rt) := by grind
    omega
  have hneg : 0 ≤ 2 * rw * rt * (-(cw * ct + sw * st)) :=
    Int.mul_nonneg hrr (by omega)
  have hrew : S * S * (rw - rt) * (rw - rt) + 2 * rw * rt * (S * S - (cw * ct + sw * st)) =
      S * S * (rw * rw + rt * rt) + 2 * rw * rt * (-(cw * ct + sw * st)) := by
    grind
  omega

/--
**Theorem 3f (Exact Algebraic `sin²(k · π / 12)` Bounds for the `G = 24` Polar Grid)**:
Certifies exact rational lower bounds on `sin²(k · π / 12)` for angular gaps `k ∈ {1..6}` bins:
- `k = 1` (`15°`): `sin²(15°) = (2 - √3)/4 > 669 / 10000` (since `(2 - 4·0.0669)² = 1.7324² > 3`)
- `k = 2` (`30°`): `sin²(30°) = 1/4 = 2500 / 10000` (exact)
- `k = 3` (`45°`): `sin²(45°) = 1/2 = 5000 / 10000` (exact)
- `k = 4` (`60°`): `sin²(60°) = 3/4 = 7500 / 10000` (exact)
- `k = 5` (`75°`): `sin²(75°) = (2 + √3)/4 > 9330 / 10000` (since `(4·0.9330 - 2)² = 1.7320² < 3`)
- `k = 6` (`90°`): `sin²(90°) = 1 = 10000 / 10000` (exact)
-/
theorem polar24_sin2_algebraic_bounds :
    -- k=1 (15°): (2 - √3)/4 > 669/10000 ↔ 20000 - 4*669 > 10000√3 ↔ (20000 - 4*669)² > 3 * 10000²
    (20000 - 4 * 669) * (20000 - 4 * 669) > 3 * 10000 * 10000 ∧
    -- k=1 upper tightness: (2 - √3)/4 < 670/10000 ↔ (20000 - 4*670)² < 3 * 10000²
    (20000 - 4 * 670) * (20000 - 4 * 670) < 3 * 10000 * 10000 ∧
    -- k=5 (75°): (2 + √3)/4 > 9330/10000 ↔ 4*9330 - 20000 < 10000√3 ↔ (4*9330 - 20000)² < 3 * 10000²
    (4 * 9330 - 20000) * (4 * 9330 - 20000) < 3 * 10000 * 10000 ∧
    -- k=5 upper tightness: (2 + √3)/4 < 9331/10000 ↔ (4*9331 - 20000)² > 3 * 10000²
    (4 * 9331 - 20000) * (4 * 9331 - 20000) > 3 * 10000 * 10000 := by
  decide

/-! ## Part 4: Centroid-Ball Top-K Containment & Distortion Bounds (`pair_kernel.zig:1309-1444`) -/

/--
**Lemma (2D Euclidean Triangle Inequality, Proved from Scratch over `Int`)**:
For any three points `a, b, c` with nonnegative distances `d_ab, d_bc, d_ac` matching exact
squared Euclidean distances:
`d_ac ≤ d_ab + d_bc` and `d_ab - d_bc ≤ d_ac`.
-/
theorem triangle_ineq_2d (ax ay bx by_ cx cy dab dbc dac : Int)
    (hdab0 : 0 ≤ dab) (hdbc0 : 0 ≤ dbc) (hdac0 : 0 ≤ dac)
    (hdab : sqDist ax ay bx by_ = dab * dab)
    (hdbc : sqDist bx by_ cx cy = dbc * dbc)
    (hdac : sqDist ax ay cx cy = dac * dac) :
    dac ≤ dab + dbc ∧ dab - dbc ≤ dac := by
  -- Vectors u = a - b, v = b - c, u + v = a - c
  let ux := ax - bx; let uy := ay - by_
  let vx := bx - cx; let vy := by_ - cy
  have hu : ux * ux + uy * uy = dab * dab := by unfold sqDist at hdab; grind
  have hv : vx * vx + vy * vy = dbc * dbc := by unfold sqDist at hdbc; grind
  have huv : (ux + vx) * (ux + vx) + (uy + vy) * (uy + vy) = dac * dac := by
    unfold sqDist at hdac; grind
  have hcs := cauchy_schwarz_2d ux uy vx vy
  rw [hu, hv] at hcs
  have hprod : dab * dab * (dbc * dbc) = (dab * dbc) * (dab * dbc) := by grind
  rw [hprod] at hcs
  have hdot := abs_le_of_sq_le (Int.mul_nonneg hdab0 hdbc0) hcs
  have hexp : dac * dac = dab * dab + dbc * dbc + 2 * (ux * vx + uy * vy) := by grind
  constructor
  · have hsq : dac * dac ≤ (dab + dbc) * (dab + dbc) := by grind
    exact (abs_le_of_sq_le (by omega) hsq).2
  · by_cases hpos : dab - dbc ≤ 0
    · omega
    · have hsq : (dab - dbc) * (dab - dbc) ≤ dac * dac := by grind
      exact (abs_le_of_sq_le hdac0 hsq).2

/--
**Theorem 4a (Provably-Exact Top-K Centroid-Ball Pruning Certificate)**:
In `buildSphereScatterTable` (`pair_kernel.zig:1309-1356`) and `buildSpherePullTables`
(`pair_kernel.zig:1361-1444`), cell `c` with centroid `m = (mx, my)` keeps all codewords within
ball radius `R_K` of `m` and prunes codewords with `‖w - m‖ ≥ R_K`.
If target `t` lies within distance `δ` of `m` (`‖t - m‖ ≤ δ`) and a kept codeword `w_best`
satisfies `‖w_best - t‖ + δ ≤ R_K`, then for EVERY pruned codeword `w` (`‖w - m‖ ≥ R_K`):
`‖w_best - t‖ ≤ ‖w - t‖` (and `‖w_best - t‖² ≤ ‖w - t‖²`) — **pruning is 100% PROVABLY EXACT**!
-/
theorem centroid_ball_pruning_exact
    (wx wy tx ty mx my d_wt d_wm d_tm d_best R_K δ : Int)
    (hwt0 : 0 ≤ d_wt) (hwm0 : 0 ≤ d_wm) (htm0 : 0 ≤ d_tm) (hbest0 : 0 ≤ d_best)
    (hwt : sqDist wx wy tx ty = d_wt * d_wt)
    (hwm : sqDist wx wy mx my = d_wm * d_wm)
    (htm : sqDist tx ty mx my = d_tm * d_tm)
    (hcell : d_tm ≤ δ)
    (hpruned : R_K ≤ d_wm)
    (hcert : d_best + δ ≤ R_K) :
    d_best ≤ d_wt ∧ d_best * d_best ≤ sqDist wx wy tx ty := by
  -- Triangle inequality on (w, t, m): d_wm ≤ d_wt + d_tm → d_wt ≥ d_wm - d_tm ≥ R_K - δ ≥ d_best
  have htri := (triangle_ineq_2d wx wy tx ty mx my d_wt d_tm d_wm hwt0 htm0 hwm0 hwt htm hwm).1
  have hle : d_best ≤ d_wt := by omega
  refine ⟨hle, ?_⟩
  rw [hwt]
  exact Int.mul_le_mul hle hle hbest0 hwt0

/--
**Theorem 4b (Exact Worst-Case Distortion Bound for Top-K Centroid-Ball Pruning)**:
Even when pruning is NOT exact, let `w_kept` be any kept codeword (`‖w_kept - m‖ ≤ R_K`) and
`w_opt` be any pruned optimal codeword (`‖w_opt - m‖ ≥ R_K`). If `‖t - m‖ ≤ δ`, then:
`‖w_kept - t‖ ≤ ‖w_opt - t‖ + 2δ` (and `‖w_kept - t‖² ≤ (‖w_opt - t‖ + 2δ)²`)!
-/
theorem centroid_ball_distortion_bound
    (wkx wky wox woy tx ty mx my d_kt d_km d_ot d_om d_tm R_K δ : Int)
    (hkt0 : 0 ≤ d_kt) (hkm0 : 0 ≤ d_km) (hot0 : 0 ≤ d_ot) (hom0 : 0 ≤ d_om) (htm0 : 0 ≤ d_tm)
    (hkt : sqDist wkx wky tx ty = d_kt * d_kt)
    (hkm : sqDist wkx wky mx my = d_km * d_km)
    (hot : sqDist wox woy tx ty = d_ot * d_ot)
    (hom : sqDist wox woy mx my = d_om * d_om)
    (htm : sqDist tx ty mx my = d_tm * d_tm)
    (hcell : d_tm ≤ δ)
    (hkept : d_km ≤ R_K)
    (hopt : R_K ≤ d_om) :
    d_kt ≤ d_ot + 2 * δ ∧ sqDist wkx wky tx ty ≤ (d_ot + 2 * δ) * (d_ot + 2 * δ) := by
  -- d_kt ≤ d_km + d_tm (triangle on wk, m, t)
  have hmt : sqDist mx my tx ty = d_tm * d_tm := by unfold sqDist at htm ⊢; grind
  have htri1 := (triangle_ineq_2d wkx wky mx my tx ty d_km d_tm d_kt hkm0 htm0 hkt0 hkm hmt hkt).1
  -- d_om ≤ d_ot + d_tm (triangle on wo, t, m)
  have htri2 := (triangle_ineq_2d wox woy tx ty mx my d_ot d_tm d_om hot0 htm0 hom0 hot htm hom).1
  have hle : d_kt ≤ d_ot + 2 * δ := by omega
  refine ⟨hle, ?_⟩
  rw [hkt]
  exact Int.mul_le_mul hle hle hkt0 (by omega)

end BentoPair1.PolarSphere
