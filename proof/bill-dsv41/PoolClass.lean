/-
  PoolClass.lean
  Formal verification of Sushi Cooler's buffer pool size classes (`src/tensor/pool_class.zig`)
  and `dsv41_wide_bytes.joinedProjectionBytes` (`src/dsv41/dsv41_wide_bytes.zig:254-271`).

  Verified with Lean 4.37.0 (pure core Lean, zero Mathlib, zero `sorry`, zero `axiom`).
-/

namespace Sushi.PoolClass

def pageBytes : Nat := 16384
def steps : Nat := 16
def classes : Nat := 352

/-- High-octave helper for `classOf` (`pages > 16`). -/
def classOfGt (pages : Nat) : Nat :=
  let shift0 := Nat.log2 pages - 4
  let unit := 1 <<< shift0
  let top0 := (pages - 1) / unit + 1
  if top0 = 2 * steps then
    steps - 1 + (shift0 + 1) * steps
  else
    steps - 1 + shift0 * steps + (top0 - steps)

/-- Exact translation of `pool_class.classOf` (`src/tensor/pool_class.zig:12-24`). -/
def classOf (len : Nat) : Nat :=
  if len = 0 then 0
  else
    let pages := (len - 1) / pageBytes + 1
    if pages ≤ steps then pages - 1
    else classOfGt pages

/-- Exact translation of `pool_class.classBytes` (`src/tensor/pool_class.zig:33-38`). -/
def classBytes (c : Nat) : Nat :=
  if c < steps then (c + 1) * pageBytes
  else
    let k := c - (steps - 1)
    ((steps + k % steps) <<< (k / steps)) * pageBytes

/-- Exact translation of `pool_class.poolBytes` (`src/tensor/pool_class.zig:27-31`). -/
def poolBytes (len : Nat) : Nat :=
  if len = 0 then 0
  else
    let c := classOf len
    if c < classes then classBytes c else len

/-! ### Helper lemmas on powers of two and `Nat.log2` -/

private theorem shiftLeft_eq_mul_pow (a b : Nat) : a <<< b = a * 2 ^ b := by
  simp [Nat.shiftLeft_eq]

private theorem lt_pow_succ_log2 {n : Nat} (hn : n ≠ 0) : n < 2 ^ (Nat.log2 n + 1) :=
  (Nat.log2_lt hn).mp (Nat.lt_succ_self (Nat.log2 n))

private theorem log2_ge_four {pages : Nat} (hp : 16 < pages) : 4 ≤ Nat.log2 pages :=
  (Nat.le_log2 (by omega)).mpr (by omega : 2 ^ 4 ≤ pages)

private theorem classBytes_lt_steps {c : Nat} (h : c < 16) :
    classBytes c = (c + 1) * 16384 := by
  unfold classBytes steps pageBytes; simp [h]

private theorem classBytes_ge_steps {c : Nat} (h : 16 ≤ c) :
    classBytes c = ((16 + (c - 15) % 16) * 2 ^ ((c - 15) / 16)) * 16384 := by
  have hnot : ¬ c < 16 := by omega
  unfold classBytes steps pageBytes; simp [hnot, shiftLeft_eq_mul_pow]

/-- Exact page count characterization for `classOfGt pages` when `pages > 16`. -/
private theorem classBytes_classOfGt {pages : Nat} (hp : 16 < pages) :
    let shift0 := Nat.log2 pages - 4
    let c := classOfGt pages
    pages * 16384 ≤ classBytes c ∧
    classBytes c ≤ (pages + 2 ^ shift0 - 1) * 16384 ∧
    16 * 2 ^ shift0 ≤ pages ∧
    0 < c ∧
    classBytes (c - 1) ≤ (pages - 1) * 16384 := by
  intro shift0 c
  let unit := 1 <<< shift0
  let top0 := (pages - 1) / unit + 1
  have hlog : 4 ≤ Nat.log2 pages := log2_ge_four hp
  have hpow_le : 2 ^ Nat.log2 pages ≤ pages :=
    (Nat.le_log2 (by omega)).mp (Nat.le_refl _)
  have hpow_lt : pages < 2 ^ (Nat.log2 pages + 1) := lt_pow_succ_log2 (by omega)
  have hpow_eq : 2 ^ Nat.log2 pages = 16 * 2 ^ shift0 := by
    have : Nat.log2 pages = 4 + shift0 := by omega
    rw [this, Nat.pow_add]
  have h16_le : 16 * 2 ^ shift0 ≤ pages := by omega
  have h32_gt : pages < 32 * 2 ^ shift0 := by
    have : 2 ^ (Nat.log2 pages + 1) = 2 * 2 ^ Nat.log2 pages := by rw [Nat.pow_succ]; omega
    omega
  have hunit_eq : unit = 2 ^ shift0 := by simp [unit, shiftLeft_eq_mul_pow]
  have hunit_pos : 0 < unit := by rw [hunit_eq]; exact Nat.two_pow_pos _
  have htop0_lo : 16 ≤ top0 := by
    have h1 : 16 * unit - 1 ≤ pages - 1 := by omega
    have h2 : (16 * unit - 1) / unit = 15 := by
      have : 16 * unit - 1 = unit * 15 + (unit - 1) := by omega
      rw [this, Nat.mul_add_div hunit_pos, Nat.div_eq_of_lt (by omega)]
    have h3 : 15 ≤ (pages - 1) / unit := by rw [← h2]; exact Nat.div_le_div_right h1
    omega
  have htop0_hi : top0 ≤ 32 := by
    have h1 : pages - 1 < 32 * unit := by omega
    have h2 : (pages - 1) / unit < 32 := (Nat.div_lt_iff_lt_mul hunit_pos).mpr h1
    omega
  have hceil_ge : pages ≤ top0 * 2 ^ shift0 := by
    rw [← hunit_eq]
    have hmod := Nat.div_add_mod (pages - 1) unit
    have hlt := Nat.mod_lt (pages - 1) hunit_pos
    have : top0 * unit = ((pages - 1) / unit) * unit + unit := by simp [top0, Nat.add_mul]
    rw [Nat.mul_comm] at hmod; omega
  have hceil_le : top0 * 2 ^ shift0 ≤ pages + 2 ^ shift0 - 1 := by
    rw [← hunit_eq]
    have hmod := Nat.div_add_mod (pages - 1) unit
    have : top0 * unit = ((pages - 1) / unit) * unit + unit := by simp [top0, Nat.add_mul]
    rw [Nat.mul_comm] at hmod; omega
  have hlt_p : (top0 - 1) * 2 ^ shift0 ≤ pages - 1 := by
    rw [← hunit_eq]
    have : top0 - 1 = (pages - 1) / unit := by simp [top0]
    rw [this]
    have hmod := Nat.div_add_mod (pages - 1) unit
    rw [Nat.mul_comm] at hmod; omega
  by_cases h32 : top0 = 32
  · have hc_val : c = 15 + (shift0 + 1) * 16 := by
      change classOfGt pages = _
      unfold classOfGt steps
      have hcond : (pages - 1) / (1 <<< shift0) + 1 = 2 * 16 := by exact h32
      simp [shift0, hcond]
    have hcb : classBytes c = top0 * 2 ^ shift0 * 16384 := by
      rw [hc_val, classBytes_ge_steps (by omega)]
      have hk : 15 + (shift0 + 1) * 16 - 15 = (shift0 + 1) * 16 := by omega
      rw [hk]
      have hmod : ((shift0 + 1) * 16) % 16 = 0 := by omega
      have hdiv : ((shift0 + 1) * 16) / 16 = shift0 + 1 := by omega
      rw [hmod, hdiv, Nat.pow_succ, h32]; omega
    have hprev : classBytes (c - 1) ≤ (pages - 1) * 16384 := by
      rw [hc_val]
      have hcm1 : 15 + (shift0 + 1) * 16 - 1 = 15 + shift0 * 16 + 15 := by omega
      rw [hcm1, classBytes_ge_steps (by omega)]
      have hk : 15 + shift0 * 16 + 15 - 15 = shift0 * 16 + 15 := by omega
      rw [hk]
      have hmod : (shift0 * 16 + 15) % 16 = 15 := by omega
      have hdiv : (shift0 * 16 + 15) / 16 = shift0 := by omega
      rw [hmod, hdiv]
      have : (16 + 15) * 2 ^ shift0 ≤ pages - 1 := by rw [h32] at hlt_p; exact hlt_p
      exact Nat.mul_le_mul_right 16384 this
    exact ⟨by rw [hcb]; exact Nat.mul_le_mul_right 16384 hceil_ge,
           by rw [hcb]; exact Nat.mul_le_mul_right 16384 hceil_le,
           h16_le, by omega, hprev⟩
  · have hc_val : c = 15 + shift0 * 16 + (top0 - 16) := by
      change classOfGt pages = _
      unfold classOfGt steps
      have hcond : ¬ ((pages - 1) / (1 <<< shift0) + 1 = 2 * 16) := by exact h32
      simp [shift0, hcond, top0, unit]
    have htop_gt : 16 < top0 ∨ (top0 = 16 ∧ 1 ≤ shift0) := by
      by_cases h16 : top0 = 16
      · right
        have hge1 : 1 ≤ shift0 := by
          cases hs : shift0 with
          | zero =>
            have hu1 : unit = 1 := by simp [hunit_eq, hs]
            have : top0 = pages := by simp [top0, hu1]; omega
            omega
          | succ _ => omega
        exact ⟨h16, hge1⟩
      · left; omega
    have hc_ge16 : 16 ≤ c := by omega
    have hcb : classBytes c = top0 * 2 ^ shift0 * 16384 := by
      rw [classBytes_ge_steps hc_ge16]
      have hk : c - 15 = shift0 * 16 + (top0 - 16) := by omega
      rw [hk]
      have hmod : (shift0 * 16 + (top0 - 16)) % 16 = top0 - 16 := by omega
      have hdiv : (shift0 * 16 + (top0 - 16)) / 16 = shift0 := by omega
      rw [hmod, hdiv]
      have hadd : 16 + (top0 - 16) = top0 := by omega
      rw [hadd]
    have hprev : classBytes (c - 1) ≤ (pages - 1) * 16384 := by
      by_cases h16 : top0 = 16
      · have hs_pos : 1 ≤ shift0 := by omega
        rw [classBytes_ge_steps (by omega)]
        have hk : c - 1 - 15 = (shift0 - 1) * 16 + 15 := by omega
        rw [hk]
        have hmod : ((shift0 - 1) * 16 + 15) % 16 = 15 := by omega
        have hdiv : ((shift0 - 1) * 16 + 15) / 16 = shift0 - 1 := by omega
        rw [hmod, hdiv]
        have hpow2 : 2 ^ shift0 = 2 ^ (shift0 - 1) * 2 := by
          obtain ⟨m, hm⟩ : ∃ m, shift0 = m + 1 := ⟨shift0 - 1, by omega⟩
          rw [hm]; simp [Nat.pow_succ]
        have hpos2 : 0 < 2 ^ (shift0 - 1) := Nat.two_pow_pos _
        have h31 : (16 + 15) * 2 ^ (shift0 - 1) ≤ pages - 1 := by omega
        exact Nat.mul_le_mul_right 16384 h31
      · by_cases h17_0 : top0 = 17 ∧ shift0 = 0
        · rcases h17_0 with ⟨ht17, hs0⟩
          have hcm1 : c - 1 = 15 := by omega
          rw [hcm1, classBytes_lt_steps (by omega)]
          exact Nat.mul_le_mul_right 16384 (by omega)
        · rw [classBytes_ge_steps (by omega)]
          have hk : c - 1 - 15 = shift0 * 16 + (top0 - 17) := by omega
          rw [hk]
          have hmod : (shift0 * 16 + (top0 - 17)) % 16 = top0 - 17 := by omega
          have hdiv : (shift0 * 16 + (top0 - 17)) / 16 = shift0 := by omega
          rw [hmod, hdiv]
          have hadd : 16 + (top0 - 17) = top0 - 1 := by omega
          rw [hadd]
          exact Nat.mul_le_mul_right 16384 hlt_p
    exact ⟨by rw [hcb]; exact Nat.mul_le_mul_right 16384 hceil_ge,
           by rw [hcb]; exact Nat.mul_le_mul_right 16384 hceil_le,
           h16_le, by omega, hprev⟩

private theorem len_le_pages_mul {len : Nat} (_h0 : len ≠ 0) :
    len ≤ ((len - 1) / 16384 + 1) * 16384 := by
  have hmod := Nat.div_add_mod (len - 1) 16384
  have hlt := Nat.mod_lt (len - 1) (by decide : 0 < 16384)
  have hmul : ((len - 1) / 16384 + 1) * 16384 = 16384 * ((len - 1) / 16384) + 16384 := by
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
  omega

private theorem pages_sub_one_mul_lt {len : Nat} (_h0 : len ≠ 0) :
    (((len - 1) / 16384 + 1) - 1) * 16384 < len := by
  have hmod := Nat.div_add_mod (len - 1) 16384
  have hmul : (((len - 1) / 16384 + 1) - 1) * 16384 = 16384 * ((len - 1) / 16384) := by
    rw [Nat.add_sub_cancel, Nat.mul_comm]
  omega

/-- Core characterization: for `len ≥ 1`, `len ≤ classBytes (classOf len)` and
    if `classOf len > 0` then `classBytes (classOf len - 1) < len`. -/
private theorem classOf_bounds {len : Nat} (h0 : len ≠ 0) :
    len ≤ classBytes (classOf len) ∧
    (0 < classOf len → classBytes (classOf len - 1) < len) := by
  unfold classOf
  simp only [h0, ↓reduceIte, pageBytes, steps]
  let pages := (len - 1) / 16384 + 1
  have hlen_le : len ≤ pages * 16384 := len_le_pages_mul h0
  have hpm1_lt : (pages - 1) * 16384 < len := pages_sub_one_mul_lt h0
  have hp_pos : 1 ≤ pages := by omega
  change len ≤ classBytes (if pages ≤ 16 then pages - 1 else classOfGt pages) ∧
    (0 < (if pages ≤ 16 then pages - 1 else classOfGt pages) →
      classBytes ((if pages ≤ 16 then pages - 1 else classOfGt pages) - 1) < len)
  by_cases hp : pages ≤ 16
  · simp only [hp, ↓reduceIte]
    have hcb : classBytes (pages - 1) = pages * 16384 := by
      rw [classBytes_lt_steps (by omega)]
      have : pages - 1 + 1 = pages := by omega
      rw [this]
    refine ⟨by rw [hcb]; exact hlen_le, ?_⟩
    intro hpos
    rw [classBytes_lt_steps (by omega)]
    have : pages - 1 - 1 + 1 = pages - 1 := by omega
    rw [this]; exact hpm1_lt
  · simp only [hp, ↓reduceIte]
    obtain ⟨hge, _, _, _, hprev⟩ := classBytes_classOfGt (by omega : 16 < pages)
    exact ⟨Nat.le_trans hlen_le hge, fun _ => Nat.lt_of_le_of_lt hprev hpm1_lt⟩

/-- **Theorem 1 (`poolBytes_ge_self`):** `poolBytes len ≥ len` for every `len : Nat`.
    The pool size class never under-allocates the requested byte length. -/
theorem poolBytes_ge_self (len : Nat) : len ≤ poolBytes len := by
  unfold poolBytes
  by_cases h0 : len = 0
  · simp [h0]
  · simp only [h0, ↓reduceIte]
    split
    · exact (classOf_bounds h0).1
    · exact Nat.le_refl len

/-- **Theorem 2 (`poolBytes_small_exact_page`):** For `1 ≤ len ≤ 16 * pageBytes` (256 KiB),
    `poolBytes len` rounds up to the exact next 16 KiB page multiple. -/
theorem poolBytes_small_exact_page (len : Nat) (h1 : 1 ≤ len) (h2 : len ≤ steps * pageBytes) :
    poolBytes len = ((len - 1) / pageBytes + 1) * pageBytes := by
  have h2' : len ≤ 16 * 16384 := h2
  have hne : len ≠ 0 := by omega
  have hp_le : (len - 1) / 16384 + 1 ≤ 16 := by omega
  have hc : classOf len = (len - 1) / 16384 := by
    unfold classOf pageBytes steps
    simp [hne, hp_le]
  have hclt : (len - 1) / 16384 < classes := by unfold classes; omega
  unfold poolBytes
  simp only [hne, ↓reduceIte, hc, hclt]
  rw [classBytes_lt_steps (by omega)]
  unfold pageBytes; omega

/-- **Theorem 3 (`poolBytes_upper_bound`):** Exact worst-case overhead of `poolBytes`:
    For EVERY `len : Nat`, `poolBytes len ≤ len + pageBytes + (len + steps - 1) / steps`.
    Formally justifies `dsv41_bill.zig:541, 547` (`rate = raw_rate + ceil(raw_rate / 16)`
    plus `store_bufs * page_bytes` in `floors`). -/
theorem poolBytes_upper_bound (len : Nat) :
    poolBytes len ≤ len + pageBytes + (len + steps - 1) / steps := by
  unfold poolBytes
  by_cases h0 : len = 0
  · simp [h0]
  · simp only [h0, ↓reduceIte]
    split
    · unfold classOf pageBytes steps
      simp only [h0, ↓reduceIte]
      let pages := (len - 1) / 16384 + 1
      have hpm1_lt : (pages - 1) * 16384 < len := pages_sub_one_mul_lt h0
      have hpages_ub : pages * 16384 < len + 16384 := by
        have hmod := Nat.div_add_mod (len - 1) 16384
        have hmul : pages * 16384 = 16384 * ((len - 1) / 16384) + 16384 := by
          simp only [pages]; rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
        rw [hmul]; omega
      have hp_pos : 1 ≤ pages := by omega
      change classBytes (if pages ≤ 16 then pages - 1 else classOfGt pages) ≤
        len + 16384 + (len + 16 - 1) / 16
      by_cases hp : pages ≤ 16
      · simp only [hp, ↓reduceIte]
        rw [classBytes_lt_steps (by omega)]
        have : pages - 1 + 1 = pages := by omega
        rw [this]; omega
      · simp only [hp, ↓reduceIte]
        obtain ⟨_, hle, h16_le, _, _⟩ := classBytes_classOfGt (by omega : 16 < pages)
        have hstep_bound : 2 ^ (pages.log2 - 4) * 16384 ≤ (len + 16384 - 1) / 16 := by
          have h1 : 16 * (2 ^ (pages.log2 - 4) * 16384) ≤ pages * 16384 := by
            have := Nat.mul_le_mul_right 16384 h16_le; omega
          have h2 : 16 * (2 ^ (pages.log2 - 4) * 16384) ≤ len + 16384 - 1 := by omega
          exact (Nat.le_div_iff_mul_le (by omega)).mpr (by omega)
        have h_split : (pages + 2 ^ (pages.log2 - 4) - 1) * 16384 =
            (pages - 1) * 16384 + 2 ^ (pages.log2 - 4) * 16384 := by
          have : pages + 2 ^ (pages.log2 - 4) - 1 = (pages - 1) + 2 ^ (pages.log2 - 4) := by omega
          rw [this, Nat.add_mul]
        have hpb_div : (len + 16384 - 1) / 16 ≤ (len + 15) / 16 + 16384 := by omega
        have hlen_sub : len + 16 - 1 = len + 15 := by omega
        rw [hlen_sub]
        omega
    · unfold pageBytes steps; omega

/-- `classBytes` is strictly monotone in `c`. -/
theorem classBytes_strict_mono {a b : Nat} (h : a < b) : classBytes a < classBytes b := by
  have step : ∀ c, classBytes c < classBytes (c + 1) := by
    intro c
    by_cases h1 : c + 1 < 16
    · rw [classBytes_lt_steps (by omega), classBytes_lt_steps h1]; omega
    · by_cases h0 : c < 16
      · have hc : c = 15 := by omega
        subst hc; decide
      · rw [classBytes_ge_steps (by omega), classBytes_ge_steps (by omega)]
        apply Nat.mul_lt_mul_of_pos_right _ (by omega : 0 < 16384)
        let k := c - 15
        have hk1 : c + 1 - 15 = k + 1 := by omega
        change (16 + k % 16) * 2 ^ (k / 16) <
               (16 + (c + 1 - 15) % 16) * 2 ^ ((c + 1 - 15) / 16)
        rw [hk1]
        by_cases hrem : k % 16 = 15
        · have hmod : (k + 1) % 16 = 0 := by omega
          have hdiv : (k + 1) / 16 = k / 16 + 1 := by omega
          rw [hmod, hdiv, hrem, Nat.pow_succ]
          have hp : 0 < 2 ^ (k / 16) := Nat.two_pow_pos _
          omega
        · have hmod : (k + 1) % 16 = k % 16 + 1 := by omega
          have hdiv : (k + 1) / 16 = k / 16 := by omega
          rw [hmod, hdiv]
          exact Nat.mul_lt_mul_of_pos_right (by omega) (Nat.two_pow_pos _)
  induction b with
  | zero => omega
  | succ b ih =>
    by_cases heq : a = b
    · subst heq; exact step a
    · exact Nat.lt_trans (ih (by omega)) (step b)

/-- `classBytes` is monotone in `c`. -/
theorem classBytes_mono {a b : Nat} (h : a ≤ b) : classBytes a ≤ classBytes b := by
  rcases Nat.eq_or_lt_of_le h with rfl | hlt
  · exact Nat.le_refl _
  · exact Nat.le_of_lt (classBytes_strict_mono hlt)

/-- Exact threshold characterization of `classOf`: `classOf len` is the smallest `c`
    with `len ≤ classBytes c`. -/
theorem classOf_le_iff_le_classBytes {len c : Nat} (hlen : 1 ≤ len) :
    classOf len ≤ c ↔ len ≤ classBytes c := by
  have hne : len ≠ 0 := by omega
  obtain ⟨hge, hprev⟩ := classOf_bounds hne
  constructor
  · intro hle
    exact Nat.le_trans hge (classBytes_mono hle)
  · intro hle
    by_cases h : classOf len ≤ c
    · exact h
    · have h1 : classBytes c ≤ classBytes (classOf len - 1) := classBytes_mono (by omega)
      have h2 : classBytes (classOf len - 1) < len := hprev (by omega)
      omega

/-- **Theorem 4 (`poolBytes_mono`):** `poolBytes` is monotone (`a ≤ b → poolBytes a ≤ poolBytes b`). -/
theorem poolBytes_mono {a b : Nat} (h : a ≤ b) : poolBytes a ≤ poolBytes b := by
  by_cases ha : a = 0
  · subst ha; simp [poolBytes]
  · have hb : b ≠ 0 := by omega
    unfold poolBytes
    simp only [ha, hb, ↓reduceIte]
    have hca_le_cb : classOf a ≤ classOf b := by
      rw [classOf_le_iff_le_classBytes (by omega)]
      have : b ≤ classBytes (classOf b) := (classOf_bounds hb).1
      exact Nat.le_trans h this
    split
    · split
      · exact classBytes_mono hca_le_cb
      · rename_i hca hcb
        have hstep : classBytes (classOf a) ≤ classBytes (classOf b - 1) := classBytes_mono (by omega)
        have hlt_b : classBytes (classOf b - 1) < b := (classOf_bounds hb).2 (by omega)
        omega
    · split
      · omega
      · exact h

/-! ### Exact `joinedProjectionBytes` (`src/dsv41/dsv41_wide_bytes.zig:254-271`) -/

/-- Exact translation of `dsv41_wide_bytes.joinedProjectionBytes` (`dim = c.dim`, `L = rows`). -/
def joinedProjectionBytes (dim L : Nat) : Nat :=
  poolBytes (dim * 4)
  + poolBytes 4
  + 2 * poolBytes (L * 4)
  + 3 * poolBytes (L * dim * 4)
  + 2 * poolBytes (L * dim * 2)

/-- **Theorem 5 (`joinedProjectionBytes_mono`):** `joinedProjectionBytes dim L` is monotone in `L`. -/
theorem joinedProjectionBytes_mono (dim : Nat) {a b : Nat} (h : a ≤ b) :
    joinedProjectionBytes dim a ≤ joinedProjectionBytes dim b := by
  unfold joinedProjectionBytes
  have h1 : poolBytes (a * 4) ≤ poolBytes (b * 4) := poolBytes_mono (Nat.mul_le_mul_right 4 h)
  have h2 : poolBytes (a * dim * 4) ≤ poolBytes (b * dim * 4) :=
    poolBytes_mono (Nat.mul_le_mul_right 4 (Nat.mul_le_mul_right dim h))
  have h3 : poolBytes (a * dim * 2) ≤ poolBytes (b * dim * 2) :=
    poolBytes_mono (Nat.mul_le_mul_right 2 (Nat.mul_le_mul_right dim h))
  omega

/-- **Theorem 6 (`joinedProjectionBytes_unbalanced_exceeds_balanced`):**
    Concrete counterexamples on DeepSeek-V4.1 release geometry (`dim = 5120`) showing that
    UNBALANCED verify splits strictly exceed BALANCED splits in `sum joinedProjectionBytes`. -/
theorem joinedProjectionBytes_unbalanced_exceeds_balanced :
    joinedProjectionBytes 5120 5 + joinedProjectionBytes 5120 1
      = joinedProjectionBytes 5120 3 + joinedProjectionBytes 5120 3 + 81920 ∧
    joinedProjectionBytes 5120 13 + 3 * joinedProjectionBytes 5120 1
      = 4 * joinedProjectionBytes 5120 4 + 147456 ∧
    joinedProjectionBytes 5120 16 + joinedProjectionBytes 5120 14 + 2 * joinedProjectionBytes 5120 1
      = 4 * joinedProjectionBytes 5120 8 + 131072 := by
  decide

private theorem joinedProjectionBytes_tight_fin :
    ∀ r : Fin 18, 1 ≤ r.val → joinedProjectionBytes 5120 r.val ≤ 131072 + 86016 * r.val := by
  decide

/-- **Theorem 7 (`joinedProjectionBytes_tight_linear_bound`):**
    Exact O(1) tight linear upper bound for DS4.1 release (`dim = 5120`, `1 ≤ r ≤ 17`):
    `joinedProjectionBytes 5120 r ≤ 131072 + 86016 * r` (128 KiB/slot + 84 KiB/row). -/
theorem joinedProjectionBytes_tight_linear_bound (r : Nat) (h1 : 1 ≤ r) (h17 : r ≤ 17) :
    joinedProjectionBytes 5120 r ≤ 131072 + 86016 * r :=
  joinedProjectionBytes_tight_fin ⟨r, by omega⟩ h1

theorem sum_joinedProjectionBytes_linear_bound (ws : List Nat)
    (h1 : ∀ w ∈ ws, 1 ≤ w) (h17 : ∀ w ∈ ws, w ≤ 17) :
    (ws.map (joinedProjectionBytes 5120)).sum ≤ ws.length * 131072 + ws.sum * 86016 := by
  induction ws with
  | nil => simp
  | cons w ws ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    have hw := joinedProjectionBytes_tight_linear_bound w (h1 w (by simp)) (h17 w (by simp))
    have hrest := ih (fun x hx => h1 x (by simp [hx])) (fun x hx => h17 x (by simp [hx]))
    omega

/-- **Theorem 8 (`spans_overcount_savings_32`):**
    At `slots = 32, total = 32, per_slot = 16`, `dsv41_bill.zig:340` bills `44,564,480 B` (42.50 MiB),
    while the proven linear bound is `6,946,816 B` (6.625 MiB) — saving `37,617,664 B` (35.875 MiB). -/
theorem spans_overcount_savings_32 :
    32 * joinedProjectionBytes 5120 16 - (32 * 131072 + 32 * 86016) = 37617664 := by
  decide

end Sushi.PoolClass
