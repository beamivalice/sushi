/-
  Bento 59d2d65db. Exact rational matrix arithmetic. Decimal parameters
  denote their design values, before binary rounding. Paths under src/encoder.
-/
import Std
namespace CholeskyDamping

abbrev Vec := Nat → Rat
abbrev Mat := Nat → Vec

def total (f : Vec) : Nat → Rat
  | 0 => 0
  | n+1 => total f n + f n

theorem sum_scale (a : Rat) (f : Vec) (n : Nat) :
    total (fun i => a * f i) n = a * total f n := by
  induction n with
  | zero => simp [total]
  | succ n ih => simp only [total, ih, Rat.mul_add]

private theorem sum_add (f g : Vec) (n : Nat) :
    total (fun i => f i + g i) n = total f n + total g n := by
  induction n with
  | zero => simp only [total]; grind
  | succ n ih => simp only [total, ih]; grind

private theorem sum_mono (f g : Vec) (h : ∀ i, f i ≤ g i) (n : Nat) :
    total f n ≤ total g n := by
  induction n with
  | zero => simp [total]
  | succ n ih => simp only [total]; have := h n; grind

-- hessians.zig:109-129,273-301. X contains the selected rows.
def effective (m cap : Nat) := if cap = 0 then m else min m cap
def gramScale (m cap : Nat) : Rat :=
  if cap = 0 ∨ m ≤ cap then 1 else (m : Rat) / cap
def gram (X : Mat) (m cap i j : Nat) :=
  gramScale m cap * total (fun k => X k i * X k j) (effective m cap)

theorem gram_symmetric (X : Mat) (m cap i j : Nat) :
    gram X m cap i j = gram X m cap j i := by
  unfold gram
  simp only [Rat.mul_comm (X _ i) (X _ j)]

theorem cap_mass (m cap : Nat) :
    gramScale m cap * effective m cap = (m : Rat) := by
  unfold gramScale effective
  split
  · split
    · simp
    · rw [Nat.min_eq_left (by omega)]; simp
  · split
    · omega
    · rw [Nat.min_eq_right (by omega)]
      have h : 0 < (cap : Rat) := Rat.natCast_pos.mpr (by omega)
      exact Rat.div_mul_cancel (by grind)

-- convert.zig:33,313-316,471-508, after successful capture if required.
def eye (i j : Nat) : Rat := if i = j then 1 else 0
def load (source : Bool) (rows threshold : Nat) (H : Mat) : Mat :=
  if source = false ∨ rows = 0 ∨ rows < threshold then eye else H

theorem zero_rows (s : Bool) (t : Nat) (H : Mat) : load s 0 t H = eye := by
  simp [load]

theorem capped_fallback (m : Nat) (H : Mat) :
    load true (effective m 16) 64 H = eye := by
  unfold load effective
  split <;> simp_all <;> omega

theorem threshold_inclusive (r t : Nat) (hr : 0 < r) (ht : t ≤ r) (H : Mat) :
    load true r t H = H := by unfold load; split <;> grind

-- quantize.zig:719-739,1169-1172. Off-diagonal entries are untouched.
def repair (d : Rat) : Rat := if d = 0 then 1 else d
def diagonal (H : Mat) (i : Nat) := H i i
def mean (d : Vec) (n : Nat) := total d n / (n : Rat)
def shift (H : Mat) (a : Rat) : Mat :=
  fun i j => if i = j then H i j + a else H i j
def fixed (H : Mat) : Mat :=
  fun i j => if i = j then repair (H i i) else H i j

theorem repaired_positive (d : Rat) (h : 0 ≤ d) : 0 < repair d := by
  unfold repair; split <;> grind

theorem repaired_mean_positive (d : Vec) (n : Nat) (hn : 0 < n)
    (hd : ∀ i, 0 ≤ d i) : 0 < mean (fun i => repair (d i)) n := by
  have hs : 0 < total (fun i => repair (d i)) n := by
    induction n with
    | zero => omega
    | succ n ih =>
      rw [total]
      have := repaired_positive _ (hd n)
      cases n with
      | zero => simp only [total]; grind
      | succ k => have := ih (by omega); grind
  rw [mean, Rat.div_def]
  exact Rat.mul_pos hs (Rat.inv_pos.mpr (Rat.natCast_pos.mpr hn))

-- A comparison normalization only. quantize.zig:399-408 divides output
-- scales by their mean. Lines 721-734 never divide H by its mean.
def normalize (H : Mat) (n : Nat) : Mat := fun i j => H i j / mean (diagonal H) n

theorem mean_scale (d : Vec) (n : Nat) (c : Rat) :
    mean (fun i => c * d i) n = c * mean d n := by
  rw [mean, sum_scale, mean, Rat.div_def, Rat.div_def, Rat.mul_assoc]

theorem normalize_scale (H : Mat) (n : Nat) (c : Rat) (hc : 0 < c)
    (hm : 0 < mean (diagonal H) n) :
    normalize (fun i j => c * H i j) n = normalize H n := by
  funext i j
  change c * H i j / mean (fun k => c * diagonal H k) n = _
  rw [mean_scale, normalize]
  have := Rat.mul_pos hc hm
  grind

theorem normalized_mean (H : Mat) (n : Nat) (hm : 0 < mean (diagonal H) n) :
    mean (diagonal (normalize H n)) n = 1 := by
  have e : diagonal (normalize H n) = fun i => (mean (diagonal H) n)⁻¹ * diagonal H i := by
    funext i
    simp [diagonal, normalize, Rat.div_def, Rat.mul_comm]
  rw [e, mean_scale]
  grind

-- quantize.zig:11,21,727-739,766-774. b is the recomputed damped mean.
def ridge (m : Rat) : Rat := if 0 < m then (1/40)*m else 0
def bump (b : Rat) : Rat := 2*(1/40)*b
def attempt (m b : Rat) (k : Nat) := ridge m + (k : Rat)*bump b
def retry (failed : Nat) (b : Rat) := failed ≤ 10 ∧ 0 < b
def margin (d radius a : Rat) := d + a - radius

theorem retry_limit (k : Nat) (b : Rat) (hb : 0 < b) :
    retry (k+1) b ↔ k < 10 := by simp [retry, hb]; omega

theorem margin_step (m b d r : Rat) (k : Nat) :
    margin d r (attempt m b (k+1)) = margin d r (attempt m b k) + bump b := by
  simp only [margin, attempt, Rat.natCast_add, show ((1 : Nat) : Rat) = 1 by rfl]
  grind

theorem margin_strict (m b d r : Rat) (k : Nat) (hb : 0 < b) :
    margin d r (attempt m b k) < margin d r (attempt m b (k+1)) := by
  rw [margin_step]; unfold bump; grind

theorem negative_survives : repair (-1) = -1 ∧ ridge 0 = 0 ∧ ¬ retry 1 0 := by
  unfold retry ridge repair; grind

theorem repair_breaks_scaling : repair (2*0) ≠ 2 * repair 0 := by unfold repair; grind

-- Diagonal/off-diagonal split of xᵀHx on [0,n).
def off (H : Mat) (x : Vec) (n i : Nat) :=
  total (fun j => if i = j then 0 else x i * H i j * x j) n
def quad (H : Mat) (x : Vec) (n : Nat) :=
  total (fun i => H i i * (x i * x i) + off H x n i) n
def normSq (x : Vec) (n : Nat) := total (fun i => x i * x i) n
def Sym (H : Mat) := ∀ i j, H i j = H j i
def PSD (H : Mat) (n : Nat) := Sym H ∧ ∀ x, 0 ≤ quad H x n
def SPD (H : Mat) (n : Nat) := Sym H ∧ ∀ x, 0 < normSq x n → 0 < quad H x n

theorem shift_quad (H : Mat) (x : Vec) (a : Rat) (n : Nat) :
    quad (shift H a) x n = quad H x n + a * normSq x n := by
  unfold quad normSq
  rw [← sum_scale, ← sum_add]
  apply congrArg (fun f => total f n)
  funext i
  have e : off (shift H a) x n i = off H x n i := by
    simp (config := { contextual := true }) [off, shift]
  rw [e]; simp only [shift, ite_true]; grind

theorem positive_damping (H : Mat) (n : Nat) (a : Rat) (ha : 0 < a)
    (h : PSD H n) : SPD (shift H a) n := by
  constructor
  · intro i j
    by_cases e : i = j
    · subst j; rfl
    · simp [shift, e, Ne.symm e, h.1 i j]
  · intro x hx
    rw [shift_quad]
    have := Rat.mul_pos ha hx
    have := h.2 x
    grind

theorem repair_psd (H : Mat) (n : Nat) (h : PSD H n) : PSD (fixed H) n := by
  constructor
  · intro i j
    by_cases e : i = j
    · subst j; rfl
    · simp [fixed, e, Ne.symm e, h.1 i j]
  · intro x
    apply Rat.le_trans (h.2 x)
    apply sum_mono
    intro i
    have e : off (fixed H) x n i = off H x n i := by simp (config := { contextual := true }) [off, fixed]
    rw [e]
    have sq : 0 ≤ x i * x i := by
      rcases Rat.le_total (a := 0) (b := x i) with p|p
      · exact Rat.mul_nonneg p p
      · have t : 0 ≤ -x i := by grind
        have := Rat.mul_nonneg t t
        grind
    simp only [fixed, ite_true, repair]
    split
    · rename_i hz; rw [hz, Rat.zero_mul, Rat.one_mul]; grind
    · exact Rat.le_refl

theorem diagonal_positive (H : Mat) (a : Rat) (i : Nat) (ha : 0 < a)
    (hd : 0 ≤ H i i) : 0 < shift H a i i := by simp [shift]; grind

-- quantize.zig:548-602,775-782. Each successful pivot/solve gives
-- a prefix equation. The remaining products vanish by triangularity.
def dot (L : Mat) (i j : Nat) := total (fun k => L i k * L j k)
def Solved (A L : Mat) (n : Nat) :=
  (∀ i j, j < n → i < j → L i j = 0) ∧
  (∀ j, j < n → L j j * L j j = A j j - dot L j j j) ∧
  (∀ i j, i < n → j < i → L i j * L j j = A i j - dot L i j j)

theorem lower_reconstruct (A L : Mat) (N : Nat) (s : Solved A L N) (i j n : Nat)
    (hi : i < N) (hn : n ≤ N)
    (lo : j ≤ i) (hj : j < n) : dot L i j n = A i j := by
  induction n with
  | zero => omega
  | succ n ih =>
    change dot L i j n + L i n * L j n = _
    by_cases e : j = n
    · subst n
      rcases Nat.eq_or_lt_of_le lo with rfl|lt
      · have := s.2.1 j hi; grind
      · have := s.2.2 i j hi lt; grind
    · rw [s.1 j n (by omega) (by omega), ih (by omega) (by omega)]; grind

theorem cholesky (H L : Mat) (a : Rat) (sym : Sym H) (i j n : Nat)
    (s : Solved (shift H a) L n) (hi : i < n) (hj : j < n) :
    dot L i j n = shift H a i j := by
  by_cases lo : j ≤ i
  · exact lower_reconstruct _ _ n s i j n hi (by omega) lo hj
  · have e : dot L i j n = dot L j i n := by
      simp only [dot, Rat.mul_comm (L i _) (L j _)]
    rw [e, lower_reconstruct _ _ n s j i n hj (by omega) (by omega) hi]
    simp [shift, show i ≠ j by omega, show j ≠ i by omega, sym i j]

private theorem single_sum (j n : Nat) (a : Rat) :
    total (fun i => if i = j then a else 0) n = if j < n then a else 0 := by
  induction n with
  | zero => simp [total]
  | succ n ih => rw [total, ih]; grind

private theorem zero_sum (n : Nat) : total (fun _ => 0) n = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [total, ih]; grind

theorem basis_quad (H : Mat) (n j : Nat) (hj : j < n) :
    quad H (eye j) n = H j j := by
  have e : ∀ i, off H (eye j) n i = 0 := by
    intro i
    rw [← zero_sum n]
    apply congrArg (fun f => total f n)
    funext k
    unfold eye
    grind
  unfold quad
  have eq : (fun i => H i i * (eye j i * eye j i) + off H (eye j) n i) =
      fun i => if i = j then H j j else 0 := by
    funext i
    rw [e]
    unfold eye
    grind
  rw [eq, single_sum, ite_eq_left hj]

theorem psd_diagonal (H : Mat) (n i : Nat) (hi : i < n) (h : PSD H n) :
    0 ≤ H i i := by
  rw [← basis_quad H n i hi]
  exact h.2 _

theorem identity_quad (x : Vec) (n : Nat) : quad eye x n = normSq x n := by
  apply congrArg (fun f => total f n)
  funext i
  simp (config := { contextual := true }) [eye, off, zero_sum, Rat.add_zero]

theorem identity_spd (n : Nat) : SPD eye n := by
  constructor
  · intro i j; simp [eye, eq_comm]
  · intro x hx; rw [identity_quad]; exact hx

-- quantize.zig:559-562,576-580,595-598. Binary64 classification of
-- the computed pivot, including both signed zeros and all NaN payloads.
def portablePass (u : BitVec 64) : Prop :=
  0 < u ∧ u ≤ 0x7ff0000000000000
def checkedPass (u : BitVec 64) : Prop :=
  0 < u ∧ u < 0x7ff0000000000000

theorem pivot_gap (u : BitVec 64) :
    (portablePass u ∧ ¬ checkedPass u) ↔ u = 0x7ff0000000000000 := by
  unfold portablePass checkedPass
  bv_decide


-- The ideal root is specified by its square and positive sign. This
-- implication does not require every rational pivot to have a rational root.
theorem successful_solve (A L : Mat) (n : Nat)
    (tri : ∀ i j, j < n → i < j → L i j = 0)
    (root : ∀ j, j < n → 0 < L j j ∧ L j j * L j j = A j j - dot L j j j)
    (solve : ∀ i j, i < n → j < i →
      L i j = (A i j - dot L i j j) / L j j) : Solved A L n := by
  refine ⟨tri, fun j hj => (root j hj).2, ?_⟩
  intro i j hi hj
  have p := (root j (by omega)).1
  rw [solve i j hi hj, Rat.div_mul_cancel (by grind)]

private theorem constant_total (a : Rat) (n : Nat) :
    total (fun _ => a) n = (n : Rat)*a := by
  induction n with
  | zero => simp [total]
  | succ n ih =>
    rw [total, ih, Rat.natCast_add, show ((1 : Nat) : Rat) = 1 by rfl]
    grind

theorem damped_mean (d : Vec) (n : Nat) (hn : 0 < n) (a : Rat) :
    mean (fun i => d i + a) n = mean d n + a := by
  have p := Rat.natCast_pos.mpr hn
  unfold mean
  rw [sum_add d (fun _ => a), constant_total]
  grind

theorem retry_exhaustion :
    (-1 : Rat) + attempt 1 (1 + ridge 1) 10 < 0 := by
  decide +kernel

theorem nonzero_norm (x : Vec) (n j : Nat) (hj : j < n) (hx : x j ≠ 0) :
    0 < normSq x n := by
  have sq (i : Nat) : 0 ≤ x i * x i := by
    rcases Rat.le_total (a := 0) (b := x i) with h|h
    · exact Rat.mul_nonneg h h
    · have p : 0 ≤ -x i := by grind
      have := Rat.mul_nonneg p p
      grind
  have pos : 0 < x j * x j := by
    by_cases p : 0 < x j
    · exact Rat.mul_pos p p
    · have q : 0 < -x j := by grind
      have := Rat.mul_pos q q
      grind
  have le := sum_mono (fun i => if i = j then x j * x j else 0)
    (fun i => x i * x i) (by intro i; split <;> grind) n
  rw [single_sum, ite_eq_left hj] at le
  unfold normSq
  grind

-- The SPD result for the actual initial pass, including zero repair.
theorem initial_spd (H : Mat) (n : Nat) (hn : 0 < n) (h : PSD H n) :
    SPD (shift (fixed H) (ridge (mean (diagonal (fixed H)) n))) n := by
  have hs : 0 < total (diagonal (fixed H)) n := by
    suffices ∀ k, 0 < k → k ≤ n → 0 < total (diagonal (fixed H)) k from
      this n hn (by omega)
    intro k
    induction k with
    | zero => omega
    | succ k ih =>
      intro _ hk
      have p : 0 < diagonal (fixed H) k := by
        simpa [diagonal, fixed] using repaired_positive _ (psd_diagonal H n k (by omega) h)
      rw [total]
      cases k with
      | zero => rw [total]; grind
      | succ k => have := ih (by omega) (by omega); grind
  have hm : 0 < mean (diagonal (fixed H)) n := by
    rw [mean, Rat.div_def]
    exact Rat.mul_pos hs (Rat.inv_pos.mpr (Rat.natCast_pos.mpr hn))
  apply positive_damping _ _ _ _ (repair_psd H n h)
  rw [ridge, ite_eq_left hm]
  exact Rat.mul_pos (by grind) hm

end CholeskyDamping
