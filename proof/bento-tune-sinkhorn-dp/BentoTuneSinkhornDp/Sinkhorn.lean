import BentoTuneSinkhornDp.Finite

namespace BentoTuneSinkhornDp

variable {m : Nat}

abbrev Matrix (m : Nat) := Fin m → Vec m

def denom (e : Rat) (x : Vec m) := sum x + e
def norm (e : Rat) (x : Vec m) : Vec m := fun i => x i / denom e x

-- Quotient rule in the form D dy = dx - y dD.
def tangent (e : Rat) (x dx : Vec m) : Vec m :=
  fun i => (dx i - norm e x i * sum dx) / denom e x

def backward (e : Rat) (x g : Vec m) : Vec m :=
  fun i => (g i - dot g (norm e x)) / denom e x

theorem row_safe {e : Rat} (he : 0 < e) {x : Vec m} (hx : ∀ i, 0 ≤ x i) :
    0 < denom e x ∧ ∀ i, 0 ≤ norm e x i := by
  have hd : 0 < denom e x := by unfold denom; have := sum_nonneg hx; grind
  exact ⟨hd, fun i => Rat.mul_nonneg (hx i) (Rat.le_of_lt (Rat.inv_pos.mpr hd))⟩

theorem row_adjoint (e : Rat) (x dx g : Vec m) :
    dot g (tangent e x dx) = dot (backward e x g) dx := by
  let d := denom e x
  let y := norm e x
  refine Eq.trans (b := (dot g dx - dot g y * sum dx) * d⁻¹) ?_ ?_
  · unfold tangent dot
    rw [← sum_right _ (sum dx), ← sum_sub, ← sum_right]
    exact sum_eq fun i => by simp only [y, d, Rat.div_def]; grind
  · unfold backward dot
    rw [← sum_scale, ← sum_sub, ← sum_right]
    exact sum_eq fun i => by simp only [y, d, Rat.div_def]; grind

-- Use x a b in the active orientation (transpose for a column step).
theorem sinkhorn_step_positivity_and_vjp {e : Rat} (he : 0 < e)
    (x dx g : Matrix m) (hx : ∀ a b, 0 ≤ x a b) :
    (∀ a, 0 < denom e (x a) ∧ ∀ b, 0 ≤ norm e (x a) b) ∧
    sum (fun a => dot (g a) (tangent e (x a) (dx a))) =
    sum (fun a => dot (backward e (x a) (g a)) (dx a)) :=
  ⟨fun a => row_safe he (hx a), sum_eq fun _ => row_adjoint ..⟩

-- Each half-step presents its output transposed for the next axis.
def iterate (e : Rat) (x : Matrix m) : Nat → Matrix m
  | 0 => x
  | k+1 => fun a b => norm e (iterate e x k b) a

theorem sinkhorn_iterate_safe {e : Rat} (he : 0 < e) (x : Matrix m)
    (hx : ∀ a b, 0 ≤ x a b) (k : Nat) :
    ∀ a, (∀ b, 0 ≤ iterate e x k a b) ∧ 0 < denom e (iterate e x k a) := by
  induction k with
  | zero => exact fun a => ⟨hx a, (row_safe he (hx a)).1⟩
  | succ k ih =>
    intro a
    have h : ∀ b, 0 ≤ iterate e x (k+1) a b :=
      fun b => (row_safe he (ih b).1).2 a
    exact ⟨h, (row_safe he h).1⟩

def shifted (e : Rat) (p : Vec m) : Vec m := fun i => p i + e

theorem shifted_softmax_vjp (e : Rat) (p g z : Vec m) (hp : sum p = 1) :
    sum (fun i => shifted e p i - e) = 1 ∧
    dot g (softTangent p z) = dot (pull (fun i => shifted e p i - e) g) z := by
  have h : (fun i => shifted e p i - e) = p := funext fun i => by unfold shifted; grind
  rw [h, soft_adjoint]
  exact ⟨hp, by grind⟩

theorem shifted_counterexample {e : Rat} (he : 0 < e) :
    let p : Vec 1 := fun _ => 1
    sum p = 1 ∧ dot p (softTangent p p) ≠ dot (pull (shifted e p) p) p := by
  simp [dot, softTangent, pull, shifted, sum]
  have := Rat.mul_pos he he
  grind

end BentoTuneSinkhornDp
