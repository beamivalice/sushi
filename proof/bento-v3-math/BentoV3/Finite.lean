import Std

namespace BentoV3

variable {n : Nat}

def sum : {n : Nat} → (Fin n → Rat) → Rat
  | 0, _ => 0
  | _+1, f => f 0 + sum (fun i => f i.succ)

theorem sum_add (f g : Fin n → Rat) :
    sum (fun i => f i + g i) = sum f + sum g := by
  induction n with
  | zero => simp only [sum]; grind
  | succ n ih => simp only [sum]; rw [ih (fun i => f i.succ) (fun i => g i.succ)]; grind

theorem sum_scale (a : Rat) (f : Fin n → Rat) :
    sum (fun i => a * f i) = a * sum f := by
  induction n with
  | zero => simp only [sum]; grind
  | succ n ih => simp only [sum]; rw [ih, Rat.mul_add]

theorem sum_const (a : Rat) : sum (fun _ : Fin n => a) = n * a := by
  induction n with
  | zero => simp only [sum]; grind
  | succ n ih => rw [sum, ih]; grind

theorem sum_mono {f g : Fin n → Rat} (h : ∀ i, f i ≤ g i) : sum f ≤ sum g := by
  induction n with
  | zero => simp only [sum]; grind
  | succ n ih =>
    simp only [sum]
    have := ih (f := fun i => f i.succ) (g := fun i => g i.succ) (fun i => h i.succ)
    have := h 0
    grind

theorem sum_nonneg {f : Fin n → Rat} (h : ∀ i, 0 ≤ f i) : 0 ≤ sum f := by
  simpa [sum_const] using sum_mono (f := fun _ => 0) h

theorem sq_pos {x : Rat} (h : x ≠ 0) : 0 < x^2 := by
  by_cases hx : 0 < x
  · have := Rat.mul_pos hx hx; grind
  · have hn : 0 < -x := by grind
    have := Rat.mul_pos hn hn; grind

theorem sq_nonneg (x : Rat) : 0 ≤ x^2 := by
  by_cases h : x = 0
  · grind
  exact Rat.le_of_lt (sq_pos h)

theorem solve {a b x : Rat} (hb : 0 < b) (h : x * b = a) : a / b = x := by
  rw [← h, Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel b (by grind), Rat.mul_one]

theorem sum_quad (a b : Rat) (f g h : Fin n → Rat) :
    sum (fun i => a * f i + b * g i + h i) = a * sum f + b * sum g + sum h := by
  rw [sum_add _ h, sum_add (fun i => a * f i) (fun i => b * g i), sum_scale, sum_scale]

end BentoV3
