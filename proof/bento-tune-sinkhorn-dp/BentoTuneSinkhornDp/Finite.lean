import Std

namespace BentoTuneSinkhornDp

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

abbrev Vec (n : Nat) := Fin n → Rat

theorem sum_eq {f g : Vec n} (h : ∀ i, f i = g i) : sum f = sum g :=
  congrArg sum (funext h)

theorem sum_right (f : Vec n) (a : Rat) :
    sum (fun i => f i * a) = sum f * a := by
  simp only [Rat.mul_comm _ a, sum_scale]

theorem sum_sub (f g : Vec n) :
    sum (fun i => f i - g i) = sum f - sum g := by
  calc
    _ = sum (fun i => f i + (-1) * g i) := sum_eq fun i => by grind
    _ = _ := by rw [sum_add f, sum_scale]; grind

def dot (x y : Vec n) := sum fun i => x i * y i

-- Log-weight tangent, allowing an extra logit with its own tangent mass t.
def softTangent (p z : Vec n) (t : Rat := 0) : Vec n :=
  fun i => p i * (z i - (dot p z + t))

def pull (p g : Vec n) : Vec n := fun i => p i * (g i - dot g p)

theorem soft_adjoint (p g z : Vec n) (t : Rat) :
    dot g (softTangent p z t) = dot (pull p g) z - dot g p * t := by
  let a := fun i => g i * p i * z i
  have hl : dot g (softTangent p z t) =
      sum a - dot g p * (dot p z + t) := by
    unfold dot softTangent
    rw [← sum_right, ← sum_sub]
    exact sum_eq fun i => by unfold a dot; grind
  have hr : dot (pull p g) z = sum a - dot g p * dot p z := by
    unfold dot pull
    rw [← sum_scale, ← sum_sub]
    exact sum_eq fun i => by unfold a dot; grind
  rw [hl, hr]
  grind

end BentoTuneSinkhornDp
