import BentoTuneStq.Finite

namespace BentoTuneStq
variable {E C K : Nat}

private theorem select (j : Fin K) (v : Vec K) :
    sum (fun i => if j = i then v i else 0) = v j := by
  induction K with
  | zero => exact Fin.elim0 j
  | succ K ih =>
    cases j using Fin.cases with
    | zero =>
      have hz : sum (fun _ : Fin K => (0 : Rat)) = 0 := by
        clear v ih
        induction K with
        | zero => rfl
        | succ K ih => rw [sum, ih, Rat.zero_add]
      simp [sum, Ne.symm (Fin.succ_ne_zero _), hz, Rat.add_zero]
    | succ j => simpa [sum, Fin.succ_ne_zero, Rat.zero_add] using ih j (fun i => v i.succ)

def unfolded (base delta : Mat E C) (k : Vec E) : Mat E C :=
  fun e c => base e c * (1 + k e * delta e c)

def foldScale (u : Mat E C) (grp : Fin E → Fin K) (g : Vec K) : Mat E C :=
  fun e c => u e c * g (grp e)

def groupGrad (G u : Mat E C) (grp : Fin E → Fin K) : Vec K :=
  fun j => sum fun e => if grp e = j then dot (G e) (u e) else 0

def foldTangent (base u td : Mat E C) (k : Vec E) (grp : Fin E → Fin K)
    (g tg : Vec K) : Mat E C := fun e c =>
  u e c * tg (grp e) + base e c * (k e * td e c) * g (grp e)

theorem group_scale_fold_vjp (base delta G : Mat E C) (k : Vec E)
    (grp : Fin E → Fin K) (g tg : Vec K) (td : Mat E C) :
    let u := unfolded base delta k
    let tangent := foldTangent base u td k grp g tg
    pair G tangent = dot (groupGrad G u grp) tg +
      pair (fun e c => G e c * g (grp e) * base e c * k e) td := by
  intro u tangent
  unfold pair dot groupGrad
  dsimp only [tangent, foldTangent]
  simp only [Rat.mul_add, sum_add]
  congr 1
  · simp only [Rat.mul_comm (sum _) (tg _), ← sum_scale]
    rw [exchange (fun j e => tg j * (if grp e = j then dot (G e) (u e) else 0))]
    apply congrArg sum
    funext e
    have dist (a b : Rat) (p : Prop) [Decidable p] :
        a * (if p then b else 0) = if p then a*b else 0 := by split <;> grind
    simp only [dist]
    rw [select (grp e) (fun j => tg j * dot (G e) (u e))]
    unfold dot
    rw [← sum_scale]
    apply congrArg sum
    funext c
    grind
  · apply congrArg sum
    funext e
    apply congrArg sum
    funext c
    grind

theorem bayes_range (n tau : Rat) (hn : 0 ≤ n) (ht : 0 < tau) :
    0 ≤ n / (n + tau) ∧ n / (n + tau) ≤ 1 := by
  have hp : 0 < n + tau := by grind
  have eq : n / (n + tau) * (n + tau) = n := by
    rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ (by grind), Rat.mul_one]
  by_cases h : n / (n + tau) < 0
  · have := Rat.mul_pos (show 0 < -(n / (n + tau)) by grind) hp
    grind
  by_cases h1 : 1 < n / (n + tau)
  · have := Rat.mul_pos (show 0 < n / (n + tau) - 1 by grind) hp
    grind
  grind

theorem fold_sign_preservation (base delta k g : Rat) (hg : 0 < g)
    (hf : 0 < 1 + k * delta) (hb : base ≠ 0) :
    let eff := base * (1 + k * delta) * g
    eff ≠ 0 ∧ (0 < eff ↔ 0 < base) ∧ (eff < 0 ↔ base < 0) := by
  have hp := Rat.mul_pos hf hg
  by_cases h : 0 < base
  · have := Rat.mul_pos h hp
    grind
  · have := Rat.mul_pos (show 0 < -base by grind) hp
    grind

theorem nonpositive_group_examples :
    (1 : Rat) * (1 + 0 * 0) * (-1) < 0 ∧ (1 : Rat) * (1 + 0 * 0) * 0 = 0 := by
  grind

end BentoTuneStq
