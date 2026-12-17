import BentoTuneSinkhornDp.Finite

namespace BentoTuneSinkhornDp

variable {n : Nat}

def prob (u : Vec n) : Vec n := fun i => u i / sum u

theorem distribution {u : Vec n} (hu : ∀ i, 0 < u i) (su : 0 < sum u) :
    (∀ i, 0 < prob u i) ∧ sum (prob u) = 1 := by
  constructor
  · exact fun i => Rat.mul_pos (hu i) (Rat.inv_pos.mpr su)
  · unfold prob
    simp only [Rat.div_def, sum_right, Rat.mul_inv_cancel _ (show sum u ≠ 0 by grind)]

theorem scale_invariant (u : Vec n) {a : Rat} (ha : 0 < a) :
    prob (fun i => a * u i) = prob u := by
  funext i
  simp only [prob, sum_scale, Rat.div_def, Rat.inv_mul_rev]
  have := Rat.mul_inv_cancel a (by grind)
  grind

-- With duᵢ = uᵢ zᵢ, differentiating uᵢ / Σu gives the softmax tangent.
def weightTangent (u z : Vec n) : Vec n :=
  fun i => (u i * z i - prob u i * dot u z) / sum u

theorem log_weight_tangent (u z : Vec n) :
    weightTangent u z = softTangent (prob u) z := by
  have h : dot (prob u) z = dot u z * (sum u)⁻¹ := by
    unfold dot
    rw [← sum_right]
    exact sum_eq fun i => by simp only [prob, Rat.div_def]; grind
  funext i
  unfold weightTangent softTangent
  rw [h]
  simp only [prob, Rat.div_def]
  grind

-- Fixed teacher. The student log-probability tangent is dp / p.
def lossTangent (teacher v z : Vec n) :=
  sum fun i => -teacher i * (weightTangent v z i / prob v i)

theorem kl_shift_invariance_and_dlogits (u v z : Vec n)
    (hu : ∀ i, 0 < u i) (hv : ∀ i, 0 < v i)
    (su : 0 < sum u) (sv : 0 < sum v)
    {a b : Rat} (ha : 0 < a) (hb : 0 < b) :
    prob (fun i => a * u i) = prob u ∧ prob (fun i => b * v i) = prob v ∧
    lossTangent (prob u) v z = dot (fun i => prob v i - prob u i) z := by
  refine ⟨scale_invariant u ha, scale_invariant v hb, ?_⟩
  unfold lossTangent
  rw [log_weight_tangent]
  have ht := (distribution hu su).2
  have hs := (distribution hv sv).1
  let t := prob u
  let s := prob v
  calc
    _ = sum (fun i => t i * dot s z - t i * z i) := by
      apply sum_eq
      intro i
      have hn : s i ≠ 0 := by have := hs i; unfold s; grind
      change -t i * (s i * (z i - (dot s z + 0)) / s i) = _
      rw [Rat.mul_comm (s i), Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel _ hn]
      grind
    _ = dot s z - dot t z := by rw [sum_sub, sum_right, show sum t = 1 from ht, Rat.one_mul]; rfl
    _ = _ := by
      unfold dot
      rw [← sum_sub]
      exact sum_eq fun i => by unfold s t; grind

end BentoTuneSinkhornDp
