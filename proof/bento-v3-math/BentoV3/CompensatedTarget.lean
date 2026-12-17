import BentoV3.Finite

namespace BentoV3.Target

variable {n : Nat} (x y : Fin n → Rat) (l p : Rat)

def gram := sum fun i => (x i)^2
def cross := sum fun i => x i * y i
def mse (w : Rat) := sum fun i => (x i * w - y i)^2
def objective (w : Rat) := mse x y w + l * (w - p)^2
def target := (cross x y + l * p) / (gram x + l)
def blend (a : Rat) := p + a * (target x y l p - p)

theorem gram_nonneg : 0 ≤ gram x := sum_nonneg fun _ => sq_nonneg _

theorem mse_expansion (w : Rat) :
    mse x y w = w^2 * gram x + (-2*w) * cross x y + gram y := by
  unfold mse gram cross
  rw [← sum_quad]
  apply congrArg sum
  funext i
  grind

private theorem normal (hl : 0 < l) :
    target x y l p * (gram x + l) = cross x y + l*p :=
  Rat.div_mul_cancel (by have := gram_nonneg x; grind)

theorem prior_ridge_unique_minimizer (hl : 0 < l) (w : Rat) :
    let t := target x y l p
    objective x y l p w = objective x y l p t + (gram x + l)*(w-t)^2 ∧
    objective x y l p t ≤ objective x y l p w ∧
    (objective x y l p w = objective x y l p t ↔ w = t) := by
  intro t
  have e : objective x y l p w = objective x y l p t + (gram x + l)*(w-t)^2 := by
    unfold objective
    rw [mse_expansion, mse_expansion]
    have h : t * (gram x + l) = cross x y + l*p := normal x y l p hl
    rw [show cross x y = t * (gram x + l) - l*p by grind]
    grind
  refine ⟨e, ?_⟩
  by_cases he : w = t
  · grind
  have hd : 0 < gram x + l := by have := gram_nonneg x; grind
  have := Rat.mul_pos hd (sq_pos (show w-t ≠ 0 by grind))
  grind

theorem zero_drift_cross (h : ∀ i, y i = x i * p) : cross x y = gram x * p := by
  unfold gram cross
  rw [Rat.mul_comm, ← sum_scale]
  apply congrArg sum
  funext i
  rw [h]; grind

theorem prior_ridge_exact_identity (H cw : Rat) (hH : 0 ≤ H) (hl : 0 < l)
    (h : cw = H*p) : (cw + l*p)/(H+l) = p :=
  solve (by grind) (by grind)

-- The legacy objective is objective x y l 0.
theorem zero_ridge_strict_shrinkage (H cw : Rat) (hH : 0 ≤ H) (hl : 0 < l)
    (h : cw = H*p) (hp : p ≠ 0) : (cw/(H+l)).abs < p.abs := by
  have hd : 0 < H+l := by grind
  have ha := Rat.mul_pos (Rat.abs_pos_iff.mpr hp) hl
  have hb := Rat.mul_nonneg hH (Rat.abs_nonneg (x := p))
  by_cases hs : 0 ≤ p
  · rw [Rat.abs_of_nonneg hs] at ha hb ⊢
    rw [Rat.abs_of_nonneg (show 0 ≤ cw/(H+l) by
      rw [Rat.div_def, h]
      exact Rat.mul_nonneg hb (Rat.le_of_lt (Rat.inv_pos.mpr hd)))]
    exact (Rat.div_lt_iff hd).mpr (by grind)
  · have hn : p ≤ 0 := by grind
    rw [Rat.abs_of_nonpos hn] at ha hb ⊢
    have hz : cw/(H+l) ≤ 0 := by
      have := Rat.mul_le_mul_of_nonneg_right (show cw ≤ 0 by grind)
        (Rat.le_of_lt (Rat.inv_pos.mpr hd))
      rw [Rat.div_def]; grind
    rw [Rat.abs_of_nonpos hz]
    have := (Rat.lt_div_iff hd (a := p) (b := cw)).mpr (by grind)
    grind

theorem displacement (hl : 0 < l) :
    target x y l p - p = (cross x y - gram x*p)/(gram x+l) := by
  have := normal x y l p hl
  exact (solve (by have := gram_nonneg x; grind) (by grind)).symm

theorem mse_drop (hl : 0 < l) (a : Rat) :
    mse x y p - mse x y (blend x y l p a) =
      a * ((2-a)*gram x + 2*l) * ((cross x y - gram x*p)/(gram x+l))^2 := by
  rw [← displacement x y l p hl, mse_expansion, mse_expansion]
  unfold blend
  have := normal x y l p hl
  rw [show cross x y = target x y l p * (gram x+l) - l*p by grind]
  grind

theorem prior_ridge_strict_mse_improvement (hl : 0 < l) (a : Rat)
    (ha : 0 < a) (hu : a ≤ 1) (h : cross x y ≠ gram x*p) :
    mse x y (blend x y l p a) < mse x y p := by
  have hd : 0 < gram x + l := by have := gram_nonneg x; grind
  have he := Rat.div_mul_cancel (a := cross x y - gram x*p) (Rat.ne_of_gt hd)
  have hs := sq_pos (show (cross x y - gram x*p)/(gram x+l) ≠ 0 by grind)
  have hm := Rat.mul_nonneg (show 0 ≤ 2-a by grind) (gram_nonneg x)
  have := Rat.mul_pos (Rat.mul_pos ha (show 0 < (2-a)*gram x + 2*l by grind)) hs
  rw [← mse_drop x y l p hl] at this
  grind

theorem optimal_alpha (hl : 0 < l) (hH : 0 < gram x) (a : Rat) :
    let b := (gram x+l)/gram x
    mse x y (blend x y l p a) = mse x y (blend x y l p b) +
      gram x * ((a-b)*(target x y l p-p))^2 ∧
    mse x y (blend x y l p b) ≤ mse x y (blend x y l p a) := by
  intro b
  have hb : b * gram x = gram x+l := Rat.div_mul_cancel (Rat.ne_of_gt hH)
  have e : mse x y (blend x y l p a) = mse x y (blend x y l p b) +
      gram x * ((a-b)*(target x y l p-p))^2 := by
    have ha := mse_drop x y l p hl a
    have hc := mse_drop x y l p hl b
    rw [← displacement x y l p hl] at ha hc
    rw [show l = b*gram x-gram x by grind] at ha hc ⊢
    grind
  have := Rat.mul_nonneg (Rat.le_of_lt hH) (sq_nonneg ((a-b)*(target x y l p-p)))
  exact ⟨e, by grind⟩

theorem best_unit_blend (hl : 0 < l) (a : Rat) (ha : a ≤ 1) :
    mse x y (blend x y l p 1) ≤ mse x y (blend x y l p a) := by
  let d := (cross x y - gram x*p)/(gram x+l)
  have h := Rat.mul_nonneg (show 0 ≤ 1-a by grind) (gram_nonneg x)
  have hgap := Rat.mul_nonneg (Rat.mul_nonneg (show 0 ≤ 1-a by grind)
    (show 0 ≤ (1-a)*gram x + 2*l by grind)) (sq_nonneg d)
  have e : mse x y (blend x y l p a) - mse x y (blend x y l p 1) =
      (1-a)*((1-a)*gram x + 2*l)*d^2 := by
    have h1 := mse_drop x y l p hl 1
    have h2 := mse_drop x y l p hl a
    unfold d
    grind
  rw [← e] at hgap
  grind

-- Independent coordinates in a diagonal basis may have different curvatures.
theorem diagonal_objective {m : Nat} (X Y : Fin m → Fin n → Rat)
    (prior w : Fin m → Rat) (hl : 0 < l) :
    let t := fun j => target (X j) (Y j) l (prior j)
    let J := fun z : Fin m → Rat => sum fun j => objective (X j) (Y j) l (prior j) (z j)
    J w = J t + sum (fun j => (gram (X j)+l)*(w j-t j)^2) ∧ J t ≤ J w := by
  intro t J
  have h (j) := prior_ridge_unique_minimizer (X j) (Y j) l (prior j) hl (w j)
  refine ⟨?_, sum_mono (fun j => (h j).2.1)⟩
  unfold J
  rw [← sum_add]
  exact congrArg sum (funext fun j => (h j).1)

end BentoV3.Target
