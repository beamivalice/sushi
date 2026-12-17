import BentoV3.Finite

namespace BentoV3.Sampling

structure Law (V : Nat) where
  p : Fin V → Rat
  nonneg : ∀ i, 0 ≤ p i
  mass : sum p = 1

variable {V K : Nat} (P : Law V)

def mean (f : Fin V → Rat) := sum fun i => P.p i * f i
def variance (f : Fin V → Rat) := mean P fun i => (f i - mean P f)^2

private theorem mean_const (c : Rat) : mean P (fun _ => c) = c := by
  unfold mean
  simp only [Rat.mul_comm _ c, sum_scale, P.mass, Rat.mul_one]

private theorem mean_add (f g : Fin V → Rat) :
    mean P (fun i => f i + g i) = mean P f + mean P g := by
  unfold mean
  simp only [Rat.mul_add]
  exact sum_add _ _

private theorem mean_scale (c : Rat) (f : Fin V → Rat) :
    mean P (fun i => c * f i) = c * mean P f := by
  unfold mean
  rw [← sum_scale]
  apply congrArg sum
  funext i
  grind

private theorem mean_sum (f : Fin K → Fin V → Rat) :
    mean P (fun i => sum fun j => f j i) = sum (fun j => mean P (f j)) := by
  induction K with
  | zero => simp only [sum, mean_const]
  | succ k ih =>
    simp only [sum]
    rw [mean_add _ (f 0) (fun i => sum fun j : Fin k => f j.succ i), ih (fun j => f j.succ)]

private theorem spike (j : Fin K) (c : Rat) :
    sum (fun i => if i = j then c else 0) = c := by
  induction K with
  | zero => exact Fin.elim0 j
  | succ k ih =>
    cases j using Fin.cases with
    | zero => simp [sum, Fin.succ_ne_zero, sum_const, Rat.mul_zero, Rat.add_zero]
    | succ j => simp [sum, Ne.symm (Fin.succ_ne_zero j), ih, Rat.zero_add]

def score (j y : Fin V) := P.p j - if y = j then 1 else 0

theorem single_draw_fisher_unbiased (j : Fin V) :
    mean P (fun y => (score P j y)^2) = P.p j * (1 - P.p j) := by
  have e : (fun y => P.p y * (score P j y)^2) =
      fun y => (P.p j)^2 * P.p y + if y = j then P.p j * (1-2*P.p j) else 0 := by
    funext y
    unfold score
    split <;> grind
  unfold mean
  rw [e, sum_add (fun y => (P.p j)^2 * P.p y)
    (fun y => if y = j then P.p j * (1-2*P.p j) else 0), spike, sum_scale, P.mass]
  grind

def average (X : Fin K → Fin V → Rat) (i : Fin V) := (1/(K : Rat)) * sum fun j => X j i

-- X lives on a common finite sample space. Only the first two moments and
-- pairwise factorization are needed from i.i.d. sampling.
theorem multidraw_unbiased_and_variance (X : Fin K → Fin V → Rat) (hk : 0 < K)
    (μ s : Rat) (hm : ∀ j, mean P (X j) = μ) (hv : ∀ j, variance P (X j) = s)
    (hi : ∀ j k, j ≠ k → mean P (fun i => X j i * X k i) = μ*μ) :
    mean P (average X) = μ ∧ variance P (average X) = s/K := by
  have hp := Rat.natCast_pos.mpr hk
  have ec := Rat.div_mul_cancel (a := 1) (Rat.ne_of_gt hp)
  have em : mean P (average X) = μ := by
    unfold average
    rw [mean_scale, mean_sum P X]
    simp only [hm, sum_const]
    grind
  refine ⟨em, ?_⟩
  let D := fun j i => X j i - μ
  have pair (j k : Fin K) :
      mean P (fun i => D j i * D k i) = if k = j then s else 0 := by
    split
    · next h =>
      subst k
      rw [← hv j, variance, hm]
      apply congrArg (mean P)
      funext i
      unfold D
      grind
    · next h =>
      have e : (fun i => D j i * D k i) =
          fun i => X j i * X k i + (-μ) * (X j i + X k i) + μ*μ := by
        funext i
        unfold D
        grind
      rw [e, mean_add _ _ (fun _ => μ*μ), mean_const,
        mean_add _ (fun i => X j i * X k i) (fun i => (-μ) * (X j i + X k i)),
        mean_scale, mean_add _ (X j) (X k), hm, hm, hi j k (by grind)]
      grind
  have centered (i : Fin V) : average X i - μ = (1/(K : Rat))*sum (fun j => D j i) := by
    unfold average D
    simp only [Rat.sub_eq_add_neg]
    rw [sum_add (fun j => X j i) (fun _ => -μ), sum_const]
    grind
  have square (i : Fin V) : (average X i - μ)^2 =
      (1/(K : Rat))^2 * sum (fun j => sum (fun k => D j i * D k i)) := by
    rw [centered]
    simp only [sum_scale]
    have e : sum (fun j => D j i * sum (fun k => D k i)) =
        sum (fun j => D j i) * sum (fun k => D k i) := by
      simp only [Rat.mul_comm _ (sum (fun k => D k i)), sum_scale]
    rw [e]; grind
  unfold variance
  simp only [em, square]
  rw [mean_scale, mean_sum P (fun j i => sum fun k => D j i * D k i)]
  have row (j : Fin K) : mean P (fun i => sum fun k => D j i * D k i) = s := by
    rw [mean_sum P (fun k i => D j i * D k i)]
    simp only [pair, spike]
  simp only [row, sum_const]
  exact (solve hp (by grind)).symm

def risk (noise : Fin V → Rat) (g w : Rat) :=
  mean P fun i => (w*(g + noise i) - g)^2

theorem soft_coverage_shrinkage_risk (noise : Fin V → Rat) (g w n s : Rat)
    (hm : mean P noise = 0) (hv : variance P noise = s/n) :
    risk P noise g w = (1-w)^2*g^2 + w^2*(s/n) := by
  unfold variance at hv
  simp only [hm, show ∀ x : Rat, x - 0 = x by intro x; grind] at hv
  have e : (fun i => (w*(g + noise i) - g)^2) =
      fun i => (1-w)^2*g^2 + (2*w*(w-1)*g)*noise i + w^2*(noise i)^2 := by
    funext i
    grind
  unfold risk
  rw [e, mean_add _ _ (fun i => w^2*(noise i)^2),
    mean_add _ (fun _ => (1-w)^2*g^2) (fun i => (2*w*(w-1)*g)*noise i),
    mean_const, mean_scale, mean_scale, hm, hv]
  grind

def weight (g n s : Rat) := n/(n+s/g^2)

theorem optimal_coverage (noise : Fin V → Rat) (g w n s : Rat)
    (hm : mean P noise = 0) (hv : variance P noise = s/n)
    (hg : g ≠ 0) (hn : 0 < n) (hs : 0 ≤ s) :
    let b := weight g n s
    0 < b ∧ b ≤ 1 ∧
    risk P noise g w = risk P noise g b + (g^2+s/n)*(w-b)^2 ∧
    (w ≠ b → risk P noise g b < risk P noise g w) := by
  intro b
  have hq := sq_pos hg
  have ht : 0 ≤ s/g^2 := by
    rw [Rat.div_def]; exact Rat.mul_nonneg hs (Rat.le_of_lt (Rat.inv_pos.mpr hq))
  have hd : 0 < n+s/g^2 := by grind
  have hb : 0 < b := (Rat.lt_div_iff hd).mpr (by grind)
  have eb : b*(n+s/g^2) = n := Rat.div_mul_cancel (Rat.ne_of_gt hd)
  have hu : b ≤ 1 := by
    by_cases h : b ≤ 1
    · exact h
    have := Rat.mul_lt_mul_of_pos_right (show 1 < b by grind) hd
    grind
  have hc : 0 < g^2+s/n := by
    have h : 0 ≤ s/n := by
      rw [Rat.div_def]; exact Rat.mul_nonneg hs (Rat.le_of_lt (Rat.inv_pos.mpr hn))
    grind
  have normal : b*(g^2+s/n) = g^2 := by
    have et := Rat.div_mul_cancel (a := s) (Rat.ne_of_gt hq)
    have en := Rat.div_mul_cancel (a := s) (Rat.ne_of_gt hn)
    have eq : (b*(g^2+s/n))*n = g^2*n := by
      rw [Rat.mul_assoc, Rat.add_mul, en, ← et, Rat.mul_comm (g^2) n, ← Rat.add_mul, ← Rat.mul_assoc, eb, Rat.mul_comm]
    exact (solve hn eq).symm.trans (solve hn rfl)
  have e : risk P noise g w = risk P noise g b + (g^2+s/n)*(w-b)^2 := by
    rw [soft_coverage_shrinkage_risk P noise g w n s hm hv,
      soft_coverage_shrinkage_risk P noise g b n s hm hv]
    grind
  refine ⟨hb, hu, e, ?_⟩
  intro h
  have := Rat.mul_pos hc (sq_pos (show w-b ≠ 0 by grind))
  grind

theorem rare_expert (noise : Fin V → Rat) (g n s N : Rat)
    (hm : mean P noise = 0) (hv : variance P noise = s/n)
    (hg : g ≠ 0) (hn : 0 < n) (hs : 0 ≤ s) (rare : n < N) :
    risk P noise g (weight g n s) < risk P noise g (if n ≥ N then 1 else 0) := by
  have h := optimal_coverage P noise g 0 n s hm hv hg hn hs
  rw [ite_eq_right (show ¬ n ≥ N by grind)]
  exact h.2.2.2 (Rat.ne_of_gt h.1).symm

-- g = n = 1, s = τ = 9. The square-root rule selects 1/3.
theorem sqrt_counterexample :
    (1 - (1/3 : Rat))^2 + (1/3 : Rat)^2 * 9 > 1 := by decide +kernel

theorem four_draws (X : Fin 4 → Fin V → Rat) (μ s : Rat) (hs : 0 < s)
    (hm : ∀ j, mean P (X j) = μ) (hv : ∀ j, variance P (X j) = s)
    (hi : ∀ j k, j ≠ k → mean P (fun i => X j i * X k i) = μ*μ) :
    variance P (average X) = s/4 ∧ variance P (average X) < s := by
  have h := (multidraw_unbiased_and_variance P X (by decide) μ s hm hv hi).2
  have e : variance P (average X) = s/4 := h
  rw [e]
  exact ⟨rfl, (Rat.div_lt_iff (by decide)).mpr (by grind)⟩

end BentoV3.Sampling
