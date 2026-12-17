import BentoV3.Finite

namespace BentoV3.Fisher

variable {n : Nat}

def energy (v : Fin n → Rat) := sum fun i => (v i)^2
def dot (u v : Fin n → Rat) := sum fun i => u i * v i

private theorem zero_energy (v : Fin n → Rat) (h : energy v = 0) : ∀ i, v i = 0 := by
  induction n with
  | zero => exact fun i => Fin.elim0 i
  | succ n ih =>
    change (v 0)^2 + energy (fun i : Fin n => v i.succ) = 0 at h
    have ht : 0 ≤ energy (fun i : Fin n => v i.succ) := sum_nonneg fun _ => sq_nonneg _
    have hh := sq_nonneg (v 0)
    intro i
    cases i using Fin.cases with
    | zero =>
      by_cases he : v 0 = 0
      · exact he
      have := sq_pos he
      grind
    | succ i => exact ih (fun j => v j.succ) (by grind) i

-- Take u = √c/t and v = √F·t. The ring inequality needs no roots or signs.
theorem unconstrained_cauchy_schwarz_opt (u v : Fin n → Rat) :
    dot u v ^ 2 ≤ energy u * energy v := by
  have hv : 0 ≤ energy v := sum_nonneg fun _ => sq_nonneg _
  by_cases hz : energy v = 0
  · have h := zero_energy v hz
    rw [hz]
    simp only [dot, h, Rat.mul_zero, sum_const]
    grind
  let k := dot u v / energy v
  have hk : k * energy v = dot u v := Rat.div_mul_cancel hz
  have ha := sum_nonneg (f := fun i => k^2*(v i)^2 + (-2*k)*(u i*v i) + (u i)^2)
    (fun i => by have := sq_nonneg (u i - k*v i); grind)
  rw [sum_quad (k^2) (-2*k) (fun i => (v i)^2) (fun i => u i*v i) (fun i => (u i)^2)] at ha
  change 0 ≤ k^2*energy v + (-2*k)*dot u v + energy u at ha
  have := Rat.mul_nonneg ha hv
  rw [← hk] at this ⊢
  grind

theorem equality_iff (u v : Fin n → Rat) (hv : energy v ≠ 0) :
    dot u v ^ 2 = energy u * energy v ↔ ∃ k : Rat, ∀ i, u i = k*v i := by
  constructor
  · intro he
    let k := dot u v / energy v
    have hk : k * energy v = dot u v := Rat.div_mul_cancel hv
    have hz : energy (fun i => u i - k*v i) = 0 := by
      have e : energy (fun i => u i - k*v i) =
          k^2*energy v + (-2*k)*dot u v + energy u := by
        unfold energy dot
        rw [← sum_quad]
        apply congrArg sum
        funext i
        grind
      rw [e]
      have h : (k^2*energy v + (-2*k)*dot u v + energy u)*energy v = 0 := by
        rw [← hk] at he ⊢
        grind
      have := solve (show 0 < energy v by
        have hp : 0 ≤ energy v := sum_nonneg fun _ => sq_nonneg _
        grind) h
      rw [Rat.div_def, Rat.zero_mul] at this
      exact this.symm
    exact ⟨k, fun i => by have h : u i - k*v i = 0 := zero_energy _ hz i; grind⟩
  · rintro ⟨k, hk⟩
    have hd : dot u v = k*energy v := by
      unfold dot energy
      rw [← sum_scale]
      apply congrArg sum
      funext i
      rw [hk]; grind
    have he : energy u = k^2*energy v := by
      unfold energy
      rw [← sum_scale]
      apply congrArg sum
      funext i
      rw [hk]; grind
    rw [hd, he]; grind

def bound (R : Rat) := (R + 1/R)^2 / 4
def inflation (g : Fin n → Rat) := (sum g / n) * (sum (fun i => 1/g i) / n)

private theorem lane (R g : Rat) (hr : 1 ≤ R) (lo : 1/R ≤ g) (hi : g ≤ R) :
    g + 1/g ≤ R + 1/R := by
  have hp : 0 < R := by grind
  have hg : 0 < g := by have := (Rat.lt_div_iff hp (a := 0) (b := 1)).mpr (by grind); grind
  have h := Rat.mul_nonneg (show 0 ≤ g-1/R by grind) (show 0 ≤ R-g by grind)
  have e := Rat.div_mul_cancel (a := 1) (Rat.ne_of_gt hp)
  have d := Rat.div_mul_cancel (a := 1) (Rat.ne_of_gt hg)
  by_cases he : g + 1/g ≤ R + 1/R
  · exact he
  have := Rat.mul_lt_mul_of_pos_right (show R + 1/R < g + 1/g by grind) hg
  grind

theorem unweighted_inflation_bound (g : Fin n → Rat) (hn : 0 < n) (R : Rat)
    (hr : 1 ≤ R) (hc : ∀ i, 1/R ≤ g i ∧ g i ≤ R) : inflation g ≤ bound R := by
  have hn' := Rat.natCast_pos.mpr hn
  let a := sum g / n
  let b := sum (fun i => 1/g i) / n
  have ea : a * n = sum g := Rat.div_mul_cancel (Rat.ne_of_gt hn')
  have eb : b * n = sum (fun i => 1/g i) := Rat.div_mul_cancel (Rat.ne_of_gt hn')
  have h := sum_mono (f := fun i => g i + 1/g i) (g := fun _ => R + 1/R)
    (fun i => lane R (g i) hr (hc i).1 (hc i).2)
  rw [sum_add g (fun i => 1/g i), sum_const, ← ea, ← eb] at h
  have hu : a+b ≤ R + 1/R := by
    by_cases ht : a+b ≤ R + 1/R
    · exact ht
    have := Rat.mul_lt_mul_of_pos_right (show R + 1/R < a+b by grind) hn'
    grind
  have hp : 0 < R := by grind
  have hi := (Rat.lt_div_iff hp (a := 0) (b := 1)).mpr (by grind)
  have ha := sum_nonneg (f := g) (fun i => by have := (hc i).1; grind)
  have hb := sum_nonneg (f := fun i => 1/g i) (fun i => Rat.le_of_lt
    ((Rat.lt_div_iff (show 0 < g i by have := (hc i).1; grind)).mpr (by grind)))
  have hab : 0 ≤ a+b := by
    by_cases ht : 0 ≤ a+b
    · exact ht
    have := Rat.mul_lt_mul_of_pos_right (show a+b < 0 by grind) hn'
    grind
  have := Rat.mul_nonneg (show 0 ≤ R+1/R-(a+b) by grind) (show 0 ≤ R+1/R+(a+b) by grind)
  have := sq_nonneg (a-b)
  change a*b ≤ (R+1/R)^2 / 4
  have := Rat.div_mul_cancel (a := (R+1/R)^2) (show (4 : Rat) ≠ 0 by decide)
  grind

theorem ratio_three_halves : bound (3/2) = 169/144 := by decide +kernel
theorem ratio_twenty_eight : bound 28 = 616225/3136 := by decide +kernel
theorem scale_three_halves : bound ((3/2)^2) = 9409/5184 := by decide +kernel

theorem sharp : inflation (fun i : Fin 2 => if i = 0 then 3/2 else 2/3) = bound (3/2) := by
  decide +kernel

-- a² = c and b² = F. Proportionality is a = k b t² channel by channel.
theorem fisher_scaling (a b t : Fin n → Rat) (ht : ∀ i, 0 < t i)
    (hv : energy (fun i => b i * t i) ≠ 0) :
    let cost := sum (fun i => (a i)^2/(t i)^2) * sum (fun i => (b i)^2*(t i)^2)
    dot a b ^ 2 ≤ cost ∧
    (dot a b ^ 2 = cost ↔ ∃ k : Rat, ∀ i, a i = k * b i * (t i)^2) := by
  let u := fun i => a i / t i
  let v := fun i => b i * t i
  have cancel (i) : u i * t i = a i := Rat.div_mul_cancel (Rat.ne_of_gt (ht i))
  have d : dot u v = dot a b := by
    apply congrArg sum
    funext i
    change u i * (b i * t i) = a i * b i
    rw [← cancel i]; grind
  have eu : energy u = sum (fun i => (a i)^2/(t i)^2) := by
    apply congrArg sum
    funext i
    exact (solve (sq_pos (Rat.ne_of_gt (ht i))) (by rw [← cancel i]; grind)).symm
  have ev : energy v = sum (fun i => (b i)^2*(t i)^2) := by
    apply congrArg sum
    funext i
    unfold v
    grind
  dsimp only
  rw [← d, ← eu, ← ev, equality_iff u v hv]
  refine ⟨unconstrained_cauchy_schwarz_opt u v, ?_⟩
  constructor
  · rintro ⟨k, hk⟩
    refine ⟨k, fun i => ?_⟩
    rw [← cancel i, hk]
    unfold v
    grind
  · rintro ⟨k, hk⟩
    exact ⟨k, fun i => solve (ht i) (by unfold v; rw [hk]; grind)⟩

-- With t_rms² = c, raw output error weights the arithmetic mean by c.
-- The equal-channel bound need not apply when c = (9, 1).
theorem unequal_channels :
    let g : Fin 2 → Rat := fun i => if i = 0 then 3/2 else 2/3
    let c : Fin 2 → Rat := fun i => if i = 0 then 9 else 1
    let ratio := (sum (fun i => c i * g i) / sum c) * (sum (fun i => 1/g i) / 2)
    ratio = 221/144 ∧ bound (3/2) < ratio := by decide +kernel

end BentoV3.Fisher
