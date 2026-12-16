/-
  Sushi 59d2d65db, src/kv_quant.zig:154-192.
  Exact rational analogue of the finite arithmetic, before storage casts.
  The decimal epsilon here is idealized, not the binary32 approximation.
-/
import Std

namespace KvAffine

def eps : Rat := 1/10000000

def roundAway (x : Rat) : Int :=
  if x < 0 then -(-x + 1/2).floor else (x + 1/2).floor

structure Params where
  scale : Rat
  bias : Rat

def refineEdge (edge scale : Rat) : Params :=
  let q0 := roundAway (edge/scale)
  if q0 = 0 then ⟨scale, 0⟩ else ⟨edge / q0, edge⟩

/-- hi includes the zero used to initialize w_max. bins = 15 or 255. -/
def params (lo hi : Rat) (bins : Nat) : Params :=
  let mag := max ((hi-lo)/bins) eps
  if -lo > hi then refineEdge lo mag else refineEdge hi (-mag)

def code (p : Params) (x : Rat) (bins : Nat) : Int :=
  min (roundAway ((x-p.bias)/p.scale)) (Int.ofNat bins)

def decode (p : Params) (q : Int) : Rat := q*p.scale + p.bias

theorem magnitude_positive (lo hi : Rat) (bins : Nat) :
    0 < max ((hi-lo)/bins) eps := by
  have : 0 < eps := by decide +kernel
  rw [Rat.max_def]
  split <;> grind

theorem zero_bucket (edge scale : Rat) (h : roundAway (edge/scale) = 0) :
    (refineEdge edge scale).scale = scale ∧ (refineEdge edge scale).bias = 0 := by
  simp [refineEdge, h]

theorem edge_bucket (edge scale : Rat) (h : roundAway (edge/scale) ≠ 0) :
    decode (refineEdge edge scale) 0 = edge := by
  simp [decode, refineEdge, h, Rat.zero_add]

theorem round_zero : roundAway 0 = 0 := by decide +kernel

theorem refined_nonzero (edge scale : Rat) (hs : scale ≠ 0) :
    (refineEdge edge scale).scale ≠ 0 := by
  unfold refineEdge
  dsimp only
  split
  · exact hs
  · rename_i h
    have he : edge ≠ 0 := by
      intro hz
      subst edge
      rw [show (0 : Rat)/scale = 0 by rw [Rat.div_def, Rat.zero_mul], round_zero] at h
      contradiction
    have hq : (↑(roundAway (edge/scale)) : Rat) ≠ 0 := by exact_mod_cast h
    dsimp only
    intro hz
    have := Rat.div_mul_cancel (a := edge) hq
    grind

theorem scale_nonzero (lo hi : Rat) (bins : Nat) : (params lo hi bins).scale ≠ 0 := by
  have := magnitude_positive lo hi bins
  unfold params
  dsimp only
  split <;> apply refined_nonzero <;> grind

theorem code_upper (p : Params) (x : Rat) (bins : Nat) :
    code p x bins ≤ Int.ofNat bins := by unfold code; omega

theorem zero_group :
    let p := params 0 0 15
    p.scale = -eps ∧ p.bias = 0 ∧ code p 0 15 = 0 := by decide +kernel

theorem negative_group :
    let p := params (-1) 0 255
    p.scale = 1/255 ∧ p.bias = -1 ∧ code p (-1) 255 = 0 := by decide +kernel

theorem clipped_endpoint :
    let x : Rat := -31/32
    let p := params x 1 15
    p.scale = -1/8 ∧ roundAway ((x-p.bias)/p.scale) = 16 ∧
    code p x 15 = 15 ∧ decode p (code p x 15) = -7/8 := by decide +kernel

private theorem floor_nn {z : Rat} (h : 0 ≤ z) : 0 ≤ z.floor := by
  have hh := Rat.lt_floor_add_one z
  have : (0 : Rat) < ↑(z.floor + 1) := by grind
  have : 0 < z.floor + 1 := by exact_mod_cast this
  omega

theorem round_nn {z : Rat} (hz : -1/2 < z) : 0 ≤ roundAway z := by
  unfold roundAway
  split
  · have h := Rat.floor_le (-z + 1/2)
    have : (↑(-z + 1/2).floor : Rat) < 1 := by grind
    have : (-z + 1/2).floor < 1 := by exact_mod_cast this
    omega
  · apply floor_nn
    grind

theorem round_neg {z : Rat} (hz : z ≤ -1/2) : roundAway z < 0 := by
  unfold roundAway
  rw [ite_eq_left (show z < 0 by grind)]
  have h := Rat.lt_floor_add_one (-z + 1/2)
  have : (1 : Rat) < ↑((-z + 1/2).floor + 1) := by grind
  have : 1 < (-z + 1/2).floor + 1 := by exact_mod_cast this
  omega

private theorem neg_ratio {a b : Rat} (ha : a < 0) (hb : b < 0) : 0 < a/b := by
  have h := Rat.mul_pos (show 0 < -a by grind) (Rat.inv_pos.mpr (show 0 < -b by grind))
  rw [← Rat.div_def] at h
  have : (-a)/(-b) = a/b := by grind
  rwa [this] at h

-- The zero-bias arm can have a slightly negative unrounded code.
-- The chosen endpoint bounds it strictly above the negative half tie.
theorem lower_side {x e s : Rat} (he : e < 0) (hx : e ≤ x) (hs : 0 < s) :
    -1/2 < (x - (refineEdge e s).bias) / (refineEdge e s).scale := by
  unfold refineEdge
  dsimp only
  split
  · rename_i h
    have hb : -1/2 < e/s := by
      by_cases h' : e/s ≤ -1/2
      · have := round_neg h'
        omega
      · grind
    dsimp only
    rw [Rat.lt_div_iff hs] at hb ⊢
    grind
  · rename_i h
    have hz : e/s < 0 := (Rat.div_lt_iff hs).mpr (by grind)
    have hq : roundAway (e/s) < 0 := by
      unfold roundAway at *
      rw [ite_eq_left hz] at h ⊢
      have := floor_nn (show 0 ≤ -(e/s) + 1/2 by grind)
      omega
    have hc : (↑(roundAway (e/s)) : Rat) < 0 := by exact_mod_cast hq
    dsimp only
    rw [Rat.lt_div_iff (neg_ratio he hc)]
    have := neg_ratio he hc
    grind

theorem upper_side {x e s : Rat} (he : 0 ≤ e) (hx : x ≤ e) (hs : 0 < s) :
    -1/2 < (x - (refineEdge e (-s)).bias) / (refineEdge e (-s)).scale := by
  by_cases h : e = 0
  · subst e
    have hz : roundAway (0 / -s) = 0 := by rw [Rat.div_def, Rat.zero_mul, round_zero]
    rw [(zero_bucket _ _ hz).1, (zero_bucket _ _ hz).2]
    rw [show (x-0)/(-s) = -x/s by grind, Rat.lt_div_iff hs]
    grind
  · have H := lower_side (show -e < 0 by grind) (show -e ≤ -x by grind) hs
    unfold refineEdge at H ⊢
    rw [show e/(-s) = -e/s by grind]
    dsimp only at H ⊢
    split at H <;> rename_i hq
    · rw [ite_eq_left hq]
      dsimp only at H ⊢
      have : (x-0)/(-s) = (-x-0)/s := by grind
      rwa [this]
    · rw [ite_eq_right hq]
      dsimp only at H ⊢
      have hn : (↑(roundAway (-e/s)) : Rat) ≠ 0 := by exact_mod_cast hq
      have hd := refined_nonzero (-e) s (by grind)
      unfold refineEdge at hd
      dsimp only at hd
      rw [ite_eq_right hq] at hd
      dsimp only at hd
      have hneg : e / (roundAway (-e/s) : Rat) = -(-e / (roundAway (-e/s) : Rat)) := by grind
      rw [hneg]
      generalize -e / (roundAway (-e/s) : Rat) = k at *
      rw [show (x-e)/(-k) = (-x - -e)/k by grind]
      exact H

theorem code_range {lo hi x : Rat} (hh : 0 ≤ hi) (hl : lo ≤ x) (hu : x ≤ hi)
    (bins : Nat) : 0 ≤ code (params lo hi bins) x bins ∧
    code (params lo hi bins) x bins ≤ Int.ofNat bins := by
  refine ⟨?_, code_upper _ _ _⟩
  unfold code
  apply Int.le_min.mpr
  refine ⟨round_nn ?_, Int.natCast_nonneg _⟩
  have hm := magnitude_positive lo hi bins
  unfold params
  dsimp only
  split
  · exact lower_side (by grind) hl hm
  · exact upper_side hh hu hm

end KvAffine
