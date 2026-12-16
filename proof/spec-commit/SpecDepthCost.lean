import Std

/- 59d2d65db. src/mtp_depth_bounds.zig:6-18 and src/spec_cost_gate.zig:6-9
   re-export the implementations below. Exact integer comparisons on
   nonnegative scaled inputs, excluding floating-point rounding. -/
namespace SpecDepthCost

-- src/spec/types.zig:166-223. max = 0 means no explicit upper flag.
structure Bounds where
  lo : Nat := 1
  hi : Nat := 0

def defaultMax : Nat := 8
def pinned (b : Bounds) := b.hi != 0 && b.lo == b.hi
def liftCap (c : Nat) (b : Bounds) (d : Nat) := min d (max c b.lo)
def floorFor (b : Bounds) (c : Nat) := min b.lo (max c 1)
def clamp (w lo hi : Nat) := min (max w (min lo hi)) hi
def width (w c : Nat) (b : Bounds) :=
  if pinned b then min b.lo c
  else if w = 0 then 0 else clamp w (floorFor b c) c
def lookup (base : Nat) (b : Bounds) := if b.hi ≠ 0 then min base b.hi else base

variable (b : Bounds) (w c d : Nat)

theorem lifted_bounds (h : b.lo ≤ d) : b.lo ≤ liftCap c b d ∧ liftCap c b d ≤ d := by
  unfold liftCap; omega

theorem lifted_mono {x y : Nat} (h : x ≤ y) : liftCap x b d ≤ liftCap y b d := by
  unfold liftCap; omega

theorem clamp_simplify : clamp w (floorFor b c) c = min (max w b.lo) c := by
  unfold clamp floorFor; omega

theorem width_cap : width w c b ≤ c := by
  unfold width; rw [clamp_simplify]; grind

theorem width_floor (hw : 0 < w) : min b.lo c ≤ width w c b := by
  unfold width; rw [clamp_simplify]; grind

theorem plain_unpinned (h : pinned b = false) : width 0 c b = 0 := by
  simp [width, h]

theorem pin_overrides_plain (h : pinned b = true) : width 0 c b = min b.lo c := by
  simp [width, h]

theorem width_mono {u v a z : Nat} (hw : u ≤ v) (hc : a ≤ z) :
    width u a b ≤ width v z b := by
  unfold width
  simp only [clamp_simplify]
  grind

theorem width_idempotent : width (width w c b) c b = width w c b := by
  by_cases hp : pinned b = true
  · simp [width, hp]
  · simp only [width, hp, Bool.false_eq_true, ↓reduceIte, clamp_simplify]
    grind

theorem lookup_mono {x y : Nat} (h : x ≤ y) : lookup x b ≤ lookup y b := by
  unfold lookup; split <;> omega

theorem explicit_ceiling (h : b.hi ≠ 0) : width w (lookup c b) b ≤ b.hi := by
  have := width_cap b w (lookup c b)
  exact Nat.le_trans this (by unfold lookup; split <;> omega)

theorem cap_needed : width 7 8 ⟨2,4⟩ = 7 ∧ width 7 (lookup 8 ⟨2,4⟩) ⟨2,4⟩ = 4 := by
  decide

theorem default_safe (hc : c ≤ defaultMax) :
    width w c b + 1 ≤ 9 ∧ width w c b + 1 < 2^32 := by
  have := width_cap b w c
  unfold defaultMax at hc
  omega

-- src/spec/cost_model.zig:729-742,773-775. Wall and serial in the same units,
-- yield = n / scale tokens, default margin 5/100. Inputs must be finite.
def loses (wall n scale serial : Nat) : Prop :=
  wall > 0 ∧ n > 0 ∧ scale > 0 ∧ serial > 0 ∧
    wall * scale * 100 > serial * n * 105

variable {wall n scale serial : Nat}

theorem reduced_gate :
    loses wall n scale serial ↔
      n > 0 ∧ serial > 0 ∧ wall * scale * 20 > serial * n * 21 := by
  unfold loses
  by_cases hw : wall = 0
  · simp [hw]
  by_cases hs : scale = 0
  · simp [hs]
  omega

theorem wall_mono {w' : Nat} (h : loses wall n scale serial) (hw : wall ≤ w') :
    loses w' n scale serial := by
  have hm := Nat.mul_le_mul_right scale hw
  unfold loses at *; omega

theorem yield_mono {n' : Nat} (h : loses wall n scale serial) (hp : 0 < n')
    (hn : n' ≤ n) : loses wall n' scale serial := by
  have hm := Nat.mul_le_mul_left serial hn
  unfold loses at *; omega

theorem serial_mono {s' : Nat} (h : loses wall n scale serial) (hp : 0 < s')
    (hs : s' ≤ serial) : loses wall n scale s' := by
  have hm := Nat.mul_le_mul_right n hs
  unfold loses at *; omega

theorem more_accepted {a k : Nat} (h : ¬ loses wall (1+a) 1 serial) (ha : a ≤ k) :
    ¬ loses wall (1+k) 1 serial :=
  fun hl => h (yield_mono hl (by omega) (by omega))

theorem tie_pays (h : wall * scale * 20 = serial * n * 21) :
    ¬ loses wall n scale serial := by rw [reduced_gate]; omega

-- src/spec_cost_gate.zig:33-45, times scaled by 100 and yield by 100.
theorem workload_profiles :
    ¬ loses 5040 202 100 2808 ∧ loses 5990 177 100 3160 ∧
    ¬ loses 8260 298 100 4081 := by unfold loses; decide

-- src/mtp_tick.zig:779-785,1086-1093,1154. Planner.MAX_DEPTH is
-- a separate parameter. A missing thought limit leaves the row cap alone.
def rowCap (configured current hard t done : Nat) (thought : Option Nat) :=
  let depth := if configured > 0 then configured else max 1 current
  let bound := min (min depth hard) (t - done - 1)
  match thought with
  | none => bound
  | some limit => min bound limit

theorem grouped_budget (current hard t done : Nat) (thought : Option Nat) (h : done < t) :
    let m := width w (rowCap d current hard t done thought) b
    m ≤ hard ∧ done + 1 + m ≤ t := by
  have := width_cap b w (rowCap d current hard t done thought)
  cases thought <;> simp only [rowCap] at * <;> omega

end SpecDepthCost
