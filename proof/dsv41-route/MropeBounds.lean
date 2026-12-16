import Std

/-! src/mrope.zig at 59d2d65db. Positions in successful, representable
runs, after marker parsing. Section fields and grid inputs are u32, counts
usize, position ids i32. Natural arithmetic below assumes no overflow. -/
namespace Mrope

structure Triple where
  t : Nat
  h : Nat
  w : Nat
  deriving DecidableEq, Repr

def Triple.total (s : Triple) := s.t + s.h + s.w
def Triple.axis (s : Triple) (a : Nat) := if a = 1 then s.h else if a = 2 then s.w else s.t

-- src/mrope.zig:63-75. The initial zero fill also owns any unclaimed lanes.
def sel (s : Triple) (n d : Nat) :=
  if d%3 = 1 ∧ d < min (s.h*3) n then 1
  else if d%3 = 2 ∧ d < min (s.w*3) n then 2 else 0

-- src/mrope.zig:376-393. Pair index is global in inv_freq, never axis-local.
def lane (s : Triple) (n d : Nat) := (sel s n d, d)
def counts (s : Triple) (n : Nat) : Triple :=
  let xs := (List.range n).map (sel s n)
  ⟨xs.count 0, xs.count 1, xs.count 2⟩

variable {s : Triple} {n d j dim : Nat}

theorem axis_bound (s : Triple) (n d : Nat) : sel s n d < 3 := by
  unfold sel
  grind

theorem lane_valid (s : Triple) (hd : d < n) :
    (lane s n d).1 < 3 ∧ (lane s n d).2 < n := ⟨axis_bound .., hd⟩

theorem lane_unique (h : lane s n d = lane s n j) : d = j := congrArg Prod.snd h

theorem height_iff (hd : d < n) : sel s n d = 1 ↔ d%3 = 1 ∧ d/3 < s.h := by
  unfold sel
  grind

theorem width_iff (hd : d < n) : sel s n d = 2 ↔ d%3 = 2 ∧ d/3 < s.w := by
  unfold sel
  grind

theorem actual_partition (s : Triple) (n : Nat) : (counts s n).total = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have he : (List.range n).map (sel s (n+1)) = (List.range n).map (sel s n) := by
      apply List.map_congr_left
      intro i hi
      have := List.mem_range.mp hi
      unfold sel
      grind
    simp only [counts, Triple.total] at ih ⊢
    rw [List.range_succ, List.map_append, he]
    have h := axis_bound s (n+1) n
    have : sel s (n+1) n = 0 ∨ sel s (n+1) n = 1 ∨ sel s (n+1) n = 2 := by omega
    rcases this with h | h | h <;> simp [h] <;> omega

theorem sections_sum (h : counts s (dim/2) = s) : s.total = dim/2 :=
  h ▸ actual_partition s (dim/2)

-- src/mrope.zig:440-455 and src/qwen4/qwen4_config.zig:445-456.
def ref : Triple := ⟨11,11,10⟩
theorem reference_counts : counts ref (64/2) = ref := by decide
theorem reference_sum : ref.total = 64/2 ∧ ref.total ≠ 256/2 := by decide

theorem reference_mod (hd : d < 32) : sel ref 32 d = d%3 := by
  unfold sel ref
  simp
  grind

theorem clipped_sections : counts ⟨1,3,0⟩ 4 = ⟨3,1,0⟩ := by decide

-- Comparison specification only. No contiguous-axis selector in mrope.zig.
def contiguous (s : Triple) (d : Nat) : Nat × Nat :=
  if d < s.t then (0,d) else if d < s.t+s.h then (1,d-s.t) else (2,d-s.t-s.h)

theorem contiguous_valid (hd : d < s.total) :
    (contiguous s d).1 < 3 ∧ (contiguous s d).2 < s.axis (contiguous s d).1 := by
  unfold contiguous Triple.axis
  unfold Triple.total at hd
  grind

theorem contiguous_unique (h : contiguous s d = contiguous s j) : d = j := by
  unfold contiguous at h
  grind

theorem half_bounds (hd : d < dim/2) : d < dim/2 ∧ dim/2+d < dim := by omega

theorem half_disjoint (hd : d < dim/2) (j : Nat) : d ≠ dim/2+j := by omega

theorem half_coverage (even : dim%2 = 0) (hj : j < dim) :
    ∃ d < dim/2, j = d ∨ j = dim/2+d := by
  by_cases h : j < dim/2
  · exact ⟨j,h,Or.inl rfl⟩
  exact ⟨j-dim/2,by omega,Or.inr (by omega)⟩

-- src/mrope.zig:212-237. The state carries last_max+1, initially zero.
def merge (g : Triple) (m : Nat) : Triple := ⟨g.t,g.h/m,g.w/m⟩
def span (g : Triple) := max (max g.t g.h) g.w
def volume (g : Triple) := g.t*g.h*g.w
def text (base i : Nat) : Triple := ⟨base+i,base+i,base+i⟩
def vision (base t h w : Nat) : Triple := ⟨base+t,base+h,base+w⟩
def unflatten (g : Triple) (i : Nat) : Triple :=
  ⟨i/g.w/g.h, i/g.w%g.h, i%g.w⟩

variable {g : Triple} {t h w i : Nat}

theorem vision_inverse (hh : h < g.h) (hw : w < g.w) (t : Nat) :
    unflatten g (g.w*(g.h*t+h)+w) = ⟨t,h,w⟩ := by
  unfold unflatten
  rw [Nat.mul_add_div (by omega), Nat.div_eq_of_lt hw, Nat.add_zero,
    Nat.mul_add_div (by omega), Nat.div_eq_of_lt hh, Nat.add_zero,
    Nat.mul_add_mod, Nat.mod_eq_of_lt hh, Nat.mul_add_mod, Nat.mod_eq_of_lt hw]

theorem vision_bounds (hh : 0 < g.h) (hw : 0 < g.w) (hi : i < volume g) :
    (unflatten g i).t < g.t ∧ (unflatten g i).h < g.h ∧ (unflatten g i).w < g.w :=
  ⟨(Nat.div_lt_iff_lt_mul hh).mpr ((Nat.div_lt_iff_lt_mul hw).mpr hi),
    Nat.mod_lt _ hh, Nat.mod_lt _ hw⟩

theorem next_after_vision (ht : t < g.t) (hh : h < g.h) (hw : w < g.w)
    (base axis : Nat) : base ≤ (vision base t h w).axis axis ∧
    (vision base t h w).axis axis < base + span g := by
  unfold Triple.axis vision span
  grind

theorem last_cell (ht : 0 < g.t) (hh : 0 < g.h) (hw : 0 < g.w) (base : Nat) :
    span (vision base (g.t-1) (g.h-1) (g.w-1)) + 1 = base + span g := by
  simp [span, vision]
  omega

def next (base pre : Nat) (g : Triple) := base + pre + span g
def delta (endPos seq : Nat) : Int := (endPos : Int) - seq

theorem delta_step (base seq pre : Nat) (g : Triple) :
    delta (next base pre g) (seq+pre+volume g) =
    delta base seq + ((span g : Int) - volume g) := by
  unfold next delta
  omega

theorem image_fixture : next 0 4 (merge ⟨1,4,4⟩ 2) = 6 ∧ delta (6+3) 11 = -2 := by decide

-- src/mrope.zig:47-59,240-249,376-393. Abstract the identical f64 angle
-- and scaled f32 trig computation by any function of position and frequency.
def axisPosition (table : Nat → Triple) (total base rel axis : Nat) (offset : Int) : Int :=
  let p := base + rel
  if p < total then ((table p).axis axis : Int) else (p : Int) + offset

theorem text_axis (base i a : Nat) : (text base i).axis a = base+i := by
  simp [Triple.axis, text]

theorem decode (table : Nat → Triple) (total endPos base rel a : Nat)
    (h : total ≤ base+rel) :
    axisPosition table total base rel a (delta endPos total) =
      (endPos : Int) + (base+rel-total : Nat) := by
  simp [axisPosition, Nat.not_lt.mpr h, delta]
  omega

theorem text_only (total base rel a : Nat) :
    axisPosition (text 0) total base rel a (delta total total) = (base+rel : Nat) := by
  simp [axisPosition, delta, text_axis]

theorem collapse_1d {α : Type} (trig : Int → Nat → α) (s : Triple)
    (total base start stride row dim d : Nat) :
    trig (axisPosition (text 0) total base (start+stride*row)
      (sel s (dim/2) d) (delta total total)) d =
    trig ((base+(start+stride*row) : Nat) : Int) d := by
  rw [text_only]

end Mrope
