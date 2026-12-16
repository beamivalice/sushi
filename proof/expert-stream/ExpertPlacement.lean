/-
  ExpertPlacement — sushi 59d2d65db, paths relative to src.
  Nonnegative integer arithmetic on successful machine operations.
  Ends of intervals are exclusive. Page size is a runtime parameter.
-/
import Std
namespace ExpertPlacement

def max64 := 2^64 - 1
def max32 := 2^32 - 1

-- expert_io.zig:14-26. Also models alignForward for valid powers of two.
def up (n p : Nat) := (n + p - 1) / p * p

theorem up_bounds (n p : Nat) (hp : 0 < p) :
    n ≤ up n p ∧ up n p < n + p := by
  have h := Nat.mod_add_div (n+p-1) p
  have r := Nat.mod_lt (n+p-1) hp
  unfold up
  rw [Nat.mul_comm]
  omega

theorem up_aligned (n p : Nat) : p ∣ up n p := by
  unfold up
  exact ⟨_, Nat.mul_comm _ _⟩

theorem round_safe (n p : Nat) (hp : 0 < p) (fit : n+p ≤ max64) :
    up n p ≤ max64 := by have := up_bounds n p hp; omega

theorem intermediate_overflow :
    max64 - 4095 + 4096 > max64 ∧ up (max64 - 4095) 4096 = max64 - 4095 := by decide

-- A valid count and two positive c_int dimensions. Both checked products
-- fit, yet the addition at expert_io.zig:22 fails before subtracting one.
theorem shaped_overflow_witness :
    let stride := 2 * 13421773 * 22369621
    stride ≤ max64 ∧ stride * 30720 = max64 - 4095 ∧
    stride * 30720 + 4096 = 2^64 := by decide

-- expert_stream/slabs.zig:81-95,139-142,261-288,350-382,717-723.
def pad (atByte align : Nat) := if align = 0 then atByte else up atByte align
def trellis (hidden inter rate : Nat) := (hidden / 16) * (inter / 16) * rate * 2
def stopByte (prev align rows width : Nat) := pad prev align + rows * width

theorem pad_forward (n a : Nat) : n ≤ pad n a := by
  unfold pad
  split
  · exact Nat.le_refl _
  · exact (up_bounds n a (by omega)).1

theorem group_aligned (n a : Nat) (ha : a ≠ 0) : a ∣ pad n a := by
  simp only [pad, ite_eq_right ha]
  exact up_aligned _ _

theorem exact_words (n a k h i r : Nat) (even : 2 ∣ n) (align : 2 ∣ a) :
    let bytes := stopByte n a k (trellis h i r)
    bytes / 2 * 2 = bytes := by
  have hp : 2 ∣ pad n a := by
    by_cases z : a = 0
    · simpa [pad, z] using even
    · exact Nat.dvd_trans align (group_aligned n a z)
  have ht : 2 ∣ k * trellis h i r := by
    unfold trellis
    rw [← Nat.mul_assoc]
    exact ⟨_, Nat.mul_comm _ _⟩
  have hd := Nat.dvd_add hp ht
  unfold stopByte
  omega

theorem row_end {i rows : Nat} (h : i < rows) (w : Nat) :
    i*w + w ≤ rows*w := by
  simpa [Nat.succ_mul] using Nat.mul_le_mul_right w h

theorem byte_inside {i rows w j base pool : Nat}
    (h : i < rows) (b : j < w) (fit : base + rows*w ≤ pool) :
    base + i*w + j < pool := by have := row_end h w; omega

theorem shaped_inside {i count stride j p : Nat} (h : i < count) (b : j < stride)
    (hp : 0 < p) : i*stride+j < up (stride*count) p := by
  have := row_end h stride
  have := (up_bounds (stride*count) p hp).1
  rw [Nat.mul_comm stride count]
  rw [Nat.mul_comm stride count] at this
  omega

theorem scale_region (base i w : Nat) : (base+i)*w = base*w+i*w := Nat.add_mul ..

theorem groups_disjoint {i rows : Nat} (h : i < rows) (n a w j v : Nat) :
    pad n a + i*w + w ≤ pad (stopByte n a rows w) a + j*v := by
  have h₁ := row_end h w
  have h₂ := pad_forward (stopByte n a rows w) a
  unfold stopByte at *
  omega

-- expert_stream/prefetch.zig:1056-1087. Offsets relative to staging.
def stage (prev len p : Nat) : Option Nat :=
  let off := up prev p
  if off > max32 ∨ len > max32 ∨ off + len > max32 then none else some (off+len)

theorem stage_safe {prev len p endPos : Nat} (hp : 0 < p)
    (ok : stage prev len p = some endPos) :
    prev ≤ up prev p ∧ p ∣ up prev p ∧ endPos = up prev p + len ∧ endPos ≤ max32 := by
  refine ⟨(up_bounds _ _ hp).1, up_aligned .., ?_⟩
  unfold stage at ok
  dsimp at ok
  split at ok <;> grind

theorem stage_guard_fused (prev len p : Nat) :
    stage prev len p = if up prev p + len ≤ max32 then some (up prev p + len) else none := by
  unfold stage
  dsimp
  split <;> split <;> first | rfl | omega

def keepExpert (admitted next bounce : Nat) :=
  ¬ (admitted > 0 ∧ next > max bounce (24*1024*1024))

theorem first_expert_exception :
    keepExpert 0 26214400 16777216 ∧ ¬ keepExpert 1 26214400 16777216 := by
  unfold keepExpert
  omega

-- expert_plan.zig:15-28, expert_stream/store.zig:224-228.
-- Inputs are u64 data/tensor offsets and bytes, u16 count and index.
def span (d t bytes count i : Nat) : Option (Nat × Nat) :=
  let len := bytes / count
  if i ≥ count ∨ count = 0 ∨ bytes % count ≠ 0 ∨ d+t > max64 ∨
     i*len > max64 ∨ d+t+i*len > max64 then none else some (d+t+i*len, len)

theorem span_success {d t b c i x l : Nat} (ok : span d t b c i = some (x,l)) :
    i < c ∧ x = d+t+i*l ∧ c*l = b ∧ x ≤ max64 := by
  have := Nat.mod_add_div b c
  simp only [span] at ok
  split at ok <;> grind

theorem span_end {d t b c i x l : Nat} (ok : span d t b c i = some (x,l)) :
    x+l ≤ d+t+b := by
  obtain ⟨hi, hx, hb, _⟩ := span_success ok
  have := row_end hi l
  omega

theorem span_disjoint {d t b c i j x y l m : Nat}
    (a : span d t b c i = some (x,l)) (z : span d t b c j = some (y,m))
    (lt : i < j) : x+l ≤ y := by
  have hx := (span_success a).2.1
  have hy := (span_success z).2.1
  have eq : m = l := by
    simp only [span] at a z
    split at a <;> split at z <;> grind
  rw [eq] at hy
  have := row_end lt l
  omega

theorem span_alignment {d t b c i x l p : Nat} (ok : span d t b c i = some (x,l))
    (base : p ∣ d+t) (stride : p ∣ l) : p ∣ x := by
  rw [(span_success ok).2.1]
  exact Nat.dvd_add base (Nat.dvd_mul_left_of_dvd stride _)

-- store.zig:374-390, header length 223.
theorem fixture_unaligned :
    span 231 0 24 3 0 = some (231,8) ∧ 231 % 512 ≠ 0 ∧ 231 % 4096 ≠ 0 := by decide

theorem unchecked_end :
    span max64 0 2 1 0 = some (max64,2) ∧ max64 + 2 > max64 := by decide

-- disk_placement.zig:18-22,35-37,63-71. Zero represents a null budget.
def gib := 1024*1024*1024
def budget (explicit : Bool) (ask entries ctx bpt avail held : Nat) :=
  if explicit then ask else
    let formula := min max64 (min max64 (min max64 (entries*ctx)*bpt) + 2*gib)
    min (min formula (20*gib)) (min max64 (avail+held) - 4*gib)

theorem automatic_limits (ask e c b f h : Nat) :
    budget false ask e c b f h ≤ 20*gib ∧ budget false ask e c b f h ≤ f+h-4*gib := by
  simp only [budget, Bool.false_eq_true, ite_false]
  omega

theorem explicit_override : budget true 1 0 0 0 0 0 = 1 ∧ budget false 1 0 0 0 0 0 = 0 := by
  decide

end ExpertPlacement
