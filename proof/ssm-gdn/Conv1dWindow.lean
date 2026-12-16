/-
  Sushi 59d2d65db. One list element is a complete row at fixed batch.
  src/qwen4/qwen4_gdn.zig:4746-4782,4809-4830 concatenates history and
  input, saves the last kernel-1 rows and runs stride/dilation 1, padding 0.
  History length h encodes a positive kernel h+1. Arithmetic on each window
  is an arbitrary fixed function (including any bias and activation).
-/
import Std

namespace Conv1dWindow
variable {α β : Type} (s x y : List α)

def advance := (s ++ x).drop x.length

def taps (t : Nat) := ((s ++ x).drop t).take (s.length + 1)

def output (f : List α → β) (t : Nat) := f (taps s x t)

theorem keep_start : (s ++ x).length - s.length = x.length := by simp

theorem width : (advance s x).length = s.length := by simp [advance]

theorem short (h : x.length < s.length + 1) :
    advance s x = s.drop x.length ++ x :=
  List.drop_append_of_le_length (by omega)

theorem overwrite (h : s.length ≤ x.length) :
    advance s x = x.drop (x.length - s.length) := by
  simp [advance, List.drop_append, List.drop_eq_nil_of_le h]

theorem equal_kernel (h : x.length = s.length + 1) :
    advance s x = x.drop 1 := by rw [overwrite s x (by omega), h]; simp

theorem long (h : s.length + 1 < x.length) :
    advance s x = x.drop (x.length - s.length) := overwrite s x (by omega)

theorem cold (z : α) (h : Nat) (hx : x.length ≤ h) :
    advance (List.replicate h z) x = List.replicate (h - x.length) z ++ x := by
  rw [short _ _ (by simp; omega), List.drop_replicate]

theorem shift4 (a b c d : α) : advance [a,b,c] [d] = [b,c,d] := rfl

theorem split_state : advance s (x ++ y) = advance (advance s x) y := by
  unfold advance
  rw [List.length_append, ← List.append_assoc,
      ← List.drop_drop, List.drop_append_of_le_length (by simp)]

theorem serial : advance s x = x.foldl (fun st a => advance st [a]) s := by
  induction x generalizing s with
  | nil => simp [advance]
  | cons a xs ih => exact (split_state s [a] xs).trans (ih _)

theorem tap_width {t : Nat} (ht : t < x.length) :
    (taps s x t).length = s.length + 1 := by
  simp [taps]; omega

theorem tap_origin {t j : Nat} (hj : j ≤ s.length) :
    (taps s x t)[j]? = (s ++ x)[t+j]? := by
  simp [taps, show j < s.length + 1 by omega]

theorem current {t : Nat} : (taps s x t)[s.length]? = x[t]? := by
  rw [tap_origin _ _ (by omega), List.getElem?_append_right (by omega)]
  simp

theorem causal (u v : List α) (f : List α → β) (t : Nat)
    (h : u.length = s.length)
    (same : ∀ i, t ≤ i → i ≤ t + s.length → (s ++ x)[i]? = (u ++ v)[i]?) :
    output s x f t = output u v f t := by
  apply congrArg f
  apply List.ext_getElem?
  intro j
  simp only [taps, List.getElem?_take, List.getElem?_drop, h]
  split
  · exact same _ (by omega) (by omega)
  · rfl

theorem split_left (f : List α → β) {t : Nat} (ht : t < x.length) :
    output s (x ++ y) f t = output s x f t := by
  apply causal _ _ _ _ _ _ rfl
  intro i _ hi
  rw [← List.append_assoc, List.getElem?_append_left (by simp; omega)]

theorem split_right (f : List α → β) (t : Nat) :
    output s (x ++ y) f (x.length + t) = output (advance s x) y f t := by
  unfold output taps
  rw [width, ← List.append_assoc, ← List.drop_drop,
      List.drop_append_of_le_length (by simp)]
  rfl

-- src/ssm_cache.zig:811-825. k counts all kept rows, including the seed.
theorem rollback_slice {k : Nat} (hk : k ≤ x.length) :
    ((s ++ x).drop k).take s.length = advance s (x.take k) := by
  unfold advance
  rw [List.length_take, Nat.min_eq_left hk, List.take_drop,
      List.take_append, List.take_of_length_le (by omega),
      show k + s.length - s.length = k by omega]

-- src/qwen4/gdn_decode.zig:199-204,230-234. w=t+tap or w=TL+j.
theorem fused_read (w : Nat) :
    (s ++ x)[w]? = if w < s.length then s[w]? else x[w-s.length]? := by
  split
  · exact List.getElem?_append_left ‹_›
  · exact List.getElem?_append_right (by omega)

theorem bounds {L h t j : Nat} (ht : t < L) (hj : j ≤ h) :
    t + j < h + L ∧ (h ≤ t+j → t+j-h < L) ∧ t < L := by omega

theorem retained_bounds {L h k j : Nat} (hk : k ≤ L) (hj : j < h) :
    k+j < h+L ∧ (h ≤ k+j → k+j-h < L) ∧ k+h ≤ h+L := by omega

theorem signed_shape {L h : Nat} (fit : h + L ≤ 2147483647) :
    L ≤ 2147483647 ∧ h ≤ 2147483647 ∧ h+L-L = h := by omega

theorem lane_bounds {lane i : Nat} (hl : lane < 32) (hi : i < 4) :
    lane * 4 + i < 128 := by omega

theorem flat_bounds {w n c C : Nat} (hw : w < n) (hc : c < C) :
    w*C+c < n*C := by
  have h := Nat.mul_le_mul_right C hw
  rw [Nat.succ_mul] at h
  omega

end Conv1dWindow

/- src/dflash_conv.zig:5-25,37-49,74-77. A separate, call-local filter.
   BF16 bit patterns, with one rounded operation per primitive. -/
namespace DFlash
abbrev BF := BitVec 16
structure Ops where
  mul : BF → BF → BF
  add : BF → BF → BF

def tap (op : Ops) (acc a b v : BF) :=
  op.add (op.add acc (op.mul a v)) (op.mul b v)

def run (op : Ops) (hidden : Nat → BF) (base dyn : Fin 2 → BF) (row : Nat) :=
  let first := tap op 0 (base 0) (dyn 0) (hidden row)
  tap op first (base 1) (dyn 1) (if row ≥ 1 then hidden (row-1) else 0)

theorem local_only (op : Ops) (x y : Nat → BF) (a b : Fin 2 → BF) (r : Nat)
    (h : x r = y r) (p : r ≥ 1 → x (r-1) = y (r-1)) :
    run op x a b r = run op y a b r := by
  unfold run
  rw [h]
  split
  · rw [p ‹_›]
  · rfl

-- Only use the exact BF16 identities on +0 and +1 needed by this witness.
theorem reset_changes_output (op : Ops)
    (m0 : op.mul 0 0 = 0) (m1 : op.mul 0 0x3f80 = 0)
    (id0 : op.mul 0x3f80 0 = 0) (id1 : op.mul 0x3f80 0x3f80 = 0x3f80)
    (a0 : op.add 0 0 = 0) (a1 : op.add 0 0x3f80 = 0x3f80)
    (a2 : op.add 0x3f80 0 = 0x3f80) :
    let base : Fin 2 → BF := fun t => if t = 0 then 0 else 0x3f80
    run op (fun r => if r = 0 then 0x3f80 else 0) base (fun _ => 0) 1 ≠
      run op (fun _ => 0) base (fun _ => 0) 0 := by
  change tap op (tap op 0 0 0 0) 0x3f80 0 0x3f80 ≠ tap op (tap op 0 0 0 0) 0x3f80 0 0
  simp only [tap, m0, m1, id0, id1, a0, a1, a2]
  decide

theorem grid_safe {L H : Nat} (hl : L ≤ 8) (hh : H ≤ 4096) :
    L*H ≤ 32768 := Nat.mul_le_mul hl hh

theorem indices {L H G i : Nat} (hg : 0 < G) (divides : G ∣ H)
    (hh : 0 < H) (active : i < L*H) :
    i/H < L ∧ i%H < H ∧ (i%H)/G < H/G := by
  have hc := Nat.mod_lt i hh
  refine ⟨(Nat.div_lt_iff_lt_mul hh).mpr active, hc, (Nat.div_lt_iff_lt_mul hg).mpr ?_⟩
  rwa [Nat.div_mul_cancel divides]

theorem guarded_read {r L t : Nat} (hr : r < L) (h : t ≤ r) :
    r-t < L ∧ r-t+t = r := by omega

theorem dynamic_bounds {r L t g groups : Nat} (hr : r < L) (ht : t < 2)
    (hg : g < groups) : (r*2+t)*groups+g < L*2*groups :=
  Conv1dWindow.flat_bounds (Conv1dWindow.flat_bounds hr ht) hg

end DFlash

namespace Conv1dWindow
-- Fused four-channel vectors, src/qwen4/gdn_decode.zig:175-204,227-234,349-357.
theorem channel_blocks {hk hv k v lane : Nat} (hk' : k < hk) (hv' : v < hv)
    (hl : lane < 32) :
    let C := 2*hk*128 + hv*128
    k*128 + lane*4 + 3 < C ∧ hk*128 + k*128 + lane*4 + 3 < C ∧
    2*hk*128 + v*128 + lane*4 + 3 < C := by dsimp; omega

theorem paired_load {i : Nat} (hi : i < 4) :
    (i &&& 2) + (i &&& 1) = i ∧ (i &&& 2) + 1 < 4 ∧ (i &&& 1)*4 + 3 < 8 := by
  have : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
  rcases this with rfl | rfl | rfl | rfl <;> decide

theorem weight_bounds {ch C i : Nat} (hc : ch+3 < C) (hi : i < 4) :
    (ch+(i &&& 2))*4+7 < C*4 ∧
    ∀ tap < 4, (ch+(i &&& 2))*4+(i &&& 1)*4+tap = (ch+i)*4+tap := by
  obtain ⟨a,b,_⟩ := paired_load hi
  constructor
  · omega
  · intro tap _
    omega

theorem fused_buffers {T t j tap C ch : Nat} (ht : t < T) (hj : j < 3)
    (hp : tap < 4) (hc : ch+3 < C) :
    let valid := fun w => if w < 3 then w*C+(ch+3) < 3*C
      else (w-3)*C+(ch+3) < T*C
    valid (t+tap) ∧ valid (T+j) ∧ j*C+(ch+3) < 3*C ∧
      (T+j)*C+(ch+3) < (3+T)*C := by
  have ok (w : Nat) (hw : w < 3+T) :
      if w < 3 then w*C+(ch+3) < 3*C else (w-3)*C+(ch+3) < T*C := by
    split <;> exact flat_bounds (by omega) hc
  exact ⟨ok _ (by omega), ok _ (by omega), flat_bounds hj hc, flat_bounds (by omega) hc⟩

-- A valid strided view must cover the offset of its last logical element.
-- Applies to hidden/residual, base (one axis of size 1), and dynamic.
theorem strided_bounds {i j k n m p a b c capacity : Nat}
    (hi : i < n) (hj : j < m) (hk : k < p)
    (fit : (n-1)*a + (m-1)*b + (p-1)*c < capacity) :
    i*a + j*b + k*c < capacity := by
  have := Nat.mul_le_mul_right a (show i ≤ n-1 by omega)
  have := Nat.mul_le_mul_right b (show j ≤ m-1 by omega)
  have := Nat.mul_le_mul_right c (show k ≤ p-1 by omega)
  omega

end Conv1dWindow
