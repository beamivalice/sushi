/-
  Sushi 59d2d65db, src/attn_kernels.zig:1131-1188,1281-1339.
  One output coordinate. Represent log2-domain m by M = 2^m, so a
  difference exponentiates to a ratio. Positive rational weights are
  exact inputs, without assuming hardware exp2 or MMA is exact.
-/
import Std

namespace OnlineSoftmaxSplit

inductive State where
  | empty
  | live (m l o : Rat) (hm : 0 < m) (hl : 0 < l)

open State

private theorem ratioPos {x y : Rat} (hx : 0 < x) (hy : 0 < y) : 0 < x / y := by
  rw [Rat.div_def]
  exact Rat.mul_pos hx (Rat.inv_pos.mpr hy)

/-- Empty has encoded maximum zero (-∞), l=0, o=0. Skip before dividing. -/
def merge : State → State → State
  | empty, b => b
  | a, empty => a
  | live m l o hm hl, live n k p hn hk =>
    let M := max m n
    have hM : 0 < M := by unfold M; rw [Rat.max_def]; split <;> assumption
    live M (m/M*l + n/M*k) (m/M*o + n/M*p) hM (by
      have := Rat.mul_pos (ratioPos hm hM) hl
      have := Rat.mul_pos (ratioPos hn hM) hk
      grind)

def peak : State → Rat | empty => 0 | live m _ _ _ _ => m
def mass : State → Rat | empty => 0 | live m l _ _ _ => m*l
def moment : State → Rat | empty => 0 | live m _ o _ _ => m*o

theorem empty_left (a : State) : merge empty a = a := rfl
theorem empty_right (a : State) : merge a empty = a := by cases a <;> rfl

theorem peak_merge (a b : State) : peak (merge a b) = max (peak a) (peak b) := by
  cases a <;> cases b <;> simp only [merge, peak, Rat.max_def] <;> grind

theorem mass_merge (a b : State) : mass (merge a b) = mass a + mass b := by
  cases a <;> cases b <;> simp only [merge, mass, Rat.max_def] <;> grind

theorem moment_merge (a b : State) : moment (merge a b) = moment a + moment b := by
  cases a <;> cases b <;> simp only [merge, moment, Rat.max_def] <;> grind

theorem state_ext {a b : State} (hm : peak a = peak b) (hl : mass a = mass b)
    (ho : moment a = moment b) : a = b := by
  have cancel (m x y : Rat) (h : 0 < m) (e : m*x = m*y) : x = y := by
    have t := congrArg (fun z => z / m) e
    simp only [Rat.mul_comm m, Rat.mul_div_cancel (show m ≠ 0 by grind)] at t
    exact t
  cases a <;> cases b <;> simp only [peak, mass, moment] at * <;> grind

theorem merge_assoc (a b c : State) : merge (merge a b) c = merge a (merge b c) := by
  apply state_ext <;> simp only [peak_merge, mass_merge, moment_merge, Rat.max_def] <;> grind

theorem merge_comm (a b : State) : merge a b = merge b a := by
  apply state_ext <;> simp only [peak_merge, mass_merge, moment_merge, Rat.max_def] <;> grind

/-- None denotes the undefined all-empty quotient, not a hardware fallback. -/
def output : State → Option Rat
  | empty => none
  | live _ l o _ _ => some (o/l)

theorem mass_pos_iff (a : State) : 0 < mass a ↔ a ≠ empty := by
  cases a with
  | empty => simp [mass]
  | live m l o hm hl => simp [mass, Rat.mul_pos hm hl]

theorem normalize {a : State} (ha : a ≠ empty) :
    output a = some (moment a / mass a) := by
  cases a with
  | empty => contradiction
  | live m l o hm hl =>
    have := Rat.mul_pos hm hl
    simp only [output, moment, mass, Option.some.injEq]
    grind

structure Key where
  w : Rat
  v : Rat
  pos : 0 < w

def single (x : Key) : State := live x.w 1 x.v x.pos (by decide)
def scan (xs : List Key) := xs.foldl (fun a x => merge a (single x)) empty

theorem carry (xs : List Key) (a : State) :
    xs.foldl (fun s x => merge s (single x)) a = merge a (scan xs) := by
  induction xs generalizing a with
  | nil => exact (empty_right a).symm
  | cons x xs ih =>
    unfold scan
    rw [List.foldl_cons, List.foldl_cons, empty_left, ih, ih (single x), merge_assoc]

theorem scan_append (xs ys : List Key) :
    scan (xs ++ ys) = merge (scan xs) (scan ys) := by
  unfold scan
  rw [List.foldl_append, carry]
  rfl

theorem scan_cons (x : Key) (xs : List Key) :
    scan (x :: xs) = merge (single x) (scan xs) := carry xs (single x)

theorem scan_perm {xs ys : List Key} (p : xs.Perm ys) : scan xs = scan ys := by
  induction p with
  | nil => rfl
  | cons _ _ ih => rw [scan_cons, scan_cons, ih]
  | swap x y xs =>
    rw [scan_cons, scan_cons, scan_cons, scan_cons, ← merge_assoc, ← merge_assoc,
      merge_comm (single y) (single x)]
  | trans _ _ ih jh => exact ih.trans jh

def splits (parts : List (List Key)) := (parts.map scan).foldr merge empty

theorem split_flatten (parts : List (List Key)) : splits parts = scan parts.flatten := by
  induction parts with
  | nil => rfl
  | cons xs rest ih =>
    change merge (scan xs) (splits rest) = scan (xs ++ rest.flatten)
    rw [ih, scan_append]

theorem partition (parts : List (List Key)) (xs : List Key) (p : parts.flatten.Perm xs) :
    splits parts = scan xs := (split_flatten parts).trans (scan_perm p)

theorem totals (xs : List Key) :
    mass (scan xs) = (xs.map Key.w).sum ∧
    moment (scan xs) = (xs.map fun x => x.w*x.v).sum := by
  induction xs with
  | nil => exact ⟨rfl,rfl⟩
  | cons x xs ih =>
    rw [scan_cons, mass_merge, moment_merge, ih.1, ih.2]
    simp [single, mass, moment, Rat.mul_one]

theorem nonempty (x : Key) (xs : List Key) : scan (x :: xs) ≠ empty := by
  rw [← mass_pos_iff, scan_cons, mass_merge]
  have hx := x.pos
  have : 0 ≤ mass (scan xs) := by
    cases h : scan xs with
    | empty => simp [mass]
    | live _ _ _ hm hl => exact Rat.le_of_lt (Rat.mul_pos hm hl)
  change 0 < x.w * 1 + mass (scan xs)
  rw [Rat.mul_one]
  grind

theorem exact_softmax (parts : List (List Key)) (x : Key) (xs : List Key)
    (p : parts.flatten.Perm (x :: xs)) :
    output (splits parts) = some (((x :: xs).map fun k => k.w*k.v).sum /
      ((x :: xs).map Key.w).sum) := by
  rw [partition _ _ p, normalize (nonempty x xs), (totals _).1, (totals _).2]

-- src/attn_kernels.zig:208-226. Seed only the first dispatch.
def sink (w : Rat) (h : 0 < w) : Key := ⟨w, 0, h⟩

theorem sink_output (w : Rat) (h : 0 < w) (xs : List Key) :
    output (merge (single (sink w h)) (scan xs)) =
    some (moment (scan xs) / (w + mass (scan xs))) := by
  rw [← scan_cons, normalize (nonempty _ _), scan_cons, moment_merge, mass_merge]
  simp [single, sink, mass, moment, Rat.zero_add]

theorem sink_twice_changes_result :
    let s := sink 1 (by decide)
    let x : Key := ⟨1, 1, by decide⟩
    output (scan [s,x]) = some (1/2) ∧ output (scan [s,s,x]) = some (1/3) := by decide +kernel

-- src/attn_kernels.zig:934-959,2236-2259. n is p+1.
def sparseLen (n ratio kb : Nat) :=
  min (n / ratio) kb * ratio + (n - n / ratio * ratio)

theorem sparse_positive {n r k : Nat} (hn : 0 < n) (hr : 0 < r) (hk : 0 < k) :
    0 < sparseLen n r k := by
  unfold sparseLen
  by_cases h : n / r = 0
  · simp [h, hn]
  · exact Nat.add_pos_left (Nat.mul_pos (Nat.lt_min.mpr ⟨Nat.pos_of_ne_zero h, hk⟩) hr) _

theorem slab_zero_blocks : sparseLen 4 4 0 = 0 := by decide

def width (L bk ns : Nat) := ((L + bk - 1) / bk + ns - 1) / ns * bk

private theorem ceil_bound (x d : Nat) (hd : 0 < d) : x ≤ (x+d-1)/d*d := by
  have h := Nat.div_add_mod (x+d-1) d
  rw [Nat.mul_comm] at h
  have := Nat.mod_lt (x+d-1) hd
  omega

theorem coverage (L bk ns : Nat) (hb : 0 < bk) (hs : 0 < ns) :
    L ≤ ns * width L bk ns := by
  unfold width
  rw [← Nat.mul_assoc, Nat.mul_comm ns]
  exact Nat.le_trans (ceil_bound L bk hb)
    (Nat.mul_le_mul_right bk (ceil_bound _ ns hs))

def owns (L w j i : Nat) := j*w ≤ i ∧ i < min L (j*w+w)

theorem unique_owner {L bk ns i : Nat} (hb : 0 < bk) (hs : 0 < ns) (hi : i < L) :
    let w := width L bk ns
    i / w < ns ∧ ∀ j, owns L w j i ↔ j = i / w := by
  let w := width L bk ns
  have bound : i < ns * w := Nat.lt_of_lt_of_le hi (coverage L bk ns hb hs)
  have hw : 0 < w := Nat.pos_of_ne_zero (by intro h; simp [h] at bound)
  refine ⟨(Nat.div_lt_iff_lt_mul hw).mpr bound, ?_⟩
  intro j
  change j*w ≤ i ∧ i < min L (j*w+w) ↔ j = i/w
  rw [← Nat.succ_mul, ← Nat.le_div_iff_mul_le hw, Nat.lt_min, ← Nat.div_lt_iff_lt_mul hw]
  omega

theorem empty_suffix {L w j i : Nat} (h : L ≤ j*w) : ¬ owns L w j i := by
  unfold owns
  omega

-- src/sdpa_split.zig:48-64 and src/attn_kernels.zig:301-308.
theorem chunk_position {k q a b r : Nat} (hk : q ≤ k) (hb : b ≤ q)
    (ha : a ≤ r) (hr : r < b) :
    k - (q-b) - (b-a) + (r-a) = k-q+r := by omega

theorem singleton_prefix {k q r : Nat} (hk : q ≤ k) (hr : r < q) :
    k - (q-(r+1)) = k-q+r+1 := by omega

def visible (k q row sw col : Nat) : Prop :=
  col < k ∧ col ≤ k-q+row ∧ (sw = 0 ∨ k-q+row-col < sw)

theorem diagonal_visible {k q row : Nat} (hk : q ≤ k) (hr : row < q) (sw : Nat) :
    visible k q row sw (k-q+row) := by unfold visible; omega

theorem band_skip {k q row sw hi : Nat} (hs : 0 < sw) (h : hi+sw ≤ k-q+row+1) :
    ∀ col < hi, ¬ visible k q row sw col := by unfold visible; omega

theorem all_empty (n : Nat) : output (splits (List.replicate n [])) = none := by
  rw [split_flatten]
  induction n with
  | zero => rfl
  | succ n ih => simpa [List.replicate_succ] using ih


-- Global-max pass (src/attn_kernels.zig:1302-1339). The local pair is
-- (w*l, w*o), after the positive-l test has excluded empty partials.
def contribution (M : Rat) : State → Rat × Rat
  | empty => (0,0)
  | live m l o _ _ => (m/M*l, m/M*o)

def reduceAt (M : Rat) (ss : List State) :=
  ss.foldr (fun a z =>
    let p := contribution M a
    (p.1 + z.1, p.2 + z.2)) ((0,0) : Rat × Rat)

theorem global_max (ss : List State) :
    peak (ss.foldr merge empty) = (ss.map peak).foldr max 0 := by
  induction ss with
  | nil => rfl
  | cons a ss ih => simp only [List.foldr_cons, List.map_cons, peak_merge, ih]

theorem global_sums (M : Rat) (_h : 0 < M) (ss : List State) :
    reduceAt M ss = (mass (ss.foldr merge empty)/M, moment (ss.foldr merge empty)/M) := by
  induction ss with
  | nil =>
    change ((0,0) : Rat × Rat) = (0/M,0/M)
    grind
  | cons a ss ih =>
    unfold reduceAt at *
    rw [List.foldr_cons, ih, List.foldr_cons, mass_merge, moment_merge]
    cases a <;> simp only [contribution, Prod.mk.injEq] <;> unfold mass moment <;> grind

theorem global_output (ss : List State) (h : ss.foldr merge empty ≠ empty) :
    let z := reduceAt (peak (ss.foldr merge empty)) ss
    0 < z.1 ∧ output (ss.foldr merge empty) = some (z.2/z.1) := by
  have hm : 0 < peak (ss.foldr merge empty) := by
    cases e : ss.foldr merge empty with
    | empty => contradiction
    | live _ _ _ hp _ => exact hp
  have hl := (mass_pos_iff _).mpr h
  have hz := ratioPos hl hm
  rw [global_sums _ hm, normalize h]
  dsimp only
  exact ⟨hz, by grind⟩

theorem peak_le_mass (xs : List Key) : peak (scan xs) ≤ mass (scan xs) := by
  induction xs with
  | nil => exact Rat.le_refl
  | cons x xs ih =>
    have hp : 0 ≤ peak (scan xs) := by
      cases scan xs with
      | empty => exact Rat.le_refl
      | live _ _ _ h _ => exact Rat.le_of_lt h
    rw [scan_cons, peak_merge, mass_merge, Rat.max_def]
    change (if x.w ≤ peak (scan xs) then peak (scan xs) else x.w) ≤ x.w*1 + mass (scan xs)
    have := x.pos
    grind

theorem live_sum_ge_one {xs : List Key} {m l o : Rat} {hm : 0 < m} {hl : 0 < l}
    (h : scan xs = live m l o hm hl) : 1 ≤ l := by
  have H := peak_le_mass xs
  rw [h] at H
  change m ≤ m*l at H
  by_cases t : l < 1
  · have := Rat.mul_pos hm (show 0 < 1-l by grind)
    grind
  · grind

end OnlineSoftmaxSplit
