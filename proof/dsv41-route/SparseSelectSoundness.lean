import Std

/-! Sparse selection, 59d2d65db. Extensional specification of the uint32
order statistic (src/sparse_select.zig:34-96,105-135,147-186). The second
sort denotes emission in source order. Counts assume representable int32
dimensions. No scheduling or histogram implementation assumptions proved. -/
namespace SparseSelect

abbrev Key := BitVec 32
-- src/metal_keys.zig:15-22. Input is the raw f32 encoding.
def key (u : Key) : Key :=
  if (u &&& 0x7fffffff) > 0x7f800000 then 0xffffffff
  else if (u &&& 0x7fffffff) == 0 then 0x80000000
  else if u.getLsbD 31 then ~~~u else u ||| 0x80000000

theorem negInf_min (u : Key) : key 0xff800000 ≤ key u := by
  unfold key
  bv_decide

theorem zero_tie : key 0 = key 0x80000000 := by decide
theorem nan_high : key 0xffc00001 > key 0x7f800000 := by decide

-- src/sparse_select.zig:219-226. Abstract the dot reduction by its bits.
def score (x : Nat → Key) (seen i : Nat) :=
  (key (if i < seen then x i else 0xff800000)).toNat

def ahead (f : Nat → Nat) (i j : Nat) : Bool :=
  decide (f i > f j ∨ (f i = f j ∧ i ≤ j))

def ranked (f : Nat → Nat) (n : Nat) := (List.range n).mergeSort (ahead f)
def raw (f : Nat → Nat) (n k : Nat) :=
  ((ranked f n).take k).mergeSort (fun a b => decide (a ≤ b))

variable {n k i j v : Nat} {f : Nat → Nat}

private theorem ranked_perm (f : Nat → Nat) (n : Nat) :
    (ranked f n).Perm (List.range n) := List.mergeSort_perm ..

private theorem raw_mem : i ∈ raw f n k ↔ i ∈ (ranked f n).take k :=
  (List.mergeSort_perm ..).mem_iff

theorem raw_bound (h : i ∈ raw f n k) : i < n :=
  List.mem_range.mp ((ranked_perm f n).mem_iff.mp (List.mem_of_mem_take (raw_mem.mp h)))

theorem raw_length (f : Nat → Nat) (n k : Nat) :
    (raw f n k).length = min n k := by
  simp [raw, ranked, Nat.min_comm]

theorem raw_distinct (f : Nat → Nat) (n k : Nat) : (raw f n k).Nodup := by
  apply (List.mergeSort_perm ..).nodup_iff.mpr
  exact ((ranked_perm f n).nodup_iff.mpr List.nodup_range).sublist (List.take_sublist ..)

theorem raw_ascending (f : Nat → Nat) (n k : Nat) :
    (raw f n k).Pairwise (· ≤ ·) := by
  unfold raw
  exact (List.pairwise_mergeSort (by simp; omega) (by simp; omega) _).imp
    (fun h => of_decide_eq_true h)

theorem raw_mono (h : k ≤ v) : raw f n k ⊆ raw f n v :=
  fun _ hi => raw_mem.mpr (List.take_subset_take_left _ h (raw_mem.mp hi))

theorem beats_omitted (hi : i ∈ raw f n k) (hj : j < n) (hn : j ∉ raw f n k) :
    f i > f j ∨ (f i = f j ∧ i ≤ j) := by
  have hp : (ranked f n).Pairwise (fun a b => ahead f a b = true) :=
    List.pairwise_mergeSort (by simp [ahead]; intros; omega) (by simp [ahead]; intros; omega) _
  have hm := (ranked_perm f n).mem_iff.mpr (List.mem_range.mpr hj)
  rw [← List.take_append_drop k (ranked f n)] at hp hm
  have hd := (List.mem_append.mp hm).resolve_left (fun h => hn (raw_mem.mpr h))
  exact of_decide_eq_true ((List.pairwise_append.mp hp).2.2 i (raw_mem.mp hi) j hd)

theorem tie_lower (hi : i ∈ raw f n k) (hj : j < i) (ht : f j = f i) :
    j ∈ raw f n k := by
  apply Classical.byContradiction
  intro hn
  have := beats_omitted hi (Nat.lt_trans hj (raw_bound hi)) hn
  omega

theorem all_tied (h : ∀ i j, f i = f j) (n k : Nat) :
    raw f n k = (List.range n).take k := by
  have a : ranked f n = List.range n := by
    apply List.mergeSort_of_pairwise
    exact List.pairwise_lt_range.imp (by intro i j hij; simp [ahead, h i j, Nat.le_of_lt hij])
  unfold raw
  rw [a]
  apply List.mergeSort_of_pairwise
  exact (List.pairwise_lt_range.sublist (List.take_sublist ..)).imp
    (fun h => decide_eq_true (Nat.le_of_lt h))

-- src/sparse_select.zig:166-173, dsv41_mla.zig:645-646,723-730,772-776.
def slots (x : Nat → Key) (n v k : Nat) : List Int :=
  (raw (score x v) n k).map (fun i => if i < v then Int.ofNat i else -1)
def valid (x : Nat → Key) (n v k : Nat) :=
  (raw (score x v) n k).filter (fun i => decide (i < v))

variable {x : Nat → Key}

theorem slot_valid : Int.ofNat i ∈ slots x n v k ↔ i ∈ valid x n v k := by
  simp [slots, valid]
  grind

theorem valid_distinct (x : Nat → Key) (n v k : Nat) :
    (valid x n v k).Nodup := List.Pairwise.filter _ (raw_distinct ..)

private theorem valid_mem : i ∈ valid x n v k ↔ i ∈ raw (score x v) n k ∧ i < v := by
  simp [valid]

private theorem future_implies_full (hi : i ∈ raw (score x v) n k) (hf : v ≤ i)
    (hj : j < v) : j ∈ raw (score x v) n k := by
  apply Classical.byContradiction
  intro hn
  have hb := raw_bound hi
  have hd := beats_omitted hi (j := j) (by omega) hn
  simp only [score, ite_eq_left hj, ite_eq_right (Nat.not_lt.mpr hf)] at hd
  have hm : (key 0xff800000).toNat ≤ (key (x j)).toNat := negInf_min _
  omega

theorem valid_count (x : Nat → Key) (k : Nat) (hv : v ≤ n) :
    (valid x n v k).length = min v k := by
  have h₁ := (valid_distinct x n v k).length_le_of_subset
    (l₂ := List.range v) (fun _ h => List.mem_range.mpr (valid_mem.mp h).2)
  rw [List.length_range] at h₁
  have h₂ := raw_length (score x v) n k
  by_cases ha : ∀ i ∈ raw (score x v) n k, i < v
  · have he : valid x n v k = raw (score x v) n k :=
      List.filter_eq_self.mpr (fun i h => decide_eq_true (ha i h))
    rw [he] at h₁ ⊢
    omega
  · simp only [Classical.not_forall, Nat.not_lt] at ha
    obtain ⟨i, hi, hf⟩ := ha
    have h₃ := List.nodup_range.length_le_of_subset (l₁ := List.range v)
      (l₂ := valid x n v k) (fun j hj => valid_mem.mpr
        ⟨future_implies_full hi hf (List.mem_range.mp hj), List.mem_range.mp hj⟩)
    rw [List.length_range] at h₃
    have h₄ : (valid x n v k).length ≤ (raw (score x v) n k).length :=
      List.length_filter_le ..
    omega

-- src/dsv41/dsv41_mla.zig:568-572,645-646. n is keys_end in tokens.
def picks (x : Nat → Key) (n q r k : Nat) := valid x (n/r) ((q+1)/r) k

variable {q r : Nat}

theorem compressed_count (hq : q < n) (x : Nat → Key) (r k : Nat) :
    (picks x n q r k).length = min ((q+1)/r) k :=
  valid_count x k (Nat.div_le_div_right hq)

theorem token_count (hq : q < n) (x : Nat → Key) (k : Nat) :
    (picks x n q 1 k).length = min (q+1) k := by
  simpa using compressed_count hq x 1 k

theorem causal (hq : q < n) (hi : i ∈ picks x n q r k) :
    i ≤ q ∧ q < n ∧ (i+1)*r ≤ q+1 := by
  have hv := (valid_mem.mp hi).2
  have := Nat.div_le_self (q+1) r
  exact ⟨by omega, hq, Nat.le_trans (Nat.mul_le_mul_right r hv) (Nat.div_mul_le_self ..)⟩

theorem skip_mask (hv : v ≤ n) (hk : k ≤ v) (x : Nat → Key) :
    valid x n v k = raw (score x v) n k := by
  have h := valid_count x k hv
  have hs : List.Sublist (valid x n v k) (raw (score x v) n k) := List.filter_sublist
  exact hs.eq_of_length (by rw [h, raw_length]; omega)

theorem full_scan (hn : n ≤ k) (f : Nat → Nat) : raw f n k = List.range n := by
  apply List.Perm.eq_of_pairwise (le := fun a b => a ≤ b)
    (by intros; omega) (raw_ascending ..) (List.pairwise_lt_range.imp Nat.le_of_lt)
  unfold raw
  rw [List.take_of_length_le (by simp [ranked, hn])]
  exact (List.mergeSort_perm ..).trans (ranked_perm ..)

-- src/dsv41/dsv41_mla.zig:590-599,630-640,1337-1340.
def band (q w i : Nat) := i ≤ q ∧ q < i + w

theorem band_iff (q w i : Nat) : band q w i ↔ q+1-w ≤ i ∧ i ≤ q := by
  unfold band
  omega

theorem tail_bounds {lo w : Nat} (h : i < (q+1)/r - lo)
    (hl : (q+1-w)/r - lo ≤ i) :
    (q+1-w)/r ≤ lo+i ∧ lo+i < (q+1)/r := by omega

theorem inherited_distinct (lo : Nat) (l : List Nat) (h : l.Nodup) :
    (l.filter (fun i => decide (lo ≤ i))).Nodup := List.Pairwise.filter _ h

theorem padding_example : slots (fun _ => 0) (4/2) ((0+1)/2) 512 = [-1,-1] := by
  unfold slots
  rw [full_scan (by decide)]
  rfl


-- src/sparse_select.zig:85-95,105-106,119-135. In the non-exact case
-- stop is one past the final equal key allowed by the tie quota.
def emit (f : Nat → Nat) (n cut stop : Nat) (exactCut : Bool) :=
  (List.range n).filter fun a =>
    if exactCut then decide (cut ≤ f a)
    else decide (cut < f a ∨ (cut = f a ∧ a < stop))

private theorem reverse_subset {a b : List Nat} (hd : b.Nodup)
    (hl : a.length ≤ b.length) (hs : b ⊆ a) : a ⊆ b := by
  intro e he
  apply Classical.byContradiction
  intro hn
  have hu := (List.nodup_cons.mpr ⟨hn,hd⟩).length_le_of_subset
    (l₂ := a) (by intro j hj; rcases List.mem_cons.mp hj with rfl | hj
                  · exact he
                  · exact hs hj)
  rw [List.length_cons] at hu
  omega

theorem emission_correct {cut stop : Nat} {exactCut : Bool}
    (hc : (emit f n cut stop exactCut).length = min n k) :
    i ∈ emit f n cut stop exactCut ↔ i ∈ raw f n k := by
  have hl := raw_length f n k
  have hd : (emit f n cut stop exactCut).Nodup := List.Pairwise.filter _ List.nodup_range
  have hs : raw f n k ⊆ emit f n cut stop exactCut := by
    intro a ha
    apply Classical.byContradiction
    intro hn
    have sub : emit f n cut stop exactCut ⊆ raw f n k := by
      intro b hb
      apply Classical.byContradiction
      intro he
      have hbound := raw_bound ha
      simp only [emit, List.mem_filter, List.mem_range] at hb hn
      have hbetter := beats_omitted ha hb.1 he
      cases exactCut <;> simp at hb hn <;> omega
    exact hn (reverse_subset hd (by omega) sub ha)
  exact ⟨fun h => reverse_subset (raw_distinct ..) (by omega) hs h, fun h => hs h⟩

theorem valid_mono (h : k ≤ j) : valid x n v k ⊆ valid x n v j := by
  intro a ha
  obtain ⟨hm, hv⟩ := valid_mem.mp ha
  exact valid_mem.mpr ⟨raw_mono h hm,hv⟩

theorem slot_width (x : Nat → Key) (n v k : Nat) :
    (slots x n v k).length = min n k := by rw [slots, List.length_map, raw_length]

theorem picks_distinct (x : Nat → Key) (n q r k : Nat) :
    (picks x n q r k).Nodup := valid_distinct ..

end SparseSelect
