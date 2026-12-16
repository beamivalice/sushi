import Std

/-! 59d2d65db, src/moe_router.zig:339-387,413-416,443-480.
Finite scores are rational values at the reduction boundary. Sorting by the
max-then-lowest-ID order specifies successive rounds with winners removed.
Out-of-domain NaNs and infinities require a separate audit. -/
namespace MoeRouter

abbrev Scores := Nat → Rat
def before (s : Scores) (a b : Nat) : Bool :=
  decide (s a > s b ∨ (s a = s b ∧ a ≤ b))
def order (n : Nat) (s : Scores) := (List.range n).mergeSort (before s)
def top (n k : Nat) (s : Scores) := (order n s).take k

variable {n k i j : Nat} {s : Scores}

private theorem order_perm (n : Nat) (s : Scores) : (order n s).Perm (List.range n) :=
  List.mergeSort_perm ..

theorem top_length (n k : Nat) (s : Scores) : (top n k s).length = min k n := by
  simp [top, order]

theorem top_bound (h : i ∈ top n k s) : i < n :=
  List.mem_range.mp ((order_perm n s).mem_iff.mp (List.mem_of_mem_take h))

theorem top_distinct (n k : Nat) (s : Scores) : (top n k s).Nodup :=
  ((order_perm n s).nodup_iff.mpr List.nodup_range).sublist (List.take_sublist ..)

theorem better_selected (hi : i ∈ top n k s) (hj : j < n)
    (hb : s j > s i ∨ (s j = s i ∧ j < i)) : j ∈ top n k s := by
  apply Classical.byContradiction
  intro hn
  have hp : (order n s).Pairwise (fun a b => before s a b = true) :=
    List.pairwise_mergeSort (by simp [before]; grind) (by simp [before]; grind) _
  have hm := (order_perm n s).mem_iff.mpr (List.mem_range.mpr hj)
  rw [← List.take_append_drop k (order n s)] at hp hm
  have hd := (List.mem_append.mp hm).resolve_left hn
  have ht := (List.pairwise_append.mp hp).2.2 i hi j hd
  simp [before] at ht
  grind

-- src/moe_router.zig:704-717. Use the exact quotient as the shape parameter.
structure Shape where
  ng : Nat
  size : Nat
  keep : Nat
  k : Nat

def Shape.ne (c : Shape) := c.size * c.ng
def Shape.admits (c : Shape) : Prop :=
  1 < c.ng ∧ c.ng ≤ 32 ∧ 2 ≤ c.size ∧ 0 < c.keep ∧ c.keep ≤ c.ng ∧
  1 ≤ c.k ∧ c.k ≤ 32 ∧ c.k ≤ c.ne ∧ c.ne ≤ 2048

variable {c : Shape}

theorem group_width (h : c.admits) : c.ne / c.ng = c.size := by
  exact Nat.mul_div_cancel _ (by have := h.1; omega)

theorem mask_bit (h : c.admits) (hi : i < c.ne) : i / c.size < 32 := by
  have hs := h.2.2.1
  have hu := h.2.1
  have : i / c.size < c.ng := (Nat.div_lt_iff_lt_mul (by omega)).mpr
    (by rw [Nat.mul_comm]; exact hi)
  omega

-- src/moe_router.zig:454-459. Equal maxima occupy two distinct slots.
def corrected (mass bias : Scores) : Scores := fun e => mass e + bias e
def groupScore (c : Shape) (s : Scores) (g : Nat) : Rat :=
  let row := fun j => s (c.size * g + j)
  ((top c.size 2 row).map row).sum
def winners (c : Shape) (s : Scores) := top c.ng c.keep (groupScore c s)
def penalized (size : Nat) (gs : List Nat) (s : Scores) : Scores :=
  fun e => if e / size ∈ gs then s e else -10000
def route (c : Shape) (s : Scores) :=
  top c.ne c.k (penalized c.size (winners c s) s)

theorem group_count (h : c.admits) (s : Scores) : (winners c s).length = c.keep :=
  (top_length ..).trans (Nat.min_eq_left h.2.2.2.2.1)

theorem route_count (h : c.admits) (s : Scores) : (route c s).length = c.k :=
  (top_length ..).trans (Nat.min_eq_left h.2.2.2.2.2.2.2.1)

theorem route_distinct (c : Shape) (s : Scores) : (route c s).Nodup := top_distinct ..
theorem route_bound (hi : i ∈ route c s) : i < c.ne := top_bound hi

def block (w g : Nat) := (List.range w).map (fun j => w*g+j)

private theorem block_owner {w g : Nat} (hi : i ∈ block w g) : i/w = g := by
  obtain ⟨j,hj,rfl⟩ := List.mem_map.mp hi
  have h := List.mem_range.mp hj
  rw [Nat.mul_add_div (by omega), Nat.div_eq_of_lt h, Nat.add_zero]

private theorem pool_distinct {gs : List Nat} (h : gs.Nodup) (w : Nat) :
    (gs.flatMap (block w)).Nodup := by
  apply List.pairwise_flatMap.mpr
  constructor
  · intro g _
    apply List.pairwise_map.mpr
    exact List.pairwise_lt_range.imp (by intros; omega)
  · exact List.Pairwise.imp (fun hne x hx y hy he =>
      hne ((block_owner hx).symm.trans (he.symm ▸ block_owner hy))) h

private theorem pool_length (gs : List Nat) (w : Nat) :
    (gs.flatMap (block w)).length = gs.length*w := by
  induction gs with
  | nil => simp
  | cons g gs ih => simp [ih, block, Nat.succ_mul, Nat.add_comm]

-- A losing selection forces every retained expert into the same top-k.
theorem route_winner (h : c.admits) (cap : c.k ≤ c.keep*c.size)
    (sep : ∀ e < c.ne, e/c.size ∈ winners c s → -10000 < s e)
    (hi : i ∈ route c s) : i/c.size ∈ winners c s := by
  apply Classical.byContradiction
  intro hn
  let pool := (winners c s).flatMap (block c.size)
  have own : ∀ e ∈ pool, e/c.size ∈ winners c s ∧ e < c.ne := by
    intro e he
    obtain ⟨g,hg,hb⟩ := List.mem_flatMap.mp he
    have ho := block_owner hb
    rw [ho]
    refine ⟨hg, ?_⟩
    have hs := h.2.2.1
    rw [Shape.ne, Nat.mul_comm]
    exact (Nat.div_lt_iff_lt_mul (by omega)).mp (by rw [ho]; exact top_bound hg)
  have hd : (i :: pool).Nodup := List.nodup_cons.mpr
    ⟨fun he => hn (own i he).1, pool_distinct (top_distinct ..) _⟩
  have sub : i :: pool ⊆ route c s := by
    intro e he
    rcases List.mem_cons.mp he with he | he
    · exact he ▸ hi
    obtain ⟨hw,he'⟩ := own e he
    exact better_selected hi he' (.inl (by simp [penalized, hw, hn, sep e he' hw]))
  have hc := hd.length_le_of_subset sub
  unfold pool at hc
  rw [List.length_cons, pool_length, group_count h, route_count h] at hc
  omega

theorem tie_order (n : Nat) (a : Rat) : order n (fun _ => a) = List.range n := by
  apply List.mergeSort_of_pairwise
  exact List.pairwise_lt_range.imp (by intro i j h; simp [before, Nat.le_of_lt h])

theorem capacity_hazard : (Shape.mk 2 2 1 3).admits ∧
    route ⟨2,2,1,3⟩ (fun _ => 1/2) = [0,1,2] := by
  refine ⟨by unfold Shape.admits Shape.ne; decide, ?_⟩
  have hw : winners ⟨2,2,1,3⟩ (fun _ => 1/2) = [0] := by
    unfold winners top groupScore
    rw [tie_order]
    rfl
  unfold route top
  rw [hw]
  have ho : order 4 (penalized 2 [0] (fun _ => 1/2)) = List.range 4 := by
    apply List.mergeSort_of_pairwise
    change List.Pairwise _ [0,1,2,3]
    simp only [List.pairwise_cons, List.mem_cons, List.not_mem_nil]
    simp [before, penalized]
    all_goals grind
  change (order 4 _).take 3 = _
  rw [ho]
  rfl

-- All logits zero, bias -10001.5. Winning group 0 loses even with k=1.
theorem penalty_hazard : 2 ∈ route ⟨2,2,1,1⟩ (fun _ => -10001) := by
  have hw : winners ⟨2,2,1,1⟩ (fun _ => -10001) = [0] := by
    unfold winners top groupScore
    rw [tie_order]
    rfl
  unfold route
  rw [hw]
  let f := penalized 2 [0] (fun _ => -10001)
  have hl : (top 4 1 f).length = 1 := top_length ..
  obtain ⟨i,hi⟩ : ∃ i, i ∈ top 4 1 f := by
    cases he : top 4 1 f with
    | nil => simp [he] at hl
    | cons a l => exact ⟨a, by simp⟩
  have hb := top_bound hi
  by_cases h : i = 2
  · subst i; exact hi
  apply better_selected hi (by decide)
  have : i = 0 ∨ i = 1 ∨ i = 3 := by omega
  rcases this with rfl | rfl | rfl <;> decide

-- src/moe_router.zig:413-416,522-545. expAbs denotes exp(abs(logit)).
def sigmoid (negative : Bool) (expAbs : Rat) : Rat :=
  let y := 1 / (1 + expAbs)
  if negative then y else 1-y

theorem sigmoid_range (b : Bool) {a : Rat} (h : 0 ≤ a) :
    0 ≤ sigmoid b a ∧ sigmoid b a ≤ 1 := by
  have hp : 0 < 1+a := by grind
  have hn := Rat.le_of_lt (Rat.inv_pos.mpr hp)
  have hu := Rat.mul_le_mul_of_nonneg_right (a := 1) (b := 1+a) (by grind) hn
  rw [Rat.one_mul, Rat.mul_inv_cancel _ (Rat.ne_of_gt hp)] at hu
  unfold sigmoid
  rw [Rat.div_def, Rat.one_mul]
  split <;> grind

-- Exact value of the binary32 literal 1e-20f (0x1e3ce508).
def eps : Rat := 12379400 / (2^90)
def divisor (norm : Bool) (k : Nat) (total : Rat) :=
  if norm && k > 1 then total + eps else 1

-- Same post-selection branch for sqrt-softplus in src/dsv41/dsv41_moe.zig:243,303-308
-- and src/dsv41/dsv41_kernels.zig:363-368,426-433. No bias in the numerator.
def weight (mass den scale : Rat) := mass / den * scale

private theorem eps_positive : 0 < eps := by unfold eps; grind

theorem divisor_safe (norm : Bool) (k : Nat) {t : Rat} (ht : 0 ≤ t) :
    0 < divisor norm k t := by
  have := eps_positive
  unfold divisor
  split <;> grind

theorem weight_safe {m d a : Rat} (hm : 0 ≤ m) (hd : 0 < d) (ha : 0 ≤ a) :
    0 ≤ weight m d a := by
  have hn := Rat.mul_nonneg (Rat.mul_nonneg hm (Rat.le_of_lt (Rat.inv_pos.mpr hd))) ha
  rw [weight, Rat.div_def]
  exact hn

theorem weight_bounds {m d a : Rat} (hm : 0 ≤ m) (hd : 0 < d) (ha : 0 ≤ a)
    (h : m ≤ d) : 0 ≤ weight m d a ∧ weight m d a ≤ a := by
  refine ⟨weight_safe hm hd ha, ?_⟩
  have hu := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.inv_pos.mpr hd))
  rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt hd)] at hu
  rw [weight, Rat.div_def]
  simpa only [Rat.one_mul] using Rat.mul_le_mul_of_nonneg_right hu ha

theorem zero_mass (norm : Bool) (k : Nat) (a : Rat) :
    weight 0 (divisor norm k 0) a = 0 := by simp [weight, Rat.div_def, Rat.zero_mul]

theorem singleton_bypass (norm : Bool) (t : Rat) : divisor norm 1 t = 1 := by
  simp [divisor]

-- src/moe_router.zig:160-174,202-206,264-268. Rounded exp probabilities
-- and their rounded sum are separate boundaries. No epsilon on either divide.
def probability (round : Rat → Rat) (expShift psum : Rat) :=
  round (expShift * (1 / psum))

def roundedSum (rnd : Rat → Rat) (l : List Rat) (init : Rat) :=
  l.foldl (fun t m => rnd (m+t)) init

theorem softmax_max_positive {p : Rat} (hp : 0 < p) {rnd : Rat → Rat}
    (hr : ∀ t, 0 < t → t ≤ 1 → 0 < rnd t) (h1 : 1 ≤ p) :
    0 < probability rnd 1 p := by
  have hu := Rat.mul_le_mul_of_nonneg_right h1 (Rat.le_of_lt (Rat.inv_pos.mpr hp))
  rw [Rat.one_mul, Rat.mul_inv_cancel _ (Rat.ne_of_gt hp)] at hu
  simp only [probability, Rat.one_mul, Rat.div_def]
  exact hr _ (Rat.inv_pos.mpr hp) hu

private theorem rounded_positive (rnd : Rat → Rat) (hr : ∀ t, 0 < t → 0 < rnd t)
    (l : List Rat) (init : Rat) (hi : 0 < init) (hn : ∀ m ∈ l, 0 ≤ m) :
    0 < roundedSum rnd l init := by
  induction l generalizing init with
  | nil => exact hi
  | cons m l ih =>
    simp only [List.forall_mem_cons] at hn
    exact ih _ (hr (m+init) (by grind)) hn.2

theorem softmax_denominator (rnd : Rat → Rat) (hr : ∀ t, 0 < t → 0 < rnd t)
    (l : List Rat) {m : Rat} (hm : 0 < m) (hn : ∀ x ∈ l, 0 ≤ x) :
    0 < rnd (roundedSum rnd (m::l) 0) :=
  hr _ (rounded_positive rnd hr l _ (hr (m+0) (by grind)) hn)

theorem negative_scale : weight 1 1 (-1) < 0 := by unfold weight; grind

theorem normalized_sum (l : List Rat) (d a : Rat) :
    (l.map (fun m => weight m d a)).sum = weight l.sum d a := by
  induction l with
  | nil => simp [weight, Rat.div_def, Rat.zero_mul]
  | cons m l ih =>
    rw [List.map_cons, List.sum_cons, ih, List.sum_cons]
    simp only [weight, Rat.div_def, Rat.add_mul]

theorem softmax_unit (l : List Rat) (h : 0 < l.sum) :
    (l.map (fun m => weight m l.sum 1)).sum = 1 := by
  rw [normalized_sum, weight, Rat.div_def, Rat.mul_inv_cancel _ (Rat.ne_of_gt h), Rat.mul_one]


-- Post-selection on the actual list of ids, with an exact sum.
def routedWeights (ids : List Nat) (mass : Scores) (norm : Bool) (scale : Rat) :=
  let ms := ids.map mass
  ms.map (fun m => weight m (divisor norm ids.length ms.sum) scale)

private theorem mass_sum (ms : List Rat) (hn : ∀ m ∈ ms, 0 ≤ m) :
    0 ≤ ms.sum ∧ ∀ m ∈ ms, m ≤ ms.sum := by
  induction ms with
  | nil => simp
  | cons x xs ih =>
    simp only [List.forall_mem_cons] at hn
    obtain ⟨hs,hb⟩ := ih hn.2
    rw [List.sum_cons, List.forall_mem_cons]
    grind

theorem sigmoid_route_bounds (c : Shape) (bias expAbs : Scores) (neg : Nat → Bool)
    (he : ∀ e < c.ne, 0 ≤ expAbs e) (norm : Bool) {scale : Rat} (ha : 0 ≤ scale) :
    let mass := fun e => sigmoid (neg e) (expAbs e)
    let ids := route c (corrected mass bias)
    ∀ z ∈ routedWeights ids mass norm scale, 0 ≤ z ∧ z ≤ scale := by
  intro mass ids z hz
  have hm : ∀ m ∈ ids.map mass, 0 ≤ m ∧ m ≤ 1 := by
    intro m h
    obtain ⟨e,hi,rfl⟩ := List.mem_map.mp h
    exact sigmoid_range _ (he e (route_bound hi))
  obtain ⟨ht,hu⟩ := mass_sum _ (fun m h => (hm m h).1)
  obtain ⟨m,h,rfl⟩ := List.mem_map.mp hz
  apply weight_bounds (hm m h).1 (divisor_safe _ _ ht) ha
  have := hu m h
  have := eps_positive
  have := (hm m h).2
  unfold divisor
  split <;> grind

-- DSv4.1's distinct ungrouped path, src/dsv41/dsv41_kernels.zig:361-368.
-- Functions represent the elementary operations at their call sites.
def dsMass (exp log sqrt : Rat → Rat) (z : Rat) :=
  let y := exp (-(max z (-z)))
  let yp := 1+y
  let lp := if yp = 1 then y else y*(log yp/(yp-1))
  sqrt (max z 0 + lp)

def dsRoute (n k : Nat) (mass bias : Scores) (norm : Bool) (scale : Rat) :=
  let ids := top n k (corrected mass bias)
  (ids, routedWeights ids mass norm scale)

theorem ds_geometry (hk : k ≤ n) (mass bias : Scores) (norm : Bool) (scale : Rat) :
    let r := dsRoute n k mass bias norm scale
    r.1.Nodup ∧ (∀ e ∈ r.1, e < n) ∧ r.2.length = k := by
  refine ⟨top_distinct .., fun _ h => top_bound h, ?_⟩
  simp [dsRoute, routedWeights, top_length, Nat.min_eq_left hk]

end MoeRouter
