/-
  ref-sushi 59d2d65db, src/sampler.zig:22-36,371-395,851-871,909-991,
  1470-1479,1621-1700,1720-1738,1803-1851.
  src/sampler_draw.zig:269-294,964-965,1126-1139,1268-1317.
  Finite values represented exactly as rationals, with explicit contracts
  for the two transcendental operations. No floating-point reassociation claim.
-/
import Std
namespace SamplerFilters

-- FloatMin(f32) is the smallest positive normal. The greedy comparison
-- uses the actual binary32 rounding of 0.01 (0x3c23d70a).
def tiny : Rat := 1 / 2^126
def greedyCut : Rat := 10737418 / 1073741824
def scale (t x : Rat) := if t < greedyCut ∨ t = 1 then x else x / t
def engineScale (t x : Rat) := x * t⁻¹

theorem zero_greedy (x : Rat) : scale 0 x = x := by
  exact ite_eq_left (.inl (by decide +kernel))
theorem scale_agrees (t x : Rat) (h : ¬ t < greedyCut) (n : t ≠ 1) :
    scale t x = engineScale t x := by simp [scale,h,n,engineScale,Rat.div_def]
theorem scale_order {t x y : Rat} (h : x ≤ y) : scale t x ≤ scale t y := by
  unfold scale
  split
  · exact h
  next e =>
    have pos : 0 < t := Rat.not_le.mp fun a =>
      e (.inl (Rat.not_le.mp fun b => (Rat.not_le.mpr (show 0 < greedyCut by decide +kernel))
        (Rat.le_trans b a)))
    rw [Rat.div_def, Rat.div_def]
    exact Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.inv_pos.mpr pos))

structure MathOps where
  exp : Rat → Rat
  log : Rat → Rat
  mass : ∀ d, 0 ≤ exp d
  unit : exp 0 = 1
  floorSign : ∀ p, 0 < p → p ≤ 1 → log p ≤ 0

structure Token where
  id : UInt32
  v : Rat
  deriving DecidableEq

-- Stable descending order on columns originally in ascending id order.
def before (a b : Token) := decide (b.v ≤ a.v)
def rank (xs : List Token) := xs.mergeSort before
def topK (k : UInt32) (xs : List Token) :=
  if 0 < k.toNat ∧ k.toNat < xs.length then xs.take k.toNat else xs

theorem rank_max {xs : List Token} {a : Token} {ys : List Token}
    (e : rank xs = a::ys) : a ∈ xs ∧ ∀ b ∈ xs, b.v ≤ a.v := by
  have o := List.pairwise_mergeSort (le := before)
    (by simp only [before,decide_eq_true_eq]; exact fun _ _ _ h g => Rat.le_trans g h)
    (by simp only [before,Bool.or_eq_true,decide_eq_true_eq]; exact fun a b => Rat.le_total) xs
  change List.Pairwise _ (rank xs) at o
  rw [e, List.pairwise_cons] at o
  constructor
  · apply (List.mem_mergeSort (le := before)).mp
    rw [← rank,e]; simp
  intro b hb
  have ht : b ∈ rank xs := List.mem_mergeSort.mpr hb
  rw [e] at ht
  rcases List.mem_cons.mp ht with rfl | h
  · exact Rat.le_refl
  · exact of_decide_eq_true (o.1 b h)

theorem topK_head (k : UInt32) (a : Token) (xs : List Token) :
    ∃ tail, topK k (a::xs) = a::tail := by
  unfold topK
  split
  next h =>
    obtain ⟨n,hn⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt h.1)
    rw [hn]; exact ⟨_,rfl⟩
  · exact ⟨_,rfl⟩


theorem topK_fusion (k : UInt32) (xs : List Token) :
    topK k (topK k xs) = topK k xs := by
  unfold topK
  split <;> simp_all
  omega

def cutoff (p : Rat) := if p ≤ tiny then tiny else p
theorem cutoff_positive (p : Rat) : 0 < cutoff p := by
  have h : 0 < tiny := by decide +kernel
  unfold cutoff
  split
  · exact h
  next e => exact Rat.not_le.mp fun a => e (Rat.le_trans a (Rat.le_of_lt h))

variable (op : MathOps)
def z (m : Rat) : List Token → Rat
  | [] => 0
  | a::xs => op.exp (a.v - m) + z m xs

theorem z_nonneg (m : Rat) (xs : List Token) : 0 ≤ z op m xs := by
  induction xs with
  | nil => exact Rat.le_refl
  | cons a xs ih => exact Rat.add_nonneg (op.mass _) ih

theorem z_positive (a : Token) (xs : List Token) : 0 < z op a.v (a::xs) := by
  rw [z, Rat.sub_self, op.unit]
  have e := (Rat.add_le_add_left (c := 1)).mpr (z_nonneg op a.v xs)
  rw [Rat.add_zero] at e
  exact Rat.not_le.mp fun h => (Rat.not_le.mpr (show (0:Rat) < 1 by decide +kernel)) (Rat.le_trans e h)

-- Host unnormalized exclusive scan. The normalized scatter uses above < cutoff.
def nucleus (m lim above : Rat) : List Token → List Token
  | [] => []
  | a::xs => if above < lim then
      a :: nucleus m lim (above + op.exp (a.v - m)) xs else []

def topP (m p : Rat) (xs : List Token) :=
  if p < 1 then nucleus op m (cutoff p * z op m xs) 0 xs else xs

def minP (m q : Rat) (xs : List Token) :=
  if 0 < q then xs.filter (fun a => decide (op.log q ≤ a.v - m)) else xs

theorem topP_head (a : Token) (xs : List Token) (p : Rat) :
    ∃ tail, topP op a.v p (a::xs) = a::tail := by
  unfold topP
  split
  · rw [nucleus, ite_eq_left (Rat.mul_pos (cutoff_positive p) (z_positive op a xs))]
    exact ⟨_, rfl⟩
  · exact ⟨_,rfl⟩

theorem minP_head (a : Token) (xs : List Token) {q : Rat} (h : q ≤ 1) :
    ∃ tail, minP op a.v q (a::xs) = a::tail := by
  unfold minP
  split
  next pos => simp [Rat.sub_self, op.floorSign q pos h]
  · exact ⟨_,rfl⟩

def pipeline (t : Rat) (k : UInt32) (p q : Rat) (xs : List Token) :=
  match rank xs with
  | [] => []
  | a::ys => if t < greedyCut then [a] else
      minP op a.v q (topP op a.v p (topK k (a::ys)))

-- xs is the eligible row after penalties, suppression and scale.
theorem survival (t : Rat) (k : UInt32) (p q : Rat) (xs : List Token)
    (ne : xs ≠ []) (valid : q ≤ 1) :
    ∃ a ys, a ∈ xs ∧ (∀ b ∈ xs, b.v ≤ a.v) ∧
      pipeline op t k p q xs = a::ys ∧ 0 < z op a.v (pipeline op t k p q xs) := by
  cases e : rank xs with
  | nil =>
    have perm : (rank xs).Perm xs := List.mergeSort_perm _ _
    rw [e] at perm
    exact False.elim (ne (List.Perm.nil_eq perm).symm)
  | cons a ys =>
    obtain ⟨ha,hm⟩ := rank_max e
    have keep : ∃ zs, pipeline op t k p q xs = a::zs := by
      simp only [pipeline,e]
      split
      · exact ⟨[],rfl⟩
      obtain ⟨u,hu⟩ := topK_head k a ys
      obtain ⟨v,hv⟩ := topP_head op a u p
      rw [hu,hv]
      exact minP_head op a v valid
    obtain ⟨zs,hz⟩ := keep
    exact ⟨a,zs,ha,hm,hz,by rw [hz]; exact z_positive op a zs⟩

theorem zero_draw (k : UInt32) (p q : Rat) (xs : List Token) :
    pipeline op 0 k p q xs = (rank xs).take 1 := by
  have h : 0 < greedyCut := by decide +kernel
  unfold pipeline
  cases rank xs <;> simp [h]

theorem above_one (m p : Rat) (h : 1 ≤ p) (xs : List Token) :
    topP op m p xs = xs := by simp [topP, Rat.not_lt.mpr h]

theorem below_zero (p : Rat) (h : p ≤ 0) : cutoff p = tiny := by
  exact ite_eq_left (Rat.le_trans h (by decide +kernel))

theorem exclusive_boundary (m threshold : Rat) (xs : List Token) :
    nucleus op m threshold threshold xs = [] := by
  cases xs <;> simp [nucleus, Rat.lt_irrefl]

theorem bad_min_singleton (a : Token) (q : Rat) (hq : 0 < q) (hl : 0 < op.log q) :
    minP op a.v q [a] = [] := by simp [minP,hq,Rat.sub_self,Rat.not_le.mpr hl]

-- No second top-k mask is needed before bounded normalization.
theorem fused (k : UInt32) (m p q : Rat) (xs : List Token) :
    minP op m q (topP op m p (topK k (topK k xs))) =
    minP op m q (topP op m p (topK k xs)) := by rw [topK_fusion]

-- src/sampler_draw.zig:67,1126-1139,1271-1274. IEEE-754 binary32
-- classification of the already multiplied value. Preserve signed zeros.
def clean (v : BitVec 32) :=
  if (v &&& 0x7fffffff) > 0x7f800000 then (0xff800000 : BitVec 32)
  else if v = 0x7f800000 then 0x7f7fffff else v

theorem clean_range (v : BitVec 32) :
    clean v = 0xff800000 ∨ (clean v &&& 0x7fffffff) < 0x7f800000 := by
  unfold clean; bv_decide
theorem clean_fixed (v : BitVec 32) : clean (clean v) = clean v := by
  unfold clean; bv_decide
theorem all_invalid : [0x7fc00000,0xff800000].map clean = [0xff800000,0xff800000] := by decide

-- src/seen_penalty.zig:4-18,21-29,60-76,93-161. Counts are lifted
-- from nonnegative i32, assuming no overflow. The id domain is u32.
def tally (v : Nat) (i : UInt32) (xs : List UInt32) :=
  if i.toNat < v then xs.count i else 0

theorem sync_append (v : Nat) (i : UInt32) (xs ys : List UInt32) :
    tally v i (xs ++ ys) = tally v i xs + tally v i ys := by
  unfold tally; split <;> simp

theorem stale_middle : tally 3 1 [0,1,0] = 1 ∧ tally 3 1 [0,2,0] = 0 := by decide

def repeatOn (r : Rat) := 0 < r ∧ r ≠ 1
instance (r : Rat) : Decidable (repeatOn r) := by unfold repeatOn; infer_instance

def scaledSeen (x r : Rat) := if 0 < x then x * r⁻¹ else x * r
def repeated (x r : Rat) (n : Nat) :=
  if n > 0 ∧ repeatOn r then scaledSeen x r else x
def penalize (x r p f : Rat) (n : Nat) :=
  repeated x r n - ((if n > 0 then p else 0) + (n : Rat) * f)

theorem unseen (x r p f : Rat) : penalize x r p f 0 = x := by
  simp [penalize,repeated,Rat.zero_mul,Rat.add_zero,Rat.sub_eq_add_neg,Rat.neg_zero]
theorem disabled (x r : Rat) (n : Nat) (h : r ≤ 0 ∨ r = 1) : repeated x r n = x := by
  have off : ¬repeatOn r := fun e => h.elim (Rat.not_le.mpr e.1) e.2
  simp [repeated,off]

theorem inv_antitone {r s : Rat} (hr : 0 < r) (hs : 0 < s) (h : r ≤ s) : s⁻¹ ≤ r⁻¹ := by
  have a := Rat.mul_le_mul_of_nonneg_left h (Rat.le_of_lt (Rat.inv_pos.mpr hr))
  rw [Rat.inv_mul_cancel r (Rat.ne_of_gt hr)] at a
  have b := Rat.mul_le_mul_of_nonneg_right a (Rat.le_of_lt (Rat.inv_pos.mpr hs))
  rw [Rat.one_mul,Rat.mul_assoc,Rat.mul_inv_cancel s (Rat.ne_of_gt hs),Rat.mul_one] at b
  exact b

theorem positive_branch {x r s : Rat} (hx : 0 < x) (hr : 0 < r) (hs : 0 < s)
    (h : r ≤ s) : scaledSeen x s ≤ scaledSeen x r := by
  simp only [scaledSeen,hx,↓reduceIte]
  exact Rat.mul_le_mul_of_nonneg_left (inv_antitone hr hs h) (Rat.le_of_lt hx)

theorem nonpositive_branch {x r s : Rat} (hx : x ≤ 0) (h : r ≤ s) :
    scaledSeen x s ≤ scaledSeen x r := by
  simp only [scaledSeen,Rat.not_lt.mpr hx,↓reduceIte]
  have g := Rat.neg_le_neg hx
  rw [Rat.neg_zero] at g
  have e := Rat.neg_le_neg (Rat.mul_le_mul_of_nonneg_left h g)
  rwa [Rat.neg_mul,Rat.neg_mul,Rat.neg_neg,Rat.neg_neg] at e

theorem repeat_sign {x r : Rat} (hr : 0 < r) :
    (0 < x → 0 < scaledSeen x r) ∧ (x ≤ 0 → scaledSeen x r ≤ 0) := by
  constructor
  · intro h; simp only [scaledSeen,h,↓reduceIte]
    exact Rat.mul_pos h (Rat.inv_pos.mpr hr)
  · intro h; simp only [scaledSeen,Rat.not_lt.mpr h,↓reduceIte]
    have e := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt hr)
    rwa [Rat.zero_mul] at e

theorem seen_eq {n : Nat} (hn : n > 0) (x r : Rat) (hr : 0 < r) :
    repeated x r n = scaledSeen x r := by
  by_cases e : r = 1
  · subst r
    have one : (1 : Rat)⁻¹ = 1 := by decide +kernel
    simp [repeated, repeatOn, scaledSeen, one, Rat.mul_one]
  · simp [repeated,repeatOn,hn,hr,e]

theorem repeat_antitone (x r s : Rat) (n : Nat) (hr : 0 < r) (hs : 0 < s)
    (h : r ≤ s) : repeated x s n ≤ repeated x r n := by
  cases n with
  | zero => simp [repeated]
  | succ n =>
    rw [seen_eq (Nat.succ_pos n) x s hs,seen_eq (Nat.succ_pos n) x r hr]
    by_cases e : 0 < x
    · exact positive_branch e hr hs h
    · exact nonpositive_branch (Rat.not_lt.mp e) h

theorem unit_repeat (x : Rat) (n : Nat) : repeated x 1 n = x := disabled _ _ _ (.inr rfl)
theorem suppress_repeat (x r : Rat) (n : Nat) (h : 1 ≤ r) : repeated x r n ≤ x := by
  have hr : 0 < r := Rat.not_le.mp fun e =>
    (Rat.not_le.mpr (show (0:Rat) < 1 by decide)) (Rat.le_trans h e)
  simpa only [unit_repeat] using repeat_antitone x 1 r n (by decide) hr h
theorem reward_repeat (x r : Rat) (n : Nat) (hr : 0 < r) (h : r ≤ 1) :
    x ≤ repeated x r n := by
  simpa only [unit_repeat] using repeat_antitone x r 1 n hr (by decide) h

theorem additive_antitone (x r p q f g : Rat) (n : Nat) (hp : p ≤ q) (hf : f ≤ g) :
    penalize x r q g n ≤ penalize x r p f n := by
  simp only [penalize,Rat.sub_eq_add_neg,Rat.add_le_add_left]
  apply Rat.neg_le_neg
  have a : (if n > 0 then p else 0) ≤ (if n > 0 then q else 0) := by
    split
    · exact hp
    · exact Rat.le_refl
  exact Rat.le_trans (Rat.add_le_add_right.mpr a)
    (Rat.add_le_add_left.mpr (Rat.mul_le_mul_of_nonneg_left hf Rat.natCast_nonneg))

theorem frequency_count (x r p f : Rat) (n m : Nat) (hn : 0 < n) (hm : 0 < m)
    (h : n ≤ m) (hf : 0 ≤ f) : penalize x r p f m ≤ penalize x r p f n := by
  simp only [penalize,repeated,hn,hm,↓reduceIte,Rat.sub_eq_add_neg,Rat.add_le_add_left]
  exact Rat.neg_le_neg (Rat.add_le_add_left.mpr
    (Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.mpr h) hf))

theorem signed_examples : penalize (-2) 2 0 0 1 = -4 ∧ penalize (-1) 1 (-2) 0 1 = 1 ∧
    penalize 1 1 0 1 2 = -1 := by decide +kernel

-- The f32 MLX path at sampler.zig:1752-1764,1820-1841 consumes
-- normalized masses. Its head test is independent of all later scan terms.
def scatter (p above : Rat) : List (Token × Rat) → List Token
  | [] => []
  | (a,w)::xs =>
    let rest := scatter p (above + w) xs
    if above < cutoff p then a::rest else rest

theorem scatter_head (p w : Rat) (a : Token) (xs : List (Token × Rat)) :
    scatter p 0 ((a,w)::xs) = a :: scatter p (0+w) xs := by
  rw [scatter]; simp [cutoff_positive]

theorem tie_one (a b : Token) (h : a.v = b.v) :
    topK 1 (rank [a,b]) = [a] := by
  have e : before a b = true := by simp [before,h]
  have s : rank [a,b] = [a,b] := by
    apply List.mergeSort_of_pairwise
    simp [e]
  rw [s]; rfl

-- An eligible row is formed by removing suppressed columns after applying
-- seen penalties (sampler.zig:861-871,909-914). Count inputs are in range.
structure Params where
  temp : Rat := 1
  k : UInt32 := 0
  p : Rat := 1
  q : Rat := 0
  rep : Rat := 1
  presence : Rat := 0
  freq : Rat := 0

def prepare (cfg : Params) (counts : UInt32 → Nat) (a : Token) : Token :=
  { a with v := scale cfg.temp (penalize a.v cfg.rep cfg.presence cfg.freq (counts a.id)) }

theorem prepared_support (cfg : Params) (counts : UInt32 → Nat) (eligible : List Token)
    (ne : eligible ≠ []) (valid : cfg.q ≤ 1) :
    let row := eligible.map (prepare cfg counts)
    let kept := pipeline op cfg.temp cfg.k cfg.p cfg.q row
    ∃ a ∈ eligible, prepare cfg counts a ∈ kept ∧
      (∀ b ∈ eligible, (prepare cfg counts b).v ≤ (prepare cfg counts a).v) ∧
      0 < z op (prepare cfg counts a).v kept := by
  obtain ⟨x,ys,hx,hm,hk,hz⟩ := survival op cfg.temp cfg.k cfg.p cfg.q
    (eligible.map (prepare cfg counts)) (by simpa) valid
  obtain ⟨a,ha,rfl⟩ := List.mem_map.mp hx
  exact ⟨a,ha,by rw [hk]; simp,fun b hb => hm _ (List.mem_map_of_mem hb),hz⟩

-- A singleton shortlist cannot be shortened by either later stage.
theorem k_one_draw (t p q : Rat) (xs : List Token) (h : q ≤ 1) :
    pipeline op t 1 p q xs = (rank xs).take 1 := by
  unfold pipeline
  cases rank xs with
  | nil => rfl
  | cons a ys =>
    have k : topK 1 (a::ys) = [a] := by cases ys <;> rfl
    have n : topP op a.v p [a] = [a] := by
      unfold topP
      split
      · rw [nucleus,ite_eq_left (Rat.mul_pos (cutoff_positive p) (z_positive op a [])),nucleus]
      · rfl
    simp only [k,n,List.take_succ_cons,List.take_zero]
    unfold minP
    by_cases pos : 0 < q
    · simp [pos,Rat.sub_self,op.floorSign q pos h]
    · simp [pos]

end SamplerFilters
