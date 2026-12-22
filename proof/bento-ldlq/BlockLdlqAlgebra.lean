/-
  Bento 59d2d65db. src/encoder/quantize.zig:692-718,742-799,1005-1055.
  One output column at a time, written as a row vector for right multiplication.
  Exact arithmetic. Tile reconstruction is an arbitrary Q (encode.zig:324-337).
-/
import Std
namespace BlockLdlqAlgebra
abbrev V := Nat → Rat
abbrev M := Nat → V

def sum (s : List Nat) (f : V) := (s.map f).sum

private theorem sum_add (s : List Nat) (f g : V) :
    sum s (fun i => f i + g i) = sum s f + sum s g := by
  induction s with
  | nil => simp [sum]; grind
  | cons i s ih =>
    simp only [sum, List.map_cons, List.sum_cons] at *
    grind

private theorem sum_scale (s : List Nat) (a : Rat) (f : V) :
    sum s (fun i => a * f i) = a * sum s f := by
  induction s with
  | nil => simp [sum]
  | cons i s ih =>
    simp only [sum, List.map_cons, List.sum_cons] at *
    grind

private theorem swap (s t : List Nat) (f : M) :
    sum s (fun i => sum t (f i)) = sum t (fun j => sum s (fun i => f i j)) := by
  induction s with
  | nil =>
    induction t with
    | nil => rfl
    | cons j t ih =>
      simp only [sum, List.map_nil, List.sum_nil, List.map_cons, List.sum_cons] at *
      grind
  | cons i s ih =>
    change sum t (f i) + sum s (fun k => sum t (f k)) =
      sum t (fun j => f i j + sum s (fun k => f k j))
    rw [ih, sum_add]

def dot (s : List Nat) (x y : V) := sum s fun i => x i * y i
def act (s : List Nat) (A : M) (x : V) : V := fun i => dot s (A i) x
def tr (A : M) : M := fun i j => A j i
def mul (s : List Nat) (A B : M) : M := fun i j => dot s (A i) (tr B j)
def plus (x y : V) : V := fun i => x i + y i
def err (w q : V) : V := fun i => w i - q i

theorem dot_symm (s : List Nat) (x y : V) : dot s x y = dot s y x := by
  simp only [dot, Rat.mul_comm (x _) (y _)]

theorem adjoint (s : List Nat) (A : M) (x y : V) :
    dot s x (act s A y) = dot s (act s (tr A) x) y := by
  unfold act dot tr
  simp only [← sum_scale]
  rw [swap]
  apply congrArg (sum s)
  funext j
  rw [Rat.mul_comm _ (y j), ← sum_scale]
  apply congrArg (sum s)
  funext i
  grind

theorem action_mul (s : List Nat) (A B : M) (x : V) :
    act s (mul s A B) x = act s A (act s B x) := by
  funext i
  change dot s (fun j => dot s (A i) (tr B j)) x = dot s (A i) (act s B x)
  rw [adjoint]
  simp only [dot_symm s (A i)]
  rfl

-- quantize.zig:692-700,789-799. C10 times the inverse diagonal block.
theorem block_division (C10 inv C00 : M) (x : V)
    (hinv : ∀ v, act (List.range 16) inv (act (List.range 16) C00 v) = v) :
    act (List.range 16) (mul (List.range 16) C10 inv)
      (act (List.range 16) C00 x) = act (List.range 16) C10 x := by
  rw [action_mul, hinv]

def unitLower (s : List Nat) (L : M) (x : V) := plus x (act s L x)
def unitUpper (s : List Nat) (L : M) (x : V) := plus x (act s (tr L) x)
def strictBlocks (L : M) := ∀ m r, m/16 ≤ r/16 → L m r = 0

-- External prod and the current chunk are disjoint lists of later rows.
def feed (later : List Nat) (L : M) (w q : V) (r : Nat) :=
  sum later fun m => (w m - q m) * L m r

theorem merge_feedback (outer inner : List Nat) (L : M) (w q : V) (r : Nat) :
    feed outer L w q r + feed inner L w q r = feed (outer ++ inner) L w q r := by
  simp [feed, sum, List.sum_append]

theorem later_only (s : List Nat) (L : M) (hl : strictBlocks L) (w q : V) (r : Nat) :
    feed (s.filter fun m => r/16 < m/16) L w q r = feed s L w q r := by
  induction s with
  | nil => rfl
  | cons i s ih =>
    by_cases h : r/16 < i/16
    · simp [h, feed, sum] at *
      rw [ih]
    · simp [h, feed, sum, hl i r (by omega), Rat.zero_add] at *
      exact ih

theorem compensation (s : List Nat) (L : M) (hl : strictBlocks L) (w q : V) (r : Nat) :
    w r + feed (s.filter fun m => r/16 < m/16) L w q r - q r =
      unitUpper s L (err w q) r := by
  rw [later_only s L hl]
  simp only [unitUpper, plus, act, tr, dot, feed, err, Rat.mul_comm (L _ r)]
  grind

theorem unit_adjoint (s : List Nat) (L : M) (x y : V) :
    dot s x (unitLower s L y) = dot s (unitUpper s L x) y := by
  have e := adjoint s L x y
  simp only [unitLower, unitUpper, plus, dot, Rat.mul_add, Rat.add_mul, sum_add] at *
  rw [e]

-- The factor contract H = (I+L) D (I+L)ᵀ. No diagonal assumption on D
-- needed for these identities. D in the encoder has 16 by 16 blocks.
def factor (s : List Nat) (H L D : M) :=
  ∀ x, act s H x = unitLower s L (act s D (unitUpper s L x))

-- B collects the diagonal blocks of C. The two action hypotheses
-- express C = (I+L)B in the forward and transposed orientations.
theorem factor_from_cholesky (s : List Nat) (C B L : M)
    (forward : ∀ x, act s C x = unitLower s L (act s B x))
    (backward : ∀ x, act s (tr C) x = act s (tr B) (unitUpper s L x)) :
    factor s (mul s C (tr C)) L (mul s B (tr B)) := by
  intro x
  rw [action_mul, action_mul, forward, backward]

theorem bilinear_transport (s : List Nat) (H L D : M) (hf : factor s H L D) (x y : V) :
    dot s x (act s H y) = dot s (unitUpper s L x) (act s D (unitUpper s L y)) := by
  rw [hf, unit_adjoint]

theorem loss_transport (s : List Nat) (H L D : M) (hf : factor s H L D) (e : V) :
    dot s e (act s H e) = dot s (unitUpper s L e) (act s D (unitUpper s L e)) :=
  bilinear_transport s H L D hf e e

def derivative (s : List Nat) (H : M) (e v : V) :=
  dot s v (act s H e) + dot s e (act s H v)

theorem gradient_transport (s : List Nat) (H L D : M) (hf : factor s H L D) (e v : V) :
    derivative s H e v = derivative s D (unitUpper s L e) (unitUpper s L v) := by
  unfold derivative
  rw [bilinear_transport s H L D hf, bilinear_transport s H L D hf]

theorem quadratic_expansion (s : List Nat) (H : M) (e v : V) :
    dot s (plus e v) (act s H (plus e v)) =
      dot s e (act s H e) + derivative s H e v + dot s v (act s H v) := by
  simp only [derivative, plus, act, dot, Rat.mul_add, Rat.add_mul, sum_add]
  grind

-- Diagonal output Fisher. E j is the residual in public output channel j.
def loss (s t : List Nat) (F : V) (H E : M) :=
  sum t fun j => F j * dot s (E j) (act s H (E j))

theorem fisher_scale (s t : List Nat) (F : V) (H E : M) (c : Rat) :
    loss s t (fun j => c * F j) H E = c * loss s t F H E := by
  simp only [loss, Rat.mul_assoc, sum_scale]

theorem hessian_scale (s t : List Nat) (F : V) (H E : M) (c : Rat) :
    loss s t F (fun i k => c * H i k) E = c * loss s t F H E := by
  have e (a b : Rat) : a * (c * b) = c * (a * b) := by grind
  simp only [loss, act, dot, Rat.mul_assoc, sum_scale, e]

theorem ranking (a b c : Rat) (hc : 0 < c) : c*a ≤ c*b ↔ a ≤ b := by
  constructor
  · intro h
    by_cases p : a ≤ b
    · exact p
    · have := Rat.mul_lt_mul_of_pos_left (show b < a by grind) hc
      grind
  · intro h; exact Rat.mul_le_mul_of_nonneg_left h (by grind)

theorem fisher_minimizers (s t : List Nat) (F : V) (H E : M) (c : Rat)
    (hc : 0 < c) (allowed : M → Prop) :
    (∀ B, allowed B → loss s t (fun j => c*F j) H E ≤ loss s t (fun j => c*F j) H B) ↔
    (∀ B, allowed B → loss s t F H E ≤ loss s t F H B) := by
  simp only [fisher_scale, ranking _ _ _ hc]

theorem hessian_minimizers (s t : List Nat) (F : V) (H E : M) (c : Rat)
    (hc : 0 < c) (allowed : M → Prop) :
    (∀ B, allowed B → loss s t F (fun i k => c*H i k) E ≤ loss s t F (fun i k => c*H i k) B) ↔
    (∀ B, allowed B → loss s t F H E ≤ loss s t F H B) := by
  simp only [hessian_scale, ranking _ _ _ hc]

theorem relative_loss (s t : List Nat) (F : V) (H E W : M) (c : Rat)
    (hc : 0 < c) (hw : 0 < loss s t F H W) :
    loss s t (fun j => c*F j) H E / loss s t (fun j => c*F j) H W =
      loss s t F H E / loss s t F H W ∧
    loss s t F (fun i k => c*H i k) E / loss s t F (fun i k => c*H i k) W =
      loss s t F H E / loss s t F H W := by
  simp only [fisher_scale, hessian_scale, and_self]
  have := Rat.mul_pos hc hw
  grind

theorem raw_counterexample :
    loss [0] [0] (fun _ => 2) (fun _ _ => 1) (fun _ _ => 1) = 2 ∧
    loss [0] [0] (fun _ => 1) (fun _ _ => 1) (fun _ _ => 1) = 1 := by
  simp [loss, act, dot, sum, Rat.add_zero]

-- gptq.zig:364-367,371-393 uses an upper inverse and subtraction.
theorem gptq_cancel (w q u : Rat) (hu : u ≠ 0) :
    w - ((w-q)/u)*u = q := by rw [Rat.div_mul_cancel hu]; grind

-- quantize.zig:18-20,355-358,1012-1045,1053. Also HAD_DIM in
-- src/trellis/expert_trellis.zig:4-7 and gptq.zig:10.
theorem aligned16 (n : Nat) (h : n%128 = 0) : n%16 = 0 := by omega

theorem cover16 (n i : Nat) (h : n%16 = 0) (hi : i < n) :
    i/16 < n/16 ∧ i%16 < 16 ∧ i/16*16 + i%16 = i := by omega

theorem cover128 (n i : Nat) (h : n%128 = 0) (hi : i < n) :
    i/128 < n/128 ∧ i%128 < 128 ∧ i/128*128 + i%128 = i := by omega

theorem unique16 (a b i j : Nat) (hi : i < 16) (hj : j < 16)
    (h : a*16+i = b*16+j) : a=b ∧ i=j := by omega

theorem unique128 (a b i j : Nat) (hi : i < 128) (hj : j < 128)
    (h : a*128+i = b*128+j) : a=b ∧ i=j := by omega

theorem backward_chunk (j : Nat) (hj : 0 < j) (ha : j%16 = 0) :
    j-128 < j ∧ (j-128)%16 = 0 ∧ (j-(j-128))%16 = 0 ∧ j-(j-128) ≤ 128 := by omega

theorem full_feedback (bj : Nat) (hb : 0 < bj) (ha : bj%16 = 0) :
    bj-(bj-16) = 16 ∧ bj-16 < bj ∧ (bj-16)%16 = 0 := by omega

theorem feedback_partition (r m : Nat) :
    r/16 < m/16 ↔ (r/128 < m/128 ∨ (r/128 = m/128 ∧ r/16 < m/16)) := by omega

theorem partial_tile_hazard : 17/16*16 < (17 : Nat) ∧ 17-16 < (16 : Nat) := by decide

end BlockLdlqAlgebra
