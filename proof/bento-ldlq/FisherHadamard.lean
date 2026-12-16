/-
  Bento 59d2d65db. Exact butterfly numerators and squared denominators.
  Fisher fourth powers and centered logarithms avoid approximating roots.
-/
import Std
namespace FisherHadamard

-- src/encoder/quantize.zig:37-51,132-155,158-193,229-242.
-- A depth-k binary tree stores 2^k consecutive lanes, low half first.
abbrev T : Nat → Type
  | 0 => Rat
  | k+1 => T k × T k

def combine (f : Rat → Rat → Rat) : (k : Nat) → T k → T k → T k
  | 0, x, y => f x y
  | k+1, (a,b), (c,d) => (combine f k a c, combine f k b d)

def add := combine (· + ·)
def sub := combine (· - ·)

def scale (c : Rat) : (k : Nat) → T k → T k
  | 0, x => c*x
  | k+1, (a,b) => (scale c k a, scale c k b)

def inner : (k : Nat) → T k → T k → Rat
  | 0, a, b => a*b
  | k+1, (a,b), (c,d) => inner k a c + inner k b d

def fw : (k : Nat) → T k → T k
  | 0, x => x
  | k+1, (a,b) =>
    let u := fw k a
    let v := fw k b
    (add k u v, sub k u v)

theorem butterfly (k : Nat) (a b c d : T k) :
    inner k (add k a b) (add k c d) + inner k (sub k a b) (sub k c d) =
      2 * (inner k a c + inner k b d) := by
  induction k with
  | zero =>
    change ((a : Rat)+b)*(c+d) + (a-b)*(c-d) = 2*(a*c+b*d)
    grind
  | succ k ih =>
    obtain ⟨a₁,a₂⟩ := a
    obtain ⟨b₁,b₂⟩ := b
    obtain ⟨c₁,c₂⟩ := c
    obtain ⟨d₁,d₂⟩ := d
    have h := ih a₁ b₁ c₁ d₁
    have g := ih a₂ b₂ c₂ d₂
    simp only [add, sub, combine, inner] at *
    grind

theorem orthogonal (k : Nat) (x y : T k) :
    inner k (fw k x) (fw k y) = (2:Rat)^k * inner k x y := by
  induction k with
  | zero =>
    change (x : Rat)*y = (2:Rat)^0*(x*y)
    grind
  | succ k ih =>
    obtain ⟨a,b⟩ := x
    obtain ⟨c,d⟩ := y
    simp only [fw, inner, butterfly, ih, Rat.pow_succ]
    grind

theorem h128_isometry (x y : T 7) :
    inner 7 (fw 7 x) (fw 7 y) / 128 = inner 7 x y := by
  rw [orthogonal]
  grind

-- Bilinearity of the numerator, used to run the same transform twice.
private theorem mix (k : Nat) (a b c d : T k) :
    add k (add k a b) (add k c d) = add k (add k a c) (add k b d) ∧
    sub k (add k a b) (add k c d) = add k (sub k a c) (sub k b d) ∧
    add k (sub k a b) (sub k c d) = sub k (add k a c) (add k b d) ∧
    sub k (sub k a b) (sub k c d) = sub k (sub k a c) (sub k b d) := by
  induction k with
  | zero => simp only [add, sub, combine]; grind
  | succ k ih =>
    obtain ⟨a₁,a₂⟩ := a
    obtain ⟨b₁,b₂⟩ := b
    obtain ⟨c₁,c₂⟩ := c
    obtain ⟨d₁,d₂⟩ := d
    have h := ih a₁ b₁ c₁ d₁
    have g := ih a₂ b₂ c₂ d₂
    simp only [add, sub, combine] at *
    grind

theorem linear (k : Nat) (x y : T k) :
    fw k (add k x y) = add k (fw k x) (fw k y) ∧
    fw k (sub k x y) = sub k (fw k x) (fw k y) := by
  induction k with
  | zero => simp [fw]
  | succ k ih =>
    obtain ⟨a,b⟩ := x
    obtain ⟨c,d⟩ := y
    have h := ih a c
    have g := ih b d
    have m := mix k (fw k a) (fw k c) (fw k b) (fw k d)
    simp only [add, sub, combine, fw] at *
    grind

private theorem cancel (k : Nat) (x y : T k) (c : Rat) :
    add k (add k (scale c k x) (scale c k y)) (sub k (scale c k x) (scale c k y)) =
      scale (c*2) k x ∧
    sub k (add k (scale c k x) (scale c k y)) (sub k (scale c k x) (scale c k y)) =
      scale (c*2) k y := by
  induction k with
  | zero => simp only [add, sub, combine, scale]; grind
  | succ k ih =>
    obtain ⟨a,b⟩ := x
    obtain ⟨d,e⟩ := y
    have h := ih a d
    have g := ih b e
    simp only [add, sub, combine, scale] at *
    grind

theorem twice (k : Nat) (x : T k) : fw k (fw k x) = scale (2^k) k x := by
  induction k with
  | zero => simp only [fw, scale]; grind
  | succ k ih =>
    obtain ⟨a,b⟩ := x
    have h := linear k (fw k a) (fw k b)
    have g := cancel k a b (2^k)
    simp only [fw, h.1, h.2, ih, Rat.pow_succ, scale]
    rw [g.1, g.2]

-- quantize.zig:353-354,410-452,480-491,514-528. B denotes the form
-- after diagonal congruence. Two transforms on the vector and two on
-- the Hessian give denominator 128². No rational sqrt(128) is assumed.
def homogeneous₂ (B : T 7 → T 7 → Rat) :=
  ∀ (c : Rat) x y, B (scale c 7 x) (scale c 7 y) = c*c*B x y
def rotated (B : T 7 → T 7 → Rat) (x y : T 7) := B (fw 7 x) (fw 7 y) / 128

theorem h128_congruence (B : T 7 → T 7 → Rat) (h : homogeneous₂ B) (x y : T 7) :
    rotated B (fw 7 x) (fw 7 y) / 128 = B x y := by
  rw [rotated, twice, twice, h]
  grind

theorem diagonal_congruence (a b h x y : Rat) (ha : a ≠ 0) (hb : b ≠ 0) :
    (x/a) * (h*a*b) * (y/b) = x*h*y := by
  have := Rat.div_mul_cancel (a := x) ha
  have := Rat.div_mul_cancel (a := y) hb
  grind

-- fisher.zig:13,77-81,166-214. None represents a nonfinite lane.
def clean : Option Rat → Rat
  | none => 0
  | some x => if 0 < x then x else 0

def mass (xs : List (Option Rat)) := (xs.map clean).sum
def floorF (xs : List (Option Rat)) := (1/100 : Rat) * mass xs / xs.length
def energy (sq : Rat) (n : Nat) := max (sq / (n : Rat)) (1 / 10^30)
def fourth (c f total floor : Rat) :=
  if 0 < total then c / (f + floor) else c*c

theorem clean_nonneg (x : Option Rat) : 0 ≤ clean x := by
  cases x <;> simp only [clean] <;> grind

theorem clean_scale (x : Option Rat) (a : Rat) (ha : 0 < a) :
    clean (x.map (a * ·)) = a * clean x := by
  cases x with
  | none => simp [clean]
  | some x =>
    simp only [Option.map, clean]
    by_cases hx : 0 < x
    · have := Rat.mul_pos ha hx; grind
    · have := Rat.mul_le_mul_of_nonneg_left (show x ≤ 0 by grind) (show 0 ≤ a by grind)
      grind

theorem mass_scale (xs : List (Option Rat)) (a : Rat) (ha : 0 < a) :
    mass (xs.map (Option.map (a * ·))) = a * mass xs := by
  induction xs with
  | nil => simp [mass]
  | cons x xs ih =>
    simp only [mass, List.map_cons, List.sum_cons, clean_scale x a ha] at *
    rw [ih, Rat.mul_add]

theorem floor_scale (xs : List (Option Rat)) (a : Rat) (ha : 0 < a) :
    floorF (xs.map (Option.map (a * ·))) = a * floorF xs := by
  unfold floorF
  rw [mass_scale xs a ha, List.length_map, Rat.div_def, Rat.div_def]
  grind

theorem floor_positive (xs : List (Option Rat)) (hn : 0 < xs.length) (hm : 0 < mass xs) :
    0 < floorF xs := by
  rw [floorF, Rat.div_def]
  exact Rat.mul_pos (Rat.mul_pos (by grind) hm) (Rat.inv_pos.mpr (Rat.natCast_pos.mpr hn))

theorem rms_branch (c f floor : Rat) : fourth c f 0 floor = c*c := by
  simp [fourth]

theorem fourth_scale (c f m d a : Rat) (ha : 0 < a) (hm : 0 < m)
    (hf : 0 ≤ f) (hd : 0 < d) :
    a * fourth c (a*f) (a*m) (a*d) = fourth c f m d := by
  have p := Rat.mul_pos ha hm
  have q := Rat.mul_pos ha (show 0 < f+d by grind)
  simp only [fourth, p, hm, ite_true, ← Rat.mul_add]
  grind

-- log(v_j) = (log(c_j) - log(f_j + floor))/4 in the active branch.
-- Centering these logarithms is division by the geometric mean.
def center (xs : List Rat) (x : Rat) := x - xs.sum / (xs.length : Rat)

theorem log_shift_sum (xs : List Rat) (b : Rat) :
    (xs.map (· + b)).sum = xs.sum + (xs.length : Rat)*b := by
  induction xs with
  | nil => simp; grind
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, ih, Rat.natCast_add,
      show ((1 : Nat) : Rat) = 1 by rfl]
    grind

theorem center_shift (xs : List Rat) (x b : Rat) (hn : 0 < xs.length) :
    center (xs.map (· + b)) (x+b) = center xs x := by
  have p := Rat.natCast_pos.mpr hn
  rw [center, center, log_shift_sum, List.length_map]
  grind

theorem fisher_log_invariance (xs : List Rat) (lc lf la : Rat) (hn : 0 < xs.length) :
    center (xs.map (· + (-la/4))) ((lc-(lf+la))/4) = center xs ((lc-lf)/4) := by
  rw [show (lc-(lf+la))/4 = (lc-lf)/4 + (-la/4) by grind]
  exact center_shift _ _ _ hn

-- quantize.zig:410-423. The fallback test concerns magnitude before
-- the signed offset. A supplied positive scale can still cancel it.
def divisor (sign o : Rat) :=
  sign * (if -1/10^30 < o ∧ o < 1/10^30 then 1/10 else o) + 1/10^10

theorem divisor_cancellation : divisor (-1) (1/10^10) = 0 := by
  unfold divisor
  grind

end FisherHadamard
