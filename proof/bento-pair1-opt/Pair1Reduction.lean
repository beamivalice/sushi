import Std

/- PAIR1 at 4523e88db. Natural scores may be order keys for nonnegative
   finite floats. No assumption that machine addition is associative. -/
namespace Pair1

def k (n j : Nat) := (j+1)*n/8 - j*n/8
def slots (w n : Nat) := 2^(w - n/8)
def fits (rows tiles w n : Nat) := rows * tiles * slots w n * 2 ≤ 32768
instance (r t w n : Nat) : Decidable (fits r t w n) := by unfold fits; infer_instance

theorem step_range (n j : Nat) :
    n/8 ≤ k n j ∧ k n j ≤ n/8 + 1 ∧ k n 0 = n/8 := by
  simp only [k, Nat.add_mul, Nat.one_mul, Nat.zero_mul]
  omega

theorem geometry : ∀ i : Fin 21, let n := 24 + 2*i.val
    (slots 16 n ≤ 512 ↔ 56 ≤ n) ∧
    (fits 2 4 16 n ↔ 40 ≤ n) ∧ (fits 2 2 16 n ↔ 32 ≤ n) ∧
    fits 2 1 16 n ∧ (fits 1 4 16 n ↔ 32 ≤ n) ∧ fits 1 2 16 n ∧
    (fits 2 4 18 n ↔ 56 ≤ n) ∧ (fits 2 2 18 n ↔ 48 ≤ n) ∧
    (fits 2 1 18 n ↔ 40 ≤ n) ∧ (slots 18 n > 512) := by decide

theorem phase_geometry : ∀ i : Fin 7, ∀ j : Fin 8,
    let n := 24 + 4*i.val
    let c := k n j.val
    let d := k n ((j.val+1)%8)
    3 ≤ c ∧ c ≤ 6 ∧ c+d ≤ 12 ∧
    2^(16-d) * 2^d = 65536 ∧ 2^(18-d) * 2^d = 262144 ∧
    2^(16-c-d) * 2^c = 2^(16-d) ∧
    2^(18-c-d) * 2^c = 2^(18-d) := by decide

-- C = 2^kc, A = 2^kn, B = 2^(W-kc-kn). Each b is a complete A by C block.
def word (B C a b u : Nat) := a*(B*C) + (b*C+u)

theorem predecessor {B C a b u : Nat} (hu : u < C) :
    word B C a b u / C = a*B+b := by
  unfold word
  rw [← Nat.mul_assoc, ← Nat.add_assoc, ← Nat.add_mul, Nat.mul_comm _ C,
      Nat.mul_add_div (by omega : C > 0), Nat.div_eq_of_lt hu, Nat.add_zero]

theorem destination {B C a b u : Nat} (hb : b < B) (hu : u < C) :
    word B C a b u % (B*C) = b*C+u := by
  have h := Nat.mul_le_mul_right C hb
  rw [Nat.succ_mul] at h
  simp [word, Nat.add_mod, Nat.mod_eq_of_lt (show b*C+u < B*C by omega)]

theorem block_unique {B a b x y : Nat} (hb : b < B) (hy : y < B)
    (h : a*B+b = x*B+y) : a=x ∧ b=y := by
  have f (p q : Nat) (hq : q < B) : (p*B+q)/B = p := by
    rw [Nat.mul_comm, Nat.mul_add_div (by omega : B > 0), Nat.div_eq_of_lt hq, Nat.add_zero]
  have e := f a b hb
  rw [h, f x y hy] at e
  subst x
  exact ⟨rfl, by omega⟩

theorem no_parallel_edges {B C a b u x y z : Nat}
    (hb : b < B) (hy : y < B)
    (hp : a*B+b = x*B+y) (he : b*C+u = y*C+z) :
    word B C a b u = word B C x y z := by
  obtain ⟨rfl,rfl⟩ := block_unique hb hy hp
  simp [word, he]

-- R adjacent threads of G outputs each share a previous cost when R*G=C.
theorem lane_share {B a b R G lane g : Nat} (hl : lane < R) (hg : g < G) :
    (a*(B*(R*G)) + ((b*R+lane)*G+g))/(R*G) = a*B+b := by
  have bound := Nat.mul_le_mul_right G hl
  rw [Nat.succ_mul] at bound
  rw [Nat.add_mul, Nat.mul_assoc b R G, Nat.add_assoc (b*(R*G))]
  exact predecessor (B := B) (a := a) (b := b) (C := R*G)
    (u := lane*G+g) (by omega)

-- All reads before the first overwrite, single writer for each slot.
theorem staged_row {I : Type} (old : I → Nat) (stage : I → I → Nat)
    (step : I → (I → Nat) → Nat) (out : I → Nat)
    (snapshot : ∀ e p, stage e p = old p)
    (write : ∀ e, out e = step e (stage e)) :
    out = fun e => step e old := by
  funext e
  rw [write, show stage e = old from funext (snapshot e)]

-- Lexicographic selection before half storage. INF is an exclusive cap.
def wins (s : Nat → Nat) (i j : Nat) :=
  s i < s j ∨ (s i = s j ∧ i ≤ j)
def winner (s : Nat → Nat) (A i : Nat) := i < A ∧ ∀ j, j < A → wins s i j

theorem unique_winner {s : Nat → Nat} {A i j : Nat}
    (hi : winner s A i) (hj : winner s A j) : i = j := by
  have a := hi.2 j hj.1
  have b := hj.2 i hi.1
  unfold wins at *
  omega

theorem certified_pull {s : Nat → Nat} {A i L : Nat} (keep : Nat → Prop)
    (hi : i < A) (kept : ∀ j, j < A → keep j → wins s i j)
    (bound : ∀ j, j < A → ¬keep j → L ≤ s j)
    (ok : s i < L) : winner s A i := by
  refine ⟨hi, fun j hj => ?_⟩
  by_cases h : keep j
  · exact kept j hj h
  · exact .inl (Nat.lt_of_lt_of_le ok (bound j hj h))

theorem ordered_skip {s : Nat → Nat} {i j prev : Nat}
    (order : i ≤ j) (lb : prev ≤ s j) (stop : s i ≤ prev) : wins s i j := by
  unfold wins
  omega

-- An omitted a has its own predecessor. Even fixed, bounded geometry
-- cannot justify dropping it against arbitrary incoming metrics.
theorem omitted_wins {A B b a D : Nat} (ha : a < A) (hb : b < B)
    (dist : Nat → Nat) (bounded : dist a ≤ D) :
    a < A ∧ ∃ prev : Nat → Nat, ∀ j, j < A → j ≠ a →
      prev (a*B+b) + dist a < prev (j*B+b) + dist j := by
  refine ⟨ha, fun p => if p = a*B+b then 0 else D+1, ?_⟩
  intro j _ ne
  have diff : j*B+b ≠ a*B+b := fun h => ne (block_unique hb hb h).1
  simp only [ite_true, ite_eq_right diff]
  omega

theorem scatter_hole {E : Nat} (dest : List Nat) (h : dest.length < E) :
    ∃ e, e < E ∧ e ∉ dest := by
  apply Classical.byContradiction
  intro no
  have sub : List.range E ⊆ dest := by
    intro e he
    exact Classical.byContradiction fun hn => no ⟨e, List.mem_range.mp he, hn⟩
  have le := List.nodup_range.length_le_of_subset sub
  rw [List.length_range] at le
  omega

-- Geometry in common integer units, no square roots needed.
def sq (x : Int) := x*x
def dist2 (x y u v : Int) := sq (x-u) + sq (y-v)
def affine (x y u v : Int) := sq u + sq v - 2*(x*u+y*v)

theorem cancel_target (p x y u v : Int) :
    p + dist2 x y u v = p + affine x y u v + (sq x + sq y) := by
  unfold dist2 affine sq
  grind

theorem cancel_order (p q x y u v r t : Int) :
    p + dist2 x y u v ≤ q + dist2 x y r t ↔
    p + affine x y u v ≤ q + affine x y r t := by
  rw [cancel_target, cancel_target]
  omega

-- Young inequality with tunable positive integer numerator/denominator.
theorem sphere_lb (x y u v m n : Int) (a b : Int) :
    a*b*dist2 m n u v ≤ a*(a+b)*dist2 x y u v + b*(a+b)*dist2 x y m n := by
  have nn (z : Int) : 0 ≤ z*z := by
    rcases Int.le_total z 0 with h|h
    · exact Int.mul_nonneg_of_nonpos_of_nonpos h h
    · exact Int.mul_nonneg h h
  have h := nn (a*(x-u)+b*(x-m))
  have g := nn (a*(y-v)+b*(y-n))
  unfold dist2 sq
  grind

theorem suffix_prune {p d tail floor suffixLB incumbent : Nat}
    (hp : floor ≤ p) (ht : suffixLB ≤ tail)
    (cut : incumbent < floor + d + suffixLB) : incumbent < p+d+tail := by omega


-- Four axis-aligned excluded strips. F models the ordered pair of FMAs,
-- evaluated on nonnegative residual magnitudes (or their order keys).
def IsMono (F : Nat → Nat → Nat → Nat) :=
  ∀ p q x u y v, p ≤ q → x ≤ u → y ≤ v → F p x y ≤ F q u v

theorem strip_bound {F : Nat → Nat → Nat → Nat} (mono : IsMono F)
    {p q x y r : Nat} (floor : p ≤ q) (outside : r ≤ x ∨ r ≤ y) :
    min (F p r 0) (F p 0 r) ≤ F q x y := by
  rcases outside with h|h
  · exact Nat.le_trans (Nat.min_le_left ..) (mono _ _ _ _ _ _ floor h (Nat.zero_le _))
  · exact Nat.le_trans (Nat.min_le_right ..) (mono _ _ _ _ _ _ floor (Nat.zero_le _) h)

theorem box_pull {F : Nat → Nat → Nat → Nat} (mono : IsMono F)
    (p x y : Nat → Nat) (keep : Nat → Prop) (A i lo r : Nat)
    (hi : i < A) (hk : ∀ j, j < A → keep j →
      wins (fun a => F (p a) (x a) (y a)) i j)
    (excluded : ∀ j, j < A → ¬keep j → lo ≤ p j ∧ (r ≤ x j ∨ r ≤ y j))
    (ok : F (p i) (x i) (y i) < min (F lo r 0) (F lo 0 r)) :
    winner (fun a => F (p a) (x a) (y a)) A i := by
  apply certified_pull keep hi hk _ ok
  intro j hj hn
  exact strip_bound mono (excluded j hj hn).1 (excluded j hj hn).2

-- Natural indexing of packed parents, including inactive rows.
theorem parent_roundtrip {a b R : Nat} (ha : a < R) :
    (b*R+a)%R = a ∧ (b*R+a)/R = b := by
  rw [Nat.mul_comm, Nat.mul_add_div (by omega : R > 0), Nat.div_eq_of_lt ha]
  simp [Nat.mod_eq_of_lt ha]

theorem trace_step {A B C b u i : Nat} (s : Nat → Nat) (hu : u < C)
    (live : s i < 65504) (best : winner s A i) (replay : Nat)
    (again : winner s A replay) :
    s replay < 65504 ∧ word B C replay b u = word B C i b u ∧
    word B C replay b u / C = i*B+b := by
  rw [unique_winner again best]
  exact ⟨live, rfl, predecessor hu⟩

def trace (f : Nat → Nat → Nat) : List Nat → Nat → Nat
  | [], e => e
  | t::ts, e => trace f ts (f t e)

theorem trace_congr {f g : Nat → Nat → Nat} (eq : ∀ t e, f t e = g t e)
    (ts : List Nat) (e : Nat) : trace f ts e = trace g ts e := by
  induction ts generalizing e with
  | nil => rfl
  | cons t ts ih => simp only [trace, eq, ih]

-- Two-step fusion. Preserve the intermediate conversion H.
def least (cap : Nat) (f : Nat → Nat) (xs : List Nat) :=
  (xs.map f).foldr min cap

theorem distribute_min (f : Nat → Nat) (mono : ∀ x y, x ≤ y → f x ≤ f y)
    (cap : Nat) (g : Nat → Nat) (xs : List Nat) :
    f (least cap g xs) = least (f cap) (fun i => f (g i)) xs := by
  have push (a b : Nat) : f (min a b) = min (f a) (f b) := by
    rcases Nat.le_total a b with h|h
    · rw [Nat.min_eq_left h, Nat.min_eq_left (mono _ _ h)]
    · rw [Nat.min_eq_right h, Nat.min_eq_right (mono _ _ h)]
  unfold least
  induction xs with
  | nil => rfl
  | cons i xs ih => simp only [List.map_cons, List.foldr_cons, push, ih]

theorem fused_stages (cap : Nat) (first : Nat → Nat → Nat) (H : Nat → Nat)
    (next : Nat → Nat → Nat) (xs ys : List Nat)
    (mono : ∀ j x y, x ≤ y → next j (H x) ≤ next j (H y)) :
    let row := fun j => H (least cap (first j) xs)
    least cap (fun j => next j (row j)) ys =
      least cap (fun j => least (next j (H cap))
        (fun i => next j (H (first j i))) xs) ys := by
  apply congrArg (fun g => least cap g ys)
  funext j
  exact distribute_min (fun z => next j (H z)) (mono j) cap (first j) xs

theorem expanded_fusion (A C E : Nat) (h : 3 ≤ A) (g : 3 ≤ C) (e : 0 < E) :
    (A+C)*E < A*C*E ∧ 2*(E*A) < E*A*C := by
  constructor
  · apply Nat.mul_lt_mul_of_pos_right _ e
    have := Nat.mul_le_mul_left (A-1) g
    simp only [Nat.sub_mul, Nat.one_mul] at this
    omega
  · rw [Nat.mul_comm 2]
    exact Nat.mul_lt_mul_of_pos_left (by omega) (Nat.mul_pos e (by omega))

-- A slice of RNE half in [1,2), in 2^-12 units.
def halfBin (x : Nat) := 4*((x+1+(x/4)%2)/4)

theorem half_tie :
    4097 < 4098 ∧ halfBin 4097 = halfBin 4098 ∧
    halfBin (4097+1) < halfBin (4098+1) ∧
    halfBin (4097+2) ≠ halfBin 4097 + 2 ∧
    halfBin (halfBin 4097 + 2) ≠ halfBin (4097+2) := by decide

theorem w18_payload (cw : Nat) (kc : Nat) (hk : kc ≤ 16) :
    (cw % 65536) % 2^kc = cw % 2^kc := by
  apply Nat.mod_mod_of_dvd
  exact Nat.pow_dvd_pow 2 hk

-- Concrete n64 scatter sentinel: 65504 and a 32-point shift.
theorem scatter_saturation :
    0x7bff * 65536 + 255 < 0x7c000000 ∧
    min (65504-32 : Nat) 65504 = 65472 ∧ 65472 < 65504 := by decide


-- Raw (.off) decoder in ticks of 2^-12 after multiplying by 4096.
-- Masked source halves have exponent 0..3. Their exact sums in subnormal
-- units have magnitude < 16384, with RNE spacings 1,2,4,8.
def ticks (h : Nat) : Int :=
  let e := h / 1024 % 32
  let f := h % 1024
  let v := if e = 0 then f else (1024+f)*2^(e-1)
  if h % 65536 ≥ 32768 then -Int.ofNat v else Int.ofNat v

def halfAdd (w : Nat) : Int :=
  let z := ticks w + ticks (w/65536)
  let x := z.natAbs
  let d := if x < 2048 then 1 else if x < 4096 then 2 else if x < 8192 then 4 else 8
  let q := x/d
  let r := x%d
  let t := if 2*r > d ∨ (2*r = d ∧ q%2 = 1) then q+1 else q
  if z < 0 then -Int.ofNat (t*d) else Int.ofNat (t*d)

def raw (n cw : Nat) : Int × Int :=
  let (mul,rot,m0,m1) :=
    match n with
    | 24 => (0x58F41BF3,3,0x8ED78C13,0x8EEE8C03)
    | 28 => (0x7AA2BE15,3,0x8ED78C13,0x8ECE8C03)
    | 32 => (0x3B22BE15,3,0x8ED78C13,0x8ECE8C03)
    | 36 | 40 => (0x46C63E17,19,0x8F9A8E6E,0x8E258FFE)
    | _ => (0xF75D60FF,19,0x8E6E8F9A,0x8E258FFE)
  let p := (cw*mul)%2^32
  let r := (p <<< rot) ||| (p >>> (32-rot))
  (halfAdd (p &&& m0), halfAdd (r &&& m1))

set_option maxRecDepth 4096 in
theorem flip_fail : ∀ i : Fin 7, let n := 24+4*i.val
    raw n 0 = (0,0) ∧ raw n 65535 ≠ (0,0) ∧ raw n 32768 ≠ (0,0) ∧
    (n ≥ 44 → raw n 262143 ≠ (0,0) ∧ raw n 131072 ≠ (0,0)) := by decide

-- Context-preserving permutations must map the candidate set to itself.
def column (a : Nat) := raw 24 (8192*a)

theorem column_asymmetry : column 1 = (-598,3524) ∧
    (∀ a : Fin 8,
    column a.val ≠ (598,-3524) ∧ column a.val ≠ (3524,-598) ∧
    column a.val ≠ (598,3524) ∧ column a.val ≠ (-598,-3524)) ∧
    ∀ i : Fin 8, ∀ j : Fin 8, i ≠ j →
      0 < dist2 (column i.val).1 (column i.val).2 (column j.val).1 (column j.val).2 := by
  decide

-- Offset of a dense row in compact parent storage. In a fractional
-- schedule the first output uses ceil(n/8), hence the short row first.
def offset (small large t : Nat) := (t/2)*(small+large) + t%2*small

theorem compact_rows (s l t : Nat) :
    offset s l (t+1) = offset s l t + (if t%2 = 0 then s else l) ∧
    offset s l 128 = 64*(s+l) := by
  unfold offset
  constructor
  · by_cases h : t%2 = 0
    · rw [show (t+1)/2 = t/2 by omega, show (t+1)%2 = 1 by omega, h]
      simp
    · rw [show (t+1)/2 = t/2+1 by omega, show (t+1)%2 = 0 by omega,
          show t%2 = 1 by omega, Nat.add_mul]
      simp [Nat.add_assoc]
  · simp

theorem short_first : ∀ i : Fin 7, ∀ t : Fin 8,
    let n := 24+4*i.val
    k n ((t.val+1)%8) = n/8 + (if i.val%2 = 1 ∧ t.val%2 = 0 then 1 else 0) := by
  decide

-- At the pinned final step, only pin is consumed. The final state row
-- (even for unpinned traceback) is not a predecessor read.
theorem row_reads (t : Nat) (h : t < 128) :
    let r := if t = 0 then 128 else t-1
    r ≠ 127 ∧ r ≤ 128 ∧ (r = 128 ↔ t = 0) := by
  dsimp
  split <;> omega

-- Convert a centroid Chebyshev rank into a target residual bound.
theorem box_radius (u v x y m n r δ : Int)
    (dx : -δ ≤ x-m ∧ x-m ≤ δ) (dy : -δ ≤ y-n ∧ y-n ≤ δ)
    (outer : r ≤ u-m ∨ r ≤ m-u ∨ r ≤ v-n ∨ r ≤ n-v) :
    r-δ ≤ u-x ∨ r-δ ≤ x-u ∨ r-δ ≤ v-y ∨ r-δ ≤ y-v := by omega
end Pair1

/- Optional CPU probe, run with lean --run Pair1Reduction.lean.
   Exact integer objective, two steps, raw codebook. Counts are empirical.
   The previous row is shared across C adjacent destinations. -/
open Pair1
private def sample (n w d : Nat) : IO Unit := do
  let A := 2^d
  let C := 2^(n/4-d)
  let E := 2^(w-d)
  let mut hits := 0
  let mut groups := 0
  for j in [:64] do
    let mut allOk := true
    let x : Int := if j/4%2 = 0 then 1024 else -4096
    let y : Int := if j/8%2 = 0 then -2048 else 5120
    let mut costs := #[]
    for i in [:32] do
      let e := 32*((37*j+13)%(E/32))+i
      if i%C = 0 then
        costs := #[]
        for a in [:A] do
          let mut best := (2^60)
          for b in [:C] do
            let (u,v) := raw n (b*(2^w/C)+(a*E+e)/C)
            best := min best (dist2 3072 (-1024) u v).toNat
          costs := costs.push best
      let scores := (List.range A).map fun a =>
        let (u,v) := raw n (a*E+e)
        (max (x-u).natAbs (y-v).natAbs, costs[a]! + (dist2 (x+384) (y-384) u v).toNat)
      let sorted := scores.mergeSort (fun a b => a.1 ≤ b.1)
      let r := sorted[A/4]!.1 - 384
      if (sorted.take (A/4)).any (fun p => p.2 < costs.foldl min (2^60) + r*r) then
        hits := hits+1
      else
        allOk := false
    if allOk then groups := groups+1
  IO.println s!"{n} {w} {d} {hits} {groups}"

def main : IO Unit := do
  for n in [24,28,32,36,40,44,48] do
    for w in (if n ≥ 44 then [16,18] else [16]) do
      for d in (if n%8 = 0 then [n/8] else [n/8,n/8+1]) do
        sample n w d
