/-
  Sushi 59d2d65db. src/encoder/pair_search.zig:43-50, pair_kernel.zig:123-136,
  2887-2935 and src/trellis/kernels_source_f16.zig:590-604.
  Exact dyadics. Only the two positive normal output binades used here are encoded.
  Input exponent 31 is outside the finite decoder's contract.
-/
import Std

namespace FoldedFmaInt8

/-- Signed count of 2^-24 units, including gradual underflow. -/
def units (b : BitVec 16) : Int :=
  let e := b.toNat / 1024 % 32
  let f := b.toNat % 1024
  let m : Int := if e = 0 then f else (1024 + f) * 2^(e-1)
  if b.toNat < 32768 then m else -m

abbrev D : Int := 281474976710656 -- 2^48
abbrev H : Int := 140737488355328

/-- Round n / D once, using Euclidean remainder even for negative n. -/
def rne (n : Int) : Int :=
  let a := n / D
  if n % D < H ∨ (n % D = H ∧ a % 2 = 0) then a else a + 1

theorem nearest (n : Int) :
    -H ≤ n - rne n * D ∧ n - rne n * D ≤ H := by
  unfold rne
  dsimp [D, H] at *
  split <;> omega

theorem even_tie (n : Int) (h : n % D = H) : rne n % 2 = 0 := by
  unfold rne
  dsimp [D, H] at *
  split <;> omega

theorem odd_symmetry (n : Int) : rne (-n) = -rne n := by
  unfold rne
  dsimp [D, H] at *
  split <;> split <;> omega

theorem sign_threshold (n : Int) :
    (rne n > 0 ↔ n > H) ∧ (rne n < 0 ↔ n < -H) := by
  unfold rne
  dsimp [D, H] at *
  split <;> omega

theorem bias_commutes (n : Int) : rne (1536 * D + n) = 1536 + rne n := by
  unfold rne
  dsimp [D, H] at *
  split <;> split <;> omega

/-- ULP is 2^-12 for biased exponent 13 and 1 for exponent 25.
    In either binade the bias has significand 1536. -/
def encode (e : Int) (p : Int) : BitVec 16 :=
  BitVec.ofInt 16 (e * 1024 + rne (1536 * D + p) - 1024)

def product (h inv : BitVec 16) := units h * 4096 * units inv
def folded (h inv : BitVec 16) := encode 13 (product h inv)
def host (w inv : BitVec 16) := encode 25 (units w * units inv)
def code (b : BitVec 16) : Int := (b.truncate 8).toInt

def safe (p : Int) := -255 * H < p ∧ p < 255 * H

theorem no_clip_iff (p : Int) : safe p ↔ -127 ≤ rne p ∧ rne p ≤ 127 := by
  unfold safe rne
  dsimp [D, H] at *
  split <;> omega

theorem binade (p : Int) (hp : safe p) :
    1024 * D < 1536 * D + p ∧ 1536 * D + p < 2047 * D := by
  unfold safe at hp
  unfold D H at *
  omega

private theorem raw (p : Int) (hp : safe p) :
    ((encode 13 p).toNat : Int) = 13824 + rne p ∧
    ((encode 25 p).toNat : Int) = 26112 + rne p := by
  have := (no_clip_iff p).mp hp
  simp only [encode, bias_commutes, BitVec.toNat_ofInt]
  omega

theorem signed_byte (b : BitVec 16) :
    code b = if b.toNat % 256 < 128 then ((b.toNat % 256 : Nat) : Int)
             else ((b.toNat % 256 : Nat) : Int) - 256 := by
  simp [code, BitVec.toInt, BitVec.toNat_setWidth]
  <;> omega

theorem low_byte_exact (p : Int) (hp : safe p) :
    code (encode 13 p) = rne p ∧ code (encode 25 p) = rne p := by
  have := raw p hp
  have hb := (no_clip_iff p).mp hp
  rw [signed_byte, signed_byte]
  constructor <;> split <;> omega

theorem host_equivalence (w h inv : BitVec 16) (hw : units w = units h * 4096)
    (hp : safe (product h inv)) : code (host w inv) = code (folded h inv) := by
  unfold host folded
  rw [hw]
  exact (low_byte_exact _ hp).2.trans (low_byte_exact _ hp).1.symm

theorem sterbenz (p : Int) (hp : safe p) :
    (units (encode 13 p) - units 0x3600) * 4096 =
    code (encode 13 p) * 16777216 := by
  have := (raw p hp).1
  have hb := (no_clip_iff p).mp hp
  rw [(low_byte_exact p hp).1, show units 0x3600 = 6291456 by decide]
  have he : (encode 13 p).toNat / 1024 % 32 = 13 := by omega
  simp only [units, he]
  split <;> simp <;> omega

/-- Construct a half for q / 4096. Leading bit index i gives biased exponent i+3. -/
def differenceBits (q : Int) : BitVec 16 :=
  let a := q.natAbs
  let i := a.log2
  if a = 0 then 0 else BitVec.ofNat 16
    ((if q < 0 then 32768 else 0) + (i+2)*1024 + a * 2^(10-i))

set_option maxRecDepth 4096 in
set_option maxHeartbeats 2000000 in
private theorem representable :
    ∀ i : Fin 255, units (differenceBits (i.val - 127 : Int)) = (i.val - 127 : Int) * 4096 := by
  decide +kernel

theorem subtraction_exact (p : Int) (hp : safe p) :
    units (encode 13 p) - units 0x3600 = units (differenceBits (rne p)) := by
  have h := sterbenz p hp
  rw [(low_byte_exact p hp).1] at h
  have := (no_clip_iff p).mp hp
  have hr := representable ⟨(rne p + 127).toNat, by omega⟩
  dsimp at hr
  rw [show ((rne p + 127).toNat : Int) - 127 = rne p by omega] at hr
  omega

theorem signed_zeros (inv : BitVec 16) :
    code (folded 0 inv) = 0 ∧ code (folded 0x8000 inv) = 0 := by
  simp only [folded, product, show units 0 = 0 by decide,
    show units 0x8000 = 0 by decide, Int.zero_mul]
  decide

-- src/trellis/expert_trellis.zig:22-45,370-378,605-658. M in units of 2^-24.
-- The observed inverses lie in [32,64), spacing 2^-5. Check strict midpoint
-- margins (including > 2^-24 slack in M * inv for the f64 divide).
def scaleOK (m : Int) (inv : BitVec 16) : Prop :=
  0 < m ∧ m ≤ 4 * 16777216 ∧ 0x5000 ≤ inv.toNat ∧ inv.toNat < 0x5400 ∧
  0 < units inv ∧
  m * (units inv - 262144) + 16777216 < 127 * D ∧
  127 * D + 16777216 < m * (units inv + 262144)

-- Distinct (512 * maxAbsWeight, inv_sw_h_bits) from the separate codebook scan.
def scales : List (Int × BitVec 16) :=
  [(1400,0x51ce), (1397,0x51d1), (1809,0x507e), (1810,0x507e),
   (1796,0x5087), (1933,0x5034), (1904,0x5045)]

theorem scale_certificates :
    ∀ t ∈ scales, scaleOK (t.1 * 32768) t.2 := by
  simp only [scales, List.mem_cons, List.not_mem_nil, or_false]
  intro t ht
  rcases ht with rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> unfold scaleOK <;> decide

theorem scale_safe (m : Int) (h inv : BitVec 16) (hs : scaleOK m inv)
    (hl : -m ≤ units h * 4096) (hu : units h * 4096 ≤ m) :
    safe (product h inv) := by
  obtain ⟨_, hm, _, _, hi, hm', _⟩ := hs
  have a := Int.mul_le_mul_of_nonneg_right hl (Int.le_of_lt hi)
  have b := Int.mul_le_mul_of_nonneg_right hu (Int.le_of_lt hi)
  rw [Int.neg_mul] at a
  rw [Int.mul_sub] at hm'
  unfold safe product
  unfold H D at *
  omega

theorem pair1_no_wrap (m : Int) (h inv : BitVec 16) (hs : scaleOK m inv)
    (hl : -m ≤ units h * 4096) (hu : units h * 4096 ≤ m) :
    -127 ≤ code (folded h inv) ∧ code (folded h inv) ≤ 127 := by
  have hp := scale_safe m h inv hs hl hu
  unfold folded
  rw [(low_byte_exact _ hp).1]
  exact (no_clip_iff _).mp hp

theorem unit_ties :
    [0x0800,0x0e00,0x1100,0x8800,0x8e00,0x9100].map
      (fun h => code (folded h 0x3c00)) = [0,2,2,0,-2,-2] := by decide

theorem subnormal_ftz :
    units 0x0040 = 64 ∧ code (folded 0x0040 0x51ce) = 1 ∧
    code (folded 0 0x51ce) = 0 := by decide

-- At 1536, f32 spacing is 2^-13. A rounded f32 intermediate changes the byte.
theorem double_round :
    let p := product 0x074a 0x5087
    code (encode 13 p) = 17 ∧ code (encode 13 (rne (8192*p) * (D/8192))) = 16 := by
  decide

theorem wrap_at_tie :
    product 0x27f8 0x3c00 = 255 * H ∧ code (folded 0x27f8 0x3c00) = -128 := by decide

-- src/fp8_int8_nax.zig:580-600,646-652,780-788. Nonzero finite fast-path
-- maxima 0x30..0x7e. The LUT drops one exponent step every eight entries.
def fpInv (i : Nat) : BitVec 16 :=
  let row := [0x7bf0,0x7b0e,0x7a5a,0x79c6,0x794b,0x78e2,0x7889,0x783c]
  BitVec.ofNat 16 (row[i%8]! - 1024*(i/8))

def fpMax (i : Nat) := units (BitVec.ofNat 16 ((48+i)*128))

set_option maxRecDepth 4096 in
theorem fp8_lut_bound :
    ∀ i : Fin 79, 0 < units (fpInv i.val) ∧
      fpMax i.val * units (fpInv i.val) ≤ 127 * D + D / 16 := by
  decide +kernel

theorem fp8_product (i : Fin 79) (x : Int) (hx : x ≤ fpMax i.val) :
    x * units (fpInv i.val) ≤ 127 * D + D/16 :=
  Int.le_trans (Int.mul_le_mul_of_nonneg_right hx
    (Int.le_of_lt (fp8_lut_bound i).1)) (fp8_lut_bound i).2

theorem fp8_fallback_needed :
    units (BitVec.ofNat 16 (47*128)) * units 0x7bff < 127 * D ∧
    fpMax 0 * units (fpInv 0) = 127 * D := by decide

-- Actual PAIR1 n=56 row (expert_trellis.zig:41,370-378). Both masked halves
-- sum exactly. The second addend is subnormal and would disappear under FTZ.
theorem codeword5689 :
    ((5689 : BitVec 32) * 0x82439f67 &&& 0x8e6e8f9a) = 0x8040078a ∧
    units 0x078a + units 0x8040 = units 0x074a ∧
    units 0x374a = units 0x074a * 4096 ∧
    code (host 0x374a 0x5087) = 17 ∧ code (folded 0x078a 0x5087) = 17 := by decide

-- In 2^-24 units, every nonzero folded magnitude up to 4/4096
-- has the form a * 2^j with a < 2048 and j ≤ 4. Normalize a before
-- shifting; this also works for a subnormal source.
private theorem normalize (a : Nat) (ha : 0 < a) (hb : a < 2048) :
    ∃ i f : Nat, i ≤ 10 ∧ f < 1024 ∧ a * 2^10 = (1024+f) * 2^i := by
  have aux : ∀ n : Nat, a < 2^(n+1) → ∃ i ≤ n, 2^i ≤ a ∧ a < 2^(i+1) := by
    intro n
    induction n with
    | zero => intro; exact ⟨0, by omega, ha, by assumption⟩
    | succ n ih =>
      intro hu
      by_cases h : a < 2^(n+1)
      · obtain ⟨i,hi,hl,ht⟩ := ih h
        exact ⟨i, by omega, hl, ht⟩
      · exact ⟨n+1, by omega, by omega, hu⟩
  obtain ⟨i,hi,hl,hu⟩ := aux 10 hb
  have eq : 2^i * 2^(10-i) = (1024 : Nat) := by
    rw [← Nat.pow_add, Nat.add_sub_of_le hi]
  have l := Nat.mul_le_mul_right (2^(10-i)) hl
  have u := Nat.mul_lt_mul_of_pos_right hu (Nat.pow_pos (by decide : 0 < 2) (n := 10-i))
  rw [Nat.pow_succ, Nat.mul_right_comm, eq] at u
  rw [eq] at l
  refine ⟨i, a*2^(10-i)-1024, hi, by omega, ?_⟩
  rw [Nat.add_sub_of_le l, Nat.mul_assoc, Nat.mul_comm (2^(10-i)), eq]

theorem scaled_representable (a j : Nat) (ha : 0 < a) (hb : a < 2048) (hj : j ≤ 4) :
    ∃ w : BitVec 16, units w = ((a * 2^j : Nat) : Int) * 4096 := by
  obtain ⟨i,f,hi,hf,he⟩ := normalize a ha hb
  let w := BitVec.ofNat 16 ((i+j+3)*1024+f)
  have hw : w.toNat = (i+j+3)*1024+f := by
    simp only [w, BitVec.toNat_ofNat]
    omega
  refine ⟨w, ?_⟩
  have e : w.toNat / 1024 % 32 = i+j+3 := by omega
  have frac : w.toNat % 1024 = f := by omega
  have h : (1024+f)*2^(i+j+2) = a * 2^j * 4096 := by
    rw [Nat.pow_add, Nat.pow_add, ← Nat.mul_assoc, ← Nat.mul_assoc, ← he]
    grind
  simp only [units, e, frac, ite_eq_left (show w.toNat < 32768 by omega),
    ite_eq_right (show i+j+3 ≠ 0 by omega), show i+j+3-1 = i+j+2 by omega]
  have hc := congrArg Int.ofNat h
  exact hc

theorem codeword2_ftz :
    ((2 : BitVec 32) * 0x58f41bf3 &&& 0x8ed78c13) = 0x80c00402 ∧
    units 0x0402 + units 0x80c0 = units 0x0342 ∧
    code (folded 0x0342 0x51ce) = 9 ∧ code (folded 0 0x51ce) = 0 := by decide

theorem decoded_biases (p : Int) (hp : safe p) :
    units (encode 25 p) = 4096 * units (encode 13 p) ∧
    units (encode 25 p) = (1536 + rne p) * 16777216 := by
  have h := sterbenz p hp
  rw [(low_byte_exact p hp).1, show units 0x3600 = 6291456 by decide] at h
  have := (raw p hp).2
  have hb := (no_clip_iff p).mp hp
  have he : (encode 25 p).toNat / 1024 % 32 = 25 := by omega
  have hc : units (encode 25 p) = (1536 + rne p) * 16777216 := by
    simp only [units, he]
    split <;> simp <;> omega
  omega

-- 127 + 1/16 is itself a half, so nearest half rounding cannot cross it.
theorem fp8_rounding_ceiling :
    units 0x57f1 * 16777216 = 127*D + D/16 ∧
    rne (units 0x57f1 * 16777216) = 127 := by decide

end FoldedFmaInt8
