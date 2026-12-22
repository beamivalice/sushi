import Std.Tactic.BVDecide

/-!
# Track 2 (`lean-spec1-bits`) — Part 3: Hadamard `H16` / `H128` Butterfly Algebra & Swizzle Bijections

Formal Lean 4.37.0 verification of:
1. General Sylvester Walsh-Hadamard matrix `H_{2^k}(r, c) = (-1)^popcount(r & c)`:
   - Symmetry (`H^T = H`)
   - Exact orthogonality & involution up to scaling: `H16^T * H16 = 16 * I` and `H128^T * H128 = 128 * I`.
2. Exact Metal `simd_shuffle_xor` butterfly pairing verification:
   - Single-stage butterfly `v'(i) = (i & 2^b) == 0 ? v(i) + v(i ^ 2^b) : v(i ^ 2^b) - v(i)`.
   - General induction theorem: stages `0..k-1` compute the EXACT Sylvester Hadamard matrix `H_{2^k}`.
   - Stage commutativity: any stage ordering computes the exact same transform.
   - Metal 4-stage `simd_shuffle_xor` (`bit = 1, 2, 4, 8`) = exact `H16`.
   - Metal `exl3_h128` (`project_rows_source.zig:19-29`, strided `l + 32*q`, 5 shuffle stages + in-register `H4`) = exact `H128`.
   - Metal `exl3_finish4` / `FINISH_SOURCE` / `PREPARE_I8_SOURCE` / `denseI8FastFusedSource`
     (`project_rows_source.zig:31-41`, `kernels_source_f16.zig:1085-1093`, `kernels_source_i8.zig:1126-1133`,
     contiguous `4*l + q`, in-register `H4` + 5 shuffle stages) = exact `H128`.
   - Exact equivalence `exl3_h128 = exl3_finish4 = H128` (certifying strided → coalesced `float4` vectorization).
3. Exact EXL3 bilinear reconstruction identity (`expert_trellis.zig:777-901`):
   `((x ⊙ suh) H128) W_inner H128 ⊙ svh = x · (diag(suh) H128 W_inner H128 diag(svh))`.
4. Exact bijection / involution proofs for `LANE_ORDER_SLOT`, `tensorCorePerm`, and all 3 Metal
   threadgroup XOR bank-conflict swizzles (`kernels_source_f16.zig:21`, `kernels_source_i8.zig:1114,1125`,
   `project_rows_source.zig:146,162,612`).
-/

namespace Sushi.Spec1.Hadamard

/-! ## 0. Pure-Core Bitwise Addition Lemma (`a &&& b = 0 → a + b = a ||| b`) -/

theorem nat_add_eq_or_of_and_zero : ∀ a b : Nat, a &&& b = 0 → a + b = a ||| b := by
  intro a
  induction a using Nat.strongRecOn with
  | ind a ih =>
    intro b h
    by_cases ha0 : a = 0
    · subst ha0; simp
    · have hdiv_lt : a / 2 < a := Nat.div_lt_self (by omega) (by omega)
      have hand_div : (a / 2) &&& (b / 2) = 0 := by
        apply Nat.eq_of_testBit_eq; intro i
        have := congrArg (fun x => x.testBit (i + 1)) h
        simpa [Nat.testBit_and, Nat.testBit_div_two] using this
      have hand_mod : a % 2 = 0 ∨ b % 2 = 0 := by
        have := congrArg (fun x => x.testBit 0) h
        simp [Nat.testBit_zero] at this
        omega
      have hrec := ih (a / 2) hdiv_lt (b / 2) hand_div
      have hor_div : (a ||| b) / 2 = (a / 2) ||| (b / 2) := by
        apply Nat.eq_of_testBit_eq; intro i
        simp [Nat.testBit_or, Nat.testBit_div_two]
      have hor_mod : (a ||| b) % 2 = a % 2 + b % 2 := by
        have h0 := Nat.testBit_or a b 0
        simp only [Nat.testBit_zero] at h0
        have ha : a % 2 = 0 ∨ a % 2 = 1 := by omega
        have hb : b % 2 = 0 ∨ b % 2 = 1 := by omega
        have hmod : (a ||| b) % 2 = 0 ∨ (a ||| b) % 2 = 1 := by omega
        rcases hand_mod with h1 | h2
        · rcases hb with hb0 | hb1 <;> rcases hmod with hm0 | hm1 <;> simp_all
        · rcases ha with ha0' | ha1 <;> rcases hmod with hm0 | hm1 <;> simp_all
      have hdm := Nat.div_add_mod (a ||| b) 2
      omega

theorem testBit_add_of_and_zero (a b k : Nat) (h : a &&& b = 0) :
    (a + b).testBit k = (a.testBit k || b.testBit k) := by
  rw [nat_add_eq_or_of_and_zero a b h, Nat.testBit_or]

/-! ## 1. General Sylvester Walsh-Hadamard Matrix `H_{2^k}` Over `Int` -/

/-- Parity (mod 2 popcount) of the lowest `k` bits of `x`. -/
def bitParity : Nat → Nat → Bool
  | 0, _ => false
  | k + 1, x => xor (bitParity k x) (x.testBit k)

/-- Sylvester Hadamard matrix entry `H_{2^k}(r, c) = (-1)^(popcount_k(r & c))` (`expert_trellis.zig:694-698`). -/
def hadEntry (k r c : Nat) : Int :=
  if bitParity k (r &&& c) then -1 else 1

/-- Finite sum `∑_{j=0}^{n-1} f j` over `Int`. -/
def sumInt (n : Nat) (f : Nat → Int) : Int :=
  match n with
  | 0 => 0
  | n' + 1 => sumInt n' f + f n'

theorem sumInt_zero (n : Nat) : sumInt n (fun _ => (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ n' ih => simp [sumInt, ih]

theorem sumInt_add (n : Nat) (f g : Nat → Int) :
    sumInt n (fun j => f j + g j) = sumInt n f + sumInt n g := by
  induction n with
  | zero => simp [sumInt]
  | succ n' ih => simp [sumInt, ih]; omega

theorem sumInt_const_mul (n : Nat) (c : Int) (f : Nat → Int) :
    sumInt n (fun j => c * f j) = c * sumInt n f := by
  induction n with
  | zero => simp [sumInt]
  | succ n' ih => simp [sumInt, ih, Int.mul_add]

theorem sumInt_mul_const (n : Nat) (c : Int) (f : Nat → Int) :
    sumInt n (fun j => f j * c) = sumInt n f * c := by
  induction n with
  | zero => simp [sumInt]
  | succ n' ih => simp [sumInt, ih, Int.add_mul]

theorem sumInt_congr (n : Nat) (f g : Nat → Int) (h : ∀ j < n, f j = g j) :
    sumInt n f = sumInt n g := by
  induction n with
  | zero => rfl
  | succ n' ih =>
    simp only [sumInt]
    rw [ih (fun j hj => h j (by omega)), h n' (by omega)]

theorem sumInt_swap (m n : Nat) (f : Nat → Nat → Int) :
    sumInt m (fun i => sumInt n (fun j => f i j)) =
    sumInt n (fun j => sumInt m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [sumInt]
    exact (sumInt_zero n).symm
  | succ m' ihm =>
    simp only [sumInt, ihm]
    rw [← sumInt_add]

theorem sumInt_split (a b : Nat) (f : Nat → Int) :
    sumInt (a + b) f = sumInt a f + sumInt b (fun j => f (a + j)) := by
  induction b with
  | zero => simp [sumInt]
  | succ b' ih =>
    rw [show a + (b' + 1) = (a + b') + 1 by omega]
    simp only [sumInt, ih]
    omega

theorem sumInt_two_mul (n : Nat) (f : Nat → Int) :
    sumInt (2 * n) f = sumInt n f + sumInt n (fun j => f (n + j)) := by
  rw [show 2 * n = n + n by omega, sumInt_split]

theorem sumInt_single (n r : Nat) (hr : r < n) (v : Int) :
    sumInt n (fun j => if j = r then v else 0) = v := by
  induction n with
  | zero => omega
  | succ n' ih =>
    simp only [sumInt]
    by_cases h : n' = r
    · subst h
      have hz : sumInt n' (fun j => if j = n' then v else 0) = 0 := by
        calc sumInt n' (fun j => if j = n' then v else 0)
            = sumInt n' (fun _ => (0 : Int)) :=
              sumInt_congr n' _ _ (fun j hj => by simp [show j ≠ n' by omega])
          _ = 0 := sumInt_zero n'
      simp [hz]
    · simp [h, ih (by omega)]

theorem bitParity_symm (k r c : Nat) :
    bitParity k (r &&& c) = bitParity k (c &&& r) := by
  rw [Nat.and_comm]

/-- `H_{2^k}` is symmetric (`H^T = H`). -/
theorem hadEntry_symm (k r c : Nat) : hadEntry k r c = hadEntry k c r := by
  unfold hadEntry; rw [bitParity_symm]

/-- Helper: bit `b` of `x + 2^k` when `x < 2^k`. -/
theorem testBit_add_two_pow_of_lt (k x b : Nat) (hx : x < 2 ^ k) :
    (x + 2 ^ k).testBit b = if b = k then true else x.testBit b := by
  have hdisj : x &&& 2 ^ k = 0 := by
    apply Nat.eq_of_testBit_eq; intro i
    rw [Nat.testBit_and, Nat.testBit_two_pow, Nat.zero_testBit]
    by_cases hi : i = k
    · subst hi
      have hfx : x.testBit i = false := Nat.testBit_lt_two_pow hx
      simp [hfx]
    · simp [Ne.symm hi]
  rw [testBit_add_of_and_zero x (2 ^ k) b hdisj, Nat.testBit_two_pow]
  by_cases h : b = k
  · subst h; simp
  · simp [h, Ne.symm h]

/-- Bitwise step for `hadEntry`: splitting bit `k` from lower `k` bits. -/
theorem hadEntry_succ (k r c : Nat) :
    hadEntry (k + 1) r c = hadEntry k r c * (if r.testBit k && c.testBit k then -1 else 1) := by
  unfold hadEntry
  simp only [bitParity, Nat.testBit_and]
  cases bitParity k (r &&& c) <;> cases r.testBit k <;> cases c.testBit k <;> rfl

theorem hadEntry_lower_add_pow (k r j : Nat) (hj : j < 2 ^ k) :
    hadEntry k r (2 ^ k + j) = hadEntry k r j := by
  unfold hadEntry
  have hpar : ∀ m ≤ k, bitParity m (r &&& (2 ^ k + j)) = bitParity m (r &&& j) := by
    intro m hm
    induction m with
    | zero => rfl
    | succ m' ih =>
      simp only [bitParity, ih (by omega), Nat.testBit_and]
      rw [Nat.add_comm, testBit_add_two_pow_of_lt k j m' hj]
      simp [show m' ≠ k by omega]
  rw [hpar k (Nat.le_refl k)]

/-- Helper: for `x < 2^(k+1)`, `x.testBit k = decide (2^k ≤ x)` and `x` decomposes into `x % 2^k` and top bit. -/
theorem testBit_top_of_lt (k x : Nat) (hx : x < 2 ^ (k + 1)) :
    x.testBit k = decide (2 ^ k ≤ x) := by
  have hpow : 2 ^ (k + 1) = 2 ^ k * 2 := by rw [Nat.pow_succ]
  have hpos : 0 < 2 ^ k := Nat.two_pow_pos k
  rw [Nat.testBit_eq_decide_div_mod_eq]
  by_cases hge : 2 ^ k ≤ x
  · have hq : x / 2 ^ k = 1 := by
      have hlt2 : x / 2 ^ k < 2 := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; omega)
      have hge1 : 1 ≤ x / 2 ^ k := Nat.div_pos hge hpos
      omega
    simp [hq, hge]
  · have hq : x / 2 ^ k = 0 := Nat.div_eq_of_lt (by omega)
    simp [hq, hge]

theorem decompose_top_bit (k x : Nat) (hx : x < 2 ^ (k + 1)) :
    (2 ^ k ≤ x → x = 2 ^ k + x % 2 ^ k) ∧ (¬ 2 ^ k ≤ x → x = x % 2 ^ k) := by
  have hpow : 2 ^ (k + 1) = 2 ^ k * 2 := by rw [Nat.pow_succ]
  have hpos : 0 < 2 ^ k := Nat.two_pow_pos k
  have hdm := Nat.div_add_mod x (2 ^ k)
  constructor
  · intro hge
    have hq : x / 2 ^ k = 1 := by
      have hlt2 : x / 2 ^ k < 2 := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; omega)
      have hge1 : 1 ≤ x / 2 ^ k := Nat.div_pos hge hpos
      omega
    rw [hq, Nat.mul_one] at hdm; omega
  · intro hlt
    exact (Nat.mod_eq_of_lt (by omega)).symm

/-- **MAIN HADAMARD THEOREM 1 (`sylvester_orthogonality`)**:
    For EVERY `k : Nat` and EVERY `r, c < 2^k`:
      `(H_{2^k}^T * H_{2^k})(r, c) = ∑_{j=0}^{2^k - 1} H_{2^k}(r, j) * H_{2^k}(j, c) = 2^k * δ_{r, c}`.
    Proved by clean induction on `k` (instantaneous for ALL `k`, including `k=4` and `k=7`). -/
theorem sylvester_orthogonality (k r c : Nat) (hr : r < 2 ^ k) (hc : c < 2 ^ k) :
    sumInt (2 ^ k) (fun j => hadEntry k j r * hadEntry k j c) =
      if r = c then (2 ^ k : Int) else 0 := by
  induction k generalizing r c with
  | zero =>
    have hr0 : r = 0 := by omega
    have hc0 : c = 0 := by omega
    subst hr0; subst hc0
    decide
  | succ k ih =>
    have hpow : 2 ^ (k + 1) = 2 * 2 ^ k := by rw [Nat.pow_succ, Nat.mul_comm]
    rw [hpow, sumInt_two_mul]
    let r0 := r % 2 ^ k
    let c0 := c % 2 ^ k
    have hr0 : r0 < 2 ^ k := Nat.mod_lt r (Nat.two_pow_pos k)
    have hc0 : c0 < 2 ^ k := Nat.mod_lt c (Nat.two_pow_pos k)
    have hrb : r.testBit k = decide (2 ^ k ≤ r) := testBit_top_of_lt k r hr
    have hcb : c.testBit k = decide (2 ^ k ≤ c) := testBit_top_of_lt k c hc
    have hdr := decompose_top_bit k r hr
    have hdc := decompose_top_bit k c hc
    have hr_low : ∀ j < 2 ^ k, hadEntry k j r = hadEntry k j r0 := by
      intro j _
      by_cases h : 2 ^ k ≤ r
      · have hreq : r = 2 ^ k + r0 := hdr.1 h
        rw [hreq, hadEntry_lower_add_pow k j r0 hr0]
      · exact congrArg (hadEntry k j) (hdr.2 h)
    have hc_low : ∀ j < 2 ^ k, hadEntry k j c = hadEntry k j c0 := by
      intro j _
      by_cases h : 2 ^ k ≤ c
      · have hceq : c = 2 ^ k + c0 := hdc.1 h
        rw [hceq, hadEntry_lower_add_pow k j c0 hc0]
      · exact congrArg (hadEntry k j) (hdc.2 h)
    have hlo : sumInt (2 ^ k) (fun j => hadEntry (k + 1) j r * hadEntry (k + 1) j c) =
               sumInt (2 ^ k) (fun j => hadEntry k j r0 * hadEntry k j c0) := by
      apply sumInt_congr
      intro j hj
      rw [hadEntry_succ, hadEntry_succ, Nat.testBit_lt_two_pow hj, hr_low j hj, hc_low j hj]
      simp
    let sgn : Int := (if r.testBit k then -1 else 1) * (if c.testBit k then -1 else 1)
    have hhi : sumInt (2 ^ k) (fun j => hadEntry (k + 1) (2 ^ k + j) r * hadEntry (k + 1) (2 ^ k + j) c) =
               sgn * sumInt (2 ^ k) (fun j => hadEntry k j r0 * hadEntry k j c0) := by
      rw [← sumInt_const_mul]
      apply sumInt_congr
      intro j hj
      rw [hadEntry_succ, hadEntry_succ]
      have htb : (2 ^ k + j).testBit k = true := by
        rw [Nat.add_comm, testBit_add_two_pow_of_lt k j k hj]; simp
      rw [htb, Bool.true_and, Bool.true_and]
      rw [hadEntry_symm k (2 ^ k + j) r, hadEntry_lower_add_pow k r j hj, hadEntry_symm k r j]
      rw [hadEntry_symm k (2 ^ k + j) c, hadEntry_lower_add_pow k c j hj, hadEntry_symm k c j]
      rw [hr_low j hj, hc_low j hj]
      dsimp only [sgn]
      cases r.testBit k <;> cases c.testBit k <;> simp [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    rw [hlo, hhi, ih r0 c0 hr0 hc0]
    by_cases hrc : r = c
    · subst hrc
      have hsgn : sgn = 1 := by dsimp only [sgn]; cases r.testBit k <;> decide
      simp only [ite_true, hsgn, Int.one_mul]
      omega
    · simp only [hrc, ite_false]
      by_cases h0 : r0 = c0
      · have hdiff : r.testBit k ≠ c.testBit k := by
          rw [hrb, hcb]; intro h; apply hrc
          have hmod : r % 2 ^ k = c % 2 ^ k := h0
          by_cases hr2 : 2 ^ k ≤ r <;> by_cases hc2 : 2 ^ k ≤ c
          · rw [hdr.1 hr2, hdc.1 hc2, hmod]
          · simp [hr2, hc2] at h
          · simp [hr2, hc2] at h
          · rw [hdr.2 hr2, hdc.2 hc2, hmod]
        have hsgn : sgn = -1 := by
          dsimp only [sgn]
          cases h1 : r.testBit k <;> cases h2 : c.testBit k
          · rw [h1, h2] at hdiff; exact absurd rfl hdiff
          · rfl
          · rfl
          · rw [h1, h2] at hdiff; exact absurd rfl hdiff
        simp only [h0, ite_true, hsgn]
        omega
      · simp only [h0, ite_false, Int.mul_zero, Int.add_zero]

/-- **`H16^T * H16 = 16 * I`** (exact involution up to scaling for all `r, c < 16`). -/
theorem H16_transpose_mul_self (r c : Nat) (hr : r < 16) (hc : c < 16) :
    sumInt 16 (fun j => hadEntry 4 j r * hadEntry 4 j c) = if r = c then 16 else 0 :=
  sylvester_orthogonality 4 r c hr hc

/-- **`H128^T * H128 = 128 * I`** (exact involution up to scaling for all `r, c < 128`). -/
theorem H128_transpose_mul_self (r c : Nat) (hr : r < 128) (hc : c < 128) :
    sumInt 128 (fun j => hadEntry 7 j r * hadEntry 7 j c) = if r = c then 128 else 0 :=
  sylvester_orthogonality 7 r c hr hc

/-- Matrix-vector product `(H_{2^k} * x)_r`. -/
def hadMulVec (k : Nat) (x : Nat → Int) (r : Nat) : Int :=
  sumInt (2 ^ k) (fun c => hadEntry k r c * x c)

/-- **Involution theorem**: `H_{2^k} (H_{2^k} x) = 2^k * x` for ALL `k`, ALL `x`, ALL `r < 2^k`. -/
theorem hadMulVec_involution (k : Nat) (x : Nat → Int) (r : Nat) (hr : r < 2 ^ k) :
    hadMulVec k (hadMulVec k x) r = (2 ^ k : Int) * x r := by
  unfold hadMulVec
  have h1 : sumInt (2 ^ k) (fun j => hadEntry k r j * sumInt (2 ^ k) (fun c => hadEntry k j c * x c)) =
            sumInt (2 ^ k) (fun j => sumInt (2 ^ k) (fun c => hadEntry k r j * (hadEntry k j c * x c))) := by
    apply sumInt_congr; intro j _; rw [← sumInt_const_mul]
  rw [h1, sumInt_swap]
  have h2 : sumInt (2 ^ k) (fun c => sumInt (2 ^ k) (fun j => hadEntry k r j * (hadEntry k j c * x c))) =
            sumInt (2 ^ k) (fun c => (if c = r then (2 ^ k : Int) * x r else 0)) := by
    apply sumInt_congr; intro c hc
    have hpull : sumInt (2 ^ k) (fun j => hadEntry k r j * (hadEntry k j c * x c)) =
                 sumInt (2 ^ k) (fun j => hadEntry k j r * hadEntry k j c) * x c := by
      rw [← sumInt_mul_const]
      apply sumInt_congr; intro j _
      rw [hadEntry_symm k r j, Int.mul_assoc]
    rw [hpull, sylvester_orthogonality k r c hr hc]
    by_cases hcr : c = r
    · subst hcr; simp
    · simp [hcr, Ne.symm hcr]
  rw [h2, sumInt_single (2 ^ k) r hr]

theorem H16_involution (x : Nat → Int) (r : Nat) (hr : r < 16) :
    hadMulVec 4 (hadMulVec 4 x) r = 16 * x r :=
  hadMulVec_involution 4 x r hr

theorem H128_involution (x : Nat → Int) (r : Nat) (hr : r < 128) :
    hadMulVec 7 (hadMulVec 7 x) r = 128 * x r :=
  hadMulVec_involution 7 x r hr

/-! ## 2. Exact Metal `simd_shuffle_xor` Butterfly Algebra (`H16` & `H128`) -/

/-- One Metal `simd_shuffle_xor(v, 1 << b)` butterfly stage:
    `v'(i) = (i & 2^b) == 0 ? v(i) + v(i ^ 2^b) : v(i ^ 2^b) - v(i)`
    (`project_rows_source.zig:20-23`, `kernels_source_f16.zig:991-995, 1042-1052, 1088-1092`). -/
def butterflyStage (b : Nat) (v : Nat → Int) : Nat → Int := fun i =>
  let bit := 2 ^ b
  let p := v (i ^^^ bit)
  if !i.testBit b then v i + p else p - v i

/-- `(i &&& 2^b) == 0` is identical to `!i.testBit b`. -/
theorem and_two_pow_eq_zero_iff_testBit (i b : Nat) :
    ((i &&& 2 ^ b) == 0) = !i.testBit b := by
  cases h : i.testBit b
  · simp only [Bool.not_false, beq_iff_eq]
    apply Nat.eq_of_testBit_eq; intro j
    rw [Nat.testBit_and, Nat.testBit_two_pow, Nat.zero_testBit]
    by_cases hj : j = b
    · subst hj; simp [h]
    · simp [Ne.symm hj]
  · simp only [Bool.not_true, beq_eq_false_iff_ne]
    intro heq
    have := congrArg (fun x => x.testBit b) heq
    rw [Nat.testBit_and, Nat.testBit_two_pow, Nat.zero_testBit] at this
    simp [h] at this

/-- Sequential composition of stages `0, 1, ..., k-1`. -/
def butterflySeq : Nat → (Nat → Int) → (Nat → Int)
  | 0, x => x
  | k + 1, x => butterflyStage k (butterflySeq k x)

/-- Sequential composition of stages `offset, offset+1, ..., offset+m-1`. -/
def butterflyFrom (offset : Nat) : Nat → (Nat → Int) → (Nat → Int)
  | 0, x => x
  | m + 1, x => butterflyStage (offset + m) (butterflyFrom offset m x)

theorem xor_two_pow_lt (k i : Nat) (hi : i < 2 ^ k) :
    i ^^^ 2 ^ k = 2 ^ k + i := by
  have hdisj : 2 ^ k &&& i = 0 := by
    apply Nat.eq_of_testBit_eq; intro j
    rw [Nat.testBit_and, Nat.testBit_two_pow, Nat.zero_testBit]
    by_cases hj : j = k
    · subst hj; simp [Nat.testBit_lt_two_pow hi]
    · simp [Ne.symm hj]
  have hor : i ^^^ 2 ^ k = i ||| 2 ^ k := by
    apply Nat.eq_of_testBit_eq; intro j
    rw [Nat.testBit_xor, Nat.testBit_or, Nat.testBit_two_pow]
    by_cases hj : j = k
    · subst hj; simp [Nat.testBit_lt_two_pow hi]
    · simp [Ne.symm hj]
  rw [hor, Nat.or_comm, ← nat_add_eq_or_of_and_zero _ _ hdisj]

theorem xor_two_pow_ge (k i : Nat) (hi : i < 2 ^ k) :
    (2 ^ k + i) ^^^ 2 ^ k = i := by
  rw [← xor_two_pow_lt k i hi, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

/-- Shift-invariance of a single `butterflyStage b`. -/
theorem butterflyStage_shift (b offset i : Nat) (v : Nat → Int)
    (hob : offset.testBit b = false)
    (h1 : offset &&& i = 0) (h2 : offset &&& (i ^^^ 2 ^ b) = 0) :
    butterflyStage b v (offset + i) = butterflyStage b (fun j => v (offset + j)) i := by
  simp only [butterflyStage]
  have htb : (offset + i).testBit b = i.testBit b := by
    rw [testBit_add_of_and_zero offset i b h1, hob, Bool.false_or]
  have hxor : (offset + i) ^^^ 2 ^ b = offset + (i ^^^ 2 ^ b) := by
    rw [nat_add_eq_or_of_and_zero _ _ h1, nat_add_eq_or_of_and_zero _ _ h2]
    apply Nat.eq_of_testBit_eq; intro k
    rw [Nat.testBit_xor, Nat.testBit_or, Nat.testBit_or, Nat.testBit_xor, Nat.testBit_two_pow]
    by_cases hk : k = b
    · subst hk; simp [hob]
    · simp [Ne.symm hk]
  rw [htb, hxor]

/-- Shift-invariance of `butterflySeq m` under any `2^m`-aligned `offset`. -/
theorem butterflySeq_shift (m : Nat) :
    ∀ (v : Nat → Int) (offset : Nat), (∀ b < m, offset.testBit b = false) →
    ∀ (i : Nat), i < 2 ^ m →
    butterflySeq m v (offset + i) = butterflySeq m (fun j => v (offset + j)) i := by
  induction m with
  | zero => intro v offset _ i _; rfl
  | succ m' ihm =>
    intro v offset ho i hi
    simp only [butterflySeq]
    have hdisj : ∀ u < 2 ^ (m' + 1), offset &&& u = 0 := fun u hu => by
      apply Nat.eq_of_testBit_eq; intro b
      rw [Nat.testBit_and, Nat.zero_testBit]
      by_cases hb : b < m' + 1
      · simp [ho b hb]
      · have hle : 2 ^ (m' + 1) ≤ 2 ^ b := Nat.pow_le_pow_right (by omega) (by omega)
        simp [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hu hle)]
    have hix_lt : i ^^^ 2 ^ m' < 2 ^ (m' + 1) := by
      have hpow : 2 ^ (m' + 1) = 2 * 2 ^ m' := by rw [Nat.pow_succ, Nat.mul_comm]
      by_cases hlt : i < 2 ^ m'
      · rw [xor_two_pow_lt m' i hlt]; omega
      · have hi' : i = 2 ^ m' + (i - 2 ^ m') := by omega
        have hrem : i - 2 ^ m' < 2 ^ m' := by omega
        rw [hi', xor_two_pow_ge m' (i - 2 ^ m') hrem]; omega
    rw [butterflyStage_shift m' offset i (butterflySeq m' v) (ho m' (by omega)) (hdisj i hi) (hdisj _ hix_lt)]
    have hagree : ∀ u < 2 ^ (m' + 1),
        butterflySeq m' v (offset + u) = butterflySeq m' (fun j => v (offset + j)) u := by
      intro u hu
      have hpow : 2 ^ (m' + 1) = 2 * 2 ^ m' := by rw [Nat.pow_succ, Nat.mul_comm]
      by_cases hum : u < 2 ^ m'
      · exact ihm v offset (fun b hb => ho b (by omega)) u hum
      · have hu' : u = 2 ^ m' + (u - 2 ^ m') := by omega
        have hrem : u - 2 ^ m' < 2 ^ m' := by omega
        have ho2 : ∀ b < m', (offset + 2 ^ m').testBit b = false := by
          intro b hb
          have hdm : offset &&& 2 ^ m' = 0 := by
            apply Nat.eq_of_testBit_eq; intro j
            rw [Nat.testBit_and, Nat.testBit_two_pow, Nat.zero_testBit]
            by_cases hj : j = m'
            · rw [hj]; simp [ho m' (by omega)]
            · simp [Ne.symm hj]
          rw [testBit_add_of_and_zero _ _ _ hdm, ho b (by omega), Nat.testBit_two_pow]
          simp [show m' ≠ b by omega]
        have h1 := ihm v (offset + 2 ^ m') ho2 (u - 2 ^ m') hrem
        have h2 := ihm (fun j => v (offset + j)) (2 ^ m')
          (fun b hb => by rw [Nat.testBit_two_pow]; simp [show m' ≠ b by omega]) (u - 2 ^ m') hrem
        have hfun : (fun j => v (offset + 2 ^ m' + j)) = (fun j => v (offset + (2 ^ m' + j))) := by
          funext j; congr 1; omega
        rw [hu', show offset + (2 ^ m' + (u - 2 ^ m')) = offset + 2 ^ m' + (u - 2 ^ m') by omega, h1, hfun, ← h2]
    simp only [butterflyStage]
    rw [hagree i hi, hagree (i ^^^ 2 ^ m') hix_lt]

/-- **MAIN HADAMARD THEOREM 2 (`butterflySeq_eq_hadMulVec`)**:
    The `k`-stage Metal `simd_shuffle_xor` butterfly (`bit = 1, 2, ..., 2^(k-1)`) computes
    the EXACT Sylvester Hadamard matrix product `H_{2^k} * x` for ALL `k`, ALL `x`, ALL `r < 2^k`. -/
theorem butterflySeq_eq_hadMulVec (k : Nat) (x : Nat → Int) (r : Nat) (hr : r < 2 ^ k) :
    butterflySeq k x r = hadMulVec k x r := by
  induction k generalizing x r with
  | zero =>
    have hr0 : r = 0 := by omega
    subst hr0
    simp [butterflySeq, hadMulVec, sumInt, hadEntry, bitParity]
  | succ k ih =>
    simp only [butterflySeq, butterflyStage]
    have hpow : 2 ^ (k + 1) = 2 * 2 ^ k := by rw [Nat.pow_succ, Nat.mul_comm]
    unfold hadMulVec
    rw [hpow, sumInt_two_mul]
    have ho : ∀ b < k, (2 ^ k).testBit b = false := fun b hb => by
      rw [Nat.testBit_two_pow]; simp [show k ≠ b by omega]
    by_cases hlt : r < 2 ^ k
    · rw [Nat.testBit_lt_two_pow hlt]
      simp only [Bool.not_false, ite_true]
      rw [xor_two_pow_lt k r hlt]
      rw [butterflySeq_shift k x (2 ^ k) ho r hlt]
      rw [ih x r hlt, ih (fun j => x (2 ^ k + j)) r hlt]
      unfold hadMulVec
      have hlo : sumInt (2 ^ k) (fun c => hadEntry k r c * x c) =
                 sumInt (2 ^ k) (fun c => hadEntry (k + 1) r c * x c) := by
        apply sumInt_congr; intro c _
        rw [hadEntry_succ, Nat.testBit_lt_two_pow hlt]; simp
      have hhi : sumInt (2 ^ k) (fun c => hadEntry k r c * x (2 ^ k + c)) =
                 sumInt (2 ^ k) (fun c => hadEntry (k + 1) r (2 ^ k + c) * x (2 ^ k + c)) := by
        apply sumInt_congr; intro c hc
        rw [hadEntry_succ, Nat.testBit_lt_two_pow hlt, hadEntry_lower_add_pow k r c hc]; simp
      rw [hlo, hhi]
    · let r0 := r - 2 ^ k
      have hr0 : r0 < 2 ^ k := by omega
      have hreq : r = 2 ^ k + r0 := by omega
      have htb : r.testBit k = true := by
        rw [hreq, Nat.add_comm, testBit_add_two_pow_of_lt k r0 k hr0]; simp
      rw [htb]
      simp only [Bool.not_true, Bool.false_eq_true, ite_false]
      have hxor : r ^^^ 2 ^ k = r0 := by rw [hreq, xor_two_pow_ge k r0 hr0]
      rw [hxor, hreq, butterflySeq_shift k x (2 ^ k) ho r0 hr0]
      rw [ih x r0 hr0, ih (fun j => x (2 ^ k + j)) r0 hr0]
      unfold hadMulVec
      have hlo : sumInt (2 ^ k) (fun c => hadEntry k r0 c * x c) =
                 sumInt (2 ^ k) (fun c => hadEntry (k + 1) (2 ^ k + r0) c * x c) := by
        apply sumInt_congr; intro c hc
        rw [hadEntry_succ, Nat.testBit_lt_two_pow hc, Bool.and_false]
        rw [hadEntry_symm k (2 ^ k + r0) c, hadEntry_lower_add_pow k c r0 hr0, hadEntry_symm k c r0]
        simp
      have hhi : -sumInt (2 ^ k) (fun c => hadEntry k r0 c * x (2 ^ k + c)) =
                 sumInt (2 ^ k) (fun c => hadEntry (k + 1) (2 ^ k + r0) (2 ^ k + c) * x (2 ^ k + c)) := by
        have hneg : -sumInt (2 ^ k) (fun c => hadEntry k r0 c * x (2 ^ k + c)) =
                    (-1 : Int) * sumInt (2 ^ k) (fun c => hadEntry k r0 c * x (2 ^ k + c)) := by omega
        rw [hneg, ← sumInt_const_mul]
        apply sumInt_congr; intro c hc
        rw [hadEntry_succ]
        have htr : (2 ^ k + r0).testBit k = true := by rw [Nat.add_comm, testBit_add_two_pow_of_lt k r0 k hr0]; simp
        have htc : (2 ^ k + c).testBit k = true := by rw [Nat.add_comm, testBit_add_two_pow_of_lt k c k hc]; simp
        rw [htr, htc, hadEntry_lower_add_pow k (2 ^ k + r0) c hc]
        rw [hadEntry_symm k (2 ^ k + r0) c, hadEntry_lower_add_pow k c r0 hr0, hadEntry_symm k c r0]
        simp [Int.neg_mul]
      dsimp only at hlo hhi ⊢
      rw [hlo, ← hhi]; omega

/-- **Stage Commutativity**: Any two distinct butterfly stages commute! -/
theorem butterflyStage_comm (b1 b2 : Nat) (hne : b1 ≠ b2) (v : Nat → Int) (i : Nat) :
    butterflyStage b1 (butterflyStage b2 v) i = butterflyStage b2 (butterflyStage b1 v) i := by
  simp only [butterflyStage]
  have htb1 : (i ^^^ 2 ^ b2).testBit b1 = i.testBit b1 := by
    rw [Nat.testBit_xor, Nat.testBit_two_pow]; simp [Ne.symm hne]
  have htb2 : (i ^^^ 2 ^ b1).testBit b2 = i.testBit b2 := by
    rw [Nat.testBit_xor, Nat.testBit_two_pow]; simp [hne]
  have hxor : (i ^^^ 2 ^ b1) ^^^ 2 ^ b2 = (i ^^^ 2 ^ b2) ^^^ 2 ^ b1 := by
    rw [Nat.xor_assoc, Nat.xor_comm (2 ^ b1) (2 ^ b2), ← Nat.xor_assoc]
  rw [htb1, htb2, hxor]
  cases i.testBit b1 <;> cases i.testBit b2 <;> simp <;> omega

/-! ## 3. Exact Verification of Metal `H16`, `exl3_h128` (Strided), and `exl3_finish4` (Contiguous) -/

/-- Metal 4-stage `simd_shuffle_xor` butterfly (`bit = 1, 2, 4, 8`) on 16 lanes = EXACT `H16 * x`. -/
def metalH16 (x : Nat → Int) : Nat → Int :=
  butterflyStage 3 (butterflyStage 2 (butterflyStage 1 (butterflyStage 0 x)))

theorem metal_h16_eq_sylvester (x : Nat → Int) (r : Nat) (hr : r < 16) :
    metalH16 x r = hadMulVec 4 x r :=
  butterflySeq_eq_hadMulVec 4 x r hr

/-- Exact in-register `H4` butterfly on a 4-tuple `(v0, v1, v2, v3)`:
    `s0 = v0 + v1, s1 = v0 - v1, s2 = v2 + v3, s3 = v2 - v3; (s0 + s2, s1 + s3, s0 - s2, s1 - s3)`
    (`project_rows_source.zig:24-28, 34-35`, `kernels_source_f16.zig:989-990, 1053-1060, 1086-1087`). -/
def inRegH4 (v0 v1 v2 v3 : Int) : Fin 4 → Int
  | ⟨0, _⟩ => (v0 + v1) + (v2 + v3)
  | ⟨1, _⟩ => (v0 - v1) + (v2 - v3)
  | ⟨2, _⟩ => (v0 + v1) - (v2 + v3)
  | ⟨3, _⟩ => (v0 - v1) - (v2 - v3)

/-- Exact model of Metal `exl3_h128` (`project_rows_source.zig:19-29`, `PREPARE_SOURCE`, `MID_SOURCE`, `REDUCE_SOURCE`):
    Strided layout: lane `l ∈ 0..31` holds `(x[l], x[l+32], x[l+64], x[l+96])`;
    runs 5 `simd_shuffle_xor` stages (`bit = 1, 2, 4, 8, 16`) on each component, then `inRegH4`. -/
def metalExl3H128 (x : Nat → Int) (idx : Nat) : Int :=
  let q := idx / 32
  let l := idx % 32
  let shuf := fun c => butterflySeq 5 (fun lane => x (c * 32 + lane)) l
  inRegH4 (shuf 0) (shuf 1) (shuf 2) (shuf 3) ⟨q % 4, Nat.mod_lt q (by omega)⟩

/-- Exact model of Metal `exl3_finish4` / `FINISH_SOURCE` / `PREPARE_I8_SOURCE` / `denseI8FastFusedSource`
    (`project_rows_source.zig:31-41`, `kernels_source_f16.zig:1085-1093`, `kernels_source_i8.zig:473-480, 1126-1133`):
    Contiguous layout: lane `l ∈ 0..31` holds `(x[4*l], x[4*l+1], x[4*l+2], x[4*l+3])`;
    runs `inRegH4` FIRST, then 5 `simd_shuffle_xor` stages (`bit = 1, 2, 4, 8, 16`) across `lane`. -/
def metalExl3Finish4 (x : Nat → Int) (idx : Nat) : Int :=
  let l := idx / 4
  let q := idx % 4
  let h4Lane := fun lane =>
    inRegH4 (x (4 * lane)) (x (4 * lane + 1)) (x (4 * lane + 2)) (x (4 * lane + 3))
      ⟨q, Nat.mod_lt idx (by omega)⟩
  butterflySeq 5 h4Lane l

/-- Helper: `inRegH4` on bits `(5, 6)` is literally `butterflyStage 6 (butterflyStage 5 v)`. -/
theorem inRegH4_eq_stages_5_6 (v : Nat → Int) (idx : Nat) (hidx : idx < 128) :
    let q := idx / 32
    let l := idx % 32
    inRegH4 (v l) (v (32 + l)) (v (64 + l)) (v (96 + l)) ⟨q % 4, Nat.mod_lt q (by omega)⟩ =
    butterflyStage 6 (butterflyStage 5 v) idx := by
  have hq : idx / 32 = 0 ∨ idx / 32 = 1 ∨ idx / 32 = 2 ∨ idx / 32 = 3 := by omega
  have hb5 : ∀ n < 128, n.testBit 5 = decide ((n / 32) % 2 = 1) := fun n _ => by
    rw [Nat.testBit_eq_decide_div_mod_eq]
  have hb6 : ∀ n < 128, n.testBit 6 = decide (64 ≤ n) := fun n hn => by
    rw [Nat.testBit_eq_decide_div_mod_eq]
    have : n / 64 = 0 ∨ n / 64 = 1 := by omega
    rcases this with h0 | h1
    · simp [h0]; omega
    · simp [h1]; omega
  simp only [butterflyStage]
  have h5_0 : ∀ l < 32, l ^^^ 32 = 32 + l := fun l hl => xor_two_pow_lt 5 l hl
  have h5_1 : ∀ l < 32, (32 + l) ^^^ 32 = l := fun l hl => xor_two_pow_ge 5 l hl
  have h6_0 : ∀ n < 64, n ^^^ 64 = 64 + n := fun n hn => xor_two_pow_lt 6 n hn
  have h6_1 : ∀ n < 64, (64 + n) ^^^ 64 = n := fun n hn => xor_two_pow_ge 6 n hn
  have h5_2 : ∀ l < 32, (64 + l) ^^^ 32 = 96 + l := fun l hl => by
    have h0 : 64 &&& l = 0 := by
      apply Nat.eq_of_testBit_eq; intro b
      rw [Nat.testBit_and, Nat.zero_testBit]
      have h64 : (64 : Nat) = 2 ^ 6 := rfl
      rw [h64, Nat.testBit_two_pow]
      by_cases hb : b = 6
      · rw [hb]; simp [Nat.testBit_lt_two_pow (show l < 2 ^ 6 by omega)]
      · simp [Ne.symm hb]
    have h1 : 64 &&& (32 + l) = 0 := by
      apply Nat.eq_of_testBit_eq; intro b
      rw [Nat.testBit_and, Nat.zero_testBit]
      have h64 : (64 : Nat) = 2 ^ 6 := rfl
      rw [h64, Nat.testBit_two_pow]
      by_cases hb : b = 6
      · rw [hb]; simp [Nat.testBit_lt_two_pow (show 32 + l < 2 ^ 6 by omega)]
      · simp [Ne.symm hb]
    have h96 : 96 + l = 64 + (32 + l) := by omega
    rw [h96, nat_add_eq_or_of_and_zero _ _ h0, nat_add_eq_or_of_and_zero _ _ h1, ← h5_0 l hl]
    apply Nat.eq_of_testBit_eq; intro b
    rw [Nat.testBit_xor, Nat.testBit_or, Nat.testBit_or, Nat.testBit_xor]
    have h32 : (32 : Nat) = 2 ^ 5 := rfl
    have h64 : (64 : Nat) = 2 ^ 6 := rfl
    rw [h32, h64, Nat.testBit_two_pow, Nat.testBit_two_pow]
    by_cases hb : b = 5
    · rw [hb]; simp
    · by_cases hb6 : b = 6
      · rw [hb6]; simp
      · simp [Ne.symm hb, Ne.symm hb6]
  have h5_3 : ∀ l < 32, (96 + l) ^^^ 32 = 64 + l := fun l hl => by
    rw [← h5_2 l hl, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
  let l := idx % 32
  have hl : l < 32 := Nat.mod_lt idx (by omega)
  rcases hq with h0 | h1 | h2 | h3
  · have hidx_eq : idx = l := by omega
    have hx6 : l ^^^ 64 = 64 + l := h6_0 l (by omega)
    rw [hidx_eq, hb6 l (by omega), hb5 l (by omega), hx6, hb5 (64 + l) (by omega), h5_0 l hl, h5_2 l hl]
    simp [inRegH4, show l / 32 = 0 by omega, show (64 + l) / 32 = 2 by omega, show ¬ 64 ≤ l by omega, show l % 32 = l by omega]
  · have hidx_eq : idx = 32 + l := by omega
    have hx6 : (32 + l) ^^^ 64 = 96 + l := by rw [h6_0 (32 + l) (by omega)]; omega
    rw [hidx_eq, hb6 (32 + l) (by omega), hb5 (32 + l) (by omega), hx6, hb5 (96 + l) (by omega), h5_1 l hl, h5_3 l hl]
    simp [inRegH4, show (32 + l) / 32 = 1 by omega, show (96 + l) / 32 = 3 by omega, show ¬ 64 ≤ 32 + l by omega, show (32 + l) % 32 = l by omega]
  · have hidx_eq : idx = 64 + l := by omega
    have hx6 : (64 + l) ^^^ 64 = l := h6_1 l (by omega)
    rw [hidx_eq, hb6 (64 + l) (by omega), hb5 (64 + l) (by omega), hx6, hb5 l (by omega), h5_0 l hl, h5_2 l hl]
    simp [inRegH4, show (64 + l) / 32 = 2 by omega, show l / 32 = 0 by omega, show 64 ≤ 64 + l by omega, show (64 + l) % 32 = l by omega]
  · have hidx_eq : idx = 96 + l := by omega
    have hx6 : (96 + l) ^^^ 64 = 32 + l := by
      have : 96 + l = 64 + (32 + l) := by omega
      rw [this, h6_1 (32 + l) (by omega)]
    rw [hidx_eq, hb6 (96 + l) (by omega), hb5 (96 + l) (by omega), hx6, hb5 (32 + l) (by omega), h5_1 l hl, h5_3 l hl]
    simp [inRegH4, show (96 + l) / 32 = 3 by omega, show (32 + l) / 32 = 1 by omega, show 64 ≤ 96 + l by omega, show (96 + l) % 32 = l by omega]

/-- Helper: `inRegH4` on bits `(0, 1)` is literally `butterflyStage 1 (butterflyStage 0 x)`. -/
theorem inRegH4_eq_stages_0_1 (x : Nat → Int) (l q : Nat) (hq : q < 4) :
    inRegH4 (x (4 * l)) (x (4 * l + 1)) (x (4 * l + 2)) (x (4 * l + 3)) ⟨q, hq⟩ =
    butterflyStage 1 (butterflyStage 0 x) (4 * l + q) := by
  have hdisj : ∀ r < 4, (4 * l) &&& r = 0 := fun r hr => by
    apply Nat.eq_of_testBit_eq; intro b
    rw [Nat.testBit_and, Nat.zero_testBit]
    by_cases hb : b < 2
    · have : (4 * l).testBit b = false := by
        rw [Nat.testBit_eq_decide_div_mod_eq]
        have : b = 0 ∨ b = 1 := by omega
        rcases this with rfl | rfl <;> simp <;> omega
      simp [this]
    · have h2 : r < 2 ^ b := Nat.lt_of_lt_of_le (show r < 2 ^ 2 by omega) (Nat.pow_le_pow_right (by omega) (by omega))
      simp [Nat.testBit_lt_two_pow h2]
  have hxor_r : ∀ r < 4, ∀ m < 4, (4 * l + r) ^^^ m = 4 * l + (r ^^^ m) := fun r hr m hm => by
    have hrm : r ^^^ m < 4 := by
      have : (BitVec.ofNat 2 r ^^^ BitVec.ofNat 2 m).toNat = r ^^^ m := by
        simp [BitVec.toNat_xor, Nat.mod_eq_of_lt hr, Nat.mod_eq_of_lt hm]
      rw [← this]; exact (BitVec.ofNat 2 r ^^^ BitVec.ofNat 2 m).isLt
    rw [nat_add_eq_or_of_and_zero _ _ (hdisj r hr), nat_add_eq_or_of_and_zero _ _ (hdisj (r ^^^ m) hrm)]
    apply Nat.eq_of_testBit_eq; intro b
    rw [Nat.testBit_xor, Nat.testBit_or, Nat.testBit_or, Nat.testBit_xor]
    by_cases hb : b < 2
    · have h4b : (4 * l).testBit b = false := by
        rw [Nat.testBit_eq_decide_div_mod_eq]
        have : b = 0 ∨ b = 1 := by omega
        rcases this with rfl | rfl <;> simp <;> omega
      simp [h4b]
    · have hm0 : m.testBit b = false :=
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (show m < 2 ^ 2 by omega) (Nat.pow_le_pow_right (by omega) (by omega)))
      simp [hm0]
  have htb_r : ∀ r < 4, ∀ b < 2, (4 * l + r).testBit b = r.testBit b := fun r hr b hb => by
    rw [testBit_add_of_and_zero _ _ _ (hdisj r hr)]
    have h4b : (4 * l).testBit b = false := by
      rw [Nat.testBit_eq_decide_div_mod_eq]
      have : b = 0 ∨ b = 1 := by omega
      rcases this with rfl | rfl <;> simp <;> omega
    simp [h4b]
  simp only [butterflyStage]
  have hqcases : q = 0 ∨ q = 1 ∨ q = 2 ∨ q = 3 := by omega
  rcases hqcases with rfl | rfl | rfl | rfl
  · rw [htb_r 0 (by omega) 1 (by omega), htb_r 0 (by omega) 0 (by omega),
      hxor_r 0 (by omega) 2 (by omega), show (0 : Nat) ^^^ 2 = 2 by decide,
      htb_r 2 (by omega) 0 (by omega), hxor_r 0 (by omega) 1 (by omega),
      hxor_r 2 (by omega) 1 (by omega)]
    simp [inRegH4]
  · rw [htb_r 1 (by omega) 1 (by omega), htb_r 1 (by omega) 0 (by omega),
      hxor_r 1 (by omega) 2 (by omega), show (1 : Nat) ^^^ 2 = 3 by decide,
      htb_r 3 (by omega) 0 (by omega), hxor_r 1 (by omega) 1 (by omega),
      hxor_r 3 (by omega) 1 (by omega)]
    simp [inRegH4, show Nat.testBit 1 1 = false by decide]
  · rw [htb_r 2 (by omega) 1 (by omega), htb_r 2 (by omega) 0 (by omega),
      hxor_r 2 (by omega) 2 (by omega), show (2 : Nat) ^^^ 2 = 0 by decide,
      htb_r 0 (by omega) 0 (by omega), hxor_r 2 (by omega) 1 (by omega),
      hxor_r 0 (by omega) 1 (by omega)]
    simp [inRegH4, show Nat.testBit 2 1 = true by decide]
  · rw [htb_r 3 (by omega) 1 (by omega), htb_r 3 (by omega) 0 (by omega),
      hxor_r 3 (by omega) 2 (by omega), show (3 : Nat) ^^^ 2 = 1 by decide,
      htb_r 1 (by omega) 0 (by omega), hxor_r 3 (by omega) 1 (by omega),
      hxor_r 1 (by omega) 1 (by omega)]
    simp [inRegH4, show Nat.testBit 3 1 = true by decide]

/-- **MAIN HADAMARD THEOREM 3 (`metal_exl3_h128_eq_H128`)**:
    Metal `exl3_h128` (`project_rows_source.zig:19-29`, `PREPARE_SOURCE`, `MID_SOURCE`, `REDUCE_SOURCE`)
    computes the EXACT Sylvester Hadamard matrix product `H128 * x`. -/
theorem metal_exl3_h128_eq_H128 (x : Nat → Int) (idx : Nat) (hidx : idx < 128) :
    metalExl3H128 x idx = hadMulVec 7 x idx := by
  rw [← butterflySeq_eq_hadMulVec 7 x idx hidx]
  unfold metalExl3H128
  dsimp only
  change inRegH4
      (butterflySeq 5 (fun lane => x (0 * 32 + lane)) (idx % 32))
      (butterflySeq 5 (fun lane => x (1 * 32 + lane)) (idx % 32))
      (butterflySeq 5 (fun lane => x (2 * 32 + lane)) (idx % 32))
      (butterflySeq 5 (fun lane => x (3 * 32 + lane)) (idx % 32))
      ⟨idx / 32 % 4, Nat.mod_lt (idx / 32) (by omega)⟩ =
    butterflyStage 6 (butterflyStage 5 (butterflySeq 5 x)) idx
  rw [← inRegH4_eq_stages_5_6 (butterflySeq 5 x) idx hidx]
  have hcomp : ∀ c < 4, ∀ l < 32,
      butterflySeq 5 (fun lane => x (c * 32 + lane)) l = butterflySeq 5 x (c * 32 + l) := by
    intro c _ l hl
    have ho : ∀ b < 5, (c * 32).testBit b = false := fun b hb => by
      rw [Nat.testBit_eq_decide_div_mod_eq]
      have hdiv : 2 ^ b ∣ 32 := by
        have : 32 = 2 ^ b * 2 ^ (5 - b) := by rw [← Nat.pow_add, Nat.add_sub_cancel' (by omega)]
        exact ⟨2 ^ (5 - b), this⟩
      have hmod : c * 32 / 2 ^ b = c * (32 / 2 ^ b) := Nat.mul_div_assoc c hdiv
      have hev : (32 / 2 ^ b) % 2 = 0 := by
        have : b = 0 ∨ b = 1 ∨ b = 2 ∨ b = 3 ∨ b = 4 := by omega
        rcases this with rfl | rfl | rfl | rfl | rfl <;> decide
      rw [hmod, Nat.mul_mod, hev]; simp
    exact (butterflySeq_shift 5 x (c * 32) ho l hl).symm
  have hl : idx % 32 < 32 := Nat.mod_lt idx (by omega)
  have h0 := hcomp 0 (by omega) (idx % 32) hl
  have h1 := hcomp 1 (by omega) (idx % 32) hl
  have h2 := hcomp 2 (by omega) (idx % 32) hl
  have h3 := hcomp 3 (by omega) (idx % 32) hl
  rw [h0, h1, h2, h3]
  simp only [Nat.zero_mul, Nat.zero_add, Nat.one_mul, show 2 * 32 = 64 by decide, show 3 * 32 = 96 by decide]

/-- Helper: shifting a single `butterflyStage` across a `4 * lane + q` stride equals `butterflyStage (b + 2)`. -/
theorem butterflyStage_stride4 (b q : Nat) (hq : q < 4) (v : Nat → Int) (l : Nat) :
    butterflyStage b (fun lane => v (4 * lane + q)) l =
    butterflyStage (b + 2) v (4 * l + q) := by
  simp only [butterflyStage]
  have hq_lt : ∀ k ≥ 2, q.testBit k = false := fun k hk =>
    Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (show q < 2 ^ 2 by omega) (Nat.pow_le_pow_right (by omega) hk))
  have hdisj : ∀ a, (4 * a) &&& q = 0 := fun a => by
    apply Nat.eq_of_testBit_eq; intro k
    rw [Nat.testBit_and, Nat.zero_testBit]
    by_cases hk : k < 2
    · have : (4 * a).testBit k = false := by
        rw [Nat.testBit_eq_decide_div_mod_eq]
        have : k = 0 ∨ k = 1 := by omega
        rcases this with rfl | rfl <;> simp <;> omega
      simp [this]
    · simp [hq_lt k (by omega)]
  have htb : (4 * l + q).testBit (b + 2) = l.testBit b := by
    rw [testBit_add_of_and_zero _ _ _ (hdisj l), hq_lt (b + 2) (by omega), Bool.or_false,
      Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
    have hpow : 2 ^ (b + 2) = 4 * 2 ^ b := by rw [Nat.pow_add, Nat.mul_comm]
    rw [hpow, Nat.mul_div_mul_left _ _ (by omega)]
  have hxor : (4 * l + q) ^^^ 2 ^ (b + 2) = 4 * (l ^^^ 2 ^ b) + q := by
    rw [nat_add_eq_or_of_and_zero _ _ (hdisj l), nat_add_eq_or_of_and_zero _ _ (hdisj (l ^^^ 2 ^ b))]
    apply Nat.eq_of_testBit_eq; intro k
    rw [Nat.testBit_xor, Nat.testBit_or, Nat.testBit_or]
    by_cases hk : k < 2
    · have h4l : (4 * l).testBit k = false := by
        rw [Nat.testBit_eq_decide_div_mod_eq]
        have : k = 0 ∨ k = 1 := by omega
        rcases this with rfl | rfl <;> simp <;> omega
      have h4x : (4 * (l ^^^ 2 ^ b)).testBit k = false := by
        rw [Nat.testBit_eq_decide_div_mod_eq]
        have : k = 0 ∨ k = 1 := by omega
        rcases this with rfl | rfl <;> simp <;> omega
      rw [h4l, h4x, Bool.false_or, Nat.testBit_two_pow]
      simp [show b + 2 ≠ k by omega]
    · simp only [hq_lt k (by omega), Bool.or_false]
      have h4tb : ∀ a, (4 * a).testBit k = a.testBit (k - 2) := fun a => by
        rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
        have hpow : 2 ^ k = 4 * 2 ^ (k - 2) := by
          calc 2 ^ k = 2 ^ ((k - 2) + 2) := by congr 1; omega
            _ = 2 ^ (k - 2) * 2 ^ 2 := Nat.pow_add 2 (k - 2) 2
            _ = 4 * 2 ^ (k - 2) := Nat.mul_comm _ _
        rw [hpow, Nat.mul_div_mul_left _ _ (by omega)]
      rw [h4tb l, h4tb (l ^^^ 2 ^ b), Nat.testBit_xor, Nat.testBit_two_pow, Nat.testBit_two_pow]
      have heq : decide (b + 2 = k) = decide (b = k - 2) := by
        by_cases h : b + 2 = k
        · rw [decide_eq_true h, decide_eq_true (show b = k - 2 by omega)]
        · rw [decide_eq_false h, decide_eq_false (show b ≠ k - 2 by omega)]
      rw [heq]
  rw [htb, hxor]

/-- **MAIN HADAMARD THEOREM 4 (`metal_exl3_finish4_eq_H128`)**:
    Metal `exl3_finish4` / `FINISH_SOURCE` / `PREPARE_I8_SOURCE` / `denseI8FastFusedSource`
    (contiguous `4*lane + {0..3}` layout: `inRegH4` then 5 `simd_shuffle_xor` stages)
    computes the EXACT Sylvester Hadamard matrix product `H128 * x`. -/
theorem metal_exl3_finish4_eq_H128 (x : Nat → Int) (idx : Nat) (hidx : idx < 128) :
    metalExl3Finish4 x idx = hadMulVec 7 x idx := by
  rw [← butterflySeq_eq_hadMulVec 7 x idx hidx]
  unfold metalExl3Finish4
  dsimp only
  let q := idx % 4
  have hq : q < 4 := Nat.mod_lt idx (by omega)
  let v2 := butterflyStage 1 (butterflyStage 0 x)
  have hh4 : (fun lane => inRegH4 (x (4 * lane)) (x (4 * lane + 1)) (x (4 * lane + 2)) (x (4 * lane + 3)) ⟨idx % 4, Nat.mod_lt idx (by omega)⟩) =
             (fun lane => v2 (4 * lane + q)) := by
    funext lane
    exact inRegH4_eq_stages_0_1 x lane q hq
  rw [hh4]
  have hiter : ∀ (m : Nat) (v : Nat → Int) (l : Nat),
      butterflySeq m (fun lane => v (4 * lane + q)) l =
      butterflyFrom 2 m v (4 * l + q) := by
    intro m
    induction m with
    | zero => intro v l; rfl
    | succ m' ih =>
      intro v l
      simp only [butterflySeq, butterflyFrom]
      have hfn : butterflySeq m' (fun lane => v (4 * lane + q)) =
                 fun lane => butterflyFrom 2 m' v (4 * lane + q) := by
        funext lane; exact ih v lane
      rw [hfn, butterflyStage_stride4 m' q hq, Nat.add_comm 2 m']
  rw [hiter 5 v2 (idx / 4)]
  have hidx_eq : 4 * (idx / 4) + q = idx := by omega
  rw [hidx_eq]
  rfl

/-- **OPTIMIZATION O-8 CERTIFICATE (`metal_h128_strided_eq_contiguous`)**:
    `exl3_h128` (strided `l + 32*q`) and `exl3_finish4` (coalesced `4*l + q`) compute the
    EXACT SAME linear operator `H128` for EVERY input vector `x` and EVERY index `i < 128`!
    This formally certifies converting `PREPARE_SOURCE`, `MID_SOURCE`, `MID_MULTI_SOURCE`, and
    `REDUCE_SOURCE` (`kernels_source_f16.zig:1037-1360`) from 4x strided scalar loads/shuffles
    to coalesced `half4`/`float4` loads & `float4` `simd_shuffle_xor` (matching `FINISH_SOURCE`
    and `PREPARE_I8_SOURCE`). -/
theorem metal_h128_strided_eq_contiguous (x : Nat → Int) (i : Nat) (hi : i < 128) :
    metalExl3H128 x i = metalExl3Finish4 x i := by
  rw [metal_exl3_h128_eq_H128 x i hi, metal_exl3_finish4_eq_H128 x i hi]

/-! ## 4. Exact EXL3 Hadamard Bilinear Reconstruction Identity (`expert_trellis.zig:777-901`) -/

/-- Parametric bilinear identity connecting `project` (`((x ⊙ suh) H) W_inner H ⊙ svh`) and
    `reconstructPublic` (`W_pub = diag(suh) H W_inner H diag(svh)`) for any dimension `N` and
    symmetric matrix `H` (`H r c = H c r`). -/
theorem exl3_project_eq_reconstructPublic_gen
    (N : Nat) (H : Nat → Nat → Int) (hSymm : ∀ a b, H a b = H b a)
    (x suh svh : Nat → Int) (W : Nat → Nat → Int) (o : Nat) :
    let prep := fun k => sumInt N (fun i => H k i * (x i * suh i))
    let inner := fun m => sumInt N (fun k => prep k * W k m)
    let proj_o := sumInt N (fun m => H o m * inner m) * svh o
    let w_pub := fun i o' =>
      suh i * (sumInt N (fun m => H o' m * sumInt N (fun k => H i k * W k m))) * svh o'
    let dense_o := sumInt N (fun i => x i * w_pub i o)
    proj_o = dense_o := by
  dsimp only
  rw [← sumInt_mul_const]
  have hL : sumInt N (fun m => H o m * sumInt N (fun k => sumInt N (fun i => H k i * (x i * suh i)) * W k m) * svh o) =
            sumInt N (fun i => sumInt N (fun m => sumInt N (fun k => H o m * (H k i * (x i * suh i) * W k m) * svh o))) := by
    have step1 : ∀ m, H o m * sumInt N (fun k => sumInt N (fun i => H k i * (x i * suh i)) * W k m) * svh o =
                      sumInt N (fun k => sumInt N (fun i => H o m * (H k i * (x i * suh i) * W k m) * svh o)) := by
      intro m
      rw [← sumInt_const_mul, ← sumInt_mul_const]
      apply sumInt_congr; intro k _
      rw [← sumInt_mul_const, ← sumInt_const_mul, ← sumInt_mul_const]
    rw [sumInt_congr N _ _ (fun m _ => step1 m)]
    have h2 : sumInt N (fun m => sumInt N (fun k => sumInt N (fun i => H o m * (H k i * (x i * suh i) * W k m) * svh o))) =
              sumInt N (fun m => sumInt N (fun i => sumInt N (fun k => H o m * (H k i * (x i * suh i) * W k m) * svh o))) := by
      apply sumInt_congr; intro m _; exact sumInt_swap N N _
    rw [h2, sumInt_swap]
  rw [hL]
  apply sumInt_congr; intro i _
  calc sumInt N (fun m => sumInt N (fun k => H o m * (H k i * (x i * suh i) * W k m) * svh o))
      = sumInt N (fun m => (x i * suh i) * (H o m * sumInt N (fun k => H i k * W k m) * svh o)) := by
          apply sumInt_congr; intro m _
          have hinner : ((x i * suh i) * H o m * svh o) * sumInt N (fun k => H i k * W k m) =
                        sumInt N (fun k => H o m * (H k i * (x i * suh i) * W k m) * svh o) := by
            rw [← sumInt_const_mul]
            apply sumInt_congr; intro k _
            rw [hSymm k i]; ac_rfl
          rw [← hinner]; ac_rfl
    _ = (x i * suh i) * sumInt N (fun m => H o m * sumInt N (fun k => H i k * W k m) * svh o) := by
          rw [sumInt_const_mul]
    _ = (x i * suh i) * (sumInt N (fun m => H o m * sumInt N (fun k => H i k * W k m)) * svh o) := by
          rw [sumInt_mul_const]
    _ = x i * (suh i * sumInt N (fun m => H o m * sumInt N (fun k => H i k * W k m)) * svh o) := by
          ac_rfl

/-- Instantiated to `N = 128`, `H = H128` (`expert_trellis.zig:777-901`). -/
theorem exl3_project_eq_reconstructPublic
    (x suh svh : Nat → Int) (W : Nat → Nat → Int) (o : Nat) :
    let prep := fun k => sumInt 128 (fun i => hadEntry 7 k i * (x i * suh i))
    let inner := fun m => sumInt 128 (fun k => prep k * W k m)
    let proj_o := sumInt 128 (fun m => hadEntry 7 o m * inner m) * svh o
    let w_pub := fun i o' =>
      suh i * (sumInt 128 (fun m => hadEntry 7 o' m * sumInt 128 (fun k => hadEntry 7 i k * W k m))) * svh o'
    let dense_o := sumInt 128 (fun i => x i * w_pub i o)
    proj_o = dense_o :=
  exl3_project_eq_reconstructPublic_gen 128 (hadEntry 7) (hadEntry_symm 7) x suh svh W o

/-! ## 5. Index Permutations & Threadgroup Bank-Conflict XOR Swizzles -/

/-- `LANE_ORDER_SLOT` (`kernels_source_f16.zig:21`): exact bijection on `0..31`! -/
def laneOrderSlot (lane : BitVec 5) : BitVec 5 :=
  (lane &&& 16#5) + (((lane &&& 7#5) >>> 1) <<< 2) + (((lane &&& 15#5) >>> 3) <<< 1) + (lane &&& 1#5)

theorem laneOrderSlot_bijective (a b : BitVec 5) (h : laneOrderSlot a = laneOrderSlot b) : a = b := by
  unfold laneOrderSlot at h
  bv_decide

/-- `tensorCorePerm` (`expert_trellis.zig:673-692`) as an exact 8-bit bitvector permutation:
    injective on `BitVec 8` (hence an exact bijection from `0..255` onto `0..255`). -/
def tensorCorePermBV (idx : BitVec 8) : BitVec 8 :=
  let thread := idx >>> 3
  let s := idx &&& 7#8
  let row0 := (thread &&& 3#8) <<< 1
  let col0 := thread >>> 2
  let r := row0 + (s &&& 1#8) + (((s >>> 1) &&& 1#8) <<< 3)
  let c := col0 + ((s >>> 2) <<< 3)
  (r <<< 4) ||| c

theorem tensorCorePerm_bijective (a b : BitVec 8) (h : tensorCorePermBV a = tensorCorePermBV b) : a = b := by
  unfold tensorCorePermBV at h
  bv_decide

/-- Metal threadgroup bank-conflict XOR swizzles — ALL proved exact involutions/bijections:
    1. `denseI8FastFusedSource` (`kernels_source_i8.zig:1114, 1125`): `chunk ^ ((r & 7) << 2)` on `0..31`.
    2. `ROWS_NAX_CHUNK_OPEN` (`project_rows_source.zig:146, 592`): `col ^ ((r & 7) << 3)` on `0..127`
       (preserves `half4` 4-element alignment: low 2 bits unchanged!).
    3. `ROWS_NAX_BODY` epilogue (`project_rows_source.zig:162, 612`):
       write `slot = (origin.x >> 2) ^ ((origin.y & 3) << 1)` and read `lane ^ ((r & 3) << 3)`
       are EXACT inverses at every `col ∈ 0..31` and `r ∈ 0..7`! -/
theorem tg_xor_swizzles_exact_involutions
    (chunk : BitVec 5) (col : BitVec 7) (r : BitVec 8)
    (ox : BitVec 5) (oy : BitVec 3) (c : BitVec 2) :
    let swz1 := (r &&& 7#8).truncate 5 <<< 2
    let swz2 := (r &&& 7#8).truncate 7 <<< 3
    ((chunk ^^^ swz1) ^^^ swz1 = chunk) ∧
    ((col ^^^ swz2) ^^^ swz2 = col) ∧
    ((col ^^^ swz2) &&& 3#7 = col &&& 3#7) ∧
    (let slot := (ox >>> 2) ^^^ ((oy.zeroExtend 5 &&& 3#5) <<< 1)
     let writtenCol := (slot <<< 2) ||| (c.zeroExtend 5)
     let origCol := (ox &&& 28#5) ||| (c.zeroExtend 5)
     (writtenCol ^^^ ((oy.zeroExtend 5 &&& 3#5) <<< 3)) = origCol) := by
  bv_decide

end Sushi.Spec1.Hadamard
