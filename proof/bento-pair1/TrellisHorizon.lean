import Std.Tactic.BVDecide

/-!
# PAIR1 `FP-WAVA` & `pin_pass` Exact State-Forgetting Horizon (`W = 16` and `W = 18`)

Formal verification (Lean 4.37.0, zero `sorry`, zero `axiom`) of the de Bruijn shift-register
trellis mixing / state-forgetting diameter for Sushi's `bento` PAIR1 encoder
(`src/encoder/pair_search.zig`, `src/encoder/pair_kernel.zig`, `src/encoder/encode.zig`).

Proves:
1. Exact telescoping sum of fractional PAIR1 fresh-bit steps `k(j) = ⌊(j+1)n/8⌋ - ⌊jn/8⌋`:
   `bitsShifted n p t = ⌊(p + t)n / 8⌋ - ⌊pn / 8⌋`, periodic mod 8, minimized at phase `p = 0`.
2. Exact bit-shift equivalence `(s <<< k) ||| (u % 2^k) = s * 2^k + (u % 2^k)` and closed-form
   multi-step rollout of `s' = ((s << k) | u) & ((1 << W) - 1)`.
3. **Exact Full-Window Forgetting & De Bruijn Diameter (`H_full(W, n) = ⌈8W / n⌉`)**:
   - Sufficiency: `bitsShifted n p t ≥ W → runReg W n p s0 us = runReg W n p s0' us` (100%
     independent of `s0`) AND every target state `< 2^W` is reachable from every `s0`.
   - Necessity (Tightness): `bitsShifted n p t < W → runReg W n p 0 us ≠ runReg W n p 1 us`
     AND some target state `< 2^W` is unreachable from `s0 = 0`.
   - Closed-form universal theorem: `(∀ p, bitsShifted n p t ≥ W) ↔ t ≥ ⌈8W / n⌉`.
4. **Exact Inter-Step Edge-State Diameter (`H_edge(W, n) = ⌈8W / n⌉ - 1`)**:
   Models the `(W - k_{p+t})`-bit Viterbi DP edge state (`pair_search.zig:131, 159-160`),
   proving `(∀ p, bitsShifted n p t ≥ W - k(p+t)) ↔ t ≥ ⌈8W / n⌉ - 1` (both sufficiency and
   tightness!).
5. Machine-checked exact `(H_edge, H_full)` horizon tables for BOTH `W = 16` and `W = 18` across
   all PAIR1 rates `n ∈ {24, 28, 32, 40, 44, 48, 56, 64}` (and all even `n ∈ [24, 64]`), plus
   exact certification of `beamSource`'s `beam_tail_len = 4` sufficiency for `n ≥ 40`.
-/

namespace BentoPair1.TrellisHorizon

/-! ## Part 1: PAIR1 Fractional Fresh-Bit Schedule (`pair_search.zig:16-20`) -/

/-- Fresh bits entering at pair step `j` for rate `n`: `⌊(j+1)n/8⌋ - ⌊jn/8⌋`. -/
def kstep (n j : Nat) : Nat :=
  ((j + 1) * n) / 8 - (j * n) / 8

/-- Total fresh bits shifted into the register over `t` consecutive steps starting at phase `p`. -/
def bitsShifted (n p : Nat) : Nat → Nat
  | 0 => 0
  | t + 1 => bitsShifted n p t + kstep n (p + t)

/-- `kstep` repeats with period 8 (`pair_search.zig:15-19`). -/
theorem kstep_period8 (n j : Nat) : kstep n (j + 8) = kstep n j := by
  unfold kstep
  have h1 : (j + 8 + 1) * n = (j + 1) * n + n * 8 := by
    rw [Nat.add_right_comm, Nat.add_mul, Nat.mul_comm 8 n]
  have h2 : (j + 8) * n = j * n + n * 8 := by
    rw [Nat.add_mul, Nat.mul_comm 8 n]
  rw [h1, h2, Nat.add_mul_div_right _ _ (by decide : 0 < 8),
      Nat.add_mul_div_right _ _ (by decide : 0 < 8)]
  omega

/-- Exact telescoping closed form: `∑_{i=0}^{t-1} k(p + i) = ⌊(p + t)n / 8⌋ - ⌊pn / 8⌋`. -/
theorem bitsShifted_eq_closed (n p t : Nat) :
    bitsShifted n p t = ((p + t) * n) / 8 - (p * n) / 8 := by
  induction t with
  | zero => simp [bitsShifted]
  | succ t ih =>
    simp only [bitsShifted, ih, kstep]
    have hle1 : (p * n) / 8 ≤ ((p + t) * n) / 8 :=
      Nat.div_le_div_right (Nat.mul_le_mul_right n (Nat.le_add_right p t))
    have hle2 : ((p + t) * n) / 8 ≤ ((p + t + 1) * n) / 8 :=
      Nat.div_le_div_right (Nat.mul_le_mul_right n (Nat.le_succ (p + t)))
    have hassoc : p + (t + 1) = p + t + 1 := by omega
    rw [hassoc]
    omega

theorem bitsShifted_phase0 (n t : Nat) : bitsShifted n 0 t = (t * n) / 8 := by
  rw [bitsShifted_eq_closed]; simp

/--
Phase 0 is ALWAYS the global minimum of `bitsShifted n p t` across all starting phases `p`:
`⌊tn / 8⌋ ≤ ⌊(p + t)n / 8⌋ - ⌊pn / 8⌋`.
-/
theorem bitsShifted_ge_phase0 (n p t : Nat) : (t * n) / 8 ≤ bitsShifted n p t := by
  rw [bitsShifted_eq_closed]
  have hmul : (p + t) * n = p * n + t * n := Nat.add_mul p t n
  rw [hmul]
  have hadd : p * n / 8 + t * n / 8 ≤ (p * n + t * n) / 8 := by omega
  omega

/-- Exact one-step recurrence for `bitsShifted`. -/
theorem bitsShifted_succ (n p t : Nat) :
    bitsShifted n p t + kstep n (p + t) = bitsShifted n p (t + 1) := rfl

/-! ## Part 2: `W`-Bit Shift-Register Trellis Transition & Exact Forgetting Theorem -/

/--
Bitwise-to-arithmetic equivalence for shift-and-or:
for `u < 2^k`, `(s <<< k) ||| u = s * 2^k + u`.
-/
theorem shiftLeft_or_eq_mul_add (s k u : Nat) (hu : u < 2 ^ k) :
    (s <<< k) ||| u = s * 2 ^ k + u := by
  rw [Nat.shiftLeft_eq]
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or, Nat.testBit_mul_two_pow]
  by_cases hi : i < k
  · have hge : ¬(k ≤ i) := by omega
    simp only [hge, decide_false, Bool.false_and, Bool.false_or]
    have hdiv : (s * 2 ^ k + u) / 2 ^ i = s * 2 ^ (k - i) + u / 2 ^ i := by
      have hpow : 2 ^ k = 2 ^ (k - i) * 2 ^ i := by
        rw [← Nat.pow_add, Nat.sub_add_cancel (Nat.le_of_lt hi)]
      rw [hpow, ← Nat.mul_assoc, Nat.mul_comm (s * 2 ^ (k - i)) (2 ^ i),
          Nat.mul_add_div (Nat.two_pow_pos i)]
    have heven : (s * 2 ^ (k - i)) % 2 = 0 := by
      have hpos : 1 ≤ k - i := by omega
      have hsub : k - i = k - i - 1 + 1 := by omega
      have hpow : 2 ^ (k - i) = 2 ^ (k - i - 1) * 2 := by
        calc 2 ^ (k - i) = 2 ^ (k - i - 1 + 1) := congrArg (2 ^ ·) hsub
          _ = 2 ^ (k - i - 1) * 2 := Nat.pow_succ _ _
      rw [hpow, ← Nat.mul_assoc]
      exact Nat.mul_mod_left _ 2
    simp only [Nat.testBit_eq_decide_div_mod_eq, hdiv]
    have hmod : (s * 2 ^ (k - i) + u / 2 ^ i) % 2 = (u / 2 ^ i) % 2 := by
      rw [Nat.add_mod, heven, Nat.zero_add, Nat.mod_mod]
    rw [hmod]
  · have hge : k ≤ i := by omega
    have hu_bit : u.testBit i = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hu (Nat.pow_le_pow_right (by decide) hge))
    simp only [hge, decide_true, Bool.true_and, hu_bit, Bool.or_false]
    have hdiv : (s * 2 ^ k + u) / 2 ^ i = s / 2 ^ (i - k) := by
      have hpow : 2 ^ i = 2 ^ k * 2 ^ (i - k) := by
        rw [← Nat.pow_add, Nat.add_sub_cancel' hge]
      rw [hpow, ← Nat.div_div_eq_div_mul, Nat.mul_comm s (2 ^ k),
          Nat.mul_add_div (Nat.two_pow_pos k), Nat.div_eq_of_lt hu, Nat.add_zero]
    simp only [Nat.testBit, Nat.shiftRight_eq_div_pow, hdiv]

/--
Single `W`-bit shift-register step: `s' = ((s << k) | (u & ((1 << k) - 1))) & ((1 << W) - 1)`.
-/
def stepReg (W k s u : Nat) : Nat :=
  ((s <<< k) ||| (u % 2 ^ k)) % 2 ^ W

theorem stepReg_eq_arith (W k s u : Nat) :
    stepReg W k s u = (s * 2 ^ k + u % 2 ^ k) % 2 ^ W := by
  unfold stepReg
  rw [shiftLeft_or_eq_mul_add s k (u % 2 ^ k) (Nat.mod_lt u (Nat.two_pow_pos k))]

/-- Multi-step shift-register rollout starting at phase `p` from state `s0` with input list `us`. -/
def runReg (W n p s0 : Nat) : List Nat → Nat
  | [] => s0 % 2 ^ W
  | u :: us => runReg W n (p + 1) (stepReg W (kstep n p) s0 u) us

/-- Exact integer accumulated from fresh input symbols `us` over phases `p, p+1, ...`. -/
def inputAccum (n p : Nat) : List Nat → Nat
  | [] => 0
  | u :: us => (u % 2 ^ kstep n p) * 2 ^ bitsShifted n (p + 1) us.length + inputAccum n (p + 1) us

theorem bitsShifted_cons (n p t : Nat) :
    kstep n p + bitsShifted n (p + 1) t = bitsShifted n p (t + 1) := by
  rw [bitsShifted_eq_closed, bitsShifted_eq_closed, kstep]
  have h1 : p * n / 8 ≤ (p + 1) * n / 8 :=
    Nat.div_le_div_right (Nat.mul_le_mul_right n (Nat.le_succ p))
  have h2 : (p + 1) * n / 8 ≤ (p + 1 + t) * n / 8 :=
    Nat.div_le_div_right (Nat.mul_le_mul_right n (Nat.le_add_right (p + 1) t))
  have h3 : p + (t + 1) = p + 1 + t := by omega
  rw [h3]
  omega

/-- The accumulated fresh bits strictly fit in `bitsShifted n p us.length` bits. -/
theorem inputAccum_lt (n p : Nat) (us : List Nat) :
    inputAccum n p us < 2 ^ bitsShifted n p us.length := by
  induction us generalizing p with
  | nil => simp [inputAccum, bitsShifted]
  | cons u us ih =>
    simp only [inputAccum, List.length_cons]
    have h1 : u % 2 ^ kstep n p < 2 ^ kstep n p := Nat.mod_lt u (Nat.two_pow_pos _)
    have h2 : inputAccum n (p + 1) us < 2 ^ bitsShifted n (p + 1) us.length := ih (p + 1)
    have hpow : 2 ^ bitsShifted n p (us.length + 1) =
        2 ^ kstep n p * 2 ^ bitsShifted n (p + 1) us.length := by
      rw [← bitsShifted_cons, Nat.pow_add]
    rw [hpow]
    have hle : u % 2 ^ kstep n p + 1 ≤ 2 ^ kstep n p := h1
    calc (u % 2 ^ kstep n p) * 2 ^ bitsShifted n (p + 1) us.length + inputAccum n (p + 1) us
        < (u % 2 ^ kstep n p) * 2 ^ bitsShifted n (p + 1) us.length +
            2 ^ bitsShifted n (p + 1) us.length := Nat.add_lt_add_left h2 _
      _ = (u % 2 ^ kstep n p + 1) * 2 ^ bitsShifted n (p + 1) us.length := by
            rw [Nat.add_mul, Nat.one_mul]
      _ ≤ 2 ^ kstep n p * 2 ^ bitsShifted n (p + 1) us.length :=
            Nat.mul_le_mul_right _ hle

/--
**Exact Algebraic Rollout Theorem**:
After `t = us.length` steps starting at phase `p`, the `W`-bit register equals
`(s0 * 2^(bitsShifted n p t) + inputAccum n p us) % 2^W`.
-/
theorem runReg_eq (W n p s0 : Nat) (us : List Nat) :
    runReg W n p s0 us = (s0 * 2 ^ bitsShifted n p us.length + inputAccum n p us) % 2 ^ W := by
  induction us generalizing p s0 with
  | nil => simp [runReg, bitsShifted, inputAccum]
  | cons u us ih =>
    simp only [runReg, inputAccum, List.length_cons]
    rw [ih (p + 1) (stepReg W (kstep n p) s0 u), stepReg_eq_arith]
    have hkb : bitsShifted n p (us.length + 1) = kstep n p + bitsShifted n (p + 1) us.length :=
      (bitsShifted_cons n p us.length).symm
    rw [hkb, Nat.pow_add]
    have hmod : ((s0 * 2 ^ kstep n p + u % 2 ^ kstep n p) % 2 ^ W *
        2 ^ bitsShifted n (p + 1) us.length + inputAccum n (p + 1) us) % 2 ^ W =
        ((s0 * 2 ^ kstep n p + u % 2 ^ kstep n p) *
        2 ^ bitsShifted n (p + 1) us.length + inputAccum n (p + 1) us) % 2 ^ W := by
      rw [Nat.add_mod, Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod, ← Nat.add_mod]
    rw [hmod, Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]

/--
**Theorem 1 (State-Forgetting Sufficiency)**:
If `bitsShifted n p us.length ≥ W`, then `runReg W n p s0 us` is 100% independent of initial
state `s0` — for EVERY `s0, s0'` and EVERY input sequence `us`.
-/
theorem runReg_independent_of_s0 (W n p s0 s0' : Nat) (us : List Nat)
    (h : W ≤ bitsShifted n p us.length) :
    runReg W n p s0 us = runReg W n p s0' us := by
  rw [runReg_eq, runReg_eq]
  have hdvd : 2 ^ W ∣ 2 ^ bitsShifted n p us.length :=
    Nat.pow_dvd_pow 2 h
  rcases hdvd with ⟨q, hq⟩
  rw [hq]
  have hzero : ∀ x, (x * (2 ^ W * q) + inputAccum n p us) % 2 ^ W =
      inputAccum n p us % 2 ^ W := by
    intro x
    have hmul : x * (2 ^ W * q) = (x * q) * 2 ^ W := by
      rw [Nat.mul_left_comm, Nat.mul_comm]
    rw [hmul, Nat.add_comm, Nat.add_mul_mod_self_right]
  rw [hzero s0, hzero s0']

/--
**Theorem 2 (State-Forgetting Tightness / Necessity)**:
If `bitsShifted n p us.length < W`, then `s0 = 0` and `s0' = 1` ALWAYS yield strictly distinct
final states for EVERY input sequence `us` (initial state bit 0 survives at bit `bitsShifted < W`!).
-/
theorem runReg_depends_on_s0_below_W (W n p : Nat) (us : List Nat)
    (h : bitsShifted n p us.length < W) :
    runReg W n p 0 us ≠ runReg W n p 1 us := by
  rw [runReg_eq, runReg_eq]
  have hacc : inputAccum n p us < 2 ^ bitsShifted n p us.length := inputAccum_lt n p us
  have hb_lt : 2 ^ bitsShifted n p us.length < 2 ^ W := Nat.pow_lt_pow_right (by decide) h
  have h2b_le : 2 ^ bitsShifted n p us.length + 2 ^ bitsShifted n p us.length ≤ 2 ^ W := by
    have : 2 ^ (bitsShifted n p us.length + 1) ≤ 2 ^ W := Nat.pow_le_pow_right (by decide) h
    rw [Nat.pow_succ] at this
    omega
  have h0 : (0 * 2 ^ bitsShifted n p us.length + inputAccum n p us) % 2 ^ W = inputAccum n p us := by
    simp only [Nat.zero_mul, Nat.zero_add]
    exact Nat.mod_eq_of_lt (Nat.lt_trans hacc hb_lt)
  have h1 : (1 * 2 ^ bitsShifted n p us.length + inputAccum n p us) % 2 ^ W =
      2 ^ bitsShifted n p us.length + inputAccum n p us := by
    simp only [Nat.one_mul]
    exact Nat.mod_eq_of_lt (by omega)
  rw [h0, h1]
  have hpos : 0 < 2 ^ bitsShifted n p us.length := Nat.two_pow_pos _
  omega

/-- Constructive input extractor: splits any `v < 2^(bitsShifted n p t)` into `t` step inputs. -/
def extractInputs (n p : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | t + 1, v =>
    let b := bitsShifted n (p + 1) t
    (v / 2 ^ b) :: extractInputs n (p + 1) t (v % 2 ^ b)

theorem extractInputs_length (n p t v : Nat) :
    (extractInputs n p t v).length = t := by
  induction t generalizing p v with
  | zero => rfl
  | succ t ih => simp [extractInputs, ih]

theorem inputAccum_extractInputs (n p t v : Nat) (hv : v < 2 ^ bitsShifted n p t) :
    inputAccum n p (extractInputs n p t v) = v := by
  induction t generalizing p v with
  | zero =>
    simp only [bitsShifted, Nat.pow_zero] at hv
    simp only [extractInputs, inputAccum]
    omega
  | succ t ih =>
    simp only [extractInputs, inputAccum, extractInputs_length]
    have hkb : bitsShifted n p (t + 1) = kstep n p + bitsShifted n (p + 1) t :=
      (bitsShifted_cons n p t).symm
    rw [hkb, Nat.pow_add] at hv
    have hdiv_lt : v / 2 ^ bitsShifted n (p + 1) t < 2 ^ kstep n p :=
      (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _)).2 hv
    have hmod_lt : v % 2 ^ bitsShifted n (p + 1) t < 2 ^ bitsShifted n (p + 1) t :=
      Nat.mod_lt v (Nat.two_pow_pos _)
    rw [Nat.mod_eq_of_lt hdiv_lt, ih (p + 1) (v % 2 ^ bitsShifted n (p + 1) t) hmod_lt]
    rw [Nat.mul_comm (v / 2 ^ bitsShifted n (p + 1) t) (2 ^ bitsShifted n (p + 1) t)]
    exact Nat.div_add_mod v (2 ^ bitsShifted n (p + 1) t)

/--
**Theorem 3a (De Bruijn Reachability / Diameter Sufficiency)**:
When `bitsShifted n p t ≥ W`, EVERY target state `target < 2^W` is reachable from EVERY initial
state `s0` in `t` steps (the `t`-step transition graph is the complete bipartite graph!).
-/
theorem debruijn_reachable_of_ge (W n p t s0 target : Nat)
    (h : W ≤ bitsShifted n p t) (ht : target < 2 ^ W) :
    ∃ us : List Nat, us.length = t ∧ runReg W n p s0 us = target := by
  have ht_b : target < 2 ^ bitsShifted n p t :=
    Nat.lt_of_lt_of_le ht (Nat.pow_le_pow_right (by decide) h)
  refine ⟨extractInputs n p t target, extractInputs_length n p t target, ?_⟩
  rw [runReg_independent_of_s0 W n p s0 0 (extractInputs n p t target)
        (by rw [extractInputs_length]; exact h)]
  rw [runReg_eq, extractInputs_length, inputAccum_extractInputs n p t target ht_b]
  simp only [Nat.zero_mul, Nat.zero_add]
  exact Nat.mod_eq_of_lt ht

/--
**Theorem 3b (De Bruijn Unreachability Below Horizon)**:
When `bitsShifted n p t < W`, target state `2^(bitsShifted n p t) < 2^W` is UNREACHABLE from
`s0 = 0` in `t` steps by ANY input sequence!
-/
theorem debruijn_unreachable_of_lt (W n p t : Nat) (h : bitsShifted n p t < W) :
    ∃ target : Nat, target < 2 ^ W ∧ ∀ us : List Nat, us.length = t → runReg W n p 0 us ≠ target := by
  refine ⟨2 ^ bitsShifted n p t, Nat.pow_lt_pow_right (by decide) h, ?_⟩
  intro us hlen
  rw [runReg_eq, hlen]
  simp only [Nat.zero_mul, Nat.zero_add]
  have hacc : inputAccum n p us < 2 ^ bitsShifted n p t := by
    rw [← hlen]; exact inputAccum_lt n p us
  have hltW : inputAccum n p us < 2 ^ W :=
    Nat.lt_trans hacc (Nat.pow_lt_pow_right (by decide) h)
  rw [Nat.mod_eq_of_lt hltW]
  omega

/-! ## Part 3: Inter-Step Trellis Edge-State Horizon (`W - k_{p+t}` bits) -/

/--
Inter-step Viterbi DP edge state entering step `p + t` (`pair_search.zig:131, 159-160`):
retains the low `W - k(p + t)` bits of the `W`-bit codeword.
-/
def edgeState (W n p s0 : Nat) (us : List Nat) : Nat :=
  runReg W n p s0 us % 2 ^ (W - kstep n (p + us.length))

theorem edgeState_eq_runReg_narrow (W n p s0 : Nat) (us : List Nat) :
    edgeState W n p s0 us = runReg (W - kstep n (p + us.length)) n p s0 us := by
  unfold edgeState
  rw [runReg_eq, runReg_eq]
  have hdvd : 2 ^ (W - kstep n (p + us.length)) ∣ 2 ^ W :=
    Nat.pow_dvd_pow 2 (Nat.sub_le W _)
  exact Nat.mod_mod_of_dvd _ hdvd

/--
**Theorem 4 (Exact Edge-State Forgetting Criterion)**:
The inter-step DP edge state entering step `p + t` forgets `s0` if and only if
`bitsShifted n p (t + 1) ≥ W` (equivalently `bitsShifted n p t ≥ W - k(p + t)`).
-/
theorem edgeState_independent_of_s0 (W n p s0 s0' : Nat) (us : List Nat)
    (h : W ≤ bitsShifted n p (us.length + 1)) :
    edgeState W n p s0 us = edgeState W n p s0' us := by
  rw [edgeState_eq_runReg_narrow W n p s0 us,
      edgeState_eq_runReg_narrow W n p s0' us]
  apply runReg_independent_of_s0
  have hsucc := bitsShifted_succ n p us.length
  omega

theorem edgeState_depends_on_s0_below (W n p : Nat) (us : List Nat)
    (hk : kstep n (p + us.length) ≤ W)
    (h : bitsShifted n p (us.length + 1) < W) :
    edgeState W n p 0 us ≠ edgeState W n p 1 us := by
  rw [edgeState_eq_runReg_narrow W n p 0 us,
      edgeState_eq_runReg_narrow W n p 1 us]
  apply runReg_depends_on_s0_below_W
  have hsucc := bitsShifted_succ n p us.length
  omega

/-! ## Part 4: Universal Closed-Form Horizon Formula `H_full(W, n) = ⌈8W / n⌉` -/

/-- Exact worst-case full-window de Bruijn forgetting horizon `⌈8W / n⌉`. -/
def H_full (W n : Nat) : Nat := (8 * W + n - 1) / n

/-- Exact worst-case inter-step DP edge-state forgetting horizon `⌈8W / n⌉ - 1`. -/
def H_edge (W n : Nat) : Nat := H_full W n - 1

/--
**Theorem 5a (Universal Closed-Form Full-Window Horizon)**:
For every window width `W ≥ 1` and rate `n ≥ 1`, `t` pair steps forget all `W` initial state
bits at EVERY starting phase `p` if and only if `t ≥ H_full W n = ⌈8W / n⌉`!
-/
theorem horizon_full_iff (W n t : Nat) (hW : 1 ≤ W) (hn : 1 ≤ n) :
    (∀ p, W ≤ bitsShifted n p t) ↔ H_full W n ≤ t := by
  unfold H_full
  constructor
  · intro hall
    have h0 := hall 0
    rw [bitsShifted_phase0] at h0
    have hmul : 8 * W ≤ t * n := by omega
    -- 8 * W + n - 1 < (t + 1) * n, so (8 * W + n - 1) / n ≤ t
    have hlt : 8 * W + n - 1 < (t + 1) * n := by
      rw [Nat.add_mul, Nat.one_mul]; omega
    have hdiv : (8 * W + n - 1) / n < t + 1 := (Nat.div_lt_iff_lt_mul hn).2 hlt
    omega
  · intro ht p
    have hle : (t * n) / 8 ≤ bitsShifted n p t := bitsShifted_ge_phase0 n p t
    have hmul : 8 * W ≤ t * n := by
      by_cases hge : 8 * W ≤ t * n
      · exact hge
      · exfalso
        have h1 : t * n + 1 ≤ 8 * W := by omega
        have h2 : (t + 1) * n ≤ 8 * W + n - 1 := by
          rw [Nat.add_mul, Nat.one_mul]; omega
        have h3 : t + 1 ≤ (8 * W + n - 1) / n := (Nat.le_div_iff_mul_le hn).2 h2
        omega
    omega

/--
**Theorem 5b (Universal Closed-Form Inter-Step Edge-State Horizon)**:
For every `W ≥ 1`, `n ≥ 1`, and step count `t`, `t` pair steps forget the initial state on the
`(W - k(p+t))`-bit Viterbi DP edge state at EVERY starting phase `p` if and only if
`t ≥ H_edge W n = ⌈8W / n⌉ - 1`!
-/
theorem horizon_edge_iff (W n t : Nat) (hW : 1 ≤ W) (hn : 1 ≤ n)
    (hk : ∀ j, kstep n j ≤ W) :
    (∀ p, W - kstep n (p + t) ≤ bitsShifted n p t) ↔ H_edge W n ≤ t := by
  have h1 : (∀ p, W - kstep n (p + t) ≤ bitsShifted n p t) ↔
            (∀ p, W ≤ bitsShifted n p (t + 1)) := by
    constructor <;> intro h p <;> have hp := h p <;> have hs := bitsShifted_succ n p t <;>
      have hkp := hk (p + t) <;> omega
  rw [h1, horizon_full_iff W n (t + 1) hW hn]
  unfold H_edge H_full
  have hpos : 1 ≤ (8 * W + n - 1) / n := by
    apply (Nat.le_div_iff_mul_le hn).2
    omega
  omega

/-! ## Part 5: Machine-Checked Exact Rate Tables for `W = 16` and `W = 18` -/

/-- Exact `(H_edge, H_full)` horizon table for `W = 16` across all named PAIR1 rates. -/
theorem pair1_W16_named_horizons :
    (H_edge 16 24, H_full 16 24) = (5, 6) ∧
    (H_edge 16 28, H_full 16 28) = (4, 5) ∧
    (H_edge 16 32, H_full 16 32) = (3, 4) ∧
    (H_edge 16 40, H_full 16 40) = (3, 4) ∧
    (H_edge 16 44, H_full 16 44) = (2, 3) ∧
    (H_edge 16 48, H_full 16 48) = (2, 3) ∧
    (H_edge 16 56, H_full 16 56) = (2, 3) ∧
    (H_edge 16 64, H_full 16 64) = (1, 2) := by
  decide

/-- Exact `(H_edge, H_full)` horizon table for `W = 18` across all named PAIR1 rates
    (admitted in `pair_search.zig:80` / `encode.zig:64` for `n ≥ 44`, plus full comparison). -/
theorem pair1_W18_named_horizons :
    (H_edge 18 24, H_full 18 24) = (5, 6) ∧
    (H_edge 18 28, H_full 18 28) = (5, 6) ∧
    (H_edge 18 32, H_full 18 32) = (4, 5) ∧
    (H_edge 18 40, H_full 18 40) = (3, 4) ∧
    (H_edge 18 44, H_full 18 44) = (3, 4) ∧
    (H_edge 18 48, H_full 18 48) = (2, 3) ∧
    (H_edge 18 56, H_full 18 56) = (2, 3) ∧
    (H_edge 18 64, H_full 18 64) = (2, 3) := by
  decide

/-- Complete table verification across ALL 21 even PAIR1 rates `n ∈ {24, 26, ..., 64}`. -/
def allPair1Rates : List Nat :=
  [24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64]

/--
Verify that `beamSource`'s hardcoded `beam_tail_len = 4` (`pair_kernel.zig:1923, 2623`)
strictly exceeds `H_edge 16 n` for EVERY `beamEligible` rate (`n ∈ [40, 64]` even):
- `n = 40, 42`: `H_edge = 3` (1 surplus backward DP step),
- `n = 44..62`: `H_edge = 2` (2 surplus backward DP steps),
- `n = 64`:     `H_edge = 1` (3 surplus backward DP steps!).
-/
theorem beamSource_tail4_surplus :
    (allPair1Rates.filter (· ≥ 40)).all (fun n => H_edge 16 n ≤ 3) = true ∧
    (allPair1Rates.filter (· ≥ 44)).all (fun n => H_edge 16 n ≤ 2) = true ∧
    H_edge 16 64 = 1 := by
  decide

/--
Verify that `W18`'s admitted rates (`n ∈ [44, 64]` even) ALWAYS have `H_full 18 n ≤ 4`,
and for `n ≥ 48` have `H_full 18 n = 3` (`H_edge 18 n = 2`) — yet `bento` currently disables
`FP-WAVA` for `W18` (`metal_search.zig:1631`, `pair_kernel.zig:651`) and runs `default_pin_pass = 64`
(`32` pair steps per side = `8×` to `10.7×` `H_full`!).
-/
theorem w18_admitted_horizons_bounded :
    (allPair1Rates.filter (· ≥ 44)).all (fun n => H_full 18 n ≤ 4 ∧ H_edge 18 n ≤ 3) = true ∧
    (allPair1Rates.filter (· ≥ 48)).all (fun n => H_full 18 n = 3 ∧ H_edge 18 n = 2) = true := by
  decide

/--
Verify `kstep n j ≤ 8` for all even `n ≤ 64` and all `j < 8` (hence `kstep n j ≤ W` for
both `W = 16` and `W = 18`).
-/
theorem pair1_kstep_le_8 :
    allPair1Rates.all (fun n => (List.range 8).all (fun j => kstep n j ≤ 8)) = true := by
  decide

end BentoPair1.TrellisHorizon
