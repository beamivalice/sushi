import Std
/- Standalone. Schedule and register lemmas adapted from sushi 4523e88db,
   proof/bento-pair1/TrellisHorizon.lean. -/
namespace Wava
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


def Complete (n p t width : Nat) : Prop :=
  ∀ s y, y < 2^width → ∃ us : List Nat, us.length = t ∧ runReg width n p s us = y

theorem exact_reach (n p t width : Nat) :
    Complete n p t width ↔ width ≤ bitsShifted n p t := by
  constructor
  · intro h
    by_cases ok : width ≤ bitsShifted n p t
    · exact ok
    obtain ⟨y,hy,miss⟩ := debruijn_unreachable_of_lt width n p t (by omega)
    obtain ⟨us,hu,he⟩ := h 0 y hy
    exact False.elim (miss us hu he)
  · intro h s y hy
    exact debruijn_reachable_of_ge width n p t s y h hy

def rates := [24,28,32,36,40,44,48,56,64]
theorem schedule_table :
    rates.map (fun n => ((List.range 8).map (kstep n), H_full 16 n, H_full 18 n)) =
    [([3,3,3,3,3,3,3,3],6,6), ([3,4,3,4,3,4,3,4],5,6),
     ([4,4,4,4,4,4,4,4],4,5), ([4,5,4,5,4,5,4,5],4,4),
     ([5,5,5,5,5,5,5,5],4,4), ([5,6,5,6,5,6,5,6],3,4),
     ([6,6,6,6,6,6,6,6],3,3), ([7,7,7,7,7,7,7,7],3,3),
     ([8,8,8,8,8,8,8,8],2,3)] := by decide

/- A periodic nonnegative branch metric on the actual DP graph.
   Track 0 costs one per lap. Tracks 1 and 2 exchange labels at the seam.
   A deviation costs two. Labels are the low two bits of the edge. -/
def nextEdge (W n j s u : Nat) :=
  stepReg (W - kstep n (j+1)) (kstep n j) s u

def Link (W n j s y : Nat) : Prop :=
  ∃ u < 2^kstep n j, nextEdge W n j s u = y

def Shape (W n : Nat) : Prop := 16 ≤ W ∧ 24 ≤ n ∧ n ≤ 64

theorem label_lift {W n : Nat} (h : Shape W n) (j s a : Nat) (ha : a < 4) :
    Link W n j s (nextEdge W n j s a) ∧ nextEdge W n j s a % 4 = a := by
  unfold Shape at h
  have bound (i : Nat) : 3 ≤ kstep n i ∧ kstep n i ≤ 8 := by
    unfold kstep
    rw [Nat.add_mul, Nat.one_mul]
    omega
  have p : 4 ∣ 2^kstep n j := Nat.pow_dvd_pow 2 (show 2 ≤ kstep n j from by
    have := bound j; omega)
  have q : 4 ∣ 2^(W-kstep n (j+1)) := Nat.pow_dvd_pow 2 (show 2 ≤ W-kstep n (j+1) from by
    have := bound (j+1); omega)
  have lt : a < 2^kstep n j := Nat.lt_of_lt_of_le ha (Nat.le_of_dvd (Nat.two_pow_pos _) p)
  refine ⟨⟨a,lt,rfl⟩,?_⟩
  unfold nextEdge
  rw [stepReg_eq_arith, Nat.mod_eq_of_lt lt, Nat.mod_mod_of_dvd _ q,
    Nat.add_mod, Nat.mod_eq_zero_of_dvd (Nat.dvd_mul_left_of_dvd p s)]
  simp [Nat.mod_eq_of_lt ha]

def Track (a : Nat) := a = 1 ∨ a = 2

def fee (seam : Bool) (x y : Nat) : Nat :=
  if x%4 = 0 ∧ y%4 = 0 then (if seam then 1 else 0)
  else if (x%4 = 1 ∨ x%4 = 2) ∧ y%4 = (if seam then 3-x%4 else x%4)
    then 0 else 2

-- Ordinary steps before the last branch of a lap.
def Body (W n : Nat) : Nat → Nat → Nat → Nat → Nat → Prop
  | _, 0, x, y, c => x = y ∧ c = 0
  | j, t+1, x, y, c => ∃ z d, Link W n j x z ∧ Body W n (j+1) t z y d ∧
      c = fee false x z + d

theorem cheap_body {W n j t x y c : Nat} (b : Body W n j t x y c) (hc : c ≤ 1) :
    x%4 = y%4 ∧ c = 0 := by
  induction t generalizing j x c with
  | zero => simp [Body] at b; simp [b]
  | succ t ih =>
    obtain ⟨z,d,_,tail,e⟩ := b
    have := ih tail (by omega)
    simp only [fee, Bool.false_eq_true, ↓reduceIte] at e
    split at e
    · omega
    · split at e <;> omega

theorem follow_body {W n : Nat} (h : Shape W n) (j t x : Nat)
    (hx : x = 0 ∨ Track (x%4)) :
    ∃ y, Body W n j t x y 0 ∧ y%4 = x%4 ∧ (x = 0 → y = 0) := by
  induction t generalizing j x with
  | zero => exact ⟨x,⟨rfl,rfl⟩,rfl,id⟩
  | succ t ih =>
    let z := nextEdge W n j x (x%4)
    obtain ⟨link,hz⟩ := label_lift h j x (x%4) (by omega)
    change z%4 = x%4 at hz
    have zz : x = 0 → z = 0 := by
      intro e; simp [z,nextEdge,stepReg_eq_arith,e]
    obtain ⟨y,b,hy,zy⟩ := ih (j+1) z (by rw [hz]; exact hx.imp zz id)
    refine ⟨y,⟨z,0,link,b,?_⟩,hy.trans hz,zy ∘ zz⟩
    unfold Track at hx
    simp [fee,hz]
    omega

-- A suffix of length t+1, including the seam. The whole lap uses t = 127.
def Lap (W n t x y c : Nat) : Prop :=
  ∃ z d, Body W n (127-t) t x z d ∧ Link W n 127 z y ∧ c = d + fee true z y

theorem lap_law {W n t x y c : Nat} (b : Lap W n t x y c) (hc : c ≤ 1) :
    (c = 1 ∧ x%4 = 0 ∧ y%4 = 0) ∨
    (c = 0 ∧ Track (x%4) ∧ y%4 = 3-x%4) := by
  obtain ⟨z,d,p,_,e⟩ := b
  have := cheap_body p (by omega)
  simp only [fee, ↓reduceIte] at e
  unfold Track
  split at e
  · omega
  · split at e <;> omega

theorem optimal_cycle {W n : Nat} (h : Shape W n) :
    Lap W n 127 0 0 1 ∧
    ∀ x c, Lap W n 127 x x c → 1 ≤ c ∧ (Track (x%4) → 2 ≤ c) := by
  constructor
  · obtain ⟨z,b,_,ez⟩ := follow_body h 0 127 0 (.inl rfl)
    obtain rfl := ez rfl
    exact ⟨0,0,b,⟨0,Nat.two_pow_pos _,by simp [nextEdge,stepReg_eq_arith]⟩,rfl⟩
  · intro x c l
    by_cases hc : c ≤ 1
    · have := lap_law l hc; unfold Track at *; omega
    · omega

-- Zero-cost reachable set of a min-plus row, allowing arbitrary initial ties.
def Both (R : Nat → Prop) := ∀ a, Track a → ∃ x, R x ∧ x%4 = a
def advance (W n t : Nat) (R : Nat → Prop) (y : Nat) :=
  ∃ x, R x ∧ Lap W n t x y 0

theorem both_survive {W n : Nat} (h : Shape W n) (t : Nat)
    {R : Nat → Prop} (hr : Both R) : Both (advance W n t R) := by
  intro a ha
  unfold Track at ha
  obtain ⟨x,r,hx⟩ := hr (3-a) (by unfold Track; omega)
  obtain ⟨z,b,hz,_⟩ := follow_body h (127-t) t x (.inr (by unfold Track; omega))
  obtain ⟨l,e⟩ := label_lift h 127 z a (by omega)
  refine ⟨_,⟨x,r,z,0,b,l,?_⟩,e⟩
  simp only [fee, ↓reduceIte,e]
  split
  · omega
  · split <;> omega

def wraps (W n warm : Nat) : Nat → Nat → Prop
  | 0 => advance W n warm (fun x => x < 2^(W-kstep n (127-warm)))
  | i+1 => advance W n 127 (wraps W n warm i)

theorem never_locks {W n : Nat} (h : Shape W n) (warm i : Nat) :
    Both (wraps W n warm i) ∧
    ∀ x y, wraps W n warm i x → Lap W n 127 x y 0 →
      x ≠ y ∧ ∀ c, Lap W n 127 x x c → 2 ≤ c := by
  have inv (k : Nat) : Both (wraps W n warm k) := by
    induction k with
    | succ k ih => exact both_survive h _ ih
    | zero =>
      apply both_survive h
      intro a ha
      unfold Shape at h
      have hk : kstep n (127-warm) ≤ 8 := by
        unfold kstep; rw [Nat.add_mul, Nat.one_mul]; omega
      unfold Track at ha
      exact ⟨a,Nat.lt_of_lt_of_le (show a < 2^2 by omega)
        (Nat.pow_le_pow_right (by decide) (by omega)),by omega⟩
  refine ⟨inv i,?_⟩
  intro x y _ l
  have law := lap_law l (by decide)
  have hx : Track (x%4) := by unfold Track at *; omega
  refine ⟨?_, fun c p => ((optimal_cycle h).2 x c p).2 hx⟩
  unfold Track at *
  omega

/- Deterministic traceback. S indexes the seam, M the live states at a cut.
   For a beam, suffix must land in M and the proposed pin must remain traceable. -/
section Trace
variable {S M C : Type} (pre : M → S) (suffix : S → M) (words : S → List C)

theorem coalescence (a : S) (common : ∀ z, pre z = a) :
    ∀ y, pre (suffix y) = a := fun y => common (suffix y)

def twoHops [DecidableEq S] (root : S → S) (out : S → List C) (winner : S) :=
  if root winner = winner then some (out winner)
  else if root (root winner) = root winner then some (out (root winner))
  else none

theorem shortcut [DecidableEq S] (a win : S) (common : ∀ z, pre z = a) :
    pre (suffix a) = a ∧
    twoHops (pre ∘ suffix) words win = some (words a) := by
  refine ⟨common _,?_⟩
  simp only [twoHops, Function.comp_apply, common, ↓reduceIte]
  split <;> simp_all

-- At any equal traceback state, the remaining earlier words and root agree.
theorem splice (early : M → List C) (late : S → List C) (x y : S)
    (meet : suffix x = suffix y) :
    pre (suffix x) = pre (suffix y) ∧
    early (suffix x) ++ late y = early (suffix y) ++ late y := by
  rw [meet]; exact ⟨rfl,rfl⟩

-- Abstract optimality certificate, with C(x,y) the minimum unweighted-by-prior
-- path cost from x to y. The selected trace attains it at its root.
theorem reduced_bound (cost : S → S → Nat) (prior final : S → Nat)
    (root : S → S) (a : S)
    (dp : ∀ x y, final y ≤ prior x + cost x y)
    (attain : final a = prior (root a) + cost (root a) a)
    (closed : root a = a)
    (check : ∀ y, final a + prior y ≤ final y + prior a) :
    ∀ y, cost a a ≤ cost y y := by
  rw [closed] at attain
  intro y
  have := dp y y
  have := check y
  omega

theorem flat_winner (cost : S → S → Nat) (final : S → Nat)
    (root : S → S) (a : S)
    (dp : ∀ x y, final y ≤ cost x y)
    (attain : final a = cost (root a) a)
    (closed : root a = a) (win : ∀ y, final a ≤ final y) :
    ∀ y, cost a a ≤ cost y y := by
  rw [closed] at attain
  intro y
  exact attain ▸ Nat.le_trans (win y) (dp y y)

-- Rows A=0,B=1. Unique common root A. A wins and closes, B is cheaper on the diagonal.
theorem closed_but_worse :
    let c := fun x y : Bool => if x then (if y then 1 else 9) else (if y then 3 else 2)
    let p := fun x : Bool => if x then 4 else 0
    (∀ y, p false + c false y < p true + c true y) ∧
    c false false < c false true ∧ c true true < c false false := by decide

-- scaleBatch, last iteration. F can be the actual machine float type.
-- Only the previous comparison selects the final bracket.
structure Golden (C F : Type) where
  a : F
  b : F
  x₁ : F
  x₂ : F
  f₁ : C
  f₂ : C

variable {F : Type}
def goldenStep (left : Bool) (s : Golden C F) (x : F) (score : F → C) : Golden C F :=
  if left then ⟨s.a,s.x₂,x,s.x₁,score x,s.f₁⟩
  else ⟨s.x₁,s.b,s.x₂,x,s.f₂,score x⟩

theorem drop_final_probe (mid : F → F → F) (left : Bool) (s : Golden C F)
    (x : F) (score : F → C) :
    let next := goldenStep left s x score
    mid next.a next.b = if left then mid s.a s.x₂ else mid s.x₁ s.b := by
  cases left <;> rfl

-- Include phase, normalization and tie information in the state.
-- A fixed row is the period-one case. A repeat with period two can certify failure.
def iterateRow (pass : M → M × C) (x : M) : Nat → M
  | 0 => x
  | i+1 => (pass (iterateRow pass x i)).1

theorem periodic_wrap (pass : M → M × C) (x : M) (start period : Nat)
    (repeatRow : iterateRow pass x (start + period) = iterateRow pass x start)
    (i : Nat) :
    pass (iterateRow pass x (start + period + i)) = pass (iterateRow pass x (start + i)) := by
  induction i with
  | zero => rw [Nat.add_zero, Nat.add_zero, repeatRow]
  | succ i ih =>
    rw [← Nat.add_assoc, ← Nat.add_assoc start i, iterateRow, iterateRow, ih]
end Trace
end Wava
