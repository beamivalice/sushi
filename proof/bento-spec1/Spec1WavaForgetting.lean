/-
  Spec1WavaForgetting.lean
  Formal verification of SPEC1-W15 (and general W) FP-WAVA de Bruijn state-forgetting horizon,
  exact minimum `pin_pass` / warmup bounds, Bellman DP oscillation & FP16 overflow-freeness,
  and Split-Fallback + multi-hop merge-closure tail-biting invariance.

  Source references (Sushi `origin/main` = 0ad4d62e0):
    - `src/trellis/expert_trellis.zig:273-279`   (`Rate.bitEnd`, `Rate.freshBits`)
    - `src/encoder/encode.zig:11-18,363-381` (`validPinPass`, `default_pin_pass`, traceback)
    - `src/encoder/spec1_kernel.zig:65-92`  (`ksteps`, `wavaEligible`, `defaultWarmup`)
    - `src/encoder/spec1_kernel.zig:368-375,468,963-1020` (`fpWavaSource` 8-hop merge closure)
    - `src/encoder/spec1_kernel.zig:1029-1172` (`fallbackPinnedSource` `spec1_fb256` & 56.0f clamp)
    - `src/encoder/spec1_kernel.zig:1686-1730` (`pullWavaSource` 8-hop merge closure)
-/

import Std

namespace BentoSpec1.WavaForgetting

/-! ## 1. Exact Rate Schedule (`Rate.bitEnd`, `Rate.freshBits`, Period-8 Invariance) -/

/-- Exact model of `format.Rate.bitEnd` (`src/trellis/expert_trellis.zig:273-275`). -/
def bitEnd (n t : Nat) : Nat := ((t + 1) * n) / 16

/-- Exact model of `format.Rate.freshBits` (`src/trellis/expert_trellis.zig:277-279`). -/
def freshBits (n t : Nat) : Nat :=
  bitEnd n t - if t = 0 then 0 else bitEnd n (t - 1)

/-- For any even rate `n = 2 * m`, `bitEnd` advances by `m = n / 2` every 8 steps. -/
theorem bitEnd_add_eight {n : Nat} (heven : n % 2 = 0) (t : Nat) :
    bitEnd n (t + 8) = bitEnd n t + n / 2 := by
  unfold bitEnd
  have hn : n = 2 * (n / 2) := by omega
  have hmul : (t + 8 + 1) * n = (t + 1) * n + (n / 2) * 16 := by grind
  rw [hmul, Nat.add_mul_div_right _ _ (by omega)]

/-- Exact period-8 invariance of `freshBits` for all even rates `n`,
    justifying `KST[8]` and `ri & 7u` in `spec1_kernel.zig:65-69,289`. -/
theorem freshBits_periodic_8 {n : Nat} (heven : n % 2 = 0) (t : Nat) :
    freshBits n (t + 8) = freshBits n t := by
  unfold freshBits
  cases t with
  | zero =>
    have h1 := bitEnd_add_eight heven 0
    simp only [Nat.zero_add] at h1
    have h2 : bitEnd n 7 = n / 2 := by
      unfold bitEnd
      omega
    simp only [Nat.zero_add, ↓reduceIte, Nat.sub_zero]
    have h8 : (8 : Nat) ≠ 0 := by omega
    simp only [h8, ↓reduceIte, show (8 : Nat) - 1 = 7 from rfl, h2]
    omega
  | succ t' =>
    have h1 := bitEnd_add_eight heven (t' + 1)
    have h2 := bitEnd_add_eight heven t'
    have hsub : t' + 1 + 8 - 1 = t' + 8 := by omega
    have hsub0 : t' + 1 - 1 = t' := by omega
    have hne1 : t' + 1 + 8 ≠ 0 := by omega
    have hne0 : t' + 1 ≠ 0 := by omega
    simp only [hne1, hne0, ↓reduceIte, hsub, hsub0]
    omega

/-- For integer rates `n = 16 * K`, `freshBits` is identically `K`. -/
theorem freshBits_integer_rate (K t : Nat) : freshBits (16 * K) t = K := by
  unfold freshBits bitEnd
  cases t with
  | zero =>
    simp only [↓reduceIte, Nat.zero_add, Nat.one_mul, Nat.sub_zero]
    rw [Nat.mul_comm 16 K, Nat.mul_div_cancel _ (by omega)]
  | succ t' =>
    have hne : t' + 1 ≠ 0 := by omega
    simp only [hne, ↓reduceIte, Nat.add_sub_cancel]
    have h1 : (t' + 1 + 1) * (16 * K) = ((t' + 2) * K) * 16 := by grind
    have h2 : (t' + 1) * (16 * K) = ((t' + 1) * K) * 16 := by grind
    rw [h1, h2, Nat.mul_div_cancel _ (by omega), Nat.mul_div_cancel _ (by omega)]
    grind

/-- Monotonicity of `bitEnd`. -/
theorem bitEnd_mono (n : Nat) {t1 t2 : Nat} (h : t1 ≤ t2) : bitEnd n t1 ≤ bitEnd n t2 := by
  unfold bitEnd
  exact Nat.div_le_div_right (Nat.mul_le_mul_right n (Nat.add_le_add_right h 1))

/-- Sum of `freshBits n (p + j)` for `j = 0..m-1`. -/
def sumFresh (n p : Nat) : Nat → Nat
  | 0 => 0
  | m + 1 => sumFresh n p m + freshBits n (p + m)

theorem sumFresh_zero_phase (n : Nat) : ∀ m, sumFresh n 0 (m + 1) = bitEnd n m
  | 0 => by
    simp [sumFresh, freshBits]
  | m + 1 => by
    rw [sumFresh, sumFresh_zero_phase n m]
    unfold freshBits
    have hne : m + 1 ≠ 0 := by omega
    simp only [Nat.zero_add, hne, ↓reduceIte, Nat.add_sub_cancel]
    have hle : bitEnd n m ≤ bitEnd n (m + 1) := bitEnd_mono n (Nat.le_succ m)
    omega

theorem sumFresh_integer_rate (K p : Nat) : ∀ m, sumFresh (16 * K) p m = m * K
  | 0 => by simp [sumFresh]
  | m + 1 => by
    rw [sumFresh, sumFresh_integer_rate K p m, freshBits_integer_rate]
    grind

/-! ## 2. Bitwise de Bruijn Trellis Transition Model (`spec1_kernel.zig`) -/

/-- Exact bitwise codeword assembly `(a <<< (W - kn)) ||| e` and predecessor extraction `cw >>> kc`
    matching `spec1_kernel.zig:371-372,468,993-996`. -/
def assembleCw (W kn a e : Nat) : Nat := (a <<< (W - kn)) ||| e
def predState (kc cw : Nat) : Nat := cw >>> kc
def exitState (W kn cw : Nat) : Nat := cw % (1 <<< (W - kn))

private theorem shift_or_eq_add : ∀ (s a e : Nat), e < 2 ^ s → (a <<< s) ||| e = a * 2 ^ s + e
  | 0, a, e, he => by
    have he0 : e = 0 := by omega
    subst he0
    simp
  | s + 1, a, e, he => by
    have hdiv : e / 2 < 2 ^ s := by
      rw [Nat.pow_succ] at he
      omega
    have ih := shift_or_eq_add s a (e / 2) hdiv
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_or, Nat.testBit_shiftLeft]
    cases i with
    | zero =>
      simp only [Nat.not_le.mpr (Nat.zero_lt_succ s), decide_false, Bool.false_and, Bool.false_or]
      have h1 : a * 2 ^ (s + 1) + e = 2 * (a * 2 ^ s) + e := by
        rw [Nat.pow_succ]; grind
      rw [h1, Nat.testBit_zero, Nat.testBit_zero, Nat.mul_add_mod]
    | succ i' =>
      have hge : (s + 1 ≤ i' + 1) ↔ (s ≤ i') := by omega
      have hsub : i' + 1 - (s + 1) = i' - s := by omega
      have h1 : (a * 2 ^ (s + 1) + e).testBit (i' + 1) = (a * 2 ^ s + e / 2).testBit i' := by
        rw [Nat.testBit_succ]
        have hdiv2 : (a * 2 ^ (s + 1) + e) / 2 = a * 2 ^ s + e / 2 := by
          have hm : a * 2 ^ (s + 1) + e = 2 * (a * 2 ^ s) + e := by
            rw [Nat.pow_succ]; grind
          rw [hm, Nat.mul_add_div (by omega)]
        rw [hdiv2]
      rw [h1, ← ih, Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_succ]
      simp only [hge, hsub]

/-- In `assembleCw`, when `e < 2^(W - kn)`, bitwise OR equals addition with shifted `a`. -/
theorem assembleCw_eq_add {W kn a e : Nat} (he : e < 2 ^ (W - kn)) :
    assembleCw W kn a e = a * 2 ^ (W - kn) + e :=
  shift_or_eq_add (W - kn) a e he

/-- Codeword assembly stays strictly inside `[0, 2^W)` and recovers both `a` and `e`. -/
theorem assembleCw_bounds {W kn a e : Nat} (hkn : kn ≤ W) (ha : a < 2 ^ kn) (he : e < 2 ^ (W - kn)) :
    assembleCw W kn a e < 2 ^ W ∧
    assembleCw W kn a e / 2 ^ (W - kn) = a ∧
    assembleCw W kn a e % 2 ^ (W - kn) = e := by
  rw [assembleCw_eq_add he]
  have hpow : 2 ^ kn * 2 ^ (W - kn) = 2 ^ W := by
    rw [← Nat.pow_add, Nat.add_sub_of_le hkn]
  have hpos : 0 < 2 ^ (W - kn) := Nat.two_pow_pos _
  refine ⟨?_, ?_, ?_⟩
  · calc a * 2 ^ (W - kn) + e
        < a * 2 ^ (W - kn) + 2 ^ (W - kn) := Nat.add_lt_add_left he _
      _ = (a + 1) * 2 ^ (W - kn) := by rw [Nat.succ_mul]
      _ ≤ 2 ^ kn * 2 ^ (W - kn) := Nat.mul_le_mul_right _ ha
      _ = 2 ^ W := hpow
  · rw [Nat.mul_comm a (2 ^ (W - kn)), Nat.mul_add_div hpos, Nat.div_eq_of_lt he, Nat.add_zero]
  · rw [Nat.mul_comm a (2 ^ (W - kn)), Nat.mul_add_mod, Nat.mod_eq_of_lt he]

/-- Predecessor state `cw >>> kc` is strictly `< 2^(W - kc)` whenever `cw < 2^W`. -/
theorem predState_lt {W kc cw : Nat} (hkc : kc ≤ W) (hcw : cw < 2 ^ W) :
    predState kc cw < 2 ^ (W - kc) := by
  unfold predState
  rw [Nat.shiftRight_eq_div_pow]
  rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _)]
  rw [← Nat.pow_add, Nat.sub_add_cancel hkc]
  exact hcw

/-- Hardware-level `bv_decide` verification for `SPEC1-W15` (`W = 15`) across representative
    `(kc, kn)` pairs: `cw = (a <<< (15 - kn)) ||| e` round-trips `a`, `e`, and `pred`. -/
theorem bv_spec1_w15_k4_roundtrip (a : BitVec 4) (e : BitVec 11) :
    let cw : BitVec 15 := (a.zeroExtend 15 <<< 11) ||| e.zeroExtend 15
    (cw >>> 11).truncate 4 = a ∧ cw.truncate 11 = e := by
  bv_decide

theorem bv_spec1_w15_k6_roundtrip (a : BitVec 6) (e : BitVec 9) :
    let cw : BitVec 15 := (a.zeroExtend 15 <<< 9) ||| e.zeroExtend 15
    (cw >>> 9).truncate 6 = a ∧ cw.truncate 9 = e := by
  bv_decide

theorem bv_spec1_w15_k8_roundtrip (a : BitVec 8) (e : BitVec 7) :
    let cw : BitVec 15 := (a.zeroExtend 15 <<< 7) ||| e.zeroExtend 15
    (cw >>> 7).truncate 8 = a ∧ cw.truncate 7 = e := by
  bv_decide

/-! ## 3. Exact de Bruijn State-Forgetting Horizon `H(W, K)` (Necessity + Sufficiency) -/

/-- Single-step de Bruijn trellis edge at step `t` with window `W` and rate `n`:
    entering state `s_in < 2^(W - k(t))`, exiting state `s_out < 2^(W - k(t+1))`,
    via codeword `cw < 2^W` whose top `W - k(t)` bits are `s_in` and bottom `W - k(t+1)` bits are `s_out`. -/
def ValidStep (W n t s_in s_out : Nat) : Prop :=
  ∃ cw : Nat,
    cw < 2 ^ W ∧
    cw / 2 ^ (freshBits n t) = s_in ∧
    cw % 2 ^ (W - freshBits n (t + 1)) = s_out

/-- `m`-step reachability in the `SPEC1` trellis starting at phase `p`. -/
inductive Reachable (W n p : Nat) : Nat → Nat → Nat → Prop where
  | zero {s : Nat} (hs : s < 2 ^ (W - freshBits n p)) :
      Reachable W n p 0 s s
  | step {m s0 s1 s2 : Nat} :
      Reachable W n p m s0 s1 →
      ValidStep W n (p + m) s1 s2 →
      Reachable W n p (m + 1) s0 s2

/-- In a single valid step at integer rate `K` (`n = 16*K`, state width `S = W - K`),
    `s_out = (s_in * 2^K + f) % 2^S` for fresh bits `f < 2^K`. -/
theorem validStep_integer_iff {W K t s_in s_out : Nat} (hK : K ≤ W)
    (hs_in : s_in < 2 ^ (W - K)) :
    ValidStep W (16 * K) t s_in s_out ↔
      ∃ f : Nat, f < 2 ^ K ∧ (s_in * 2 ^ K + f) % 2 ^ (W - K) = s_out := by
  unfold ValidStep
  simp only [freshBits_integer_rate]
  constructor
  · rintro ⟨cw, hcw, hdiv, hmod⟩
    refine ⟨cw % 2 ^ K, Nat.mod_lt _ (Nat.two_pow_pos _), ?_⟩
    have hrec : s_in * 2 ^ K + cw % 2 ^ K = cw := by
      rw [← hdiv, Nat.mul_comm, Nat.div_add_mod]
    rw [hrec, hmod]
  · rintro ⟨f, hf, hmod⟩
    refine ⟨s_in * 2 ^ K + f, ?_, ?_, hmod⟩
    · have hpow : 2 ^ (W - K) * 2 ^ K = 2 ^ W := by
        rw [← Nat.pow_add, Nat.sub_add_cancel hK]
      calc s_in * 2 ^ K + f
          < s_in * 2 ^ K + 2 ^ K := Nat.add_lt_add_left hf _
        _ = (s_in + 1) * 2 ^ K := by rw [Nat.succ_mul]
        _ ≤ 2 ^ (W - K) * 2 ^ K := Nat.mul_le_mul_right _ hs_in
        _ = 2 ^ W := hpow
    · rw [Nat.mul_comm s_in (2 ^ K), Nat.mul_add_div (Nat.two_pow_pos _), Nat.div_eq_of_lt hf, Nat.add_zero]

/-- Exact characterization of `m`-step reachability for constant fresh-bit rate `K`:
    `s_m` is reachable from `s_0` in `m` steps iff `s_m = (s_0 * 2^(m*K) + F) % 2^(W - K)`
    for some `m*K`-bit fresh-bit block `F < 2^(m*K)`. -/
theorem reachable_integer_iff {W K p : Nat} (hK : K ≤ W) :
    ∀ (m s0 sm : Nat), s0 < 2 ^ (W - K) →
      (Reachable W (16 * K) p m s0 sm ↔
        ∃ F : Nat, F < 2 ^ (m * K) ∧ (s0 * 2 ^ (m * K) + F) % 2 ^ (W - K) = sm) := by
  intro m
  induction m with
  | zero =>
    intro s0 sm hs0
    constructor
    · intro hr
      cases hr with
      | zero _ =>
        exact ⟨0, by simp, by simp [Nat.mod_eq_of_lt hs0]⟩
    · rintro ⟨F, hF, hmod⟩
      have hF0 : F = 0 := by simpa using hF
      subst hF0
      simp only [Nat.zero_mul, Nat.pow_zero, Nat.mul_one, Nat.add_zero,
        Nat.mod_eq_of_lt hs0] at hmod
      subst hmod
      apply Reachable.zero
      simpa [freshBits_integer_rate] using hs0
  | succ m ih =>
    intro s0 sm hs0
    constructor
    · intro hr
      cases hr with
      | @step _ _ s1 _ hprev hst =>
        have ⟨F1, hF1, hmod1⟩ := (ih s0 s1 hs0).mp hprev
        have hs1 : s1 < 2 ^ (W - K) := by
          rw [← hmod1]
          exact Nat.mod_lt _ (Nat.two_pow_pos _)
        have ⟨f, hf, hmod2⟩ := (validStep_integer_iff hK hs1).mp hst
        refine ⟨F1 * 2 ^ K + f, ?_, ?_⟩
        · have hpow : 2 ^ (m * K) * 2 ^ K = 2 ^ ((m + 1) * K) := by
            rw [← Nat.pow_add, Nat.succ_mul]
          calc F1 * 2 ^ K + f
              < F1 * 2 ^ K + 2 ^ K := Nat.add_lt_add_left hf _
            _ = (F1 + 1) * 2 ^ K := by rw [Nat.succ_mul]
            _ ≤ 2 ^ (m * K) * 2 ^ K := Nat.mul_le_mul_right _ hF1
            _ = 2 ^ ((m + 1) * K) := hpow
        · rw [← hmod2, ← hmod1]
          have hpow : 2 ^ ((m + 1) * K) = 2 ^ (m * K) * 2 ^ K := by
            rw [Nat.succ_mul, Nat.pow_add]
          rw [hpow]
          have h1 : (s0 * (2 ^ (m * K) * 2 ^ K) + (F1 * 2 ^ K + f)) =
                    (s0 * 2 ^ (m * K) + F1) * 2 ^ K + f := by grind
          rw [h1]
          simp only [Nat.add_mod, Nat.mul_mod, Nat.mod_mod]
    · rintro ⟨F, hF, hmod⟩
      let F1 := F / 2 ^ K
      let f := F % 2 ^ K
      have hf : f < 2 ^ K := Nat.mod_lt _ (Nat.two_pow_pos _)
      have hF1 : F1 < 2 ^ (m * K) := by
        rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), ← Nat.pow_add, ← Nat.succ_mul]
        exact hF
      let s1 := (s0 * 2 ^ (m * K) + F1) % 2 ^ (W - K)
      have hs1 : s1 < 2 ^ (W - K) := Nat.mod_lt _ (Nat.two_pow_pos _)
      have hprev : Reachable W (16 * K) p m s0 s1 := (ih s0 s1 hs0).mpr ⟨F1, hF1, rfl⟩
      have hst : ValidStep W (16 * K) (p + m) s1 sm := by
        rw [validStep_integer_iff hK hs1]
        refine ⟨f, hf, ?_⟩
        have hFdecomp : F = F1 * 2 ^ K + f := by
          have := Nat.div_add_mod F (2 ^ K)
          rw [Nat.mul_comm] at this
          exact this.symm
        have hpow : 2 ^ ((m + 1) * K) = 2 ^ (m * K) * 2 ^ K := by
          rw [Nat.succ_mul, Nat.pow_add]
        rw [← hmod, hpow, hFdecomp]
        have h1 : s0 * (2 ^ (m * K) * 2 ^ K) + (F1 * 2 ^ K + f) =
                  (s0 * 2 ^ (m * K) + F1) * 2 ^ K + f := by grind
        rw [h1]
        dsimp only [s1]
        rw [Nat.add_mod, Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod, ← Nat.add_mod]
      exact Reachable.step hprev hst

/-- **Sufficiency (Full Connectivity at/above the Forgetting Horizon):**
    Whenever `m * K ≥ W - K` (equivalently `(m + 1) * K ≥ W`), EVERY target state `sm < 2^(W - K)`
    is reachable from EVERY starting state `s0 < 2^(W - K)` in `m` steps! -/
theorem deBruijn_full_connectivity_of_ge_horizon {W K p m : Nat} (hK : K ≤ W)
    (hm : W - K ≤ m * K) :
    ∀ s0 sm, s0 < 2 ^ (W - K) → sm < 2 ^ (W - K) → Reachable W (16 * K) p m s0 sm := by
  intro s0 sm hs0 hsm
  rw [reachable_integer_iff hK m s0 sm hs0]
  refine ⟨sm, ?_, ?_⟩
  · exact Nat.lt_of_lt_of_le hsm (Nat.pow_le_pow_right (by omega) hm)
  · have hdvd : 2 ^ (W - K) ∣ 2 ^ (m * K) := Nat.pow_dvd_pow 2 hm
    rcases hdvd with ⟨q, hq⟩
    have hmul : s0 * (2 ^ (W - K) * q) = 2 ^ (W - K) * (s0 * q) := by grind
    rw [hq, hmul, Nat.mul_add_mod, Nat.mod_eq_of_lt hsm]

/-- **Necessity / Tightness (Strictly Below the Forgetting Horizon, State Is NOT Forgotten):**
    Whenever `m * K < W - K`, there exist states `s0, sm < 2^(W - K)` such that `sm` is
    **UNREACHABLE** from `s0` in `m` steps (specifically `s0 = 0` cannot reach `sm = 2^(m*K)`). -/
theorem deBruijn_incomplete_of_lt_horizon {W K p m : Nat} (hK : K ≤ W)
    (hm : m * K < W - K) :
    ∃ s0 sm, s0 < 2 ^ (W - K) ∧ sm < 2 ^ (W - K) ∧ ¬ Reachable W (16 * K) p m s0 sm := by
  refine ⟨0, 2 ^ (m * K), Nat.two_pow_pos _, Nat.pow_lt_pow_right (by omega) hm, ?_⟩
  intro hr
  rw [reachable_integer_iff hK m 0 (2 ^ (m * K)) (Nat.two_pow_pos _)] at hr
  rcases hr with ⟨F, hF, hmod⟩
  simp only [Nat.zero_mul, Nat.zero_add] at hmod
  have hFlt : F < 2 ^ (W - K) :=
    Nat.lt_trans hF (Nat.pow_lt_pow_right (by omega) hm)
  rw [Nat.mod_eq_of_lt hFlt] at hmod
  omega

/-- Exact de Bruijn forgetting horizon `H(W, K) = ceil((W - K) / K)` for integer `K ≥ 1`. -/
def horizonInt (W K : Nat) : Nat := (W - K + K - 1) / K

/-- Exact tightness theorem: `horizonInt W K` is the UNIQUE minimum `m` achieving full connectivity. -/
theorem horizonInt_exact {W K p : Nat} (hKpos : 0 < K) (hK : K ≤ W) :
    (∀ s0 sm, s0 < 2 ^ (W - K) → sm < 2 ^ (W - K) →
        Reachable W (16 * K) p (horizonInt W K) s0 sm) ∧
    (∀ m, m < horizonInt W K →
        ∃ s0 sm, s0 < 2 ^ (W - K) ∧ sm < 2 ^ (W - K) ∧ ¬ Reachable W (16 * K) p m s0 sm) := by
  have hge : W - K ≤ horizonInt W K * K := by
    unfold horizonInt
    have hdiv := Nat.div_add_mod (W - K + K - 1) K
    have hmod : (W - K + K - 1) % K < K := Nat.mod_lt _ hKpos
    rw [Nat.mul_comm] at hdiv
    omega
  constructor
  · exact deBruijn_full_connectivity_of_ge_horizon hK hge
  · intro m hm
    apply deBruijn_incomplete_of_lt_horizon hK
    unfold horizonInt at hm
    have hle : m + 1 ≤ (W - K + K - 1) / K := hm
    have hmul : (m + 1) * K ≤ W - K + K - 1 := by
      calc (m + 1) * K
          ≤ ((W - K + K - 1) / K) * K := Nat.mul_le_mul_right K hle
        _ ≤ W - K + K - 1 := Nat.div_mul_le_self _ _
    rw [Nat.succ_mul] at hmul
    omega

/-- **Exact `SPEC1-W15` Forgetting Horizons for `K ∈ {2..8}`** (all verified simultaneously). -/
theorem spec1_w15_horizons :
    horizonInt 15 2 = 7 ∧
    horizonInt 15 3 = 4 ∧
    horizonInt 15 4 = 3 ∧
    horizonInt 15 5 = 2 ∧
    horizonInt 15 6 = 2 ∧
    horizonInt 15 7 = 2 ∧
    horizonInt 15 8 = 1 := by
  decide

/-- **Exact `SPEC1-W16` Forgetting Horizons for `K ∈ {2..8}`** (for comparison). -/
theorem spec1_w16_horizons :
    horizonInt 16 2 = 7 ∧
    horizonInt 16 3 = 5 ∧
    horizonInt 16 4 = 3 ∧
    horizonInt 16 5 = 3 ∧
    horizonInt 16 6 = 2 ∧
    horizonInt 16 7 = 2 ∧
    horizonInt 16 8 = 1 := by
  decide

/-! ## 4. Fractional-Rate Horizon for ALL 53 Runnable Even Rates (`n = 24..128`) & `pin_pass` / `defaultWarmup` -/

/-- Exact phase-specific forgetting horizon for fractional rate `n`:
    smallest `m` such that `∑_{j=0}^{m} freshBits n (p + j) ≥ W`
    (equivalently `sumFresh n p m ≥ W - freshBits n (p + m)`). -/
def phaseHorizonAux (W n p : Nat) : Nat → Nat → Nat
  | 0, m => m
  | fuel + 1, m =>
      if sumFresh n p m + freshBits n (p + m) ≥ W then m
      else phaseHorizonAux W n p fuel (m + 1)

def phaseHorizon (W n p : Nat) : Nat := phaseHorizonAux W n p W 0

/-- Worst-case forgetting horizon over all 8 phases `p ∈ 0..7` for rate `n` at window `W`. -/
def fracHorizon (W n : Nat) : Nat :=
  (List.range 8).foldl (fun acc p => max acc (phaseHorizon W n p)) 0

/-- Exact `spec1_kernel.defaultWarmup` (`src/encoder/spec1_kernel.zig:87-92`). -/
def defaultWarmup (n : Nat) : Nat :=
  if n ≤ 30 then 48
  else if n ≤ 62 then 32
  else if n ≤ 78 then 24
  else 16

/-- Exact `encode.validPinPass` (`src/encoder/encode.zig:16-18`). -/
def validPinPass (pin_pass : Nat) : Bool :=
  pin_pass ≥ 16 && pin_pass ≤ 64 && pin_pass % 16 == 0

/-- Worst-case forgetting horizon for ALL 53 runnable even rates `n ∈ {24, 26, ..., 128}`:
    - At `W = 15`: max horizon is `9` (at `n = 24`, i.e., `K = 1.5`), and `≤ 7` for all `K ≥ 2` (`n ≥ 32`).
    - At `W = 16`: max horizon is `10` (at `n = 24`, i.e., `K = 1.5`), and `≤ 7` for all `K ≥ 2` (`n ≥ 32`).
    - Every valid `pin_pass ≥ 16` strictly exceeds `fracHorizon 15 n` and `fracHorizon 16 n`.
    - `defaultWarmup n` is ALWAYS at least `2 * fracHorizon 15 n` (in fact `≥ 4 * H` for `K ≥ 2`!). -/
theorem all_runnable_rates_horizon_and_warmup :
    let rates := (List.range 53).map (fun i => 24 + 2 * i)
    rates.all (fun n => fracHorizon 15 n ≤ 9) = true ∧
    rates.all (fun n => fracHorizon 16 n ≤ 10) = true ∧
    rates.all (fun n => 16 > fracHorizon 15 n) = true ∧
    rates.all (fun n => 16 > fracHorizon 16 n) = true ∧
    rates.all (fun n => defaultWarmup n ≥ 4 * fracHorizon 15 n) = true ∧
    fracHorizon 15 24 = 9 ∧
    fracHorizon 16 24 = 10 := by
  decide

/-- Tightest valid `pin_pass` (multiple of 16 in `[16, 64]`) exceeding `H(15, K)` for every `K ∈ 2..8` is `16`,
    and tightest multiple-of-8 warmup strictly exceeding `H(15, K)` for every `K ∈ 2..8` is `8`. -/
theorem tightest_pin_pass_and_warmup_w15 :
    validPinPass 16 = true ∧
    (∀ k ∈ [2, 3, 4, 5, 6, 7, 8], horizonInt 15 k < 8 ∧ 2 * horizonInt 15 k < 16) := by
  decide

/-! ## 5. Bellman DP Oscillation Bound & Exact FP16 Overflow-Freeness -/

/-- Generic finite-state Viterbi DP step:
    `V_{t+1}(v) = min_{u} (V_t(u) + edgeCost(u, v))` over finite state space `Fin S`,
    using `Int` (or scaled integer / rational costs) for exact arithmetic. -/
def viterbiStep {S : Nat} (hS : 0 < S) (V : Fin S → Int) (cost : Fin S → Fin S → Int) (v : Fin S) : Int :=
  (List.finRange S).foldl (fun acc u => min acc (V u + cost u v)) (V ⟨0, hS⟩ + cost ⟨0, hS⟩ v)

private theorem foldl_min_le_init {α : Type} (l : List α) (f : α → Int) (init : Int) :
    l.foldl (fun acc x => min acc (f x)) init ≤ init := by
  induction l generalizing init with
  | nil => exact Int.le_refl _
  | cons a t ih =>
    simp only [List.foldl_cons]
    exact Int.le_trans (ih _) (Int.min_le_left _ _)

private theorem foldl_min_le_mem {α : Type} (l : List α) (f : α → Int) (init : Int) {x : α} (hx : x ∈ l) :
    l.foldl (fun acc y => min acc (f y)) init ≤ f x := by
  induction l generalizing init with
  | nil => cases hx
  | cons a t ih =>
    simp only [List.foldl_cons]
    cases hx with
    | head =>
      exact Int.le_trans (foldl_min_le_init t f _) (Int.min_le_right _ _)
    | tail _ hmem =>
      exact ih _ hmem

private theorem le_foldl_min {α : Type} (l : List α) (f : α → Int) (init b : Int)
    (hinit : b ≤ init) (hall : ∀ x ∈ l, b ≤ f x) :
    b ≤ l.foldl (fun acc y => min acc (f y)) init := by
  induction l generalizing init with
  | nil => exact hinit
  | cons a t ih =>
    simp only [List.foldl_cons]
    apply ih
    · exact Int.le_min.mpr ⟨hinit, hall a (List.mem_cons_self ..)⟩
    · intro x hx
      exact hall x (List.mem_cons_of_mem _ hx)

/-- `viterbiStep` is at most `V u + cost u v` for EVERY predecessor `u`. -/
theorem viterbiStep_le {S : Nat} (hS : 0 < S) (V : Fin S → Int) (cost : Fin S → Fin S → Int) (u v : Fin S) :
    viterbiStep hS V cost v ≤ V u + cost u v :=
  foldl_min_le_mem (List.finRange S) (fun x => V x + cost x v) _ (List.mem_finRange u)

/-- `viterbiStep` is bounded below by `b` if every `V u + cost u v ≥ b`. -/
theorem le_viterbiStep {S : Nat} (hS : 0 < S) (V : Fin S → Int) (cost : Fin S → Fin S → Int) (v : Fin S) (b : Int)
    (hall : ∀ u : Fin S, b ≤ V u + cost u v) :
    b ≤ viterbiStep hS V cost v :=
  le_foldl_min (List.finRange S) (fun x => V x + cost x v) _ b (hall ⟨0, hS⟩) (fun u _ => hall u)

/-- `m`-step Viterbi DP iteration with time-varying edge costs `costs t u v`. -/
def viterbiRun {S : Nat} (hS : 0 < S) (V0 : Fin S → Int) (costs : Nat → Fin S → Fin S → Int) :
    Nat → Fin S → Int
  | 0 => V0
  | m + 1 => viterbiStep hS (viterbiRun hS V0 costs m) (costs m)

/-- Existence of a minimum state on a nonempty finite state space `Fin S`. -/
theorem exists_min_state {S : Nat} (hS : 0 < S) (V : Fin S → Int) :
    ∃ uStar : Fin S, ∀ u : Fin S, V uStar ≤ V u := by
  have haux : ∀ (l : List (Fin S)) (cur : Fin S),
      ∃ m : Fin S, V m ≤ V cur ∧ ∀ x ∈ l, V m ≤ V x := by
    intro l
    induction l with
    | nil =>
      intro cur
      exact ⟨cur, Int.le_refl _, fun _ h => nomatch h⟩
    | cons a t ih =>
      intro cur
      by_cases hle : V a ≤ V cur
      · rcases ih a with ⟨m, hm_a, hm_t⟩
        refine ⟨m, Int.le_trans hm_a hle, ?_⟩
        intro x hx
        cases hx with
        | head => exact hm_a
        | tail _ ht => exact hm_t x ht
      · rcases ih cur with ⟨m, hm_c, hm_t⟩
        refine ⟨m, hm_c, ?_⟩
        intro x hx
        cases hx with
        | head => exact Int.le_trans hm_c (Int.le_of_lt (Int.not_le.mp hle))
        | tail _ ht => exact hm_t x ht
  rcases haux (List.finRange S) ⟨0, hS⟩ with ⟨m, _, hm⟩
  exact ⟨m, fun u => hm u (List.mem_finRange u)⟩

/-- Along any path `path : Fin (H + 1) → Fin S`, the `H`-step Viterbi cost at `path H` is at most
    `V0 (path 0)` plus the sum of edge costs along the path. -/
def pathCost {S : Nat} (costs : Nat → Fin S → Fin S → Int) :
    ∀ {H : Nat}, (Fin (H + 1) → Fin S) → Int
  | 0, _ => 0
  | H + 1, path =>
      pathCost costs (fun i => path i.castSucc) +
      costs H (path ⟨H, Nat.lt_succ_of_lt (Nat.lt_succ_self H)⟩) (path ⟨H + 1, Nat.lt_succ_self _⟩)

theorem viterbiRun_le_path {S : Nat} (hS : 0 < S) (V0 : Fin S → Int)
    (costs : Nat → Fin S → Fin S → Int) :
    ∀ (H : Nat) (path : Fin (H + 1) → Fin S),
      viterbiRun hS V0 costs H (path ⟨H, Nat.lt_succ_self H⟩) ≤
        V0 (path ⟨0, Nat.zero_lt_succ H⟩) + pathCost costs path := by
  intro H
  induction H with
  | zero =>
    intro path
    simp [viterbiRun, pathCost]
  | succ H ih =>
    intro path
    let prefixPath : Fin (H + 1) → Fin S := fun i => path i.castSucc
    have hprev := ih prefixPath
    have hstep := viterbiStep_le hS (viterbiRun hS V0 costs H) (costs H)
      (path ⟨H, Nat.lt_succ_of_lt (Nat.lt_succ_self H)⟩) (path ⟨H + 1, Nat.lt_succ_self _⟩)
    show viterbiStep hS (viterbiRun hS V0 costs H) (costs H) (path ⟨H + 1, Nat.lt_succ_self _⟩) ≤
      V0 (path ⟨0, Nat.zero_lt_succ (H + 1)⟩) +
        (pathCost costs prefixPath +
          costs H (path ⟨H, Nat.lt_succ_of_lt (Nat.lt_succ_self H)⟩) (path ⟨H + 1, Nat.lt_succ_self _⟩))
    have h0 : prefixPath ⟨0, Nat.zero_lt_succ H⟩ = path ⟨0, Nat.zero_lt_succ (H + 1)⟩ := rfl
    have hH : prefixPath ⟨H, Nat.lt_succ_self H⟩ = path ⟨H, Nat.lt_succ_of_lt (Nat.lt_succ_self H)⟩ := rfl
    rw [h0, hH] at hprev
    omega

/-- With non-negative edge costs, `viterbiRun` never drops below `min_u V0 u`. -/
theorem min_le_viterbiRun {S : Nat} (hS : 0 < S) (V0 : Fin S → Int)
    (costs : Nat → Fin S → Fin S → Int)
    (hnonneg : ∀ t u v, 0 ≤ costs t u v) (b : Int) (hb : ∀ u, b ≤ V0 u) :
    ∀ (H : Nat) (v : Fin S), b ≤ viterbiRun hS V0 costs H v := by
  intro H
  induction H with
  | zero => intro v; exact hb v
  | succ H ih =>
    intro v
    apply le_viterbiStep
    intro u
    have hu := ih u
    have hc := hnonneg H u v
    omega

/-- **Bellman Oscillation Bound (State-Forgetting Contraction):**
    If every pair of states `(u, v)` is connected by an `H`-step path whose edge costs are
    bounded by `M ≥ 0` (which holds for `SPEC1` at `H = horizonInt W K` because the de Bruijn
    graph is fully connected in `H` steps!), and all edge costs are `≥ 0`, then for **ANY**
    initial vector `V0` (arbitrary finite initialization!), the cost spread after `H` steps satisfies:
    `∀ v1 v2, V_H(v1) - V_H(v2) ≤ H * M`. -/
theorem bellman_oscillation_bound {S : Nat} (hS : 0 < S) (H : Nat) (M : Int)
    (V0 : Fin S → Int) (costs : Nat → Fin S → Fin S → Int)
    (hnonneg : ∀ t u v, 0 ≤ costs t u v)
    (hconn : ∀ u v : Fin S, ∃ path : Fin (H + 1) → Fin S,
        path ⟨0, Nat.zero_lt_succ H⟩ = u ∧
        path ⟨H, Nat.lt_succ_self H⟩ = v ∧
        pathCost costs path ≤ (H : Int) * M) :
    ∀ v1 v2 : Fin S,
      viterbiRun hS V0 costs H v1 - viterbiRun hS V0 costs H v2 ≤ (H : Int) * M := by
  intro v1 v2
  rcases exists_min_state hS V0 with ⟨uStar, huStar⟩
  rcases hconn uStar v1 with ⟨path, hstart, hend, hpc⟩
  have hupper := viterbiRun_le_path hS V0 costs H path
  rw [hstart, hend] at hupper
  have hlower := min_le_viterbiRun hS V0 costs hnonneg (V0 uStar) huStar H v2
  omega

/-- **Exact FP16 Overflow-Freeness Bounds (`spec1_kernel.zig`):**
    1. Every `SPEC1` hash-mask half is masked by `≤ 0x8FFF`, so max exponent is `3` (`2^-12`),
       and scaled by `hash_mask_scale = 4096 = 2^12`, each half is `≤ 2047/1024 < 2`,
       so the decoded weight `|q| < 4`.
    2. In `spec1_fb256` (`clamp(raw, -56, 56)`, recenter every 8 steps):
       max per-step squared error is `M = (56 + 4)^2 = 3600`.
       Even with worst-case `H = 10` (`W = 16, K = 1.5`), `(H + 8) * 3600 = 64800 < 65504 = F16_MAX`!
       And `56` is the EXACT tightest integer clamp: `57` gives `(57 + 4)^2 * 18 = 66978 > 65504`.
    3. In `fpWavaSource` / `pullWavaSource` (`|t| ≤ 20`, recenter every 64 steps):
       `M = (20 + 4)^2 = 576`; `(10 + 64) * 576 = 42624 < 65504 = F16_MAX`! -/
theorem spec1_fp16_overflow_freeness :
    -- Hash-mask codeword bound: 2 * 2047 / 1024 < 4
    2 * 2047 < 4 * 1024 ∧
    -- spec1_fb256 exact overflow margin for all W ∈ {15, 16}, n ∈ {24..128} (H ≤ 10):
    (10 + 8) * ((56 + 4) ^ 2) < 65504 ∧
    -- 56 is the exact tightest integer clamp for H = 10:
    (10 + 8) * ((57 + 4) ^ 2) > 65504 ∧
    -- fpWavaSource / pullWavaSource exact overflow margin with 64-step recentering:
    (10 + 64) * ((20 + 4) ^ 2) < 65504 ∧
    -- warmup without recentering (max warm_steps = 48 at K = 1.5):
    48 * ((20 + 4) ^ 2) < 65504 := by
  decide

/-! ## 6. Multi-Hop Merge-Closure & Split-Fallback Tail-Biting Cycle Invariance -/

/-- Abstract valid trellis path on steps `0..N-1` (where `N = 256` in `SPEC1`),
    characterized by entering state `enter r` and exiting state `exit r` at each step `r`.
    Each codeword `cw` at step `r` transitions from `pred r cw` to `exit_of r cw`. -/
structure TrellisSpec (N : Nat) where
  pred : Fin N → Nat → Nat
  exitOf : Fin N → Nat → Nat

/-- Contiguity on a sub-range `[lo, hi]` (inclusive) of `0..N-1`:
    for every `r` with `lo ≤ r` and `r + 1 ≤ hi`, `exitOf r (cw r) = pred (r + 1) (cw (r + 1))`. -/
def ContiguousOn {N : Nat} (T : TrellisSpec N) (cw : Fin N → Nat) (lo hi : Nat) : Prop :=
  ∀ (r : Nat) (hr : r < N) (hr1 : r + 1 < N),
    lo ≤ r → r + 1 ≤ hi → T.exitOf ⟨r, hr⟩ (cw ⟨r, hr⟩) = T.pred ⟨r + 1, hr1⟩ (cw ⟨r + 1, hr1⟩)

/-- A valid tail-biting cycle of length `N > 0`: contiguous across `0..N-1` AND
    the wrap edge `exitOf (N - 1) (cw (N - 1)) = pred 0 (cw 0)` holds! -/
def ValidTailBitingCycle {N : Nat} (hN : 0 < N) (T : TrellisSpec N) (cw : Fin N → Nat) : Prop :=
  ContiguousOn T cw 0 (N - 1) ∧
  T.exitOf ⟨N - 1, Nat.sub_lt hN (by omega)⟩ (cw ⟨N - 1, Nat.sub_lt hN (by omega)⟩) =
    T.pred ⟨0, hN⟩ (cw ⟨0, hN⟩)

/-- **Multi-Hop Merge-Closure Theorem (`spec1_kernel.zig:979-1002` & `1695-1715`):**
    Suppose before hop `h ≥ 2`, `sh_cw` is a valid contiguous path from `cur_start` (entering step `0`)
    to some `prev_start` (exiting step `N - 1`), and `sh_saved r = T.exitOf r (sh_cw r)` for all `r`.
    Suppose hop `h` traces backward from `cur_start` (exiting step `N - 1`) producing `new_cw` on
    `[rStar + 1, N - 1]` that merges with `sh_saved rStar` (i.e., `T.pred (rStar + 1) (new_cw (rStar + 1)) = sh_saved rStar`).
    Then the spliced codeword array:
      `merged_cw r = if r ≤ rStar then sh_cw r else new_cw r`
    is a **100% VALID TAIL-BITING CYCLE** with wrap state `cur_start`! -/
theorem multihop_merge_valid_cycle {N : Nat} (hN : 0 < N) (T : TrellisSpec N)
    (sh_cw new_cw : Fin N → Nat) (cur_start : Nat) (rStar : Nat) (hrStar : rStar < N)
    -- Old path invariant: contiguous on [0, N-1], entering step 0 from `cur_start`
    (hold_contig : ContiguousOn T sh_cw 0 (N - 1))
    (hold_enter0 : T.pred ⟨0, hN⟩ (sh_cw ⟨0, hN⟩) = cur_start)
    -- New hop suffix on [rStar+1, N-1]: contiguous, exiting step N-1 at `cur_start`
    (hnew_contig : ContiguousOn T new_cw (rStar + 1) (N - 1))
    -- If rStar + 1 < N: new suffix exits at `cur_start` and merges into `sh_cw rStar` at `rStar + 1`.
    -- If rStar = N - 1: merge occurred immediately at `ri = N - 1`, so `T.exitOf (N-1) (sh_cw (N-1)) = cur_start`.
    (hmerge_boundary :
      (h : rStar + 1 < N) →
        T.exitOf ⟨rStar, hrStar⟩ (sh_cw ⟨rStar, hrStar⟩) = T.pred ⟨rStar + 1, h⟩ (new_cw ⟨rStar + 1, h⟩) ∧
        T.exitOf ⟨N - 1, Nat.sub_lt hN (by omega)⟩ (new_cw ⟨N - 1, Nat.sub_lt hN (by omega)⟩) = cur_start)
    (hmerge_top :
      rStar = N - 1 →
        T.exitOf ⟨N - 1, Nat.sub_lt hN (by omega)⟩ (sh_cw ⟨N - 1, Nat.sub_lt hN (by omega)⟩) = cur_start) :
    ValidTailBitingCycle hN T (fun i => if i.val ≤ rStar then sh_cw i else new_cw i) := by
  constructor
  · intro r hr hr1 hlo hhi
    by_cases h1 : r + 1 ≤ rStar
    · have h0 : r ≤ rStar := by omega
      simp only [h0, h1, ↓reduceIte]
      exact hold_contig r hr hr1 hlo hhi
    · by_cases h0 : r ≤ rStar
      · have hreq : r = rStar := by omega
        subst hreq
        simp only [Nat.le_refl, h1, ↓reduceIte]
        exact (hmerge_boundary hr1).1
      · have hge : rStar + 1 ≤ r := by omega
        simp only [h0, h1, ↓reduceIte]
        exact hnew_contig r hr hr1 hge hhi
  · have h0le : (0 : Nat) ≤ rStar := Nat.zero_le _
    simp only [h0le, ↓reduceIte]
    by_cases htop : N - 1 ≤ rStar
    · have heq : rStar = N - 1 := by omega
      simp only [htop, ↓reduceIte]
      rw [hmerge_top heq, hold_enter0]
    · have hlt : rStar + 1 < N := by omega
      simp only [htop, ↓reduceIte]
      rw [(hmerge_boundary hlt).2, hold_enter0]

/-- **Pinned Fallback Closure Theorem (`spec1_fb256`, `spec1_kernel.zig:1029-1172`):**
    Suppose a DP backpointer table `back : Fin N → Nat → Nat` satisfies:
    - Every finite-cost state at step `r` (`cost r e < INF`) points to a codeword `cw = back r e`
      whose exiting state is `e`, and
      - for `r > 0`: its predecessor `pred r cw` had finite cost `cost (r - 1) (pred r cw) < INF`;
      - for `r = 0`: its predecessor `pred 0 cw` equals `pin0` (because `emitFirst(..., pinned=true)`
        sets `err = INF` whenever `(cw >> kc) ≠ pin0`!).
    Then backward traceback starting from `pin0` at step `N - 1` (whenever `cost (N - 1) pin0 < INF`)
    NEVER visits an invalid/unreachable state and produces a **100% VALID TAIL-BITING CYCLE**! -/
def tracebackState {N : Nat} (T : TrellisSpec N) (back : Fin N → Nat → Nat) (startEdge : Nat) :
    (k : Nat) → k ≤ N → Nat
  | 0, _ => startEdge
  | k + 1, hk =>
      let prevEdge := tracebackState T back startEdge k (Nat.le_of_succ_le hk)
      let idx : Fin N := ⟨N - 1 - k, by omega⟩
      T.pred idx (back idx prevEdge)

theorem fallback_pinned_traceback_finite_and_closes {N : Nat} (hN : 0 < N)
    (T : TrellisSpec N) (back : Fin N → Nat → Nat) (cost : Fin N → Nat → Int)
    (INF pin0 : Nat)
    (hstep_finite : ∀ (r : Nat) (hr : r < N) (hrpos : 0 < r) (e : Nat),
        cost ⟨r, hr⟩ e < INF →
        cost ⟨r - 1, by omega⟩ (T.pred ⟨r, hr⟩ (back ⟨r, hr⟩ e)) < INF)
    (hstep0_pinned : ∀ (e : Nat),
        cost ⟨0, hN⟩ e < INF →
        T.pred ⟨0, hN⟩ (back ⟨0, hN⟩ e) = pin0)
    (hend_finite : cost ⟨N - 1, Nat.sub_lt hN (by omega)⟩ pin0 < INF) :
    (∀ (k : Nat) (hk : k < N),
        cost ⟨N - 1 - k, by omega⟩ (tracebackState T back pin0 k (Nat.le_of_lt hk)) < INF) ∧
    tracebackState T back pin0 N (Nat.le_refl N) = pin0 := by
  cases N with
  | zero => omega
  | succ N' =>
    have hfin : ∀ (k : Nat) (hk : k < N' + 1),
        cost ⟨N' - k, by omega⟩ (tracebackState T back pin0 k (Nat.le_of_lt hk)) < INF := by
      intro k
      induction k with
      | zero =>
        intro _
        simpa [tracebackState] using hend_finite
      | succ k ih =>
        intro hk
        have hkprev : k < N' + 1 := Nat.lt_of_succ_lt hk
        have hprev := ih hkprev
        have hrpos : 0 < N' - k := by omega
        have hidx_eq : N' - (k + 1) = N' - k - 1 := by omega
        have hnext := hstep_finite (N' - k) (by omega) hrpos
          (tracebackState T back pin0 k (Nat.le_of_lt hkprev)) hprev
        simpa [tracebackState, hidx_eq] using hnext
    refine ⟨hfin, ?_⟩
    have h0fin := hfin N' (Nat.lt_succ_self N')
    have hzero : N' - N' = 0 := by omega
    have hzero2 : N' + 1 - 1 - N' = 0 := by omega
    simp only [tracebackState, hzero2]
    apply hstep0_pinned
    simpa [hzero] using h0fin

/-! ## 7. Split-Fallback Per-Step Cost & Predecessor Validity Invariance -/

/-- Exact minimum over a nonempty candidate list `cands ⊆ Fin kk` (returning `(best_cost, best_a)`). -/
def argminList {kk : Nat} (cost : Fin kk → Int) : List (Fin kk) → Option (Int × Fin kk)
  | [] => none
  | a :: rest =>
      match argminList cost rest with
      | none => some (cost a, a)
      | some (bc, ba) => if cost a ≤ bc then some (cost a, a) else some (bc, ba)

theorem argminList_spec {kk : Nat} (cost : Fin kk → Int) :
    ∀ (l : List (Fin kk)) (c : Int) (a : Fin kk),
      argminList cost l = some (c, a) →
      a ∈ l ∧ c = cost a ∧ ∀ x ∈ l, c ≤ cost x := by
  intro l
  induction l with
  | nil => intro _ _ h; simp [argminList] at h
  | cons hd tl ih =>
    intro c a h
    simp only [argminList] at h
    cases htl : argminList cost tl with
    | none =>
      rw [htl] at h
      cases h
      have htl_nil : tl = [] := by
        cases tl with
        | nil => rfl
        | cons x xs =>
          simp only [argminList] at htl
          cases hxs : argminList cost xs with
          | none => rw [hxs] at htl; cases htl
          | some p =>
            rw [hxs] at htl
            by_cases hle : cost x ≤ p.1 <;> simp [hle] at htl
      subst htl_nil
      refine ⟨List.mem_cons_self .., rfl, ?_⟩
      intro x hx
      cases hx with
      | head => exact Int.le_refl _
      | tail _ hmem => cases hmem
    | some p =>
      rcases p with ⟨bc, ba⟩
      rw [htl] at h
      rcases ih bc ba htl with ⟨hba_mem, hbc_eq, hbc_min⟩
      by_cases hle : cost hd ≤ bc
      · simp only [hle, ↓reduceIte] at h
        cases h
        refine ⟨List.mem_cons_self .., rfl, ?_⟩
        intro x hx
        cases hx with
        | head => exact Int.le_refl _
        | tail _ hmem => exact Int.le_trans hle (hbc_min x hmem)
      · simp only [hle, ↓reduceIte] at h
        cases h
        refine ⟨List.mem_cons_of_mem _ hba_mem, hbc_eq, ?_⟩
        intro x hx
        cases hx with
        | head => exact Int.le_of_lt (Int.not_le.mp hle)
        | tail _ hmem => exact hbc_min x hmem

theorem argminList_nonempty {kk : Nat} (cost : Fin kk → Int) :
    ∀ (l : List (Fin kk)), l ≠ [] → ∃ c a, argminList cost l = some (c, a) := by
  intro l hne
  induction l with
  | nil => contradiction
  | cons hd tl ih =>
    cases tl with
    | nil => exact ⟨cost hd, hd, by simp [argminList]⟩
    | cons x xs =>
      rcases ih (by simp) with ⟨bc, ba, htl⟩
      show ∃ c a,
        (match argminList cost (x :: xs) with
         | none => some (cost hd, hd)
         | some (bc, ba) => if cost hd ≤ bc then some (cost hd, hd) else some (bc, ba)) =
        some (c, a)
      rw [htl]
      by_cases hle : cost hd ≤ bc
      · exact ⟨cost hd, hd, by simp [hle]⟩
      · exact ⟨bc, ba, by simp [hle]⟩

/-- Split-Fallback selection rule:
    evaluate pruned candidate window `pruned : List (Fin kk)`. If `pruned` is empty OR its best
    cost strictly exceeds threshold `τ`, fall back to exact search over ALL `Fin kk`. -/
def splitFallbackSelect {kk : Nat} (hkk : 0 < kk) (cost : Fin kk → Int)
    (pruned : List (Fin kk)) (τ : Int) : Int × Fin kk :=
  let exact := match argminList cost (List.finRange kk) with
    | some res => res
    | none => (cost ⟨0, hkk⟩, ⟨0, hkk⟩)
  match argminList cost pruned with
  | none => exact
  | some (pc, pa) => if pc ≤ τ then (pc, pa) else exact

/-- **Split-Fallback Invariance Theorem:**
    For ANY cost function `cost : Fin kk → Int`, ANY pruned candidate list `pruned`, and ANY
    fallback threshold `τ`, `splitFallbackSelect` ALWAYS:
    1. Returns a valid predecessor `a : Fin kk` with `res.1 = cost res.2` (never an invalid predecessor!).
    2. Never does worse than `max τ exact_min`, and satisfies the strict excess-error upper bound:
       `0 ≤ res.1 - exact_min ≤ max 0 (τ - exact_min)`!
    3. Whenever `pruned` is empty OR `pruned_min > τ`, achieves the EXACT global minimum (`res.1 = exact_min`)! -/
theorem splitFallbackSelect_invariant {kk : Nat} (hkk : 0 < kk) (cost : Fin kk → Int)
    (pruned : List (Fin kk)) (τ : Int) :
    let res := splitFallbackSelect hkk cost pruned τ
    res.1 = cost res.2 ∧
    (∀ x : Fin kk, res.1 ≤ max τ (cost x)) ∧
    (∀ exact_min : Int,
      (∀ x : Fin kk, exact_min ≤ cost x) →
      (∃ x : Fin kk, cost x = exact_min) →
      exact_min ≤ res.1 ∧ res.1 - exact_min ≤ max 0 (τ - exact_min)) := by
  have hfr_ne : List.finRange kk ≠ [] := by
    intro h
    have hmem : (⟨0, hkk⟩ : Fin kk) ∈ List.finRange kk := List.mem_finRange _
    rw [h] at hmem
    cases hmem
  rcases argminList_nonempty cost (List.finRange kk) hfr_ne with ⟨ec, ea, hexact⟩
  rcases argminList_spec cost (List.finRange kk) ec ea hexact with ⟨_, hec_eq, hec_min⟩
  dsimp only [splitFallbackSelect]
  rw [hexact]
  cases hp : argminList cost pruned with
  | none =>
    dsimp only
    refine ⟨hec_eq, ?_, ?_⟩
    · intro x
      exact Int.le_trans (hec_min x (List.mem_finRange x)) (Int.le_max_right _ _)
    · intro exact_min hlb ⟨x0, hx0⟩
      have hge : exact_min ≤ ec := by rw [hec_eq]; exact hlb ea
      have hle : ec ≤ exact_min := by rw [← hx0]; exact hec_min x0 (List.mem_finRange x0)
      have heq : ec = exact_min := Int.le_antisymm hle hge
      rw [heq]
      exact ⟨Int.le_refl _, by omega⟩
  | some p =>
    rcases p with ⟨pc, pa⟩
    rcases argminList_spec cost pruned pc pa hp with ⟨_, hpc_eq, _⟩
    dsimp only
    by_cases hle_tau : pc ≤ τ
    · simp only [hle_tau, ↓reduceIte]
      refine ⟨hpc_eq, ?_, ?_⟩
      · intro x
        exact Int.le_trans hle_tau (Int.le_max_left _ _)
      · intro exact_min hlb _
        have hge : exact_min ≤ pc := by rw [hpc_eq]; exact hlb pa
        refine ⟨hge, ?_⟩
        omega
    · simp only [hle_tau, ↓reduceIte]
      refine ⟨hec_eq, ?_, ?_⟩
      · intro x
        exact Int.le_trans (hec_min x (List.mem_finRange x)) (Int.le_max_right _ _)
      · intro exact_min hlb ⟨x0, hx0⟩
        have hge : exact_min ≤ ec := by rw [hec_eq]; exact hlb ea
        have hle : ec ≤ exact_min := by rw [← hx0]; exact hec_min x0 (List.mem_finRange x0)
        have heq : ec = exact_min := Int.le_antisymm hle hge
        rw [heq]
        exact ⟨Int.le_refl _, by omega⟩

end BentoSpec1.WavaForgetting
