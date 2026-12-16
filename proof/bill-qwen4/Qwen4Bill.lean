/-
  Track 5/8 (`lean-bill-qwen4`): Qwen4 Hybrid Static Memory Bill, Pool-Class Envelope,
  RequestTerms/contextFor Soundness, Counterexamples, and Multi-GiB Margin Insights.

  Source files verified (read-only from `origin/main` @ `c64dbc6b7b`):
  - `src/qwen4/qwen4_bill.zig:98-216, 524-652` (`ledgerTermsWithCore`, `ledgerTermsOffloaded`)
  - `src/billing/policy.zig:571-574` (`kvBytesPerTokenAtBits`)
  - `src/billing/ledger.zig:588-617` (`RequestTerms.at`, `contextFor`)
  - `src/tensor/pool_class.zig:8-38` (`classOf`, `classBytes`, `poolBytes`)
  - `src/model.zig:974-1061` (`kvBytesPerToken`, `qsaHistoryBytesPerToken`, `qsaScoreBankBytesPerToken`, `ssmCheckpointBytes`)

  Zero `sorry`, zero `axiom`.
-/

import Std.Tactic.BVDecide

namespace Qwen4Bill

/-! ## 1. Arithmetic Helpers (`divCeil`, `alignForward`) -/

def divCeil (a b : Nat) : Nat :=
  if b = 0 then 0 else (a + b - 1) / b

def alignForward (x a : Nat) : Nat :=
  if a = 0 then x else divCeil x a * a

theorem divCeil_eq (a b : Nat) (hb : 0 < b) : divCeil a b = (a + b - 1) / b := by
  unfold divCeil
  have hne : b ≠ 0 := by omega
  simp [hne]

theorem alignForward_eq (x a : Nat) (ha : 0 < a) : alignForward x a = divCeil x a * a := by
  unfold alignForward
  have hne : a ≠ 0 := by omega
  simp [hne]

theorem divCeil_mul_ge (a b : Nat) (hb : 0 < b) : a ≤ divCeil a b * b := by
  rw [divCeil_eq a b hb]
  have hdm := Nat.div_add_mod (a + b - 1) b
  have hmod := Nat.mod_lt (a + b - 1) hb
  rw [Nat.mul_comm] at hdm
  omega

theorem divCeil_mul_lt (a b : Nat) (hb : 0 < b) : divCeil a b * b < a + b := by
  rw [divCeil_eq a b hb]
  have hdm := Nat.div_add_mod (a + b - 1) b
  rw [Nat.mul_comm] at hdm
  omega

theorem divCeil_mono {a1 a2 b : Nat} (h : a1 ≤ a2) : divCeil a1 b ≤ divCeil a2 b := by
  unfold divCeil
  by_cases hb : b = 0
  · simp [hb]
  · simp only [hb, ↓reduceIte]
    exact Nat.div_le_div_right (by omega)

/-! ## 2. `kvBytesPerTokenAtBits` Exactness at `g64` & `u64` Overflow Counterexample -/

/-- `billing/policy.zig:571-574`: Quantized KV bytes per token from dense BF16 bytes. -/
def kvBytesPerTokenAtBits (dense kv_bits : Nat) : Nat :=
  if kv_bits ≥ 16 then dense else dense * (2 * kv_bits + 1) / 32

/-- Exact physical bytes per token for `n` KV-cache layers, `hkv` KV heads, `head_dim` dims,
    group size 64, at `kv_bits` bits (K+V codes + BF16 scales + BF16 biases). -/
def exactQuantKvBytesG64 (n hkv head_dim kv_bits : Nat) : Nat :=
  let dense_elems := n * hkv * (2 * head_dim)
  let code_bytes := dense_elems * kv_bits / 8
  let groups := dense_elems / 64
  let sb_bytes := groups * 4
  code_bytes + sb_bytes

/-- Exactness theorem: whenever `64 ∣ head_dim` and `kv_bits < 16`, `kvBytesPerTokenAtBits`
    equals `exactQuantKvBytesG64` to the single byte (zero rounding error). -/
theorem kvBytesPerTokenAtBits_exact_g64 (n hkv k kv_bits : Nat) (hbits : kv_bits < 16) :
    kvBytesPerTokenAtBits (n * hkv * (2 * (64 * k)) * 2) kv_bits =
    exactQuantKvBytesG64 n hkv (64 * k) kv_bits := by
  unfold kvBytesPerTokenAtBits exactQuantKvBytesG64
  have hnot : ¬(kv_bits ≥ 16) := by omega
  simp only [hnot, ↓reduceIte]
  have h1 : n * hkv * (2 * (64 * k)) * 2 * (2 * kv_bits + 1) =
            32 * (n * hkv * k * 8 * (2 * kv_bits + 1)) := by
    calc n * hkv * (2 * (64 * k)) * 2 * (2 * kv_bits + 1)
        = n * hkv * (k * 256) * (2 * kv_bits + 1) := by
            have : 2 * (64 * k) * 2 = k * 256 := by omega
            rw [Nat.mul_assoc (n * hkv), this]
      _ = 32 * (n * hkv * k * 8 * (2 * kv_bits + 1)) := by
            simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  have h2 : n * hkv * (2 * (64 * k)) * kv_bits = 8 * (n * hkv * k * 16 * kv_bits) := by
    calc n * hkv * (2 * (64 * k)) * kv_bits
        = n * hkv * (k * 128) * kv_bits := by
            have : 2 * (64 * k) = k * 128 := by omega
            rw [this]
      _ = 8 * (n * hkv * k * 16 * kv_bits) := by
            simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  have h3 : n * hkv * (2 * (64 * k)) = 64 * (n * hkv * k * 2) := by
    simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  rw [h1, Nat.mul_div_right _ (by decide), h2, Nat.mul_div_right _ (by decide),
      h3, Nat.mul_div_right _ (by decide)]
  calc n * hkv * k * 8 * (2 * kv_bits + 1)
      = n * hkv * k * (8 * (2 * kv_bits + 1)) := Nat.mul_assoc ..
    _ = n * hkv * k * (16 * kv_bits + 8) := by congr 1; omega
    _ = n * hkv * k * (16 * kv_bits) + n * hkv * k * 8 := Nat.mul_add ..
    _ = n * hkv * k * 16 * kv_bits + n * hkv * k * 2 * 4 := by
        rw [Nat.mul_assoc (n * hkv * k) 16 kv_bits, Nat.mul_assoc (n * hkv * k) 2 4]

/-- Concrete `u64` overflow counterexample in `billing/policy.zig:573`:
    `dense * (2 * kv_bits + 1) / 32` uses non-saturating `*` on `u64`, so when `dense`
    comes from a saturated `*|`, multiplying by `2 * kv_bits + 1` wraps/panics in Zig. -/
theorem kvBytesPerTokenAtBits_u64_overflow_counterexample :
    let dense : BitVec 64 := 0x1000000000000000#64
    let kv_bits : BitVec 64 := 8
    dense * (2#64 * kv_bits + 1#64) = dense ∧
    dense.toNat * (2 * kv_bits.toNat + 1) ≥ 2^64 := by
  decide

/-! ## 3. QSA History/Score-Bank Exactness vs Double-Floor Truncation Counterexample -/

/-- `model.zig:1017`: `qsaHistoryBytesPerToken = n * (2 * idx_hd) / ratio`. -/
def qsaHistoryPerTok (n idx_hd ratio : Nat) : Nat :=
  n * (2 * idx_hd) / ratio

/-- `qwen4_bill.zig:117-118`: `extra_trunk_qsa = (base_trunk_qsa / n) * extra_attn`. -/
def extraQsaBilled (n idx_hd ratio extra_attn : Nat) : Nat :=
  (qsaHistoryPerTok n idx_hd ratio / n) * extra_attn

/-- When `ratio ∣ idx_hd` (e.g., Qwen4 release: `idx_hd = 128`, `ratio = 4`),
    `qsaHistoryPerTok` and `extraQsaBilled` have zero rounding error. -/
theorem qsa_history_exact_when_div (n k ratio extra_attn : Nat) (hn : 0 < n) (hr : 0 < ratio) :
    qsaHistoryPerTok n (ratio * k) ratio = n * (2 * k) ∧
    extraQsaBilled n (ratio * k) ratio extra_attn = extra_attn * (2 * k) := by
  unfold extraQsaBilled qsaHistoryPerTok
  have hmul : n * (2 * (ratio * k)) = ratio * (n * (2 * k)) := by
    simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  rw [hmul, Nat.mul_div_right _ hr]
  refine ⟨rfl, ?_⟩
  rw [Nat.mul_div_right _ hn, Nat.mul_comm]

/-- Concrete truncation counterexample when `ratio ∤ 2 * idx_hd` (`n = 10, idx_hd = 128,
    ratio = 6, extra_attn = 8`): true bytes/tok is `8 * 256 / 6 = 341.33`, while
    `extraQsaBilled` computes `(426 / 10) * 8 = 336`, under-billing by `> 5.33 B/tok`
    (`> 1.3 MiB` at 256K context). -/
theorem qsa_history_truncation_counterexample :
    extraQsaBilled 10 128 6 8 = 336 ∧
    extraQsaBilled 10 128 6 8 * 6 + 32 = 8 * (2 * 128) := by
  decide

/-! ## 4. Fundamental Pool-Class Soundness Theorem (`src/tensor/pool_class.zig`) -/

def poolPageBytes : Nat := 16384
def poolSteps : Nat := 16

/-- Exact page-level model of `pool_class.zig:8-38`:
    For `pages ≤ 16`: `pages`. For `pages > 16`: `divCeil pages (2^(log2 pages - 4)) * 2^(log2 pages - 4)`. -/
def poolAllocPages (pages : Nat) : Nat :=
  if pages ≤ poolSteps then pages
  else
    let shift := Nat.log2 pages - 4
    let unit := 2 ^ shift
    divCeil pages unit * unit

def poolBytes (len : Nat) : Nat :=
  if len = 0 then 0
  else poolAllocPages (divCeil len poolPageBytes) * poolPageBytes

/-- Helper: `2 ^ (Nat.log2 pages - 4) * 16 ≤ pages` whenever `pages ≥ 16`. -/
theorem pow2_log2_sub4_mul16_le (pages : Nat) (hp : 16 ≤ pages) :
    2 ^ (Nat.log2 pages - 4) * 16 ≤ pages := by
  have hlog_ge : 4 ≤ Nat.log2 pages := (Nat.le_log2 (by omega)).mpr (by omega)
  have hpow_le : 2 ^ Nat.log2 pages ≤ pages := Nat.log2_self_le (by omega)
  have heq : 2 ^ (Nat.log2 pages - 4) * 16 = 2 ^ Nat.log2 pages := by
    have : (16 : Nat) = 2 ^ 4 := by decide
    rw [this, ← Nat.pow_add]
    congr 1
    omega
  omega

/-- Single-buffer page-level upper bound: `pages ≤ poolAllocPages pages ≤ pages + (pages - 1) / 16`. -/
theorem poolAllocPages_le (pages : Nat) :
    pages ≤ poolAllocPages pages ∧ poolAllocPages pages ≤ pages + (pages - 1) / 16 := by
  unfold poolAllocPages poolSteps
  by_cases h16 : pages ≤ 16
  · simp only [h16, ↓reduceIte]
    omega
  · simp only [h16, ↓reduceIte]
    have hu_pos : 0 < 2 ^ (Nat.log2 pages - 4) := Nat.pow_pos (by decide)
    have hge : pages ≤ divCeil pages (2 ^ (Nat.log2 pages - 4)) * 2 ^ (Nat.log2 pages - 4) :=
      divCeil_mul_ge pages _ hu_pos
    have hlt : divCeil pages (2 ^ (Nat.log2 pages - 4)) * 2 ^ (Nat.log2 pages - 4) <
               pages + 2 ^ (Nat.log2 pages - 4) :=
      divCeil_mul_lt pages _ hu_pos
    have h16u : 2 ^ (Nat.log2 pages - 4) * 16 ≤ pages := pow2_log2_sub4_mul16_le pages (by omega)
    by_cases heq : 2 ^ (Nat.log2 pages - 4) * 16 = pages
    · have hdiv : divCeil pages (2 ^ (Nat.log2 pages - 4)) * 2 ^ (Nat.log2 pages - 4) = pages := by
        rw [divCeil_eq pages _ hu_pos]
        generalize hu : 2 ^ (Nat.log2 pages - 4) = u at hu_pos heq ⊢
        have hstep : (u * 16 + u - 1) / u = 16 := by
          have : u * 16 + u - 1 = (u - 1) + 16 * u := by omega
          rw [this, Nat.add_mul_div_right _ _ hu_pos, Nat.div_eq_of_lt (by omega)]
        rw [← heq, hstep, Nat.mul_comm]
      omega
    · have hstrict : 2 ^ (Nat.log2 pages - 4) * 16 ≤ pages - 1 := by omega
      have hu_le : 2 ^ (Nat.log2 pages - 4) ≤ (pages - 1) / 16 :=
        (Nat.le_div_iff_mul_le (by decide)).mpr hstrict
      omega

/-- Single-buffer byte-level upper bound:
    `len ≤ poolBytes len ≤ len + len / 16 + poolPageBytes`. -/
theorem poolBytes_single_bound (len : Nat) :
    len ≤ poolBytes len ∧ poolBytes len ≤ len + len / 16 + poolPageBytes := by
  unfold poolBytes
  by_cases h0 : len = 0
  · subst h0; simp [poolPageBytes]
  · simp only [h0, ↓reduceIte]
    have hP : 0 < poolPageBytes := by decide
    have hpages_ge : len ≤ divCeil len poolPageBytes * poolPageBytes := divCeil_mul_ge len poolPageBytes hP
    have hpages_lt : divCeil len poolPageBytes * poolPageBytes < len + poolPageBytes :=
      divCeil_mul_lt len poolPageBytes hP
    have hpages_pos : 1 ≤ divCeil len poolPageBytes := by
      cases h : divCeil len poolPageBytes with
      | zero => rw [h, Nat.zero_mul] at hpages_ge; omega
      | succ _ => omega
    have ⟨hlo, hhi⟩ := poolAllocPages_le (divCeil len poolPageBytes)
    refine ⟨Nat.le_trans hpages_ge (Nat.mul_le_mul_right poolPageBytes hlo), ?_⟩
    generalize hpg : divCeil len poolPageBytes = pages at hpages_ge hpages_lt hpages_pos hlo hhi ⊢
    have hpm1_le : (pages - 1) * poolPageBytes ≤ len := by
      have : pages * poolPageBytes = (pages - 1) * poolPageBytes + poolPageBytes := by
        have hp1 : pages = (pages - 1) + 1 := by omega
        calc pages * poolPageBytes = ((pages - 1) + 1) * poolPageBytes := by rw [← hp1]
          _ = (pages - 1) * poolPageBytes + poolPageBytes := by simp [Nat.add_mul]
      omega
    have hslack_mul : ((pages - 1) / 16) * poolPageBytes * 16 ≤ len := by
      have h1 : ((pages - 1) / 16) * 16 ≤ pages - 1 := Nat.div_mul_le_self (pages - 1) 16
      have h2 : ((pages - 1) / 16) * 16 * poolPageBytes ≤ (pages - 1) * poolPageBytes :=
        Nat.mul_le_mul_right poolPageBytes h1
      have hcomm : ((pages - 1) / 16) * poolPageBytes * 16 = ((pages - 1) / 16) * 16 * poolPageBytes := by
        simp only [Nat.mul_comm, Nat.mul_left_comm]
      omega
    have hslack_le : ((pages - 1) / 16) * poolPageBytes ≤ len / 16 :=
      (Nat.le_div_iff_mul_le (by decide)).mpr hslack_mul
    have halloc_le : poolAllocPages pages * poolPageBytes ≤
        pages * poolPageBytes + ((pages - 1) / 16) * poolPageBytes := by
      have := Nat.mul_le_mul_right poolPageBytes hhi
      rwa [Nat.add_mul] at this
    omega

/-- Multi-buffer pool-class soundness theorem (`qwen4_bill.zig:167, 200, 591, 639`):
    Summing `poolBytes` over ANY `k` buffers with total raw bytes `R = bs.sum` is ALWAYS
    bounded above by `R + divCeil R 16 + k * poolPageBytes`. -/
def sumPoolBytes (bs : List Nat) : Nat :=
  bs.foldl (fun acc b => acc + poolBytes b) 0

def sumRawBytes (bs : List Nat) : Nat :=
  bs.foldl (fun acc b => acc + b) 0

theorem sumPoolBytes_cons (b : Nat) (bs : List Nat) :
    sumPoolBytes (b :: bs) = poolBytes b + sumPoolBytes bs := by
  unfold sumPoolBytes
  suffices ∀ init, bs.foldl (fun acc x => acc + poolBytes x) (init + poolBytes b) =
      poolBytes b + bs.foldl (fun acc x => acc + poolBytes x) init by
    simpa using this 0
  induction bs with
  | nil => intro init; simp [Nat.add_comm]
  | cons x xs ih =>
    intro init
    simp only [List.foldl_cons]
    have h1 : init + poolBytes b + poolBytes x = (init + poolBytes x) + poolBytes b := by omega
    rw [h1, ih (init + poolBytes x)]

theorem sumRawBytes_cons (b : Nat) (bs : List Nat) :
    sumRawBytes (b :: bs) = b + sumRawBytes bs := by
  unfold sumRawBytes
  suffices ∀ init, bs.foldl (fun acc x => acc + x) (init + b) =
      b + bs.foldl (fun acc x => acc + x) init by
    simpa using this 0
  induction bs with
  | nil => intro init; simp [Nat.add_comm]
  | cons x xs ih =>
    intro init
    simp only [List.foldl_cons]
    have h1 : init + b + x = (init + x) + b := by omega
    rw [h1, ih (init + x)]

theorem poolBytes_sum_sound (bs : List Nat) :
    sumRawBytes bs ≤ sumPoolBytes bs ∧
    sumPoolBytes bs ≤ sumRawBytes bs + divCeil (sumRawBytes bs) 16 + bs.length * poolPageBytes := by
  suffices hstrong : sumRawBytes bs ≤ sumPoolBytes bs ∧
      sumPoolBytes bs ≤ sumRawBytes bs + sumRawBytes bs / 16 + bs.length * poolPageBytes by
    refine ⟨hstrong.1, ?_⟩
    have hdiv_le : sumRawBytes bs / 16 ≤ divCeil (sumRawBytes bs) 16 := by
      rw [divCeil_eq _ 16 (by decide)]
      exact Nat.div_le_div_right (by omega)
    omega
  induction bs with
  | nil => simp [sumRawBytes, sumPoolBytes]
  | cons b rest ih =>
    rw [sumRawBytes_cons, sumPoolBytes_cons, List.length_cons]
    have ⟨hb_lo, hb_hi⟩ := poolBytes_single_bound b
    have hdiv_add : b / 16 + sumRawBytes rest / 16 ≤ (b + sumRawBytes rest) / 16 := by
      have h1 := Nat.div_mul_le_self b 16
      have h2 := Nat.div_mul_le_self (sumRawBytes rest) 16
      have h3 : (b / 16 + sumRawBytes rest / 16) * 16 ≤ b + sumRawBytes rest := by
        rw [Nat.add_mul]; omega
      exact (Nat.le_div_iff_mul_le (by decide)).mpr h3
    rw [Nat.add_mul, Nat.one_mul]
    omega

/-! ## 5. `RequestTerms.at` & `contextFor` Soundness and Exactness (`billing/ledger.zig:588-617`) -/

structure RequestTerms where
  per_token : Nat
  fixed : Nat
  points : Nat
  copy_cap : Nat
  persist_from : Nat

/-- `billing/ledger.zig:595-599`: Exact mathematical request bill at `reach` tokens. -/
def RequestTerms.at (t : RequestTerms) (reach : Nat) : Nat :=
  let s := t.per_token * reach + t.fixed
  if reach < t.persist_from then s
  else s + t.points + min s t.copy_cap

/-- `billing/ledger.zig:606-617`: Maximum context tokens fitting inside `room`. -/
def contextForFull (room : Nat) (t : RequestTerms) : Nat :=
  if room < t.points then 0
  else
    let free := room - t.points
    let state := if free / 2 ≥ t.copy_cap then free - t.copy_cap else free / 2
    if state < t.fixed then 0 else (state - t.fixed) / t.per_token

def contextFor (room : Nat) (t : RequestTerms) (window : Nat) : Nat :=
  if room < t.at 0 then 0
  else
    let full := contextForFull room t
    if full ≥ t.persist_from then min full window
    else
      let below := min ((room - t.fixed) / t.per_token) (t.persist_from - 1)
      min below window

/-- `RequestTerms.at` is monotonically non-decreasing in `reach`. -/
theorem requestTerms_at_mono (t : RequestTerms) {r1 r2 : Nat} (h : r1 ≤ r2) :
    t.at r1 ≤ t.at r2 := by
  unfold RequestTerms.at
  dsimp only
  have hs : t.per_token * r1 + t.fixed ≤ t.per_token * r2 + t.fixed :=
    Nat.add_le_add_right (Nat.mul_le_mul_left t.per_token h) t.fixed
  split <;> split <;> omega

/-- Helper: `s + min s cap ≤ free ↔ s ≤ (if free / 2 ≥ cap then free - cap else free / 2)`. -/
theorem state_copy_cap_iff (s cap free : Nat) :
    s + min s cap ≤ free ↔ s ≤ (if free / 2 ≥ cap then free - cap else free / 2) := by
  by_cases h1 : free / 2 ≥ cap
  · simp only [h1, ↓reduceIte]
    omega
  · simp only [h1, ↓reduceIte]
    omega

/-- Soundness of `contextFor`: whenever `room ≥ t.at 0` and `t.per_token > 0`, the returned
    context ALWAYS fits inside `room` and never exceeds `window`. -/
theorem contextFor_sound (room : Nat) (t : RequestTerms) (window : Nat)
    (h0 : t.at 0 ≤ room) :
    contextFor room t window ≤ window ∧ t.at (contextFor room t window) ≤ room := by
  unfold contextFor
  have hnotlt : ¬(room < t.at 0) := by omega
  simp only [hnotlt, ↓reduceIte]
  by_cases hfull : contextForFull room t ≥ t.persist_from
  · simp only [hfull, ↓reduceIte]
    refine ⟨Nat.min_le_right .., ?_⟩
    apply Nat.le_trans (requestTerms_at_mono t (Nat.min_le_left (contextForFull room t) window))
    unfold contextForFull at hfull ⊢
    by_cases hltp : room < t.points
    · simp only [hltp, ↓reduceIte] at hfull ⊢
      exact h0
    · simp only [hltp, ↓reduceIte] at hfull ⊢
      generalize hst : (if (room - t.points) / 2 ≥ t.copy_cap then room - t.points - t.copy_cap else (room - t.points) / 2) = state at hfull ⊢
      by_cases hsf : state < t.fixed
      · simp only [hsf, ↓reduceIte]
        exact h0
      · simp only [hsf, ↓reduceIte]
        have hdm : t.per_token * ((state - t.fixed) / t.per_token) ≤ state - t.fixed :=
          Nat.mul_div_le ..
        have hs_le : t.per_token * ((state - t.fixed) / t.per_token) + t.fixed ≤ state := by
          omega
        have hsc : (t.per_token * ((state - t.fixed) / t.per_token) + t.fixed) +
            min (t.per_token * ((state - t.fixed) / t.per_token) + t.fixed) t.copy_cap ≤ room - t.points := by
          rw [state_copy_cap_iff, hst]
          exact hs_le
        unfold RequestTerms.at
        dsimp only
        split <;> omega
  · simp only [hfull, ↓reduceIte]
    refine ⟨Nat.min_le_right .., ?_⟩
    apply Nat.le_trans (requestTerms_at_mono t (Nat.min_le_left _ window))
    have hlt_pf : min ((room - t.fixed) / t.per_token) (t.persist_from - 1) < t.persist_from := by omega
    unfold RequestTerms.at
    dsimp only
    simp only [hlt_pf, ↓reduceIte]
    have hle_div : min ((room - t.fixed) / t.per_token) (t.persist_from - 1) ≤ (room - t.fixed) / t.per_token :=
      Nat.min_le_left ..
    have hmul : t.per_token * min ((room - t.fixed) / t.per_token) (t.persist_from - 1) ≤ room - t.fixed := by
      calc t.per_token * min ((room - t.fixed) / t.per_token) (t.persist_from - 1)
          ≤ t.per_token * ((room - t.fixed) / t.per_token) := Nat.mul_le_mul_left t.per_token hle_div
        _ ≤ room - t.fixed := Nat.mul_div_le ..
    have hfixed_le : t.fixed ≤ room := by
      unfold RequestTerms.at at h0
      dsimp only at h0
      split at h0 <;> omega
    omega

/-- Exactness (maximality) of `contextFor`: for ANY `r ≤ window` such that `t.at r ≤ room`,
    `r ≤ contextFor room t window`. Thus `contextFor` computes the exact tightest admissible context. -/
theorem contextFor_exact_max (room : Nat) (t : RequestTerms) (window r : Nat)
    (hpt : 0 < t.per_token) (hrw : r ≤ window) (hfit : t.at r ≤ room) :
    r ≤ contextFor room t window := by
  have h0 : t.at 0 ≤ room := Nat.le_trans (requestTerms_at_mono t (Nat.zero_le r)) hfit
  unfold contextFor
  have hnotlt : ¬(room < t.at 0) := by omega
  simp only [hnotlt, ↓reduceIte]
  by_cases hr_pf : r < t.persist_from
  · by_cases hfull : contextForFull room t ≥ t.persist_from
    · simp only [hfull, ↓reduceIte]; omega
    · simp only [hfull, ↓reduceIte]
      unfold RequestTerms.at at hfit
      dsimp only at hfit
      simp only [hr_pf, ↓reduceIte] at hfit
      have hr_le : r ≤ (room - t.fixed) / t.per_token := by
        rw [Nat.le_div_iff_mul_le hpt, Nat.mul_comm]
        omega
      omega
  · unfold RequestTerms.at at hfit
    dsimp only at hfit
    simp only [hr_pf, ↓reduceIte] at hfit
    have hgep : ¬(room < t.points) := by omega
    have hsc : (t.per_token * r + t.fixed) + min (t.per_token * r + t.fixed) t.copy_cap ≤ room - t.points := by
      omega
    have hs_le := (state_copy_cap_iff _ t.copy_cap (room - t.points)).mp hsc
    have hnot_sf : ¬((if (room - t.points) / 2 ≥ t.copy_cap then room - t.points - t.copy_cap else (room - t.points) / 2) < t.fixed) := by
      omega
    have hr_le_full : r ≤ contextForFull room t := by
      unfold contextForFull
      simp only [hgep, ↓reduceIte]
      simp only [hnot_sf, ↓reduceIte]
      rw [Nat.le_div_iff_mul_le hpt, Nat.mul_comm]
      omega
    have hfull_ge : contextForFull room t ≥ t.persist_from := by omega
    simp only [hfull_ge, ↓reduceIte]
    omega

/-! ## 6. Chunk-Step Floor Non-Underallocation (`kv_floor` & `qsa_floor`) -/

/-- `qwen4_bill.zig:169`: `kv_floor = 256 * r` strictly dominates `alignForward reach 256 * r - reach * r`. -/
theorem kv_floor_dominates_alignForward (reach r : Nat) :
    alignForward reach 256 * r ≤ reach * r + 256 * r := by
  rw [alignForward_eq reach 256 (by decide)]
  have hlt : divCeil reach 256 * 256 ≤ reach + 256 := Nat.le_of_lt (divCeil_mul_lt reach 256 (by decide))
  calc divCeil reach 256 * 256 * r ≤ (reach + 256) * r := Nat.mul_le_mul_right r hlt
    _ = reach * r + 256 * r := Nat.add_mul ..

/-- `qwen4_bill.zig:173, 595`: When `ratio ∣ blk_row` (Qwen4 release: `blk_row = 256` or `768`, `ratio = 4`),
    `qsa_floor = 256 * blk_row` guarantees `alignForward (divCeil reach ratio) 256 * blk_row ≤ reach * (blk_row / ratio) + 256 * blk_row`
    for ALL `reach : Nat`. -/
theorem qsa_floor_dominates_alignForward (reach ratio k : Nat) (hr : 0 < ratio) :
    alignForward (divCeil reach ratio) 256 * (ratio * k) ≤
    reach * k + 256 * (ratio * k) := by
  rw [alignForward_eq _ 256 (by decide)]
  have hblk_lt : divCeil reach ratio * ratio < reach + ratio := divCeil_mul_lt reach ratio hr
  have hal_lt : divCeil (divCeil reach ratio) 256 * 256 ≤ divCeil reach ratio + 255 := by
    have := divCeil_mul_lt (divCeil reach ratio) 256 (by decide)
    omega
  have hmul_ratio : divCeil (divCeil reach ratio) 256 * 256 * ratio ≤ reach + 256 * ratio := by
    calc divCeil (divCeil reach ratio) 256 * 256 * ratio
        ≤ (divCeil reach ratio + 255) * ratio := Nat.mul_le_mul_right ratio hal_lt
      _ = divCeil reach ratio * ratio + 255 * ratio := Nat.add_mul ..
      _ ≤ (reach + ratio) + 255 * ratio := Nat.add_le_add_right (Nat.le_of_lt hblk_lt) _
      _ = reach + 256 * ratio := by omega
  calc divCeil (divCeil reach ratio) 256 * 256 * (ratio * k)
      = divCeil (divCeil reach ratio) 256 * 256 * ratio * k := by simp only [Nat.mul_assoc]
    _ ≤ (reach + 256 * ratio) * k := Nat.mul_le_mul_right k hmul_ratio
    _ = reach * k + 256 * ratio * k := Nat.add_mul ..
    _ = reach * k + 256 * (ratio * k) := by rw [Nat.mul_assoc 256 ratio k]

/-! ## 7. Margin Insight 1: Triangular vs Rectangular Loop Checkpoint Over-Bill
    (`qwen4_bill.zig:157, 164, 582, 590`) -/

/-- Exact sum of checkpoint token lengths for `M` stride-spaced checkpoints at
    `stride, 2*stride, ..., M*stride`. -/
def triSum (M stride : Nat) : Nat :=
  match M with
  | 0 => 0
  | k + 1 => triSum k stride + (k + 1) * stride

theorem triSum_closed_form (M stride : Nat) :
    2 * triSum M stride = stride * M * (M + 1) := by
  induction M with
  | zero => simp [triSum]
  | succ k ih =>
    rw [triSum, Nat.mul_add, ih]
    calc stride * k * (k + 1) + 2 * ((k + 1) * stride)
        = stride * (k + 1) * k + stride * (k + 1) * 2 := by
            simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
      _ = stride * (k + 1) * (k + 2) := by rw [← Nat.mul_add]

/-- Actual worst-case total extra-KV tokens held across ALL checkpoints in `unlimited_cp` mode
    at `reach = M * stride` (`M` stride checkpoints + 2 tail checkpoints at `≤ reach`):
    `actualTokens = triSum M stride + 2 * (M * stride)`.
    Compare with what `qwen4_bill.zig:157, 164, 582, 590` bills:
    `billedTokens = (M + 2) * (M * stride)`.
    Exact over-bill = `stride * M * (M - 1) / 2` tokens (nearly 2x at large `M`). -/
theorem loop_checkpoint_triangular_overbill (M stride : Nat) (hM : 1 ≤ M) :
    2 * (triSum M stride + 2 * (M * stride)) + stride * M * (M - 1) =
    2 * ((M + 2) * (M * stride)) := by
  rw [Nat.mul_add, triSum_closed_form]
  have h1 : M + 1 + (M - 1) = 2 * M := by omega
  have h2 : stride * M * (2 * M) = 2 * (M * (M * stride)) := by
    simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  calc stride * M * (M + 1) + 2 * (2 * (M * stride)) + stride * M * (M - 1)
      = stride * M * (M + 1) + stride * M * (M - 1) + 2 * (2 * (M * stride)) := by omega
    _ = stride * M * (M + 1 + (M - 1)) + 2 * (2 * (M * stride)) := by rw [← Nat.mul_add]
    _ = stride * M * (2 * M) + 2 * (2 * (M * stride)) := by rw [h1]
    _ = 2 * (M * (M * stride)) + 2 * (2 * (M * stride)) := by rw [h2]
    _ = 2 * (M * (M * stride) + 2 * (M * stride)) := by rw [← Nat.mul_add]
    _ = 2 * ((M + 2) * (M * stride)) := by rw [← Nat.add_mul]

/-- Bounded `K = cp_max` checkpoints spaced by at least `stride` at `reach ≥ K * stride`:
    keeping the `K` largest checkpoints `reach, reach - stride, ..., reach - (K-1)*stride`,
    the sum is `K * reach - stride * K * (K - 1) / 2` (saving `stride * K * (K - 1) / 2` tokens). -/
theorem bounded_checkpoints_tighter_bound (K stride reach : Nat) (h : K * stride ≤ reach) :
    2 * (K * reach) = 2 * (K * reach - stride * (K * (K - 1) / 2)) + stride * K * (K - 1) := by
  have heven : 2 ∣ K * (K - 1) := by
    by_cases hmod : K % 2 = 0
    · refine ⟨(K / 2) * (K - 1), ?_⟩
      have hK : K = 2 * (K / 2) := by omega
      calc K * (K - 1) = (2 * (K / 2)) * (K - 1) := by rw [← hK]
        _ = 2 * (K / 2 * (K - 1)) := Nat.mul_assoc ..
    · refine ⟨K * ((K - 1) / 2), ?_⟩
      have hKm : K - 1 = 2 * ((K - 1) / 2) := by omega
      calc K * (K - 1) = K * (2 * ((K - 1) / 2)) := by rw [← hKm]
        _ = 2 * (K * ((K - 1) / 2)) := by simp only [Nat.mul_left_comm]
  have hdiv2 : 2 * (K * (K - 1) / 2) = K * (K - 1) := Nat.mul_div_cancel' heven
  have hle : stride * (K * (K - 1) / 2) ≤ K * reach := by
    have hkm : K * (K - 1) / 2 ≤ K * K := by
      calc K * (K - 1) / 2 ≤ K * (K - 1) := Nat.div_le_self ..
        _ ≤ K * K := Nat.mul_le_mul_left K (by omega)
    calc stride * (K * (K - 1) / 2) ≤ stride * (K * K) := Nat.mul_le_mul_left stride hkm
      _ = K * (K * stride) := by simp only [Nat.mul_comm, Nat.mul_left_comm]
      _ ≤ K * reach := Nat.mul_le_mul_left K h
  have hmul : 2 * (stride * (K * (K - 1) / 2)) = stride * K * (K - 1) := by
    calc 2 * (stride * (K * (K - 1) / 2))
        = stride * (2 * (K * (K - 1) / 2)) := by simp only [Nat.mul_left_comm]
      _ = stride * (K * (K - 1)) := by rw [hdiv2]
      _ = stride * K * (K - 1) := by rw [Nat.mul_assoc]
  omega

/-- Concrete GiB over-bill verification on Qwen4 48L / 40L (`T = 3`, `loop_extra.attn = 8`,
    `hkv = 2`, `head_dim = 256`, `stride = 4096`, `unlimited_cp = true`):
    - `extra_trunk_kv(kv8) = 8,704 B/tok`, `extra_trunk_kv(BF16) = 16,384 B/tok`
    - At `64K` (`M = 16`): raw over-bill = `3.98 GiB` (kv8) / `7.50 GiB` (BF16)
    - At `256K` (`M = 64`): raw over-bill = `66.94 GiB` (kv8) / `126.00 GiB` (BF16). -/
theorem qwen4_loop_checkpoint_overbill_gib :
    let extra_kv8 := kvBytesPerTokenAtBits (8 * 2 * 512 * 2) 8
    let extra_bf16 := kvBytesPerTokenAtBits (8 * 2 * 512 * 2) 16
    let gib := 1024 * 1024 * 1024
    let excess_64k := 4096 * 16 * 15 / 2
    let excess_256k := 4096 * 64 * 63 / 2
    extra_kv8 = 8704 ∧
    extra_bf16 = 16384 ∧
    excess_64k * extra_kv8 ≥ 3 * gib + 980 * 1024 * 1024 ∧
    excess_64k * extra_bf16 = 7 * gib + 512 * 1024 * 1024 ∧
    excess_256k * extra_kv8 ≥ 66 * gib + 900 * 1024 * 1024 ∧
    excess_256k * extra_bf16 = 126 * gib := by
  decide

/-! ## 8. Margin Insight 2: `active_tail` Double-Counting in `ledgerTermsOffloaded`
    (`qwen4_bill.zig:616, 638` vs `kv_offload/types.zig:72-75` + `static_bill.zig:118`) -/

/-- `ModelBill.kv_slab` already reserves at least `conc * offloaded_layers * 3 * page_bytes`
    for active tail slabs inside `autoSlabPoolBytes`. Adding `active_tail` again to each
    request's `terms.fixed` (plus `divCeil(active_tail, 16)` pool-class slack) double-counts
    at least `conc * active_tail` bytes across `conc` concurrent seats. -/
theorem offload_active_tail_double_count (conc offloaded_layers pinned_tails page_bytes other_slab other_fixed : Nat) :
    let active_tail := offloaded_layers * pinned_tails * page_bytes
    let kv_slab := conc * active_tail + other_slab
    let per_req_fixed := other_fixed + active_tail + divCeil (other_fixed + active_tail) 16
    let billed_total := kv_slab + conc * per_req_fixed
    let dedup_total := kv_slab + conc * (other_fixed + divCeil other_fixed 16)
    billed_total ≥ dedup_total + conc * active_tail := by
  dsimp only
  have hmono : divCeil other_fixed 16 ≤ divCeil (other_fixed + offloaded_layers * pinned_tails * page_bytes) 16 :=
    divCeil_mono (Nat.le_add_right ..)
  have hstep : other_fixed + divCeil other_fixed 16 + offloaded_layers * pinned_tails * page_bytes ≤
               other_fixed + offloaded_layers * pinned_tails * page_bytes +
               divCeil (other_fixed + offloaded_layers * pinned_tails * page_bytes) 16 := by omega
  have hmul := Nat.mul_le_mul_left conc hstep
  rw [Nat.mul_add] at hmul
  omega

/-! ## 9. Monotonicity of Qwen4 `ledgerTerms` in Loop Extra Layers -/

def qwen4RawRate (base_kv base_qsa head_kv head_qsa per_layer_kv per_layer_qsa
    per_layer_hist cp_kv_cap unlimited_cp_rate extra_attn : Nat) : Nat :=
  let extra_kv := per_layer_kv * extra_attn
  let extra_qsa := per_layer_qsa * extra_attn
  let extra_hist := if cp_kv_cap > 0 then per_layer_hist * extra_attn else 0
  let cp_extra := cp_kv_cap * extra_kv + extra_hist
  (base_kv + extra_kv) + (base_qsa + extra_qsa) + head_kv + head_qsa + cp_extra + unlimited_cp_rate

def qwen4BilledRate (raw_rate : Nat) : Nat :=
  max (raw_rate + divCeil raw_rate 16) 1

theorem qwen4_rate_monotone_in_loop (base_kv base_qsa head_kv head_qsa per_layer_kv per_layer_qsa
    per_layer_hist cp_kv_cap u1 u2 ea1 ea2 : Nat)
    (hea : ea1 ≤ ea2) (hu : u1 ≤ u2) :
    qwen4BilledRate (qwen4RawRate base_kv base_qsa head_kv head_qsa per_layer_kv per_layer_qsa
      per_layer_hist cp_kv_cap u1 ea1) ≤
    qwen4BilledRate (qwen4RawRate base_kv base_qsa head_kv head_qsa per_layer_kv per_layer_qsa
      per_layer_hist cp_kv_cap u2 ea2) := by
  unfold qwen4BilledRate
  have hraw : qwen4RawRate base_kv base_qsa head_kv head_qsa per_layer_kv per_layer_qsa
      per_layer_hist cp_kv_cap u1 ea1 ≤
      qwen4RawRate base_kv base_qsa head_kv head_qsa per_layer_kv per_layer_qsa
      per_layer_hist cp_kv_cap u2 ea2 := by
    unfold qwen4RawRate
    dsimp only
    have h1 := Nat.mul_le_mul_left per_layer_kv hea
    have h2 := Nat.mul_le_mul_left per_layer_qsa hea
    have h3 := Nat.mul_le_mul_left per_layer_hist hea
    have h4 := Nat.mul_le_mul_left cp_kv_cap h1
    by_cases hc : cp_kv_cap > 0
    · simp only [hc, ↓reduceIte]; omega
    · simp only [hc, ↓reduceIte]; omega
  have hdc := divCeil_mono (b := 16) hraw
  omega

end Qwen4Bill
