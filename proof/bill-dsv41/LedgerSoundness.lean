/-
  LedgerSoundness.lean
  Formal verification of Sushi's Static Memory Bill & Admission Ledger:
    - `src/billing/ledger.zig` (`reserveMany`, `release`, `replaceLine`, `cede`, `restoreCeded`,
      `RequestTerms.at`, `contextFor`, `decide`, `unseenBeside`, `computeUnseenLocked`)
    - `src/billing/static_bill.zig` (`budgetFor`, `sealFloorBytes`, `admitProtecting`, `requestEnded`)
    - `src/adaptive_serving.zig:311-331` + `src/billing/policy.zig:1355-1378` (`transfer_bytes`)

  Includes:
    - Machine-checked Galois connection (soundness + exact maximality) of `contextFor`
    - Inductive safety of `reserveMany`, `release`, `requestEnded`, `cede` (including `next_ctx ≥ served_context`)
    - Concrete counterexample to `decide` saturating addition at `limit = u64.max`
    - Concrete counterexample to `transfer_bytes` + static-ledger double-lending of `l.unseen`
    - Repaired global safety theorem (`active + unseen_total + transfer_bytes ≤ ceiling`)

  Verified with Lean 4.37.0 (pure core Lean, zero Mathlib, zero `sorry`, zero `axiom`).
-/

namespace Sushi.Ledger

def u64Max : Nat := (1 <<< 64) - 1

/-- Saturating `u64` addition (`+|` in Zig). -/
def satAdd64 (a b : Nat) : Nat := min u64Max (a + b)

/-- Saturating `u64` subtraction (`-|` in Zig). -/
def satSub (a b : Nat) : Nat := a - b

/-! ### 1. `RequestTerms.at` and `contextFor` (`src/billing/ledger.zig:588-617`) -/

structure RequestTerms where
  per_token : Nat
  fixed : Nat := 0
  points : Nat := 0
  copy_cap : Nat := 0
  persist_from : Nat := 0
  deriving DecidableEq, Repr

/-- Exact mathematical specification of `RequestTerms.at` (`ledger.zig:595-599`). -/
def RequestTerms.at (t : RequestTerms) (reach : Nat) : Nat :=
  let s := t.per_token * reach + t.fixed
  if reach < t.persist_from then s
  else s + t.points + min s t.copy_cap

/-- Exact translation of `ledger.contextFor` (`ledger.zig:606-617`). -/
def contextFor (room : Nat) (t : RequestTerms) (window : Nat) : Nat :=
  if room < t.at 0 then 0
  else
    let full :=
      if room < t.points then 0
      else
        let free := room - t.points
        let state := if free / 2 ≥ t.copy_cap then free - t.copy_cap else free / 2
        if state < t.fixed then 0 else (state - t.fixed) / t.per_token
    if full ≥ t.persist_from then min full window
    else
      let below := min ((room - t.fixed) / t.per_token) (t.persist_from - 1)
      min below window

/-- **Theorem 1 (`requestTerms_at_mono`):** `t.at` is monotone in `reach`. -/
theorem requestTerms_at_mono (t : RequestTerms) {r₁ r₂ : Nat} (h : r₁ ≤ r₂) :
    t.at r₁ ≤ t.at r₂ := by
  unfold RequestTerms.at
  dsimp only
  have hs : t.per_token * r₁ + t.fixed ≤ t.per_token * r₂ + t.fixed :=
    Nat.add_le_add_right (Nat.mul_le_mul_left t.per_token h) t.fixed
  split <;> split <;> omega

/-- **Theorem 2 (`contextFor_le_window`):** `contextFor room t window ≤ window`. -/
theorem contextFor_le_window (room : Nat) (t : RequestTerms) (window : Nat) :
    contextFor room t window ≤ window := by
  unfold contextFor
  by_cases h0 : room < t.at 0
  · simp [h0]
  · simp only [h0, ↓reduceIte]
    by_cases hpf :
        (if room < t.points then 0
         else
           let free := room - t.points
           let state := if free / 2 ≥ t.copy_cap then free - t.copy_cap else free / 2
           if state < t.fixed then 0 else (state - t.fixed) / t.per_token) ≥ t.persist_from
    · simp only [hpf, ↓reduceIte]; exact Nat.min_le_right _ _
    · simp only [hpf, ↓reduceIte]; exact Nat.min_le_right _ _

private theorem mul_div_le_self (a b : Nat) (_hb : 0 < b) : b * (a / b) ≤ a := by
  have := Nat.div_add_mod a b
  omega

private theorem lt_mul_div_succ (a b : Nat) (hb : 0 < b) : a < b * (a / b + 1) := by
  have h1 := Nat.div_add_mod a b
  have h2 := Nat.mod_lt a hb
  have h3 : b * (a / b + 1) = b * (a / b) + b := Nat.mul_succ b (a / b)
  omega

private theorem full_spec (room : Nat) (t : RequestTerms) (hpt : 0 < t.per_token)
    (hp : t.points ≤ room) :
    let free := room - t.points
    let state := if free / 2 ≥ t.copy_cap then free - t.copy_cap else free / 2
    let full := if state < t.fixed then 0 else (state - t.fixed) / t.per_token
    (t.fixed ≤ state →
      (t.per_token * full + t.fixed) + t.points + min (t.per_token * full + t.fixed) t.copy_cap ≤ room) ∧
    (∀ r, (t.per_token * r + t.fixed) + t.points + min (t.per_token * r + t.fixed) t.copy_cap ≤ room →
      t.fixed ≤ state ∧ r ≤ full) := by
  intro free state full
  have hstate_le : state + min state t.copy_cap ≤ free := by
    dsimp only [state]
    split <;> omega
  have hstate_max : ∀ s, s + min s t.copy_cap ≤ free → s ≤ state := by
    intro s hs
    dsimp only [state]
    split <;> omega
  constructor
  · intro hfix
    have hfull_eq : full = (state - t.fixed) / t.per_token := by
      dsimp only [full]; simp [Nat.not_lt.mpr hfix]
    have hs_le : t.per_token * full + t.fixed ≤ state := by
      rw [hfull_eq]
      have := mul_div_le_self (state - t.fixed) t.per_token hpt
      omega
    omega
  · intro r hr
    have hs_free : (t.per_token * r + t.fixed) + min (t.per_token * r + t.fixed) t.copy_cap ≤ free := by
      omega
    have hs_le_state : t.per_token * r + t.fixed ≤ state := hstate_max _ hs_free
    have hfix : t.fixed ≤ state := by omega
    have hfull_eq : full = (state - t.fixed) / t.per_token := by
      dsimp only [full]; simp [Nat.not_lt.mpr hfix]
    have hr_le : r ≤ (state - t.fixed) / t.per_token := by
      have hmul : t.per_token * r ≤ state - t.fixed := by omega
      exact (Nat.le_div_iff_mul_le hpt).mpr (by rw [Nat.mul_comm]; exact hmul)
    exact ⟨hfix, by rw [hfull_eq]; exact hr_le⟩

/-- **Theorem 3 (`contextFor_sound`):** Whenever `room ≥ t.at 0` and `t.per_token > 0`,
    the returned context `c = contextFor room t window` genuinely fits: `t.at c ≤ room`. -/
theorem contextFor_sound (room : Nat) (t : RequestTerms) (window : Nat)
    (hpt : 0 < t.per_token) (h0 : t.at 0 ≤ room) :
    t.at (contextFor room t window) ≤ room := by
  unfold contextFor
  have hnot0 : ¬ room < t.at 0 := by omega
  simp only [hnot0, ↓reduceIte]
  let full :=
    if room < t.points then 0
    else
      let free := room - t.points
      let state := if free / 2 ≥ t.copy_cap then free - t.copy_cap else free / 2
      if state < t.fixed then 0 else (state - t.fixed) / t.per_token
  change t.at (if full ≥ t.persist_from then min full window
               else min (min ((room - t.fixed) / t.per_token) (t.persist_from - 1)) window) ≤ room
  by_cases hpf : full ≥ t.persist_from
  · simp only [hpf, ↓reduceIte]
    have hle_full : min full window ≤ full := Nat.min_le_left _ _
    refine Nat.le_trans (requestTerms_at_mono t hle_full) ?_
    by_cases hp : room < t.points
    · -- full = 0, so persist_from = 0, contradicting room >= t.at 0 >= t.points!
      have hf0 : full = 0 := by simp [full, hp]
      have hpf0 : t.persist_from = 0 := by omega
      have hat0 : t.at 0 = t.fixed + t.points + min t.fixed t.copy_cap := by
        unfold RequestTerms.at; simp [hpf0]
      omega
    · have hp' : t.points ≤ room := by omega
      obtain ⟨hfit, hmax⟩ := full_spec room t hpt hp'
      by_cases hfix : (if (room - t.points) / 2 ≥ t.copy_cap then room - t.points - t.copy_cap else (room - t.points) / 2) < t.fixed
      · -- Then full = 0, so persist_from = 0, so t.at 0 <= room => t.fixed <= state, contradiction!
        have hf0 : full = 0 := by simp [full, hp, hfix]
        have hpf0 : t.persist_from = 0 := by omega
        have hat0 : (t.per_token * 0 + t.fixed) + t.points + min (t.per_token * 0 + t.fixed) t.copy_cap ≤ room := by
          unfold RequestTerms.at at h0; simp [hpf0] at h0 ⊢; exact h0
        have := (hmax 0 hat0).1
        omega
      · have hfull_notlt : ¬ full < t.persist_from := by omega
        unfold RequestTerms.at
        simp only [hfull_notlt, ↓reduceIte]
        have hf_eq : full = if (if (room - t.points) / 2 ≥ t.copy_cap then room - t.points - t.copy_cap else (room - t.points) / 2) < t.fixed
                            then 0
                            else ((if (room - t.points) / 2 ≥ t.copy_cap then room - t.points - t.copy_cap else (room - t.points) / 2) - t.fixed) / t.per_token := by
          simp [full, hp]
        rw [hf_eq]
        exact hfit (by omega)
  · simp only [hpf, ↓reduceIte]
    have hpf_pos : 1 ≤ t.persist_from := by omega
    have hfix_le : t.fixed ≤ room := by
      unfold RequestTerms.at at h0
      simp only [show 0 < t.persist_from by omega, ↓reduceIte] at h0
      omega
    let r := min (min ((room - t.fixed) / t.per_token) (t.persist_from - 1)) window
    have hr_lt : r < t.persist_from := by omega
    have hr_div : r ≤ (room - t.fixed) / t.per_token := by omega
    change t.at r ≤ room
    unfold RequestTerms.at
    simp only [hr_lt, ↓reduceIte]
    have hmul : t.per_token * r ≤ t.per_token * ((room - t.fixed) / t.per_token) :=
      Nat.mul_le_mul_left t.per_token hr_div
    have hdiv := mul_div_le_self (room - t.fixed) t.per_token hpt
    omega

/-- **Theorem 4 (`contextFor_galois` — Exact Optimality / Galois Connection):**
    For all `room`, `window`, `t` with `t.per_token > 0` and `room ≥ t.at 0`,
    and for EVERY `r ≤ window`:
      `t.at r ≤ room  ↔  r ≤ contextFor room t window`.
    That is, `contextFor` returns the EXACT GREATEST token count `≤ window` whose bill fits `room`! -/
theorem contextFor_galois (room : Nat) (t : RequestTerms) (window : Nat)
    (hpt : 0 < t.per_token) (h0 : t.at 0 ≤ room) :
    ∀ r ≤ window, t.at r ≤ room ↔ r ≤ contextFor room t window := by
  intro r hrw
  constructor
  · intro hfit
    unfold contextFor
    have hnot0 : ¬ room < t.at 0 := by omega
    simp only [hnot0, ↓reduceIte]
    let full :=
      if room < t.points then 0
      else
        let free := room - t.points
        let state := if free / 2 ≥ t.copy_cap then free - t.copy_cap else free / 2
        if state < t.fixed then 0 else (state - t.fixed) / t.per_token
    change r ≤ if full ≥ t.persist_from then min full window
               else min (min ((room - t.fixed) / t.per_token) (t.persist_from - 1)) window
    by_cases hrp : r < t.persist_from
    · unfold RequestTerms.at at hfit
      simp only [hrp, ↓reduceIte] at hfit
      have hr_div : r ≤ (room - t.fixed) / t.per_token :=
        (Nat.le_div_iff_mul_le hpt).mpr (by rw [Nat.mul_comm]; omega)
      by_cases hpf : full ≥ t.persist_from
      · simp only [hpf, ↓reduceIte]; omega
      · simp only [hpf, ↓reduceIte]; omega
    · unfold RequestTerms.at at hfit
      simp only [hrp, ↓reduceIte] at hfit
      have hp : t.points ≤ room := by omega
      have hnotp : ¬ room < t.points := by omega
      obtain ⟨_, hmax⟩ := full_spec room t hpt hp
      have hr_le_full : r ≤ full := by
        have := (hmax r hfit).2
        simpa [full, hnotp] using this
      have hpf : full ≥ t.persist_from := by omega
      simp only [hpf, ↓reduceIte]; omega
  · intro hle
    exact Nat.le_trans (requestTerms_at_mono t hle) (contextFor_sound room t window hpt h0)

/-- **Theorem 5 (`contextFor_mono_room`):** `contextFor` is monotone in `room`. -/
theorem contextFor_mono_room {room₁ room₂ : Nat} (h : room₁ ≤ room₂)
    (t : RequestTerms) (window : Nat) (hpt : 0 < t.per_token) :
    contextFor room₁ t window ≤ contextFor room₂ t window := by
  by_cases h0 : room₁ < t.at 0
  · have : contextFor room₁ t window = 0 := by unfold contextFor; simp [h0]
    omega
  · have h0₁ : t.at 0 ≤ room₁ := by omega
    have h0₂ : t.at 0 ≤ room₂ := by omega
    have hfit₁ : t.at (contextFor room₁ t window) ≤ room₁ :=
      contextFor_sound room₁ t window hpt h0₁
    have hle_w : contextFor room₁ t window ≤ window :=
      contextFor_le_window room₁ t window
    exact (contextFor_galois room₂ t window hpt h0₂ _ hle_w).mp (Nat.le_trans hfit₁ h)

/-! ### 2. Static Ledger Conservation, `reserveMany`, `release`, `requestEnded`, `cede` -/

inductive Line where
  | weights | slots | kv_slab | static | pipelines | arena | margin | state | parked | host | media
  deriving DecidableEq, Repr

def allLines : List Line :=
  [.weights, .slots, .kv_slab, .static, .pipelines, .arena, .margin, .state, .parked, .host, .media]

structure LedgerState where
  limit : Nat
  total : Nat
  byLine : Line → Nat
  floor : Nat
  modelBill : Nat
  servedContext : Nat
  window : Nat

def sumLines (f : Line → Nat) : Nat :=
  (allLines.map f).sum

def updateLine (f : Line → Nat) (l : Line) (v : Nat) : Line → Nat :=
  fun x => if x = l then v else f x

private theorem sumLines_update (f : Line → Nat) (l : Line) (v : Nat) :
    sumLines (updateLine f l v) + f l = sumLines f + v := by
  cases l <;> simp [sumLines, allLines, updateLine] <;> omega

/-- Core ledger invariant: `total` equals the exact sum of all 11 lines, `total ≤ limit ≤ u64Max`. -/
def LedgerState.inv (s : LedgerState) : Prop :=
  s.total = sumLines s.byLine ∧ s.total ≤ s.limit ∧ s.limit ≤ u64Max

/-- Exact model of one item step in `Ledger.reserveMany` (`ledger.zig:181-188`). -/
def reserveStep (s : LedgerState) (l : Line) (ask : Nat) : Option LedgerState :=
  if ask > satSub s.limit s.total then none
  else some { s with
    total := s.total + ask
    byLine := updateLine s.byLine l (s.byLine l + ask) }

/-- Exact model of `Ledger.reserveMany` (`ledger.zig:174-193`): all-or-nothing atomic commit. -/
def reserveMany (s : LedgerState) (items : List (Line × Nat)) : Option LedgerState :=
  items.foldlM (fun acc (l, ask) => reserveStep acc l ask) s

/-- **Theorem 6 (`reserveStep_preserves_inv_and_no_overflow`):**
    If `reserveStep` succeeds on a valid ledger, it preserves `inv` AND `s.total + ask ≤ u64Max`
    (zero `u64` overflow!). -/
theorem reserveStep_preserves_inv_and_no_overflow {s s' : LedgerState} {l : Line} {ask : Nat}
    (hinv : s.inv) (hres : reserveStep s l ask = some s') :
    s'.inv ∧ s.total + ask ≤ u64Max ∧ s.byLine l + ask ≤ u64Max := by
  unfold reserveStep at hres
  by_cases hgt : ask > satSub s.limit s.total
  · simp [hgt] at hres
  · simp only [hgt, ↓reduceIte, Option.some.injEq] at hres
    subst hres
    rcases hinv with ⟨htot, hle, hlim⟩
    have hsum := sumLines_update s.byLine l (s.byLine l + ask)
    have hline_le : s.byLine l ≤ sumLines s.byLine := by
      cases l <;> simp [sumLines, allLines] <;> omega
    unfold satSub at hgt
    unfold LedgerState.inv
    dsimp only
    refine ⟨⟨by omega, by omega, hlim⟩, by omega, by omega⟩

/-- **Theorem 7 (`reserveMany_preserves_inv`):**
    `reserveMany` preserves the ledger invariant across any list of line reservations. -/
theorem reserveMany_preserves_inv (items : List (Line × Nat)) {s s' : LedgerState}
    (hinv : s.inv) (hres : reserveMany s items = some s') :
    s'.inv := by
  induction items generalizing s with
  | nil =>
    simp [reserveMany] at hres; subst hres; exact hinv
  | cons hd tl ih =>
    simp only [reserveMany, List.foldlM_cons] at hres
    cases h1 : reserveStep s hd.1 hd.2 with
    | none => simp [h1] at hres
    | some mid =>
      simp only [h1] at hres
      exact ih (reserveStep_preserves_inv_and_no_overflow hinv h1).1 hres

/-- Exact model of clamped `Ledger.release` (`ledger.zig:197-214`). -/
def releaseLine (s : LedgerState) (l : Line) (bytes : Nat) : LedgerState :=
  let prev := s.byLine l
  let actual := min prev bytes
  { s with
    total := satSub s.total actual
    byLine := updateLine s.byLine l (prev - actual) }

/-- **Theorem 8 (`releaseLine_preserves_inv_no_underflow`):**
    Clamping `actual = min (byLine l) bytes` guarantees zero underflow AND exact conservation
    (`total' = sumLines byLine'`, `total' ≤ limit`). -/
theorem releaseLine_preserves_inv_no_underflow (s : LedgerState) (l : Line) (bytes : Nat)
    (hinv : s.inv) :
    (releaseLine s l bytes).inv ∧ min (s.byLine l) bytes ≤ s.byLine l ∧ min (s.byLine l) bytes ≤ s.total := by
  rcases hinv with ⟨htot, hle, hlim⟩
  have hline_le : s.byLine l ≤ sumLines s.byLine := by
    cases l <;> simp [sumLines, allLines] <;> omega
  have hsum := sumLines_update s.byLine l (s.byLine l - min (s.byLine l) bytes)
  unfold releaseLine LedgerState.inv satSub
  dsimp only
  refine ⟨⟨by omega, by omega, hlim⟩, Nat.min_le_left _ _, by omega⟩

/-- Exact model of `static_bill.requestEnded` (`static_bill.zig:628-651` + `ledger.replaceLine:265-289`):
    drops `(state, r_state)` and `(media, r_media)` and sets `parked := held`. -/
def requestEnded (s : LedgerState) (r_state r_media held : Nat) : LedgerState :=
  let afterState := updateLine s.byLine .state (s.byLine .state - r_state)
  let afterMedia := updateLine afterState .media (afterState .media - r_media)
  let afterParked := updateLine afterMedia .parked held
  let was := s.byLine .parked
  { s with
    total := s.total - r_state - r_media - was + held
    byLine := afterParked }

/-- **Theorem 9 (`requestEnded_preserves_inv`):**
    Under the no-over-park invariant (`held ≤ r_state + s.byLine .parked`, checked at
    `static_bill.zig:643`), `requestEnded` preserves `total = sumLines byLine` and `total ≤ limit`! -/
theorem requestEnded_preserves_inv (s : LedgerState) (r_state r_media held : Nat)
    (hinv : s.inv)
    (hstate : r_state ≤ s.byLine .state)
    (hmedia : r_media ≤ s.byLine .media)
    (hno_overpark : held ≤ r_state + s.byLine .parked) :
    (requestEnded s r_state r_media held).inv := by
  rcases hinv with ⟨htot, hle, hlim⟩
  unfold requestEnded LedgerState.inv
  simp [sumLines, allLines, updateLine] at htot ⊢
  refine ⟨by omega, by omega, hlim⟩

/-- Exact model of `Ledger.cede` (`ledger.zig:408-424`). -/
def cedeLedger (s : LedgerState) (want : Nat) : LedgerState × Nat :=
  let avail := satSub s.limit (max s.floor s.total)
  let given := min want avail
  ({ s with limit := s.limit - given }, given)

/-- Exact model of `static_bill.sealFloorBytes` (`static_bill.zig:270-279`). -/
def sealFloorBytes (budget modelBill maxConcurrent : Nat) (terms : RequestTerms)
    (servedCtx visionHeadroom : Nat) : Nat :=
  min budget (modelBill + max 1 maxConcurrent * terms.at servedCtx + visionHeadroom)

/-- **Theorem 10 (`cede_preserves_inv_and_served_context`):**
    `Ledger.cede` preserves `inv`, keeps `next_limit ≥ max floor total`, AND proves that
    the `std.debug.assert(next_ctx >= served_context)` at `ledger.zig:398` NEVER PANICS
    whenever the ledger was sealed with `sealFloorBytes` and `servedCtx ≤ fits`! -/
theorem cede_preserves_inv_and_served_context
    (s : LedgerState) (want maxConc visionHeadroom : Nat) (t : RequestTerms)
    (hpt : 0 < t.per_token)
    (hinv : s.inv)
    (hmb : s.modelBill ≤ s.limit)
    (h0 : t.at 0 ≤ s.limit - s.modelBill)
    (hctx_win : s.servedContext ≤ s.window)
    (hctx_fits : s.servedContext ≤ contextFor (s.limit - s.modelBill) t s.window)
    (hfloor : s.floor = sealFloorBytes s.limit s.modelBill maxConc t s.servedContext visionHeadroom) :
    let (s', _) := cedeLedger s want
    s'.inv ∧
    s.floor ≤ s'.limit ∧
    s.servedContext ≤ contextFor (s'.limit - s.modelBill) t s.window := by
  rcases hinv with ⟨htot, hle, hlim⟩
  dsimp only [cedeLedger, satSub]
  have hfit_seal : t.at s.servedContext ≤ s.limit - s.modelBill :=
    (contextFor_galois (s.limit - s.modelBill) t s.window hpt h0 s.servedContext hctx_win).mpr hctx_fits
  have hfloor_ge : s.modelBill + t.at s.servedContext ≤ s.floor := by
    rw [hfloor]; unfold sealFloorBytes
    have hconc : 1 ≤ max 1 maxConc := by omega
    have hmul : 1 * t.at s.servedContext ≤ max 1 maxConc * t.at s.servedContext :=
      Nat.mul_le_mul_right _ hconc
    omega
  have hfloor_le_lim : s.floor ≤ s.limit := by
    rw [hfloor]; unfold sealFloorBytes; exact Nat.min_le_left _ _
  have hlim_ge_floor : s.floor ≤ s.limit - min want (s.limit - max s.floor s.total) := by omega
  have hlim_ge_tot : s.total ≤ s.limit - min want (s.limit - max s.floor s.total) := by omega
  have hroom_ge : t.at s.servedContext ≤ (s.limit - min want (s.limit - max s.floor s.total)) - s.modelBill := by
    omega
  have h0' : t.at 0 ≤ (s.limit - min want (s.limit - max s.floor s.total)) - s.modelBill :=
    Nat.le_trans (requestTerms_at_mono t (Nat.zero_le _)) hroom_ge
  unfold LedgerState.inv
  dsimp only
  refine ⟨⟨htot, hlim_ge_tot, by omega⟩, hlim_ge_floor, ?_⟩
  exact (contextFor_galois _ t s.window hpt h0' s.servedContext hctx_win).mp hroom_ge

/-! ### 3. `ledger.decide` Soundness & `u64.max` Saturation Counterexample (`ledger.zig:629-639`) -/

inductive Verdict where | admit | release_parked | wait | refuse
  deriving DecidableEq, Repr

def decide64 (budget committed parked state media need : Nat) : Verdict :=
  let fits (freed : Nat) : Bool := satAdd64 (satSub committed freed) need ≤ budget
  if fits 0 then .admit
  else if parked > 0 && fits parked then .release_parked
  else if state > 0 && fits (satAdd64 (satAdd64 parked state) media) then .wait
  else .refuse

/-- **Theorem 11 (`decide64_sound_below_u64Max`):**
    For any real machine budget `budget < u64Max`, `decide64` returns `.admit` iff
    exact `committed + need ≤ budget` (no false positives from `+|` saturation). -/
theorem decide64_sound_below_u64Max (budget committed parked state media need : Nat)
    (hb : budget < u64Max) :
    decide64 budget committed parked state media need = .admit ↔ committed + need ≤ budget := by
  unfold decide64 satAdd64 satSub
  simp only [Nat.sub_zero]
  by_cases h : min u64Max (committed + need) ≤ budget
  · simp only [decide_eq_true_eq.mpr h, ↓reduceIte, true_iff]; omega
  · simp only [decide_eq_false h, Bool.false_eq_true, ↓reduceIte]
    have hnot : ¬ committed + need ≤ budget := by omega
    constructor
    · intro hd
      split at hd
      · contradiction
      · split at hd <;> contradiction
    · intro hc; exact absurd hc hnot

/-- **Theorem 12 (`decide64_u64Max_saturation_counterexample` — Witness!):**
    At `Ledger`'s default initial limit `budget = u64Max` (`ledger.zig:74`),
    `decide64` saturates `committed +| need` to `u64Max ≤ budget` and returns `.admit`,
    while `reserveMany`'s exact check `need ≤ budget -| committed` REFUSES (`OverBudget`)! -/
theorem decide64_u64Max_saturation_counterexample :
    let budget := u64Max
    let committed := u64Max - 100
    let need := 200
    decide64 budget committed 0 0 0 need = .admit ∧
    need > satSub budget committed := by
  decide

/-! ### 4. `transfer_bytes` vs Static Ledger: Concrete Double-Lending Counterexample & Repaired Safety -/

/-- Exact model of `ledger.computeUnseenLocked` (`ledger.zig:493-500`) and
    `adaptive_serving.headroom` (`adaptive_serving.zig:311-327`) + `policy.headroomNow`
    (`policy.zig:1357-1360`) + `machine.promisedActive` (`machine.zig:632-635`) +
    `ledger.unseenBeside` (`ledger.zig:550-553`). -/
def unseenBeside (unseenTotal ownUnseen : Nat) : Nat := satSub unseenTotal ownUnseen

def promisedActive (active lent unseenTotal : Nat) (readerOwnUnseen : Option Nat) : Nat :=
  let ub := match readerOwnUnseen with
    | some own => unseenBeside unseenTotal own
    | none => unseenTotal
  active + lent + ub

/-- `adaptive_serving.headroom` passes `lm.config.?` as `reader` to `policy.headroomNow`,
    so `promisedActive` subtracts `lm`'s own `unseen`! -/
def adaptiveHeadroomLive (ceiling active lent unseenTotal ownUnseen transferBytes : Nat) : Nat :=
  satSub (satSub ceiling (promisedActive active lent unseenTotal (some ownUnseen))) transferBytes

/-- **Theorem 13 (`transfer_static_ledger_double_lending_counterexample` — Concrete Safety Violation!):**
    On a single 96 GiB static-ledger model (`model_bill = seen = 80 GiB`, `budget = 96 GiB`,
    `unseen = 16 GiB`, `transfer_bytes = 0`):
      1. `adaptive_serving.reserve(12 GiB)` checks `12 GiB ≤ adaptiveHeadroomLive(...)` -> **PASSES**
         because `policy.headroomNow(lm.config, 0)` calls `promisedActive(active, lm.config)` which
         subtracts `lm`'s own `unseen = 16 GiB`! `transfer_bytes` becomes `12 GiB`.
      2. `static_bill.admit(16 GiB)` checks `decide64(budget=96 GiB, committed=80 GiB, ..., need=16 GiB)`
         -> **PASSES** (`static_bill.admit` never reads `transfer_bytes`)! `committed` becomes `96 GiB`.
      3. Result: `committed + transfer_bytes = 108 GiB > 96 GiB = ceiling` (**+12 GiB OVERSUBSCRIPTION**,
         double-lending `lm`'s `unseen` room to both `transfer_bytes` and `lm`'s ledger!). -/
theorem transfer_static_ledger_double_lending_counterexample :
    let gib := 1 <<< 30
    let ceiling := 96 * gib
    let modelBill := 80 * gib
    let ledgerBudget := 96 * gib
    let ownUnseen := ledgerBudget - modelBill          -- 16 GiB
    let unseenTotal := ownUnseen                       -- 16 GiB
    let transferAsk := 12 * gib
    let reqAsk := 16 * gib
    -- Step 1: adaptive_serving.reserve succeeds!
    transferAsk ≤ adaptiveHeadroomLive ceiling modelBill 0 unseenTotal ownUnseen 0 ∧
    -- Step 2: static_bill.admit succeeds!
    decide64 ledgerBudget modelBill 0 0 0 reqAsk = .admit ∧
    -- Step 3: Safety invariant VIOLATED by +12 GiB!
    (modelBill + reqAsk) + transferAsk > ceiling ∧
    (modelBill + reqAsk) + transferAsk - ceiling = 12 * gib := by
  decide

/-- **Theorem 14 (`transfer_relinquish_underflow_counterexample`):**
    `adaptive_serving.zig:330` uses raw wrapping `fetchSub(bytes)` on `u64` instead of clamping:
    a double-relinquish of `1024 B` wraps `0 - 1024 (mod 2^64)` to `2^64 - 1024`, permanently
    collapsing `headroomNow` and `admissionAvailableFor` to `0`! -/
theorem transfer_relinquish_underflow_counterexample :
    let held : UInt64 := 0
    let wrapped : UInt64 := held - 1024
    wrapped.toNat = (1 <<< 64) - 1024 ∧
    satSub (96 * (1 <<< 30)) wrapped.toNat = 0 := by
  decide

/-! ### 5. Repaired Global Safety Theorem (`repaired_transfer_ledger_safety`) -/

/-- Repaired system state: `active` (physically allocated GPU bytes), `unseenTotal`
    (sum of all ledgers' `unseen = budget - seen - parked - live`), and `transferBytes`.
    Global safety invariant: `active + unseenTotal + transferBytes ≤ ceiling`. -/
structure GlobalMemState where
  ceiling : Nat
  active : Nat
  unseenTotal : Nat
  transferBytes : Nat

def GlobalMemState.safe (g : GlobalMemState) : Prop :=
  g.active + g.unseenTotal + g.transferBytes ≤ g.ceiling

/-- Repaired `adaptive_serving.headroom`: passes `reader = none` so `promisedActive`
    retains ALL ledgers' `unseen` (never double-lending `lm`'s own unseen room!). -/
def repairedTransferHeadroom (g : GlobalMemState) : Nat :=
  satSub (satSub g.ceiling (promisedActive g.active 0 g.unseenTotal none)) g.transferBytes

/-- Repaired `static_bill.budgetFor`: includes `transferBytes` in `others` when opening
    a new static ledger of budget `b` (with initial `seen = b_seen ≤ b`, `unseen = b - b_seen`). -/
def repairedOpenBudgetMax (g : GlobalMemState) : Nat :=
  satSub g.ceiling (g.active + g.unseenTotal + g.transferBytes)

/-- **Theorem 15 (`repaired_transfer_ledger_safety`):**
    Under the two-line repair:
      (a) `adaptive_serving.headroom` checks against `repairedTransferHeadroom` (`reader = none`),
      (b) `static_bill.budgetFor` caps new ledger budgets by `repairedOpenBudgetMax` (including `transferBytes`),
      (c) `relinquish` clamps to `min transferBytes bytes`,
    global memory safety `active + unseenTotal + transferBytes ≤ ceiling` is preserved across:
      1. Transfer acquire (`transferBytes += bytes`),
      2. Transfer relinquish (`transferBytes -= min transferBytes bytes`),
      3. Static-ledger request allocation (`active += alloc, unseenTotal -= alloc` within ledger room),
      4. Opening & sealing a new static-ledger model within `repairedOpenBudgetMax`! -/
theorem repaired_transfer_ledger_safety (g : GlobalMemState) (hsafe : g.safe) :
    -- (1) Transfer acquire preserves safety
    (∀ bytes, bytes ≤ repairedTransferHeadroom g →
      ({ g with transferBytes := g.transferBytes + bytes } : GlobalMemState).safe) ∧
    -- (2) Clamped transfer relinquish preserves safety
    (∀ bytes,
      ({ g with transferBytes := g.transferBytes - min g.transferBytes bytes } : GlobalMemState).safe) ∧
    -- (3) Static-ledger request physical allocation (drawn from own unseen) preserves safety
    (∀ alloc, alloc ≤ g.unseenTotal →
      ({ g with active := g.active + alloc, unseenTotal := g.unseenTotal - alloc } : GlobalMemState).safe) ∧
    -- (4) Opening & sealing a new model within `repairedOpenBudgetMax` preserves safety
    (∀ seen unseen, seen + unseen ≤ repairedOpenBudgetMax g →
      ({ g with active := g.active + seen, unseenTotal := g.unseenTotal + unseen } : GlobalMemState).safe) := by
  unfold GlobalMemState.safe repairedTransferHeadroom repairedOpenBudgetMax promisedActive satSub at *
  dsimp only at *
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro bytes h; omega
  · intro bytes; omega
  · intro alloc h; omega
  · intro seen unseen h; omega

end Sushi.Ledger
