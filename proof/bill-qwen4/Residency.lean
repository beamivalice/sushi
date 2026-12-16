/-
  Track 5/8 (`lean-bill-qwen4`): Multi-Model Residency, Two-Pass Donor Cede Conservation,
  Strict Total Order, Ledger CedeSnapshot Soundness, and Concrete `residency.zig` Counterexamples.

  Source files verified (read-only from `origin/main` @ `c64dbc6b7b`):
  - `src/billing/residency.zig:10-644` (`Policy`, `Totals`, `pickLruVictimPos`, `planLoad`, `donorBetter`, `DonorPos`, `planDonorCede`, `previewCedeShortfall`)
  - `src/billing/ledger.zig:331-360` (`CedeSnapshot`, `cedeSnapshot`, `postCedeUnseenFor`)

  Zero `sorry`, zero `axiom`.
-/

namespace BillingResidency

/-! ## 1. `Ledger.cedeSnapshot` Invariants (`src/billing/ledger.zig:331-360`) -/

structure LedgerCedeState where
  limit : Nat
  total : Nat
  parked : Nat
  floor : Nat
  seen : Nat
  held_whole : Bool

structure CedeSnapshot where
  budget : Nat
  floor : Nat
  post_cede_limit : Nat
  cedable_now : Nat
  cedable_after_parked : Nat
  post_cede_unseen : Nat

def cedeSnapshot (st : LedgerCedeState) : CedeSnapshot :=
  let eff_floor := min st.limit st.floor
  let post_cede_limit := if st.held_whole then min st.limit (max st.floor (st.total - st.parked)) else 0
  { budget := st.limit
    floor := eff_floor
    post_cede_limit := post_cede_limit
    cedable_now := st.limit - max st.floor st.total
    cedable_after_parked := st.limit - max st.floor (st.total - st.parked)
    post_cede_unseen := if st.held_whole then post_cede_limit - st.seen else 0 }

def postCedeUnseenFor (snap : CedeSnapshot) (base : Nat) : Nat :=
  snap.post_cede_limit - base

/-- Core invariants of `Ledger.cedeSnapshot`:
    1. `cedable_now ≤ cedable_after_parked ≤ budget - floor` (never dips below seal floor)
    2. When `held_whole = true`: `floor ≤ post_cede_limit ≤ budget`
    3. `base + postCedeUnseenFor snap base ≥ post_cede_limit` (never under-prices resident floor)
    4. `max budget (base + postCedeUnseenFor snap base) = max budget base` (exact `previewCedeShortfall` identity). -/
theorem cedeSnapshot_invariants (st : LedgerCedeState) (base : Nat) :
    let snap := cedeSnapshot st
    snap.cedable_now ≤ snap.cedable_after_parked ∧
    snap.cedable_after_parked ≤ snap.budget - snap.floor ∧
    (st.held_whole = true → snap.floor ≤ snap.post_cede_limit ∧ snap.post_cede_limit ≤ snap.budget) ∧
    snap.post_cede_limit ≤ base + postCedeUnseenFor snap base ∧
    max snap.budget (base + postCedeUnseenFor snap base) = max snap.budget base := by
  unfold cedeSnapshot postCedeUnseenFor
  cases st.held_whole <;> simp only [↓reduceIte, Bool.false_eq_true]
  · refine ⟨by omega, by omega, fun h => by contradiction, by omega, by omega⟩
  · refine ⟨by omega, by omega, fun _ => ⟨by omega, by omega⟩, by omega, by omega⟩

/-! ## 2. `DonorPos.before` Strict Total Order (`src/billing/residency.zig:406-426`) -/

structure DonorKey where
  cedable_after_parked : Nat
  cedable_now : Nat
  last_used_ns : Int
  index : Nat
  pos : Nat
  deriving DecidableEq

/-- `residency.zig:406-425`: Lexicographic key
    `(cedable_after_parked DESC, cedable_now DESC, last_used_ns ASC, index ASC, pos ASC)`. -/
def donorPosBefore (a b : DonorKey) : Prop :=
  if a.cedable_after_parked ≠ b.cedable_after_parked then a.cedable_after_parked > b.cedable_after_parked
  else if a.cedable_now ≠ b.cedable_now then a.cedable_now > b.cedable_now
  else if a.last_used_ns ≠ b.last_used_ns then a.last_used_ns < b.last_used_ns
  else if a.index ≠ b.index then a.index < b.index
  else a.pos < b.pos

theorem donorPosBefore_irrefl (a : DonorKey) : ¬ donorPosBefore a a := by
  unfold donorPosBefore
  simp

theorem donorPosBefore_asymm (a b : DonorKey) (hab : donorPosBefore a b) : ¬ donorPosBefore b a := by
  intro hba
  unfold donorPosBefore at hab hba
  split at hab <;> split at hba <;> try omega
  all_goals (try (split at hab <;> split at hba <;> try omega))
  all_goals (try (split at hab <;> split at hba <;> try omega))
  all_goals (try (split at hab <;> split at hba <;> try omega))

theorem donorPosBefore_trans (a b c : DonorKey)
    (hab : donorPosBefore a b) (hbc : donorPosBefore b c) : donorPosBefore a c := by
  unfold donorPosBefore at hab hbc ⊢
  split at hab <;> split at hbc <;> split <;> try omega
  all_goals (
    try (split at hab <;> split at hbc <;> split <;> try omega)
  )
  all_goals (
    try (split at hab <;> split at hbc <;> split <;> try omega)
  )
  all_goals (
    try (split at hab <;> split at hbc <;> split <;> try omega)
  )
  all_goals (
    try (split at hab <;> split at hbc <;> split <;> try omega)
  )

theorem donorPosBefore_total (a b : DonorKey) (hne : a.pos ≠ b.pos) :
    donorPosBefore a b ∨ donorPosBefore b a := by
  unfold donorPosBefore
  repeat (first | omega | split)

/-! ## 3. Two-Pass `planDonorCede` Conservation, Idle-First & Floor Preservation
    (`src/billing/residency.zig:495-579`) -/

structure Donor where
  cedable_now : Nat
  cedable_after_parked : Nat
  budget : Nat
  floor : Nat

/-- One pass of greedy taking from a list of `(avail)` capacities: returns `(left, given, takes)`. -/
def greedyPass : Nat → List Nat → Nat × Nat × List Nat
  | left, [] => (left, 0, [])
  | left, a :: rest =>
    let take := min left a
    let (left', given', takes') := greedyPass (left - take) rest
    (left', take + given', take :: takes')

theorem greedyPass_conservation (want : Nat) (avails : List Nat) :
    let (left, given, takes) := greedyPass want avails
    left + given = want ∧
    given ≤ want ∧
    takes.length = avails.length ∧
    (∀ i (hi : i < avails.length) (ht : i < takes.length), takes[i]'ht ≤ avails[i]'hi) := by
  induction avails generalizing want with
  | nil =>
    simp [greedyPass]
  | cons a rest ih =>
    dsimp only [greedyPass]
    have hrest := ih (want - min want a)
    rcases hg : greedyPass (want - min want a) rest with ⟨left', given', takes'⟩
    rw [hg] at hrest
    dsimp only at hrest ⊢
    rcases hrest with ⟨hcons, hle, hlen, hbound⟩
    refine ⟨by omega, by omega, by simp [hlen], ?_⟩
    intro i hi ht
    cases i with
    | zero =>
      simp only [List.getElem_cons_zero]
      omega
    | succ j =>
      simp only [List.getElem_cons_succ]
      exact hbound j (by simp at hi; omega) (by simp at ht; omega)

theorem greedyPass_zero_want (avails : List Nat) :
    (greedyPass 0 avails).1 = 0 ∧ (greedyPass 0 avails).2.1 = 0 := by
  induction avails with
  | nil => simp [greedyPass]
  | cons a rest ih =>
    simp only [greedyPass, Nat.zero_min, Nat.sub_zero]
    rcases hg : greedyPass 0 rest with ⟨l, g, t⟩
    rw [hg] at ih
    dsimp only at ih ⊢
    omega

/-- Full two-pass `planDonorCede` model:
    Pass 1 takes idle headroom (`cedable_now`), Pass 2 takes remaining shortfall from
    parked headroom (`cedable_after_parked - cedable_now`). -/
def planDonorCede (want : Nat) (donors : List Donor) : Nat × Nat × Nat × List (Nat × Nat) :=
  let idle_avails := donors.map (·.cedable_now)
  let (left1, idle_given, idle_takes) := greedyPass want idle_avails
  let parked_avails := donors.map (fun d => d.cedable_after_parked - d.cedable_now)
  let (left2, parked_given, parked_takes) := greedyPass left1 parked_avails
  (idle_given, parked_given, left2, idle_takes.zip parked_takes)

/-- Exact Conservation, Zero-Overflow, Idle-First, and Seal-Floor Preservation Theorem for
    two-pass `planDonorCede` (`residency.zig:519-578`):
    1. `idle_given + parked_given + shortfall = want` (exact conservation)
    2. `idle_given + parked_given ≤ want` (zero `u64` saturation in `idle_total`, `parked_total`, `total_given`)
    3. Idle-first: if `idle_given = want`, then `parked_given = 0` (zero parked flushes!)
    4. Floor preservation: if every donor satisfies `d.cedable_now ≤ d.cedable_after_parked ≤ d.budget - d.floor`
       (the `Ledger.cedeSnapshot` invariant), then every donor keeps `budget - (idle + parked) ≥ floor`! -/
theorem planDonorCede_sound (want : Nat) (donors : List Donor)
    (hvalid : ∀ d ∈ donors, d.floor ≤ d.budget ∧ d.cedable_now ≤ d.cedable_after_parked ∧ d.cedable_after_parked ≤ d.budget - d.floor) :
    let (idle_given, parked_given, shortfall, takes) := planDonorCede want donors
    idle_given + parked_given + shortfall = want ∧
    idle_given + parked_given ≤ want ∧
    (idle_given = want → parked_given = 0) ∧
    takes.length = donors.length ∧
    (∀ i (hi : i < donors.length) (ht : i < takes.length),
      let d := donors[i]'hi
      let (ti, tp) := takes[i]'ht
      ti + tp ≤ d.cedable_after_parked ∧ d.floor ≤ d.budget - (ti + tp)) := by
  unfold planDonorCede
  dsimp only
  have h1 := greedyPass_conservation want (donors.map (·.cedable_now))
  rcases hg1 : greedyPass want (donors.map (·.cedable_now)) with ⟨left1, idle_given, idle_takes⟩
  rw [hg1] at h1 ⊢
  dsimp only at h1 ⊢
  have h2 := greedyPass_conservation left1 (donors.map (fun d => d.cedable_after_parked - d.cedable_now))
  rcases hg2 : greedyPass left1 (donors.map (fun d => d.cedable_after_parked - d.cedable_now)) with ⟨left2, parked_given, parked_takes⟩
  rw [hg2] at h2 ⊢
  dsimp only at h2 ⊢
  rcases h1 with ⟨hc1, hle1, hlen1, hb1⟩
  rcases h2 with ⟨hc2, hle2, hlen2, hb2⟩
  simp only [List.length_map] at hlen1 hlen2
  refine ⟨by omega, by omega, ?_, by simp [List.length_zip, hlen1, hlen2], ?_⟩
  · intro hidle
    have hl1 : left1 = 0 := by omega
    rw [hl1] at hg2
    have hz := greedyPass_zero_want (donors.map (fun d => d.cedable_after_parked - d.cedable_now))
    rw [hg2] at hz
    exact hz.2
  · intro i hi ht
    have hi_i : i < idle_takes.length := by omega
    have hi_p : i < parked_takes.length := by omega
    have hti : idle_takes[i]'hi_i ≤ (donors[i]'hi).cedable_now := by
      have := hb1 i (by simp [hi]) hi_i
      simpa using this
    have htp : parked_takes[i]'hi_p ≤ (donors[i]'hi).cedable_after_parked - (donors[i]'hi).cedable_now := by
      have := hb2 i (by simp [hi]) hi_p
      simpa using this
    have hmem : donors[i]'hi ∈ donors := List.getElem_mem hi
    have ⟨hfb, hcn_le, hcap_le⟩ := hvalid (donors[i]'hi) hmem
    have hzip : (idle_takes.zip parked_takes)[i]'ht = (idle_takes[i]'hi_i, parked_takes[i]'hi_p) :=
      List.getElem_zip
    rw [hzip]
    dsimp only
    omega

/-! ## 4. Counterexample 1: `pickLruVictimPos` Sentinel Bug (`src/billing/residency.zig:244-256`) -/

def i64Max : Int := 9223372036854775807
def u64Max : Nat := 18446744073709551615

structure VictimEntry where
  index : Nat
  last_used_ns : Int
  eligible : Bool

/-- Exact model of `residency.zig:244-256` (`pickLruVictimPos`):
    Starts with `best_pos = none`, `best_used = i64Max`, `best_idx = u64Max`, and updates ONLY when
    `e.last_used_ns < best_used ∨ (e.last_used_ns = best_used ∧ e.index < best_idx)`
    — omitting `best_pos.isNone` (unlike `scanIdleEvictable` at `residency.zig:631`)! -/
def pickLruVictimPos (entries : List VictimEntry) : Option Nat :=
  let rec go (pos : Nat) (best_pos : Option Nat) (best_used : Int) (best_idx : Nat) : List VictimEntry → Option Nat
    | [] => best_pos
    | e :: rest =>
      if !e.eligible then go (pos + 1) best_pos best_used best_idx rest
      else if e.last_used_ns < best_used ∨ (e.last_used_ns = best_used ∧ e.index < best_idx) then
        go (pos + 1) (some pos) e.last_used_ns e.index rest
      else
        go (pos + 1) best_pos best_used best_idx rest
  go 0 none i64Max u64Max entries

/-- Concrete counterexample: a single eligible unpinned `.ready` entry with
    `last_used_ns = i64::MAX` and `index = usize::MAX` is silently ignored
    (`pickLruVictimPos` returns `none` instead of `some 0`)! -/
theorem pickLruVictimPos_sentinel_bug_counterexample :
    let e : VictimEntry := { index := u64Max, last_used_ns := i64Max, eligible := true }
    e.eligible = true ∧ pickLruVictimPos [e] = none := by
  decide

/-! ## 5. Theorem + Counterexample 2: `planLoad` `loads_alone` Soundness vs Zero-Resident Counterexample
    (`src/billing/residency.zig:368-376`) -/

inductive LoadState where
  | unloaded | loading | ready | error_state | evicting
  deriving DecidableEq

structure ResEntry where
  index : Nat
  state : LoadState
  pinned : Bool
  is_ledger : Bool
  bytes_resident : Nat
  load_estimate : Nat
  post_cede_unseen : Nat

def residentSum : List ResEntry → Nat
  | [] => 0
  | e :: rest =>
    (match e.state with | .ready | .evicting => e.bytes_resident | _ => 0) + residentSum rest

def unseenSum (evicted : List Nat) : List ResEntry → Nat
  | [] => 0
  | e :: rest =>
    (if e.state = .ready ∧ !(e.index ∈ evicted) then e.post_cede_unseen else 0) + unseenSum evicted rest

def freedSum (evicted : List Nat) : List ResEntry → Nat
  | [] => 0
  | e :: rest =>
    (if e.state = .ready ∧ e.index ∈ evicted then e.bytes_resident else 0) + freedSum evicted rest

def remainingReadyCount (evicted : List Nat) : List ResEntry → Nat
  | [] => 0
  | e :: rest =>
    (if (e.state = .ready ∨ e.state = .evicting) ∧ !(e.index ∈ evicted) then 1 else 0) +
      remainingReadyCount evicted rest

/-- Soundness Theorem: When `totals.resident_bytes = residentSum entries` and every
    `.ready`/`.evicting` entry has strictly positive `bytes_resident > 0`,
    `residentSum entries - freedSum evicted entries = 0` GUARANTEES that ZERO `.ready`/`.evicting`
    entries remain (`remainingReadyCount = 0`) and `unseenSum = 0`! -/
theorem loads_alone_sound_when_positive_resident (entries : List ResEntry) (evicted : List Nat)
    (hpos : ∀ e ∈ entries, (e.state = .ready ∨ e.state = .evicting) → 0 < e.bytes_resident)
    (hzero : residentSum entries - freedSum evicted entries = 0) :
    remainingReadyCount evicted entries = 0 ∧ unseenSum evicted entries = 0 := by
  induction entries with
  | nil => simp [remainingReadyCount, unseenSum]
  | cons e rest ih =>
    have hfreed_le : freedSum evicted rest ≤ residentSum rest := by
      clear hpos hzero ih
      induction rest with
      | nil => simp [freedSum, residentSum]
      | cons x xs ixs =>
        simp only [freedSum, residentSum]
        cases x.state <;> simp <;> try (split <;> omega)
        all_goals omega
    simp only [residentSum, freedSum, remainingReadyCount, unseenSum] at hzero ⊢
    have hrest_pos : ∀ x ∈ rest, (x.state = .ready ∨ x.state = .evicting) → 0 < x.bytes_resident :=
      fun x hx => hpos x (List.mem_cons_of_mem e hx)
    cases hs : e.state with
    | unloaded =>
      simp only [hs] at hzero
      have ⟨hr, hu⟩ := ih hrest_pos (by simp at hzero ⊢; exact hzero)
      simp [hr, hu]
    | loading =>
      simp only [hs] at hzero
      have ⟨hr, hu⟩ := ih hrest_pos (by simp at hzero ⊢; exact hzero)
      simp [hr, hu]
    | error_state =>
      simp only [hs] at hzero
      have ⟨hr, hu⟩ := ih hrest_pos (by simp at hzero ⊢; exact hzero)
      simp [hr, hu]
    | evicting =>
      have he_pos : 0 < e.bytes_resident := hpos e List.mem_cons_self (Or.inr hs)
      simp only [hs] at hzero
      -- An `.evicting` entry is NEVER in `freedSum` (only `.ready` entries are evicted),
      -- so `e.bytes_resident + residentSum rest ≤ freedSum evicted rest ≤ residentSum rest` is impossible!
      have : (if (LoadState.evicting = LoadState.ready ∧ e.index ∈ evicted) then e.bytes_resident else 0) = 0 := by
        simp
      rw [this, Nat.zero_add] at hzero
      omega
    | ready =>
      have he_pos : 0 < e.bytes_resident := hpos e List.mem_cons_self (Or.inl hs)
      simp only [hs] at hzero
      by_cases hev : e.index ∈ evicted
      · simp only [hev, and_self, ↓reduceIte] at hzero
        have hrest_zero : residentSum rest - freedSum evicted rest = 0 := by omega
        have ⟨hr, hu⟩ := ih hrest_pos hrest_zero
        simp [hev, hr, hu]
      · simp only [hev, and_false, ↓reduceIte, Nat.zero_add] at hzero
        omega

/-- Concrete Counterexample (`residency.zig:368-376`):
    If a pinned `.ready` ledger entry has `bytes_resident = 0` and `post_cede_unseen = 40 GiB`
    (with `mem_cap_binds_alone = false`, `static_ceiling = 64 GiB`, `max_models = 2`),
    an incoming `40 GiB` model sees:
    - `total_projected = 0 + 40 GiB + 40 GiB = 80 GiB > 64 GiB` (`total_ok = false`)
    - `projected_count = 1 + 1 = 2 ≤ 2` (`count_ok = true`)
    - No unpinned victim exists (Entry 0 is pinned)
    - YET `loads_alone := (totals.resident_bytes - freed == 0) ∧ (other_reserved == 0)`
      evaluates to `TRUE` (omitting `unseen == 0` / `projected_count == 1`), erroneously
      admitting the incoming model alongside pinned Entry 0 at `80 GiB > 64 GiB`! -/
theorem planLoad_loads_alone_zero_resident_counterexample :
    let gib := 1024 * 1024 * 1024
    let e0 : ResEntry :=
      { index := 0, state := .ready, pinned := true, is_ledger := true,
        bytes_resident := 0, load_estimate := 0, post_cede_unseen := 40 * gib }
    let entries := [e0]
    let evicted : List Nat := []
    let static_ceiling := 64 * gib
    let incoming_est := 40 * gib
    let res := residentSum entries
    let freed := freedSum evicted entries
    let unseen := unseenSum evicted entries
    let total_projected := (res - freed) + incoming_est + unseen
    let loads_alone_check := (res - freed == 0) -- `residency.zig:369` (with `other_reserved = 0`)
    loads_alone_check = true ∧
    total_projected > static_ceiling ∧
    remainingReadyCount evicted entries = 1 := by
  decide

end BillingResidency
