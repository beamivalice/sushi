import Std

/- 59d2d65db. Successful MTP / DFlash rounds. Tokens are u32.
   Counts are lifted to Nat, with explicit u32 and 64-bit usize obligations.
   KV means the live position, not a hybrid's saved cache.step. -/
namespace SpecCommitRollback

abbrev Id := UInt32

-- src/spec/commit.zig:29-45, src/mtp_plan.zig:223-227
def cap (a c t : Nat) :=
  if t - c ≤ 1 then 0 else min a (t - c - 1)

theorem cap_branchless (a c t : Nat) : cap a c t = min a (t - c - 1) := by
  unfold cap; split <;> omega

theorem cap_maximal {a c t k : Nat} (openRound : c < t) :
    k ≤ cap a c t ↔ k ≤ a ∧ c + 1 + k ≤ t := by
  rw [cap_branchless]; omega

theorem cap_mono {a b c t u : Nat} (ha : a ≤ b) (ht : t ≤ u) :
    cap a c t ≤ cap b c u := by simp only [cap_branchless]; omega

-- Scan drafts[0..budgeted]. The first EOS remains pending.
def scan (eos : List Id) : List Id → Nat × Option Id
  | [] => (0, none)
  | x :: xs => if x ∈ eos then (0, some x)
               else let r := scan eos xs; (r.1 + 1, r.2)

theorem scan_spec (eos xs : List Id) :
    let r := scan eos xs
    r.1 ≤ xs.length ∧ (∀ x ∈ xs.take r.1, x ∉ eos) ∧
      (xs.drop r.1).head? = r.2 ∧ (∀ x, r.2 = some x → x ∈ eos) := by
  induction xs with
  | nil => simp [scan]
  | cons y ys ih =>
    by_cases hy : y ∈ eos
    · simp [scan, hy]
    · simp only [scan, ite_eq_right hy, List.length_cons, List.take_succ_cons,
        List.drop_succ_cons, List.mem_cons, Nat.add_le_add_iff_right]
      grind

-- src/dflash_round.zig:316-347,508-512 and src/mtp_round.zig:2076-2102
def cut (eos xs : List Id) (a c t : Nat) := scan eos (xs.take (cap a c t))

theorem cut_bound (eos xs : List Id) (a c t : Nat) :
    (cut eos xs a c t).1 ≤ cap a c t ∧ (cut eos xs a c t).1 ≤ xs.length := by
  have h := (scan_spec eos (xs.take (cap a c t))).1
  rw [List.length_take] at h
  unfold cut; omega

theorem eos_pending (eos xs : List Id) (a c t : Nat) (x : Id)
    (h : (cut eos xs a c t).2 = some x) :
    x ∈ eos ∧ (cut eos xs a c t).1 < cap a c t := by
  unfold cut at *
  obtain ⟨_, _, hd, he⟩ := scan_spec eos (xs.take (cap a c t))
  refine ⟨he x h, ?_⟩
  apply Classical.byContradiction
  intro hn
  rw [List.drop_eq_nil_of_le (by rw [List.length_take]; omega), h] at hd
  contradiction

-- src/mtp_plan.zig:157-160, src/mtp_round.zig:2103-2112. keep includes t1.
def thoughtCount (a keep : Nat) := if keep ≥ a + 1 then a else keep - 1

theorem thought_exact (a keep : Nat) (hk : 0 < keep) :
    1 + thoughtCount a keep = min keep (1 + a) := by
  unfold thoughtCount; split <;> omega

theorem thought_index {keep a m : Nat} (hk : 0 < keep) (hc : keep < a + 1)
    (ha : a ≤ m) : keep - 1 < m ∧ keep - 1 + 1 = keep := by omega

-- src/mtp_round.zig:1126-1130,2181-2199,2268-2304,2336
-- src/dflash_round.zig:355-375,515-537
structure Cursor where
  kv : Nat
  completion : Nat

def advance (s : Cursor) (rows : Nat) : Cursor := {s with kv := s.kv + rows}
def rollback (rows k : Nat) := rows - (1 + k)
def commit (verified : Cursor) (rows k : Nat) : Cursor :=
  ⟨verified.kv - rollback rows k, verified.completion + (1+k)⟩

def full (k m rows : Nat) := k = m ∧ rows = 1 + m

variable {k m rows : Nat}

theorem rollback_split (ha : k ≤ m) (hw : m + 1 ≤ rows) :
    rollback rows k = (m-k) + (rows-(m+1)) := by unfold rollback; omega

theorem unpadded (k m : Nat) : rollback (m+1) k = m-k := by unfold rollback; omega

theorem no_underflow (s : Cursor) (ha : k ≤ m) (hw : m+1 ≤ rows) :
    rollback rows k ≤ (advance s rows).kv ∧ 1 + k + rollback rows k = rows := by
  unfold advance rollback; simp only; omega

theorem skip_iff (ha : k ≤ m) (hw : m+1 ≤ rows) :
    full k m rows ↔ rollback rows k = 0 := by unfold full rollback; omega

theorem commit_exact (s : Cursor) (ha : k ≤ m) (hw : m+1 ≤ rows) :
    commit (advance s rows) rows k = ⟨s.kv + (1+k), s.completion + (1+k)⟩ := by
  simp only [commit, advance, rollback, Cursor.mk.injEq]
  exact ⟨by omega, trivial⟩

theorem restore_replay (s : Cursor) (ha : k ≤ m) (hw : m+1 ≤ rows) :
    (commit (advance s rows) rows k).kv = (advance s (1+k)).kv := by
  rw [commit_exact s ha hw]; rfl

-- Composed budget, EOS and optional thought cut (keep = a+1 for no extra cut).
theorem round_safe (s : Cursor) (xs eos : List Id) (a t ctx keep : Nat)
    (ha : a ≤ xs.length) (ho : s.completion < t) (hk : 0 < keep)
    (hw : xs.length+1 ≤ rows) (room : s.kv + rows ≤ ctx) :
    let n := thoughtCount (cut eos xs a s.completion t).1 keep
    let out := commit (advance s rows) rows n
    n ≤ a ∧ out.kv = s.kv + 1 + n ∧ out.completion = s.completion + 1 + n ∧
    out.kv ≤ ctx ∧ out.completion ≤ t ∧ out.kv + s.completion = s.kv + out.completion := by
  dsimp only
  have h := (cap_maximal ho).mp (cut_bound eos xs a s.completion t).1
  have hc := thought_exact (cut eos xs a s.completion t).1 keep hk
  rw [commit_exact s (m := xs.length) (by omega) hw]
  simp only
  omega

theorem machine_bounds (s : Cursor) (t ctx : Nat) (ht : t < 2^32) (hc : ctx < 2^64)
    (room : s.kv + rows ≤ ctx) (hw : m+1 ≤ rows) (hr : rows < 2^32)
    (ha : k ≤ m) (budget : s.completion + 1 + k ≤ t) :
    (advance s rows).kv < 2^64 ∧ 1+k < 2^32 ∧
    (commit (advance s rows) rows k).completion < 2^32 := by
  simp only [advance, commit]; omega

-- Logical view starts AFTER the anchor. Count the pending correction or bonus
-- only if published. This is not another KV write (dflash_round.zig:531-532).
def logical (L m k : Nat) (publish : Bool) :=
  L + (m+1) - ((m-k) + (if publish then 0 else 1))

theorem logical_exact (L : Nat) (b : Bool) (ha : k ≤ m) :
    logical L m k b = L + k + (if b then 1 else 0) := by
  unfold logical; cases b <;> simp <;> omega

theorem logical_bounds (L c ctx t : Nat) (b : Bool) (ha : k ≤ m)
    (room : L + m + 1 ≤ ctx) (budget : c + k + (if b then 1 else 0) ≤ t) :
    logical L m k b ≤ ctx ∧ logical c m k b ≤ t := by
  rw [logical_exact L b ha, logical_exact c b ha]; cases b <;> simp_all <;> omega

def exceeded (limit kv : Nat) := limit ≠ 0 ∧ kv > limit

theorem context_gate_mono {limit l r : Nat} (h : exceeded limit l) (hl : l ≤ r) :
    exceeded limit r := by unfold exceeded at *; omega

theorem threshold_not_capacity : ¬ exceeded 1024 1024 ∧ 1024 + (1+1) > 1024 := by unfold exceeded; decide

theorem padded_full : rollback 5 2 = 2 ∧ ¬ full 2 2 5 := by unfold full; decide

theorem eos_example : cut [2,3] [11,2,12] 3 0 20 = (1,some 2) := by decide

-- src/dflash_round.zig:323-340. Budget-only truncation enters the reject arm.
theorem budget_only : cut [2] [7] 1 9 10 = (0,none) ∧
    (cut [2] [7] 1 9 10).1 < 1 ∧ 9 + 1 = 10 := by decide

-- src/dflash_round.zig:325-347,531-536 and next call at 49-63.
-- Unconstrained EOS/length checks only. Count a pending token at most once.
def publishable (pending : Id) (eos : List Id) (after limit : Nat) : Bool :=
  decide (pending ∉ eos ∧ after < limit)

theorem stop_not_emitted (eos xs : List Id) (a c t : Nat) (x : Id)
    (h : (cut eos xs a c t).2 = some x) :
    publishable x eos (c + 1 + (cut eos xs a c t).1) t = false := by
  simp [publishable, (eos_pending eos xs a c t x h).1]

theorem pending_safe (s : Cursor) (x : Id) (eos : List Id) (t ctx : Nat)
    (openRound : s.completion < t) (ha : k ≤ m)
    (hc : k ≤ cap m s.completion t) (room : s.kv + m + 1 ≤ ctx) (request : s.kv + (t - s.completion) ≤ ctx) :
    let out := commit (advance s (m+1)) (m+1) k
    let b := publishable x eos out.completion t
    logical (s.kv+1) m k b = out.kv + (if b then 1 else 0) ∧
    logical (s.kv+1) m k b ≤ ctx ∧ logical (s.completion+1) m k b ≤ t ∧ out.kv ≤ ctx := by
  have := (cap_maximal openRound).mp hc
  dsimp only
  rw [commit_exact s ha (Nat.le_refl _), logical_exact _ _ ha, logical_exact _ _ ha]
  simp only [publishable, decide_eq_true_eq]
  split <;> omega

-- generate.zig:956-963 and mtp_round.zig:2275-2289.
def cacheStep (hybrid : Bool) (snap committed : Nat) :=
  if hybrid then snap else committed

theorem partial_step (s : Cursor) (snap : Nat) (ha : k ≤ m) (hw : m+1 ≤ rows) :
    let live := (commit (advance s rows) rows k).kv
    cacheStep true snap live = snap ∧ cacheStep false snap live = s.kv + 1 + k := by
  simp [cacheStep, commit_exact s ha hw, Nat.add_assoc]

-- src/generate.zig:2530-2536,2652-2660. Serial token-only stop rule.
-- A stop token is not published. Count and pad state are lifted to Nat.
def serialCount (eos : List Id) (pads : Nat) : List Id → Nat
  | [] => 0
  | x :: xs =>
    if x ∈ eos then 0
    else if x ≠ 0 then 1 + serialCount eos 0 xs
    else if pads + 1 ≥ 3 then 0 else 1 + serialCount eos (pads+1) xs

-- DFlash checks the anchor but scans only for EOS inside the accepted run.
theorem third_pad_bypassed :
    serialCount [2] 0 [7,0,0,0,9] = 3 ∧
    1 + (cut [2] [0,0,0,9] 4 0 10).1 = 5 := by decide

theorem missing_reset :
    serialCount [2] 1 [0,7,0] = 3 ∧
    cut [2] [7] 1 0 10 = (1,none) ∧ serialCount [2] 2 [0] = 0 := by decide

theorem scan_no_stop (eos xs : List Id) (h : (scan eos xs).2 = none) :
    (scan eos xs).1 = xs.length := by
  induction xs with
  | nil => rfl
  | cons y ys ih =>
    by_cases hy : y ∈ eos
    · simp [scan, hy] at h
    · simp [scan, hy] at h ⊢
      exact ih h

-- If budget alone shortened a successful run, the pending draw is dead
-- for this request's output. Other side effects need separate accounting.
theorem budget_cut_terminal (eos xs : List Id) (a c t : Nat)
    (ho : c < t) (ha : a ≤ xs.length) (hs : (cut eos xs a c t).2 = none)
    (short : (cut eos xs a c t).1 < a) :
    c + 1 + (cut eos xs a c t).1 = t := by
  unfold cut at *
  have := scan_no_stop eos _ hs
  rw [List.length_take] at this
  rw [cap_branchless] at *
  omega

end SpecCommitRollback
