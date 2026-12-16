/-
  SlotBijection — 59d2d65db. Fin n names distinct allocated Slot pointers in a
  finite trace, including cleanup. n is not a compiled array size or request ID.
  All list invariants are at settled boundaries of queue operations.
-/
import Std
namespace SlotBijection

-- src/scheduler.zig:784-808,826-828,868,926 and scheduler/queue_ops.zig:123-141.
def queueCap (configured : Fin (2^32)) := max configured.val 1 + 32

theorem submit_bound (c : Fin (2^32)) (live : Nat) (h : live < queueCap c)
    (safe : queueCap c < 2^32) : live + 1 ≤ queueCap c ∧ live + 1 < 2^32 := by omega

theorem cap_addition_limit (c : Fin (2^32)) :
    queueCap c < 2^32 ↔ c.val ≤ 4294967263 := by unfold queueCap; omega

-- src/scheduler/slot.zig:315-379,1493-1499, sched_policy.zig:74-87,
-- slot_admission.zig:180-243. Paused restore is still a prefill.
inductive Place where
  | pending | prefill | pausedRestore | decoding | cleanup
  deriving DecidableEq
structure Slot where
  place : Place
  cancelled : Bool := false
  detached : Bool := false
  deferred : Bool := false
  finished : Bool := false
  errored : Bool := false
  prompt : Fin (2^64)
  budget : Fin (2^32)
  held : Fin (2^64)
  counted : Bool := false

def holds (s : Slot) := !s.finished && !s.errored
def joins (s : Slot) := s.place == .decoding && !s.deferred && !s.detached && !s.cancelled && holds s
def charge (s : Slot) :=
  if s.place != .pending && holds s then min (2^64-1) (s.prompt.val + s.budget.val) else 0

theorem cancelled_no_row (s : Slot) : joins {s with cancelled := true} = false := by
  simp [joins]

theorem cancelled_keeps_charge (s : Slot) : charge {s with cancelled := true} = charge s := rfl

theorem cleanup_still_held (s : Slot) (h : holds s = true) :
    charge {s with place := .cleanup, cancelled := true} =
      min (2^64-1) (s.prompt.val + s.budget.val) := by
  change (if true && holds s then _ else _) = _
  rw [h]
  rfl

theorem pause_preserves (s : Slot) :
    charge {s with place := .pausedRestore} = charge {s with place := .prefill} := rfl

theorem finished_zero (s : Slot) : charge {s with finished := true} = 0 := by
  simp [charge, holds]

variable {n : Nat}
abbrev Ids (n : Nat) := List (Fin n)

-- Concatenate queues. Moving between them preserves the pointer multiset.
-- src/scheduler/queue_ops.zig:609-625,756-789,236-279 and inference_loop.zig:608-616.
inductive Change : Ids n → Ids n → Prop where
  | submit {xs : Ids n} {x} : x ∉ xs → Change xs (x :: xs)
  | move {xs ys : Ids n} : xs.Perm ys → Change xs ys
  | drain (xs : Ids n) (x : Fin n) : Change xs (xs.erase x)

theorem preserves_unique {xs ys : Ids n} (h : Change xs ys) (u : xs.Nodup) : ys.Nodup := by
  cases h with
  | submit fresh => exact List.nodup_cons.mpr ⟨fresh,u⟩
  | move p => exact p.nodup u
  | drain x => exact u.erase x

inductive Reachable : Ids n → Prop where
  | empty : Reachable []
  | step {xs ys : Ids n} : Reachable xs → Change xs ys → Reachable ys

theorem unique {xs : Ids n} (r : Reachable xs) : xs.Nodup := by
  induction r with
  | empty => simp
  | step _ h ih => exact preserves_unique h ih

theorem disjoint_queues {a b : Ids n} (r : Reachable (a ++ b)) {x y}
    (hx : x ∈ a) (hy : y ∈ b) : x ≠ y :=
  (List.nodup_append.mp (unique r)).2.2 x hx y hy

-- src/scheduler/inference_loop.zig:676-706, decode_tick.zig:536-561,
-- sched_policy.zig:13,144-159. Allow permutation before row compaction.
def active (table : Fin n → Slot) (xs : Ids n) := xs.filter (fun x => joins (table x))
def rows (ordered : Ids n) (keep : Fin n → Bool) := (ordered.filter keep).take 64

theorem active_unique (t : Fin n → Slot) {xs : Ids n} (r : Reachable xs) :
    (active t xs).Nodup := List.filter_sublist.nodup (unique r)

theorem rows_bound (xs : Ids n) (k : Fin n → Bool) : (rows xs k).length ≤ 64 := by
  simp [rows]; omega

theorem row_active {t : Fin n → Slot} {xs ys : Ids n} (p : (active t xs).Perm ys)
    (k : Fin n → Bool) (i : Fin (rows ys k).length) :
    (rows ys k).get i ∈ active t xs :=
  p.mem_iff.mpr (List.mem_filter.mp (List.mem_of_mem_take (List.get_mem _ i))).1

theorem row_injection {t : Fin n → Slot} {xs ys : Ids n} (r : Reachable xs)
    (p : (active t xs).Perm ys) (k : Fin n → Bool)
    (i j : Fin (rows ys k).length) (e : (rows ys k).get i = (rows ys k).get j) : i = j := by
  have u : (rows ys k).Nodup :=
    (List.take_sublist _ _).nodup (List.filter_sublist.nodup (p.nodup (active_unique t r)))
  have f := List.pairwise_iff_getElem.mp u
  rcases Nat.lt_trichotomy i.val j.val with h|h|h
  · exact False.elim (f _ _ i.isLt j.isLt h e)
  · exact Fin.ext h
  · exact False.elim (f _ _ j.isLt i.isLt h e.symm)

-- src/group_sched.zig:89-99,941-943. Half-open unit slices.
theorem slices_disjoint (i j : Fin 64) (h : i ≠ j) :
    i.val + 1 ≤ j.val ∨ j.val + 1 ≤ i.val := by omega

-- src/scheduler/queue_ops.zig:795-832, slot_admission.zig:907-927.
-- Exact mathematical totals. Instantiate f with per-model charge or counted bytes.
def total (f : Fin n → Nat) (xs : Ids n) := (xs.map f).sum

theorem drain_exact (f : Fin n → Nat) {xs : Ids n} {x} (h : x ∈ xs) :
    total f xs = f x + total f (xs.erase x) := by
  simpa [total] using ((List.perm_cons_erase h).map f).sum_nat

theorem drain_absent {xs : Ids n} (r : Reachable xs) (x : Fin n) :
    x ∉ xs.erase x := (unique r).not_mem_erase

theorem drain_twice (f : Fin n → Nat) {xs : Ids n} (r : Reachable xs) (x : Fin n) :
    total f ((xs.erase x).erase x) = total f (xs.erase x) := by
  rw [List.erase_of_not_mem (drain_absent r x)]

theorem drain_preserves_cap (f : Fin n → Nat) {xs : Ids n} {x cap}
    (h : x ∈ xs) (safe : total f xs ≤ cap) : total f (xs.erase x) ≤ cap := by
  rw [drain_exact f h] at safe
  omega

def countedBytes (s : Slot) := if s.counted then s.held.val else 0

theorem release_hold (t : Fin n → Slot) {xs : Ids n} {x} (h : x ∈ xs)
    (fit : total (countedBytes ∘ t) xs < 2^64) :
    min (2^64-1) (total (countedBytes ∘ t) xs) - countedBytes (t x) =
      total (countedBytes ∘ t) (xs.erase x) := by
  have e := drain_exact (countedBytes ∘ t) h
  simp only [Function.comp_apply] at e
  omega

-- src/scheduler/slot.zig:512-515. Number of release callbacks in two finalizations.
def calls (released requested : Bool) := if requested && !released then 1 else 0

theorem release_once (released first : Bool) :
    calls released first + calls (released || first) true = calls released true := by
  cases released <;> cases first <;> decide

-- src/group_sched.zig:697-722. On engine, after a nonzero restore and reserve failure.
def dropRestore (bill held : Nat) (exceeds : Bool) :=
  decide (0 < bill ∧ bill < held) || exceeds

theorem kept_restore_safe (bill held : Nat) (exceeds : Bool)
    (h : dropRestore bill held exceeds = false) :
    (bill = 0 ∨ held ≤ bill) ∧ exceeds = false := by
  simp [dropRestore] at h
  grind

theorem no_bill_keeps (held : Nat) : dropRestore 0 held false = false := by
  simp [dropRestore]
-- src/group_sched.zig:839-858. 'point' summarizes a held point within
-- min(live token count, request position). A reusable seat bypasses reset.
def reusable (err verify marked epoch version point : Bool) (pos len : Nat) :=
  !err && !verify && !marked && decide (pos > 0) && decide (len > 0) &&
    epoch && ((version && decide (pos ≤ len)) || point)

theorem seat_survives :
    reusable false false false true true false 32 32 = true := by decide

theorem error_resets (v m e same pt : Bool) (p l : Nat) :
    reusable true v m e same pt p l = false := by simp [reusable]

-- src/scheduler/inference_loop.zig:609-616,528 and queue_ops.zig:781-785.
-- The append precedes swapRemove. This is not a stable state.
theorem handoff_overlap (x : Fin n) (pre dec : Ids n) (h : x ∈ pre) :
    ¬ (pre ++ (dec ++ [x])).Nodup := by
  intro u
  exact (List.nodup_append.mp u).2.2 x h x (by simp) rfl

end SlotBijection
