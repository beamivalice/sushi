/-
  Admission — 59d2d65db. Per-model KV verdict and per-ledger bill mask.
  Nat represents unsigned magnitudes on the 64-bit target. Truncated subtraction
  is Zig -|. Addition with saturation is explicit even on overflowing inputs.
-/
import Std
namespace Admission

def top : Nat := 18446744073709551615
def sat (a b : Nat) := min top (a + b)

theorem sat_test {a b cap : Nat} (h : cap < top) :
    sat a b ≤ cap ↔ a + b ≤ cap := by unfold sat; omega

-- src/request_admission.zig:203-227 vs slot_admission.zig:219-220.
def ingress (prompt : Fin (2^64)) (budget : Fin (2^32)) (cap : Nat) :=
  cap = 0 ∨ prompt.val + budget.val ≤ cap

theorem ingress_matches (p : Fin (2^64)) (b : Fin (2^32)) (cap : Nat)
    (safe : p.val + b.val ≤ top) :
    ingress p b cap ↔ cap = 0 ∨ sat p.val b.val ≤ cap := by
  unfold ingress sat
  omega

-- src/group_sched.zig:341-347, kv_cache.zig:668-670, prefill_plan.zig:424-426.
def requestEnd (seq budget ctx past : Nat) :=
  sat (sat seq (if ctx > seq then min budget (ctx - seq) else min budget 1)) past

theorem cooler_end (seq budget past : Nat) (safe : seq + budget ≤ top) :
    requestEnd seq budget (sat seq budget) past = sat (seq + budget) past := by
  unfold requestEnd sat
  split <;> omega

theorem logical_not_physical :
    sat 99 1 = 100 ∧ requestEnd 99 1 100 2 = 102 := by decide

-- src/sched_policy.zig:388-469,488-510. Inputs after model lookup, including
-- own credit excluding this ID from the sum of distinct earlier IDs (323-340).
inductive Verdict where | refuse | wait | reclaim | admit deriving DecidableEq
structure Gate where
  blocked : Bool := false
  conflict : Bool := false
  live : Nat := 0
  tick : Nat := 0
  limit : Nat := 0
  outCount : Nat := 0
  retained : Nat := 0
  own : Nat := 0
  otherOwn : Nat := 0

def residual (g : Gate) := g.retained - g.own - g.otherOwn
def verdict (g : Gate) (cap base booked ask : Nat) :=
  if cap > 0 ∧ ask > cap then Verdict.refuse
  else if g.blocked || g.conflict then .wait
  else if g.limit > 0 ∧ min 4294967295 (g.live + g.tick) ≥ g.limit then .wait
  else if cap > 0 ∧ sat (sat base booked) ask > cap then .wait
  else if cap > 0 ∧ residual g > 0 ∧ sat (sat (sat base booked) ask) (residual g) > cap
    then .reclaim
  else if g.outCount ≥ 16 then .wait else .admit

theorem oversized_first (g : Gate) (cap base booked ask : Nat)
    (on : 0 < cap) (big : cap < ask) : verdict g cap base booked ask = .refuse := by
  simp [verdict, on, big]

theorem admitted_bounds {g : Gate} {cap base booked ask : Nat}
    (on : 0 < cap) (finite : cap < top)
    (h : verdict g cap base booked ask = .admit) :
    base + booked + ask + residual g ≤ cap ∧ g.outCount < 16 ∧
    (g.limit ≤ 4294967295 → g.limit = 0 ∨ g.live + g.tick < g.limit) := by
  unfold verdict sat at h
  repeat' first | split at h | contradiction
  omega

theorem blocked_exclusive (g : Gate) (cap base booked ask : Nat)
    (conflict : g.conflict = true) :
    verdict g cap base booked ask ≠ .admit := by
  simp [verdict, conflict]
  split <;> decide

-- src/slot_admission.zig:480-522,583-608. Project onto successful candidates
-- of one model. The memory mask can subsequently remove any subset.
inductive Book (cap base : Nat) : Nat → List Nat → Prop where
  | start : Book cap base 0 []
  | add {booked asks ask} (g : Gate) : Book cap base booked asks →
      verdict g cap base booked ask = .admit →
      Book cap base (sat booked ask) (ask :: asks)

theorem booked_exact {cap base booked : Nat} {asks : List Nat}
    (on : 0 < cap) (finite : cap < top) (init : base ≤ cap)
    (b : Book cap base booked asks) : booked = asks.sum ∧ base + asks.sum ≤ cap := by
  induction b with
  | start => simp [init]
  | add g _ ok ih =>
    have h := (admitted_bounds on finite ok).1
    simp only [List.sum_cons, sat]
    omega

theorem after_mask {cap base booked : Nat} {asks : List Nat}
    (on : 0 < cap) (finite : cap < top) (init : base ≤ cap)
    (b : Book cap base booked asks) {kept : List Nat} (mask : kept.Sublist asks) :
    base + kept.sum ≤ cap := by
  have h := (booked_exact on finite init b).2
  suffices kept.sum ≤ asks.sum by omega
  clear h b
  induction mask with
  | slnil => exact Nat.le_refl _
  | cons _ _ ih => rw [List.sum_cons]; omega
  | cons_cons _ _ ih => simp only [List.sum_cons]; omega

theorem credit_fusion (g : Gate) : residual g = g.retained - (g.own + g.otherOwn) := by
  unfold residual
  omega

-- Unlike ordinary addition, this fused credit cannot overflow in Zig.
theorem credit_saturated (g : Gate) (bound : g.retained ≤ top) :
    residual g = g.retained - sat g.own g.otherOwn := by
  unfold residual sat
  omega

theorem reclaim_needed {g : Gate} {cap base booked ask : Nat}
    (h : verdict g cap base booked ask = .reclaim) :
    sat (sat base booked) ask ≤ cap ∧ cap < sat (sat (sat base booked) ask) (residual g) := by
  unfold verdict at h
  repeat' first | split at h | contradiction
  all_goals omega

theorem reclaim_stall :
    verdict {retained := 5} 10 0 0 6 = .reclaim ∧
    verdict {retained := 5, blocked := true} 10 0 0 1 = .wait ∧
    verdict {retained := 4} 10 0 0 6 = .admit := by decide

-- src/slot_admission.zig:533-573. Zero freed leaves the same decision.
def retryRetained (retained freed : Nat) := retained - freed

theorem eviction_progress (r freed : Nat) (positive : freed > 0) (need : r > 0) :
    retryRetained r freed < r := by unfold retryRetained; omega

theorem max_cap_saturation :
    verdict {} top top 0 1 = .admit ∧ top < top + 1 := by decide

-- src/slot_admission.zig:413,480,491,586,646-670 and sched_policy.zig:13,406-408.
theorem scratch_bounds (pending : Nat) :
    min pending 64 ≤ 2 * 64 ∧ min (min pending 64) 16 ≤ 64 := by omega

def conflict (exclusiveModels : List Nat) (model : Nat) :=
  (exclusiveModels.take 64).contains model

theorem exclusive_covered (xs : List Nat) (size : xs.length ≤ 64) (m : Nat) :
    conflict xs m = true ↔ m ∈ xs := by
  simp [conflict, List.take_of_length_le size]

theorem exclusive_truncation :
    let xs := List.range 65
    64 ∈ xs ∧ verdict {conflict := conflict xs 64} 100 10 0 10 = .admit := by decide

-- src/slot_admission.zig:772-815,867-892,931-976. One ledger domain.
structure Domain where
  blocked : Bool := false
  live : Bool := false
  prior : Bool := false
  outstanding : Nat := 0
  promised : Nat := 0

def accepts (d : Domain) (bill : Option (Nat × Nat)) : Bool :=
  !d.blocked && match bill with
    | none => true
    | some (need, avail) => !(d.live || d.prior) ||
        decide (sat need (sat d.outstanding d.promised) ≤ avail)

theorem company_fit {d : Domain} {need avail : Nat}
    (finite : avail < top) (company : d.live || d.prior)
    (ok : accepts d (some (need, avail)) = true) :
    need + d.outstanding + d.promised ≤ avail := by
  simp [accepts, company, sat] at ok
  have h := of_decide_eq_true ok.2
  omega

-- Fold the non-null bills of a domain in order, stopping at its first hold.
-- src/slot_admission.zig:784-815. Stable outstanding and available snapshots.
inductive Bills (out avail : Nat) (live : Bool) : List Nat → Prop where
  | empty : Bills out avail live []
  | add {ns need} : Bills out avail live ns →
      accepts {live := live, prior := !ns.isEmpty, outstanding := out,
               promised := min top ns.sum} (some (need, avail)) = true →
      Bills out avail live (need :: ns)

theorem domain_total {out avail : Nat} {live : Bool} {ns : List Nat}
    (finite : avail < top) (init : out ≤ avail)
    (solo : live = false → ∀ n, ns = [n] → out + n ≤ avail)
    (b : Bills out avail live ns) : out + ns.sum ≤ avail := by
  cases b with
  | empty => simpa using init
  | @add prev need _ ok =>
    cases prev with
    | nil =>
      cases live with
      | false => simpa using solo rfl need rfl
      | true =>
        have h := company_fit finite (d := {live := true, outstanding := out}) rfl ok
        change need + out + 0 ≤ avail at h
        simp only [List.sum_cons, List.sum_nil]
        omega
    | cons m ms =>
      have h := company_fit finite (d := {live := live, prior := true, outstanding := out, promised := min top (m :: ms).sum}) (by simp) ok
      simp only [List.sum_cons] at *
      omega

theorem domain_fifo (d : Domain) (bill : Option (Nat × Nat)) :
    accepts {d with blocked := true} bill = false := by simp [accepts]

theorem first_bill_exception :
    accepts {} (some (11,10)) = true ∧ accepts {live := true} (some (11,10)) = false := by
  decide

theorem outstanding_exact (commit resident : Nat) :
    resident + (commit - resident) = max resident commit := by omega

-- src/byte_budget.zig:7-33. Wire bytes, not a KV allocator. Mutates on error.
inductive Result where | ok | tooLarge | framing deriving DecidableEq
def take (cap p i dp di : Nat) :=
  if sat p dp > cap then Result.tooLarge else if sat i di > 8192 then .framing else .ok

theorem wire_exact (cap p i dp di : Nat) (finite : cap < top) :
    take cap p i dp di = .ok ↔ p + dp ≤ cap ∧ i + di ≤ 8192 := by
  unfold take sat top
  unfold top at finite
  split <;> simp <;> omega

-- Non-saturating comparison equivalent even when p+dp exceeds usize.
theorem wire_shortcut (cap p i dp di : Nat) (finite : cap < top)
    (hp : p ≤ cap) (hi : i ≤ 8192) :
    take cap p i dp di = .ok ↔ dp ≤ cap - p ∧ di ≤ 8192 - i := by
  rw [wire_exact _ _ _ _ _ finite]
  omega

theorem wire_overflow : take top top 8192 1 0 = .ok := by decide

theorem wire_priority : take 8 8 8192 1 1 = .tooLarge := by decide
end Admission
