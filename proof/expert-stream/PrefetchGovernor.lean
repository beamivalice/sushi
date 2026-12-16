/-
  PrefetchGovernor — sushi 59d2d65db. Paths relative to src.
  Successful atomic transitions, per-worker counters and host-side dispatch gates.
-/
import Std
namespace PrefetchGovernor

-- ssd_io_governor.zig:16-23,47-69. P0 is observed before the CAS loop.
def acquire (sample cur cap : BitVec 32) :=
  if sample > 0 ∨ cur ≥ cap then none else some (cur + 1)

theorem acquire_bound {sample cur cap next : BitVec 32}
    (ok : acquire sample cur cap = some next) :
    sample = 0 ∧ cur < next ∧ next ≤ cap ∧ next - 1 = cur := by
  unfold acquire at ok
  split at ok
  · contradiction
  · cases ok
    bv_decide

theorem limit_attainable : acquire 0 1 2 = some 2 ∧ acquire 0 2 2 = none := by decide

theorem release_bound (n cap : BitVec 32) (live : n > 0) (bound : n ≤ cap) :
    n-1 < cap := by bv_decide

theorem stale_sample : acquire 0 0 1 = some 1 ∧ acquire 1 0 1 = none := by decide

def window (refs : BitVec 32) (requested : Nat) :=
  if refs ≠ 0 then min requested (512*1024) else requested

-- expert_io.zig:230-235,252-255. Largest checked file length in plan.
def effective (refs : BitVec 32) (requested largest : Nat) :=
  let eff := window refs requested
  if eff ≥ requested then requested else max eff (min requested largest)

theorem effective_fused (refs : BitVec 32) (m largest : Nat) :
    effective refs m largest = min m (max (window refs m) largest) := by
  simp only [effective]
  split <;> omega

theorem effective_bound (refs : BitVec 32) (m largest : Nat) :
    effective refs m largest ≤ m := by rw [effective_fused]; omega

theorem small_spans {refs : BitVec 32} (active : refs ≠ 0) (m l : Nat) (h : l ≤ 524288) :
    effective refs m l ≤ 524288 := by
  rw [effective_fused]
  simp only [window, ite_eq_left active]
  omega

theorem large_span_exception :
    window 1 16777216 = 524288 ∧ effective 1 16777216 1048576 = 1048576 := by decide

-- expert_io.zig:145-170. Project away file, adjacency and layout tests,
-- which only shorten a job. The first span passes the explicit size guard.
inductive Job (cap : Nat) : Nat → Prop where
  | first {n} : 0 < n → n ≤ cap → Job cap n
  | append {n k} : Job cap n → 0 < k → k ≤ cap - n → Job cap (n+k)

theorem job_bound {m n : Nat} (ok : Job m n) : 0 < n ∧ n ≤ m := by
  induction ok <;> omega

-- expert_io.zig:495-518,827-854,870-893. One worker runs one job at a time.
-- Counts relative to plan.bounds[i]. Cancellation may stop the trace early.
inductive Worker (q : Nat) : Nat → Nat → Nat → Prop where
  | init : Worker q 0 0 0
  | push {p t c} : Worker q p t c → p-t < q → Worker q (p+1) t c
  | take {p t c} : Worker q p t c → t < p → t = c → Worker q p (t+1) c
  | complete {p t c} : Worker q p t c → c < t → Worker q p t (c+1)

theorem worker_invariant {q p t c : Nat} (w : Worker q p t c) :
    c ≤ t ∧ t ≤ p ∧ t ≤ c+1 ∧ p-t ≤ q ∧ p-c ≤ q+1 := by
  induction w <;> omega

theorem default_depth_two : Worker 1 2 1 0 :=
  .push (.take (.push .init (by decide)) (by decide) rfl) (by decide)

theorem payload_sum {m : Nat} (xs : List Nat) (ok : ∀ x ∈ xs, Job m x) :
    xs.sum ≤ xs.length * m := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have := (job_bound (ok x (by simp))).2
    have hs := ih (by grind)
    rw [List.sum_cons, List.length_cons, Nat.succ_mul]
    omega

theorem outstanding_bytes {q p t c m : Nat} (w : Worker q p t c)
    (xs : List Nat) (size : xs.length = p-c) (ok : ∀ x ∈ xs, Job m x) :
    xs.sum ≤ (q+1)*m := by
  have h := payload_sum xs ok
  rw [size] at h
  exact Nat.le_trans h (Nat.mul_le_mul_right m (worker_invariant w).2.2.2.2)

-- expert_io.zig:530-575. Project the all-worker checks onto any worker.
-- Successful uncancelled submission pushes through end. Cancellation allows
-- unpushed work but join then tests incomplete against end.
def joined (p t c stop : Nat) (cancel skipped failure : Bool) :=
  c ≥ (if cancel then t else p) ∧ failure = false ∧ skipped = false ∧
    ¬ (cancel = true ∧ c < stop)

theorem join_complete {q p t c stop : Nat} {cancel skipped failure : Bool}
    (w : Worker q p t c) (range : p ≤ stop) (submitted : cancel = false → p = stop)
    (ok : joined p t c stop cancel skipped failure) : c = stop := by
  have := worker_invariant w
  cases cancel <;> simp [joined] at * <;> omega

-- expert_stream/prefetch_ctl.zig:283-286,326-333, prefetch.zig:291-293,
-- prefetch_plan.zig:5. Copy into 192-element arrays.
theorem candidate_capacity {rows n : Nat} (r : rows ≤ 16) (k : n ≤ 12) :
    rows*n ≤ 192 := Nat.mul_le_mul r k

-- prefetch_plan.zig:28-37,64-79. Exact integral grant subcase only.
def refill (old grant : Nat) := min old grant + grant

theorem carry_bound (old grant : Nat) : grant ≤ refill old grant ∧ refill old grant ≤ 2*grant := by
  unfold refill
  omega

-- Exact integer debit when both balances cover the full price. In this
-- subcase the tolerance test also passes. No claim about general f64 rounding.
def debit (credit slice bytes : Nat) := (credit-bytes, slice-bytes)

-- prefetch.zig:1010-1029,1056-1086. Two 16 MiB experts, zero reserved.
theorem trimmed_charge :
    debit 33554432 33554432 16777216 = (16777216,16777216) ∧
    debit 16777216 16777216 16777216 = (0,0) ∧
    16777216 ≤ 24*1024*1024 ∧ 2*16777216 > 24*1024*1024 := by decide

-- expert_stream/prefetch.zig:1100-1142,1216-1283. One admitted miss.
-- runOK includes successful submit and join. validLayer includes the
-- active/grouped/size checks. copied means the component loop completed.
structure Attempt where
  runOK : Bool
  quit : Bool
  gen : BitVec 32
  current : BitVec 32
  validLayer : Bool
  borrowed : Bool
  held : Bool
  copied : Bool
  retired : Bool

inductive Result where
  | drop | park | ready
  deriving DecidableEq

def direct (a : Attempt) : Result :=
  if !a.runOK || a.quit || a.gen != a.current || !a.validLayer || a.borrowed then .drop
  else if a.held then .park
  else if a.copied && a.retired then .ready else .drop

theorem ready_gate (a : Attempt) (h : direct a = .ready) :
    a.runOK = true ∧ a.gen = a.current ∧ a.borrowed = false ∧ a.held = false ∧
    a.copied = true ∧ a.retired = true := by
  simp [direct] at h
  grind

theorem generation_cancel (a : Attempt) (bumped : a.current = a.gen + 1) :
    direct a = .drop := by
  have ne : a.gen ≠ a.current := by bv_decide
  simp [direct, ne]

-- decode_overlap.zig:136-188. Option is the raw >= 0 AND ready lookup.
-- Fallback is the first hit from the same scan. Miss positions get redone.
def hitPass (lookup : Nat → Option Nat) (fallback e : Nat) :=
  (lookup e).getD fallback

theorem hit_pass_ready (lookup : Nat → Option Nat) {first fallback : Nat}
    (hit : lookup first = some fallback) (e : Nat) :
    ∃ k, lookup k = some (hitPass lookup fallback e) := by
  unfold hitPass
  cases h : lookup e with
  | none => exact ⟨first, hit⟩
  | some s => exact ⟨e, h⟩

-- prefetch.zig:124-153,167-184, decode_overlap.zig:294-346,
-- dsv41/dsv41_stream.zig:849-880. Return only on successful finish.
def finish (done err kept unionLease copied cacheLease alloc : Bool) :=
  if !done then false else if err then false
  else kept && unionLease && copied && cacheLease && alloc

theorem redo_requires_completion {d e k u c l a : Bool} (h : finish d e k u c l a = true) :
    d = true ∧ e = false ∧ u = true ∧ c = true ∧ l = true := by
  simp [finish] at h
  grind

-- spec.zig:134-144 and cache.zig:691-693, after range checks.
def confirmed (raw : Option Nat) (ready : Nat → Bool) (base : Nat) (map : Option Nat) :=
  match raw with
  | none => false
  | some i => ready i && map == some (base+i)

theorem spec_ready {raw ready base map} (ok : confirmed raw ready base map = true) :
    ∃ i, raw = some i ∧ ready i = true ∧ map = some (base+i) := by
  cases raw <;> simp_all [confirmed]

-- prepare.zig:841-850,863-884. The callback may precede stageEnd.
def callback (scales emptyGroup groupOK : Bool) := scales && (emptyGroup || groupOK)

theorem callback_gate {s empty g : Bool} (h : callback s empty g = true) :
    s = true ∧ (empty = false → g = true) := by
  simp [callback] at h
  grind

-- prepare.zig:888-909: for an existing live staged route the old done
-- counter is overwritten. The caller supplies stage ordering.
def stageEnd (_done groups : Nat) (ended publicationOK : Bool) :=
  if ended then none else some (groups+1, publicationOK)

theorem premature_end : stageEnd 0 1 false true = some (2,true) ∧
    callback false false false = false := by decide

-- prefetch.zig:27,489-494 and expert_io.zig:298-304. Per-plan
-- payload, excluding padding and unrelated pools.
theorem prefetch_pool_bound {m : Nat} (loads : List Nat) (workers : loads.length ≤ 4)
    (valid : ∀ x ∈ loads, ∃ p t c, Worker 1 p t c ∧ x = p-c) :
    loads.sum ≤ 8 ∧ loads.sum * m ≤ 8*m := by
  have aux : loads.sum ≤ loads.length * 2 := by
    clear workers
    induction loads with
    | nil => simp
    | cons x xs ih =>
      obtain ⟨p,t,c,w,rfl⟩ := valid x (by simp)
      have := worker_invariant w
      have hs := ih (by grind)
      simp only [List.sum_cons, List.length_cons]
      omega
  have h : loads.sum ≤ 8 := by omega
  exact ⟨h, Nat.mul_le_mul_right m h⟩

theorem ready_implies_joined_worker {q p t c stop : Nat} {cancel skip fail : Bool}
    (a : Attempt) (published : direct a = .ready) (w : Worker q p t c)
    (range : p ≤ stop)
    (run : a.runOK = true → (cancel = false → p = stop) ∧ joined p t c stop cancel skip fail) :
    c = stop := by
  obtain ⟨sub,ok⟩ := run (ready_gate a published).1
  exact join_complete w range sub ok

end PrefetchGovernor
