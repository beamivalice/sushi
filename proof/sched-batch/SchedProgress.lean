/-
  SchedProgress — 59d2d65db. Successful forward arithmetic on the domain
  where Zig usize intermediates and c_int shape casts are representable.
  Logical units split fused finish and batch calls into individual services.
-/
import Std
namespace SchedProgress

-- src/prefill_plan.zig:343,362-365, prefill_job.zig:619-626.
def backoff (want restored : Bool) (len back : Nat) :=
  if !want then 0 else if len ≤ back then (if restored then len else 0) else back

theorem backoff_bound (w r : Bool) (l b : Nat) : backoff w r l b ≤ l := by
  unfold backoff
  repeat' split
  all_goals omega

-- src/prefill_job.zig:65-67,881-892. Zero cap means no additional clamp.
def width (cur cap : Nat) := if cap > 0 then min cur cap else cur

theorem width_positive (cur cap : Nat) (h : cur > 0) : 0 < width cur cap := by
  unfold width; split <;> omega

-- src/prefill_plan.zig:199-251. Zero grid also represents disabled checkpoints.
def tailLimit (w : Nat) (adaptive : Bool) :=
  if adaptive then min 512 (max (w / 8) 1) else 512

def boundary (p grid off : Nat) := ((p + off) / grid + 1) * grid

theorem boundary_strict (p g o : Nat) (hg : 0 < g) : p + o < boundary p g o := by
  exact (Nat.div_lt_iff_lt_mul hg).mp (Nat.lt_succ_self _)

def nextEnd (p stop w grid off : Nat) (adaptive : Bool) :=
  let e := min (p + w) stop
  let b := boundary p grid off
  if grid > 0 ∧ b > p + off ∧ b < e + off then b - off
  else if e < stop ∧ stop - e < tailLimit w adaptive then stop else e

theorem next_bounds {p stop w : Nat} (g o : Nat) (a : Bool)
    (hp : p < stop) (hw : 0 < w) :
    p < nextEnd p stop w g o a ∧ nextEnd p stop w g o a ≤ stop := by
  unfold nextEnd
  dsimp only
  split
  · omega
  · split <;> omega

-- src/glm5/glm5_generate.zig:49-54 via arch/prefix.zig:585-590,
-- glm5/arch.zig:185 and glm5/glm5_prefix.zig:71.
inductive Path where | packed | glm | fixed | ordinary
def planned (path : Path) (p stop w g o : Nat) (a : Bool) :=
  let e := nextEnd p stop w g o a
  match path with
  | .packed => stop
  | .glm => if g = 0 then e else min e (boundary p g o - o)
  | .fixed => min e (p + w)
  | .ordinary => e

theorem planned_bounds (path : Path) {p stop w : Nat} (g o : Nat) (a : Bool)
    (hp : p < stop) (hw : 0 < w) :
    p < planned path p stop w g o a ∧ planned path p stop w g o a ≤ stop := by
  have h := next_bounds g o a hp hw
  cases path <;> simp only [planned]
  · omega
  · by_cases z : g = 0
    · subst g; exact h
    · have := boundary_strict p g o (by omega)
      simp only [z, ↓reduceIte]; omega
  · omega
  · exact h

-- Fixed chunk optimization. Skip the tail test entirely after checkpoint handling.
theorem fixed_shortcut (p stop w g o : Nat) (a : Bool) :
    planned .fixed p stop w g o a =
      if g > 0 ∧ boundary p g o < min (p+w) stop + o
      then boundary p g o - o else min (p+w) stop := by
  have h := boundary_strict p g o
  simp only [planned, nextEnd]
  repeat' split
  all_goals omega

-- src/prefill_job.zig:893-899,1104, trellis/policy.zig:10.
def trim (p e w base : Nat) :=
  let r := (e-p) % base
  if w > base ∧ e-p > base ∧ r > 0 ∧ r ≤ 16 then p + (e-p) / base * base else e

theorem trim_bounds (p e w base : Nat) (hp : p < e) (hb : 0 < base) :
    p < trim p e w base ∧ trim p e w base ≤ e := by
  simp only [trim]
  split
  · have h := Nat.mod_add_div (e-p) base
    rw [Nat.mul_comm base] at h
    have := Nat.mod_lt (e-p) hb
    omega
  · omega

structure Plan where
  path : Path
  w : Nat
  base : Nat
  grid : Nat
  off : Nat
  adaptive : Bool
  positive : 0 < w
  nonzero : 0 < base

def advance (c : Plan) (p stop : Nat) :=
  trim p (planned c.path p stop c.w c.grid c.off c.adaptive) c.w c.base

theorem forward_progress (c : Plan) {p stop : Nat} (h : p < stop) :
    advance c p stop ≤ stop ∧ stop - advance c p stop < stop - p := by
  have a := planned_bounds c.path c.grid c.off c.adaptive h c.positive
  have b := trim_bounds _ _ c.w c.base a.1 c.nonzero
  unfold advance
  omega

theorem zero_width_stuck : nextEnd 0 512 0 0 0 false = 0 := by decide

theorem merge_over_step_cap : nextEnd 0 129 (width 256 128) 0 0 false = 129 := by decide

-- src/scheduler/inference_loop.zig:393-433 and sched_policy.zig:50-53,723-726.
-- Budget is the u64 result of decodeShareBudgetNs, not a real-number approximation.
def owed (ticks : Option Nat) (spent budget : Nat) : Bool :=
  match ticks with
  | none => false
  | some n => decide (n = 0 ∨ spent < budget)

def burst (unstarted : Bool) (tokens : Nat) (waitNs : Option Nat) :=
  unstarted && decide (tokens ≤ 2048) && match waitNs with
    | none => true
    | some ns => decide (ns < 150000000)

inductive Turn where | decode | prefill | idle deriving DecidableEq
def turn (anyPref cancelled hasDec pickedBurst debt ranDecode : Bool) :=
  if !anyPref then (if ranDecode then Turn.decode else .idle)
  else if !cancelled && hasDec && pickedBurst then .prefill
  else if !cancelled && debt && ranDecode then .decode else .prefill

theorem prefill_or_decode (c d b owedNow ran : Bool) :
    turn true c d b owedNow ran ≠ .idle := by
  simp only [turn, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  repeat' split
  all_goals decide

theorem first_tick_owed (spent budget : Nat) : owed (some 0) spent budget = true := by
  simp [owed]

theorem burst_cutoff (t : Nat) : burst true t (some 150000000) = false := by
  simp [burst]

-- src/scheduler/prefill_driver.zig:302-315,1335-1356 and prefill_job.zig:756-764.
def yieldFinish (enabled ran dec resident : Bool) (span : Nat) :=
  enabled && ran && dec && !(resident && decide (span ≤ 8))

theorem finish_no_second_yield (enabled dec resident : Bool) (span : Nat) :
    yieldFinish enabled false dec resident span = false := by simp [yieldFinish]

-- src/scheduler/prefill_driver.zig:329-360, inference_loop.zig:546-568.
-- Values are indices already selected by observe, e.g. oldest unstarted.
def priority (cancel restore started finish fresh : Option Nat) (whole : Bool) :=
  cancel <|> restore <|> (if whole then started else none) <|> finish <|> fresh

theorem fresh_beats_started (old newIdx : Nat) :
    priority none none (some old) none (some newIdx) false = some newIdx := by rfl

-- Project the long request across cycles with one fresh short request each.
-- Its passed counter ages but is consulted only if priority returns none.
def survivor (pos passed : Nat) : Nat → Nat × Nat
  | 0 => (pos, passed)
  | n+1 =>
    let s := survivor pos passed n
    if priority none none (some 0) none (some 1) false = some 1
    then (s.1, min 4294967295 (s.2+1)) else (s.1+1, 0)

theorem starvation_trace (pos n : Nat) :
    survivor pos 0 n = (pos, min 4294967295 n) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [survivor, ih, fresh_beats_started]
    simp only [↓reduceIte, Prod.mk.injEq, true_and]
    omega

-- Fixed cohort. src/prefill_job.zig:756-793, scheduler/inference_loop.zig:591-616,
-- generate.zig:947-949,1788-1794 and scheduler/queue_ops.zig:841-884.
-- One unused QSA retry reserves the cost of a complete cold prefix plus reset.
inductive Job where
  | pre (pos stop budget : Nat) (retry : Option Nat)
  | dec (left : Nat)

def credit : Option Nat → Nat
  | none => 0
  | some cold => cold + 1

def rank : Job → Nat
  | .pre p stop b retry => stop - p + 1 + b + 1 + credit retry
  | .dec b => b + 1

inductive Service : Job → Job → Prop where
  | chunk {p stop b retry} (c : Plan) : p < stop →
      Service (.pre p stop b retry) (.pre (advance c p stop) stop b retry)
  | retryCold {p stop b cold} :
      Service (.pre p stop b (some cold)) (.pre 0 cold b none)
  | finish {p stop b retry} : stop ≤ p → Service (.pre p stop b retry) (.dec b)
  | emit {b count} : 0 < count → count ≤ b → Service (.dec b) (.dec (b-count))

theorem service_lt {x y} (s : Service x y) : rank y < rank x := by
  cases s with
  | chunk c hp => have := forward_progress c hp; simp only [rank]; omega
  | retryCold => simp only [rank, credit]; omega
  | finish _ => simp only [rank]; omega
  | emit _ _ => simp only [rank]; omega

-- Scheduling may pick any index. Removal covers stop, cancellation or failure.
inductive UnitStep : List Job → List Job → Prop where
  | run {x y xs} : Service x y → UnitStep (x :: xs) (y :: xs)
  | exit {x xs} : UnitStep (x :: xs) xs
  | skip {x xs ys} : UnitStep xs ys → UnitStep (x :: xs) (x :: ys)

def work (xs : List Job) := (xs.map rank).sum

theorem work_lt {xs ys} (s : UnitStep xs ys) : work ys < work xs := by
  induction s with
  | run h => simpa [work] using service_lt h
  | @exit x xs => cases x <;> simp [work, rank] <;> omega
  | skip _ ih => simpa [work] using ih

theorem wellFounded : WellFounded (fun ys xs => UnitStep xs ys) :=
  Subrelation.wf (fun h => work_lt h) (measure work).wf

-- A successful path exists without using arbitrary failure to escape.
theorem enabled (c : Plan) (x : Job) (xs : List Job) :
    (∃ y, Service x y ∧ UnitStep (x :: xs) (y :: xs)) ∨
      (x = .dec 0 ∧ UnitStep (x :: xs) xs) := by
  suffices (∃ y, Service x y) ∨ x = .dec 0 by
    rcases this with ⟨y,h⟩ | h
    · exact .inl ⟨y,h,.run h⟩
    · exact .inr ⟨h,.exit⟩
  cases x with
  | pre p stop b r =>
    by_cases h : p < stop
    · exact .inl ⟨_,.chunk c h⟩
    · exact .inl ⟨_,.finish (by omega)⟩
  | dec b =>
    cases b with
    | zero => exact .inr rfl
    | succ n => exact .inl ⟨_,.emit (count := 1) (by decide) (by omega)⟩

inductive Run : Nat → List Job → List Job → Prop where
  | nil (xs) : Run 0 xs xs
  | cons {n xs ys zs} : UnitStep xs ys → Run n ys zs → Run (n+1) xs zs

theorem run_bound {n xs ys} (h : Run n xs ys) : n + work ys ≤ work xs := by
  induction h with
  | nil => simp
  | cons s _ ih => have := work_lt s; omega

theorem no_cycle {n xs} (h : Run n xs xs) : n = 0 := by
  have := run_bound h
  omega

theorem maximal_drained (c : Plan) {xs : List Job} (halt : ∀ ys, ¬ UnitStep xs ys) :
    xs = [] := by
  cases xs with
  | nil => rfl
  | cons x xs =>
    rcases enabled c x xs with ⟨_,_,s⟩ | ⟨_,s⟩ <;> exact False.elim (halt _ s)
-- Lift service to any selected index, including after a turn switch.
theorem lift_step (before : List Job) {xs ys} (s : UnitStep xs ys) :
    UnitStep (before ++ xs) (before ++ ys) := by
  induction before with
  | nil => exact s
  | cons _ _ ih => exact .skip ih

-- Project one ready prefill and one ready decoder, with arbitrary other jobs.
-- The successful decode flag is true here. A burst or fallback runs prefill.
theorem mixed_turn (c : Plan) (burstNow debt : Bool) (p stop budget : Nat)
    (retry : Option Nat) (left : Nat) (rest : List Job) :
    let x := Job.pre p stop budget retry
    let y := Job.dec (left+1)
    let xs := x :: y :: rest
    ∃ ys, UnitStep xs ys ∧ work ys < work xs ∧
      match turn true false true burstNow debt true with
      | .idle => False
      | .decode => ys = x :: .dec left :: rest
      | .prefill => ∃ z, Service x z ∧ ys = z :: y :: rest := by
  dsimp only
  generalize ht : turn true false true burstNow debt true = t
  cases t with
  | idle => exact False.elim (prefill_or_decode false true burstNow debt true ht)
  | decode =>
    have s : Service (.dec (left+1)) (.dec left) :=
      .emit (b := left+1) (count := 1) (by decide) (by omega)
    refine ⟨_, .skip (.run s), ?_, rfl⟩
    exact work_lt (.skip (.run s))
  | prefill =>
    rcases enabled c (.pre p stop budget retry) (.dec (left+1) :: rest) with
      ⟨z,h,s⟩ | ⟨bad,_⟩
    · exact ⟨_,s,work_lt s,z,h,rfl⟩
    · contradiction

-- src/scheduler/queue_ops.zig:848-874. Failed SSM group eviction removes
-- up to 32 matching decoding entries per scan, without reinsertion.
theorem eviction_decreases (matchesLeft : Nat) (h : matchesLeft > 0) :
    matchesLeft - min matchesLeft 32 < matchesLeft := by omega

-- src/scheduler/inference_loop.zig:667-706,757-761 and scheduler.zig:1117-1129.
-- One ready decoder, no prefill. append failure breaks the scan before in_pass.
def soloScan (ready appendOK : Bool) :=
  let ran := ready && appendOK
  let droppable := !ready
  (turn false false true false false ran, droppable)

theorem allocation_stall : soloScan true false = (.idle, false) := by decide

end SchedProgress
