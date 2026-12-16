import Std

/- Successful path, one submitting thread. Times are logical event positions.
A wait returning successfully observes completion. Resources denote independent
allocations. The allocator, BLAS, and queue contracts are external premises. -/
namespace TwoLaneSchedule
abbrev Lane := Fin 2
def lane (i : Nat) : Lane := ⟨i%2, by omega⟩

theorem alternating (i : Nat) : lane i ≠ lane (i+1) := by
  intro h
  have he := congrArg Fin.val h
  simp [lane] at he
  omega

theorem period (i : Nat) : lane (i+2) = lane i := by
  apply Fin.ext
  simp [lane]

def lo (l : Lane) (n : Nat) := l.val*n/2
def hi (l : Lane) (n : Nat) := (l.val+1)*n/2

theorem splitExact (n : Nat) :
    lo 0 n = 0 ∧ hi 0 n = lo 1 n ∧ hi 1 n = n := by
  simp [lo, hi]

theorem statesDisjoint (i n : Nat) (h : i < hi 0 n) : i < lo 1 n := by
  rw [← (splitExact n).2.1]
  exact h

structure Job where
  fill : Nat
  submit : Nat
  wavaDone : Nat
  waitMain : Nat
  tailDone : Nat  -- equal to waitMain for an empty tail
  unpack : Nat
  drained : Nat
  order : fill < submit ∧ submit ≤ wavaDone ∧ wavaDone ≤ waitMain ∧
    waitMain ≤ tailDone ∧ tailDone < unpack ∧ unpack ≤ drained

structure Trace where
  job : Nat → Job
  -- Batch.advance consumes a search, joins Unpack.run and relaunches its lane.
  relaunch : ∀ i, (job i).drained < (job (i+2)).fill

theorem completeBeforeRead (j : Job) :
    j.wavaDone < j.unpack ∧ j.tailDone < j.unpack := by
  have := j.order
  omega

def active (j : Job) (t : Nat) := j.submit ≤ t ∧ t ≤ j.tailDone

theorem cpuOutside (j : Job) (t : Nat) (h : active j t) :
    j.fill < t ∧ t < j.unpack := by
  have := j.order
  unfold active at h
  omega

theorem later (s : Trace) (i k : Nat) :
    (s.job i).drained < (s.job (i+2*(k+1))).fill := by
  induction k with
  | zero => exact s.relaunch i
  | succ k ih =>
    rw [Nat.mul_succ 2 (k+1), ← Nat.add_assoc]
    have := s.relaunch (i+2*(k+1))
    have ho := (s.job (i+2*(k+1))).order
    omega

theorem sameLaneReuse (s : Trace) {i j : Nat} (h : i < j) (e : lane i = lane j) :
    (s.job i).drained < (s.job j).fill := by
  have he := congrArg Fin.val e
  simp [lane] at he
  obtain ⟨k,hk⟩ : ∃ k, j = i+2*(k+1) := ⟨j/2-i/2-1, by omega⟩
  rw [hk]
  exact later s i k

theorem noConcurrentReuse (s : Trace) {i j t : Nat} (h : i < j)
    (a : active (s.job i) t) (b : active (s.job j) t) : lane i ≠ lane j := by
  intro e
  have := sameLaneReuse s h e
  have ho := (s.job i).order
  have ha := cpuOutside _ _ a
  have hb := cpuOutside _ _ b
  omega

theorem noCpuGpu (s : Trace) {i j t : Nat} (e : lane i = lane j)
    (a : active (s.job i) t) : t ≠ (s.job j).fill ∧ t ≠ (s.job j).unpack := by
  have ht := cpuOutside _ _ a
  have hi := (s.job i).order
  have hj := (s.job j).order
  rcases Nat.lt_trichotomy i j with h|h|h
  · have := sameLaneReuse s h e
    omega
  · subst j
    omega
  · have := sameLaneReuse s h e.symm
    omega

inductive Buffer where
  | input | q | idx | edges | costs | metadata | args
inductive Resource where
  | ring (l : Lane) (b : Buffer)
  | table | capture | gram (slot : Nat) | feedback (l : Lane)

def gpu (l : Lane) (r : Resource) (write : Bool) : Prop :=
  (∃ b, r = .ring l b ∧ (write = true → b ≠ .input)) ∨
  (r = .table ∧ write = false)

theorem sharedReadOnly {a b : Lane} {r : Resource} {x y : Bool} (d : a ≠ b)
    (p : gpu a r x) (q : gpu b r y) : r = .table ∧ x = false ∧ y = false := by
  unfold gpu at *
  grind

theorem noGpuGpu (s : Trace) {i j t : Nat} {r : Resource} {x y : Bool}
    (h : i < j) (a : active (s.job i) t) (b : active (s.job j) t)
    (p : gpu (lane i) r x) (q : gpu (lane j) r y) :
    x = false ∧ y = false :=
  (sharedReadOnly (noConcurrentReuse s h a b) p q).2

theorem backgroundSeparate {l : Lane} {r : Resource} {w : Bool} (h : gpu l r w)
    (slot : Nat) (other : Lane) :
    r ≠ .capture ∧ r ≠ .gram slot ∧ r ≠ .feedback other := by
  unfold gpu at h
  grind

-- Dispatch-stage barrier waits for prior dispatches on this queue only.
structure QueueEdge where
  priorEnd : Nat
  barrier : Nat
  nextStart : Nat
  afterQueue : priorEnd ≤ barrier
  beforeDispatch : barrier < nextStart

theorem queueOrdered (e : QueueEdge) : e.priorEnd < e.nextStart :=
  Nat.lt_of_le_of_lt e.afterQueue e.beforeDispatch

theorem dispatchChain {w p f : Nat} (producerPrep : w < p) (prepIndirect : p < f) :
    w < f := Nat.lt_trans producerPrep prepIndirect

structure Prep where
  start : Nat
  gramsDone : Nat
  prepared : Nat
  joined : Nat
  consume : Nat
  order : start ≤ gramsDone ∧ gramsDone ≤ prepared ∧ prepared ≤ joined ∧ joined < consume

theorem orderedPrep (a b : Prep) (chain : a.prepared ≤ b.start) :
    a.gramsDone ≤ b.start ∧ b.gramsDone < b.consume := by
  have := a.order
  have hb := b.order
  omega

def setMode (m : Nat → Nat) (worker mode : Nat) :=
  fun i => if i = worker then mode else m i

theorem blasLocal (m : Nat → Nat) {i j : Nat} (h : i ≠ j) :
    setMode m j 1 i = m i := by simp [setMode,h]

theorem blasRestore (m : Nat → Nat) (i : Nat) :
    setMode (setMode m i 1) i (m i) = m := by
  funext k
  by_cases h : k = i <;> simp [setMode,h]

-- Monotonic fetchAdd ranks up to the first exhausted ticket, with no wrap.
def tickets (n : Nat) := List.range n

theorem poolCoverage (n t : Nat) : t ∈ tickets n ↔ t < n := List.mem_range
theorem poolUnique (n : Nat) : (tickets n).Nodup := List.nodup_range

def proj (down : Bool) (t : Nat) := if down then 2 else t%2
def expert (down : Bool) (base t : Nat) := base + if down then t else t/2
def jobs (down : Bool) (n : Nat) := if down then n else 2*n

theorem ownerUnique (down : Bool) (base i j : Nat) (p : proj down i = proj down j)
    (e : expert down base i = expert down base j) : i = j := by
  cases down <;> simp [proj,expert] at * <;> omega

theorem ownerBound {down : Bool} {n t : Nat} (base : Nat) (h : t < jobs down n) :
    base ≤ expert down base t ∧ expert down base t < base+n := by
  cases down <;> simp [jobs,expert] at * <;> omega

theorem coverExpert {down : Bool} {n k p : Nat} (base : Nat) (h : k < n)
    (hp : if down then p = 2 else p < 2) :
    ∃ t, t < jobs down n ∧ proj down t = p ∧ expert down base t = base+k := by
  refine ⟨if down then k else 2*k+p, ?_⟩
  cases down <;> simp [jobs,expert,proj] at * <;> omega

def inside (e width byte : Nat) := e*width ≤ byte ∧ byte < (e+1)*width

theorem slicesDisjoint {i j w b : Nat} (h : i < j) (p : inside i w b) :
    ¬ inside j w b := by
  have : (i+1)*w ≤ j*w := Nat.mul_le_mul_right w h
  unfold inside at *
  omega

theorem gramDisjoint {i j dim b : Nat} (h : i < j) (p : inside i (dim*dim*4) b) :
    ¬ inside j (dim*dim*4) b := slicesDisjoint h p

inductive Field where
  | trellis | suh | svh
structure Shape where
  input : Nat
  output : Nat
  rate : Nat

def tiles (s : Shape) := (s.input/16)*(s.output/16)*s.rate
def width (s : Shape) : Field → Nat
  | .trellis => 2*tiles s
  | .suh => 2*s.input
  | .svh => 2*s.output

-- (projection, field) identifies a distinct allocation in Banks.init.
def writes (s : Shape) (d : Bool) (base t p : Nat) (f : Field) (b : Nat) :=
  proj d t = p ∧ inside (expert d base t) (width s f) b

theorem noPackAlias {s : Shape} {d : Bool} {base i j p b : Nat} {f : Field}
    (a : writes s d base i p f b) (z : writes s d base j p f b) : i = j := by
  apply ownerUnique d base i j (a.1.trans z.1.symm)
  rcases Nat.lt_trichotomy (expert d base i) (expert d base j) with h|h|h
  · exact False.elim (slicesDisjoint h a.2 z.2)
  · exact h
  · exact False.elim (slicesDisjoint h z.2 a.2)

theorem packBound {s : Shape} {d : Bool} {base n t p b : Nat} {f : Field}
    (h : t < jobs d n) (a : writes s d base t p f b) :
    b < (base+n)*width s f :=
  Nat.lt_of_lt_of_le a.2.2 (Nat.mul_le_mul_right _ (ownerBound base h).2)

def copied (s : Shape) (ts : List Nat) :=
  (ts.map fun _ => width s .trellis + width s .suh + width s .svh).sum

theorem byteConservation (s : Shape) (ts : List Nat) :
    copied s ts = ts.length * (2*(tiles s+s.input+s.output)) := by
  induction ts with
  | nil => simp [copied]
  | cons a ts ih =>
    unfold copied at *
    rw [List.map_cons,List.sum_cons,ih,List.length_cons,Nat.add_mul ts.length 1, Nat.one_mul]
    simp only [width]
    omega

theorem totalBytes (s : Shape) (d : Bool) (n : Nat) :
    copied s (tickets (jobs d n)) = jobs d n * (2*(tiles s+s.input+s.output)) := by
  simp [byteConservation,tickets]

-- n=32 fallback, 4096 states, 256 threads. Step 7 packs 4 half4s
-- per thread. Re-centering at step 8 stripes half4s across threads.
def producer (e4 : Nat) := e4 / ((4096/256)/4)
def recenter (e4 : Nat) := e4 % 256
def deviceOrdered (e4 : Nat) (pinsDevice finalStep : Bool) :=
  producer e4 = recenter e4 ∨ pinsDevice = true ∨ finalStep = true

theorem missingDeviceEdge :
    producer 128 = 32 ∧ recenter 128 = 128 ∧
    4*4096+4 ≤ (32768 : Nat) ∧ ¬ deviceOrdered 128 false false := by
  unfold deviceOrdered
  decide

-- In a model with unordered device stores, a delayed earlier store
-- can become visible last. Example half costs before/after subtracting 2.
def visible (old centered : Nat) (ordered delayed : Bool) :=
  if delayed && !ordered then old else centered

theorem staleRow :
    visible 5 (5-2) false true = 5 ∧
    (∀ delayed, visible 5 (5-2) true delayed = 3) := by decide

-- Every worker finishes before Pool.run returns. Model slot reuse and
-- target decode by their earliest allowed access after that return.
structure Collect (n : Nat) where
  batchDone : Nat
  copyStart : Fin n → Nat
  copyEnd : Fin n → Nat
  returned : Nat
  releaseOrDecode : Nat
  launch : ∀ t, batchDone < copyStart t
  progress : ∀ t, copyStart t ≤ copyEnd t
  join : ∀ t, copyEnd t ≤ returned
  next : returned < releaseOrDecode

theorem copyLifetime {n : Nat} (c : Collect n) (t : Fin n) :
    c.batchDone < c.copyEnd t ∧ c.copyEnd t < c.releaseOrDecode :=
  ⟨Nat.lt_of_lt_of_le (c.launch t) (c.progress t),
   Nat.lt_of_le_of_lt (c.join t) c.next⟩

theorem resetAfterTail (s : Trace) (i : Nat) :
    (s.job i).tailDone < (s.job (i+2)).fill := by
  have := s.relaunch i
  have ho := (s.job i).order
  omega

end TwoLaneSchedule
