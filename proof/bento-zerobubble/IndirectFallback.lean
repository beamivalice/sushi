import Std

/- One metadata epoch. The list is in atomic modification order, independent
of tile order. Each producer contributes at most once, including padding.
A successful dispatch barrier publishes both words of each reserved slot. -/
namespace IndirectFallback

abbrev modulus : Nat := 4294967296
def u32 (n : Nat) := n % modulus
structure Record where
  tile : Nat
  pin : Nat

def fetchAdd (n : Nat) := (u32 n, u32 (n+1))
def append (xs : List Record) (x : Record) := xs ++ [x]

theorem ticket (n : Nat) (h : n < modulus) : (fetchAdd n).1 = n :=
  Nat.mod_eq_of_lt h

theorem increment (n : Nat) (h : n+1 < modulus) : (fetchAdd n).2 = n+1 :=
  Nat.mod_eq_of_lt h

theorem reserve (xs : List Record) (x : Record) (h : xs.length+1 < modulus) :
    (append xs x)[(fetchAdd xs.length).1]? = some x ∧
    (fetchAdd xs.length).2 = (append xs x).length := by
  rw [ticket _ (by omega), increment _ h]
  simp [append]

theorem preserve (xs : List Record) (x : Record) (i : Nat) (h : i < xs.length) :
    (append xs x)[i]? = xs[i]? := List.getElem?_append_left h

theorem distinctTickets {i j : Nat} (h : i < j) (b : j < modulus) :
    (fetchAdd i).1 < (fetchAdd j).1 := by
  rw [ticket _ b, ticket _ (by omega)]
  exact h

structure Epoch (rows : Nat) where
  log : List Record
  valid : ∀ x ∈ log, x.tile < rows
  once : (log.map Record.tile).Nodup

theorem countBound {r : Nat} (e : Epoch r) : e.log.length ≤ r := by
  have sub : e.log.map Record.tile ⊆ List.range r := by
    intro t ht
    obtain ⟨x,hx,rfl⟩ := List.mem_map.mp ht
    exact List.mem_range.mpr (e.valid x hx)
  simpa using e.once.length_le_of_subset sub

def capacity (rows scratch bytes : Nat) := min rows (max 64 (scratch / bytes))
def stop (n r : Nat) := min n r
def grid (n r c : Nat) := min (stop n r) c
def args (n r c : Nat) := (grid n r c, 1, 1)
def overflow (n r c : Nat) := c < stop n r
def indirect (n r c i : Nat) := i < grid n r c
def recovery (n r c i : Nat) := grid n r c ≤ i ∧ i < stop n r

theorem zeroCount (r c : Nat) : args 0 r c = (0,1,1) := by
  simp [args, grid, stop]

theorem disabled {n r i : Nat} (h : i < n) (b : n ≤ r) :
    grid n r 0 = 0 ∧ recovery n r 0 i := by
  unfold recovery grid stop
  omega

theorem overflowIff (n r c : Nat) :
    overflow n r c ↔ stop n r - grid n r c > 0 := by
  unfold overflow grid
  omega

theorem exactlyOne {n r c i : Nat} (h : i < n) (b : n ≤ r) :
    (indirect n r c i ∨ recovery n r c i) ∧
    ¬ (indirect n r c i ∧ recovery n r c i) := by
  unfold indirect recovery grid stop
  omega

theorem noDroppedTile {r : Nat} (e : Epoch r) (c : Nat) (x : Record) (h : x ∈ e.log) :
    ∃ i, e.log[i]? = some x ∧
      (indirect e.log.length r c i ∨ recovery e.log.length r c i) := by
  obtain ⟨i,hi,hx⟩ := List.mem_iff_getElem.mp h
  exact ⟨i, by rw [List.getElem?_eq_getElem hi, hx], (exactlyOne hi (countBound e)).1⟩

theorem conservation {n r : Nat} (c : Nat) (b : n ≤ r) :
    grid n r c + (stop n r - grid n r c) = n := by
  unfold grid stop
  omega

-- Materialize the host while loop as the sequence of global record indices.
def batches (off len lim : Nat) : List Nat :=
  if _h : 0 < len ∧ 0 < lim then
    let k := min lim len
    List.range' off k ++ batches (off+k) (len-k) lim
  else []
termination_by len
decreasing_by omega

theorem batchExact (off len lim : Nat) (h : lim > 0) :
    batches off len lim = List.range' off len := by
  rw [batches]
  split
  · dsimp
    rw [batchExact _ _ lim h, List.range'_append_1]
    congr 1
    omega
  · have : len = 0 := by omega
    simp [this]
termination_by len
decreasing_by omega

theorem waitEval (n r c limit : Nat) (b : n ≤ r) :
    let start := grid n r c
    let len := stop n r - start
    List.range' 0 start ++ batches start len (if limit > 0 then limit else len) =
      List.range' 0 n := by
  dsimp
  have hc := conservation c b
  by_cases hz : stop n r - grid n r c = 0
  · have he : grid n r c = n := by omega
    rw [hz, he]
    simp [batches]
  · rw [batchExact _ _ _ (by split <;> omega)]
    simpa [hc] using (List.range'_append_1 (s := 0) (m := grid n r c)
      (n := stop n r - grid n r c))

theorem executedRecord {r : Nat} (e : Epoch r) (x : Record) (h : x ∈ e.log)
    (c limit : Nat) :
    let n := e.log.length
    let first := grid n r c
    let len := stop n r - first
    ∃ i ∈ List.range' 0 first ++ batches first len (if limit > 0 then limit else len),
      e.log[i]? = some x := by
  dsimp
  rw [waitEval _ _ _ _ (countBound e)]
  obtain ⟨i,hi,hx⟩ := List.mem_iff_getElem.mp h
  exact ⟨i, by simpa using hi, by rw [List.getElem?_eq_getElem hi, hx]⟩

theorem batchBounds {off last lim f : Nat} (h : f < min lim (last-off)) :
    f < lim ∧ off+f < last ∧ off < off + min lim (last-off) := by omega

theorem readBounds {n r c i : Nat} (h : indirect n r c i ∨ recovery n r c i) :
    i < n ∧ i < r := by
  unfold indirect recovery grid stop at h
  omega

theorem prefixScratch {n r c i : Nat} (h : indirect n r c i) : i < c := by
  unfold indirect grid at h
  omega

theorem capIsNotListSize :
    capacity 4200 (4096*524288) (129*8192*2) = 1016 ∧
    recovery 4200 4200 1016 1016 ∧ ¬ (1016 < (1016 : Nat)) := by unfold recovery; decide

def words (r : Nat) := 1+2*r
def tileWord (i : Nat) := 1+i*2
def pinWord (i : Nat) := 2+i*2

theorem listBounds {i r : Nat} (h : i < r) :
    0 < tileWord i ∧ tileWord i < pinWord i ∧ pinWord i < words r := by
  unfold tileWord pinWord words
  omega

theorem noOverlap {i j : Nat} (h : i < j) : pinWord i < tileWord j := by
  unfold pinWord tileWord
  omega

theorem metaNoWrap {i r : Nat} (h : i < r) (b : r < 2147483648) :
    u32 (tileWord i) = tileWord i ∧ u32 (pinWord i) = pinWord i := by
  unfold u32 tileWord pinWord modulus
  constructor <;> apply Nat.mod_eq_of_lt <;> omega

theorem gridNoWrap {n r c : Nat} (b : r < modulus) :
    u32 (grid n r c) = grid n r c ∧ grid n r c ≤ c := by
  unfold grid stop u32
  constructor
  · apply Nat.mod_eq_of_lt
    omega
  · omega

theorem launchLimit {r scratch bytes : Nat} (h : scratch ≤ 4096 * bytes)
    : capacity r scratch bytes ≤ 4096 := by
  have : scratch / bytes ≤ 4096 := Nat.div_le_of_le_mul (by rw [Nat.mul_comm]; exact h)
  unfold capacity
  omega

theorem threadExtent {x t : Nat} (hx : x ≤ 4096) (ht : t ≤ 1024) :
    x*t < modulus := Nat.lt_of_le_of_lt (Nat.mul_le_mul hx ht) (by decide)

theorem globalIndex {base f n : Nat} (h : base+f < n) (b : n < modulus) :
    u32 (base+f) = base+f := Nat.mod_eq_of_lt (by omega)

theorem addressSafe {tile r pi : Nat} (h : tile < r) (b : r ≤ 16777216) (p : pi < 128) :
    tile*256+255 < modulus ∧ tile*128+pi < modulus := by unfold modulus; omega

theorem argsLayout (a : Nat) (h : a % 4 = 0) :
    (a+0) % 4 = 0 ∧ 0 + 3*4 ≤ (16 : Nat) := by omega

-- Machine arithmetic witnesses, independent of whether large allocations succeed.
theorem inputAlias : u32 (16777216*256) = u32 (0*256) := by decide
theorem outputAlias : u32 (33554432*128+7) = u32 (0*128+7) := by decide
theorem counterClobber : u32 (pinWord 2147483647) = 0 := by decide
theorem counterWrap : (fetchAdd 4294967295).2 = 0 := by decide

-- Both optional handles are consumed before fallible operations. If the
-- suffix command fails, retrying collect on this same Search skips it.
structure Pending where
  committed : Bool
  hasMeta : Bool
  missing : Nat

def waitAttempt (s : Pending) (tailOK : Bool) : Bool × Pending :=
  if s.hasMeta && s.missing > 0 then
    (tailOK, ⟨false, false, if tailOK then 0 else s.missing⟩)
  else (true, ⟨false, false, s.missing⟩)

theorem retrySkipsSuffix :
    let failed := waitAttempt ⟨true, true, 4200 - 1016⟩ false
    let retry := waitAttempt failed.2 true
    failed.1 = false ∧ retry.1 = true ∧ retry.2.missing = 3184 := by decide

-- Ideal ordered radial thresholds. k counts successful strict comparisons.
def advance (k lo step : Nat) := if lo+step ≤ k then lo+step else lo
def polar (k : Nat) := [12,6,3,1,1].foldl (advance k) 0

theorem polarExact : ∀ k : Fin 24, polar k.val = k.val := by decide

-- Lower bound on the squared residual for a 1e20 target and a decoded
-- coordinate bounded by 1e6. Even the exact cost exceeds the beam sentinel.
theorem warpOutlier : (10^20 - 10^6 : Nat)^2 > 10^30 ∧
    (10^20 - 10^6 : Nat)^2 > 2^128 := by decide

end IndirectFallback
