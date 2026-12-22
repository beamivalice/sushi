/-
  ExpertRingSlabs — sushi 59d2d65db. Paths relative to src/expert_stream.
  The job ring, whole-operand leases, and logical cache entries are distinct.
-/
import Std
namespace ExpertRingSlabs

-- prefetch.zig:293,933-959,979-997. Mutex-serialized FIFO operations.
def idx (head i : Nat) := (head + i) % 32

theorem ring_unique {h i j : Nat} (hi : i < 32) (hj : j < 32) :
    idx h i = idx h j ↔ i = j := by unfold idx; omega

theorem enqueue_fresh {h len i : Nat} (room : len < 32) (live : i < len) :
    idx h len ≠ idx h i := by unfold idx; omega

theorem pop_preserves_order (h i : Nat) :
    idx (idx h 1) i = idx h (i+1) := by unfold idx; omega

theorem ring_mask (x : BitVec 64) : x % 32 = x &&& 31 := by bv_decide

-- ../expert_stream.zig:285-304,317-321. Linearization at successful CAS.
def claim (bits bit : BitVec 32) := bits &&& ~~~bit

theorem claim_exclusive (b m : BitVec 32) : claim b m &&& m = 0 := by
  unfold claim
  bv_decide

theorem release_inverse (b m : BitVec 32) (free : b &&& m = m) :
    claim b m ||| m = b := by unfold claim; bv_decide

-- ../expert_io.zig:1042-1058,1100-1168. One transaction lease per
-- operand. Other live readers are excluded from the cleanup theorem.
inductive Phase where
  | free | filling | ready | leased | readersComplete | reclaimable
  deriving DecidableEq, Repr
open Phase

def beginFill : Phase → Option Phase
  | free | reclaimable => some filling
  | _ => none

def publish : Phase → Phase
  | filling => ready
  | s => s

def retire : Phase → Phase
  | ready | readersComplete => reclaimable
  | s => s

-- Errors leave state unchanged. The ID comparison projects membership
-- in live onto the single remaining lease.
def release (s : Phase) (epoch id tokenEpoch tokenId : BitVec 64) :=
  if s = leased ∧ epoch = tokenEpoch ∧ id = tokenId then readersComplete else s

theorem protected_no_fill {s : Phase} (h : s ≠ free) (r : s ≠ reclaimable) :
    beginFill s = none := by cases s <;> simp_all [beginFill]

theorem no_second_begin {s t : Phase} (h : beginFill s = some t) :
    beginFill t = none := by cases s <;> simp_all [beginFill] <;> subst t <;> rfl

theorem wrong_token (e i f j : BitVec 64) (bad : e ≠ f ∨ i ≠ j) :
    release leased e i f j = leased := by unfold release; split <;> grind

theorem release_once (e i : BitVec 64) :
    release (release leased e i e i) e i e i = readersComplete ∧
    retire leased = leased := by simp [release, retire]

-- txn.zig:198-211,245-314, slabs.zig:190-202. A failed lease append
-- leaves ready. A partially leased set is swept AGAIN after releaseHeld.
def cleanup (s : Phase) (held sweep : Bool) :=
  let t := if held then retire (release s 0 0 0 0) else s
  if sweep then retire (publish t) else t

theorem partial_rollback (s : Phase)
    (started : s = filling ∨ s = ready ∨ s = leased ∨ s = reclaimable) :
    cleanup s (decide (s = leased)) true = reclaimable := by
  rcases started with rfl | rfl | rfl | rfl <;> rfl

theorem leased_rollback : cleanup leased true false = reclaimable := by rfl

theorem cleanup_twice (h b : Bool) : cleanup reclaimable h b = reclaimable := by
  cases h <;> cases b <;> rfl

theorem abort_prefix (xs : List Phase) (valid : ∀ s ∈ xs, s ≠ free ∧ s ≠ readersComplete) :
    xs.map (fun s => cleanup s (decide (s = leased)) true) =
      List.replicate xs.length reclaimable := by
  induction xs with
  | nil => rfl
  | cons s xs ih =>
    have hs := valid s (by simp)
    have h := partial_rollback s (by cases s <;> simp_all)
    rw [List.map_cons, h, ih (by grind), List.length_cons, List.replicate_succ]

-- cache.zig:160-203,233-257,307-340,498-528.
-- none encodes maxInt(u16) in owner, -1 in reverse. Only valid IDs.
abbrev Expert := Fin 65535
structure Table where
  owner : Nat → Option Expert
  reverse : Expert → Option Nat
  readyAt : Nat → Bool

def Coherent (t : Table) := ∀ i e, t.owner i = some e ↔ t.reverse e = some i

def install (t : Table) (i : Nat) (new : Option Expert) : Table where
  owner j := if j = i then new else t.owner j
  reverse e := if new = some e then some i else
    if t.owner i = some e then none else t.reverse e
  readyAt j := if j = i then false else t.readyAt j

theorem install_inverse {t : Table} (ok : Coherent t) (i : Nat) (new : Option Expert)
    (fresh : ∀ e, new = some e → t.reverse e = none) : Coherent (install t i new) := by
  intro j e
  have a := ok j e
  have b := ok i e
  simp only [install]
  grind

theorem evict_inverse {t : Table} (ok : Coherent t) (i : Nat) :
    Coherent (install t i none) := install_inverse ok i none (by simp)

theorem install_cold (t : Table) (i : Nat) (e : Expert) :
    (install t i (some e)).readyAt i = false := by simp [install]

-- pickLruVictim on occupied slots, before age minimization.
def eligible (last : BitVec 64) (skip readyBit : Bool) :=
  last = 0xffffffffffffffff ∧ (skip = true → readyBit = true)

theorem pin_excluded {last : BitVec 64} (pin : last ≠ 0xffffffffffffffff)
    (skip r : Bool) : ¬ eligible last skip r := fun h => pin h.1

theorem prefetch_excludes_unready (last : BitVec 64) :
    ¬ eligible last true false := by simp [eligible]

theorem demand_differs : eligible 0xffffffffffffffff false false := by simp [eligible]

-- One full slot, next call has a distinct wanted expert and no extra pins.
def singlePrefetch (old new : Expert) (pinned : Bool) :=
  if old = new ∨ pinned then old else new

theorem prefetch_can_replace :
    singlePrefetch (singlePrefetch 0 1 false) 2 false = 2 ∧
    singlePrefetch 1 2 true = 1 := by decide

-- borrow.zig:166-205,235-249 drops the pool. prefetch.zig:1220 and
-- decode_overlap.zig:93-100 require a present, non-borrowed layer.
def writeCandidate (borrowed active : Bool) (s : Phase) (last : BitVec 64) (r : Bool) :=
  borrowed = false ∧ active = true ∧ beginFill s = some filling ∧ eligible last true r

theorem write_disjoint {b a s last r} (h : writeCandidate b a s last r) :
    b = false ∧ s ≠ filling ∧ s ≠ leased ∧ last = 0xffffffffffffffff ∧ r = true := by
  cases s <;> simp_all [writeCandidate, beginFill, eligible]

-- Logical slots, not PageSlab allocations. Reserved unready entries and
-- pinned hits count as pinned until this route's pins expire.
inductive Slot where
  | empty | pending | hitPin | cached
  deriving DecidableEq
open Slot

def finish : Slot → Slot
  | empty => empty
  | _ => cached

def invalidate : Slot → Slot
  | pending => empty
  | s => finish s

def rollback (io : Bool) (snapshot current : List Slot) :=
  if io then current.map invalidate else snapshot

def counts (xs : List Slot) :=
  (xs.count empty, xs.count pending + xs.count hitPin, xs.count cached)

def total (xs : List Slot) := (counts xs).1 + (counts xs).2.1 + (counts xs).2.2

theorem partition (xs : List Slot) : total xs = xs.length := by
  unfold total counts
  induction xs with
  | nil => rfl
  | cons s xs ih =>
    cases s <;> simp at * <;> omega

theorem rollback_conserves (io : Bool) (old now : List Slot) (size : old.length = now.length) :
    total (rollback io old now) = total old := by
  cases io <;> simp [rollback, partition, size]

theorem commit_conserves (now : List Slot) :
    total (now.map finish) = total now ∧ pending ∉ now.map finish := by
  simp only [partition, List.length_map, true_and, List.mem_map]
  rintro ⟨x, _, h⟩
  cases x <;> contradiction

theorem after_io_no_resurrection (before : List Slot) :
    rollback true before [pending, hitPin, cached] = [empty, cached, cached] := by rfl

-- cache.zig:385-405,428-442. For a full cache, assume the inverse
-- table and last[] identify exactly hits plus earlier admissions as pins.
theorem demand_has_victim (pins : List Bool) (hits prior misses : Nat)
    (live : pins.count true = hits + prior)
    (step : prior < min (pins.length - hits) misses) : false ∈ pins := by
  have full : false ∉ pins → pins.count true = pins.length := by
    clear live step
    induction pins with
    | nil => simp
    | cons b bs ih => cases b <;> simp_all
  by_cases h : false ∈ pins
  · exact h
  · have := full h
    omega

-- txn.zig:258-270,283-304. Track who owns each acquired token,
-- including a prefix acquired before a set fails. No address duplication
-- in the initial list. Commit transfers tokens without incrementing live.
inductive Owner where
  | txn | prepared | released
  deriving DecidableEq
open Owner

def close (success : Bool) : Owner → Owner
  | txn => if success then prepared else released
  | x => x

def closeAll (success : Bool) (xs : List (Nat × Owner)) :=
  xs.map fun (addr, o) => (addr, close success o)

theorem token_conservation (ok : Bool) (xs : List (Nat × Owner))
    (unique : (xs.map Prod.fst).Nodup) :
    ((closeAll ok xs).map Prod.fst).Nodup ∧
    (closeAll ok xs).length = xs.length ∧
    ∀ x ∈ closeAll ok xs, x.2 ≠ txn := by
  simp only [closeAll, List.map_map, List.length_map]
  refine ⟨unique, True.intro, ?_⟩
  intro x hx
  obtain ⟨⟨i,o⟩, _, rfl⟩ := List.mem_map.mp hx
  cases o <;> cases ok <;> simp [close]

theorem deinit_after_close (ok : Bool) (xs : List (Nat × Owner)) :
    closeAll false (closeAll ok xs) = closeAll ok xs := by
  unfold closeAll
  rw [List.map_map]
  apply List.map_congr_left
  rintro ⟨i,o⟩ _
  cases o <;> cases ok <;> rfl

-- txn.zig:122,266, slabs.zig:25-26, ../trellis/pack.zig:19.
theorem two_set_capacity {a b : Nat} (ha : a ≤ 9) (hb : b ≤ 9) :
    a+b ≤ 18 ∧ 2*(a+b) ≤ 36 := by omega

end ExpertRingSlabs
