import Std
/- Sushi 59d2d65db. Hot-cache ledger, modulo permutation of swap-removed
   records. Nat arithmetic widens u64, with explicit representability checks. -/
namespace CacheEvictionLedger
abbrev Id := BitVec 64
def max64 : Nat := 2^64 - 1
structure Checkout where
  slot : Id
  donated : Bool
  deriving DecidableEq
structure Entry where
  id : Id
  gen : Id
  used : Id
  promoted : Bool
  bill : Nat
  owner : Option Checkout
  deriving DecidableEq

-- prefix_policy.zig:822-897. Filter precedes both segment minima.
def eligible (ids : List Id) (stamp : Option Id) (e : Entry) : Bool :=
  e.owner.isNone && (stamp != some e.used) && (e.id == 0 || !ids.contains e.id)

def oldest : List Entry → Option Entry
  | [] => none
  | x::xs => match oldest xs with
    | none => some x
    | some y => if x.used.toNat ≤ y.used.toNat then some x else some y

private theorem oldest_mem {xs : List Entry} {e : Entry} (h : oldest xs = some e) : e ∈ xs := by
  induction xs with
  | nil => simp [oldest] at h
  | cons x xs ih =>
    rw [oldest] at h
    split at h <;> grind

theorem oldest_le {xs : List Entry} {e y : Entry} (h : oldest xs = some e) (hy : y ∈ xs) :
    e.used.toNat ≤ y.used.toNat := by
  induction xs generalizing e with
  | nil => simp at hy
  | cons x xs ih =>
    rw [oldest] at h
    split at h
    · rename_i hn
      cases xs <;> simp_all [oldest] <;> grind
    · grind

def slru (xs : List Entry) :=
  let hot := xs.filter (·.promoted)
  let cold := xs.filter (!·.promoted)
  let cap := if xs.length ≤ 1 then 0 else max 1 (xs.length * 3 / 4)
  if hot.length ≤ cap then (oldest cold).or (oldest hot)
  else (oldest hot).or (oldest cold)

private theorem slru_mem {xs : List Entry} {e : Entry} (h : slru xs = some e) : e ∈ xs := by
  have sub : ∀ f : Entry → Bool, oldest (xs.filter f) = some e → e ∈ xs :=
    fun _ he => (List.mem_filter.mp (oldest_mem he)).1
  unfold slru at h
  dsimp only at h
  split at h <;> simp only [Option.or] at h <;> split at h <;> grind

theorem victim_safe {xs : List Entry} {ids stamp e} (h : slru (xs.filter (eligible ids stamp)) = some e) :
    e ∈ xs ∧ e.owner = none ∧ stamp ≠ some e.used ∧ (e.id = 0 ∨ e.id ∉ ids) := by
  simpa [eligible, and_assoc] using slru_mem h

-- prefix_cache_evict.zig:599-616. Caller supplies the already-clipped share.
def canMove (e : Entry) (live : List Id) (id gen : Id) (tokens shared : Nat)
    (move pending partialOK rings : Bool) : Prop :=
  id ≠ 0 ∧ id ∉ live ∧ move ∧ ¬pending ∧ e.id = id ∧ e.owner = none ∧ e.gen = gen ∧
  ((tokens > 0 ∧ shared = tokens) ∨ (partialOK ∧ 0 < shared ∧ shared < tokens ∧ ¬rings))

theorem checkout_fresh {e live id gen t s m p a r} (h : canMove e live id gen t s m p a r) :
    e.gen = gen ∧ e.id ∉ live ∧ 0 < s ∧ s ≤ t ∧ (s < t → r = false) := by
  unfold canMove at h
  grind

-- prefix_cache_commit.zig:402-406. Other key/prefix conditions already passed.
def slotOK (owner : Option Checkout) (slot : Option Id) : Prop :=
  ∀ c s, owner = some c → slot = some s → c.slot = s
theorem known_slot_safe (c : Checkout) (s : Id) :
    slotOK (some c) (some s) ↔ c.slot = s := by simp [slotOK]
theorem anonymous_slot (c : Checkout) : slotOK (some c) none := by simp [slotOK]

-- prefix_cache.zig:381-392, prefix_cache_evict.zig:626-646,693-720,1161-1178.
def total (xs : List Entry) := (xs.map Entry.bill).sum
private theorem bill_cons (x : Entry) (xs : List Entry) : total (x::xs) = x.bill + total xs := by
  simp [total]
theorem swap_preserves {xs ys : List Entry} (h : xs.Perm ys) : total xs = total ys :=
  by
    induction h with
    | nil => rfl
    | cons _ _ ih => simp only [bill_cons, ih]
    | swap => simp only [bill_cons]; omega
    | trans _ _ h k => exact h.trans k

def takeSlot (e : Entry) (slot : Id) := {e with owner := some ⟨slot,false⟩}
def donate (e : Entry) (slot : Id) (draft : Nat) :=
  if e.owner = some ⟨slot,false⟩ then {e with owner := some ⟨slot,true⟩, bill := e.bill - draft}
  else e

def release (slot : Id) (e : Entry) (rest : List Entry) (used : Nat) :=
  if e.owner = some ⟨slot,true⟩ then (rest, used - e.bill)
  else if e.owner = some ⟨slot,false⟩ then ({e with owner := none}::rest,used)
  else (e::rest,used)

theorem abort_intact (e : Entry) (s : Id) (xs : List Entry) (n : Nat) (idle : e.owner = none) :
    release s (takeSlot e s) xs n = (e::xs,n) := by
  cases e
  simp_all [release,takeSlot]

theorem foreign_release (e : Entry) (c : Checkout) (s : Id) (xs : List Entry) (n : Nat)
    (own : e.owner = some c) (other : c.slot ≠ s) : release s e xs n = (e::xs,n) := by
  unfold release
  grind

theorem donate_once (e : Entry) (s : Id) (d : Nat) :
    donate (donate e s d) s d = donate e s d := by
  unfold donate
  split <;> simp_all

theorem abort_donated (e : Entry) (s : Id) (xs : List Entry) (d : Nat) (hd : d ≤ e.bill) :
    let n := total (e::xs)
    let moved := donate (takeSlot e s) s d
    d ≤ n ∧ moved.bill ≤ n-d ∧ total (moved::xs) = n-d ∧
      release s moved xs (n-d) = (xs,total xs) := by
  simp [donate,takeSlot,release,bill_cons]
  omega

theorem rebill_exact (e : Entry) (xs : List Entry) (old new : Nat) (h : old ≤ e.bill) :
    total ({e with bill := e.bill - old + new}::xs) = total (e::xs) - old + new := by
  simp only [bill_cons]
  omega

-- retainNewEntry, prefix_cache_evict.zig:736-778. 'base' follows prior LRU
-- reclamation. 'shed' is the actual reduction, zero on early refusal.
def retain (base incoming shed cap : Nat) :=
  let staged := base + incoming
  if cap = 0 ∨ staged ≤ cap then staged
  else if staged - shed > cap then staged - shed - incoming
  else staged - shed

def fits (n cap : Nat) := n ≤ max64 ∧ (cap = 0 ∨ n ≤ cap)

theorem retain_safe {base incoming shed cap : Nat} (ok : fits base cap)
    (width : base + incoming ≤ max64) (bounded : shed ≤ base + incoming)
    (last : base + incoming - shed > cap → cap ≠ 0 → incoming ≤ base + incoming - shed) :
    fits (retain base incoming shed cap) cap := by
  unfold retain fits at *
  grind

theorem refused_exact {base incoming shed cap : Nat} (nz : cap ≠ 0)
    (over : base + incoming - shed > cap) (left : incoming ≤ base + incoming - shed) :
    retain base incoming shed cap + shed = base := by
  unfold retain
  grind

-- prefix_cache_commit.zig:1982-2012,2034-2105. Fault removes old,
-- successful replacement ends checkout. Reclaim is subsequent net shedding.
theorem replace_bill (e fresh : Entry) (xs : List Entry) :
    total (e::xs) - e.bill + fresh.bill = total (fresh::xs) := by
  simp [bill_cons, Nat.add_comm]

theorem remove_exact (e : Entry) (xs : List Entry) :
    e.bill ≤ total (e::xs) ∧ total (e::xs) - e.bill = total xs := by
  simp [bill_cons]

-- A byte trace projects away entry order. Guarded plain '+' must fit u64.
inductive Step (cap : Nat) : Nat → Nat → Prop where
  | checkout (n) : Step cap n n
  | debit (n d) (available : d ≤ n) : Step cap n (n-d)
  | insert (b i s) (w : b+i ≤ max64) (hs : s ≤ b+i)
      (left : b+i-s > cap → cap ≠ 0 → i ≤ b+i-s) : Step cap b (retain b i s cap)
  | replace (n old fresh reclaimed) (h : old ≤ n) (w : n-old+fresh ≤ max64)
      (r : reclaimed ≤ n-old+fresh)
      (progress : cap ≠ 0 → n-old+fresh-cap ≤ reclaimed) :
      Step cap n (n-old+fresh-reclaimed)

theorem step_safe {c a b} (h : Step c a b) (ok : fits a c) : fits b c := by
  cases h with
  | insert => apply retain_safe <;> assumption
  | _ => unfold fits at *; omega

inductive Trace (c a : Nat) : Nat → Prop where
  | refl : Trace c a a
  | tail {b d} : Trace c a b → Step c b d → Trace c a d

theorem trace_safe {c a b} (h : Trace c a b) (ok : fits a c) :
    fits b c := by
  induction h with
  | refl => exact ok
  | tail _ h ih => exact step_safe h ih

-- setBudget (prefix_cache_evict.zig:901-913,944-946,812) can stall.
def heldExample : Entry := ⟨1,2,3,false,2097152,some ⟨7,false⟩⟩
theorem shrink_stalls :
    slru ([heldExample].filter (eligible [] none)) = none ∧
    heldExample.owner ≠ none ∧ total [heldExample] > 1048576 := by decide

-- Overflow-free admission test for line 743, including an already-overfull base.
theorem room_test (base incoming cap : Nat) :
    base + incoming > cap ↔ base > cap ∨ incoming > cap - base := by omega
end CacheEvictionLedger
