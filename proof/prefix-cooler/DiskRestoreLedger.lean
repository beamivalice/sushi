import Std
/- Sushi 59d2d65db. KVP reader counts, point lifetimes, victim ranking,
   held/listed bytes and SSD budget. One mutex-linearized count at a time. -/
namespace DiskRestoreLedger
abbrev Id := BitVec 64
abbrev Point := Id × BitVec 32
def top : Nat := 2^64-1
def sat (n : Nat) := min top n

-- kv_disk_index.zig:52-116,1725-1738. Projection onto a given id and
-- distinct-id occupancy. Pin admission by the tier requires kvp_bytes > 0.
structure Pins where
  readers : Nat
  used : Nat
  deriving DecidableEq
def valid (p : Pins) := p.used ≤ 64 ∧ p.readers < 2^32 ∧ (p.readers > 0 → p.used > 0)
def pin (p : Pins) : Option Pins :=
  if p.readers ≠ 0 then some ⟨p.readers+1,p.used⟩
  else if p.used = 64 then none else some ⟨1,p.used+1⟩
def unpin (p : Pins) : Pins × Bool :=
  if p.readers = 0 then (p,false)
  else if p.readers = 1 then (⟨0,p.used-1⟩,true)
  else (⟨p.readers-1,p.used⟩,false)

theorem pin_valid {p q} (v : valid p) (space : p.readers + 1 < 2^32) (h : pin p = some q) :
    valid q ∧ q.readers = p.readers+1 := by
  unfold valid pin at *
  grind

theorem unpin_valid (p : Pins) (v : valid p) :
    valid (unpin p).1 ∧ ((unpin p).2 = true ↔ p.readers = 1) ∧
    ((unpin p).2 = true → p.used ≥ 1) := by
  unfold valid unpin at *
  grind

-- openKvpBase errdefer/close (kv_disk_index.zig:1750-1774), also
-- qwen4/qwen4_prefix.zig:234-245, before transfer to request slot.
theorem pin_abort {p q} (h : pin p = some q) :
    (unpin q).1 = p ∧ ((unpin q).2 = true ↔ p.readers = 0) := by
  cases p
  unfold pin unpin at *
  grind

theorem full_table : pin ⟨0,64⟩ = none ∧ pin ⟨1,64⟩ = some ⟨2,64⟩ := by decide
theorem reader_limit : valid ⟨4294967295,1⟩ ∧
    pin ⟨4294967295,1⟩ = some ⟨4294967296,1⟩ ∧ ¬valid ⟨4294967296,1⟩ := by
  simp [valid,pin]

-- PointJob lifetime, kv_disk_restore.zig:2000-2029. Planning errors
-- precede publication. A successful job is destroyed on finish or abort.
def beginPoint (busy : Option Point) (k : Point) (kv : BitVec 32)
    (listed : List (BitVec 32)) (planned : Bool) :=
  if busy.isSome ∨ k.2 = 0 ∨ k.2 > kv ∨ k.2 ∉ listed ∨ ¬planned then busy else some k
def destroy (busy : Option Point) (k : Point) :=
  if busy = some k then none else busy

theorem busy_unchanged (r k kv xs ok) : beginPoint (some r) k kv xs ok = some r := by
  simp [beginPoint]
theorem plan_fault (r k kv xs) : beginPoint r k kv xs false = r := by simp [beginPoint]
theorem job_cleanup (k kv xs ok) : destroy (beginPoint none k kv xs ok) k = none := by
  unfold beginPoint destroy
  grind
theorem stale_job (a b : Point) (h : a ≠ b) : destroy (some a) b = some a := by
  simp [destroy,h]

-- kv_disk_persist.zig:1371-1381,3130-3146. Spare pass and general pass.
def flushable (busy : Option Point) (sparesOnly : Bool) (held : List (Point × Bool)) :=
  held.filter fun h => busy != some h.1 && (!sparesOnly || h.2)
theorem fit_spares_active (k pass hs flag) :
    (k,flag) ∉ flushable (some k) pass hs := by simp [flushable]

-- kv_disk_index.zig:119-127,518-549. 'child' summarizes another
-- live sidecar referencing this base. 'newest' is the first maximal stamp.
structure Candidate where
  id : Id
  used : Id
  kvp : Nat
  child : Bool
  freed : Nat
  logical : Nat
  poisoned : Bool
  deriving DecidableEq
def blocked (pins : List Id) (e : Candidate) : Bool :=
  e.kvp != 0 && (pins.contains e.id || e.child)
def eligible (newest : Id) (active : Option Point) (pins : List Id) (e : Candidate) :=
  e.id != newest && active.map Prod.fst != some e.id && !blocked pins e

def roomy (need : Nat) (e : Candidate) : Bool :=
  e.freed > 0 && (e.freed ≥ need || e.freed ≥ e.logical / 2)

-- Equivalent single comparison: roomy first by age, else most freed by
-- age, which reduces to oldest when all frees are zero. Ties stay left.
def prefer (need : Nat) (a b : Candidate) : Bool :=
  if roomy need a != roomy need b then roomy need a
  else if roomy need a || a.freed == b.freed then a.used ≤ b.used
  else a.freed > b.freed

def pick (need : Nat) : List Candidate → Option Candidate
  | [] => none
  | a::xs => match pick need xs with
    | none => some a
    | some b => if prefer need a b then some a else some b

def victim (need : Nat) (newest : Id) (active : Option Point) (pins : List Id)
    (es : List Candidate) :=
  if es.length < 2 then none else pick need (es.filter (eligible newest active pins))

private theorem pick_mem {n xs e} (h : pick n xs = some e) : e ∈ xs := by
  induction xs with
  | nil => simp [pick] at h
  | cons a xs ih =>
    rw [pick] at h
    split at h <;> grind

theorem victim_safe {n newest active pins es e}
    (h : victim n newest active pins es = some e) :
    e ∈ es ∧ e.id ≠ newest ∧ active.map Prod.fst ≠ some e.id ∧
    (e.kvp ≠ 0 → e.id ∉ pins ∧ e.child = false) := by
  unfold victim at h
  split at h
  · contradiction
  have t := pick_mem h
  simp [eligible,blocked] at t
  simp
  grind

theorem active_never_selected {n newest pins es e pos} :
    victim n newest (some (e.id,pos)) pins es ≠ some (e : Candidate) := by
  intro h
  exact (victim_safe h).2.2.1 rfl

theorem pinned_never_selected {n newest active pins es} {e : Candidate}
    (live : e.kvp > 0) (p : e.id ∈ pins) : victim n newest active pins es ≠ some e := by
  intro h
  exact ((victim_safe h).2.2.2 (by omega)).1 p

-- kv_disk_index.zig:1534-1554,1578-1597,1901-1914. These other
-- removal predicates differ from budget selection.
def poisonSweep (es : List Candidate) := es.filter (·.poisoned)
def clearLeaf (pins : List Id) (e : Candidate) := !(blocked pins e)
def bad : Candidate := ⟨7,1,4096,false,4096,4096,true⟩
theorem poison_bypass : blocked [7] bad = true ∧ bad ∈ poisonSweep [bad] := by decide
theorem clear_during_restore :
    eligible 8 (some (7,512)) [] bad = false ∧ clearLeaf [] bad = true := by decide

-- kv_disk_index.zig:2042-2057. 'held' counts listed held bytes only,
-- live excludes pending writes. All sums saturate at u64 max.
structure Bill where
  total : Nat
  held : Nat
  live : Nat
  kvp : Nat
  pending : Nat
  deriving DecidableEq
def logical (b : Bill) := sat (b.total - b.held + b.kvp)
def volume (b : Bill) := sat (sat (b.live + b.kvp) + b.pending)
def budget (b : Bill) := min (logical b) (volume b)

theorem bill_bounds (b : Bill) : budget b ≤ top ∧ budget b ≤ logical b ∧ budget b ≤ volume b := by
  unfold budget logical volume sat
  omega

theorem bill_factor (b : Bill) :
    budget b = sat (b.kvp + min (b.total - b.held) (b.live + b.pending)) := by
  unfold budget logical volume sat
  omega

-- Adding a listed held point charges no disk bytes until it leaves RAM.
def hold (b : Bill) (n : Nat) := {b with total := b.total+n, held := b.held+n}
def flushFault (b : Bill) (n : Nat) := {b with total := b.total-n, held := b.held-n}
def stage (b : Bill) (n : Nat) := {b with held := b.held-n, pending := b.pending+n}

theorem held_neutral (b n) : budget (hold b n) = budget b := by
  simp only [bill_factor,hold,sat]
  omega

-- kv_disk_persist.zig:3102-3123, kv_disk_index.zig:2627-2644.
theorem flush_abort (b n) : flushFault (hold b n) n = b := by simp [hold,flushFault]
theorem failed_write_bill (b : Bill) (n : Nat) (hn : n ≤ b.held) (ok : b.held ≤ b.total) :
    n ≤ b.total ∧ budget (flushFault b n) = budget b := by
  simp only [bill_factor,flushFault,sat]
  omega

theorem staged_bill (b : Bill) (n : Nat) (hn : n ≤ b.held) (ok : b.held ≤ b.total) :
    budget (stage b n) = sat (budget b + n) := by
  simp only [bill_factor,stage,sat]
  omega

theorem stage_safe {b : Bill} {cap n : Nat} (hn : n ≤ b.held) (ok : b.held ≤ b.total)
    (fits : budget b ≤ cap) (room : n ≤ cap - budget b) : budget (stage b n) ≤ cap := by
  rw [staged_bill b n hn ok]
  unfold sat
  omega

-- kv_disk_index.zig:1956-1973,1716-1721. 'freed' is physical/logical
-- removal credit including held charges. Failure credits only listed held.
def remove (b : Bill) (deleted : Bool) (freed listed side liveDrop : Nat) :=
  { b with total := b.total - (if deleted then freed else listed),
           held := b.held-listed, kvp := b.kvp-side, live := b.live-liveDrop }

theorem remove_safe (b : Bill) (done : Bool) (f h k d : Nat)
    (listed : h ≤ b.held) (credit : h ≤ f) (width : f ≤ b.total)
    (side : k ≤ b.kvp) (physical : d ≤ b.live) :
    let out := remove b done f h k d
    out.total + (if done then f else h) = b.total ∧ out.held+h = b.held ∧
    out.kvp+k = b.kvp ∧ out.live+d = b.live ∧ budget out ≤ budget b := by
  cases done <;> simp [remove,bill_factor,sat] <;> omega

-- Post-reclaim early returns of enforceBudget, kv_disk_index.zig:2070-2095.
def deferSole (b : Bill) (cap readers : Nat) (restoring : Bool) : Bool :=
  cap != 0 && budget b > cap && (restoring || readers > 0)
theorem deferred_overage :
    let b : Bill := ⟨0,0,0,2097152,0⟩
    deferSole b 1048576 1 false = true ∧ budget b > 1048576 := by decide

-- kv_disk_index.zig:1006-1011,2464-2475,2496-2505. Projection onto one
-- inode with nlink > 1, successful seen.getOrPut, and no other charges.
def scanLink (state : Bool × Nat) (size : Nat) (appendOK : Bool) :=
  let billed := if state.1 then 0 else size
  (true, if appendOK then state.2 + billed else state.2)

theorem scan_link_fault (size : Nat) (pos : size > 0) :
    (scanLink (scanLink (false,0) size false) size true).2 < size ∧
    (scanLink (scanLink (false,0) size true) size true).2 = size := by
  simp [scanLink,pos]

-- kv_disk_index.zig:1629-1648, disk_placement.zig:16-31.
def resolve (cap free occupied : Nat) : Option Nat :=
  let avail := sat (free+occupied) - 4294967296
  let n := if cap = 0 then avail else min cap avail
  if n = 0 then none else some n

theorem resolved_cap {c f o n} (h : resolve c f o = some n) :
    0 < n ∧ n + 4294967296 ≤ f + o ∧ (c = 0 ∨ n ≤ c) := by
  unfold resolve sat at h
  grind

-- kv_disk_persist.zig:2144-2153,2210-2222. 'other' aggregates owned
-- non-chunk sidecars. 'onHost' is the listed subset held in RAM.
def created (tokens other inherited : Nat) (chunks : List Nat) :=
  tokens*4 + other + (chunks.drop (min inherited chunks.length)).sum
def install (b : Bill) (bytes onHost : Nat) :=
  {b with total := b.total+bytes, held := b.held+onHost}

theorem inherited_free (t a : Nat) (links own : List Nat) :
    created t a links.length (links ++ own) = t*4 + a + own.sum := by
  simp [created]

-- Logical headroom suffices even if the writer and volume estimates change.
theorem insert_safe (b : Bill) (n h cap : Nat) (listed : b.held ≤ b.total)
    (subset : h ≤ n) (room : b.total - b.held + b.kvp + (n-h) ≤ cap)
    (width : b.total + n ≤ top) :
    let out := install b n h
    out.held ≤ out.total ∧ out.total ≤ top ∧ budget out ≤ cap := by
  simp only [install,budget,logical,sat]
  omega

-- Held buffer and ordinary direct-LUT cleanup are separate. In
-- qwen4/qwen4_offload.zig:944-959,2037-2045,2060-2065 an allocated
-- page below high-water is released via the LUT iff absent from tails.
def releases (inTails : Bool) : Nat :=
  (if !inTails then 1 else 0) + (if inTails then 1 else 0)
theorem direct_fault_once (listed : Bool) : releases listed = 1 := by cases listed <;> decide

-- Cross-thread close skips the immediate retry (kv_disk_index.zig:1735-1738).
def retry (p : Pins) (owner deferred : Bool) := (unpin p).2 && owner && deferred

theorem last_owner_retry (p : Pins) (owner deferred : Bool) :
    retry p owner deferred = true ↔ p.readers = 1 ∧ owner ∧ deferred := by
  simp [retry,unpin]
  grind

-- A sufficient fixed-cap fragment. Guards on new and staged bytes are
-- hypotheses about the workload, not extra checks attributed to Zig.
inductive Run (cap : Nat) (initial : Bill) : Bill → Prop where
  | start : Run cap initial initial
  | restore {b} : Run cap initial b → Run cap initial b
  | keep {b} (n) : Run cap initial b → b.total+n ≤ top → Run cap initial (hold b n)
  | commit {b} (n h) : Run cap initial b → b.held ≤ b.total → h ≤ n →
      b.total - b.held + b.kvp + (n-h) ≤ cap → b.total+n ≤ top →
      Run cap initial (install b n h)
  | write {b} (n) : Run cap initial b → n ≤ b.held → b.held ≤ b.total →
      n ≤ cap - budget b → b.pending+n ≤ top → Run cap initial (stage b n)
  | fault {b} (n) : Run cap initial b → n ≤ b.held → b.held ≤ b.total →
      Run cap initial (flushFault b n)
  | evict {b} (done f h k d) : Run cap initial b → h ≤ b.held → h ≤ f →
      f ≤ b.total → k ≤ b.kvp → d ≤ b.live → Run cap initial (remove b done f h k d)

theorem run_safe {cap a b} (h : Run cap a b) (ok : budget a ≤ cap) : budget b ≤ cap := by
  induction h with
  | start => exact ok
  | restore _ ih => exact ih
  | keep _ _ _ ih => rwa [held_neutral]
  | commit n h _ l s r w _ => exact (insert_safe _ n h _ l s r w).2.2
  | write n _ l s r _ ih => exact stage_safe l s ih r
  | fault n _ l s ih => rwa [(failed_write_bill _ n l s).2]
  | evict done f h k d _ l c w s p ih =>
    exact Nat.le_trans (remove_safe _ done f h k d l c w s p).2.2.2.2 ih
end DiskRestoreLedger
