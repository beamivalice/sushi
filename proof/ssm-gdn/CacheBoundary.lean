/-
  Sushi 59d2d65db. Successful row writes, survivor repacking and hybrid
  restore boundaries. All positions count rows already consumed.
-/
import Std
namespace CacheBoundary

-- src/ssm_cache.zig:978-1016,1025-1035,1044-1065. Each populated
-- field is patched separately. The fixed path first copies the parent.
variable {α : Type}

def patch (old : Nat → α) (r w : Nat) (v : Nat → α) (i : Nat) :=
  if r*w ≤ i ∧ i < r*w+w then v (i-r*w) else old i

theorem interval {r n w : Nat} (hr : r < n) :
    r*w+w ≤ n*w := by
  rw [← Nat.succ_mul]
  exact Nat.mul_le_mul_right w hr

theorem offset_fit {r n w : Nat} (hr : r < n) (fit : n*w ≤ 2147483647) :
    r*w ≤ 2147483647 ∧ r*w+w ≤ 2147483647 := by
  have := interval (w := w) hr
  omega

theorem own_cell (old v : Nat → α) (r : Nat) {j w : Nat} (hj : j < w) :
    patch old r w v (r*w+j) = v j := by
  simp [patch, hj]

theorem other_cell (old v : Nat → α) {r q j w : Nat} (hne : q ≠ r) (hj : j < w) :
    patch old r w v (q*w+j) = old (q*w+j) := by
  unfold patch
  split
  · rcases Nat.lt_or_gt_of_ne hne with h | h <;>
      have := interval (w := w) h <;> omega
  · rfl

-- A logical slot can contain all layers. v can be a decode, a restored
-- checkpoint or a partial rollback. No restriction on its contents.
def write (rows : Nat → α) (r : Nat) (v : α) (i : Nat) :=
  if i = r then v else rows i

theorem update_isolated (rows : Nat → α) (f : α → α) {r q : Nat} (h : q ≠ r) :
    write rows r (f (rows r)) q = rows q := by simp [write, h]

theorem rollback_isolated (rows : Nat → α) (saved : α) {r q : Nat} (h : q ≠ r) :
    write rows r saved q = rows q := by simp [write, h]

theorem independent_writes (rows : Nat → α) (a b : α) {r q : Nat} (h : q ≠ r) :
    write (write rows r a) q b = write (write rows q b) r a := by
  funext i
  simp only [write]
  split <;> split <;> grind

-- src/qwen4/qwen4_ssm_group.zig:244-248,307-329,401-424.
-- With distinct live keys, dropping r compacts survivors in order.
def repack (rows : Nat → α) (r i : Nat) := rows (if i < r then i else i+1)
def newIndex (r q : Nat) := if q < r then q else q-1

theorem eviction_isolated (rows : Nat → α) {r q : Nat} (h : q ≠ r) :
    repack rows r (newIndex r q) = rows q := by
  unfold repack newIndex
  congr 1
  split <;> grind

theorem survivor_bound {q r n : Nat} (hq : q < n) (hr : r < n) (h : q ≠ r) :
    newIndex r q < n-1 := by unfold newIndex; split <;> omega

-- src/ssm_cache.zig:850-869. Old row reuse requires a matching generation.
def reuse (key gen oldKey oldGen : BitVec 64) (merged own : α) :=
  if key = oldKey ∧ gen = oldGen then merged else own

theorem detached (key g g' : BitVec 64) (h : g' ≠ g) (merged own : α) :
    reuse key g' key g merged own = own := by simp [reuse, h]

-- src/ssm_cache.zig:346-421,452-467,488-498. Materialization can fail
-- back to private handles. Absent fields do not patch a live group.
structure Layer (α : Type) where
  conv : Option α
  ssm : Option α
  initialized : Bool
  deriving DecidableEq

def snapshot (own live : Layer α) (groupOK : Bool) :=
  if groupOK then {live with initialized := own.initialized} else own

def patchField (old saved : Option α) :=
  if old.isSome && saved.isSome then saved else old

theorem populated (a b : α) : patchField (some a) (some b) = some b := rfl

theorem null_preserves_group (a : α) : patchField (some a) none = some a := rfl

theorem fallback_witness :
    snapshot (α := Nat) ⟨some 42, some 7, true⟩ ⟨some 99, some 88, true⟩ false ≠
      ⟨some 99, some 88, true⟩ := by decide

-- src/ssm_cache.zig:1125-1138,1419-1428. Release keeps layer count.
structure Point (α : Type) where
  pos : Nat
  layers : List (Layer α)
  released : Bool
  bytes : Nat

def release (cp : Point α) (cost : Nat) : Point α :=
  if cp.released || cp.bytes != 0 then cp else
    ⟨cp.pos, cp.layers.map (fun _ => ⟨none, none, false⟩), true, cost⟩

def install (n : Nat) (cp : Point α) :=
  if n = cp.layers.length then some cp.layers else none

def eligible (cp : Point α) :=
  cp.layers.length > 0 ∧ cp.released = false ∧ cp.bytes = 0

theorem release_excluded (cp : Point α) (cost : Nat) :
    ¬ eligible (release cp cost) := by
  unfold release eligible
  split <;> simp_all <;> grind

theorem release_still_fits (cp : Point α) (cost : Nat) :
    install cp.layers.length (release cp cost) = some (release cp cost).layers := by
  unfold install release
  split <;> simp

theorem released_witness :
    install 1 (release (α := Nat) ⟨128, [⟨some 42, some 7, true⟩], false, 0⟩ 8) =
      some [⟨none, none, false⟩] := by decide

-- src/prefix_cache_index.zig:138-172,740-747,790-792,818-846,857-873.
-- Abstract a stable covering lookup by its position, with 0 for miss.
-- Only the upper bound is needed, independent of QSA eligibility.
def cap (lookup : Nat → Nat) (shared prompt : Nat) :=
  if shared = prompt ∧ shared > 1 ∧ lookup shared = shared then shared-1 else shared

def finalLen (effective prompt : Nat) :=
  if effective = prompt ∧ effective > 1 then effective-1 else effective

theorem ram_safe (lookup : Nat → Nat) (le : ∀ n, lookup n ≤ n)
    {shared prompt : Nat} (hs : shared ≤ prompt) :
    let p := lookup (cap lookup shared prompt)
    p ≤ shared ∧ finalLen p prompt = p := by
  have := le shared
  have := le (shared-1)
  unfold cap finalLen
  dsimp only; split <;> split <;> omega

-- src/kv_disk_restore.zig:224-228 and src/kv_cache.zig:2032-2044.
theorem disk_safe {usable prompt p : Nat} (hp : 0 < p)
    (h : p ≤ min usable (prompt-1)) : p ≤ usable ∧ p < prompt := by omega

theorem clamp_exact {p stored : Nat} : min p stored = p ↔ p ≤ stored := by omega

theorem short_kv_witness : min 128 127 ≠ (128 : Nat) := by decide

end CacheBoundary
