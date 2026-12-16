/-
  Sushi 59d2d65db. src/qwen4/gdn_decode.zig:192-214,245-253,259-282,
  294-319,734,819-832. Stored words are bits, so equality includes NaNs.
  Fixed model weights, normalization and gate preparation are parameters.
  The state proof needs no reassociation or real-number identities.
-/
import Std
namespace SsmRollback

abbrev F := BitVec 32
abbrev B := BitVec 16
abbrev Vec := Fin 128 → F
abbrev Matrix (w heads : Nat) := Fin heads → Fin 128 → Fin 128 → BitVec w

structure Prepared where
  key : Vec
  value : Vec
  gate : F
  beta : F

-- dot includes lane-local accumulation and simd_sum. mac allows contraction.
structure Arithmetic (w : Nat) where
  supported : w = 16 ∨ w = 32
  load : BitVec w → F
  store : F → BitVec w
  mul : F → F → F
  sub : F → F → F
  dot : Vec → Vec → F
  mac : F → F → F → F

def recur {w heads : Nat} (op : Arithmetic w) (p : Fin heads → Prepared)
    (m : Matrix w heads) : Matrix w heads :=
  fun hv dv i =>
    let v := p hv
    let decayed : Vec := fun j => op.mul (op.load (m hv dv j)) v.gate
    let delta := op.mul (op.sub (v.value dv) (op.dot decayed v.key)) v.beta
    op.store (op.mac (decayed i) (v.key i) delta)

structure State (α σ : Type) where
  conv : List α
  ssm : σ

variable {α γ σ : Type}
abbrev Update (α γ σ : Type) := List α → γ → σ → σ

-- Input is one qkv row and its a,b side inputs. Only qkv is shifted.
def step (u : Update α γ σ) (s : State α σ) (x : α × γ) : State α σ :=
  let window := s.conv ++ [x.1]
  ⟨window.drop 1, u window x.2 s.ssm⟩

abbrev Row (hk hv : Nat) := Fin (2*hk*128 + hv*128) → B
abbrev Gates (hv : Nat) := (Fin hv → B) × (Fin hv → B)

def gdn {w hk hv : Nat} (op : Arithmetic w)
    (prepare : List (Row hk hv) → Gates hv → Fin hv → Prepared) :
    Update (Row hk hv) (Gates hv) (Matrix w hv) :=
  fun window ab => recur op (prepare window ab)

variable (u : Update α γ σ) (s : State α σ) (xs ys : List (α × γ))

def run := xs.foldl (step u) s

theorem append_run : run u s (xs ++ ys) = run u (run u s xs) ys :=
  List.foldl_append

theorem conv_closed : (run u s xs).conv =
    (s.conv ++ xs.map Prod.fst).drop xs.length := by
  induction xs generalizing s with
  | nil => simp [run]
  | cons a l ih =>
    change (run u (step u s a) l).conv = _
    rw [ih]
    change (List.drop 1 (s.conv ++ [a.1]) ++ l.map Prod.fst).drop l.length = _
    rw [← List.drop_append_of_le_length (by simp), List.drop_drop]
    simp [Nat.add_comm]

theorem width : (run u s xs).conv.length = s.conv.length := by
  simp [conv_closed]

-- src/ssm_cache.zig:346-360,452-467,1107-1116,1178-1214,1419-1428.
-- Project to a populated GDN layer. Position is maintained by the caller.
structure Checkpoint (α σ : Type) where
  pos : Nat
  conv : List α
  ssm : σ

def save (pos : Nat) (st : State α σ) : Checkpoint α σ := ⟨pos, st.conv, st.ssm⟩
def restore (dst : State α σ) (cp : Checkpoint α σ) :=
  { dst with conv := cp.conv, ssm := cp.ssm }

theorem roundtrip (pos : Nat) (dst : State α σ) :
    restore dst (save pos s) = s := rfl

theorem checkpoint_replay (pos k : Nat) :
    let cp := save pos s
    let after := run u s xs
    run u (restore after cp) (xs.take k) = run u s (xs.take k) := by
  exact congrArg (fun z => run u z (xs.take k)) (roundtrip s pos _)

theorem resume (pos k : Nat) :
    let cp := save (pos + k) (run u s (xs.take k))
    run u (restore (run u s xs) cp) (xs.drop k ++ ys) = run u s (xs ++ ys) := by
  change run u (run u s (xs.take k)) _ = _
  rw [← append_run, ← List.append_assoc, List.take_append_drop]

-- Fused fold capture stores T-1 post-token matrices, excluding the initial
-- and final states (gdn_decode.zig:304-309,1253,1363).
def capture :=
  (((xs.scanl (step u) s).drop 1).take (xs.length - 1)).map State.ssm

theorem capture_size : (capture u s xs).length = xs.length - 1 := by
  simp [capture]

theorem captured {a : Nat} (ha : a+1 < xs.length) :
    (capture u s xs)[a]? = some (run u s (xs.take (a+1))).ssm := by
  simp only [capture, List.getElem?_map, List.getElem?_take,
    List.getElem?_drop, List.getElem?_scanl]
  rw [ite_eq_left (by omega), ite_eq_left (by omega), Nat.add_comm 1]
  rfl

theorem final_absent : (capture u s xs)[xs.length - 1]? = none := by
  apply List.getElem?_eq_none
  simp [capture_size]

-- src/ssm_cache.zig:781-825. Reconstruct the pair from independent arrays.
def sliceConv (k : Nat) :=
  ((s.conv ++ xs.map Prod.fst).drop k).take s.conv.length

theorem slice_exact {k : Nat} (hk : k ≤ xs.length) :
    sliceConv s xs k = (run u s (xs.take k)).conv := by
  rw [conv_closed, List.length_take, Nat.min_eq_left hk, List.map_take]
  unfold sliceConv
  rw [List.take_drop, List.take_append, List.take_of_length_le (by omega),
    show k + s.conv.length - s.conv.length = k by omega]

def rollback (accepted : Nat) : Option (State α σ) :=
  (capture u s xs)[accepted]?.map (State.mk (sliceConv s xs (accepted+1)))

theorem partial_accept {a : Nat} (ha : a+1 < xs.length) :
    rollback u s xs a = some (run u s (xs.take (a+1))) := by
  rw [rollback, captured u s xs ha, slice_exact u s xs (by omega)]
  rfl

-- generate.zig:1675-1692. Full acceptance retains the live result.
def finish (a : Nat) :=
  if a+1 = xs.length then some (run u s xs) else rollback u s xs a

theorem all_accept_counts {a : Nat} (ha : a < xs.length) :
    finish u s xs a = some (run u s (xs.take (a+1))) := by
  unfold finish
  split
  · rw [List.take_of_length_le (by omega)]
  · exact partial_accept u s xs (by omega)

-- gdn_decode.zig:1119-1143 and ssm_cache.zig:719-721,770.
-- Rebuild qkv from the concatenation and zip with the saved gate rows.
def replay (k : Nat) :=
  let ci := s.conv ++ xs.map Prod.fst
  let pre : State α σ := ⟨ci.take 3, s.ssm⟩
  run u pre (((ci.drop 3).take k).zip ((xs.map Prod.snd).take k))

theorem replay_exact (h : s.conv.length = 3) (k : Nat) :
    replay u s xs k = run u s (xs.take k) := by
  unfold replay
  rw [← h]
  simp [← List.map_take]
  have hz (l : List (α × γ)) : (l.map Prod.fst).zip (l.map Prod.snd) = l := by
    induction l with
    | nil => rfl
    | cons p ps ih => simp [ih]
  rw [hz]

theorem replay_matches_capture (h : s.conv.length = 3) {a : Nat}
    (ha : a+1 < xs.length) :
    some (replay u s xs (a+1)) = rollback u s xs a := by
  rw [replay_exact u s xs h, partial_accept u s xs ha]

theorem verify_bounds {a T : Nat} (ht : T ≤ 9) (ha : a+1 < T) :
    a < T-1 ∧ 3+(a+1) ≤ 3+T ∧ a+1 ≤ 2147483647 ∧ 1+a < 2^32 := by omega

end SsmRollback

namespace SsmRollback
-- The fused geometry instantiated explicitly. A replay and a capture may
-- use different implementations if their stored transitions agree.
theorem equivalent_steps {α γ σ : Type} (u v : Update α γ σ)
    (same : ∀ window ab m, u window ab m = v window ab m)
    (s : State α σ) (xs : List (α × γ)) :
    run u s xs = run v s xs := by
  have h : u = v := by funext w a m; exact same w a m
  rw [h]

theorem gdn_recovery {w hk hv : Nat} (op : Arithmetic w)
    (prepare : List (Row hk hv) → Gates hv → Fin hv → Prepared)
    (s : State (Row hk hv) (Matrix w hv)) (xs : List (Row hk hv × Gates hv))
    (h : s.conv.length = 3) {a : Nat} (ha : a+1 < xs.length) :
    let u := gdn op prepare
    rollback u s xs a = some (run u s (xs.take (a+1))) ∧
      replay u s xs (a+1) = run u s (xs.take (a+1)) :=
  ⟨partial_accept _ _ _ ha, replay_exact _ _ _ h _⟩

-- src/qwen4/gdn_decode.zig:305-309. One matrix per partial position.
theorem matrix_offset {t T h H v lane i : Nat}
    (ht : t+1 < T) (hh : h < H) (hv : v < 128) (hl : lane < 32) (hi : i < 4) :
    t*(H*128*128) + (h*128+v)*128 + lane*4 + i < (T-1)*(H*128*128) := by
  have bound := Nat.mul_le_mul_right (H*128*128) (show t+1 ≤ T-1 by omega)
  rw [Nat.succ_mul] at bound
  omega

-- src/qwen4/qwen4_gdn.zig:569-588, qwen4_store.zig:394-402.
-- Compares logical capture payloads, independent of allocator rounding.
theorem trimmed_saving {T : Nat} (ht : 0 < T) (H bytes : Nat) :
    T*(H*128*128*bytes) - (T-1)*(H*128*128*bytes) = H*128*128*bytes := by
  cases T with
  | zero => omega
  | succ n => simp [Nat.succ_mul]
end SsmRollback

namespace SsmRollback
-- The physical stock output has T slots (qwen4_gdn.zig:4222-4225),
-- but only T-1 are populated (src/trunk_kernels.zig:71-92).
theorem stock_trim {α γ σ : Type} (u : Update α γ σ) (s : State α σ)
    (xs : List (α × γ)) (unused : σ) {a : Nat} (ha : a+1 < xs.length) :
    (capture u s xs ++ [unused])[a]? = some (run u s (xs.take (a+1))).ssm := by
  rw [List.getElem?_append_left (by rw [capture_size]; omega), captured _ _ _ ha]

-- src/ssm_cache.zig:817-825 computes km1 from the supplied verify length.
def restoreWindow {α : Type} (ci : List α) (T a : Nat) :=
  (ci.drop (1+a)).take (ci.length-T)

theorem restore_window_exact {α γ σ : Type} (u : Update α γ σ) (s : State α σ)
    (xs : List (α × γ)) {a : Nat} (ha : a < xs.length) :
    restoreWindow (s.conv ++ xs.map Prod.fst) xs.length a =
      (run u s (xs.take (a+1))).conv := by
  rw [← slice_exact _ _ _ (by omega)]
  simp [restoreWindow, sliceConv, Nat.add_comm 1]

theorem wrong_length_witness :
    restoreWindow [10,11,12,13,14,15,16] 3 0 = [11,12,13,14] ∧
    restoreWindow [10,11,12,13,14,15,16] 4 0 = [11,12,13] := by decide

end SsmRollback
