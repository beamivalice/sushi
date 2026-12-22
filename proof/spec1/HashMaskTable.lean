import Std.Tactic.BVDecide

/-!
# Track 2 (`lean-spec1-bits`) — Part 2: `Decode.hashMask`, `spec1-w15` LUT, FP16 Bounds & Sign-Flip Bit-Tricks

Formal Lean 4.37.0 verification of:
1. `Decode.hashMask`, `codebook_tables.tableAt`, `tabledPairFor`, `Table.row`, `Rate.in`, and `Window.bits`/`fromBits`.
2. Two real counterexample proofs:
   - Bug in `src/trellis/expert_trellis.zig:1066-1076`: `as_spec1.hashMask` returns `none` (unwrapped via `.?`).
   - Contract gap in `src/trellis/expert_trellis.zig:282-285`: `Rate.in` accepts odd rates rejected by `Table.row`.
3. Complete bit-level verification of all 57 `spec1-w15` table rows (`codebook_tables.zig:113-173`):
   every multiplier is odd (injective over all 2^15 states and bijective mod 2^32) and every mask
   satisfies `(mask &&& 0x70007000) == 0`.
4. Exact IEEE-754 binary16 (FP16) value semantics (in exact integer dyadic units of 2^-24):
   - Zero NaN/Inf across all 2^15 (and all 2^32) codewords for all 57 `spec1-w15` rows.
   - Strict magnitude bounds: each half `< 2^-11`, sum `< 2^-10`, scaled weight `< 4.0`.
   - Exact zero-rounding proof for `EXL3_FOLD4096` (`* 4096 = * 2^12`).
5. `suh`/`svh` IEEE-754 sign-flip (`xor 0x8000`), BF16 `2^64` pre-scale bit-trick optimization
   (`kernels_source_i8.zig:279-282, 360-363, 457-460`), and FP16 magic-bias INT8 packing
   (`nax_wfrag_i8_k` `0.375h` vs `1536.0h`, `kernels_source_f16.zig:585-605`).

Source files modeled (read-only from `origin/main` `c64dbc6b7b`):
- `src/trellis/codebook_tables.zig`
- `src/trellis/expert_trellis.zig`
- `src/trellis/kernels_source_f16.zig`
- `src/trellis/kernels_source_i8.zig`
-/

namespace Sushi.Spec1.HashMaskTable

/-! ## 1. `Codebook`, `Window`, `Decode`, and `codebook_tables.zig` Model -/

inductive Codebook where
  | mul1 | mcg | alpha | spec1 | pair1 | std1
  deriving DecidableEq, Repr

def Codebook.tabledHashMask : Codebook → Bool
  | .spec1 | .std1 => true
  | _ => false

def Codebook.isHashMask (cb : Codebook) : Bool :=
  cb == .alpha || cb.tabledHashMask

inductive Window where
  | w16 | w8 | w9 | w10 | w11 | w12 | w13 | w14 | w15 | w18 | w16_18
  deriving DecidableEq, Repr

def Window.tag : Window → Nat
  | .w16 => 0 | .w8 => 1 | .w9 => 2 | .w10 => 3 | .w11 => 4
  | .w12 => 5 | .w13 => 6 | .w14 => 7 | .w15 => 8 | .w18 => 9 | .w16_18 => 10

def Window.bits? : Window → Option Nat
  | .w16_18 => none
  | .w18 => some 18
  | .w16 => some 16
  | w => some (w.tag + 7)

def Window.fromBits : Nat → Option Window
  | 18 => some .w18
  | 16 => some .w16
  | 8 => some .w8
  | 9 => some .w9
  | 10 => some .w10
  | 11 => some .w11
  | 12 => some .w12
  | 13 => some .w13
  | 14 => some .w14
  | 15 => some .w15
  | _ => none

def Window.mask (w : Window) : Option (BitVec 32) :=
  w.bits?.map fun b => BitVec.ofNat 32 ((1 <<< b) - 1)

theorem window_bits_fromBits_roundtrip :
    ([Window.w8, .w9, .w10, .w11, .w12, .w13, .w14, .w15, .w16, .w18].all fun w =>
      match w.bits? with
      | some b => Window.fromBits b == some w
      | none => false) = true := by
  decide

theorem window_w15_mask : Window.w15.mask = some 0x7FFF#32 := by
  decide

structure HashMask where
  mult : BitVec 32
  mask : BitVec 32
  deriving DecidableEq, Repr

def ALPHA : HashMask := { mult := 0x84CC1707#32, mask := 0x8FE08FC0#32 }
def STD1_PAIR : HashMask := { mult := 0x840C1F37#32, mask := 0x8FFE8FD0#32 }

/-- Exact 57 `(mult, mask)` rows of `spec1-w15` (`codebook_tables.zig:113-173`, `n = 16, 18, ..., 128`). -/
def w15Pairs : List HashMask :=
  [ { mult := 0x84d1cf89#32, mask := 0x8fe08947#32 } -- n = 16
  , { mult := 0x84c1cf49#32, mask := 0x8fe48a47#32 } -- n = 18
  , { mult := 0x84d1cfe9#32, mask := 0x8fe08a47#32 } -- n = 20
  , { mult := 0x84d1cfc9#32, mask := 0x8ff08b67#32 } -- n = 22
  , { mult := 0x84c1cf49#32, mask := 0x8fe08b47#32 } -- n = 24
  , { mult := 0x84c1cf99#32, mask := 0x8fa08b66#32 } -- n = 26
  , { mult := 0x862c1d37#32, mask := 0x8ff28c50#32 } -- n = 28
  , { mult := 0x84641fb7#32, mask := 0x8fa08c40#32 } -- n = 30
  , { mult := 0x846c1fa7#32, mask := 0x8fe08c80#32 } -- n = 32
  , { mult := 0x844c1fd7#32, mask := 0x8ffe8c98#32 } -- n = 34
  , { mult := 0x846c1fa7#32, mask := 0x8ffe8d10#32 } -- n = 36
  , { mult := 0x845c1f77#32, mask := 0x8ffa8e10#32 } -- n = 38
  , { mult := 0x843c1fa7#32, mask := 0x8ffe8e40#32 } -- n = 40
  , { mult := 0x843c1fa7#32, mask := 0x8ffe8e40#32 } -- n = 42
  , { mult := 0x842c1fc7#32, mask := 0x8fff8f00#32 } -- n = 44
  , { mult := 0x843c1fb7#32, mask := 0x8ffe8f10#32 } -- n = 46
  , { mult := 0x84181fb5#32, mask := 0x8fe08f80#32 } -- n = 48
  , { mult := 0x84081f75#32, mask := 0x8ffa8f72#32 } -- n = 50
  , { mult := 0x84081f75#32, mask := 0x8fd68fd0#32 } -- n = 52
  , { mult := 0x84241f27#32, mask := 0x8ffc8fc0#32 } -- n = 54
  , { mult := 0x84081f73#32, mask := 0x8fe08f80#32 } -- n = 56
  , { mult := 0x84081f75#32, mask := 0x8fbe8ff0#32 } -- n = 58
  , { mult := 0x3fed4cef#32, mask := 0x8fe08fe0#32 } -- n = 60
  , { mult := 0x3fed4cef#32, mask := 0x8fc18ff2#32 } -- n = 62
  , { mult := 0x3fed4cef#32, mask := 0x8ff08ff0#32 } -- n = 64
  , { mult := 0x3fed4cef#32, mask := 0x8fe28ff0#32 } -- n = 66
  , { mult := 0x3fed4cef#32, mask := 0x8fe08fe0#32 } -- n = 68
  , { mult := 0x80081b7b#32, mask := 0x8ff08fc8#32 } -- n = 70
  , { mult := 0x80081b7b#32, mask := 0x8ff48fc0#32 } -- n = 72
  , { mult := 0x400036cb#32, mask := 0x8f448fff#32 } -- n = 74
  , { mult := 0x400036cb#32, mask := 0x8fe48fff#32 } -- n = 76
  , { mult := 0x400036cb#32, mask := 0x8f448ff9#32 } -- n = 78
  , { mult := 0x8000387b#32, mask := 0x8fe08ff7#32 } -- n = 80
  , { mult := 0x8000387b#32, mask := 0x8fc08fee#32 } -- n = 82
  , { mult := 0x80003779#32, mask := 0x8fe88ffe#32 } -- n = 84
  , { mult := 0x80003779#32, mask := 0x8fc88ffc#32 } -- n = 86
  , { mult := 0x80003779#32, mask := 0x8fca8ffc#32 } -- n = 88
  , { mult := 0x80003779#32, mask := 0x8fcc8ffe#32 } -- n = 90
  , { mult := 0x80003879#32, mask := 0x8ffc8fef#32 } -- n = 92
  , { mult := 0x50003851#32, mask := 0x8ff98fff#32 } -- n = 94
  , { mult := 0xd0003751#32, mask := 0x8ff98fff#32 } -- n = 96
  , { mult := 0x50003851#32, mask := 0x8ff98ff6#32 } -- n = 98
  , { mult := 0xd0003931#32, mask := 0x8ff98fff#32 } -- n = 100
  , { mult := 0xd0003931#32, mask := 0x8ff98ffa#32 } -- n = 102
  , { mult := 0xd0003931#32, mask := 0x8ff48ffa#32 } -- n = 104
  , { mult := 0x300031b1#32, mask := 0x8ffb8ffc#32 } -- n = 106
  , { mult := 0x300031b1#32, mask := 0x8ffa8ffe#32 } -- n = 108
  , { mult := 0x300031b1#32, mask := 0x8ffb8ffc#32 } -- n = 110
  , { mult := 0xc00031f1#32, mask := 0x8ffe8ffa#32 } -- n = 112
  , { mult := 0x400031f1#32, mask := 0x8ffe8ffe#32 } -- n = 114
  , { mult := 0x400031f1#32, mask := 0x8ffe8ffe#32 } -- n = 116
  , { mult := 0x40003931#32, mask := 0x8ffc8ffc#32 } -- n = 118
  , { mult := 0x40003931#32, mask := 0x8ffc8ffc#32 } -- n = 120
  , { mult := 0x40003931#32, mask := 0x8ff88ffe#32 } -- n = 122
  , { mult := 0x40003931#32, mask := 0x8ff88ffc#32 } -- n = 124
  , { mult := 0x80003811#32, mask := 0x8ffc8ffc#32 } -- n = 126
  , { mult := 0x80003811#32, mask := 0x8ffc8ffc#32 } -- n = 128
  ]

theorem w15Pairs_length : w15Pairs.length = 57 := by decide

/-- Model of `codebook_tables.Table` metadata & indexing (`codebook_tables.zig:36-66, 104-109`). -/
structure TableMeta where
  name : String
  codebook : Codebook
  window : Window
  nLo : Nat
  rowCount : Nat
  deriving DecidableEq, Repr

def shippedTables : List TableMeta :=
  [ { name := "pair1-w16-v1", codebook := .pair1, window := .w16, nLo := 24, rowCount := 21 } -- 0
  , { name := "spec1-w15",    codebook := .spec1, window := .w15, nLo := 16, rowCount := 57 } -- 1
  , { name := "spec1-w16",    codebook := .spec1, window := .w16, nLo := 16, rowCount := 57 } -- 2
  , { name := "std1",         codebook := .std1,  window := .w15, nLo := 24, rowCount := 21 } -- 3
  ]

/-- `Table.row(rate)` index computation (`codebook_tables.zig:51-55`). -/
def TableMeta.rowIdx (t : TableMeta) (n : Nat) : Option Nat :=
  if n % 2 != 0 || n < t.nLo then none
  else
    let i := (n - t.nLo) / 2
    if i < t.rowCount then some i else none

/-- `Table.rates()` bitset (`codebook_tables.zig:62-66`): bit `n / 2` set for each row. -/
def TableMeta.ratesBitset (t : TableMeta) : BitVec 128 :=
  (List.range t.rowCount).foldl
    (fun acc i => acc ||| (1#128 <<< ((t.nLo + 2 * i) / 2)))
    0#128

/-- `Rate.in(set)` (`expert_trellis.zig:282-285`): tests bit `n / 2` (for `n / 2 < 128`). -/
def rateIn (n : Nat) (set : BitVec 128) : Bool :=
  ((set >>> (n / 2)) &&& 1#128) == 1#128

/-- `codebook_tables.tableAt(which, codebook)` (`codebook_tables.zig:261-266`). -/
def tableAt (which : Nat) (cb : Codebook) : Option TableMeta :=
  match shippedTables[which]? with
  | none => none
  | some t => if t.codebook == cb then some t else none

/-- `Decode.hashMask` row resolution (`expert_trellis.zig:237-243`, `codebook_tables.zig:269-274`). -/
structure DecodeCfg where
  codebook : Codebook
  window : Window := .w16
  table : Option Nat := none
  deriving DecidableEq, Repr

/-- Returns `some (tableIdx, rowIdx)` (or `some (0, 0)` for fixed `ALPHA`) iff `Decode.hashMask` succeeds. -/
def decodeHashMaskIdx (dec : DecodeCfg) (n : Nat) : Option (Nat × Nat) :=
  match dec.codebook with
  | .alpha => some (0, 0)
  | .spec1 | .std1 =>
    match dec.table with
    | none => none
    | some tid =>
      match tableAt tid dec.codebook with
      | none => none
      | some t =>
        if !t.codebook.tabledHashMask then none
        else (t.rowIdx n).map fun i => (tid, i)
  | _ => none

/-- Exact `spec1-w15` LUT indexing bounds: `rowIdx` succeeds iff `n` is even and `16 ≤ n ≤ 128`,
    and ALWAYS lands strictly inside `[0, 56]` (zero out-of-bounds LUT access). -/
theorem spec1_w15_lut_bounds (n : Nat) :
    let t := shippedTables[1]
    (∃ i, t.rowIdx n = some i) ↔ (n % 2 = 0 ∧ 16 ≤ n ∧ n ≤ 128) := by
  have ht : shippedTables[1] = { name := "spec1-w15", codebook := .spec1, window := .w15, nLo := 16, rowCount := 57 } := rfl
  simp only [ht, TableMeta.rowIdx]
  constructor
  · rintro ⟨i, hi⟩
    split at hi
    · cases hi
    · split at hi
      · simp_all; omega
      · cases hi
  · rintro ⟨heven, hlo, hhi⟩
    refine ⟨(n - 16) / 2, ?_⟩
    simp [heven, show ¬ n < 16 by omega, show (n - 16) / 2 < 57 by omega]

theorem spec1_w15_rowIdx_lt_57 (n i : Nat)
    (h : shippedTables[1].rowIdx n = some i) : i < 57 := by
  have ht : shippedTables[1] = { name := "spec1-w15", codebook := .spec1, window := .w15, nLo := 16, rowCount := 57 } := rfl
  simp only [ht, TableMeta.rowIdx] at h
  split at h
  · cases h
  · split at h
    · injection h with h'; omega
    · cases h

theorem decodeHashMask_spec1_bounds (tid n : Nat) :
    let dec : DecodeCfg := { codebook := .spec1, window := .w15, table := some tid }
    (decodeHashMaskIdx dec n).isSome = true ↔
      ((tid = 1 ∨ tid = 2) ∧ n % 2 = 0 ∧ 16 ≤ n ∧ n ≤ 128) := by
  dsimp only [decodeHashMaskIdx, tableAt]
  match tid with
  | 0 => simp [shippedTables]
  | 1 =>
    have ht : shippedTables[1]? = some { name := "spec1-w15", codebook := .spec1, window := .w15, nLo := 16, rowCount := 57 } := rfl
    simp only [ht, beq_self_eq_true, ite_true, Codebook.tabledHashMask, Bool.not_true, Bool.false_eq_true, ite_false, Option.isSome_map,
      true_or, true_and, TableMeta.rowIdx]
    constructor
    · intro h
      split at h
      · simp at h
      · split at h
        · simp_all; omega
        · simp at h
    · rintro ⟨heven, hlo, hhi⟩
      simp [heven, show ¬ n < 16 by omega, show (n - 16) / 2 < 57 by omega]
  | 2 =>
    have ht : shippedTables[2]? = some { name := "spec1-w16", codebook := .spec1, window := .w16, nLo := 16, rowCount := 57 } := rfl
    simp only [ht, beq_self_eq_true, ite_true, Codebook.tabledHashMask, Bool.not_true, Bool.false_eq_true, ite_false, Option.isSome_map,
      or_true, true_and, TableMeta.rowIdx]
    constructor
    · intro h
      split at h
      · simp at h
      · split at h
        · simp_all; omega
        · simp at h
    · rintro ⟨heven, hlo, hhi⟩
      simp [heven, show ¬ n < 16 by omega, show (n - 16) / 2 < 57 by omega]
  | 3 => simp [shippedTables]
  | k + 4 => simp [shippedTables]

/-! ## 2. Proved Counterexamples (Real Bug & Contract Gap in `origin/main`) -/

/-- **BUG #1 (`src/trellis/expert_trellis.zig:1066-1076`)**:
    The unit test `"exl3 std1 decodes as spec1 does with the same pair at every rate"` constructs
    `as_spec1 = .{ .codebook = .spec1, .window = .w15, .table = std1.table }` (`tid = 3`) and
    unwraps `as_spec1.hashMask(.{ .n = n }).?` for `n ∈ {24, 32, 40, 48, 64}`.
    Because `Decode.hashMask` calls `codebook_tables.tabledPairFor(3, .spec1, rate)` -> `tableAt(3, .spec1)`
    and `shipped[3].codebook == .std1 != .spec1`, `as_spec1.hashMask` ALWAYS returns `none` -> panic! -/
theorem bug_expert_exl3_1069_as_spec1_returns_none (n : Nat) :
    let as_spec1 : DecodeCfg := { codebook := .spec1, window := .w15, table := some 3 }
    decodeHashMaskIdx as_spec1 n = none := by
  simp [decodeHashMaskIdx, tableAt, shippedTables]

/-- **CONTRACT GAP #2 (`src/trellis/expert_trellis.zig:282-285`, `Rate.in`)**:
    `Rate.in` checks `(rates >> (n / 2)) & 1 == 1` without checking `n % 2 == 0`.
    Consequently, for every odd `n ∈ {17, 19, ..., 129}`, `Rate.in(spec1_w15.rates())` returns `true`
    even though `spec1_w15.row(.{ .n = n })` returns `none`! -/
theorem bug_rate_in_accepts_odd_rate_17 :
    let t := shippedTables[1]
    rateIn 17 t.ratesBitset = true ∧ t.rowIdx 17 = none := by
  decide

theorem rate_in_iff_rowIdx_when_even :
    (List.range 130).all (fun n =>
      if n % 2 == 0 then
        rateIn n shippedTables[1].ratesBitset == (shippedTables[1].rowIdx n).isSome
      else true) = true := by
  decide

/-! ## 3. Bit-Level Algebraic Properties of ALL 57 `spec1-w15` Rows -/

/-- Every one of the 57 `spec1-w15` multipliers is ODD (`mult & 1 == 1`), plus `std1` and `ALPHA`. -/
theorem spec1_w15_all_57_mult_odd :
    (w15Pairs.all fun hm => (hm.mult &&& 1#32) == 1#32) = true ∧
    (STD1_PAIR.mult &&& 1#32) = 1#32 ∧
    (ALPHA.mult &&& 1#32) = 1#32 := by
  decide

/-- Every one of the 57 `spec1-w15` masks (plus `std1` and `ALPHA`) clears exponent bits 14, 13, 12
    of BOTH 16-bit halves (`(mask & 0x70007000) == 0`), guaranteeing biased FP16 exponent `≤ 3`! -/
theorem spec1_w15_all_57_masks_exp_le_3 :
    (w15Pairs.all fun hm => (hm.mask &&& 0x70007000#32) == 0#32) = true ∧
    (STD1_PAIR.mask &&& 0x70007000#32) = 0#32 ∧
    (ALPHA.mask &&& 0x70007000#32) = 0#32 := by
  decide

/-- Every odd 32-bit multiplier induces an INJECTIVE (bijective) map `cw ↦ cw * mult (mod 2^32)`,
    so there are ZERO hash collisions across all `2^15 = 32768` W15 states prior to masking!
    Proved algebraically via `Nat.Coprime` (no SAT timeout!). -/
theorem odd_mult_injective (mult x y : BitVec 32)
    (hodd : mult &&& 1#32 = 1#32) (heq : x * mult = y * mult) : x = y := by
  have hm_odd : mult.toNat % 2 = 1 := by
    have h := congrArg BitVec.toNat hodd
    simp only [BitVec.toNat_and, BitVec.toNat_ofNat] at h
    have h1 : mult.toNat &&& (1 % 2 ^ 32) = mult.toNat % 2 := by
      simp [Nat.and_one_is_mod]
    omega
  have hcop2 : Nat.Coprime 2 mult.toNat := by
    unfold Nat.Coprime
    rw [Nat.gcd_rec, hm_odd]
    decide
  have hcop : Nat.Coprime (2 ^ 32) mult.toNat := hcop2.pow_left 32
  have hsub : (x - y) * mult = 0#32 := by
    have hdist : ∀ a b c : BitVec 32, (a - b) * c = a * c - b * c := fun a b c => by
      apply BitVec.eq_of_toNat_eq
      simp only [BitVec.toNat_mul, BitVec.toNat_sub]
      have ha := a.isLt; have hb := b.isLt; have hc := c.isLt
      have h1 : ((2 ^ 32 - b.toNat + a.toNat) % 2 ^ 32 * c.toNat) % 2 ^ 32 =
                ((2 ^ 32 - b.toNat + a.toNat) * c.toNat) % 2 ^ 32 := Nat.mod_mul_mod _ _ _
      rw [h1]
      have h2 : (2 ^ 32 - b.toNat + a.toNat) * c.toNat =
                (2 ^ 32 - b.toNat) * c.toNat + a.toNat * c.toNat := Nat.add_mul _ _ _
      rw [h2]
      have h3 : (2 ^ 32 - b.toNat) * c.toNat + b.toNat * c.toNat = 2 ^ 32 * c.toNat := by
        rw [← Nat.add_mul, Nat.sub_add_cancel (by omega)]
      have h4 : ((2 ^ 32 - b.toNat * c.toNat % 2 ^ 32 + a.toNat * c.toNat % 2 ^ 32) % 2 ^ 32) =
                ((2 ^ 32 - b.toNat * c.toNat % 2 ^ 32) + a.toNat * c.toNat) % 2 ^ 32 := by
        rw [Nat.add_mod_mod]
      rw [h4]
      have h5 : (2 ^ 32 - b.toNat) * c.toNat % 2 ^ 32 = (2 ^ 32 - b.toNat * c.toNat % 2 ^ 32) % 2 ^ 32 := by
        have hbc : b.toNat * c.toNat % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by decide)
        omega
      rw [Nat.add_mod, h5, ← Nat.add_mod]
    rw [hdist, heq, BitVec.sub_self]
  have hdvd : 2 ^ 32 ∣ (x - y).toNat * mult.toNat := by
    have := congrArg BitVec.toNat hsub
    simp only [BitVec.toNat_mul, BitVec.toNat_ofNat] at this
    exact Nat.dvd_of_mod_eq_zero this
  have hdvd_xy : 2 ^ 32 ∣ (x - y).toNat := hcop.dvd_of_dvd_mul_right hdvd
  have hlt : (x - y).toNat < 2 ^ 32 := (x - y).isLt
  have hzero : (x - y).toNat = 0 := by
    rcases hdvd_xy with ⟨k, hk⟩
    cases k with
    | zero => simpa using hk
    | succ k' =>
      have : 2 ^ 32 * (k' + 1) ≥ 2 ^ 32 := Nat.le_mul_of_pos_right _ (by omega)
      omega
  have hxy0 : x - y = 0#32 := BitVec.eq_of_toNat_eq hzero
  calc x = (x - y) + y := by bv_decide
    _ = 0#32 + y := by rw [hxy0]
    _ = y := by bv_decide

/-- Zero codeword ALWAYS hashes to zero (`+0.0h` + `+0.0h` = `+0.0h`) for every `(mult, mask)`. -/
theorem hashMask_zero_cw (hm : HashMask) :
    (0#32 * hm.mult) &&& hm.mask = 0#32 := by
  bv_decide

/-! ## 4. Exact IEEE-754 Binary16 (FP16) Semantics & Universal Bounds Over All 2^15 States -/

/-- IEEE-754 binary16 fields (`sign`, 5-bit `exp`, 10-bit `mant`). -/
def f16Sign (h : BitVec 16) : Bool := h.getLsbD 15
def f16Exp (h : BitVec 16) : Nat := ((h >>> 10) &&& 0x1F#16).toNat
def f16Mant (h : BitVec 16) : Nat := (h &&& 0x3FF#16).toNat

/-- Exact magnitude of a finite FP16 bit pattern (`exp < 31`) in integer units of `2^-24`:
    - `exp = 0` (zero or subnormal): `mant * 2^-24`
    - `exp ≥ 1` (normal): `(1024 + mant) * 2^(exp - 1) * 2^-24`. -/
def f16MagUnits (h : BitVec 16) : Nat :=
  let e := f16Exp h
  let m := f16Mant h
  if e = 0 then m else (1024 + m) * (2 ^ (e - 1))

/-- Exact signed value of a finite FP16 bit pattern in integer units of `2^-24`. -/
def f16ValUnits (h : BitVec 16) : Int :=
  if f16Sign h then -(f16MagUnits h : Int) else (f16MagUnits h : Int)

/-- **THEOREM (`masked_halves_exp_le_3`)**:
    For ANY `cw : BitVec 32` (covering all `2^15` W15 states AND all `2^16` W16 states) and ANY
    `(mult, mask)` with `(mask &&& 0x70007000) = 0` (satisfied by all 57 `spec1-w15` rows, `std1`, `ALPHA`):
    BOTH masked FP16 halves have biased exponent `≤ 3` (hence strictly `< 31`, NEVER NaN, NEVER Inf!). -/
theorem masked_halves_exp_le_3 (cw mult mask : BitVec 32)
    (hmask : mask &&& 0x70007000#32 = 0#32) :
    let pair := (cw * mult) &&& mask
    let lo : BitVec 16 := pair.truncate 16
    let hi : BitVec 16 := (pair >>> 16).truncate 16
    ((lo >>> 10) &&& 0x1F#16) ≤ 3#16 ∧ ((hi >>> 10) &&& 0x1F#16) ≤ 3#16 := by
  bv_decide

/-- **THEOREM (`f16_exp_le_3_mag_bound`)**:
    Any FP16 half with biased exponent `≤ 3` has magnitude `≤ 8188 * 2^-24 = 2047 * 2^-22 < 2^-11`. -/
theorem f16_exp_le_3_mag_bound (h : BitVec 16) (he : f16Exp h ≤ 3) :
    f16MagUnits h ≤ 8188 := by
  unfold f16MagUnits
  have hm : f16Mant h ≤ 1023 := by
    unfold f16Mant
    have : (h &&& 0x3FF#16) ≤ 0x3FF#16 := by bv_decide
    exact BitVec.le_def.mp this
  have he_cases : f16Exp h = 0 ∨ f16Exp h = 1 ∨ f16Exp h = 2 ∨ f16Exp h = 3 := by omega
  rcases he_cases with h0 | h1 | h2 | h3
  · simp [h0]; omega
  · simp [h1]; omega
  · simp [h2]; omega
  · simp [h3]; omega

/-- **THEOREM (`spec1_w15_universal_weight_bound`)**:
    Across ALL 2^15 codewords and ALL 57 `spec1-w15` rows (in fact ANY `(mult, mask)` with
    `(mask & 0x70007000) == 0`):
    - Neither half is NaN or Inf (`exp ≤ 3 < 31`).
    - Exact unscaled sum satisfies `|lo + hi| ≤ 16376 * 2^-24 = 2047 * 2^-21 < 2^-10`.
    - Exact `4096`-scaled weight satisfies `|4096 * (lo + hi)| ≤ 16376 * 2^-12 = 2047 * 2^-9 = 3.998046875 < 4.0`! -/
theorem spec1_w15_universal_weight_bound (cw mult mask : BitVec 32)
    (hmask : mask &&& 0x70007000#32 = 0#32) :
    let pair := (cw * mult) &&& mask
    let lo : BitVec 16 := pair.truncate 16
    let hi : BitVec 16 := (pair >>> 16).truncate 16
    f16Exp lo ≤ 3 ∧ f16Exp hi ≤ 3 ∧
    -16376 ≤ f16ValUnits lo + f16ValUnits hi ∧
    f16ValUnits lo + f16ValUnits hi ≤ 16376 := by
  have hexp := masked_halves_exp_le_3 cw mult mask hmask
  rcases hexp with ⟨hlo_bv, hhi_bv⟩
  have hlo_e : f16Exp (((cw * mult) &&& mask).truncate 16) ≤ 3 := BitVec.le_def.mp hlo_bv
  have hhi_e : f16Exp ((((cw * mult) &&& mask) >>> 16).truncate 16) ≤ 3 := BitVec.le_def.mp hhi_bv
  have hlo_m := f16_exp_le_3_mag_bound _ hlo_e
  have hhi_m := f16_exp_le_3_mag_bound _ hhi_e
  refine ⟨hlo_e, hhi_e, ?_, ?_⟩
  · unfold f16ValUnits; split <;> split <;> omega
  · unfold f16ValUnits; split <;> split <;> omega

/-- **THEOREM (`fold4096_exact_normal_fp16`)**:
    For EVERY nonzero FP16 sum `s` with `f16Exp s ≤ 4` (which holds for every `f16(lo + hi)`
    since `|lo + hi| < 2^-10`), multiplying `s` by `4096 = 2^12` is 100% EXACT in IEEE-754 FP16:
    there exists a NORMAL FP16 bit pattern `r` (`3 ≤ f16Exp r ≤ 16 < 31`, zero subnormals, zero
    overflow, zero rounding!) with `f16ValUnits r = 4096 * f16ValUnits s`!
    This formally certifies `EXL3_FOLD4096` (`kernel_source.zig:302-310, 328-334`). -/
theorem fold4096_exact_normal_fp16 (s : BitVec 16) (he : f16Exp s ≤ 4) (hnz : f16MagUnits s > 0) :
    ∃ (e' m' : Nat), 3 ≤ e' ∧ e' ≤ 16 ∧ m' < 1024 ∧
      (1024 + m') * (2 ^ (e' - 1)) = 4096 * f16MagUnits s := by
  unfold f16MagUnits at *
  by_cases h0 : f16Exp s = 0
  · -- Subnormal `s`: `0 < m < 1024`, `4096 * m = m * 2^12`. Normalize `m` by finding `k ∈ [0, 9]`
    -- with `2^k ≤ m < 2^(k+1)`, then `e' = k + 3 ∈ [3, 12]` and `1024 + m' = m * 2^(10 - k)`.
    simp only [h0, ite_true] at hnz ⊢
    let m := f16Mant s
    have hm_lt : m < 1024 := by
      dsimp only [m]; unfold f16Mant
      have : (s &&& 0x3FF#16) ≤ 0x3FF#16 := by bv_decide
      have hle := BitVec.le_def.mp this
      have h1023 : (0x3FF#16).toNat = 1023 := rfl
      omega
    -- Construct normalized `(e', m')` via finite case split on bit-length `k ∈ 0..9`.
    have hex : ∀ m : Nat, 0 < m → m < 1024 →
        ∃ e' m', 3 ≤ e' ∧ e' ≤ 12 ∧ m' < 1024 ∧ (1024 + m') * 2 ^ (e' - 1) = 4096 * m := by
      intro x hx0 hx1
      by_cases h512 : 512 ≤ x
      · exact ⟨12, 2 * x - 1024, by omega, by omega, by omega, by omega⟩
      by_cases h256 : 256 ≤ x
      · exact ⟨11, 4 * x - 1024, by omega, by omega, by omega, by omega⟩
      by_cases h128 : 128 ≤ x
      · exact ⟨10, 8 * x - 1024, by omega, by omega, by omega, by omega⟩
      by_cases h64 : 64 ≤ x
      · exact ⟨9, 16 * x - 1024, by omega, by omega, by omega, by omega⟩
      by_cases h32 : 32 ≤ x
      · exact ⟨8, 32 * x - 1024, by omega, by omega, by omega, by omega⟩
      by_cases h16 : 16 ≤ x
      · exact ⟨7, 64 * x - 1024, by omega, by omega, by omega, by omega⟩
      by_cases h8 : 8 ≤ x
      · exact ⟨6, 128 * x - 1024, by omega, by omega, by omega, by omega⟩
      by_cases h4 : 4 ≤ x
      · exact ⟨5, 256 * x - 1024, by omega, by omega, by omega, by omega⟩
      by_cases h2 : 2 ≤ x
      · exact ⟨4, 512 * x - 1024, by omega, by omega, by omega, by omega⟩
      · exact ⟨3, 1024 * x - 1024, by omega, by omega, by omega, by omega⟩
    rcases hex m hnz hm_lt with ⟨e', m', hlo, hhi, hm', heq⟩
    exact ⟨e', m', hlo, by omega, hm', heq⟩
  · -- Normal `s`: `1 ≤ e ≤ 4`. Adding `12` to exponent gives `13 ≤ e' ≤ 16`, same mantissa!
    simp only [h0, ite_false]
    have hm_lt : f16Mant s < 1024 := by
      unfold f16Mant
      have : (s &&& 0x3FF#16) ≤ 0x3FF#16 := by bv_decide
      have hle := BitVec.le_def.mp this
      have h1023 : (0x3FF#16).toNat = 1023 := rfl
      omega
    refine ⟨f16Exp s + 12, f16Mant s, by omega, by omega, hm_lt, ?_⟩
    have hpow : 2 ^ (f16Exp s + 12 - 1) = 4096 * 2 ^ (f16Exp s - 1) := by
      have hsub : f16Exp s + 12 - 1 = (f16Exp s - 1) + 12 := by omega
      rw [hsub, Nat.pow_add, Nat.mul_comm]
    rw [hpow]
    ac_rfl

/-! ## 5. `suh` / `svh` Sign-Flip Bit-Tricks (`xor 0x8000`) & BF16 Pre-Scale Optimization -/

/-- Exact IEEE-754 FP16 sign-flip bit-trick (`xor 0x8000`):
    - Flips ONLY bit 15 (`sign`), preserves `exp` and `mant` bit-for-bit.
    - Exact involution: `(h ^^^ 0x8000) ^^^ 0x8000 = h`.
    - Exact arithmetic negation on every finite FP16 value: `f16ValUnits (h ^^^ 0x8000) = -f16ValUnits h`. -/
theorem f16_xor_sign_fields (h : BitVec 16) :
    ((h ^^^ 0x8000#16) ^^^ 0x8000#16 = h) ∧
    (((h ^^^ 0x8000#16) >>> 10) &&& 0x1F#16 = (h >>> 10) &&& 0x1F#16) ∧
    ((h ^^^ 0x8000#16) &&& 0x3FF#16 = h &&& 0x3FF#16) ∧
    ((h ^^^ 0x8000#16) >>> 15 = (h >>> 15) ^^^ 1#16) := by
  bv_decide

theorem f16_xor_sign_negates (h : BitVec 16) :
    f16ValUnits (h ^^^ 0x8000#16) = -(f16ValUnits h) := by
  have hf := f16_xor_sign_fields h
  have hexp : f16Exp (h ^^^ 0x8000#16) = f16Exp h := by
    unfold f16Exp; rw [hf.2.1]
  have hmant : f16Mant (h ^^^ 0x8000#16) = f16Mant h := by
    unfold f16Mant; rw [hf.2.2.1]
  have hmag : f16MagUnits (h ^^^ 0x8000#16) = f16MagUnits h := by
    unfold f16MagUnits; rw [hexp, hmant]
  have hsign : f16Sign (h ^^^ 0x8000#16) = !(f16Sign h) := by
    unfold f16Sign
    simp
  unfold f16ValUnits
  rw [hmag, hsign]
  cases f16Sign h <;> simp

/-- Applying a Rademacher `suh`/`svh` sign bit (`s = sign_of_suh ∈ {0x0000, 0x8000}`) via XOR
    equals exact multiplication by `+1` or `-1` on all finite FP16 values. -/
theorem f16_suh_sign_xor (h s : BitVec 16) (hs : s = 0#16 ∨ s = 0x8000#16) :
    f16ValUnits (h ^^^ s) = (if s = 0#16 then f16ValUnits h else -(f16ValUnits h)) := by
  rcases hs with rfl | rfl
  · simp
  · simp [f16_xor_sign_negates]

/-- **Optimization O-7 (`bf16PreScaled` in `kernels_source_i8.zig:279-282, 360-363, 457-460` &
    `rate_groups_kernels.zig:1359`)**:
    In the normal branch (`0x0080 ≤ a < 0x0E00`, where `a = u & 0x7FFF` and `u < 0x10000`),
    Sushi computes:
      `((u & 0x8000u) << 16u) | ((a + 0x2000u) << 16u)`   (5 integer ops!)
    Because `a < 0x0E00` implies `a + 0x2000 < 0x2E00 < 0x8000` (zero carry into sign bit 15!),
    this is BIT-IDENTICAL to:
      `(u + 0x2000u) << 16u`                               (2 integer ops, vectorizable as `uint4`!)
    Moreover, the resulting FP32 bit pattern preserves the sign & 7-bit mantissa identically and
    adds exactly `+64` to the biased exponent (`exp' ∈ [65, 91] ⊂ [1, 254]`, exact `* 2^64`). -/
theorem bf16_prescale_opt_and_exact (u : BitVec 32)
    (hu16 : u &&& 0xFFFF0000#32 = 0#32)
    (hlo : 0x0080#32 ≤ (u &&& 0x7FFF#32))
    (hhi : (u &&& 0x7FFF#32) < 0x0E00#32) :
    let a := u &&& 0x7FFF#32
    let orig := ((u &&& 0x8000#32) <<< 16) ||| ((a + 0x2000#32) <<< 16)
    let opt := (u + 0x2000#32) <<< 16
    orig = opt ∧
    (opt >>> 31) = (u >>> 15) ∧
    ((opt >>> 23) &&& 0xFF#32) = ((u >>> 7) &&& 0xFF#32) + 64#32 ∧
    65#32 ≤ ((opt >>> 23) &&& 0xFF#32) ∧ ((opt >>> 23) &&& 0xFF#32) ≤ 91#32 ∧
    (opt &&& 0x7FFFFF#32) = ((u &&& 0x7F#32) <<< 16) := by
  bv_decide

/-! ## 6. FP16 Magic-Bias INT8 Weight Packing (`nax_wfrag_i8_k` / `nax_pack_i8_4`, `kernels_source_f16.zig:585-605`) -/

/-- Exact FP16 bit pattern of `1536 + r` (for `r ∈ [-127, 127]`, unfolded `bias = 1536.0h`)
    and `(1536 + r) * 2^-12` (folded `EXL3_FOLD4096` `bias = 0.375h`).
    - Unfolded: biased exponent = `25` (`0x6400`), mantissa = `(1536 + r) - 1024 = 512 + r ∈ [385, 639]`.
    - Folded (`EXL3_FOLD4096`): biased exponent = `13` (`0x3400`), EXACT SAME mantissa `512 + r`!
    In BOTH paths, the low byte `bits & 0xFF` equals `(r mod 256)` = exact two's complement `int8(r)`! -/
def fp16MagicUnfolded (r : Int) : BitVec 16 :=
  BitVec.ofNat 16 (25 * 1024 + (512 + r).toNat)

def fp16MagicFolded (r : Int) : BitVec 16 :=
  BitVec.ofNat 16 (13 * 1024 + (512 + r).toNat)

/-- **THEOREM (`nax_pack_i8_magic_bias_exact`)**:
    For EVERY integer `r` with `-127 ≤ r ≤ 127` (universally quantified!):
    1. `fp16MagicUnfolded r` (`bias = 1536.0h`) represents exact value `(1536 + r)`
       (`f16ValUnits = (1536 + r) * 2^24`).
    2. `fp16MagicFolded r` (`EXL3_FOLD4096`, `bias = 0.375h`) represents exact value `(1536 + r) * 2^-12`
       (`f16ValUnits = (1536 + r) * 2^12`).
    3. BOTH have identical low 8 bits equal to two's complement `BitVec.ofInt 8 r` (`int8(r)`),
       proving `nax_pack_i8_4` (`as_type<uchar4>(q).xz`) is bit-exact under BOTH `EXL3_FOLD4096=0`
       and `EXL3_FOLD4096=1`! -/
theorem nax_pack_i8_magic_bias_exact (r : Int) (hlo : -127 ≤ r) (hhi : r ≤ 127) :
    let u := fp16MagicUnfolded r
    let f := fp16MagicFolded r
    f16ValUnits u = (1536 + r) * (2 ^ 24) ∧
    f16ValUnits f = (1536 + r) * (2 ^ 12) ∧
    u.truncate 8 = BitVec.ofInt 8 r ∧
    f.truncate 8 = BitVec.ofInt 8 r := by
  let k : Nat := (512 + r).toNat
  have hk_eq : (k : Int) = 512 + r := by omega
  have hk_bounds : 385 ≤ k ∧ k ≤ 639 := by omega
  have hu_nat : (fp16MagicUnfolded r).toNat = 25 * 1024 + k := by
    unfold fp16MagicUnfolded; simp only [BitVec.toNat_ofNat]; omega
  have hf_nat : (fp16MagicFolded r).toNat = 13 * 1024 + k := by
    unfold fp16MagicFolded; simp only [BitVec.toNat_ofNat]; omega
  have hu_sign : f16Sign (fp16MagicUnfolded r) = false := by
    unfold f16Sign
    change (fp16MagicUnfolded r).toNat.testBit 15 = false
    rw [Nat.testBit_eq_decide_div_mod_eq, hu_nat]
    simp; omega
  have hf_sign : f16Sign (fp16MagicFolded r) = false := by
    unfold f16Sign
    change (fp16MagicFolded r).toNat.testBit 15 = false
    rw [Nat.testBit_eq_decide_div_mod_eq, hf_nat]
    simp; omega
  have hu_exp : f16Exp (fp16MagicUnfolded r) = 25 := by
    unfold f16Exp
    simp only [BitVec.toNat_and, BitVec.toNat_ushiftRight, BitVec.toNat_ofNat, hu_nat]
    rw [Nat.shiftRight_eq_div_pow]
    have hmask : (25 * 1024 + k) / 2 ^ 10 &&& 31 = (25 * 1024 + k) / 2 ^ 10 % 32 := by
      have : (31 : Nat) = 2 ^ 5 - 1 := by decide
      rw [this, Nat.and_two_pow_sub_one_eq_mod]
    have h31 : (31 : Nat) % 2 ^ 16 = 31 := by decide
    rw [h31, hmask]; omega
  have hf_exp : f16Exp (fp16MagicFolded r) = 13 := by
    unfold f16Exp
    simp only [BitVec.toNat_and, BitVec.toNat_ushiftRight, BitVec.toNat_ofNat, hf_nat]
    rw [Nat.shiftRight_eq_div_pow]
    have hmask : (13 * 1024 + k) / 2 ^ 10 &&& 31 = (13 * 1024 + k) / 2 ^ 10 % 32 := by
      have : (31 : Nat) = 2 ^ 5 - 1 := by decide
      rw [this, Nat.and_two_pow_sub_one_eq_mod]
    have h31 : (31 : Nat) % 2 ^ 16 = 31 := by decide
    rw [h31, hmask]; omega
  have hu_mant : f16Mant (fp16MagicUnfolded r) = k := by
    unfold f16Mant
    have hmask : (25 * 1024 + k) &&& 1023 = (25 * 1024 + k) % 1024 := by
      have : (1023 : Nat) = 2 ^ 10 - 1 := by decide
      rw [this, Nat.and_two_pow_sub_one_eq_mod]
    have h1023 : (1023 : Nat) % 2 ^ 16 = 1023 := by decide
    simp only [BitVec.toNat_and, BitVec.toNat_ofNat, hu_nat, h1023, hmask]
    omega
  have hf_mant : f16Mant (fp16MagicFolded r) = k := by
    unfold f16Mant
    have hmask : (13 * 1024 + k) &&& 1023 = (13 * 1024 + k) % 1024 := by
      have : (1023 : Nat) = 2 ^ 10 - 1 := by decide
      rw [this, Nat.and_two_pow_sub_one_eq_mod]
    have h1023 : (1023 : Nat) % 2 ^ 16 = 1023 := by decide
    simp only [BitVec.toNat_and, BitVec.toNat_ofNat, hf_nat, h1023, hmask]
    omega
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold f16ValUnits f16MagUnits
    rw [hu_sign, hu_exp, hu_mant]
    simp only [Bool.false_eq_true, ite_false, show (25 : Nat) ≠ 0 by omega]
    omega
  · unfold f16ValUnits f16MagUnits
    rw [hf_sign, hf_exp, hf_mant]
    simp only [Bool.false_eq_true, ite_false, show (13 : Nat) ≠ 0 by omega]
    omega
  · apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_setWidth, hu_nat, BitVec.toNat_ofInt]
    omega
  · apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_setWidth, hf_nat, BitVec.toNat_ofInt]
    omega

end Sushi.Spec1.HashMaskTable
