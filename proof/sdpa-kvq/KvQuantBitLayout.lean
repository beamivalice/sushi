/-
  Sushi 59d2d65db. src/kv_quant.zig:189-226 and
  src/attn_kernels.zig:802-842. The code type enforces the width
  expected of q_val before widening. Bit zero stores the first code.
-/
import Std

namespace KvQuantBitLayout

abbrev Word := BitVec 32
abbrev Q4 := Fin 8 → BitVec 4
abbrev Q8 := Fin 4 → BitVec 8

-- A shuffle by k at a writing lane supplies the fragment k lanes later.
def pair4 (a b : BitVec 4) : Word := a.zeroExtend 32 ||| (b.zeroExtend 32 <<< 4)
def pair8 (a b : BitVec 8) : Word := a.zeroExtend 32 ||| (b.zeroExtend 32 <<< 8)
def halves (a b : Word) := a ||| (b <<< 16)

def pack4 (x : Q4) : Word :=
  halves (pair4 (x 0) (x 1) ||| (pair4 (x 2) (x 3) <<< 8))
         (pair4 (x 4) (x 5) ||| (pair4 (x 6) (x 7) <<< 8))

def pack8 (x : Q8) : Word := halves (pair8 (x 0) (x 1)) (pair8 (x 2) (x 3))

def unpack4 (w : Word) : Q4 := fun i => ((w >>> (i.val * 4)) &&& 15).truncate 4
def unpack8 (w : Word) : Q8 := fun i => ((w >>> (i.val * 8)) &&& 255).truncate 8

theorem read4_write (x : Q4) : unpack4 (pack4 x) = x := by
  funext i
  have h : i=0 ∨ i=1 ∨ i=2 ∨ i=3 ∨ i=4 ∨ i=5 ∨ i=6 ∨ i=7 := by omega
  rcases h with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> simp [unpack4, pack4, halves, pair4] <;>
    generalize x 0 = a, x 1 = b, x 2 = c, x 3 = d, x 4 = e, x 5 = f, x 6 = g, x 7 = j <;> bv_decide

theorem read8_write (x : Q8) : unpack8 (pack8 x) = x := by
  funext i
  have h : i=0 ∨ i=1 ∨ i=2 ∨ i=3 := by omega
  rcases h with rfl|rfl|rfl|rfl <;> simp [unpack8, pack8, halves, pair8] <;>
    generalize x 0 = a, x 1 = b, x 2 = c, x 3 = d <;> bv_decide

theorem write4_read (w : Word) : pack4 (unpack4 w) = w := by
  simp [pack4, unpack4, halves, pair4]
  bv_decide

theorem write8_read (w : Word) : pack8 (unpack8 w) = w := by
  simp [pack8, unpack8, halves, pair8]
  bv_decide

theorem independent4 (x y : Q4) (i : Fin 8) (h : x i = y i) :
    unpack4 (pack4 x) i = unpack4 (pack4 y) i := by rw [read4_write, read4_write, h]

theorem independent8 (x y : Q8) (i : Fin 4) (h : x i = y i) :
    unpack8 (pack8 x) i = unpack8 (pack8 y) i := by rw [read8_write, read8_write, h]

-- Direct GS=128 fragments versus the pairwise shuffle trees for GS=32,64.
def four (a b c d : BitVec 4) : Word :=
  a.zeroExtend 32 ||| (b.zeroExtend 32 <<< 4) |||
  (c.zeroExtend 32 <<< 8) ||| (d.zeroExtend 32 <<< 12)

theorem direct4 (x : Q4) : pack4 x =
    halves (four (x 0) (x 1) (x 2) (x 3)) (four (x 4) (x 5) (x 6) (x 7)) := by
  unfold pack4 halves four pair4
  generalize x 0 = a, x 1 = b, x 2 = c, x 3 = d, x 4 = e, x 5 = f, x 6 = g, x 7 = j
  bv_decide

theorem direct8 (x : Q8) : pack8 x =
    (x 0).zeroExtend 32 ||| ((x 1).zeroExtend 32 <<< 8) |||
    ((x 2).zeroExtend 32 <<< 16) ||| ((x 3).zeroExtend 32 <<< 24) := by
  unfold pack8 halves pair8
  generalize x 0 = a, x 1 = b, x 2 = c, x 3 = d
  bv_decide

theorem masked_nibble (w : Word) : ((w &&& 15).truncate 4).zeroExtend 32 = w &&& 15 := by
  bv_decide

theorem masked_byte (w : Word) : ((w &&& 255).truncate 8).zeroExtend 32 = w &&& 255 := by
  bv_decide

-- src/kv_quant_config.zig:89-97, src/kv_quant.zig:315-344,369-384.
def Bits (b : Nat) := b = 4 ∨ b = 8
def Group (g : Nat) := g = 32 ∨ g = 64 ∨ g = 128
def words (d b : Nat) := d*b/32
def dense (w b : Nat) := w*32/b
def lanes (g b : Nat) := (32/b)/(g/32)

theorem group_fills_words {g b d : Nat} (hg : Group g) (hb : Bits b) (hd : d%g = 0) :
    words d b = d/g * words g b ∧ d*b%32 = 0 ∧ dense (words d b) b = d ∧
    4 * words d b % 16 = 0 := by
  rcases hg with rfl|rfl|rfl <;> rcases hb with rfl|rfl <;> unfold dense words <;> omega

theorem packed_stride4 (d : Nat) : words d 4 = d/8 := by unfold words; omega
theorem packed_stride8 (d : Nat) : words d 8 = d/4 := by unfold words; omega

theorem ragged_loss : dense (words 65 4) 4 = 64 ∧ dense (words 65 8) 8 = 64 := by decide

-- Each writing lane starts at the first scalar of its word. Its entire
-- shuffle range stays in the 32-lane group. src/kv_quant.zig:156-157,194-225.
theorem writer {g b t : Nat} (hg : Group g) (hb : Bits b) (ht : t < 32)
    (hw : t % lanes g b = 0) :
    t / lanes g b < words g b ∧ t + lanes g b ≤ 32 ∧
    t * (g/32) = t / lanes g b * (32/b) := by
  rcases hg with rfl|rfl|rfl <;> rcases hb with rfl|rfl <;>
    unfold lanes at * <;> unfold words <;> omega

theorem every_word {g b j : Nat} (hg : Group g) (hb : Bits b) (hj : j < words g b) :
    let t := j * lanes g b
    t < 32 ∧ t % lanes g b = 0 ∧ t / lanes g b = j := by
  rcases hg with rfl|rfl|rfl <;> rcases hb with rfl|rfl <;>
    unfold words at hj <;> unfold lanes <;> omega

theorem unique_writer {g b t u : Nat} (hg : Group g) (hb : Bits b)
    (ht : t % lanes g b = 0) (hu : u % lanes g b = 0)
    (he : t / lanes g b = u / lanes g b) : t = u := by
  rcases hg with rfl|rfl|rfl <;> rcases hb with rfl|rfl <;> unfold lanes at * <;> omega

theorem lane_masks (t : BitVec 32) :
    ((t &&& 7) = 0 ↔ t % 8 = 0) ∧ ((t &&& 3) = 0 ↔ t % 4 = 0) ∧
    ((t &&& 1) = 0 ↔ t % 2 = 0) ∧ t >>> 3 = t / 8 ∧
    t >>> 2 = t / 4 ∧ t >>> 1 = t / 2 := by bv_decide

theorem chunk_reader {g b c : Nat} (hg : Group g) (hb : Bits b) (hc : c < g/8) :
    c*(8/(32/b)) + 8/(32/b) ≤ words g b ∧ c*8%g + 7 < g := by
  rcases hg with rfl|rfl|rfl <;> rcases hb with rfl|rfl <;> unfold words <;> omega

-- src/kv_quant.zig:139-147,180-196. All offsets count elements in
-- separate contiguous arrays, assuming products fit the target types.
def addr (row d b g group word : Nat) :=
  row * words d b + group * words g b + word

theorem flat_bound {r rows i stride : Nat} (hr : r < rows) (hi : i < stride) :
    r*stride+i < rows*stride := by
  have h := Nat.mul_le_mul_right stride hr
  rw [Nat.succ_mul] at h
  omega

theorem flat_injective {r s i j stride : Nat} (hi : i < stride) (hj : j < stride)
    (he : r*stride+i = s*stride+j) : r = s ∧ i = j := by
  have h : r = s := by
    apply Nat.le_antisymm
    · apply Classical.byContradiction
      intro h
      have := flat_bound (Nat.lt_of_not_ge h) hj
      omega
    · apply Classical.byContradiction
      intro h
      have := flat_bound (Nat.lt_of_not_ge h) hi
      omega
  subst s
  exact ⟨rfl, by omega⟩

theorem dst_bound {bh n cap off len t : Nat} (hh : bh < n)
    (ho : off ≤ cap) (hl : len ≤ cap-off) (ht : t < len) :
    bh*cap+(off+t) < n*cap := flat_bound hh (by omega)

theorem word_bound {g b d r rows i j : Nat} (hg : Group g) (hb : Bits b)
    (hd : d%g = 0) (hr : r < rows) (hi : i < d/g) (hj : j < words g b) :
    addr r d b g i j < rows * words d b := by
  unfold addr
  rw [Nat.add_assoc]
  apply flat_bound hr
  rw [(group_fills_words hg hb hd).1]
  exact flat_bound hi hj

theorem no_clobber {g b d r s i j u v : Nat} (hg : Group g) (hb : Bits b)
    (hd : d%g = 0) (hi : i < d/g) (hj : j < d/g)
    (hu : u < words g b) (hv : v < words g b)
    (he : addr r d b g i u = addr s d b g j v) : r = s ∧ i = j ∧ u = v := by
  unfold addr at he
  rw [Nat.add_assoc, Nat.add_assoc (s * _), (group_fills_words hg hb hd).1] at he
  obtain ⟨hr, hw⟩ := flat_injective (flat_bound hi hu) (flat_bound hj hv) he
  exact ⟨hr, flat_injective hu hv hw⟩

-- src/kv_cache.zig:826-832,1196-1200,1236-1238. One K or V triple,
-- per batch/head, T bytes per scale and bias. Excludes allocator padding.
def bytes (seq d b g T : Nat) := seq * (4 * words d b + 2 * T * (d/g))

theorem bytes_dim {d e : Nat} (h : d ≤ e) (seq b g T : Nat) :
    bytes seq d b g T ≤ bytes seq e b g T := by
  apply Nat.mul_le_mul_left
  exact Nat.add_le_add (Nat.mul_le_mul_left _ (Nat.div_le_div_right (Nat.mul_le_mul_right b h)))
    (Nat.mul_le_mul_left _ (Nat.div_le_div_right h))

theorem bytes_seq {s t : Nat} (h : s ≤ t) (d b g T : Nat) :
    bytes s d b g T ≤ bytes t d b g T := Nat.mul_le_mul_right _ h

theorem bytes_group {g k : Nat} (hp : 0 < g) (h : g ≤ k) (s d b T : Nat) :
    bytes s d b k T ≤ bytes s d b g T :=
  Nat.mul_le_mul_left _ (Nat.add_le_add_left (Nat.mul_le_mul_left _ (Nat.div_le_div_left h hp)) _)

theorem bytes_width (s d g T : Nat) : bytes s d 4 g T ≤ bytes s d 8 g T := by
  unfold bytes
  rw [packed_stride4, packed_stride8]
  apply Nat.mul_le_mul_left
  omega

theorem default_cost (n : Nat) :
    bytes 1 (64*n) 4 64 2 = 36*n ∧ bytes 1 (64*n) 8 64 2 = 68*n := by
  unfold bytes words
  omega

end KvQuantBitLayout
