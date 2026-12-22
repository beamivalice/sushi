/-
  Sushi 59d2d65db. src/trellis/moe_i8_bn64.zig:35-49,64-113,146-162,
  kernels_source_i8.zig:913-933,964-1022,1074-1082,1142-1143.
  Nat coordinates assume address arithmetic fits. The 8×1 case instantiates
  the generic RPS=16 formulas, not the selected dense configuration.
-/
import Std

namespace NaxTileLayout

/-- Local coordinates within one 16×32 fragment. -/
def tile64 (sg r c : Nat) := (sg / 2 * 16 + r, sg % 2 * 32 + c)
def tile128 (sg r c : Nat) := (sg / 1 * 16 + r, sg % 1 * 32 + c)

theorem pack_mapping (sg : BitVec 32) :
    (sg >>> 1) * 16 = sg / 2 * 16 ∧
    (sg &&& 1) * 2 * 16 = sg % 2 * 32 := by bv_decide

theorem grid64 (s r c : Nat) (hs : s < 8) (hr : r < 16) (hc : c < 32) :
    let (i,j) := tile64 s r c
    i < 64 ∧ j < 64 ∧ (2*(i/16)+j/32, i%16, j%32) = (s,r,c) := by
  simp [tile64]
  omega

theorem cover64 (i j : Nat) (hi : i < 64) (hj : j < 64) :
    2*(i/16)+j/32 < 8 ∧ tile64 (2*(i/16)+j/32) (i%16) (j%32) = (i,j) := by
  simp [tile64]
  omega

theorem grid128 (s r c : Nat) (hs : s < 8) (hr : r < 16) (hc : c < 32) :
    let (i,j) := tile128 s r c
    i < 128 ∧ j < 32 ∧ (i/16, i%16, j%32) = (s,r,c) := by
  simp [tile128]
  omega

theorem cover128 (i j : Nat) (hi : i < 128) (hj : j < 32) :
    i/16 < 8 ∧ tile128 (i/16) (i%16) (j%32) = (i,j) := by
  simp [tile128]
  omega

-- src/trellis/kernels_source_f16.zig:606-609. Use the five variable lane bits.
def ox (l : BitVec 5) := (((l >>> 2) &&& 2) ||| (l &&& 1)) * 4
def oy (l : BitVec 5) := ((l >>> 2) &&& 4) ||| ((l >>> 1) &&& 3)

theorem origin_bounds (l : BitVec 5) :
    ox l ≤ 12 ∧ ox l % 4 = 0 ∧ oy l < 8 := by
  unfold ox oy
  bv_decide

theorem origin_unique (a b : BitVec 5) (hx : ox a = ox b) (hy : oy a = oy b) :
    a = b := by
  unfold ox at hx
  unfold oy at hy
  bv_decide

theorem origin_cover (x y : BitVec 5) (hx : x < 4) (hy : y < 8) :
    let l := (x &&& 1) ||| ((x &&& 2) <<< 2) ||| ((y &&& 3) <<< 1) ||| ((y &&& 4) <<< 2)
    ox l = x*4 ∧ oy l = y := by
  unfold ox oy
  bv_decide

-- src/trellis/moe_i8_bn64.zig:47-49,75-93,110-113.
-- Word indices, row-major [2][4][2][4][2][32].
def word (buf sub kh col part lane : Nat) :=
  (((((buf*4 + sub)*2 + kh)*4 + col)*2 + part)*32 + lane)

structure Valid (sub kh col part lane : Nat) : Prop where
  hsub : sub < 4
  hkh : kh < 2
  hcol : col < 4
  hpart : part < 2
  hlane : lane < 32

theorem bank_interval (b s k c p l : Nat) (h : Valid s k c p l) :
    2048*b ≤ word b s k c p l ∧ word b s k c p l < 2048*(b+1) := by
  cases h
  unfold word
  omega

theorem writer_inverse (b g c p l : Nat) (hb : b < 2) (hg : g < 8)
    (hc : c < 4) (hp : p < 2) (hl : l < 32) :
    let w := word b (g/2) (g%2) c p l
    w < 4096 ∧ (w/2048, w/256%8, w/64%4, w/32%2, w%32) = (b,g,c,p,l) := by
  simp [word]
  omega

theorem writer_cover (w : Nat) (hw : w < 4096) :
    let g := w/256%8
    w/2048 < 2 ∧ word (w/2048) (g/2) (g%2) (w/64%4) (w/32%2) (w%32) = w := by
  simp [word]
  omega

theorem reader_writer (g s k j p l : Nat) (hg : g < 8) (hs : s < 4)
    (hk : k < 2) (hj : j < 2) (hp : p < 2) (hl : l < 32) :
    let producer := 2*s+k
    g/2 < 4 ∧ producer < 8 ∧ producer/2 = s ∧ producer%2 = k ∧
      Valid s k ((g%2)*2+j) p l ∧ 4*k+2*j+p < 8 := by
  dsimp
  refine ⟨by omega, by omega, by omega, by omega, ⟨hs,hk,by omega,hp,hl⟩, by omega⟩

theorem parity (kb : BitVec 32) :
    ((kb &&& 1) ^^^ 1) = ((kb+1) &&& 1) ∧
    ((kb &&& 1) ^^^ 1) ≠ (kb &&& 1) := by bv_decide

theorem buffer_disjoint (kb s k c p l t u d q m : Nat)
    (h : Valid s k c p l) (h' : Valid t u d q m) :
    word (kb%2) s k c p l ≠ word ((kb+1)%2) t u d q m := by
  have := bank_interval (kb%2) _ _ _ _ _ h
  have hn := bank_interval ((kb+1)%2) _ _ _ _ _ h'
  omega

-- kernels_source_i8.zig:30,60-61,80-83,109-110 has no kh dimension.
def smallWord (b s g p l : Nat) := (((b*4+s)*4+g)*2+p)*32+l

theorem small_interval (b s g p l : Nat) (hs : s < 4) (hg : g < 4)
    (hp : p < 2) (hl : l < 32) :
    1024*b ≤ smallWord b s g p l ∧ smallWord b s g p l < 1024*(b+1) ∧
    smallWord b s g p l % 32 = l := by
  unfold smallWord
  omega

-- Clamp reads to the allocation, mask stores to the current expert run.
theorem clamped_read (base r rows : Nat) (h : 0 < rows) :
    min (base+r) (rows-1) < rows ∧
    (base+r < rows → min (base+r) (rows-1) = base+r) := by omega

theorem live_store (run n sg r rows : Nat) (h : run+n ≤ rows)
    (ha : sg < n) (hr : r < min 16 (n-sg)) :
    run+sg+r < run+n ∧ run+sg+r < rows ∧
    min (run+sg+r) (rows-1) = run+sg+r := by omega

theorem dense_clamp (row rows r : Nat) (ha : row < rows) :
    row + min r (rows-1-row) = min (row+r) (rows-1) ∧
    row + min r (rows-1-row) < rows := by omega

theorem dense_scale_offset (r kb : Nat) :
    (r * (kb*128)) / 128 = r*kb := by
  rw [← Nat.mul_assoc]
  omega

-- moe_i8_bn64.zig:346-356 and expert_trellis_kernels.zig:1702-1704.
theorem full_bn64 (n t c : Nat) (hn : n%64 = 0) (ht : t < n/64) (hc : c < 64) :
    t*64+c < n := by omega

theorem full_bn32 (n t c : Nat) (hn : n%32 = 0) (ht : t < n/32) (hc : c < 32) :
    t*32+c < n := by omega

theorem guarded_vector (n col : Nat) (hn : n%4 = 0) (hc : col%4 = 0)
    (h : col < n) : col+3 < n := by omega

theorem partial_column_hazards :
    (64 < (65 : Nat) ∧ ¬ 64+3 < (65 : Nat)) ∧
    (64 < (96 : Nat) ∧ 64+2*16 ≥ (96 : Nat) ∧ 96%64 ≠ 0) := by decide

-- The actual dense 128×32 kernel uses four 32-row groups, each covering
-- two 16-row passes (kernels_source_i8.zig:142-178,222-259).
theorem dense128_refinement (g pass r c : Nat) (hg : g < 4) (hp : pass < 2)
    (hr : r < 16) (hc : c < 32) :
    2*g+pass < 8 ∧ tile128 (2*g+pass) r c = (32*g+16*pass+r,c) ∧
    (32*g+16*pass+r)/32 = g ∧ (32*g+16*pass+r)/16%2 = pass ∧ c < 32 := by
  simp [tile128]
  omega

theorem small_disjoint (kb s g p l t f q m : Nat)
    (hs : s < 4) (hg : g < 4) (hp : p < 2) (hl : l < 32)
    (ht : t < 4) (hf : f < 4) (hq : q < 2) (hm : m < 32) :
    smallWord (kb%2) s g p l ≠ smallWord ((kb+1)%2) t f q m := by
  have := small_interval (kb%2) _ _ _ _ hs hg hp hl
  have hn := small_interval ((kb+1)%2) _ _ _ _ ht hf hq hm
  omega

end NaxTileLayout
