/-
  Track 5/8 (`lean-bill-qwen4`): Qwen4 KV-Offload 16 KiB Slab Layout, Bit-Packed Addressing,
  Static Admission Deadlock Freedom, Pool Sizing Monotonicity, and `u64`/`u32` Overflow Traps.

  Source files verified (read-only from `origin/main` @ `c64dbc6b7b`):
  - `src/qwen4/qwen4_slab_layout.zig:56-152` (`SlabLayout.init`, `packPhysBlk`, `unpackPhysBlk`, `logicalToPageSub`)
  - `src/kv_offload/types.zig:52-91, 145-162, 201-222` (`PageGeometry`, `autoSlabPoolBytes`, `HostPlan.compute`)
  - `src/qwen4/qwen4_bill.zig:446-521` (`slabLayoutOf`, `pageIndexBytesPerToken`, `pageGeometryFor`, `spillBytesPerRequest`)

  Zero `sorry`, zero `axiom`.
-/

import Std.Tactic.BVDecide

namespace KvOffloadSlab

/-! ## 1. Bit-Packed Physical Block Addressing (`qwen4_slab_layout.zig:135-144`) -/

def packPhysBlk (slab_id sub_blk : BitVec 32) : BitVec 32 :=
  (slab_id <<< 4) ||| (sub_blk &&& 0xF#32)

def unpackSlabId (phys_blk : BitVec 32) : BitVec 32 :=
  phys_blk >>> 4

def unpackSubBlk (phys_blk : BitVec 32) : BitVec 32 :=
  phys_blk &&& 0xF#32

/-- Exact bit-level round-trip bijection for all `slab_id < 2^28` and `sub_blk < 16`. -/
theorem packPhysBlk_roundtrip (slab_id sub_blk : BitVec 32)
    (hslab : slab_id < 0x10000000#32) (hsub : sub_blk < 16#32) :
    unpackSlabId (packPhysBlk slab_id sub_blk) = slab_id ∧
    unpackSubBlk (packPhysBlk slab_id sub_blk) = sub_blk := by
  unfold packPhysBlk unpackSlabId unpackSubBlk
  bv_decide

/-- Zero sentinel collision (`invalid_block = -1 = 0xFFFFFFFF#32`): whenever `slab_id < 2^28 - 1`
    or `sub_blk < 15`, `packPhysBlk` can never alias `invalid_block`. -/
theorem packPhysBlk_no_sentinel_collision (slab_id sub_blk : BitVec 32)
    (hslab : slab_id < 0x0FFFFFFF#32) (hsub : sub_blk < 16#32) :
    packPhysBlk slab_id sub_blk ≠ 0xFFFFFFFF#32 := by
  unfold packPhysBlk
  bv_decide

/-- `qwen4_slab_layout.zig:147-152`: `logicalToPageSub` is an exact bijection `ℕ ↔ ℕ × Fin blocks_per_slab`. -/
theorem logicalToPageSub_bijection (bps blk_id page_id sub_blk : Nat) (hbps : 0 < bps)
    (hsub : sub_blk < bps) :
    (blk_id / bps) * bps + (blk_id % bps) = blk_id ∧
    blk_id % bps < bps ∧
    (page_id * bps + sub_blk) / bps = page_id ∧
    (page_id * bps + sub_blk) % bps = sub_blk := by
  refine ⟨?_, Nat.mod_lt blk_id hbps, ?_, ?_⟩
  · have hdm := Nat.div_add_mod blk_id bps
    rw [Nat.mul_comm] at hdm
    exact hdm
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hbps, Nat.div_eq_of_lt hsub]
    omega
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hsub]

/-! ## 2. Release Slab Layout Plane Disjointness, Alignment, and `kv8` Fragmentation -/

def alignUp (x a : Nat) : Nat :=
  (x + a - 1) / a * a

structure SlabSpec where
  page_bytes : Nat
  blk_bytes : Nat
  blocks_per_slab : Nat
  page_tokens : Nat
  used_bytes : Nat
  k_q : Nat
  k_s : Nat
  k_b : Nat
  v_q : Nat
  v_s : Nat
  v_b : Nat
  q_len : Nat
  s_len : Nat

def buildSlab (hkv head_dim bits ratio : Nat) : SlabSpec :=
  let rows := hkv * ratio
  if bits = 16 then
    let plane := rows * head_dim * 2
    let v_q := alignUp plane 16
    let blk_bytes := alignUp (v_q + plane) 16
    let pb := if blk_bytes ≤ 16384 then 16384 else 32768
    let bps := min (pb / blk_bytes) 16
    { page_bytes := pb, blk_bytes := blk_bytes, blocks_per_slab := bps,
      page_tokens := bps * ratio, used_bytes := bps * blk_bytes,
      k_q := 0, k_s := 0, k_b := 0, v_q := v_q, v_s := 0, v_b := 0,
      q_len := plane, s_len := 0 }
  else
    let q_row := (head_dim * bits / 32) * 4
    let s_row := (head_dim / 64) * 2
    let qbytes := rows * q_row
    let sbytes := rows * s_row
    let k_q := 0
    let k_s := alignUp (k_q + qbytes) 16
    let k_b := alignUp (k_s + sbytes) 16
    let v_q := alignUp (k_b + sbytes) 16
    let v_s := alignUp (v_q + qbytes) 16
    let v_b := alignUp (v_s + sbytes) 16
    let blk_bytes := alignUp (v_b + sbytes) 16
    let pb := if blk_bytes ≤ 16384 then 16384 else 32768
    let bps := min (pb / blk_bytes) 16
    { page_bytes := pb, blk_bytes := blk_bytes, blocks_per_slab := bps,
      page_tokens := bps * ratio, used_bytes := bps * blk_bytes,
      k_q := k_q, k_s := k_s, k_b := k_b, v_q := v_q, v_s := v_s, v_b := v_b,
      q_len := qbytes, s_len := sbytes }

def slabValid (s : SlabSpec) : Bool :=
  s.used_bytes ≤ s.page_bytes &&
  1 ≤ s.blocks_per_slab && s.blocks_per_slab ≤ 16 &&
  s.blk_bytes % 16 == 0 &&
  s.k_q % 16 == 0 && s.v_q % 16 == 0 &&
  (if s.s_len == 0 then
    s.k_q + s.q_len ≤ s.v_q && s.v_q + s.q_len ≤ s.blk_bytes
  else
    s.k_s % 16 == 0 && s.k_b % 16 == 0 && s.v_s % 16 == 0 && s.v_b % 16 == 0 &&
    s.k_q + s.q_len ≤ s.k_s &&
    s.k_s + s.s_len ≤ s.k_b &&
    s.k_b + s.s_len ≤ s.v_q &&
    s.v_q + s.q_len ≤ s.v_s &&
    s.v_s + s.s_len ≤ s.v_b &&
    s.v_b + s.s_len ≤ s.blk_bytes)

/-- Machine-checked verification over all Qwen4 release geometries (`hkv ∈ {1, 2, 4}`, `D = 256`,
    `ratio = 4`, `bits ∈ {16, 8, 6, 4}`): every plane is 16B-aligned, strictly non-overlapping,
    contained in `[0, blk_bytes)`, and `used_bytes ≤ page_bytes`. -/
theorem release_slab_layouts_valid :
    ([1, 2, 4].all fun hkv =>
      [16, 8, 6, 4].all fun bits =>
        slabValid (buildSlab hkv 256 bits 4)) = true := by
  decide

/-- Exact internal fragmentation theorem on Qwen4 release (`hkv = 2, D = 256, ratio = 4`):
    - `BF16`: `0` B wasted / `16,384` B (`0.00%`)
    - `kv4`:  `256` B wasted / `16,384` B (`1.56%`)
    - `kv6`:  `3,072` B wasted / `16,384` B (`18.75%`)
    - `kv8`:  `3,328` B wasted / `16,384` B (`20.31%` — over 208 MiB wasted per 1 GiB pool!)
    Using a `32 KiB` slab for `kv8` packs `7` blocks (`30,464` B), slashing waste from `20.31%`
    down to `7.03%` (`2,304` B / `32,768` B) — reclaiming `> 135 MiB` per `1 GiB` seat! -/
theorem slab_kv8_fragmentation_and_32k_gain :
    let s16 := buildSlab 2 256 16 4
    let s8  := buildSlab 2 256 8 4
    let s6  := buildSlab 2 256 6 4
    let s4  := buildSlab 2 256 4 4
    -- Current 16 KiB slab utilization
    s16.used_bytes = 16384 ∧ s16.page_bytes - s16.used_bytes = 0 ∧
    s8.blk_bytes = 4352 ∧ s8.blocks_per_slab = 3 ∧ s8.page_bytes - s8.used_bytes = 3328 ∧
    s6.blk_bytes = 3328 ∧ s6.blocks_per_slab = 4 ∧ s6.page_bytes - s6.used_bytes = 3072 ∧
    s4.blk_bytes = 2304 ∧ s4.blocks_per_slab = 7 ∧ s4.page_bytes - s4.used_bytes = 256 ∧
    -- 32 KiB slab for kv8: 7 * 4352 = 30,464 B (waste drops from 3328/16384 = 20.31% to 2304/32768 = 7.03%)
    (32768 / s8.blk_bytes) = 7 ∧
    32768 - 7 * s8.blk_bytes = 2304 ∧
    -- Per 1 GiB (65,536 x 16 KiB slabs), 16 KiB kv8 wastes 218,103,808 B (~208 MiB),
    -- whereas 32 KiB kv8 wastes 75,497,472 B (~72 MiB) -> saves 142,606,336 B (136 MiB / seat)!
    65536 * 3328 - 32768 * 2304 = 142606336 := by
  decide

/-- Concrete `u32` overflow counterexample in `qwen4_slab_layout.zig:78-81`:
    The BF16 guard checks `plane <= maxInt(u32) / 2` (`2^31 - 1 = 0x7FFFFFFF`).
    At `plane = 0x7FFFFFFF`, `v_q = alignUp(0x7FFFFFFF, 16) = 0x80000000`,
    `v_q + plane = 0xFFFFFFFF`, and `alignUp(0xFFFFFFFF, 16)` computes `0xFFFFFFFF + 15`
    in `u32`, overflowing! -/
theorem slabLayout_bf16_alignUp_u32_overflow_counterexample :
    let u32_max := 4294967295
    let plane := u32_max / 2
    let v_q := alignUp plane 16
    plane ≤ u32_max / 2 ∧
    v_q + plane = u32_max ∧
    v_q + plane + 15 > u32_max := by
  unfold alignUp
  omega

/-! ## 3. `PageGeometry` Static Admission Deadlock Freedom & Overflow Analysis (`kv_offload/types.zig`) -/

structure PageGeometry where
  page_bytes : Nat
  page_tokens : Nat
  offloaded_layers : Nat
  pinned_tail_slabs_per_layer : Nat
  max_unique_pages_per_window : Nat
  max_pinned_windows : Nat

/-- `kv_offload/types.zig:66-68` -/
def activeTailSlabs (g : PageGeometry) (c : Nat) : Nat :=
  c * g.offloaded_layers * g.pinned_tail_slabs_per_layer

/-- `kv_offload/types.zig:72-75` -/
def requiredSlabs (g : PageGeometry) (c headroom : Nat) : Nat :=
  activeTailSlabs g c + c * g.max_unique_pages_per_window * g.max_pinned_windows + headroom

/-- `activeTailSlabs` NEVER overflows `u64` across the entire Zig field domains
    (`c : u32`, `offloaded_layers : u16`, `pinned_tail_slabs_per_layer : u8`):
    product is strictly `< 2^56 < 2^64`. -/
theorem activeTailSlabs_no_u64_overflow (c layers tails : Nat)
    (hc : c < 2^32) (hl : layers < 2^16) (ht : tails < 2^8) :
    c * layers * tails < 2^56 := by
  have h1 : c * layers < 2^32 * 2^16 := Nat.mul_lt_mul'' hc hl
  have h2 : c * layers * tails < (2^32 * 2^16) * 2^8 := Nat.mul_lt_mul'' h1 ht
  have h3 : (2^32 * 2^16) * 2^8 = 2^56 := by
    rw [← Nat.pow_add, ← Nat.pow_add]
  omega

/-- Static admission deadlock-freedom theorem (`kv_offload/types.zig:70-75`, `pool.zig:179-183`):
    If `n_slabs ≥ requiredSlabs g c headroom`, and at any instant the total pinned slabs
    held by `c` requests satisfy `pinned_tails ≤ activeTailSlabs g c` and
    `pinned_windows ≤ c * max_unique_pages_per_window * max_pinned_windows`, then at least
    `headroom` slabs remain unpinned and evictable/free (so allocation cannot deadlock when
    `headroom ≥ 1`). -/
theorem requiredSlabs_deadlock_free (g : PageGeometry) (c headroom n_slabs pinned_tails pinned_win : Nat)
    (hpool : requiredSlabs g c headroom ≤ n_slabs)
    (htails : pinned_tails ≤ activeTailSlabs g c)
    (hwin : pinned_win ≤ c * g.max_unique_pages_per_window * g.max_pinned_windows) :
    headroom ≤ n_slabs - (pinned_tails + pinned_win) := by
  unfold requiredSlabs at hpool
  omega

/-- Concrete `u64` overflow counterexample in `kv_offload/types.zig:73`:
    `window = @as(u64, c) * g.max_unique_pages_per_window * g.max_pinned_windows` uses
    non-saturating `*` on `u64`. Since `c : u32`, `max_unique : u32`, `max_pinned : u16`,
    the mathematical product reaches `2^80` and wraps `u64` (panic in Zig)! -/
theorem requiredSlabs_u64_overflow_counterexample :
    (0x80000000#64 : BitVec 64) * 0x80000000#64 * 4#64 = 0#64 := by
  rfl

theorem requiredSlabs_math_product_eq_2_64 :
    2^31 * 2^31 * 4 = 2^64 := by
  have h4 : (4 : Nat) = 2^2 := by decide
  rw [h4, ← Nat.pow_add, ← Nat.pow_add]

/-! ## 4. `autoSlabPoolBytes` Soundness, Alignment, Monotonicity & Overflow Trap
    (`kv_offload/types.zig:145-162`) -/

def autoLruHeadroom : Nat := 4
def autoWorkingSetNum : Nat := 12
def autoGranule : Nat := 64 * 1024 * 1024  -- 64 MiB
def autoSeatCap : Nat := 1024 * 1024 * 1024 -- 1 GiB
def autoRoomDivisor : Nat := 6

def alignDown (x p : Nat) : Nat :=
  if p = 0 then x else x - x % p

def autoSlabPoolBytes (g : PageGeometry) (max_conc avail_room override_bytes : Nat) : Nat :=
  if g.offloaded_layers = 0 ∨ g.page_bytes = 0 then 0
  else
    let conc := max max_conc 1
    let page := g.page_bytes
    let min_bytes := requiredSlabs g conc autoLruHeadroom * page
    if override_bytes ≠ 0 then
      max (alignDown override_bytes page) min_bytes
    else
      let window := conc * g.offloaded_layers * g.max_unique_pages_per_window
      let ws_slabs := window * autoWorkingSetNum
      let wanted := (ws_slabs + activeTailSlabs g conc + autoLruHeadroom) * page
      let seat_cap := conc * autoSeatCap
      let cap_raw := min (avail_room / autoRoomDivisor) seat_cap
      let cap := alignDown cap_raw page
      let rounded := alignUp wanted autoGranule
      max min_bytes (min rounded cap)

theorem alignDown_dvd (x p : Nat) (hp : 0 < p) : p ∣ alignDown x p := by
  unfold alignDown
  have hne : p ≠ 0 := by omega
  simp only [hne, ↓reduceIte]
  refine ⟨x / p, ?_⟩
  have hdm := Nat.div_add_mod x p
  omega

theorem alignUp_dvd_of_dvd (x a p : Nat) (h : p ∣ a) : p ∣ alignUp x a := by
  unfold alignUp
  rcases h with ⟨q, hq⟩
  refine ⟨((x + a - 1) / a) * q, ?_⟩
  calc ((x + a - 1) / a) * a
      = ((x + a - 1) / a) * (p * q) := by rw [hq]
    _ = p * (((x + a - 1) / a) * q) := by rw [Nat.mul_left_comm]

theorem dvd_min {p a b : Nat} (ha : p ∣ a) (hb : p ∣ b) : p ∣ min a b := by
  by_cases h : a ≤ b
  · rw [Nat.min_eq_left h]; exact ha
  · rw [Nat.min_eq_right (by omega)]; exact hb

theorem dvd_max {p a b : Nat} (ha : p ∣ a) (hb : p ∣ b) : p ∣ max a b := by
  by_cases h : a ≤ b
  · rw [Nat.max_eq_right h]; exact hb
  · rw [Nat.max_eq_left (by omega)]; exact ha

/-- `autoSlabPoolBytes` ALWAYS satisfies the static admission minimum (`≥ requiredSlabs * page_bytes`)
    and is ALWAYS an exact multiple of `page_bytes` (when `page_bytes ∣ 64 MiB`, e.g. `16 KiB` or `32 KiB`). -/
theorem autoSlabPoolBytes_sound_and_aligned (g : PageGeometry) (max_conc avail_room override_bytes : Nat)
    (hl : 0 < g.offloaded_layers) (hp : 0 < g.page_bytes) (hdiv : g.page_bytes ∣ autoGranule) :
    requiredSlabs g (max max_conc 1) autoLruHeadroom * g.page_bytes ≤
      autoSlabPoolBytes g max_conc avail_room override_bytes ∧
    g.page_bytes ∣ autoSlabPoolBytes g max_conc avail_room override_bytes := by
  unfold autoSlabPoolBytes
  have hnot0 : ¬(g.offloaded_layers = 0 ∨ g.page_bytes = 0) := by omega
  simp only [hnot0, ↓reduceIte]
  have hdvd_min : g.page_bytes ∣ requiredSlabs g (max max_conc 1) autoLruHeadroom * g.page_bytes :=
    ⟨requiredSlabs g (max max_conc 1) autoLruHeadroom, Nat.mul_comm ..⟩
  by_cases hov : override_bytes = 0
  · subst hov
    simp only [ne_eq, not_true_eq_false, ↓reduceIte]
    exact ⟨Nat.le_max_left ..,
      dvd_max hdvd_min (dvd_min (alignUp_dvd_of_dvd _ autoGranule g.page_bytes hdiv)
        (alignDown_dvd _ g.page_bytes hp))⟩
  · simp only [ne_eq, hov, not_false_eq_true, ↓reduceIte]
    exact ⟨Nat.le_max_right .., dvd_max (alignDown_dvd override_bytes g.page_bytes hp) hdvd_min⟩

/-- Monotonicity of `autoSlabPoolBytes` in `avail_room` (when `override_bytes = 0`). -/
theorem autoSlabPoolBytes_monotone_room (g : PageGeometry) (max_conc r1 r2 : Nat) (hr : r1 ≤ r2) :
    autoSlabPoolBytes g max_conc r1 0 ≤ autoSlabPoolBytes g max_conc r2 0 := by
  unfold autoSlabPoolBytes
  by_cases h0 : g.offloaded_layers = 0 ∨ g.page_bytes = 0
  · simp [h0]
  · simp only [h0, ↓reduceIte, ne_eq, not_true_eq_false]
    have hp : 0 < g.page_bytes := by omega
    have hdiv : r1 / autoRoomDivisor ≤ r2 / autoRoomDivisor := Nat.div_le_div_right hr
    have hmin : min (r1 / autoRoomDivisor) (max max_conc 1 * autoSeatCap) ≤
                min (r2 / autoRoomDivisor) (max max_conc 1 * autoSeatCap) := by omega
    have had : alignDown (min (r1 / autoRoomDivisor) (max max_conc 1 * autoSeatCap)) g.page_bytes ≤
               alignDown (min (r2 / autoRoomDivisor) (max max_conc 1 * autoSeatCap)) g.page_bytes := by
      unfold alignDown
      have hne : g.page_bytes ≠ 0 := by omega
      simp only [hne, ↓reduceIte]
      have h1 : min (r1 / autoRoomDivisor) (max max_conc 1 * autoSeatCap) -
                min (r1 / autoRoomDivisor) (max max_conc 1 * autoSeatCap) % g.page_bytes =
                (min (r1 / autoRoomDivisor) (max max_conc 1 * autoSeatCap) / g.page_bytes) * g.page_bytes := by
        have hdm := Nat.div_add_mod (min (r1 / autoRoomDivisor) (max max_conc 1 * autoSeatCap)) g.page_bytes
        rw [Nat.mul_comm] at hdm; omega
      have h2 : min (r2 / autoRoomDivisor) (max max_conc 1 * autoSeatCap) -
                min (r2 / autoRoomDivisor) (max max_conc 1 * autoSeatCap) % g.page_bytes =
                (min (r2 / autoRoomDivisor) (max max_conc 1 * autoSeatCap) / g.page_bytes) * g.page_bytes := by
        have hdm := Nat.div_add_mod (min (r2 / autoRoomDivisor) (max max_conc 1 * autoSeatCap)) g.page_bytes
        rw [Nat.mul_comm] at hdm; omega
      rw [h1, h2]
      exact Nat.mul_le_mul_right g.page_bytes (Nat.div_le_div_right hmin)
    have hmm : ∀ a b x y : Nat, x ≤ y → max a (min b x) ≤ max a (min b y) := by
      intro a b x y hxy; omega
    exact hmm _ _ _ _ had

/-- Concrete `u64` overflow counterexample in `kv_offload/types.zig:160`:
    `wanted` uses saturating `*|`, so on overflow `wanted` saturates to `u64::MAX = 2^64 - 1`.
    Then `std.mem.alignForward(u64, wanted, 64 MiB)` computes `wanted + (64 MiB - 1)` with
    non-saturating `+`, exceeding `u64::MAX` (overflow panic in Zig)! -/
theorem autoSlabPoolBytes_alignForward_u64_overflow_counterexample :
    (0xFFFFFFFFFFFFFFFF#64 : BitVec 64) + (0x04000000#64 - 1#64) = 0x03FFFFFE#64 := by
  decide

/-! ## 5. `spillBytesPerRequest` Saturation-Before-Division Undercount Counterexample
    (`kv_offload/types.zig:85`, `qwen4_bill.zig:516`) -/

/-- Concrete `u64` counterexample: `(ctx_tokens +| (page_tokens - 1)) / page_tokens`
    saturates `ctx_tokens +| 7` to `u64::MAX`, then divides by `8` giving `2^61 - 1`,
    under-counting by 1 page compared to exact `ceil((2^64 - 1) / 8) = 2^61`! -/
theorem spillBytesPerRequest_sat_undercount_counterexample :
    let u64_max := 2^64 - 1
    let page_tokens := 8
    let buggy_pages := min (u64_max + (page_tokens - 1)) u64_max / page_tokens
    let exact_pages := (u64_max - 1) / page_tokens + 1
    buggy_pages + 1 = exact_pages ∧ buggy_pages < exact_pages := by
  dsimp only
  have hpow : (2^64 : Nat) = 8 * 2^61 := by
    have h8 : (8 : Nat) = 2^3 := by decide
    rw [h8, ← Nat.pow_add]
  have hpos : 1 ≤ 2^61 := Nat.pow_pos (by decide)
  rw [hpow]
  generalize hp : 2^61 = p at hpos ⊢
  have h1 : min (8 * p - 1 + (8 - 1)) (8 * p - 1) = 8 * p - 1 := by omega
  rw [h1]
  have hbug : (8 * p - 1) / 8 = p - 1 := by
    have : 8 * p - 1 = 7 + (p - 1) * 8 := by omega
    rw [this, Nat.add_mul_div_right _ _ (by decide)]
    omega
  have hexact : (8 * p - 1 - 1) / 8 + 1 = p := by
    have : 8 * p - 1 - 1 = 6 + (p - 1) * 8 := by omega
    rw [this, Nat.add_mul_div_right _ _ (by decide)]
    omega
  omega

/-- Proven overflow-free exact `divCeil` replacement for all `1 ≤ ctx_tokens < 2^64`, `1 ≤ pt`:
    `(ctx_tokens - 1) / pt + 1` NEVER overflows `u64` and equals `divCeil ctx_tokens pt`. -/
theorem safe_divCeil_exact (ctx pt : Nat) (hctx : 1 ≤ ctx) (hpt : 1 ≤ pt) :
    (ctx - 1) / pt + 1 = (ctx + pt - 1) / pt := by
  have heq : ctx + pt - 1 = (ctx - 1) + 1 * pt := by omega
  rw [heq, Nat.add_mul_div_right _ _ hpt]

/-! ## 6. `HostPlan.compute` Exactness & `u32::MAX` Loop Wrap Counterexample
    (`kv_offload/types.zig:205-219`) -/

/-- Exact recursive specification of `HostPlan.compute`'s loop (`c = 1 .. requested_c`). -/
def hostPlanAdmittedLoop (g : PageGeometry) (n_slabs headroom : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 =>
    let prev := hostPlanAdmittedLoop g n_slabs headroom k
    if prev = k ∧ requiredSlabs g (k + 1) headroom ≤ n_slabs then k + 1 else prev

theorem requiredSlabs_monotone_c (g : PageGeometry) (headroom : Nat) {c1 c2 : Nat} (h : c1 ≤ c2) :
    requiredSlabs g c1 headroom ≤ requiredSlabs g c2 headroom := by
  unfold requiredSlabs activeTailSlabs
  have h1 : c1 * g.offloaded_layers * g.pinned_tail_slabs_per_layer ≤
            c2 * g.offloaded_layers * g.pinned_tail_slabs_per_layer :=
    Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ h)
  have h2 : c1 * g.max_unique_pages_per_window * g.max_pinned_windows ≤
            c2 * g.max_unique_pages_per_window * g.max_pinned_windows :=
    Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ h)
  omega

/-- Exactness theorem: `hostPlanAdmittedLoop` returns the exact largest `c ≤ requested_c`
    such that `requiredSlabs g c headroom ≤ n_slabs` (or `0` if even `c = 1` doesn't fit). -/
theorem hostPlanAdmitted_exact (g : PageGeometry) (n_slabs headroom requested_c : Nat) :
    let adm := hostPlanAdmittedLoop g n_slabs headroom requested_c
    adm ≤ requested_c ∧
    (0 < adm → requiredSlabs g adm headroom ≤ n_slabs) ∧
    (∀ c, 1 ≤ c → c ≤ requested_c → requiredSlabs g c headroom ≤ n_slabs → c ≤ adm) := by
  induction requested_c with
  | zero =>
    dsimp only [hostPlanAdmittedLoop]
    refine ⟨Nat.le_refl 0, fun h => by omega, fun c h1 h0 _ => by omega⟩
  | succ k ih =>
    rcases ih with ⟨hle, hfit, hmax⟩
    dsimp only [hostPlanAdmittedLoop]
    by_cases hcond : hostPlanAdmittedLoop g n_slabs headroom k = k ∧
        requiredSlabs g (k + 1) headroom ≤ n_slabs
    · rw [show (if hostPlanAdmittedLoop g n_slabs headroom k = k ∧
            requiredSlabs g (k + 1) headroom ≤ n_slabs then k + 1
            else hostPlanAdmittedLoop g n_slabs headroom k) = k + 1 by simp [hcond]]
      refine ⟨Nat.le_refl _, fun _ => hcond.2, fun c _ hck _ => hck⟩
    · rw [show (if hostPlanAdmittedLoop g n_slabs headroom k = k ∧
            requiredSlabs g (k + 1) headroom ≤ n_slabs then k + 1
            else hostPlanAdmittedLoop g n_slabs headroom k) =
            hostPlanAdmittedLoop g n_slabs headroom k by simp [hcond]]
      refine ⟨by omega, hfit, ?_⟩
      intro c hc1 hck hcfit
      by_cases hck_eq : c = k + 1
      · subst hck_eq
        -- Since `k + 1` fits, by monotonicity `k` fits too (if `k ≥ 1`), so `prev = k`!
        have hprev_eq : hostPlanAdmittedLoop g n_slabs headroom k = k := by
          cases k with
          | zero => rfl
          | succ m =>
            have hmk : requiredSlabs g (m + 1) headroom ≤ n_slabs :=
              Nat.le_trans (requiredSlabs_monotone_c g headroom (by omega)) hcfit
            have := hmax (m + 1) (by omega) (by omega) hmk
            omega
        exact absurd ⟨hprev_eq, hcfit⟩ hcond
      · exact hmax c hc1 (by omega) hcfit

/-- Concrete `u32` wrap/panic counterexample in `kv_offload/types.zig:205-209`:
    `while (c <= requested_c) : (c += 1)` overflows `c : u32` when `requested_c == maxInt(u32)`
    and `requiredSlabs(maxInt(u32)) <= n_slabs` (e.g. `offloaded_layers = 0` or `max_unique = 0`). -/
theorem hostPlan_u32_max_wrap_counterexample :
    (0xFFFFFFFF#32 : BitVec 32) + 1#32 = 0#32 := by
  rfl

end KvOffloadSlab
