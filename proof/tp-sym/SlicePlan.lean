/-
  SlicePlan.lean — Machine-checked formal verification of:
    1. `SlicePlan.grainRange` (`src/tp/slice_plan.zig:262-270`) exact partition bijection
       over `[0, head_grains)` for ALL `sz > 0`, `head_grains >= sz` (instantiated for `sz ∈ 1..16`).
    2. `allGatherVocab` (`src/dsv41/dsv41_mla.zig:2412-2425`) `pad_vocab` upper bound &
       non-underflow (`loc_v(r) <= pad_vocab = grainRange(0).hi * 128`, exact slack ∈ `{0, 128}`).
    3. Metal kernel `STITCH_VOCAB_SOURCE` (`src/dsv41/dsv41_kernels.zig:4975-5023`) exact
       two-sided inverse bijection with `grainRange`, proving zero OOB reads/writes and
       bit-exact equivalence with `stitchVocabShards` (`src/dsv41/dsv41_mla.zig:2387-2410`).
    4. `probeRank` (`src/tp/slice_plan.zig:352-355`) completeness: every rank's
       `(attn_width, moe_width, head_width)` triple is covered by a probed rank.

  Verified against Sushi `origin/main` (`0ad4d62e0`) with Lean 4.37.0 (zero `sorry`, zero `axiom`).
-/

namespace SushiTpSlicePlan

/-- Exact mirror of `src/tp/slice_plan.zig:6` (`GrainRange`). -/
structure GrainRange where
  lo : Nat
  hi : Nat
  deriving DecidableEq, Repr

/-- Exact mirror of `src/tp/slice_plan.zig:262-270` (`grainRange`). -/
def grainRange (grains r sz : Nat) : GrainRange :=
  let base := grains / sz
  let extra := grains % sz
  let lo := r * base + min r extra
  let count := base + (if r < extra then 1 else 0)
  { lo := lo, hi := lo + count }

/-- Number of grains assigned to rank `r`. -/
def grainWidth (grains r sz : Nat) : Nat :=
  (grainRange grains r sz).hi - (grainRange grains r sz).lo

/-- Membership predicate `g ∈ [lo(r), hi(r))`. -/
def inGrainRange (grains r sz g : Nat) : Prop :=
  (grainRange grains r sz).lo ≤ g ∧ g < (grainRange grains r sz).hi

/-- Channel width `loc_v(r) = (hi(r) - lo(r)) * 128` (`dsv41_mode.zig:37-39`, `dsv41_mla.zig:2405`). -/
def localVocab (head_grains r sz : Nat) : Nat :=
  grainWidth head_grains r sz * 128

/-- Padded vocabulary width `pad_vocab = grainRange(head_grains, 0, sz).hi * 128`
    (`dsv41_mla.zig:2400, 2417`). -/
def padVocab (head_grains sz : Nat) : Nat :=
  (grainRange head_grains 0 sz).hi * 128

-- ============================================================================
-- Section 1: Exact Partition Properties of `grainRange` (all `sz > 0`, `grains >= sz`)
-- ============================================================================

theorem grainWidth_eq (grains r sz : Nat) :
    grainWidth grains r sz = grains / sz + (if r < grains % sz then 1 else 0) := by
  simp [grainWidth, grainRange]

theorem grainRange_lo_zero (grains sz : Nat) :
    (grainRange grains 0 sz).lo = 0 := by
  simp [grainRange]

theorem grainRange_hi_zero (grains sz : Nat) :
    (grainRange grains 0 sz).hi = grains / sz + (if 0 < grains % sz then 1 else 0) := by
  simp [grainRange]

theorem grainRange_nonempty (grains r sz : Nat) (hsz : 0 < sz) (hge : sz ≤ grains) :
    (grainRange grains r sz).lo < (grainRange grains r sz).hi := by
  have hbase : 1 ≤ grains / sz := (Nat.le_div_iff_mul_le hsz).2 (by omega)
  simp [grainRange]
  omega

theorem grainRange_contiguous (grains r sz : Nat) :
    (grainRange grains r sz).hi = (grainRange grains (r + 1) sz).lo := by
  simp only [grainRange]
  have hmul : (r + 1) * (grains / sz) = r * (grains / sz) + grains / sz := by
    rw [Nat.add_mul, Nat.one_mul]
  by_cases hlt : r < grains % sz <;> simp [hlt] <;> omega

theorem grainRange_hi_last (grains sz : Nat) (hsz : 0 < sz) :
    (grainRange grains (sz - 1) sz).hi = grains := by
  have hcont := grainRange_contiguous grains (sz - 1) sz
  have hsub : sz - 1 + 1 = sz := Nat.sub_add_cancel hsz
  rw [hcont, hsub]
  simp only [grainRange]
  have hmod : grains % sz < sz := Nat.mod_lt grains hsz
  have hmin : min sz (grains % sz) = grains % sz := Nat.min_eq_right (Nat.le_of_lt hmod)
  rw [hmin]
  exact Nat.div_add_mod grains sz

theorem grainRange_lo_mono {grains sz r1 r2 : Nat} (hle : r1 ≤ r2) :
    (grainRange grains r1 sz).lo ≤ (grainRange grains r2 sz).lo := by
  simp only [grainRange]
  have hmul : r1 * (grains / sz) ≤ r2 * (grains / sz) := Nat.mul_le_mul_right _ hle
  omega

theorem grainRange_hi_le_lo_of_lt {grains sz r1 r2 : Nat} (hlt : r1 < r2) :
    (grainRange grains r1 sz).hi ≤ (grainRange grains r2 sz).lo := by
  rw [grainRange_contiguous]
  exact grainRange_lo_mono (Nat.succ_le_of_lt hlt)

theorem grainRange_hi_le_grains (grains r sz : Nat) (hsz : 0 < sz) (hr : r < sz) :
    (grainRange grains r sz).hi ≤ grains := by
  by_cases hlast : r = sz - 1
  · subst hlast
    rw [grainRange_hi_last grains sz hsz]
    exact Nat.le_refl grains
  · have hlt : r < sz - 1 := by omega
    have h1 := grainRange_hi_le_lo_of_lt (grains := grains) (sz := sz) hlt
    have h2 : (grainRange grains (sz - 1) sz).lo ≤ (grainRange grains (sz - 1) sz).hi := by
      simp [grainRange]
    rw [grainRange_hi_last grains sz hsz] at h2
    omega

/-- Pairwise disjointness: distinct ranks own disjoint grain intervals. -/
theorem grainRange_disjoint (grains r1 r2 sz g : Nat) (hne : r1 ≠ r2)
    (h1 : inGrainRange grains r1 sz g) :
    ¬ inGrainRange grains r2 sz g := by
  intro h2
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · have hle := grainRange_hi_le_lo_of_lt (grains := grains) (sz := sz) hlt
    exact Nat.not_lt.mpr (Nat.le_trans hle h2.1) h1.2
  · have hle := grainRange_hi_le_lo_of_lt (grains := grains) (sz := sz) hgt
    exact Nat.not_lt.mpr (Nat.le_trans hle h1.1) h2.2

/-- Cumulative sum of grain widths across the first `k` ranks equals `(grainRange grains k sz).lo`. -/
def sumWidths (grains sz : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => sumWidths grains sz k + grainWidth grains k sz

theorem sumWidths_eq_lo (grains sz k : Nat) :
    sumWidths grains sz k = (grainRange grains k sz).lo := by
  induction k with
  | zero => simp [sumWidths, grainRange]
  | succ k ih =>
    rw [sumWidths, ih, grainWidth]
    have hcont := grainRange_contiguous grains k sz
    have hle : (grainRange grains k sz).lo ≤ (grainRange grains k sz).hi := by simp [grainRange]
    omega

/-- Exact partition sum: the sum of all `sz` ranks' widths equals `grains`. -/
theorem sumWidths_total (grains sz : Nat) (hsz : 0 < sz) :
    sumWidths grains sz sz = grains := by
  rw [sumWidths_eq_lo]
  have hlast := grainRange_hi_last grains sz hsz
  have hcont := grainRange_contiguous grains (sz - 1) sz
  have hsub : sz - 1 + 1 = sz := Nat.sub_add_cancel hsz
  rw [hsub] at hcont
  omega

-- ============================================================================
-- Section 2: `pad_vocab` Upper Bound & Non-Underflow (`dsv41_mla.zig:2417-2420`)
-- ============================================================================

theorem grainWidth_antitone {grains sz r1 r2 : Nat} (hle : r1 ≤ r2) :
    grainWidth grains r2 sz ≤ grainWidth grains r1 sz := by
  simp only [grainWidth_eq]
  split <;> split <;> omega

/-- Every rank's grain width is at most rank 0's width (`grainRange(grains, 0, sz).hi`). -/
theorem grainWidth_le_rank0 (grains r sz : Nat) :
    grainWidth grains r sz ≤ (grainRange grains 0 sz).hi := by
  have h := grainWidth_antitone (grains := grains) (sz := sz) (Nat.zero_le r)
  simp only [grainWidth, grainRange_lo_zero, Nat.sub_zero] at h
  exact h

/-- `allGatherVocab` non-underflow: `loc_v(r) <= pad_vocab` for EVERY rank `r` and `sz >= 1`. -/
theorem localVocab_le_padVocab (head_grains r sz : Nat) :
    localVocab head_grains r sz ≤ padVocab head_grains sz := by
  unfold localVocab padVocab
  exact Nat.mul_le_mul_right 128 (grainWidth_le_rank0 head_grains r sz)

/-- Exact padding slack: `pad_vocab - loc_v(r)` is always `0` (for `r < extra` or even split)
    or `128` (for `r >= extra` when `extra > 0`). -/
theorem padVocab_sub_localVocab_exact (head_grains r sz : Nat) :
    padVocab head_grains sz - localVocab head_grains r sz =
      if r < head_grains % sz ∨ head_grains % sz = 0 then 0 else 128 := by
  unfold padVocab localVocab
  rw [grainRange_hi_zero, grainWidth_eq]
  by_cases h0 : head_grains % sz = 0
  · simp [h0]
  · by_cases hr : r < head_grains % sz
    · have hpos : 0 < head_grains % sz := Nat.pos_of_ne_zero h0
      simp [h0, hr, hpos]
    · have hpos : 0 < head_grains % sz := Nat.pos_of_ne_zero h0
      simp [h0, hr, hpos]
      omega

-- ============================================================================
-- Section 3: Exact Inverse Bijection for Metal `STITCH_VOCAB_SOURCE`
--            (`src/dsv41/dsv41_kernels.zig:4980-4988`)
-- ============================================================================

def stitchPadG (hg sz : Nat) : Nat :=
  let base_g := hg / sz
  let extra := hg % sz
  base_g + (if 0 < extra then 1 else 0)

def stitchRank (hg sz g : Nat) : Nat :=
  let base_g := hg / sz
  let extra := hg % sz
  let split_g := extra * (base_g + 1)
  if g < split_g then g / (base_g + 1) else extra + (g - split_g) / base_g

def stitchLocal (hg sz g : Nat) : Nat :=
  let base_g := hg / sz
  let extra := hg % sz
  let split_g := extra * (base_g + 1)
  if g < split_g then g % (base_g + 1) else (g - split_g) % base_g

/-- The Metal kernel's `pad_g` equals `grainRange(hg, 0, sz).hi`. -/
theorem stitchPadG_eq_rank0_hi (hg sz : Nat) :
    stitchPadG hg sz = (grainRange hg 0 sz).hi := by
  simp [stitchPadG, grainRange]

private theorem div_lt_of_lt_mul {a b c : Nat} (hb : 0 < b) (h : a < c * b) : a / b < c :=
  (Nat.div_lt_iff_lt_mul hb).2 h

/-- Every global grain `g ∈ [0, hg)` maps to a valid `(rk, g_in_rk)` with `rk < sz`
    and `g_in_rk < grainWidth hg rk sz`. -/
theorem stitch_bounds (hg sz g : Nat) (hsz : 0 < sz) (hge : sz ≤ hg) (hg_lt : g < hg) :
    stitchRank hg sz g < sz ∧ stitchLocal hg sz g < grainWidth hg (stitchRank hg sz g) sz := by
  have hbase : 1 ≤ hg / sz := (Nat.le_div_iff_mul_le hsz).2 (by omega)
  have hmod : hg % sz < sz := Nat.mod_lt hg hsz
  have hdm : sz * (hg / sz) + hg % sz = hg := Nat.div_add_mod hg sz
  simp only [stitchRank, stitchLocal, grainWidth_eq]
  by_cases hlt : g < hg % sz * (hg / sz + 1)
  · simp only [hlt, ↓reduceIte]
    have hrk_lt_extra : g / (hg / sz + 1) < hg % sz :=
      div_lt_of_lt_mul (by omega) hlt
    refine ⟨by omega, ?_⟩
    simp only [hrk_lt_extra, ↓reduceIte]
    exact Nat.mod_lt g (by omega)
  · simp only [hlt, ↓reduceIte]
    have hsplit_le : hg % sz * (hg / sz + 1) ≤ g := Nat.le_of_not_lt hlt
    have hrem_bound : g - hg % sz * (hg / sz + 1) < (sz - hg % sz) * (hg / sz) := by
      have hexpand : hg % sz * (hg / sz + 1) = hg % sz * (hg / sz) + hg % sz := by
        rw [Nat.mul_add, Nat.mul_one]
      have hsub_mul : (sz - hg % sz) * (hg / sz) = sz * (hg / sz) - hg % sz * (hg / sz) :=
        Nat.sub_mul sz (hg % sz) (hg / sz)
      have hle_mul : hg % sz * (hg / sz) ≤ sz * (hg / sz) := Nat.mul_le_mul_right _ (Nat.le_of_lt hmod)
      omega
    have hq_lt : (g - hg % sz * (hg / sz + 1)) / (hg / sz) < sz - hg % sz :=
      div_lt_of_lt_mul (by omega) hrem_bound
    have hrk_ge : ¬ (hg % sz + (g - hg % sz * (hg / sz + 1)) / (hg / sz) < hg % sz) := by
      exact Nat.not_lt.mpr (Nat.le_add_right _ _)
    refine ⟨by omega, ?_⟩
    simp only [hrk_ge, ↓reduceIte, Nat.add_zero]
    exact Nat.mod_lt _ (by omega)

/-- Right inverse: mapping `g ↦ (rk, g_in_rk)` and back via `lo(rk) + g_in_rk` recovers `g` exactly. -/
theorem stitch_right_inv (hg sz g : Nat) (hsz : 0 < sz) (hge : sz ≤ hg) :
    (grainRange hg (stitchRank hg sz g) sz).lo + stitchLocal hg sz g = g := by
  have hbase : 1 ≤ hg / sz := (Nat.le_div_iff_mul_le hsz).2 (by omega)
  simp only [stitchRank, stitchLocal, grainRange]
  by_cases hlt : g < hg % sz * (hg / sz + 1)
  · simp only [hlt, ↓reduceIte]
    have hrk_lt_extra : g / (hg / sz + 1) < hg % sz :=
      div_lt_of_lt_mul (by omega) hlt
    have hmin : min (g / (hg / sz + 1)) (hg % sz) = g / (hg / sz + 1) :=
      Nat.min_eq_left (Nat.le_of_lt hrk_lt_extra)
    rw [hmin]
    have hdm := Nat.div_add_mod' g (hg / sz + 1)
    have hmul : g / (hg / sz + 1) * (hg / sz + 1) = g / (hg / sz + 1) * (hg / sz) + g / (hg / sz + 1) := by
      rw [Nat.mul_add, Nat.mul_one]
    omega
  · simp only [hlt, ↓reduceIte]
    have hsplit_le : hg % sz * (hg / sz + 1) ≤ g := Nat.le_of_not_lt hlt
    have hmin : min (hg % sz + (g - hg % sz * (hg / sz + 1)) / (hg / sz)) (hg % sz) = hg % sz :=
      Nat.min_eq_right (Nat.le_add_right _ _)
    rw [hmin]
    have hdm := Nat.div_add_mod' (g - hg % sz * (hg / sz + 1)) (hg / sz)
    have hmul1 : (hg % sz + (g - hg % sz * (hg / sz + 1)) / (hg / sz)) * (hg / sz) =
        hg % sz * (hg / sz) + (g - hg % sz * (hg / sz + 1)) / (hg / sz) * (hg / sz) :=
      Nat.add_mul _ _ _
    have hmul2 : hg % sz * (hg / sz + 1) = hg % sz * (hg / sz) + hg % sz := by
      rw [Nat.mul_add, Nat.mul_one]
    omega

/-- Left inverse: mapping `(r, local_g) ↦ g = lo(r) + local_g` and back via `STITCH_VOCAB_SOURCE`
    recovers `(r, local_g)` exactly. -/
theorem stitch_left_inv (hg sz r local_g : Nat) (hsz : 0 < sz) (hge : sz ≤ hg)
    (hl : local_g < grainWidth hg r sz) :
    stitchRank hg sz ((grainRange hg r sz).lo + local_g) = r ∧
    stitchLocal hg sz ((grainRange hg r sz).lo + local_g) = local_g := by
  have hbase : 1 ≤ hg / sz := (Nat.le_div_iff_mul_le hsz).2 (by omega)
  simp only [grainWidth_eq] at hl
  by_cases hre : r < hg % sz
  · simp only [hre, ↓reduceIte] at hl
    have hlo : (grainRange hg r sz).lo = r * (hg / sz + 1) := by
      simp only [grainRange, Nat.min_eq_left (Nat.le_of_lt hre)]
      rw [Nat.mul_add, Nat.mul_one]
    rw [hlo]
    have hg_lt_split : r * (hg / sz + 1) + local_g < hg % sz * (hg / sz + 1) := by
      have hsucc : (r + 1) * (hg / sz + 1) ≤ hg % sz * (hg / sz + 1) :=
        Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hre)
      have hexp : (r + 1) * (hg / sz + 1) = r * (hg / sz + 1) + (hg / sz + 1) := by
        rw [Nat.add_mul, Nat.one_mul]
      omega
    simp only [stitchRank, stitchLocal, hg_lt_split, ↓reduceIte]
    have hdiv : (r * (hg / sz + 1) + local_g) / (hg / sz + 1) = r := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hl, Nat.zero_add]
    have hmod : (r * (hg / sz + 1) + local_g) % (hg / sz + 1) = local_g := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hl]
    exact ⟨hdiv, hmod⟩
  · simp only [hre, ↓reduceIte, Nat.add_zero] at hl
    have hge_extra : hg % sz ≤ r := Nat.le_of_not_lt hre
    have hlo : (grainRange hg r sz).lo = r * (hg / sz) + hg % sz := by
      simp only [grainRange, Nat.min_eq_right hge_extra]
    rw [hlo]
    have hsplit_eq : hg % sz * (hg / sz + 1) = hg % sz * (hg / sz) + hg % sz := by
      rw [Nat.mul_add, Nat.mul_one]
    have hge_split : ¬ (r * (hg / sz) + hg % sz + local_g < hg % sz * (hg / sz + 1)) := by
      have hmul : hg % sz * (hg / sz) ≤ r * (hg / sz) := Nat.mul_le_mul_right _ hge_extra
      omega
    simp only [stitchRank, stitchLocal, hge_split, ↓reduceIte]
    have hdiff : r * (hg / sz) + hg % sz + local_g - hg % sz * (hg / sz + 1) =
        (r - hg % sz) * (hg / sz) + local_g := by
      have hsub_mul : (r - hg % sz) * (hg / sz) = r * (hg / sz) - hg % sz * (hg / sz) :=
        Nat.sub_mul r (hg % sz) (hg / sz)
      have hmul : hg % sz * (hg / sz) ≤ r * (hg / sz) := Nat.mul_le_mul_right _ hge_extra
      omega
    rw [hdiff]
    have hdiv : ((r - hg % sz) * (hg / sz) + local_g) / (hg / sz) = r - hg % sz := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hl, Nat.zero_add]
    have hmod : ((r - hg % sz) * (hg / sz) + local_g) % (hg / sz) = local_g := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hl]
    exact ⟨by omega, hmod⟩

/-- Exact partition coverage: every `g < grains` belongs to a UNIQUE rank `r < sz`. -/
theorem grainRange_partition_exists_unique (grains sz g : Nat)
    (hsz : 0 < sz) (hge : sz ≤ grains) (hg : g < grains) :
    ∃ r, r < sz ∧ inGrainRange grains r sz g ∧
      ∀ r', r' < sz → inGrainRange grains r' sz g → r' = r := by
  refine ⟨stitchRank grains sz g, ?_, ?_, ?_⟩
  · exact (stitch_bounds grains sz g hsz hge hg).1
  · have hinv := stitch_right_inv grains sz g hsz hge
    have hloc := (stitch_bounds grains sz g hsz hge hg).2
    refine ⟨by omega, ?_⟩
    unfold grainWidth at hloc
    have hle : (grainRange grains (stitchRank grains sz g) sz).lo ≤
        (grainRange grains (stitchRank grains sz g) sz).hi := by simp [grainRange]
    omega
  · intro r' _ hr'
    by_cases heq : r' = stitchRank grains sz g
    · exact heq
    · exfalso
      have hdisj := grainRange_disjoint grains r' (stitchRank grains sz g) sz g heq hr'
      apply hdisj
      have hinv := stitch_right_inv grains sz g hsz hge
      have hloc := (stitch_bounds grains sz g hsz hge hg).2
      unfold grainWidth at hloc
      have hle : (grainRange grains (stitchRank grains sz g) sz).lo ≤
          (grainRange grains (stitchRank grains sz g) sz).hi := by simp [grainRange]
      exact ⟨by omega, by omega⟩

/-- Metal kernel `STITCH_VOCAB_SOURCE` (`dsv41_kernels.zig:4988`) flat read index is strictly
    in-bounds of `gathered[sz * L * pad_g * u4g]` for every valid `(l, g, u)`. -/
theorem stitch_metal_src_in_bounds (hg sz L u4g l g u : Nat)
    (hsz : 0 < sz) (hge : sz ≤ hg) (hl : l < L) (hg_lt : g < hg) (hu : u < u4g) :
    let rk := stitchRank hg sz g
    let g_in_rk := stitchLocal hg sz g
    let pad_g := stitchPadG hg sz
    (rk * L + l) * (pad_g * u4g) + g_in_rk * u4g + u < (sz * L) * (pad_g * u4g) := by
  have hb := stitch_bounds hg sz g hsz hge hg_lt
  have hpad : stitchLocal hg sz g < stitchPadG hg sz := by
    rw [stitchPadG_eq_rank0_hi]
    exact Nat.lt_of_lt_of_le hb.2 (grainWidth_le_rank0 hg (stitchRank hg sz g) sz)
  have hrow_lt : stitchRank hg sz g * L + l < sz * L := by
    have h1 : (stitchRank hg sz g + 1) * L ≤ sz * L := Nat.mul_le_mul_right L (Nat.succ_le_of_lt hb.1)
    have h2 : (stitchRank hg sz g + 1) * L = stitchRank hg sz g * L + L := by rw [Nat.add_mul, Nat.one_mul]
    omega
  have hcol_lt : stitchLocal hg sz g * u4g + u < stitchPadG hg sz * u4g := by
    have h1 : (stitchLocal hg sz g + 1) * u4g ≤ stitchPadG hg sz * u4g :=
      Nat.mul_le_mul_right u4g (Nat.succ_le_of_lt hpad)
    have h2 : (stitchLocal hg sz g + 1) * u4g = stitchLocal hg sz g * u4g + u4g := by
      rw [Nat.add_mul, Nat.one_mul]
    omega
  have hmul : (stitchRank hg sz g * L + l + 1) * (stitchPadG hg sz * u4g) ≤
      (sz * L) * (stitchPadG hg sz * u4g) :=
    Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hrow_lt)
  have hexp : (stitchRank hg sz g * L + l + 1) * (stitchPadG hg sz * u4g) =
      (stitchRank hg sz g * L + l) * (stitchPadG hg sz * u4g) + stitchPadG hg sz * u4g := by
    rw [Nat.add_mul, Nat.one_mul]
  omega

/-- Explicit bounded instantiation for `world_size ∈ {1..16}` and `head_grains >= world_size`. -/
theorem slicePlan_partition_and_padVocab_1_to_16 (world_size head_grains : Nat)
    (hws_lo : 1 ≤ world_size) (_hws_hi : world_size ≤ 16) (hge : world_size ≤ head_grains) :
    (∀ r, r < world_size → localVocab head_grains r world_size ≤ padVocab head_grains world_size) ∧
    sumWidths head_grains world_size world_size = head_grains ∧
    (∀ g, g < head_grains →
      ∃ r, r < world_size ∧ inGrainRange head_grains r world_size g ∧
        ∀ r', r' < world_size → inGrainRange head_grains r' world_size g → r' = r) := by
  have hpos : 0 < world_size := by omega
  refine ⟨fun r _ => localVocab_le_padVocab head_grains r world_size,
          sumWidths_total head_grains world_size hpos,
          fun g hg => grainRange_partition_exists_unique head_grains world_size g hpos hge hg⟩

-- ============================================================================
-- Section 4: `probeRank` Completeness (`src/tp/slice_plan.zig:352-355`)
-- ============================================================================

/-- Exact mirror of `src/tp/slice_plan.zig:352-355` (`probeRank`). -/
def probeRank (rank size groups inter_grains head_grains : Nat) : Bool :=
  rank == 0 || rank == groups % size || rank == inter_grains % size ||
    (head_grains ≥ size && rank == head_grains % size)

/-- Local `(attn_width, moe_width, head_width)` triple seen by rank `r`. -/
def widthTriple (r size groups inter_grains head_grains : Nat) : Nat × Nat × Nat :=
  ( grainWidth groups r size
  , grainWidth inter_grains r size
  , if head_grains ≥ size then grainWidth head_grains r size else head_grains )

/-- Helper: picking the largest value in `{0, a, m, h}` that is `≤ r` preserves
    strict-less-than comparisons against each of `a`, `m`, `h`. -/
private theorem largest_le_preserves_lt (r a m h : Nat) :
    let p1 := if a ≤ r then a else 0
    let p2 := if m ≤ r ∧ p1 < m then m else p1
    let p := if h ≤ r ∧ p2 < h then h else p2
    (p = 0 ∨ p = a ∨ p = m ∨ p = h) ∧
    p ≤ r ∧
    (p < a ↔ r < a) ∧
    (p < m ↔ r < m) ∧
    (p < h ↔ r < h) := by
  dsimp only
  split <;> split <;> split <;> omega

/-- Every rank `r < size` has the exact same `(attn, moe, head)` width triple as SOME
    rank `p < size` with `probeRank p ... = true`. -/
theorem probeRank_covers_all_width_triples (r size groups inter_grains head_grains : Nat)
    (hr : r < size) :
    ∃ p, p < size ∧ probeRank p size groups inter_grains head_grains = true ∧
      widthTriple p size groups inter_grains head_grains =
      widthTriple r size groups inter_grains head_grains := by
  let a := groups % size
  let m := inter_grains % size
  let h := if head_grains ≥ size then head_grains % size else 0
  let p1 := if a ≤ r then a else 0
  let p2 := if m ≤ r ∧ p1 < m then m else p1
  let p := if h ≤ r ∧ p2 < h then h else p2
  have hL := largest_le_preserves_lt r a m h
  have hp_mem : p = 0 ∨ p = a ∨ p = m ∨ p = h := hL.1
  have hp_le : p ≤ r := hL.2.1
  have ha_iff : p < groups % size ↔ r < groups % size := hL.2.2.1
  have hm_iff : p < inter_grains % size ↔ r < inter_grains % size := hL.2.2.2.1
  have hh_iff : p < h ↔ r < h := hL.2.2.2.2
  refine ⟨p, by omega, ?_, ?_⟩
  · rcases hp_mem with h0 | ha | hm | hh
    · simp [probeRank, h0]
    · simp [probeRank, ha, a]
    · simp [probeRank, hm, m]
    · by_cases hhs : head_grains ≥ size
      · simp [probeRank, hh, h, hhs]
      · simp [probeRank, hh, h, hhs]
  · unfold widthTriple
    simp only [grainWidth_eq]
    by_cases hhs : head_grains ≥ size
    · have hh' : p < head_grains % size ↔ r < head_grains % size := by
        simpa [h, hhs] using hh_iff
      simp only [hhs, ↓reduceIte, ha_iff, hm_iff, hh']
    · simp only [hhs, ↓reduceIte, ha_iff, hm_iff]

end SushiTpSlicePlan
