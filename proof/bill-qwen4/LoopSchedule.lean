/-
  Track 5/8 (`lean-bill-qwen4`): Loop Visit-Schedule Bijection, Extra-Ring Bounds,
  and Qwen4 Hybrid Core Layer Partition.

  Source files verified (read-only from `origin/main` @ `c64dbc6b7b`):
  - `src/loop_bundle.zig:17-44` (`extraLayers`, `visits`, `visitLayer`, `visitOf`)
  - `src/qwen4/qwen4_loop.zig:299-322, 462-479` (`coreLen`, `passSlot`, schedule wrappers)
  - `src/qwen4/qwen4_forward.zig:95-135` (`visitInfo`)
  - `src/qwen4/qwen4_bill.zig:57-86` (`loopExtraLayerCounts`)
  - `src/model.zig:797-800, 861-864` (`isLinearLayer`, `attnCacheLayerCount`)

  Zero `sorry`, zero `axiom`.
-/

import Std.Tactic.BVDecide

namespace Qwen4LoopSchedule

/-! ## 1. Exact Model of `loop_bundle.zig:17-44` and `qwen4_forward.zig:95-135` -/

/-- `loop_bundle.zig:17-20`: Extra core layer slots past the backbone's `layers` slots. -/
def extraLayers (cs ce depth : Nat) : Nat :=
  if depth ≤ 1 then 0 else (depth - 1) * (ce - cs)

/-- `loop_bundle.zig:23-25`: Total layer visits in one forward pass at depth `depth`. -/
def visits (cs ce layers depth : Nat) : Nat :=
  layers + extraLayers cs ce depth

/-- `loop_bundle.zig:28-35`: Physical layer index run at visit `v`. -/
def visitLayer (cs ce depth v : Nat) : Nat :=
  if depth ≤ 1 then v
  else
    let n := ce - cs
    if v < cs then v
    else if v < cs + depth * n then cs + (v - cs) % n
    else v - (depth - 1) * n

/-- `qwen4_forward.zig:109-135`: Pass index `q` run at visit `v` (0 in prelude/coda, `(v - cs) / n` in core). -/
def visitPass (cs ce depth v : Nat) : Nat :=
  if depth ≤ 1 then 0
  else
    let n := ce - cs
    if v < cs then 0
    else if v < cs + depth * n then (v - cs) / n
    else 0

/-- `loop_bundle.zig:38-44`: Visit index of physical layer `li` in pass `q`. -/
def visitOf (cs ce depth q li : Nat) : Nat :=
  if depth ≤ 1 then li
  else if li < cs then li
  else if li < ce then li + q * (ce - cs)
  else li + (depth - 1) * (ce - cs)

/-- `qwen4_loop.zig:319-322`: Clamped LoRA pass slot for `pass ≥ 1`. -/
def passSlot (num_passes pass : Nat) : Nat :=
  min pass (num_passes - 1) - 1

/-- Valid `(pass, layer)` schedule coordinate: core layers run `depth` passes (`0..depth-1`),
    prelude (`li < cs`) and coda (`ce ≤ li < layers`) run pass `0` only. -/
def ValidCoord (cs ce layers depth q li : Nat) : Prop :=
  li < layers ∧
  (if cs ≤ li ∧ li < ce then q < depth else q = 0)

/-! ## 2. Bijection & Bounds Theorems -/

/-- `visitLayer` always stays strictly within `[0, layers)`. -/
theorem visitLayer_lt_layers (cs ce layers depth v : Nat)
    (hcore : cs < ce) (hce : ce ≤ layers)
    (hv : v < visits cs ce layers depth) :
    visitLayer cs ce depth v < layers := by
  unfold visitLayer visits extraLayers at *
  by_cases h1 : depth ≤ 1
  · simp [h1] at hv ⊢
    omega
  · simp [h1] at hv ⊢
    split
    · omega
    · split
      · have hmod : (v - cs) % (ce - cs) < ce - cs := Nat.mod_lt _ (by omega)
        omega
      · omega

/-- `visitPass` always stays strictly within `[0, depth)`. -/
theorem visitPass_lt_depth (cs ce depth v : Nat)
    (hcore : cs < ce) (hd : 1 ≤ depth) :
    visitPass cs ce depth v < depth := by
  unfold visitPass
  by_cases h1 : depth ≤ 1
  · simp [h1]; omega
  · simp [h1]
    split
    · omega
    · split
      · rename_i hge hlt
        have hsub : v - cs < depth * (ce - cs) := by omega
        have hpos : 0 < ce - cs := by omega
        exact (Nat.div_lt_iff_lt_mul hpos).mpr hsub
      · omega

/-- Forward map `(visitPass, visitLayer)` always produces a `ValidCoord`. -/
theorem visit_to_validCoord (cs ce layers depth v : Nat)
    (hcore : cs < ce) (hce : ce ≤ layers) (hd : 1 ≤ depth)
    (hv : v < visits cs ce layers depth) :
    ValidCoord cs ce layers depth (visitPass cs ce depth v) (visitLayer cs ce depth v) := by
  unfold ValidCoord
  refine ⟨visitLayer_lt_layers cs ce layers depth v hcore hce hv, ?_⟩
  unfold visitPass visitLayer
  by_cases h1 : depth ≤ 1
  · simp [h1]
    omega
  · simp only [h1, ↓reduceIte]
    by_cases hv1 : v < cs
    · simp only [hv1, ↓reduceIte]
      have hout : ¬(cs ≤ v ∧ v < ce) := by omega
      simp [hout]
    · by_cases hv2 : v < cs + depth * (ce - cs)
      · simp only [hv1, hv2, ↓reduceIte]
        have hmod : (v - cs) % (ce - cs) < ce - cs := Nat.mod_lt _ (by omega)
        have hin : cs ≤ cs + (v - cs) % (ce - cs) ∧ cs + (v - cs) % (ce - cs) < ce := by omega
        simp only [hin, and_self, ↓reduceIte]
        have hsub : v - cs < depth * (ce - cs) := by omega
        exact (Nat.div_lt_iff_lt_mul (by omega)).mpr hsub
      · simp only [hv1, hv2, ↓reduceIte]
        have hmul : depth * (ce - cs) = (depth - 1) * (ce - cs) + (ce - cs) := by
          have : depth = (depth - 1) + 1 := by omega
          calc depth * (ce - cs) = ((depth - 1) + 1) * (ce - cs) := by rw [← this]
            _ = (depth - 1) * (ce - cs) + 1 * (ce - cs) := Nat.add_mul ..
            _ = (depth - 1) * (ce - cs) + (ce - cs) := by simp
        have hge_ce : ce ≤ v - (depth - 1) * (ce - cs) := by omega
        have hout : ¬(cs ≤ v - (depth - 1) * (ce - cs) ∧ v - (depth - 1) * (ce - cs) < ce) := by omega
        simp [hout]

/-- Inverse map `visitOf` always lands strictly within `[0, visits cs ce layers depth)`. -/
theorem visitOf_lt_visits (cs ce layers depth q li : Nat)
    (hcore : cs < ce) (hce : ce ≤ layers)
    (hcoord : ValidCoord cs ce layers depth q li) :
    visitOf cs ce depth q li < visits cs ce layers depth := by
  rcases hcoord with ⟨hli, hq⟩
  unfold visitOf visits extraLayers
  by_cases h1 : depth ≤ 1
  · simp [h1]; omega
  · simp [h1]
    by_cases hlt_cs : li < cs
    · simp [hlt_cs]; omega
    · by_cases hlt_ce : li < ce
      · simp [hlt_cs, hlt_ce]
        have hin : cs ≤ li ∧ li < ce := by omega
        simp [hin] at hq
        have hqle : q ≤ depth - 1 := by omega
        have hmul : q * (ce - cs) ≤ (depth - 1) * (ce - cs) := Nat.mul_le_mul_right _ hqle
        omega
      · simp [hlt_cs, hlt_ce]; omega

/-- Left inverse: `visitOf (visitPass v) (visitLayer v) = v` for every visit `v`. -/
theorem visitOf_visitPass_visitLayer (cs ce depth v : Nat)
    (hcore : cs < ce) :
    visitOf cs ce depth (visitPass cs ce depth v) (visitLayer cs ce depth v) = v := by
  unfold visitOf visitPass visitLayer
  by_cases h1 : depth ≤ 1
  · simp [h1]
  · simp only [h1, ↓reduceIte]
    by_cases hv1 : v < cs
    · simp [hv1]
    · by_cases hv2 : v < cs + depth * (ce - cs)
      · simp only [hv1, hv2, ↓reduceIte]
        have hmod : (v - cs) % (ce - cs) < ce - cs := Nat.mod_lt _ (by omega)
        have hnotlt : ¬(cs + (v - cs) % (ce - cs) < cs) := by omega
        have hltce : cs + (v - cs) % (ce - cs) < ce := by omega
        simp only [hnotlt, hltce, ↓reduceIte]
        have hdm : (v - cs) % (ce - cs) + (v - cs) / (ce - cs) * (ce - cs) = v - cs := by
          have := Nat.div_add_mod (v - cs) (ce - cs)
          rw [Nat.mul_comm] at this
          omega
        omega
      · simp only [hv1, hv2, ↓reduceIte]
        have hmul : depth * (ce - cs) = (depth - 1) * (ce - cs) + (ce - cs) := by
          have : depth = (depth - 1) + 1 := by omega
          calc depth * (ce - cs) = ((depth - 1) + 1) * (ce - cs) := by rw [← this]
            _ = (depth - 1) * (ce - cs) + (ce - cs) := by simp [Nat.add_mul]
        have hge_ce : ce ≤ v - (depth - 1) * (ce - cs) := by omega
        have h1' : ¬(v - (depth - 1) * (ce - cs) < cs) := by omega
        have h2' : ¬(v - (depth - 1) * (ce - cs) < ce) := by omega
        simp only [h1', h2', ↓reduceIte]
        omega

/-- Right inverse (layer component): `visitLayer (visitOf q li) = li`. -/
theorem visitLayer_visitOf (cs ce layers depth q li : Nat)
    (hcore : cs < ce)
    (hcoord : ValidCoord cs ce layers depth q li) :
    visitLayer cs ce depth (visitOf cs ce depth q li) = li := by
  rcases hcoord with ⟨_, hq⟩
  unfold visitLayer visitOf
  by_cases h1 : depth ≤ 1
  · simp [h1]
  · simp only [h1, ↓reduceIte]
    by_cases hlt_cs : li < cs
    · simp [hlt_cs]
    · by_cases hlt_ce : li < ce
      · simp only [hlt_cs, hlt_ce, ↓reduceIte]
        have hin : cs ≤ li ∧ li < ce := by omega
        simp [hin] at hq
        have hnotlt : ¬(li + q * (ce - cs) < cs) := by omega
        have hlt_core : li + q * (ce - cs) < cs + depth * (ce - cs) := by
          have hq1 : q + 1 ≤ depth := by omega
          have hmul : (q + 1) * (ce - cs) ≤ depth * (ce - cs) := Nat.mul_le_mul_right _ hq1
          rw [Nat.add_mul, Nat.one_mul] at hmul
          omega
        simp only [hnotlt, hlt_core, ↓reduceIte]
        have hsub : li + q * (ce - cs) - cs = (li - cs) + q * (ce - cs) := by omega
        rw [hsub, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (by omega)]
        omega
      · simp only [hlt_cs, hlt_ce, ↓reduceIte]
        have hmul : depth * (ce - cs) = (depth - 1) * (ce - cs) + (ce - cs) := by
          have : depth = (depth - 1) + 1 := by omega
          calc depth * (ce - cs) = ((depth - 1) + 1) * (ce - cs) := by rw [← this]
            _ = (depth - 1) * (ce - cs) + (ce - cs) := by simp [Nat.add_mul]
        have h1' : ¬(li + (depth - 1) * (ce - cs) < cs) := by omega
        have h2' : ¬(li + (depth - 1) * (ce - cs) < cs + depth * (ce - cs)) := by omega
        simp only [h1', h2', ↓reduceIte]
        omega

/-- Right inverse (pass component): `visitPass (visitOf q li) = q`. -/
theorem visitPass_visitOf (cs ce layers depth q li : Nat)
    (hcore : cs < ce) (hd : 1 ≤ depth)
    (hcoord : ValidCoord cs ce layers depth q li) :
    visitPass cs ce depth (visitOf cs ce depth q li) = q := by
  rcases hcoord with ⟨_, hq⟩
  unfold visitPass visitOf
  by_cases h1 : depth ≤ 1
  · simp [h1]
    have hd1 : depth = 1 := by omega
    subst hd1
    split at hq <;> omega
  · simp only [h1, ↓reduceIte]
    by_cases hlt_cs : li < cs
    · simp [hlt_cs]
      have hout : ¬(cs ≤ li ∧ li < ce) := by omega
      simp [hout] at hq
      omega
    · by_cases hlt_ce : li < ce
      · simp only [hlt_cs, hlt_ce, ↓reduceIte]
        have hin : cs ≤ li ∧ li < ce := by omega
        simp [hin] at hq
        have hnotlt : ¬(li + q * (ce - cs) < cs) := by omega
        have hlt_core : li + q * (ce - cs) < cs + depth * (ce - cs) := by
          have hq1 : q + 1 ≤ depth := by omega
          have hmul : (q + 1) * (ce - cs) ≤ depth * (ce - cs) := Nat.mul_le_mul_right _ hq1
          rw [Nat.add_mul, Nat.one_mul] at hmul
          omega
        simp only [hnotlt, hlt_core, ↓reduceIte]
        have hsub : li + q * (ce - cs) - cs = (li - cs) + q * (ce - cs) := by omega
        rw [hsub, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt (by omega)]
        omega
      · simp only [hlt_cs, hlt_ce, ↓reduceIte]
        have hout : ¬(cs ≤ li ∧ li < ce) := by omega
        simp [hout] at hq
        have hmul : depth * (ce - cs) = (depth - 1) * (ce - cs) + (ce - cs) := by
          have : depth = (depth - 1) + 1 := by omega
          calc depth * (ce - cs) = ((depth - 1) + 1) * (ce - cs) := by rw [← this]
            _ = (depth - 1) * (ce - cs) + (ce - cs) := by simp [Nat.add_mul]
        have h1' : ¬(li + (depth - 1) * (ce - cs) < cs) := by omega
        have h2' : ¬(li + (depth - 1) * (ce - cs) < cs + depth * (ce - cs)) := by omega
        simp only [h1', h2', ↓reduceIte]
        omega

/-- Extra-ring slot index for an extra-pass visit (`pass ≥ 1`, `cs ≤ li < ce`):
    maps `(pass, li)` bijectively into `[0, extraLayers cs ce depth)`. -/
def extraRingSlot (cs ce pass li : Nat) : Nat :=
  (pass - 1) * (ce - cs) + (li - cs)

theorem extraRingSlot_lt_extraLayers (cs ce depth pass li : Nat)
    (hcore : cs < ce) (hpass_lo : 1 ≤ pass) (hpass_hi : pass < depth)
    (hli_lo : cs ≤ li) (hli_hi : li < ce) :
    extraRingSlot cs ce pass li < extraLayers cs ce depth := by
  unfold extraRingSlot extraLayers
  have hd : ¬(depth ≤ 1) := by omega
  simp [hd]
  have h1 : pass - 1 + 1 ≤ depth - 1 := by omega
  have hmul : (pass - 1 + 1) * (ce - cs) ≤ (depth - 1) * (ce - cs) :=
    Nat.mul_le_mul_right _ h1
  rw [Nat.add_mul, Nat.one_mul] at hmul
  omega

/-- Injectivity of `extraRingSlot`: distinct `(pass, li)` extra-pass visits never collide
    on the same extra KV/GDN ring slot. -/
theorem extraRingSlot_injective (cs ce p1 l1 p2 l2 : Nat)
    (hcore : cs < ce) (hp1 : 1 ≤ p1) (hp2 : 1 ≤ p2)
    (hl1_lo : cs ≤ l1) (hl1_hi : l1 < ce) (hl2_lo : cs ≤ l2) (hl2_hi : l2 < ce)
    (heq : extraRingSlot cs ce p1 l1 = extraRingSlot cs ce p2 l2) :
    p1 = p2 ∧ l1 = l2 := by
  unfold extraRingSlot at heq
  have hn : 0 < ce - cs := by omega
  have hdiv : ((l1 - cs) + (p1 - 1) * (ce - cs)) / (ce - cs) =
              ((l2 - cs) + (p2 - 1) * (ce - cs)) / (ce - cs) := by
    rw [Nat.add_comm (l1 - cs), Nat.add_comm (l2 - cs), heq]
  have hmod : ((l1 - cs) + (p1 - 1) * (ce - cs)) % (ce - cs) =
              ((l2 - cs) + (p2 - 1) * (ce - cs)) % (ce - cs) := by
    rw [Nat.add_comm (l1 - cs), Nat.add_comm (l2 - cs), heq]
  rw [Nat.add_mul_div_right _ _ hn, Nat.add_mul_div_right _ _ hn,
      Nat.div_eq_of_lt (by omega), Nat.div_eq_of_lt (by omega)] at hdiv
  rw [Nat.add_mul_mod_self_right, Nat.add_mul_mod_self_right,
      Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)] at hmod
  omega

/-- Surjectivity of `extraRingSlot`: every slot `s < extraLayers cs ce depth` is owned by
    a unique extra-pass visit `(1 + s / (ce - cs), cs + s % (ce - cs))`. -/
theorem extraRingSlot_surjective (cs ce depth s : Nat)
    (hcore : cs < ce) (hs : s < extraLayers cs ce depth) :
    let pass := 1 + s / (ce - cs)
    let li := cs + s % (ce - cs)
    1 ≤ pass ∧ pass < depth ∧ cs ≤ li ∧ li < ce ∧ extraRingSlot cs ce pass li = s := by
  unfold extraLayers at hs
  by_cases h1 : depth ≤ 1
  · simp [h1] at hs
  · simp [h1] at hs
    have hn : 0 < ce - cs := by omega
    have hdiv_lt : s / (ce - cs) < depth - 1 := (Nat.div_lt_iff_lt_mul hn).mpr hs
    have hmod_lt : s % (ce - cs) < ce - cs := Nat.mod_lt s hn
    have hdm := Nat.div_add_mod s (ce - cs)
    rw [Nat.mul_comm] at hdm
    generalize hq : s / (ce - cs) = q at hdiv_lt hdm ⊢
    generalize hr : s % (ce - cs) = r at hmod_lt hdm ⊢
    dsimp only
    refine ⟨by omega, by omega, by omega, by omega, ?_⟩
    unfold extraRingSlot
    have hsub1 : 1 + q - 1 = q := by omega
    have hsub2 : cs + r - cs = r := by omega
    rw [hsub1, hsub2]
    omega

/-- `qwen4_loop.zig:319-322`: `passSlot` is always strictly in-bounds `[0, num_passes - 1)`
    for any `num_passes ≥ 2` and `pass ≥ 1` (even when runtime `depth > num_passes`). -/
theorem passSlot_in_bounds (num_passes pass : Nat) (hnp : 2 ≤ num_passes) :
    passSlot num_passes pass < num_passes - 1 := by
  unfold passSlot
  omega

/-- `loop_bundle.zig:17-20`: Zero `u64` overflow for `extraLayers` and `visits` across the
    entire `u32` layer space and `depth ≤ loop_spec.max_depth (= 8)`. -/
theorem extraLayers_and_visits_no_u64_overflow (cs ce layers depth : Nat)
    (hcs : cs ≤ ce) (hce : ce ≤ layers) (hl : layers < 2^32) (hd : depth ≤ 8) :
    extraLayers cs ce depth < 2^35 ∧ visits cs ce layers depth < 2^36 := by
  unfold visits extraLayers
  by_cases h1 : depth ≤ 1
  · simp [h1]; omega
  · simp [h1]
    have hdiff : ce - cs < 2^32 := by omega
    have hdm1 : depth - 1 ≤ 7 := by omega
    have hprod : (depth - 1) * (ce - cs) ≤ 7 * (ce - cs) := Nat.mul_le_mul_right _ hdm1
    omega

/-! ## 3. Exact Core Partition (`qwen4_bill.zig:57-86` `loopExtraLayerCounts`) -/

/-- `model.zig:797-800`: Linear-attention layer predicate. -/
def isLinearLayer (interval li : Nat) : Bool :=
  if interval == 0 then false else ((li + 1) % interval) != 0

/-- Count of attention and linear layers in `[cs, ce)` (exact model of `qwen4_bill.zig:66-72`). -/
def countSpan (isLin : Nat → Bool) (cs len : Nat) : Nat × Nat :=
  match len with
  | 0 => (0, 0)
  | k + 1 =>
    let (a, l) := countSpan isLin cs k
    if isLin (cs + k) then (a, l + 1) else (a + 1, l)

theorem countSpan_sum (isLin : Nat → Bool) (cs len : Nat) :
    (countSpan isLin cs len).1 + (countSpan isLin cs len).2 = len := by
  induction len with
  | zero => rfl
  | succ k ih =>
    simp only [countSpan]
    cases isLin (cs + k) <;> simp <;> omega

/-- `qwen4_bill.zig:57-86`: `loopExtraLayerCounts` splits `extraLayers` cleanly into
    `(extra_attn, extra_linear)` with `extra_attn + extra_linear = extraLayers cs ce depth`. -/
def loopExtraCounts (isLin : Nat → Bool) (cs ce depth : Nat) : Nat × Nat :=
  if depth ≤ 1 then (0, 0)
  else
    let (ca, cl) := countSpan isLin cs (ce - cs)
    ((depth - 1) * ca, (depth - 1) * cl)

theorem loopExtraCounts_partition (isLin : Nat → Bool) (cs ce depth : Nat) :
    (loopExtraCounts isLin cs ce depth).1 + (loopExtraCounts isLin cs ce depth).2 =
    extraLayers cs ce depth := by
  unfold loopExtraCounts extraLayers
  by_cases h1 : depth ≤ 1
  · simp [h1]
  · simp [h1]
    rw [← Nat.mul_add, countSpan_sum]

/-- Concrete verification on Qwen4 release geometries (`interval = 4`, `depth = 3`):
    - Flash-Next 48L core `[16, 32)` → 8 extra QSA + 24 extra GDN = 32 extra slots (80 total visits)
    - Qwen4-35B-A3B 40L core `[12, 28)` → 8 extra QSA + 24 extra GDN = 32 extra slots (72 total visits) -/
theorem qwen4_release_core_counts :
    loopExtraCounts (isLinearLayer 4) 16 32 3 = (8, 24) ∧
    visits 16 32 48 3 = 80 ∧
    loopExtraCounts (isLinearLayer 4) 12 28 3 = (8, 24) ∧
    visits 12 28 40 3 = 72 := by
  decide

/-! ## 4. Edge-Case Audit: `qwen4_forward.zig:126` Underflow Precondition -/

/-- In `qwen4_forward.zig:126`, the coda branch computes `visit - (depth - 1) * cl` without
    guarding `depth ≤ 1` (relying on `loop_rt != null ↔ depth ≥ 2` from `LoopRuntime.isActive`).
    In `loop_bundle.zig:29`, `depth = 0` is explicitly guarded by `if (depth_t <= 1) return v`.
    In `u64` arithmetic, calling the unguarded expression `(depth - 1)` at `depth = 0` wraps. -/
theorem visitInfo_depth0_u64_wrap_counterexample :
    let depth : BitVec 64 := 0
    depth - 1 = 0xFFFFFFFFFFFFFFFF#64 := by
  bv_decide

end Qwen4LoopSchedule
