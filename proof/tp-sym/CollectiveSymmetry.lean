/-
  CollectiveSymmetry.lean — Formal collective-emission trace model and lockstep
  symmetry proofs + machine-checked counterexamples across:
    - `src/dsv41/dsv41_forward.zig` (`draftPass`, `draftBatch`, `extendRows`)
    - `src/dsv41/dsv41_model.zig` (`headLogits`, `preparePassHead`, `blockWith`)
    - `src/dsv41/dsv41_serving.zig` (`resolveGreedyHead`, `dsv41DraftMeasuredHeads`,
      `dsv41DraftMeasuredSampled`, `dsv41DraftBatch`, `forwardRowsWith`, `followInternal`)
    - `src/dsv41/dsv41_mla.zig` (`allGatherVocab`, `allGatherLogitsDtype`)
    - `src/dsv41/dsv41_mode.zig` (`pushLocalFullWidth`, `dsparkSharded`, `full_markov_head`)
    - `src/tp.zig` (`tp.sum`, `tp.allGather`, `tp_sum_off`, `local_forward`)

  Verified against Sushi `origin/main` (`0ad4d62e0`) with Lean 4.37.0 (zero `sorry`, zero `axiom`).
-/

namespace SushiTpCollectiveSymmetry

/-- Wire element dtype of a TP collective (`src/tp.zig`, `src/dsv41/dsv41_mla.zig:2367-2384`). -/
inductive WireDType where
  | f32
  | bf16
  | f16
  | u32
  | u8
  deriving DecidableEq, Repr

def WireDType.elemBytes : WireDType → Nat
  | .f32 => 4
  | .bf16 => 2
  | .f16 => 2
  | .u32 => 4
  | .u8 => 1

/-- Exact wire collective operation emitted onto the JACCL RDMA stream. -/
inductive CollectiveOp where
  | allSum (dt : WireDType) (rows cols : Nat)
  | allGather (dt : WireDType) (rows cols : Nat)
  | allGatherVocab (dt : WireDType) (rows pad_vocab : Nat)
  deriving DecidableEq, Repr

/-- Outcome of a single rank executing a forward/draft/verify RPC step:
    either it completes with an exact ordered collective trace, or aborts with a local error
    before/during collectives (leaving peers hanging or forcing `TpLost`). -/
inductive StepResult where
  | ok (trace : List CollectiveOp)
  | errInvalidTpPayload
  | errRowsStreamed
  | errRowsWidth
  | errTpLost
  deriving DecidableEq, Repr

/-- `Heads` enum from `src/dsv41/dsv41_forward.zig`. -/
inductive HeadsWanted where
  | none
  | conf
  | full
  deriving DecidableEq, Repr

/-- `Want` enum from `src/dsv41/dsv41_weights.zig`. -/
inductive Want where
  | last
  | all
  deriving DecidableEq, Repr

/-- Per-rank runtime configuration relevant to collective emission. -/
structure RankConfig where
  world_size : Nat
  rank : Nat
  tp_sum_off : Bool := false
  local_forward : Bool := false
  vocab_sharded : Bool := true
  markov_sharded : Bool := true
  fused : Bool := true
  skip_head : Bool := false
  has_full_markov_head : Bool := false
  adaptive_tp : Bool := false
  dspark_sharded : Bool := false
  logits_dtype : WireDType := .f32
  act_dtype : WireDType := .bf16
  logits_rows : Nat := 16
  has_suppress_mask : Bool := false
  suppress_slice_ok : Bool := true
  tap_or_trace : Bool := false
  profile_on : Bool := false
  head_stq : Bool := true
  max_concurrent : Nat := 4
  served_joined_rows : Nat := 16
  serves_rows : Bool := true
  route_spec : Bool := false
  deriving DecidableEq, Repr

/-- Whether `tp.on()` is active on this rank (`src/tp.zig:337-339`, `1128`). -/
def tpWireOn (cfg : RankConfig) : Bool :=
  cfg.world_size > 1 && !cfg.local_forward && !cfg.tp_sum_off

/-- Whether `tp.isFollower()` holds (`src/tp.zig:346-348`). -/
def isFollower (cfg : RankConfig) : Bool :=
  cfg.world_size > 1 && cfg.rank > 0

/-- Helper: repeat `n` copies of `ops`. -/
def repeatOps (n : Nat) (ops : List CollectiveOp) : List CollectiveOp :=
  match n with
  | 0 => []
  | k + 1 => ops ++ repeatOps k ops

/-- One transformer layer `blockWith` emits 2 `allSum`s (attention `o_sum` at `dsv41_model.zig:1276`,
    MoE `sum` at `dsv41_model.zig:1332`) when `tpWireOn`. -/
def blockOps (cfg : RankConfig) (rows dim : Nat) : List CollectiveOp :=
  if tpWireOn cfg then
    [.allSum cfg.act_dtype rows dim, .allSum cfg.act_dtype rows dim]
  else
    []

-- ============================================================================
-- Section 1: Exact Model of `draftPass` (`src/dsv41/dsv41_forward.zig:1376-1573`)
-- ============================================================================

/-- Exact collective trace of `dsv41_forward.zig:draftPass`.
    Every branch mirrors lines 1397-1540 verbatim:
      - `n_mtp` stage blocks (`2 * n_mtp` `allSum`s)
      - line 1430: `if (skip_head && !vocab_sharded) return`
      - line 1439: `use_packed = vocab_sharded && markov_sharded && !with_heads && fused`
      - line 1440: `if (vocab_sharded && !use_packed)` -> `allGatherVocab(B, pad_vocab)`
      - line 1441-1446: `if (markov_sharded && !use_packed && !has_full_markov_head)` -> `allGatherVocab(markov_rank, pad_vocab)`
      - line 1447: `if (vocab_sharded && !use_packed && (skip_head || isFollower)) return`
      - line 1517: `for 0..B`: `if (use_packed)` -> `allGather(.u32, 1, 2)` -/
def draftPassTrace (cfg : RankConfig) (n_mtp B dim markov_rank pad_vocab : Nat)
    (heads_wanted : HeadsWanted) (draft_sample : Bool) : List CollectiveOp :=
  let stages := repeatOps n_mtp (blockOps cfg B dim)
  if cfg.skip_head && !cfg.vocab_sharded then
    stages
  else
    let with_heads := (heads_wanted == .full) || draft_sample
    let sharded := cfg.vocab_sharded
    let markov_sharded := sharded && cfg.markov_sharded
    let use_packed := sharded && markov_sharded && !with_heads && cfg.fused
    let wire := tpWireOn cfg
    let lg_ops :=
      if wire && sharded && !use_packed then
        [.allGatherVocab cfg.logits_dtype B pad_vocab]
      else []
    let mh_ops :=
      if wire && markov_sharded && !use_packed && !cfg.has_full_markov_head then
        [.allGatherVocab cfg.logits_dtype markov_rank pad_vocab]
      else []
    if sharded && !use_packed && (cfg.skip_head || isFollower cfg) then
      stages ++ lg_ops ++ mh_ops
    else
      let loop_ops :=
        if !draft_sample && use_packed && wire then
          repeatOps B [.allGather .u32 1 2]
        else []
      stages ++ lg_ops ++ mh_ops ++ loop_ops

/-- Exact collective trace of `dsv41_forward.zig:draftBatch` (lines 1618-1826).
    For `n_reqs = 1`, delegates to `draftPass` (`draftMeasuredWith`, `draft_sample = false`).
    For `n_reqs >= 2`, runs one joined stage pass over `total_b = widths.sum`, one `logits` gather,
    optional `markov_head` gather, and (if `use_packed`) `total_b` packed `[1, 2]` u32 gathers. -/
def draftBatchTrace (cfg : RankConfig) (n_mtp dim markov_rank pad_vocab : Nat)
    (widths : List Nat) (heads_wanted : HeadsWanted) : StepResult :=
  let n_reqs := widths.length
  let total_b := widths.foldl (· + ·) 0
  if n_reqs == 0 then
    .errRowsWidth
  else if n_reqs == 1 then
    .ok (draftPassTrace cfg n_mtp total_b dim markov_rank pad_vocab heads_wanted false)
  else if total_b == 0 || total_b > cfg.served_joined_rows then
    .errRowsWidth
  else
    let stages := repeatOps n_mtp (blockOps cfg total_b dim)
    if cfg.skip_head && !cfg.vocab_sharded then
      .ok stages
    else
      let with_heads := heads_wanted == .full
      let sharded := cfg.vocab_sharded
      let markov_sharded := sharded && cfg.markov_sharded
      let use_packed := sharded && markov_sharded && !with_heads && cfg.fused
      let wire := tpWireOn cfg
      let lg_ops :=
        if wire && sharded && !use_packed then
          [.allGatherVocab cfg.logits_dtype total_b pad_vocab]
        else []
      let mh_ops :=
        if wire && markov_sharded && !use_packed && !cfg.has_full_markov_head then
          [.allGatherVocab cfg.logits_dtype markov_rank pad_vocab]
        else []
      if sharded && !use_packed && (cfg.skip_head || isFollower cfg) then
        .ok (stages ++ lg_ops ++ mh_ops)
      else
        let loop_ops :=
          if use_packed && wire then
            repeatOps total_b [.allGather .u32 1 2]
          else []
        .ok (stages ++ lg_ops ++ mh_ops ++ loop_ops)

/-- RPC wire encoding for `.draft` (`dsv41_serving.zig:1483, 1518, 2058`):
    `dsv41DraftMeasuredSampled` sends `full_heads = true`, so follower receives `heads_wanted = .full`
    and `draft_sample = false`. `dsv41DraftMeasuredHeads` forwards `heads_wanted == .full`. -/
def followerDraftHeads (leader_heads : HeadsWanted) (leader_sample : Bool) : HeadsWanted :=
  if leader_heads == .full || leader_sample then .full else .conf

/-- Predicate: two ranks share identical collective-shaping config (ignoring `rank` and `skip_head`). -/
def sameDraftClusterConfig (c0 c1 : RankConfig) : Prop :=
  c0.world_size = c1.world_size ∧
  c0.tp_sum_off = c1.tp_sum_off ∧
  c0.local_forward = c1.local_forward ∧
  c0.vocab_sharded = c1.vocab_sharded ∧
  c0.markov_sharded = c1.markov_sharded ∧
  c0.fused = c1.fused ∧
  c0.has_full_markov_head = c1.has_full_markov_head ∧
  c0.logits_dtype = c1.logits_dtype ∧
  c0.act_dtype = c1.act_dtype

/-- POSITIVE THEOREM 1 (`draftPass` lockstep symmetry):
    Under uniform cluster config, rank 0 (leader, with ANY `heads_wanted`, ANY `draft_sample`,
    ANY `skip_head`) and rank `r > 0` (follower receiving `followerDraftHeads` via `encodeDraftWire`,
    with ANY `skip_head`) emit **bit-for-bit identical collective traces**! -/
theorem draftPass_lockstep_uniform (c0 cr : RankConfig)
    (hcfg : sameDraftClusterConfig c0 cr)
    (n_mtp B dim markov_rank pad_vocab : Nat)
    (leader_heads : HeadsWanted) (draft_sample : Bool) :
    draftPassTrace c0 n_mtp B dim markov_rank pad_vocab leader_heads draft_sample =
    draftPassTrace cr n_mtp B dim markov_rank pad_vocab
      (followerDraftHeads leader_heads draft_sample) false := by
  rcases hcfg with ⟨hws, hso, hlf, hvs, hms, hfu, hfmh, hldt, hadt⟩
  unfold draftPassTrace followerDraftHeads blockOps tpWireOn isFollower
  rw [hws, hso, hlf, hvs, hms, hfu, hfmh, hldt, hadt]
  cases cr.vocab_sharded <;> cases cr.markov_sharded <;> cases cr.fused <;>
    cases c0.skip_head <;> cases cr.skip_head <;> cases leader_heads <;> cases draft_sample <;>
    cases cr.has_full_markov_head <;> simp

/-- POSITIVE THEOREM 2 (`draftBatch` lockstep symmetry):
    Under uniform cluster config + equal `served_joined_rows`, rank 0 and rank `r > 0`
    emit identical `StepResult`s for ALL `widths` (`n_reqs = 0, 1, 2, ...`). -/
theorem draftBatch_lockstep_uniform (c0 cr : RankConfig)
    (hcfg : sameDraftClusterConfig c0 cr)
    (hcap : c0.served_joined_rows = cr.served_joined_rows)
    (n_mtp dim markov_rank pad_vocab : Nat)
    (widths : List Nat) (heads_wanted : HeadsWanted) :
    draftBatchTrace c0 n_mtp dim markov_rank pad_vocab widths heads_wanted =
    draftBatchTrace cr n_mtp dim markov_rank pad_vocab widths heads_wanted := by
  unfold draftBatchTrace
  by_cases h0 : widths.length = 0
  · simp [h0]
  · by_cases h1 : widths.length = 1
    · simp only [h1, beq_iff_eq, ↓reduceIte]
      have hsub := draftPass_lockstep_uniform c0 cr hcfg n_mtp (widths.foldl (· + ·) 0)
        dim markov_rank pad_vocab heads_wanted false
      have hf : followerDraftHeads heads_wanted false =
          (if heads_wanted == .full then .full else .conf) := by
        cases heads_wanted <;> rfl
      -- In `draftPassTrace`, `.none` and `.conf` both yield `with_heads = false`.
      have hnc : ∀ hw : HeadsWanted,
          draftPassTrace cr n_mtp (widths.foldl (· + ·) 0) dim markov_rank pad_vocab hw false =
          draftPassTrace cr n_mtp (widths.foldl (· + ·) 0) dim markov_rank pad_vocab
            (followerDraftHeads hw false) false := by
        intro hw; cases hw <;> rfl
      rw [hsub, ← hnc]
    · simp only [h0, h1, beq_iff_eq, ↓reduceIte, hcap]
      by_cases hbad : widths.foldl (· + ·) 0 = 0 ∨ widths.foldl (· + ·) 0 > cr.served_joined_rows
      · simp [hbad]
      · simp only [hbad, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq, ↓reduceIte]
        rcases hcfg with ⟨hws, hso, hlf, hvs, hms, hfu, hfmh, hldt, hadt⟩
        unfold blockOps tpWireOn isFollower
        rw [hws, hso, hlf, hvs, hms, hfu, hfmh, hldt, hadt]
        cases cr.vocab_sharded <;> cases cr.markov_sharded <;> cases cr.fused <;>
          cases c0.skip_head <;> cases cr.skip_head <;> cases heads_wanted <;>
          cases cr.has_full_markov_head <;> simp

-- ============================================================================
-- Section 2: Exact Model of `resolveGreedyHead`, `headLogits`, `preparePassHead`
--            (`src/dsv41/dsv41_serving.zig:893-905`, `src/dsv41/dsv41_model.zig:4574-4705`)
-- ============================================================================

structure GreedyRes where
  greedy_head : Bool
  use_suppress : Bool
  deriving DecidableEq, Repr

/-- Exact model of `dsv41_serving.zig:893-905` (`resolveGreedyHead`). -/
def resolveGreedyHead (cfg : RankConfig) (argmax_only want_logprobs allow_suppress : Bool) :
    Except Unit GreedyRes :=
  let g0 := argmax_only && !want_logprobs && cfg.vocab_sharded && !cfg.tap_or_trace && !cfg.skip_head
  let use_sup := if g0 && allow_suppress then cfg.has_suppress_mask && cfg.suppress_slice_ok else false
  if isFollower cfg then
    if argmax_only && allow_suppress && !use_sup then
      .error () -- `error.Dsv41InvalidTpPayload`
    else
      .ok { greedy_head := g0, use_suppress := use_sup }
  else if g0 && allow_suppress && cfg.has_suppress_mask && !use_sup then
    .ok { greedy_head := false, use_suppress := use_sup }
  else
    .ok { greedy_head := g0, use_suppress := use_sup }

/-- Exact model of `dsv41_model.zig:4660-4705` (`headLogits`). -/
def headLogitsOps (cfg : RankConfig) (L pad_vocab : Nat) (want : Want)
    (greedy_head want_logprobs : Bool) : List CollectiveOp :=
  if !tpWireOn cfg || !cfg.vocab_sharded then
    []
  else
    let rows := match want with | .last => 1 | .all => L
    let greedy := greedy_head && !want_logprobs
    let rows_ok := (want == .last) || (L == 1) || (cfg.logits_rows > 0 && rows ≤ cfg.logits_rows)
    if rows_ok && greedy then
      -- `localMaxIdxMasked` emits `[rows * 32, 2]` uint32 (`dsv41_kernels.zig:5036-5038`)
      [.allGather .u32 (rows * 32) 2]
    else
      [.allGatherVocab cfg.logits_dtype rows pad_vocab]

/-- Exact model of `dsv41_model.zig:4574-4633` (`preparePassHead` + `finishPassHead`).
    When `spec_ring_nonempty = true` and `prof_active = false`, queues `headLogits` BEFORE
    `settleLast`; if `missed = true`, frees it and runs `headLogits` a SECOND time! -/
def preparePassHeadOps (cfg : RankConfig) (L pad_vocab : Nat) (want : Want)
    (greedy_head want_logprobs spec_ring_nonempty prof_active missed : Bool) : List CollectiveOp :=
  let queued := spec_ring_nonempty && !prof_active
  let first := if queued then headLogitsOps cfg L pad_vocab want greedy_head want_logprobs else []
  let second := if !queued || missed then headLogitsOps cfg L pad_vocab want greedy_head want_logprobs else []
  first ++ second

/-- POSITIVE THEOREM 3 (`preparePassHead` lockstep symmetry when `spec_ring` is empty):
    When `route_spec = false` (`spec_ring_nonempty = false`) and ranks agree on head config,
    `preparePassHeadOps` emits the exact same single head collective on every rank (regardless of `missed`!). -/
theorem preparePassHead_lockstep_no_spec (c0 cr : RankConfig)
    (hws : c0.world_size = cr.world_size)
    (hso : c0.tp_sum_off = cr.tp_sum_off)
    (hlf : c0.local_forward = cr.local_forward)
    (hvs : c0.vocab_sharded = cr.vocab_sharded)
    (hldt : c0.logits_dtype = cr.logits_dtype)
    (hlr : c0.logits_rows = cr.logits_rows)
    (L pad_vocab : Nat) (want : Want) (greedy want_lp prof0 profr miss0 missr : Bool) :
    preparePassHeadOps c0 L pad_vocab want greedy want_lp false prof0 miss0 =
    preparePassHeadOps cr L pad_vocab want greedy want_lp false profr missr := by
  unfold preparePassHeadOps headLogitsOps tpWireOn
  rw [hws, hso, hlf, hvs, hldt, hlr]
  simp

-- ============================================================================
-- Section 3: Exact Model of `extendRows` (`src/dsv41/dsv41_forward.zig:61-176`)
--            & `forwardRowsWith` (`src/dsv41/dsv41_serving.zig:1233-1282`)
-- ============================================================================

/-- Collective trace of `forwardRowsWith` -> `extendRows` head stage (excluding identical
    backbone `2 * layers` `allSum`s). -/
def extendRowsHeadResult (cfg : RankConfig) (seg_lens : List Nat) (pad_vocab : Nat)
    (spec_ring_nonempty missed : Bool) : StepResult :=
  let n := seg_lens.length
  let total_rows := seg_lens.foldl (· + ·) 0
  if !cfg.serves_rows then
    .errRowsStreamed
  else if n == 0 || total_rows == 0 || total_rows > cfg.served_joined_rows then
    .errRowsWidth
  else if !tpWireOn cfg || !cfg.vocab_sharded then
    .ok []
  else if cfg.head_stq && !cfg.tap_or_trace && !cfg.profile_on then
    -- Fast joined head path (`dsv41_forward.zig:109-151`)
    let first := if spec_ring_nonempty then [.allGatherVocab cfg.logits_dtype total_rows pad_vocab] else []
    let second := if !spec_ring_nonempty || missed then [.allGatherVocab cfg.logits_dtype total_rows pad_vocab] else []
    .ok (first ++ second)
  else
    -- Fallback per-request head path (`dsv41_forward.zig:163-171`): emits ONE `allGatherVocab` PER segment!
    .ok (seg_lens.map fun len =>
      .allGatherVocab cfg.logits_dtype (if len > 1 then len else 1) pad_vocab)

-- ============================================================================
-- Section 4: Adaptive TP Local-Full-Width Draft Safety
--            (`src/dsv41/dsv41_serving.zig:1287, 1476, 1511`, `dsv41_mode.zig:295-304`)
-- ============================================================================

/-- Models leader entering `dsv41DraftMeasuredHeads` with adaptive TP:
    when `adaptive_tp && !dspark_sharded && world_size > 1 && rank == 0`,
    `pushLocalFullWidth` sets `local_forward = true`, suppressing both `tp.lead(.draft)`
    and every wire collective (`tp.on() == false`). Followers stay idle (`0` collectives). -/
def adaptiveLeaderDraftWireOps (cfg : RankConfig) (n_mtp B dim markov_rank pad_vocab : Nat)
    (heads : HeadsWanted) (draft_sample : Bool) : (Bool × List CollectiveOp) :=
  let push_local := cfg.adaptive_tp && cfg.rank == 0 && cfg.world_size > 1 && !cfg.dspark_sharded
  let eff_cfg := if push_local then { cfg with local_forward := true } else cfg
  let sent_rpc := tpWireOn eff_cfg && eff_cfg.rank == 0
  (sent_rpc, draftPassTrace eff_cfg n_mtp B dim markov_rank pad_vocab heads draft_sample)

/-- POSITIVE THEOREM 4 (`pushLocalFullWidth` local-draft safety):
    When `adaptive_tp = true ∧ dspark_sharded = false`, rank 0 sends NO `.draft` RPC
    and emits ZERO RDMA collectives, matching idle followers (`[]`). -/
theorem adaptiveDraft_local_full_width_safe (cfg : RankConfig)
    (hadapt : cfg.adaptive_tp = true)
    (hlead : cfg.rank = 0)
    (hws : cfg.world_size > 1)
    (hno_ds : cfg.dspark_sharded = false)
    (n_mtp B dim markov_rank pad_vocab : Nat)
    (heads : HeadsWanted) (draft_sample : Bool) :
    adaptiveLeaderDraftWireOps cfg n_mtp B dim markov_rank pad_vocab heads draft_sample = (false, []) := by
  have hrep : ∀ k, repeatOps k ([] : List CollectiveOp) = [] := by
    intro k; induction k with | zero => rfl | succ k ih => simp [repeatOps, ih]
  unfold adaptiveLeaderDraftWireOps draftPassTrace blockOps tpWireOn
  simp [hadapt, hlead, hws, hno_ds, hrep]

-- ============================================================================
-- Section 5: MACHINE-CHECKED COUNTEREXAMPLES (Real Lockstep Violations!)
-- ============================================================================

/-- Base TP2 sharded DSV4.1 configuration (`world_size = 2`). -/
def baseTp2 (rk : Nat) : RankConfig :=
  { world_size := 2, rank := rk }

/-- **COUNTEREXAMPLE 1 (`SUSHI_DSV41_COMPOSED` / `fused` mismatch — UNGUARDED by `tpConfigDigest`!):**
    - File: `src/dsv41/dsv41_forward.zig:1438-1440, 1517-1519` & `src/dsv41/dsv41_serving.zig:239`.
    - Rank 0 has `fused = true` (default), Rank 1 has `SUSHI_DSV41_COMPOSED=1` (`fused = false`).
    - On greedy draft (`B = 5`, `heads_wanted = .conf`, `draft_sample = false`):
      * Rank 0 takes `use_packed = true` → emits 5 × `allGather(.u32, 1, 2)` (40 B total).
      * Rank 1 takes `use_packed = false` → emits `allGatherVocab(.f32, 5, 64640)` + `allGatherVocab(.f32, 64, 64640)` (> 17 MB)!
    - Result: **Immediate RDMA count, dtype, and byte-length mismatch (deadlock)!** -/
theorem ce_fused_mismatch_draftPass :
    let c0 := { baseTp2 0 with fused := true }
    let c1 := { baseTp2 1 with fused := false }
    draftPassTrace c0 2 5 5120 64 64640 .conf false ≠
    draftPassTrace c1 2 5 5120 64 64640 .conf false := by
  decide

/-- **COUNTEREXAMPLE 2 (`adaptive_tp` / `full_markov_head` mismatch — UNGUARDED by `tpConfigDigest`!):**
    - File: `src/dsv41/dsv41_forward.zig:1441-1446, 1716-1721` & `src/dsv41/dsv41_mode.zig:223`.
    - Rank 0 has `adaptive_modes.full_markov_head != none` (`--adaptive-tp`), Rank 1 has static TP (`adaptive_modes == null`).
    - On sampled draft (`draft_sample = true` -> follower `heads_wanted = .full`, `use_packed = false`):
      * Rank 0 skips `markov_head` gather → emits **1** `allGatherVocab` (`logits` only).
      * Rank 1 gathers `mh_t` → emits **2** `allGatherVocab`s (`logits` AND `markov_head`).
    - Result: **Collective count mismatch (1 vs 2) → RDMA hang/deadlock!** -/
theorem ce_adaptive_full_markov_head_mismatch :
    let c0 := { baseTp2 0 with adaptive_tp := true, dspark_sharded := true, has_full_markov_head := true }
    let c1 := { baseTp2 1 with adaptive_tp := false, has_full_markov_head := false }
    draftPassTrace c0 2 5 5120 64 64640 .full true ≠
    draftPassTrace c1 2 5 5120 64 64640 (followerDraftHeads .full true) false := by
  decide

/-- **COUNTEREXAMPLE 3 (`SUSHI_DS41_TP_LOGITS_DTYPE` mismatch — UNGUARDED by `tpConfigDigest`!):**
    - File: `src/dsv41/dsv41_mla.zig:2374, 2415-2422`.
    - Rank 0 has `SUSHI_DS41_TP_LOGITS_DTYPE=bf16` (2 B/elem), Rank 1 leaves it unset (`f32`, 4 B/elem).
    - On ANY `allGatherVocab` (`headLogits`, `extendRows`, `draftPass`, `draftBatch`):
      * Rank 0 posts a 2× smaller RDMA buffer than Rank 1! -/
theorem ce_logits_dtype_mismatch :
    let c0 := { baseTp2 0 with logits_dtype := .bf16 }
    let c1 := { baseTp2 1 with logits_dtype := .f32 }
    headLogitsOps c0 1 64640 .last false false ≠
    headLogitsOps c1 1 64640 .last false false := by
  decide

/-- **COUNTEREXAMPLE 4 (`resolveGreedyHead` follower `skip_head`/`tap`/`trace` silent fallthrough!):**
    - File: `src/dsv41/dsv41_serving.zig:891-904` & `src/dsv41/dsv41_model.zig:4669-4691`.
    - Leader sends `argmax_only = true, allow_suppress = false` (greedy unmasked decode/verify).
    - Follower has `skip_head = true` (or `tap/trace != null`).
    - Line 891 sets `greedy_head = false` on follower, and line 897 ONLY guards
      `if (ctx.argmax_only && ctx.allow_suppress && !use_suppress)` — missing `if (ctx.argmax_only && !greedy_head)`!
    - Follower silently succeeds in `resolveGreedyHead` with `greedy_head = false` and emits
      `allGatherVocab(.f32, 1, 64640)` while leader emits `allGather(.u32, 32, 2)`! -/
theorem ce_resolveGreedyHead_follower_silent_fallthrough :
    let c0 := { baseTp2 0 with skip_head := false }
    let c1 := { baseTp2 1 with skip_head := true }
    ∃ g0 g1,
      resolveGreedyHead c0 true false false = .ok g0 ∧
      resolveGreedyHead c1 true false false = .ok g1 ∧
      headLogitsOps c0 1 64640 .last g0.greedy_head false ≠
      headLogitsOps c1 1 64640 .last g1.greedy_head false := by
  refine ⟨{ greedy_head := true, use_suppress := false },
          { greedy_head := false, use_suppress := false }, rfl, rfl, by decide⟩

/-- **COUNTEREXAMPLE 5 (`preparePassHead` speculative routing miss asymmetry):**
    - File: `src/dsv41/dsv41_model.zig:4579-4590` & `src/dsv41/dsv41_forward.zig:116-145`.
    - Formally certifies WHY `m.route_spec = false` (`dsv41_model.zig:1084`, `dsv41_mode.zig:60`)
      is a mandatory TP safety invariant: if `spec_ring_nonempty = true` and one rank suffers a
      speculative route miss (`missed = true`) while a peer hits (`missed = false`), the missing
      rank emits TWO `allGatherVocab` collectives while the hitting rank emits ONE! -/
theorem ce_preparePassHead_spec_miss_asymmetry :
    let c0 := baseTp2 0
    let c1 := baseTp2 1
    preparePassHeadOps c0 1 64640 .last false false true false false ≠
    preparePassHeadOps c1 1 64640 .last false false true false true := by
  decide

/-- **COUNTEREXAMPLE 6 (`max_concurrent` / `serves_rows` mismatch on `.forward_rows` — UNGUARDED by `tpConfigDigest`!):**
    - File: `src/dsv41/dsv41_serving.zig:305, 1211, 1240, 2134-2165`.
    - Leader launches with `--max-concurrent 4` (`serves_rows = true`), follower with `--max-concurrent 1` (`serves_rows = false`).
    - Both pass `tpConfigDigest`; on first joined decode (`seg_lens = [1, 1]`):
      * Leader emits `allGatherVocab(.f32, 2, 64640)` (after backbone `allSum`s).
      * Follower aborts with `error.Dsv41RowsStreamed` before entering collectives! -/
theorem ce_extendRows_max_concurrent_divergence :
    let c0 := { baseTp2 0 with max_concurrent := 4, serves_rows := true }
    let c1 := { baseTp2 1 with max_concurrent := 1, serves_rows := false }
    extendRowsHeadResult c0 [1, 1] 64640 false false ≠
    extendRowsHeadResult c1 [1, 1] 64640 false false := by
  decide

/-- **COUNTEREXAMPLE 7 (`headLogits` multi-row verify `logits_rows` mismatch):**
    - File: `src/dsv41/dsv41_model.zig:4669`.
    - On multi-row greedy verify (`L = 6`, `want = .all`, `greedy_head = true`):
      * Rank 0 has `logits_rows = 16` → `rows <= logits_rows` is true → emits `allGather(.u32, 192, 2)`.
      * Rank 1 has `logits_rows = 0` → `rows <= logits_rows` is false → emits `allGatherVocab(.f32, 6, 64640)`. -/
theorem ce_headLogits_logits_rows_mismatch :
    let c0 := { baseTp2 0 with logits_rows := 16 }
    let c1 := { baseTp2 1 with logits_rows := 0 }
    headLogitsOps c0 6 64640 .all true false ≠
    headLogitsOps c1 6 64640 .all true false := by
  decide

/-- **COUNTEREXAMPLE 8 (`SUSHI_TP_SUM=off` mismatch — UNGUARDED by `tpConfigDigest`!):**
    - File: `src/tp.zig:498-505, 1128`.
    - Rank 0 sets `SUSHI_TP_SUM=off` (`tp_sum_off = true`), Rank 1 does not (`tp_sum_off = false`).
    - Both pass `tpConfigDigest`; Rank 0 emits 0 wire collectives while Rank 1 blocks forever in RDMA! -/
theorem ce_tp_sum_off_mismatch :
    let c0 := { baseTp2 0 with tp_sum_off := true }
    let c1 := { baseTp2 1 with tp_sum_off := false }
    blockOps c0 1 5120 ≠ blockOps c1 1 5120 := by
  decide

-- ============================================================================
-- Section 6: Optimization Soundness Theorem — Eliminating Redundant Static-TP
--            `markov_head` `allGatherVocab` (`dsv41_forward.zig:1441-1446, 1716-1721`)
-- ============================================================================

/-- Setting `has_full_markov_head := true` on ALL ranks (e.g., by caching the gathered
    static `markov_head` weight once on load/first-use, or leaving `markov_head` unsharded
    like `markov_embed` — only ~16 MB in BF16!) preserves exact lockstep symmetry AND strictly
    reduces the collective count on sampled / full-head drafts by 1 full `[markov_rank, pad_vocab]`
    RDMA `allGatherVocab` per draft round! -/
theorem opt_cache_full_markov_head_preserves_symmetry_and_saves_collective
    (c0 cr : RankConfig)
    (hcfg : sameDraftClusterConfig c0 cr)
    (hwire : tpWireOn c0 = true)
    (hvs : c0.vocab_sharded = true)
    (hms : c0.markov_sharded = true)
    (hno_cache : c0.has_full_markov_head = false)
    (n_mtp B dim markov_rank pad_vocab : Nat) :
    let c0_opt := { c0 with has_full_markov_head := true }
    let cr_opt := { cr with has_full_markov_head := true }
    (draftPassTrace c0_opt n_mtp B dim markov_rank pad_vocab .full true =
     draftPassTrace cr_opt n_mtp B dim markov_rank pad_vocab .full false) ∧
    ((draftPassTrace c0_opt n_mtp B dim markov_rank pad_vocab .full true).length + 1 =
     (draftPassTrace c0 n_mtp B dim markov_rank pad_vocab .full true).length) := by
  rcases hcfg with ⟨hws, hso, hlf, hvs', hms', hfu, hfmh, hldt, hadt⟩
  refine ⟨?_, ?_⟩
  · apply draftPass_lockstep_uniform
    exact ⟨hws, hso, hlf, hvs', hms', hfu, rfl, hldt, hadt⟩
  · unfold draftPassTrace blockOps tpWireOn isFollower at *
    simp only [hwire, hvs, hms, hno_cache, Bool.and_true, Bool.and_false, Bool.not_false,
      Bool.not_true, Bool.true_and, Bool.false_and, Bool.or_true, beq_self_eq_true,
      ↓reduceIte, Bool.false_eq_true]
    cases c0.skip_head <;> cases (decide (c0.world_size > 1) && decide (c0.rank > 0)) <;>
      simp [List.length_append]

end SushiTpCollectiveSymmetry
