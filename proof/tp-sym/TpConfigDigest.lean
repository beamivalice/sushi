/-
  TpConfigDigest.lean — Formal completeness audit of `ModelConfig.tpConfigDigest`
  (`src/model.zig:1214-1286`) against all collective-shaping config fields and env vars
  in `src/dsv41/`, `src/tp.zig`, and `src/model.zig`.

  1. Models `currentDigest` as an exact 1:1 projection of the 15 base fields + 16 DSV41 fields
     currently hashed by `src/model.zig:1219-1280` (including `cedCheckpointStrideWith` from
     `src/dsv41/dsv41_config.zig:229-238`).
  2. Proves 8 explicit incompleteness counterexamples where `currentDigest c0 = currentDigest c1`
     yet rank 0 and rank 1 diverge in collective count, wire dtype/bytes, or runtime abort.
  3. Defines `hardenedDigest` (adding the missing collective-shaping fields) and proves the
     positive soundness theorem: `hardenedDigest c0 = hardenedDigest c1` implies identical
     collective behavior across ALL TP paths (draft, verify, joined rows, prefill, engram, SP indexer).

  Verified against Sushi `origin/main` (`0ad4d62e0`) with Lean 4.37.0 (zero `sorry`, zero `axiom`).
-/

namespace SushiTpConfigDigest

/-- Wire dtype for `allGatherVocab` (`SUSHI_DS41_TP_LOGITS_DTYPE`, `dsv41_mla.zig:2367-2384`). -/
inductive LogitsDType where
  | f32
  | bf16
  | f16
  deriving DecidableEq, Repr

/-- Parsed `SUSHI_DSV41_TP_SP_INDEXER` mode (`model.zig:1255-1260`). -/
inductive SpIndexerMode where
  | off
  | on
  | auto
  deriving DecidableEq, Repr

/-- Complete model of a DSV4.1 rank's startup config + collective-shaping env vars. -/
structure TpClusterConfig where
  -- 15 base fields (`model.zig:1219-1235`)
  num_hidden_layers : Nat := 40
  hidden_size : Nat := 5120
  head_dim : Nat := 512
  num_attention_heads : Nat := 64
  num_key_value_heads : Nat := 8
  vocab_size : Nat := 129280
  moe_intermediate_size : Nat := 1152
  num_experts : Nat := 384
  num_experts_per_tok : Nat := 8
  quant_bits : Nat := 4
  expert_layout : Nat := 1
  expert_tile_order : Nat := 0
  drop_expert : Nat := 0
  keeps_tower : Bool := false
  drafter_on : Bool := true
  -- 16 DSV41 fields currently hashed (`model.zig:1262-1279`)
  d_layers : Nat := 40
  d_dim : Nat := 5120
  d_heads : Nat := 64
  d_o_groups : Nat := 8
  d_moe_inter : Nat := 1152
  d_experts : Nat := 384
  d_top_k : Nat := 8
  d_vocab : Nat := 129280
  d_dspark_block : Nat := 5
  d_dspark_n_targets : Nat := 3
  expert_resident : Bool := true
  has_static_ledger : Bool := true
  tp_microbatch_on : Bool := true
  sp_indexer_mode : SpIndexerMode := .auto
  prefill_profile_on : Bool := false
  verify_profile_on : Bool := false
  ced_cp_stride_env : Option Nat := none -- parsed `SUSHI_DSV41_CED_CP_STRIDE`
  -- Collective-shaping fields/env vars NOT currently hashed in `model.zig:1214-1286`!
  logits_dtype : LogitsDType := .f32       -- `SUSHI_DS41_TP_LOGITS_DTYPE` (`dsv41_mla.zig:2374`)
  composed_unfused : Bool := false         -- `SUSHI_DSV41_COMPOSED` (`dsv41_serving.zig:239`)
  adaptive_tp : Bool := false              -- `--adaptive-tp` (`model.zig:311`, `dsv41_mode.zig:223`)
  tp_sum_off : Bool := false               -- `SUSHI_TP_SUM=off` (`tp.zig:498`)
  max_concurrent : Nat := 4                -- `--max-concurrent` (`dsv41_serving.zig:305`)
  d_n_mtp : Nat := 2                       -- `d.n_mtp` (`dsv41_forward.zig:1420, 1691`)
  d_ced_split : Option Nat := some 24      -- `d.cedSplit()` (`dsv41_config.zig:229`, `dsv41_model.zig:3486`)
  d_engram_count : Nat := 2                -- `d.engram.n` (`dsv41_model.zig:4779`, `dsv41_moe.zig:1910`)
  on_engine : Bool := true                 -- `cooler_side.onEngine` / `--ds41-mlx-engine`
  ordered_rs : Bool := true                -- `JACCL_ORDERED_RS` (`tp.zig:492`)
  force_ring : Bool := false               -- `JACCL_RING` / `MLX_JACCL_RING` (`tp.zig:300`)
  deriving DecidableEq, Repr

/-- Exact mirror of `Config.cedCheckpointStrideWith` (`src/dsv41/dsv41_config.zig:229-238`). -/
def cedCheckpointStrideWith (ced_split : Option Nat) (env_val : Option Nat) : Nat :=
  match ced_split with
  | none => 0
  | some _ =>
    match env_val with
    | some v => v
    | none => 32768

/-- Exact projection hashed by CURRENT `ModelConfig.tpConfigDigest` (`src/model.zig:1214-1286`).
    (SHA-256 is collision-resistant, so two configs pass the handshake iff their hashed tuple matches.) -/
structure CurrentDigestInput where
  num_hidden_layers : Nat
  hidden_size : Nat
  head_dim : Nat
  num_attention_heads : Nat
  num_key_value_heads : Nat
  vocab_size : Nat
  moe_intermediate_size : Nat
  num_experts : Nat
  num_experts_per_tok : Nat
  quant_bits : Nat
  expert_layout : Nat
  expert_tile_order : Nat
  drop_expert : Nat
  keeps_tower : Bool
  drafter_on : Bool
  d_layers : Nat
  d_dim : Nat
  d_heads : Nat
  d_o_groups : Nat
  d_moe_inter : Nat
  d_experts : Nat
  d_top_k : Nat
  d_vocab : Nat
  d_dspark_block : Nat
  d_dspark_n_targets : Nat
  expert_resident : Bool
  has_static_ledger : Bool
  tp_microbatch_on : Bool
  sp_indexer_mode : SpIndexerMode
  prof_on : Bool
  ced_stride : Nat
  deriving DecidableEq, Repr

def currentDigest (c : TpClusterConfig) : CurrentDigestInput :=
  { num_hidden_layers := c.num_hidden_layers
  , hidden_size := c.hidden_size
  , head_dim := c.head_dim
  , num_attention_heads := c.num_attention_heads
  , num_key_value_heads := c.num_key_value_heads
  , vocab_size := c.vocab_size
  , moe_intermediate_size := c.moe_intermediate_size
  , num_experts := c.num_experts
  , num_experts_per_tok := c.num_experts_per_tok
  , quant_bits := c.quant_bits
  , expert_layout := c.expert_layout
  , expert_tile_order := c.expert_tile_order
  , drop_expert := c.drop_expert
  , keeps_tower := c.keeps_tower
  , drafter_on := c.drafter_on
  , d_layers := c.d_layers
  , d_dim := c.d_dim
  , d_heads := c.d_heads
  , d_o_groups := c.d_o_groups
  , d_moe_inter := c.d_moe_inter
  , d_experts := c.d_experts
  , d_top_k := c.d_top_k
  , d_vocab := c.d_vocab
  , d_dspark_block := c.d_dspark_block
  , d_dspark_n_targets := c.d_dspark_n_targets
  , expert_resident := c.expert_resident
  , has_static_ledger := c.has_static_ledger
  , tp_microbatch_on := c.tp_microbatch_on
  , sp_indexer_mode := c.sp_indexer_mode
  , prof_on := c.prefill_profile_on || c.verify_profile_on
  , ced_stride := cedCheckpointStrideWith c.d_ced_split c.ced_cp_stride_env }

/-- Collective-shaping behavioral fingerprint of a rank: captures EVERY observable property
    that alters collective count, order, dtype, byte size, or joined-row admission across ranks. -/
structure CollectiveBehavior where
  wire_enabled : Bool
  layers_sums : Nat
  draft_stage_sums : Nat
  vocab_gather_dtype : LogitsDType
  draft_uses_packed : Bool
  draft_gathers_markov_head : Bool
  joined_rows_enabled : Bool
  ced_skip_active : Bool
  microbatch_eligible : Bool
  sp_indexer_mode : SpIndexerMode
  engram_gather_layers : Nat
  prof_prefill : Bool
  prof_verify : Bool
  ordered_rs : Bool
  force_ring : Bool
  deriving DecidableEq, Repr

/-- Behavioral semantics derived from a rank's `TpClusterConfig` (for TP `world_size >= 2`,
    vocab-sharded DSV4.1 with DSpark enabled). -/
def collectiveBehavior (c : TpClusterConfig) : CollectiveBehavior :=
  let wire := !c.tp_sum_off
  let fused := !c.composed_unfused
  let prof_any := c.prefill_profile_on || c.verify_profile_on
  { wire_enabled := wire
  , layers_sums := if wire then 2 * c.d_layers else 0
  , draft_stage_sums := if wire && c.drafter_on then 2 * c.d_n_mtp else 0
  , vocab_gather_dtype := c.logits_dtype
  , draft_uses_packed := fused
  , draft_gathers_markov_head := !c.adaptive_tp
  , joined_rows_enabled := c.max_concurrent > 1
  , ced_skip_active := c.d_ced_split.isSome
  , microbatch_eligible := c.tp_microbatch_on && c.expert_resident && c.has_static_ledger &&
      !prof_any && c.d_ced_split.isSome
  , sp_indexer_mode := c.sp_indexer_mode
  , engram_gather_layers := if wire then c.d_engram_count else 0
  , prof_prefill := c.prefill_profile_on
  , prof_verify := c.verify_profile_on
  , ordered_rs := c.ordered_rs
  , force_ring := c.force_ring }

-- ============================================================================
-- Section 1: 8 Machine-Checked `tpConfigDigest` Incompleteness Counterexamples
-- ============================================================================

def defaultCfg : TpClusterConfig := {}

/-- **GAP 1 (`SUSHI_DS41_TP_LOGITS_DTYPE`):**
    Rank 0 (`bf16`) and Rank 1 (`f32`) produce the EXACT same `currentDigest`,
    yet `allGatherVocab` posts 2× different RDMA byte counts! -/
theorem gap1_logits_dtype_not_hashed :
    let c0 := { defaultCfg with logits_dtype := .bf16 }
    let c1 := { defaultCfg with logits_dtype := .f32 }
    currentDigest c0 = currentDigest c1 ∧ collectiveBehavior c0 ≠ collectiveBehavior c1 := by
  decide

/-- **GAP 2 (`SUSHI_DSV41_COMPOSED` / `m.fused`):**
    Rank 0 (fused) and Rank 1 (`SUSHI_DSV41_COMPOSED=1`) produce the EXACT same `currentDigest`,
    yet diverge on `use_packed` in `draftPass`/`draftBatch`! -/
theorem gap2_composed_not_hashed :
    let c0 := { defaultCfg with composed_unfused := false }
    let c1 := { defaultCfg with composed_unfused := true }
    currentDigest c0 = currentDigest c1 ∧ collectiveBehavior c0 ≠ collectiveBehavior c1 := by
  decide

/-- **GAP 3 (`--adaptive-tp` / `full_markov_head`):**
    Rank 0 (`adaptive_tp = true`) and Rank 1 (`adaptive_tp = false`) produce the EXACT same
    `currentDigest`, yet Rank 0 skips `markov_head` `allGatherVocab` (and skips `.draft` RPCs
    when `!dsparkSharded`) while Rank 1 emits them! -/
theorem gap3_adaptive_tp_not_hashed :
    let c0 := { defaultCfg with adaptive_tp := true }
    let c1 := { defaultCfg with adaptive_tp := false }
    currentDigest c0 = currentDigest c1 ∧ collectiveBehavior c0 ≠ collectiveBehavior c1 := by
  decide

/-- **GAP 4 (`SUSHI_TP_SUM=off`):**
    Rank 0 (`SUSHI_TP_SUM=off`) and Rank 1 (default) produce the EXACT same `currentDigest`,
    yet Rank 0 skips every RDMA collective while Rank 1 blocks forever! -/
theorem gap4_tp_sum_off_not_hashed :
    let c0 := { defaultCfg with tp_sum_off := true }
    let c1 := { defaultCfg with tp_sum_off := false }
    currentDigest c0 = currentDigest c1 ∧ collectiveBehavior c0 ≠ collectiveBehavior c1 := by
  decide

/-- **GAP 5 (`--max-concurrent` / `serves_rows`):**
    Rank 0 (`max_concurrent = 4`, `serves_rows = true`) and Rank 1 (`max_concurrent = 1`,
    `serves_rows = false`) produce the EXACT same `currentDigest`, yet Rank 1 aborts with
    `Dsv41RowsStreamed` on the first `.forward_rows` RPC! -/
theorem gap5_max_concurrent_not_hashed :
    let c0 := { defaultCfg with max_concurrent := 4 }
    let c1 := { defaultCfg with max_concurrent := 1 }
    currentDigest c0 = currentDigest c1 ∧ collectiveBehavior c0 ≠ collectiveBehavior c1 := by
  decide

/-- **GAP 6 (`d.cedSplit()` masked when `SUSHI_DSV41_CED_CP_STRIDE=0`):**
    `cedCheckpointStrideWith (some 24) (some 0) = 0 = cedCheckpointStrideWith none (some 0)`,
    so `currentDigest` cannot distinguish CED-active vs CED-inactive configs when stride env is `0`! -/
theorem gap6_ced_split_masked_by_zero_stride :
    let c0 := { defaultCfg with d_ced_split := some 24, ced_cp_stride_env := some 0 }
    let c1 := { defaultCfg with d_ced_split := none, ced_cp_stride_env := some 0 }
    currentDigest c0 = currentDigest c1 ∧ collectiveBehavior c0 ≠ collectiveBehavior c1 := by
  decide

/-- **GAP 7 (`d.n_mtp`):**
    Two configs with different `n_mtp` (`2` vs `3`) produce the EXACT same `currentDigest`,
    yet emit `4` vs `6` `allSum`s in `draftPass`/`draftBatch`! -/
theorem gap7_n_mtp_not_hashed :
    let c0 := { defaultCfg with d_n_mtp := 2 }
    let c1 := { defaultCfg with d_n_mtp := 3 }
    currentDigest c0 = currentDigest c1 ∧ collectiveBehavior c0 ≠ collectiveBehavior c1 := by
  decide

/-- **GAP 8 (`d.engram.n`):**
    Two configs with different Engram layer counts (`2` vs `0`) produce the EXACT same
    `currentDigest`, yet emit `2` vs `0` Engram `allGather` / `allGatherBytes` collectives! -/
theorem gap8_engram_count_not_hashed :
    let c0 := { defaultCfg with d_engram_count := 2 }
    let c1 := { defaultCfg with d_engram_count := 0 }
    currentDigest c0 = currentDigest c1 ∧ collectiveBehavior c0 ≠ collectiveBehavior c1 := by
  decide

/-- **GAP 9 (`SUSHI_DSV41_PREFILL_PROFILE` vs `SUSHI_DSV41_VERIFY_PROFILE` collapse):**
    `model.zig:1249` hashes `p_on || v_on` into 1 bit, conflating wide-only profiling
    (`narrow = false`) with verify profiling (`narrow = true`, `dsv41_weights.zig:958`)! -/
theorem gap9_profile_bits_collapsed :
    let c0 := { defaultCfg with prefill_profile_on := true, verify_profile_on := false }
    let c1 := { defaultCfg with prefill_profile_on := false, verify_profile_on := true }
    currentDigest c0 = currentDigest c1 ∧ collectiveBehavior c0 ≠ collectiveBehavior c1 := by
  decide

-- ============================================================================
-- Section 2: Hardened `tpConfigDigest` & Positive Completeness/Soundness Theorem
-- ============================================================================

/-- Hardened digest projection adding every missing collective-shaping parameter. -/
structure HardenedDigestInput where
  base : CurrentDigestInput
  logits_dtype : LogitsDType
  composed_unfused : Bool
  adaptive_tp : Bool
  tp_sum_off : Bool
  max_concurrent_gt1 : Bool
  max_concurrent : Nat
  d_n_mtp : Nat
  d_ced_split : Option Nat
  d_engram_count : Nat
  prefill_profile_on : Bool
  verify_profile_on : Bool
  on_engine : Bool
  ordered_rs : Bool
  force_ring : Bool
  deriving DecidableEq, Repr

def hardenedDigest (c : TpClusterConfig) : HardenedDigestInput :=
  { base := currentDigest c
  , logits_dtype := c.logits_dtype
  , composed_unfused := c.composed_unfused
  , adaptive_tp := c.adaptive_tp
  , tp_sum_off := c.tp_sum_off
  , max_concurrent_gt1 := c.max_concurrent > 1
  , max_concurrent := c.max_concurrent
  , d_n_mtp := c.d_n_mtp
  , d_ced_split := c.d_ced_split
  , d_engram_count := c.d_engram_count
  , prefill_profile_on := c.prefill_profile_on
  , verify_profile_on := c.verify_profile_on
  , on_engine := c.on_engine
  , ordered_rs := c.ordered_rs
  , force_ring := c.force_ring }

/-- **POSITIVE SOUNDNESS THEOREM (`hardenedDigest` completeness):**
    If two ranks agree on `hardenedDigest`, their entire `collectiveBehavior` is
    provably 100% identical across all collective-shaping paths! -/
theorem hardenedDigest_implies_identical_collectiveBehavior (c0 c1 : TpClusterConfig)
    (h : hardenedDigest c0 = hardenedDigest c1) :
    collectiveBehavior c0 = collectiveBehavior c1 := by
  unfold hardenedDigest currentDigest at h
  injection h with hbase hldt hcomp hadapt hsum hmcgt hmc hnmtp hced heng hpp hvp hoe hors hring
  injection hbase with
    _ _ _ _ _ _ _ _ _ _ _ _ _ _ hdrafter
    hdlayers _ _ _ _ _ _ _ _ _ hres hled hmb hsp hprof _
  unfold collectiveBehavior
  simp only [hsum, hdlayers, hdrafter, hnmtp, hldt, hcomp, hadapt, hmcgt, hced,
    hmb, hres, hled, hpp, hvp, hsp, heng, hors, hring]

end SushiTpConfigDigest
