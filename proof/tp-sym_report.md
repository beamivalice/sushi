# Track 6 (`lean-tp-sym`): TP Collective Symmetry, `SlicePlan` Partition Bijection, & `tpConfigDigest` Completeness

**Verified baseline:** `sushi` `origin/main` at commit `0ad4d62e0` (strictly read-only; note local `origin/main` in `sushi` is at `#1086` `0ad4d62e0`, so `allGatherVocabNative` introduced after `0ad4d62e0` is not present on this ref).  
**Verifier:** Lean 4.37.0 (`lean`) — **0 errors, 0 warnings, 0 `sorry`, 0 `axiom`**.

## Deliverables

| File | Theorems / Counterexamples | Status |
|---|---|---|
| [`SlicePlan.lean`](./tp-sym/SlicePlan.lean) | 22 theorems (`grainRange` partition bijection, `pad_vocab` non-underflow & exact slack, Metal `STITCH_VOCAB_SOURCE` inverse bijection + OOB safety, `probeRank` completeness) | Verified (0 errors, 0 `sorry`) |
| [`CollectiveSymmetry.lean`](./tp-sym/CollectiveSymmetry.lean) | 4 positive lockstep theorems, 8 machine-checked counterexamples, 1 optimization soundness theorem | Verified (0 errors, 0 `sorry`) |
| [`TpConfigDigest.lean`](./tp-sym/TpConfigDigest.lean) | 9 machine-checked `tpConfigDigest` incompleteness gaps + 1 hardened digest completeness soundness theorem | Verified (0 errors, 0 `sorry`) |

---

## 1. `SlicePlan.grainRange` Partition Bijection & `pad_vocab` Bounds (`SlicePlan.lean`)

Verified against `src/tp/slice_plan.zig:262-270`, `src/tp/slice_plan.zig:352-355`, `src/dsv41/dsv41_mla.zig:2387-2425`, and `src/dsv41/dsv41_kernels.zig:4975-5023`.

### Key Theorems Proved (General $\forall\ \text{sz} > 0, \text{grains} \ge \text{sz}$, instantiated for $\text{world\_size} \in \{1..16\}$)
1. **Exact contiguous partition (`grainRange_lo_zero`, `grainRange_contiguous`, `grainRange_hi_last`, `grainRange_nonempty`, `grainRange_disjoint`, `sumWidths_total`, `grainRange_partition_exists_unique`):**
   - `lo(0) = 0`, `hi(r) = lo(r + 1)`, `hi(sz - 1) = grains`, `lo(r) < hi(r)`.
   - Pairwise disjointness across all $r_1 \neq r_2$, exact sum $\sum_{r=0}^{\text{sz}-1} w(r) = \text{grains}$, and unique rank ownership $\forall g < \text{grains}, \exists!\, r < \text{sz}, g \in [\text{lo}(r), \text{hi}(r))$.
2. **`pad_vocab` non-underflow & exact slack (`grainWidth_le_rank0`, `localVocab_le_padVocab`, `padVocab_sub_localVocab_exact`, `slicePlan_partition_and_padVocab_1_to_16`):**
   - Rank 0 always achieves the maximum grain width: $w(r) \le \text{grainRange}(\text{hg}, 0, \text{sz}).\text{hi}$.
   - Therefore $\text{loc\_v}(r) = 128 \cdot w(r) \le \text{pad\_vocab} = 128 \cdot \text{grainRange}(\text{hg}, 0, \text{sz}).\text{hi}$ (`dsv41_mla.zig:2417-2419` NEVER underflows `pad_vocab - loc_v`).
   - Exact slack: $\text{pad\_vocab} - \text{loc\_v}(r) \in \{0, 128\}$ (0 iff $r < \text{hg} \bmod \text{sz}$ or $\text{hg} \bmod \text{sz} = 0$, else 128).
3. **Metal `STITCH_VOCAB_SOURCE` exact two-sided inverse & bounds safety (`stitchPadG_eq_rank0_hi`, `stitch_bounds`, `stitch_right_inv`, `stitch_left_inv`, `stitch_metal_src_in_bounds`):**
   - `STITCH_VOCAB_SOURCE` (`dsv41_kernels.zig:4980-4988`) defines `(rk, g_in_rk)` which is the exact two-sided inverse of `(r, local_g) ↦ lo(r) + local_g`, with `pad_g = grainRange(hg, 0, sz).hi` and flat read index `(rk * L + l) * (pad_g * U4G) + g_in_rk * U4G + u < (sz * L) * (pad_g * U4G)` (zero OOB reads, bit-exact match to `stitchVocabShards`).
4. **Adaptive probe completeness (`probeRank_covers_all_width_triples`):**
   - `slice_plan.zig:352-355`'s `probeRank` covers EVERY distinct `(attn_width, moe_width, head_width)` triple attained by any rank $r < \text{size}$ (at most 4 transition points `{0, groups % size, inter_grains % size, head_grains % size}`).

---

## 2. Collective Trace Lockstep Symmetry & Counterexamples (`CollectiveSymmetry.lean`)

### Positive Symmetry Theorems
- **`draftPass_lockstep_uniform` (`dsv41_forward.zig:1376-1573`, `dsv41_serving.zig:1483, 1518, 2058`):** Under uniform cluster config, rank 0 (with ANY `heads_wanted`, `draft_sample`, `skip_head`) and follower rank $r > 0$ (receiving `draft_flag_full_heads` via `encodeDraftWire`, with ANY `skip_head`) emit **bit-for-bit identical** collective traces.
- **`draftBatch_lockstep_uniform` (`dsv41_forward.zig:1618-1826`):** Identical `StepResult` across all ranks for all `n_reqs` (`0, 1, 2, ...`) and all `widths` under uniform config + equal `served_joined_rows`.
- **`preparePassHead_lockstep_no_spec` (`dsv41_model.zig:4574-4705`):** Exact lockstep when `spec_ring` is empty (`route_spec = false`).
- **`adaptiveDraft_local_full_width_safe` (`dsv41_serving.zig:1287, 1476, 1511`, `dsv41_mode.zig:295-304`):** When `adaptive_tp && !dsparkSharded`, `pushLocalFullWidth` sets `local_forward = true`, suppressing both `.draft`/`.draft_batch` RPCs and all RDMA collectives on rank 0 (matching idle followers).

### Machine-Checked Counterexamples Found (Real Code Bugs & Unguarded Divergences)

| ID | Lean Theorem | Exact Source Site | Trigger & Failure Mode |
|---|---|---|---|
| **CE-1** | `ce_resolveGreedyHead_follower_silent_fallthrough` | `src/dsv41/dsv41_serving.zig:891-904` | **Real logic bug in follower guard:** When leader sends `argmax_only=true, allow_suppress=false` and follower has `skip_head=true` (or `tap`/`trace != null`), line 891 sets `greedy_head = false`, but line 897 only checks `if (ctx.argmax_only and ctx.allow_suppress and !use_suppress)`. Follower silently skips the error and emits `allGatherVocab(f32, [rows, pad_vocab])` while leader emits `tp.allGather(u32, [rows*32, 2])` → **RDMA dtype/shape deadlock**. |
| **CE-2** | `ce_fused_mismatch_draftPass` | `src/dsv41/dsv41_forward.zig:1438-1440, 1517-1519, 1713-1715`; `dsv41_serving.zig:239` | `SUSHI_DSV41_COMPOSED=1` (`m.fused=false`) on one rank flips `use_packed`: rank 0 emits `B × allGather(u32, [1,2])` (40 B) while rank 1 emits `1–2 × allGatherVocab(f32, [B, pad_vocab])` (>17 MB). **Unguarded by `tpConfigDigest`!** |
| **CE-3** | `ce_adaptive_full_markov_head_mismatch` | `src/dsv41/dsv41_forward.zig:1441-1446, 1716-1721`; `dsv41_mode.zig:223` | Mixing `--adaptive-tp` (has `am.full_markov_head`) with static TP (`adaptive_modes == null`) on sampled draft (`use_packed=false`): rank 0 emits **1** `allGatherVocab` (`logits`), rank 1 emits **2** (`logits` + `mh_t`). **Unguarded by `tpConfigDigest`!** |
| **CE-4** | `ce_logits_dtype_mismatch` | `src/dsv41/dsv41_mla.zig:2374, 2415-2422` | `SUSHI_DS41_TP_LOGITS_DTYPE=bf16` on rank 0 vs unset (`f32`) on rank 1 posts 2× different RDMA byte counts on every `allGatherVocab`. **Unguarded by `tpConfigDigest`!** (Also note env name typo `DS41` vs `DSV41` used everywhere else.) |
| **CE-5** | `ce_extendRows_max_concurrent_divergence` | `src/dsv41/dsv41_serving.zig:305, 1211, 1240, 2134-2165` | Leader `--max-concurrent 4` (`serves_rows=true`) vs follower `--max-concurrent 1` (`serves_rows=false`): both pass handshake, then follower aborts mid-serve with `error.Dsv41RowsStreamed` (or `Dsv41RowsWidth` when `servedJoinedRows` differs) on first `.forward_rows` / `.draft_batch`. **Unguarded by `tpConfigDigest`!** |
| **CE-6** | `ce_tp_sum_off_mismatch` | `src/tp.zig:498-505, 1128` | `SUSHI_TP_SUM=off` on one rank skips every wire collective while peers block forever in RDMA. **Unguarded by `tpConfigDigest`!** |
| **CE-7** | `ce_preparePassHead_spec_miss_asymmetry` | `src/dsv41/dsv41_model.zig:4579-4590`; `dsv41_forward.zig:116-145` | Certifies why `m.route_spec = false` (`dsv41_model.zig:1084`, `dsv41_mode.zig:60`) is mandatory under TP: if `spec_ring` were non-empty, a route miss on one rank emits 2 `allGatherVocab`s vs 1 on a hitting rank. |
| **CE-8** | `ce_headLogits_logits_rows_mismatch` | `src/dsv41/dsv41_model.zig:4669` | On multi-row greedy verify (`L > 1`, `want == .all`), diverging `m.logits_rows` (`16` vs `0`) splits ranks between packed `localMaxIdxMasked` `allGather(u32)` and `allGatherVocab(f32)`. |

---

## 3. `tpConfigDigest` Completeness Audit (`TpConfigDigest.lean`)

`ModelConfig.tpConfigDigest` (`src/model.zig:1214-1286`) currently hashes 15 base fields + 16 DSV41 fields (including `SUSHI_DSV41_TP_MICROBATCH`, `SUSHI_DSV41_TP_SP_INDEXER`, `prof_on`, `cedCheckpointStrideWith`, `expert_resident`, `static_ledger != null`).

**9 concrete gaps proved in `TpConfigDigest.lean`** (all allow `currentDigest c0 = currentDigest c1` with divergent `collectiveBehavior`):

1. **`SUSHI_DS41_TP_LOGITS_DTYPE`** (`dsv41_mla.zig:2374`) — **CRITICAL:** 2× wire byte mismatch in `allGatherVocab` (`gap1_logits_dtype_not_hashed`).
2. **`SUSHI_DSV41_COMPOSED`** (`dsv41_serving.zig:239` → `m.fused`) — **CRITICAL:** switches `use_packed` in `draftPass`/`draftBatch` (`gap2_composed_not_hashed`).
3. **`self.adaptive_tp`** (`model.zig:311`) — **CRITICAL:** governs `full_markov_head` skip & `pushLocalFullWidth` local draft (`gap3_adaptive_tp_not_hashed`).
4. **`SUSHI_TP_SUM`** (`tp.zig:498` → `tp_sum_off`) — **CRITICAL:** skips all wire collectives on one rank (`gap4_tp_sum_off_not_hashed`).
5. **`self.max_concurrent`** (`dsv41_serving.zig:305`) — **HIGH:** governs `serves_rows` and `joined_rows_cap` for `.forward_rows`/`.draft_batch` (`gap5_max_concurrent_not_hashed`).
6. **`d.cedSplit()` masked by `SUSHI_DSV41_CED_CP_STRIDE=0`** (`model.zig:1261`, `dsv41_config.zig:229-238`) — **MEDIUM:** `cedCheckpointStrideWith(some 24, "0") == 0 == cedCheckpointStrideWith(none, "0")`, masking CED decoder skipping and microbatch eligibility (`gap6_ced_split_masked_by_zero_stride`).
7. **`d.n_mtp`** (`dsv41_forward.zig:1420, 1691`) — **MEDIUM:** directly sets `2 * n_mtp` `allSum`s in draft passes, not hashed directly (`gap7_n_mtp_not_hashed`).
8. **`d.engram.n`** (`dsv41_model.zig:4779`, `dsv41_moe.zig:1910`) — **MEDIUM:** governs Engram `allGather` / `allGatherBytes` count (`gap8_engram_count_not_hashed`).
9. **`SUSHI_DSV41_PREFILL_PROFILE` vs `SUSHI_DSV41_VERIFY_PROFILE` bit collapse** (`model.zig:1247-1249`) — **LOW/MEDIUM:** collapsed into 1 bit `p_on || v_on`, conflating `narrow=false` vs `narrow=true` (`gap9_profile_bits_collapsed`). Also worth hashing: `JACCL_ORDERED_RS` (`tp.zig:492`, FP reduction order determinism across routers), `JACCL_RING`/`MLX_JACCL_RING` (`tp.zig:300`), and `cooler_side.onEngine(self)`.

**Soundness proof:** `hardenedDigest_implies_identical_collectiveBehavior` proves that adding these fields to `tpConfigDigest` closes all 9 gaps and guarantees identical `CollectiveBehavior` across every rank passing handshake.

---

## 4. Actionable Fixes & Optimization Opportunities

1. **Eliminate redundant 33–66 MB/round `markov_head` RDMA gather in static TP (`dsv41_forward.zig:1441-1449, 1716-1724`, `slice_plan.zig:297`):**
   - Today, on every sampled draft (`draftMeasuredSampled`, `use_packed = false`) in static TP (`m.adaptive_modes == null`), ALL ranks transpose and `allGatherVocab` the static weight `ds.markov_head` (`[rank_m, vocab]`, e.g. 64×129280 = **33 MB in f32 on TP2 / 66 MB on TP4** per draft round), and followers immediately discard it at line 1447!
   - `ds.markov_embed` (`[vocab, rank_m]`, ~16 MB BF16) is ALREADY replicated on every rank. Either cache `full_markov_head` once at `initDspark` / first gather (exactly as `dsv41_mode.zig:223` already does for adaptive TP!), or keep `markov_head` unsharded at load time and slice locally for `markovStepPack`.
   - **`opt_cache_full_markov_head_preserves_symmetry_and_saves_collective`** proves this preserves exact collective lockstep while strictly cutting 1 full `allGatherVocab` + 2 transposes per sampled draft round!
2. **Fix follower `resolveGreedyHead` silent fallthrough (`src/dsv41/dsv41_serving.zig:896-898`):**
   - Change line 897 from:
     ```zig
     if (ctx.argmax_only and ctx.allow_suppress and !use_suppress) return error.Dsv41InvalidTpPayload;
     ```
     to:
     ```zig
     if (ctx.argmax_only and (!greedy_head or (ctx.allow_suppress and !use_suppress))) return error.Dsv41InvalidTpPayload;
     ```
     so a follower can NEVER silently downgrade a leader-requested `argmax_only` into `allGatherVocab`.
3. **Harden `ModelConfig.tpConfigDigest` (`src/model.zig:1214-1286`):**
   - Hash `SUSHI_DS41_TP_LOGITS_DTYPE` (and consider supporting `SUSHI_DSV41_TP_LOGITS_DTYPE` alias), `SUSHI_DSV41_COMPOSED`, `self.adaptive_tp`, `SUSHI_TP_SUM`, `self.max_concurrent` (or `serves_rows`/`joined_rows_cap`), `d.n_mtp`, `d.cedSplit() orelse 0`, `d.engram.n`, separate `prefill_profile`/`verify_profile` bits, `JACCL_ORDERED_RS`, and `JACCL_RING`/`MLX_JACCL_RING`.
