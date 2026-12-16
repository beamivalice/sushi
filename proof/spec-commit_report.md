# Speculative rejection sampling and commit / rollback

**Snapshot** — `ref-sushi` origin/main, `59d2d65db9caf1385e19b9e479ae4ffbe924f24d`, read-only. All Zig paths below are relative to `src/`.

**Verification** — Lean 4.37.0, core and Std only. Three standalone files, 78 public theorems. Each exited 0 with zero Lean warnings or errors. A whole-word grep over all three files, including comments, found no forbidden terms. CPU only. The sandbox denied the priority change with `nice: setpriority: Operation not permitted` on each invocation. Lean still ran with `-j2`. No Zig or accelerator execution.

| Module | Public theorems | Scope |
|---|---:|---|
| [SpecRejectionSampling.lean](./spec-commit/SpecRejectionSampling.lean) | 27 | Finite laws, exact branch masses, history-dependent chains and sampling counterexamples |
| [SpecCommitRollback.lean](./spec-commit/SpecCommitRollback.lean) | 30 | Prefix scan, budget, thought cut, physical and logical cursors, stop discrepancies |
| [SpecDepthCost.lean](./spec-commit/SpecDepthCost.lean) | 21 | Planner caps, pinned depths, grouped budget, strict default profitability gate |

**Source coverage** — Inspected `spec_commit.zig:16-68,148-178`, `mtp_acceptance.zig:5-25`, `mtp_depth_bounds.zig:6-18,55-86`, `mtp_plan.zig:157-160,195-227`, `mtp_round.zig:801-900,1113-1130,2062-2121,2181-2199,2268-2304,2336`, `dflash_round.zig:46-80,133-175,282-394,508-537`, `drafter_round.zig:339-350,897-926`, `spec_cost_gate.zig:6-45` and `sampler.zig:330-430,722-761,1660-1701,1720-1738,1803-1851`. Followed the re-exports and callers into `spec/commit.zig`, `spec/types.zig`, `spec/cost_model.zig`, `mtp_tick.zig`, `generate.zig` and the depth helpers in `mtp_policy.zig`.

## 1. Exact distribution preservation

For each history, P and Q assign natural weights to every token in Fin v, both totaling D > 0. Each probability is its weight divided by D. These are **post-filter laws**. The proof requires that the proposal actually be drawn from Q and that conditional draws follow the specified probabilities. A copied draft is a point mass, as in `spec/commit.zig:1642-1648` and `sampler.zig:433-437`.

* `ratio_cases`, `keep_cross` and `kept_eq` derive the accepted weight Aᵢ = min(Pᵢ,Qᵢ) from the conditional acceptance fraction. Qᵢ = 0 has zero incoming mass. The chosen off-support fraction is 0/1.
* `rejection_equals_Z` sums the proposal losses over **all** possible rejected tokens. R = Σ(Qᵢ−Pᵢ)₊ = Σ(Pᵢ−Qᵢ)₊ = Z. A positive rejection branch implies Z > 0. Z vanishes exactly when the rows agree.
* `correction_exact` evaluates R(Pᵢ−Qᵢ)₊/Z without truncation. At Z = 0 the fallback has zero incoming mass. `distribution_preservation` proves equality of the entire output weight function with P. Separate results cover zero proposal, zero target and identical rows.
* `chain_preservation` proves every finite output prefix has the serial autoregressive probability, with denominator D raised to its length. Acceptance decrements the draft counter. A correction ends the block and restarts at the corrected history. Exhausting K drafts draws a target bonus and restarts. `drafts_and_bonus` factors the K+1 token law, including K = 0. After an early rejection the remaining positions come from subsequent blocks. Conditioning on full acceptance alone would generally bias the accepted prefix.

The modeled branches follow `spec/commit.zig:1614-1667`, called from `drafter_round.zig:914-926`. The result concerns ideal arithmetic and draws. It does not establish bitwise equivalence of kernels, random-key independence, or exact finite-precision sampling.

## 2. Cursor and planner invariants

**Physical commit.** The verified input is [t1, drafts…] (`dflash_round.zig:183-195`). Both paths commit t1 and k drafts. The correction or bonus becomes next_token_id (`mtp_round.zig:2183-2199`, `dflash_round.zig:515-537`). `generate.zig:947-949` advances step and completion together. Starting at live KV position S with m drafts, an unpadded verify advances m+1, then discards m−k. With r ≥ m+1 rows, discard (m−k)+(r−m−1). Thus KV ends at S+1+k. Even k=m requires rollback for r>m+1. For m=k=2 and r=5, discard two. `partial_step` distinguishes live KV from the hybrid's saved step (`generate.zig:956-963`).

**Bounds.** `scan_spec` proves the kept list excludes EOS and the next item is the first stop, if present. `round_safe` composes the budget cap, EOS cut, optional positive thought keep count and rollback. It assumes an open round c < max_tokens, a valid accepted prefix, and room for the full verify including padding. Both committed cursors advance equally, with no underflow. `machine_bounds` gives sufficient u32 and 64-bit usize representability conditions. It covers successful length transitions, excluding allocation failures, SSM contents and rollback errors.

**Logical publication.** With L measured just after t1, the logical length is L+k+I(publish). A published pending token can be a correction or a full-accept bonus. `pending_safe` links this count to the physical commit, allowing one additional token only with remaining output budget and sufficient context for the request. `stop_not_emitted` excludes a pending EOS. Publication here models EOS and length alone. Timeout, pad runs and protocol-specific stops can further shorten output. For example, with EOS={2,3}, drafts [11,2,12] and all accepted, only 11 accompanies t1, and 2 remains pending.

**Depth and cost.** `spec/types.zig:166-223` defaults to depth limit 8, minimum 1 and maximum flag 0 (unset). A pin overrides even width 0. Otherwise 0 remains plain. Width is monotone in requested width and supplied cap, idempotent and bounded by the cap. `grouped_budget` uses the caller's remaining-token and optional thought limits (`mtp_tick.zig:779-785,1086-1093,1154`). The floor yields to resource limits. The default 5% loss test is strict (`spec/cost_model.zig:729-742,773-775`). For finite nonnegative inputs with positive yield n/scale and positive serial price, loss means 20·wall·scale > 21·serial·n. Zero inputs fail closed. Higher wall time preserves loss. Higher yield or serial price preserves a paying result. These are exact scaled comparisons for a fixed gate, excluding floating-point rounding and history-dependent policy changes.

## 3. Concrete bugs and edge hazards

### Accepted runs bypass the serial pad stop

`generate.zig:2530-2536,2652-2660` stops before the third consecutive zero and resets the count on any nonzero non-EOS token. DFlash calls checkStop on t1 (`dflash_round.zig:63`), scans drafts only for EOS (`dflash_round.zig:508-512`, `spec/commit.zig:35-40`), then appends the whole cut without updating consecutive_pad (`dflash_round.zig:522-536`). With EOS={2}, budget 10 and the indicated accepted drafts, the following discrepancies arise when zero is generatable.

| Lean witness | Initial pad count and tokens | Serial behavior | Block behavior |
|---|---|---|---|
| third_pad_bypassed | 0, anchor 7, drafts [0,0,0,9] | Emits [7,0,0] | Emits all five |
| missing_reset | 1, anchor 0, draft [7], pending 0 | 7 resets the count, next 0 passes | Count stays 2, next 0 stops |

Carry pad state through accepted tokens and cut before the stopping token. Leave the stopping token for the next check without incrementing its counter twice. MTP also uses the EOS-only helper at `mtp_round.zig:1737-1739,2088-2092`.

### Budget truncation can select a zero residual

With completion 9/10, a non-stop anchor, m=1, draft 7 and P=Q=point mass at 7, acceptance is certain. The cap reduces 1 to 0 with no EOS. DFlash takes the accepted<m arm at `dflash_round.zig:316-342`. `sampler.zig:722-733,424-425,740-744` logs the all-zero residual and submits all negative infinities to categorical sampling. There is no positive normalizer or local fallback. The pending value is unused for further output once the length stop fires. Backend behavior was not tested. MTP also builds every correction row before selection (`mtp_round.zig:868-895,2093-2098`), so even an unselected equal-row residual can be empty.

### Exactness limits of the numerical branches

* **Denominator floor.** `spec/types.zig:227-244` rejects nonfinite or nonpositive inputs on the ratio path. `spec/commit.zig:48-50` only floors q. For p=0.1, q=0 the helpers return 0 and 1 respectively (tests at `mtp_acceptance.zig:15-25`, `spec_commit.zig:65-67`). This is off support under a consistent Q. For positive p=q=5×10⁻¹³ the floor gives about 1/2 instead of 1. `tiny_equal_clamped` checks the exact decimal version. There is no literal zero division in either ratio helper. The no-Q MTP path separately clamps finite positive p to 1.
* **Fallback threshold.** `spec/commit.zig:1282,1531` falls back to P even for positive Z ≤ 10⁻¹². Set D=2×10¹², P=(1,D−1)/D, Q=(0,D)/D. Ideal rejection probability is 1/D. Only the correction can emit token 0. With fallback its probability becomes 1/D² instead of 1/D. `fallback_bias` checks both numerators. This isolates the threshold under ideal draws. The finite grid may prevent that rejection from occurring.
* **Draw resolution.** `spec/commit.zig:208-211,1652-1653` uses 23-bit midpoints. With Q a point mass and P assigning that token 2⁻²⁵, every midpoint is at least 2⁻²⁴. The draft is never accepted and the residual excludes it. `midpoint_gap` proves the inequality for every draw.
* **Top-p boundary.** For logits [0,0,0], temperature 1, top_k=0, min_p=0 and top_p=11184811/2²⁵, host f64 mass comparison keeps two ranks (`spec/commit.zig:941-960,1060-1087`). If the ranked f32 softmax returns nearest-f32 1/3, the second rank sees exactly the threshold and fails strict < (`sampler.zig:1815-1841`). `nucleus_boundary` checks the arithmetic, conditional on that rounding. Both paths apply min-p after nucleus selection and include equality (`sampler.zig:1673-1697`). No order mismatch was found. Different P and Q filters are valid provided each actual draw uses its recorded law.

### Caller obligations

`spec/commit.zig:43-45` checks a strict policy threshold. At KV=limit=1024 it permits speculation, yet two more rows reach 1026. A zero limit disables the check. This cannot certify storage capacity. Similarly `plannerWidth(7,8,{min=2,max=4})` returns 7 because the caller supplies the effective cap (`spec/types.zig:214-223`). Passing a cap of 4 returns 4. These are helper counterexamples, without evidence of an actual out-of-bounds allocation or misconfigured live caller.

## 4. Certified optimization opportunities

| Result | Safe use and limits |
|---|---|
| division_free | On positive proposal support and positive draws ≤1, compare u·q ≤ p with the p>0 guard. The host already does this. Transferring it to the floored paths changes tiny-q semantics and requires a floating-point review. |
| budget_cut_terminal | A budget-only shortening with no EOS exactly fills the request. Skip the unused pending draw for output-only processing. Preserve any required RNG advancement, resumable state and error contract separately. |
| skip_iff, restore_replay | Skip rollback exactly when all drafts were kept and there is no padding. Truncation and replay agree on live length. Recurrent state needs its own proof. |
| cap_branchless, clamp_simplify | Use min(a, saturating(t−c−1)) and min(max(w,lo),cap) in the ordinary width branch. Preserve pin and plain-tick precedence. |
| reduced_gate | Reduce the exact 100/105 comparison to 20/21 in sufficiently wide fixed-point arithmetic. This does not certify replacing the current f64 expression bit for bit. |

No speedups were benchmarked and no reference files were changed.
