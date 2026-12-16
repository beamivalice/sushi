# DSv4.1 sparse selection, MoE routing and mRoPE

Verified against read-only `ref-sushi` at `59d2d65db9caf1385e19b9e479ae4ffbe924f24d`. All source paths below are relative to that snapshot. The report and module structure follow `proof/bento-pair1_report.md` and `proof/pair1/Pair1BitExtract.lean`.

| Standalone Lean 4.37.0 module | Public theorems | Main results |
|---|---:|---|
| [SparseSelectSoundness](dsv41-route/SparseSelectSoundness.lean) | 27 | Causal group bounds, counts, uniqueness, stable ties, threshold emission |
| [MoeRouterInvariants](dsv41-route/MoeRouterInvariants.lean) | 27 | Group capacity, finite penalty, expert IDs, weight and divisor bounds |
| [MropeBounds](dsv41-route/MropeBounds.lean) | 26 | Selector partition, frequency pairs, merged grid progression and text equivalence |
| **Total** | **80** | Private helper lemmas excluded |

**Verification scope.** These are CPU-checked mathematical models of the source. Each imports only `Std`. Integer index proofs assume the Zig and kernel operations fit their declared types, including int32 positions, lengths and indices. They do not verify the compiler, allocation, synchronization, parallel reductions or all alternate dispatch paths. No GPU work or runtime benchmarks were performed.

## 1. Sparse indexer

Inspected `src/metal_keys.zig:15-30`, `src/sparse_select.zig:30-229,501-555`, `src/dsv41/dsv41_config.zig:124-131,1019-1022` and `src/dsv41/dsv41_mla.zig:419-452,568-646,718-732,763-785,824-862,1337-1345`.

The full-row model takes the f32 score bits after the weighted ReLU dot reduction. It canonicalizes signed zero, maps NaNs high and orders 32-bit unsigned keys. `negInf_min` covers every bit pattern. `beats_omitted`, `tie_lower` and `all_tied` establish preference for the lowest index. The output is ascending by **index**. Increasing the budget preserves membership at fixed scores and visibility. No monotonicity across different queries is assumed.

`emission_correct` connects the order statistic to both kernel predicates. A cut accepting keys at or above the prefix, or a strict cut with the first equal keys, selects exactly the modeled set if it emits the required count. The four histogram passes, ballot counts, split/stream tile reductions, candidate gathers and fallback selection are outside that equivalence proof.

For a query `q < keys_end`, positive compression ratio `r` and budget `k`, the full scan has the following geometry.

| Quantity | Value |
|---|---|
| Physical group count | `nb = keys_end / r` with floor division |
| Output width | `min(nb,k)` |
| Distinct valid group IDs | `min((q+1)/r,k)` |
| Bound for each valid ID | `(id+1)*r ≤ q+1` and `id ≤ q < keys_end` |

At ratio 1 this gives exactly `min(q+1,k)`. If sequence length is below or equal to the budget, the raw row contains every index. Above the budget it contains exactly k indices. The host clamps the request before dispatch. Ratio 0 denotes window-only layers. The independent sliding band accepts `q+1-window ≤ i ≤ q` with saturating subtraction. The learned sink contributes to the denominator only. Neither adds an ID to the compressed picks. `tail_bounds` and `inherited_distinct` cover offset restoration and filtering. An inherited filter can discard picks without replacement, so the full-scan count does not apply there.

**Padding example.** At `keys_end=4, r=2, q=0, k=512`, the output is `[-1,-1]` with zero valid IDs (`padding_example`). This is intentional. The lower-index rule even resolves visible scores tied with masked negative infinity. Treating sentinel slots as real IDs or counting the safe gather indices would give a false duplicate. See `src/sparse_select.zig:166-173,224-226` and `src/dsv41/dsv41_mla.zig:772-778`.

## 2. Expert routing and numerical audit

Inspected the generic fused router in `src/moe_router.zig:104-113,144-209,246-271,339-387,413-416,443-480,522-545,699-718,748-756,782-796`. DSv4.1 has a separate **ungrouped sqrt-softplus** path in `src/dsv41/dsv41_moe.zig:236-244,303-308` and `src/dsv41/dsv41_kernels.zig:343-370,400-434,668-685`.

The generic model uses the exact quotient as group width, up to 2048 experts, 32 picks and 32 groups, with at least two experts per group. Finite max-then-mask rounds are specified by descending score and ascending ID. Groups compete by the sum of their two highest corrected scores. Bias affects selection only. The group mask uses a valid bit below 32. Expert IDs are distinct and bounded. `route_winner` requires both sufficient capacity and every kept corrected score strictly above the losing penalty. The proof constructs the disjoint pool of kept experts and counts it. The DSv4.1 model separates the elementary operations of the stable sqrt-softplus formula, the bias and the selected masses. The fused DSv4.1 limits are 1024 experts and 32 picks.

### Concrete hazards

1. **Missing capacity guard.** `src/moe_router.zig:704-717,477-478,358-369` admits the integer geometry E=4, groups=2, kept=1, k=3. With all logits and biases zero, each score is 0.5. Group 0 wins the tie. Picks are [0,1,2], including losing expert 2. `capacity_hazard` proves the example. Reject grouped configurations with `k > topk_group * (E / n_group)` if strict exclusion is required.
2. **Finite penalty can promote losers.** At E=4, groups=2, kept=1, k=1, zero logits and every bias −10001.5, corrected scores equal −10001. Group 0 wins, but group 1 is overwritten with −10000 and expert 2 wins (`penalty_hazard`). See `src/moe_router.zig:413-416,443-459,472-478`. Capacity alone cannot prevent this. Compare eligibility before score or enforce strict separation. These examples concern the generic kernel contract. They do not establish that deployed DSv4.1 weights trigger either case.
3. **Exhausted finite candidates.** For the generic softmax path with E=2, k=2 and logits [−∞,−∞], strict improvement over −∞ never occurs. Under ordinary IEEE comparisons both rounds clamp the unchanged unsigned sentinel to ID 1, and subtracting the maximum produces NaN. See `src/moe_router.zig:144-160,177-202,205-206`. This source-level example lies outside the finite-order proof.
4. **Scale sign.** With a sigmoid logit of zero, k=1 and scale −1, normalization is bypassed and the output is −0.5. The kernel multiplies directly at `src/moe_router.zig:535-541`. The shape checks at lines 699-718 do not establish a nonnegative scale.

### Weight guarantees

The arithmetic model uses finite rationals, with explicit parameters for rounding or elementary functions where indicated. `sigmoid_route_bounds` proves each selected output lies in [0,scale] for nonnegative finite scale and nonnegative exponential values. The sigmoid and DSv4.1 branches add the positive binary32 value of `1e-20f` when normalization is enabled and k > 1. Zero total mass remains safe. In exact arithmetic the scaled sum then equals `total/(total+eps)*scale`, so equality to scale is not universal.

Softmax divides by the full exponential sum and later by the rounded selected sum, with no epsilon. For a shifted maximum contributing 1, a finite full sum ≥ 1 and rounding preserving the positive reciprocal, the first probability survives. `softmax_denominator` propagates a positive first mass through the ascending rounded sum assuming nonnegative remaining masses and positive-preserving rounding on positive inputs. `softmax_unit` is the exact-sum identity only. Overflow, subnormal handling, fast exponentials, dtype conversion and bitwise floating-point finiteness are not certified. In particular the rational division operation alone cannot diagnose IEEE 0/0. The positivity lemmas supply the needed domain checks.

## 3. Position and frequency geometry

Inspected `src/mrope.zig:41-75,83-136,139-268,376-394,440-486`, `src/trunk_ops.zig:1598-1617` and `src/qwen4/qwen4_config.zig:445-456,471-474`.

`actual_partition` proves that realized T/H/W counts sum to the frequency count for arbitrary sections. `sections_sum` transfers this to requested sections when realized. The reference [11,11,10] realizes exactly 32 pairs for 64 rotary dimensions. This is half the head width only under full rotation. At head width 256 and partial factor 0.25, 32 differs from 128. Height claims residue 1 and width residue 2 up to their individual limits. Temporal receives the remainder. Each lane maps injectively to a valid axis and **global** frequency index. The two contiguous output halves are disjoint and cover an even rotary width. A contiguous-axis split is proved separately as a comparison specification. The inspected host path calls only the interleaved selector.

**Section clipping.** At `src/mrope.zig:67-75`, [1,3,0] sums to four but produces axes [T,H,T,T], hence counts [3,1,0]. The temporal field is not read. Validate realizability if exact section counts matter. At odd width 5 the loop at `src/mrope.zig:377-392` writes only offsets 0–3, leaving offset 4 untouched. The coverage theorem requires even width.

The position proofs begin after marker parsing with positive merge and nonempty merged grids. Only H and W are divided. Row-major inverse indexing, per-axis bounds and attainment of the last maximum show that a block advances the next position by `max(T,H,W)` and the token cursor by `T*H*W`. The delta changes by their difference. Four text tokens, a [1,4,4] grid merged by 2 and three trailing tokens give next text base 6 and decode delta −2. `collapse_1d` proves identical position and frequency inputs for every pure-text strided row and suffix base, including generated tokens, for any common trig function and spectrum. It makes no assertion about a different implementation's floating-point rounding.

## Certified simplifications

- `full_scan` permits generating the range directly when the clamped budget covers the row. Retain the visibility mask and any independent candidate processing.
- `skip_mask` permits omitting the upper-bound filter on the modeled full scan when visible groups cover the requested width. The source already exploits a related condition at `src/dsv41/dsv41_mla.zig:729-730`. Preserve its extra candidate checks.
- `reference_mod` permits replacing the selector lookup with `d % 3` for the exact 32-lane reference geometry. `collapse_1d` permits eliminating axis lookups for pure text with the same spectrum and scale. These are semantic equivalences without timing claims.

## Reproduction

Run from the workspace root.

```sh
for file in proof/dsv41-route/*.lean; do
  nice -n 10 "$HOME/.elan/bin/lean" -j2 "$file" || exit 1
done
grep -nE '(^|[^[:alnum:]_])(sorry|axiom|native_decide)([^[:alnum:]_]|$)' proof/dsv41-route/*.lean
```

All three Lean invocations exited 0 with no Lean warnings or errors. The scan matched nothing, including comments. The sandbox denied the priority adjustment and printed a separate `nice: setpriority: Operation not permitted` message. The requested command still ran Lean with two threads.
