# Bento tuning, Sinkhorn, sparse attention and data parallelism

**Snapshot** · `3c5ed31d6`. These are exact algebraic contracts. Directional derivatives use first-order arithmetic with d exp(s) = exp(s) ds and d log(p) = dp/p. The proofs cover rational weights and tangents. Real analysis, floating-point rounding, kernel execution and cache synchronization remain outside scope.

**Verification** · Lean 4.37.0, core + Std, exact `Rat` arithmetic over `Fin`. Run `lake build` in [bento-tune-sinkhorn-dp](bento-tune-sinkhorn-dp/lakefile.toml). CPU only, no external packages, zero warnings or errors. Temporary `#print axioms` checks on all 23 public theorems reported only `propext`, `Classical.choice` and `Quot.sound`. No `sorry`, custom axioms or `native_decide`.

| Module | Public theorems | Main results |
|---|---:|---|
| [Sinkhorn.lean](bento-tune-sinkhorn-dp/BentoTuneSinkhornDp/Sinkhorn.lean) | 6 | Safe iteration, normalization adjoint and shifted softmax counterexample |
| [Attention.lean](bento-tune-sinkhorn-dp/BentoTuneSinkhornDp/Attention.lean) | 2 | Sink, shared key and value adjoint, masked slots |
| [KL.lean](bento-tune-sinkhorn-dp/BentoTuneSinkhornDp/KL.lean) | 4 | Positive distributions, scale invariance and logit gradient |
| [Parallel.lean](bento-tune-sinkhorn-dp/BentoTuneSinkhornDp/Parallel.lean) | 2 | Token weighting and cache partition |
| [Finite.lean](bento-tune-sinkhorn-dp/BentoTuneSinkhornDp/Finite.lean) | 9 | Finite sums and softmax adjoint with an optional extra logit |

## 1. Sinkhorn and shifted softmax

For each active row take D = Σx + ε and y = x/D. With x ≥ 0 and ε > 0, `sinkhorn_step_positivity_and_vjp` proves D > 0, y ≥ 0 and the summed pairing of g with dy = (dx − y Σdx)/D equals that of (g − g·y)/D with dx. Transposing the active orientation gives the column case. `sinkhorn_iterate_safe` proves the invariant after any number of half-steps, including the next denominator. Two half-steps restore the original orientation.

For Y₀ = P + ε, `shifted_softmax_vjp` recovers P = Y₀ − ε and pairs the logit direction with Pᵢ(gᵢ − g·P). In `shifted_counterexample` a single probability, upstream gradient and direction all equal one. The true pairing is zero. Using Y₀ gives −ε(1 + ε) for every ε > 0.

## 2. Shared sparse attention

With Q fixed, O = Σⱼ PⱼKⱼ and upstream g, set hⱼ = g·Kⱼ. `sparse_attn_kv_shared_sink_and_mask` pairs arbitrary simultaneous key/value and sink perturbations with the following gradients.

- The sink has mass 1 − Σⱼ Pⱼ and gradient −P_sink(h·P). It contributes no value.
- Each score has gradient dSⱼ = Pⱼ(hⱼ − h·P). The shared vector receives dSⱼ Q + Pⱼ g, the two terms of the fused matrix product.
- Pⱼ = 0 makes both gradients zero. Redirecting that slot to index zero in an additive scatter contributes zero in every coordinate.

## 3. KL and cross-entropy

`kl_shift_invariance_and_dlogits` allows independent positive scales for teacher and student weights. Each normalized vector is unchanged, so any loss depending only on those vectors is unchanged. For student weights v and logit direction z, `log_weight_tangent` reduces the quotient rule with dvᵢ = vᵢzᵢ to dpᵢ = pᵢ(zᵢ − p·z). With a fixed teacher, −Σᵢ pTᵢ dpSᵢ/pSᵢ equals (pS − pT)·z. The teacher entropy term has zero tangent.

## 4. Data parallelism and resident cache

`dp_token_weighted_allreduce_exact` assumes a positive total token count and **zero gradient sum on every empty rank**. This follows from summing over no tokens and is necessary for arbitrary supplied rank sums. Multiplying each rank mean by its count recovers its sum, including zero on empty ranks. Dividing the aggregate by the total gives the full-batch mean coordinatewise.

For R ≤ L, `resident_cache_disjoint` partitions [0,L) into [0,R) and [R,L), including either empty endpoint case. Consecutive layers always have distinct slots modulo two. Layers two apart reuse a slot, so its previous consumer must finish before reuse.
