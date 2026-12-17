# Bento STQ tuning adjoints and scale invariants

**Snapshot** · `3c5ed31d6`. These proofs cover exact algebra. Floating-point rounding, physical GEMM layout and implementation behavior remain outside their scope.

**Verification** · Lean 4.37.0, core + Std, exact `Rat` arithmetic over `Fin`. Run `lake build` in [bento-tune-stq](bento-tune-stq/lakefile.toml). The clean CPU build passed with zero warnings and errors. Temporary `#print axioms` checks on all 11 public theorems reported only `propext`, `Classical.choice` and `Quot.sound`. No external packages, proof holes, custom axioms or native decision procedures.

| Module | Public theorems | Main results |
|---|---:|---|
| [STQ.lean](bento-tune-stq/BentoTuneStq/STQ.lean) | 1 | Input and scale adjoints |
| [Chain.lean](bento-tune-stq/BentoTuneStq/Chain.lean) | 1 | Recovery of every layer gradient |
| [Fold.lean](bento-tune-stq/BentoTuneStq/Fold.lean) | 4 | Group and offset adjoints, Bayes range, sign and counterexamples |
| [Expansion.lean](bento-tune-stq/BentoTuneStq/Expansion.lean) | 2 | Exact cubic and quadratic forward expansions |
| [Finite.lean](bento-tune-stq/BentoTuneStq/Finite.lean) | 3 | Additivity, scaling and exchange of sums |

## 1. STQ forward and reverse

Write L(u) = ((uH)A)Hₒ and z = L(x ⊙ sᵤ). For simultaneous perturbations, `stq_expansion` gives the full polynomial in the step size. Its linear coefficient is **dy = L(δx ⊙ sᵤ + x ⊙ δsᵤ) ⊙ sᵥ + z ⊙ δsᵥ**.

For symmetric H and Hₒ, `stq_zero_transpose_vjp` splits ⟨g, dy⟩ into the three corresponding pairings. Set du = (((g ⊙ sᵥ)Hₒ)Aᵀ)H. The adjoints are du ⊙ sᵤ for x and the column sums of du ⊙ x and g ⊙ z for the two scales. Aᵀ reads A with exchanged indices, the mathematical NT operation. **Zero output scales are allowed** because the last reduction uses z directly.

## 2. Cotangent rescaling

`cotangent_rescale_exact_invariance` compares two reverse traversals of any finite layer list. Starting from a positive seed multiplying the initial state, each step scales g, gp and every pending coordinate by the same positive r. The divisor becomes seed times the product of factors through that step.

Both the outgoing state and local gradient must be homogeneous in the full incoming state. This allows cross-branch mixing and skip accumulation. Induction preserves the common factor on the state and cancels it on each local gradient, giving equality of the entire gradient lists. An independently injected, unscaled branch would require a separate argument.

## 3. Group folding

With fixed assignments and weights, write u = s⁰(1 + kΔ) per expert and channel. `fold_expansion` expands u·g under joint changes to Δ and the assigned scale. `group_scale_fold_vjp` gives **Σ G·u over every expert and channel in the group** and G·g·s⁰·k for each offset. At k = 0 the offset gradient vanishes while the group contribution remains G·s⁰.

The identity holds for arbitrary rational k, including hard gates and soft weights. `bayes_range` proves n/(n + τ) lies in [0,1] for n ≥ 0 and τ > 0.

## 4. Sign preservation

`fold_sign_preservation` proves nonvanishing and both sign equivalences for a nonzero base when 1 + kΔ and g are strictly positive. `nonpositive_group_examples` takes s⁰ = 1 and k = Δ = 0. Then g = −1 reverses the sign and g = 0 erases it.
