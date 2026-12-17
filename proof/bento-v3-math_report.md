# Bento v3 target, Fisher scaling and sampling

**Snapshot** · `b2fe45405`. Inspected [target.zig](../src/encoder/target.zig) and [fisher.zig](../src/encoder/fisher.zig). The proposed clamp and prior-centered solve are mathematical contracts for v3. This checkout lacks `dsv41_fisher.py` and `dsv41_e2e_tune.py`, so the sampling results describe their intended estimators. No implementation, rounding, post-quantization loss or benchmark result is certified.

**Verification** · Lean 4.37.0, core + Std, exact `Rat` arithmetic over `Fin`. Run `lake build` in [bento-v3-math](bento-v3-math/lakefile.toml). CPU only, no external packages, zero warnings or errors. Temporary `#print axioms` checks on all 37 public theorems and 8 private lemmas reported only `propext`, `Classical.choice` and `Quot.sound`.

| Module | Public theorems | Main results |
|---|---:|---|
| [CompensatedTarget.lean](bento-v3-math/BentoV3/CompensatedTarget.lean) | 12 | Ridge identity, shrinkage, exact error drop and optimal blend |
| [ClampedFisher.lean](bento-v3-math/BentoV3/ClampedFisher.lean) | 9 | Fourth-root scaling, sharp inflation bound and its scope |
| [MultiDrawFisher.lean](bento-v3-math/BentoV3/MultiDrawFisher.lean) | 7 | Categorical Fisher, variance and rare-expert risk |
| [Finite.lean](bento-v3-math/BentoV3/Finite.lean) | 9 | Finite sums, squares and division |

## 1. Compensated target

In one diagonal coordinate write H = Σx̃ᵢ², cw = Σx̃ᵢyᵢ, δ = cw − Hw₀ and L(w) = Σ(x̃ᵢw − yᵢ)². Dividing L by a positive row count preserves comparisons. Assume λ > 0.

- `gram_nonneg` and `mse_expansion` give H ≥ 0 and L(w) = Hw² − 2cw·w + Σyᵢ². For J(w) = L(w) + λ(w − w₀)², `prior_ridge_unique_minimizer` proves J(w) − J(w*) = (H + λ)(w − w*)² with equality at the minimum only for w = w* = (cw + λw₀)/(H + λ). `diagonal_objective` sums the identity and inequality over independent coordinates.
- `zero_drift_cross` derives cw = Hw₀ from yᵢ = x̃ᵢw₀. `prior_ridge_exact_identity` then gives w* = w₀ even for H = 0. Centering the penalty at zero instead gives cw/(H + λ). `zero_ridge_strict_shrinkage` proves strictly smaller magnitude for w₀ ≠ 0. This explains a reason to damp the legacy step in `target.zig:1–19`. The specific cap 0.2 and row thresholds are engineering choices.
- `displacement` gives d = w* − w₀ = δ/(H + λ). `mse_drop` gives **L(w₀) − L(w₀ + αd) = α[(2 − α)H + 2λ]d²**. `prior_ridge_strict_mse_improvement` proves strict improvement for δ ≠ 0 and 0 < α ≤ 1. `best_unit_blend` makes **α = 1** optimal on [0,1]. For H > 0, `optimal_alpha` gives the unrestricted coordinate optimum β = (H + λ)/H and excess loss H[(α − β)d]². If d = 0 every blend ties. Different coordinates can have different β.

## 2. Fisher scaling and distortion

`fisher.zig:1–4,166–214` uses an output amplitude t and squared error proportional to t². For active Fisher mass take F to include the 1% mean floor. With c = a² and F = b², set u = a/t, v = bt using positive factors.

- `unconstrained_cauchy_schwarz_opt` and `equality_iff` prove (Σu²)(Σv²) ≥ (Σuv)² with equality exactly for u = kv when Σv² ≠ 0. `fisher_scaling` substitutes the factors to obtain (Σc/t²)(ΣFt²) ≥ (Σab)². Equality requires and suffices that a = kbt², hence t ∝ (c/F)^(1/4). A common scale cancels. Rational factors avoid assuming arbitrary roots exist in ℚ.
- `unweighted_inflation_bound` proves **mean(g) mean(1/g) ≤ (R + 1/R)²/4** for nonempty channels, R ≥ 1 and 1/R ≤ g = (t/tᵣₘₛ)² ≤ R. Each lane satisfies g + 1/g ≤ R + 1/R. The two means have largest possible product when equal. `sharp` attains the bound with g = (3/2, 2/3), ruling out a strict universal inequality.

| Theorem | Clamp interpretation | Exact upper bound |
|---|---|---:|
| `ratio_three_halves` | R = 1.5 on g, spread 2.25 | 169/144 ≈ 1.174 |
| `scale_three_halves` | 1.5 on t/tᵣₘₛ, so R = 2.25 on g | 9409/5184 ≈ 1.815 |
| `ratio_twenty_eight` | R = 28 on g | 616225/3136 ≈ 196.5003 |

**Scope of the clamp.** A proposed `--fisher-max-ratio 1.5` needs to specify which quantity it limits. The R = 28 scenario illustrates the possible range of distortion. An observed spread alone does not identify a symmetric radius or establish why Arm E degraded.

For the encoder's RMS fallback tᵣₘₛ² ∝ c, the raw unweighted output cost (Σc/t²)(Σt²) relative to that fallback is mean(1/g)·Σ(cg)/Σc. Equal c recovers the product of uniform means. `unequal_channels` proves that c = (9,1) and g = (3/2,2/3) give **221/144**, above 169/144. The latter bound applies to the specified uniform statistic.

## 3. Sampling and soft coverage

- **`dsv41_fisher.py`** · `single_draw_fisher_unbiased` integrates the squared logit score (pⱼ − 1{y=j})² under a finite categorical law and obtains pⱼ(1 − pⱼ). `multidraw_unbiased_and_variance` proves mean μ and variance s/K for the average of K ≥ 1 observations with common mean μ, common variance s and pairwise cross moments μ². Independent draws suffice. Average the squared scores individually. `four_draws` gives s/4, strictly smaller for s > 0.
- **`dsv41_e2e_tune.py`** · For zero-mean noise of variance σ²/n, `soft_coverage_shrinkage_risk` gives E[(w(g + ε) − g)²] = (1 − w)²g² + w²σ²/n. For g ≠ 0, n > 0 and σ² ≥ 0, `optimal_coverage` proves **w* = n/(n + τ)** with τ = σ²/g² lies in (0,1]. Excess risk is (g² + σ²/n)(w − w*)². `rare_expert` proves strict improvement over the zero step for 0 < n < N.
- **Limits** · At g = 0 the zero step already has zero risk. An arbitrary τ has no universal strict guarantee. Even with τ = σ²/g², `sqrt_counterexample` gives g = n = 1, σ² = 9 and w = √(n/τ) = 1/3. Risk is 13/9 versus 1 for skipping the step.

## 4. Proof helpers

`sum_add`, `sum_scale`, `sum_const`, `sum_mono`, `sum_nonneg` and `sum_quad` handle finite linear combinations and order. `sq_pos`, `sq_nonneg` and `solve` handle signs and positive denominators. Private lemmas are `normal` for the ridge equation, `zero_energy` and `lane` for Fisher scaling, and `mean_const`, `mean_add`, `mean_scale`, `mean_sum` and `spike` for discrete expectations.
