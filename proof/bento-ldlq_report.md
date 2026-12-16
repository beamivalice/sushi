# Bento LDLQ, Cholesky damping and Fisher scaling

**Snapshot** · Read-only `ref-sushi`, HEAD `59d2d65db9caf1385e19b9e479ae4ffbe924f24d` (requested origin/main snapshot). All Zig citations below are relative to `src/encoder/` unless indicated. Inspected `quantize.zig`, `hessians.zig`, `fisher.zig`, `gptq.zig`, `encode.zig`, `convert.zig` and `src/exl3/expert_exl3.zig`. Used `proof/bento-pair1_report.md` and `proof/pair1/Pair1BitExtract.lean` as style references.

**Verification** · Lean 4.37.0, core + Std, CPU only. Three standalone files, 80 public theorems, no Lean warnings or errors. Each was checked with `nice -n 10 "$HOME/.elan/bin/lean" -j2 <file>.lean`. The sandbox denied the priority adjustment (`setpriority`), and the request to run with that adjustment outside the sandbox failed. The wrapper continued to run Lean with two threads. No Zig binaries or accelerator workloads were run.

| Module | Public theorems | Main results |
|---|---:|---|
| [CholeskyDamping.lean](bento-ldlq/CholeskyDamping.lean) | 32 | Gram scaling, identity selection, PSD and SPD, retries, normalization, Cholesky reconstruction, binary64 pivot guard |
| [BlockLdlqAlgebra.lean](bento-ldlq/BlockLdlqAlgebra.lean) | 30 | Block division, reverse feedback, quadratic and gradient transport, Fisher loss, 16/128 coverage |
| [FisherHadamard.lean](bento-ldlq/FisherHadamard.lean) | 18 | Seven-stage H128, diagonal congruence, fourth powers, geometric centering, divisor cancellation |

Counts exclude private lemmas. The proofs use exact rational arithmetic with design constants 1/40 and 1/100, natural-number indices without machine overflow, and binary64 bit patterns for the pivot guard. They verify mathematical contracts extracted from the source. They do not verify the compiled Zig, floating-point rounding, library implementations, memory allocation, thread scheduling or search optimality. In particular, an exact SPD theorem gives no lower bound on a rounded pivot.

## 1. Loading, damping and factorization

- `hessians.zig:105-129,273-301,312-375` uses selected rows X and the scaled Gram sXᵀX. With cap zero or m ≤ cap, s = 1. Otherwise s = m/cap and the effective count is cap. `gram_symmetric` and `cap_mass` prove symmetry and s·effective = m. This equality concerns sample weight, not equality to the full-data Gram. The model takes X after selection.
- `convert.zig:33,313-316,471-508` writes identity on zero or insufficient effective rows, or absent ordinary capture. Target mode without capture errors first at line 501. The default threshold is 64, inclusive for acceptance. A cap of 16 forces fallback even for 10,000 available rows. Each replacement increments a counter. `identity_quad` and `identity_spd` give xᵀIx = ‖x‖² and strict positivity for nonzero x.
- `quantize.zig:1163-1176` extracts H[i·in+i] for regularization, then rotates the full H. The lower triangle drives Cholesky at `quantize.zig:548-584`. There is no explicit averaging with the transpose. Symmetry is a precondition of full reconstruction.
- `quantize.zig:11,21,719-739,748-774` replaces exact diagonal zeros by 1. Write m for the repaired mean, a = m/40 if m > 0 and 0 otherwise, and b for the remeasured mean after adding a. In exact arithmetic b = m+a. After k bumps the added diagonal is a + kb/20. There are at most 11 attempts. Each permitted bump increases every row's diagonal-minus-off-diagonal-radius margin by b/20. Strict dominance need not be reached.
- `basis_quad`, `psd_diagonal`, `repair_psd`, `shift_quad`, `nonzero_norm` and `initial_spd` show that PSD implies nonnegative diagonal, repair preserves PSD, and every positive shift adds λ‖x‖². Thus all shifted diagonals are positive and the repaired first attempt is SPD for nonempty PSD input. The form is a finite diagonal plus off-diagonal sum. Matrices use natural indices with symmetric extension outside the active square.
- `successful_solve` and `cholesky` prove H + λI = CCᵀ given triangular zeros and the successful positive-root and division equations for each prefix (`quantize.zig:589-602,775-782`). These are conditional reconstruction results. They do not assert existence of rational square roots or correctness of LAPACK.
- `normalized_mean` and `normalize_scale` prove mean diagonal one and invariance of H/mean(diag H) under positive scaling for positive mean. **This normalization is analytical.** Lines 399-408 divide output scales by their mean, while lines 721-734 multiply a diagonal mean by a coefficient. Lines 332-350 use a separate clipped mean and guard the automatic skew test. GPTQ uses a separate 0.01 ridge, dead-column mask and flipped factor (`gptq.zig:9-10,79-104,335-345`).

## 2. Reverse LDLQ and the loss

`quantize.zig:692-718,742-799` right-divides each lower block column of C by its 16×16 diagonal block and clears the diagonal blocks of L. With B the block diagonal of C, C = (I+L)B and D = BBᵀ. `block_division` assumes the block inverse acts as a left inverse. `factor_from_cholesky` derives H = (I+L)D(I+L)ᵀ from the forward and transposed factor actions.

For one output channel write e = w−q as a column. At row r the worker adds Σₘ eₘLₘᵣ from later blocks to wᵣ. The post-search residual is exactly [(I+L)ᵀe]ᵣ. In row notation this is eᵀ(I+L). `merge_feedback`, `later_only`, `compensation` and `feedback_partition` justify combining the saved product with same-chunk feedback (`quantize.zig:1012-1045`). The proof permits arbitrary tile reconstruction from `encode.zig:324-337`. GPTQ instead subtracts errors divided by the upper inverse pivot (`gptq.zig:364-393`).

`loss_transport` gives eᵀHe = zᵀDz with z = (I+L)ᵀe. `quadratic_expansion` identifies the linear term in a perturbation v. `gradient_transport` preserves this term when v also transforms by (I+L)ᵀ. For symmetric H it is 2vᵀHe. This does not imply equal gradient components in two bases or global optimality of greedy search.

**Raw loss is homogeneous.** For diagonal output F, the Kronecker loss is Σⱼ Fⱼ eⱼᵀHeⱼ. Scaling either F or H by c multiplies the result by c. A single channel with F = H = e = 1 gives 1, then 2 at c = 2 (`raw_counterexample`). The same example embeds in a 128×128 identity geometry with one nonzero residual. For c > 0, rankings, minimizers over any fixed candidate family and relative loss with positive reference denominator are invariant. See `fisher_minimizers`, `hessian_minimizers` and `relative_loss`. The objective is an analytical model. The encoder applies Fisher through output scales, not an explicit Kronecker matrix.

## 3. Rotation and Fisher

`src/exl3/expert_exl3.zig:4-7` sets tile side 16 and Hadamard dimension 128. `quantize.zig:37-51,132-155,194-242` doubles butterfly stride through 64. `orthogonal` and `twice` prove that the unnormalized transform preserves inner products up to 2ᵏ and squares to 2ᵏI. At depth seven, pairing two normalized transforms supplies an exact denominator 128.

For nonzero scale divisors, the ideal inner weight is Rₗ Sᵤ⁻¹ W Sᵥ⁻¹ Rᵣ and the inner input Hessian is Rₗ Sᵤ H Sᵤ Rₗ (`quantize.zig:353-354,410-452,480-491,514-528`). `diagonal_congruence` cancels the matching input scales entrywise. `h128_congruence` cancels the two rotations in a degree-two form. The output rotation also preserves Euclidean energy. A nonuniform diagonal Fisher generally becomes dense under rotation, so keeping the same diagonal in the rotated basis would change the objective.

`convert.zig:647-652` selects source-expert Fisher rows. `fisher.zig:13,77-81,166-214` rejects invalid file values and defensively ignores nonpositive/nonfinite lanes in the scale calculation. With cⱼ = max(meanᵢ Wᵢⱼ², 10⁻³⁰), positive mass gives vⱼ⁴ = cⱼ/(fⱼ + 0.01 mean(f)). Zero mass gives vⱼ⁴ = cⱼ². `floor_scale`, `fourth_scale` and `fisher_log_invariance` prove that a common positive Fisher multiplier scales the floor and shifts all active log scales equally, which centering cancels. The log identity uses log coordinates and assumes ordinary log laws. The f32 store before division by the f64 geometric mean can prevent bitwise invariance.

## 4. Concrete hazards and limits

| Finding | Reproducer and consequence |
|---|---|
| Portable pivot accepts +∞ | At `quantize.zig:595-598` the portable guard checks only d > 0. For diag(1,+∞) with zero cross terms, the second root is +∞ and the portable routine can return success. `pivot_gap` proves the unique binary64 guard difference is 0x7ff0000000000000. The scalar and macOS checks at 559-562 and 576-580 reject it. Block inversion at 706-707 also rejects a nonfinite diagonal. |
| Supplied divisor can vanish | At `quantize.zig:372-385,395-419,1137-1139`, use 128×128 ones, given[0] = f32(1e−10), sign_out[0] = −1, other scales and signs +1. The magnitude exceeds the tiny-value cutoff, yet −o + f32(1e−10) is exactly zero. The first division is 1/0. `divisor_cancellation` proves the design-value cancellation. This is an API input example, not evidence of a production occurrence. |
| Negative diagonals survive repair | At `quantize.zig:723-734,769-773`, eight −1 and eight +1 diagonal entries give m = 0, no ridge and no retry after failure. There is no division by m. For diag(−1,3,1,…,1) of size 16, m = 1 and even the final first diagonal is −0.4625 in exact arithmetic (`retry_exhaustion`). Scaling a dead diagonal also fails to commute with repair since repair(2·0) = 1 ≠ 2. |
| Nonfinite means do not select identity | A NaN first diagonal with 64 captured rows at threshold 64 passes the row selector in `convert.zig:483-488,499-507`. At the damping API a NaN mean fails both > 0 and ≤ 0 tests, so failed pivots can incur all ten NaN bumps (`quantize.zig:727-739,767-774`). This path ends in an error. No silent numerical fallback was found. Direct `dampDiagonal([],0)` divides by zero at 727 and 734. The ordinary caller rejects n = 0 at 749. |
| Unchecked low-level geometry | `ldlq` at `quantize.zig:1052-1055` floors cols/16. With 16 rows and 17 columns, column 16 is omitted. With 17 rows and 16 columns the final bj = 1 gives height 1, yet lines 1028-1035 process 16 rows and line 1017 subtracts 16 from unsigned 1. Direct `ldlFactorDampedOn` at 763-768,789-799 also assumes aligned dimensions. Normal `quantizeTensor` admission at 355-358,1163-1165 excludes these cases. |

## 5. Certified simplifications

- **Geometry** · `aligned16` makes both modulo-16 tests redundant after the modulo-128 tests at `quantize.zig:357`. Keep the empty check. `cover16`, `cover128`, uniqueness and reverse-step lemmas establish exact tiling. Under alignment, height is always 16 and the inner saturating subtraction at 1018 can use ordinary subtraction. Keep the outer saturation for 16-aligned shorter chunks.
- **Feedback** · Strict block zeros allow earlier and same-block products to be omitted in exact arithmetic. The implementation already exploits this. Reordering saved and local sums may change rounded FMA results.
- **Scaling** · A common positive Fisher multiplier can be omitted in ideal centered scales and fixed-candidate comparisons. `damped_mean` also gives b = m+a without a second reduction in exact arithmetic. Neither substitution certifies identical f32 output. Retain the measured mean when bitwise retry behavior matters.
