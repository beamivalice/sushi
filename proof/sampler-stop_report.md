# Sampler filters and streaming stops

**Snapshot** — read-only `ref-sushi`, origin/main `59d2d65db9caf1385e19b9e479ae4ffbe924f24d`. All Zig references below are relative to `src/`. I inspected `sampler.zig`, `sampler_draw.zig`, `seen_penalty.zig`, `stop_sequences.zig`, `degenerate.zig`, and the relevant definitions in `reply_tags.zig`, `metal_keys.zig` and `request_fields.zig`.

**Verification** — Lean 4.37.0, CPU only, standalone `import Std`. Both files exited 0 with zero Lean errors or warnings. The public count excludes two private simplification lemmas.

| Module | Public theorems | Main results |
|---|---:|---|
| [SamplerFilters.lean](sampler-stop/SamplerFilters.lean) | 41 | Maximum survival, positive denominator, penalty order, binary32 cleanup |
| [StopHoldback.lean](sampler-stop/StopHoldback.lean) | 39 | Raw chunk parity, visible no-leak, holdback and carry bounds, counterexamples |
| **Total** | **80** | |

## 1. Which maximum survives?

`prepared_support` starts with a nonempty finite list of eligible tokens. It applies the count-dependent penalties and temperature to each entry, then proves that **a maximum of that transformed row survives and the retained normalizer is positive**. Suppression is represented by excluding ineligible columns. This commutes with the per-column arithmetic for fixed counts. The theorem covers any u32 k, finite p, and q = min_p ≤ 1. It concerns support before the random draw. For example, a seen logit 2 with repeat 4 becomes 0.5 and loses to unseen 1. The raw maximum need not survive.

- `sampler.zig:22-36,851-871,888-927,951-991` applies penalties before the ordinary logit draw, suppresses reserved tokens, and takes argmax below binary32 0.01 (10737418 / 1073741824). `zero_draw` bypasses division and all filters. The preselected uint32 tensor at lines 892–897 bypasses this path. The non-greedy path divides by temperature or dispatches to reciprocal multiplication (`sampler_draw.zig:964-965,1269-1274`).
- `rank_max` proves maximality from a stable descending sort of the row. Original column order gives the low-ID tie rule (`sampler.zig:1470-1479,1621-1636`, `sampler_draw.zig:1135-1139`). `tie_one` shows why “every maximizer survives” would fail on [5,5] with k = 1. Zero or oversized k leaves the row intact.
- `topP_head` uses the exclusive sum above each rank and the host threshold max(p, 2⁻¹²⁶) times shortlist mass (`sampler_draw.zig:1276-1292`). The head contributes exp(0) = 1. Its preceding mass is zero, strictly below the positive threshold. `scatter_head` checks the normalized comparison separately for arbitrary supplied masses (`sampler.zig:1752-1764,1820-1849`). Equality at the threshold excludes the next rank. p ≤ 0 floors to the smallest normal binary32 value. p ≥ 1 bypasses the nucleus while preserving k (`sampler.zig:1660-1663,1720-1737`).
- `minP_head` uses the inclusive difference test v − max ≥ log(q). For 0 < q ≤ 1 the head difference is zero and the floor is nonpositive. q ≤ 0 disables the test (`sampler.zig:1672-1700`). No active XTC or tail-free stage exists here. `request_fields.zig:101-115` permits only the disabled values for those options.
- `repeat_antitone`, `repeat_sign`, `reward_repeat` and `suppress_repeat` cover the sign split in `seen_penalty.zig:4-7,99-139`. Positive logits multiply by the reciprocal and nonpositive logits multiply by r. Raising positive r weakly lowers both. Below one, repeat rewards seen tokens. Nonpositive r and r = 1 disable it. `additive_antitone` and `frequency_count` cover subtraction of presence once and frequency per occurrence (`seen_penalty.zig:141-161`). With positive counts and nonnegative frequency, increasing count cannot raise the result. Negative settings can reward tokens. For example, −1 with presence −2 becomes +1, while +1 with frequency 1 and count 2 becomes −1. These are intentional additive sign changes.

**Proof boundary.** Exact rational arithmetic represents finite values. `MathOps` takes exp and log as parameters with explicit nonnegative mass, exp(0) and log-sign contracts. The rank-zero reasoning does not require transcendental approximations for other logits. `clean_range` and `clean_fixed` are bit-vector proofs for all binary32 encodings after multiplication. The rest does not certify IEEE rounding, overflow, reduction order, shortlist routing, radix selection, Gumbel noise or backend execution. Counts lift nonnegative i32 values assuming no overflow. The host uses f64 mass, MLX uses f32 and the fused path uses its own reductions (`sampler_draw.zig:269-294,346-391,1280-1290`, `sampler.zig:1815-1834`). No claim of identical floating-point distributions follows.

## 2. Streaming guarantee and its limits

`gate_whole` proves equality of the entire result, including output and matched stop, for every list of raw byte chunks and the corresponding whole-input scan. `gate_bytewise` specializes it to one byte per push. Equality is after finish. Delta timing can differ. The model assumes successful allocation, unchanged stop configuration and accurate slice lengths.

The scan orders candidates by start then length, implementing `stop_sequences.zig:109-118,148-157,261-290`. At a given start a complete match beats a pending longer stop. An earlier proper prefix delays a later hit. `release_correct` proves that a released prefix can never change the answer for any future suffix. For stops ABCD and BC, input ABC waits. EOF releases A and triggers BC, whereas a following D triggers ABCD. The proof covers self-overlap and arbitrary stop order.

`parse` groups EF B7 91 (U+FDD1) into one structural unit. Raw output retains that unit and matching ignores it (`reply_tags.zig:208-210,482-483,535-537`, `stop_sequences.zig:40-106`). `utf_boundary` proves carry separation cannot bisect a marker that could be completed later. `parse_suffix` handles re-parsing the retained suffix on the next push. `gate_safe` excludes every configured nonempty stop as a substring of the visible stream. `gate_raw_safe` proves the raw version for marker-free input. Every earlier emitted prefix inherits absence of the substring since delivery only appends.

| Quantity after a successful push | Certified upper bound, L = longest stop length |
|---|---|
| Visible bytes in held | max(0, L − 1) |
| Raw bytes in held without structural markers | max(0, L − 1) |
| UTF-8 carry | 3 |
| Combined pending bytes without structural markers | max(0, L − 1) + 3 |
| Raw held with arbitrary structural markers | No bound in L alone |

`incomplete_one`, `incomplete_two`, `incomplete_three` and `complete_scalar` check the byte masks and suffix lengths in `stop_sequences.zig:162-175,203-220`. The code tests shape only. It does not validate Unicode scalar ranges. `stop_silence` checks that X followed by incomplete E2 and later 82 AC cannot leak carry after an X stop (`stop_sequences.zig:204-207,243-250,281-286`). `degenerate.zig:267-303` returns a token-cycle or near-repeat trim position independently of this byte gate. Those heuristics are outside the streaming state machine.

## 3. Concrete hazards and counterexamples

1. **The raw stop contract fails for a reserved marker.** With the marker itself configured as the stop and chunks [EF], [B7], [91], the raw finished output is EF B7 91 (`raw_counterexample`). The matcher skips it. With stop X and n consecutive markers, the gate holds 3n raw bytes (`lead_unbounded`, `stop_sequences.zig:88-104,149,264-289`). Plain decoder pieces sanitize the marker (`reply_tags.zig:293-320,325-327`), so these are Gate-level examples, not evidence that arbitrary client text injects structure.
2. **Carry alone breaks the combined L − 1 bound.** With stop X and fragment F0 9F 8E, L = 1 but three bytes wait in carry. Even with no stops, EOF after E2 delivers E2 unchanged (`finish_incomplete`, `stop_sequences.zig:232-250`). This preserves truncated model bytes. A direct malformed stop [82] cuts valid E2 82 AC after E2 (`malformed_stop`, lines 109–116,268–272). Such a standalone continuation is not a valid UTF-8 JSON string. Empty strings pass field shape validation but are dropped on append and skipped in matching (lines 14–34,113). Treating the empty string as a forbidden substring would be unsatisfiable.
3. **Invalid or masked-out rows.** [NaN, −∞] becomes [−∞, −∞] on the host/engine sanitation path. Positive infinity clamps to FLT_MAX (`sampler_draw.zig:67,1271-1274`). The host skips both candidates and returns ID 0 (lines 1303–1317). The fused draw also has an ID 0 fallback (lines 398–410). That ID can itself be suppressed. A nonempty vocabulary alone cannot guarantee a positive denominator. No equivalent sanitizer is assumed for MLX.
4. **Out-of-range min_p.** On [0,1] at temperature 1 with k disabled, p = 1 and q = 2, even the maximum fails 0 ≥ ln(2). The host keeps zero and falls back to ID 0, while the MLX mask leaves only −∞ (`sampler_draw.zig:1293-1317`, `sampler.zig:1683-1700`). `request_fields.zig:104,806-811` rejects this at the validated request boundary. This is a direct-call hazard.
5. **Zero temperature is path-dependent.** The ordinary draw is greedy. The stochastic probability helpers divide whenever temperature differs from 1 (`sampler.zig:285-304,360-380`). Passing [0,1] and zero directly would request 0/0 and 1/0. This is a caller precondition, with no demonstrated reachability from a validated greedy draw.
6. **Incremental counts require append-only IDs.** Changing [0,1,0] to [0,2,0] at vocabulary size 3 preserves both endpoints and length. The witness accepts the old tally although token 1 now occurs zero times (`stale_middle`, `seen_penalty.zig:33-37,66-76`). Reset on interior edits as the source documents.

## 4. Certified optimization opportunities

- `k_one_draw` permits selecting the first ranked eligible column directly for k = 1 under the same scaling and tie order, skipping nucleus and min-p. This proves support equivalence, not equivalence of random-key consumption or of raw and rounded scaled ties.
- `topK_fusion` and `fused` prove that cutting an already ranked shortlist twice is redundant before the mass scan. This supports the existing fusion at `sampler.zig:1655-1663` when the two rankings agree.
- `sync_append` proves the per-column incremental tally identity for any appended tail, including out-of-range IDs. `release_correct` licenses discarding delivered history and rescanning only pending data. Neither result measures runtime.

## Reproduction

From the work directory I ran the following checks on the final files.

```sh
for file in proof/sampler-stop/*.lean; do
  nice -n 10 "$HOME/.elan/bin/lean" -j2 "$file" || exit 1
done
grep -nE '\b(sorry|axiom|native_decide)\b' proof/sampler-stop/*.lean
```

Both Lean exits were 0. The grep and a stricter substring scan each exited 1 with no matches, including comments. The sandbox printed `nice: setpriority: Operation not permitted` before each successful Lean run. An escalation request failed, so the requested priority adjustment could not be confirmed. No Zig build or GPU execution was used.
