# Recurrent GDN checkpoints, speculative rollback and Conv1d

**Snapshot** · Sushi `origin/main` at `59d2d65db9caf1385e19b9e479ae4ffbe924f24d`, read only.  
**Verifier** · Lean 4.37.0, core and Std, CPU only. Three independent modules, 76 public theorems, zero Lean warnings or errors.

| Module | Theorems | Main result |
|---|---:|---|
| [SsmRollback.lean](ssm-gdn/SsmRollback.lean) | 22 | Checkpoint replay, partial capture, full acceptance, QKV replay and capture offsets |
| [Conv1dWindow.lean](ssm-gdn/Conv1dWindow.lean) | 34 | Causality, chunk splits, window and vector bounds, DFlash reset witness |
| [CacheBoundary.lean](ssm-gdn/CacheBoundary.lean) | 20 | Group row writes, eviction, release, RAM and disk restore positions |

**Conclusion.** With fixed token projections and the same deterministic stored-word update, both recovery strategies give exactly the sequential GDN pair. For a verify of length `T`, the caller keeps `k = 1 + accepted` rows. Only partial acceptance reads the capture. Successful eviction preserves survivor values at their new indices. Failure paths and call-local DFlash padding rule out unconditional versions of these claims.

## Source audit and scope

All locations below are relative to `src/`. The Qwen4 directory was searched for cache, convolution, GDN, snapshot, rollback and checkpoint references. The main implementation sites inspected were `ssm_cache.zig:203-225,346-499,570-842,850-869,978-1065,1107-1214,1419-1428`, `generate.zig:1675-1692`, `trunk_kernels.zig:38-107`, `qwen4/qwen4_gdn.zig:561-588,3796-3835,4215-4326,4731-4832`, `qwen4/gdn_decode.zig:128-319,349-358,734-754,811-832,1119-1143,1253-1363`, `qwen4/qwen4_ssm_group.zig:120-125,244-329,401-438`, `qwen4/qwen4_store.zig:278-290,383-402` and `dflash_conv.zig:5-92`. The prefix and Cooler sites are cited below.

### What exact equality covers

- A step shifts one projected QKV row into history. Only the QKV component is retained. Gate inputs travel separately. For each value head and value coordinate, `recur` scales the previous key row by the gate, computes the key dot product, forms the beta-scaled value residual, adds the key times that residual, and stores the result. This follows `qwen4/gdn_decode.zig:259-282,294-319`. The query readout does not feed the stored pair.
- The fused instance uses 128 key and value coordinates, BF16 input words and 16- or 32-bit stored words. The caller supplies valid head geometry, three history rows and fixed preparation, reduction, cast and arithmetic operations. The recurrence theorem is polymorphic in those operations. It preserves bit-pattern equality even for exceptional values. It does **not** establish that different compiled kernels, blocked prefill, projection paths or dtype conversions produce identical arithmetic. In particular `qwen4/qwen4_store.zig:386-393` can cast a restored matrix.
- The proof concerns an initialized GDN layer and successful immutable captures. Cold convolution uses zero history and cold recurrence independently tests for a null matrix (`qwen4/qwen4_gdn.zig:4748-4769,4254-4262`). Attention, PLE, QSA contents, lifetime/refcount behavior, concurrent execution and device code generation are outside the pair proof. Auxiliary coverage is a condition on prefix lookup. No runtime tests were run.

### Checkpoint and capture equivalence

`checkpoint_replay` restores both saved fields after an arbitrary verify and processes the first `k` rows, including zero. `resume` shows that continuing from a checkpoint and processing the remaining suffix gives the uninterrupted run. Positions count already forwarded tokens (`ssm_cache.zig:1107-1116`).

`captured` derives each intermediate matrix from a scan. `slice_exact` independently derives the convolution tail from the full verify input. `partial_accept` joins them, while `all_accept_counts` uses the live final state on full acceptance. `replay_exact` reconstructs the pre-window and zips the first `k` QKV and gate rows, matching `qwen4/gdn_decode.zig:1125-1143` after unpacking A/B. `gdn_recovery` specializes both paths to the matrix update. The two fixed buffers are write destinations, not a history indexed by accepted count (`ssm_cache.zig:678-721,781-825`).

### Conv1d continuity and bounds

For history length `h = d_conv - 1`, the input is `history ++ chunk`. Output row `t` takes padded indices `t..t+h`, or logical times `t-h..t`. `tap_origin`, `current` and `causal` identify every tap and prove locality for any fixed window function.

| Chunk length L | Saved history |
|---|---|
| L < d_conv | Drop L old rows, then append the chunk |
| L = d_conv | Drop the first chunk row |
| L > d_conv | Drop L − h chunk rows |

`split_state`, `serial`, `split_left` and `split_right` prove equality of the final state and every output on either side of an arbitrary split. Empty chunks and a one-tap kernel are included algebraically. The bounds cover valid logical rows, channels, four-word vectors, paired eight-word weights and flattened buffers. For DFlash they cover the active grid, base, dynamic group, guarded hidden tap and same-shape residual. The actual guards require batch 1, BF16, 1–8 rows, width 1–4096 and a positive group size dividing width (`dflash_conv.zig:37-48`). The grid has at most 32,768 outputs.

These are address proofs for valid tensor layouts. Dimensions and products must fit the implementation types, including signed 32-bit shapes and unsigned kernel offsets. `strided_bounds` requires nonnegative strides with the last logical element inside the backing view. The proofs do not infer allocation capacity from a raw pointer or guarantee safety for malformed shapes.

## Prefix and Cooler boundaries

- `cooler_side.zig:1-24` selects the backend. Recurrent storage is reserved in `qwen4/qwen4_store.zig:383-402`. The Qwen4 prefix hooks and offload sidecar set-up are in `qwen4/qwen4_prefix.zig:23-62,210-253`. See also `qwen4/qwen4_cooler.zig:802-808` and the restore scenarios in `cooler_restore_test.zig:335-381,501-549`.
- Hybrid eligibility is gated by `prefix_cache.zig:318-335`. RAM lookup skips empty and released points and checks QSA coverage (`prefix_cache_index.zig:138-172`). For a full match longer than one token, an exact end checkpoint causes a second lookup below the end. `ram_safe` proves the final KV clamp leaves the selected SSM position unchanged for a stable lookup returning at most its limit (`prefix_cache_index.zig:740-747,790-792,857-873`). A miss resets both sides at lines 818-846. The proof assumes the lookup bound and does not verify the binary search or QSA predicate.
- Disk selection caps at the prompt length minus one and KV availability (`kv_disk_restore.zig:219-228,1846-1852`). `disk_safe` proves a positive selection leaves a row to process. `kv_cache.zig:2032-2048` clamps to stored reach and checks ring serviceability. `clamp_exact` requires stored reach at least the checkpoint position. A malformed checkpoint at 128 with reach 127 yields step 127. This is an input invariant, with no demonstrated valid-cache violation.
- On success, `other_cell` excludes writes to sibling rows in the fixed path. `eviction_isolated` tracks each survivor through ordered compaction, assuming distinct bindings and successful export/repack. A cold reset frees fixed storage, detaches and changes generation (`prefix_cache_types.zig:639-650`, `ssm_cache.zig:850-869`). Reuse requires both key and generation. The proof assumes the new generation differs.

## Concrete hazards and counterexamples

1. **Grouped snapshot fallback can return stale values.** At `ssm_cache.zig:399-421` a failed grouped evaluation falls back to private handles. The source fault fixture at `ssm_cache.zig:1798-1859` has live first values (99, 88) and private (42, 7). `fallback_witness` separates these pairs. This affects the best-effort snapshot API. The owned checkpoint path at lines 1202-1214 propagates materialization failure. Require a successful live-row read or verified private freshness for exact rollback.
2. **Isolation has an error-path exception.** With two grouped slots, evict slot 0, fail repacking and then fail export of slot 1. The survivor is deliberately invalidated, including both handles. See `qwen4/qwen4_ssm_group.zig:424-436,1551-1575`. This prevents reuse of stale state. A blanket claim that eviction can never affect another request is false.
3. **The capture predicate is insufficient as a bounds check.** For T=4, accepted=3 would read index 3 of a three-row folded capture, or an unwritten fourth row in stock capture (`ssm_cache.zig:592-594,781-796`, `qwen4/gdn_decode.zig:1253,1363`, `trunk_kernels.zig:71-92`). Full acceptance must keep the live pair. Separately, passing T=3 for actual T=4 and history 3 returns four rows [11,12,13,14] instead of [11,12,13] from input [10..16] at accepted=0 (`ssm_cache.zig:817-825`, `wrong_length_witness`). These are helper preconditions, with no demonstrated bad production call.
4. **Released checkpoints retain their layer count.** At position 128 with one populated layer, release clears the handles and initialization flag. The low-level count check still accepts the layer (`ssm_cache.zig:1125-1138,1425-1428`, `released_witness`). A null field also skips a live group patch at lines 1054-1064. RAM lookup guards release at `prefix_cache_index.zig:155`. A direct caller must enforce liveness.
5. **Disk installation can fail mid-layer.** If layer 0 succeeds and setting layer 1's matrix fails, layer 0 is already installed (`ssm_cache.zig:455-467,1425-1428`). Recurrent cleanup in `kv_disk_restore.zig:1889-1902` is registered after that call. The inspected caller explicitly resets both sides at `prefix_cache_index.zig:623-630`, containing the failure.
6. **DFlash restarts at each call.** With hidden [1,0], base [0,1] and dynamic taps zero, the second result is 1 in one call and 0 after splitting into singleton calls. `reset_changes_output` uses the BF16 encodings of +0 and +1 and their elementary arithmetic identities. The row-zero guard in `dflash_conv.zig:12-19` supplies zero for the preceding tap. No cross-call history is passed. This is expected call-local behavior.

## Certified optimization opportunities

- **Trim stock capture storage.** `qwen4/qwen4_gdn.zig:4222-4225,4314-4326` requests T rows plus a separate final state. `stock_trim`, `matrix_offset` and `trimmed_saving` justify T−1 rows for partial consumers at T≥2. For batch 1, 32 value heads and 128×128 BF16 state this saves 1 MiB per layer. Coordinate output shape, reservation and consumers before changing the implementation. Folded verify already trims.
- **Copy the tail directly from QKV once L ≥ h.** `overwrite` proves the cached state then has no dependence on old history. Early convolution outputs still require it. This permits a direct tail copy where concatenation is otherwise avoidable.
- **Replay instead of retaining intermediate matrices.** `replay_matches_capture` certifies the existing strategy at `qwen4/qwen4_gdn.zig:569-588` under the same stored update. Retain the pre-state, convolution input and gates. The result gives no latency estimate.

## Reproduction

Run from the work directory. The source scan includes comments.

```sh
for f in proof/ssm-gdn/*.lean; do
  nice -n 10 "$HOME/.elan/bin/lean" -j2 "$f" || exit 1
done
grep -nE '\b(sorry|axiom|native_decide)\b' proof/ssm-gdn/*.lean
```

All three commands exited 0. The scan returned 1 with no matches. The sandbox denied the priority change (`nice: setpriority: Operation not permitted`). Lean still ran with two workers and emitted no diagnostics. Approval to run with the priority change outside the sandbox was unavailable.
