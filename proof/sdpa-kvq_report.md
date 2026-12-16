# Split-K softmax and affine KV storage

**Snapshot** — Sushi origin/main `59d2d65db9caf1385e19b9e479ae4ffbe924f24d`, read-only. All source citations below are relative to `src/`. Inspected `sdpa_split.zig`, `attn_kernels.zig`, `kv_quant.zig`, `kv_quant_config.zig`, `kv_cache.zig` and the masked and slab callers in `qwen4/qwen4_qsa_gather.zig` and `qwen4/qwen4_attn.zig`.

**Verification** — Lean 4.37.0, CPU only, core and Std. All three standalone checks exited 0 with zero Lean warnings or errors. The prohibited-token scan found no matches, including in comments. The sandbox refused the priority change with `nice: setpriority: Operation not permitted`. The requested command still ran Lean with two threads. Priority 10 could not be confirmed.

| Module | Public theorems | Scope |
|---|---:|---|
| [OnlineSoftmaxSplit.lean](sdpa-kvq/OnlineSoftmaxSplit.lean) | 36 | Merge, global reduction, partitions, masks, sinks and ranges |
| [KvQuantBitLayout.lean](sdpa-kvq/KvQuantBitLayout.lean) | 29 | Code bijections, SIMD writer geometry, disjoint addresses and sizes |
| [KvAffine.lean](sdpa-kvq/KvAffine.lean) | 15 | Signed scales, rounding, zero branch, code bounds and clipping |
| **Total** | **80** | Excludes private lemmas |

## 1. Softmax and visibility

There are two different splits. `sdpa_split.zig:37-65` groups **query rows** for batch 1, head dimension 256, q length 2–9, integral GQA ≤ 32 and k ≥ q. The group limit is min(8, floor(32/GQA)). For every valid subinterval [a,b), `chunk_position` proves that prefix length k−(q−b) gives local row r−a the original position k−q+r. `singleton_prefix` explains why a single row needs no further causal mask. These are interval lemmas, independent of planner dispatch.

**Key splits** use virtual length L and width ceil(ceil(L/BK)/NSPLIT)·BK at `attn_kernels.zig:934-959,2248-2259`. For positive BK and split count, `coverage`, `unique_owner` and `empty_suffix` prove exact ownership even with ragged tiles or trailing empty groups. The solo gate admits BK 16 or 32 (`attn_kernels.zig:1786-1790`). The proofs assume nonnegative lengths and no integer overflow. They do not validate physical block lists.

### Exact arithmetic

At `attn_kernels.zig:127-128,936,1076-1086,1131-1188` scores use log₂(e) scaling and exp2. Encode a finite maximum m by M = 2^m, and −∞ by zero. One state holds M, the relative sum l and one relative value coordinate o. Each input supplies a positive rational weight and a signed rational value. At a joint peak P = max(M,N), multiply each partial's l and o by M/P or N/P and add. Empty is a separate constructor representing (−∞,0,0), skipped before division.

* `mass_merge` and `moment_merge` prove additivity of M·l and M·o. These quantities and the peak determine the state, yielding associativity, commutativity and both identities.
* `carry`, `partition` and `exact_softmax` give equality to the left-to-right scan for every partition whose flattening is a permutation of the keys, including repeated keys and empty parts. A nonempty row returns Σ(w·v)/Σw. `global_max`, `global_sums` and `global_output` connect this to the actual common-maximum reduction and prove positive normalization for a live row.
* `live_sum_ge_one` proves l ≥ 1 for exact nonempty scans. `all_empty` returns None to flag undefined normalization. No hardware fallback is assumed.
* The sink initializes (sink·log₂(e),1,0) only without carry (`attn_kernels.zig:202-226`). `sink_output` adds its weight only to the denominator. With one unit-weight value 1 and a unit-weight sink the result is 1/2, or 1/3 if the sink is accidentally included twice.

These are scaled exact algebra results. They do not prove transcendental approximation, floating-point reassociation, memory barriers, or equivalence of compiled kernels.

### Mask and numerical audit

The following are source-level consequences under conventional IEEE arithmetic. No device tests were run. Fast math and denormal handling may change exceptional results.

* **Empty splits are normally safe.** The running maximum starts at finite −3.0e38f (`attn_kernels.zig:196-200,1001-1002,2289-2290`). Masked scores are −∞ (`attn_kernels.zig:301-308,1085-1086,2376-2377`). For finite state and values, an entirely masked tile leaves the maximum unchanged, rescales by 1 and adds exp2(−∞) = 0. Empty intervals publish (−∞,0) at `attn_kernels.zig:1184-1187,2470-2473`. Both the cached NS ≤ 64 and recomputed NS > 64 paths guard the subtraction for zero l (`attn_kernels.zig:1302-1337`). For L=1, BK=32, NS=4 only split 0 contributes.
* **Sliding windows preserve the diagonal.** For k ≥ q and a valid row, `diagonal_visible` proves the current token survives any positive window and the SW=0 causal mode. `band_skip` certifies dropping a wholly old prefix. With k=q=64, row 63 and SW=1, keys 0–31 are all excluded but key 63 survives. The band path uses one dispatch (`attn_kernels.zig:228-245,296-308,2821-2825,2870-2881`). An extra boolean mask can still remove the diagonal.
* **All-false mask yields an invalid final quotient.** With fusion enabled, aligned zero BF16 Q,K,V of shape [1,1,16,256], scale 1/16, an all-false bool [1,1,16,16] mask and no sink satisfy the shape gates (`qwen4/qwen4_qsa_gather.zig:46-60`, `attn_kernels.zig:607-609,631,2807-2827`). The skip table omits the tile (`attn_kernels.zig:237-245,768-785`). Final sum and O are zero. Lines 367–371 compute 1/0 then 0·∞, producing NaN. A finite sink alone would give zero output. Define an empty-row policy and guard the reciprocal or reject such masks.
* **Slab zero-block discrepancy.** For kL=4, qL=1, s=0, RATIO=4, KB=0, the ordinary path forces complete=0 and L=4 (`attn_kernels.zig:940-946`). The slab path takes complete=1, count=0, tail_start=4 and L=0 (`attn_kernels.zig:2236,2249-2259`, `slab_zero_blocks`). Every split is empty. M stays −∞, but the guards prevent −∞−(−∞). The final store at `attn_kernels.zig:1339` still divides 0/0. The slab gate at lines 2645–2657 has no positive-KB check. Whether a zero-width block tensor reaches that kernel from `qwen4/qwen4_attn.zig:2295-2332` is unestablished. Reject KB=0 or supply a valid dense-tail mapping and guard Z.
* **Finite sentinel has a lower limit.** One visible log₂ score −3.1e38f is below −3.0e38f. The difference underflows through exp2 to zero, contradicting the unconditional nonempty claim at `attn_kernels.zig:1171-1174` outside ordinary score ranges. For example one BF16 dot term −2^126 times 1 and scale 2.5 gives about −3.07e38 after log₂(e) scaling (`attn_kernels.zig:936,1076-1080,1132-1144`). Its partial is skipped. An infinite positive score instead gives ∞−∞. A −∞ sink replaces the finite initialization and a fully masked first tile then has −∞−(−∞) at lines 223–225 and 326–335. Nonfinite inputs are outside the exact model. Even a false weight guard cannot sanitize a NaN l because line 1317 multiplies zero by l.
* **Precision.** The SIMD arm uses float MMA and fp32 carries, with BF16 prefill inputs and final cast (`attn_kernels.zig:61-71,361-375,2824`). Three equal logits with values [2²⁵,1,−2²⁵] illustrate the reassociation risk. Under nearest-even fp32, adding 1 to 2²⁵ loses it, whereas cancelling the two large terms first preserves 1. This distinguishes possible reduction orders, without asserting a specific device schedule. The split dispatch also accepts half data on the dense path (`attn_kernels.zig:1791-1800`). A float value 1+2⁻¹² rounds to 1 on a binary16 store at line 1339.

## 2. Q4 and Q8 layout

`kv_quant_config.zig:19-39,89-97` defaults to Q8/64. The fused writer permits groups 32, 64, 128, floating inputs BF16/F16/F32, contiguous last axes and whole groups (`kv_quant.zig:315-344`). Q6 exists and is outside this track. The separate library path delegates quantization and dequantization (`kv_quant.zig:52-114`).

| Width | Codes per u32 | Writer lane spacing for GS 32 / 64 / 128 | Words per group | Reader |
|---|---:|---|---|---|
| Q4 | 8 | 8 / 4 / 2 | 4 / 8 / 16 | (word >> 4u) & 15 |
| Q8 | 4 | 4 / 2 / 1 | 8 / 16 / 32 | (word >> 8u) & 255 |

At `kv_quant.zig:154-157,189-226` each lane contributes GS/32 consecutive codes. The proofs expand the shuffle tree at writing lanes. `lane_masks`, `writer`, `every_word` and `unique_writer` establish the masked lane and shift calculations. `read4_write`, `read8_write` and their inverses cover every valid code tuple and every 32-bit word. Changing other lanes leaves the chosen decoded code unchanged. The reader consumes one Q4 word or a packed pair of Q8 words per eight values (`attn_kernels.zig:805-808,825-841`). The bijection concerns codes. Dense values undergo lossy quantization.

For dimension D, width b, group G and metadata element size T bytes, the logical cost per head for S rows of one K or V triple is S·(4·⌊Db/32⌋ + 2T·⌊D/G⌋). Add the two independent widths and multiply by batch and heads (`kv_cache.zig:826-832,1196-1200,1236-1238,1924-1925`). Use capacity for allocated rows. At G=64 and T=2 a group costs 36 bytes Q4 or 68 bytes Q8. Cost is nondecreasing in D, S and width, and nonincreasing in G. Valid packed row strides are multiples of 16 bytes. Base alignment is a separate precondition. `dst_bound`, `flat_injective`, `word_bound` and `no_clobber` establish bounds and disjointness for contiguous arrays with distinct backing storage (`kv_quant.zig:139-147,180-196,369-385`). Metadata uses the same flat-index lemma.

### Geometry and arithmetic hazards

* **Partial groups.** D=65, G=64 gives 8 Q4 or 16 Q8 words, both decoding to 64 scalars. D=96 is word-aligned for both widths but still fails G=64. The fused guard rejects both at `kv_quant.zig:335-336`. Cold preallocation uses unchecked exact group division at `kv_cache.zig:826-832,870-874`, so these violate its precondition. Validate both dimensions before preallocation. The library fallback at `kv_cache.zig:1162-1170` has separate behavior.
* **Integer overflow.** On 32-bit signed c_int, D=268435456, Q8, G=64 passes group divisibility but D·8=2147483648 overflows before division at `kv_quant.zig:336` and `kv_quant_config.zig:91`. The reverse product at line 96 also overflows for 67108864 words. At `kv_cache.zig:1925`, B=65536, heads=512 and last=64 likewise overflow before the u64 cast. The Nat proofs require representable intermediates.
* **Affine signs and clipping.** The maximum starts at zero, so an all-negative group includes zero in the maximum (`kv_quant.zig:159-169`). Lines 171–178 floor the magnitude at 1e−7, choose the larger absolute edge, negate the scale on a tie or upper edge, and round edge/scale to q0. If q0 is zero they keep the scale and use zero bias. Otherwise they use edge/q0 and bias=edge. There is no fixed integer zero point. The reader computes code·scale+bias. In exact arithmetic `scale_nonzero` and `code_range` prove a nonzero scale and valid codes despite only an upper clamp at line 191. For all zeros Q4 gives −eps, bias 0, code 0. For all −1 Q8 gives 1/255, bias −1, code 0. For Q4 extrema −31/32 and 1, the refined scale is −1/8, the lower endpoint rounds to 16, clips to 15 and reconstructs as −7/8.
* **Floating exceptions.** A constant positive float32 group of 2¹¹⁰ gives zero range and initial scale −1e−7. The q0 quotient exceeds binary32 range, becoming −∞ under IEEE overflow. Refinement gives −0 and the code expression becomes 0/(−0). Opposite extrema ±2¹²⁷ overflow the range subtraction itself. A single NaN among zeros also reaches the code expression as NaN regardless of the extrema reduction. Lines 165–191 contain no finiteness checks. No portable stored byte is claimed for exceptional conversions. Lines 185–186 cast metadata to T before readback. Even an all−1 half group cannot store 1/255 exactly. Validate finite inputs and refined scales, including after narrowing, or define fallback behavior.

## 3. Certified simplifications

* `empty_left`, `empty_right`, `empty_suffix` and `band_skip` justify omitting known empty contributions. Keep barriers and initialize any partial slots still read by the merge. `sink_output` justifies a single seed without a materialized value row.
* `packed_stride4` and `packed_stride8` replace the nonnegative D·b/32 calculation by D/8 and D/4. This removes the overflowing intermediate. Whole-group validation implies word divisibility for Q4/Q8 by `group_fills_words`, so the corresponding extra multiplication test can be dropped for these two widths.
* `direct4` and `direct8` certify equivalent direct and pairwise shift/OR expressions where codes are already local. They do not authorize dropping inter-lane data transfers. No speedup is asserted.

## Reproduction

```sh
for f in proof/sdpa-kvq/*.lean; do
  nice -n 10 "$HOME/.elan/bin/lean" -j2 "$f" || exit 1
done
grep -nE '(^|[^[:alnum:]_])(sorry|axiom|native_decide)([^[:alnum:]_]|$)' proof/sdpa-kvq/*.lean
```

The expected grep status is 1 for no matches.
