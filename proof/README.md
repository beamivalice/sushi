# Formal Verification Proofs (`Lean 4.37.0`)

Machine-checked Lean 4 proofs (`0 sorry`, `0` custom axioms, zero external dependencies beyond Lean 4 core + `Std`) auditing Sushi's codecs, static memory bills, TP collective symmetry, Bento encoder pruning/LDLQ/Cholesky invariants, INT8 NAX / SDPA / KV-quant numerics, speculative commit & SSM/GDN rollback, prefix/cooler/disk caches, continuous-batching scheduler, DSv4.1 sparse routing/mRoPE, sampling filters/stop-sequence holdback, and MoE expert streaming/SSD prefetch.

For bug hunters and reviewers looking up proved invariants vs open hazards by source file, see [`index.md`](./index.md).

## Suites

| Suite | Lean Code | Report | Theorems |
|---|---|---|---:|
| PAIR1-W16 & W18 bit-unpack, SWAR, INT8/BF16 | [`pair1/`](./pair1/) | [`pair1_report.md`](./pair1_report.md) | 46 |
| SPEC1-W15 bit-unpack, hash/LUT, `H16`/`H128` | [`spec1/`](./spec1/) | [`spec1_report.md`](./spec1_report.md) | 98 |
| FAST8 layout, bounds, TG bank swizzle, FWHT | [`fast8/`](./fast8/) | [`fast8_report.md`](./fast8_report.md) | 79 *(91)* |
| DSv4.1 static bill, ledger, borrow, joined-verify | [`bill-dsv41/`](./bill-dsv41/) | [`bill-dsv41_report.md`](./bill-dsv41_report.md) | 47 |
| Qwen4 static bill, loop schedule, KV offload, residency | [`bill-qwen4/`](./bill-qwen4/) | [`bill-qwen4_report.md`](./bill-qwen4_report.md) | 76 |
| TP `SlicePlan`, collective lockstep, `tpConfigDigest` | [`tp-sym/`](./tp-sym/) | [`tp-sym_report.md`](./tp-sym_report.md) | 45 |
| Bento PAIR1 WAVA horizon, Polar sphere, `atomic_min` | [`bento-pair1/`](./bento-pair1/) | [`bento-pair1_report.md`](./bento-pair1_report.md) | 75 |
| Bento SPEC1 WAVA forgetting, quantile pull, LDLQ invariance | [`bento-spec1/`](./bento-spec1/) | [`bento-spec1_report.md`](./bento-spec1_report.md) | 137 |
| INT8 NAX folded-FMA, `int32` `G1`/`GS=128` bounds, tile layout | [`nax-i8/`](./nax-i8/) | [`nax-i8_report.md`](./nax-i8_report.md) | 77 |
| Split-K online softmax merge & `Q4`/`Q8` KV-quant bit layout | [`sdpa-kvq/`](./sdpa-kvq/) | [`sdpa-kvq_report.md`](./sdpa-kvq_report.md) | 80 |
| Speculative rejection sampling, commit/rollback, depth/cost gate | [`spec-commit/`](./spec-commit/) | [`spec-commit_report.md`](./spec-commit_report.md) | 78 |
| Recurrent SSM/GDN checkpoint rollback, conv1d window & cache boundary | [`ssm-gdn/`](./ssm-gdn/) | [`ssm-gdn_report.md`](./ssm-gdn_report.md) | 76 |
| Prefix cache soundness, cooler eviction & KV disk restore ledgers | [`prefix-cooler/`](./prefix-cooler/) | [`prefix-cooler_report.md`](./prefix-cooler_report.md) | 80 |
| Continuous-batching slot bijection, admission & progress bounds | [`sched-batch/`](./sched-batch/) | [`sched-batch_report.md`](./sched-batch_report.md) | 80 |
| DSv4.1 sparse top-k indexer, MoE group-topk router & 3D mRoPE | [`dsv41-route/`](./dsv41-route/) | [`dsv41-route_report.md`](./dsv41-route_report.md) | 80 |
| Sampling filter argmax survival, penalties & stop-sequence holdback | [`sampler-stop/`](./sampler-stop/) | [`sampler-stop_report.md`](./sampler-stop_report.md) | 80 |
| MoE expert streaming slabs, SSD prefetch ring & disk placement | [`expert-stream/`](./expert-stream/) | [`expert-stream_report.md`](./expert-stream_report.md) | 80 |
| Bento Cholesky damping, block-LDLQ error feedback & Fisher scaling | [`bento-ldlq/`](./bento-ldlq/) | [`bento-ldlq_report.md`](./bento-ldlq_report.md) | 80 |
| Bento PAIR1 `n=24..64` exact reductions, `box_pull`, WAVA bounds & scale cut | [`bento-pair1-opt/`](./bento-pair1-opt/) | [`bento-pair1-opt_report.md`](./bento-pair1-opt_report.md) | 70 |
| Bento zero-bubble indirect `fb128`, 2-lane overlap & parallel pack soundness | [`bento-zerobubble/`](./bento-zerobubble/) | [`bento-zerobubble_report.md`](./bento-zerobubble_report.md) | 68 |
| **Total** | **58 `.lean` modules** | **20 reports** | **1,532** |

## Verification

Requires Lean `4.37.0` (`elan` / `lean`):

```sh
for f in proof/*/*.lean; do
  echo "Checking $f"
  lean "$f" || exit 1
done
```
