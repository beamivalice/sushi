# Formal Verification Proofs (`Lean 4.37.0`)

Machine-checked Lean 4 proofs (`0 sorry`, `0` custom axioms, zero external dependencies beyond Lean 4 core + `Std`) auditing Sushi's codecs, static memory bills, TP collective symmetry, and Bento encoder pruning/LDLQ invariants.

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
| **Total** | **25 `.lean` modules** | **8 reports** | **603** |

## Verification

Requires Lean `4.37.0` (`elan` / `lean`):

```sh
for f in proof/*/*.lean; do
  echo "Checking $f"
  lean "$f" || exit 1
done
```
