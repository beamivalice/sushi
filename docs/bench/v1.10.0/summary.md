# Sushi 🍣 1.10.0 benchmarks

Version: **1.10.0**. Date: 2026-12-16. `sushi bench` (`./tests/bench.sh`): one cold prefill grown in 8k restore windows,
three greedy decode samples at each rung, on a code arm and a prose arm.

## M5 Ultra 256 GB

Hardware: **Apple M5 Ultra, 256 GB unified memory**, AC power. ReleaseFast, `taskpolicy -a`, one model per server, GPU
lock per model, no cooldown (a Mac Studio does not throttle). One binary from `462ee6e1` (SHA-256 `fb16ade6316df40e`),
shipping defaults (`--no-loop` on DeepSeek-V4.1 to override a local `model-settings.json` loop setting); ladder 4k to
128k; code arm 512 decoded tokens for Qwen (DeepSeek and Hy4-Flash 256), prose 128. Every run logged 0 late PSO
compiles and 0 PlanEscape.

| Sushi 🍣 1.10.0, M5 Ultra | | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.8-Flash-Next-Sushi-STQ-4bpw**, code | Prefill | 3,607 | 4,618 | 4,420 | 4,335 | 4,213 | 4,003 |
|  | Decode | 306.9 | 256.2 | 227.4 | 265.9 | 283.2 | 236.2 |
| prose | Prefill | 4,608 | 4,307 | 4,403 | 4,382 | 4,149 | 4,157 |
|  | Decode | 111.7 | 132.9 | 118.1 | 137.6 | 132.9 | 133.0 |
| **DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw**, code | Prefill | 3,375 | 3,820 | 4,433 | 4,464 | 4,539 | 4,388 |
|  | Decode | 123.5 | 189.1 | 120.6 | 194.9 | 141.4 | 110.8 |
| prose | Prefill | 1,597 | 1,727 | 1,668 | 1,814 | 1,837 | 1,827 |
|  | Decode | 80.0 | 92.2 | 75.9 | 82.3 | 71.7 | 68.6 |
| **Hy4-Flash-Sushi-STQ-4bpw**, code | Prefill | 2,208 | 2,165 | 2,200 | 2,186 | 2,091 | 1,939 |
|  | Decode | 162.2 | 158.8 | 134.9 | 116.5 | 129.3 | 82.5 |
| prose | Prefill | 1,917 | 1,933 | 2,063 | 2,039 | 2,014 | 1,895 |
|  | Decode | 69.0 | 93.2 | 66.8 | 67.0 | 64.6 | 61.0 |

| Model run | Speculative mode | Commit |
|---|---|---|
| [Qwen3.8-Flash-Next-Sushi-STQ-4bpw](Qwen3.8-Flash-Next-Sushi-STQ-4bpw.md), `--tokens 512` | mtp | `462ee6e1` |
| [DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw](DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw.md), `--no-loop` | dspark | `462ee6e1` |
| [Hy4-Flash-Sushi-STQ-4bpw](Hy4-Flash-Sushi-STQ-4bpw.md) | dfly2 | `462ee6e1` |

Against [1.8.0](../v1.8.0/summary.md) (`7c8d11d1`), code rows, one run on each side:

- Qwen STQ 4bpw: prefill +18.7% to +34.6% from 8k to 128k (4k cold window 3,607 vs 3,860; warm prose 4k 4,608 vs 3,693);
  decode +5.8% to +13.7% across every rung (306.9 at 4k, 236.2 at 128k).
- DeepSeek STQ 2.7bpw: code prefill +27.7% to +78.9% across every rung (3,375 to 4,539 tok/s; 4,388 at 128k vs 2,453);
  code decode +13.2% at 8k (189.1) and +27.5% at 32k (194.9); prose decode +13.3% at 4k (80.0 vs 70.6). Default Engram
  RAM dropped from 15.02 GB to 0.57 GB (1M-row cache + disk scales).
- Hy4-Flash STQ 4bpw: code prefill +11.7% to +28.4% across every rung (2,208 at 4k, 1,939 at 128k); code decode +13.3%
  at 4k (162.2), +38.1% at 8k (158.8), and +73.6% at 64k (129.3 vs 74.5).
