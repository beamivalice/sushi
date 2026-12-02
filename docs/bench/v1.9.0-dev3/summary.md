# Sushi 🍣 1.9.0-dev3 benchmarks

Version: **1.9.0-dev3**. Date: 2026-12-03. `sushi bench` (`./tests/bench.sh`): one cold prefill grown in 8k restore
windows, three greedy decode samples at each rung, on a code arm and a prose arm.

## M5 Ultra 256 GB

Hardware: **Apple M5 Ultra, 256 GB unified memory**, AC power. ReleaseFast, `taskpolicy -a`, one model per server, GPU
lock per model, no cooldown (a Mac Studio does not throttle). One binary from `59f6b4f18` (SHA-256 `fa8baa6ae9e3d4d5`),
shipping defaults; ladder 4k to 128k; code arm 512 decoded tokens for Qwen (DeepSeek, Hy4-Flash and GLM 256), prose 128.
Every run logged 0 late PSO compiles and 0 PlanEscape.

| Sushi 🍣 1.9.0-dev3, M5 Ultra | | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.8-Flash-Next-Sushi-STQ-4bpw**, code | Prefill | 4,148 | 3,973 | 3,985 | 3,912 | 3,804 | 3,042 |
|  | Decode | 271.8 | 227.2 | 207.0 | 257.0 | 231.4 | 202.9 |
| prose | Prefill | 4,158 | 3,833 | 3,854 | 3,881 | 3,825 | 3,045 |
|  | Decode | 89.0 | 128.3 | 119.4 | 128.7 | 116.0 | 91.1 |
| **Qwen3.8-Flash-Next-Sushi-STQ-2bpw**, code | Prefill | 4,208 | 4,098 | 4,018 | 3,993 | 3,948 | 3,104 |
|  | Decode | 271.1 | 298.6 | 215.0 | 279.8 | 258.6 | 243.9 |
| prose | Prefill | 3,895 | 3,910 | 3,795 | 3,806 | 3,795 | 2,980 |
|  | Decode | 99.4 | 129.5 | 129.6 | 125.0 | 136.2 | 96.9 |
| **Qwen3.8-Flash-Next-Sushi-2bpw**, code | Prefill | 4,019 | 4,006 | 4,123 | 4,070 | 3,892 | 3,115 |
|  | Decode | 197.9 | 225.5 | 187.0 | 215.1 | 206.1 | 177.9 |
| prose | Prefill | 3,875 | 3,831 | 3,947 | 3,857 | 3,799 | 3,053 |
|  | Decode | 103.6 | 107.9 | 95.3 | 94.0 | 110.0 | 117.0 |
| **DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw**, code | Prefill | 1,386 | 3,093 | 3,477 | 3,583 | 3,577 | 3,415 |
|  | Decode | 139.7 | 169.2 | 130.6 | 173.4 | 139.2 | 120.6 |
| prose | Prefill | 2,178 | 2,379 | 2,654 | 2,716 | 2,585 | 2,583 |
|  | Decode | 62.5 | 90.3 | 76.9 | 75.3 | 71.5 | 67.8 |
| **Hy4-Flash-Sushi-STQ-4bpw**, code | Prefill | 1,982 | 1,930 | 1,977 | 1,952 | 1,915 | 1,839 |
|  | Decode | 156.8 | 145.4 | 112.8 | 109.7 | 90.4 | 123.8 |
| prose | Prefill | 1,656 | 1,667 | 1,848 | 1,862 | 1,887 | 1,797 |
|  | Decode | 65.8 | 97.4 | 71.8 | 73.3 | 67.8 | 64.5 |
| **GLM-5.3-Flash-Sushi-2.4bpw**, code | Prefill | 833 | 1,268 | 1,314 | 1,314 | 1,097 | 955 |
|  | Decode | 100.2 | 102.5 | 98.2 | 97.7 | 96.7 | 92.9 |
| prose | Prefill | 1,592 | 1,320 | 1,361 | 1,370 | 1,129 | 946 |
|  | Decode | 52.1 | 64.3 | 53.5 | 55.3 | 46.7 | 62.3 |

| Model run | Speculative mode | Commit |
|---|---|---|
| [Qwen3.8-Flash-Next-Sushi-STQ-4bpw](Qwen3.8-Flash-Next-Sushi-STQ-4bpw.md), `--tokens 512` | mtp | `59f6b4f18` |
| [Qwen3.8-Flash-Next-Sushi-STQ-2bpw](Qwen3.8-Flash-Next-Sushi-STQ-2bpw.md), `--tokens 512` | mtp | `59f6b4f18` |
| [Qwen3.8-Flash-Next-Sushi-2bpw](Qwen3.8-Flash-Next-Sushi-2bpw.md), `--tokens 512` | mtp | `59f6b4f18` |
| [DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw](DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw.md) | dspark | `59f6b4f18` |
| [Hy4-Flash-Sushi-STQ-4bpw](Hy4-Flash-Sushi-STQ-4bpw.md) | dfly2 | `59f6b4f18` |
| [GLM-5.3-Flash-Sushi-2.4bpw](GLM-5.3-Flash-Sushi-2.4bpw.md) | dflash | `59f6b4f18` |

Against [1.8.0](../v1.8.0/summary.md) (`7c8d11d1`), code rows, one run on each side:

- Qwen STQ 4bpw: prefill +7.1% to +10.5% from 4k to 64k and +2.3% at 128k; decode level to 32k (-1.7% to +2.3%),
  -9.9% at 64k and -4.6% at 128k.
- DeepSeek STQ 2.7bpw: prefill +11.6% to +39.2% from 8k to 128k; decode +0.5% to +13.4% at every rung but 64k (-2.8%).
  The cold 4k window reads 1,386 (3.0 s TTFT on the server's first request) against 2,643; the prose arm's 4k window,
  the same server warm, reads 2,178 against 2,078.
- Hy4-Flash STQ 4bpw: prefill level to 16k and +6.3% to +21.8% from 32k to 128k; decode +7.2% to +28.7% at every rung
  but 16k (-3.0%).
- Qwen STQ 2bpw, Qwen 2bpw and GLM-5.3-Flash 2.4bpw are new on the M5 Ultra ladder in this release.

## Looped reasoning A/B

Same binary (`59f6b4f18`), M5 Ultra, one arm per server: 16k code prefill and decode (tok/s), aggregate decode at four
concurrent requests, and a six-call tool-use check. `T` is the loop count (Stock is the shipping non-looped model);
`T=1` is bit-exact to Stock on both Qwen3.8 and DeepSeek-V4.1. All 10 arms logged 0 late PSO and 0 PlanEscape.

| Pack | Arm | 16k prefill | 16k decode | c=4 aggregate | Tools |
|---|---|---:|---:|---:|---:|
| **Qwen3.8-Flash-Next STQ 2bpw** | Stock | 4,214.9 | 159.0 | 156.9 | 6/6 |
|  | T=2 | 2,657.3 | 118.1 | 107.9 | 6/6 |
|  | T=3 | 1,961.3 | 82.6 | 74.0 | 6/6 |
| **Qwen3.8-Flash-Next STQ 4bpw** | Stock | 4,176.8 | 156.6 | 149.9 | 6/6 |
|  | T=2 | 2,645.2 | 100.0 | 102.9 | 6/6 |
|  | T=3 | 1,955.5 | 69.7 | 76.0 | 6/6 |
| **DeepSeek-V4.1-Flash STQ 2.7bpw** | Stock | 3,842.3 | 115.4 | 133.5 | 6/6 |
|  | T=2 | 3,764.5 | 85.5 | 98.5 | 6/6 |
|  | T=2 + LoopCD (ω=0.3) | 3,679.8 | 86.4 | 98.7 | 6/6 |
|  | T=3 | 3,578.0 | 64.1 | 80.2 | 6/6 |

On DeepSeek-V4.1 only the looped block repeats during prefill, so T=2 / T=3 keep 98% / 93% of Stock prefill; Qwen3.8
loops the full trunk (63% / 47%). LoopCD-Hidden at ω=0.3 costs 2% prefill over plain T=2 and nothing on decode.
