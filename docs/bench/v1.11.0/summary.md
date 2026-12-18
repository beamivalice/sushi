# Sushi 🍣 1.11.0 benchmarks

Version: **1.11.0**. Date: 2026-12-18. `sushi bench` (`./tests/bench.sh`): one cold prefill grown in 8k restore windows,
three greedy decode samples at each rung, on a code arm and a prose arm.

## M5 Ultra 256 GB

Hardware: **Apple M5 Ultra (80c), 256 GB unified memory**, AC power. ReleaseFast, `taskpolicy -a`, one model per server,
GPU lock per model, no cooldown (a Mac Studio does not throttle). Shipping defaults (`--no-loop` on DeepSeek-V4.1 to
override a local `model-settings.json` loop setting; `--tokens 512` on Qwen code arm, 256 on DeepSeek and Mistral 5,
128 on prose). Every run logged 0 warnings, 0 late PSO compiles, and 0 PlanEscape.

| Sushi 🍣 1.11.0, M5 Ultra (80c) | | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.8-Flash-Next-Sushi-STQ-4bpw**, code | Prefill | 5,532 | 4,995 | 5,065 | 5,078 | 4,959 | 4,183 |
|  | Decode | 334.9 | 296.3 | 240.5 | 284.0 | 288.3 | 251.4 |
| prose | Prefill | 5,382 | 4,970 | 5,079 | 4,979 | 4,798 | 4,059 |
|  | Decode | 108.7 | 153.8 | 126.5 | 135.9 | 141.0 | 149.0 |
| **DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw**, code | Prefill | 4,523 | 4,781 | 5,739 | 5,559 | 5,760 | 5,477 |
|  | Decode | 235.3 | 223.8 | 153.1 | 228.3 | 158.3 | 121.8 |
| prose | Prefill | 2,938 | 3,667 | 3,872 | 3,658 | 3,864 | 3,795 |
|  | Decode | 80.8 | 97.3 | 77.7 | 87.0 | 76.7 | 94.9 |
| **NemoChonk-Nano-95B-A7B-Preview-Sushi**, code | Prefill | 4,507 | 4,167 | 4,253 | 4,151 | 3,848 | 3,364 |
|  | Decode | 300.7 | 394.9 | 358.1 | 243.9 | 342.1 | 325.5 |
| prose | Prefill | 4,572 | 4,280 | 4,319 | 4,196 | 3,885 | 3,390 |
|  | Decode | 172.3 | 134.6 | 130.9 | 119.2 | 132.2 | 116.3 |
| **NemoChonk-Flash-422B-A24B-Preview-Sushi**, code | Prefill | 1,535 | 1,434 | 1,472 | 1,435 | 1,351 | 1,206 |
|  | Decode | 143.1 | 140.7 | 153.4 | 120.9 | 140.1 | 139.8 |
| prose | Prefill | 1,538 | 1,445 | 1,447 | 1,428 | 1,345 | 1,200 |
|  | Decode | 64.8 | 95.9 | 66.9 | 55.7 | 73.7 | 63.0 |

| Model run | Speculative mode | Commit |
|---|---|---|
| [Qwen3.8-Flash-Next-Sushi-STQ-4bpw](Qwen3.8-Flash-Next-Sushi-STQ-4bpw.md), `--tokens 512` | mtp | `82b43b5b` |
| [DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw](DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw.md), `--no-loop` | dspark | `82b43b5b` |
| [NemoChonk-Nano-95B-A7B-Preview-Sushi](NemoChonk-Nano-95B-A7B-Preview-Sushi.md) | mtp | `4db087fc` |
| [NemoChonk-Flash-422B-A24B-Preview-Sushi](NemoChonk-Flash-422B-A24B-Preview-Sushi.md) | mtp | `4db087fc` |
