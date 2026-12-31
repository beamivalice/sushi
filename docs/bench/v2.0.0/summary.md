# Sushi 🍣 2.0.0 benchmarks

Version: **2.0.0**. Date: 2026-12-31. `sushi bench` (`./tests/bench.sh`): one cold prefill grown in 8k restore windows,
three greedy decode samples at each rung, on a code arm and a prose arm.

## M5 Ultra (64c) 256 GB

Hardware: **Apple M5 Ultra (64c), 256 GB unified memory**, AC power. ReleaseFast, `taskpolicy -a`, one model per server,
GPU lock per model, no cooldown (a Mac Studio does not throttle). Measured on a 64-core M5 Ultra, so numbers are not
directly comparable with the v1.11.0 80-core M5 Ultra table. Shipping defaults (`--no-loop` on DeepSeek-V4.1 to override
a local `model-settings.json` loop setting; `--tokens 512` on Qwen code arm, 256 on DeepSeek, Hy4.1-Flash, and
Mistral 5, 128 on prose). Every run logged 0 warnings, 0 late PSO compiles, and 0 PlanEscape (commits `90f5b2e6` and
`47c6e1d7`).

| Sushi 🍣 2.0.0, M5 Ultra (64c) | | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.8-Flash-Next-Sushi-STQ-4bpw**, code | Prefill | 3,068 | 4,645 | 4,535 | 4,496 | 4,380 | 4,142 |
|  | Decode | 304.8 | 272.6 | 217.0 | 272.9 | 244.3 | 230.0 |
| prose | Prefill | 4,629 | 4,523 | 4,614 | 4,568 | 4,396 | 4,151 |
|  | Decode | 115.2 | 141.8 | 127.9 | 129.8 | 126.9 | 131.2 |
| **DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw**, code | Prefill | 3,852 | 4,207 | 5,005 | 4,992 | 5,037 | 4,718 |
|  | Decode | 204.5 | 188.4 | 149.1 | 196.7 | 140.5 | 103.3 |
| prose | Prefill | 2,871 | 3,018 | 3,465 | 3,563 | 3,601 | 3,445 |
|  | Decode | 73.9 | 86.6 | 66.1 | 74.2 | 69.3 | 65.1 |
| **Hy4.1-Flash-Sushi-STQ**, code | Prefill | 2,857 | 2,965 | 3,009 | 3,032 | 2,816 | 2,561 |
|  | Decode | 123.8 | 121.2 | 121.1 | 106.8 | 109.3 | 102.3 |
| prose | Prefill | 2,379 | 2,622 | 2,718 | 2,581 | 2,403 | 2,362 |
|  | Decode | 72.9 | 96.7 | 79.4 | 85.3 | 67.8 | 65.5 |
| **Hy4.1-Flash-Sushi-STQ-2.25bpw**, code | Prefill | 2,794 | 2,982 | 3,036 | 3,007 | 2,830 | 2,579 |
|  | Decode | 136.6 | 120.4 | 121.1 | 128.9 | 112.4 | 109.9 |
| prose | Prefill | 2,582 | 2,682 | 2,733 | 2,709 | 2,627 | 2,376 |
|  | Decode | 84.7 | 95.1 | 72.4 | 79.0 | 74.9 | 72.8 |
| **NemoChonk-Nano-95B-A7B-Preview-Sushi**, code | Prefill | 5,473 | 5,387 | 5,436 | 5,213 | 4,747 | 4,024 |
|  | Decode | 301.5 | 381.6 | 401.9 | 241.1 | 298.5 | 269.1 |
| prose | Prefill | 5,520 | 5,413 | 5,506 | 5,233 | 4,748 | 4,039 |
|  | Decode | 163.7 | 127.9 | 133.0 | 120.7 | 122.6 | 137.2 |
| **NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw**, code | Prefill | 1,931 | 1,910 | 1,874 | 1,817 | 1,667 | 1,451 |
|  | Decode | 105.0 | 103.6 | 109.7 | 96.3 | 108.9 | 104.5 |
| prose | Prefill | 1,883 | 1,853 | 1,800 | 1,743 | 1,398 | 1,422 |
|  | Decode | 63.2 | 83.2 | 63.8 | 55.6 | 59.6 | 54.8 |

| Model run | Speculative mode | Commit |
|---|---|---|
| [Qwen3.8-Flash-Next-Sushi-STQ-4bpw](Qwen3.8-Flash-Next-Sushi-STQ-4bpw.md), `--tokens 512` | mtp | `90f5b2e6` |
| [DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw](DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw.md), `--no-loop` | dspark | `90f5b2e6` |
| [Hy4.1-Flash-Sushi-STQ](Hy4.1-Flash-Sushi-STQ.md) | dfly2 | `47c6e1d7` |
| [Hy4.1-Flash-Sushi-STQ-2.25bpw](Hy4.1-Flash-Sushi-STQ-2.25bpw.md) | dfly2 | `90f5b2e6` |
| [NemoChonk-Nano-95B-A7B-Preview-Sushi](NemoChonk-Nano-95B-A7B-Preview-Sushi.md) | mtp | `90f5b2e6` |
| [NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw](NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw.md) | mtp | `90f5b2e6` |
