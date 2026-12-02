# DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw bench (Sushi 1.9.0-dev3)

Commit `59f6b4f1`, binary SHA-256 `fa8baa6ae9e3d4d5` (built 2026-12-03 03:54:15). Hardware: Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock `bench-dev3-deepseek-v41-flash-1017-sushi-stq-27bpw`, 2026-12-03.

Server flags: defaults. Private SSD prefix cache, one model per server, no cooldown (a Mac Studio does not throttle).

GPU clock, sampled every 500 ms: median 1620 MHz, minimum 849 MHz over 315 busy samples; thermal pressure seen: Nominal, Moderate.

Protocol: token ids on `/v1/completions`, greedy, `ignore_eos`, 256 decoded tokens a sample (128 on prose). The code arm is one fixed seeded TypeScript corpus; the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. Each arm runs in turn on the same server: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on. The server idled 0 s between the arms (die not read).

## Decode (tok/s)

| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure | Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode | Prose MHz | Prose pressure | Prose / code |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| 4k | 139.3 | 142.4 | 139.7 | 139.7 | dspark | 1620 | Nominal | 62.4 | 65.0 | 62.5 | 62.5 | dspark | 1620 | Nominal | 0.45 |
| 8k | 166.1 | 169.2 | 172.8 | 169.2 | dspark | 1620 | Nominal | 90.2 | 90.3 | 93.7 | 90.3 | dspark | 1620 | Nominal | 0.53 |
| 16k | 129.3 | 130.8 | 130.6 | 130.6 | dspark | 1620 | Nominal | 75.9 | 77.0 | 76.9 | 76.9 | dspark | 1619 | Nominal | 0.59 |
| 32k | 176.6 | 173.4 | 173.2 | 173.4 | dspark | 1620 | Nominal | 75.3 | 77.4 | 75.3 | 75.3 | dspark | 1620 | Nominal | 0.43 |
| 64k | 139.6 | 138.2 | 139.2 | 139.2 | dspark | 1620 | Nominal | 71.5 | 71.4 | 72.5 | 71.5 | dspark | 1620 | Nominal | 0.51 |
| 128k | 120.0 | 121.0 | 120.6 | 120.6 | dspark | 1620 | Nominal | 67.2 | 67.8 | 68.0 | 67.8 | dspark | 1620 | Moderate | 0.56 |

## Prefill by window, code (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 1,386 | 3 | 3.02 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 3,093 | 4 | 1.36 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 3,477 | 4 | 2.41 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 3,433 | 4 | 2.42 | 1620 | Nominal | n/a | n/a | n/a | 43.8 | 1620 |
| 24,577 to 32,768 | 24,577 | 8,191 | 3,583 | 5 | 2.32 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 3,461 | 12 | 2.42 | 1620 | Nominal | n/a | n/a | n/a | 44.0 | 1618 |
| 40,961 to 49,152 | 40,961 | 8,191 | 3,578 | 4 | 2.32 | 1620 | Nominal | n/a | n/a | n/a | 42.6 | 1620 |
| 49,153 to 57,344 | 49,153 | 8,191 | 3,570 | 5 | 2.33 | 1618 | Nominal | n/a | n/a | n/a | 42.8 | 1619 |
| 57,345 to 65,536 | 57,345 | 8,191 | 3,577 | 4 | 2.33 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 3,334 | 10 | 2.51 | 1620 | Nominal | n/a | n/a | n/a | 45.0 | 1599 |
| 73,697 to 81,920 | 73,697 | 8,223 | 3,339 | 14 | 2.51 | 1620 | Nominal | n/a | n/a | n/a | 45.6 | 1620 |
| 81,921 to 90,112 | 81,921 | 8,191 | 3,447 | 10 | 2.42 | 1620 | Nominal | n/a | n/a | n/a | 44.1 | 1610 |
| 90,113 to 98,304 | 90,113 | 8,191 | 3,476 | 7 | 2.39 | 1620 | Nominal | n/a | n/a | n/a | 44.4 | 1620 |
| 98,305 to 106,496 | 98,305 | 8,191 | 3,509 | 7 | 2.37 | 1620 | Nominal | n/a | n/a | n/a | 44.3 | 1620 |
| 106,497 to 114,688 | 106,497 | 8,191 | 3,418 | 6 | 2.43 | 1620 | Nominal | n/a | n/a | n/a | 44.9 | 1620 |
| 114,657 to 122,880 | 114,657 | 8,223 | 3,290 | 32 | 2.56 | 1620 | Nominal | n/a | n/a | n/a | 46.5 | 1620 |
| 122,881 to 131,072 | 122,881 | 8,191 | 3,415 | 8 | 2.45 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Prefill by window, prose (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 2,178 | 3 | 1.91 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 2,379 | 3 | 1.77 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,320 to 16,384 | 8,320 | 8,064 | 2,654 | 4 | 3.07 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 2,683 | 4 | 3.10 | 1620 | Nominal | n/a | n/a | n/a | 44.4 | 1575 |
| 24,545 to 32,768 | 24,545 | 8,223 | 2,716 | 17 | 3.07 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 2,770 | 7 | 3.00 | 1620 | Nominal | n/a | n/a | n/a | 44.6 | 1608 |
| 40,929 to 49,152 | 40,929 | 8,223 | 2,745 | 14 | 3.04 | 1620 | Nominal | n/a | n/a | n/a | 44.9 | 1602 |
| 49,153 to 57,344 | 49,153 | 8,191 | 2,673 | 6 | 3.10 | 1620 | Nominal | n/a | n/a | n/a | 43.6 | 1544 |
| 57,345 to 65,536 | 57,345 | 8,191 | 2,585 | 8 | 3.21 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 2,582 | 7 | 3.23 | 1620 | Nominal | n/a | n/a | n/a | 45.4 | 1554 |
| 73,729 to 81,920 | 73,729 | 8,191 | 2,633 | 6 | 3.15 | 1620 | Nominal | n/a | n/a | n/a | 44.6 | 1558 |
| 81,921 to 90,112 | 81,921 | 8,191 | 2,661 | 7 | 3.12 | 1620 | Nominal | n/a | n/a | n/a | 44.8 | 1575 |
| 90,113 to 98,304 | 90,113 | 8,191 | 2,683 | 6 | 3.09 | 1620 | Nominal | n/a | n/a | n/a | 44.8 | 1570 |
| 98,305 to 106,496 | 98,305 | 8,191 | 2,695 | 6 | 3.08 | 1620 | Nominal | n/a | n/a | n/a | 45.0 | 1577 |
| 106,497 to 114,688 | 106,497 | 8,191 | 2,681 | 10 | 3.10 | 1620 | Moderate | n/a | n/a | n/a | 44.2 | 1570 |
| 114,689 to 122,880 | 114,689 | 8,191 | 2,680 | 11 | 3.10 | 1620 | Moderate | n/a | n/a | n/a | 45.5 | 1574 |
| 122,881 to 131,072 | 122,881 | 8,191 | 2,583 | 12 | 3.22 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |

## Decode energy per token

Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat (its restore and short prefill included), beside its mean GPU MHz. GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.
CPU energy unavailable: the server is another process; --model loads it in this one.

Decode energy per token, code arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 901.1 | 1620 |
| 8k | n/a | n/a | n/a | 787.6 | 1620 |
| 16k | n/a | n/a | n/a | 941.8 | 1620 |
| 32k | n/a | n/a | n/a | 778.6 | 1618 |
| 64k | n/a | n/a | n/a | 910.9 | 1619 |
| 128k | n/a | n/a | n/a | 1029.7 | 1620 |

Decode energy per token, prose arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 1494.7 | 1610 |
| 8k | n/a | n/a | n/a | 1180.0 | 1620 |
| 16k | n/a | n/a | n/a | 1333.2 | 1620 |
| 32k | n/a | n/a | n/a | 1229.7 | 1620 |
| 64k | n/a | n/a | n/a | 1396.7 | 1620 |
| 128k | n/a | n/a | n/a | 1469.6 | 1616 |

## Summary rows

Prefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.

| Sushi |  | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw** | Prefill | 1,386 | 3,093 | 3,477 | 3,583 | 3,577 | 3,415 |
|  | Decode | 139.7 | 169.2 | 130.6 | 173.4 | 139.2 | 120.6 |
| **DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw (prose)** | Prefill | 2,178 | 2,379 | 2,654 | 2,716 | 2,585 | 2,583 |
|  | Decode | 62.5 | 90.3 | 76.9 | 75.3 | 71.5 | 67.8 |
