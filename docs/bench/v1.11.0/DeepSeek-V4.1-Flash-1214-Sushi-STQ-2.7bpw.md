# DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw bench (Sushi 1.11.0)

Commit `82b43b5b`, binary SHA-256 `cec498b57f18f059` (built 2026-12-18 15:12:37). Hardware: Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock `bench-20261218-151556`, 2026-12-18.

Server flags: --no-loop. Private SSD prefix cache, one model per server, no cooldown (a Mac Studio does not throttle).

GPU clock, sampled every 500 ms: median 1614 MHz, minimum 964 MHz over 208 busy samples; thermal pressure seen: Nominal.

Protocol: token ids on `/v1/completions`, greedy, `ignore_eos`, 256 decoded tokens a sample (128 on prose). The code arm is one fixed seeded TypeScript corpus; the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. Each arm runs in turn on the same server: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on. The server idled 0 s between the arms (die not read).

## Decode (tok/s)

| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure | Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode | Prose MHz | Prose pressure | Prose / code |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| 4k | 230.9 | 235.3 | 235.7 | 235.3 | dspark | 1574 | Nominal | 80.8 | 81.8 | 79.5 | 80.8 | dspark | 1619 | Nominal | 0.34 |
| 8k | 215.3 | 223.8 | 224.6 | 223.8 | dspark | 1598 | Nominal | 95.8 | 97.3 | 97.4 | 97.3 | dspark | 1608 | Nominal | 0.43 |
| 16k | 150.2 | 153.1 | 153.4 | 153.1 | dspark | 1619 | Nominal | 81.4 | 77.1 | 77.7 | 77.7 | dspark | 1612 | Nominal | 0.51 |
| 32k | 224.7 | 228.3 | 228.3 | 228.3 | dspark | 1613 | Nominal | 86.1 | 87.0 | 87.1 | 87.0 | dspark | 1616 | Nominal | 0.38 |
| 64k | 155.0 | 158.3 | 158.4 | 158.3 | dspark | 1619 | Nominal | 75.9 | 76.7 | 76.8 | 76.7 | dspark | 1619 | Nominal | 0.48 |
| 128k | 120.0 | 121.8 | 121.8 | 121.8 | dspark | 1620 | Nominal | 94.9 | 94.7 | 95.8 | 94.9 | dspark | 1617 | Nominal | 0.78 |

## Prefill by window, code (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 4,523 | 2 | 0.95 | 1574 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 4,781 | 5 | 0.90 | 1618 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 5,739 | 6 | 1.46 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 5,791 | 6 | 1.45 | 1596 | Nominal | n/a | n/a | n/a | 28.0 | 1599 |
| 24,577 to 32,768 | 24,577 | 8,191 | 5,559 | 7 | 1.51 | 1614 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 5,523 | 6 | 1.52 | 1617 | Nominal | n/a | n/a | n/a | 29.9 | 1619 |
| 40,961 to 49,152 | 40,961 | 8,191 | 5,769 | 6 | 1.45 | 1618 | Nominal | n/a | n/a | n/a | 28.9 | 1619 |
| 49,121 to 57,344 | 49,121 | 8,223 | 5,581 | 218 | 1.72 | 1609 | Nominal | n/a | n/a | n/a | 28.8 | 1588 |
| 57,345 to 65,536 | 57,345 | 8,191 | 5,760 | 9 | 1.47 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 5,319 | 8 | 1.58 | 1599 | Nominal | n/a | n/a | n/a | 30.5 | 1589 |
| 73,697 to 81,920 | 73,697 | 8,223 | 5,620 | 320 | 1.81 | 1620 | Nominal | n/a | n/a | n/a | 29.9 | 1594 |
| 81,921 to 90,112 | 81,921 | 8,191 | 5,565 | 9 | 1.51 | 1598 | Nominal | n/a | n/a | n/a | 30.0 | 1602 |
| 90,113 to 98,304 | 90,113 | 8,191 | 5,579 | 10 | 1.51 | 1587 | Nominal | n/a | n/a | n/a | 30.1 | 1602 |
| 98,305 to 106,496 | 98,305 | 8,191 | 5,558 | 8 | 1.51 | 1617 | Nominal | n/a | n/a | n/a | 30.5 | 1619 |
| 106,497 to 114,688 | 106,497 | 8,191 | 5,484 | 10 | 1.54 | 1594 | Nominal | n/a | n/a | n/a | 30.7 | 1602 |
| 114,657 to 122,880 | 114,657 | 8,223 | 5,405 | 382 | 1.94 | 1618 | Nominal | n/a | n/a | n/a | 30.8 | 1590 |
| 122,881 to 131,072 | 122,881 | 8,191 | 5,477 | 6 | 1.54 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Prefill by window, prose (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 2,938 | 0 | 1.41 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 3,103 | 32 | 1.39 | 1608 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,320 to 16,384 | 8,320 | 8,064 | 3,597 | 5 | 2.29 | 1609 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 3,747 | 6 | 2.23 | 1596 | Nominal | n/a | n/a | n/a | 28.5 | 1587 |
| 24,545 to 32,768 | 24,545 | 8,223 | 3,787 | 113 | 2.31 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 3,793 | 5 | 2.21 | 1518 | Nominal | n/a | n/a | n/a | 30.4 | 1551 |
| 40,929 to 49,152 | 40,929 | 8,223 | 3,860 | 184 | 2.35 | 1351 | Nominal | n/a | n/a | n/a | 29.2 | 1452 |
| 49,153 to 57,344 | 49,153 | 8,191 | 3,861 | 8 | 2.16 | 1455 | Nominal | n/a | n/a | n/a | 29.4 | 1498 |
| 57,345 to 65,536 | 57,345 | 8,191 | 3,872 | 7 | 2.15 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 3,852 | 6 | 2.17 | 1599 | Nominal | n/a | n/a | n/a | 30.8 | 1598 |
| 73,729 to 81,920 | 73,729 | 8,191 | 3,884 | 8 | 2.15 | 1609 | Nominal | n/a | n/a | n/a | 29.8 | 1573 |
| 81,921 to 90,112 | 81,921 | 8,191 | 3,883 | 8 | 2.15 | 1599 | Nominal | n/a | n/a | n/a | 30.4 | 1597 |
| 90,113 to 98,304 | 90,113 | 8,191 | 3,827 | 9 | 2.19 | 1589 | Nominal | n/a | n/a | n/a | 30.5 | 1576 |
| 98,305 to 106,496 | 98,305 | 8,191 | 3,855 | 6 | 2.17 | 1573 | Nominal | n/a | n/a | n/a | 30.8 | 1535 |
| 106,497 to 114,688 | 106,497 | 8,191 | 3,801 | 8 | 2.20 | 1540 | Nominal | n/a | n/a | n/a | 30.8 | 1491 |
| 114,689 to 122,880 | 114,689 | 8,191 | 3,837 | 7 | 2.19 | 1529 | Nominal | n/a | n/a | n/a | 31.2 | 1550 |
| 122,881 to 131,072 | 122,881 | 8,191 | 3,815 | 9 | 2.21 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Decode energy per token

Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat (its restore and short prefill included), beside its mean GPU MHz. GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.
CPU energy unavailable: the server is another process; --model loads it in this one.

Decode energy per token, code arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 634.0 | 1581 |
| 8k | n/a | n/a | n/a | 654.7 | 1587 |
| 16k | n/a | n/a | n/a | 902.4 | 1607 |
| 32k | n/a | n/a | n/a | 656.0 | 1609 |
| 64k | n/a | n/a | n/a | 886.5 | 1604 |
| 128k | n/a | n/a | n/a | 1129.0 | 1604 |

Decode energy per token, prose arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 1355.8 | 1607 |
| 8k | n/a | n/a | n/a | 1194.9 | 1609 |
| 16k | n/a | n/a | n/a | 1282.4 | 1611 |
| 32k | n/a | n/a | n/a | 1117.9 | 1610 |
| 64k | n/a | n/a | n/a | 1422.0 | 1575 |
| 128k | n/a | n/a | n/a | 1231.4 | 1607 |

## Summary rows

Prefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.

| Sushi |  | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw** | Prefill | 4,523 | 4,781 | 5,739 | 5,559 | 5,760 | 5,477 |
|  | Decode | 235.3 | 223.8 | 153.1 | 228.3 | 158.3 | 121.8 |
| **DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw (prose)** | Prefill | 2,938 | 3,103 | 3,597 | 3,787 | 3,872 | 3,815 |
|  | Decode | 80.8 | 97.3 | 77.7 | 87.0 | 76.7 | 94.9 |
