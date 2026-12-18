# Qwen3.8-Flash-Next-Sushi-STQ-4bpw bench (Sushi 1.11.0)

Commit `82b43b5b`, binary SHA-256 `cec498b57f18f059` (built 2026-12-18 15:12:37). Hardware: Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock `bench-20261218-151302`, 2026-12-18.

Server flags: defaults. Private SSD prefix cache, one model per server, no cooldown (a Mac Studio does not throttle).

GPU clock, sampled every 500 ms: median 1614 MHz, minimum 944 MHz over 198 busy samples; thermal pressure seen: Nominal.

Protocol: token ids on `/v1/completions`, greedy, `ignore_eos`, 512 decoded tokens a sample (128 on prose). The code arm is one fixed seeded TypeScript corpus; the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. Each arm runs in turn on the same server: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on. The server idled 0 s between the arms (die not read).

## Decode (tok/s)

| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure | Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode | Prose MHz | Prose pressure | Prose / code |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| 4k | 318.2 | 335.0 | 334.9 | 334.9 | mtp | 1586 | Nominal | 101.1 | 110.0 | 108.7 | 108.7 | mtp | 1619 | Nominal | 0.32 |
| 8k | 296.3 | 274.2 | 298.9 | 296.3 | mtp | 1615 | Nominal | 152.1 | 153.8 | 153.8 | 153.8 | mtp | 1593 | Nominal | 0.52 |
| 16k | 233.8 | 240.5 | 241.1 | 240.5 | mtp | 1616 | Nominal | 126.5 | 137.1 | 121.5 | 126.5 | mtp | 1616 | Nominal | 0.53 |
| 32k | 312.2 | 279.1 | 284.0 | 284.0 | mtp | 1615 | Nominal | 135.9 | 129.5 | 139.9 | 135.9 | mtp | 1574 | Nominal | 0.48 |
| 64k | 289.0 | 288.3 | 287.8 | 288.3 | mtp | 1615 | Nominal | 133.3 | 143.2 | 141.0 | 141.0 | mtp | 1550 | Nominal | 0.49 |
| 128k | 243.4 | 251.4 | 255.3 | 251.4 | mtp | 1618 | Nominal | 149.0 | 148.1 | 151.1 | 149.0 | mtp | 1610 | Nominal | 0.59 |

## Prefill by window, code (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 5,532 | 0 | 0.82 | 1592 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 4,995 | 38 | 0.93 | 1615 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 5,065 | 50 | 1.74 | 1616 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 4,877 | 60 | 1.82 | 1581 | Nominal | n/a | n/a | n/a | 26.3 | 1576 |
| 24,545 to 32,768 | 24,545 | 8,223 | 5,078 | 70 | 1.76 | 1617 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 4,550 | 77 | 1.98 | 1602 | Nominal | n/a | n/a | n/a | 26.7 | 1599 |
| 40,929 to 49,152 | 40,929 | 8,223 | 5,055 | 75 | 1.78 | 1615 | Nominal | n/a | n/a | n/a | 27.0 | 1617 |
| 49,121 to 57,344 | 49,121 | 8,223 | 5,001 | 107 | 1.83 | 1617 | Nominal | n/a | n/a | n/a | 26.9 | 1578 |
| 57,313 to 65,536 | 57,313 | 8,223 | 4,959 | 113 | 1.86 | 1615 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 3,802 | 122 | 2.41 | 1595 | Nominal | n/a | n/a | n/a | 29.2 | 1579 |
| 73,697 to 81,920 | 73,697 | 8,223 | 4,344 | 132 | 2.12 | 1619 | Nominal | n/a | n/a | n/a | 29.1 | 1582 |
| 81,889 to 90,112 | 81,889 | 8,223 | 4,317 | 141 | 2.14 | 1619 | Nominal | n/a | n/a | n/a | 29.2 | 1580 |
| 90,081 to 98,304 | 90,081 | 8,223 | 4,284 | 150 | 2.16 | 1611 | Nominal | n/a | n/a | n/a | 29.4 | 1581 |
| 98,273 to 106,496 | 98,273 | 8,223 | 4,289 | 145 | 2.16 | 1611 | Nominal | n/a | n/a | n/a | 29.6 | 1615 |
| 106,465 to 114,688 | 106,465 | 8,223 | 3,453 | 151 | 2.69 | 1604 | Nominal | n/a | n/a | n/a | 29.7 | 1600 |
| 114,657 to 122,880 | 114,657 | 8,223 | 4,162 | 193 | 2.27 | 1608 | Nominal | n/a | n/a | n/a | 29.6 | 1562 |
| 122,849 to 131,072 | 122,849 | 8,223 | 4,183 | 177 | 2.25 | 1618 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Prefill by window, prose (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 5,382 | 0 | 0.82 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 5,011 | 19 | 0.90 | 1593 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 5,151 | 48 | 1.71 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 4,762 | 65 | 1.88 | 1608 | Nominal | n/a | n/a | n/a | 26.7 | 1586 |
| 24,545 to 32,768 | 24,545 | 8,223 | 5,032 | 69 | 1.78 | 1618 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 5,001 | 77 | 1.80 | 1609 | Nominal | n/a | n/a | n/a | 26.7 | 1588 |
| 40,929 to 49,152 | 40,929 | 8,223 | 5,007 | 88 | 1.81 | 1618 | Nominal | n/a | n/a | n/a | 26.9 | 1585 |
| 49,121 to 57,344 | 49,121 | 8,223 | 4,905 | 95 | 1.86 | 1486 | Nominal | n/a | n/a | n/a | 26.9 | 1542 |
| 57,313 to 65,536 | 57,313 | 8,223 | 4,980 | 95 | 1.84 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 3,807 | 105 | 2.39 | 1607 | Nominal | n/a | n/a | n/a | 29.2 | 1601 |
| 73,697 to 81,920 | 73,697 | 8,223 | 4,382 | 113 | 2.08 | 1619 | Nominal | n/a | n/a | n/a | 29.4 | 1616 |
| 81,889 to 90,112 | 81,889 | 8,223 | 4,342 | 130 | 2.12 | 1616 | Nominal | n/a | n/a | n/a | 29.2 | 1527 |
| 90,081 to 98,304 | 90,081 | 8,223 | 4,301 | 137 | 2.17 | 1619 | Nominal | n/a | n/a | n/a | 29.3 | 1575 |
| 98,273 to 106,496 | 98,273 | 8,223 | 4,235 | 156 | 2.20 | 1617 | Nominal | n/a | n/a | n/a | 29.4 | 1576 |
| 106,465 to 114,688 | 106,465 | 8,223 | 4,293 | 165 | 2.19 | 1617 | Nominal | n/a | n/a | n/a | 29.5 | 1575 |
| 114,657 to 122,880 | 114,657 | 8,223 | 4,217 | 176 | 2.23 | 1619 | Nominal | n/a | n/a | n/a | 29.6 | 1573 |
| 122,849 to 131,072 | 122,849 | 8,223 | 4,059 | 186 | 2.32 | 1618 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Decode energy per token

Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat (its restore and short prefill included), beside its mean GPU MHz. GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.
CPU energy unavailable: the server is another process; --model loads it in this one.

Decode energy per token, code arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 234.7 | 1590 |
| 8k | n/a | n/a | n/a | 303.4 | 1593 |
| 16k | n/a | n/a | n/a | 354.1 | 1595 |
| 32k | n/a | n/a | n/a | 312.3 | 1581 |
| 64k | n/a | n/a | n/a | 307.7 | 1548 |
| 128k | n/a | n/a | n/a | 350.4 | 1554 |

Decode energy per token, prose arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 623.3 | 1591 |
| 8k | n/a | n/a | n/a | 496.6 | 1597 |
| 16k | n/a | n/a | n/a | 656.8 | 1594 |
| 32k | n/a | n/a | n/a | 527.6 | 1540 |
| 64k | n/a | n/a | n/a | 536.9 | 1522 |
| 128k | n/a | n/a | n/a | 554.1 | 1569 |

## Summary rows

Prefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.

| Sushi |  | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.8-Flash-Next-Sushi-STQ-4bpw** | Prefill | 5,532 | 4,995 | 5,065 | 5,078 | 4,959 | 4,183 |
|  | Decode | 334.9 | 296.3 | 240.5 | 284.0 | 288.3 | 251.4 |
| **Qwen3.8-Flash-Next-Sushi-STQ-4bpw (prose)** | Prefill | 5,382 | 5,011 | 5,151 | 5,032 | 4,980 | 4,059 |
|  | Decode | 108.7 | 153.8 | 126.5 | 135.9 | 141.0 | 149.0 |
