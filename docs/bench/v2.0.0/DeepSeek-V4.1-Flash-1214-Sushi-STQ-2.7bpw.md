# DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw bench (Sushi 2.0.0)

Commit `90f5b2e6`, binary SHA-256 `44ee188dd4333aaa` (built 2026-12-31 09:24:43). Hardware: Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock `bench-v200-dsv41`, 2026-12-31.

Server flags: --no-loop. Private SSD prefix cache, one model per server, no cooldown (a Mac Studio does not throttle).

GPU clock, sampled every 500 ms: median 1620 MHz, minimum 1203 MHz over 220 busy samples; thermal pressure seen: Nominal.

Protocol: token ids on `/v1/completions`, greedy, `ignore_eos`, 256 decoded tokens a sample (128 on prose). The code arm is one fixed seeded TypeScript corpus; the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. Each arm runs in turn on the same server: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on. The server idled 0 s between the arms (die not read).

## Decode (tok/s)

| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure | Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode | Prose MHz | Prose pressure | Prose / code |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| 4k | 201.9 | 206.9 | 204.5 | 204.5 | dspark | 1619 | Nominal | 73.7 | 73.9 | 73.9 | 73.9 | dspark | 1620 | Nominal | 0.36 |
| 8k | 188.4 | 188.2 | 188.4 | 188.4 | dspark | 1619 | Nominal | 86.4 | 86.6 | 86.9 | 86.6 | dspark | 1617 | Nominal | 0.46 |
| 16k | 148.8 | 149.1 | 149.5 | 149.1 | dspark | 1620 | Nominal | 65.9 | 66.1 | 66.6 | 66.1 | dspark | 1620 | Nominal | 0.44 |
| 32k | 196.0 | 196.7 | 196.7 | 196.7 | dspark | 1619 | Nominal | 73.5 | 74.2 | 74.6 | 74.2 | dspark | 1620 | Nominal | 0.38 |
| 64k | 140.2 | 140.5 | 142.3 | 140.5 | dspark | 1620 | Nominal | 68.8 | 69.3 | 70.2 | 69.3 | dspark | 1620 | Nominal | 0.49 |
| 128k | 103.2 | 103.5 | 103.3 | 103.3 | dspark | 1620 | Nominal | 65.1 | 64.7 | 67.2 | 65.1 | dspark | 1620 | Nominal | 0.63 |

## Prefill by window, code (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 3,852 | 2 | 1.10 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 4,207 | 8 | 1.03 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 5,005 | 8 | 1.67 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 5,004 | 5 | 1.67 | 1599 | Nominal | n/a | n/a | n/a | 29.5 | 1612 |
| 24,577 to 32,768 | 24,577 | 8,191 | 4,992 | 5 | 1.69 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 4,790 | 6 | 1.75 | 1620 | Nominal | n/a | n/a | n/a | 31.4 | 1620 |
| 40,961 to 49,152 | 40,961 | 8,191 | 4,955 | 8 | 1.69 | 1620 | Nominal | n/a | n/a | n/a | 30.1 | 1594 |
| 49,153 to 57,344 | 49,153 | 8,191 | 4,795 | 11 | 1.75 | 1620 | Nominal | n/a | n/a | n/a | 30.6 | 1592 |
| 57,345 to 65,536 | 57,345 | 8,191 | 5,037 | 8 | 1.68 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 4,737 | 14 | 1.78 | 1620 | Nominal | n/a | n/a | n/a | 32.2 | 1617 |
| 73,697 to 81,920 | 73,697 | 8,223 | 4,958 | 12 | 1.70 | 1616 | Nominal | n/a | n/a | n/a | 30.9 | 1590 |
| 81,921 to 90,112 | 81,921 | 8,191 | 4,924 | 13 | 1.70 | 1620 | Nominal | n/a | n/a | n/a | 31.5 | 1618 |
| 90,113 to 98,304 | 90,113 | 8,191 | 4,908 | 10 | 1.71 | 1618 | Nominal | n/a | n/a | n/a | 31.3 | 1591 |
| 98,305 to 106,496 | 98,305 | 8,191 | 4,804 | 11 | 1.75 | 1620 | Nominal | n/a | n/a | n/a | 32.0 | 1619 |
| 106,497 to 114,688 | 106,497 | 8,191 | 4,739 | 10 | 1.77 | 1620 | Nominal | n/a | n/a | n/a | 32.3 | 1618 |
| 114,657 to 122,880 | 114,657 | 8,223 | 4,778 | 11 | 1.76 | 1620 | Nominal | n/a | n/a | n/a | 32.3 | 1615 |
| 122,881 to 131,072 | 122,881 | 8,191 | 4,718 | 13 | 1.80 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Prefill by window, prose (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 2,871 | 0 | 1.45 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 3,018 | 5 | 1.41 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,320 to 16,384 | 8,320 | 8,064 | 3,465 | 6 | 2.36 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 3,548 | 7 | 2.35 | 1594 | Nominal | n/a | n/a | n/a | 30.4 | 1519 |
| 24,545 to 32,768 | 24,545 | 8,223 | 3,563 | 8 | 2.35 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 3,559 | 7 | 2.34 | 1569 | Nominal | n/a | n/a | n/a | 31.8 | 1572 |
| 40,929 to 49,152 | 40,929 | 8,223 | 3,613 | 7 | 2.31 | 1620 | Nominal | n/a | n/a | n/a | 30.9 | 1550 |
| 49,153 to 57,344 | 49,153 | 8,191 | 3,652 | 8 | 2.28 | 1620 | Nominal | n/a | n/a | n/a | 30.5 | 1542 |
| 57,345 to 65,536 | 57,345 | 8,191 | 3,601 | 10 | 2.33 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 3,649 | 11 | 2.30 | 1602 | Nominal | n/a | n/a | n/a | 32.6 | 1588 |
| 73,729 to 81,920 | 73,729 | 8,191 | 3,617 | 10 | 2.31 | 1531 | Nominal | n/a | n/a | n/a | 31.4 | 1549 |
| 81,921 to 90,112 | 81,921 | 8,191 | 3,642 | 11 | 2.29 | 1507 | Nominal | n/a | n/a | n/a | 31.3 | 1537 |
| 90,113 to 98,304 | 90,113 | 8,191 | 3,520 | 14 | 2.38 | 1620 | Nominal | n/a | n/a | n/a | 32.1 | 1537 |
| 98,305 to 106,496 | 98,305 | 8,191 | 3,477 | 7 | 2.39 | 1620 | Nominal | n/a | n/a | n/a | 33.4 | 1587 |
| 106,497 to 114,688 | 106,497 | 8,191 | 3,471 | 11 | 2.41 | 1620 | Nominal | n/a | n/a | n/a | 33.4 | 1566 |
| 114,689 to 122,880 | 114,689 | 8,191 | 3,442 | 9 | 2.42 | 1608 | Nominal | n/a | n/a | n/a | 34.0 | 1599 |
| 122,881 to 131,072 | 122,881 | 8,191 | 3,445 | 8 | 2.43 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Decode energy per token

Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat (its restore and short prefill included), beside its mean GPU MHz. GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.
CPU energy unavailable: the server is another process; --model loads it in this one.

Decode energy per token, code arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 681.4 | 1620 |
| 8k | n/a | n/a | n/a | 761.1 | 1616 |
| 16k | n/a | n/a | n/a | 899.4 | 1617 |
| 32k | n/a | n/a | n/a | 738.6 | 1620 |
| 64k | n/a | n/a | n/a | 941.1 | 1607 |
| 128k | n/a | n/a | n/a | 1281.0 | 1620 |

Decode energy per token, prose arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 1483.2 | 1620 |
| 8k | n/a | n/a | n/a | 1304.0 | 1608 |
| 16k | n/a | n/a | n/a | 1658.2 | 1620 |
| 32k | n/a | n/a | n/a | 1458.7 | 1620 |
| 64k | n/a | n/a | n/a | 1605.7 | 1620 |
| 128k | n/a | n/a | n/a | 1659.3 | 1620 |

## Summary rows

Prefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.

| Sushi |  | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw** | Prefill | 3,852 | 4,207 | 5,005 | 4,992 | 5,037 | 4,718 |
|  | Decode | 204.5 | 188.4 | 149.1 | 196.7 | 140.5 | 103.3 |
| **DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw (prose)** | Prefill | 2,871 | 3,018 | 3,465 | 3,563 | 3,601 | 3,445 |
|  | Decode | 73.9 | 86.6 | 66.1 | 74.2 | 69.3 | 65.1 |
