# Hy4.1-Flash-Sushi-STQ-2.25bpw bench (Sushi 2.0.0)

Commit `90f5b2e6`, binary SHA-256 `44ee188dd4333aaa` (built 2026-12-31 09:24:43). Hardware: Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock `bench-v200-hy4-225bpw`, 2026-12-31.

Server flags: defaults. Private SSD prefix cache, one model per server, no cooldown (a Mac Studio does not throttle).

GPU clock, sampled every 500 ms: median 1620 MHz, minimum 686 MHz over 267 busy samples; thermal pressure seen: Nominal, Moderate, Heavy.

Protocol: token ids on `/v1/completions`, greedy, `ignore_eos`, 256 decoded tokens a sample (128 on prose). The code arm is one fixed seeded TypeScript corpus; the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. Each arm runs in turn on the same server: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on. The server idled 0 s between the arms (die not read).

## Decode (tok/s)

| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure | Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode | Prose MHz | Prose pressure | Prose / code |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| 4k | 135.3 | 136.6 | 137.1 | 136.6 | dfly2 | 1620 | Nominal | 80.3 | 84.7 | 84.7 | 84.7 | dfly2 | 1605 | Nominal | 0.62 |
| 8k | 118.4 | 120.6 | 120.4 | 120.4 | dfly2 | 1620 | Nominal | 88.2 | 95.7 | 95.1 | 95.1 | dfly2 | 1614 | Nominal | 0.79 |
| 16k | 118.7 | 122.0 | 121.1 | 121.1 | dfly2 | 1620 | Nominal | 69.3 | 72.4 | 72.7 | 72.4 | dfly2 | 1617 | Nominal | 0.60 |
| 32k | 128.8 | 128.9 | 129.4 | 128.9 | dfly2 | 1620 | Nominal | 76.0 | 79.0 | 79.7 | 79.0 | dfly2 | 1619 | Nominal | 0.61 |
| 64k | 110.3 | 112.6 | 112.4 | 112.4 | dfly2 | 1620 | Nominal | 74.2 | 74.9 | 77.8 | 74.9 | dfly2 | 1619 | Heavy | 0.67 |
| 128k | 108.3 | 110.2 | 109.9 | 109.9 | dfly2 | 1620 | Nominal | 72.8 | 72.6 | 75.9 | 72.8 | dfly2 | 1611 | Heavy | 0.66 |

## Prefill by window, code (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 2,794 | 6 | 1.50 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 2,982 | 4 | 1.42 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 3,036 | 5 | 2.75 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 2,984 | 7 | 2.78 | 1620 | Nominal | n/a | n/a | n/a | 43.7 | 1612 |
| 24,577 to 32,768 | 24,577 | 8,191 | 3,007 | 7 | 2.77 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 2,939 | 8 | 2.83 | 1620 | Nominal | n/a | n/a | n/a | 45.0 | 1619 |
| 40,961 to 49,152 | 40,961 | 8,191 | 2,966 | 10 | 2.79 | 1620 | Nominal | n/a | n/a | n/a | 44.8 | 1619 |
| 49,153 to 57,344 | 49,153 | 8,191 | 2,924 | 13 | 2.84 | 1620 | Nominal | n/a | n/a | n/a | 45.4 | 1619 |
| 57,313 to 65,536 | 57,313 | 8,223 | 2,830 | 290 | 3.22 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 2,797 | 15 | 2.98 | 1620 | Nominal | n/a | n/a | n/a | 47.8 | 1619 |
| 73,729 to 81,920 | 73,729 | 8,191 | 2,810 | 15 | 2.96 | 1620 | Nominal | n/a | n/a | n/a | 45.2 | 1619 |
| 81,921 to 90,112 | 81,921 | 8,191 | 2,784 | 16 | 2.98 | 1620 | Nominal | n/a | n/a | n/a | 48.2 | 1620 |
| 90,113 to 98,304 | 90,113 | 8,191 | 2,781 | 20 | 2.99 | 1620 | Nominal | n/a | n/a | n/a | 48.2 | 1593 |
| 98,273 to 106,496 | 98,273 | 8,223 | 2,688 | 581 | 3.67 | 1620 | Nominal | n/a | n/a | n/a | 50.2 | 1514 |
| 106,497 to 114,688 | 106,497 | 8,191 | 2,696 | 20 | 3.09 | 1620 | Nominal | n/a | n/a | n/a | 49.7 | 1605 |
| 114,689 to 122,880 | 114,689 | 8,191 | 2,671 | 23 | 3.12 | 1620 | Nominal | n/a | n/a | n/a | 50.7 | 1618 |
| 122,849 to 131,072 | 122,849 | 8,223 | 2,579 | 579 | 3.80 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Prefill by window, prose (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 2,582 | 0 | 1.61 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 2,682 | 1 | 1.55 | 1610 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 2,733 | 5 | 3.04 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 2,721 | 8 | 3.05 | 1620 | Nominal | n/a | n/a | n/a | 44.8 | 1617 |
| 24,545 to 32,768 | 24,545 | 8,223 | 2,709 | 152 | 3.22 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 2,484 | 9 | 3.34 | 1467 | Heavy | n/a | n/a | n/a | 35.9 | 1481 |
| 40,961 to 49,152 | 40,961 | 8,191 | 2,609 | 12 | 3.18 | 1524 | Heavy | n/a | n/a | n/a | 39.9 | 1511 |
| 49,153 to 57,344 | 49,153 | 8,191 | 2,615 | 11 | 3.17 | 1545 | Heavy | n/a | n/a | n/a | 42.1 | 1493 |
| 57,345 to 65,536 | 57,345 | 8,191 | 2,627 | 13 | 3.17 | 1591 | Heavy | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 2,571 | 18 | 3.24 | 1615 | Heavy | n/a | n/a | n/a | 47.0 | 1604 |
| 73,729 to 81,920 | 73,729 | 8,191 | 2,531 | 20 | 3.28 | 1565 | Heavy | n/a | n/a | n/a | 44.1 | 1548 |
| 81,921 to 90,112 | 81,921 | 8,191 | 2,518 | 18 | 3.30 | 1563 | Heavy | n/a | n/a | n/a | 44.6 | 1528 |
| 90,081 to 98,304 | 90,081 | 8,223 | 2,479 | 405 | 3.75 | 1605 | Heavy | n/a | n/a | n/a | 48.1 | 1523 |
| 98,305 to 106,496 | 98,305 | 8,191 | 2,448 | 19 | 3.40 | 1545 | Heavy | n/a | n/a | n/a | 43.8 | 1551 |
| 106,497 to 114,688 | 106,497 | 8,191 | 2,429 | 23 | 3.42 | 1556 | Heavy | n/a | n/a | n/a | 45.8 | 1518 |
| 114,689 to 122,880 | 114,689 | 8,191 | 2,396 | 24 | 3.47 | 1538 | Heavy | n/a | n/a | n/a | 45.0 | 1554 |
| 122,881 to 131,072 | 122,881 | 8,191 | 2,376 | 30 | 3.52 | 1556 | Heavy | n/a | n/a | n/a | n/a | n/a |

## Decode energy per token

Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat (its restore and short prefill included), beside its mean GPU MHz. GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.
CPU energy unavailable: the server is another process; --model loads it in this one.

Decode energy per token, code arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 665.7 | 1605 |
| 8k | n/a | n/a | n/a | 761.8 | 1600 |
| 16k | n/a | n/a | n/a | 757.2 | 1584 |
| 32k | n/a | n/a | n/a | 723.3 | 1618 |
| 64k | n/a | n/a | n/a | 828.1 | 1570 |
| 128k | n/a | n/a | n/a | 856.4 | 1541 |

Decode energy per token, prose arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 1097.8 | 1595 |
| 8k | n/a | n/a | n/a | 995.9 | 1618 |
| 16k | n/a | n/a | n/a | 1272.3 | 1594 |
| 32k | n/a | n/a | n/a | 1185.6 | 1618 |
| 64k | n/a | n/a | n/a | 1213.4 | 1605 |
| 128k | n/a | n/a | n/a | 1245.2 | 1554 |

## Summary rows

Prefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.

| Sushi |  | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **Hy4.1-Flash-Sushi-STQ-2.25bpw** | Prefill | 2,794 | 2,982 | 3,036 | 3,007 | 2,830 | 2,579 |
|  | Decode | 136.6 | 120.4 | 121.1 | 128.9 | 112.4 | 109.9 |
| **Hy4.1-Flash-Sushi-STQ-2.25bpw (prose)** | Prefill | 2,582 | 2,682 | 2,733 | 2,709 | 2,627 | 2,376 |
|  | Decode | 84.7 | 95.1 | 72.4 | 79.0 | 74.9 | 72.8 |
