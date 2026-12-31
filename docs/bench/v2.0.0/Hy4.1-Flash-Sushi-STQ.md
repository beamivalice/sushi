# Hy4.1-Flash-Sushi-STQ bench (Sushi 2.0.0)

Commit `47c6e1d7`, binary SHA-256 `8f2aad984c89e627` (built 2026-12-31 10:20:52). Hardware: Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock `bench-v200-hy4-4bpw-r2`, 2026-12-31.

Server flags: defaults. Private SSD prefix cache, one model per server, no cooldown (a Mac Studio does not throttle).

GPU clock, sampled every 500 ms: median 1615 MHz, minimum 914 MHz over 276 busy samples; thermal pressure seen: Nominal, Moderate, Heavy.

Protocol: token ids on `/v1/completions`, greedy, `ignore_eos`, 256 decoded tokens a sample (128 on prose). The code arm is one fixed seeded TypeScript corpus; the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. Each arm runs in turn on the same server: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on. The server idled 0 s between the arms (die not read).

## Decode (tok/s)

| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure | Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode | Prose MHz | Prose pressure | Prose / code |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| 4k | 121.6 | 123.8 | 123.9 | 123.8 | dfly2 | 1620 | Nominal | 69.7 | 74.0 | 72.9 | 72.9 | dfly2 | 1618 | Nominal | 0.59 |
| 8k | 103.2 | 121.2 | 121.5 | 121.2 | dfly2 | 1618 | Nominal | 91.3 | 97.0 | 96.7 | 96.7 | dfly2 | 1617 | Nominal | 0.80 |
| 16k | 121.1 | 123.4 | 117.7 | 121.1 | dfly2 | 1620 | Nominal | 73.5 | 79.4 | 80.4 | 79.4 | dfly2 | 1614 | Heavy | 0.66 |
| 32k | 102.2 | 107.3 | 106.8 | 106.8 | dfly2 | 1620 | Nominal | 81.7 | 85.3 | 86.5 | 85.3 | dfly2 | 1607 | Heavy | 0.80 |
| 64k | 106.5 | 109.3 | 109.5 | 109.3 | dfly2 | 1620 | Nominal | 65.5 | 67.8 | 70.5 | 67.8 | dfly2 | 1607 | Heavy | 0.62 |
| 128k | 101.9 | 103.1 | 102.3 | 102.3 | dfly2 | 1620 | Nominal | 65.3 | 65.5 | 68.4 | 65.5 | dfly2 | 1620 | Heavy | 0.64 |

## Prefill by window, code (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 2,857 | 5 | 1.47 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 2,965 | 3 | 1.45 | 1618 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 3,009 | 4 | 2.76 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 2,944 | 7 | 2.82 | 1620 | Nominal | n/a | n/a | n/a | 43.7 | 1619 |
| 24,577 to 32,768 | 24,577 | 8,191 | 3,032 | 6 | 2.75 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 2,941 | 11 | 2.83 | 1620 | Nominal | n/a | n/a | n/a | 44.5 | 1619 |
| 40,961 to 49,152 | 40,961 | 8,191 | 2,938 | 11 | 2.82 | 1620 | Nominal | n/a | n/a | n/a | 44.9 | 1620 |
| 49,153 to 57,344 | 49,153 | 8,191 | 2,904 | 13 | 2.86 | 1620 | Nominal | n/a | n/a | n/a | 45.5 | 1619 |
| 57,313 to 65,536 | 57,313 | 8,223 | 2,816 | 299 | 3.25 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 2,781 | 17 | 3.00 | 1620 | Nominal | n/a | n/a | n/a | 47.5 | 1619 |
| 73,729 to 81,920 | 73,729 | 8,191 | 2,847 | 18 | 2.92 | 1620 | Nominal | n/a | n/a | n/a | 47.2 | 1620 |
| 81,921 to 90,112 | 81,921 | 8,191 | 2,772 | 19 | 3.00 | 1620 | Nominal | n/a | n/a | n/a | 47.8 | 1613 |
| 90,081 to 98,304 | 90,081 | 8,223 | 2,709 | 447 | 3.51 | 1620 | Nominal | n/a | n/a | n/a | 49.1 | 1524 |
| 98,273 to 106,496 | 98,273 | 8,223 | 2,694 | 479 | 3.56 | 1620 | Nominal | n/a | n/a | n/a | 49.6 | 1528 |
| 106,497 to 114,688 | 106,497 | 8,191 | 2,690 | 25 | 3.10 | 1620 | Nominal | n/a | n/a | n/a | 50.0 | 1620 |
| 114,657 to 122,880 | 114,657 | 8,223 | 2,607 | 567 | 3.75 | 1620 | Nominal | n/a | n/a | n/a | 51.7 | 1548 |
| 122,849 to 131,072 | 122,849 | 8,223 | 2,561 | 560 | 3.81 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Prefill by window, prose (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 2,379 | 7 | 1.75 | 1618 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 2,622 | 5 | 1.60 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 2,718 | 3 | 3.06 | 1589 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 2,559 | 3 | 3.24 | 1532 | Heavy | n/a | n/a | n/a | 35.6 | 1495 |
| 24,545 to 32,768 | 24,545 | 8,223 | 2,581 | 194 | 3.41 | 1575 | Heavy | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 2,593 | 7 | 3.20 | 1570 | Heavy | n/a | n/a | n/a | 39.8 | 1550 |
| 40,961 to 49,152 | 40,961 | 8,191 | 2,614 | 8 | 3.17 | 1543 | Heavy | n/a | n/a | n/a | 40.1 | 1471 |
| 49,153 to 57,344 | 49,153 | 8,191 | 2,554 | 10 | 3.24 | 1520 | Heavy | n/a | n/a | n/a | 39.4 | 1503 |
| 57,345 to 65,536 | 57,345 | 8,191 | 2,403 | 12 | 3.46 | 1525 | Heavy | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 2,487 | 14 | 3.34 | 1538 | Heavy | n/a | n/a | n/a | 41.9 | 1539 |
| 73,729 to 81,920 | 73,729 | 8,191 | 2,533 | 15 | 3.27 | 1555 | Heavy | n/a | n/a | n/a | 42.3 | 1497 |
| 81,921 to 90,112 | 81,921 | 8,191 | 2,255 | 19 | 3.68 | 1397 | Heavy | n/a | n/a | n/a | 34.2 | 1404 |
| 90,113 to 98,304 | 90,113 | 8,191 | 2,227 | 19 | 3.73 | 1372 | Heavy | n/a | n/a | n/a | 34.5 | 1385 |
| 98,305 to 106,496 | 98,305 | 8,191 | 2,186 | 22 | 3.80 | 1371 | Heavy | n/a | n/a | n/a | 33.6 | 1385 |
| 106,497 to 114,688 | 106,497 | 8,191 | 2,318 | 23 | 3.59 | 1512 | Heavy | n/a | n/a | n/a | 41.6 | 1472 |
| 114,689 to 122,880 | 114,689 | 8,191 | 2,257 | 24 | 3.68 | 1472 | Heavy | n/a | n/a | n/a | 38.3 | 1467 |
| 122,881 to 131,072 | 122,881 | 8,191 | 2,362 | 35 | 3.54 | 1569 | Heavy | n/a | n/a | n/a | n/a | n/a |

## Decode energy per token

Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat (its restore and short prefill included), beside its mean GPU MHz. GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.
CPU energy unavailable: the server is another process; --model loads it in this one.

Decode energy per token, code arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 707.9 | 1613 |
| 8k | n/a | n/a | n/a | 733.9 | 1600 |
| 16k | n/a | n/a | n/a | 714.9 | 1598 |
| 32k | n/a | n/a | n/a | 840.0 | 1615 |
| 64k | n/a | n/a | n/a | 824.8 | 1580 |
| 128k | n/a | n/a | n/a | 899.3 | 1586 |

Decode energy per token, prose arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 1237.5 | 1619 |
| 8k | n/a | n/a | n/a | 957.5 | 1617 |
| 16k | n/a | n/a | n/a | 1156.0 | 1619 |
| 32k | n/a | n/a | n/a | 1082.8 | 1618 |
| 64k | n/a | n/a | n/a | 1279.5 | 1608 |
| 128k | n/a | n/a | n/a | 1341.1 | 1571 |

## Summary rows

Prefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.

| Sushi |  | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **Hy4.1-Flash-Sushi-STQ** | Prefill | 2,857 | 2,965 | 3,009 | 3,032 | 2,816 | 2,561 |
|  | Decode | 123.8 | 121.2 | 121.1 | 106.8 | 109.3 | 102.3 |
| **Hy4.1-Flash-Sushi-STQ (prose)** | Prefill | 2,379 | 2,622 | 2,718 | 2,581 | 2,403 | 2,362 |
|  | Decode | 72.9 | 96.7 | 79.4 | 85.3 | 67.8 | 65.5 |
