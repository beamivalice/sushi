# Hy4-Flash-Sushi-STQ-4bpw bench (Sushi 1.10.0)

Commit `462ee6e1`, binary SHA-256 `fb16ade6316df40e` (built 2026-12-16 20:17:13). Hardware: Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock `bench-20261216-204825`, 2026-12-16.

Server flags: defaults. Private SSD prefix cache, one model per server, no cooldown (a Mac Studio does not throttle).

GPU clock, sampled every 500 ms: median 1620 MHz, minimum 926 MHz over 327 busy samples; thermal pressure seen: Nominal, Moderate.

Protocol: token ids on `/v1/completions`, greedy, `ignore_eos`, 256 decoded tokens a sample (128 on prose). The code arm is one fixed seeded TypeScript corpus; the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. Each arm runs in turn on the same server: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on. The server idled 0 s between the arms (die not read).

## Decode (tok/s)

| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure | Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode | Prose MHz | Prose pressure | Prose / code |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| 4k | 153.8 | 162.9 | 162.2 | 162.2 | dfly2 | 1618 | Nominal | 66.1 | 69.2 | 69.0 | 69.0 | dfly2 | 1620 | Moderate | 0.43 |
| 8k | 158.8 | 164.5 | 158.6 | 158.8 | dfly2 | 1617 | Nominal | 90.1 | 93.2 | 95.5 | 93.2 | dfly2 | 1618 | Moderate | 0.59 |
| 16k | 130.1 | 135.2 | 134.9 | 134.9 | dfly2 | 1620 | Nominal | 68.4 | 66.8 | 66.4 | 66.8 | dfly2 | 1618 | Moderate | 0.50 |
| 32k | 113.4 | 116.5 | 116.5 | 116.5 | dfly2 | 1619 | Nominal | 67.0 | 66.9 | 67.0 | 67.0 | dfly2 | 1620 | Moderate | 0.58 |
| 64k | 125.0 | 129.3 | 134.2 | 129.3 | dfly2 | 1620 | Nominal | 64.2 | 64.6 | 64.7 | 64.6 | dfly2 | 1619 | Moderate | 0.50 |
| 128k | 80.5 | 82.5 | 83.1 | 82.5 | dfly2 | 1620 | Nominal | 60.9 | 61.0 | 63.0 | 61.0 | dfly2 | 1620 | Moderate | 0.74 |

## Prefill by window, code (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 2,208 | 7 | 1.90 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 2,165 | 7 | 1.95 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 2,200 | 9 | 3.79 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 2,194 | 10 | 3.78 | 1620 | Nominal | n/a | n/a | n/a | 62.4 | 1619 |
| 24,577 to 32,768 | 24,577 | 8,191 | 2,186 | 8 | 3.80 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 2,131 | 18 | 3.90 | 1620 | Nominal | n/a | n/a | n/a | 61.6 | 1619 |
| 40,929 to 49,152 | 40,929 | 8,223 | 2,135 | 274 | 4.15 | 1620 | Nominal | n/a | n/a | n/a | 64.4 | 1598 |
| 49,153 to 57,344 | 49,153 | 8,191 | 2,119 | 19 | 3.91 | 1620 | Nominal | n/a | n/a | n/a | 65.3 | 1620 |
| 57,313 to 65,536 | 57,313 | 8,223 | 2,091 | 353 | 4.31 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 2,055 | 30 | 4.06 | 1620 | Nominal | n/a | n/a | n/a | 66.8 | 1608 |
| 73,729 to 81,920 | 73,729 | 8,191 | 2,095 | 31 | 3.97 | 1620 | Nominal | n/a | n/a | n/a | 66.7 | 1620 |
| 81,889 to 90,112 | 81,889 | 8,223 | 2,026 | 460 | 4.55 | 1620 | Nominal | n/a | n/a | n/a | 68.2 | 1550 |
| 90,081 to 98,304 | 90,081 | 8,223 | 2,013 | 501 | 4.62 | 1620 | Nominal | n/a | n/a | n/a | 68.6 | 1587 |
| 98,273 to 106,496 | 98,273 | 8,223 | 2,000 | 515 | 4.65 | 1620 | Nominal | n/a | n/a | n/a | 68.7 | 1593 |
| 106,497 to 114,688 | 106,497 | 8,191 | 2,014 | 41 | 4.14 | 1620 | Nominal | n/a | n/a | n/a | 69.0 | 1607 |
| 114,657 to 122,880 | 114,657 | 8,223 | 1,961 | 636 | 4.86 | 1620 | Nominal | n/a | n/a | n/a | 70.6 | 1557 |
| 122,849 to 131,072 | 122,849 | 8,223 | 1,939 | 653 | 4.93 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Prefill by window, prose (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 1,917 | 0 | 2.16 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 1,933 | 4 | 2.17 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 2,063 | 8 | 4.02 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 2,047 | 8 | 4.04 | 1620 | Moderate | n/a | n/a | n/a | 63.6 | 1617 |
| 24,545 to 32,768 | 24,545 | 8,223 | 2,039 | 185 | 4.24 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 2,007 | 20 | 4.14 | 1620 | Moderate | n/a | n/a | n/a | 64.7 | 1606 |
| 40,961 to 49,152 | 40,961 | 8,191 | 2,047 | 21 | 4.05 | 1620 | Moderate | n/a | n/a | n/a | 64.1 | 1597 |
| 49,153 to 57,344 | 49,153 | 8,191 | 2,014 | 21 | 4.11 | 1620 | Moderate | n/a | n/a | n/a | 65.6 | 1617 |
| 57,345 to 65,536 | 57,345 | 8,191 | 2,014 | 26 | 4.12 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 1,969 | 31 | 4.24 | 1620 | Moderate | n/a | n/a | n/a | 66.6 | 1602 |
| 73,697 to 81,920 | 73,697 | 8,223 | 1,956 | 396 | 4.63 | 1620 | Moderate | n/a | n/a | n/a | 67.0 | 1589 |
| 81,889 to 90,112 | 81,889 | 8,223 | 1,952 | 460 | 4.70 | 1620 | Moderate | n/a | n/a | n/a | 67.7 | 1572 |
| 90,113 to 98,304 | 90,113 | 8,191 | 1,949 | 35 | 4.27 | 1620 | Moderate | n/a | n/a | n/a | 68.5 | 1618 |
| 98,305 to 106,496 | 98,305 | 8,191 | 1,931 | 37 | 4.31 | 1620 | Moderate | n/a | n/a | n/a | 68.7 | 1596 |
| 106,497 to 114,688 | 106,497 | 8,191 | 1,931 | 41 | 4.31 | 1620 | Moderate | n/a | n/a | n/a | 69.3 | 1616 |
| 114,689 to 122,880 | 114,689 | 8,191 | 1,904 | 46 | 4.38 | 1620 | Moderate | n/a | n/a | n/a | 70.4 | 1602 |
| 122,881 to 131,072 | 122,881 | 8,191 | 1,895 | 52 | 4.41 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |

## Decode energy per token

Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat (its restore and short prefill included), beside its mean GPU MHz. GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.
CPU energy unavailable: the server is another process; --model loads it in this one.

Decode energy per token, code arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 714.9 | 1619 |
| 8k | n/a | n/a | n/a | 698.5 | 1618 |
| 16k | n/a | n/a | n/a | 807.9 | 1612 |
| 32k | n/a | n/a | n/a | 900.8 | 1618 |
| 64k | n/a | n/a | n/a | 800.2 | 1576 |
| 128k | n/a | n/a | n/a | 1158.9 | 1573 |

Decode energy per token, prose arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 1239.9 | 1612 |
| 8k | n/a | n/a | n/a | 1024.6 | 1611 |
| 16k | n/a | n/a | n/a | 1246.6 | 1590 |
| 32k | n/a | n/a | n/a | 1284.0 | 1587 |
| 64k | n/a | n/a | n/a | 1317.2 | 1587 |
| 128k | n/a | n/a | n/a | 1361.9 | 1547 |

## Summary rows

Prefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.

| Sushi |  | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **Hy4-Flash-Sushi-STQ-4bpw** | Prefill | 2,208 | 2,165 | 2,200 | 2,186 | 2,091 | 1,939 |
|  | Decode | 162.2 | 158.8 | 134.9 | 116.5 | 129.3 | 82.5 |
| **Hy4-Flash-Sushi-STQ-4bpw (prose)** | Prefill | 1,917 | 1,933 | 2,063 | 2,039 | 2,014 | 1,895 |
|  | Decode | 69.0 | 93.2 | 66.8 | 67.0 | 64.6 | 61.0 |
