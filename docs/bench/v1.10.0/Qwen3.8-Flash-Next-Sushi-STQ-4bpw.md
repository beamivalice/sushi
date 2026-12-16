# Qwen3.8-Flash-Next-Sushi-STQ-4bpw bench (Sushi 1.10.0)

Commit `462ee6e1`, binary SHA-256 `fb16ade6316df40e` (built 2026-12-16 20:17:13). Hardware: Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock `bench-20261216-201749`, 2026-12-16.

Server flags: defaults. Private SSD prefix cache, one model per server, no cooldown (a Mac Studio does not throttle).

GPU clock, sampled every 500 ms: median 1620 MHz, minimum 1292 MHz over 204 busy samples; thermal pressure seen: Nominal.

Protocol: token ids on `/v1/completions`, greedy, `ignore_eos`, 512 decoded tokens a sample (128 on prose). The code arm is one fixed seeded TypeScript corpus; the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. Each arm runs in turn on the same server: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on. The server idled 0 s between the arms (die not read).

## Decode (tok/s)

| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure | Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode | Prose MHz | Prose pressure | Prose / code |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| 4k | 296.7 | 309.3 | 306.9 | 306.9 | mtp | 1619 | Nominal | 105.2 | 113.0 | 111.7 | 111.7 | mtp | 1567 | Nominal | 0.36 |
| 8k | 249.6 | 256.2 | 258.3 | 256.2 | mtp | 1620 | Nominal | 126.3 | 134.1 | 132.9 | 132.9 | mtp | 1618 | Nominal | 0.52 |
| 16k | 234.0 | 227.1 | 227.4 | 227.4 | mtp | 1620 | Nominal | 111.1 | 122.8 | 118.1 | 118.1 | mtp | 1614 | Nominal | 0.52 |
| 32k | 262.5 | 273.9 | 265.9 | 265.9 | mtp | 1620 | Nominal | 137.6 | 137.8 | 126.5 | 137.6 | mtp | 1615 | Nominal | 0.52 |
| 64k | 283.3 | 283.2 | 271.5 | 283.2 | mtp | 1620 | Nominal | 129.2 | 132.9 | 140.0 | 132.9 | mtp | 1618 | Nominal | 0.47 |
| 128k | 219.7 | 236.2 | 238.1 | 236.2 | mtp | 1620 | Nominal | 133.0 | 142.9 | 130.2 | 133.0 | mtp | 1615 | Nominal | 0.56 |

## Prefill by window, code (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 3,607 | 0 | 1.22 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 4,618 | 0 | 1.00 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 4,420 | 0 | 1.95 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 4,231 | 0 | 2.05 | 1620 | Nominal | n/a | n/a | n/a | 27.6 | 1591 |
| 24,545 to 32,768 | 24,545 | 8,223 | 4,335 | 0 | 2.01 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 3,944 | 0 | 2.23 | 1620 | Nominal | n/a | n/a | n/a | 27.8 | 1568 |
| 40,929 to 49,152 | 40,929 | 8,223 | 4,239 | 0 | 2.05 | 1583 | Nominal | n/a | n/a | n/a | 28.1 | 1584 |
| 49,121 to 57,344 | 49,121 | 8,223 | 4,212 | 0 | 2.07 | 1620 | Nominal | n/a | n/a | n/a | 28.2 | 1587 |
| 57,313 to 65,536 | 57,313 | 8,223 | 4,213 | 0 | 2.09 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 3,657 | 0 | 2.50 | 1614 | Nominal | n/a | n/a | n/a | 28.7 | 1607 |
| 73,697 to 81,920 | 73,697 | 8,223 | 4,125 | 0 | 2.18 | 1620 | Nominal | n/a | n/a | n/a | 28.7 | 1560 |
| 81,889 to 90,112 | 81,889 | 8,223 | 4,118 | 0 | 2.16 | 1619 | Nominal | n/a | n/a | n/a | 28.9 | 1613 |
| 90,081 to 98,304 | 90,081 | 8,223 | 4,040 | 0 | 2.21 | 1620 | Nominal | n/a | n/a | n/a | 28.8 | 1583 |
| 98,273 to 106,496 | 98,273 | 8,223 | 3,992 | 0 | 2.24 | 1620 | Nominal | n/a | n/a | n/a | 28.7 | 1570 |
| 106,465 to 114,688 | 106,465 | 8,223 | 3,394 | 0 | 2.68 | 1602 | Nominal | n/a | n/a | n/a | 29.3 | 1596 |
| 114,657 to 122,880 | 114,657 | 8,223 | 3,982 | 0 | 2.26 | 1612 | Nominal | n/a | n/a | n/a | 29.2 | 1576 |
| 122,849 to 131,072 | 122,849 | 8,223 | 4,003 | 0 | 2.27 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Prefill by window, prose (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 4,608 | 0 | 0.96 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 4,307 | 0 | 1.14 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 4,403 | 0 | 2.02 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 4,226 | 0 | 2.06 | 1612 | Nominal | n/a | n/a | n/a | 27.8 | 1611 |
| 24,545 to 32,768 | 24,545 | 8,223 | 4,382 | 0 | 1.97 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 4,391 | 0 | 1.97 | 1620 | Nominal | n/a | n/a | n/a | 27.8 | 1618 |
| 40,929 to 49,152 | 40,929 | 8,223 | 4,280 | 0 | 2.03 | 1553 | Nominal | n/a | n/a | n/a | 28.1 | 1581 |
| 49,121 to 57,344 | 49,121 | 8,223 | 4,161 | 0 | 2.09 | 1578 | Nominal | n/a | n/a | n/a | 28.3 | 1573 |
| 57,313 to 65,536 | 57,313 | 8,223 | 4,149 | 0 | 2.11 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 3,613 | 0 | 2.49 | 1545 | Nominal | n/a | n/a | n/a | 28.4 | 1553 |
| 73,697 to 81,920 | 73,697 | 8,223 | 4,156 | 0 | 2.16 | 1619 | Nominal | n/a | n/a | n/a | 28.7 | 1612 |
| 81,889 to 90,112 | 81,889 | 8,223 | 4,016 | 0 | 2.20 | 1604 | Nominal | n/a | n/a | n/a | 28.6 | 1584 |
| 90,081 to 98,304 | 90,081 | 8,223 | 4,045 | 0 | 2.20 | 1619 | Nominal | n/a | n/a | n/a | 28.7 | 1560 |
| 98,273 to 106,496 | 98,273 | 8,223 | 4,043 | 0 | 2.22 | 1618 | Nominal | n/a | n/a | n/a | 28.7 | 1587 |
| 106,465 to 114,688 | 106,465 | 8,223 | 4,077 | 0 | 2.20 | 1600 | Nominal | n/a | n/a | n/a | 28.6 | 1587 |
| 114,657 to 122,880 | 114,657 | 8,223 | 4,037 | 0 | 2.25 | 1620 | Nominal | n/a | n/a | n/a | 28.7 | 1584 |
| 122,849 to 131,072 | 122,849 | 8,223 | 4,157 | 0 | 2.19 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Decode energy per token

Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat (its restore and short prefill included), beside its mean GPU MHz. GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.
CPU energy unavailable: the server is another process; --model loads it in this one.

Decode energy per token, code arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 300.7 | 1610 |
| 8k | n/a | n/a | n/a | 345.9 | 1607 |
| 16k | n/a | n/a | n/a | 377.5 | 1618 |
| 32k | n/a | n/a | n/a | 327.3 | 1601 |
| 64k | n/a | n/a | n/a | 326.0 | 1589 |
| 128k | n/a | n/a | n/a | 373.1 | 1587 |

Decode energy per token, prose arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 681.2 | 1583 |
| 8k | n/a | n/a | n/a | 633.0 | 1593 |
| 16k | n/a | n/a | n/a | 678.7 | 1590 |
| 32k | n/a | n/a | n/a | 597.7 | 1617 |
| 64k | n/a | n/a | n/a | 590.4 | 1582 |
| 128k | n/a | n/a | n/a | 603.4 | 1562 |

## Summary rows

Prefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.

| Sushi |  | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.8-Flash-Next-Sushi-STQ-4bpw** | Prefill | 3,607 | 4,618 | 4,420 | 4,335 | 4,213 | 4,003 |
|  | Decode | 306.9 | 256.2 | 227.4 | 265.9 | 283.2 | 236.2 |
| **Qwen3.8-Flash-Next-Sushi-STQ-4bpw (prose)** | Prefill | 4,608 | 4,307 | 4,403 | 4,382 | 4,149 | 4,157 |
|  | Decode | 111.7 | 132.9 | 118.1 | 137.6 | 132.9 | 133.0 |
