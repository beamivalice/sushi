# Qwen3.8-Flash-Next-Sushi-STQ-4bpw bench (Sushi 2.0.0)

Commit `90f5b2e6`, binary SHA-256 `44ee188dd4333aaa` (built 2026-12-31 09:24:43). Hardware: Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock `bench-v200-qwen38`, 2026-12-31.

Server flags: defaults. Private SSD prefix cache, one model per server, no cooldown (a Mac Studio does not throttle).

GPU clock, sampled every 500 ms: median 1620 MHz, minimum 1252 MHz over 207 busy samples; thermal pressure seen: Nominal.

Protocol: token ids on `/v1/completions`, greedy, `ignore_eos`, 512 decoded tokens a sample (128 on prose). The code arm is one fixed seeded TypeScript corpus; the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. Each arm runs in turn on the same server: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on. The server idled 0 s between the arms (die not read).

## Decode (tok/s)

| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure | Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode | Prose MHz | Prose pressure | Prose / code |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| 4k | 290.0 | 307.8 | 304.8 | 304.8 | mtp | 1620 | Nominal | 106.6 | 117.3 | 115.2 | 115.2 | mtp | 1620 | Nominal | 0.38 |
| 8k | 272.6 | 276.0 | 266.5 | 272.6 | mtp | 1620 | Nominal | 144.5 | 140.2 | 141.8 | 141.8 | mtp | 1617 | Nominal | 0.52 |
| 16k | 218.1 | 210.2 | 217.0 | 217.0 | mtp | 1620 | Nominal | 119.8 | 127.9 | 128.5 | 127.9 | mtp | 1620 | Nominal | 0.59 |
| 32k | 262.1 | 272.9 | 274.8 | 272.9 | mtp | 1620 | Nominal | 137.2 | 126.8 | 129.8 | 129.8 | mtp | 1615 | Nominal | 0.48 |
| 64k | 244.3 | 242.6 | 250.9 | 244.3 | mtp | 1620 | Nominal | 121.4 | 129.3 | 126.9 | 126.9 | mtp | 1601 | Nominal | 0.52 |
| 128k | 227.5 | 235.9 | 230.0 | 230.0 | mtp | 1620 | Nominal | 129.3 | 131.2 | 136.4 | 131.2 | mtp | 1532 | Nominal | 0.57 |

## Prefill by window, code (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 3,068 | 0 | 1.44 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 4,645 | 0 | 1.01 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 4,535 | 0 | 1.91 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 4,458 | 0 | 1.95 | 1618 | Nominal | n/a | n/a | n/a | 26.9 | 1616 |
| 24,545 to 32,768 | 24,545 | 8,223 | 4,496 | 0 | 1.93 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 4,222 | 0 | 2.08 | 1620 | Nominal | n/a | n/a | n/a | 27.5 | 1615 |
| 40,929 to 49,152 | 40,929 | 8,223 | 4,540 | 0 | 1.94 | 1619 | Nominal | n/a | n/a | n/a | 27.4 | 1615 |
| 49,121 to 57,344 | 49,121 | 8,223 | 4,447 | 0 | 1.98 | 1619 | Nominal | n/a | n/a | n/a | 27.4 | 1578 |
| 57,313 to 65,536 | 57,313 | 8,223 | 4,380 | 0 | 2.03 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 3,808 | 0 | 2.42 | 1619 | Nominal | n/a | n/a | n/a | 29.3 | 1614 |
| 73,697 to 81,920 | 73,697 | 8,223 | 4,211 | 0 | 2.18 | 1620 | Nominal | n/a | n/a | n/a | 28.6 | 1557 |
| 81,889 to 90,112 | 81,889 | 8,223 | 4,217 | 0 | 2.15 | 1620 | Nominal | n/a | n/a | n/a | 29.1 | 1619 |
| 90,081 to 98,304 | 90,081 | 8,223 | 4,268 | 0 | 2.13 | 1620 | Nominal | n/a | n/a | n/a | 28.5 | 1619 |
| 98,273 to 106,496 | 98,273 | 8,223 | 4,269 | 3 | 2.16 | 1620 | Nominal | n/a | n/a | n/a | 28.2 | 1617 |
| 106,465 to 114,688 | 106,465 | 8,223 | 3,390 | 0 | 2.70 | 1617 | Nominal | n/a | n/a | n/a | 28.7 | 1585 |
| 114,657 to 122,880 | 114,657 | 8,223 | 4,111 | 0 | 2.26 | 1618 | Nominal | n/a | n/a | n/a | 28.5 | 1542 |
| 122,849 to 131,072 | 122,849 | 8,223 | 4,142 | 0 | 2.24 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Prefill by window, prose (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 4,629 | 0 | 0.95 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 4,523 | 0 | 1.10 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 4,614 | 0 | 1.97 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 4,213 | 0 | 2.06 | 1620 | Nominal | n/a | n/a | n/a | 27.9 | 1611 |
| 24,545 to 32,768 | 24,545 | 8,223 | 4,568 | 0 | 1.90 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 4,179 | 0 | 2.11 | 1620 | Nominal | n/a | n/a | n/a | 27.8 | 1617 |
| 40,929 to 49,152 | 40,929 | 8,223 | 4,473 | 0 | 1.97 | 1619 | Nominal | n/a | n/a | n/a | 27.5 | 1618 |
| 49,121 to 57,344 | 49,121 | 8,223 | 4,409 | 0 | 2.00 | 1620 | Nominal | n/a | n/a | n/a | 27.3 | 1583 |
| 57,313 to 65,536 | 57,313 | 8,223 | 4,396 | 0 | 2.02 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 3,840 | 0 | 2.35 | 1617 | Nominal | n/a | n/a | n/a | 28.2 | 1617 |
| 73,697 to 81,920 | 73,697 | 8,223 | 4,295 | 0 | 2.11 | 1617 | Nominal | n/a | n/a | n/a | 27.5 | 1558 |
| 81,889 to 90,112 | 81,889 | 8,223 | 4,328 | 0 | 2.08 | 1617 | Nominal | n/a | n/a | n/a | 27.9 | 1618 |
| 90,081 to 98,304 | 90,081 | 8,223 | 4,207 | 0 | 2.15 | 1620 | Nominal | n/a | n/a | n/a | 27.9 | 1606 |
| 98,273 to 106,496 | 98,273 | 8,223 | 4,214 | 0 | 2.16 | 1610 | Nominal | n/a | n/a | n/a | 28.0 | 1612 |
| 106,465 to 114,688 | 106,465 | 8,223 | 4,216 | 0 | 2.17 | 1620 | Nominal | n/a | n/a | n/a | 28.2 | 1617 |
| 114,657 to 122,880 | 114,657 | 8,223 | 4,187 | 0 | 2.19 | 1620 | Nominal | n/a | n/a | n/a | 28.4 | 1618 |
| 122,849 to 131,072 | 122,849 | 8,223 | 4,151 | 0 | 2.23 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Decode energy per token

Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat (its restore and short prefill included), beside its mean GPU MHz. GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.
CPU energy unavailable: the server is another process; --model loads it in this one.

Decode energy per token, code arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 308.4 | 1607 |
| 8k | n/a | n/a | n/a | 323.5 | 1609 |
| 16k | n/a | n/a | n/a | 391.7 | 1613 |
| 32k | n/a | n/a | n/a | 340.1 | 1601 |
| 64k | n/a | n/a | n/a | 379.8 | 1570 |
| 128k | n/a | n/a | n/a | 397.5 | 1587 |

Decode energy per token, prose arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 621.7 | 1580 |
| 8k | n/a | n/a | n/a | 576.6 | 1607 |
| 16k | n/a | n/a | n/a | 633.8 | 1620 |
| 32k | n/a | n/a | n/a | 702.2 | 1613 |
| 64k | n/a | n/a | n/a | 620.1 | 1564 |
| 128k | n/a | n/a | n/a | 641.4 | 1532 |

## Summary rows

Prefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.

| Sushi |  | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.8-Flash-Next-Sushi-STQ-4bpw** | Prefill | 3,068 | 4,645 | 4,535 | 4,496 | 4,380 | 4,142 |
|  | Decode | 304.8 | 272.6 | 217.0 | 272.9 | 244.3 | 230.0 |
| **Qwen3.8-Flash-Next-Sushi-STQ-4bpw (prose)** | Prefill | 4,629 | 4,523 | 4,614 | 4,568 | 4,396 | 4,151 |
|  | Decode | 115.2 | 141.8 | 127.9 | 129.8 | 126.9 | 131.2 |
