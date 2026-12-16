# DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw bench (Sushi 1.10.0)

Commit `462ee6e1`, binary SHA-256 `fb16ade6316df40e` (built 2026-12-16 20:17:13). Hardware: Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock `bench-20261216-204019`, 2026-12-16.

Server flags: --no-loop. Private SSD prefix cache, one model per server, no cooldown (a Mac Studio does not throttle).

GPU clock, sampled every 500 ms: median 1620 MHz, minimum 685 MHz over 214 busy samples; thermal pressure seen: Nominal.

Protocol: token ids on `/v1/completions`, greedy, `ignore_eos`, 256 decoded tokens a sample (128 on prose). The code arm is one fixed seeded TypeScript corpus; the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. Each arm runs in turn on the same server: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on. The server idled 0 s between the arms (die not read).

## Decode (tok/s)

| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure | Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode | Prose MHz | Prose pressure | Prose / code |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| 4k | 122.8 | 123.5 | 125.2 | 123.5 | dspark | 1620 | Nominal | 70.0 | 81.5 | 80.0 | 80.0 | dspark | 1615 | Nominal | 0.65 |
| 8k | 188.8 | 196.0 | 189.1 | 189.1 | dspark | 1618 | Nominal | 92.2 | 91.8 | 96.4 | 92.2 | dspark | 1611 | Nominal | 0.49 |
| 16k | 121.0 | 120.0 | 120.6 | 120.6 | dspark | 1620 | Nominal | 79.3 | 69.7 | 75.9 | 75.9 | dspark | 1620 | Nominal | 0.63 |
| 32k | 194.9 | 195.4 | 189.1 | 194.9 | dspark | 1620 | Nominal | 82.3 | 84.4 | 81.0 | 82.3 | dspark | 1619 | Nominal | 0.42 |
| 64k | 141.4 | 141.9 | 140.3 | 141.4 | dspark | 1620 | Nominal | 70.7 | 71.7 | 74.0 | 71.7 | dspark | 1620 | Nominal | 0.51 |
| 128k | 113.4 | 109.1 | 110.8 | 110.8 | dspark | 1619 | Nominal | 71.6 | 68.4 | 68.6 | 68.6 | dspark | 1620 | Nominal | 0.62 |

## Prefill by window, code (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 3,375 | 2 | 1.27 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 3,820 | 7 | 1.11 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 4,433 | 15 | 1.90 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 4,558 | 6 | 1.83 | 1608 | Nominal | n/a | n/a | n/a | 29.6 | 1616 |
| 24,577 to 32,768 | 24,577 | 8,191 | 4,464 | 11 | 1.89 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 4,433 | 16 | 1.90 | 1604 | Nominal | n/a | n/a | n/a | 31.5 | 1604 |
| 40,961 to 49,152 | 40,961 | 8,191 | 4,631 | 7 | 1.80 | 1606 | Nominal | n/a | n/a | n/a | 30.2 | 1617 |
| 49,153 to 57,344 | 49,153 | 8,191 | 4,506 | 7 | 1.85 | 1619 | Nominal | n/a | n/a | n/a | 30.9 | 1617 |
| 57,345 to 65,536 | 57,345 | 8,191 | 4,539 | 12 | 1.87 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 4,323 | 13 | 1.94 | 1593 | Nominal | n/a | n/a | n/a | 32.6 | 1604 |
| 73,697 to 81,920 | 73,697 | 8,223 | 4,465 | 14 | 1.88 | 1612 | Nominal | n/a | n/a | n/a | 31.6 | 1615 |
| 81,921 to 90,112 | 81,921 | 8,191 | 4,510 | 9 | 1.86 | 1607 | Nominal | n/a | n/a | n/a | 31.5 | 1617 |
| 90,113 to 98,304 | 90,113 | 8,191 | 4,471 | 7 | 1.87 | 1611 | Nominal | n/a | n/a | n/a | 31.9 | 1618 |
| 98,305 to 106,496 | 98,305 | 8,191 | 4,368 | 9 | 1.92 | 1619 | Nominal | n/a | n/a | n/a | 32.4 | 1605 |
| 106,497 to 114,688 | 106,497 | 8,191 | 4,412 | 15 | 1.90 | 1620 | Nominal | n/a | n/a | n/a | 32.5 | 1616 |
| 114,657 to 122,880 | 114,657 | 8,223 | 4,432 | 13 | 1.90 | 1620 | Nominal | n/a | n/a | n/a | 32.5 | 1604 |
| 122,881 to 131,072 | 122,881 | 8,191 | 4,388 | 9 | 1.93 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Prefill by window, prose (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 1,597 | 0 | 2.59 | 1615 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 1,727 | 1 | 2.42 | 1611 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,320 to 16,384 | 8,320 | 8,064 | 1,668 | 5 | 4.87 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 1,839 | 6 | 4.50 | 1620 | Nominal | n/a | n/a | n/a | 32.6 | 1570 |
| 24,577 to 32,768 | 24,577 | 8,191 | 1,814 | 5 | 4.55 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 1,835 | 7 | 4.52 | 1610 | Nominal | n/a | n/a | n/a | 33.1 | 1376 |
| 40,929 to 49,152 | 40,929 | 8,223 | 1,860 | 7 | 4.46 | 1392 | Nominal | n/a | n/a | n/a | 31.9 | 1357 |
| 49,153 to 57,344 | 49,153 | 8,191 | 1,853 | 11 | 4.46 | 1618 | Nominal | n/a | n/a | n/a | 32.7 | 1514 |
| 57,345 to 65,536 | 57,345 | 8,191 | 1,837 | 7 | 4.52 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 1,840 | 8 | 4.51 | 1620 | Nominal | n/a | n/a | n/a | 34.6 | 1543 |
| 73,729 to 81,920 | 73,729 | 8,191 | 1,821 | 7 | 4.54 | 1620 | Nominal | n/a | n/a | n/a | 32.7 | 1325 |
| 81,921 to 90,112 | 81,921 | 8,191 | 1,831 | 11 | 4.52 | 1613 | Nominal | n/a | n/a | n/a | 27.1 | 1194 |
| 90,113 to 98,304 | 90,113 | 8,191 | 1,827 | 6 | 4.52 | 1620 | Nominal | n/a | n/a | n/a | 34.3 | 1554 |
| 98,305 to 106,496 | 98,305 | 8,191 | 1,826 | 9 | 4.53 | 1620 | Nominal | n/a | n/a | n/a | 34.0 | 1472 |
| 106,497 to 114,688 | 106,497 | 8,191 | 1,811 | 15 | 4.57 | 1582 | Nominal | n/a | n/a | n/a | 33.2 | 1276 |
| 114,689 to 122,880 | 114,689 | 8,191 | 1,813 | 16 | 4.57 | 1620 | Nominal | n/a | n/a | n/a | 33.6 | 1340 |
| 122,881 to 131,072 | 122,881 | 8,191 | 1,827 | 10 | 4.53 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Decode energy per token

Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat (its restore and short prefill included), beside its mean GPU MHz. GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.
CPU energy unavailable: the server is another process; --model loads it in this one.

Decode energy per token, code arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 1014.4 | 1617 |
| 8k | n/a | n/a | n/a | 689.7 | 1613 |
| 16k | n/a | n/a | n/a | 1025.5 | 1611 |
| 32k | n/a | n/a | n/a | 702.9 | 1595 |
| 64k | n/a | n/a | n/a | 925.1 | 1620 |
| 128k | n/a | n/a | n/a | 1125.7 | 1615 |

Decode energy per token, prose arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 1331.8 | 1614 |
| 8k | n/a | n/a | n/a | 1195.9 | 1612 |
| 16k | n/a | n/a | n/a | 1408.7 | 1608 |
| 32k | n/a | n/a | n/a | 1318.9 | 1618 |
| 64k | n/a | n/a | n/a | 1427.6 | 1607 |
| 128k | n/a | n/a | n/a | 1535.7 | 1619 |

## Summary rows

Prefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.

| Sushi |  | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw** | Prefill | 3,375 | 3,820 | 4,433 | 4,464 | 4,539 | 4,388 |
|  | Decode | 123.5 | 189.1 | 120.6 | 194.9 | 141.4 | 110.8 |
| **DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw (prose)** | Prefill | 1,597 | 1,727 | 1,668 | 1,814 | 1,837 | 1,827 |
|  | Decode | 80.0 | 92.2 | 75.9 | 82.3 | 71.7 | 68.6 |
