# NemoChonk-Flash-422B-A24B-Preview-Sushi bench (Sushi 1.11.0)

Commit `4db087fc`, binary SHA-256 `f7880d961665f30d` (built 2026-12-18 16:18:56). Hardware: Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock `bench-20261218-162141`, 2026-12-18.

Server flags: defaults. Private SSD prefix cache, one model per server, no cooldown (a Mac Studio does not throttle).

GPU clock, sampled every 500 ms: median 1620 MHz, minimum 1189 MHz over 437 busy samples; thermal pressure seen: Nominal, Moderate, Heavy.

Protocol: token ids on `/v1/completions`, greedy, `ignore_eos`, 256 decoded tokens a sample (128 on prose). The code arm is one fixed seeded TypeScript corpus; the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. Each arm runs in turn on the same server: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on. The server idled 0 s between the arms (die not read).

## Decode (tok/s)

| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure | Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode | Prose MHz | Prose pressure | Prose / code |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| 4k | 143.1 | 142.9 | 143.2 | 143.1 | mtp | 1620 | Nominal | 64.9 | 64.7 | 64.8 | 64.8 | mtp | 1617 | Heavy | 0.45 |
| 8k | 140.8 | 140.6 | 140.7 | 140.7 | mtp | 1620 | Nominal | 96.1 | 95.7 | 95.9 | 95.9 | mtp | 1616 | Heavy | 0.68 |
| 16k | 153.4 | 153.4 | 152.8 | 153.4 | mtp | 1620 | Nominal | 67.1 | 66.9 | 66.8 | 66.9 | mtp | 1617 | Heavy | 0.44 |
| 32k | 121.0 | 120.9 | 120.7 | 120.9 | mtp | 1618 | Nominal | 55.7 | 55.7 | 55.5 | 55.7 | mtp | 1620 | Moderate | 0.46 |
| 64k | 140.3 | 140.1 | 140.0 | 140.1 | mtp | 1620 | Nominal | 73.7 | 73.5 | 73.7 | 73.7 | mtp | 1619 | Moderate | 0.53 |
| 128k | 139.8 | 139.8 | 139.9 | 139.8 | mtp | 1620 | Heavy | 63.0 | 63.0 | 63.0 | 63.0 | mtp | 1607 | Moderate | 0.45 |

## Prefill by window, code (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 1,535 | 0 | 2.74 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,064 to 8,192 | 4,064 | 4,128 | 1,434 | 30 | 2.96 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,160 to 16,384 | 8,160 | 8,224 | 1,472 | 40 | 5.69 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,352 to 24,576 | 16,352 | 8,224 | 1,449 | 35 | 5.75 | 1620 | Nominal | n/a | n/a | n/a | 108.2 | 1615 |
| 24,544 to 32,768 | 24,544 | 8,224 | 1,435 | 78 | 5.87 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,736 to 40,960 | 32,736 | 8,224 | 1,405 | 84 | 5.98 | 1620 | Nominal | n/a | n/a | n/a | 111.8 | 1615 |
| 40,928 to 49,152 | 40,928 | 8,224 | 1,394 | 92 | 6.04 | 1620 | Nominal | n/a | n/a | n/a | 113.5 | 1604 |
| 49,120 to 57,344 | 49,120 | 8,224 | 1,371 | 93 | 6.14 | 1620 | Nominal | n/a | n/a | n/a | 115.6 | 1619 |
| 57,312 to 65,536 | 57,312 | 8,224 | 1,351 | 106 | 6.26 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,504 to 73,728 | 65,504 | 8,224 | 1,327 | 112 | 6.36 | 1620 | Nominal | n/a | n/a | n/a | 118.7 | 1615 |
| 73,696 to 81,920 | 73,696 | 8,224 | 1,316 | 120 | 6.42 | 1620 | Nominal | n/a | n/a | n/a | 120.5 | 1603 |
| 81,888 to 90,112 | 81,888 | 8,224 | 1,297 | 115 | 6.50 | 1620 | Nominal | n/a | n/a | n/a | 122.6 | 1619 |
| 90,080 to 98,304 | 90,080 | 8,224 | 1,276 | 140 | 6.64 | 1620 | Nominal | n/a | n/a | n/a | 124.1 | 1615 |
| 98,272 to 106,496 | 98,272 | 8,224 | 1,258 | 137 | 6.73 | 1620 | Nominal | n/a | n/a | n/a | 125.7 | 1611 |
| 106,464 to 114,688 | 106,464 | 8,224 | 1,241 | 155 | 6.84 | 1620 | Nominal | n/a | n/a | n/a | 127.4 | 1615 |
| 114,656 to 122,880 | 114,656 | 8,224 | 1,216 | 151 | 6.97 | 1620 | Nominal | n/a | n/a | n/a | 126.6 | 1606 |
| 122,848 to 131,072 | 122,848 | 8,224 | 1,206 | 168 | 7.06 | 1620 | Heavy | n/a | n/a | n/a | n/a | n/a |

## Prefill by window, prose (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 1,538 | 0 | 2.71 | 1619 | Heavy | n/a | n/a | n/a | n/a | n/a |
| 4,064 to 8,192 | 4,064 | 4,128 | 1,445 | 30 | 2.94 | 1619 | Heavy | n/a | n/a | n/a | n/a | n/a |
| 8,160 to 16,384 | 8,160 | 8,224 | 1,447 | 43 | 5.78 | 1617 | Heavy | n/a | n/a | n/a | n/a | n/a |
| 16,352 to 24,576 | 16,352 | 8,224 | 1,442 | 60 | 5.81 | 1620 | Heavy | n/a | n/a | n/a | 109.5 | 1615 |
| 24,544 to 32,768 | 24,544 | 8,224 | 1,428 | 75 | 5.89 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 32,736 to 40,960 | 32,736 | 8,224 | 1,397 | 75 | 6.01 | 1620 | Moderate | n/a | n/a | n/a | 113.0 | 1605 |
| 40,928 to 49,152 | 40,928 | 8,224 | 1,392 | 79 | 6.04 | 1620 | Moderate | n/a | n/a | n/a | 114.6 | 1617 |
| 49,120 to 57,344 | 49,120 | 8,224 | 1,368 | 99 | 6.18 | 1620 | Moderate | n/a | n/a | n/a | 116.5 | 1619 |
| 57,312 to 65,536 | 57,312 | 8,224 | 1,345 | 110 | 6.29 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 65,504 to 73,728 | 65,504 | 8,224 | 1,323 | 98 | 6.36 | 1620 | Moderate | n/a | n/a | n/a | 119.9 | 1619 |
| 73,696 to 81,920 | 73,696 | 8,224 | 1,302 | 123 | 6.49 | 1620 | Moderate | n/a | n/a | n/a | 121.9 | 1615 |
| 81,888 to 90,112 | 81,888 | 8,224 | 1,286 | 134 | 6.58 | 1620 | Moderate | n/a | n/a | n/a | 123.4 | 1613 |
| 90,080 to 98,304 | 90,080 | 8,224 | 1,264 | 144 | 6.70 | 1620 | Moderate | n/a | n/a | n/a | 125.1 | 1614 |
| 98,272 to 106,496 | 98,272 | 8,224 | 1,251 | 150 | 6.78 | 1620 | Moderate | n/a | n/a | n/a | 127.0 | 1611 |
| 106,464 to 114,688 | 106,464 | 8,224 | 1,234 | 153 | 6.87 | 1620 | Moderate | n/a | n/a | n/a | 128.7 | 1614 |
| 114,656 to 122,880 | 114,656 | 8,224 | 1,215 | 166 | 6.99 | 1620 | Moderate | n/a | n/a | n/a | 130.6 | 1612 |
| 122,848 to 131,072 | 122,848 | 8,224 | 1,200 | 171 | 7.09 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |

## Decode energy per token

Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat (its restore and short prefill included), beside its mean GPU MHz. GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.
CPU energy unavailable: the server is another process; --model loads it in this one.

Decode energy per token, code arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 1065.2 | 1605 |
| 8k | n/a | n/a | n/a | 1082.1 | 1610 |
| 16k | n/a | n/a | n/a | 1010.4 | 1612 |
| 32k | n/a | n/a | n/a | 1206.6 | 1594 |
| 64k | n/a | n/a | n/a | 1094.9 | 1601 |
| 128k | n/a | n/a | n/a | 1071.7 | 1575 |

Decode energy per token, prose arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 2090.6 | 1611 |
| 8k | n/a | n/a | n/a | 1393.4 | 1610 |
| 16k | n/a | n/a | n/a | 2018.7 | 1605 |
| 32k | n/a | n/a | n/a | 2409.5 | 1608 |
| 64k | n/a | n/a | n/a | 1858.6 | 1600 |
| 128k | n/a | n/a | n/a | 2074.6 | 1597 |

## Summary rows

Prefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.

| Sushi |  | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **NemoChonk-Flash-422B-A24B-Preview-Sushi** | Prefill | 1,535 | 1,434 | 1,472 | 1,435 | 1,351 | 1,206 |
|  | Decode | 143.1 | 140.7 | 153.4 | 120.9 | 140.1 | 139.8 |
| **NemoChonk-Flash-422B-A24B-Preview-Sushi (prose)** | Prefill | 1,538 | 1,445 | 1,447 | 1,428 | 1,345 | 1,200 |
|  | Decode | 64.8 | 95.9 | 66.9 | 55.7 | 73.7 | 63.0 |
