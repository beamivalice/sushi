# Qwen3.8-Flash-Next-Sushi-STQ-4bpw bench (Sushi 1.9.0-dev3)

Commit `59f6b4f1`, binary SHA-256 `fa8baa6ae9e3d4d5` (built 2026-12-03 03:54:15). Hardware: Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock `bench-dev3-qwen38-flash-next-sushi-stq-4bpw`, 2026-12-03.

Server flags: defaults. Private SSD prefix cache, one model per server, no cooldown (a Mac Studio does not throttle).

GPU clock, sampled every 500 ms: median 1620 MHz, minimum 1210 MHz over 296 busy samples; thermal pressure seen: Nominal.

Protocol: token ids on `/v1/completions`, greedy, `ignore_eos`, 512 decoded tokens a sample (128 on prose). The code arm is one fixed seeded TypeScript corpus; the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. Each arm runs in turn on the same server: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on. The server idled 0 s between the arms (die not read).

## Decode (tok/s)

| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure | Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode | Prose MHz | Prose pressure | Prose / code |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| 4k | 271.8 | 278.5 | 268.8 | 271.8 | mtp | 1620 | Nominal | 85.7 | 89.0 | 95.6 | 89.0 | mtp | 1620 | Nominal | 0.33 |
| 8k | 237.9 | 227.2 | 224.3 | 227.2 | mtp | 1620 | Nominal | 128.3 | 121.7 | 129.3 | 128.3 | mtp | 1620 | Nominal | 0.56 |
| 16k | 206.1 | 207.0 | 208.4 | 207.0 | mtp | 1620 | Nominal | 116.3 | 122.6 | 119.4 | 119.4 | mtp | 1619 | Nominal | 0.58 |
| 32k | 257.0 | 254.2 | 258.6 | 257.0 | mtp | 1620 | Nominal | 128.7 | 130.0 | 121.6 | 128.7 | mtp | 1619 | Nominal | 0.50 |
| 64k | 246.6 | 227.3 | 231.4 | 231.4 | mtp | 1620 | Nominal | 116.0 | 111.2 | 122.1 | 116.0 | mtp | 1619 | Nominal | 0.50 |
| 128k | 204.0 | 202.6 | 202.9 | 202.9 | mtp | 1620 | Nominal | 86.3 | 91.1 | 95.8 | 91.1 | mtp | 1620 | Nominal | 0.45 |

## Prefill by window, code (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 4,148 | 0 | 1.04 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 3,973 | 27 | 1.11 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 3,985 | 37 | 2.16 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 3,885 | 51 | 2.22 | 1620 | Nominal | n/a | n/a | n/a | 33.8 | 1594 |
| 24,545 to 32,768 | 24,545 | 8,223 | 3,912 | 68 | 2.23 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 3,973 | 69 | 2.20 | 1620 | Nominal | n/a | n/a | n/a | 34.0 | 1620 |
| 40,929 to 49,152 | 40,929 | 8,223 | 3,909 | 83 | 2.25 | 1620 | Nominal | n/a | n/a | n/a | 34.3 | 1619 |
| 49,121 to 57,344 | 49,121 | 8,223 | 3,858 | 100 | 2.30 | 1620 | Nominal | n/a | n/a | n/a | 34.6 | 1619 |
| 57,313 to 65,536 | 57,313 | 8,223 | 3,804 | 117 | 2.35 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 3,130 | 147 | 2.83 | 1619 | Nominal | n/a | n/a | n/a | 38.1 | 1560 |
| 73,697 to 81,920 | 73,697 | 8,223 | 3,159 | 139 | 2.81 | 1620 | Nominal | n/a | n/a | n/a | 38.7 | 1618 |
| 81,889 to 90,112 | 81,889 | 8,223 | 3,150 | 151 | 2.83 | 1620 | Nominal | n/a | n/a | n/a | 38.8 | 1619 |
| 90,081 to 98,304 | 90,081 | 8,223 | 3,142 | 163 | 2.85 | 1620 | Nominal | n/a | n/a | n/a | 39.0 | 1619 |
| 98,273 to 106,496 | 98,273 | 8,223 | 3,120 | 172 | 2.88 | 1620 | Nominal | n/a | n/a | n/a | 39.2 | 1619 |
| 106,465 to 114,688 | 106,465 | 8,223 | 3,096 | 188 | 2.92 | 1620 | Nominal | n/a | n/a | n/a | 39.4 | 1619 |
| 114,657 to 122,880 | 114,657 | 8,223 | 3,074 | 199 | 2.95 | 1620 | Nominal | n/a | n/a | n/a | 39.7 | 1619 |
| 122,849 to 131,072 | 122,849 | 8,223 | 3,042 | 211 | 2.99 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Prefill by window, prose (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 4,158 | 0 | 1.06 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 3,833 | 21 | 1.14 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 3,854 | 39 | 2.23 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 3,946 | 42 | 2.18 | 1619 | Nominal | n/a | n/a | n/a | 34.0 | 1619 |
| 24,545 to 32,768 | 24,545 | 8,223 | 3,881 | 54 | 2.23 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 3,830 | 68 | 2.27 | 1619 | Nominal | n/a | n/a | n/a | 34.1 | 1618 |
| 40,929 to 49,152 | 40,929 | 8,223 | 3,807 | 84 | 2.30 | 1618 | Nominal | n/a | n/a | n/a | 34.7 | 1618 |
| 49,121 to 57,344 | 49,121 | 8,223 | 3,792 | 94 | 2.32 | 1618 | Nominal | n/a | n/a | n/a | 35.0 | 1619 |
| 57,313 to 65,536 | 57,313 | 8,223 | 3,825 | 111 | 2.33 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 3,184 | 116 | 2.76 | 1620 | Nominal | n/a | n/a | n/a | 38.7 | 1618 |
| 73,697 to 81,920 | 73,697 | 8,223 | 3,142 | 132 | 2.82 | 1620 | Nominal | n/a | n/a | n/a | 39.0 | 1615 |
| 81,889 to 90,112 | 81,889 | 8,223 | 3,116 | 167 | 2.87 | 1620 | Nominal | n/a | n/a | n/a | 38.9 | 1579 |
| 90,081 to 98,304 | 90,081 | 8,223 | 3,108 | 159 | 2.88 | 1620 | Nominal | n/a | n/a | n/a | 39.3 | 1618 |
| 98,273 to 106,496 | 98,273 | 8,223 | 3,081 | 182 | 2.92 | 1619 | Nominal | n/a | n/a | n/a | 39.7 | 1617 |
| 106,465 to 114,688 | 106,465 | 8,223 | 3,093 | 186 | 2.92 | 1620 | Nominal | n/a | n/a | n/a | 39.8 | 1619 |
| 114,657 to 122,880 | 114,657 | 8,223 | 3,044 | 202 | 2.98 | 1620 | Nominal | n/a | n/a | n/a | 40.0 | 1618 |
| 122,849 to 131,072 | 122,849 | 8,223 | 3,045 | 211 | 2.98 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Decode energy per token

Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat (its restore and short prefill included), beside its mean GPU MHz. GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.
CPU energy unavailable: the server is another process; --model loads it in this one.

Decode energy per token, code arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 353.1 | 1594 |
| 8k | n/a | n/a | n/a | 415.4 | 1620 |
| 16k | n/a | n/a | n/a | 449.4 | 1603 |
| 32k | n/a | n/a | n/a | 377.7 | 1620 |
| 64k | n/a | n/a | n/a | 412.7 | 1595 |
| 128k | n/a | n/a | n/a | 461.7 | 1619 |

Decode energy per token, prose arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 969.0 | 1601 |
| 8k | n/a | n/a | n/a | 647.5 | 1620 |
| 16k | n/a | n/a | n/a | 718.2 | 1603 |
| 32k | n/a | n/a | n/a | 685.5 | 1609 |
| 64k | n/a | n/a | n/a | 794.0 | 1619 |
| 128k | n/a | n/a | n/a | 823.6 | 1596 |

## Summary rows

Prefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.

| Sushi |  | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.8-Flash-Next-Sushi-STQ-4bpw** | Prefill | 4,148 | 3,973 | 3,985 | 3,912 | 3,804 | 3,042 |
|  | Decode | 271.8 | 227.2 | 207.0 | 257.0 | 231.4 | 202.9 |
| **Qwen3.8-Flash-Next-Sushi-STQ-4bpw (prose)** | Prefill | 4,158 | 3,833 | 3,854 | 3,881 | 3,825 | 3,045 |
|  | Decode | 89.0 | 128.3 | 119.4 | 128.7 | 116.0 | 91.1 |
