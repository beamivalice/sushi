# Qwen3.8-Flash-Next-Sushi-2bpw bench (Sushi 1.9.0-dev3)

Commit `59f6b4f1`, binary SHA-256 `fa8baa6ae9e3d4d5` (built 2026-12-03 03:54:15). Hardware: Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock `bench-dev3-qwen38-flash-next-sushi-2bpw`, 2026-12-03.

Server flags: defaults. Private SSD prefix cache, one model per server, no cooldown (a Mac Studio does not throttle).

GPU clock, sampled every 500 ms: median 1618 MHz, minimum 1143 MHz over 319 busy samples; thermal pressure seen: Nominal.

Protocol: token ids on `/v1/completions`, greedy, `ignore_eos`, 512 decoded tokens a sample (128 on prose). The code arm is one fixed seeded TypeScript corpus; the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. Each arm runs in turn on the same server: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on. The server idled 0 s between the arms (die not read).

## Decode (tok/s)

| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure | Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode | Prose MHz | Prose pressure | Prose / code |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| 4k | 188.0 | 199.2 | 197.9 | 197.9 | mtp | 1617 | Nominal | 103.6 | 105.7 | 101.7 | 103.6 | mtp | 1616 | Nominal | 0.52 |
| 8k | 241.5 | 225.5 | 215.9 | 225.5 | mtp | 1620 | Nominal | 127.8 | 107.9 | 97.7 | 107.9 | mtp | 1617 | Nominal | 0.48 |
| 16k | 181.4 | 187.0 | 187.0 | 187.0 | mtp | 1617 | Nominal | 114.5 | 95.3 | 93.1 | 95.3 | mtp | 1620 | Nominal | 0.51 |
| 32k | 182.9 | 220.0 | 215.1 | 215.1 | mtp | 1619 | Nominal | 95.9 | 94.0 | 77.4 | 94.0 | mtp | 1617 | Nominal | 0.44 |
| 64k | 204.6 | 208.6 | 206.1 | 206.1 | mtp | 1618 | Nominal | 110.0 | 106.3 | 114.0 | 110.0 | mtp | 1617 | Nominal | 0.53 |
| 128k | 171.6 | 177.9 | 182.5 | 177.9 | mtp | 1618 | Nominal | 109.4 | 124.6 | 117.0 | 117.0 | mtp | 1617 | Nominal | 0.66 |

## Prefill by window, code (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 4,019 | 0 | 1.08 | 1611 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 4,006 | 26 | 1.12 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 4,123 | 36 | 2.09 | 1617 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 4,058 | 52 | 2.16 | 1619 | Nominal | n/a | n/a | n/a | 34.8 | 1618 |
| 24,545 to 32,768 | 24,545 | 8,223 | 4,070 | 77 | 2.16 | 1617 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 4,045 | 87 | 2.20 | 1619 | Nominal | n/a | n/a | n/a | 35.2 | 1617 |
| 40,929 to 49,152 | 40,929 | 8,223 | 3,937 | 108 | 2.27 | 1620 | Nominal | n/a | n/a | n/a | 35.8 | 1619 |
| 49,121 to 57,344 | 49,121 | 8,223 | 3,974 | 127 | 2.27 | 1620 | Nominal | n/a | n/a | n/a | 35.6 | 1617 |
| 57,313 to 65,536 | 57,313 | 8,223 | 3,892 | 146 | 2.34 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 3,165 | 197 | 2.87 | 1620 | Nominal | n/a | n/a | n/a | 39.9 | 1600 |
| 73,697 to 81,920 | 73,697 | 8,223 | 3,228 | 184 | 2.81 | 1620 | Nominal | n/a | n/a | n/a | 39.9 | 1619 |
| 81,889 to 90,112 | 81,889 | 8,223 | 3,191 | 196 | 2.86 | 1619 | Nominal | n/a | n/a | n/a | 40.2 | 1618 |
| 90,081 to 98,304 | 90,081 | 8,223 | 3,182 | 211 | 2.97 | 1620 | Nominal | n/a | n/a | n/a | 40.4 | 1617 |
| 98,273 to 106,496 | 98,273 | 8,223 | 3,167 | 227 | 2.90 | 1620 | Nominal | n/a | n/a | n/a | 40.3 | 1618 |
| 106,465 to 114,688 | 106,465 | 8,223 | 3,172 | 248 | 2.92 | 1620 | Nominal | n/a | n/a | n/a | 40.5 | 1618 |
| 114,657 to 122,880 | 114,657 | 8,223 | 3,165 | 268 | 2.95 | 1620 | Nominal | n/a | n/a | n/a | 40.5 | 1618 |
| 122,849 to 131,072 | 122,849 | 8,223 | 3,115 | 280 | 3.01 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Prefill by window, prose (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 3,875 | 0 | 1.13 | 1617 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 3,831 | 21 | 1.15 | 1618 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 3,947 | 33 | 2.17 | 1616 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 3,826 | 61 | 2.29 | 1618 | Nominal | n/a | n/a | n/a | 31.4 | 1596 |
| 24,545 to 32,768 | 24,545 | 8,223 | 3,857 | 78 | 2.27 | 1618 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 3,888 | 87 | 2.26 | 1618 | Nominal | n/a | n/a | n/a | 35.0 | 1617 |
| 40,929 to 49,152 | 40,929 | 8,223 | 3,768 | 111 | 2.36 | 1614 | Nominal | n/a | n/a | n/a | 35.8 | 1616 |
| 49,121 to 57,344 | 49,121 | 8,223 | 3,847 | 125 | 2.33 | 1618 | Nominal | n/a | n/a | n/a | 35.6 | 1617 |
| 57,313 to 65,536 | 57,313 | 8,223 | 3,799 | 141 | 2.37 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 3,175 | 152 | 2.81 | 1619 | Nominal | n/a | n/a | n/a | 39.5 | 1617 |
| 73,697 to 81,920 | 73,697 | 8,223 | 3,196 | 185 | 2.83 | 1618 | Nominal | n/a | n/a | n/a | 39.6 | 1616 |
| 81,889 to 90,112 | 81,889 | 8,223 | 3,168 | 197 | 2.86 | 1618 | Nominal | n/a | n/a | n/a | 39.9 | 1618 |
| 90,081 to 98,304 | 90,081 | 8,223 | 3,161 | 215 | 2.89 | 1619 | Nominal | n/a | n/a | n/a | 39.8 | 1617 |
| 98,273 to 106,496 | 98,273 | 8,223 | 3,124 | 228 | 2.93 | 1619 | Nominal | n/a | n/a | n/a | 40.2 | 1617 |
| 106,465 to 114,688 | 106,465 | 8,223 | 3,120 | 240 | 2.96 | 1618 | Nominal | n/a | n/a | n/a | 40.1 | 1617 |
| 114,657 to 122,880 | 114,657 | 8,223 | 3,064 | 267 | 3.03 | 1619 | Nominal | n/a | n/a | n/a | 40.5 | 1617 |
| 122,849 to 131,072 | 122,849 | 8,223 | 3,053 | 286 | 3.06 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Decode energy per token

Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat (its restore and short prefill included), beside its mean GPU MHz. GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.
CPU energy unavailable: the server is another process; --model loads it in this one.

Decode energy per token, code arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 537.0 | 1619 |
| 8k | n/a | n/a | n/a | 493.6 | 1617 |
| 16k | n/a | n/a | n/a | 552.2 | 1617 |
| 32k | n/a | n/a | n/a | 500.8 | 1618 |
| 64k | n/a | n/a | n/a | 522.0 | 1616 |
| 128k | n/a | n/a | n/a | 565.1 | 1617 |

Decode energy per token, prose arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 871.5 | 1617 |
| 8k | n/a | n/a | n/a | 977.6 | 1617 |
| 16k | n/a | n/a | n/a | 973.5 | 1617 |
| 32k | n/a | n/a | n/a | 1071.4 | 1609 |
| 64k | n/a | n/a | n/a | 738.3 | 1511 |
| 128k | n/a | n/a | n/a | 738.1 | 1515 |

## Summary rows

Prefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.

| Sushi |  | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.8-Flash-Next-Sushi-2bpw** | Prefill | 4,019 | 4,006 | 4,123 | 4,070 | 3,892 | 3,115 |
|  | Decode | 197.9 | 225.5 | 187.0 | 215.1 | 206.1 | 177.9 |
| **Qwen3.8-Flash-Next-Sushi-2bpw (prose)** | Prefill | 3,875 | 3,831 | 3,947 | 3,857 | 3,799 | 3,053 |
|  | Decode | 103.6 | 107.9 | 95.3 | 94.0 | 110.0 | 117.0 |
