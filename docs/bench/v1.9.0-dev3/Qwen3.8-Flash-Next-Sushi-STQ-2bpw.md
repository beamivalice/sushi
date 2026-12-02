# Qwen3.8-Flash-Next-Sushi-STQ-2bpw bench (Sushi 1.9.0-dev3)

Commit `59f6b4f1`, binary SHA-256 `fa8baa6ae9e3d4d5` (built 2026-12-03 03:54:15). Hardware: Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock `bench-dev3-qwen38-flash-next-sushi-stq-2bpw`, 2026-12-03.

Server flags: defaults. Private SSD prefix cache, one model per server, no cooldown (a Mac Studio does not throttle).

GPU clock, sampled every 500 ms: median 1620 MHz, minimum 1180 MHz over 290 busy samples; thermal pressure seen: Nominal.

Protocol: token ids on `/v1/completions`, greedy, `ignore_eos`, 512 decoded tokens a sample (128 on prose). The code arm is one fixed seeded TypeScript corpus; the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. Each arm runs in turn on the same server: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on. The server idled 0 s between the arms (die not read).

## Decode (tok/s)

| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure | Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode | Prose MHz | Prose pressure | Prose / code |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| 4k | 264.8 | 271.1 | 276.7 | 271.1 | mtp | 1620 | Nominal | 82.1 | 99.4 | 103.4 | 99.4 | mtp | 1618 | Nominal | 0.37 |
| 8k | 293.2 | 306.9 | 298.6 | 298.6 | mtp | 1618 | Nominal | 129.5 | 130.0 | 120.6 | 129.5 | mtp | 1620 | Nominal | 0.43 |
| 16k | 215.0 | 226.1 | 212.0 | 215.0 | mtp | 1620 | Nominal | 129.6 | 130.7 | 127.0 | 129.6 | mtp | 1619 | Nominal | 0.60 |
| 32k | 224.6 | 293.8 | 279.8 | 279.8 | mtp | 1620 | Nominal | 125.0 | 125.6 | 123.8 | 125.0 | mtp | 1619 | Nominal | 0.45 |
| 64k | 258.6 | 254.1 | 266.3 | 258.6 | mtp | 1620 | Nominal | 136.2 | 137.6 | 131.0 | 136.2 | mtp | 1618 | Nominal | 0.53 |
| 128k | 224.2 | 243.9 | 244.1 | 243.9 | mtp | 1620 | Nominal | 97.9 | 85.7 | 96.9 | 96.9 | mtp | 1620 | Nominal | 0.40 |

## Prefill by window, code (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 4,208 | 0 | 1.02 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 4,098 | 23 | 1.08 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 4,018 | 41 | 2.14 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 4,063 | 49 | 2.13 | 1620 | Nominal | n/a | n/a | n/a | 33.3 | 1619 |
| 24,545 to 32,768 | 24,545 | 8,223 | 3,993 | 55 | 2.17 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 4,005 | 68 | 2.18 | 1620 | Nominal | n/a | n/a | n/a | 33.7 | 1619 |
| 40,929 to 49,152 | 40,929 | 8,223 | 3,987 | 83 | 2.21 | 1620 | Nominal | n/a | n/a | n/a | 34.0 | 1619 |
| 49,121 to 57,344 | 49,121 | 8,223 | 3,955 | 98 | 2.24 | 1620 | Nominal | n/a | n/a | n/a | 34.1 | 1619 |
| 57,313 to 65,536 | 57,313 | 8,223 | 3,948 | 108 | 2.25 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 3,217 | 121 | 2.74 | 1620 | Nominal | n/a | n/a | n/a | 38.2 | 1619 |
| 73,697 to 81,920 | 73,697 | 8,223 | 3,179 | 132 | 2.79 | 1620 | Nominal | n/a | n/a | n/a | 38.1 | 1610 |
| 81,889 to 90,112 | 81,889 | 8,223 | 3,188 | 152 | 2.80 | 1620 | Nominal | n/a | n/a | n/a | 38.0 | 1595 |
| 90,081 to 98,304 | 90,081 | 8,223 | 3,170 | 163 | 2.83 | 1620 | Nominal | n/a | n/a | n/a | 38.7 | 1617 |
| 98,273 to 106,496 | 98,273 | 8,223 | 3,144 | 173 | 2.86 | 1620 | Nominal | n/a | n/a | n/a | 38.8 | 1619 |
| 106,465 to 114,688 | 106,465 | 8,223 | 3,155 | 182 | 2.87 | 1620 | Nominal | n/a | n/a | n/a | 38.7 | 1619 |
| 114,657 to 122,880 | 114,657 | 8,223 | 3,126 | 196 | 2.91 | 1620 | Nominal | n/a | n/a | n/a | 39.1 | 1619 |
| 122,849 to 131,072 | 122,849 | 8,223 | 3,104 | 207 | 2.93 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Prefill by window, prose (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 3,895 | 0 | 1.13 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 3,910 | 27 | 1.13 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 3,795 | 42 | 2.25 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 3,855 | 45 | 2.22 | 1619 | Nominal | n/a | n/a | n/a | 33.4 | 1618 |
| 24,545 to 32,768 | 24,545 | 8,223 | 3,806 | 75 | 2.29 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 3,914 | 72 | 2.22 | 1619 | Nominal | n/a | n/a | n/a | 33.3 | 1618 |
| 40,929 to 49,152 | 40,929 | 8,223 | 3,910 | 87 | 2.24 | 1619 | Nominal | n/a | n/a | n/a | 33.6 | 1619 |
| 49,121 to 57,344 | 49,121 | 8,223 | 3,804 | 101 | 2.31 | 1617 | Nominal | n/a | n/a | n/a | 33.9 | 1619 |
| 57,313 to 65,536 | 57,313 | 8,223 | 3,795 | 111 | 2.33 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 3,230 | 123 | 2.73 | 1620 | Nominal | n/a | n/a | n/a | 37.6 | 1619 |
| 73,697 to 81,920 | 73,697 | 8,223 | 3,216 | 131 | 2.75 | 1620 | Nominal | n/a | n/a | n/a | 37.6 | 1618 |
| 81,889 to 90,112 | 81,889 | 8,223 | 3,181 | 165 | 2.81 | 1620 | Nominal | n/a | n/a | n/a | 37.5 | 1587 |
| 90,081 to 98,304 | 90,081 | 8,223 | 3,183 | 166 | 2.82 | 1619 | Nominal | n/a | n/a | n/a | 38.0 | 1618 |
| 98,273 to 106,496 | 98,273 | 8,223 | 3,054 | 179 | 2.93 | 1620 | Nominal | n/a | n/a | n/a | 39.3 | 1618 |
| 106,465 to 114,688 | 106,465 | 8,223 | 3,037 | 197 | 2.97 | 1619 | Nominal | n/a | n/a | n/a | 39.7 | 1618 |
| 114,657 to 122,880 | 114,657 | 8,223 | 3,058 | 211 | 2.97 | 1620 | Nominal | n/a | n/a | n/a | 39.6 | 1618 |
| 122,849 to 131,072 | 122,849 | 8,223 | 2,980 | 224 | 3.06 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Decode energy per token

Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat (its restore and short prefill included), beside its mean GPU MHz. GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.
CPU energy unavailable: the server is another process; --model loads it in this one.

Decode energy per token, code arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 367.6 | 1606 |
| 8k | n/a | n/a | n/a | 340.1 | 1620 |
| 16k | n/a | n/a | n/a | 441.5 | 1620 |
| 32k | n/a | n/a | n/a | 362.7 | 1620 |
| 64k | n/a | n/a | n/a | 388.5 | 1616 |
| 128k | n/a | n/a | n/a | 407.5 | 1575 |

Decode energy per token, prose arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 877.2 | 1619 |
| 8k | n/a | n/a | n/a | 651.2 | 1619 |
| 16k | n/a | n/a | n/a | 717.2 | 1618 |
| 32k | n/a | n/a | n/a | 737.4 | 1604 |
| 64k | n/a | n/a | n/a | 669.7 | 1569 |
| 128k | n/a | n/a | n/a | 1084.7 | 1618 |

## Summary rows

Prefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.

| Sushi |  | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.8-Flash-Next-Sushi-STQ-2bpw** | Prefill | 4,208 | 4,098 | 4,018 | 3,993 | 3,948 | 3,104 |
|  | Decode | 271.1 | 298.6 | 215.0 | 279.8 | 258.6 | 243.9 |
| **Qwen3.8-Flash-Next-Sushi-STQ-2bpw (prose)** | Prefill | 3,895 | 3,910 | 3,795 | 3,806 | 3,795 | 2,980 |
|  | Decode | 99.4 | 129.5 | 129.6 | 125.0 | 136.2 | 96.9 |
