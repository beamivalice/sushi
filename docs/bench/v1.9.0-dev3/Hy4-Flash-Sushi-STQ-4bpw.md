# Hy4-Flash-Sushi-STQ-4bpw bench (Sushi 1.9.0-dev3)

Commit `59f6b4f1`, binary SHA-256 `fa8baa6ae9e3d4d5` (built 2026-12-03 03:54:15). Hardware: Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock `bench-dev3-hy4-flash-sushi-stq-4bpw`, 2026-12-03.

Server flags: defaults. Private SSD prefix cache, one model per server, no cooldown (a Mac Studio does not throttle).

GPU clock, sampled every 500 ms: median 1620 MHz, minimum 995 MHz over 435 busy samples; thermal pressure seen: Nominal, Moderate.

Protocol: token ids on `/v1/completions`, greedy, `ignore_eos`, 256 decoded tokens a sample (128 on prose). The code arm is one fixed seeded TypeScript corpus; the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. Each arm runs in turn on the same server: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on. The server idled 0 s between the arms (die not read).

## Decode (tok/s)

| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure | Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode | Prose MHz | Prose pressure | Prose / code |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| 4k | 156.4 | 160.7 | 156.8 | 156.8 | dfly2 | 1620 | Nominal | 65.1 | 67.0 | 65.8 | 65.8 | dfly2 | 1620 | Moderate | 0.42 |
| 8k | 148.5 | 145.4 | 144.0 | 145.4 | dfly2 | 1619 | Nominal | 99.8 | 97.1 | 97.4 | 97.4 | dfly2 | 1620 | Moderate | 0.67 |
| 16k | 112.2 | 114.6 | 112.8 | 112.8 | dfly2 | 1620 | Nominal | 71.8 | 73.8 | 71.8 | 71.8 | dfly2 | 1619 | Moderate | 0.64 |
| 32k | 109.4 | 110.7 | 109.7 | 109.7 | dfly2 | 1620 | Nominal | 73.3 | 72.7 | 74.9 | 73.3 | dfly2 | 1619 | Moderate | 0.67 |
| 64k | 89.7 | 90.4 | 91.2 | 90.4 | dfly2 | 1620 | Nominal | 66.6 | 67.8 | 68.3 | 67.8 | dfly2 | 1620 | Moderate | 0.75 |
| 128k | 123.8 | 124.1 | 122.2 | 123.8 | dfly2 | 1620 | Moderate | 64.9 | 64.3 | 64.5 | 64.5 | dfly2 | 1620 | Moderate | 0.52 |

## Prefill by window, code (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 1,982 | 9 | 2.11 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 1,930 | 4 | 2.19 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 1,977 | 6 | 4.20 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 1,945 | 9 | 4.26 | 1620 | Nominal | n/a | n/a | n/a | 74.2 | 1620 |
| 24,545 to 32,768 | 24,545 | 8,223 | 1,952 | 117 | 4.36 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 1,926 | 15 | 4.31 | 1620 | Nominal | n/a | n/a | n/a | 75.1 | 1620 |
| 40,929 to 49,152 | 40,929 | 8,223 | 1,930 | 77 | 4.36 | 1620 | Nominal | n/a | n/a | n/a | 75.2 | 1620 |
| 49,153 to 57,344 | 49,153 | 8,191 | 1,933 | 17 | 4.28 | 1620 | Nominal | n/a | n/a | n/a | 75.4 | 1620 |
| 57,313 to 65,536 | 57,313 | 8,223 | 1,915 | 125 | 4.46 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 1,885 | 30 | 4.42 | 1620 | Moderate | n/a | n/a | n/a | 76.7 | 1620 |
| 73,729 to 81,920 | 73,729 | 8,191 | 1,901 | 27 | 4.37 | 1620 | Moderate | n/a | n/a | n/a | 76.3 | 1620 |
| 81,889 to 90,112 | 81,889 | 8,223 | 1,875 | 127 | 4.54 | 1620 | Moderate | n/a | n/a | n/a | 77.6 | 1619 |
| 90,113 to 98,304 | 90,113 | 8,191 | 1,893 | 33 | 4.39 | 1620 | Moderate | n/a | n/a | n/a | 74.4 | 1620 |
| 98,273 to 106,496 | 98,273 | 8,223 | 1,874 | 124 | 4.54 | 1620 | Moderate | n/a | n/a | n/a | 77.6 | 1619 |
| 106,497 to 114,688 | 106,497 | 8,191 | 1,843 | 41 | 4.52 | 1620 | Moderate | n/a | n/a | n/a | 78.4 | 1620 |
| 114,657 to 122,880 | 114,657 | 8,223 | 1,838 | 150 | 4.65 | 1620 | Moderate | n/a | n/a | n/a | 79.0 | 1619 |
| 122,849 to 131,072 | 122,849 | 8,223 | 1,839 | 115 | 4.63 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |

## Prefill by window, prose (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 1,656 | 0 | 2.50 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 4,065 to 8,192 | 4,065 | 4,127 | 1,667 | 4 | 2.52 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 8,161 to 16,384 | 8,161 | 8,223 | 1,848 | 7 | 4.49 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 16,353 to 24,576 | 16,353 | 8,223 | 1,868 | 8 | 4.43 | 1620 | Moderate | n/a | n/a | n/a | 75.0 | 1618 |
| 24,545 to 32,768 | 24,545 | 8,223 | 1,862 | 74 | 4.52 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 32,737 to 40,960 | 32,737 | 8,223 | 1,863 | 12 | 4.45 | 1620 | Moderate | n/a | n/a | n/a | 75.4 | 1619 |
| 40,961 to 49,152 | 40,961 | 8,191 | 1,862 | 16 | 4.44 | 1620 | Moderate | n/a | n/a | n/a | 75.8 | 1618 |
| 49,153 to 57,344 | 49,153 | 8,191 | 1,891 | 15 | 4.37 | 1620 | Moderate | n/a | n/a | n/a | 75.4 | 1619 |
| 57,345 to 65,536 | 57,345 | 8,191 | 1,887 | 24 | 4.40 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 65,505 to 73,728 | 65,505 | 8,223 | 1,848 | 24 | 4.50 | 1620 | Moderate | n/a | n/a | n/a | 76.8 | 1619 |
| 73,697 to 81,920 | 73,697 | 8,223 | 1,826 | 110 | 4.64 | 1620 | Moderate | n/a | n/a | n/a | 77.7 | 1618 |
| 81,889 to 90,112 | 81,889 | 8,223 | 1,840 | 95 | 4.59 | 1620 | Moderate | n/a | n/a | n/a | 77.3 | 1618 |
| 90,113 to 98,304 | 90,113 | 8,191 | 1,833 | 39 | 4.54 | 1620 | Moderate | n/a | n/a | n/a | 76.9 | 1596 |
| 98,305 to 106,496 | 98,305 | 8,191 | 1,825 | 37 | 4.56 | 1620 | Moderate | n/a | n/a | n/a | 77.2 | 1601 |
| 106,497 to 114,688 | 106,497 | 8,191 | 1,804 | 36 | 4.61 | 1620 | Moderate | n/a | n/a | n/a | 78.1 | 1603 |
| 114,689 to 122,880 | 114,689 | 8,191 | 1,804 | 40 | 4.61 | 1620 | Moderate | n/a | n/a | n/a | 78.3 | 1604 |
| 122,881 to 131,072 | 122,881 | 8,191 | 1,797 | 47 | 4.65 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |

## Decode energy per token

Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat (its restore and short prefill included), beside its mean GPU MHz. GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.
CPU energy unavailable: the server is another process; --model loads it in this one.

Decode energy per token, code arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 642.9 | 1620 |
| 8k | n/a | n/a | n/a | 699.3 | 1619 |
| 16k | n/a | n/a | n/a | 844.2 | 1619 |
| 32k | n/a | n/a | n/a | 859.2 | 1620 |
| 64k | n/a | n/a | n/a | 1010.2 | 1619 |
| 128k | n/a | n/a | n/a | 824.6 | 1620 |

Decode energy per token, prose arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 1267.6 | 1618 |
| 8k | n/a | n/a | n/a | 960.3 | 1619 |
| 16k | n/a | n/a | n/a | 1178.3 | 1620 |
| 32k | n/a | n/a | n/a | 1188.8 | 1620 |
| 64k | n/a | n/a | n/a | 1238.4 | 1619 |
| 128k | n/a | n/a | n/a | 1332.1 | 1615 |

## Summary rows

Prefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.

| Sushi |  | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **Hy4-Flash-Sushi-STQ-4bpw** | Prefill | 1,982 | 1,930 | 1,977 | 1,952 | 1,915 | 1,839 |
|  | Decode | 156.8 | 145.4 | 112.8 | 109.7 | 90.4 | 123.8 |
| **Hy4-Flash-Sushi-STQ-4bpw (prose)** | Prefill | 1,656 | 1,667 | 1,848 | 1,862 | 1,887 | 1,797 |
|  | Decode | 65.8 | 97.4 | 71.8 | 73.3 | 67.8 | 64.5 |
