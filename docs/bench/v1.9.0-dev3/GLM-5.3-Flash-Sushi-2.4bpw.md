# GLM-5.3-Flash-Sushi-2.4bpw bench (Sushi 1.9.0-dev3)

Commit `59f6b4f1`, binary SHA-256 `fa8baa6ae9e3d4d5` (built 2026-12-03 03:54:15). Hardware: Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock `bench-dev3-glm-53-flash-sushi-24bpw`, 2026-12-03.

Server flags: defaults. Private SSD prefix cache, one model per server, no cooldown (a Mac Studio does not throttle).

GPU clock, sampled every 500 ms: median 1620 MHz, minimum 933 MHz over 680 busy samples; thermal pressure seen: Moderate.

Protocol: token ids on `/v1/completions`, greedy, `ignore_eos`, 256 decoded tokens a sample (128 on prose). The code arm is one fixed seeded TypeScript corpus; the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. Each arm runs in turn on the same server: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on. The server idled 0 s between the arms (die not read).

## Decode (tok/s)

| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure | Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode | Prose MHz | Prose pressure | Prose / code |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| 4k | 29.0 | 100.2 | 103.2 | 100.2 | dflash | 1620 | Moderate | 51.1 | 52.1 | 52.1 | 52.1 | dflash | 1620 | Moderate | 0.52 |
| 8k | 78.1 | 102.5 | 103.3 | 102.5 | dflash | 1620 | Moderate | 64.4 | 64.3 | 63.2 | 64.3 | dflash | 1620 | Moderate | 0.63 |
| 16k | 97.8 | 99.4 | 98.2 | 98.2 | dflash | 1620 | Moderate | 53.5 | 53.5 | 53.7 | 53.5 | dflash | 1620 | Moderate | 0.54 |
| 32k | 96.9 | 97.8 | 97.7 | 97.7 | dflash | 1620 | Moderate | 55.3 | 55.3 | 54.6 | 55.3 | dflash | 1620 | Moderate | 0.57 |
| 64k | 97.3 | 96.6 | 96.7 | 96.7 | dflash | 1620 | Moderate | 46.7 | 46.5 | 46.8 | 46.7 | dflash | 1620 | Moderate | 0.48 |
| 128k | 90.0 | 92.9 | 93.3 | 92.9 | dflash | 1620 | Moderate | 62.0 | 62.3 | 62.6 | 62.3 | dflash | 1620 | Moderate | 0.67 |

## Prefill by window, code (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 833 | 0 | 4.99 | 1610 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 4,064 to 8,192 | 4,064 | 4,128 | 1,268 | 24 | 3.34 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 8,160 to 16,384 | 8,160 | 8,224 | 1,314 | 28 | 6.36 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 16,352 to 24,576 | 16,352 | 8,224 | 1,337 | 39 | 6.24 | 1620 | Moderate | n/a | n/a | n/a | 101.4 | 1620 |
| 24,544 to 32,768 | 24,544 | 8,224 | 1,314 | 49 | 6.40 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 32,736 to 40,960 | 32,736 | 8,224 | 1,182 | 50 | 7.06 | 1620 | Moderate | n/a | n/a | n/a | 111.7 | 1619 |
| 40,928 to 49,152 | 40,928 | 8,224 | 1,151 | 60 | 7.26 | 1620 | Moderate | n/a | n/a | n/a | 114.8 | 1619 |
| 49,120 to 57,344 | 49,120 | 8,224 | 1,133 | 89 | 7.41 | 1620 | Moderate | n/a | n/a | n/a | 116.5 | 1609 |
| 57,312 to 65,536 | 57,312 | 8,224 | 1,097 | 75 | 7.65 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 65,504 to 73,728 | 65,504 | 8,224 | 1,066 | 84 | 7.86 | 1620 | Moderate | n/a | n/a | n/a | 122.8 | 1619 |
| 73,696 to 81,920 | 73,696 | 8,224 | 1,041 | 97 | 8.06 | 1620 | Moderate | n/a | n/a | n/a | 125.3 | 1620 |
| 81,888 to 90,112 | 81,888 | 8,224 | 1,027 | 93 | 8.16 | 1620 | Moderate | n/a | n/a | n/a | 127.7 | 1620 |
| 90,080 to 98,304 | 90,080 | 8,224 | 998 | 100 | 8.40 | 1620 | Moderate | n/a | n/a | n/a | 130.7 | 1620 |
| 98,272 to 106,496 | 98,272 | 8,224 | 977 | 119 | 8.60 | 1620 | Moderate | n/a | n/a | n/a | 133.6 | 1620 |
| 106,464 to 114,688 | 106,464 | 8,224 | 939 | 112 | 8.93 | 1620 | Moderate | n/a | n/a | n/a | 137.6 | 1620 |
| 114,656 to 122,880 | 114,656 | 8,224 | 952 | 124 | 8.82 | 1620 | Moderate | n/a | n/a | n/a | 134.5 | 1619 |
| 122,848 to 131,072 | 122,848 | 8,224 | 955 | 133 | 8.84 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |

## Prefill by window, prose (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 1,592 | 0 | 2.66 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 4,064 to 8,192 | 4,064 | 4,128 | 1,320 | 33 | 3.23 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 8,160 to 16,384 | 8,160 | 8,224 | 1,361 | 41 | 6.14 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 16,352 to 24,576 | 16,352 | 8,224 | 1,362 | 40 | 6.14 | 1620 | Moderate | n/a | n/a | n/a | 99.3 | 1619 |
| 24,544 to 32,768 | 24,544 | 8,224 | 1,370 | 50 | 6.12 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 32,736 to 40,960 | 32,736 | 8,224 | 1,210 | 70 | 6.93 | 1620 | Moderate | n/a | n/a | n/a | 108.4 | 1609 |
| 40,928 to 49,152 | 40,928 | 8,224 | 1,172 | 64 | 7.13 | 1620 | Moderate | n/a | n/a | n/a | 111.6 | 1619 |
| 49,120 to 57,344 | 49,120 | 8,224 | 1,143 | 103 | 7.36 | 1620 | Moderate | n/a | n/a | n/a | 114.1 | 1606 |
| 57,312 to 65,536 | 57,312 | 8,224 | 1,129 | 81 | 7.43 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |
| 65,504 to 73,728 | 65,504 | 8,224 | 1,096 | 80 | 7.64 | 1620 | Moderate | n/a | n/a | n/a | 119.2 | 1619 |
| 73,696 to 81,920 | 73,696 | 8,224 | 1,089 | 90 | 7.71 | 1620 | Moderate | n/a | n/a | n/a | 121.3 | 1619 |
| 81,888 to 90,112 | 81,888 | 8,224 | 1,069 | 94 | 7.85 | 1620 | Moderate | n/a | n/a | n/a | 123.7 | 1620 |
| 90,080 to 98,304 | 90,080 | 8,224 | 1,039 | 98 | 8.07 | 1620 | Moderate | n/a | n/a | n/a | 126.6 | 1620 |
| 98,272 to 106,496 | 98,272 | 8,224 | 1,015 | 107 | 8.27 | 1620 | Moderate | n/a | n/a | n/a | 129.5 | 1620 |
| 106,464 to 114,688 | 106,464 | 8,224 | 991 | 120 | 8.48 | 1620 | Moderate | n/a | n/a | n/a | 132.0 | 1620 |
| 114,656 to 122,880 | 114,656 | 8,224 | 968 | 122 | 8.68 | 1620 | Moderate | n/a | n/a | n/a | 134.4 | 1620 |
| 122,848 to 131,072 | 122,848 | 8,224 | 946 | 138 | 8.90 | 1620 | Moderate | n/a | n/a | n/a | n/a | n/a |

## Decode energy per token

Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat (its restore and short prefill included), beside its mean GPU MHz. GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.
CPU energy unavailable: the server is another process; --model loads it in this one.

Decode energy per token, code arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 1260.2 | 1620 |
| 8k | n/a | n/a | n/a | 1208.4 | 1619 |
| 16k | n/a | n/a | n/a | 1254.7 | 1620 |
| 32k | n/a | n/a | n/a | 1279.6 | 1619 |
| 64k | n/a | n/a | n/a | 1252.3 | 1620 |
| 128k | n/a | n/a | n/a | 1319.5 | 1582 |

Decode energy per token, prose arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 1967.2 | 1611 |
| 8k | n/a | n/a | n/a | 1562.8 | 1619 |
| 16k | n/a | n/a | n/a | 1866.8 | 1619 |
| 32k | n/a | n/a | n/a | 1811.7 | 1615 |
| 64k | n/a | n/a | n/a | 2086.7 | 1620 |
| 128k | n/a | n/a | n/a | 1713.4 | 1619 |

## Summary rows

Prefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.

| Sushi |  | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **GLM-5.3-Flash-Sushi-2.4bpw** | Prefill | 833 | 1,268 | 1,314 | 1,314 | 1,097 | 955 |
|  | Decode | 100.2 | 102.5 | 98.2 | 97.7 | 96.7 | 92.9 |
| **GLM-5.3-Flash-Sushi-2.4bpw (prose)** | Prefill | 1,592 | 1,320 | 1,361 | 1,370 | 1,129 | 946 |
|  | Decode | 52.1 | 64.3 | 53.5 | 55.3 | 46.7 | 62.3 |
