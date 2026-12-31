# NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw bench (Sushi 2.0.0)

Commit `90f5b2e6`, binary SHA-256 `44ee188dd4333aaa` (built 2026-12-31 09:24:43). Hardware: Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock `bench-v200-chonk-flash`, 2026-12-31.

Server flags: defaults. Private SSD prefix cache, one model per server, no cooldown (a Mac Studio does not throttle).

GPU clock, sampled every 500 ms: median 1620 MHz, minimum 1275 MHz over 417 busy samples; thermal pressure seen: Nominal, Moderate, Heavy.

Protocol: token ids on `/v1/completions`, greedy, `ignore_eos`, 256 decoded tokens a sample (128 on prose). The code arm is one fixed seeded TypeScript corpus; the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. Each arm runs in turn on the same server: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on. The server idled 0 s between the arms (die not read).

## Decode (tok/s)

| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure | Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode | Prose MHz | Prose pressure | Prose / code |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| 4k | 104.8 | 105.3 | 105.0 | 105.0 | mtp | 1620 | Nominal | 62.7 | 63.2 | 63.5 | 63.2 | mtp | 1611 | Heavy | 0.60 |
| 8k | 103.7 | 103.6 | 103.6 | 103.6 | mtp | 1620 | Nominal | 82.4 | 83.2 | 83.4 | 83.2 | mtp | 1610 | Heavy | 0.80 |
| 16k | 109.7 | 109.6 | 109.9 | 109.7 | mtp | 1620 | Nominal | 62.5 | 63.8 | 65.3 | 63.8 | mtp | 1601 | Heavy | 0.58 |
| 32k | 95.9 | 96.3 | 96.8 | 96.3 | mtp | 1620 | Nominal | 55.9 | 55.6 | 52.9 | 55.6 | mtp | 1617 | Heavy | 0.58 |
| 64k | 108.9 | 109.3 | 108.0 | 108.9 | mtp | 1620 | Nominal | 57.0 | 59.6 | 60.4 | 59.6 | mtp | 1616 | Heavy | 0.55 |
| 128k | 104.6 | 104.5 | 103.7 | 104.5 | mtp | 1612 | Heavy | 53.9 | 55.4 | 54.8 | 54.8 | mtp | 1620 | Heavy | 0.52 |

## Prefill by window, code (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 1,931 | 0 | 2.16 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,095 to 8,192 | 4,095 | 4,097 | 1,910 | 7 | 2.19 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,191 to 16,384 | 8,191 | 8,193 | 1,874 | 6 | 4.43 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,383 to 24,576 | 16,383 | 8,193 | 1,853 | 4 | 4.46 | 1620 | Nominal | n/a | n/a | n/a | 67.2 | 1619 |
| 24,575 to 32,768 | 24,575 | 8,193 | 1,817 | 7 | 4.56 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,767 to 40,960 | 32,767 | 8,193 | 1,766 | 8 | 4.68 | 1620 | Nominal | n/a | n/a | n/a | 72.1 | 1619 |
| 40,959 to 49,152 | 40,959 | 8,193 | 1,727 | 9 | 4.79 | 1620 | Nominal | n/a | n/a | n/a | 73.2 | 1611 |
| 49,151 to 57,344 | 49,151 | 8,193 | 1,695 | 11 | 4.88 | 1620 | Nominal | n/a | n/a | n/a | 74.7 | 1616 |
| 57,343 to 65,536 | 57,343 | 8,193 | 1,667 | 13 | 4.98 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,535 to 73,728 | 65,535 | 8,193 | 1,636 | 16 | 5.06 | 1620 | Nominal | n/a | n/a | n/a | 77.4 | 1619 |
| 73,727 to 81,920 | 73,727 | 8,193 | 1,614 | 16 | 5.13 | 1620 | Nominal | n/a | n/a | n/a | 78.6 | 1619 |
| 81,919 to 90,112 | 81,919 | 8,193 | 1,568 | 18 | 5.28 | 1620 | Moderate | n/a | n/a | n/a | 80.0 | 1616 |
| 90,111 to 98,304 | 90,111 | 8,193 | 1,543 | 19 | 5.40 | 1620 | Moderate | n/a | n/a | n/a | 81.4 | 1620 |
| 98,303 to 106,496 | 98,303 | 8,193 | 1,519 | 24 | 5.46 | 1616 | Heavy | n/a | n/a | n/a | 81.8 | 1614 |
| 106,495 to 114,688 | 106,495 | 8,193 | 1,515 | 23 | 5.47 | 1620 | Heavy | n/a | n/a | n/a | 83.2 | 1619 |
| 114,687 to 122,880 | 114,687 | 8,193 | 1,477 | 25 | 5.61 | 1620 | Heavy | n/a | n/a | n/a | 85.1 | 1619 |
| 122,879 to 131,072 | 122,879 | 8,193 | 1,451 | 27 | 5.98 | 1620 | Heavy | n/a | n/a | n/a | n/a | n/a |

## Prefill by window, prose (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 1,883 | 0 | 2.21 | 1591 | Heavy | n/a | n/a | n/a | n/a | n/a |
| 4,095 to 8,192 | 4,095 | 4,097 | 1,853 | 3 | 2.25 | 1610 | Heavy | n/a | n/a | n/a | n/a | n/a |
| 8,191 to 16,384 | 8,191 | 8,193 | 1,800 | 4 | 4.60 | 1616 | Heavy | n/a | n/a | n/a | n/a | n/a |
| 16,383 to 24,576 | 16,383 | 8,193 | 1,767 | 4 | 4.68 | 1620 | Heavy | n/a | n/a | n/a | 71.1 | 1610 |
| 24,575 to 32,768 | 24,575 | 8,193 | 1,743 | 6 | 4.75 | 1620 | Heavy | n/a | n/a | n/a | n/a | n/a |
| 32,767 to 40,960 | 32,767 | 8,193 | 1,536 | 8 | 5.38 | 1451 | Heavy | n/a | n/a | n/a | 56.1 | 1463 |
| 40,959 to 49,152 | 40,959 | 8,193 | 1,439 | 10 | 5.75 | 1384 | Heavy | n/a | n/a | n/a | 53.8 | 1393 |
| 49,151 to 57,344 | 49,151 | 8,193 | 1,473 | 10 | 5.61 | 1484 | Heavy | n/a | n/a | n/a | 58.9 | 1457 |
| 57,343 to 65,536 | 57,343 | 8,193 | 1,398 | 15 | 5.92 | 1450 | Heavy | n/a | n/a | n/a | n/a | n/a |
| 65,535 to 73,728 | 65,535 | 8,193 | 1,594 | 16 | 5.19 | 1620 | Heavy | n/a | n/a | n/a | 78.3 | 1616 |
| 73,727 to 81,920 | 73,727 | 8,193 | 1,569 | 18 | 5.28 | 1620 | Heavy | n/a | n/a | n/a | 79.6 | 1619 |
| 81,919 to 90,112 | 81,919 | 8,193 | 1,530 | 23 | 5.42 | 1620 | Heavy | n/a | n/a | n/a | 81.2 | 1607 |
| 90,111 to 98,304 | 90,111 | 8,193 | 1,503 | 22 | 5.72 | 1620 | Heavy | n/a | n/a | n/a | 83.1 | 1618 |
| 98,303 to 106,496 | 98,303 | 8,193 | 1,486 | 20 | 5.80 | 1620 | Heavy | n/a | n/a | n/a | 83.7 | 1618 |
| 106,495 to 114,688 | 106,495 | 8,193 | 1,455 | 28 | 5.70 | 1620 | Heavy | n/a | n/a | n/a | 84.9 | 1607 |
| 114,687 to 122,880 | 114,687 | 8,193 | 1,438 | 27 | 5.78 | 1620 | Heavy | n/a | n/a | n/a | 86.1 | 1619 |
| 122,879 to 131,072 | 122,879 | 8,193 | 1,422 | 28 | 5.86 | 1620 | Heavy | n/a | n/a | n/a | n/a | n/a |

## Decode energy per token

Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat (its restore and short prefill included), beside its mean GPU MHz. GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.
CPU energy unavailable: the server is another process; --model loads it in this one.

Decode energy per token, code arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 1302.3 | 1612 |
| 8k | n/a | n/a | n/a | 1317.3 | 1614 |
| 16k | n/a | n/a | n/a | 1257.8 | 1620 |
| 32k | n/a | n/a | n/a | 1370.7 | 1619 |
| 64k | n/a | n/a | n/a | 1261.1 | 1619 |
| 128k | n/a | n/a | n/a | 1257.5 | 1605 |

Decode energy per token, prose arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 2099.4 | 1611 |
| 8k | n/a | n/a | n/a | 1642.1 | 1617 |
| 16k | n/a | n/a | n/a | 1904.3 | 1578 |
| 32k | n/a | n/a | n/a | 2249.8 | 1585 |
| 64k | n/a | n/a | n/a | 2215.6 | 1596 |
| 128k | n/a | n/a | n/a | 2433.0 | 1619 |

## Summary rows

Prefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.

| Sushi |  | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw** | Prefill | 1,931 | 1,910 | 1,874 | 1,817 | 1,667 | 1,451 |
|  | Decode | 105.0 | 103.6 | 109.7 | 96.3 | 108.9 | 104.5 |
| **NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw (prose)** | Prefill | 1,883 | 1,853 | 1,800 | 1,743 | 1,398 | 1,422 |
|  | Decode | 63.2 | 83.2 | 63.8 | 55.6 | 59.6 | 54.8 |
