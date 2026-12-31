# NemoChonk-Nano-95B-A7B-Preview-Sushi bench (Sushi 2.0.0)

Commit `90f5b2e6`, binary SHA-256 `44ee188dd4333aaa` (built 2026-12-31 09:24:43). Hardware: Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock `bench-v200-chonk-nano`, 2026-12-31.

Server flags: defaults. Private SSD prefix cache, one model per server, no cooldown (a Mac Studio does not throttle).

GPU clock, sampled every 500 ms: median 1617 MHz, minimum 1319 MHz over 159 busy samples; thermal pressure seen: Nominal.

Protocol: token ids on `/v1/completions`, greedy, `ignore_eos`, 256 decoded tokens a sample (128 on prose). The code arm is one fixed seeded TypeScript corpus; the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. Each arm runs in turn on the same server: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on. The server idled 0 s between the arms (die not read).

## Decode (tok/s)

| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure | Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode | Prose MHz | Prose pressure | Prose / code |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| 4k | 301.5 | 303.4 | 300.7 | 301.5 | mtp | 1618 | Nominal | 163.2 | 164.1 | 163.7 | 163.7 | mtp | 1615 | Nominal | 0.54 |
| 8k | 381.6 | 382.0 | 381.2 | 381.6 | mtp | 1618 | Nominal | 127.9 | 126.3 | 127.9 | 127.9 | mtp | 1617 | Nominal | 0.34 |
| 16k | 406.3 | 398.0 | 401.9 | 401.9 | mtp | 1613 | Nominal | 133.0 | 132.0 | 133.8 | 133.0 | mtp | 1619 | Nominal | 0.33 |
| 32k | 238.0 | 247.2 | 241.1 | 241.1 | mtp | 1617 | Nominal | 120.3 | 121.4 | 120.7 | 120.7 | mtp | 1616 | Nominal | 0.50 |
| 64k | 297.0 | 301.8 | 298.5 | 298.5 | mtp | 1615 | Nominal | 123.1 | 122.6 | 120.5 | 122.6 | mtp | 1616 | Nominal | 0.41 |
| 128k | 269.1 | 270.2 | 268.3 | 269.1 | mtp | 1612 | Nominal | 135.5 | 137.2 | 137.2 | 137.2 | mtp | 1617 | Nominal | 0.51 |

## Prefill by window, code (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 5,473 | 0 | 0.77 | 1618 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,095 to 8,192 | 4,095 | 4,097 | 5,387 | 1 | 0.78 | 1614 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,191 to 16,384 | 8,191 | 8,193 | 5,436 | 3 | 1.53 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,383 to 24,576 | 16,383 | 8,193 | 5,247 | 4 | 1.59 | 1613 | Nominal | n/a | n/a | n/a | 24.3 | 1582 |
| 24,575 to 32,768 | 24,575 | 8,193 | 5,213 | 4 | 1.61 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,767 to 40,960 | 32,767 | 8,193 | 5,077 | 6 | 1.64 | 1617 | Nominal | n/a | n/a | n/a | 25.7 | 1619 |
| 40,959 to 49,152 | 40,959 | 8,193 | 4,957 | 9 | 1.69 | 1620 | Nominal | n/a | n/a | n/a | 26.2 | 1618 |
| 49,151 to 57,344 | 49,151 | 8,193 | 4,797 | 8 | 1.74 | 1620 | Nominal | n/a | n/a | n/a | 26.4 | 1582 |
| 57,343 to 65,536 | 57,343 | 8,193 | 4,747 | 13 | 1.78 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,535 to 73,728 | 65,535 | 8,193 | 4,655 | 8 | 1.79 | 1620 | Nominal | n/a | n/a | n/a | 27.7 | 1618 |
| 73,727 to 81,920 | 73,727 | 8,193 | 4,507 | 11 | 1.85 | 1605 | Nominal | n/a | n/a | n/a | 27.9 | 1582 |
| 81,919 to 90,112 | 81,919 | 8,193 | 4,503 | 12 | 1.86 | 1620 | Nominal | n/a | n/a | n/a | 28.4 | 1619 |
| 90,111 to 98,304 | 90,111 | 8,193 | 4,417 | 9 | 1.90 | 1610 | Nominal | n/a | n/a | n/a | 28.7 | 1611 |
| 98,303 to 106,496 | 98,303 | 8,193 | 4,269 | 11 | 1.96 | 1620 | Nominal | n/a | n/a | n/a | 29.7 | 1619 |
| 106,495 to 114,688 | 106,495 | 8,193 | 4,186 | 13 | 2.00 | 1620 | Nominal | n/a | n/a | n/a | 30.2 | 1619 |
| 114,687 to 122,880 | 114,687 | 8,193 | 4,084 | 13 | 2.05 | 1616 | Nominal | n/a | n/a | n/a | 30.8 | 1619 |
| 122,879 to 131,072 | 122,879 | 8,193 | 4,024 | 15 | 2.11 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Prefill by window, prose (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 5,520 | 0 | 0.76 | 1613 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,095 to 8,192 | 4,095 | 4,097 | 5,413 | 3 | 0.78 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,191 to 16,384 | 8,191 | 8,193 | 5,506 | 2 | 1.51 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,383 to 24,576 | 16,383 | 8,193 | 5,375 | 2 | 1.54 | 1618 | Nominal | n/a | n/a | n/a | 24.9 | 1619 |
| 24,575 to 32,768 | 24,575 | 8,193 | 5,233 | 3 | 1.59 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,767 to 40,960 | 32,767 | 8,193 | 5,110 | 5 | 1.63 | 1614 | Nominal | n/a | n/a | n/a | 26.0 | 1619 |
| 40,959 to 49,152 | 40,959 | 8,193 | 5,011 | 5 | 1.66 | 1618 | Nominal | n/a | n/a | n/a | 26.4 | 1619 |
| 49,151 to 57,344 | 49,151 | 8,193 | 4,899 | 6 | 1.70 | 1620 | Nominal | n/a | n/a | n/a | 26.9 | 1619 |
| 57,343 to 65,536 | 57,343 | 8,193 | 4,748 | 6 | 1.77 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,535 to 73,728 | 65,535 | 8,193 | 4,689 | 7 | 1.81 | 1620 | Nominal | n/a | n/a | n/a | 27.9 | 1619 |
| 73,727 to 81,920 | 73,727 | 8,193 | 4,550 | 8 | 1.84 | 1620 | Nominal | n/a | n/a | n/a | 28.5 | 1619 |
| 81,919 to 90,112 | 81,919 | 8,193 | 4,417 | 8 | 1.87 | 1551 | Nominal | n/a | n/a | n/a | 28.7 | 1586 |
| 90,111 to 98,304 | 90,111 | 8,193 | 4,367 | 12 | 1.92 | 1617 | Nominal | n/a | n/a | n/a | 29.5 | 1619 |
| 98,303 to 106,496 | 98,303 | 8,193 | 4,292 | 12 | 1.95 | 1620 | Nominal | n/a | n/a | n/a | 29.9 | 1619 |
| 106,495 to 114,688 | 106,495 | 8,193 | 4,199 | 12 | 1.99 | 1620 | Nominal | n/a | n/a | n/a | 30.5 | 1619 |
| 114,687 to 122,880 | 114,687 | 8,193 | 4,206 | 12 | 1.99 | 1614 | Nominal | n/a | n/a | n/a | 30.3 | 1618 |
| 122,879 to 131,072 | 122,879 | 8,193 | 4,039 | 15 | 2.09 | 1620 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Decode energy per token

Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat (its restore and short prefill included), beside its mean GPU MHz. GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.
CPU energy unavailable: the server is another process; --model loads it in this one.

Decode energy per token, code arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 352.7 | 1619 |
| 8k | n/a | n/a | n/a | 245.8 | 1620 |
| 16k | n/a | n/a | n/a | 275.6 | 1617 |
| 32k | n/a | n/a | n/a | 414.2 | 1619 |
| 64k | n/a | n/a | n/a | 355.7 | 1617 |
| 128k | n/a | n/a | n/a | 391.2 | 1612 |

Decode energy per token, prose arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 591.0 | 1620 |
| 8k | n/a | n/a | n/a | 742.7 | 1594 |
| 16k | n/a | n/a | n/a | 695.7 | 1598 |
| 32k | n/a | n/a | n/a | 768.2 | 1616 |
| 64k | n/a | n/a | n/a | 755.4 | 1619 |
| 128k | n/a | n/a | n/a | 661.6 | 1585 |

## Summary rows

Prefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.

| Sushi |  | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **NemoChonk-Nano-95B-A7B-Preview-Sushi** | Prefill | 5,473 | 5,387 | 5,436 | 5,213 | 4,747 | 4,024 |
|  | Decode | 301.5 | 381.6 | 401.9 | 241.1 | 298.5 | 269.1 |
| **NemoChonk-Nano-95B-A7B-Preview-Sushi (prose)** | Prefill | 5,520 | 5,413 | 5,506 | 5,233 | 4,748 | 4,039 |
|  | Decode | 163.7 | 127.9 | 133.0 | 120.7 | 122.6 | 137.2 |
