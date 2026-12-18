# NemoChonk-Nano-95B-A7B-Preview-Sushi bench (Sushi 1.11.0)

Commit `4db087fc`, binary SHA-256 `f7880d961665f30d` (built 2026-12-18 16:18:56). Hardware: Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock `bench-20261218-161856`, 2026-12-18.

Server flags: defaults. Private SSD prefix cache, one model per server, no cooldown (a Mac Studio does not throttle).

GPU clock, sampled every 500 ms: median 1608 MHz, minimum 1006 MHz over 190 busy samples; thermal pressure seen: Nominal.

Protocol: token ids on `/v1/completions`, greedy, `ignore_eos`, 256 decoded tokens a sample (128 on prose). The code arm is one fixed seeded TypeScript corpus; the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. Each arm runs in turn on the same server: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on. The server idled 0 s between the arms (die not read).

## Decode (tok/s)

| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure | Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode | Prose MHz | Prose pressure | Prose / code |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| 4k | 306.1 | 300.3 | 300.7 | 300.7 | mtp | 1575 | Nominal | 174.3 | 172.3 | 136.3 | 172.3 | mtp | 1583 | Nominal | 0.57 |
| 8k | 399.9 | 394.9 | 392.7 | 394.9 | mtp | 1569 | Nominal | 137.8 | 134.6 | 133.9 | 134.6 | mtp | 1603 | Nominal | 0.34 |
| 16k | 364.4 | 357.5 | 358.1 | 358.1 | mtp | 1572 | Nominal | 132.0 | 130.9 | 130.1 | 130.9 | mtp | 1586 | Nominal | 0.37 |
| 32k | 245.6 | 243.9 | 243.7 | 243.9 | mtp | 1613 | Nominal | 119.9 | 119.2 | 119.1 | 119.2 | mtp | 1597 | Nominal | 0.49 |
| 64k | 342.6 | 341.7 | 342.1 | 342.1 | mtp | 1566 | Nominal | 132.5 | 132.0 | 132.2 | 132.2 | mtp | 1584 | Nominal | 0.39 |
| 128k | 325.5 | 326.8 | 325.2 | 325.5 | mtp | 1562 | Nominal | 116.3 | 116.3 | 115.8 | 116.3 | mtp | 1567 | Nominal | 0.36 |

## Prefill by window, code (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 4,507 | 0 | 0.95 | 1613 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,064 to 8,192 | 4,064 | 4,128 | 4,167 | 21 | 1.05 | 1585 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,160 to 16,384 | 8,160 | 8,224 | 4,253 | 29 | 2.01 | 1613 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,352 to 24,576 | 16,352 | 8,224 | 4,169 | 44 | 2.05 | 1619 | Nominal | n/a | n/a | n/a | 30.9 | 1608 |
| 24,544 to 32,768 | 24,544 | 8,224 | 4,151 | 57 | 2.08 | 1613 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,736 to 40,960 | 32,736 | 8,224 | 4,011 | 65 | 2.15 | 1614 | Nominal | n/a | n/a | n/a | 32.3 | 1606 |
| 40,928 to 49,152 | 40,928 | 8,224 | 3,995 | 71 | 2.17 | 1620 | Nominal | n/a | n/a | n/a | 33.0 | 1603 |
| 49,120 to 57,344 | 49,120 | 8,224 | 3,930 | 80 | 2.21 | 1620 | Nominal | n/a | n/a | n/a | 33.6 | 1604 |
| 57,312 to 65,536 | 57,312 | 8,224 | 3,848 | 85 | 2.27 | 1616 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,504 to 73,728 | 65,504 | 8,224 | 3,751 | 90 | 2.32 | 1617 | Nominal | n/a | n/a | n/a | 34.9 | 1602 |
| 73,696 to 81,920 | 73,696 | 8,224 | 3,731 | 97 | 2.34 | 1620 | Nominal | n/a | n/a | n/a | 35.7 | 1603 |
| 81,888 to 90,112 | 81,888 | 8,224 | 3,651 | 102 | 2.40 | 1610 | Nominal | n/a | n/a | n/a | 36.4 | 1608 |
| 90,080 to 98,304 | 90,080 | 8,224 | 3,601 | 106 | 2.43 | 1614 | Nominal | n/a | n/a | n/a | 37.2 | 1617 |
| 98,272 to 106,496 | 98,272 | 8,224 | 3,537 | 111 | 2.48 | 1620 | Nominal | n/a | n/a | n/a | 37.7 | 1602 |
| 106,464 to 114,688 | 106,464 | 8,224 | 3,480 | 116 | 2.52 | 1620 | Nominal | n/a | n/a | n/a | 38.4 | 1608 |
| 114,656 to 122,880 | 114,656 | 8,224 | 3,425 | 123 | 2.57 | 1620 | Nominal | n/a | n/a | n/a | 39.1 | 1602 |
| 122,848 to 131,072 | 122,848 | 8,224 | 3,364 | 129 | 2.63 | 1619 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Prefill by window, prose (tok/s)

| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 to 4,096 | 0 | 4,096 | 4,572 | 0 | 0.93 | 1614 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 4,064 to 8,192 | 4,064 | 4,128 | 4,280 | 19 | 1.02 | 1611 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 8,160 to 16,384 | 8,160 | 8,224 | 4,319 | 30 | 1.97 | 1611 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 16,352 to 24,576 | 16,352 | 8,224 | 4,221 | 46 | 2.03 | 1619 | Nominal | n/a | n/a | n/a | 30.9 | 1608 |
| 24,544 to 32,768 | 24,544 | 8,224 | 4,196 | 58 | 2.06 | 1614 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 32,736 to 40,960 | 32,736 | 8,224 | 4,094 | 56 | 2.10 | 1620 | Nominal | n/a | n/a | n/a | 31.2 | 1617 |
| 40,928 to 49,152 | 40,928 | 8,224 | 3,993 | 68 | 2.16 | 1620 | Nominal | n/a | n/a | n/a | 32.9 | 1584 |
| 49,120 to 57,344 | 49,120 | 8,224 | 3,979 | 69 | 2.17 | 1620 | Nominal | n/a | n/a | n/a | 33.7 | 1613 |
| 57,312 to 65,536 | 57,312 | 8,224 | 3,885 | 77 | 2.23 | 1616 | Nominal | n/a | n/a | n/a | n/a | n/a |
| 65,504 to 73,728 | 65,504 | 8,224 | 3,808 | 80 | 2.28 | 1615 | Nominal | n/a | n/a | n/a | 35.2 | 1616 |
| 73,696 to 81,920 | 73,696 | 8,224 | 3,768 | 88 | 2.31 | 1614 | Nominal | n/a | n/a | n/a | 36.0 | 1616 |
| 81,888 to 90,112 | 81,888 | 8,224 | 3,705 | 91 | 2.35 | 1620 | Nominal | n/a | n/a | n/a | 36.6 | 1616 |
| 90,080 to 98,304 | 90,080 | 8,224 | 3,613 | 103 | 2.42 | 1605 | Nominal | n/a | n/a | n/a | 37.0 | 1579 |
| 98,272 to 106,496 | 98,272 | 8,224 | 3,585 | 105 | 2.44 | 1612 | Nominal | n/a | n/a | n/a | 38.0 | 1616 |
| 106,464 to 114,688 | 106,464 | 8,224 | 3,501 | 104 | 2.49 | 1620 | Nominal | n/a | n/a | n/a | 38.7 | 1616 |
| 114,656 to 122,880 | 114,656 | 8,224 | 3,461 | 113 | 2.53 | 1614 | Nominal | n/a | n/a | n/a | 39.2 | 1600 |
| 122,848 to 131,072 | 122,848 | 8,224 | 3,390 | 116 | 2.59 | 1615 | Nominal | n/a | n/a | n/a | n/a | n/a |

## Decode energy per token

Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat (its restore and short prefill included), beside its mean GPU MHz. GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.
CPU energy unavailable: the server is another process; --model loads it in this one.

Decode energy per token, code arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 351.5 | 1591 |
| 8k | n/a | n/a | n/a | 279.8 | 1579 |
| 16k | n/a | n/a | n/a | 307.9 | 1585 |
| 32k | n/a | n/a | n/a | 408.9 | 1584 |
| 64k | n/a | n/a | n/a | 322.5 | 1581 |
| 128k | n/a | n/a | n/a | 330.4 | 1565 |

Decode energy per token, prose arm (median of the rung's samples):

| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |
|---|---:|---:|---:|---:|---:|
| 4k | n/a | n/a | n/a | 590.6 | 1595 |
| 8k | n/a | n/a | n/a | 694.0 | 1608 |
| 16k | n/a | n/a | n/a | 695.9 | 1587 |
| 32k | n/a | n/a | n/a | 705.8 | 1588 |
| 64k | n/a | n/a | n/a | 677.3 | 1589 |
| 128k | n/a | n/a | n/a | 727.8 | 1575 |

## Summary rows

Prefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.

| Sushi |  | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **NemoChonk-Nano-95B-A7B-Preview-Sushi** | Prefill | 4,507 | 4,167 | 4,253 | 4,151 | 3,848 | 3,364 |
|  | Decode | 300.7 | 394.9 | 358.1 | 243.9 | 342.1 | 325.5 |
| **NemoChonk-Nano-95B-A7B-Preview-Sushi (prose)** | Prefill | 4,572 | 4,280 | 4,319 | 4,196 | 3,885 | 3,390 |
|  | Decode | 172.3 | 134.6 | 130.9 | 119.2 | 132.2 | 116.3 |
