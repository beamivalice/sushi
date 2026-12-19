# GPU power and clock on the M5 Max

How GPU power ceilings and clocks affect tok/s and energy numbers on the M5 Max, measured to interpret bench readings.
**Sushi never limits GPU power or clock**: nothing here is a setting, flag, or default.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [energy per token](process-measurement.md#energy-per-token),
[perf-baselines](perf-baselines.md).

## Efficiency drops at every clock step

`m5gpu` (`github.com/beamivalice/m5gpu`, `13ebed8`) sets a GPU power limit via the `AGXAccelerator` driver node and
times a 4096 x 4096 FP32 matmul at each ceiling (M5 Max, 40-core GPU, macOS 26.5):

| limit | clock | power | GFLOPS | GFLOPS/W |
|---|---:|---:|---:|---:|
| 25 W | 989 MHz | 25.0 W | 1664 | 66.6 |
| 40 W | 1238 MHz | 40.0 W | 2087 | 52.2 |
| 60 W | 1428 MHz | 60.0 W | 2421 | 40.3 |
| 70 W | 1495 MHz | 70.0 W | 2556 | 36.5 |
| 80 W | 1546 MHz | 80.1 W | 2642 | 33.0 |
| none | 1620 MHz | 96.6 W | 2761 | 28.6 |

From 70 W to 80 W, throughput rises 3.4% while energy per unit of work rises 10.6%; the final 6.5 W buy 0.6%. GPU
joules/token therefore mostly report where on this curve a run sat: a path that keeps the GPU busier clocks higher,
runs faster, and reads worse per token. That is why GPU joules/token never judge a change (`AGENTS.md`, Landing perf).

## macOS moves the ceiling dynamically

Read from `MaxGPUAbsolutePower`, `FilteredGPUPower` (no root), and GPU P-state residency (`2026-11-11`, macOS 27.0
`26A428`, `main` `47d434f0`, DeepSeek-V4.1-Flash STQ 1.75bpw, `--ssd-budget-gb 108`, AC power, fans max, boot 49 °C,
GPU lock, quiet box):

- Idle limit: `181.8 W`. During decode: `67.9 W` while drawing `64–67 W` at `80–83 °C` die (running just under the
  OS-set ceiling).
- Decode spent `3–8%` of active time at top clock (`1620 MHz`); mean active clock was `1540–1560 MHz`.
- Right after a 4k prefill the ceiling read `30.6 W` once, then returned to `181.8 W` at idle.

## Measured limits below the ceiling (60 W and 45 W)

Paired loads with identical request order (greedy and seeded sampled replies byte-identical across all three loads);
each power limit was written at idle before its load:

| request | no limit (tok/s, GPU W, clock) | 60 W (tok/s, GPU W, clock; delta) | 45 W (tok/s, GPU W, clock, die; delta) |
|---|---|---|---|
| greedy 384 tok, #1 | 69.8, 66.5 W, 1561 MHz | 68.7, 60.2 W, 1521 MHz (`-1.6%` tok/s, `-9.5%` W) | 64.0, 45.8 W, 1378 MHz, 71 °C (`-8.3%` tok/s, `-31%` W) |
| greedy 384 tok, #2 | 72.2, 64.4 W, 1539 MHz | 71.3, 60.0 W, 1512 MHz (`-1.2%` tok/s, `-6.8%` W) | 65.0, 45.0 W, 1368 MHz, 73 °C (`-10.0%` tok/s, `-30%` W) |
| sampled 256 tok, seed 7 | 53.1, 63.9 W, 1559 MHz | 52.6, 59.7 W, 1531 MHz (`-0.9%` tok/s, `-6.6%` W) | 49.3, 44.8 W, 1395 MHz, 75 °C (`-7.2%` tok/s, `-30%` W) |
| cold prefill, 3893 tok | 987, 55.7 W, 1537 MHz | 977, 50.9 W, 1494 MHz (`-1.0%` tok/s, `-8.6%` W) | 962, 40.7 W, 1358 MHz, 75 °C (`-2.6%` tok/s, `-27%` W) |

- Greedy cells vary ~1% between loads with nothing changed, so the 60 W tok/s deltas sit near single-load noise while
  the power deltas do not. At 45 W the die ran `8–9 °C` cooler (`71–75 °C` vs `80–83 °C`).
- A written limit is a temporary ceiling, not a sticky setting: on macOS 27.0 (`26A428`), `60 W` held through decode
  and was overwritten to `30.6 W` by macOS after prefill; `45 W` held for its full load; `80 W` written during decode
  and `40 W` written after an OS rewrite never read back. (The same tool held every sweep limit on macOS 26.5.)

## Takeaways

- Near the ceiling, ~1% of tok/s costs 7–9% of GPU watts. A GPU-energy delta of that size between builds is a clock
  position inside tok/s noise: record it, never chase it.
- Peak speed follows a thermal ceiling macOS moves dynamically, so recorded tok/s carries boot temperature, fan state,
  and macOS build ([cool the box](process-measurement.md#4b-cool-the-box-before-a-bench)).
- Judge changes by engine-controlled work: host CPU joules, instructions, dispatches, command buffers, and bytes per
  token.
- Not measured: 40 W and 25 W ceilings (did not stick on 26A428), long context, other models.
