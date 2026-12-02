# Performance baselines

The recorded speed numbers for the served packs on this box, the roofline they are
judged against, and the levers already ruled out. Before any A/B, find the matching baseline here and INHERIT it
(Team process in CLAUDE.md); every new number lands here, with its commit, binary stamp, QoS and lock, in the same
landing.

Index: [CLAUDE.md](../CLAUDE.md#docs-index). Related: [quality-kld](quality-kld.md),
[engine-kernels](engine-kernels.md), [engine-exl3-experts](engine-exl3-experts.md),
`benchmarks.md` (release columns).

Per architecture: [qwen4-perf](qwen4-perf.md), [mimo2-perf](mimo2-perf.md), [glm5-perf](glm5-perf.md), [dsv41-arch](dsv41-arch.md), [hy4-flash-arch](hy4-flash-arch.md). This file holds
the method, the roofline, the EXL3 kernel timings shared across architectures, Cooler/DeepSeek/Hy4 baselines, and the release ladders.

## How to read these tables

- Box: M5 Max 128 GB (`Mac17,6`), macOS 27, AC power; the desktop takes a small share of the GPU under every cell.
- Only same-session, same-methodology cells compare. MTP cells are variance (sample across boots). Absolute numbers
  drift up to 15% between sessions with no code change (one K3 pack's no-MTP decode read 58.6 and 54.8 in two
  sessions).
- Tools: `./tests/bench.sh` / llmprobe `--bench-only --full` (median of 3 per rung); `/bench` skill for methodology.
- Every row names its binary commit. A row without one is history, not a baseline.
- Historical commands in older entries invoke since-deprecated `--ssd-budget-gb` or removed `--prefill-chunk` flags as recorded at those commits; all recorded numbers, dates, hardware, and SHAs are preserved verbatim.

## Roofline

Measured peaks (historical legacy-MLX stamp: mlx 0.32.2, binary `a73713d`; Sushi Cooler is now primary and `lib/mlx-src` is pinned at `v0.32.3`):

| probe | median | best |
|---|---|---|
| streaming read kernel, 1 GiB | 538 GB/s | 558 GB/s |
| streaming read kernel, 64-256 MiB | 519-528 GB/s | 536-556 GB/s |
| copy (read+write) | 547 GB/s | |
| bf16 GEMV 16x(16384x4096) | 560 GB/s | |
| bf16 GEMM 4096 / 8192 | 45 / 51 TFLOPS | 59 / 62 TFLOPS |

The chip is a 600 GB/s class part that delivers ~530-557 GB/s to a read kernel. Decode ceilings below use 600 GB/s,
so real ceilings are ~10% lower.

| pack | bytes per decoded token | ceiling at 600 GB/s | measured | share |
|---|---|---|---|---|
| Flash-Next MCG K3 | 5.58 GB (trunk 4.01 affine-8, lm_head 0.66, routed 0.91) | 107 tok/s | 61.8 | 58% |

## Upstream comparison (decided: no rebase)

- Rebased onto upstream vs main 6755ff2 on the MCG K3 pack, interleaved: MTP
  decode 88.2/81.9 vs 82.0/83.1, MTP off 62.1 vs 60.4, prefill 1643 vs 1598: neutral. Four streams with MTP: 85
  aggregate both ways (our merged-verify decline past width one holds).
- kv8 A/B on the affine 4/8 pack: upstream's `qkvAttnMppKernel` engaged
  zero times (QSA caps keys at 2048); all differences were run-to-run and spec variance.
- Decision: main stays; upstream's kv8 attention kernel and grouped MTP are cherry-pick candidates later, each with
  its own certification.

<a id="exl3-decode-layout"></a>
## EXL3 decode GEMV layout (two tiles per threadgroup)

The lane-funnel decode GEMVs (n40 MiMo, n48 Flash-Next) take two output tiles per threadgroup, two k-tiles per
iteration with both loads issued first, and pointer bumps; outputs bit-identical (see
[engine-exl3-experts](engine-exl3-experts.md#kernels)). Kernel microbench: 47 chained dispatches per round, arms
interleaved, median net of a null chain, `taskpolicy -a`, lock `exl3-decode-layout`; base = the served kernels,
recorded in the research run, new arm with sources read verbatim from the commit.

| geometry, kernel | rows 1 | rows 2 | rows 4 | rows 8 |
|---|---|---|---|---|
| Flash-Next pair (E=512, in-process old arm) | 43.9 → 36.6 | | 133.0 → 98.7 | |
| Flash-Next fused-mid down (in-process old arm) | 59.2 → 44.2 | | 95.4 → 65.9 | |

One tile per threadgroup with the unroll and pointer bumps reads the same as two on the Flash-Next pair at one row
(35.7 us) but loses at four rows (107.2) and on the fused-mid down (54.1 / 86.0), whose SwiGLU prepare two tiles
share: one policy, two tiles.

Live, llmprobe `--bench-only`, no MTP, one boot per arm, `taskpolicy -a`, lock `exl3-decode-layout`, greedy
200-token chat completion byte-identical between the arms of each pair:

| pack, flags | base | new | decode | prefill 2k |
|---|---|---|---|---|
| Flash-Next MCG K3, kv off, ctx 65536 | 61.8 recorded (28d7fab, `--full`) | this change on c4f3f7a (aff4f85) | 61.8 → 66.2 | 1763 → 1845 |

<a id="exl3-rate-generic"></a>
## EXL3 readers for every rate (Sushi-2.6bpw n42, MiMo Sushi-2.25bpw n36)

Before this change, only n40 and n48 read through the lane funnel. Every other rate decoded through the generic window
reader at one tile per threadgroup, including Sushi-2.6bpw (n42) and the shipped MiMo pack (n36). MiMo's prepared mid,
grouped verify rows and GPU window metadata were also gated on n40. Every rate below K4 now takes the funnel
([engine-exl3-experts](engine-exl3-experts.md#format-as-the-engine-sees-it)), and outputs are bit-identical.

Setup: M5 Max 128 GB, 2026-09-27. Base 7ad2f407; new = this change (branch commit 49aad597); both ReleaseFast.
`taskpolicy -a`, GPU lock `exl3-n42`, fans at max, box otherwise idle.

Kernel microbench, us per step:
- 47 chained steps; a copy kernel makes each step wait on the last, and every step draws fresh routing.
- Arms interleaved in one process, median of 11, net of the copy-only chain.

| geometry, kernel | rows 1 | rows 2 | rows 4 | rows 8 |
|---|---|---|---|---|
| Flash-Next n42 pair GEMV (E=512) | 55.8 → 34.6 | 103.5 → 58.3 | 198.9 → 110.7 | 389.1 → 213.1 |
| Flash-Next n42 fused-mid down | 32.0 → 20.3 | 59.2 → 36.9 | 112.1 → 68.9 | 218.7 → 133.1 |
| Flash-Next n42 MoE layer | 94.1 → 59.5 | 172.3 → 100.4 | 329.2 → 188.3 | 628.0 → 354.8 |
| Flash-Next n48 pair GEMV, generic → funnel (reference) | 56.4 → 30.1 | 104.6 → 49.0 | 200.5 → 92.6 | 390.8 → 175.8 |
| MiMo n36 MoE layer (E=256): base → funnel → + prepared mid, grouped | 342 → 157 → 146 | 662 → 295 → 276 | 1271 → 562 → 498 | 2437 → 1104 → 912 |

- n42's lane reads a third word, so its funnel pair GEMV costs ~15% more per step than n48's, and its down ~12% more.
- Prefill GEMM on NAX, per projection, one 2048-token chunk:
  - Flash-Next n42 (20480 slots): 3336 → 2323 us.
  - MiMo n36 (16384 slots): 10350 → 7611 us.
  - The simdgroup-matrix body (NAX forced off) at n42: 7302 → 6858 us.

Live runs:
- Sushi-2.6bpw forward meter: `tests/fwd_ubench.sh`, A B B A, no MTP.
- Sushi-2.6bpw llmprobe: one boot of the new binary against today's recorded 7ad2f407 cells.
- MiMo: A B B A, forward meter at load, then a greedy 1024-token chat twice per boot.
- All runs kv8.

| pack, run | meter | 7ad2f407 | this change |
|---|---|---|---|
| Sushi-2.6bpw, no MTP | ms/forward, 1 row | 19.74 / 19.87 | 17.87 / 17.88 |
| Sushi-2.6bpw, no MTP | ms/forward, verify 4 rows | 33.87 / 33.89 | 27.41 / 27.59 |
| Sushi-2.6bpw, `--mtp`, ctx 131072, llmprobe `--bench-only --rungs 4k,16k,64k` | decode / prefill 2k, tok/s | 79.5 / 1492 | 93.9 / 1680 |
| same | decode at 4k / 16k / 64k | 76.7 / 77.9 / 66.5 | 102.1 / 88.2 / 72.3 |
| same, the 192-token decodes in the server log | round ms at tokens per round | 35.9 at 2.83 | 28.8 at 2.74 |
| MiMo Sushi-2.25bpw, `--mtp`, ctx 131072 | ms/forward, 1 row / verify 4 rows | 28.93 / 74.33, 29.08 / 74.36 | 19.56 / 39.06, 19.59 / 39.13 |
| same, greedy 1024-token chat | decode tok/s | 36.6 / 34.9, 35.1 / 34.4 | 62.8 / 60.7, 62.4 / 60.6 |
| same | round ms at tokens per round | 49-83 at 2.05-2.55 | 39.2-39.8 at 2.30-2.48 |

- Sushi-3bpw at the same llmprobe settings read 94.1 / 100.3 decode and 1660 / 1674 prefill today, so Sushi-2.6bpw
  now matches it.
- Residual n42 cost, same session, new binary, forward meter: 2.6bpw vs 3bpw read 17.93 vs 17.80 ms at 1 row, and
  28.72 vs 27.04 ms at 4 verify rows.
- Greedy 1024-token outputs are byte-identical across arms: MiMo 8/8, Sushi-2.6bpw 4/4.
- `4ca5ece4` (rates K1 to K8, in v1.1.0) lost the n42 gain again; [exl3-lane-third-word](#exl3-lane-third-word)
  restores it.

<a id="exl3-lane-third-word"></a>
## EXL3 decode lane: the third word loads on every lane (Sushi-2.6bpw n42)

`4ca5ece4` put the decode lane's third-word load behind `s != 0` (a lane whose window ends on a word boundary needs
no third word). Every byte stayed the same, but at each rate whose lane reads a third word (n42 to n62 but n48) the
pair GEMV took twice as long and the fused-mid down 1.5 times as long. Sushi-2.6bpw forwards ran 13-15% slower
(bisected against its parent `632d5b5b`). This change loads the word on every lane again. Rates whose lane reads
no third word (MiMo and GLM-2.3bpw n36, GLM-2.5bpw n40, Sushi-3bpw n48, Sushi-4bpw n64) compile to the same AIR in
both arms.

Setup: M5 Max 128 GB, 2026-10-05, fans at max, `taskpolicy -a`, GPU lock `qwen-fix`, interleaved on the FIFO lock
with another worker's boots. Base = main `f21637dc` (binary SHA-256 `fd0e9e21`); fix = base plus this change's reader
line (`fc613aa3`); the llmprobe boot and the last two MiMo boots ran the whole change (`f42f57b5`). All ReleaseFast.

Kernel microbench (scratch harness, not landed): 47 dependent steps per chain; the tree's kernel and the same
source over the base reader, interleaved in one process; median of 11, net of a copy-only chain. Flash-Next
geometry (E=512, 2560 -> 640, top-10), MCG w15, us per step, base -> fix:

| rate | rows | pair GEMV | fused-mid down |
|---|---|---|---|
| n42 | 1 | 74.4 -> 36.9 | 31.2 -> 20.6 |
| n42 | 4 | 208.4 -> 114.8 | 105.0 -> 71.2 |
| n44 | 1 | 70.8 -> 37.6 | 33.3 -> 21.0 |
| n56 | 1 | 73.9 -> 37.9 | 34.3 -> 21.7 |
| n48, no third word | 1 | 32.4 / 31.1 | 18.8 / 18.8 |

Forward meter (`SUSHI_DECODE_FWD_UBENCH=50`, `SUSHI_DECODE_FWD_UBENCH_S=1,2,3,4,6`, `--no-mtp --kv-quant 8
--ctx-size 131072`), ms per forward. Sushi-2.6bpw is A B B A; the parent row is the bisect worker's same-day pair.
Sushi-4bpw took one boot per arm.

| pack, arm | 1 row | 2 rows | 3 rows | 4 rows | 6 rows |
|---|---|---|---|---|---|
| Sushi-2.6bpw, base | 21.45 / 21.46 | 25.50 / 25.91 | 30.61 / 30.47 | 35.49 / 36.84 | 44.94 / 48.58 |
| Sushi-2.6bpw, fix | 18.89 / 18.84 | 22.59 / 23.45 | 25.93 / 26.51 | 30.81 / 30.90 | 39.79 / 40.35 |
| Sushi-2.6bpw, parent `632d5b5b` | 19.16 / 19.20 | 24.73 / 24.91 | 27.50 / 27.87 | 32.16 / 32.63 | 42.98 / 43.73 |
| Sushi-4bpw, base / fix | 16.82 / 16.78 | 21.19 / 21.33 | 24.84 / 24.92 | 29.07 / 29.08 | 38.13 / 38.19 |

- MiMo Sushi-2.3bpw (n36, last layer n64), same meter, 1 row / 6 rows over seven boots: base 20.76, 20.64, 20.06 /
  66.39, 54.09, 60.18; fix 21.87, 21.99, 20.28, 20.34 / 54.49, 55.51, 59.53, 61.49. The spread is boot to boot.
- GLM-5.3 Sushi-2.3bpw (n36) and 2.5bpw (n40), `SUSHI_GLM_ROWS_UBENCH=24` at ctx 1024, one boot per arm, grouped
  rows B=1 / B=4 in ms: 2.3bpw base 30.99 / 63.75, fix 30.35 / 62.01; 2.5bpw base 29.99 / 62.45, fix 31.10 / 64.88.
  The second boot of each pair read faster.
- MiMo's, GLM's and Sushi-4bpw's kernels are the same code in both arms. Sushi-3bpw is not on this box; its n48 reader
  compiles to the same AIR in both arms.
- At every even n from 32 to 64 the fix's pair GEMV and fused-mid down compile to the parent's LLVM IR (value names
  stripped); the base differs at exactly the third-word rates.
- Sushi-2.6bpw, `--mtp --ctx-size 131072 --kv-quant 8`, llmprobe 0.6.12 `--bench-only --rungs 2k`, one boot of the
  whole change: decode 86.8 tok/s (80.8-94.4), prefill 1920 tok/s on the 2041-token prompt, first token 221 ms,
  2.74 tokens per step at the 2.1k rung. The bisect worker's same-day decode cells (`--rungs 4k`, median of 7): parent
  `632d5b5b` 83.2 / 83.4, `4ca5ece4` 70.6 / 71.3 tok/s.
- The guard test `every K2 to K4 rate decodes within a margin of n48` reads n42 at 1.73 over n48 on the base reader.
  On the fix, n32 to n62 read 0.92-1.19 quiet and up to 1.25 with three copies contending; n64 reads 1.34-1.41.
  Its limits are 1.4, and 1.8 for n64.

<a id="exl3-lane-funnel"></a>
## EXL3 decode lane: the third word as two 32-bit funnels (n42 to n62)

The decode GEMVs at Flash-Next geometry are ALU-bound, not load-bound: at n42 the third word cost 10% of the one-row
chain through the 64-bit OR, not through its load. A scratch harness (not landed) swapped the lane read inside the
chain ubench below, n42, us per step, arms interleaved in one process. Run 1: main 60.8; no third load but the OR
kept (wrong bytes) 57.9; no third word at all (wrong bytes) 50.7; the third word by `simd_shuffle` from the lane
that loads it 62.6; one load per lane plus three shuffles 79.7. Run 2: main 59.7; the two-funnel merge 52.1; a
packed three-word load with selects for the wrap lanes 57.8; a branch to that packed load 68.8. Merging the word as
two 32-bit funnels of adjacent words keeps the three loads and every byte.

Setup: M5 Max 128 GB, 2026-10-15, fans at max, `taskpolicy -a`, GPU lock `lane3-opt`, quiet window (no build or test
running), on battery at 100%. Base = main `2df81de2`; new = `2eedbef9`; the live binary was built from
`3da27606`, the same served code before a test limit moved. All ReleaseFast.

`SUSHI_EXL3_CHAIN_UBENCH=1` (exl3 test binary; now `sushi-ubench run shared.exl3_decode_chain`): 48 dependent pair GEMV + fused-mid down steps, E=16, 2560 -> 640,
top-10, MCG, one row; the 64-bit merge and the funnel interleaved in one process; us per step. Re-timed on main
`5feaacf1` (n64 on the lane funnel): 2026-10-16, fans at max, `taskpolicy -a`, GPU lock `lowk-rungs`, quiet window,
on battery at 95%, median of 15. The arms are `5feaacf1`'s reader, built into a later exl3 test binary (e4951a82)
whose lane split was off; `=` marks a two-word rate where both arms are the same code.

| n | 24 | 26 | 28 | 30 | 32 | 34 | 36 | 38 | 40 | 42 | 44 | 46 | 48 | 50 | 52 | 54 | 56 | 58 | 60 | 62 | 64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w15 merge | 49.5 | 48.8 | 48.9 | 49.2 | 49.0 | 49.5 | 49.0 | 49.0 | = | 58.2 | 59.2 | 59.2 | = | 59.1 | 59.6 | 59.6 | 60.4 | 60.3 | 60.4 | 60.7 | = |
| w15 funnel | 49.7 | 49.8 | 49.0 | 49.3 | 49.0 | 49.9 | 49.7 | 49.0 | 50.6 | 51.8 | 53.0 | 53.5 | 52.3 | 53.3 | 54.0 | 53.6 | 53.9 | 54.8 | 55.1 | 54.3 | 49.6 |
| w16 merge | 47.7 | 48.2 | 48.3 | 48.0 | 48.4 | 48.7 | 47.9 | 48.8 | = | 56.6 | 57.9 | 58.6 | = | 57.3 | 57.9 | 57.8 | 59.0 | 57.6 | 58.1 | 58.1 | = |
| w16 funnel | 47.3 | 48.8 | 48.2 | 48.2 | 48.6 | 48.6 | 47.9 | 48.9 | 48.8 | 49.8 | 50.7 | 50.9 | 49.3 | 50.2 | 52.1 | 51.5 | 51.7 | 51.6 | 51.8 | 51.0 | 47.5 |

- Rates that read two words (n24 to n40, n48, and n64 since `5feaacf1`) run the same reader in both arms, so MiMo,
  GLM, Sushi-2bpw, Sushi-3bpw and Sushi-4bpw are untouched; their merge cells differ by run-to-run noise only.
- Forward meter on `5feaacf1` (binary d64a79f2, same settings and meter as below, two boots): Sushi-4bpw 16.07 / 16.10,
  20.01 / 19.99, 23.13 / 23.14, 26.59 / 26.78, 33.97 / 33.78 ms at 1 / 2 / 3 / 4 / 6 rows; MiMo Sushi-2.3bpw 19.65 /
  19.50, 26.92 / 25.97, 31.39 / 31.16, 36.79 / 37.64, 50.48 / 50.90.
- n66 to n108 take the funnel too: 2.4-12% faster per step; n110 to n128 (two-window lanes) are unchanged.
- The margin test reads n42 at 1.006 over n48 and n44 to n62 at 1.02-1.06 (main: n42 1.13); its limit is 1.12.

Forward meter on Sushi-2.6bpw (`SUSHI_DECODE_FWD_UBENCH=50`, `SUSHI_DECODE_FWD_UBENCH_S=1,2,3,4,6`, `--no-mtp
--kv-quant 8 --ctx-size 131072`), boots base, new, new, base; ms per forward, both boots per cell:

| arm | 1 row | 2 rows | 3 rows | 4 rows | 6 rows |
|---|---|---|---|---|---|
| main `2df81de2` | 17.81 / 17.52 | 20.47 / 20.53 | 23.91 / 23.93 | 27.88 / 27.79 | 35.69 / 35.78 |
| funnel `3da27606` | 17.34 / 17.52 | 20.06 / 19.94 | 23.50 / 23.22 | 27.04 / 26.91 | 34.64 / 33.88 |

The forward gains less than the chain (-1.4% at one row, within boot noise; -2.3% to -4.1% at the verify widths):
likely because the served 512-expert bank streams from DRAM, where the cache-resident ubench bank does not.

llmprobe (`--mtp`, six boots) did not resolve the change on battery: prefill, whose kernels are unchanged, drifted 26%.

<a id="exl3-rate-groups"></a>
## EXL3 rate-grouped layers: one dispatch over the layer's rate classes

`sushi-ubench run shared.exl3_rate_groups --rungs rows=1,4`: one Flash-Next MoE layer per step (2560 -> 640, E=512, top-10, bf16
rows, the gated shared expert folded at one row and separate at four), 48 dependent steps, arms interleaved in one
process, median of 9, ratio to uniform n32 as served. Groups split the 512 experts evenly; each slot draws its group
from the layout's mix. M5 Max 128 GB, 2026-10-15, AC power, fans at max, `taskpolicy -a`, GPU lock `rategroups`,
quiet window. Code `b8510d33` (an experiment branch, `rategroups`), ReleaseFast.

| layout | SPEC1 w15, 1 row | PAIR1, 1 row | SPEC1, 4 rows | PAIR1, 4 rows |
|---|---|---|---|---|
| uniform n32, us per step | 55.3 | 54.5 | 154.4 | 166.1 |
| 2 groups {n24, n48}, 5:5 | 1.047 | 1.041 | 1.033 | 1.018 |
| 3 pair classes (24,24)x3 (24,48)x2 (48,48)x5 | 1.056 | 1.048 | 1.040 | 1.026 |
| 20 groups, per-expert mix (an n56-64 slot per row) | 1.114 | 1.078 | 1.174 | 1.088 |
| the same, that slot at n24-26 | 1.095 | 1.067 | 1.129 | 1.052 |
| 20 groups (12 classes), every slot in the n32 group | 0.972 | 0.972 | 0.965 | 0.995 |
| 21 groups n24..n64, every slot in the n32 group | 0.975 | 0.977 | 0.968 | 1.003 |
| 20 groups all n32, every slot in group 4 (no switch) | 0.959 | 0.949 | 0.952 | 0.972 |

- The masked `moeGroups` this replaces read 1.91-1.94 at 2 groups, 2.47-2.80 at 3 and 16.5-18.7 at 20 in the same run.
- The switch costs 1.3-3.1% at 12-21 classes, measured against the switch-free twin; that twin routes into 25 experts and
  is cache-warm, hence under 1.0. The rest of the per-expert cost is the rate mix.
- Before the class switch (`cd57a4e8`, the switch inside the pair kernel's projection loop) the per-expert mix read
  1.26-1.29. A sweep with every slot in one n32 group (one row, S1) put the pair kernel's switch at 1.014 / 1.037 /
  1.121 / 1.413 for 2 / 7 / 11 / 21 cases; the down kernel's 21 cases cost 1.010.
- One pass per group (each pass skipping other groups' slots, then a G-plane reduce) read 1.36 / 1.55 / 9.0 at 2 / 3 /
  20 groups, one row. Its early exit saved nothing (passes over every slot cost the same): a dispatch costs a fixed
  ~10 us in this chain. Host-compacted slot lists still read 1.10 / 1.35 / 4.4.

<a id="dsv41-stq"></a>
## DeepSeek-V4.1 STQ pack kernels (trunk linears, routed chain)

Binary: `dsv41-stq-kernels` at bb4667c9 (ReleaseFast, `taskpolicy -a`), M5 Max, NO GPU lock: the conversion of
`dsv41-stq-d4` held the GPU. Dependent-chain timings queue behind its long kernels (a one-row chain read 2-3 ms instead
of ~250 us), so each cell is the best of 40 chains of 4 calls with the chain link removed: orderings and ratios hold,
absolute microseconds are upper bounds. Re-take the cells on a quiet box before recording any as a baseline.
Meters: `SUSHI_DSV41_STQ_UBENCH=1` with `SUSHI_UBENCH_STEPS=4 SUSHI_UBENCH_ROUNDS=40` (exl3 test binary,
`-Dtest-filter=UBENCH`); the expert chain is now `sushi-ubench run dsv41.experts` and the trunk table
`sushi-ubench run shared.exl3_trunk_rows` ([process-ubench](process-ubench.md)).

Trunk linears, us per call (and GB/s of trellis read), SPEC1 n64; `gemm` is what the pack used before (the sorted GEMM at
every width), `rows` the multi-row kernel (SIMD at 1 row, NAX from 2), mxfp8 the release's own trunk:

| linear | MB | 1 row: gemm | 1 row: rows | 5 rows: gemm | 5 rows: rows | 1 row: mxfp8 |
|---|---|---|---|---|---|---|
| `wq_a` 5120->1280 | 3.3 | 120 | 24 (134) | 168 | 56 | 31 |
| `wq_b` 1280->32768 | 21.0 | 242 | 104 (201) | 375 | 191 | 265 |
| `wkv`, compressor `wkv`/`wgate` 5120->512 | 1.3 | 97-114 | 20-23 | 101-113 | 23-30 | 24-26 |
| `wo_a` 8 x 4096->1024 | 16.8 | 103 | 51 (328) | 129 | 75 | 74 |
| `wo_b` 8192->5120 | 21.0 | 778 | 85 (247) | 630 | 322 | 660 |
| shared `w1`/`w3` 5120->2304 | 5.9 | 107 | 25 (239) | 99 | 36 | 38 |
| shared `w2` 2304->5120 | 5.9 | 69 | 34 (173) | 73 | 41 | 28 |
| indexer `wq_b` 1280->4096 | 2.6 | 57 | 33 | 68 | 37 | 25 |
| head 5120->129280, n96 | 496 | 1440 | 940 (528) | 1430 | 1410 (352) | 1276 |

- Rows kernel over GEMM: 1.5-9x at one row, 1-4x at five (the head ties the GEMM there); at 256 rows (prefill) the GEMM stays: 8-40 GB/s, level with
  mxfp8 and affine-4 on the same rows.
- One row: SIMD against NAX, same kernel, interleaved: head 940 vs 1342 us, `wq_b` 89 vs 353, `wo_a` 61 vs 113,
  `wo_b` 82 vs 106, `wkv` 19 vs 30, `wq_a` 52 vs 27 (the one shape NAX won). The head at one row reads at the roofline.
- Small linears (<= 6 MB) sit at 20-35 us: a fixed per-call floor (two dispatches), not bytes. Twelve to thirteen of them
  per layer are about half a millisecond of the layer's decode.
- `wq_a` and `wkv` in one stacked launch against two (`SUSHI_DSV41_STQ_UBENCH=shared`, 8-step chains, best of 40,
  same conditions, three runs): one row 29.4-38.1 us against 34.1-47.7 (0.80 to 0.88), five rows 35.7-47.7 against
  43.3-51.3 (0.81 to 1.05).
- The cells time `linear` on f16 rows. Served on bf16 rows a call also paid an f16-to-bf16 cast dispatch until
  b3f1367f and 6924383a, which store bf16 directly; not re-timed.

Routed chain (`moeDecodeClamped` / `moePrefillClamped`, 5120->2304->5120, top-6 clamped SwiGLU, bf16 rows, 16 route sets
so the experts are cold), us per call over the picked experts' bytes:

| layout (plan layer) | 1 row | 5 rows | 16 rows | 256 rows (prefill) |
|---|---|---|---|---|
| L2 n40:5 n32:17 n26:37 n24:325 | 241-259 (40-59 MB, 165-228 GB/s) | 1027 (193 MB, 188 GB/s) | 3666 (587 MB, 160 GB/s) | 35988 (2.6 GB, 72 GB/s) |
| L23 five groups with the mixed class | 217-249 (40-48 MB, 183-192 GB/s) | 999 (229 MB, 229 GB/s) | 3663 (681 MB, 186 GB/s) | 40037 (3.0 GB, 74 GB/s) |
| DSpark stage, 128 x n32, top-3 | 125 (27 MB, 213 GB/s) | 531 (128 MB, 241 GB/s) | 1799 (362 MB, 201 GB/s) | n/a |

- The decode and verify chain runs at 0.3-0.45 of the roofline at every rate mix; cost follows bytes read, not the group
  count (4 or 5 groups, one mixed class: within noise).
- The 256-row prefill decodes every expert of the layer once per call (~13.6 G weights), so its time is the decode rate,
  not the row count: wider spans cost the same per layer until 32 rows per expert, and a streamed layer also reads 2.6 GB
  from SSD per call.

<a id="simd-rows"></a>
## SIMD multi-row trunk linears (machines without NAX)

The multi-row kernel's SIMD arm is what an M1 to M4 runs for every verify width, and what `gemmNaxOn() == false` runs on
any machine. Measured on the M5 Max with the SIMD arm forced (`SUSHI_FORCE_GPU_FAMILY_FALLBACK=1
SUSHI_EXL3_ROWS_SIMD_UBENCH=1`, a since-removed exl3 test meter, `-Dtest-filter="exl3 SIMD multi-row timing"`), main d810c50c plus the
split row loops and `tgrp 2`, GPU lock, QUIET, `taskpolicy -a`. Each call is fed by the previous call's output, before and after
are interleaved in one process, best of 7 chains of up to 48 cold banks; SPEC1 n64 (head and Qwen head n96), f16 rows.
Cells are us per projection, fans on auto; no M1 to M4 timing exists yet. Output bytes are identical before and after.

| linear | | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| `wq_a`+`wkv` | before | 20 | 21 | 26 | 29 | 34 | 37 | 40 | 85 |
| | after | 20 | 20 | 22 | 23 | 24 | 26 | 29 | 30 |
| | after GB/s | 227 | 223 | 213 | 198 | 188 | 175 | 160 | 151 |
| `wq_b` | before | 47 | 50 | 79 | 93 | 115 | 131 | 145 | 243 |
| | after | 47 | 51 | 56 | 64 | 73 | 83 | 93 | 104 |
| | after GB/s | 446 | 413 | 377 | 329 | 286 | 252 | 225 | 203 |
| `wo_a` | before | 40 | 43 | 63 | 74 | 90 | 101 | 113 | 209 |
| | after | 40 | 42 | 45 | 50 | 57 | 64 | 70 | 77 |
| | after GB/s | 418 | 398 | 369 | 333 | 296 | 263 | 240 | 218 |
| `wo_b` | before | 49 | 51 | 75 | 88 | 109 | 122 | 136 | 251 |
| | after | 49 | 51 | 54 | 60 | 67 | 74 | 84 | 92 |
| | after GB/s | 429 | 412 | 388 | 349 | 314 | 283 | 250 | 227 |
| shared `w1`+`w3` | before | 32 | 34 | 48 | 55 | 67 | 75 | 82 | 157 |
| | after | 32 | 33 | 36 | 39 | 43 | 48 | 53 | 58 |
| | after GB/s | 371 | 353 | 329 | 304 | 272 | 243 | 222 | 205 |
| shared `w2` | before | 20 | 22 | 30 | 34 | 40 | 44 | 48 | 92 |
| | after | 20 | 21 | 23 | 24 | 26 | 29 | 32 | 35 |
| | after GB/s | 294 | 286 | 259 | 241 | 223 | 203 | 185 | 170 |
| `head` | before | 894 | 922 | 1077 | 1284 | 1630 | 1841 | 2050 | 3490 |
| | after | 903 | 930 | 955 | 976 | 1029 | 1132 | 1247 | 1380 |
| | after GB/s | 550 | 534 | 520 | 509 | 482 | 438 | 398 | 360 |
| Qwen head | before | 880 | 867 | 912 | 1035 | 1330 | 1483 | 1686 | 3075 |
| | after | 872 | 872 | 873 | 876 | 891 | 915 | 999 | 1091 |
| | after GB/s | 547 | 547 | 546 | 544 | 535 | 521 | 477 | 437 |

- Weights are read once for all rows, so the ideal is the one-row time at every width. One and two rows sit there
  (memory bound, 410-450 GB/s on `wq_b`, 550 on the head). From three rows the kernel is ALU bound: the weight decode costs
  about 23 us on `wq_b` (two to three rows' worth of FMAs) and each row adds about 10 us, an FMA stream at roughly half the
  M5 Max's peak.
- Before, a row loop of five or more rows compiled 2-3x slower (the eight-row cell: 243 us on `wq_b`, +100 over seven).
  After, a k-tile decodes into registers once and the rows run in loops of at most four (`ROWS_LOOP_MAX`).
- Ablations at 8 rows (`wq_b`, 103 us): skipping the activation prep saves 14 us, so a separate prep dispatch cannot pay;
  keeping the prepared rows as f32 in threadgroup memory (no half-to-float converts) is 3-16% slower; threadgroups of 4
  tile pairs match 2 (the policy stays at 256 threads for M1/M2's register-bound thread cap); 1 pair is 10-12% slower.
- Every row of a SIMD multi-row launch equals the one-row launch bit for bit (k split and sum order do not depend on
  the row count): a verify row on a machine without NAX equals its serial step.

## DeepSeek-V4.1 STQ decode: energy per token (2026-11-11)

The baseline for "the same tok/s for less power". Method: [process-measurement](process-measurement.md#energy-per-token).
M5 Max 128 GB, AC, fans at max, STQ 1.75bpw, `--ssd-budget-gb 108 --ctx-size 1000000 --max-tokens 128000`,
`taskpolicy -a`, GPU lock, quiet box, every load booted at 49 °C and ended at 90 to 91 °C. One load runs four identical
seeded sampled chat requests (256 tokens, temperature 0.8, top-k 40, top-p 0.95, seed 7, fixed three-row rounds) and three
identical greedy completions (384 tokens), 53 and 22 prompt tokens: a short-context reading only. Rows compare **by
position**; the cells are the mean of sampled positions 2 to 4 and of greedy positions 2 to 3, one value per load.

| binary | decode side | sampled tok/s | sampled GPU mJ/token | greedy tok/s | greedy GPU mJ/token |
|---|---|---:|---:|---:|---:|
| v1.6.0 release (`ac3da7aa`) | MLX 0.32.3, no host-overhead patch | 57.1, 57.0 | 1262, 1261 | 70.8, 70.9 | 888, 888 |
| `84f901ad` | MLX with the host-overhead patch | 57.3, 57.5 | 1266, 1257 | 72.1, 70.9 | 879, 894 |
| `2146f69b` | the engine of our own | 56.8, 56.9 | 1271, 1271 | 70.4, 71.6 | 904, 889 |

| binary | server CPU ms/token, sampled / greedy | server CPU mJ/token, sampled / greedy | system W, sampled 3 to 4 / greedy 2 to 3 |
|---|---:|---:|---:|
| v1.6.0 release | 6.9 / 5.1 | 32.6 / 21.5 | 147 / 134 |
| `84f901ad` | 5.0 / 3.9 | 20.5 / 13.6 | 146 / 135 |
| `2146f69b` | 3.5 / 2.6 | 12.6 / 8.4 | 144 / 133 |

- **The three decode sides tie on speed and on GPU energy** (within 1%): the engine's sampled GPU energy is 0.7% above
  1.6.0's. Sampled rounds are fixed work, so the engine's cells repeated to 0.03% between loads; a greedy cell moves about
  1% with the round mix its policy takes.
- **The engine's own CPU cost is 61% below 1.6.0's and 39% below patched MLX's** (CPU joules per token), but the server's
  CPU is 1 to 3% of the GPU's energy here (0.7 to 1.9 W against 63 to 76 W), so the wall reads 1 to 3 W less. Those
  watts are still the ones that count most on a laptop: CPU heat throttles before GPU heat does.
- **Decode is power-limited within one request**: over the three warm sampled positions of a load the GPU falls from 76 W
  to 69 W and tok/s from 58.5 to 55.5 as the die heats, on every side. tok/s is GPU watts over joules per token, so
  under that cap energy per token is speed.
- Idle with the model loaded: 10 to 15 W at the wall, 0 W GPU. The first request after a load: 31, 32 to 33 and 36 tok/s
  for the whole request (1.6.0, patched MLX, engine), 1448 to 1467 GPU mJ/token.
- The first greedy request of a prompt (position 1, the prompt prefilled, its streamed experts cold): 1.6.0 and patched
  MLX 58 to 59 tok/s at 1121 to 1127 GPU mJ/token with 3 plain steps; the engine either the same (59.6, 1089) or, in three
  loads of four, 71 plain steps at 55.5 tok/s and 1158 to 1173 mJ/token (the DSpark stop switch judging against a stale
  one-row price).

**At 122k of context** (the same three decode sides, the engine at `356fc5b5`; one load each, boot 49 °C, end 94 to 96 °C).
One prose prompt of 122,199 tokens (the first 527,954 bytes of the release bench's prose source), completions API,
temperature 0, 256 tokens, four times: position 1 prefills, positions 2 to 4 restore the prompt and decode. The greedy text
is the same on the three sides. About 160 of a request's 210 rounds are plain one-row steps on every side.

| side | prefill tok/s | prefill GPU mJ / prompt token | prefill CPU s | prefill CPU mJ / prompt token |
|---|---:|---:|---:|---:|
| v1.6.0 release | 1253 | 44.6 | 302 | 5.6 |
| patched MLX | 1266 | 44.3 | 296 | 5.8 |
| engine | 1341 | 45.1 | 108 | 3.4 |

| side | decode tok/s, positions 2 / 3 / 4 | GPU W | GPU mJ/token | server CPU mJ/token | system W |
|---|---:|---:|---:|---:|---:|
| v1.6.0 release | 48.1 / 48.9 / 48.3 | 57.7 / 50.7 / 51.5 | 1199 / 1036 / 1065 | 55.5 / 50.0 / 50.3 | 138 / 117 / 117 |
| patched MLX | 48.9 / 48.1 / 48.8 | 57.4 / 55.1 / 55.0 | 1174 / 1146 / 1126 | 30.0 / 30.0 / 28.2 | 136 / 120 / 119 |
| engine | 49.3 / 49.2 / 48.6 | 60.7 / 59.9 / 59.0 | 1232 / 1217 / 1215 | 18.7 / 18.2 / 17.5 | 127 / 128 / 124 |

- **Decode at long context: the engine ties on tok/s and spends 5 to 8% more GPU energy per token than patched MLX**
  (3 to 5 W more GPU power for the same tokens; against 1.6.0 more still at positions 3 and 4, where 1.6.0 fell to 51 W:
  one load). Its GPU is busy 94 to 95% of the decode wall. A second load of each side an hour later read 1149 / 1094 /
  1087 (1.6.0), 1179 / 1114 / 1103 (patched MLX) and 1184 / 1167 / 1156 (engine) GPU mJ/token at 47.8 to 49.0 tok/s: the
  engine level at position 2 and 5% above patched MLX at 3 and 4. Recorded, not chased: watts read this way move with the
  GPU clock and macOS's throttling, and 256 tokens a request is too few to separate watts from tok/s.
- **Its CPU energy per token is 40% below patched MLX's and 65% below 1.6.0's.**
- **Prefill is 6 to 7% faster on main at level GPU energy per prompt token, for 2.7 times less CPU** (108 CPU seconds
  against 296 to 302): a wide chunk's Engram rows are read without `F_RDADVISE` since `0d43d77d`.
- The decode right after the prefill (position 1): 39.3, 39.7 and 47.2 tok/s at 1399, 1404 and 1298 GPU mJ/token.

## DeepSeek-V4.1 STQ on the M5 Ultra 256 GB: resident, Sushi Cooler (2026-11-19)

The pack loads resident at the 256 GB default budget (every expert in its pool, no SSD reads). A number here compares
only with this box's.

**Fast bench, the box's first** (`tests/bench.sh --tag ultra-base --rungs 4k,8k` over the pack, `--ctx-size 1000000
--max-tokens 128000`, commit `3f9bfd61` = main `07ff5fe7` plus the box's bench change, binary SHA-256 `51b18bb2a6c9b8a3`,
AC, `taskpolicy -a`, GPU lock, no cooldown, GPU 1620 MHz, Nominal throughout):

| rung | code decode | prose decode | code prefill | prose prefill |
|---|---:|---:|---:|---:|
| 4k | 132.6 | 61.4 | 2,437 | 1,950 |
| 8k | 140.2 | 76.4 | 2,392 | 2,011 |

**Where a decode token goes** (`SUSHI_DECODE_FWD_UBENCH` 200, S=1,3, 4096 keys, same commit): 16.15 ms a one-row
forward over 1,193 dispatches, GPU busy 97%; three rows 23.84 ms. The bytes a token reads (~5.6 GB) take ~5 ms at this
box's ~1 TB/s, so decode runs at a third of the roofline: kernels that stream (the routed chain, `wq_b`, `wo_a`, `wo_b`,
the head) run 2-2.5x the M5 Max's, while latency-bound ones (one token's attention 42.7 against 36.8 us, a dependent
dispatch 8.4 against 7.8 us) are slower. Fewer launches pay here first.

**The shared expert on the routed launches at a resident layer** (decode meter as above, arms interleaved A B A B one
boot each, base `79d8584c`, the change on it; the same output bytes): one row 16.12 / 16.12 to 14.82 / 14.81 ms
(-8.1%), three rows 23.78 / 23.73 to 22.57 / 22.55 ms (-5.0%); 1,193 to 913 dispatches a forward. Micro indicator
(`shared.shared_expert_fold`, model dsv41, contended look): 138.1 to 117.6 us a layer at one row. Fast bench (tag
`ultra-ride`, the same flags, branch head `6becd306` on main `79d8584c`), beside the table above, recorded, not rerun:
code decode 138.4 / 146.4 at 4k / 8k (+4.4%), prose 66.3 / 80.2 (+8.0%, +5.0%), no kernel compiled inside a request.
Its prefill (code 2,555 / 2,529, prose 2,287 / 2,331) is not this change's: the table's run was the box's first load,
its Engram rows cold, on an older main.

**Ruled out here** (`sushi-ubench run dsv41.wo_pair`, 15 rounds, quiet, `7424e2c0`): `wo_b` reading `wo_a`'s partials
ties the two launches at one row (49.4 against 50.1 us) and loses from two rows (74.9 against 69.0), where it is not
served: the choice stands on this GPU. The prefill attention's 16 heads a threadgroup is the widest that runs: 32 asks
35,136 B of threadgroup memory against the 32,768 B limit. Decode attention is not bound by re-reading the one KV
head's rows per query head: a threadgroup holding 2, 4 or 8 heads, each row read once for them (same bytes), ran 31.3,
67.4 and 221.6 us against 31.5 at 512 picks over 4k (`dsv41.attn_decode`, 15 rounds, quiet; 64 picks 24.2 against 27.1
at two heads).

**Where a one-row forward goes, kernel by kernel, inside the forward** (`SUSHI_ENGINE_KERNEL_DOUBLE` per kernel family,
decode meter 100 forwards at 4096 keys, `aaff302f` plus the switch, one load each, GPU lock; base 14.84 / 14.80 ms at
the first and last load; us a layer = the doubled forward's extra ms / 40, each including one barrier):

| family | us a layer | kernels |
|---|---:|---|
| routed experts | 108.5 | pair 63.9, down 32.0, reduce-expand 6.5, mid 3.2, prep 2.9 |
| trunk linears | 104.8 | `wo_b` reading `wo_a`'s partials 33.7, `wq_b` 26.4, `wo_a` 21.4, `wq_a`+`wkv` 12.4, finishes 10.9 |
| attention | 32.1 | split 19.1, rope + ring 5.7, merge 4.2, picks unpack 3.1 |
| hyper-connections, router | 33.2 | two stages 16.0, route + split 9.1, gate 8.1 |

The routed pair and down are the ALU-bound trellis decode; the trunk linears sit 1.2 to 1.6x their streaming floor
(`shared.exl3_trunk_rows` floor arm: `wo_b` 21.3, `wq_b` 21.7, `wo_a` 17.7 us). No family past those two holds a
large share alone.

**Ruled out here, the same session:**
- The router gate with 4-wide loads and its width a template constant, bit-identical (a standalone Metal probe: 7.8
  against 10.0 us a call over 40 cold banks): the decode meter, arms A B A B one load each, read 14.907 / 14.873 ms
  before and 14.903 / 14.857 after at one row, inside noise.
- The decoded trunk path for DeepSeek prefill (`trunk_gemm.innerDense`): `sushi-ubench run shared.exl3_trunk_prefill
  --rungs k=4 --rungs rows=2048` (`aaff302f`, 5 rounds) runs the sorted GEMM at 80 to 88 TFLOP/s on the large shapes
  (`attn_q` 1529 us, decoded 1548, dense bf16 ceiling 1272): the decode pass buys nothing on this GPU.
- The prefill attention's matrix-unit arm reading each simdgroup's key channels direct into its fragments, without
  the 16 KB tile (bit-identical to the staged arm): `dsv41.picks_span` packed_nax 2.1 / 1.9 ms at span 256 and 1.1 /
  1.2 at span 128, against 1.64 / 1.26 and 0.70 / 0.72 staged (`7424e2c0`). The scattered reads cost more than the
  occupancy the tile gave back.

**Ruled out on the M5 Ultra, decode and first chunk** (`9ae2eb31`, `taskpolicy -a`, GPU lock):
- The one-row trunk linears' NAX geometry (`project_rows.NAX_TUNED`, tuned on the M5 Max): `wo_b` [5120x8192] at
  `kph` 1, 2, 4 by `nsplit` 2, 4, 8, 16 all read 27.7 to 28.6 us (`shared.exl3_trunk_rows`, rows 1, 7 rounds,
  contended). They decode about 1.5 T weights/s, the head's rate too (446 us for 662 M weights); the head only reads
  more GB/s because it stores 6 bits a weight. The trunk is bound by the SPEC1 decode, not occupancy.
- The draft's Markov pick on a threadgroup instead of one thread (the same first maximum): `dsv41.markov_chain` 669.2
  against 669.8 us a block of 5. The per-op profile's 30 us a pick was its own command-buffer wait.
- Keeping the pool across requests (no trim at the first decode after a prefill, at the request's end or under a
  forward's cap) leaves a request's first chunk with the same layer-0 gaps (24 to 36 ms each): host work at a
  request's start, not fresh Metal buffers.
- A Metal queue with room for 512 uncompleted command buffers (the default holds 64): GPU idle 370 against 371 ms a
  29k request, gaps over 1 ms 358 against 358 ms.
- The draft's Markov bias over the stage logits' top 512 instead of the vocabulary (it reads the 66 MB bias table
  once a position): the first pick agreed with the full chain in 661 of 831 drafts, all five in 264. The bias lifts a
  token from outside the top 512 too often to keep the drafts.
- A cheaper PAIR1 decode cannot pay much: with the pair decode replaced by a bare reinterpret of the codeword (wrong
  values, timing only), `dsv41.experts` rows 1 read 87.1 against 94.9 us (L2) and 91.2 against 93.0 (L23), best of 7
  rounds; the chain already reads its banks at 0.6 to 0.9 of the memory roofline. A one-row token is bound by its reads,
  not by the codebook's arithmetic.

<a id="m5u-stq27"></a>
**DeepSeek STQ 2.7bpw at its own rates: the K3.5 routed lane, the K5 trunk fragment, the Ultra's K5 split** (decode
meter 100 forwards at 4,096 keys, S=1,3, plus seven cold 2,048-token code prefills; A B B A, one resident load an arm,
quiet, `taskpolicy -a`, GPU lock; A = main `7592f365` plus the bench rungs (binary SHA-256 `e9678d74`), B = the change
(`ebc5f0fe`); both arms carried the conditional third word ruled out below, which left the forward unchanged; KLD on
8cat-cooler-v1 to first EOS, `MLX_ENABLE_TF32=0`, 7,784 positions):

| | A | B | change |
|---|---|---|---:|
| one-row forward, ms | 18.300 / 18.274 | 15.657 / 15.640 | -14.4% |
| three-row forward, ms | 26.423 / 26.446 | 23.600 / 23.623 | -10.7% |
| 2,048-token code prefill, ms | 759.62 / 755.72 | 693.67 / 693.85 | -8.4% |
| KLD (top-1) | 0.061141880 (93.58%) | 0.060666116 (93.72%) | |

- The steps, each on the one before, one-row / three-row: the K3.5 lane taking the bits under its window from the
  preceding lane by shuffle -1.0 / -1.1% (byte-exact); the K5 trunk fragment from four adjacent words -10.5 / -6.5%
  (byte-exact); the Ultra's K5 split -4.0 / -3.3% (the KLD move above, owner-approved). The PAIR1 prefill fragment
  from three words alone took the cold prefill -3.3% at the same bytes.
- Micro (`dsv41.experts --arms fused`, uniform, rows 1, quiet, B): K2.5 130.8, K3 139.2, K3.5 150.8, K4 153.3 us; on A
  K3.5 read 168.9 against K4's 166.2. K5 trunk at one row, exact NAX: `wq_b` 45.5 to 30.3, `wo_a` 38.9 to 27.1, `wo_b`
  62.0 to 32.4 us. Routed prefill at 256 rows, R40 / R48 / R56: 8.57 / 8.74 / 9.04 to 7.06 / 7.25 / 7.54 ms (the
  1.75bpw pack's K2.5 groups take the same reader).
- Fast bench (`tests/bench.sh` protocol, `--rungs 4k,8k`, DSpark, a private prefix cache a load, GPU 1620 MHz), A / B
  both loads: code decode 4k 104.9, 107.2 / 120.2, 120.2; 8k 131.7, 132.3 / 158.6, 159.1; prose decode 4k 55.7, 56.7 /
  64.7, 65.6; 8k 72.4, 73.5 / 82.5, 82.5. Prefill code 8k 2,348, 2,507 / 2,637, 2,730; prose 4k 1,737, 2,170 / 2,262,
  2,189; 8k 1,829, 2,075 / 2,216, 2,252. Code 4k prefill is one cold prompt a load and read 1,017 to 2,432 on A alone.
- Ruled out: the third word loaded only by the lanes whose bits need it (1 in 8 at n56). On A the 2.7 forward did not
  move (quiet, 18.188 / 18.323 against 18.577 / 18.284 ms), and the decode chain read 2-5% slower against n48 at three
  rows at n52 to n80 (`shared.exl3_decode_chain`, contended, two rounds an arm): the every-lane load stays.
- Ruled out (B, `dsv41.experts`): pair k-splits 4 against 2 (+10 us at three rows), ungrouped three-row verify (+37 us
  at M5), parallel gate and up, one raw word per routed lane with shuffles (+6 / +31 us), the K5 shared expert's lane
  by shuffle (+6 us at three rows), and two K5 tiles read ahead at the Ultra's split (`wo_b` 32.0 to 37.5 us).

**Joined rows on the 2.7bpw pack** (resident, decode meter 100 forwards at 4,096 keys a request, HTTP: a mixed-prompt
wave of greedy 96-token completions, DSpark off; base `47fc70d1` (main of the day plus the single-request series),
then the shared head and the 16-part concatenate, then the wide-row correction; M5 Ultra, `taskpolicy -a`, GPU lock):

| requests | ms a step: base / head+concat / corrected | tok/s: base / head+concat / corrected |
|---:|---|---|
| 2 | 22.41 / 21.58 / 21.76 | 79.7 / 81.6 / 81.7 |
| 4 | 34.95 / 32.37 / 32.36 | 101.8 / 106.8 / 106.7 |
| 8 | 64.24 / 54.01 / 54.45 | 108.4 / 124.6 / 123.5 |
| 16 | 119.73 / 101.63 / 99.94 | 117.2 / 132.9 / 133.9 |

- At 16 rows the base and the head+concat arms had 16 of 16 rows differ from solo (13 of 16 completions); the
  corrected arm matched every one of 8,273,920 logit bytes and all 16 completions. Dispatches at 16 rows: 8,666 to
  5,968 a step. Single-request decode unchanged (fast bench code 120.4 / 159.1, prose 64.8 / 82.6 tok/s at 4k / 8k).
- **One Engram lookup for all joined requests** (`joinedEngram`, `4a63b634` on `9d01fb31`; `sushi-ubench run
  dsv41.joined_decode`, 100 steps at 4,096 keys a request, one resident load an arm, A B B A, GPU lock, coordinator
  QUIET, M5 Ultra): ms a step at 2 / 4 / 8 / 16 requests, 2.7bpw 20.67 / 30.67 / 51.12 / 94.73 to 20.49 / 30.07 /
  49.58 / 87.62 (+0.9 / +2.0 / +3.1 / +8.1%), 1.75bpw 19.91 / 29.69 / 49.25 / 87.72 to 19.73 / 29.20 / 48.05 / 85.17
  (+0.9 / +1.7 / +2.5 / +3.0%); dispatches 5,720 to 5,566 at 16; every width's logits equal solo. HTTP greedy wave,
  2.7bpw: 93.4 / 123.4 / 148.1 / 160.1 to 94.0 / 125.4 / 152.2 / 167.6 tok/s; fast bench unchanged (code 128.1 / 166.0
  to 128.3 / 166.2 at 4k / 8k). A 16-row step's GPU idle between command buffers is under 7% of its wall.
- Ruled out: expert buckets of four (`dsv41.experts --arms fused`, 16 uniform rows: +5.6% on M5, +6.1% on M30; it saves
  ~4.7% only when every pick is in the hot group): two stays. Reusing unpacked attention keys across rows: -480
  dispatches at 16 rows, 100.3 against 99.9 ms.

**Where an 8,192-row prefill chunk goes** (2.7bpw resident, code / prose, GPU ms a chunk from single-dispatch
profiles, base `b891db78`): routed experts n40 550 / 607, n48 144 / 124, n56 129 / 104, shared expert 127 / 128, trunk
linears 514 / 517, attention 428 / 430; GPU busy 2,386 / 2,406 ms. Routed, trunk and attention are ~74% of it; the K2.5
group carries 69% of the encoder's routed assignments. Prose's 21 ms more GPU time is not why it prefills slower: its
first pass touches ~172,200 distinct Engram rows a table against ~97,600 for code, and its Engram stage takes 941 against
466 ms.
- Fused prefill attention without the standalone causal band (the kernel builds it): -3,960 dispatches a 8,192-row chunk
  on both packs, the same bytes (8cat KLD 0.060666116; two 16,415-token prompts equal in every continuation id and all
  67 MB of saved state). Prefill meter, A B B A one resident load an arm, ms: 2.7bpw code 2,048 700.7 / 700.3 against
  693.9 / 698.3; code 8,192 2,555.2 / 2,469.9 against 2,467.2 / 2,509.8; 1.75bpw prose 8,192 2,466.9 / 2,474.2 against
  2,438.1 / 2,444.8 (about 1%).
- Ruled out: one command buffer a chunk (907-919 to 312-314 buffers, 2,634.7 to 2,920.1 ms on 8k prose: the idle
  between passes grew), an asynchronous CED hand-off (2,473 to 2,504 ms), a PAIR1 reader over two independent windows
  (7.22 to 8.73 ms at 256 rows), a transposed tile grid, a SIMD expert-boundary scan (-0.7% routed, slower K5 trunk),
  attention inputs unpacked ahead (0.989x / 1.000x), and sorted, unsorted or mapped Engram reads for cold rows (all
  1.08-1.09 s for 49,152 rows).
- Open: parking the Engram consumer on a completion event instead of a spin (caller CPU 156 ms to 4 us in a 150 ms
  wait) is held: the 1.75bpw served prose ladder read 1.7-4.8 GB more cold Engram pages on its loads in both orders and
  ran ~20% slower, unexplained. The same binary's cold first 4k code prompt read 1,472 and 2,698 tok/s on two loads
  (764 MB against 61 MB read in the chunk).

**A DSpark round on both STQ packs** (served rounds, per-round meter `round_meter.zig` under `SUSHI_DSPARK_DIAG`, base
`985a354b`, final the shared-row verify below; M5 Ultra, resident, A B B A one load an arm): verify is nearly the whole
round. Mean ms a round, base -> final, then the final's draft / verify / rollback / gap and accepted drafts a round:

| pack, request | round | draft | verify | rollback | gap | accepted |
|---|---|---:|---:|---:|---:|---:|
| 2.7 code 4k | 31.34 -> 29.52 | 2.53 | 26.89 | 0.05 | 0.26 | 2.71 |
| 2.7 code 8k | 39.15 -> 35.46 | 1.48 | 33.85 | 0.06 | 0.29 | 4.69 |
| 2.7 prose 4k | 18.09 -> 17.93 | 1.45 | 16.46 | 0.01 | 0.09 | 0.17 |
| 2.7 prose 8k | 24.10 -> 22.97 | 2.60 | 20.33 | 0.05 | 0.25 | 0.97 |
| 1.75 code 4k | 33.65 -> 31.59 | 1.73 | 29.76 | 0.05 | 0.25 | 3.66 |
| 1.75 code 8k | 35.76 -> 33.75 | 1.47 | 32.16 | 0.06 | 0.27 | 4.33 |
| 1.75 prose 4k | 16.63 -> 16.60 | 1.13 | 15.47 | 0.01 | 0.08 | 0.12 |
| 1.75 prose 8k | 23.09 -> 22.09 | 2.58 | 19.46 | 0.05 | 0.23 | 0.86 |

- Shared-expert weights decoded once for several verify rows (threes at 3, 5 and 6 rows, pairs elsewhere; the same bytes
  a row): six-row forward 33.67 -> 31.26 ms (2.7bpw), 32.34 -> 30.26 (1.75bpw); fast bench decode, tok/s, code 4k / 8k
  and prose 4k / 8k: 2.7bpw 128.0 / 162.2, 66.0 / 86.6; 1.75bpw 149.1 / 160.0, 68.3 / 84.3 (1.75bpw code was 140.2 /
  148.0). Both 8cat KLDs unchanged (0.060666116, 0.152457202); all eight code and prose histories equal serial decode.
- With diagnostic fences a staged draft is three stages of ~0.75 ms, the head ~0.69 ms and the Markov pick ~0.61 ms.
- Ruled out: one engine pass for router and layer work (82 -> 9 command buffers, +71 barriers, 15.59 -> 16.23 ms a
  one-row forward), fours sharing a weight walk (1.75bpw eight-row forward 36.23 -> 43.75 ms), the stages' attention
  fused with its epilogue and pairing routed slots in expert prep (both under the bar).

**Prefill against this GPU's roof** (8,192-row chunk, resident, both packs; roof: a dense bf16 projection at 104.9
TFLOP/s and a streaming read at 768 GB/s, `sushi-ubench`; base `578b0279`): fraction of roof, 1.75bpw / 2.7bpw.

| family | fraction of roof |
|---|---|
| routed experts | n24 82.7%, n26 77.9%, n32 76.6%, n40 71.4% / n40 84.2%, n48 74.8%, n56 69.7% |
| shared expert, trunk linears | 89.3%, 90.2% / 88.1%, 89.0% |
| attention | 40.7% / 40.6% |
| indexer | 19.4% / 17.4% |
| Engram GPU, hyper-connections, router | 89.1%, 82.0%, 48.2% / 84.7%, 81.8%, 47.8% |

- The Engram reader on 4 threads until a read reaches the SSD, and the GPU warm window opened at load (fast bench,
  `tests/bench.sh --rungs 4k,8k`, prefill tok/s, page cache primed alike before each launch; base `578b0279` binary
  `3d9206c36aaff585`, final binary `b60afc574664acea`): 1.75bpw code 2,809 / 2,697 -> 2,846 / 2,792, prose 2,326 /
  2,237 -> 2,733 / 2,688; 2.7bpw code 1,432 / 2,720 -> 2,872 / 2,798 (the 4k cell is the first prompt after idle),
  prose 2,251 / 2,253 -> 2,716 / 2,743. Fully cached 8k resets move little (1.75bpw code 2,428.9 -> 2,434.0 ms, prose
  2,454.3 -> 2,435.3); a first prose reset 3,012 -> 2,586 ms (1.75bpw), 3,095 -> 2,692 (2.7bpw). Same bytes: 8cat KLD
  0.152457202 / 0.060666116, two 16,415-token prompts equal on each pack.
- Ruled out: twice the attention span (-35 ms GPU, but more idle: 2,459 -> 2,488 ms wall); parking the Engram consumer
  on an event (round 1's loss was cold pages; with pages primed it ties, and a reverse-order residual stays unexplained).

**DSpark round selection on both STQ packs** (resident A B B A one load an arm, base `644e5f44` binary
`6e14ecc578792ad3`, final binary `bf8f27a0a444f9e7`, 96 samples at nominal pressure; HTTP fast bench beside it):
decode tok/s, base -> final.

| request | 2.7bpw | 1.75bpw |
|---|---|---|
| code 4k | 127.55 -> 128.26 | 149.32 -> 170.50 |
| code 8k | 161.91 -> 166.20 | 160.01 -> 178.74 |
| prose 4k | 65.83 -> 70.11 | 68.07 -> 71.90 |
| prose 8k | 86.38 -> 90.14 | 84.37 -> 84.57 |

- The levers, all of them changing what is proposed and none what is emitted (every history equals serial decode; 8cat
  KLD 0.060666116 / 0.152457202): the confidence calibration learns a bin's correction to the draft's confidence
  (a 5% proposal no longer buys a second verify row); a draft shortens after three low-acceptance rounds and comes back
  after two hits (1.75bpw stage time 2.69 -> 2.09 ms); a confident stage block extends from matching history; short
  prompt copies retry within the allowance, need a second occurrence and stop where equally long matches disagree.
- The one-row and three-row forwards did not move (2.7bpw 15.61 / 22.54 -> 15.54 / 22.48 ms): the gain is the rounds.
- Ruled out: copies backed by one occurrence (2.7bpw code 123.8 / 157.9 tok/s), widening shallow stage purchases (+1%
  at code 8k, slower at 4k), a single K split for six-row expert verify (469.7 -> 475.9 us on 1.75bpw).

**Prefill attention writes its spans into the grouped projection input** (A B B A one load an arm, pages primed after
load, zero physical reads in every wide chunk; base `7f17ab30` binary `d0658a8e380f2cc5`, final binary
`f9379033dca3315f`): each span's epilogue writes its rows into one grouped buffer, so the 640 joins a chunk go (copies
719 dispatches / 64.9 ms -> 79 / 0.5 ms a chunk), and the packed FP4 NAX attention shares a key tile's row sources
by SIMD shuffle (packed attention 417.6 -> 394.9 ms a chunk). Prefill tok/s, base -> final:

| request | 1.75bpw 4k | 1.75bpw 8k | 2.7bpw 4k | 2.7bpw 8k |
|---|---|---|---|---|
| code | 2,853 -> 2,967 | 2,752 -> 2,867 | 2,819 -> 2,990 | 2,726 -> 2,904 |
| prose | 2,699 -> 2,833 | 2,683 -> 2,775 | 2,668 -> 2,808 | 2,619 -> 2,749 |

- The 8,222-row second chunk of a 16,415-token prompt gains as much (1.75bpw code / prose +6.98 / +6.39%, 2.7bpw
  +4.80 / +4.45%); 8cat KLD 0.152457202 / 0.060666116 and every continuation id and saved-state byte unchanged.
- The wide attention bill falls with the buffer it no longer holds (one 8,192-row case 2,424,324,096 -> 1,887,453,184 B).
- Ruled out: packed-word loads with vector tile stores (0.999x / 0.997x at spans 256 / 128).
- Ruled out (decode): last-arrival fusion of the router, split attention + merge and the NAX k-split finishes, where
  the last threadgroup of a dispatch does the next step. Bit-exact, 177-219 fewer dispatches and barriers a one-row
  forward, but +3.7-12.8% slower on both packs: on the two-die M5 Ultra the partials need atomic traffic that costs
  more than the barriers (about 0.75 us each; the router alone saved 0.2-0.8%). The one-row forward is ~98% GPU busy.

<a id="m5u-chunk-handoff"></a>
**The chunk hand-off: a kept pool and layers in flight across a state-only chunk** (GPU idle a 29k-token request,
`[engine] GPU busy` line; then `tests`-free prefill A B A B, one boot an arm, 2 samples a rung, code text with a fresh
nonce each request, `--ctx-size 200000`, AC, `taskpolicy -a`, GPU lock, old `381a49b2`, new the two changes on it;
tok/s):
- The idle came at every 2048-row boundary: per request ~59 ms a chunk before the next chunk's first kernels
  (`sushi_take`, the routed prep, casts), found by a temporary per-pass gap log. Layers in flight alone: idle 894 to
  715 ms, prefill 2,783 to 2,830; with the pool kept as well: 258 ms, 2,968.
- DeepSeek STQ 1.75bpw, old / new: 8k 2,616, 2,823, 2,586, 2,805 / 2,703, 2,921, 2,739, 2,930 (+3.8%); 32k 2,716,
  2,794, 2,699, 2,783 / 2,894, 2,974, 2,907, 2,965 (+6.8%); 64k 2,696, 2,707, 2,664, 2,709 / 2,872, 2,863, 2,839,
  2,859 (+6.1%); GPU idle a request 1,120 to 383 ms; peak equal (132.96 GB at 29k).
- Qwen STQ 2.75bpw (the pool change only), old / new: 8k 3,539, 3,758, 3,523, 3,756 / 3,510, 3,751, 3,518, 3,751
  (level); 32k 3,720, 3,809, 3,710, 3,798 / 3,779, 3,877, 3,773, 3,879 (+1.7%).
- Against mlx-serve's sushi_ds41 plugin on the same box and prompts (this driver, 2 samples, before the change):
  32k code 2,987 plugin / 2,711 Cooler, 64k 2,958 / 2,654; the new arm reads 2,935 and 2,858 at those rungs.

**Ruled out, long context (KLD gate):** the plugin's matrix-unit prefill index scorer (16 query rows a staged key
tile, `matmul2d`) cuts the indexer 113 to 61 ms a 2048-row chunk at 64k, but its sums run in another order and move
picks: on 8 prompts of 18k to 68k tokens (code and prose, 64 teacher-forced positions each) against the release
checkpoint, KLD 0.051939 to 0.054276 (+4.5%), past the 0.01% bar.

## DeepSeek-V4.1 STQ on an M1 Max 32 GB: Sushi Cooler against MLX (2026-11-15)

The first run on a GPU without matrix units. M1 Max (`applegpu_g13s`, 32 GPU cores) 32 GB, macOS 26.5.2, STQ 1.75bpw on
the internal SSD, binary `b772d2a6` (ReleaseFast), `taskpolicy -a`, GPU lock, one load each (engine, then MLX), no
cooldown parity. `sushi bench --rungs 4k --code-only --tokens 128 --ssd-budget-gb 18 --prefill-chunk 512 --ctx-size 16384`
(budget 18: an expert cache of 4.23 GB, 11 slots a layer; `--prefill-chunk 512`: see the note below). The cold 4k request
only: both repeats were cut by the bench's clock rule (below), so this is one sample an arm.

| decode side | prefill tok/s | ttft s | decode tok/s | round ms | decode CPU ms/token | CPU mJ/token | Minstr/token | GPU mJ/token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sushi Cooler (default) | 51 | 80.4 | 2.41 | 510 | 133 | 262 | 775 | 1997 |
| MLX (`--ds41-mlx-engine`) | 48 | 85.8 | 2.14 | 574 | 159 | 315 | 921 | 1945 |

- **The same work on both sides**: the same DSpark round mix (104 attempts, 24 accepts, 93 plain steps). The engine is 13%
  faster in decode and 6% in prefill, for 16 to 17% less host CPU and instructions a token; GPU energy is level (a record).
- **Decode is the SSD's**: a one-row forward takes ~470 ms, ~290 ms of it the expert fill at ~5 GB/s (45 to 51 hits of
  240 picks with 11 slots a layer). The load's warm takes ~330 s on this box (its two 2048-row warm forwards stream 30
  and 47 GB of experts).
- The repeats (4,065 tokens restored, 31 new, 2.4 / 2.2 tok/s) read a median busy clock of 941 / 801 MHz at Nominal
  pressure, under the bench's 1100 MHz abort bar: the GPU waits on the SSD on a chip whose top clock is ~1296 MHz.
- Without `--prefill-chunk`, the 4k request is refused `PrefillDoesNotFit`: the per-request width admits 2048 rows that
  the decoder-pool borrow then cannot cover on 32 GB ([dsv41-memory](dsv41-memory.md#borrow)).

## DeepSeek-V4.1 STQ on Sushi Cooler: release ladder at `2aa5ddaf` (2026-11-12)

The working baseline of the DeepSeek optimization rounds: `tests/bench.sh --tag cooler-p2c
DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw -- --ssd-budget-gb 108 --ctx-size 1000000 --max-tokens 128000`, commit
`2aa5ddaf`, binary SHA-256 `d9b45dce6682cb55`, M5 Max 128 GB, AC, fans at max, `taskpolicy -a`, GPU lock, no Warnings
(no kernel compiled inside a request). The box had run no pack load for the 15 minutes before it: boot at 49 °C,
thermal pressure Nominal at every cell. That wait is not a rule ([tiers](process-measurement.md#optimization-tiers)): a
cell is read with its pressure and clock, never against another run's thermal state. Beside it the v1.6.0 release report's cells (MLX decode and
prefill, `ac3da7aa`), the same protocol. Medians of three decode samples; tok/s.

| rung | code decode | v1.6.0 | prose decode | v1.6.0 | code prefill | v1.6.0 | prose prefill | v1.6.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k | 93.3 | 95.5 | 53.1 | 50.3 | 1,300 | 1,242 | 893 | 858 |
| 8k | 99.6 | 100.8 | 58.4 | 56.5 | 1,476 | 1,493 | 1,311 | 1,093 |
| 16k | 76.2 | 76.5 | 54.4 | 46.9 | 1,524 | 1,497 | 1,427 | 1,247 |
| 32k | 88.7 | 91.1 | 54.1 | 51.3 | 1,480 | 1,468 | 1,374 | 1,191 |
| 64k | 83.4 | 84.8 | 54.0 | 51.8 | 1,417 | 1,383 | 1,313 | 1,264 |
| 128k | 75.2 | 75.1 | 52.3 | 52.2 | 1,272 | 1,266 | 1,195 | 1,172 |

- **Prose decode and prose prefill are ahead of v1.6.0 at every rung** (decode 3 to 16% to 64k, level at 128k; prefill
  2 to 20%). Code prefill is ahead or level but for 8k (1%).
- **Code decode is 0 to 3% under v1.6.0 to 64k and level at 128k.** At an equal round mix a verify pass costs what
  the MLX route's does (one binary, both routes, cooled loads back to back at 16k, 32k and 64k: within 3% either way
  at every pass width), so what is left is the round mix a run draws (the 4k cell ran 52 rounds in one run and 55 in
  another) and under 3% of clock.
- **The run three hours of loads earlier (`7eb2da99`, tag `cooler-p2b`) read Moderate and Heavy pressure at the long
  rungs** and 1 to 5% lower there (code 128k 74.2 at Heavy, prose 64k 50.1 at Moderate): the box moved those
  cells, not code. Since it: the draft's Markov kernel (`e27483db`).
- The run before that (`f9cacade`, tag `cooler-p2a`) is not a measurement: one window compiled a kernel inside a
  request (fixed in `771cbaca`), and its copy rounds went to 16 rows after one whole round (`7eb2da99` changed the
  rule), which cost its code cells 88.7 at 8k, 78.3 at 64k and 67.6 at 128k.
- **Where a decode request's GPU time goes** (per-kernel profile of one greedy request, 75 rounds, `7f726d0d`): the
  routed experts' pair and down kernels 37%, the trunk's row kernels 23%, attention 7%, the prefill GEMMs of the
  request's own prompt tail 6%, the draft's stage experts 2%,
  hyper-connections 5%; every small glue dispatch together (finishes, copies, casts, norms) 5%. The GPU is busy 98%
  of the request. Prefill (25.8k tokens): the two GEMM families 62%, attention 16%.

### Prefill after the kept scales (`2c2b36cc`, fast bench)

`tests/bench.sh --tag p2-scales --rungs 8k,32k`, the same pack and flags, the source tree of `2c2b36cc` (on `404e8b38`: a ranged
route hands its pass over before each read, and an expert's scales are read from the SSD once), binary SHA-256
`1ac58f779286f1b8`, M5 Max, AC, fans at max, `taskpolicy -a`, GPU lock, boot at 49 °C, Nominal. Baseline: the table above,
recorded, not rerun.

| rung | code prefill | was | prose prefill | was |
|---|---:|---:|---:|---:|
| 8k | 1,576 | 1,476 | 1,339 | 1,311 |
| 32k | 1,500 | 1,480 | 1,434 | 1,374 |

- The micro indicator that decided it: on one 25.8k-token prompt the GPU's idle time fell from 2,864 to 2,076 ms of
  18.6 s (`[engine] since load:`, uncooled loads back to back, same reply bytes).
- Decode at an equal round mix costs the same a round (code 8k: 56.2 ms a round in both runs on the 52-round sample,
  55.4 against 54.3 to 54.7 on the 47-round one); the code 8k cell reads 93.8 against 99.6 because one of its three
  samples drew a 49-round mix. The ledger gives the scales 0.68 GB, 262 slots a layer for 264.
- What is left of the idle is the trellis reads of the layers that miss the most (sixty experts a chunk on some
  encoder layers, 47 ms of reads against 16 ms of GEMMs to hide them behind).

### Engram batch reads at 64 threads (fast bench)

`tests/bench.sh --tag p2-engram --rungs 4k,8k`, the same pack and flags, the source tree of this change on `2877a95e`,
M5 Max, AC, fans at max, `taskpolicy -a`, GPU lock, boot at 49 °C, Nominal. Baseline: the table above, recorded, not rerun.

| rung | code prefill | was | prose prefill | was | code decode | was | prose decode | was |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k | 1,324 | 1,300 | 1,169 | 893 | 95.7 | 93.3 | 53.1 | 53.1 |
| 8k | 1,528 | 1,476 | 1,390 | 1,311 | 100.8 | 99.6 | 56.1 | 58.4 |

- The micro indicator that decided it: the read pattern replayed on the layer-1 table (two `pread`s a row, random
  rows, arms interleaved, third pass): 3,072 rows 17.2 / 13.0 / 12.3 ms at 16 / 32 / 64 threads, 12,288 rows
  66 / 50 / 47 ms, 49,152 rows 254 / 195 / 180 ms. Past 64 the SSD answers no sooner.
- The bench reads the same corpus every run, so its Engram rows may sit in the page cache: these cells show no loss,
  not the gain. A prompt of fresh text waited 309 ms on the rows of its first 2,048-token chunk (one load, uncooled).

### Attention scores with the keys as the left operand (fast bench)

`tests/bench.sh --tag p2-attn --rungs 4k,8k`, the same pack and flags, the source tree of this change on `a7fd31db`,
M5 Max, AC, fans at max, `taskpolicy -a`, GPU lock, boot at 49 °C, Nominal. Baseline: the Engram table above, recorded,
not rerun.

| rung | code prefill | was | prose prefill | was | code decode | was | prose decode | was |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k | 1,372 | 1,324 | 1,192 | 1,169 | 94.6 | 95.7 | 53.3 | 53.1 |
| 8k | 1,560 | 1,528 | 1,431 | 1,390 | 101.8 | 100.8 | 59.0 | 56.1 |

- The micro indicator that decided it: `sushi-ubench run dsv41.picks_span`, arm `packed_nax`, 7 rounds: a 256-row span
  1.6-1.7 to 1.5-1.6 ms, a 128-row span 0.9-1.0 to 0.9, the same heads byte for byte
  ([engine-kernels](engine-kernels.md)). The kernel is 16% of a long prompt's prefill GPU time, so the cells above
  show no loss; the gain is inside their run-to-run spread.

### Hyper-connection mix on the matrix units (fast bench)

`tests/bench.sh --tag p2-hcmix --rungs 4k,8k`, the same pack and flags, the source tree of this change on `42c364c6`,
M5 Max, AC, fans at max, `taskpolicy -a`, GPU lock, boot at 49 °C, Nominal. Baseline: the attention table above,
recorded, not rerun.

| rung | code prefill | was | prose prefill | was | code decode | was | prose decode | was |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k | 1,400 | 1,372 | 1,228 | 1,192 | 91.0 | 94.6 | 55.8 | 53.3 |
| 8k | 1,546 | 1,560 | 1,435 | 1,431 | 92.8 | 101.8 | 57.6 | 59.0 |

- The micro indicator that decided it: `sushi-ubench run dsv41.hc_stages`, 9 rounds, 2048 rows: mix 1.0 to 0.2 ms, the
  attention stage 1.2 to 0.4, the FFN stage 2.0 to 1.0 ([dsv41-arch](dsv41-arch.md)). On a profiled 25.8k-token
  request (`SUSHI_ENGINE_KERNEL_PROF=all`) the mix's 773 dispatches went from 588 ms to 204 ms, 2.5% of the request's
  GPU time; the prefill cells above carry that inside their run-to-run spread.
- The decode cells are other texts, not another decode: the prefill's bytes moved at rounding level, the greedy
  continuation diverged, and a code round at 8k accepted 3.92 to 4.12 tokens against 4.45. The decode forward is
  unchanged, and the same request sent three times, greedy and seeded, gives one reply each.

### Release ladder at `96220dc6` (2026-11-13, the series' record)

`tests/bench.sh --tag cooler-p2d`, the same pack and flags, commit `96220dc6`, binary SHA-256 `c3930da767fa3faf`, M5 Max
128 GB, AC, fans at max, `taskpolicy -a`, GPU lock, boot at 49 °C, no Warnings (no kernel compiled inside a request).
The box had run the full test suite until a minute before the boot: pressure read Nominal through the code arm and the
prose arm to 32k, Moderate from prose 40k, Heavy from prose 106k. Beside it the `2aa5ddaf` table above, recorded, not
rerun. Since that table: the kept scales, the Engram batch reads, the attention scores and the hyper-connection mix
(the four fast benches above), and the snapshot before the last assistant opener.

| rung | code decode | was | prose decode | was | code prefill | was | prose prefill | was |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k | 94.5 | 93.3 | 56.0 | 53.1 | 1,395 | 1,300 | 874 | 893 |
| 8k | 91.5 | 99.6 | 58.0 | 58.4 | 1,578 | 1,476 | 1,437 | 1,311 |
| 16k | 80.2 | 76.2 | 54.1 | 54.4 | 1,557 | 1,524 | 1,496 | 1,427 |
| 32k | 91.7 | 88.7 | 58.2 | 54.1 | 1,534 | 1,480 | 1,440 | 1,374 |
| 64k | 85.4 | 83.4 | 50.5 (Moderate) | 54.0 | 1,462 | 1,417 | 1,370 (Moderate) | 1,313 |
| 128k | 74.1 | 75.2 | 51.0 (Heavy) | 52.3 | 1,297 | 1,272 | 1,254 (Heavy) | 1,195 |

- **Prefill is 2 to 10% above the `2aa5ddaf` table at every rung but the first prose window**, and above v1.6.0 at
  every rung (code 2 to 12%, prose 2 to 31%). The first prose window (874) is the cold one: its Engram rows came off
  the SSD after the suite had turned the page cache over.
- **Code decode moves with the text, not with the round**: the 8k cell ran 50 to 54 rounds at 54.3 to 56.9 ms where
  the `2aa5ddaf` run ran 47 to 51 at 54.3 to 56.2 ms. The hyper-connection mix moved the prefill's bytes at rounding
  level, so the greedy continuations are other texts: 16k ran 67 rounds for 73 and 64k 63 for 65, 32k the same 57
  (48.3 to 52.3 ms a round against 49.1 to 51.9).
- **Prose decode is level or ahead at Nominal** (4k to 32k) and 2 to 6% under at 64k and 128k, the two cells read at
  Moderate and Heavy pressure against a rested box's.

<a id="decode-fusions"></a>
### Decode fusions on Sushi Cooler (phase 2.5)

DeepSeek-V4.1-Flash STQ 1.75bpw, `--ssd-budget-gb 108`, M5 Max, AC, fans at max, GPU lock, `taskpolicy -a`, the load's
own forward timer at 4096 keys (`SUSHI_DECODE_FWD_UBENCH`), 400 forwards an arm with the arms alternating every 8
forwards in one load (a temporary switch, removed): passes run one after another drift 5% with the box's heat and
cannot read 1%. Tree: `b36d14fd` plus the stack. Each number is the stack over main's path; a load's first pair
compiles the other arm's kernels inside the loop and is left out.

| | dispatches a forward | stack / main, pass by pass |
|---|---|---|
| one row (a serial step) | 998 -> 918 | 0.9665, 0.9679; an earlier load 0.9782 |
| three rows (a verify block) | 1,120 -> 1,000 | 0.9630, 0.9659, 0.9614; an earlier load 0.9669, 0.9607 |

The folds, each over the stack without it where it was read alone (two passes):

| fold | one row | three rows |
|---|---|---|
| the stacked attention-input launch norms `wq_a`'s rows in its finish (-39 dispatches) | 0.9958, 0.9953 | 0.9990, 0.9947 |
| `wo_b` reads `wo_a`'s partials (-39; served at one row) | 0.9974, 0.9932 | 1.0107, 1.0168 |
| the attention stage's split off the FFN stage's critical path | 0.9858, 0.9824 | 0.9835, 0.9982 |
| the router's top-k in two barriers | 1.0009 | 0.9992 |
| `wo_b`'s finish expands the stream, the FFN stage is the plain kernel; the two transposed copies of a verify block go (-120 at three rows) | in the stack | in the stack |

- The pair is served at one row only: at three rows `wo_b` goes from 49.8 to 62.1 us for 8.6 us of dispatches
  saved, at one row from 45.4 to 47.5 us for 4.0 saved (`SUSHI_ENGINE_KERNEL_PROF=all`, standalone us a kernel).
- **One row of a layer before the stack, standalone us a kernel**: hc_stage 9.7, wq_a 14.1, finish 3.7, rms 3.5,
  wq_b 49.3, rope_kv_ring 7.5, attn_split 26.7, attn_merge 5.8, wo_a 36.0, finish 4.0, wo_b 45.4, finish 3.6,
  hc_stage_z 19.3, gate 10.1, route_split_slots 9.7, fz_prep 4.6, fz_pair 100.8, fz_mid 5.2, fz_down 51.7, reduce
  7.1: 417 us, the thirteen small kernels 94 us (22%); at three rows a layer is 885 us, `hc_stage_z` 29.6.
- **What moved** (a later load, whose small kernels all read about 0.7 us higher): hc_stage_z 19.3 -> the plain stage
  10.1 at one row, 29.6 -> 12.9 at three; finish + rms 7.2 -> 5.5; route 9.7 -> 9.3; two 4.8 us copies gone at three rows.
- **Fast bench** (`tests/bench.sh --tag p25-stack --rungs 4k,8k`, the stack's tree, same pack and flags, AC, fans max,
  GPU lock; beside the `cooler-p2d` rows above, recorded, not rerun; the output is the same bytes, so the code rounds
  are the same rounds): prose decode 57.4 and 60.8 tok/s at 4k and 8k against 56.0 and 58.0 (most prose rounds are
  one-row steps); code 8k 53.0 to 53.7 ms a round against 54.3 to 56.9 (92.0 tok/s against 91.5); code 4k 92.9
  against 94.5, inside its samples' spread (88 to 98 both runs).
- **Not built, priced against these numbers**: the attention merge into `wo_a`'s staging (its exps and unrope would
  repeat in every threadgroup, as the pair's finish does); a self-preparing expert pair and a fused-mid down
  ([measured slower](engine-exl3-experts.md)); gate + router in one threadgroup (3.9 MB through one group); a finish
  summed by the last-arriving threadgroup (recorded at no gain, and it rests on unordered plain writes).

<a id="sampled-draw"></a>
### Sampled draw as one kernel (micro indicator)

One process, vocabulary 129,280, f32 logits, suppress mask on, temperature 0.8, 300 calls read after 2,000 warm ones,
`taskpolicy -a`, no lock (no model), M5 Max, AC; GPU busy per call from the engine's own clock. Old chain: the shared
sampler's ops on the engine at `2948fa9d` (sort, cumsum, where, softmax, log, random bits, Gumbel, argmax, a draw a
row); kernel: this change on it. Rows: a head 22 nats over a Gaussian bulk falling 0.5 nat a rank (peaked) or 0.05
(broad), and the bulk alone (flat). us a call, dispatches in brackets.

| draw | old chain | kernel, peaked | kernel, broad | kernel, flat |
|---|---:|---:|---:|---:|
| 3-row block, top_p 0.95 | 574 (99) | 115 (2) | 119 | 375 |
| 3-row block, top_k 40 and top_p 0.95 | 430 (101) | 121 (2) | 118 | 119 |
| 3-row block, top_k 40 | 427 (98) | 121 (2) | 117 | 119 |
| 3-row block, no filter | 333 (78) | 68 (2) | 68 | 68 |
| serial step, top_p 0.95 | 295 (48) | 110 (2) | 114 | 367 |
| serial step, top_k 40 and top_p 0.95 | 214 (50) | 116 (2) | 112 | 114 |
| serial step, top_k 40 | 206 (47) | 115 (2) | 111 | 114 |
| serial step, no filter | 128 (27) | 63 (2) | 63 | 63 |

- The old chain reads the same on every row kind (within 2 us). The kernel's two dispatches are the suppress mask
  and the draw.
- **A sampled three-row DSpark round loses 0.31 to 0.46 ms of GPU time and 97 dispatches**, about 1% of a 41 ms
  round; a filtered serial step 0.09 to 0.19 ms.
- **The one loss**: a nucleus alone over a flat row, whose shortlist does not fit, takes the descents (375 us a block,
  367 us a serial step against the chain's 295). A model's rows are peaked; the route is the exact answer for one
  that is not.
- Every kernel cell was read twice. Three of the 48 readings sat 20 to 90 us over their twin (139 against 121, 96
  against 68, 206 against 115), each in another cell, and the twin is given. A reading taken before the GPU reaches
  its clock is worse: 244 and 351 us where the warmed one reads 115, hence the 2,000 calls.

## v1.2.0-dev release context ladder

[Version summary and full table](bench/v1.2.0-dev/summary.md), commit `73a9659c38f4818f399bdd2cc32309e348a3077c`, ReleaseFast on Apple M5 Max 128 GB, 2026-10-05. llmprobe 0.6.15, `--bench-only --rungs 2k,4k,8k,16k,32k,64k,128k`, GLM 3 runs and subsequent Qwen/MiMo 2 runs. `taskpolicy -a`, per-model GPU lock, fans max, server stop followed by 60 s idle. Prior release reference inherited without rerun or speedup claim; per-model reports retain scenario samples and probe notes.

## v1.2.0-dev2 GLM context ladders

[Version summary and both GLM reports](bench/v1.2.0-dev2/summary.md), runtime commit `6731e2db5cace6c2c090dac0305d54a90ec10fb9`, ReleaseFast on Apple M5 Max 128 GB, 2026-10-06. llmprobe 0.6.15, three measured runs, 2K–128K, default A4 g64 DFlash2 and kv8. Interactive QoS, one model per GPU-lock run, maximum fans, 60 s between servers. Full reports retain scenario samples, acceptance, speculative ceilings and probe notes.

The two reports above are Sushi-2.3bpw and Sushi-2.5bpw (W12), both earlier packs. Shipped Sushi-2.4bpw (K2.25/K2.5 W14,
A6 trunk), same ladder: [v1.2.0 release bench](bench/v1.2.0/summary.md), decode 47.0 / 47.9 / 49.5 / 49.0 / 43.4 / 44.9 /
42.1 and prefill 863 / 831 / 818 / 810 / 790 / 712 / 613 tok/s at 2K–128K (`e26fd471`).

## v1.2.0 release context ladder

[Version summary and per-model reports](bench/v1.2.0/summary.md), 2026-10-07, Apple M5 Max 128 GB. llmprobe 0.6.15, `--bench-only` 2K–128K, 2 runs. `taskpolicy -a`, per-model GPU lock, fans max, 3 minutes idle before each server. Qwen 2.6bpw/4bpw and MiMo 2.3bpw on `177c526f`, GLM 2.4bpw on `e26fd471`.

## v1.2.1 release context ladder

[Version summary and per-model reports](bench/v1.2.1/summary.md), 2026-10-08, Apple M5 Max 128 GB. llmprobe 0.6.15, `--bench-only` 2K–128K, 2 runs. `taskpolicy -a`, per-model GPU lock, fans max, 3 minutes idle before each server. All four on `975a7694`.

## v1.2.2 release context ladder

[Version summary and per-model reports](bench/v1.2.2/summary.md), 2026-10-11, Apple M5 Max 128 GB. llmprobe 0.6.15,
`--bench-only` 2K–128K, 2 runs, all on AC power. `taskpolicy -a`, per-model GPU lock, fans max, at least 60 s idle
before each server. One binary built from `bb9adb6a`.
- Qwen 2.6bpw and 4bpw come from the first pass.
- MiMo 2.3bpw comes from a fresh AC rerun: its first-pass run crossed onto battery, as did GLM's, and battery slowed GLM 8–18%.
- GLM 2.4bpw comes from the release binary `29107ce9` (SHA `98d1760b`), after the DFlash2 in-place commit fix.

## Hy4-Flash STQ 4bpw N=1 resident baseline after Hy4 speed + FC metallib waves (`8643088f`, M5 Ultra 256 GB)

Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock, quiet box (`QUIET`), shipping defaults (TF32
on, private SSD prefix cache, no cooldown), `sushi bench` (`--tokens 256` code, `128` prose), zero late compiles
(`compiled=0`) and zero `PlanMiss` across every rung; commit `8643088f` (binary SHA-256 `05fbc2c4eba9a65b`,
`sushi.metallib` SHA-256 `352ff597f4bc33f6`, `88.54 MiB`, `5,362` functions — down `-67.0%` from `268 MB` and `-49.6%`
from `06fd493b`'s `175.8 MiB`, stacking Hy4 Track 1 arch speed `cedd54da`, Track 2 EXL3 speed `92407893`, shared/arch
FC fold `5d8bd02f`, EXL3 `OTPT` FC fold `5f0a0eda` (#149), and `ops_all` FC fold `8643088f`).

Server flags: `--kv-quant 8` (Spec ON `dfly2`) and `--kv-quant 8 --no-mtp` (Spec OFF). Warm repeat-load on `8643088f`:
Spec ON `8.5 s` (`8,478 ms`, `1,920` pipelines from binary archive in `280 ms`, `0 ms` warm forwards, model bill
`81.6 GB` of `245.5 GB`, chunk `4096`; cold `34 s`); Spec OFF `8.6 s` (`8,553 ms`, `1,808` pipelines in `265 ms`,
`0 ms` warm forwards, model bill `81.1 GB` of `245.7 GB`; cold `23 s`). All Spec OFF rungs ran `Nominal` (except `code 4k`
`Moderate`); Spec ON code rungs ran `Nominal` (`1620 MHz`), while Spec ON `prose 16k..64k` ran under `Heavy` thermal
pressure (`1607–1620 MHz`).

Spec ON (`dfly2`), tok/s (prefill = window ending at rung, net of restore; decode = median of 3 samples):

| rung | code prefill (`8643088f`) | `06fd493b` | `75a20f8b` | prose prefill (`8643088f`) | `06fd493b` | `75a20f8b` | code decode (`8643088f`) | `06fd493b` | `75a20f8b` | prose decode (`8643088f`) | `06fd493b` | `75a20f8b` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k | 2,106 | 2,007 | 1,981 | 1,716 | 1,766 | 1,753 | 171.9 | 176.1 | 175.4 | 78.1 | 75.8 | 74.9 |
| 8k | 1,923 | 1,964 | 1,951 | 1,742 | 1,755 | 1,746 | 171.0 | 163.3 | 163.5 | 100.3 | 99.5 | 98.9 |
| 16k | 1,999 | 1,949 | 1,939 | 1,810 | 1,855 | 1,848 | 138.7 | 129.2 | 128.2 | 78.9 | 67.3 | 66.7 |
| 32k | 2,017 | 1,910 | 1,902 | 1,837 | 1,873 | 1,869 | 116.9 | 148.8 | 148.5 | 75.7 | 80.1 | 79.2 |
| 64k | 1,959 | 1,838 | 1,830 | 1,848 | 1,824 | 1,818 | 83.9 | 108.6 | 107.6 | 71.8 | 66.9 | 65.7 |
| 128k | 1,882 | 1,661 | 1,692 | 1,817 | 1,710 | 1,707 | 120.4 | 120.7 | 119.1 | 69.4 | 64.1 | 63.4 |

Spec OFF (`--kv-quant 8 --no-mtp`), tok/s (`8643088f` vs `06fd493b`, `75a20f8b`, and `b18faea6` code `4k/32k/128k`):

| rung | code prefill (`8643088f`) | `06fd493b` | `75a20f8b` | prose prefill (`8643088f`) | `06fd493b` | `75a20f8b` | code decode (`8643088f`) | `06fd493b` | `75a20f8b` | prose decode (`8643088f`) | `06fd493b` | `75a20f8b` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k | 2,105 | 2,048 | 2,027 | 2,029 | 2,012 | 1,978 | 68.6 | 67.3 | 66.4 | 68.6 | 67.2 | 66.3 |
| 8k | 1,947 | 1,990 | 1,972 | 1,886 | 1,959 | 1,934 | 68.5 | 67.2 | 66.1 | 68.6 | 67.2 | 66.3 |
| 16k | 2,027 | 1,968 | 1,921 | 1,963 | 1,959 | 1,929 | 68.4 | 66.8 | 66.1 | 68.4 | 66.9 | 66.1 |
| 32k | 2,033 | 1,928 | 1,907 | 1,977 | 1,946 | 1,930 | 67.7 | 66.3 | 65.6 | 67.4 | 66.4 | 65.4 |
| 64k | 1,975 | 1,846 | 1,833 | 1,946 | 1,874 | 1,852 | 66.5 | 64.9 | 64.4 | 66.2 | 65.2 | 64.3 |
| 128k | 1,913 | 1,714 | 1,705 | 1,891 | 1,731 | 1,723 | 64.1 | 62.9 | 62.1 | 63.9 | 62.8 | 60.5 |

- Against `06fd493b`, Spec OFF beats baseline on all 12 decode cells (code decode `68.6 -> 64.1 tok/s`, `+1.9%` to `+2.5%`;
  prose decode `68.6 -> 63.9 tok/s`, `+1.5%` to `+2.2%`) and 10 of 12 prefill cells (`4k/16k/32k/64k/128k` code `+2.8%`
  to `+11.6%`, peaking at `2,105 tok/s` at `4k` and `1,913 tok/s` at `128k`, `+26.6%` over `b18faea6`; prose `+0.2%` to
  `+9.2%`, reaching `1,891 tok/s` at `128k`). The `8k` ladder window (`new = 4,127 = 4,096 + 31`) splits a 31-token tail
  chunk under the static bill's fixed `4096` chunk.
- Spec ON beats `06fd493b` on `4k/16k/32k/64k/128k` code prefill (`+2.6%` to `+13.3%`, reaching `1,882 tok/s` at `128k`)
  and 5 of 6 prose decode rungs (mean `79.0` vs `75.6 tok/s`, `+4.5%`; `16k` `+17.2%`, `64k` `+7.3%`, `128k` `+8.3%`). On
  Spec ON `code 32k`/`64k`, `4aef2f1c`'s FP32 accumulator collapse shifted the greedy continuation trajectory and lowered
  `dfly2` draft acceptance (`64k`: `avg_per_round = 0.68`, `plain = 68`) even though per-step hardware speed improved
  across all widths (`S = 1..8`).
- 8-category 16x512 KLD (`MLX_ENABLE_TF32=0`): `0.024284` to-first-EOS (`96.09%` top-1, cosine `0.991578`, `7,859`
  positions) and `0.026234` all-positions (`96.01%` top-1, cosine `0.991385`) — bit-exact to pre-FC `92407893` across all
  3 subsequent FC metallib landings (`5d8bd02f`, `5f0a0eda`, `8643088f`).

## DeepSeek-V4.1-Flash STQ 2.7bpw N=1 resident baseline after FC metallib + DS41 speed waves (`dd2cfe79`, M5 Ultra 256 GB)

Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock, quiet box (`QUIET`), shipping defaults (TF32
on, private SSD prefix cache, no cooldown), `sushi bench` (`--tokens 256` code, `128` prose), zero late compiles
(`compiled=0`) and zero `PlanMiss` across every rung; commit `dd2cfe79` (binary SHA-256 `56e7b881f6abae25`,
`sushi.metallib` SHA-256 `9863d38c2dd9abb3`, `104.61 MiB`, `7,348` functions — down `-61.0%` from `268 MB` after all 5
Cooler FC metallib conversions, static bill + unified D97 arena `1055b11d` with resident no-alias fix `dd2cfe79`, EXL3
prefill/decode speed Wave 1 `816338c5`, and DS41 arch speed Wave 2 `35e3cb0d`).

Warm repeat-load on `dd2cfe79`: Spec ON (`dspark`) `16.2 s` (`1,457` pipelines from binary archive in `59 ms`, `0 ms`
warm forwards, model bill `195.3 GB` of `245.8 GB`); Spec OFF (`--no-mtp`) `16.8 s` (`1,301` pipelines in `78 ms`,
`0 ms` warm forwards, model bill `190.8 GB` of `245.7 GB`). All Spec ON code rungs ran `Nominal` at `1620 MHz`; Spec ON
`prose 16k` prefill ladder ran under `Heavy` thermal pressure (`1510 MHz`, `2,500 tok/s`, vs `2,690 tok/s` at `Nominal`
in Spec OFF).

Spec ON (`dspark`), tok/s (prefill = window ending at rung, net of restore; decode = median of 3 samples):

| rung | code prefill (`dd2cfe79`) | `06fd493b` | `v1.8.0` | prose prefill (`dd2cfe79`) | `06fd493b` | `v1.8.0` | code decode (`dd2cfe79`) | `06fd493b` | `v1.8.0` | prose decode (`dd2cfe79`) | `06fd493b` | `v1.8.0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k | 3,040 | 2,773 | 2,643 | 2,389 | 2,256 | 2,078 | 151.2 | 139.4 | 129.0 | 84.2 | 73.9 | 70.6 |
| 8k | 3,133 | 2,937 | 2,771 | 2,349 | 2,332 | 2,167 | 197.9 | 186.8 | 167.0 | 100.7 | 99.0 | 90.8 |
| 16k | 3,445 | 3,127 | 2,983 | 2,500 | 2,488 | 2,356 | 140.6 | 141.8 | 124.6 | 75.7 | 76.0 | 74.2 |
| 32k | 3,608 | 3,243 | 3,044 | 2,607 | 2,503 | 2,383 | 183.1 | 175.0 | 152.9 | 87.7 | 81.3 | 78.4 |
| 64k | 3,563 | 3,228 | 2,873 | 2,714 | 2,558 | 2,194 | 166.9 | 172.1 | 143.2 | 75.9 | 70.5 | 71.0 |
| 128k | 3,394 | 3,087 | 2,453 | 2,647 | 2,428 | 1,976 | 139.3 | 130.1 | 120.0 | 77.2 | 78.5 | 78.7 |

Spec OFF (`--no-mtp`), tok/s (`dd2cfe79` vs `06fd493b` and `b18faea6` code `4k/32k/128k`):

| rung | code prefill (`dd2cfe79`) | `06fd493b` | `b18faea6` | prose prefill (`dd2cfe79`) | `06fd493b` | code decode (`dd2cfe79`) | `06fd493b` | `b18faea6` | prose decode (`dd2cfe79`) | `06fd493b` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k | 3,038 | 3,080 | 2,842 | 2,405 | 2,298 | 70.0 | 68.5 | 63.4 | 70.0 | 68.7 |
| 8k | 3,167 | 2,947 | · | 2,423 | 2,378 | 69.9 | 68.7 | · | 69.9 | 67.8 |
| 16k | 3,455 | 3,143 | · | 2,690 | 2,467 | 69.5 | 68.3 | · | 69.6 | 68.1 |
| 32k | 3,613 | 3,273 | 3,034 | 2,725 | 2,483 | 69.1 | 68.0 | 63.0 | 69.2 | 68.0 |
| 64k | 3,574 | 3,222 | · | 2,730 | 2,556 | 68.4 | 67.4 | · | 68.5 | 67.3 |
| 128k | 3,409 | 3,095 | 2,332 | 2,663 | 2,460 | 67.6 | 66.5 | 61.3 | 67.7 | 66.5 |

- Against `06fd493b` (post-SPEC1/PAIR1), Spec ON code prefill improves `+6.7%` to `+11.3%` on all 6 rungs (peaking at
  `3,608 tok/s` at `32k` and `3,394 tok/s` at `128k`, `+38.4%` over `v1.8.0`); mean Spec ON code decode rises `157.5 ->
  163.2 tok/s` (`+3.6%`, peaking at `197.9 tok/s` at `8k`, `+17.0%` mean over `v1.8.0`); Spec ON prose decode jumps
  `+7.7%` to `+13.9%` at `4k/32k/64k`.
- Spec OFF beats `06fd493b` on 23 of 24 cells (code decode `70.0 -> 67.6 tok/s`, `+1.5%` to `+2.2%`; prose decode
  `70.0 -> 67.7 tok/s`, `+1.8%` to `+3.1%`; `8k..128k` code prefill `+7.5%` to `+10.9%`, peaking at `3,613 tok/s`;
  all 6 prose prefill rungs `+1.9%` to `+9.7%`).
- 8-category 16x512 KLD (`deepseek-v41-flash-1017-native-cp16-cooler-v2`, `MLX_ENABLE_TF32=0`): `0.056938` all-positions
  (`94.37%` top-1, cosine `0.9711`) and `0.032055` to-first-EOS (`94.80%` top-1, cosine `0.9798`, `6,347` positions) —
  `-5.2%` better than the `0.060060` reference.

## DeepSeek-V4.1 and Hy4-Flash STQ N=1 resident baselines after SPEC1 + PAIR1 (`06fd493b`, M5 Ultra 256 GB)

Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock per arm, shipping defaults (TF32 on, private SSD
prefix cache, no cooldown), `sushi bench` (`--tokens 256` code, `128` prose), zero late compiles (`compiled=0`) and zero
`PlanMiss` across every rung; commit `06fd493b` (binary SHA-256 `ea1377081937b0ee`, `sushi.metallib` SHA-256
`abd94929959e1602`, `175.8 MiB`, `11,128` functions — after DS41 Landing 1, Hy4 Landing 2, `SPEC1` MMA `* 4096.0h` fold
+ `FC_NHW` leaf arms, and `PAIR1` 21-rate decode + direct pair constants).

### DeepSeek-V4.1-Flash STQ 2.7bpw (`06fd493b` vs Landing 1 `68db642b` and v1.8.0 `7c8d11d1`)

Warm repeat-load on `06fd493b`: Spec ON (`dspark`) `21.4 s` (`1,455` pipelines from manifest, `0 ms` warm forwards);
Spec OFF (`--no-mtp`) `20.0 s` (`1,299` pipelines from manifest, `0 ms` warm forwards). Code `4k` prefill cells below come
from the clean warm-loaded `4k` re-stamp (`2,773` Spec ON, `3,080` Spec OFF; the initial cold-boot `4k` request had
startup contention while `8k..128k` and all prose/decode cells were clean).

Spec ON (`dspark`), tok/s (prefill = window ending at rung, net of restore; decode = median of 3 samples):

| rung | code prefill (`06fd493b`) | `68db642b` | `v1.8.0` | prose prefill (`06fd493b`) | `68db642b` | `v1.8.0` | code decode (`06fd493b`) | `68db642b` | `v1.8.0` | prose decode (`06fd493b`) | `68db642b` | `v1.8.0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k | 2,773 | 2,685 | 2,643 | 2,256 | 2,140 | 2,078 | 139.4 | 137.5 | 129.0 | 73.9 | 73.3 | 70.6 |
| 8k | 2,937 | 2,838 | 2,771 | 2,332 | 2,242 | 2,167 | 186.8 | 184.9 | 167.0 | 99.0 | 98.0 | 90.8 |
| 16k | 3,127 | 2,977 | 2,983 | 2,488 | 2,464 | 2,356 | 141.8 | 139.6 | 124.6 | 76.0 | 77.0 | 74.2 |
| 32k | 3,243 | 3,033 | 3,044 | 2,503 | 2,394 | 2,383 | 175.0 | 173.3 | 152.9 | 81.3 | 80.6 | 78.4 |
| 64k | 3,228 | 3,065 | 2,873 | 2,558 | 2,418 | 2,194 | 172.1 | 170.0 | 143.2 | 70.5 | 69.8 | 71.0 |
| 128k | 3,087 | 2,994 | 2,453 | 2,428 | 2,389 | 1,976 | 130.1 | 128.9 | 120.0 | 78.5 | 78.1 | 78.7 |

Spec OFF (`--no-mtp`), tok/s (`06fd493b` vs `68db642b` and `b18faea6` code `4k/32k/128k`):

| rung | code prefill (`06fd493b`) | `68db642b` | `b18faea6` | prose prefill (`06fd493b`) | `68db642b` | code decode (`06fd493b`) | `68db642b` | `b18faea6` | prose decode (`06fd493b`) | `68db642b` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k | 3,080 | 2,871 | 2,842 | 2,298 | 2,262 | 68.5 | 67.6 | 63.4 | 68.7 | 67.6 |
| 8k | 2,947 | 2,883 | · | 2,378 | 2,323 | 68.7 | 67.6 | · | 67.8 | 67.6 |
| 16k | 3,143 | 3,022 | · | 2,467 | 2,459 | 68.3 | 67.2 | · | 68.1 | 67.2 |
| 32k | 3,273 | 3,189 | 3,034 | 2,483 | 2,496 | 68.0 | 66.9 | 63.0 | 68.0 | 66.9 |
| 64k | 3,222 | 3,176 | · | 2,556 | 2,501 | 67.4 | 66.2 | · | 67.3 | 66.3 |
| 128k | 3,095 | 3,048 | 2,332 | 2,460 | 2,401 | 66.5 | 65.6 | 61.3 | 66.5 | 65.6 |

- Against v1.8.0 (`7c8d11d1`), Spec ON beats every code and prose prefill rung (`+4.8%` to `+25.8%` code, `+5.0%` to
  `+22.9%` prose) and every code decode rung (`+8.1%` to `+20.2%`, mean `157.5` vs `139.5 tok/s`, `+13.0%`).
- Incremental `SPEC1` + `PAIR1` gain over Landing 1 (`68db642b`): Spec ON code prefill `+3.1%` to `+6.9%` and code
  decode `+0.9%` to `+1.6%` across all 6 rungs; Spec OFF code decode `+1.3%` to `+1.8%` across all 6 rungs (`+7.9%` to
  `+8.5%` over `b18faea6`).

### Hy4-Flash STQ 4bpw (`06fd493b` vs Landing 2 `75a20f8b` and `b18faea6`)

Server flags: `--kv-quant 8` (Spec ON `dfly2`) and `--kv-quant 8 --no-mtp` (Spec OFF). Spec ON `code 128k` ran under
`Heavy` thermal pressure (`1,661 tok/s`, vs `1,714 tok/s` at `Nominal` in Spec OFF).

Spec ON (`dfly2`), tok/s:

| rung | code prefill (`06fd493b`) | `75a20f8b` | `b18faea6` | prose prefill (`06fd493b`) | `75a20f8b` | `b18faea6` | code decode (`06fd493b`) | `75a20f8b` | `b18faea6` | prose decode (`06fd493b`) | `75a20f8b` | `b18faea6` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k | 2,007 | 1,981 | 1,931 | 1,766 | 1,753 | 1,702 | 176.1 | 175.4 | 142.6 | 75.8 | 74.9 | 68.9 |
| 8k | 1,964 | 1,951 | 1,931 | 1,755 | 1,746 | 1,718 | 163.3 | 163.5 | 114.6 | 99.5 | 98.9 | 89.6 |
| 16k | 1,949 | 1,939 | 1,898 | 1,855 | 1,848 | 1,817 | 129.2 | 128.2 | 116.1 | 67.3 | 66.7 | 67.0 |
| 32k | 1,910 | 1,902 | 1,836 | 1,873 | 1,869 | 1,765 | 148.8 | 148.5 | 102.5 | 80.1 | 79.2 | 69.5 |
| 64k | 1,838 | 1,830 | 1,710 | 1,824 | 1,818 | 1,691 | 108.6 | 107.6 | 72.6 | 66.9 | 65.7 | 63.3 |
| 128k | 1,661 | 1,692 | 1,506 | 1,710 | 1,707 | 1,504 | 120.7 | 119.1 | 96.5 | 64.1 | 63.4 | 62.1 |

Spec OFF (`--kv-quant 8 --no-mtp`), tok/s (`Nominal` across every rung):

| rung | code prefill (`06fd493b`) | `75a20f8b` | `b18faea6` | prose prefill (`06fd493b`) | `75a20f8b` | code decode (`06fd493b`) | `75a20f8b` | `b18faea6` | prose decode (`06fd493b`) | `75a20f8b` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k | 2,048 | 2,027 | 1,993 | 2,012 | 1,978 | 67.3 | 66.4 | 67.3 | 67.2 | 66.3 |
| 8k | 1,990 | 1,972 | · | 1,959 | 1,934 | 67.2 | 66.1 | · | 67.2 | 66.3 |
| 16k | 1,968 | 1,921 | · | 1,959 | 1,929 | 66.8 | 66.1 | · | 66.9 | 66.1 |
| 32k | 1,928 | 1,907 | 1,843 | 1,946 | 1,930 | 66.3 | 65.6 | 66.2 | 66.4 | 65.4 |
| 64k | 1,846 | 1,833 | · | 1,874 | 1,852 | 64.9 | 64.4 | · | 65.2 | 64.3 |
| 128k | 1,714 | 1,705 | 1,511 | 1,731 | 1,723 | 62.9 | 62.1 | 62.6 | 62.8 | 60.5 |

- Against `b18faea6`, Spec ON beats every code and prose rung in both prefill (`+1.7%` to `+13.7%`) and decode (code
  `+11.3%` to `+49.6%`, mean `141.1` vs `107.5 tok/s`, `+31.3%`; prose `+0.4%` to `+15.3%`).
- Incremental `SPEC1` + `PAIR1` gain over Landing 2 (`75a20f8b`): Spec OFF beats `75a20f8b` on all 24 cells (code decode
  `+0.8%` to `+1.7%`, prose decode `+1.2%` to `+3.8%`, prefill `+0.5%` to `+2.4%`); Spec ON beats `75a20f8b` on all 6
  prose decode rungs (`+0.6%` to `+1.8%`), all 6 prose prefill rungs, and 5 of 6 code decode/prefill rungs.

## Hy4-Flash STQ 4bpw N=1 resident round (`75a20f8b`, Landing 2 on M5 Ultra 256 GB)

Apple M5 Ultra 256 GB, AC power, ReleaseFast, `taskpolicy -a`, GPU lock, warm `book-<hash>.bin` + `archive.bin` +
parallel-compiled `sushi.metallib`, zero late compiles (`compiled=0`) and zero `PlanMiss` across every rung;
`sushi bench` (`--tokens 256` on code, `128` on prose, 45 s cooldown between arms, `--kv-quant 8`, `MLX_ENABLE_TF32=0`,
every routed expert resident). Baseline: `b18faea6` (v1.8.0-era; Spec OFF baseline covered code `4k, 32k, 128k`).
Pre-rebase checkpoint: `a22fe330` (`opt/hy4-pre-rebase`, single-link `sushi.metallib`). Current: `75a20f8b` (Landing 2
onto `422bf88f`, binary SHA-256 `b0eb1b544b072fe6`, `sushi.metallib` SHA-256 `f9cce5a200187d3a`): ports `gz = 1`
all-heads direct BF16/KV8 steel attention (`NPART = 2`, `U2` loads for `H = 32`), `direct_sparse` (`t >= 2`), fused
`sushi_hy4_front_into` / `sushi_hy4_front_into_kv8`, bit-exact FP32 `simdgroup_float8x8` wide absorb (`q_sg`, `v_sg`,
`v_sg_gated`, double-buffered `BM=64xBN=128 v_sg_prepared_into` warmed in `warmSpanTails`), `hy4_index.wideScoresSg`,
`copyArm` (`verify_rows_max = 8`) + `draftLimit` / `warmDrafter`, batched `attendDrafter`, `hy4_gemv.rowsStored`,
Phase 1/2 `attn_held` release, and async `engram_prefetch` onto `origin/main` `48914633` + Landing 1 `422bf88f`.

Warm repeat-load (`00c86d59` plan-book + binary archive):
- **Spec ON (`dfly2`, `--kv-quant 8`)**: cold load `45.0 s` (`156` roots persisted to `book-c2e04fed5b049ad9.bin`,
  `1,745` pipelines written to `archive.bin`); repeat warm load **`6.0 s`** (`6,029 ms`: `1,745` pipelines from
  `archive.bin` in `310 ms`, `156` roots read from `book-<hash>.bin` in `58 ms`, `0 ms` warmup, `compiled=0`,
  `PlanMiss=0` across `4k..128k` code + prose).
- **Spec OFF (`--kv-quant 8 --no-mtp`)**: cold load `30.4 s` (`40` roots persisted to `book-4d9a3663f3cee0da.bin`,
  `1,634` pipelines written to `archive.bin`); repeat warm load **`6.0 s`** (`5,999 ms`: `1,634` pipelines from
  `archive.bin` in `294 ms`, `40` roots read from `book-<hash>.bin` in `29 ms`, `0 ms` warmup, `compiled=0`,
  `PlanMiss=0` across `4k..128k` code + prose).

Spec ON (`dfly2`), tok/s (prefill = window ending at rung, net of restore; decode = median of 3 samples):

| rung | code prefill (`75a20f8b`) | `a22fe330` | `b18faea6` | prose prefill (`75a20f8b`) | `a22fe330` | `b18faea6` | code decode (`75a20f8b`) | `a22fe330` | `b18faea6` | prose decode (`75a20f8b`) | `a22fe330` | `b18faea6` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k | 1,981 | 2,022 | 1,931 | 1,753 | 1,838 | 1,702 | 175.4 | 176.6 | 142.6 | 74.9 | 75.4 | 68.9 |
| 8k | 1,951 | 1,974 | 1,931 | 1,746 | 1,926 | 1,718 | 163.5 | 164.2 | 114.6 | 98.9 | 99.9 | 89.6 |
| 16k | 1,939 | 1,938 | 1,898 | 1,848 | 1,928 | 1,817 | 128.2 | 129.9 | 116.1 | 66.7 | 69.8 | 67.0 |
| 32k | 1,902 | 1,906 | 1,836 | 1,869 | 1,935 | 1,765 | 148.5 | 149.9 | 102.5 | 79.2 | 79.7 | 69.5 |
| 64k | 1,830 | 1,832 | 1,710 | 1,818 | 1,844 | 1,691 | 107.6 | 108.8 | 72.6 | 65.7 | 65.3 | 63.3 |
| 128k | 1,692 | 1,702 | 1,506 | 1,707 | 1,711 | 1,504 | 119.1 | 120.3 | 96.5 | 63.4 | 63.5 | 62.1 |

Spec OFF (`--no-mtp`), tok/s (`75a20f8b` vs `a22fe330` and `b18faea6` code `4k/32k/128k`):

| rung | code prefill (`75a20f8b`) | `a22fe330` | `b18faea6` | prose prefill (`75a20f8b`) | `a22fe330` | code decode (`75a20f8b`) | `a22fe330` | `b18faea6` | prose decode (`75a20f8b`) | `a22fe330` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k | 2,027 | 1,978 | 1,993 | 1,978 | 1,791 | 66.4 | 67.0 | 67.3 | 66.3 | 66.1 |
| 8k | 1,972 | 1,963 | · | 1,934 | 1,714 | 66.1 | 66.9 | · | 66.3 | 66.9 |
| 16k | 1,921 | 1,940 | · | 1,929 | 1,853 | 66.1 | 66.7 | · | 66.1 | 66.7 |
| 32k | 1,907 | 1,907 | 1,843 | 1,930 | 1,880 | 65.6 | 66.1 | 66.2 | 65.4 | 66.1 |
| 64k | 1,833 | 1,835 | · | 1,852 | 1,828 | 64.4 | 65.0 | · | 64.3 | 65.0 |
| 128k | 1,705 | 1,705 | 1,511 | 1,723 | 1,715 | 62.1 | 62.7 | 62.6 | 60.5 | 62.8 |

- Prefill (Spec ON): beats `b18faea6` on all 12 code and prose rungs (`+1.0%` to `+13.5%`; `code 128k` `1,692 tok/s`,
  `+12.4%`; `prose 128k` `1,707 tok/s`, `+13.5%`). Spec OFF prefill reaches `2,027 tok/s` at `code 4k` (`TTFT 2.07 s`)
  and `1,978 -> 1,723 tok/s` on prose at `Nominal` thermal pressure.
- Spec ON (`dfly2`) decode beats `b18faea6` across all 6 code rungs (`+10.4%` to `+48.2%`, mean `140.4` vs `b18faea6`'s
  `107.5 tok/s`) and 5 of 6 prose rungs (16k within `0.3 tok/s`).
- 8-category 16x512 KLD (`--kv-quant 8 --no-mtp --ctx-size 8192`, `MLX_ENABLE_TF32=0`): `0.019938` (`0.019937937`) to
  first EOS (`96.14%` top-1, bit-exact to `a22fe330`), `-3.00%` better than `b18faea6`'s M5 Ultra reading `0.020555`
  ([quality-kld](quality-kld.md#hy4-eight-category)).

## v1.9.0-dev3 release context ladder

[Version summary and per-model reports](bench/v1.9.0-dev3/summary.md), 2026-12-03, Apple M5 Ultra 256 GB, 6 packs:
Qwen STQ 4bpw, Qwen STQ 2bpw, Qwen 2bpw, DeepSeek STQ 2.7bpw, Hy4-Flash STQ 4bpw and GLM-5.3-Flash 2.4bpw, 4k to 128k,
one binary from `59f6b4f18` (SHA `fa8baa6a`), shipping defaults, no cooldown, 0 late PSO and 0 PlanEscape across all
runs. Code 4k decode 271.8 / 271.1 / 197.9 (MTP), 139.7 (DSpark), 156.8 (DFly2) and 100.2 (DFlash) tok/s. Against
v1.8.0: Qwen STQ 4bpw prefill +7.1% to +10.5% through 64k, DeepSeek STQ 2.7bpw prefill +11.6% to +39.2% from 8k to 128k
and decode +0.5% to +13.4% at 5 of 6 rungs, Hy4-Flash STQ 4bpw prefill up to +21.8% and decode +7.2% to +28.7% at 5 of
6 rungs. Summary also includes the 10-arm looped-reasoning A/B (`59f6b4f18`, 16k prefill/decode, `c=4`, 6/6 tools, `T=1`
bit-exact, 0 late PSO / 0 PlanEscape).

## v1.8.0 release context ladder

[Version summary and per-model reports](bench/v1.8.0/summary.md), 2026-11-26, Apple M5 Ultra 256 GB, STQ packs only:
Qwen STQ 4bpw, DeepSeek STQ 2.7bpw and, new, Hy4-Flash STQ 4bpw, 4k to 128k, one binary from `7c8d11d1` (SHA
`66e39713`), shipping defaults, no cooldown. Code 4k decode 270.0 (MTP), 129.0 (DSpark) and 143.2 (DFly2) tok/s.

## v1.7.4 release context ladder

[Version summary and per-model reports](bench/v1.7.4/summary.md), 2026-11-24. The first release ladder on the Apple M5
Ultra 256 GB, STQ packs only: Qwen STQ 4bpw and DeepSeek STQ 2.7bpw, 4k to 128k, one binary from `cb048670` (SHA
`064c86ca`), shipping defaults, no cooldown. Code 4k decode 260.3 (MTP) and 128.2 (DSpark) tok/s; the 2.7bpw 4k / 8k
code decode matches the fast bench's 128 / 162 recorded in the 1.7.4 changelog. The M5 Max's last ladder is DeepSeek
STQ 1.75bpw to 64k on `76e22371`: code decode +10% at 4k and 8k against 1.7.3.

## v1.6.0 release context ladder

[Version summary and per-model reports](bench/v1.6.0/summary.md), 2026-11-09/10, Apple M5 Max 128 GB. The v1.4.0 `sushi bench`
protocol and box settings; one binary from `ac3da7aa` (SHA `fcdba905`). Code arm 512 tokens (DeepSeek 256), prose 128.
- Qwen STQ 2.75bpw ran pack revision 2.0; against the 1.5.1 binary on that pack (same session, A B A B) prefill is 2-6%
  lower from 4k to 40k and code decode about 2% lower: a regression to fix after 1.6.0.
- Qwen 4bpw level on prefill, code decode +0.5% to +5%; GLM (Heavy pressure, median 1,498 MHz) level or ahead.
- DeepSeek prefill 1-3% below 1.5.1 on code to 64k, 4-9% on prose to 32k, ahead at 128k.

## v1.5.1 release context ladder

[Version summary and per-model reports](bench/v1.5.1/summary.md), 2026-11-06, Apple M5 Max 128 GB. The v1.4.0 `sushi bench`
protocol and box settings; one binary from `399895f6` (SHA `4391a90f`). Code arm 512 tokens (DeepSeek 256), prose 128.
- Qwen STQ 2.75bpw: prefill +4% to +83% over v1.5.0 (4k 1,878 against 1,026), code decode +1% to +9%.
- GLM throttled under 350 MHz on both runs: released on the first run's code rungs 4k-64k, no prose; 64k decode per MHz
  matches v1.5.0 (0.0488 against 0.0486).
- DeepSeek ran pack revision 2.0 (v1.5.0 ran 1.0), so its deltas mix binary and pack.

## v1.5.0 release context ladder

[Version summary and per-model reports](bench/v1.5.0/summary.md), 2026-11-04, Apple M5 Max 128 GB. The v1.4.0 `sushi bench`
protocol and box settings; one binary from `75996eda` (SHA `62184462`). Code arm 512 tokens (DeepSeek 256), prose 128.
- DeepSeek, `--ssd-budget-gb 108`: prose decode +3% to +10% over v1.4.1 at every rung, prefill level or ahead.
- Qwen STQ 2.75bpw prefill reads 5-15% below v1.4.1's report; a same-session A/B (1.4.1 vs 1.5.0 binary, one pack) put
  1.5.0 level or ahead, so the gap is session drift.

## v1.4.1 release context ladder

[Version summary and per-model reports](bench/v1.4.1/summary.md), 2026-10-30, Apple M5 Max 128 GB. The v1.4.0 `sushi bench`
protocol and box settings; one binary from `b358cd38` (SHA `6944232d`). The prose arm decodes 128 tokens on every model.
- DeepSeek, `--ssd-budget-gb 108`: prefill up to +47% over v1.4.0 (code 128K 1,217 vs 829), decode up to +13%.
- GLM's code arm ran at heavy thermal pressure from 64K (GPU near 1,270 MHz vs 1,490 in v1.4.0), which accounts for its
  64K and 128K decode; its 128K code samples are loop-stopped at 390 tokens.

## v1.4.0 release context ladder

[Version summary and per-model reports](bench/v1.4.0/summary.md), 2026-10-27, Apple M5 Max 128 GB. `sushi bench`
(`./tests/bench.sh`, code and prose arms, one cold prefill in 8k restore windows to 128K, 3 decode samples a rung), AC
power, `iogpu.wired_limit_mb=125000`, `taskpolicy -a`, per-model GPU lock, fans max and idle under 50 °C before each server.
Not comparable with the llmprobe ladders below.
- Qwen STQ 2.75bpw and 4bpw: binary SHA `fcb8ee2f` (source of `846863bd`). GLM: `d361c70b` (SHA `4d25c2d7`); its 128K code
  samples are loop-stopped at 390 tokens. DeepSeek: `bf21aa5e` (SHA `5027a704`), `--ssd-budget-gb 108`; 80 and 96 in usage.md.

## v1.3.0 release context ladder

[Version summary and per-model reports](bench/v1.3.0/summary.md), 2026-10-21, Apple M5 Max 128 GB. llmprobe 0.6.15,
`--bench-only`, AC power, `iogpu.wired_limit_mb=120000`, `taskpolicy -a`, per-model GPU lock, 3 minutes idle before each server.
- MiMo 2K–128K, 2 runs, release candidate `dc93b43f` (SHA `607c6eb0`). It started hot after the full suite and prefilled
  18–24% under 1.2.4; a 2K rerun after fans-max idle read 1,239–1,248 tok/s per request (1.2.4: 1,285–1,353).
- Qwen 2.6bpw and 4bpw are the MTP arms of the DFlash2 ladders (4K/16K/64K/128K, 3 runs, `--prefix-cache-entries 0`),
  branch builds `f9393ba6` and `e2912d04`. GLM was not rerun.

## v1.2.4 release context ladder

[Version summary and per-model reports](bench/v1.2.4/summary.md), 2026-10-15, Apple M5 Max 128 GB. llmprobe 0.6.15,
`--bench-only` 2K–64K, 2 runs, all on AC power, `iogpu.wired_limit_mb=120000`. `taskpolicy -a`, per-model GPU lock,
fans max, 3 minutes idle before each server. One binary built from `a65539e1` (SHA `85c6de9c`).
- MiMo is the empty-prefix-cache run: on the shared cache, over its budget, MiMo prefill read 8–17% low. An
  empty-cache A/B in one session put the released v1.2.3 binary and `a65539e1` within 1% (2K 1,214 vs 1,223, 8K 1,224
  vs 1,218 tok/s prefill).

## v1.2.3 release context ladder

[Version summary and per-model reports](bench/v1.2.3/summary.md), 2026-10-13, Apple M5 Max 128 GB. llmprobe 0.6.15,
`--bench-only` 2K–128K, 2 runs, all on AC power, `iogpu.wired_limit_mb=120000`. `taskpolicy -a`, per-model GPU lock,
fans max, 3 minutes idle before each server. One binary built from `4a1f1f1b` (SHA `b5cd630a`).
- Qwen 2.6bpw, MiMo and GLM ran 5–20% under their v1.2.2 rows that day; the released v1.2.2 binary, rerun the same day
  on 2K–32K, measured the same, so compare v1.2.3 against those same-day reruns, not against the v1.2.2 report.

<a id="hy4-m1-max"></a>
## Hy4-Flash STQ 2.25bpw on Apple M1 Max 32 GB (non-NAX)

Streamed STQ 2.25bpw (`Hy4-Flash-Sushi-STQ-2.25bpw`, DFly2 drafting, kv8, `--ssd-budget-gb 18 --expert-cache-bias 0.1`),
Apple M1 Max 32 GB (`applegpu_g13d`), ReleaseFast, `sushi bench --rungs 4k --code-only` (4,096 prompt + 128 decode,
warm manifest, Nominal thermal state, 1,296 MHz GPU):

| metric | throttled baseline | rebased `03e2b733` | M1 non-NAX opts (`--ssd-prefetch 0`) | M1 non-NAX opts (`--ssd-prefetch 50..70`) |
|---|---|---|---|---|
| cold prefill 4k (tok/s / TTFT) | 69.8 / 58.85 s | 194.9 / 21.17 s | 221–225 / 18.35–18.66 s | 221–225 / 18.35–18.66 s |
| repeat prefill (31 new / 4065 cached) | 12.6–13.4 tok/s | 13.4 tok/s | 15.0 tok/s (2.19–2.39 s) | 15.0 tok/s |
| decode `dfly2` (tok/s, median / peak) | 14.5 | 13.9 | 15.6 (90.1% accept) | 16.0 median / 16.3 peak (94.9% hit) |

Standalone `engine-prof` (`2048r kv=0` prefill and `rows=1,3` decode/verify):
- `2048r kv=0` prefill: 31,355 ms (65.3 tok/s) → 8,843 ms (231.6 tok/s on `03e2b733`) → **7,846.7 ms (261.0 tok/s, 4.00x baseline; 96.8% GPU busy, 4,762 dispatches vs 7,114)**.
- `rows=1` decode: 78.12 ms (51.62 ms GPU busy, 42 waits).
- `rows=3` verify: 98.82 ms (63.07 ms GPU busy, -17.5% vs 76.41 ms on `03e2b733`, 42 waits).

Microbench highlights (`sushi-ubench` on Apple M1 Max):
- `hy4_attn_simd_{range,picks}` (`V1-half`): `sliding-512x512` 8.62 ms (4.23 TF/s) vs 10.17 ms op chain (1.18x); `sparse-dense-512` 5.00 TF/s; 20/20 `f64` parity (`1.6e-7`–`3.2e-6` drift).
- `GEMM_SIMDMAT_SOURCE` (`SMAT_RUN(MB_R)`): `flash_gate_up n36` 13,098 → 9,902 us (-24.4%, 1.32x, 6.78 TF/s); `attn_o [2560x6144]` 8,869 → 8,149 us (7.91 TF/s = 97% of dense BF16); PSO `maxThreads` 512 → 576/640.
- Grouped decode (`acc[...][4]` + `half ins` + `pbase + po[mc]` + SROA `mj`): `rg_pair_prepared_g2_pair1_2_2` PSO `maxThreads` 576 → 768 (+50% active TGs/core), `g2_1` 704 → 1024, `down_g2_2` 640 → 832; `flash rows 3 carry 0` 325.7 → 317.5 us (-2.5%), `sized` -3% to -4.6%, bit-exact.
