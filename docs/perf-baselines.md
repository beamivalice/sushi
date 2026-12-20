# Performance baselines

Recorded speed numbers the team inherits: measurement method, roofline, shared EXL3/Cooler kernel timings, energy-per-token baseline, and release ladders. Before any A/B, look up the matching baseline here and inherit it (Team process in [AGENTS.md](../AGENTS.md)); every new baseline lands here with its commit, binary stamp, QoS, and lock in the same landing.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [process-measurement](process-measurement.md), [process-ubench](process-ubench.md), [quality-kld](quality-kld.md), [engine-kernels](engine-kernels.md), [engine-exl3-experts](engine-exl3-experts.md), [benchmarks.md](../benchmarks.md).
Per architecture: [qwen4-perf](qwen4-perf.md), [mimo2-perf](mimo2-perf.md), [glm5-perf](glm5-perf.md), [dsv41-arch](dsv41-arch.md), [hy4-flash-arch](hy4-flash-arch.md), [mistral5-arch](mistral5-arch.md).

## How to read these tables

- **Boxes:** M5 Max 128 GB (`Mac17,6`, macOS 27, AC power) through `v1.7.3`; M5 Ultra 256 GB (Mac Studio, no cooldown) carries the release ladder from `v1.7.4`. Numbers compare only on the same box.
- **Comparability:** Only same-session, same-method cells compare. Speculative cells (`mtp`, `dspark`, `dfly2`, `dflash`) move with the round mix; on the laptop, absolute numbers drift up to 15% across sessions with no code change.
- **Tools:** Release bench `./tests/bench.sh` (`sushi bench`: one cold prefill grown in 8k restore windows, 3 greedy decode samples per rung, code + prose arms; aborts if median busy GPU clock is `<= 1100 MHz`), forward meter `SUSHI_DECODE_FWD_UBENCH` (`tests/fwd_ubench.sh`), and `sushi-ubench` ([process-ubench](process-ubench.md)). Optimization tiers (micro indicator → fast bench `--rungs 4k,8k` → release bench): [process-measurement](process-measurement.md#optimization-tiers). Releases before `v1.4.0` used `llmprobe` ladders (not comparable with `sushi bench`).
- **Stamps & historical flags:** Every baseline row names its binary commit. Historical entries retain the flags run at their commit: `--ssd-budget-gb` is kept as an alias for `--weight-budget-gb` (composable with `--memory-budget-gb`), `--prefill-chunk` is removed (use `--prefill-chunk-min` / `--prefill-chunk-max`), and removed env meters are noted.

## Roofline

M5 Max peaks (historical legacy-MLX stamp: mlx 0.32.2, `a73713d`; re-measure with `sushi-ubench run shared.read_bandwidth` and `shared.gemm_peak`; `src/exl3_ubench/bench_util.zig` uses `ROOFLINE_GBPS = 540.0`):

| probe | median | best |
|---|---|---|
| streaming read kernel, 1 GiB / 64–256 MiB | 538 / 519–528 GB/s | 558 / 536–556 GB/s |
| copy (read+write) / bf16 GEMV 16x(16384x4096) | 547 / 560 GB/s | |
| bf16 GEMM 4096 / 8192 | 45 / 51 TFLOPS | 59 / 62 TFLOPS |

The M5 Max is a 600 GB/s class part delivering ~530–557 GB/s to a read kernel (real ceilings ~10% below 600 GB/s). Reference ceiling: Flash-Next MCG K3 reads 5.58 GB/token (trunk 4.01 affine-8, lm_head 0.66, routed 0.91) → 107 tok/s ceiling at 600 GB/s vs 61.8 measured (58%).
M5 Ultra roof (`sushi-ubench`, `578b0279`): dense bf16 GEMM **104.9 TFLOP/s**, streaming read **768 GB/s**.

## Upstream comparison (decided: no rebase)

Rebased onto upstream vs main `6755ff2` on MCG K3 (interleaved): MTP decode 88.2/81.9 vs 82.0/83.1, MTP off 62.1 vs 60.4, prefill 1643 vs 1598, 4-stream MTP 85 aggregate both ways (neutral). Upstream `qkvAttnMppKernel` engaged zero times (QSA caps keys at 2048). Main stays; upstream kv8 attention and grouped MTP remain cherry-pick candidates with individual certification.

## Shared EXL3 kernel timings

All measured on M5 Max 128 GB, ReleaseFast, `taskpolicy -a`, GPU lock, interleaved in one process, bit-identical outputs unless noted.

<a id="exl3-decode-layout"></a>
### EXL3 decode GEMV layout (two tiles per threadgroup)

Lane-funnel decode GEMVs use two output tiles per threadgroup, two k-tiles per iteration with both loads issued first, and pointer bumps ([engine-exl3-experts](engine-exl3-experts.md#kernels)). 47 chained dispatches, median net of null chain (us): Flash-Next pair (`E=512`) `43.9 → 36.6` (1 row), `133.0 → 98.7` (4 rows); fused-mid down `59.2 → 44.2` (1 row), `95.4 → 65.9` (4 rows). One tile ties at 1 row (`35.7 us`) but loses at 4 rows (`107.2`) and on down (`54.1 / 86.0`). Live MCG K3 (kv off, ctx 65536, no MTP, `28d7fab → aff4f85`): decode `61.8 → 66.2`, prefill 2k `1763 → 1845` tok/s.

<a id="exl3-rate-generic"></a>
### EXL3 readers for every rate (Sushi-2.6bpw n42, MiMo Sushi-2.25bpw n36)

Every rate below K4 takes the lane funnel ([engine-exl3-experts](engine-exl3-experts.md#format-as-the-engine-sees-it)). 2026-09-27, `7ad2f407 → 49aad597`, 47-step chain, median of 11 (us/step):

| geometry, kernel | rows 1 | rows 2 | rows 4 | rows 8 |
|---|---|---|---|---|
| Flash-Next n42 pair GEMV (E=512) | 55.8 → 34.6 | 103.5 → 58.3 | 198.9 → 110.7 | 389.1 → 213.1 |
| Flash-Next n42 fused-mid down | 32.0 → 20.3 | 59.2 → 36.9 | 112.1 → 68.9 | 218.7 → 133.1 |
| Flash-Next n42 MoE layer | 94.1 → 59.5 | 172.3 → 100.4 | 329.2 → 188.3 | 628.0 → 354.8 |
| MiMo n36 MoE layer (E=256): base → funnel → +prep/grouped | 342 → 157 → 146 | 662 → 295 → 276 | 1271 → 562 → 498 | 2437 → 1104 → 912 |

Live (kv8, byte-identical greedy outputs): Sushi-2.6bpw no-MTP forward `19.74 → 17.87 ms` (1 row), `33.87 → 27.41 ms` (verify 4); `--mtp` llmprobe decode/prefill 2k `79.5 / 1492 → 93.9 / 1680`; MiMo 2.25bpw `--mtp` forward `28.93 / 74.33 → 19.56 / 39.06 ms`, greedy 1024-token chat `34.4–36.6 → 60.6–62.8` tok/s. (`4ca5ece4` later regressed n42; [exl3-lane-third-word](#exl3-lane-third-word) restored it.)

<a id="exl3-lane-third-word"></a>
### EXL3 decode lane: the third word loads on every lane (Sushi-2.6bpw n42)

Gating the decode lane's third-word load behind `s != 0` (`4ca5ece4`) slowed pair GEMV 2x and fused-mid down 1.5x at every three-word rate (`n42..n62` except `n48`), costing 13–15% per forward. Loading the third word unconditionally restores performance; two-word rates (`n36, n40, n48, n64`) compile to identical AIR. 2026-10-05, base `f21637dc`, fix `fc613aa3` (whole change `f42f57b5`). Flash-Next MCG w15 chain (us/step):

| rate | rows | pair GEMV | fused-mid down |
|---|---|---|---|
| n42 | 1 / 4 | 74.4 → 36.9 / 208.4 → 114.8 | 31.2 → 20.6 / 105.0 → 71.2 |
| n44 / n56 | 1 | 70.8 → 37.6 / 73.9 → 37.9 | 33.3 → 21.0 / 34.3 → 21.7 |
| n48 (no 3rd word) | 1 | 32.4 / 31.1 | 18.8 / 18.8 |

Forward meter (`SUSHI_DECODE_FWD_UBENCH=50`, `SUSHI_DECODE_FWD_UBENCH_S=1,2,3,4,6`, `--no-mtp --kv-quant 8 --ctx-size 131072`, ms, A B B A): Sushi-2.6bpw base `21.45 / 25.50 / 30.61 / 35.49 / 44.94` → fix `18.89 / 22.59 / 25.93 / 30.81 / 39.79` (parent `632d5b5b` `19.16 / 24.73 / 27.50 / 32.16 / 42.98`). Live `--mtp` llmprobe 2k: decode 86.8, prefill 1920 tok/s.

<a id="exl3-lane-funnel"></a>
### EXL3 decode lane: the third word as two 32-bit funnels (n42 to n62)

Flash-Next decode GEMVs are ALU-bound: the third word cost 10% at n42 through the 64-bit OR, not its load. Merging as two 32-bit funnels keeps three loads and every byte (shuffle/packed variants ran slower). `sushi-ubench run shared.exl3_decode_chain` (48 steps, E=16, 2560→640, top-10, 1 row, `5feaacf1`, median of 15, us/step; `=` = identical two-word code):

| n | 24 | 32 | 40 | 42 | 44 | 48 | 52 | 56 | 60 | 62 | 64 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w15 merge | 49.5 | 49.0 | = | 58.2 | 59.2 | = | 59.6 | 60.4 | 60.4 | 60.7 | = |
| w15 funnel | 49.7 | 49.0 | 50.6 | 51.8 | 53.0 | 52.3 | 54.0 | 53.9 | 55.1 | 54.3 | 49.6 |
| w16 merge | 47.7 | 48.4 | = | 56.6 | 57.9 | = | 57.9 | 59.0 | 58.1 | 58.1 | = |
| w16 funnel | 47.3 | 48.6 | 48.8 | 49.8 | 50.7 | 49.3 | 52.1 | 51.7 | 51.8 | 51.0 | 47.5 |

`n66..n108` also gain 2.4–12%/step; `n110..n128` unchanged. Sushi-2.6bpw forward (`2df81de2 → 3da27606`): `17.81/17.52 → 17.34/17.52 ms` (1 row), `27.88/27.79 → 27.04/26.91` (4 rows), `35.69/35.78 → 34.64/33.88` (6 rows); served 512-expert bank streams from DRAM, so full-forward gain is smaller than cache-resident chain.

<a id="exl3-rate-groups"></a>
### EXL3 rate-grouped layers: one dispatch over the layer's rate classes

`sushi-ubench run shared.exl3_rate_groups --rungs rows=1,4` (Flash-Next MoE 2560→640, E=512, top-10, 48 steps, median of 9, ratio to uniform n32, 2026-10-15, `b8510d33`):

| layout | SPEC1 w15, 1r | PAIR1, 1r | SPEC1, 4r | PAIR1, 4r |
|---|---|---|---|---|
| uniform n32 (us/step) | 55.3 | 54.5 | 154.4 | 166.1 |
| 2 groups `{n24, n48}` 5:5 / 3 pair classes | 1.047 / 1.056 | 1.041 / 1.048 | 1.033 / 1.040 | 1.018 / 1.026 |
| 20 groups, per-expert mix (one n56–64 slot/row) | 1.114 | 1.078 | 1.174 | 1.088 |
| 20 groups (12 classes), all in n32 / no-switch twin | 0.972 / 0.959 | 0.972 / 0.949 | 0.965 / 0.952 | 0.995 / 0.972 |

Replaced masked `moeGroups` (1.91–1.94 at 2 groups, 2.47–2.80 at 3, 16.5–18.7 at 20). The class switch itself costs 1.3–3.1% at 12–21 classes; one pass per group cost 1.36 / 1.55 / 9.0 (fixed ~10 us dispatch cost).

<a id="dsv41-stq"></a>
### DeepSeek-V4.1 STQ pack kernels (trunk linears, routed chain)

Binary `bb4667c9` (NO GPU lock, best of 40 four-call chains: ratios hold, absolute us are upper bounds; current meters: `sushi-ubench run shared.exl3_trunk_rows` and `dsv41.experts`). Trunk linears, us/call (GB/s), SPEC1 n64 (`gemm` = prior sorted GEMM, `rows` = SIMD at 1 row / NAX from 2):

| linear | MB | 1r gemm | 1r rows | 5r gemm | 5r rows | 1r mxfp8 |
|---|---|---|---|---|---|---|
| `wq_a` 5120→1280 | 3.3 | 120 | 24 (134) | 168 | 56 | 31 |
| `wq_b` 1280→32768 | 21.0 | 242 | 104 (201) | 375 | 191 | 265 |
| `wkv`, comp `wkv`/`wgate` 5120→512 | 1.3 | 97–114 | 20–23 | 101–113 | 23–30 | 24–26 |
| `wo_a` 8×4096→1024 | 16.8 | 103 | 51 (328) | 129 | 75 | 74 |
| `wo_b` 8192→5120 | 21.0 | 778 | 85 (247) | 630 | 322 | 660 |
| shared `w1`/`w3` (5120→2304) / `w2` (2304→5120) | 5.9 | 107 / 69 | 25 (239) / 34 (173) | 99 / 73 | 36 / 41 | 38 / 28 |
| indexer `wq_b` 1280→4096 | 2.6 | 57 | 33 | 68 | 37 | 25 |
| head 5120→129280, n96 | 496 | 1440 | 940 (528) | 1430 | 1410 (352) | 1276 |

At 256 rows (prefill) GEMM stays. Small linears (`<= 6 MB`) sit at a 20–35 us floor (two dispatches). At 1 row, SIMD beats NAX everywhere except `wq_a` (`52 vs 27 us`); head reads at roofline.

Routed chain (5120→2304→5120, top-6 clamped SwiGLU, bf16, cold experts), us/call:
- L2 (`n40:5 n32:17 n26:37 n24:325`): 1r `241–259` (165–228 GB/s), 5r `1027` (188 GB/s), 16r `3666` (160 GB/s), 256r `35988` (72 GB/s).
- L23 (5 groups w/ mixed class): 1r `217–249`, 5r `999`, 16r `3663`, 256r `40037`.
- DSpark stage (`128 × n32`, top-3): 1r `125` (213 GB/s), 5r `531` (241 GB/s), 16r `1799` (201 GB/s).

<a id="simd-rows"></a>
### SIMD multi-row trunk linears (machines without NAX)

The SIMD arm runs on M1–M4 and whenever `gemmNaxOn() == false`. Measured on M5 Max with `SUSHI_FORCE_GPU_FAMILY_FALLBACK=1` (`SUSHI_EXL3_ROWS_SIMD_UBENCH`, since removed), `d810c50c` + split row loops (`ROWS_LOOP_MAX = 4`) and `tgrp 2`, best of 7 chains of cold banks, SPEC1 n64 (heads n96), f16 rows, us per projection `after (before)`:

| linear | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| `wq_a`+`wkv` | 20 (20) | 20 (21) | 22 (26) | 23 (29) | 24 (34) | 26 (37) | 29 (40) | 30 (85) |
| `wq_b` | 47 (47) | 51 (50) | 56 (79) | 64 (93) | 73 (115) | 83 (131) | 93 (145) | 104 (243) |
| `wo_a` | 40 (40) | 42 (43) | 45 (63) | 50 (74) | 57 (90) | 64 (101) | 70 (113) | 77 (209) |
| `wo_b` | 49 (49) | 51 (51) | 54 (75) | 60 (88) | 67 (109) | 74 (122) | 84 (136) | 92 (251) |
| shared `w1`+`w3` | 32 (32) | 33 (34) | 36 (48) | 39 (55) | 43 (67) | 48 (75) | 53 (82) | 58 (157) |
| shared `w2` | 20 (20) | 21 (22) | 23 (30) | 24 (34) | 26 (40) | 29 (44) | 32 (48) | 35 (92) |
| `head` | 903 (894) | 930 (922) | 955 (1077) | 976 (1284) | 1029 (1630) | 1132 (1841) | 1247 (2050) | 1380 (3490) |
| Qwen head | 872 (880) | 872 (867) | 873 (912) | 876 (1035) | 891 (1330) | 915 (1483) | 999 (1686) | 1091 (3075) |

1–2 rows are memory-bound (410–450 GB/s on `wq_b`, 550 on head); >= 3 rows are ALU-bound (~23 us weight decode + ~10 us/row on `wq_b`). Every row equals the 1-row launch bit for bit.

## DeepSeek-V4.1 STQ decode: energy per token (2026-11-11)

Baseline for "same tok/s for less power". Method: [process-measurement](process-measurement.md#energy-per-token). M5 Max 128 GB, AC, fans max, STQ 1.75bpw, `--ssd-budget-gb 108 --ctx-size 1000000 --max-tokens 128000`, `taskpolicy -a`, GPU lock, boot 49 °C. One load runs 4 seeded sampled chats (256 tokens, T=0.8, top-k 40, top-p 0.95, seed 7, fixed 3-row rounds) and 3 greedy completions (384 tokens); cells are means of sampled positions 2–4 and greedy positions 2–3, one value per load:

| binary | decode side | sampled tok/s | sampled GPU mJ/t | greedy tok/s | greedy GPU mJ/t | CPU ms/t (s/g) | CPU mJ/t (s/g) | sys W (s/g) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v1.6.0 (`ac3da7aa`) | MLX 0.32.3 | 57.1, 57.0 | 1262, 1261 | 70.8, 70.9 | 888, 888 | 6.9 / 5.1 | 32.6 / 21.5 | 147 / 134 |
| `84f901ad` | patched MLX | 57.3, 57.5 | 1266, 1257 | 72.1, 70.9 | 879, 894 | 5.0 / 3.9 | 20.5 / 13.6 | 146 / 135 |
| `2146f69b` | Sushi Cooler | 56.8, 56.9 | 1271, 1271 | 70.4, 71.6 | 904, 889 | 3.5 / 2.6 | 12.6 / 8.4 | 144 / 133 |

- The three sides tie on speed and GPU energy (within 1%); Cooler cuts server CPU energy **-61%** vs v1.6.0 and **-39%** vs patched MLX (server CPU is 1–3% of GPU energy, 0.7–1.9 W vs 63–76 W).
- Decode is power-limited within a load: GPU falls from 76 W to 69 W (58.5 → 55.5 tok/s) across warm positions as the die heats.

At 122k context (engine `356fc5b5`, one 122,199-token prose prompt, greedy, 256 tokens × 4: pos 1 prefills, pos 2–4 restore and decode):

| side | prefill tok/s | prefill GPU mJ/t | prefill CPU s | decode tok/s (pos 2/3/4) | GPU mJ/t (pos 2/3/4) | CPU mJ/t (pos 2/3/4) |
|---|---:|---:|---:|---:|---:|---:|
| v1.6.0 | 1253 | 44.6 | 302 | 48.1 / 48.9 / 48.3 | 1199 / 1036 / 1065 | 55.5 / 50.0 / 50.3 |
| patched MLX | 1266 | 44.3 | 296 | 48.9 / 48.1 / 48.8 | 1174 / 1146 / 1126 | 30.0 / 30.0 / 28.2 |
| engine | 1341 | 45.1 | 108 | 49.3 / 49.2 / 48.6 | 1232 / 1217 / 1215 | 18.7 / 18.2 / 17.5 |

At 122k, Cooler ties on decode tok/s with 40% less CPU energy than patched MLX (-65% vs 1.6.0), prefills 6–7% faster for 2.7x less CPU, and spends 5–8% more GPU mJ/t (a repeat load read level at pos 2; GPU joules are a record, never a verdict).

## Cooler kernel & decode attribution

<a id="decode-fusions"></a>
### Decode fusions on Sushi Cooler (phase 2.5)

M5 Max, STQ 1.75bpw (`--ssd-budget-gb 108`), forward meter at 4096 keys, 400 forwards/arm alternating every 8 forwards in one load (temporary switch, removed); tree `b36d14fd` + stack, ratio `stack / main`:
- **1 row:** `998 → 918` dispatches/forward; `0.9665, 0.9679` (earlier load `0.9782`).
- **3 rows:** `1,120 → 1,000` dispatches/forward; `0.9630, 0.9659, 0.9614` (earlier `0.9669, 0.9607`).
- Per-fold ablation (`1r` / `3r`): stacked `wq_a` norm in finish (-39 dispatches) `0.9958 / 0.9990`; `wo_b` reading `wo_a` partials (-39, served at 1 row only — loses at 3 rows `49.8 → 62.1 us`) `0.9974 / 1.0107`; attention-stage split off FFN critical path `0.9858 / 0.9835`; 2-barrier router top-k `1.0009 / 0.9992`; `wo_b` finish expanding stream + dropping 2 transposed verify copies (-120 dispatches at 3 rows) in stack.
- **Standalone 1-row layer breakdown before stack (`SUSHI_ENGINE_KERNEL_PROF=all`, 417 us total):** `fz_pair` 100.8, `fz_down` 51.7, `wq_b` 49.3, `wo_b` 45.4, `wo_a` 36.0, `attn_split` 26.7, `hc_stage_z` 19.3, `wq_a` 14.1, `gate` 10.1, `hc_stage` 9.7, `route_split_slots` 9.7, `rope_kv_ring` 7.5, `reduce` 7.1, `attn_merge` 5.8, `fz_mid` 5.2, `fz_prep` 4.6, finishes/rms 14.8 (13 small kernels = 94 us, 22%).
- Priced, not built: attention merge into `wo_a` staging, self-preparing expert pair, gate+router in one threadgroup, last-arrival finish reduce.

<a id="sampled-draw"></a>
### Sampled draw as one kernel (micro indicator)

M5 Max, vocab 129,280, f32 logits, suppress mask on, T=0.8, 300 calls after 2,000 warm, engine GPU clock (`2948fa9d` old op chain vs single kernel); us/call (dispatches):

| draw | old chain | peaked | broad | flat |
|---|---:|---:|---:|---:|
| 3-row block: `top_p 0.95` / `top_k 40 + top_p` / `top_k 40` / none | 574 (99) / 430 (101) / 427 (98) / 333 (78) | 115 (2) / 121 (2) / 121 (2) / 68 (2) | 119 / 118 / 117 / 68 | 375 / 119 / 119 / 68 |
| serial step: `top_p 0.95` / `top_k 40 + top_p` / `top_k 40` / none | 295 (48) / 214 (50) / 206 (47) / 128 (27) | 110 (2) / 116 (2) / 115 (2) / 63 (2) | 114 / 112 / 111 / 63 | 367 / 114 / 114 / 63 |

Saves 0.31–0.46 ms and 97 dispatches per sampled 3-row DSpark round (~1%). Nucleus-only on a flat row whose shortlist overflows falls back to exact descents (375 us).

### M5 Ultra 256 GB resident DeepSeek-V4.1 breakdown & ruled-out levers

- **1-row forward family attribution** (`SUSHI_ENGINE_KERNEL_DOUBLE`, 4096 keys, `aaff302f`, 14.84/14.80 ms base, us/layer): routed experts **108.5** (pair 63.9, down 32.0, reduce-expand 6.5, mid 3.2, prep 2.9); trunk linears **104.8** (`wo_b` 33.7, `wq_b` 26.4, `wo_a` 21.4, `wq_a`+`wkv` 12.4, finishes 10.9); hyper-connections + router **33.2**; attention **32.1**. Shared expert riding routed launches saved -8.1% (16.12 → 14.82 ms, 1,193 → 913 dispatches).
- **Prefill fraction of Ultra roof** (8,192-row chunk, `578b0279`, 1.75bpw / 2.7bpw): trunk linears `90.2% / 89.0%`, shared expert `89.3% / 88.1%`, Engram GPU `89.1% / 84.7%`, hyper-connections `82.0% / 81.8%`, routed experts `71.4–82.7% / 69.7–84.2%`, router `48.2% / 47.8%`, attention `40.7% / 40.6%`, indexer `19.4% / 17.4%`. Writing prefill attention spans directly into the grouped projection buffer cut copies `719 / 64.9 ms → 79 / 0.5 ms` (`7f17ab30`).
- **Joined decode & DSpark rounds (2.7bpw, resident):** Corrected joined step (`47fc70d1`, byte-exact to solo at 16 requests): 2/4/8/16 requests = `21.76 / 32.36 / 54.45 / 99.94 ms` (`81.7 / 106.7 / 123.5 / 133.9 tok/s`); `joinedEngram` (`4a63b634`, `dsv41.joined_decode`) cut 16-request step `94.73 → 87.62 ms`. In a DSpark round (`985a354b`), verify is ~90% of wall (e.g. 2.7bpw code 8k: 35.46 ms round = 1.48 draft + 33.85 verify + 0.06 rollback + 0.29 gap, 4.69 accepted).
- **Ruled out on M5 Ultra:** `wo_b` reading `wo_a` partials at `>= 2` rows (`dsv41.wo_pair` 74.9 vs 69.0 us); multi-head decode attention (`dsv41.attn_decode`); decoded trunk prefill (`shared.exl3_trunk_prefill`, sorted GEMM already 80–88 TF/s); 1-row NAX `kph×nsplit` retune (`wo_b` 27.7–28.6 us across grid, SPEC1-decode bound); threadgroup Markov pick (`dsv41.markov_chain` 669.2 vs 669.8 us); 512-deep Metal queue; last-arrival atomic fusion (+3.7–12.8% slower on two-die Ultra); matrix-unit prefill index scorer (cut indexer 113 → 61 ms at 64k but moved picks, KLD `0.051939 → 0.054276`, +4.5%, failed 0.01% gate).

<a id="m5u-stq27"></a>
### DeepSeek STQ 2.7bpw rates: K3.5 routed lane, K5 trunk fragment, Ultra K5 split

M5 Ultra resident, A B B A (`A` = `7592f365`, `B` = `ebc5f0fe`; KLD on 8cat-cooler-v1 to first EOS, `MLX_ENABLE_TF32=0`, 7,784 pos):

| metric | A | B | delta |
|---|---|---|---:|
| 1-row / 3-row forward (ms) | 18.300 / 26.423 | 15.657 / 23.600 | -14.4% / -10.7% |
| 2,048-token code prefill (ms) | 759.62 / 755.72 | 693.67 / 693.85 | -8.4% |
| KLD (top-1) | 0.061141880 (93.58%) | 0.060666116 (93.72%) | owner-approved |

Steps (`1r / 3r`): K3.5 lane shuffle from preceding lane `-1.0% / -1.1%` (byte-exact); K5 trunk 4-word fragment `-10.5% / -6.5%` (byte-exact; `wq_b 45.5→30.3`, `wo_a 38.9→27.1`, `wo_b 62.0→32.4 us`); Ultra K5 split `-4.0% / -3.3%` (KLD above). Micro (`dsv41.experts --arms fused`, 1r): K2.5 130.8, K3 139.2, K3.5 150.8, K4 153.3 us. Ruled out: conditional third-word load (`shared.exl3_decode_chain` 2–5% slower at 3r), pair k-splits 4 vs 2.

<a id="m5u-chunk-handoff"></a>
### Chunk hand-off: kept pool + layers in flight across state-only chunks

~59 ms GPU idle per 2048-row boundary before the next chunk's first kernels. Prefill A B A B (`381a49b2`, fresh nonce, `--ctx-size 200000`, M5 Ultra): layers in flight alone cut 29k idle `894 → 715 ms` (`2,783 → 2,830` tok/s); adding kept pool cut idle to `258 ms` (`2,968` tok/s). DeepSeek STQ 1.75bpw gained `+3.8%` (8k), `+6.8%` (32k), `+6.1%` (64k), request idle `1,120 → 383 ms`, peak memory unchanged (`132.96 GB`); Qwen STQ 2.75bpw (pool only) gained `+1.7%` at 32k.

<a id="hy4-m1-max"></a>
## Non-NAX: Apple M1 Max 32 GB

- **DeepSeek-V4.1 STQ 1.75bpw, Cooler vs MLX** (2026-11-15, `applegpu_g13s`, `b772d2a6`, `--ssd-budget-gb 18 --prefill-chunk 512 --ctx-size 16384`; without chunk cap 4k refused `PrefillDoesNotFit`, [dsv41-memory](dsv41-memory.md#borrow); cold 4k sample only, repeats < 1100 MHz bar): Cooler **51 tok/s** prefill (80.4 s TTFT), **2.41 tok/s** decode (510 ms/round, 133 CPU ms/t, 1997 GPU mJ/t) vs `--ds41-mlx-engine` 48 tok/s prefill (85.8 s), 2.14 tok/s decode (574 ms/round, 159 CPU ms/t, 1945 GPU mJ/t). Decode is SSD-bound (~290 ms of a ~470 ms 1-row step is expert fill at ~5 GB/s).
- **Hy4-Flash STQ 2.25bpw** (`applegpu_g13d`, DFly2, kv8, `--ssd-budget-gb 18 --expert-cache-bias 0.1`, `sushi bench --rungs 4k --code-only`, 1,296 MHz, Nominal): cold 4k prefill `69.8 → 194.9 (03e2b733) → 221–225 tok/s` (TTFT `58.85 → 18.35–18.66 s`), repeat prefill `12.6–13.4 → 15.0 tok/s`, decode `14.5 → 15.6` (`--ssd-prefetch 0`) / `16.0` median, `16.3` peak (`--ssd-prefetch 50..70`, 94.9% hit). Standalone `engine-prof`: `2048r kv=0` prefill `31,355 → 8,843 → 7,846.7 ms` (261.0 tok/s, 96.8% GPU busy, 4,762 vs 7,114 dispatches); `rows=1` decode 78.12 ms; `rows=3` verify 98.82 ms (63.07 ms GPU busy, -17.5% vs 76.41 ms on `03e2b733`).

## Release ladders

Full per-pack reports (window-by-window prefill, prose rows, GPU MHz, thermal pressure, energy) live under `docs/bench/<ver>/`. Below are the verified code rows from each `docs/bench/<ver>/summary.md`.

### M5 Ultra 256 GB (from v1.7.4)

`sushi bench`, AC, ReleaseFast, `taskpolicy -a`, GPU lock, no cooldown, shipping defaults (`--tokens 512` on Qwen code arm, `256` on others; 0 late PSO compiles and 0 PlanEscape in `v1.9.0-dev3` through `v1.11.0`). Prefill = window ending at rung; decode = median of 3 samples; tok/s.

| release (commit) | pack, mode | | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---|---:|---:|---:|---:|---:|---:|
| [1.11.0](bench/v1.11.0/summary.md) (`82b43b5b`) | Qwen3.8-Flash-Next STQ 4bpw, mtp | Prefill | 5,532 | 4,995 | 5,065 | 5,078 | 4,959 | 4,183 |
| | | Decode | 334.9 | 296.3 | 240.5 | 284.0 | 288.3 | 251.4 |
| [1.10.0](bench/v1.10.0/summary.md) (`462ee6e1`) | | Prefill | 3,607 | 4,618 | 4,420 | 4,335 | 4,213 | 4,003 |
| | | Decode | 306.9 | 256.2 | 227.4 | 265.9 | 283.2 | 236.2 |
| [1.9.0-dev3](bench/v1.9.0-dev3/summary.md) (`59f6b4f18`) | | Prefill | 4,148 | 3,973 | 3,985 | 3,912 | 3,804 | 3,042 |
| | | Decode | 271.8 | 227.2 | 207.0 | 257.0 | 231.4 | 202.9 |
| [1.8.0](bench/v1.8.0/summary.md) (`7c8d11d1`) | | Prefill | 3,860 | 3,702 | 3,677 | 3,651 | 3,443 | 2,974 |
| | | Decode | 270.0 | 231.1 | 205.5 | 251.3 | 256.9 | 212.6 |
| [1.7.4](bench/v1.7.4/summary.md) (`cb048670`) | | Prefill | 3,757 | 3,629 | 3,587 | 3,574 | 3,462 | 3,096 |
| | | Decode | 260.3 | 226.1 | 202.1 | 240.7 | 250.6 | 214.0 |
| 1.11.0 (`82b43b5b`) | DeepSeek-V4.1-Flash-**1214** STQ 2.7bpw, dspark, `--no-loop` | Prefill | 4,523 | 4,781 | 5,739 | 5,559 | 5,760 | 5,477 |
| | | Decode | 235.3 | 223.8 | 153.1 | 228.3 | 158.3 | 121.8 |
| 1.10.0 (`462ee6e1`) | DeepSeek-V4.1-Flash-1017 STQ 2.7bpw, dspark, `--no-loop` | Prefill | 3,375 | 3,820 | 4,433 | 4,464 | 4,539 | 4,388 |
| | | Decode | 123.5 | 189.1 | 120.6 | 194.9 | 141.4 | 110.8 |
| 1.9.0-dev3 (`59f6b4f18`) | DeepSeek-V4.1-Flash-1017 STQ 2.7bpw, dspark | Prefill | 1,386 | 3,093 | 3,477 | 3,583 | 3,577 | 3,415 |
| | | Decode | 139.7 | 169.2 | 130.6 | 173.4 | 139.2 | 120.6 |
| 1.8.0 (`7c8d11d1`) | | Prefill | 2,643 | 2,771 | 2,983 | 3,044 | 2,873 | 2,453 |
| | | Decode | 129.0 | 167.0 | 124.6 | 152.9 | 143.2 | 120.0 |
| 1.7.4 (`cb048670`) | | Prefill | 2,645 | 2,760 | 2,961 | 3,035 | 2,854 | 2,439 |
| | | Decode | 128.2 | 165.9 | 123.8 | 151.8 | 142.2 | 119.1 |
| 1.10.0 (`462ee6e1`) | Hy4-Flash STQ 4bpw, dfly2 | Prefill | 2,208 | 2,165 | 2,200 | 2,186 | 2,091 | 1,939 |
| | | Decode | 162.2 | 158.8 | 134.9 | 116.5 | 129.3 | 82.5 |
| 1.9.0-dev3 (`59f6b4f18`) | | Prefill | 1,982 | 1,930 | 1,977 | 1,952 | 1,915 | 1,839 |
| | | Decode | 156.8 | 145.4 | 112.8 | 109.7 | 90.4 | 123.8 |
| 1.8.0 (`7c8d11d1`) | | Prefill | 1,929 | 1,939 | 1,904 | 1,837 | 1,713 | 1,510 |
| | | Decode | 143.2 | 115.0 | 116.3 | 102.3 | 74.5 | 96.2 |
| 1.11.0 (`4db087fc`) | NemoChonk-Nano-95B-A7B-Preview, mtp | Prefill | 4,507 | 4,167 | 4,253 | 4,151 | 3,848 | 3,364 |
| | | Decode | 300.7 | 394.9 | 358.1 | 243.9 | 342.1 | 325.5 |
| 1.11.0 (`4db087fc`) | NemoChonk-Flash-422B-A24B-Preview, mtp | Prefill | 1,535 | 1,434 | 1,472 | 1,435 | 1,351 | 1,206 |
| | | Decode | 143.1 | 140.7 | 153.4 | 120.9 | 140.1 | 139.8 |

- `1.11.0` DeepSeek ran the `1214` checkpoint (distinct from `1017` in earlier releases).
- Cold first-request 4k windows: `1.9.0-dev3` DeepSeek (`1,386`) and `1.10.0` Qwen (`3,607`; warm prose 4k read `4,608`).
- `1.9.0-dev3` also includes Qwen STQ 2bpw, Qwen 2bpw, GLM-5.3-Flash 2.4bpw, and a 10-arm looped-reasoning A/B ([summary](bench/v1.9.0-dev3/summary.md)).

### Historical M5 Max 128 GB ladders (through v1.7.3)

| release | date | protocol | link |
|---|---|---|---|
| `1.7.3`, `1.7.2`, `1.7.0` | 2026-11-18 to 22 | `sushi bench` (4k–64k / 4k–128k) | [v1.7.3](bench/v1.7.3/summary.md), [v1.7.2](bench/v1.7.2/summary.md), [v1.7.0](bench/v1.7.0/summary.md) |
| `1.6.0`, `1.5.1`, `1.5.0` | 2026-11-04 to 10 | `sushi bench` (4k–128k) | [v1.6.0](bench/v1.6.0/summary.md), [v1.5.1](bench/v1.5.1/summary.md), [v1.5.0](bench/v1.5.0/summary.md) |
| `1.4.1`, `1.4.0` | 2026-10-27 to 30 | `sushi bench` (first on `sushi bench`) | [v1.4.1](bench/v1.4.1/summary.md), [v1.4.0](bench/v1.4.0/summary.md) |
| `1.3.0`, `1.2.4`–`1.2.0` | 2026-10-07 to 21 | `llmprobe 0.6.15 --bench-only` (2K–128K) | [v1.3.0](bench/v1.3.0/summary.md), [v1.2.4](bench/v1.2.4/summary.md), [v1.2.3](bench/v1.2.3/summary.md), [v1.2.2](bench/v1.2.2/summary.md), [v1.2.1](bench/v1.2.1/summary.md), [v1.2.0](bench/v1.2.0/summary.md) |
| `1.2.0-dev2`, `1.2.0-dev` | 2026-10-05 to 06 | `llmprobe 0.6.15 --bench-only` | [v1.2.0-dev2](bench/v1.2.0-dev2/summary.md), [v1.2.0-dev](bench/v1.2.0-dev/summary.md) |

`bench/v1.5.0-dev1/` holds a single DeepSeek STQ 1.75bpw report (no summary). The M5 Max's final DeepSeek STQ 1.75bpw ladder (`76e22371`, 4k–64k) is recorded in [v1.7.4](bench/v1.7.4/summary.md).
