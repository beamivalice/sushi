# Muse-Glimmer-1.5 (`feat/glimmer`) — WIP Optimization Follow-Ups

Snapshot after Waves 1–6 (NAX + Metal 3.2 non-NAX + Debloat) on `Muse-Glimmer-1.5-30B-INT4` + `Muse-Glimmer-1.5-30B-INT4-assistant` (DFlash-2), benchmarked on M5 Max (128 GB, cooled `<50°C`, `fanctl max`, `temperature=0.0`) against Splash `1.9.1` (NAX + ANE).

## Current Status vs Splash `1.9.1`

| Workload | Sushi NAX (`8dc6d30f2`) | Sushi Non-NAX (`12b882d0d` + `651a29e87`) | Splash `1.9.1` (NAX+ANE) | Notes |
|---|---:|---:|---:|---|
| Cold boot | **`0.54–1.04 s`** | **`0.54–1.05 s`** | `40.69 s` | Sushi **`39–75×` faster** |
| `codegen` (`213p+256g`) | `1,022` pref / `84.4` dec | `209` pref / `46.7` dec | `817` pref / `94.3` dec | NAX prefill `+25%`; decode `-10.5%` |
| `codeedit` (`1684p+256g`) | `1,460` pref / `103.5` dec | `252` pref / `64.7` dec | `1,260` pref / `106.1` dec | NAX prefill `+16%`; decode `-2.5%` |
| `long5k` (`6115p+256g`) | `1,317` pref / `111.6` dec | `252` pref / `71.5` dec | `1,392` pref / `124.3` dec | NAX prefill `-5.4%`; decode `-10.2%` |
| `c=1` Mean Decode | `99.8 tok/s` (`3.74` t/r) | `61.0 tok/s` (`3.09` t/r) | `108.2 tok/s` (`3.89` t/c) | Non-NAX `3.86×` over W6 base (`15.8`) |
| `c=4` Burst (`4×2013p+256g`) | **`228.0 agg tok/s`** | **`112.4 agg tok/s`** | `97.3 agg tok/s` | **NAX `2.34×`, Non-NAX `+15.5%` vs Splash** |
| KLD vs Wave-0 (`standard4`, 256 pos) | `0.000056` (`256/256`) | `0.000100` (`255/256`) | — | Cosine `0.9997` / `0.9996` |

## Remaining Items to Address Next on `feat/glimmer`

### 1. NAX `c=1` Decode Gap vs Splash (`99.8` vs `108.2 tok/s`, `-6.6%`)
- **Stop unnecessary `rows = 12..15` trimming inside the flat `BM=16` NAX tile:** `SoloPolicy.treeRows` currently trims ~35% of NAX solo rounds from `16` down to `12..15` (`src/glimmer/glimmer_drafter.zig`, `src/spec/planner.zig`), even though `R = 12..16` execute in the same `32.2 ms` `BM=16` NAX tile (`0 ms` marginal verify cost). Modeling flat tile plateaus (or `step_ms` cliff-awareness inside `SoloPolicy`) should recover lost tail branches at zero latency cost.
- **Reduce `EpisodeGate` serial probe tax on short resident `c=1` requests:** Each 256-token `c=1` request currently runs 3–4 plain `rows=1` probes (`~4–6%` decode overhead). Calibrate probe frequency / initial confidence for resident Glimmer so healthy speculative runs do not pay unnecessary serial ticks.
- **Close the `+1.07 ms` `round_ms` gap (`37.46 ms` vs Splash `36.40 ms`) and `long5k` acceptance gap (`4.20–4.34` vs `4.60` t/r):**
  - Profile `draft_ms` (`5.0 ms`) + `verify_ms` (`32.2–33.2 ms`) with `insight v0.11.0` after removing the redundant probes; investigate host-side `buildCandidateTree` / eval sync overlap (`draft_ms` budget) and `T_tree` calibration on long-context reasoning (`long5k`).
  - Consider fused/overlapped `lm_head` + `topk_part` or narrower `lm_head` projection on uncertain rounds.

### 2. NAX `long5k` (`6115p`) Prefill Gap (`1,317` vs `1,392 tok/s`, `-5.4%`)
- Restoring FP32 `float4` cross-group accumulators in `sushi_qad_prefill_w4a8_64x64_16x64` (`8dc6d30f2`) fixed a `half4` overflow bug on large `K` at a `~5%` prefill throughput cost (`1,371 -> 1,317 tok/s`).
- Investigate keeping FP32 cross-group accuracy without the register-pressure/throughput hit (e.g. tiling `K` reduction in FP32 while pipelining weight loads, or scaling per-group partial sums safely before accumulation).

### 3. Real Non-NAX Silicon Verification (M1 / M3 / M4) & Synthetic Test Hardening
- **M1 Max (Metal 3, 32 GB, macOS 26.5 SDK) hardware parity:** Remote M1 Max peer was offline during Wave 6; run `zig build test -Dmodel=glimmer`, `qad_int4`, `dense_linear`, and live serving on real M1/M3/M4 silicon to verify actual PSO `maxTotalThreadsPerThreadgroup` grants (especially `smat_w4a16` `20,480 B` TG SRAM and `attn_simd` / `swa_attn_simd16` register pressure on G13/G14/G15) and compare non-NAX Sushi vs non-NAX Splash on M3/M4 (where both engines share the Metal 3 `simdgroup_half8x8` ceiling).
- **Pre-existing synthetic BF16 non-NAX test tie-break:** Under `SUSHI_FORCE_GPU_FAMILY_FALLBACK=1`, `glimmer_dflash2` test `batched draftBlocksBatch + ingestTargetTapsBatch` (`use_qad=false, use_sel=true, si=2`) exhibits a pre-existing `0.002` BF16 tie-break flip between solo and batched `dense_linear.projectBf16` (`269` vs `218`, `0.2038` vs `0.2063`). Stabilize the synthetic test seed margin or compare top-k probability distributions instead of near-tied argmax.
