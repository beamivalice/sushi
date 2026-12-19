# Performance baselines: MiMo-V2.6-Flash (`mimo_v2`)

> [!WARNING]
> **Unsupported from 1.5.1 / legacy MLX only (`cutoff in 2.0`):** `mimo_v2` has `guest = false` (`src/arch/registry.zig`), `packs.published = false`, no ongoing tests/benches/tuning, and executes on **legacy MLX** only (slated for cutoff in Sushi 2.0). All measurements below are preserved historical M5 Max 128 GB records.

Method, roofline, shared EXL3 timings, and release ladders: [perf-baselines](perf-baselines.md). Architecture: [mimo2-arch](mimo2-arch.md).

<a id="mimo-decode"></a>
## Baseline Ladders (2.3bpw, kv8, MTP)

Rate-generic EXL3 readers moved MiMo `n36` live decode from `35 -> 61 tok/s` ([exl3-rate-generic](perf-baselines.md#exl3-rate-generic)).

<a id="mimo-ladder"></a>
### Context Ladder (`1a7f92d1`, llmprobe 0.6.12, quiet box, fans max, 2026-09-30)
Pack `MiMo-V2.6-Flash-Sushi-2.3bpw` (MCG K2.25 w12, last layer K4), `--ctx-size 1048576 --kv-quant 8 --mtp`. Headline: decode **70.0 tok/s**, prefill **1132 tok/s** @2K, TTFT **327 ms**, MTP **3.69 tok/step** (predictable `80.5`, novel `50.1`).

| Context | Decode tok/s | Prefill tok/s | TTFT | Tok/step |
|---|---:|---:|---:|---:|
| 4K | 65.2 | 1091 | 3.8 s | 2.78 |
| 8K | 60.1 | 1134 | 7.3 s | 2.09 |
| 16K | 60.7 | 1100 | 14.8 s | 2.78 |
| 33K | 61.8 | 1025 | 31.9 s | 2.56 |
| 66K | 57.3 | 894 | 73.4 s | 2.46 |
| 131K | 52.0 | 715 | 183.3 s | 3.05 |

<a id="mimo-longctx"></a>
Long-context source ladder to 256K (`3d11b0f7`, 2.25bpw, kv8, MTP): decode `55.7 / 58.9 / 56.4 / 57.0 / 44.4 / 43.2 / 31.8 tok/s` and prefill `839 / 1119 / 1086 / 949 / 816 / 661 / 449 tok/s` across `4K / 8K / 16K / 32K / 64K / 128K / 256K`; quiet box (`64d9c341`) measured `0` stalls (`63.8 -> 39.9 tok/s` at 4K–128K). A 1M kv8 session bills `101.4 GiB` (`94.3 GiB` at kv4) and fits under `iogpu.wired_limit_mb=120000`.

<a id="mimo-2p3-quiet-ab"></a>
### Combined Verify, Prefill-GEMM & Round Levers (`2f15cc97` base, quiet A B C C B A, 2026-10-01)
Adding sliding/router/affine-8 verify levers + prepared pair GEMV + branch-free NAX EXL3 GEMM + fused rope/kv8 prep + lazy verify captures moved llmprobe 4K decode **`64.1 -> 71.8 tok/s` (+12.0%)** and 2K prefill **`1128 -> 1299 tok/s` (+15.2%)**, with unchanged 16×512 KLD (`0.086035`) and 19/19 `test_mtp_equivalence.sh` pass.

---

<a id="mimo-verify-2p3"></a>
## Decode Forward Attribution & Verify Levers (`2f15cc97`)

- **1-row attribution (1K keys, ~20.8 ms base):** routed experts + router ~8.3 ms (ALU-bound, `+6.7 ms` per extra verify row), FP8 QKV ~5.3 ms (~470 GB/s), affine-8 `o_proj` ~3.3 ms, `lm_head` ~1.2–1.5 ms, attention ~1.2 ms, norms/L0/embed ~1.5 ms. Dependent dispatch overhead is `~1.7 µs` (`~1150` dispatches/forward).
- **Exact verify levers (2/3/4 rows, `SUSHI_DECODE_FWD_UBENCH`):**
  - Combined `mimoSlidingRowsAttn` + `f32GemvRows` + 2-row affine-8: `-0.82 / -1.51 / -2.08 ms` (4-row primitives `5704 -> 4978`).
  - `pairGemvPrepared` (lane-ordered `half4` reads, 2–4 rows): `-0.43 / -0.86 / -1.21 ms` (1-row keeps fused prepare).
  - `mimoDecodeQkvPrep` (fused RoPE + kv8 quantize): `-0.27 ms` (`-1.3%`) at 1 row, `-0.36 ms` at 2 rows (`-380` primitives/forward).
- **Ruled out:** 3/4-member pair groups (spill, 1.7–2× slower), pair `unroll_count(2)` (+5–7%), pair K-splits 1/4/8 (2 wins), lossy `half2` FMA, 4-row affine-8 (won microbench, lost 0.5–1.1 ms end-to-end), dropping experts <2% weight (+0.0029 KLD).

<a id="mimo-lmhead-shortlist"></a>
### Greedy `lm_head` Coarse Top-32 Shortlist (`d1408a57`)
Replaces full 0.64 GB affine-8 readout with ~0.19 GB 2-bit coarse shortlist + 32-row rescore: saves `~0.8–1.0 ms/forward` (llmprobe 4K decode `69.9 -> 72.6 tok/s`, KLD unchanged). Audited over ~32,500 rows (including 16 KLD prompts): 0 argmax misses; 17,664/17,664 shortlist logits bit-equal.

<a id="mimo-mtp-round"></a>
### MTP Round Breakdown (`2f15cc97`)
GPU busy **98.3%** after making verify captures lazy (was 96.3%, removing two ~0.25 ms sync gaps; ~0.45 ms post-argmax gap remains). Verify trunk: `29.2 / 36.6 / 44.1 ms` at 2/3/4 rows; draft chain: ~1.45 ms/step (0.95 ms head + 2-bit readout).

<a id="mimo-verify-8"></a>
### 8-Row Verify & Prompt Lookup (`27e81cfc`)
- Direct FP8 GEMV (`NR 2, SGS 8` past 4 rows) beat staged by 23–36% at 8 rows (`155–201 µs` vs `208–288 µs`). Decode meter (`1..8` rows, 1K keys): `21.6 -> 80.0 ms` (`~8.2 ms`/extra row; full 8-row accept = `10.0 ms/tok` vs `11.6` at 4 rows).
- `tests/bench_mtp_lookup.sh` (A B B A, quiet): `copy_verbatim` `85.0 -> 104.8 tok/s` (`1.23×`), `rename` `84.2 -> 99.9 tok/s` (`1.19×`), `prose` `65.5 -> 67.7 tok/s` (0 lookups, noise); byte-identical greedy output.

<a id="mimo-verify-global-rows"></a>
### Global-Layer Grouped Verify Walk (`sushi_qkv_mpp_rows`, `829187c5`)
Pairs (and final triple) share one K/V page walk when split partitions match (bit-identical): attention `-13% to -20%` at 64K–128K; full verify forward at 131K `-7.2% / -7.2% / -5.1%` at 2/3/4 rows. All-rows-at-once (`TQ = rows`) or 4-row groups lost due to register pressure.

---

<a id="mimo-mtp-vs-serial"></a>
## MTP vs Serial & Concurrency

| Context | Prose MTP / Serial (ratio) | Code MTP / Serial (ratio) |
|---|---:|---:|
| 4.5K | 45.2 / 42.8 (**1.05×**) | 65.4 / 43.5 (**1.51×**) |
| 31.7K | 42.4 / 39.1 (**1.08×**) | 54.8 / 38.2 (**1.44×**) |
| 109.5K | 33.8 / 35.9 (**0.94×**) | 47.5 / 35.2 (**1.35×**) |
| 211.1K | 26.8 / 32.6 (**0.82×**) | 38.4 / 30.7 (**1.25×**) |

<a id="mimo-adaptive-serial"></a>
Prose crosses below serial past ~100K keys (global attention per verify row); code wins at every context. Adaptive serial switching (`0cfb70f2`, active from 64K) restored prose at 211K to serial speed (`31.8 vs 30.9 tok/s`) while keeping code speculative (`43.4 vs 30.0 tok/s`), byte-identical.

<a id="mimo-batched-decode"></a>
<a id="mimo-crowded-mtp"></a>
### Concurrent Streams: Batched Plain vs Interleaved MTP (`d7a20bf9` / `7bc8e280`)
Aggregate tok/s (256 tokens/stream, greedy, thinking off):
- `d7a20bf9` (1 / 2 / 3 / 4 streams): prose MTP `57.5 / 53.8 / 55.2 / 54.9` vs batched `50.4 / 64.2 / 74.3 / 79.9`; code MTP `62.9 / 65.9 / 65.7 / 65.3` vs batched `47.9 / 62.7 / 71.9 / 76.1`.
- Crowded MTP auto-switch (`7bc8e280`, 3 / 4 streams): prose `48.1 -> 65.0` / `48.7 -> 70.9 tok/s`; code `57.4 -> 64.3` / `59.0 -> 69.3 tok/s` (14/14 byte-identical).

---

<a id="mimo-prefill-nax-body"></a>
## Prefill, FP8 Tile & Attention Kernels

- **2K chunk breakdown (`2f15cc97`, 98.6% GPU busy):** EXL3 GEMMs 65%, FP8 QKV 14%, affine-8 `o_proj` 8%, MoE routing/mid/finish 6%, RoPE/kv8 2%, attention 2%.
- **Branch-free NAX EXL3 body** (clamped X, unswitched K, unroll 2, byte-identical): `0.73–0.75×` per GEMM (`~7.7 -> 5.7 ms`), `0.85×` whole 2K/4K chunk (quiet 2K chunk `1292 ms` = `1567 tok/s`), MMA-bound.

<a id="mimo-fp8-tile"></a>
### FP8 Trunk 9–128-Row NAX Tile (`01319267`)
Closes the 9–128-row gap (16-row QKV `494 -> 158 µs`; 32/64/128-row prefill `1.29× / 1.18× / 1.10×`, `206 -> 265` / `337 -> 398` / `559 -> 614 tok/s`). Past 128 rows, dequant + MLX BF16 GEMM (~58 TFLOPS) beats the tile (~22 TFLOPS).

<a id="mimo-attn-kernels"></a>
<a id="mimo-longctx-prefill-attn"></a>
### Attention Kernels (`sushi_attn_pd_nax` & `sushi_qkv_mpp`)
- **Prefill (`sushi_attn_pd_nax`):** ~3× faster than SIMD on M5 (`39–50 TFLOPS`). `f16 P` + lockstep causal + branch-free loads saved 20–30%; 8-byte vector loads (`SushiNax::load2`) saved another 4–8% (byte-identical). Global-layer ms/chunk at `qL = 2048`: `1.9 / 25.1 / 53.4 / 103.4 / 226.5 / 520.1 ms` at `2K / 16K / 32K / 64K / 128K / 256K` keys (39 sliding layers total `22 ms`/chunk). Global attention share of TTFT grows from `9%` (16K) -> `26%` (64K) -> `43%` (128K) -> `62%` (256K). 2048 vs 4096 chunks sit within ~2% at 64K (2048 is default).
- **Ruled out in `sushi_attn_pd_nax`:** strict FP32 `P` (1.4× slower), Q in registers (+39%), K/V in TG memory (+107%), 8 simdgroups, unroll 2/6, dropping mid-PV barrier (+20%), carry-free single dispatch (+6–13% from 64K).
- **Decode (`sushi_qkv_mpp`):** 4 simdgroups + register-prefetched words (bit-identical) cut 256K/512K global attention ~30% (`1.74 -> 1.22 ms` / `3.79 -> 2.53 ms` per layer) and beats split-K (`1.92 / 3.77 ms`) from 8K keys up.

<a id="mimo-ttft-idle"></a>
### Idle GPU Wake (`--gpu-warm-secs`, `e2d5be76`)
After 10–20 s idle, M5 GPU wake added `~600–1000 ms` to a 2K prompt (`2194 -> 1355 ms` mean TTFT, `-38%`, with 1 s warm ticks; back-to-back llmprobe unchanged).

<a id="mimo-stream-pick"></a>
## Streamed MiMo: Lossy Sigmoid Pick (`cf23043d`)

Streamed MXFP4 MOPD (`60 GB` budget, `--no-mtp --kv-quant 8`, 4K): `--expert-pick-tolerance 0.2` swapped ~9% of routed IDs, cut SSD fill `1.10 -> 0.67 GB/tok` (-40%), and raised decode **`5.8 -> 10.5 tok/s`** (prefill unchanged at `228 tok/s`; KLD in [quality-kld](quality-kld.md#lossy-expert-pick-mimo)).
