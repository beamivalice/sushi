# Performance baselines: GLM-5.3-Flash (`glm5_next`)

Recorded M5 Max 128 GB baselines for GLM-5.3-Flash (`glm5_next`, `guest = false`, **legacy MLX** backend slated for cutoff/migration in Sushi 2.0). Method, roofline, shared EXL3 timings, and release ladders: [perf-baselines](perf-baselines.md). Architecture: [glm5-arch](glm5-arch.md).

<a id="glm-eight-row-verify"></a>
## DFlash2 Adaptive 2..8-Row Verify (Bit-Exact, `4bdcaaf2`, 2026-10-22)

`GLM-5.3-Flash-Sushi-2.4bpw`, kv8, A4 g64 assistant, ReleaseFast, fans max. All widths `2..8` match serial decode bit-for-bit (`SUSHI_GLM_ROWS_UBENCH`, 0 diffs at 1K & 8K for chains and branching 5/8-row trees).

### Chain Verify Latency (ms/round, `SUSHI_GLM_ROWS_UBENCH=6`)

| Stage / Context | 1 row | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K, old 4-row tiles (`8fb960a6`) | 27.5 | 37.3 | 38.8 | 51.8 | 83.9 | 89.8 | 98.0 | 104.9 |
| 1K, streamed rows + HC + 2-tile experts + grouped MLA (`4bdcaaf2`) | **27.0** | **32.8** | **38.4** | **44.5** | **53.9** | **61.1** | **75.8** | **79.3** |
| 8K, old 4-row tiles | 29.6 | 40.4 | 42.2 | 58.2 | 96.0 | 104.9 | 114.6 | 124.0 |
| 8K, all landed (`4bdcaaf2`) | **29.2** | **35.0** | **40.5** | **47.9** | **58.5** | **68.0** | **85.6** | **91.1** |

- `glm5_dflash.ladder` prices `2..8` rows at `41.3 / 46.9 / 53.6 / 63.6 / 72.0 / 88.1 / 92.6 ms` (mean 1K/8K verify + ~7.4 ms draft/replay/commit; 7 costs almost as much as 8 due to the 2-simdgroup split).
- End-to-end llmprobe 0.6.15 (`16k,32k`, fans max, `4bdcaaf2` vs v1.3.0 `ebe920ac`): headline decode **`54.7 -> 56.9 tok/s` (+4.0%)**, predictable **`66.7 -> 74.4 tok/s` (+11.5%)**, novel `42.1 -> 40.8`, 16K predictable `61.8 -> 70.5`, 32K predictable `59.7 -> 68.4`; TTFT 16K/32K `20.2 / 40.6 s`; adaptive policy picked 2.4–3.4 rows on prose/code, 5.8 on counting/echo, 4.1–4.2 on lookup chains (0 stop-switch trips).

---

<a id="glm-opt-combined"></a>
## Serial Decode & Prefill Combined Levers (`ad562c40` base)

`Sushi-2.4bpw`, kv8, `--no-drafter`, prefix cache off, fans max, quiet ABBA boots:
- **Serial decode (`SUSHI_GLM_ROWS_UBENCH=24`, B=1):** 1K **`27.83 -> 25.37 ms/tok` (-8.8%, +9.7% tok/s)**; 8K **`29.61 -> 27.14 ms/tok` (-8.3%, +9.1% tok/s)**.
- **Prefill (7.5K–15K chat prompts, ABBA):** **`835.3 -> 876.5 tok/s` (+4.9%)** (before 1-row expert GEMVs).
- **Combined levers:** async prefill queue, 2-row HC RMS mix, settle-one-behind packed tiles + 32-row pool selection, A6 dense-once MLA projections, in-place KDA prework, serial shared/KDA fusions, HC normalized carry, 1-dispatch MLA decode row (`runRow`: `-0.8%` 1K, `-2.0%` 8K), and 1-row 2×2 routed expert GEMVs.

<a id="glm-one-row-experts"></a>
### One-Row 2×2 Routed Experts (`sushi-ubench run glm5.routed_t1`, exact)
2 output tiles × 2 k-tiles cuts 1-row routed layer cost `178.6 -> 140.5 µs` (`n36`, gate/up `108.8 -> 82.7`, down `59.5 -> 47.0`) and `179.9 -> 144.8 µs` (`n40`); live serial decode `-5.5%` at 1K (`27.04 -> 25.55 ms`), `-5.3%` at 8K (`29.58 -> 28.02 ms`).

<a id="glm-decode-fusions"></a>
### Serial Decode Shared/KDA Fusions (250 paired rounds, exact)
Fused shared gate/up/act (`-0.044/-0.059 ms`), fused KDA projections (`-0.105/-0.109 ms`), and shared add folded first in routed reduce (`-0.181/-0.235 ms`) total `-0.231 / -0.300 ms/tok` (`-0.7–0.85%`) at 1K/8K. Ordering matters: listing shared *last* cost `+0.55–0.7 ms/tok`.

---

<a id="glm-longctx"></a>
## Long-Context Scaling & Index Scoring (`b8267038`, 2026-10-04)

Four cumulative MLA/IndexPool wins (`641a9300`: tree scorer, B32 tiles, radix-16 top-512, lazy NAX tiles) cut 1-layer 2048-row sparse attention (`sushi-ubench run glm5.mla_chunk_stages`):
- **8K / 16K / 32K / 64K / 128K:** `80.8 -> 57.8 ms` / `107.3 -> 56.0 ms` / `155.3 -> 61.0 ms` / `332.5 -> 104.5 ms` / `633.7 -> 158.7 ms` (**4.0×** at 128K). Settle-one-behind + 32-row selection cut another `~9–10 ms/layer` (`+1.7–1.8%` full prefill).
- Model-level prefill at 32K rose `650 -> 799 tok/s`, and at 128K `363 -> 637 tok/s` (DFlash2 decode `27.8 -> 31.0 tok/s`, beating serial `28.6`).

Quiet llmprobe 0.6.13 ladder (`b8267038`, chunk 2048, fans max, 54 °C):

| Pack / KV | Decode tok/s | TTFT | Prefill (9.4K) | Ladder Decode 2K / 8K / 32K / 128K | Spec (pred / novel) |
|---|---:|---:|---:|---|---|
| Sushi-2.3bpw, BF16 | 43.0 | 346 ms | 865.7 | 42.1 / 39.8 / 40.0 / 37.8 | 1.52× (52.9 / 34.9) |
| Sushi-2.5bpw, kv8 | 46.3 | 354 ms | 851.7 | 41.2 / 42.7 / 43.1 / 38.8 | 1.56× (50.0 / 32.1) |
| Sushi-2.5bpw, BF16 | 45.7 | 351 ms | 849.7 | 39.4 / 41.9 / 33.3 / 36.3 | 1.51× (50.2 / 33.2) |

---

<a id="glm-round-levers"></a>
<a id="glm-draft-ten-percent"></a>
<a id="glm-w14-lanes"></a>
<a id="glm-a5-verify"></a>
<a id="glm-three-prepared-input"></a>
<a id="glm-three-value-norm"></a>
<a id="glm-three-output-tiles"></a>
<a id="glm-three-expert-reuse"></a>
<a id="glm-verify-final"></a>
<a id="glm-three-row-a6-offset"></a>
<a id="glm-three-row-a6"></a>
## Historical DFlash2 Draft & Verify Optimization Summary (Exact)

All items below were proven bit-exact on logits, captures, and replay tapes (now superseded/unified by the `2..8`-row path above):

| Lever / Milestone | Scope | Key Measured Result |
|---|---|---|
| **W14 lane/row gate fix** (`#glm-w14-lanes`, `177c526f`) | 2.4bpw W14 | Removing W12-only gates cut verify **-22–24%** (`55–60 -> 42–47 ms`), decode **`37.2–37.6 -> 48.4–49.1 tok/s`** at 2K–8K |
| **A5 trunk row tiles/hoist/QKV** (`#glm-a5-verify`, `57b7ec5e`) | 2bpw A5 trunk | Live decode **`45.4 -> 53.3 tok/s` (+17%)**, verify `49.6 -> 45.1 ms` (8192×4096 `0.104 -> 0.0645 ms`) |
| **Draft tuning** (`#glm-draft-ten-percent`, `2b70132a`) | A4 g64 assistant | Fused 2-tap convs + shared mask + final-layer trim + 8-row A4 FFN cut draft **-11.7%** (`4.57 -> 4.03 ms` 1K, `5.07 -> 4.47 ms` 8K) |
| **Draft pipeline & verify trims** (`#glm-round-levers`, `3f3ff7bc`) | 2.4bpw kv8 | Layer pipelining + fused gate/up/SiLU + 2-pass top-16 cut draft **-6.2–6.6%** (`4.40 -> 4.11 ms`); verify trims `-0.9–1.0%` |
| **3/4-row A6 hoist + constant offset + FP32 gather** (`#glm-three-row-a6`, `#glm-three-row-a6-offset`, `#glm-verify-final`) | 2.5bpw W12 | Combined verify **-11.1–11.7%** (3-row 8K `49.0 -> 43.6 ms`; 4-row 8K `62.2 -> 54.9 ms`). Fixed N3 still lost to N2 on code/novel |
| **3-member expert reuse + 2 output tiles + value/norm + prepared inputs** (`#glm-three-expert-reuse`, `#glm-three-output-tiles`, `#glm-three-value-norm`, `#glm-three-prepared-input`) | 2.5bpw W12 | 3-row verify dropped `43.3 -> 41.6 ms` (2-tile reuse), `45.1 -> 42.7 ms` (+value/norm), and `42.9 -> 41.3 ms` (+prepared A6 & HC expand-norm) |

---

<a id="glm-prefill-chunk"></a>
<a id="glm-a6-trunk-dense"></a>
<a id="glm-prefill-pool-clear"></a>
## Prefill Trunk, Chunking & Pool-Clear Findings

- **A6 dense-once (`sushi-ubench run glm5.a6_trunk`, T2048):** exact `-4.5% to -11.3%` on MLA `q_a`/`q_b`/`kv_a`/`wq_b` (`0.1%` of chunk, zero bill cost -> **served**). Shared/dense MLP stay on `qmm` (transient would drop 2.5bpw 1M default chunk `2048 -> 1024`; dense down differs on 4,421/8.4M values).
- **KDA in-place prework (`sushi-ubench run glm5.kda_prefill`, T2048):** drops Q/K/V concat (`0.57 ms`; synthetic layer `14.91 -> 14.46 ms`, live within 0.4% noise).
- **Prefill chunk (`#glm-prefill-chunk`):** auto chunk caps at `2048` for numerics (also faster than 4096 on 30K prompts: `520–676` vs `451–592 tok/s`).
- **Per-chunk `mlx_clear_cache` stays (`#glm-prefill-pool-clear`, `d0d3216a`, ABBA):** keeping MLX's buffer pool between chunks was **-6.8% slower at 8K** (`783 -> 729 tok/s`), **-4.7% at 16K** (`735 -> 701 tok/s`), and added `+3 GB` footprint (Qwen `-4.5%`, `+1 GB`).

<a id="glm-nonnax"></a>
## Non-NAX (M1–M4) Rehearsal on M5 Max (`4f174096` / `6d0d2a0f`)

Rehearsed with a NAX-less `libmlx` + `SUSHI_FORCE_GPU_FAMILY_FALLBACK=1` (orders arms, not M1–M4 absolute speed):
- **16K sparse attention (`glm5.mla_chunk_attn`):** FP32 composite beats scalar **`1.045 -> 0.505 ms`** (1 row) and **`1.845 -> 0.628 ms`** (8 rows) with identical max error (`7.58e-3 / 7.75e-3` vs FP64).
- **End-to-end 2.3bpw (kv8, A4 DFlash2):** 10K needle prefill `272.1 tok/s`, decode `33.5 tok/s` (vs `31.8` serial; byte-identical across 5 prompts); 1-prompt KLD `0.0457` vs stock `0.0446` (same top-1 `489/512`).
