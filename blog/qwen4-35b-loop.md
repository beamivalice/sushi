# Looped Reasoning on Qwen4-35B-A3B: From 60% to 100% on LiveCodeBench v6 (128k) on Apple Silicon

*Published 2026-12-05 · Sushi `v1.9.2`*

With **Sushi `v1.9.2`**, **Qwen4-35B-A3B** gains Cooler-native **Open-Channel `v4` looped reasoning** (`delta_rms_match`) and **LoopCD-Hidden** contrastive decoding using Jason Titus's ([`@sliderforthewin`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)) `23.9 MB` recurrent adapter. Instead of scaling parameter count, looped reasoning re-runs the middle `16` transformer layers (`12..27`) for `T = 2` or `T = 3` passes per token — turning a `40`-layer `35B` MoE (`3B` active) into an effective `56`-layer or `72`-layer reasoner without touching stock weights or breaking `T = 1` bit-exactness.

To measure whether recurrent depth actually pays off in real long-horizon coding — and how it behaves across Apple Silicon tiers and quantization levels — we ran a controlled multi-machine evaluation across three Macs (**M5 Ultra**, **M5 Max 40c**, and a 5-year-old **M1 Max 32 GB**) and three Sushi STQ quantizations (`4bpw`, `3bpw`, and `2.25bpw`), standardized on **`128k` max generation tokens (`--max-tokens 131072`)**.

### Key Findings

- **60% → 100% Pass@1 (`128k`) with zero regressions:** On a 10-problem LiveCodeBench v6 suite (`5 Medium + 5 Hard`) running `Qwen4-35B-A3B-Sushi-STQ-4bpw` on M5 Ultra, stock (`T = 1`) scored **`6/10` (`60%`)**. Both **`Loop T = 2`** and **`Loop T = 3 + LoopCD (ω = 0.15)`** hit **`10/10` (`100%`, `+4 / -0` vs stock)**.
- **Fewer tokens than stock:** **`Loop T = 3 + LoopCD (ω = 0.15, ref = first)`** solved all `10/10` problems in **`156,553` total tokens — `13.5%` fewer tokens than stock (`180,919`)** and **`19.2%` fewer than plain `T = 3` (`193,784`)**, cutting `T = 3` wall time by **`20.5%`** (`31.8m → 25.3m`).
- **54 tok/s looped code decode on an M1 Max 32 GB:** On a 2021 M1 Max 32 GB MacBook Pro running `STQ-4bpw` (`4k–16k`, MTP on), **`Loop T = 2`** sustains **`54.4 / 46.7 / 51.1 tok/s`** code decode (**`76–88%` of stock**) completely unthrottled at `1296 MHz`.
- **`T = 2` is the universal sweet spot across quantizations:** On `STQ-2.25bpw` (M5 Max 40c, Hard problem `3770` at `128k` cap), **only `T = 2` (`99.1k` tok) and `T = 2 + ω = 0.15` (`105.9k` tok) converged and passed strictly**; stock, `T = 3`, and `T = 3 + ω = 0.15` all overthought into the `128k` cap.
- **Production-clean runtime:** Across **1.05 million generated tokens** (60 long-context coding runs up to `115k` tokens on M5 Ultra) plus five `100k–128k` stress traces on M5 Max, Sushi Cooler recorded **`0` late Metal pipeline compiles and `0` runtime errors**.

---

## 1. Six-Arm LiveCodeBench v6 Evaluation (`128k` Cap, M5 Ultra)

![Qwen4-35B-A3B Looped Reasoning on LiveCodeBench v6 (128k)](assets/qwen4-35b-loop-lcb10.png)

### Evaluation Protocol

- **Model:** `beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw` with baked `loop/` (`sliderforthewin/Looped-Qwen4-35B-A3B` v1.0, Open-Channel `v4`, `delta_rms_match`, `loop_cd_ref = first`).
- **Server:** `sushi serve --ctx-size 163840 --kv-quant 8 --mtp --mtp-head-kv-quant --no-vision` on Apple M5 Ultra (quiet GPU, `0` concurrent background jobs).
- **Benchmark:** 10 LiveCodeBench v6 problems (`5 Medium`: `3714`, `3750`, `3751`, `3764`, `abc388_c`; `5 Hard`: `3697`, `3770`, `3783`, `abc388_e`, `abc394_f`), all verified free of grader float-string or synthetic-test artifacts.
- **Sampling:** `effort = high`, `--max-tokens 131072` (`128k`), `temperature = 1.0`, `top_p = 0.95`, `seed = 42`. All arms use `--loopcd-ref first` when `ω > 0`.

### Summary Across All 6 Arms

| Arm | Effective Layers | Pass@1 (`128k`) | Med / Hard | Cap Hits | Total Tokens | vs Stock Tok | Wall Time | Eff. tok/s | vs Stock (`+/-`) |
| --- | :---: | :---: | :---: | :---: | ---: | :---: | ---: | ---: | :---: |
| **`stock`** (`--no-loop`) | 40 | **6/10 (60%)** | 4/5 · 2/5 | 0 | 180,919 | — | 17.6m | 171.4 | baseline |
| **`loop_t2`** (`T = 2`) | 56 | **10/10 (100%)** | 5/5 · 5/5 | 0 | 175,265 | **-3.1%** | 22.5m | 129.7 | **+4 / -0** |
| **`loop_t2_cd`** (`T = 2`, `ω = 0.15`) | 56 | **9/10 (90%)** | 5/5 · 4/5 | 0 | 160,577 | **-11.2%** | 20.6m | 130.0 | +4 / -1 (`3783`) |
| **`loop_t3`** (`T = 3`) | 72 | **9/10 (90%)** | 5/5 · 4/5 | 0 | 193,784 | +7.1% | 31.8m | 101.5 | +3 / -0 |
| **`loop_t3_cd`** (`T = 3`, `ω = 0.15`) | 72 | **10/10 (100%)** | 5/5 · 5/5 | 0 | **156,553** | **-13.5%** | 25.3m | 103.1 | **+4 / -0** |
| **`loop_t3_cd03`** (`T = 3`, `ω = 0.30`) | 72 | **8/10 (80%)** | 4/5 · 4/5 | 0 | 178,739 | -1.2% | 28.2m | 105.5 | +3 / -1 (`3750`) |

### Per-Problem Breakdown

| Problem | Difficulty | `stock` (`T=1`) | `loop_t2` | `loop_t2_cd` (`ω=0.15`) | `loop_t3` | `loop_t3_cd` (`ω=0.15`) | `loop_t3_cd03` (`ω=0.30`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `3714` | Medium | PASS · 4,905t | PASS · 7,165t | PASS · 2,641t | PASS · 6,614t | PASS · 2,923t | PASS · 2,792t |
| `3750` | Medium | PASS · 804t | PASS · 1,012t | PASS · 721t | PASS · 527t | PASS · 689t | FAIL · 566t |
| `3751` | Medium | PASS · 5,217t | PASS · 13,494t | PASS · 8,275t | PASS · 11,943t | PASS · 4,610t | PASS · 11,296t |
| `3764` | Medium | FAIL · 1,053t | PASS · 829t | PASS · 800t | PASS · 785t | PASS · 696t | PASS · 765t |
| `abc388_c` | Medium | PASS · 869t | PASS · 1,928t | PASS · 1,985t | PASS · 1,438t | PASS · 1,046t | PASS · 1,353t |
| `3697` | Hard | PASS · 21,601t | PASS · 29,849t | PASS · 22,639t | PASS · 30,388t | PASS · 16,843t | PASS · 24,158t |
| `3770` | Hard | FAIL · 114,874t | PASS · 84,757t | PASS · 94,875t | PASS · 114,314t | PASS · 105,078t | PASS · 114,255t |
| `3783` | Hard | PASS · 9,663t | PASS · 4,731t | FAIL · 4,927t | PASS · 5,943t | PASS · 7,920t | PASS · 4,039t |
| `abc388_e` | Hard | FAIL · 330t | PASS · 10,890t | PASS · 350t | FAIL · 546t | PASS · 659t | FAIL · 1,026t |
| `abc394_f` | Hard | FAIL · 21,603t | PASS · 20,610t | PASS · 23,364t | PASS · 21,286t | PASS · 16,089t | PASS · 18,489t |

### What Stands Out

1. **Looping rescues Hard problems where stock stalls or exits early:** Stock missed `3764` (Medium), `3770` (Hard — spent `114.9k` tokens and still failed), `abc388_e` (Hard — exited in `330` tokens with a wrong greedy shortcut), and `abc394_f` (Hard). Every single looped arm solved `3764`, `3770`, and `abc394_f`.
2. **LoopCD-Hidden (`ω = 0.15`) turns extra depth into shorter, sharper chains of thought:** On the first 6 problems (`3714`–`3697`), `loop_t3_cd` (`ω = 0.15`) solved `6/6` in just `26,807` tokens — roughly **half** the tokens of plain `T = 2` (`54,277`) and plain `T = 3` (`51,695`), and `22%` fewer than `stock` (`34,449`). Across all 10 problems, `loop_t3_cd` stayed `10/10` while using **`156,553` total tokens** (`-13.5%` vs stock) and solving Hard `abc388_e` in just **`659` tokens (`5.7s`)** vs `10,890` tokens on plain `T = 2`.
3. **Why `ω = 0.15` beats `ω = 0.30` on `Qwen4-35B-A3B`:** Pushing `ω` to `0.30` over-contrasted the residual delta on this adapter, dropping accuracy from `10/10` (`ω = 0.15`) to `8/10` (losing Medium `3750` and Hard `abc388_e`) while increasing token count from `156.6k` back up to `178.7k`. Keep `ω` in the **`0.0–0.15`** band on Qwen4-35B-A3B.
4. **Wall-time vs. accuracy Pareto frontier:**
   - **`Loop T = 2`** (`22.5m`, `130 tok/s`, **`10/10`**) adds only `+4.9m` total wall time over `stock` (`17.6m`, `6/10`) across all 10 problems — and actually solved `3770` **faster in wall time** (`654.8s`, PASS) than `stock` spent failing it (`672.3s`, FAIL).
   - **`Loop T = 2 + ω = 0.15`** (`20.6m`, `130 tok/s`, `9/10`, `-11.2%` tokens) is only `+3.0m` behind `stock` across the entire suite.
   - **`Loop T = 3 + ω = 0.15`** (`25.3m`, `103 tok/s`, **`10/10`**, `-13.5%` tokens) dominates plain `T = 3` (`31.8m`, `9/10`, `+7.1%` tokens) on every axis: higher pass rate, fewer tokens, and `20.5%` faster wall time.

---

## 2. Everyday Apple Silicon (M1 Max 32 GB) & Quantization × Depth (M5 Max `2.25bpw`)

![Qwen4-35B-A3B Everyday Macs & 2.25bpw Convergence](assets/qwen4-35b-loop-apple-silicon.png)

### M1 Max 32 GB: Full `4k–16k` Throughput on `STQ-4bpw`

Looped Qwen4-35B-A3B isn't just for M5 Ultra workstations. On a **2021 Apple M1 Max 32 GB** running `Qwen4-35B-A3B-Sushi-STQ-4bpw` (`sushi bench --rungs 4k,8k,16k`, Cooler, MTP on, KV8 default, 256 code / 128 prose tokens per sample, 3 samples/rung, `0` late PSO compiles, `75s` cooldowns between arms):

#### Code Arm (256 tok/sample, MTP on)

| Config | 4k Prefill | 8k Prefill | 16k Prefill | 4k Decode | 8k Decode | 16k Decode | GPU Clock (med) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stock (`--no-loop`)** | `813` | `727` | `714` | **64.4** | **61.8** | **58.2** | 1295–1296 MHz |
| **Loop 2 (`--loop-depth 2`)** | `523` (64%) | `467` (64%) | `456` (64%) | **54.4** (84%) | **46.7** (76%) | **51.1** (88%) | 1296 MHz |
| **Loop 3 (`--loop-depth 3`)** | `410` (50%) | `367` (50%) | `350` (49%) | **42.0** (65%) | **40.7** (66%) | **42.5** (73%) | 1296 MHz |
| **Loop 3 `ω = 0.30`**\* | `410` (50%) | `394` (54%) | `355` (50%) | **38.2** (59%) | **41.0** (66%) | **35.1** (60%)\*\* | 1296 / 1296 / 1186 MHz |

#### Prose Arm (128 tok/sample, MTP on)

| Config | 4k Prefill | 8k Prefill | 16k Prefill | 4k Decode | 8k Decode | 16k Decode | GPU Clock (med) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stock (`--no-loop`)** | `774` | `705` | `701` | **50.5** | **46.7** | **40.3** | 1295–1296 MHz |
| **Loop 2 (`--loop-depth 2`)** | `512` (66%) | `467` (66%) | `464` (66%) | **35.3** (70%) | **36.6** (78%) | **32.3** (80%) | 1296 MHz |
| **Loop 3 (`--loop-depth 3`)** | `382` (49%) | `370` (52%) | `365` (52%) | **29.2** (58%) | **33.3** (71%) | **25.5** (63%) | 1295–1296 MHz |
| **Loop 3 `ω = 0.30`**\* | `405` (52%) | `394` (56%) | `387` (55%) | **30.0** (59%) | **31.9** (68%) | **26.6** (66%) | 1296 MHz |

*(All throughput numbers in tok/s; percentages are relative to Stock at the same rung.)*

- \* **Expected prefix-cache behavior on raw `sushi bench`:** For non-thinking `/v1/completions` requests with `cd_omega > 0`, `qwen4_sched.zig` intentionally bypasses prefix-cache lookup and persistence so non-thinking prefixes never mix with LoopCD-extrapolated thinking caches. LoopCD-Hidden itself only executes during `<think>` tokens (`thinking_mask`), so prose decode at 1296 MHz matches plain `Loop 3` (`30.0 / 31.9 / 26.6` vs `29.2 / 33.3 / 25.5 tok/s`).
- \*\* **16k Code on `Loop 3 ω = 0.30`:** Three consecutive cold 16k prefills (~46s each due to the non-thinking cache bypass) warmed the laptop to `1186 MHz` (still Nominal), accounting for the dip to `35.1 tok/s` vs `42.5 tok/s` at `1296 MHz` on plain `Loop 3`.

### M5 Ultra `3bpw`: Raw Loop Tax & MTP Scaling (`4k` Code)

On **M5 Ultra** running `Qwen4-35B-A3B-Sushi-STQ-3bpw` (`4k` code, `kv8`), MTP speculative decoding carries straight through looped passes with full per-pass KV/GDN rollback on partial acceptance:

| Mode (`3bpw`, `4k` Code) | `--no-mtp` Decode | Step Latency (`--no-mtp`) | Adapter Tax vs Layer Scaling | `+MTP` (`--mtp-head-kv-quant`) Decode |
| --- | ---: | ---: | :---: | ---: |
| **Stock (`T = 1`, 40L)** | `135.4 tok/s` | `7.39 ms/tok` | baseline | **`269.3 tok/s`** |
| **Loop `T = 2` (56L, `+40%`)** | `93.8 tok/s` | `10.66 ms/tok` | **`+0.32 ms/tok`** | **`217.2–222.1 tok/s`** |
| **Loop `T = 3` (72L, `+80%`)** | `72.2 tok/s` | `13.85 ms/tok` | **`+0.56 ms/tok`** | **`162.3–176.2 tok/s`** |

Notice how small the Open-Channel `v4` adapter overhead actually is: beyond the unavoidable `+40%` / `+80%` extra transformer layer passes, the mixers + LoRAs + `delta_rms_match` add just **`0.32 ms/tok`** at `T = 2` and **`0.56 ms/tok`** at `T = 3`.

### M5 Max 40c (`STQ-2.25bpw`): How Aggressive Quantization Interacts With Loop Depth

What happens when you push down to **`Qwen4-35B-A3B-Sushi-STQ-2.25bpw`** (our `~13.8 GB` pack aimed at `16 GB` Macs) on the hardest, longest-horizon problem in our suite — LiveCodeBench v6 Hard **`3770`** (*lexicographically-smallest-generated-string*, `128k` cap, `temp = 1.0`, `top_p = 0.95`, `seed = 42`)?

| Arm (`2.25bpw`, M5 Max 40c) | Strict (`128k`) | Completion Tokens | Wall Time | Avg Decode (`0 → N` ctx) | Finish |
| --- | :---: | ---: | ---: | ---: | --- |
| `stock` (`--no-loop`) | FAIL | 128,000 | 17.2m (`1031.6s`) | `124.1 tok/s` | `length` (capped) |
| **`loop2` (`T = 2`)** | **PASS** | **99,122** | **20.4m (`1221.1s`)** | **`81.2 tok/s`** | **`stop`** |
| **`loop2 (ω = 0.15)`** | **PASS** | **105,882** | **20.9m (`1253.9s`)** | **`84.4 tok/s`** | **`stop`** |
| `loop3` (`T = 3`) | FAIL | 128,000 | 30.4m (`1826.2s`) | `70.1 tok/s` | `length` (capped) |
| `loop3 (ω = 0.15)` | FAIL | 128,000 | 32.0m (`1921.8s`) | `66.6 tok/s` | `length` (capped) |

**The quantization × loop-depth rule of thumb:**
- At **`2.25bpw`**, quantization noise accumulates over three recurrent passes (`T = 3`), causing the model to overthink straight into the `128k` cap. At **`T = 2`** (plain or `ω = 0.15`), recurrent refinement stays crisp and converges cleanly at `99k–106k` tokens — the **only** arms to strictly pass `3770` at `2.25bpw`.
- At **`4bpw`** (near-lossless STQ base), both **`T = 2`** and **`T = 3 + ω = 0.15`** stay rock-solid (`10/10`), and `T = 3 + ω = 0.15` unlocks the lowest token budget of any arm (`-13.5%` vs stock).

---

## 3. Why Near-Lossless STQ Packs Matter as a Loop Base

![Qwen4-35B-A3B 8cat KLD Quality vs Size](assets/qwen4-35b-a3b-kld-chart.png)

Because looped reasoning feeds hidden states back through the same `16` core layers multiple times per token, quantization distortion compounds across passes. Sushi's **STQ** (`3bpw` for 24 GB Macs, `4bpw` for 32 GB+ Macs, and `2.25bpw` for 16 GB Macs) keeps 8-category KLD tight against the BF16 teacher — giving `T = 2` a clean base even at `2.25bpw`, and letting `T = 3 + LoopCD` shine at `4bpw`.

---

## 4. Under the Hood: Open-Channel `v4` (`delta_rms_match`) in Sushi Cooler

`Looped-Qwen4-35B-A3B` uses **Open-Channel `v4`** (`delta_rms_match`), which Sushi `v1.9.2` implements natively inside **Sushi Cooler** ([#476](https://github.com/beamivalice/sushi/pull/476)):

- **Core layout:** Prelude layers `0..11` (stock), recurrent core layers `12..27` (`16` layers re-run `T` times with 4 cross-pass mixers, `s_hat = rms_match`, `delta_rms_match` residual scaling, and `*_tanh` safetensors gate keys), and coda layers `28..39` (`12` layers with coda LoRAs active when `T > 1`).
- **Bit-exact MLX parity:** Verified bit-exact `sushi/default_t3 == mlx/default_t3` live on `Qwen4-35B-A3B-Sushi-STQ-3bpw`, and bit-exact `T = 1` bypass (`0 B` extra slot state when looping is off).
- **Fused Metal & zero late pipelines:** Uses precompiled Metal kernels in `sushi.metallib` with `0` late PSO compiles across `128k` contexts, full GDN + QSA per-pass state tracking in `sushi memory-bill`, and exact partial-acceptance rollback for MTP speculative decoding.
- **Prefix-cache isolation:** SSD and RAM prompt caches salt namespace keys with the adapter SHA-256 digest, `sushi_compat` (`delta_rms_match`), pass depth `T`, and LoopCD `(ω, ref)` parameters so stock and looped sessions never collide.
- **One-click Web UI adapter manager ([#479](https://github.com/beamivalice/sushi/pull/479)):** Sushi `v1.9.2` automatically detects `<model-dir>/loop/` folders, checks the official adapter catalog (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `DeepSeek-V4.1-Flash`) via content-addressed `.sushi-loop-meta.json` manifests, and lets you download or update loop adapters atomically from the **Models** view with rollback safety.

---

## 5. Quickstart: Recommended Settings

All three official Qwen4-35B-A3B STQ packs on Hugging Face ship `loop/` baked in:

```bash
# Pick the pack for your Mac (24 GB: 3bpw · 32 GB+: 4bpw · 16 GB: 2.25bpw)
sushi pull qwen4-35b-a3b:4bpw
```

*(Already have the pack locally? Either click **Download** under **Looped reasoning** in the Sushi Web UI Models view, or re-run `sushi pull` — existing weight shards match by SHA-256 and only the `23.9 MB` `loop/` folder is fetched.)*

### Daily Driver (Recommended across `2.25bpw`, `3bpw`, and `4bpw`)

```bash
sushi serve --model ~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw \
  --loop --loop-depth 2
```

- `10/10` (`100%`) on LCB v6 (`128k`), `-3.1%` tokens vs stock, `54 tok/s` code on M1 Max 32 GB, `217–222 tok/s` (+MTP) on M5 Ultra `3bpw`, and strictly converges even on `2.25bpw`.

### Maximum Reasoning & Fewest Tokens (`4bpw` / BF16)

```bash
sushi serve --model ~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw \
  --loop --loop-depth 3 --loopcd-omega 0.15 --loopcd-ref first
```

- `10/10` (`100%`) on LCB v6 (`128k`) in **`13.5%` fewer tokens than stock** and `20.5%` less wall time than plain `T = 3`.

---

## Credits

- **Jason Titus ([`@sliderforthewin`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B))** for training and open-sourcing `Looped-Qwen4-35B-A3B` (Open-Channel `v4`) and collaborating on LoopCD-Hidden evaluation.
- See [docs/usage-loop.md](../docs/usage-loop.md) for full CLI flags, Web UI settings, and DeepSeek-V4.1 / Qwen3.8-Flash-Next looped reasoning docs.
