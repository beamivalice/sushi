# Looped Reasoning on Qwen4-35B-A3B: Early Results on Apple Silicon

*2026-12-05 · Sushi `v1.9.2`*

Sushi `v1.9.2` adds native **Open-Channel `v4`** (`delta_rms_match`) looped reasoning and **LoopCD-Hidden** support for **Qwen4-35B-A3B**, built around Jason Titus's ([`@sliderforthewin`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)) `23.9 MB` recurrent adapter.

The idea behind looped reasoning is straightforward: instead of making the model larger, you re-run its middle `16` transformer layers (`12..27`) for `T = 2` or `T = 3` passes on every token, using small cross-pass mixers and LoRA adapters to feed each pass into the next. That turns a `40`-layer `35B` MoE (`3B` active) into an effective `56`-layer or `72`-layer model at test time without changing the base pack or altering single-pass (`T = 1`) output.

Before shipping `v1.9.2`, we wanted to see how this actually behaves in practice — both on long coding traces and on older laptops — so we tested it across three Macs (**M5 Ultra**, **M5 Max 40c**, and a 2021 **M1 Max 32 GB**) and three Sushi STQ quantizations (`4bpw`, `3bpw`, and `2.25bpw`). All coding evaluations below use a **`128k` generation cap (`--max-tokens 131072`)**.

### Quick Summary

- **Strong early signal on a 10-problem coding slice (`n = 10`):** On 10 LiveCodeBench v6 problems (`5 Medium`, `5 Hard`) running `Qwen4-35B-A3B-Sushi-STQ-4bpw` on an M5 Ultra, stock (`T = 1`) passed **`6/10`**. Both **`Loop T = 2`** and **`Loop T = 3 + LoopCD (ω = 0.15)`** passed **`10/10`** with zero regressions (`+4 / -0` vs stock). Ten problems is too small to claim a "100% benchmark score", of course, so treat this as a controlled directional check rather than a leaderboard headline — still, the gap on the harder problems was clear.
- **Shorter chains of thought with LoopCD (`ω = 0.15`):** On that same 10-problem slice, **`Loop T = 3 + LoopCD (ω = 0.15, ref = first)`** solved all `10/10` problems in **`156,553` total tokens** — `13.5%` fewer tokens than stock (`180,919`) and `19.2%` fewer than plain `T = 3` (`193,784`), cutting `T = 3` wall time by `20.5%` (`31.8m → 25.3m`).
- **Usable speed on a 5-year-old laptop:** On an **M1 Max 32 GB** running `STQ-4bpw` (`4k–16k`, MTP on), **`Loop T = 2`** held **`54.4 / 46.7 / 51.1 tok/s`** on code (`76–88%` of stock) at a steady `1296 MHz`.
- **Keep `T = 2` on aggressive quantizations:** On `STQ-2.25bpw` (M5 Max 40c, tested on Hard problem `3770` with a `128k` cap), only **`T = 2`** (`99.1k` tokens) and **`T = 2 + ω = 0.15`** (`105.9k` tokens) finished and passed strictly. Stock, `T = 3`, and `T = 3 + ω = 0.15` all ran straight into the `128k` cap.
- **Clean runtime behavior:** Across `1.05M` generated tokens on M5 Ultra (60 runs, up to `115k` tokens in a single trace) plus five `100k–128k` runs on M5 Max, Sushi Cooler logged **`0` late Metal pipeline compiles and `0` runtime errors**.

---

## 1. Six-Arm LiveCodeBench v6 Check (`n = 10`, `128k` Cap, M5 Ultra)

![Qwen4-35B-A3B Looped Reasoning on LiveCodeBench v6 (128k)](assets/qwen4-35b-loop-lcb10.png)

### Setup

- **Model:** `beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw` with the baked `loop/` adapter (`sliderforthewin/Looped-Qwen4-35B-A3B` v1.0, Open-Channel `v4`, `delta_rms_match`, `loop_cd_ref = first`).
- **Server:** `sushi serve --ctx-size 163840 --kv-quant 8 --mtp --mtp-head-kv-quant --no-vision` on an idle Apple M5 Ultra.
- **Problem set (`n = 10`):** Five Medium (`3714`, `3750`, `3751`, `3764`, `abc388_c`) and five Hard (`3697`, `3770`, `3783`, `abc388_e`, `abc394_f`) problems from LiveCodeBench v6, picked after filtering out problems with known grader quirks (float-string formatting mismatches or invalid synthetic private tests).
- **Sampling:** `effort = high`, `--max-tokens 131072` (`128k`), `temperature = 1.0`, `top_p = 0.95`, `seed = 42`. Every LoopCD arm uses `--loopcd-ref first`.

### Results Across All 6 Arms

| Arm | Effective Layers | Passed (`128k`, `n=10`) | Med / Hard | Cap Hits | Total Tokens | vs Stock Tok | Wall Time | Eff. tok/s | vs Stock (`+/-`) |
| --- | :---: | :---: | :---: | :---: | ---: | :---: | ---: | ---: | :---: |
| **`stock`** (`--no-loop`) | 40 | **6/10** | 4/5 · 2/5 | 0 | 180,919 | — | 17.6m | 171.4 | baseline |
| **`loop_t2`** (`T = 2`) | 56 | **10/10** | 5/5 · 5/5 | 0 | 175,265 | **-3.1%** | 22.5m | 129.7 | **+4 / -0** |
| **`loop_t2_cd`** (`T = 2`, `ω = 0.15`) | 56 | **9/10** | 5/5 · 4/5 | 0 | 160,577 | **-11.2%** | 20.6m | 130.0 | +4 / -1 (`3783`) |
| **`loop_t3`** (`T = 3`) | 72 | **9/10** | 5/5 · 4/5 | 0 | 193,784 | +7.1% | 31.8m | 101.5 | +3 / -0 |
| **`loop_t3_cd`** (`T = 3`, `ω = 0.15`) | 72 | **10/10** | 5/5 · 5/5 | 0 | **156,553** | **-13.5%** | 25.3m | 103.1 | **+4 / -0** |
| **`loop_t3_cd03`** (`T = 3`, `ω = 0.30`) | 72 | **8/10** | 4/5 · 4/5 | 0 | 178,739 | -1.2% | 28.2m | 105.5 | +3 / -1 (`3750`) |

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

### Reading the Results

1. **Where looping helped most:** Stock missed four problems (`3764`, `3770`, `abc388_e`, and `abc394_f`), including `3770`, where it spent `114.9k` tokens and still got the wrong answer, and `abc388_e`, where it bailed out after `330` tokens with a flawed shortcut. Every looped arm solved `3764`, `3770`, and `abc394_f`.
2. **What LoopCD-Hidden (`ω = 0.15`) actually did:** LoopCD-Hidden extrapolates the hidden-state delta between the final pass and the first pass during `<think>` tokens. With a light `ω = 0.15`, the model stopped meandering: on the first six problems (`3714` through `3697`), `loop_t3_cd` went `6/6` in `26,807` tokens — roughly half the tokens of plain `T = 2` (`54,277`) or plain `T = 3` (`51,695`), and `22%` fewer than stock (`34,449`). Over the full 10 problems, `loop_t3_cd` stayed `10/10` using `156,553` tokens total (`-13.5%` vs stock) and solved `abc388_e` in `659` tokens (`5.7s`), compared to `10,890` tokens on plain `T = 2`.
3. **`ω = 0.30` is too strong on this adapter:** Turning `ω` up to `0.30` hurt both accuracy (`8/10`, dropping `3750` and `abc388_e`) and token count (`178.7k` vs `156.6k` at `ω = 0.15`). On Qwen4-35B-A3B, `ω` belongs in the `0.0–0.15` range.
4. **Wall time isn't as steep as raw tok/s suggests:** Because looped arms often converge in fewer tokens, total time to an answer stays closer to stock than per-token speed alone implies. Plain `Loop T = 2` took `22.5m` across all 10 problems vs `17.6m` for stock — and actually solved `3770` faster (`654.8s`, PASS) than stock spent failing it (`672.3s`, FAIL). Adding `ω = 0.15` to `T = 3` cut wall time from `31.8m` down to `25.3m` (`-20.5%`) while improving the score from `9/10` to `10/10`.

---

## 2. Everyday Macs (M1 Max 32 GB) & Quantization Depth Limits (M5 Max `2.25bpw`)

![Qwen4-35B-A3B Everyday Macs & 2.25bpw Convergence](assets/qwen4-35b-loop-apple-silicon.png)

### M1 Max 32 GB: `4k–16k` Throughput on `STQ-4bpw`

To check how looping feels on older hardware, we ran `sushi bench --rungs 4k,8k,16k` on a **2021 Apple M1 Max 32 GB** with `Qwen4-35B-A3B-Sushi-STQ-4bpw` (Cooler, MTP on, KV8 default, 256 code / 128 prose tokens per sample, 3 samples per rung, `0` late PSO compiles, `75s` cooldowns between arms):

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

*(Throughput in tok/s; percentages are relative to Stock at the same context rung.)*

- \* **Why `Loop 3 ω = 0.30` prefilled cold on `sushi bench`:** By design in `qwen4_sched.zig`, non-thinking `/v1/completions` requests with `cd_omega > 0` skip prefix-cache lookup and persistence so non-thinking prompts never mix with LoopCD-extrapolated thinking caches. LoopCD-Hidden itself only runs inside `<think>` blocks (`thinking_mask`), so unthrottled prose decode matches plain `Loop 3` (`30.0 / 31.9 / 26.6` vs `29.2 / 33.3 / 25.5 tok/s`).
- \*\* **16k Code dip on `Loop 3 ω = 0.30`:** Running three back-to-back cold 16k prefills (~46s each) warmed the laptop to `1186 MHz` (still Nominal), which accounts for `35.1` vs `42.5 tok/s` at `1296 MHz`.

### M5 Ultra `3bpw`: How Much Overhead Comes From the Adapter Itself?

On an **M5 Ultra** running `Qwen4-35B-A3B-Sushi-STQ-3bpw` (`4k` code, `kv8`), MTP speculative decoding works across looped passes with exact per-pass KV/GDN rollback on partial acceptance:

| Mode (`3bpw`, `4k` Code) | `--no-mtp` Decode | Step Latency (`--no-mtp`) | Extra Adapter Tax Beyond Layer Count | `+MTP` (`--mtp-head-kv-quant`) Decode |
| --- | ---: | ---: | :---: | ---: |
| **Stock (`T = 1`, 40L)** | `135.4 tok/s` | `7.39 ms/tok` | baseline | **`269.3 tok/s`** |
| **Loop `T = 2` (56L, `+40%`)** | `93.8 tok/s` | `10.66 ms/tok` | **`+0.32 ms/tok`** | **`217.2–222.1 tok/s`** |
| **Loop `T = 3` (72L, `+80%`)** | `72.2 tok/s` | `13.85 ms/tok` | **`+0.56 ms/tok`** | **`162.3–176.2 tok/s`** |

Almost all of the step-time increase is simply the `+40%` (`T = 2`) or `+80%` (`T = 3`) extra transformer layers. The mixers, LoRAs, and `delta_rms_match` math add only **`0.32 ms/tok`** at `T = 2` and **`0.56 ms/tok`** at `T = 3`.

### M5 Max 40c (`STQ-2.25bpw`): What Happens at Aggressive Quantization?

To see where quantization starts fighting recurrent depth, we ran a 5-arm stress test on **`Qwen4-35B-A3B-Sushi-STQ-2.25bpw`** (our `~13.8 GB` pack for `16 GB` Macs) using the longest problem from our set — LiveCodeBench v6 Hard **`3770`** (`128k` cap, `temp = 1.0`, `top_p = 0.95`, `seed = 42`):

| Arm (`2.25bpw`, M5 Max 40c) | Strict (`128k`) | Completion Tokens | Wall Time | Avg Decode (`0 → N` ctx) | Finish |
| --- | :---: | ---: | ---: | ---: | --- |
| `stock` (`--no-loop`) | FAIL | 128,000 | 17.2m (`1031.6s`) | `124.1 tok/s` | `length` (capped) |
| **`loop2` (`T = 2`)** | **PASS** | **99,122** | **20.4m (`1221.1s`)** | **`81.2 tok/s`** | **`stop`** |
| **`loop2 (ω = 0.15)`** | **PASS** | **105,882** | **20.9m (`1253.9s`)** | **`84.4 tok/s`** | **`stop`** |
| `loop3` (`T = 3`) | FAIL | 128,000 | 30.4m (`1826.2s`) | `70.1 tok/s` | `length` (capped) |
| `loop3 (ω = 0.15)` | FAIL | 128,000 | 32.0m (`1921.8s`) | `66.6 tok/s` | `length` (capped) |

The practical takeaway is clear:
- At **`2.25bpw`**, sending activations through the quantized core three times (`T = 3`) adds enough noise that the model loses convergence and hits the `128k` cap. At **`T = 2`** (with or without `ω = 0.15`), it stayed focused and solved `3770` cleanly in `99k–106k` tokens.
- At **`4bpw`**, both **`T = 2`** and **`T = 3 + ω = 0.15`** held together across all 10 problems, with `T = 3 + ω = 0.15` using the fewest tokens overall (`-13.5%` vs stock).

---

## 3. Why Pack Quality Matters More When Looping

![Qwen4-35B-A3B 8cat KLD Quality vs Size](assets/qwen4-35b-a3b-kld-chart.png)

In a normal forward pass, quantization error passes through each layer once. In a looped model, the same `16` core layers run back-to-back on the hidden state, so base-pack distortion compounds with depth. Keeping 8-category KLD low on Sushi's **STQ** packs (`2.25bpw` for 16 GB Macs, `3bpw` for 24 GB Macs, `4bpw` for 32 GB+ Macs) is what lets `T = 2` work cleanly even at `2.25bpw` and lets `T = 3 + LoopCD` pay off at `4bpw`.

---

## 4. Implementation Notes (Sushi Cooler)

Sushi `v1.9.2` runs `Looped-Qwen4-35B-A3B` natively in **Sushi Cooler** ([#476](https://github.com/beamivalice/sushi/pull/476)):

- **Layer layout:** Prelude layers `0..11` (stock), recurrent core layers `12..27` (`16` layers run `T` times with 4 cross-pass mixers, `s_hat = rms_match`, `delta_rms_match` residual scaling, and `*_tanh` gate keys), and coda layers `28..39` (`12` layers with coda LoRAs enabled whenever `T > 1`).
- **Parity & bypass:** Verified bit-exact against MLX (`sushi/default_t3 == mlx/default_t3`) on `Qwen4-35B-A3B-Sushi-STQ-3bpw`. Turning looping off (or passing `--loop-depth 1`) bypasses the loop path completely with `0 B` of extra slot state.
- **State, billing & rollback:** Per-pass GDN recurrent states and QSA KV/history rings are accounted for in `sushi memory-bill`, precompiled in `sushi.metallib` (`0` late pipeline compiles), and rolled back cleanly on partial MTP acceptance.
- **Prefix-cache isolation:** SSD and RAM prompt caches salt their namespace keys with the adapter SHA-256 digest, `sushi_compat` (`delta_rms_match`), pass depth `T`, and LoopCD `(ω, ref)` settings so stock and looped sessions never collide.
- **Web UI adapter management ([#479](https://github.com/beamivalice/sushi/pull/479)):** The **Models** view now detects `<model-dir>/loop/`, checks the official adapter catalog (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `DeepSeek-V4.1-Flash`) via `.sushi-loop-meta.json`, and supports atomic one-click Download and Update with rollback safety.

---

## 5. Trying It Out

All three official Qwen4-35B-A3B STQ packs on Hugging Face ship `loop/` baked in:

```bash
# Pick the pack for your Mac (16 GB: 2.25bpw · 24 GB: 3bpw · 32 GB+: 4bpw)
sushi pull qwen4-35b-a3b:4bpw
```

*(If you already have the pack locally, either click **Download** under **Looped reasoning** in the Sushi Web UI Models view, or re-run `sushi pull` — existing weight shards match by SHA-256 and only the `23.9 MB` `loop/` folder downloads.)*

### Good Default (`2.25bpw`, `3bpw`, or `4bpw`)

```bash
sushi serve --model ~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw \
  --loop --loop-depth 2
```

Best balance of speed, reliability across quantizations, and reasoning gain (`10/10` on our `4bpw` slice, `54 tok/s` code on M1 Max 32 GB, `217–222 tok/s` +MTP on M5 Ultra `3bpw`, and still converges on `2.25bpw`).

### Deeper Reasoning With Fewer Tokens (`4bpw` / BF16)

```bash
sushi serve --model ~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw \
  --loop --loop-depth 3 --loopcd-omega 0.15 --loopcd-ref first
```

Used the fewest tokens of all six arms on `4bpw` (`-13.5%` vs stock) and ran `20.5%` faster in wall time than plain `T = 3`.

---

## Credits

- **Jason Titus ([`@sliderforthewin`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B))** for training and open-sourcing `Looped-Qwen4-35B-A3B` (Open-Channel `v4`) and collaborating on LoopCD-Hidden evaluation.
- Full CLI flags, Web UI settings, and DeepSeek-V4.1 / Qwen3.8-Flash-Next looped reasoning notes live in [docs/usage-loop.md](../docs/usage-loop.md).
