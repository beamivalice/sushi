# DeepSeek-V4.1-Flash 2.7bpw on the 8-World Voxel Benchmark: Stock vs Loop `T = 3` (`LoopCD ω = 0.15`)

*2026-12-06 · Sushi `v1.9.2+` · Apple M5 Ultra 256 GB*

[Back to the README](../README.md) · [Looped Reasoning Guide](../docs/usage-loop.md) · [Qwen4-35B-A3B Loop Report](qwen4-35b-loop.md)

To test how **DeepSeek-V4.1-Flash** looped reasoning behaves on open-ended, long-horizon agentic coding tasks — not just short algorithmic problems — we ran the full [**8-World Voxel Art Benchmark**](https://github.com/ivanfioravanti/8-world-voxel-benchmark) end-to-end on a single **Apple M5 Ultra 256 GB** using **`beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw`** served by **Sushi Cooler**.

Both arms ran the exact same model pack, the exact same **Grok CLI harness** (`reasoning_effort = "high"`, `max_turns = 25`), the exact same prompts, and the exact same **4-concurrent-slot** rolling queue (`max_concurrent = 4`, DSpark MTP on, BF16 KV cache):

- **Arm 1 — Looped (`T = 3`, `LoopCD-Hidden ω = 0.15`, `ref = first`):** re-runs recurrent core layers `24..35` (`12` layers × `3` passes → `64` effective layers) using the baked [`sliderforthewin/Looped-DeepSeek-V4.1-Flash`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash) (`v41-000060`) adapter.
- **Arm 2 — Stock (`--no-loop`, `T = 1`):** standard single-pass `40`-layer DeepSeek-V4.1-Flash 2.7bpw.

*(Note: this controlled test ran **`ω = 0.15, ref = first`**, the live `model-settings.json` configuration on `DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw`, rather than `ω = 0.30`.)*

### Quick Summary

- **`8/8` first-shot clean on Loop `T = 3` (`ω = 0.15`) vs `4/8` first-shot (`6/8` visually rendered) on Stock:** Every single one of the 8 single-file Three.js voxel worlds built by `Loop T = 3, ω = 0.15` loaded in headless Chromium (Apple Metal WebGL2) with **`0` console errors, `0` page errors, and `0` repair turns**. Stock produced `4/8` first-shot clean worlds; after 1 automated retry/repair pass on failures, Stock still ended with **`6/8` visibly rendered worlds** (`04 Pirate Cove` hit the 25-turn cap before writing its render loop, and `07 Cyberpunk Alley` failed twice without writing `index.html`).
- **`2.26×` fewer output tokens and `~29%` shorter wall time despite running `1.60×` as many layers per token:** `Loop T = 3, ω = 0.15` completed all 8 worlds in **`720.4k` total output tokens** (`~128m` total wall across 4 slots) versus **`1,631.3k` output tokens** (`180m 12s` wall) for Stock. Stock spent far more turns churning, retrying, and debugging runtime errors than `Loop T = 3` spent thinking upfront.
- **Higher total rendered voxel density (`+38.8%`):** `Loop T = 3, ω = 0.15` rendered **`627,737` voxels** across 8 worlds (`31k–211k` per world) versus **`452,331` voxels** across Stock's 6 rendered worlds.
- **Bonus — Calibrated LDLQ Folded Trunk (`main`, PR #505):** Folding the 14 adapted layers' LoRAs directly into K6 (`spec1-w15`) STQ weights cuts `1`-row `--no-mtp` decode from `26.39 → 23.98 ms/tok` (`37.9 → 41.7 tok/s`, **`+10.0%`**) and DSpark `+MTP` verify latency from `54.0 → 45.1 ms/round` (**`-16.5%`**), hitting **`1.55–1.58×` Stock** (right at the `64 / 40 = 1.60×` layer-count floor).

---

## 1. Visual Comparison

### All 16 Worlds Side-by-Side (4:3 Overview — Left: `3 Loops CD ω = 0.15`, Right: `Stock`)

![DeepSeek-V4.1-Flash 2.7bpw 16-Thumbnail Side-by-Side Comparison (4:3)](assets/dsv41-voxel-16-comparison.jpg)

### Arm 1: DeepSeek-V4.1-Flash 2.7bpw · 3 Loops, `LoopCD ω = 0.15` (`8/8` First-Shot Clean)

![DeepSeek-V4.1-Flash 2.7bpw 3 Loops CD=0.15 — 8-World Voxel Contact Sheet](assets/dsv41-voxel-loop-t3-cd015.jpg)

### Arm 2: DeepSeek-V4.1-Flash 2.7bpw · Stock (`4/8` First-Shot, `6/8` Rendered)

![DeepSeek-V4.1-Flash 2.7bpw Stock — 8-World Voxel Contact Sheet](assets/dsv41-voxel-stock.jpg)

---

## 2. Experimental Protocol

To keep both arms strictly apples-to-apples, we used an identical automated 4-slot harness (`run_arm.py`) against the same local `sushi serve` instance on `127.0.0.1:12345`:

- **Hardware:** Apple M5 Ultra 256 GB (`1620 MHz` Nominal).
- **Model:** `beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw` (`trunk_quant: STQ spec1-w15 K=6`, `expert_quant: STQ pair1-w16 K=3.5`, resident `~203 GB`).
- **Server config:** `max_concurrent = 4`, `prefill_chunk = 8192`, `mtp = on` (DSpark), `kv_quant = off` (BF16), `prefix_cache = 4 GB RAM + 40 GB SSD`.
  - Arm 1 loaded with `loop = true, loop_depth = 3, loop_cd_omega = 0.15, loop_cd_ref = first` (`v41-000060`).
  - Arm 2 reloaded with `loop = false` (`--no-loop`).
- **Harness:** `/Users/beam/.grok/bin/grok` (`GROK_HOME=~/.sushi/grok`, `reasoning_effort = "high"`, `--permission-mode bypassPermissions`, `--no-memory --no-subagents --disable-web-search`, `--max-turns 25`, `--output-format json`).
- **Concurrency:** `ThreadPoolExecutor(max_workers=4)` launched worlds `01`–`04` immediately and refilled each free slot with `05`–`08` as worlds completed.
- **Automated Verification:** Immediately after each world's `grok` process exited, Playwright headless Chromium (`--use-gl=angle --use-angle=metal`, Apple M5 Ultra WebGL2) loaded `<world>/index.html` over local HTTP, waited for scene settlement, checked for `0` console errors, `0` uncaught page errors, `0` failed CDN requests, and non-blank canvas pixel variance. If verification failed, the harness automatically gave that world **1 repair/retry turn** and recorded both `first_shot_clean` and final status.
- **Note on Arm 1 timing:** On our initial launch with a `30m` per-world timeout, `03 Floating Sky Island` finished first-shot clean in `26m 06s` (`31,268` voxels, `41.2k` tokens) while `01` and `04` were mid-write at `30m`. Raising the timeout to `90m` (used for the rest of Arm 1 and all of Arm 2) and resuming `01`/`04` from their saved Grok sessions completed Arm 1 cleanly; cumulative tokens and durations for `01`/`04` include both the pre-timeout and resumed turns.

---

## 3. Quantitative Results

![Token Generation & Wall-Time Extrapolation — DeepSeek-V4.1-Flash 2.7bpw](assets/dsv41-voxel-tokens-walltime.png)

### Headline Comparison

| Metric | **3 Loops · `CD ω = 0.15`** | **Stock (`--no-loop`)** | Delta |
|---|---:|---:|---:|
| **First-Shot Clean (0 errors)** | **8 / 8 (100%)** | 4 / 8 (50%) | **+4 worlds** |
| **Final Visually Rendered Worlds** | **8 / 8 (100%)** | 6 / 8 (75%) | **+2 worlds** |
| **Total Rendered Voxels** | **627,737** | 452,331 | **+38.8%** |
| **Total Output Tokens (8 worlds)** | **720,391** | 1,631,274 | **-55.8% (`2.26×` fewer)** |
| **Total Wall Time (4 slots)** | **~128m** (`101m 54s` + `26m` initial `03`) | **180m 12s** | **~29% faster** |
| **Sum of Per-World Durations** | **418m 46s** | 655m 34s | **-36.1%** |
| **Repairs / Retries Triggered** | **0** | 4 | **-4** |

### Per-World Breakdown

| # | World | 3 Loops `CD ω = 0.15` | Stock (`--no-loop`) |
|---|---|---|---|
| `01` | **Medieval Castle** | **40,735 vox** · `73 KB` · `82.8k` tok · `58m 02s` · **1st-shot OK** | **116,936 vox** · `135 KB` · `161.0k` tok · `61m 26s` · **1st-shot OK** |
| `02` | **Mediterranean Harbor** | **85,409 vox** · `59 KB` · `104.7k` tok · `64m 59s` · **1st-shot OK** | **24,361 vox** · `144 KB` · `258.0k` tok · `94m 30s` · Repaired (`209` initial page errors) |
| `03` | **Floating Sky Island** | **31,268 vox** · `56 KB` · `41.2k` tok · `26m 06s` · **1st-shot OK** | **41,956 vox** · `128 KB` · `157.8k` tok · `58m 54s` · **1st-shot OK** |
| `04` | **Pirate Cove** | **46,478 vox** · `69 KB` · `105.4k` tok · `68m 34s` · **1st-shot OK** | **`0` vox (NO RENDER)** · `113 KB` · `166.7k` tok · `97m 45s` · Retried; hit 25-turn cap before writing `animate()` / `render()` |
| `05` | **Jungle Temple** | **49,265 vox** · `58 KB` · `108.8k` tok · `66m 37s` · **1st-shot OK** | **94,104 vox** · `119 KB` · `298.0k` tok · `109m 14s` · Full retry (`0 KB` on attempt 1) |
| `06` | **Treehouse Village** | **211,300 vox** · `68 KB` · `85.1k` tok · `48m 14s` · **1st-shot OK** | **107,979 vox** · `153 KB` · `190.3k` tok · `71m 47s` · **1st-shot OK** |
| `07` | **Cyberpunk Alley** | **52,061 vox** · `72 KB` · `90.2k` tok · `49m 17s` · **1st-shot OK** | **FAIL (`0 KB`)** · `191.1k` tok · `85m 42s` · Failed twice without writing `index.html` |
| `08` | **Alpine Village** | **111,221 vox** · `63 KB` · `102.2k` tok · `36m 55s` · **1st-shot OK** | **66,995 vox** · `150 KB` · `208.5k` tok · `76m 15s` · **1st-shot OK** |

---

## 4. What Actually Happened Inside the Traces

1. **Disciplined upfront design vs multi-turn sprawl:**
   On `Loop T = 3, ω = 0.15`, the model consistently spent one cohesive upfront design pass (typically `~25k` reasoning tokens) mapping out exact `THREE.InstancedMesh` architecture, palettes, camera presets, and animation loops, then wrote a clean, compact **`56–73 KB`** self-contained HTML file that worked on the first try.
   By contrast, Stock routinely emitted **`113–153 KB`** files across `158k–298k` output tokens — over-fragmenting writes into many partial edits, running into syntax/runtime regressions (`02 Mediterranean Harbor` threw **209 uncaught page errors** before its repair turn), or exhausting all `25` turns before finishing the file:
   - **`stock/pirate-cove/index.html`** ended abruptly after `scene.add(sloopGroup);</script></body></html>` — `113 KB` of scene geometry with **no `animate()` or `renderer.render()` call**, leaving a solid teal viewport and `VOXELS: —` in its HUD.
   - **`stock/cyberpunk-alley`** burned `190.1k` tokens on its retry (after a failed attempt 1) across 25 tool turns without ever creating `cyberpunk-alley/index.html`.
2. **Where Stock still shone:**
   When Stock *did* land cleanly on the first shot, its scenes were rich and ambitious — `01 Medieval Castle` (`116,936` voxels), `03 Floating Sky Island` (`41,956` voxels), `05 Jungle Temple` (after retry, `94,104` voxels), and `08 Alpine Village` (`66,995` voxels) are genuinely detailed, and Stock's repaired `02 Mediterranean Harbor` had arguably nicer foreground harbor framing than Loop's circular-cliff layout.
3. **Where `Loop T = 3, ω = 0.15` pulled clearly ahead:**
   - **Reliability:** `8/8` first-shot clean vs `4/8` first-shot (`6/8` rendered).
   - **Token & wall-time efficiency:** Even though `T = 3` executes `1.60×` as many transformer layers per token (`64` vs `40`), using **`2.26×` fewer tokens** made `Loop T = 3` **faster in wall-clock time** (`~128m` vs `180m`) to get 8 working worlds.
   - **Standout looped scenes:** `01 Medieval Castle` (crisp hillside keep + cherry-blossom village + fountain courtyard), `04 Pirate Cove` (full Jolly Roger galleon + cove + cliff lighthouse vs Stock's broken teal screen), `06 Treehouse Village` (`211,300` voxels — dense multi-tier enchanted canopy with glowing huts), `07 Cyberpunk Alley` (`52,061` voxels — neon kanji signs, noodle bar, steam vents, and rain-rippled puddles vs Stock's complete failure), and `08 Alpine Village` (`111,221` voxels — crisp snow peaks, frozen river, viaduct train, and warm chalets).
   *(Camera-framing note: `loop-t3-cd015/cyberpunk-alley` defaults to an elevated rooftop angle where a foreground wall partially occludes the street; its contact-sheet tile above uses its built-in `2 STREET` camera preset.)*

---

## 5. Speed Follow-Up: Calibrated LDLQ Folded Trunk (PR #505)

While the voxel benchmark above ran on `v1.9.2` with live LoRA dispatches on passes `q >= 1`, we also landed **calibrated LDLQ trunk folding** for DeepSeek-V4.1 (`main`, PR [#505](https://github.com/beamivalice/sushi/pull/505)), which merges the 14 adapted layers' LoRA deltas directly into the unquantized base trunk and re-quantizes once to K6 `spec1-w15` (`loop/folded_trunk.safetensors`, `1,625.5 MB`, `+1.24 GB` wired RAM).

Benchmarking `DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw` (`sushi bench --code-only --rungs 4k --tokens 256`, `max_concurrent = 1`, `1620 MHz` Nominal) shows the folded path already hits the **`64 / 40 = 1.60×`** layer-count hardware floor:

| Arm | Mode | Decode (median) | Step / Verify Latency | Ratio vs Stock | Decode CPU mJ/t |
|---|---|---:|---:|---:|---:|
| **Stock (`--no-loop`)** | `--no-mtp` | **65.8 tok/s** | `15.20 ms/tok` | `1.00×` | `11.76` |
| **3 Loops Live LoRA** | `--no-mtp` | **37.9 tok/s** | `26.39 ms/tok` | `1.74×` | `21.28` |
| **3 Loops Folded K6** | `--no-mtp` | **41.7 tok/s** (**`+10.0%`**) | **`23.98 ms/tok`** (`-9.1%`) | **`1.58×`** | **`17.83`** (`-16.2%`) |
| **Stock (`--no-loop`)** | `+MTP` (DSpark) | **143.0 tok/s** | `verify 29.2 ms` (`round 31.0 ms`) | `1.00×` | `3.23` |
| **3 Loops Live LoRA** | `+MTP` (DSpark) | **102.1 tok/s**\* | `verify 54.0 ms` (`round 55.4 ms`) | `1.85×` | `4.61` |
| **3 Loops Folded K6** | `+MTP` (DSpark) | **83.6 tok/s**\* | **`verify 45.1 ms`** (**`-16.5%`**, `round 46.9 ms`) | **`1.54×`** | `5.17` |

*\*On `+MTP`, folded hardware verify latency dropped `8.9 ms/round` (`54.0 → 45.1 ms`, `+19.7%` faster verify step), while headline `tok/s` on that single greedy code prompt reflected different copy-drafting counts (`15–18` copy rounds / `avg_per_round = 4.69` on Live vs `12` copy rounds / `2.88` on Folded). KLD parity of Folded K6 vs Live LoRA on `standard4` (`256` positions): `mean KLD = 0.0150`, `top-1 = 95.3%`, `cosine = 0.9953`.*

---

## 6. Reproducing This Test

```bash
# 1. Pull DeepSeek-V4.1-Flash 2.7bpw (includes baked loop/ adapter)
sushi pull deepseek-v4.1-flash:2.7bpw

# 2. Serve Arm 1 (3 Loops, LoopCD ω=0.15, ref=first, 4 concurrent slots)
sushi serve \
  --model ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw \
  --port 12345 \
  --max-concurrent 4 \
  --loop --loop-depth 3 --loopcd-omega 0.15 --loopcd-ref first

# 3. Serve Arm 2 (Stock baseline — identical flags except --no-loop)
sushi serve \
  --model ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw \
  --port 12345 \
  --max-concurrent 4 \
  --no-loop
```

Then run `sushi launch grok` (or point `GROK_HOME=~/.sushi/grok` at `http://127.0.0.1:12345/v1`) across the 8 prompts in [`ivanfioravanti/8-world-voxel-benchmark`](https://github.com/ivanfioravanti/8-world-voxel-benchmark) with 4 concurrent slots.
