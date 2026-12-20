<!-- Written by Samuel Reed (@STRML), author of PR #128, adapted from his gist: https://gist.github.com/STRML/1bea3e2e165d99873a854513ef7db903 (2026-11-26). Measurements on an M5 Ultra constrained to the budgets named. -->

# Running DeepSeek-V4.1-Flash on 64 GB and 96 GB Macs with Sushi

Guide to serving `DeepSeek-V4.1-Flash` `STQ-2.7bpw` on 64 GB and 96 GB Apple Silicon Macs (plus a 48 GB stretch config) using **Sushi Cooler** (default), SSD expert streaming, `--expert-cache-bias`, `--ssd-prefetch`, and built-in **DSpark** speculative decoding.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [dsv41-arch](dsv41-arch.md), [dsv41-memory](dsv41-memory.md), [usage-streaming](usage-streaming.md).

## What PR #128 fixed (included in Sushi >= 1.9 / current `1.11.1`)

[PR #128](https://github.com/beamivalice/sushi/pull/128) is merged on `main` alongside Sushi Cooler defaults, D97 static arenas, and automatic `RamTier` budgeting (`src/billing/budget.zig`). Three fixes matter directly for 64 GB streaming decode:

1. **Fractional-share prefetch pacing (`PrefetchCredit.nextAffords` + enqueue reservation):** carries skipped layers' credit shares across 37 target layers (`lead = 3`) so `--ssd-prefetch` stays active during decode without burst-queuing.
2. **Pre-faulted SSD read-rate probe (`Engine.probeReadRate`):** pre-faults one layer's probe slots and measures `fill_ns` so first-touch VM page faults do not drag probe readings down from ~12 GB/s to ~3.5 GB/s.
3. **Cache-bias-aware prefetch ranking (`Engine.prefetchPenalty`):** scores all 384 experts with `cachePenaltyHost` so the prefetcher does not queue uncached experts that `--expert-cache-bias` will skip.

## Prerequisites

- **Hardware:** Apple Silicon Mac with 64 GB+ unified memory (48 GB stretch below) and **>= 420 GB free on the internal NVMe SSD** (streaming is read-only, but external USB drives bottleneck decode misses).
- **OS & SDK:** macOS 26.2+, Xcode 26 (macOS SDK >= 26.2) with the Metal Toolchain component.
- **Build tools:** `cmake` and Zig `0.17.1`+ (pinned in `build.zig.zon`).

```bash
xcodebuild -downloadComponent MetalToolchain
brew install cmake zig
zig version   # 0.17.1 or newer
```

## 1. Build Sushi from `main` (or install a release > 1.8.0)

```bash
git clone https://github.com/beamivalice/sushi.git
cd sushi
git submodule update --init lib/mlx-src lib/mlxc-src
./scripts/build-mlx.sh
zig build -Doptimize=ReleaseFast
```

Use `./scripts/build-mlx.sh` instead of Homebrew's `mlx` bottle: Homebrew builds with `MACOSX_DEPLOYMENT_TARGET=26.0`, which disables M5 NAX (`*_nax`) kernels and omits Sushi's MLX patches. `build-mlx.sh` targets `26.2` and fails loudly if NAX symbols are missing.

Verify the build:

```bash
./zig-out/bin/sushi --version
zig test src/prefetch_plan.zig
zig build lint
```

## 2. Raise macOS wired memory limits

Raise `iogpu.wired_limit_mb` together with both `vm.*_user_wire_limit` sysctls (`limit_mb * 1048576`). Raising only `iogpu.wired_limit_mb` leaves macOS's user-wire cap at default, throttling prefill. Do not exceed these ceilings; all three reset on reboot:

| Mac RAM | `iogpu.wired_limit_mb` | `vm.global_user_wire_limit` & `vm.user_wire_limit` |
| --- | ---: | ---: |
| 48 GB | `43000` | `45088768000` |
| 64 GB | `59000` | `61865984000` |
| 96 GB | `93000` | `97517568000` |

```bash
# 64 GB Mac
sudo sysctl \
  iogpu.wired_limit_mb=59000 \
  vm.global_user_wire_limit=61865984000 \
  vm.user_wire_limit=61865984000

# 96 GB Mac Studio
sudo sysctl \
  iogpu.wired_limit_mb=93000 \
  vm.global_user_wire_limit=97517568000 \
  vm.user_wire_limit=97517568000

# 48 GB Mac (stretch)
sudo sysctl \
  iogpu.wired_limit_mb=43000 \
  vm.global_user_wire_limit=45088768000 \
  vm.user_wire_limit=45088768000

sysctl iogpu.wired_limit_mb vm.global_user_wire_limit vm.user_wire_limit
```

Restart Sushi if you change these limits while it is running.

## 3. Download the `STQ-2.7bpw` pack

Pull the current `2.7bpw` pack (`src/dsv41/arch.zig` maps `deepseek-v4.1-flash:2.7bpw` to `beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw`, ~373 GB on disk; ~186 GB routed experts, ~11 GB resident trunk/DSpark/vision, ~189 GiB Engram tables kept on SSD):

```bash
./zig-out/bin/sushi pull deepseek-v4.1-flash:2.7bpw
```

Interrupted pulls resume from `.partial` checksums. Model path:

```text
~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw
```

## 4. Launch profiles

Current Sushi budgets total unified RAM via **`--memory-budget-gb <M>`** (`0.1..512.0` GiB, 1 decimal place, covering weights, expert cache, scratch, D97 static arena, KV/state, and vision) and composes with **`--weight-budget-gb <W>`** (`0.1..512.0` GiB, 1 decimal place, `W <= M`) to cap resident weights + streamed expert cache + scratch so `M - W` stays reserved for KV cache, prefill chunks, and concurrency (for example, `--memory-budget-gb 53 --weight-budget-gb 42` reserves `11 GiB`; legacy whole-GiB `--ssd-budget-gb` is an alias for `--weight-budget-gb` and cannot be combined with it). It **auto-budgets when omitted** on `48`, `64`, `96`, `128`, `192`, `256`, and `512 GB` Macs (`src/billing/budget.zig` `RamTier`: `96 GB -> 80 GiB`, `48`/`64 GB` pick the largest streamed budget that fits limits and free RAM). On default Sushi Cooler, `bills.fixStaticPrefillChunk` fixes one static prefill chunk at load (`default = 2048`, up to `--prefill-chunk-max 8192`).

### 64 GB Mac — Profile A: Balanced quality (recommended, `bias=0.6`)

Near-2.7bpw quality (`KLD 0.1188`, `91.72%` top-1 in PR #128's `1017` evaluation, beating `STQ-1.75bpw`):

```bash
./zig-out/bin/sushi serve \
  --model ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw \
  --host 127.0.0.1 --port 12345 \
  --ctx-size 65536 \
  --max-concurrent 1 \
  --expert-cache-bias 0.6 \
  --ssd-prefetch 65 \
  --mtp \
  --prefill-chunk-max 8192 \
  --prefix-cache-mem 8GB \
  --prefix-cache-disk 20GB
```

### 64 GB Mac — Profile B: Max speed within `<= 0.16` KLD (`bias=0.9`)

Higher cache hit rates and `46–82 tok/s` DSpark decode while keeping exact KLD at `0.1612`:

```bash
./zig-out/bin/sushi serve \
  --model ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw \
  --host 127.0.0.1 --port 12345 \
  --ctx-size 65536 \
  --max-concurrent 1 \
  --expert-cache-bias 0.9 \
  --ssd-prefetch 65 \
  --mtp \
  --prefill-chunk-max 8192 \
  --prefix-cache-mem 8GB \
  --prefix-cache-disk 20GB
```

### 96 GB Mac Studio (`STQ-2.7bpw`, ~120 slots/layer, 256K–1M context)

Keep `STQ-2.7bpw` on 96 GB. With ~2.5× the 64 GB expert cache (~120 slots/layer, ~31% of 384 experts) and only `890 B/token` KV state (`0.93 GB` at 1M), lower `--expert-cache-bias` to `0.3–0.4` for near-resident 2.7bpw quality (`~0.08–0.10` KLD):

```bash
./zig-out/bin/sushi serve \
  --model ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw \
  --host 127.0.0.1 --port 12345 \
  --ctx-size 262144 \
  --max-concurrent 1 \
  --expert-cache-bias 0.35 \
  --ssd-prefetch 65 \
  --mtp \
  --prefill-chunk-max 8192 \
  --prefix-cache-mem 4GB \
  --prefix-cache-disk 20GB
```

- **1M context (`--ctx-size 1000000`):** set `--prefix-cache-mem 0 --prefix-cache-disk 20GB` and omit `--memory-budget-gb` (or lower it slightly if free RAM is tight).
- **Bias dial at ~120 slots/layer:** `0.3–0.4` daily driver (`~0.08–0.10` KLD); `0.5–0.6` max speed (`~0.10–0.11` KLD); `0` bit-exact 2.7bpw.

### General tuning & 48 GB stretch

- **Text-only (`--no-vision`):** frees `0.50 GB` (vision tower) back into the expert cache.
- **Reclaiming cache on 64 GB:** set `--prefix-cache-mem 0` (keeping `--prefix-cache-disk 20GB`) and close heavy apps; if you pass an explicit `--memory-budget-gb` that exceeds free RAM, Sushi refuses to load and prints the largest budget that fits.
- **48 GB Mac stretch:** set the `43000` MB sysctl ceiling above, omit `--memory-budget-gb` for auto-budgeting, and pass `--expert-cache-bias 0.6 --ssd-prefetch 65 --no-vision --prefix-cache-mem 0` (PR #128's 48 GB test at legacy `--ssd-budget-gb 30` measured `KLD 0.1383`, `91.18%` top-1).

## 5. Verify the running server

```bash
curl -s http://127.0.0.1:12345/health
# {"status":"ok"}
```

Confirm in `~/.sushi/logs/sushi-12345.log` (or stdout with `--log-file off`) that the SSD probe matches internal NVMe bandwidth, cache warm completes, and prefetch jobs run (`jobs queued > 0`):

```text
[dsv41] expert prefetch on: 65% of 12.1 GB/s (probe k2/k4/k8 10.7/11.8/12.1 GB/s)
[expert-stream] cache warm complete: slots=47/47 per layer, layers=40, ...
[expert-stream] prefetch: 3733 jobs queued, 3428 read 3840 experts (867 skipped for lack of credit) ...
```

Web UI: `http://127.0.0.1:12345/chat`; OpenAI/Anthropic APIs: `http://127.0.0.1:12345/v1`.

## Measured results and alternatives ruled out (PR #128)

Recorded 2026-11-26 by `@STRML` on `DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw` (exact 7,498-position to-EOS KLD vs FP8 teacher, `MLX_ENABLE_TF32=0`, `--ctx-size 2048`; throughput in `ReleaseFast` on a 256 GB M5 Ultra constrained with legacy weights-only `--ssd-budget-gb 42` = 47 slots/layer, ~12 GB/s internal NVMe). Absolute tok/s is lower on Pro/Max chips with fewer GPU cores or slower SSDs; relative gains hold.

### `STQ-2.7bpw` at legacy `--ssd-budget-gb 42` with DSpark (`--mtp`)

| Setup | Exact KLD | Top-1 | `prose` | `code` | `echo` | `rename` | `32k_code` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bias=0.6`, PR #128 `pf=0` | `0.1188` | `91.72%` | `35.8` | `37.3` | `50.0` | `53.7` | `29.4` |
| `bias=0.6`, PR #128 `pf=65` | `0.1188` | `91.72%` | `35.0` | `38.8` | `50.1` | `55.6` | `28.9` |
| `bias=0.9`, pre-PR #128 `pf=65` | `0.1612` | `90.17%` | `40.4` | `48.1` | `52.0` | `82.0` | `38.9` |
| `bias=0.9`, PR #128 `pf=0` | `0.1612` | `90.17%` | `46.4` | `52.6` | `73.6` | `83.8` | `39.4` |
| **`bias=0.9`, PR #128 `pf=65`** | **`0.1612`** | **`90.17%`** | **`48.4`** | **`54.4`** | **`75.0`** | **`82.4`** | **`45.9`** |

### Ruled-out 64 GB alternatives

| Approach | Exact KLD | Verdict |
| --- | ---: | --- |
| `STQ-2.7bpw` + `bias=0.6` / `0.9` | `0.1188` / `0.1612` | **Best quality/speed Pareto frontier** at `<= 0.16` KLD |
| `STQ-1.75bpw` + `bias=0.3` (`42 GiB`) | `0.1662` | Dominated by `STQ-2.7bpw` `bias=0.9` (worse KLD and slower) |
| Hybrid hot-80 `2.7bpw` / cold-304 `1.75bpw` | `0.1543` res / `0.1929` streamed | Long-tailed MoE routing pushes streamed KLD past `0.19` |
| Hard pruning (`--drop-expert` to 48 GiB) | `1.073` | Quality collapse; soft `--expert-cache-bias` avoids permanently dropping cold experts |
| Sub-1-bit LittleBit-2 (`0.32–0.50 bpp`) | `>= 0.723` (FP32 SVD bound) | Mathematically ruled out |
| DFly2 (`MXFP4` 8.85 GB / `STQ-DFly2` 4.5 GB) | lossless (speculative) | Slower than built-in DSpark on TP1 Mac (`53.0` vs `65.6 tok/s` mean at 80 GiB, `50.9` vs `54.6` at 42 GiB) due to 2.6–2.9× higher draft latency (`7.3` vs `2.5 ms`) |

### Drafter A/B: built-in DSpark vs DFly2 (M5 Ultra, `temperature=0`, `ctx=65536`, prefix caches off)

| Runtime / Pack | Mode | RSS / slots | `prose` | `code` | `echo` | `rename` | `prose_nt` | `code_nt` | `32k_code` | Mean | `draft_ms` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sushi` `STQ-2.7bpw` (`80 GiB`, `b=0.35`, Cooler) | **DSpark** | `77.4 GB / 121` | **`62.8`** | **`69.7`** | **`76.6`** | **`71.3`** | **`52.7`** | **`69.2`** | **`56.8`** | **`65.6`** | `2.5–2.7 ms` |
| `sushi` `STQ-2.7bpw` (`80 GiB`, `b=0.35`, Cooler) | **STQ-DFly2** (`4.5 GB`) | `77.8 GB / 121` | `53.2` | `61.2` | `59.3` | `50.2` | `42.7` | `56.8` | `47.6` | `53.0` | `7.3 ms` |
| `sushi` `STQ-2.7bpw` (`80 GiB`, `b=0.35`, Cooler) | MXFP4 DFly2 (`bf16` / `q4`) | `79.9 / 79.8 GB / 114` | `44.5 / 45.8` | `56.6 / 54.0` | `53.2 / 59.0` | `67.1 / 52.2` | `40.9 / 43.0` | `49.6 / 60.5` | `42.7 / 45.2` | `50.6 / 51.4` | `9.8 / 7.6 ms` |
| `sushi` `STQ-2.7bpw` (`42 GiB`, `b=0.9`, Cooler) | **DSpark** | `40.0 GB / 48` | `47.8` | **`61.0`** | **`66.4`** | **`63.6`** | `39.1` | **`54.5`** | **`50.1`** | **`54.6`** | `2.5–2.7 ms` |
| `sushi` `STQ-2.7bpw` (`42 GiB`, `b=0.9`, Cooler) | **STQ-DFly2** (`4.5 GB`) | `40.3 GB / 48` | **`48.1`** | `49.7` | `64.9` | `57.2` | **`40.1`** | `50.0` | `46.3` | `50.9` | `7.3 ms` |

DFly2 runs 3 MoE/MLA/mHC layers plus 5 sequential hidden-correction MLPs, 5 sequential attentive-correction MLAs, and 5 sequential full-vocab `lm_head` passes (`7.3 ms` even in STQ), vs DSpark's single parallel pass + rank-256 `markov_head` (`2.5 ms`). Keep built-in DSpark on Apple Silicon unless heavily verify-bound.

## Troubleshooting

- **`build-mlx.sh` fails on Metal compiler or SDK < 26.2:** run `xcodebuild -downloadComponent MetalToolchain` and verify `xcrun --sdk macosx --show-sdk-version` >= `26.2`.
- **Refused load with `sudo sysctl` message:** run the exact three-sysctl command printed (including both `vm.*_user_wire_limit` keys), or lower `--memory-budget-gb` / `--weight-budget-gb` / `--prefix-cache-mem` / `--ctx-size`.
- **Unknown flag `--prefill-chunk`:** replaced by `--prefill-chunk-max` and `--prefill-chunk-min` (`--prefix-cache-entries` was also removed).
- **Low `probeReadRate` (`< 3 GB/s`):** confirm the pack lives on the internal NVMe SSD, not an external drive or network share.

---

*Guide by [Samuel Reed (@STRML)](https://github.com/STRML), author of [PR #128](https://github.com/beamivalice/sushi/pull/128). Original gist: [STRML/1bea3e2e...](https://gist.github.com/STRML/1bea3e2e165d99873a854513ef7db903).*
