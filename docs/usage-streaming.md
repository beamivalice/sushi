# Choosing a pack, and running one bigger than your Mac's memory

This page answers two questions: which pack suits your Mac, and when to stream a pack from the SSD (`--memory-budget-gb` / `--weight-budget-gb`). For launch commands see [usage](usage.md#recommended-launch); for exact memory per pack and context see [README, Memory](../README.md#memory).

## The short answer

| Your Mac | Pick | Also possible |
|---|---|---|
| 16 GB | Qwen4-35B-A3B STQ-2.25bpw (streamed) | |
| 24 GB | Qwen4-35B-A3B STQ-3bpw | Qwen4-35B-A3B STQ-2.25bpw (resident, 425k context in 20 GiB `--no-vision`) |
| 32 GB | **Qwen4-35B-A3B STQ-4bpw**, NemoChonk-Nano STQ-2bpw (streamed) | Qwen3.8 STQ-2bpw (streamed) |
| 48 GB | Qwen3.8 STQ-2bpw, **NemoChonk-Nano STQ-2.75bpw** (resident w/ wired limit, or streamed) | NemoChonk-Nano STQ-2bpw (resident stock); Qwen4-35B-A3B STQ-4bpw (1M context); Hy4 STQ-2.25bpw (streamed) |
| 64 GB | **Qwen3.8 STQ-2.75bpw**, Hy4 STQ-2.25bpw, NemoChonk-Nano (`:lossless`) | Qwen3.8 STQ-4bpw (streamed, ~half speed); DeepSeek STQ-1.75bpw / 2.7bpw (streamed, [guide](dsv41-64gb-mac.md)) |
| 96 GB | Qwen3.8 STQ-4bpw, GLM 2bpw, Hy4 STQ-4bpw, DeepSeek STQ-1.75bpw (streamed) | DeepSeek STQ-2.7bpw with `--expert-cache-bias` ([guide](dsv41-64gb-mac.md)) |
| 128 GB | Any pack: GLM 2.4bpw, Hy4 STQ-4bpw, DeepSeek STQ-1.75bpw (streamed), **NemoChonk-Flash STQ-2.4bpw** (streamed, ~39 tok/s) | NemoChonk-Flash (`:lossless`, streamed) |
| 256 GB | **DeepSeek STQ-2.7bpw** (resident), **NemoChonk-Flash** (`:lossless` or STQ-2.4bpw, resident) | DeepSeek STQ-1.75bpw (smaller, lower quality) |

A pack that fits in memory is always faster. Stream only when you want a larger pack and accept lower throughput.

## How the Qwen3.8 packs compare

All three store Qwen3.8-Flash-Next in STQ ("Sushi Trellis Quant") at different bit-rates. Lower precision is smaller and faster, and further from BF16.

| | STQ-2bpw | STQ-2.75bpw | STQ-4bpw |
|---|---:|---:|---:|
| GPU memory for weights (GiB) | 34.9 | 44.9 | 64.8 |
| KLD vs BF16 (8 categories, lower is better) | 0.0637 | 0.0250 | 0.0111 |
| Next-token top-1 agreement | · | 94.73% | 96.35% |
| Tool calling (tool-eval-bench 3.0.0, hard) | 94 / 100 | 94 / 100 | · |

## The two memory numbers

Apple Silicon shares one unified memory pool between CPU and GPU. Two numbers govern what loads:

1. **Installed memory** (`16`, `24`, `32`, `48`, `64`, `96`, `128`, `256` GB, etc.).
2. **GPU wired limit (`iogpu.wired_limit_mb`)**: how much macOS allows the GPU to hold at once. macOS caps this well below installed RAM by default.

Always raise `iogpu.wired_limit_mb` **together with both user-wire limits** (`vm.global_user_wire_limit`, `vm.user_wire_limit`) to the same size in bytes (`MB × 1,048,576`). Raising only the GPU limit lets `sushi` load, but prefill slows and large loads can stall macOS. All three reset at reboot:

```bash
sudo sysctl iogpu.wired_limit_mb=59000 vm.global_user_wire_limit=61865984000 vm.user_wire_limit=61865984000
sysctl iogpu.wired_limit_mb vm.global_user_wire_limit vm.user_wire_limit   # 0 means macOS default
```

| Installed | GPU limit (MB) | User-wire limits (bytes) |
|---|---:|---:|
| 16 GB | 12,288 | 12884901888 |
| 24 GB | 20,000 | 20971520000 |
| 32 GB | 27,000 | 28311552000 |
| 48 GB | 43,000 | 45088768000 |
| 64 GB | 59,000 (higher risks OOM kernel panic) | 61865984000 |
| 96 GB | 90,000 (93,000 for DeepSeek) | 94371840000 (97517568000) |
| 128 GB | 120,000 (125,000 for DeepSeek) | 125829120000 (131072000000) |

Everything `sushi` loads (weights + context/scratch) must fit under the GPU limit. When it does not, `sushi` refuses the load and prints the exact three-sysctl command that would fit.

## What streaming does

Qwen, GLM, DeepSeek, Hy4-Flash, Mistral 5, and Step-5 are Mixture-of-Experts models where most of the pack's size is routed experts and each token uses only a few per layer.

With `--memory-budget-gb <n[.d]>` (e.g. `46` or `45.5`, or **Memory budget (GiB)** in WebUI **Models** settings), `sushi` fits the entire load inside `n` GiB of total RAM: resident weights, speculative head, cached experts, streaming buffers, and planned serving/KV/vision overhead for all `--max-concurrent` slots. Uncached experts are read on demand from the SSD. Output is **byte-for-byte identical** to a resident load unless you enable lossy `--expert-cache-bias` or `--expert-pick-tolerance`.

- **Bigger budget = faster:** more cached experts per layer means fewer SSD misses.
- **Composable RAM & weight budgets:** `sushi` deducts planned serving/KV/vision overhead automatically and sizes the expert cache from the remainder. By default it maximizes cached experts above the 512-row prefill arena; pass `--prefill-chunk-min 2048` to trade a few expert slots for wider prefill chunks, or combine `--memory-budget-gb <M>` with `--weight-budget-gb <W>` (both `0.1..512.0` GiB in `0.1` steps, `W <= M`, e.g. `--memory-budget-gb 53 --weight-budget-gb 42`) to cap resident weights + expert cache + scratch so `M - W` (`11 GiB`) stays reserved for KV cache, prefill chunks, and concurrency. The WebUI **Models** panel exposes **Memory budget (GiB)**, **Weight budget (GiB)**, and a live stacked memory-bill bar previewing the split. Legacy whole-GiB `--ssd-budget-gb` is kept as an alias for `--weight-budget-gb` and cannot be combined with it.
- **Fast internal SSD required:** streaming is read-only and stalls on slow/external drives.
- **Vision while streaming:** off by default on Qwen and GLM (pass `--vision` to enable; ~0.6 GB on Qwen3.8 STQ-4bpw); **on by default** on DeepSeek-V4.1, Hy4-Flash, Mistral 5, and Step-5 (`--no-vision` reclaims it for expert cache).
- If a budget cannot fit, `sushi` refuses the load and reports the largest `--memory-budget-gb` (or minimum `--weight-budget-gb` when the weight cap binds) that fits under current limits and free RAM.

## Example setups

### 16 GB Mac — Qwen4-35B-A3B STQ-2.25bpw

11.85 GiB resident weights + 38.15 GiB SSD-only BF16 n-gram PLE shards (0 GiB GPU RAM), KLD `0.1759`:

```bash
sudo sysctl iogpu.wired_limit_mb=12288 vm.global_user_wire_limit=12884901888 vm.user_wire_limit=12884901888
sushi pull qwen4-35b-a3b:2.25bpw
sushi serve --model ~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-2.25bpw \
  --memory-budget-gb 10 --mtp --kv-quant 8 --mtp-head-kv-quant --qwen-gdn 16 \
  --ctx-size 32768 --max-tokens 16000 --prefix-cache-disk 20GB --temp 1
```

Use `--memory-budget-gb 9` alongside other apps, `--vision` to enable image input (~576 MiB), or `--loop --loop-depth 2` for looped reasoning ([usage-loop](usage-loop.md)).

### 128 GB Mac — NemoChonk-Flash STQ-2.4bpw

111.77 GiB on disk (`0.0635` KLD / `94.1%` top-1); auto-streams on 128 GB Macs (`39.0 tok/s` decode measured on M5 Ultra under `--memory-budget-gb 96`, v1.11.1):

```bash
sushi pull nemochonk-flash:2.4bpw
sushi serve --model ~/.sushi/models/beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw
```

### Historical v1.5.1 streaming measurements

| Mac | Pack | Legacy `--ssd-budget-gb` (weights-only) | GPU limit (MB) | Context | Decode at 4k tokens |
|---|---|---:|---:|---|---|
| 32 GB | Qwen3.8 2bpw | 18 | 27,000 | 66k | ~20 tok/s ¹ |
| 64 GB | Qwen3.8 4bpw | 48 | 59,000 | auto | 72 code / 74 prose ² |
| 96 GB | DeepSeek STQ-1.75bpw | 80 | 93,000 | 1M | 45 code / 45 prose ² |
| 128 GB | DeepSeek STQ-1.75bpw | 108 (or 96) | 125,000 | 1M | 77 code / 49 prose ² |

*¹ M1 Max. ² M5 Max, sushi 1.5.1 (M4/M5 Pro read SSD and compute slower). DeepSeek launch commands and sysctls: [usage](usage.md#deepseek-launch).*

### Resident smaller pack vs streamed larger pack (Qwen3.8 on 64 GB Mac)

Measured on M5 Max, sushi 1.5.1 (tok/s):

| | STQ-2.75bpw (resident) | 4bpw (streamed, 48 GiB) |
|---|---:|---:|
| Decode, code (4k / 32k) | 169 / 147 | 72 / 61 |
| Decode, prose (4k / 32k) | 77 / 102 | 74 / 74 |
| Prefill (4k / 32k) | 1,453 / 2,090 | 831 / 866 |

Streamed 4bpw cuts code decode and long-prompt prefill roughly in half for closer-to-BF16 answers — STQ-2.75bpw resident suits coding agents, while streamed 4bpw suits precision-first chat.

## When to stream, and when not to

**Stream when:** the pack exceeds your GPU limit, you prefer its precision over a smaller resident pack, and you have a fast internal SSD.

**Do not stream when:** a pack you are happy with fits in memory, you need zero-cost vision on Qwen/GLM (DeepSeek, Hy4-Flash, Mistral 5, and Step-5 keep vision on while streaming), or the pack lives on an external/slow drive.

Internals: [engine-expert-streaming](engine-expert-streaming.md).
