<p align="center"><img src="docs/assets/sushi-logo.png" alt="sushi" width="256"></p>

# SUSHI

A local AI server for low-bit, very high quality Sushi quants, using custom Sushi Trellis Quant (STQ) or EXL3-Affine hybrid converter. It generates on **Sushi Cooler** (its native Metal engine; legacy MLX stays only in `1.x` and is cut in Sushi `2.0`). It is a detached fork of [ddalcu's mlx-serve](https://github.com/ddalcu/mlx-serve). Sushi runs stand-alone and also as a guest engine inside mlx-serve; Apple Silicon M1+ and macOS 26.2 or later are required.

## Model support list

Usage see [recommended launch commands and coding agent usage](docs/usage.md).
Which pack suits your Mac, and running a bigger one from the SSD: [Choosing a pack and streaming](docs/usage-streaming.md).
Multi-pass looped reasoning and `LoopCD-Hidden` on DeepSeek-V4.1 & Qwen4/Qwen3.8 STQ packs (Cooler-only): [Looped reasoning guide](docs/usage-loop.md).

* [NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2bpw](https://huggingface.co/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2bpw) (Mistral 5 Nano, 26.99 GiB on disk, 32 GB+ Macs — resident on 48 GB / 36 GB `--no-vision`, streamed on 32 GB, text and image input, `sushi pull nemochonk-nano:2bpw`)
* [NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2.75bpw](https://huggingface.co/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2.75bpw) (Mistral 5 Nano, 34.73 GiB on disk, recommended for 48 GB Macs — 100% resident with wired-limit tweak or streamed stock, Eigen-SWA E2E tuned KLD 0.0302 / 93.60% top-1, text and image input, `sushi pull nemochonk-nano:2.75bpw`)
* [NemoChonk-Nano-95B-A7B-Preview-Sushi](https://huggingface.co/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi) (Mistral 5 Nano, 49.05 GiB on disk, recommended for 64 GB+ Macs, text and image input, `sushi pull nemochonk-nano`)
* [NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw](https://huggingface.co/beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw) (Mistral 5 Flash, 111.77 GiB on disk, 128 GB+ Macs with SSD expert streaming, resident on 192/256 GB, E2E KL-tuned KLD 0.0635 / 94.1% top-1, text and image input, `sushi pull nemochonk-flash:2.4bpw`)
* [NemoChonk-Flash-422B-A24B-Preview-Sushi](https://huggingface.co/beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi) (Mistral 5 Flash, 179.77 GiB on disk, 128 GB with SSD expert streaming, recommended for 256 GB+ Macs, text and image input, `sushi pull nemochonk-flash`)
* [DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw) (Robust Fisher + E2E + weight-space calibrated, recommended for 64 GB+ Macs with experts [streamed](docs/dsv41-64gb-mac.md) or resident on 192 GB+, 8-category to-EOS KLD 0.1849 / 87.64% top-1, text and image input; generates on Sushi Cooler across all Apple Silicon GPUs, `sushi pull deepseek-v4.1-flash`)
* [DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw) (requires 64 GB+ [streamed](docs/dsv41-64gb-mac.md) with `--expert-cache-bias`, recommended for 256 GB+ Macs with every expert resident, 8-category to-EOS KLD 0.0478 / 94.22% top-1, text and image input; generates on Sushi Cooler, `sushi pull deepseek-v4.1-flash:2.7bpw`)
* [Hy4-Flash-Sushi-STQ-4bpw](https://huggingface.co/beamster/Hy4-Flash-Sushi-STQ-4bpw) (requires 96 GB+ and sushi 1.8.0 or later, up to a 1M context on 128 GB, KLD 0.0194, text and image input; Cooler-only, `sushi pull hy4-flash`)
* [Hy4-Flash-Sushi-STQ-2.25bpw](https://huggingface.co/beamster/Hy4-Flash-Sushi-STQ-2.25bpw) (requires 64 GB+ and sushi 1.8.1 or later, resident on a 64 GB Mac with about 46 GB free, [streamed](#streaming) otherwise and on 48 GB, KLD 0.1022, text and image input; Cooler-only, `sushi pull hy4-flash:2.25bpw`)
* [Qwen3.8-Flash-Next-Sushi-STQ-2bpw](https://huggingface.co/beamster/Qwen3.8-Flash-Next-Sushi-STQ-2bpw) (requires 48 GB+, or 32 GB [streamed](#streaming), and sushi 1.9.0-dev3 or later; generates on Sushi Cooler, KLD 0.0637, `sushi pull qwen3.8-flash-next:2bpw`)
* [Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw](https://huggingface.co/beamster/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw) (pack revision 2.0, requires 64 GB+ and sushi 1.5.1 or later; generates on Sushi Cooler by default, `--qwen-mlx-engine` legacy MLX opt-out in `1.x`, `sushi pull qwen3.8-flash-next`)
* [Qwen3.8-Flash-Next-Sushi-STQ-4bpw](https://huggingface.co/beamster/Qwen3.8-Flash-Next-Sushi-STQ-4bpw) (requires 96 GB+, or 64 GB [streamed](#streaming), and sushi 1.7.0 or later; generates on Sushi Cooler, KLD 0.0111, `sushi pull qwen3.8-flash-next:4bpw`)
* [Qwen4-35B-A3B-Sushi-STQ-2.25bpw](https://huggingface.co/beamster/Qwen4-35B-A3B-Sushi-STQ-2.25bpw) (requires 24 GB+ resident, or 16 GB [streamed](#streaming), text and image input; generates on Sushi Cooler, KLD 0.1759, `sushi pull qwen4-35b-a3b:2.25bpw`)
* [Qwen4-35B-A3B-Sushi-STQ-3bpw](https://huggingface.co/beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw) (requires 24 GB+, text and image input; generates on Sushi Cooler, KLD 0.0998, `sushi pull qwen4-35b-a3b:3bpw`)
* [Qwen4-35B-A3B-Sushi-STQ-4bpw](https://huggingface.co/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw) (requires 32 GB+, text and image input; generates on Sushi Cooler, KLD 0.0499, `sushi pull qwen4-35b-a3b`)
* [GLM-5.3-Flash-Sushi-2bpw](https://huggingface.co/beamster/GLM-5.3-Flash-Sushi-2bpw) (requires 96 GB+, text, image and video input)
* [GLM-5.3-Flash-Sushi-2.4bpw](https://huggingface.co/beamster/GLM-5.3-Flash-Sushi-2.4bpw) (requires 128 GB, text, image and video input)

**Experimental (no published pack yet):** Step-5 (`step5_vl`) is registered in the runtime, encoder, and KLD harness (Cooler-only, DSA sparse attention, MTP-3, vision) and verified on tiny fixtures; a full-scale STQ pack is pending ([step5-arch](docs/step5-arch.md)).

**Unsupported:** MiMo-V2.6-Flash (`mimo_v2`) is no longer listed or recommended; existing packs on disk still load,
but from 1.5.1 releases do not test, benchmark or tune it. 1.5.0 is the last release that supports it.

## Quality

<p align="center"><img src="docs/assets/dsv41-1.75bpw-kld-v1-to-v2.svg" alt="DeepSeek-V4.1-Flash KLD by category, pack revision 1.0 to 2.0, against oQ2.5e" width="100%"></p>

<p align="center"><img src="docs/assets/kld-chart.png" alt="KLD vs size" width="100%"></p>

* NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2.75bpw (Eigen-SWA E2E KL-tuned) scores KLD 0.0302 (top-1 agreement 93.60%); NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2bpw scores 0.0799 (90.04%)
* NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw (E2E KL-tuned) scores KLD 0.0635 (top-1 agreement 94.1%)
* DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw (Robust Fisher + E2E + weight-space calibrated) scores to-first-EOS KLD 0.1849 (top-1 agreement 87.64%) on the eight-category Cooler reading; DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw scores 0.0478 (94.22%) on Cooler
* Qwen3.8-Flash-Next-Sushi-STQ-4bpw scores KLD 0.0111 (top-1 agreement 96.35%), Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw rev 2.0 scores 0.0250 (94.73%), and Qwen3.8-Flash-Next-Sushi-STQ-2bpw scores 0.0637
* Qwen4-35B-A3B-Sushi-STQ-4bpw scores KLD 0.0499 (top-1 agreement 93.68%), Qwen4-35B-A3B-Sushi-STQ-3bpw scores 0.0998 (90.78%), and Qwen4-35B-A3B-Sushi-STQ-2.25bpw scores 0.1759 (88.06%)
* GLM-5.3-Flash-Sushi-2.4bpw scores KLD 0.0742 (top-1 agreement 90.33%)
* GLM-5.3-Flash-Sushi-2bpw scores KLD 0.1037 (top-1 agreement 88.18%)
* Hy4-Flash-Sushi-STQ-4bpw scores KLD 0.0194 (top-1 agreement 96.30%) on the eight-category reading, and
  Hy4-Flash-Sushi-STQ-2.25bpw 0.1022 (91.72%); per category: [quality-kld](docs/quality-kld.md#hy4-eight-category)

## Install

```bash
brew install beamivalice/tap/sushi
```

Update with `brew upgrade sushi`.

`sushibar` puts the server in the menu bar: the generation speed in tok/s as its title, and a menu with a live status card, Start/Stop and Load/Unload buttons (Start brings the server up empty; Load brings back the last model), a port switcher, its pages, and Log, Update and Quit buttons (Log follows the server log live; hold ⌥ for Quit & Stop).

* The server listens on `127.0.0.1:12345` (Settings has a Default port).
* Supports speculative decoding: MTP for Qwen, MiMo and Mistral 5, DFlash2 for GLM, DSpark for DeepSeek, DFly2 for Hy4-Flash, and MTP-3 for Step-5 (experimental).
* `return_progress: true` streams llama.cpp's `prompt_progress` (total, cache, processed, time_ms) on chat completions and completions while the prefill runs.
* 8-bit KV cache is on by default.

## Memory

GPU memory in GiB to serve one prompt that fills the whole context (8-bit KV, MTP on with `--mtp-head-kv-quant`; GLM
with its DFlash2 assistant and vision tower). The prompt cache and the n-gram table stay on the SSD and are not counted.
The Qwen rows are at the default f32 GatedDeltaNet state; `--qwen-gdn 16` (bf16) takes about 0.2 GiB off each Qwen cell.

| pack | weights only | 128k | 256k | 512k | 1M |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next-Sushi-STQ-2bpw | 34.9 | 40.0 | 42.9 | 47.9 | 58.1 |
| Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw | 44.9 | 50.0 | 52.8 | 57.9 | 68.1 |
| Qwen3.8-Flash-Next-Sushi-STQ-4bpw | 64.8 | 69.9 | 72.8 | 77.8 | 88.0 |
| Qwen4-35B-A3B-Sushi-STQ-2.25bpw | 11.9 | · | · | · | 30.7 |
| Qwen4-35B-A3B-Sushi-STQ-3bpw | 14.7 | · | · | · | 32.1 |
| Qwen4-35B-A3B-Sushi-STQ-4bpw | 18.4 | · | · | · | 38.2 |
| GLM-5.3-Flash-Sushi-2bpw | 78.3 | 82.6 | 83.8 | 86.0 | 90.5 |
| GLM-5.3-Flash-Sushi-2.4bpw | 89.8 | 94.1 | 95.2 | 97.5 | 102.0 |
| DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw ‡ | ~120 GiB (resident on 192 GB+; streamed on 64–128 GB) | · | · | · | +0.93 GB state |
| DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw ‡ | ~183.5 GiB (resident on 256 GB+; streamed below 256 GB) | · | · | · | +0.93 GB state |
| Hy4-Flash-Sushi-STQ-2.25bpw § | ~44.5 GiB (`--no-vision --no-mtp`, ~46.2 GB free) | · | · | · | +9.4 GiB (10.1 GB) state |
| Hy4-Flash-Sushi-STQ-4bpw § | ~81 GB (~74.68 GB experts) | · | · | · | +9.4 GiB (10.1 GB) state |

A context fits when its number is below the GPU limit you set with `sudo sysctl iogpu.wired_limit_mb=<N>
vm.global_user_wire_limit=<N × 1048576> vm.user_wire_limit=<N × 1048576>` (all three, always: [why](docs/usage-streaming.md#the-two-memory-numbers)). Max context is
the largest multiple of 8192 tokens that fits, at 8-bit / 4-bit KV, with 256 MiB spare and capped at 1M (GLM has no
4-bit KV):

| pack | 48 GB † (43,000 MB) | 64 GB † (59,000 MB) | 96 GB (90,000 MB) | 128 GB (120,000 MB) |
|---|---|---|---|---|
| Qwen3.8-Flash-Next-Sushi-STQ-2bpw | 200k / 400k | 1M / 1M | 1M / 1M | 1M / 1M |
| Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw | — | 488k / 824k | 1M / 1M | 1M / 1M |
| Qwen3.8-Flash-Next-Sushi-STQ-4bpw | — | — | 1M / 1M | 1M / 1M |
| Qwen4-35B-A3B-Sushi-STQ-2.25bpw | 1M / 1M | 1M / 1M | 1M / 1M | 1M / 1M |
| Qwen4-35B-A3B-Sushi-STQ-3bpw | 1M / 1M | 1M / 1M | 1M / 1M | 1M / 1M |
| Qwen4-35B-A3B-Sushi-STQ-4bpw | 1M / 1M | 1M / 1M | 1M / 1M | 1M / 1M |
| GLM-5.3-Flash-Sushi-2bpw | — | — | 696k / — | 1M / — |
| GLM-5.3-Flash-Sushi-2.4bpw | — | — | — | 1M / — |
| DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw ‡ | — | 64k+ (streamed) / — | 1M (streamed) / — | 1M (streamed) / — |
| DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw ‡ | — | 64k+ (streamed) / — | 256k–1M (streamed) / — | 1M (streamed) / — |
| Hy4-Flash-Sushi-STQ-2.25bpw § | 200k / — | 500k / — | · | · |
| Hy4-Flash-Sushi-STQ-4bpw § | — | — | 500k / — | 1M / — |

† At `--qwen-gdn 16` (bf16 GatedDeltaNet state), which the 16 and 24 GB Qwen4-35B-A3B and 32, 48 and 64 GB Qwen3.8 launch lines use. The f32 default gives
less: 192k / 288k at 48 GB, and 480k / 800k (Sushi-STQ-2.75bpw) at 64 GB. On smaller Macs, `Qwen4-35B-A3B-Sushi-STQ-2.25bpw` (11.85 GiB resident weights; 13.08 GiB model bill at a 512-row chunk) streams on 16 GB Macs (`--memory-budget-gb 10`) and fits resident on 24 GB (up to 425k context in 20 GiB without vision), `Qwen4-35B-A3B-Sushi-STQ-3bpw` fits up to 49.5k tokens in an 18 GiB budget on 24 GB (468k in 24 GiB on 32 GB), and `Qwen4-35B-A3B-Sushi-STQ-4bpw` runs 128k+ on 32 GB.

‡ DeepSeek-V4.1-Flash streams its routed experts from the SSD on 64, 96 and 128 GB Macs (`2.7bpw` loads resident on 256 GB Macs at up to 1M context). `1.75bpw` runs 1M by default on a 128 GB Mac (108 GiB weights-only default; pass `--memory-budget-gb <n[.d]>` for total RAM, optionally paired with `--weight-budget-gb <n[.d]>` to cap weights + expert cache, or legacy alias `--ssd-budget-gb 108`) with `sudo sysctl iogpu.wired_limit_mb=125000 vm.global_user_wire_limit=131072000000 vm.user_wire_limit=131072000000` and on a 96 GB Mac (80 GiB weights-only default) with `sudo sysctl iogpu.wired_limit_mb=93000 vm.global_user_wire_limit=97517568000 vm.user_wire_limit=97517568000` ([usage](docs/usage.md#deepseek-launch)). Always raise the two user-wire limits with the GPU limit: without them the system slows down and can become unresponsive.

On 64 GB and 96 GB Macs, DeepSeek-V4.1-Flash STQ 2.7bpw streams with `--expert-cache-bias`: see [Running DeepSeek-V4.1-Flash on 64 GB and 96 GB Macs](docs/dsv41-64gb-mac.md), a guide by [Samuel Reed (@STRML)](https://github.com/STRML), who also contributed the DeepSeek prefetch fixes in [PR #128](https://github.com/beamivalice/sushi/pull/128).

§ Hy4-Flash's cells are its recommended launches ([usage](docs/usage.md)), at 8-bit KV, not a computed maximum; · is not
measured. On a 64 GB Mac the 2.25bpw pack loads resident with no budget flag when about 46 GB is free and otherwise
streams its experts at the largest budget that fits (41 GB on an idle Mac with 45 GB free); on a 48 GB Mac it streams
within 34 GB.
Its Engram tables stay on the SSD.

## Streaming

A pack bigger than your Mac's GPU memory can still run: `--memory-budget-gb N[.d]` keeps total RAM (resident weights,
expert cache, streaming scratch, and planned serving/KV overhead) within `N` GiB and reads the rest from the SSD as it
runs, with the same answers and lower speed. Pair it with `--weight-budget-gb W[.d]` (`W <= N`) to cap weights + expert
cache separately and reserve `N - W` GiB for KV and prefill chunks (the older `--ssd-budget-gb` flag stays as a
backwards-compatible alias for `--weight-budget-gb`). Which pack to pick for your Mac, what the GPU limit is, how to
size the budget and when streaming is worth it, with measured examples: [Choosing a pack and streaming](docs/usage-streaming.md).

### Running on a 16 GB Mac (streaming Qwen4-35B-A3B 2.25bpw)

`Qwen4-35B-A3B-Sushi-STQ-2.25bpw` (11.85 GiB GPU resident weights, 50.29 GiB on disk, KLD 0.1759) is the recommended pack on a 16 GB Mac:

```bash
# 1. Raise GPU and user-wire limits to 12 GiB (resets on reboot)
sudo sysctl iogpu.wired_limit_mb=12288 vm.global_user_wire_limit=12884901888 vm.user_wire_limit=12884901888

# 2. Download the pack
sushi pull qwen4-35b-a3b:2.25bpw

# 3. Serve streamed within a 10 GiB total RAM budget
sushi serve --model ~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-2.25bpw \
  --memory-budget-gb 10 --mtp --kv-quant 8 --mtp-head-kv-quant --qwen-gdn 16 \
  --ctx-size 32768 --max-tokens 16000 --prefix-cache-disk 20GB --temp 1
```

* The pack's 38.15 GiB BF16 n-gram PLE table stays on SSD (`0 GiB` GPU RAM); only the 11.85 GiB weights are streamed/cached in memory.
* Image input is off by default while streaming (already saving ~576 MiB for extra expert cache/context; pass `--vision` to enable it at ~576 MiB cost). On a 24 GB Mac the pack runs fully resident (where vision defaults on; pass `--no-vision` to free ~576 MiB, fitting up to 425k context in 20 GiB).
* Use `--memory-budget-gb 9` if you keep browsers or other apps open alongside the server.
* Add `--loop --loop-depth 2` to enable looped reasoning ([guide](docs/usage-loop.md)).

## Serve on your network

```bash
export SUSHI_KEY=<pick a secret>
sushi serve --model <pack> --host 0.0.0.0 --api-key-env SUSHI_KEY
```

Other computers then reach `http://<your-mac-ip>:12345/v1` (`ipconfig getifaddr en0` prints the IP) and send the key
as `Authorization: Bearer <key>`. If `SUSHI_KEY` is unset or empty, the server runs with no key.

## Quantize any tensor to STQ

Use the standalone zero-MLX `bento` converter binary (shipped beside `sushi` and `sushibar`) to quantize any `.safetensors` file or sharded directory to STQ on Apple Silicon Metal (defaults to `SPEC1` K4 w16, 16 KiB page-aligned `pair_major` `.trellis_pm`, with automatic 128-padding and PyTorch `[out, in]` orientation):

```bash
# Quantize (SPEC1 K4, or --codebook pair1 --k 2 for 2 bpw)
bento quant --in weights.safetensors --out weights.stq.safetensors

# Verify per-tensor NMSE and compression ratio
bento verify --in weights.safetensors --stq weights.stq.safetensors

# Reconstruct back to BF16 / F16 / F32
bento dequant --in weights.stq.safetensors --out recon.bf16.safetensors
```

Full guide (sharded directories, `--hessians` calibrated LDLQ, glob filters, `pair_major` vs `pack`, and metadata schema): [Quantizing any tensor to STQ](docs/usage-stq.md).

## Benchmarks

### Sushi bench (Speed)

| Sushi 🍣 1.4.0 | M5 Max 128 GB | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen 3.8 Flash-Next-STQ-2.75bpw** | Prefill | 1,122 | 1,993 | 2,049 | 1,976 | 1,906 | 1,877 |
| | Decode | 168.6 | 151.1 | 146.1 | 146.8 | 151.0 | 138.2 |
| **Qwen 3.8 Flash-Next-4bpw** | Prefill | 2,079 | 2,379 | 2,326 | 2,231 | 2,147 | 2,120 |
| | Decode | 146.2 | 150.1 | 136.2 | 149.8 | 153.5 | 122.0 |
| **GLM 5.3 Flash-2.4bpw** | Prefill | 928 | 775 | 814 | 805 | 688 | 573 |
| | Decode | 71.5 | 69.4 | 67.3 | 65.8 | 71.8 | 63.8 |
| **DeepSeek 4.1 Flash-STQ-1.75bpw** (`--ssd-budget-gb 108`) | Prefill | 707 | 1,024 | 998 | 993 | 950 | 829 |
| | Decode | 76.6 | 84.2 | 76.2 | 85.3 | 78.1 | 63.7 |

| Sushi 🍣 1.11.0 | M5 Ultra (80c) 256 GB | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.8-Flash-Next-Sushi-STQ-4bpw** (MTP) | Prefill | 5,532 | 4,995 | 5,065 | 5,078 | 4,959 | 4,183 |
| | Decode | 334.9 | 296.3 | 240.5 | 284.0 | 288.3 | 251.4 |
| **DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw** (DSpark) | Prefill | 4,523 | 4,781 | 5,739 | 5,559 | 5,760 | 5,477 |
| | Decode | 235.3 | 223.8 | 153.1 | 228.3 | 158.3 | 121.8 |
| **NemoChonk-Nano-95B-A7B-Preview-Sushi** (MTP) | Prefill | 4,507 | 4,167 | 4,253 | 4,151 | 3,848 | 3,364 |
| | Decode | 300.7 | 394.9 | 358.1 | 243.9 | 342.1 | 325.5 |
| **NemoChonk-Flash-422B-A24B-Preview-Sushi** (MTP) | Prefill | 1,535 | 1,434 | 1,472 | 1,435 | 1,351 | 1,206 |
| | Decode | 143.1 | 140.7 | 153.4 | 120.9 | 140.1 | 139.8 |
| **Hy4-Flash-Sushi-STQ-4bpw** (v1.10.0, DFly2) | Prefill | 2,208 | 2,165 | 2,200 | 2,186 | 2,091 | 1,939 |
| | Decode | 162.2 | 158.8 | 134.9 | 116.5 | 129.3 | 82.5 |

Code arm, shipping defaults (8-bit KV, speculative decoding on).
Release ladders: [v1.11.0](docs/bench/v1.11.0/summary.md), [v1.10.0](docs/bench/v1.10.0/summary.md), [v1.8.0](docs/bench/v1.8.0/summary.md), and [benchmarks.md](benchmarks.md).

### Tool-eval-bench 3.0 (Agentic)

| Pack                 | Thinking | Score  | Points  | Rating | Max weights in RAM |
| -------------------- | -------- | ------ | ------- | ------ | ------------------ |
| Qwen STQ 2.75bpw     | medium   | **94** | 182/194 | 5★     | 48 GB              |
| DeepSeek STQ 1.75bpw | high     | **92** | 178/194 | 5★     | 129 GB (108 stream)|
| Qwen 4bpw            | medium   | **90** | 174/194 | 5★     | 68 GB              |
| GLM 2.4bpw           | high     | **90** | 175/194 | 5★     | 98 GB              |
| MiMo 2.3bpw          | on       | **89** | 172/194 | 4★     | 103 GB             |
| Qwen 2bpw            | medium   | **88** | 170/194 | 3★     | 38 GB              |

## License

MIT, for sushi and the mlx-serve code it forks ([LICENSE](LICENSE)); ported kernels and vendored code are listed in
[NOTICE](NOTICE). The Qwen packs follow the Qwen Community License, the Hy4-Flash packs Tencent's Hy license, the
MiMo pack Xiaomi's MIT license, and Step-5 checkpoints/derived packs the StepFun Model License 1.0 (an Apache-2.0-style
model license with attribution and commercial-license conditions), stated on each Hugging Face page.
