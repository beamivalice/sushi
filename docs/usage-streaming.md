# Choosing a pack, and running one bigger than your Mac's memory

This page answers two questions: which pack suits your Mac, and when to stream a pack from the SSD
(`--memory-budget-gb`). For launch commands see [usage](usage.md#recommended-launch); for the exact memory each pack needs
at each context see [README, Memory](../README.md#memory).

## The short answer

| Your Mac | Pick | Also possible |
|---|---|---|
| 16 GB | Qwen4-35B-A3B Sushi-STQ-2.25bpw, streamed | |
| 24 GB | Qwen4-35B-A3B Sushi-STQ-3bpw | Qwen4-35B-A3B Sushi-STQ-2.25bpw (resident, 425k context in 20 GiB without vision) |
| 32 GB | **Qwen4-35B-A3B Sushi-STQ-4bpw** | Qwen3.8 Sushi-STQ-2bpw, streamed |
| 48 GB | Qwen Sushi-STQ-2bpw | Qwen4-35B-A3B Sushi-STQ-4bpw (1M context); Hy4 Sushi-STQ-2.25bpw, streamed |
| 64 GB | **Qwen Sushi-STQ-2.75bpw**, Hy4 Sushi-STQ-2.25bpw | Qwen Sushi-STQ-4bpw, streamed: closer to the original model, about half the speed; DeepSeek Sushi-STQ-2.7bpw, streamed ([guide](dsv41-64gb-mac.md)) |
| 96 GB | Qwen Sushi-STQ-4bpw, GLM Sushi-2bpw, Hy4 Sushi-STQ-4bpw, DeepSeek (streamed) | DeepSeek Sushi-STQ-2.7bpw with `--expert-cache-bias` ([guide](dsv41-64gb-mac.md)) |
| 128 GB | any pack; Hy4 Sushi-STQ-4bpw, GLM Sushi-2.4bpw, and DeepSeek are the largest | |
| 256 GB | **DeepSeek Sushi-STQ-2.7bpw**, every expert resident | DeepSeek Sushi-STQ-1.75bpw: smaller, lower quality |

A pack that fits in memory is always the faster choice. Stream only when you want a pack that does not fit and you
accept that it runs slower.

## How the Qwen packs compare

All three are the same model, Qwen3.8-Flash-Next, stored at different STQ precision. Lower precision means smaller and
faster, and further from the original.

| | Sushi-STQ-2bpw | Sushi-STQ-2.75bpw | Sushi-STQ-4bpw |
|---|---:|---:|---:|
| GPU memory for the weights (GiB) | 34.9 | 44.9 | 64.8 |
| Distance from the original model (KLD, lower is better) | 0.0637 | 0.0250 | 0.0111 |
| Next token agrees with the original | · | 94.73% | 96.35% |
| Tool calling (tool-eval-bench 3.0.0, hard mode) | 94 / 100 | 94 / 100 | · |

- KLD is measured the same way for all three (eight prompt categories, against the original BF16 weights), so this row
  compares them directly. Older model cards used different readings; this table supersedes them.
- STQ ("Sushi Trellis Quant") stores weights with a codebook rather than plain rounding. All three published Qwen3.8
  packs now use STQ (replacing the older EXL3-affine `2bpw` / `4bpw` packs).

## The two memory numbers

A Mac with Apple silicon shares one pool of memory between the CPU and the GPU. Two numbers matter:

1. **Installed memory**: what the Mac has (16, 24, 32, 48, 64 GB and so on).
2. **GPU limit**: how much of that macOS lets the GPU hold at once. A model runs on the GPU, so this is the number that
   decides what fits. macOS keeps it well below the installed memory by default.

   Raise it **together with the two user-wire limits, always**. macOS also caps how much memory one program may lock in
   place (`vm.global_user_wire_limit`, `vm.user_wire_limit`), and that cap stays at its lower default when you raise
   only the GPU limit: sushi then loads, but prompt reading slows down and a large load can make the Mac unresponsive.
   Set all three to the same amount: the GPU limit in MB and the other two in bytes (the MB times 1,048,576):

   ```bash
   sudo sysctl iogpu.wired_limit_mb=59000 vm.global_user_wire_limit=61865984000 vm.user_wire_limit=61865984000
   sysctl iogpu.wired_limit_mb vm.global_user_wire_limit vm.user_wire_limit   # shows them; 0 means the default
   ```

   All three reset at reboot. Leave room for macOS and your other apps. The values sushi's docs assume:

   | Installed | GPU limit (MB) | user-wire limits (bytes) |
   |---|---:|---:|
   | 16 GB | 12,288 | 12884901888 |
   | 24 GB | 20,000 | 20971520000 |
   | 32 GB | 27,000 | 28311552000 |
   | 48 GB | 43,000 | 45088768000 |
   | 64 GB | 59,000 (higher risks a kernel panic when macOS runs out of memory) | 61865984000 |
   | 96 GB | 90,000 (93,000 for DeepSeek) | 94371840000 (97517568000) |
   | 128 GB | 120,000 (125,000 for DeepSeek) | 125829120000 (131072000000) |

Everything sushi loads (the weights, plus the memory the conversation's context takes) must fit under the GPU limit.
When it does not, sushi refuses to load and prints the `sudo sysctl` command, all three limits, that would fit.

## What streaming does

The Qwen, GLM, DeepSeek and Hy4-Flash models are mixture-of-experts models: each layer holds hundreds of "experts", and each
token uses only a few of them. Most of a pack's size is experts.

With `--memory-budget-gb N[.d]` (e.g. `46` or `45.5`), sushi keeps the entire model load within N GiB of total RAM:
resident weights, the speculative-decoding head, as many experts as fit in cache, streaming buffers, and the planned
context/serving overhead all fit inside that total budget. When a token needs an expert that is not cached, sushi reads
it from the SSD. The answers are byte-for-byte the same as with the whole pack in memory; only the speed changes.

- **A bigger budget is faster**: more experts stay cached, so fewer SSD reads.
- **Total RAM budget**: if you have 46 GiB free RAM, `--memory-budget-gb 46` (or `45.5`) works directly — sushi deducts
  the planned serving/KV/vision overhead for all `--max-concurrent` request slots automatically and sizes the expert
  cache from what remains. By default it maximizes cached experts above the minimum 512-row prefill arena; pass
  `--prefill-chunk-min 2048` to trade a few cached expert slots for wider prefill chunks. (The older weights-only
  `--ssd-budget-gb` flag is deprecated and will be removed in Sushi 2.0.)
- **A fast internal SSD matters.** Every cache miss is an SSD read; an external drive is slower.
- **On Qwen and GLM, image input is off while streaming** (it would take room from the expert cache). Add `--vision` to
  keep it: on Qwen Sushi-STQ-4bpw it costs 0.6 GB of the budget. DeepSeek and Hy4-Flash keep it on.
- Streaming only reads from the SSD; it does not write to it.

When a budget does not fit, sushi refuses the load and names the largest `--memory-budget-gb` that loads with the GPU
limit and the free RAM it read; quitting other apps can raise it.

Set the budget with `--memory-budget-gb N[.d]` on the command line, or per model on the web page: Models tab, pick the
model, and set "Memory budget (GiB)" in its Settings. It applies at the next load.

## Example setups

### Streaming on a 16 GB Mac

`Qwen4-35B-A3B-Sushi-STQ-2.25bpw` (11.85 GiB resident weights, 38.15 GiB SSD-only BF16 n-gram PLE shards at 0 GiB GPU RAM, KLD 0.1759) runs streamed on a 16 GB Mac:

```bash
sudo sysctl iogpu.wired_limit_mb=12288 vm.global_user_wire_limit=12884901888 vm.user_wire_limit=12884901888
sushi pull qwen4-35b-a3b:2.25bpw
sushi serve --model ~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-2.25bpw \
  --memory-budget-gb 10 --mtp --kv-quant 8 --mtp-head-kv-quant --qwen-gdn 16 \
  --ctx-size 32768 --max-tokens 16000 --prefix-cache-disk 20GB --temp 1
```

Image input is off by default while streaming (already saving ~576 MiB for extra expert cache/context; pass `--vision` to enable it at ~576 MiB cost). Use `--memory-budget-gb 9` if running other apps, or add `--loop --loop-depth 2` for looped reasoning ([guide](usage-loop.md)). On a 24 GB Mac this pack runs fully resident (pass `--no-vision` there to free ~576 MiB, fitting up to 425k context in 20 GiB).

### Historical 1.5.1 measurements

| Mac | Pack | Legacy `--ssd-budget-gb` (v1.5.1, weights-only) | GPU limit (MB) | Context | Generation speed at 4k tokens |
|---|---|---:|---:|---|---|
| 32 GB | Qwen Sushi-2bpw | 18 | 27,000 | 66k | about 20 tok/s ¹ |
| 64 GB | Qwen Sushi-4bpw | 48 | 59,000 | what fits (auto) | 72 code / 74 prose ² |
| 96 GB | DeepSeek Sushi-STQ-1.75bpw | 80 | 93,000 | 1M | 45 code / 45 prose ² |
| 128 GB | DeepSeek Sushi-STQ-1.75bpw | 108 (or 96) | 125,000 | 1M | 77 code / 49 prose ² |

- **Legacy `--ssd-budget-gb`**: GiB of GPU memory for the model's weights only in these historical `1.5.1` setups (deprecated; use `--memory-budget-gb` for total RAM budgeting).
- **GPU limit**: the value for `iogpu.wired_limit_mb`, in megabytes; set the two user-wire limits with it ([above](#the-two-memory-numbers)).
- **Context**: the longest conversation, in tokens, that fits beside that budget.
- ¹ measured on an M1 Max. ² measured on an M5 Max with sushi 1.5.1; an M4 or M5 Pro reads its SSD and computes more
  slowly, so expect less. DeepSeek streams on 96 and 128 GB Macs ([usage](usage.md#deepseek-launch) has its launch
  lines and why a budget above 96 needs one more `sysctl`).

### Streaming against a smaller pack: Qwen on a 64 GB Mac

Measured on an M5 Max, sushi 1.5.1, tokens per second:

| | STQ-2.75bpw, in memory | 4bpw, streamed at 48 GiB |
|---|---:|---:|
| Generation, code, 4k / 32k tokens of context | 169 / 147 | 72 / 61 |
| Generation, prose, 4k / 32k | 77 / 102 | 74 / 74 |
| Reading the prompt, 4k / 32k | 1,453 / 2,090 | 831 / 866 |

Streamed Sushi-4bpw generates code at about half the speed and reads long prompts at under half, for answers closer to
the original model. Coding agents send long prompts and write a lot of code, so STQ suits them better; streamed 4bpw
suits chat where you want the extra precision and do not mind the wait.

## When to stream, and when not to

Stream when:
- the pack you want is bigger than your GPU limit, and
- you prefer its precision to the speed of a smaller pack that fits, and
- the Mac has a fast internal SSD.

Do not stream when:
- a pack you are happy with fits in memory: it is always faster;
- you need image input at no extra cost (on Qwen and GLM, streaming turns it off unless you pass `--vision`; DeepSeek and Hy4-Flash keep it on);
- the SSD is external or slow.

How it works inside: [engine-expert-streaming](engine-expert-streaming.md).
