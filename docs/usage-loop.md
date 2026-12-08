# Looped Reasoning on Apple Silicon (Qwen4-35B-A3B, DeepSeek-V4.1 & Qwen3.8)

[Back to the README](../README.md) · [Qwen4-35B-A3B Loop Report](../blog/qwen4-35b-loop.md) · [DeepSeek-V4.1 8-World Voxel Report](../blog/dsv41-8-world-voxel.md)

Sushi adds **Cooler-native looped reasoning** and **LoopCD-Hidden** for **Qwen4-35B-A3B**, **DeepSeek-V4.1-Flash**, and **Qwen3.8-Flash-Next**. Instead of running every transformer layer once per token, a looped model re-runs a trained middle block of recurrent **core** layers for `T` passes (`T = 2`, `T = 3`, or up to `8`) using compact entry/cross-pass mixers and LoRA adapters — trading extra compute per token for deeper iterative reasoning without changing the base pack or touching stock `T = 1` behavior.

Everything runs inside **Sushi Cooler** with precompiled fused Metal loop kernels in `sushi.metallib`, zero late Metal pipeline compilation, full **DSpark / MTP** speculative decoding, and isolated **SSD/RAM prefix caching**.

---

## Packs with Baked `loop/` Adapters

All published STQ packs for Qwen4-35B-A3B, DeepSeek-V4.1-Flash, and Qwen3.8-Flash-Next on Hugging Face ship a ready-to-use `<model-dir>/loop/` adapter bundle (and the Sushi Web UI can also download or update official loop adapters on demand from the **Models** view):

| Model Family | Published `beamster/` STQ Packs | Adapter Format | Recurrent Core | Coda LoRA | Trained Depth |
|---|---|---|---:|---:|---:|
| **Qwen4-35B-A3B** | `STQ-4bpw`, `STQ-3bpw`, `STQ-2.25bpw` | Open-Channel `v4` (`delta_rms_match`, `loop_adapter_mlx.json`) | Layers `12..27` (16) | Layers `28..39` (12) | `3` passes |
| **DeepSeek-V4.1-Flash** | `STQ-2.7bpw`, `STQ-1.75bpw` | `sushi-dsv41-loop-v1` (`loop.json`) | Layers `24..35` (12) | Layers `36..39` (4) | `3` passes |
| **Qwen3.8-Flash-Next** | `STQ-4bpw`, `STQ-2.75bpw`, `STQ-2bpw` | `mlx_serve_looped_qwen4_exp_v1` (`loop_adapter_mlx.json`) | Layers `16..31` (16) | `8` layers | `3` passes |

> **Cooler-only:** Looped reasoning runs on **Sushi Cooler** only — **STQ packs** and the **BF16 checkpoint**. Legacy MLX affine-EXL3 Qwen3.8 packs (`4bpw`, `3bpw`, `2.6bpw`, `2bpw`) do not ship `loop/` and do not support `--loop`.

If you already have a pack downloaded locally, re-running `sushi pull` fetches **only the small `loop/` files** — every existing weight shard matches by LFS SHA-256 and is skipped automatically:

```bash
# Qwen4-35B-A3B (fetches only loop/ into an existing pack)
sushi pull qwen4-35b-a3b:4bpw

# DeepSeek-V4.1-Flash (fetches only loop/ into an existing pack)
sushi pull deepseek-v4.1-flash:2.7bpw

# Qwen3.8-Flash-Next
sushi pull qwen3.8-flash-next:4bpw
```

---

## Enabling Looped Reasoning in the Web UI

Open the Sushi Web UI (`http://127.0.0.1:12345`), go to **Models** (`⌘3`), and select any Cooler-supported Qwen4-35B-A3B, DeepSeek-V4.1-Flash, or Qwen3.8-Flash-Next STQ pack (or BF16 checkpoint). If `<model-dir>/loop/` is missing or an updated official adapter is available, click **Download** or **Update** directly in the **Looped reasoning (experimental)** card (adapters are tracked via content-addressed `.sushi-loop-meta.json` manifests with atomic rollback safety). Once installed, the loop controls appear automatically (and stay hidden for unsupported architectures or legacy MLX packs):

<p align="center"><img src="assets/webui-loop-settings.png" alt="Sushi Web UI — Looped reasoning settings on DeepSeek-V4.1-Flash" width="717"></p>

The controls map directly to `model-settings.json` and CLI flags:

- **Enable looped reasoning (`loop`):** `Default (Off)`, `On`, or `Off`. Turning it on auto-discovers `<model-dir>/loop/` at the next load.
- **Pass depth (`loop_depth`):** `1` to `8`. Leave blank to use the architecture default (`2` on Qwen4 / Qwen3.8-Flash-Next; trained depth `3` on DeepSeek-V4.1).
- **LoopCD ω (`loop_cd_omega`):** `0` to `4` (step `0.05`, default `0.25` on Qwen4 / Qwen3.8-Flash-Next, `0` = off on DeepSeek-V4.1). Applies **LoopCD-Hidden** contrastive extrapolation on thinking-enabled requests (`enable_thinking`) by amplifying the residual delta between the final pass and the reference pass at the final pass's RMS. Pass `--loopcd-omega 0` (or save `0`) to disable LoopCD explicitly.
- **Reference pass (`loop_cd_ref`):** `Previous pass (prev)` (pass `T - 2`, default) or `First pass (first)` (pass `0`).
- **Adaptive early exit (%) (`loop_exit_cos`, DeepSeek-V4.1 only):** displayed as `95.0%` to `100.0%` (step `0.1%`, default `100%` = off; stored as `0.95` to `1.0` in `model-settings.json` with step `0.001`). Skips pass 3 on easy tokens once pass 2 already agrees with pass 1 (`depth >= 3`), while still giving harder tokens the full 3 passes and keeping extra-pass KV rings synchronized. Recommended starting value: `98.0%` (`0.98`); `99.9%` (`0.999`) is strictest and `95.0%` (`0.95`) is fastest.

Changes save to `~/.sushi/model-settings.json` and display a **Next load** badge (with a **Reload now** button if the model is currently loaded). If any `--loop*` flag was passed on the command line, the corresponding row locks with a **Set at launch** badge showing the active flag.

---

## CLI & `model-settings.json` Quickstart

### Launch from the command line

```bash
# Qwen4-35B-A3B: T = 2 daily driver (recommended across 2.25bpw, 3bpw, and 4bpw)
sushi serve --model ~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw \
  --loop --loop-depth 2

# Qwen4-35B-A3B: T = 3 with LoopCD-Hidden (4bpw / BF16: 10/10 LCB v6 in fewer tokens than stock)
sushi serve --model ~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw \
  --loop --loop-depth 3 --loopcd-omega 0.15 --loopcd-ref first

# DeepSeek-V4.1-Flash: baked loop/ at trained depth (T = 3)
sushi serve --model ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw \
  --loop

# DeepSeek-V4.1-Flash: T = 2 with LoopCD-Hidden (recommended balance of speed + reasoning)
sushi serve --model ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw \
  --loop --loop-depth 2 --loopcd-omega 0.3 --loopcd-ref prev

# Qwen3.8-Flash-Next: bare --loop defaults to depth 2, LoopCD omega 0.25
sushi serve --model ~/.sushi/models/beamster/Qwen3.8-Flash-Next-Sushi-STQ-4bpw \
  --loop

# Point to an external adapter folder outside the pack
sushi serve --model <pack> --loop /path/to/custom-loop-adapter --loop-depth 3

# Force single-pass stock decoding even if model-settings.json enables loop
sushi serve --model <pack> --no-loop
```

### Flag reference

| Flag | Default | Effect |
|---|---|---|
| `--loop [<dir\|off>]` | off | Enable looped decoding using baked `<model-dir>/loop/` (when bare) or explicit `<dir>`; `--loop off` disables looping and overrides `model-settings.json` |
| `--no-loop` | off | Disable looped decoding and override any per-model `loop: true` in `model-settings.json` |
| `--loop-depth <1..8>` | `2` (Qwen4) / trained passes (DeepSeek-V4.1) | Recurrent pass count (`>= 2` requests baked `loop/` even without bare `--loop`, unless `--no-loop` / `--loop off` is set) |
| `--loopcd-omega <0..4>` | `0.25` (Qwen4) / `0` (DeepSeek-V4.1) | LoopCD-Hidden extrapolation weight applied to thinking-enabled requests (`enable_thinking`); `0` disables LoopCD |
| `--loopcd-ref <prev\|first>` | `prev` | Earlier pass used as the LoopCD-Hidden reference (`prev` = pass `T - 2`, `first` = pass `0`) |
| `--loop-exit-cos <0.95..1>` | `1` (off) | DeepSeek-V4.1 at `depth >= 3`: token-level adaptive early-exit cosine threshold in `0.001` steps (`0.999` strictest, `0.98` balanced, `0.95` fastest; `1` = off; shown as `95.0%–100.0%` in the Web UI) |

### Persistent per-model config (`~/.sushi/model-settings.json`)

The Web UI writes the same keys you can edit by hand in `~/.sushi/model-settings.json` (precedence: CLI `--flag` > per-model key > default off):

```json
{
  "/path/to/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw": {
    "loop": true,
    "loop_depth": 3,
    "loop_cd_omega": 0.3,
    "loop_cd_ref": "prev",
    "loop_exit_cos": 0.98
  }
}
```

---

## Measured Performance on Apple Silicon

Measured on an **M5 Ultra (256 GB, quiet GPU, NAX on)** at **16k context** (`c=1` and joined `c=4` decode, shipping defaults with DSpark / MTP on). Every arm ran with **`0` late PSO compiles**, **`0` `PlanEscape`**, and **`60/60` tool-calling pass**:

| Pack | Mode | 16k Prefill (tok/s) | 16k Decode `c=1` (tok/s) | Joined Decode `c=4` (tok/s) |
|---|---|---:|---:|---:|
| **DeepSeek-V4.1-Flash STQ-2.7bpw** | Stock (`T=1`) | `3,842.3` | `115.4` | `133.5` |
| | Loop `T=2` | `3,764.5` (−2.0%) | `85.5` (74%) | `98.5` (74%) |
| | Loop `T=2 + LoopCD (ω=0.3)` | `3,679.8` (−4.2%) | `86.4` (75%) | `98.7` (74%) |
| | Loop `T=3` | `3,578.0` (−6.9%) | `64.1` (56%) | `80.2` (60%) |
| **Qwen3.8-Flash-Next STQ-2bpw** | Stock (`T=1`) | `4,214.9` | `159.0` | `156.9` |
| | Loop `T=2` | `2,657.3` (63%) | `118.1` (74%) | `107.9` (69%) |
| | Loop `T=3` | `1,961.3` (47%) | `82.6` (52%) | `74.0` (47%) |
| **Qwen3.8-Flash-Next STQ-4bpw** | Stock (`T=1`) | `4,176.8` | `156.6` | `149.9` |
| | Loop `T=2` | `2,645.2` (63%) | `100.0` (64%) | `102.9` (69%) |
| | Loop `T=3` | `1,955.5` (47%) | `69.7` (45%) | `76.0` (51%) |

**Picking a starting point:**
- **`T = 2` (or `T = 2` with `--loopcd-omega 0.3` on DeepSeek-V4.1)** is the sweet spot for interactive coding and agent loops — on DeepSeek-V4.1, only 12 of 40 layers re-run per extra pass, so 16k prefill stays within **2–4%** of stock while decode stays around **85–86 tok/s** (`~99 tok/s` aggregate at `c=4`), and `LoopCD-Hidden` adds essentially zero decode cost.
- **`T = 3`** spends the full trained recurrent depth on harder reasoning prompts (~52–56% of stock decode speed).

---

## How It Works Under the Hood

```text
Input tokens
  └─▶ Prelude layers (stock)
        └─▶ Core layers × T passes (pass 0 stock; passes 1..T-1 inject entry/cross-pass mixers + core LoRAs)
              └─▶ LoopCD-Hidden (optional, ω > 0, thinking-enabled requests; single vectorized Metal dispatch)
                    └─▶ Coda layers (coda LoRAs active when T > 1)
                          └─▶ Logits + DSpark / MTP speculative verify
```

- **Bit-exact `T = 1` bypass:** When looping is off or `--loop-depth 1` is requested, Sushi skips all loop buffers and LoRA branches completely — `0 B` extra slot state and bit-exact stock outputs (verified on both DeepSeek-V4.1 and Qwen3.8).
- **Per-pass KV and recurrent state:** Extra passes (`1..T-1`) maintain separate core KV rings (DeepSeek-V4.1) or GDN recurrent + QSA KV/history states (Qwen3.8). All extra state is accounted for in Sushi's memory bills (`sushi memory-bill`) and rolled back cleanly on partial DSpark/MTP speculative acceptance.
- **Prefix-cache isolation:** Both SSD and RAM prompt caches salt their namespace keys with the adapter SHA-256 digest, pass depth `T`, and LoopCD parameters, so stock (`T = 1`), `T = 2`, `T = 3`, and different adapters never collide while preserving full multi-turn prefix reuse.
- **Thinking-aware `LoopCD-Hidden`:** Armed per request via `enable_thinking` (rather than per-token `<think>` spans). In joined multi-request decode, a per-row `thinking_mask` applies `LoopCD-Hidden` strictly to rows belonging to thinking-enabled requests and short-circuits with `0` dispatches when `ω == 0` or no row has thinking enabled.
- **Explicit refusals:** Looped reasoning is Cooler-only (STQ packs and BF16 checkpoints) and fails loudly at load if combined with legacy MLX (affine-EXL3 Qwen3.8 packs or `--ds41-mlx-engine` / `--qwen-mlx-engine`), tensor parallelism (`--tp`), an external `--drafter`, or an unsupported architecture.

### Further reading

- Benchmark deep dives: [Looped Reasoning on Qwen4-35B-A3B (128k LiveCodeBench v6, M1 Max & M5 Max)](../blog/qwen4-35b-loop.md) · [DeepSeek-V4.1-Flash 2.7bpw on the 8-World Voxel Benchmark (Stock vs Loop `T = 3`, `ω = 0.15`)](../blog/dsv41-8-world-voxel.md)
- Architecture internals: [DeepSeek-V4.1 arch](dsv41-arch.md) · [Qwen3.8 / Qwen4 looped reasoning](qwen4-arch.md#looped-reasoning)
- Flag & Web UI specs: [CLI flags](flags.md#looped-reasoning) · [Web UI settings](server-webui.md)
