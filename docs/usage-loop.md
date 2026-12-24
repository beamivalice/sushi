# Looped Reasoning on Apple Silicon (Qwen4-35B-A3B, Qwen3.8-Flash-Next & DeepSeek-V4.1)

[Back to the README](../README.md) · [Qwen4-35B-A3B Loop Report](../blog/qwen4-35b-loop.md) · [DeepSeek-V4.1 8-World Voxel Report](../blog/dsv41-8-world-voxel.md)

Sushi supports **Cooler-native looped reasoning** (experimental) and **LoopCD-Hidden** for **Qwen4-35B-A3B** (`qwen4_moe`), **Qwen3.8-Flash-Next** (`qwen4_exp`), and **DeepSeek-V4.1-Flash** (`deepseek_v41`). A looped model re-runs a trained middle block of recurrent **core** layers for `T` passes (`1..8`) with entry/cross-pass mixers and LoRA adapters inside **Sushi Cooler** (`sushi.metallib` precompiled kernels, DSpark/MTP speculative decoding, isolated SSD/RAM prefix caching) without changing stock `T = 1` weights or outputs.

## Supported Packs & Baked `loop/` Adapters

| Model Family | Packs with Baked `loop/` | Official Catalog Adapter | Manifest & Format | Core Layers | Coda LoRA | Trained Depth |
|---|---|---|---|---:|---:|---:|
| **Qwen4-35B-A3B** (`qwen4_moe`) | `STQ-4bpw`, `STQ-3bpw`, `STQ-2.25bpw` | `sliderforthewin/Looped-Qwen4-35B-A3B` | `loop_adapter_mlx.json` (`mlx_serve_looped_qwen4_exp_v1`, `delta_rms_match`) | `12..27` (16) | None (`0`) | `3` |
| **Qwen3.8-Flash-Next** (`qwen4_exp`) | `STQ-4bpw`, `STQ-2.75bpw`, `STQ-2bpw` | `sliderforthewin/Looped-Qwen3.8-Flash-Next` | `loop_adapter_mlx.json` (`mlx_serve_looped_qwen4_exp_v1`) | `16..31` (16) | `32..39` (8) | `3` |
| **DeepSeek-V4.1-Flash (`1017`)** (`deepseek_v41`) | `1017-Sushi-STQ-2.7bpw`, `1017-Sushi-STQ-1.75bpw` | `sliderforthewin/Looped-DeepSeek-V4.1-Flash` | `loop.json` (`sushi-dsv41-loop-v1`; `entry.safetensors` + `core/` + `coda/`) | `24..35` (12) | `36..37` (2) | `3` |

> **DeepSeek-V4.1 `1214` vs `1017`:** The current `sushi pull deepseek-v4.1-flash` (`1.75bpw` / `2.7bpw`) aliases download the newer **`1214`** packs (`beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-*`), which do **not** ship a baked `loop/` adapter. Sushi fingerprints `layers.0.hc_attn_fn` and refuses the official `1017` adapter on `1214` checkpoints (`LoopCheckpointMismatch`). To run the official DeepSeek-V4.1 loop adapter, pull a `1017` pack by full repo ID (below); on `1214` packs, only a checkpoint-matched custom adapter (`--loop <dir>`) is accepted.

> **Cooler-only:** Looped reasoning runs on **Sushi Cooler** for Qwen4/Qwen3.8 STQ/EXL3 trellis packs and BF16 checkpoints, plus DeepSeek-V4.1 STQ packs and FP8+MXFP4 checkpoints.

Re-running `sushi pull` on an existing pack fetches only new or changed `loop/` files (existing weight shards match by SHA-256 and are skipped):

```bash
# Qwen4-35B-A3B (4bpw default, or :3bpw / :2.25bpw)
sushi pull qwen4-35b-a3b:4bpw

# Qwen3.8-Flash-Next (2.75bpw default, or :4bpw / :2bpw)
sushi pull qwen3.8-flash-next:4bpw

# DeepSeek-V4.1-Flash 1017 (full repo ID required; short alias pulls 1214 without loop/)
sushi pull beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw
```

## Enabling Looped Reasoning in the Web UI

Open `http://127.0.0.1:12345` → **Models** (`⌘3` / `Ctrl+3`), select a Cooler-eligible Qwen4-35B-A3B, Qwen3.8-Flash-Next, or DeepSeek-V4.1-Flash pack, and expand **Looped reasoning** (hidden for unsupported architectures and non-Cooler packs). On cataloged checkpoints, **Download loop adapter**, **Update loop adapter**, and **Check for update** manage `<model-dir>/loop/` using `.sushi-loop-meta.json`, `.loop-download-tmp/`, and atomic rollback swaps.

<p align="center"><img src="assets/webui-loop-settings.png" alt="Sushi Web UI — Looped reasoning settings on DeepSeek-V4.1-Flash" width="717"></p>

Controls save to `~/.sushi/model-settings.json` with a **Next load** badge (**Reload now** when loaded) or lock with **Set at launch** when pinned by a CLI flag (`loop_cd_*` and `loop_exit_cos` sit under **Tuning**):

- **Enable looped reasoning** (`loop`): `Default (Off)` / `On` / `Off` — auto-discovers `<model-dir>/loop/` on next load.
- **Pass depth** (`loop_depth`): `1`–`8` (blank = arch default: `2` on Qwen4/Qwen3.8, `3` on DeepSeek-V4.1).
- **LoopCD ω** (`loop_cd_omega`): `0`–`4`, step `0.05` (blank = manifest nonzero value or arch default; `0` disables LoopCD).
- **Reference pass** (`loop_cd_ref`): `Default (Previous pass)` / `Previous pass (prev)` / `First pass (first)`.
- **Adaptive early exit (%)** (`loop_exit_cos`, DeepSeek-V4.1 only): `95.0%`–`100.0%`, step `0.1%`, `Default (100% · Off)` (stored as `0.95`–`1.0`; recommended starting value `98.0%`).

- **Loop KV caching** (`loop_kv`, DeepSeek-V4.1 only) defaults to `rings`. Selecting `last` gives each core layer one shared window ring. Each chunk reads the last completed pass of previous chunks and uses its own pass for rows inside the chunk. Prefill chunk boundaries and verify width can therefore affect results. Early exit retains the last pass that ran.
- **Route reuse** (`loop_route_reuse`, DeepSeek-V4.1 only) defaults to `off`. Select `full` to keep the first pass’s expert IDs and weights, or `indices` to keep the IDs and recompute unbiased weights on later passes. The selections last for one forward only.

Both controls are experimental. Reload after changing either one. The API reports effective values as `loop.kv_mode` and `loop.route_reuse`. With `last`, `SUSHI_LOOP_RING_WINDOW` limits later reads while the physical ring retains the full first-pass capacity. Long chunks may temporarily save overwritten history.

## CLI & `model-settings.json` Quickstart

### Launch from the command line

```bash
# Qwen4-35B-A3B: T = 2 daily driver (recommended across 2.25bpw, 3bpw, and 4bpw)
sushi serve --model ~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw \
  --loop --loop-depth 2

# Qwen4-35B-A3B: T = 3 with LoopCD-Hidden (4bpw / BF16)
sushi serve --model ~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw \
  --loop --loop-depth 3 --loopcd-omega 0.15 --loopcd-ref first

# Qwen3.8-Flash-Next: bare --loop defaults to depth 2, LoopCD omega 0.25, ref prev
sushi serve --model ~/.sushi/models/beamster/Qwen3.8-Flash-Next-Sushi-STQ-4bpw \
  --loop

# DeepSeek-V4.1-Flash (1017): bare --loop defaults to depth 3, LoopCD omega 0.15, ref prev
sushi serve --model ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw \
  --loop

# DeepSeek-V4.1-Flash (1017): T = 3 with adaptive early exit at 98.0%
sushi serve --model ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw \
  --loop --loop-depth 3 --loop-exit-cos 0.98

# DeepSeek-V4.1-Flash (1017): T = 2 with LoopCD-Hidden (fastest looped trade-off)
sushi serve --model ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw \
  --loop --loop-depth 2 --loopcd-omega 0.20 --loopcd-ref prev

# Explicit external adapter directory outside the pack
sushi serve --model <pack> --loop <adapter-dir> --loop-depth 3

# Force single-pass stock decoding even if model-settings.json enables loop
sushi serve --model <pack> --no-loop
```

### Flag reference

| Flag | Default | Scope & Effect |
|---|---|---|
| `--loop [<dir\|off>]` | off | Enable looped decoding using `<model-dir>/loop/` (when bare) or `<dir>`; `--loop off` disables looping and overrides `model-settings.json` |
| `--no-loop` | off | Disable looped decoding and override `loop: true` in `model-settings.json` |
| `--loop-depth <1..8>` | `2` (Qwen4/Qwen3.8) / `3` (DSv4.1) | Recurrent pass count (`>= 2` activates baked `loop/` even without bare `--loop`; bare `--loop-depth 1` pins single-pass execution) |
| `--loopcd-omega <0..4>` | manifest (`0.04` on Qwen4-35B-A3B) or `0.25` (Qwen3.8) / `0.15` (DSv4.1) | LoopCD-Hidden weight on thinking-enabled requests (`enable_thinking`), extrapolating final core output past `--loopcd-ref` at final pass RMS; `0` disables LoopCD |
| `--loopcd-ref <prev\|first>` | `prev` | LoopCD-Hidden reference pass (`prev` = pass `T - 2`, `first` = pass `0`; on Qwen4, unset follows the manifest's `loop_cd_ref`) |
| `--loop-exit-cos <0.95..1>` | `1` (off) | DeepSeek-V4.1 only (`depth >= 3`): skips pass 3 on easy decode steps once pass 2 agrees with pass 1, keeping KV rings synced (`0.001` steps; `0.98` balanced, `0.999` strictest, `0.95` fastest, `1` = off). Precedence: CLI > `SUSHI_LOOP_EXIT_COS` > `model-settings.json` > off |

### Persistent per-model config (`~/.sushi/model-settings.json`)

Keyed by the model's absolute path (precedence: CLI flag > `model-settings.json` > default off):

```json
{
  "/path/to/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw": {
    "loop": true,
    "loop_depth": 3,
    "loop_cd_omega": 0.15,
    "loop_cd_ref": "prev",
    "loop_exit_cos": 0.98
  }
}
```

## Measured Performance on Apple Silicon

Measured on an **M5 Ultra (256 GB, NAX on)** at **16k context** (`c=1` and joined `c=4` decode, DSpark / MTP on; [v1.9.0-dev3 summary](bench/v1.9.0-dev3/summary.md)). Every arm ran with **`0` late PSO compiles**, **`0` `PlanEscape`**, and **`6/6` tool-calling pass** (`60/60` across all 10 arms):

| Pack | Mode | 16k Prefill (tok/s) | 16k Decode `c=1` (tok/s) | Joined Decode `c=4` (tok/s) |
|---|---|---:|---:|---:|
| **DeepSeek-V4.1-Flash-1017 STQ-2.7bpw** | Stock (`T=1`) | `3,842.3` | `115.4` | `133.5` |
| | Loop `T=2` | `3,764.5` (−2.0%) | `85.5` (74%) | `98.5` (74%) |
| | Loop `T=2 + LoopCD (ω=0.3)` | `3,679.8` (−4.2%) | `86.4` (75%) | `98.7` (74%) |
| | Loop `T=3` | `3,578.0` (−6.9%) | `64.1` (56%) | `80.2` (60%) |
| **Qwen3.8-Flash-Next STQ-2bpw** | Stock (`T=1`) | `4,214.9` | `159.0` | `156.9` |
| | Loop `T=2` | `2,657.3` (63%) | `118.1` (74%) | `107.9` (69%) |
| | Loop `T=3` | `1,961.3` (47%) | `82.6` (52%) | `74.0` (47%) |
| **Qwen3.8-Flash-Next STQ-4bpw** | Stock (`T=1`) | `4,176.8` | `156.6` | `149.9` |
| | Loop `T=2` | `2,645.2` (63%) | `100.0` (64%) | `102.9` (69%) |
| | Loop `T=3` | `1,955.5` (47%) | `69.7` (45%) | `76.0` (51%) |

- **`T = 2`** is the general interactive default: on DeepSeek-V4.1, only 12 of 40 layers re-run per extra pass, keeping 16k prefill within 2–4% of stock and decode around 85–86 tok/s (`LoopCD-Hidden` adds negligible decode cost).
- **`T = 3`** spends the full trained depth on harder reasoning tasks (~45–56% of stock decode speed; pair with `--loop-exit-cos 0.98` on DeepSeek-V4.1 to skip pass 3 on easy tokens).

## How It Works Under the Hood

```text
Input tokens
  └─▶ Prelude layers (stock)
        └─▶ Core layers × T passes (pass 0 stock; passes 1..T-1 apply entry/cross-pass mixers + core LoRAs)
              └─▶ LoopCD-Hidden (optional, ω > 0, thinking-enabled requests)
                    └─▶ Coda layers (coda LoRAs active when T > 1 and present)
                          └─▶ Logits + DSpark / MTP speculative verify
```

- **Bit-exact `T = 1` bypass:** When looping is off or `--loop-depth 1` is set (on non-control exports), Sushi allocates `0 B` of extra slot state and matches stock outputs bit-for-bit.
- **Per-pass state, billing & rollback:** Extra passes (`1..T-1`) allocate separate core window KV rings (DeepSeek-V4.1) or GDN recurrent + QSA KV/history states (Qwen4 / Qwen3.8). All extra state is priced by `sushi memory-bill` and rolled back on partial DSpark/MTP speculative acceptance.
- **Prefix-cache isolation:** SSD and RAM prompt caches salt their namespace keys with the adapter content digest, pass depth `T`, and LoopCD parameters (plus early-exit threshold and optional `SUSHI_LOOP_RING_WINDOW` on DeepSeek-V4.1), preventing collisions across stock, depths, and adapters.
- **Thinking-aware `LoopCD-Hidden`:** Armed per request via `enable_thinking` (not `<think>` token spans), using a per-row `thinking_mask` in joined decode and short-circuiting with 0 dispatches when `ω == 0` or no row has thinking enabled.
- **Explicit refusals:** Fails loudly at load when combined with unsupported pack formats, tensor parallelism (`--tp`), an unsupported architecture, `--loop-exit-cos` outside DeepSeek-V4.1 or with explicit `--loop-depth < 3`, contradictory flag combinations (`--no-loop` with `--loop-depth >= 2` or `--loopcd-*`), or an incompatible DeepSeek checkpoint (`LoopCheckpointMismatch`).

### Further reading

- Benchmark reports: [Qwen4-35B-A3B Loop Report](../blog/qwen4-35b-loop.md) · [DeepSeek-V4.1 8-World Voxel Report](../blog/dsv41-8-world-voxel.md)
- Architecture internals: [DeepSeek-V4.1 arch](dsv41-arch.md) · [Qwen3.8 / Qwen4 looped reasoning](qwen4-arch.md#looped-reasoning)
- Flag & Web UI specs: [CLI flags](flags.md#looped-reasoning) · [Web UI settings](server-webui.md)
