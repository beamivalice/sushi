# Launch and agent usage

[Back to the README](../README.md)

## Install

Apple Silicon M1+ and macOS 26.2 or later are required.

```bash
brew install beamivalice/tap/sushi
# or the release tarball (curl does not quarantine it):
curl -L https://github.com/beamivalice/sushi/releases/latest/download/sushi-bin-macos-arm64.tar.gz | tar xz
```

The release tarball ships `sushi`, `bento` (standalone zero-MLX Zig+Metal STQ converter — see `bento --help` and [usage-stq](usage-stq.md)), and `sushibar` (menu bar app). Run `sushibar [--port N]` to detach from the terminal: it shows live generation speed in tok/s while generating, a status card with a 5-minute speed graph, Start/Stop and Load/Unload buttons, a port switcher (`--port` > `server.port` in Settings > `12345`), page shortcuts (⌘1–⌘4), and Log, Update, and Quit buttons (hold ⌥ for Quit & Stop). Servers started with `--api-key` or `--api-key-env` are polled with their own key.

Browser downloads are quarantined; clear with `xattr -dr com.apple.quarantine sushi-macos-arm64`. For GPU memory and maximum context per Mac, see [README, Memory](../README.md#memory).

## `sushi pull` and `sushi list`

`sushi pull <model> [--connections <n>]` downloads a pack from `beamster` on Hugging Face into `~/.sushi/models/beamster/<repo>` (`--connections` sets parallel streams per large file, `1..16`, default `2` or `server.download_connections`). `<model>` is a short name (`qwen3.8-flash-next[:tag]`, `qwen4-35b-a3b[:tag]`, `glm-5.3-flash[:tag]`, `deepseek-v4.1-flash[:tag]`, `hy4-flash[:tag]`, `nemochonk-nano[:tag]`, `nemochonk-flash[:tag]`) or `beamster/<repo>`; other orgs are refused. Private repos require `hf auth login` or `HF_TOKEN`.

- **Resumable & content-sealed:** An interrupted pull leaves `.pull-incomplete` and resumes `.partial` files only under a matching `.partial.oid` key (`<oid> <size>`), downloading only missing or changed files. A finished pull writes `.sushi-pull.json` (repo, commit, sizes, SHA-256 / git blob IDs, and inode/mtime) and seals the folder: `sushi` loads without re-hashing, and refuses the folder if a sealed file is modified or removed until `sushi pull` re-verifies it. Hand edits to `config.json`, `generation_config.json`, `tokenizer*.json`, `special_tokens_map.json`, `chat_template*`, `*.jinja`, `.md`, or `.txt` never fail load verification.
- **Layouts:** `sushi run <name>` uses a local copy without contacting Hugging Face and looks in both `~/.sushi/models/beamster/<repo>` and `~/.sushi/models/<repo>` (flat `hf download --local-dir` layout). `sushi pull` updates whichever layout already holds the repo.

`sushi list [--hf-cache] [--include-fixtures]` lists catalog packs with download status, size, tier verdict (`fits` or `may stream (--memory-budget-gb)`), and the recommended pack for this Mac's installed RAM (whole GiB). Local fixture folders (`tiny-models`, `test-fixtures`) are hidden unless `--include-fixtures` is passed. Hugging Face Hub cache discovery (`$HF_HUB_CACHE`, `$HF_HOME/hub`, `$XDG_CACHE_HOME/huggingface/hub`, `~/.cache/huggingface/hub`) is opt-in via `--hf-cache`, WebUI `server.hf_cache`, or `--model-dir` (`~/.sushi/models` wins on duplicate IDs). Incomplete or modified folders show `partial` or `changed` in the TYPE column.

| Pull alias (`*` = default tag) | Pack (`beamster/...`) | Documented RAM tier | Recommended from |
|---|---|---:|---:|
| `qwen3.8-flash-next:2bpw` | `Qwen3.8-Flash-Next-Sushi-STQ-2bpw` | 48 GB | 32 GB (streamed) |
| `qwen3.8-flash-next` (`:2.75bpw`*) | `Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw` | 64 GB | 64 GB |
| `qwen3.8-flash-next:4bpw` | `Qwen3.8-Flash-Next-Sushi-STQ-4bpw` | 96 GB | 96 GB |
| `qwen4-35b-a3b:2.25bpw` | `Qwen4-35B-A3B-Sushi-STQ-2.25bpw` | 24 GB | 16 GB (streamed) |
| `qwen4-35b-a3b:3bpw` | `Qwen4-35B-A3B-Sushi-STQ-3bpw` | 24 GB | 24 GB |
| `qwen4-35b-a3b` (`:4bpw`*) | `Qwen4-35B-A3B-Sushi-STQ-4bpw` | 32 GB | 32 GB |
| `glm-5.3-flash:2bpw` | `GLM-5.3-Flash-Sushi-2bpw` | 96 GB | 96 GB |
| `glm-5.3-flash` (`:2.4bpw`*) | `GLM-5.3-Flash-Sushi-2.4bpw` | 128 GB | 128 GB |
| `deepseek-v4.1-flash` (`:1.75bpw`*) | `DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw` | 64 GB (streamed; resident 192 GB+) | 64 GB |
| `deepseek-v4.1-flash:2.7bpw` | `DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw` | 64 GB (streamed; resident 256 GB+) | 256 GB |
| `hy4-flash:2.25bpw` | `Hy4-Flash-Sushi-STQ-2.25bpw` | 64 GB | 48 GB (streamed) |
| `hy4-flash` (`:4bpw`*) | `Hy4-Flash-Sushi-STQ-4bpw` | 96 GB | 96 GB |
| `nemochonk-nano:2bpw` | `NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2bpw` | 32 GB (streamed; resident 48 GB+) | 32 GB |
| `nemochonk-nano:2.75bpw` | `NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2.75bpw` | 48 GB (resident w/ wired limit, or streamed) | 48 GB |
| `nemochonk-nano` (`:lossless`*) | `NemoChonk-Nano-95B-A7B-Preview-Sushi` | 64 GB | 64 GB |
| `nemochonk-flash:2.4bpw` | `NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw` | 128 GB (streamed; resident 192 GB+) | 128 GB |
| `nemochonk-flash` (`:lossless`*) | `NemoChonk-Flash-422B-A24B-Preview-Sushi` | 128 GB (streamed; resident 256 GB+) | 256 GB |

Download sizes include SSD-only tables (Qwen n-gram PLE, DeepSeek's 189 GiB Engram, Hy4-Flash Engram) that stay on disk and are never loaded into GPU RAM. Offline, `sushi list` shows only local models. Step-5 (`step5_vl`) is experimental with no published STQ pack yet ([step5-arch](step5-arch.md)), and MiMo-V2.6-Flash (`mimo_v2`) is unsupported (existing local packs still load, and explicit `sushi pull beamster/<repo>` still works), so neither has pull aliases or recommendations.

**Pack updates:** Packs carry `pack_revision.id` in `config.json` (absent = `1.0`). When Hugging Face publishes a newer revision, `sushi list` prints `update available: <new> (you have <old>) — sushi pull <alias>`. The server checks once after load and daily thereafter (cached in `~/.sushi/pack-update-check.json`), unless `--no-update-check` or Settings disables it.

**Sushi 2.0 deprecation notices:** Retiring architectures (`glm5_next`, `mimo_v2`, `hy_v4_flash`) and MLX-only paths on kept architectures (`--qwen-mlx-engine`, `--ds41-mlx-engine`, `qwen_cooler`/`ds41_cooler: false`, affine/MXFP4 Qwen4 packs, and DFlash2 `--drafter`) surface `brew install beamivalice/tap/sushi@1` (`sushi1`) guidance: `sushi list` tags retiring catalog packs and retiring/MLX-only/drafter local folders `[leaving in 2.0]`, `sushi pull` (and `sushi run` auto-pull) prints a yellow warning before downloading retiring packs (and after direct pulls of retiring/MLX-only/drafter folders), model loads print a yellow warning across all retiring and MLX-only paths, `/v1/downloads` marks retiring catalog packs, and `/v1/models` + the WebUI Models page show an amber **Leaving in 2.0** badge/pill and detail banner.

### Downloading and managing models in the Web UI

Open **Models** (⌘3): **Available** (`/downloads`) lists published `beamster` `-Sushi-` packs with sizes, tier fit, download/update state, progress, and Stop/Resume (persisted across restarts). Downloads target `--model-dir` > `server.models_dir` > `~/.sushi/models` under `beamster/<repo>` and refuse if free space would drop below 5% of the volume (minimum 4 GiB), warning below 10%. Updates replace an existing pack in place after unload. Non-loopback download and delete requests require `--api-key` or `--admin-key`. Installed packs can also be deleted from the Models detail pane with confirmation (unloads an idle model first; refused while serving requests).

## Custom model IDs (`--alias`)

Pass `--alias <name>` with `--model <dir>` (or `sushi run <model>`) to serve the launch model under a custom ID (for clients that require e.g. `claude-sonnet-4-5` or `gpt-4o`):

```bash
sushi serve --model ~/.sushi/models/beamster/Qwen3.8-Flash-Next-Sushi-STQ-4bpw --alias claude-sonnet-4-5
```

`<name>` replaces the launch model's default ID in `/v1/models`, `/v1/models/{id}`, `/props`, `X-Sushi-Model`, and response `"model"` / Gemini `"modelVersion"` fields. Requests targeting `<name>`, omitting `model`, sending `"sushi"`, or passing the model's absolute path route to it; the replaced default ID returns 404 while other discovered models keep theirs. Rejects empty/whitespace, non-ASCII/control characters, leading/trailing slashes or `..`, reserved names (`sushi`, `/v1/models/*` sub-routes), headless launches without `--model`, and collisions with discovered IDs.

## Recommended launch

Always raise the GPU wired limit **together with both user-wire limits** to the same size in bytes (`N × 1,048,576`); otherwise macOS caps wiring at its lower default and prefill slows with no error. All three reset at reboot:

```bash
sudo sysctl iogpu.wired_limit_mb=<N> vm.global_user_wire_limit=<N × 1048576> vm.user_wire_limit=<N × 1048576>
```

Standard `N` is `RAM_MB - 4096` (`12288` on 16 GB, `20480` on 24 GB, `28672` on 32 GB, `45056` on 48 GB, `61440` on 64 GB, `94208` on 96 GB, `126976` on 128 GB); headings below use conservative ceilings (or higher DeepSeek/Hy4 ceilings). The dashboard shows current values and a copyable command; restart `sushi` after running `sysctl`.

### Qwen4-35B-A3B & Qwen3.8-Flash-Next

**16 GB Mac — Qwen4-35B-A3B STQ-2.25bpw, streamed** (limit `12288`)

```bash
sushi pull qwen4-35b-a3b:2.25bpw
sushi serve --model ~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-2.25bpw \
  --memory-budget-gb 10 --mtp --kv-quant 8 --mtp-head-kv-quant --qwen-gdn 16 \
  --ctx-size 32768 --max-tokens 16000 --prefix-cache-disk 20GB --temp 1
```

Vision is off by default while streaming (~576 MiB saved; pass `--vision` to enable). Use `--memory-budget-gb 9` alongside other apps, or add `--loop --loop-depth 2` ([usage-loop](usage-loop.md)). Resident on 24 GB Macs (`--no-vision` fits up to 425K context in 20 GiB).

**24 GB Mac — Qwen4-35B-A3B STQ-3bpw** (limit `20000`)

```bash
sushi pull qwen4-35b-a3b:3bpw
sushi serve --model ~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw \
  --mtp --kv-quant 8 --mtp-head-kv-quant --qwen-gdn 16 --ctx-size 32768 \
  --max-tokens 16000 --prefix-cache-disk 20GB --temp 1
```

**32 GB Mac — Qwen4-35B-A3B STQ-4bpw** (limit `27000`)

```bash
sushi pull qwen4-35b-a3b
sushi serve --model ~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw \
  --mtp --kv-quant 8 --mtp-head-kv-quant --ctx-size 131072 \
  --max-tokens 32000 --prefix-cache-disk 20GB --temp 1
```

**48 GB Mac — Qwen3.8 STQ-2bpw** (limit `43000`)

```bash
sushi pull qwen3.8-flash-next:2bpw
sushi serve --model ~/.sushi/models/beamster/Qwen3.8-Flash-Next-Sushi-STQ-2bpw \
  --mtp --kv-quant 8 --mtp-head-kv-quant --qwen-gdn 16 --ctx-size 131072 \
  --max-tokens 32000 --prefix-cache-disk 20GB --temp 1
```

**64 GB Mac — Qwen3.8 STQ-2.75bpw** (limit `59000`; higher risks OOM panic)

```bash
sushi pull qwen3.8-flash-next:2.75bpw
sushi serve --model ~/.sushi/models/beamster/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw \
  --mtp --kv-quant 8 --mtp-head-kv-quant --qwen-gdn 16 --ctx-size 250000 \
  --max-tokens 32000 --prefix-cache-disk 20GB --temp 1
# or 4-bit KV for ~1.8x context: --kv-quant 4 --ctx-size 450000 --max-tokens 64000
```

Smaller Qwen tiers pass `--qwen-gdn 16` (bf16 recurrent state halves each cache checkpoint, ~54 MB each); larger tiers keep f32.

**96 GB+ Mac — Qwen3.8 STQ-4bpw** (limit `90000` on 96 GB, `120000` on 128 GB)

```bash
sushi pull qwen3.8-flash-next:4bpw
sushi serve --model ~/.sushi/models/beamster/Qwen3.8-Flash-Next-Sushi-STQ-4bpw \
  --mtp --kv-quant 8 --mtp-head-kv-quant --ctx-size 500000 --prefill-chunk-max 2048 \
  --max-tokens 64000 --prefix-cache-disk 20GB --temp 1
```

**DFlash2 on Qwen (opt-in, legacy MLX only):** MTP is the default on Cooler; Cooler refuses `--drafter`. To use Inco.ai's [DFlash2 assistant](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) (Apache-2.0, 1.2 GB) in `1.x`, pass `--qwen-mlx-engine --drafter <dir>` (`--drafter-min-depth` default `2`, `--drafter-max-depth` default `8`, up to `9`; see [qwen4-perf](qwen4-perf.md#dflash2)).

### GLM-5.3-Flash

**96 GB Mac (`2bpw`, limit `90000`) / 128 GB Mac (`2.4bpw`, limit `120000`)**

```bash
sushi pull glm-5.3-flash:2bpw      # or glm-5.3-flash for 2.4bpw
sushi serve --model ~/.sushi/models/beamster/GLM-5.3-Flash-Sushi-2bpw
```

Images, video, 8-bit KV, and DFlash2 are on by default (up to `4` concurrent requests; `--no-drafter` disables DFlash2). The pack ships Inco.ai's [DFlash2 assistant](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) under CC BY-NC-ND 4.0; keep the local `dflash2/` derivative sushi builds on first load private.

### Mistral 5 / NemoChonk (Nano-95B & Flash-422B)

Apache-2.0 packs with a FAST6-G1 dense trunk, FAST8/FAST6-G1 embeddings/head, FAST8 30-layer Pixtral vision tower, and either STQ `PAIR1` (`:2bpw` / `:2.75bpw` / `:2.4bpw`) or dead-pruned `MXFP4` (`:lossless`, default tag) experts. All five run on Sushi Cooler with MTP on by default, FP8 DSA KV cache (`--kv-quant 8` only), SSD expert streaming (vision stays on while streaming), and `--kv-offload on`.

```bash
# Nano-95B STQ-2bpw — 26.99 GiB on disk (32 GB streamed; resident on 48 GB or 36 GB --no-vision)
sushi pull nemochonk-nano:2bpw
sushi serve --model ~/.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2bpw

# Nano-95B STQ-2.75bpw — 34.73 GiB on disk (48 GB recommended: 100% resident w/ wired limit or streamed stock)
sushi pull nemochonk-nano:2.75bpw
sushi serve --model ~/.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2.75bpw

# Nano-95B FAST6+MXFP4 — 49.05 GiB on disk (64 GB+ Macs)
sushi pull nemochonk-nano
sushi serve --model ~/.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi

# Flash-422B STQ-2.4bpw — 111.77 GiB on disk (128 GB streamed ~39 tok/s; resident on 192/256 GB)
sushi pull nemochonk-flash:2.4bpw
sushi serve --model ~/.sushi/models/beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw

# Flash-422B FAST6+MXFP4 — 179.77 GiB on disk (128 GB streamed; 256 GB+ resident)
sushi pull nemochonk-flash
sushi serve --model ~/.sushi/models/beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi
```

<a id="deepseek-launch"></a>
### DeepSeek-V4.1-Flash

**64 / 96 / 128 GB Macs — STQ-1.75bpw** (limit `59000` / `93000` / `125000`)

```bash
sushi pull deepseek-v4.1-flash
sushi serve --model ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw
# Optional total-RAM cap: --memory-budget-gb <n[.d]>
```

On 128 GB Macs the `108` GiB auto-budget activates when `iogpu.wired_limit_mb >= 120000` (recommended `125000` with user-wire limits `131072000000`); otherwise it defaults to `96` GiB and steps down further if limits or free RAM bind.

**256 GB Macs — STQ-2.7bpw** (every routed expert resident, KLD `0.0478` / `94.22%` top-1 vs `0.1849` / `87.64%` for `1.75bpw`; also streams on 64/96 GB with `--expert-cache-bias`, see [dsv41-64gb-mac](dsv41-64gb-mac.md)):

```bash
sushi pull deepseek-v4.1-flash:2.7bpw
sushi serve --model ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw
```

DeepSeek defaults to 1,000,000-token context and 256,000 `max_tokens` (override with `--ctx-size` / `--max-tokens`), 332.1 GB on disk (`1.75bpw`, including 189 GiB SSD-only Engram tables), DSpark on (`--no-mtp` disables), thinking `high` (`off`/`low`/`high`/`max`), and vision on (`--no-vision` frees 0.50 GB; `--vision-bf16` keeps bf16). DeepSeek refuses `--kv-quant`, `--qwen-gdn`, and `--mtp-head-kv-quant` ([dsv41-parity](dsv41-parity.md)).

### Hy4-Flash

```bash
# 48 GB Mac — STQ-2.25bpw streamed (limit 44000; lossy --expert-cache-bias)
sushi pull hy4-flash:2.25bpw
sushi serve --model ~/.sushi/models/beamster/Hy4-Flash-Sushi-STQ-2.25bpw \
  --memory-budget-gb 40 --expert-cache-bias low --ctx-size 200000

# 64 GB Mac — STQ-2.25bpw (limit 60000; resident when 46.2 GB free, else auto-streams; --no-vision --no-mtp fits resident in 44.8 GB)
sushi serve --model ~/.sushi/models/beamster/Hy4-Flash-Sushi-STQ-2.25bpw --ctx-size 500000

# 96 GB (500K, limit 92000) / 128 GB (1M, limit 125000) — STQ-4bpw
sushi pull hy4-flash
sushi serve --model ~/.sushi/models/beamster/Hy4-Flash-Sushi-STQ-4bpw --ctx-size 1048576
```

### Streaming, DeepSeek, and Cooler tuning

- **Total RAM budget (`--memory-budget-gb <n[.d]>`, `M`) + optional weight cap (`--weight-budget-gb <n[.d]>`, `W`):** Canonical streaming budgets (`memory_budget_gb` and `weight_budget_gb` in `model-settings.json`, `0.1..512.0` GiB, up to 1 decimal digit). `--memory-budget-gb` caps resident weights, expert cache, scratch, KV, and vision together; pass `--weight-budget-gb` alongside it (`W <= M`, e.g. `--memory-budget-gb 53 --weight-budget-gb 42`) to cap resident weights + expert cache + scratch so `M - W` (`11 GiB`) stays reserved for KV cache, prefill chunks, and concurrency. `--ssd-budget-gb` (`ssd_budget_gb`, whole GiB) is kept as a backwards-compatible alias for `--weight-budget-gb` and cannot be combined with it. Architectures with auto-budgeting (`dsv41`, `hy4flash`, `mistral5`, `step5`) default with no flag to `80` GiB on 96 GB, `96` GiB on 128 GB (`108` at `iogpu.wired_limit_mb >= 120000`), and fully resident where memory holds it on `48, 64, 192, 256, 512` GB (plus `32`/`36` GB for `pair1_w12` packs), stepping down automatically to fit limits and free RAM; other RAM sizes require an explicit budget.

  | Legacy `--ssd-budget-gb` (`1.4.0`, weights-only) | Slots/layer (of 384) | Expert hits (code / prose) | Decode 4k (code / prose) | Decode 128k (code / prose) | Prefill 8k (code / prose) |
  |---|---:|---:|---:|---:|---:|
  | 80 | 182 | 96.5% / 99.2% | 44.7 / 44.5 | 36.6 / 39.4 | 760 / 547 |
  | 96 | 227 | 98.7% / 99.6% | 65.8 / 48.2 | 51.8 / 45.4 | 963 / 700 |
  | 108 | 260 | 99.6% / 99.9% | 76.6 / 49.3 | 63.7 / 43.5 | 1,024 / 821 |

  *One `sushi bench` run each on M5 Max 128 GB (DSpark on, `c=1`); `108` is the [v1.4.0 bench](bench/v1.4.0/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw.md).*
- **Why user-wire limits move with GPU limit:** `vm.global_user_wire_limit` (116.8 GB default on 128 GB) caps wiring independently of `iogpu.wired_limit_mb`; exceeding it slows prefill with no error (7% at budget 111 on 128 GB).
- **`--expert-cache-bias <off|low|medium|high|max|auto|0..2>`:** Lossy router penalty favoring cached experts on streamed DeepSeek-V4.1, Qwen, Mistral 5, Hy4-Flash, and Step-5 packs (default `off`). Active presets auto-calibrate per layer on DeepSeek-V4.1 STQ, Qwen4, and Mistral 5 (cached under `~/.sushi/cache/bias-auto/`), and `auto` starts at `medium` and adapts the target mean from live decode hit rates. Ignored when `--expert-pick-tolerance` is set.
- **`--ssd-prefetch <0..100|auto>`:** Default `0` (off); caps total streamed-expert SSD reads (demand + prefetch) to `n%` of the measured SSD rate (`65` is tuned for fast SSDs at mid budgets). `auto` starts at `65` and adapts the percent within `10..100` from the prefetch's observed hit/waste/late outcomes. Supported on DeepSeek-V4.1, Hy4-Flash, and Step-5 (`ssd_prefetch` in `model-settings.json`); refused by other models.
- **`--drop-expert <n>`:** Multiple of `8`; skips the `n` least-used routed experts per layer from `expert_usage.json` on DeepSeek-V4.1 (~2.1–2.5 GB freed at `8`, ~4.3–5.0 GB at `16`). Lossy — score with `sushi kld compare` ([dsv41-arch](dsv41-arch.md#drop-expert)).
- **`sushi repack <pack>`:** Converts pack-order STQ packs in place to pair-major layout ([pack-format](pack-format.md#repack)). Stop any server using the pack first; requires free disk of one shard + 1 GiB and resumes on retry. Supports `--pack-revision <id>`, `--shards <glob>`, `--unstamped <shard>`, and `--check` ([pack-format](pack-format.md#pack-revision-writer)).
- <a id="engram-settings"></a>**Engram settings:** In **Models → Advanced → Memory & SSD Streaming**, set **Engram rows per table** (`--engram-cache-rows auto|off|0|256K|512K|1M|2M|4M|8M|16M`) or **Keep Engram scales in RAM** (`--engram-resident-scales auto|on|off`, also accepts `true`/`false`/`1`/`0`). `off`/`0` disables row caching independently of scales (`K` = 1,024, `M` = 1,048,576). DeepSeek Auto uses [1M rows + disk scales (~0.57 GB)](dsv41-memory.md#engram-host-ram) and is the only arch offering **On (1.5 GB)** for resident scales. Hy4 Auto uses 1M rows (~0.84 GB) at ≥48 GiB RAM (off below 48 GiB) with 2M/4M/8M overrides. Qwen4 with PLE offers 256K–4M ([qwen4-arch](qwen4-arch.md)). Also works with `sushi kld` and `sushi memory-bill`. Precedence: CLI flag (including explicit `auto`) > `model-settings.json` > legacy env > Auto.
- **Legacy MLX `1.x` opt-outs (removed in `2.0`):** `--ds41-mlx-engine` (`ds41_cooler: false`) and `--qwen-mlx-engine` (`qwen_cooler: false`) fall back to legacy MLX if Sushi Cooler misbehaves (report issues at <https://github.com/beamivalice/sushi/issues/new>). Refused by other models.

### Common flags

- **Prefix cache:** `--prefix-cache-disk <size>` (default on, capped at `20GB` via `min(32 × ctx × bytes/tok + 2GB, 20GB, free − 4GB)`, stored in `~/.sushi/kv-cache`; `0`/`off` disables). `--prefix-cache-mem <size>` enables RAM retention (default off). Also configurable via `prefix_cache_disk_gb` / `prefix_cache_mem_gb` (precedence: CLI > per-model > `server` > default) and accepted by `sushi memory-bill`. Restore points are saved every 8,192 tokens (4,096 on Mistral 5) and at prompt end — raise `--prefix-cache-disk` for 1M contexts (~0.9 GB DeepSeek, 7–14 GB points + 16 GB rows Qwen, 24 GB GLM).
- **Concurrency & KV cap:** `--max-concurrent N` (or `max_concurrent` per-model / `server`, default `1`) and `max_kv_tokens` (shared token cap across active and RAM-cached requests; empty = unlimited). Clamped to each architecture's batch ceiling:
  - **Qwen4 / Qwen3.8:** `64` NAX / `16` SIMD on Cooler (`16` legacy MLX)
  - **DeepSeek-V4.1:** `64` NAX / `16` SIMD resident on Cooler, or `streamedRowsCap` when streamed (`1` legacy MLX)
  - **Mistral 5:** `64` NAX / `16` SIMD resident, or `streamedRowsCap` when streamed
  - **Hy4-Flash & Step-5:** `16` resident, or `streamedRowsCap` when streamed
  - **GLM-5.3-Flash & MiMo-V2.6-Flash:** `4`
  *(On streamed Cooler loads, `streamedRowsCap` budgets `top_k + (3 * top_k * ((experts -| slots) -| top_k)) / experts` cached slots per row to preserve working-set reuse; tight caches stay at `1`.)*
- **SSD KV offload (experimental):** `--kv-offload on|off` (default `off`; `server.kv_offload`) and `--kv-offload-dir <path>` spill KV pages to SSD on Qwen4, DeepSeek-V4.1, Step-5, and Mistral 5.
- **Wired pinning:** `--wired auto|on|off` (default `auto`: `mlock` what fits, warn if `vm.user_wire_limit` caps it; `on` refuses on failure) and `--wired-margin-gib <0..32>` (default `0` = auto).
- **Prefill chunk bounds:** `--prefill-chunk-max` and `--prefill-chunk-min` (`prefill_chunk_max` / `prefill_chunk_min`) each take **`512`, `1024`, `2048`, `4096`, `8192`, or `16384`** rows (any other value refused; removed `--prefill-chunk` is refused by name). Max defaults to `2048` on DeepSeek-V4.1 Cooler (`8192` on `>= 384 GiB` RAM or legacy MLX), `4096` on Qwen4 / Hy4-Flash / Step-5, `8192` on Mistral 5, and `2048` on GLM / MiMo; min defaults to `512`. Static-bill Cooler loads (Qwen4, DeepSeek-V4.1, Hy4-Flash, Step-5) fix one chunk at load; off-ledger models (Mistral 5, GLM, MiMo) step down adaptively when KV tightens. Equal bounds pin the width.
- **Metrics:** `--no-metrics` disables `/metrics`, `/metrics.json`, and dashboard charts (on by default; `--metrics` is accepted as a no-op).
- **Thinking & effort:** `--preserve-thinking on|off` (`off` keeps only the latest turn's thinking). Per-turn effort (`reasoning_effort` / `chat_template_kwargs.reasoning_effort` on Chat Completions, `reasoning.effort` on Responses, `output_config.effort` on Messages, `generationConfig.thinkingConfig.thinkingLevel` on Gemini) can change mid-conversation while preserving prefix-cache correctness (except `thinking = off` with `LoopCD-Hidden` armed on Qwen4/DeepSeek).
- **Looped reasoning:** `--loop`, `--no-loop`, `--loop-depth`, `--loopcd-omega`, `--loopcd-ref`, `--loop-exit-cos` run Cooler-native multi-pass reasoning on Qwen4-35B-A3B, Qwen3.8-Flash-Next, and DeepSeek-V4.1-Flash STQ/BF16 packs ([usage-loop](usage-loop.md)).

## Coding agents

With the server running, `sushi launch <agent>` configures and starts `claude`, `pi`, `omp`, `opencode`, `dsh` (DeepSeek Harness), `codex` (alias `chatgpt`), `grok`, `hermes`, `zcode`, or `agy` (Antigravity CLI):

```bash
sushi launch omp
```

- `pi`, `omp`, `codex`, `grok`, `hermes`, and `zcode` use isolated homes under `~/.sushi/<agent>/`, leaving your regular config untouched.
- `dsh` adds `--patch "$HOME/.sushi/dsh/patch.yml"` on top of `~/.dsh`.
- `agy` passes `--settings "$HOME/.sushi/agy/settings.json"` with `GOOGLE_GEMINI_BASE_URL` and `GEMINI_API_KEY` (and forwards `--think <word>` to `--effort <word>`), leaving `~/.gemini/antigravity-cli/settings.json` untouched.
- `claude` and `opencode` configure via environment variables (`opencode` also accepts `--think <word>` and `--persist`).
- Pass `--print` to write config files and print the launch script without executing it; arguments after `--` pass through to the agent.

Agents bring their own tools and `sushi` returns every tool call the model emits; `sushi run --tool on` and the WebUI chat tool button apply only to sushi's built-in chat.

**Hermes Agent manually:** Run `hermes model` → "Custom endpoint (enter URL manually)" → base URL `http://127.0.0.1:12345/v1`, blank API key, Enter through the rest. Hermes requires at least 64,000 context tokens — pass `--ctx-size 65536` or higher if auto-context lands below it.

## Troubleshooting

- **Experts stream on a Mac that should hold the pack resident** (`slots/layer` below the pack's expert count, or `[wired] N MB left unwired (errno=35, EAGAIN ...)`): check `sysctl iogpu.wired_limit_mb vm.global_user_wire_limit vm.user_wire_limit`. Raise all three together (reset on reboot):
  `sudo sysctl iogpu.wired_limit_mb=<mb> vm.global_user_wire_limit=<mb*1048576> vm.user_wire_limit=<mb*1048576>`.
