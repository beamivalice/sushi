# Changelog

sushi began as a fork of [mlx-serve](https://github.com/ddalcu/mlx-serve) and was detached from it on 2026-09-17 at
mlx-serve commit `ef5e667` (two commits after mlx-serve v26.9.4). This file covers sushi's own changes since then;
earlier history is mlx-serve's, in that project's changelog.

## Unreleased

- Fixed Hy4.1-Flash and Engram edge cases: enforced `u32` Engram row bounds across hash/table/config loaders (including DeepSeek-V4.1), added follower request OOM map rollback, rolled back `row.spans` before reset on packed-prefill error unwind across Hy4.1-Flash/DeepSeek-V4.1/Mistral 5, billed actual BF16/i8 Engram row bytes in Hy4.1 macro staging, deduplicated shadowed unindexed shard entries across `CheckpointCatalog` walks, and generalized Hy4.1 vision warm-up patch alignment and per-projection codec coverage.
- Fixed `CoolerSched` to pass `GroupCost` into `slotMaxDraftsForGroup` on `B=7` grouped drafters (Mistral 5 MTP and Hy4.1-Flash DFly2.1), made `gen-metallib` CAS publishing atomic via sibling temp files + rename, and republished `tiers_declined` in `rearmDeclinedTiers` when disk decline clears without arming.
- Fixed `repack_stamp.stampPack` to preserve and union existing `pack_revision.unstamped` entries across partial reruns, preserved optional `folded_trunk.safetensors` 404 skips across 401 anonymous retries in `loop_download`, hardened `SafetensorsSource` against path traversal, OOM leaks, and unchecked size/offset overflow (sanitizing `/` in Engram shard names), and registered missing Hy4.1 bento/runtime errors in `err_name.Known`.
- Fixed prefix-cache and text edge cases: checked full record bounds and tail token in `respellMatchSegmented` partial-run guards, staged `sliceRowHolderOntoLean` rollback, synced `snapshot.step` and refused unknown-boundary multimodal trims in prefix-cache eviction/commit, added `pg >= max_pages` bounds checking to `kv_offload.Manager.replaceSealedPageWithTail`, normalized `-0.0` in `json_schema.writeCanonical`, and stripped stray `\uE002`/`\uE003` sentinels in `webui/js/markdown.js`.
- Fixed Qwen4 macro-command eligibility to require `st.lora == null` (matching the macro forward path) and restored forward-counter/checkpoint rollback on error unwind across Qwen4, Mistral 5, and Hy4.1-Flash macro prefill.
- Fixed Mistral 5 `routedLatentPartial` and speculative `asyncEval` unwind paths to synchronize pending GPU work before freeing scratch buffers.
- Fixed Qwen4 and DeepSeek-V4.1 vision-tower staging to bound chunk peak allocation and aligner-first batching, and guarded DeepSeek-V4.1 image patch/RGB decode against integer underflow and OOB buffer writes.
- Fixed env-var tensor-parallel detection (`resolveRankSize` / `MLX_WORLD_SIZE`) across DeepSeek-V4.1, Mistral 5, and Qwen4 billing, pipeline, drafter, and flag paths so TP sizing stays active without explicit CLI flags.
- Fixed `group_sched.restoreEnd` to evaluate pool free bytes after shrinking held state, `LeaderGateway` `GroupVerifyGuard` to forward live round stamps on finish, and static-TP reconnect to reset parked seats even with empty prefix-cache entries.
- Fixed bracket-style `[THINK]`/`[/THINK]` closing in `request_policy.thinkMarkersAtomic` and `generation_stream.continueAfterThought`, and forwarded `prediction_ids` on non-streaming requests.
- Accepted HTTP connections disable Nagle (`TCP_NODELAY`), so small SSE token frames are no longer delayed by the kernel.
- Mistral 5 Tekken v15 tokenizers reuse verified special-token boundaries across growing multi-turn prompts instead of re-encoding the whole prompt each turn.
- DeepSeek-V4.1 lookup-only drafting scans long prompt 3-gram/2-gram consensus windows directly in 8-lane chunks instead of token-by-token history access.
- Mistral 5 MoE mix-norm passes its epsilon as a function constant instead of uploading a scalar tensor every layer.
- `POST /v1/prefix-cache/clear` accepts optional `"tier": "all" | "ram" | "ssd"` (`ClearTier`) to clear RAM/parked/vision caches and SSD prefix-cache namespaces independently.
- Concurrent requests with long matching prompts can reuse one prefill through the SSD or RAM prefix cache without waiting for the first reply.
- SSD prefix-cache restores stage multi-slice `>= 64 KiB` pack runs through 16 KiB-aligned `pread` windows (capped at 2 MiB per worker) and keep up to `max_open_packs = 64` pack descriptors open to stay on Darwin's `F_NOCACHE` DMA fast path.
- Hy4.1-Flash wide NAX range prefill (`rows >= 64`) hands off `q_lat` and `u_lat` in BF16 and uses `KT = 16` in `sushi_hy4_attn_range_bf16` to cut threadgroup SRAM and register pressure.
- Streamed Mistral 5 ragged-expert fills read weights directly into slot slabs and decode scales four codes per byte; overflowing prefill routes overlap the overflow fill with the first hit wave's compute.
- DeepSeek-V4.1 macro prefill writes each expanded MoE stream directly into its fixed sub-batch buffer when sole, skipping the arena-to-fixed copy.
- Mistral 5 prefill scratch billing now charges alternating GDP + MoE pool retention (`raw + raw / 2`) when both blocks exist, and per-request/adaptive chunk selection enforces `prefill_chunk_cap` (with the warm floor rung admitted whenever headroom fits) to prevent `8192`-row chunk overshoot on tight 128 GB Flash-422B resident loads.
- Mistral 5 now bills the MTP gate scratch under SSD KV offload so offloaded loads do not under-bill.
- DeepSeek-V4.1 and Hy4.1-Flash seated `restoreEnd` defers its synchronous GPU drain and pool trim while another seat is active unless `restoreEnd` drops still-held state.
- Mistral 5 Flash fills G17 attention index tiles for wide prefill above 524,288 tokens.
- Hy4.1-Flash can opt into packed text prefill on a single GPU with resident experts using `SUSHI_HY4_PACKED_PREFILL=1` (covering >64K restored contexts up to 1,048,576 tokens with periodic batch logging).
- **Hosts can send images**: `libsushi_engine.dylib` now serves images for every model with a vision tower (Qwen, DeepSeek-V4.1, Mistral 5, Hy4.1-Flash), so a host such as mlx-serve gets vision on Sushi packs. The tower loads only while it encodes.
- Chat Completions clients can set `keep_tool_prefix: true` to preserve the prompt prefix when disabling tool calls for a summary.
- BMP images stored top row first are no longer refused as unreadable.
- Vision requests whose images fit one decode window reuse the pixels decoded for prefix keying instead of decoding the files twice.
- Streamed Mistral 5 prefill and miss-heavy decode overlap expert fills with latent and shared-expert projections.
- Loop adapter downloads now report failure after staging cleanup finishes, so an immediate retry can safely reuse the folder.
- **Hosts can run Hy4.1-Flash again**: the release `libsushi_engine.dylib` builds `hy4flash` (with `coolerGap` cleanly refusing non-STQ/BF16 packs at `probe()`), so a host such as mlx-serve serves Hy4.1-Flash STQ/BF16 packs and falls back cleanly on unsupported formats.
- The test suite builds the adaptive prefill check and runs the planning, attention and precision checks on M3 Ultra.
- Bento supports optional FP32 WAVA and beam search for PAIR1 W18, with unchanged defaults for v2 and v3.
- Bento speeds up dense PAIR1 W18 encoding by sharing a lookup table across tiles and keeping the same packed output.
- Bento and Sushi now support `pair1-w18-v3` for routed experts from K2 through K5, including mixed rates.

- `bento quant --codebook pair1` now covers K1 to K5 and selects W18 from K3, while `verify` and `dequant` still read v1 tensors.
- **STQ routed MoE prefill on M5 Max (`#1481`, `@Cuteshy`)**: sparse routed experts stay on lossless F16/bf16 (pair-major always, pack-order below 32 tokens/expert), with routed INT8 only at or above that floor.

## v2.0.0-preview2 — Hy4.1-Flash STQ, B=8 DSpark & SLRU Expert Streaming (2026-12-25)

![Hy4.1 Flash on Sushi](https://raw.githubusercontent.com/beamivalice/sushi/main/docs/assets/hy41-flash-banner.jpg)

### 1. Hy4.1-Flash STQ Packs (64 GB & 96 GB+ Macs)

Full native Apple Silicon support for [Tencent's Hy4.1-Flash](https://huggingface.co/tencent/Hy4.1-flash) on both M5 (NAX) and M1–M4 Macs, with DFly2.1 speculative decoding, vision input, SSD-streamed Engram tables (`60.2 GB` kept off RAM, `0.45 GB` default RAM row cache), WebUI dashboard controls, and `bento` packing:

- **[Hy4.1-Flash-Sushi-STQ (4bpw)](https://huggingface.co/beamster/Hy4.1-Flash-Sushi-STQ)** (`135.9 GB` on disk, fits `96 GB+` Macs, 8-cat KLD `0.01523` / `97.02%` top-1): `sushi pull hy4.1-flash:4bpw`
- **[Hy4.1-Flash-Sushi-STQ-2.25bpw](https://huggingface.co/beamster/Hy4.1-Flash-Sushi-STQ-2.25bpw)** (`104.8 GB` on disk, fits `64 GB+` Macs, 8-cat KLD `0.07210` / `93.07%` top-1): `sushi pull hy4.1-flash:2.25bpw`

### 2. `@STRML`'s New DeepSeek-V4.1 `B=8` DSpark Drafter

Retrained 8-token DSpark drop-in for **[DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw)** ([PR #3](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw/discussions/3)), paired with Sushi's new grouped `5 ↔ 8` speculative draft ladder (`+4.6%` code decode and `+2.9%` prose decode at `b=1` with `0` KLD change on the target model).

- **How to download:** Run `sushi pull deepseek-v4.1-flash:2.7bpw` (or click **Update** in the WebUI Models page). Existing pulls only download the 4 updated files (`478.7 MB` total — all 40 main layers and Engram shards stay untouched).
- **How to use:** Launch `sushi serve` (or select the model in the WebUI) as usual — Sushi detects `block_size=8` automatically and enables the wider speculative ladder with no extra flags needed.

### 3. Expert Streaming Optimization (2-Segment SLRU — `@odokododok`)

Replaced plain LRU with **2-segment SLRU eviction** (75% protected / 25% probationary, configurable via `SUSHI_EXPERT_CACHE_POLICY=slru|lru`) across DeepSeek-V4.1, Qwen4, and Mistral 5. New experts and prefetches enter the probationary segment and only promote to protected on a repeat hit, so long prefill scans no longer flush hot decode experts (`+7.8%` post-scan decode speed and `-11.3%` SSD reads on streamed Mistral 5 Nano, with `-5.1 GB` fewer total SSD reads across multi-turn sessions).

### Other Highlights

- **Memory pressure & stability fixes**: Disabled macOS file caching on prefix-cache pack files to eliminate 36–57 GB of phantom RAM growth during long sessions across all models, fixed Mistral 5 KV memory spikes and long-prefill GPU limits, restored live WebUI setting hot-swaps without reloading models, added `--ssd-prefetch auto`, and landed over 130 bug fixes across serving, prefix caching, KV offload, WebUI, MCP Board, and `bento`.
- **Zero-MLX 2.0 foundation**: Builds on the 2.0 zero-MLX Cooler engine (zero C++ or Homebrew runtime dependencies, symmetric `sushi-int8` KV cache, macOS 26.2+) supporting Hy4.1-Flash, DeepSeek-V4.1, Mistral 5 (NemoChonk Nano & Flash), and Qwen4 / Qwen3.8-Flash-Next. Legacy 1.x models remain available side-by-side via `brew install beamivalice/tap/sushi@1`.

### Performance (M5 Ultra 80-core, 256 GB)

| Pack | Code Prefill (4k → 128k tok/s) | Code Decode (4k / 16k / 64k / 128k tok/s) | 8-cat KLD (to-EOS) |
|---|---|---:|---:|
| **Hy4.1-Flash STQ 4bpw** | 2,541 – 3,590 | 193.9 / 190.1 / 145.4 / 163.1 | 0.01523 (97.02% top-1) |
| **Hy4.1-Flash STQ 2.25bpw** | 2,945 – 3,627 | 212.9 / 190.3 / 154.6 / 165.8 | 0.07210 (93.07% top-1) |
| **DeepSeek-V4.1-Flash-1214 2.7bpw** | 4,700 – 6,019 | 225.7 / 155.6 / 154.7 / 124.1 | 0.07797 (92.49% top-1) |
| **Qwen3.8-Flash-Next 4bpw** | 4,912 – 5,631 | 293.2 / 227.9 / 272.1 / 204.9 | — |
| **NemoChonk-Nano-95B (lossless)** | 4,518 – 6,119 | 369.0 / 416.7 / 398.9 / 370.8 | 0.00757 (96.88% top-1) |
| **NemoChonk-Flash-422B 2.4bpw** | 1,536 – 2,271 | 127.5 / 131.4 / 132.1 / 125.6 | 0.06329 (93.77% top-1) |

- **Thanks**: `@STRML`, `@odokododok`, `@ViRb3`, `@rdbell`, `@Cuteshy`, `@jasontitus`, and `@ashe-wb`.

---

## v2.0.0-preview1 — Zero-MLX Cooler Engine, `sushi-int8` KV Cache, Non-NAX / HSA-Spec & DeepSeek-V4.1 Prefill Speedups (2026-12-24)

### Highlights

- **`sushi-int8` KV Cache — Symmetric 8-Bit Integer, Group Size 16 (`#1439`, `#1448`)**:
  - **Replaces legacy 8-bit affine (`gs=64`) with `sushi-int8` (symmetric 8-bit integer, group size 16, zero bias, `576 B/tok` / `432 B/tok`)** across Qwen4 (`moe` + `exp`), Mistral 5 (`Nano` / `Flash`), and opt-in DeepSeek-V4.1 (`--kv-quant 8`, bypassing FP4 QAT math).
  - **Shared `unpack_f16` kernel path** runs fast on both Apple M5 NAX and M1–M4 non-NAX hardware, hardened across disk prefix restore, Qwen4 probes, and DeepSeek-V4.1 offload gates (`#1448`).
- **Community Speedups by `@odokododok` (`#1369`, `#1370`, `#1371`)**:
  - **Head-less Lookup Speculation (`HSA-Spec`) & EV-ZMSC lossless tail-clamping** for DeepSeek-V4.1 `--no-mtp` (`#1371`).
  - **Non-NAX 32-TG `simdgroup_matrix` MLA decode, bit-exact indexer & EXL3/Trellis SMAT thresholds** for M1–M4 Macs (`#1370`).
  - **64-bit funnel-shift PAIR1 unpack** replacing `rotate()` (`#1369`).
- **DeepSeek-V4.1 Prefill Speedups by `@STRML` (`#1416`, `#1423`)**:
  - **Fused single-plane MoE gate, decoded `engram.wkv`, and `>=256 GiB` default Engram 4M + resident scales** for `+6.6–7.6%` faster cold prefill (`#1416`).
  - **Hoisted indexer projections, cached FP4 KV hoist, widened 64K stream tile, and lowered `emit_ids` cutoff** (`#1423`).
- **Zero MLX, Zero C++, Zero Homebrew Runtime Dependencies (`#1385`–`#1403`)**:
  - Removed all MLX submodules, `libmlx` / `libmlxc` / `libc++` linkage, `mlx.metallib`, and legacy MLX runtime fallbacks. `sushi`, `bento`, `sushibar`, and `libsushi_engine.dylib` link strictly against Apple system frameworks (`Metal`, `Foundation`, `CoreFoundation`, `IOKit`, `IOSurface`, `AVFoundation`, `CoreMedia`, `CoreGraphics`, `ImageIO`, `libSystem`, `libobjc`).
  - Pure-Zig WebP decoder (`src/webp/`) replaces external `libwebp` / `libsharpyuv`. Requires macOS 26.2+ on Apple Silicon.
  - **Supported Architectures (100% Native Cooler)**: `Mistral 5` (NemoChonk Flash / Nano — STQ & Lossless MXFP4), `DeepSeek-V4.1`, and `Qwen4` (STQ, including `Qwen3.8-Flash-Next`). Step-5 extracted and parked on branch `feat/step-5` (`#1456`). Legacy 1.x users (`GLM-5`, `MiMo-V2`, `HY-V4`) can install `sushi@1` (`sushi1`) side-by-side via `brew install beamivalice/tap/sushi@1`.
- **Metal 4 NAX & Shared Kernel Upgrades (`#1382`, `#1435`–`#1438`, `#1455`)**:
  - Natural DeepSeek-V4.1 `NVFP4 → half` (`unpack_f16`, zero BF16 hoist, zero-alloca split-K/decode, `#1435`), shared Metal 4 NAX prefill router `sushi_router_pf_nax` across DSv4.1 / Mistral 5 / Qwen4 (`#1436`), single-CB GPU indirect-dispatch MTP (`#1437`), per-row `verify_ms_by_rows` / `SUSHI_REP_STAGE` telemetry (`#1438`), and partial miss-only settle redo on shared-LoRA streamed layers (`#1382`, `@jasontitus`).
  - Added precompiled `fractional_q4_gs256` (QAD INT4) kernels and common `dense_linear.zig` shim (`#1455`).
- **Bento Quantizer & Parallel 32-Unit Build (`#1404`–`#1434`, `#1444`)**:
  - Bento P1 post-LDLQ exact FP16 H-weighted `svh` refit + P2 outlier-tile `g_scale` & FP64 Cholesky guard (`#1444`, `-13%..-23%` excess KLD on Qwen4-35B GDN).
  - Split `sushi`, `bento`, and `libsushi_engine.dylib` into `32` isolated parallel `.o` compile units enforced by `unit-closure` and `units-budget` (`<= 1.35 MiB` per unit) in `tests/hermetic_guards.sh`.
- **Hardening & Community Fixes (`#1373`–`#1381`, `#1400`–`#1401`, `#1417`–`#1426`, `#1445`–`#1449`)**:
  - MediaEncode init fix stopping SIGSEGV on media requests (`#1449`, `@STRML`), Hugging Face cache snapshot settings persistence (`#1380`, `@ViRb3`), Mistral 5 decode-end GDP/SSM restore points (`#1373`, `#1378`), board worker stale-error cleanup (`#1379`), joined speculative bandwidth accounting (`#1381`), and 50+ DeepHunt & SplitHunt seam, Metal 4 residency, prefix-cache, and KV-offload fixes (`#1400`, `#1401`, `#1417`–`#1426`, `#1445`–`#1448`).

---

## v1.11.2 — Adaptive Expert Streaming, Composable Budgets, PAIR1 Roofline & Sushi 2.0 Deprecations (2026-12-21)

![Sushi v1.11.2 Expert Streaming WebUI](https://raw.githubusercontent.com/beamivalice/sushi/main/docs/assets/webui-expert-streaming.png)

### Highlights

- **Adaptive Expert Streaming & Composable Memory Budgets (`#1333`, `#1312`, `#1287`, `#1320`)**:
  - **Composable `--weight-budget-gb` + `--memory-budget-gb`**: Separate expert-cache / weight cap from total RAM budget with a monotonic prefill-chunk solver (raising RAM never shrinks chunk size) and a **live stacked Memory Split bar** in WebUI Models/Settings showing Resident weights, Expert cache slots, and KV/prefill reservation in real time.
  - **Closed-loop `--expert-cache-bias auto`**: Walks router cache bias dynamically from observed decode hit rates (replaces the old static `auto -> medium` alias; `-7.8%` SSD reads at higher throughput).
  - **Adaptive `--ssd-prefetch auto`**: Dynamically regulates SSD read-ahead credit from live hit/waste/late claim outcomes.
  - **Live Effective Memory Bandwidth chart**: New Dashboard time-series panel plotting live GB/s against SoC peak alongside SSD Read GB/s.
- **New Pack & Unified PAIR1 / Metal 4 Kernel Roofline (`#1358`, `#1359`, `#1332`, `#1336`, `#1340`, `#1346`, `#1328`)**:
  - **`nemochonk-nano:2.75bpw`** (`48 GB` STQ pack) added to `sushi list` / `sushi pull`; `:fast6` renamed to `:lossless` (`#1326`).
  - **Unified 4-group PAIR1 + Metal 4 NAX kernels**: Chonk Nano 2bpw **`+12.3%` NAX prefill** (`3,348 → 3,760 tok/s` on M5 Max, `4,804 → 5,393` on M5 Ultra), Chonk Nano 2.75bpw **`+6.0%` decode / `+10.9%` prefill**, Chonk Flash 2.4bpw **`+2.7%` decode / `+13.0%` prefill**, and DSv4.1 PAIR1 unified 4-group decode + `16×32×32` F16/INT8 NAX prefill (`+1.2%` decode M5 Max, `+4.7–5.9%` prefill / `+2.6%` decode M5 Ultra, `+4.4%` non-NAX decode).
  - **Non-NAX (M1–M4) & serving speedups**: Bit-exact non-NAX Mistral 5 speedups (`#1324`, `#1346`), batched DSA wave kernels & fused `gate_logits_router` (`#1336`), fused grouped greedy MTP verify (`#1340`), DSv4.1 parallel `rejectionVerdict` / `markovRowMasked` (`#1328`), and `23.4×` faster cold `dsv41-plan` (`#1282`).
- **80+ Bug Fixes & Hardening (`#1329–#1343`, `#1347`, `#1349`, `#1351`, `#1353`, `#1354`, `#1356`, `#1360`)**:
  - Full 80-bug hardening sweep across Core, Mistral 5, Qwen4, and DeepSeek-V4.1.
  - Mistral 5 lean prefill & turn restore points (`#1351`, `#1356`), DSv4.1 sole pre-media anchor preservation (`#1353`), Vision host-RAM LRU cache (`#1354`), Qwen4 `--kv-offload` `PlanEscape` root-cause fix (`#1349`), EXL3 group-2 GPU-generation selection (`#1338`), embedded Mistral 5 guest dylib (`#1330`), live RAM prefix-cache checkpoint setup with `static_ledger` safety, and zero-late-compile Mistral 5 warmup (`#1360`).
- **Bento Upgrades (`#1322`, `#1355`, `#1357`)**: 5-layer `src/bento` restructure with split `bento_tune.o`, `--rates` / `--floor-max-frac` full PAIR1 grid for `pack-mistral5-stq`, and `--eigen-swa` spectral tail-EMA for `bento tune`.

### Deprecation Notice — Preparing for Sushi 2.0 (`#1344`)

> **Heads up:** `v1.11.2` introduces deprecation warnings across the CLI, API, and WebUI for legacy MLX-backed architectures and packs that will be **removed in Sushi 2.0** as Sushi completes its move to a 100% native Cooler engine:
> - **Deprecated model families (removing in 2.0):** `GLM-5` / `GLM-5.x`, `MiMo-V2`, `HY-V4`, and legacy `DFlash2` drafters.
> - **Deprecated pack formats (removing in 2.0):** Legacy MLX-only affine / MXFP4 Qwen4 packs (switch to Cooler-native `STQ` packs).
> - **Supported in Sushi 2.0 (100% native Cooler):** `Mistral 5` (NemoChonk Flash / Nano — STQ & Lossless MXFP4), `DeepSeek-V4.1`, `Qwen4` (STQ), and `Qwen3.8-Flash-Next` (STQ).

- **Thanks**: `@fastumkruk`, `@STRML`, `@ViRb3`, `@nenarek`, `@GenkaOk`, `@iChema`, `@2mawi2`, and `@ddalcu`.

---

## v1.11.1 — Mistral 5 STQ (`Nano 2bpw` 32 GB & `Flash 2.4bpw` 128 GB) & M1–M5 Speedups (2026-12-19)

### New Mistral 5 STQ Packs

- **[NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2bpw](https://huggingface.co/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2bpw)** (`26.99 GiB`, `32 GB+` Macs — resident on 48 GB / 36 GB `--no-vision`, streamed on 32 GB): `sushi pull nemochonk-nano:2bpw`
- **[NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw](https://huggingface.co/beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw)** (`111.77 GiB`, `128 GB+` Macs — `~39 tok/s` streamed on 128 GB, resident on 192/256 GB, E2E KL-tuned `0.0635` KLD / `94.1%` top-1): `sushi pull nemochonk-flash:2.4bpw`

### Highlights

- **M1–M4 (non-NAX) & M5 (NAX) Mistral 5 speedups**: Rebuilt non-NAX prefill & decode kernels (`simdgroup_half8x8`, N-tiled `FAST6` pre-dequant FP16 GEMM, `G1_SG8X8_F16` `M=2..8`, single-pass `PAIR1` `rem=1..8` + `read2_wide` + 4-way decode `w2` Split-K, coalesced wide-residual/`sparse_mqa`) and M5 NAX kernels (14-rate `PAIR1`, single-SG `0 B` TG / `0`-barrier `decode`/`int8`, compact `int8` mid + 2-way `w2` Split-K, `M5NaxWindow::read4`, `FAST6` NAX `M=2..3` BF16 `sg8x8`, zero-spill bit-exact `gate_logits`, batched speculative GDP trace).
- **STQ streaming, KV offload & auto cache bias**: Native Cooler SSD expert streaming & SSD KV offload (`--kv-offload on`) for `PAIR1` STQ packs, per-bracket `--expert-cache-bias auto` (`low`/`medium`/`high`/`max`) across CLI & WebUI, WebUI model delete, Mistral 5 thinking-effort controls, and a pure-Zig WebP decoder (zero Homebrew `libwebp`).
- **Universal Metal 4 NAX `bento tune`**: Unified E2E KL tuner across DeepSeek-V4.1 and Mistral 5 with ragged super-batching, multi-host DP, 4–6× faster packing, and >2 GiB chunked shard I/O.
- **Key fixes**: 0% prompt cache match under `--kv-offload on` (`#1198`), `--memory-budget-gb` wide-arena billing (`#1207`), 92K+ DSA pool trim & warm-chunk cap, `mistral_common` v15 chat/tool parity, and zero late compiles across NAX & non-NAX.

### Performance (`llmprobe` 8k–128k Triage — Real M1 Max & M5 Ultra 80c NAX / Non-NAX)

| Pack & Hardware / Mode | Decode | Prefill | `spec:pred` | 8k (dec / pre) | 32k (dec / pre) | 64k (dec / pre) | 128k (dec / pre) | Prefix Cache |
|---|---:|---:|---:|---|---|---|---|---|
| **Nano STQ 2bpw** (**M1 Max**) | **`55.0`** | **`495`** | **`94.1`** | `48.2` / `511` | `48.7` / `486` | `43.9` / `442` | **`33.6` / `289`** (`453.9s`) | — |
| **Nano STQ 2bpw** (M5U NAX) | `187.1` | `5,763` | `241.6` | `194.9` / `5,895` | `216.5` / `5,751` | `203.8` / `5,531` | **`189.7` / `5,095`** (`25.7s`) | `52.2×` (`33 ms`) |
| **Nano STQ 2bpw** (M5U Non-NAX) | **`218.7`** | `2,318` | `338.3` | `182.3` / `2,356` | `188.8` / `2,336` | `171.1` / `2,294` | **`170.2` / `2,204`** (`59.5s`) | `101.7×` (`42 ms`) |
| **Nano MXFP4** (M5U NAX) | `199.1` | `5,934` | `333.5` | `184.6` / `6,146` | `205.3` / `5,993` | `166.2` / `5,769` | **`164.5` / `5,297`** (`24.7s`) | `38.6×` (`43 ms`) |
| **Nano MXFP4** (M5U Non-NAX) | `210.7` | `2,089` | `343.7` | `211.4` / `2,141` | `168.8` / `2,124` | `192.7` / `2,090` | **`181.4` / `2,014`** (`65.1s`) | `105.1×` (`45 ms`) |
| **Flash STQ 2.4bpw** (M5U NAX) | **`84.4`** | `1,923` | `99.7` | `76.5` / `1,952` | `72.3` / `1,914` | `72.2` / `1,858` | **`76.8` / `1,741`** (`75.3s`) | `73.7×` (`70 ms`) |
| **Flash STQ 2.4bpw** (M5U Non-NAX) | **`91.7`** | `652` | `158.2` | `76.0` / `657` | `79.2` / `655` | `75.8` / `647` | **`74.7` / `629`** (`208.3s`) | `187.9×` (`81 ms`) |
| **Flash MXFP4** (M5U NAX) | `80.6` | `1,968` | `168.7` | `76.7` / `2,018` | `92.0` / `1,987` | `73.6` / `1,931` | **`83.5` / `1,810`** (`72.4s`) | `61.8×` (`81 ms`) |
| **Flash MXFP4** (M5U Non-NAX) | `80.3` | `587` | `148.3` | `80.0` / `595` | `71.5` / `594` | `85.4` / `588` | **`79.8` / `574`** (`228.5s`) | `201.0×` (`84 ms`) |

*M1 Max `Nano STQ 2bpw` (`median of 3`): `61.1 tok/s` decode / `507 tok/s` prefill at `4.2k`, `58.0 / 511` at `16.3k`, `51.2 tok/s` `spec:novel`, scaling cleanly all the way to `131.1k`. M5 Ultra 80c `sushi bench`: Flash STQ 2.4bpw NAX hits **`99.0 / 98.2 tok/s`** Code 4k/16k MTP (`153.3 tok/s` agg at `c=4`), Non-NAX **`125.8 tok/s`** Code 4k MTP, and **`39.0 tok/s`** streamed under `--memory-budget-gb 96` (128 GB Mac sim).*

- **Thanks**: `@DarkJoney`, `@avion23`, `@fastumkruk`, `@ddalcu`, `@STRML`, `@2mawi2`, `@lin16303`, `@cdjlidian2006`, `@nmqanh`, and `@aartiles`.

---

## v1.11.0 — Mistral 5 (Nano & Flash), Faster DeepSeek 4.1 & Parallel Pulls (2026-12-18)

- **Native Mistral 5 / NemoChonk support (`Nano-95B` & `Flash-422B`)**: Full Apple Silicon Cooler support and one-command `sushi pull` / `sushi list` / WebUI catalog registration for both `NemoChonk-Nano-95B-A7B-Preview-Sushi` (`49.05 GiB`, `64 GB+` recommended, `sushi pull nemochonk-nano`) and `NemoChonk-Flash-422B-A24B-Preview-Sushi` (`179.77 GiB`, `256 GB+` recommended — 65.3 GB smaller than uncut, `sushi pull nemochonk-flash`), including hybrid GDP/DSA attention, dead-pruned ragged `MXFP4` routed experts with one-shot `MXFP4 → INT8 NAX`, `FAST6-G1` dense trunk, `FAST8` embeddings/head and Pixtral 30L Vision tower, native Tekken v15 tokenization (`low`/`high`/`max` reasoning effort and v15 tool calling), continuous batching (`c=1..16`), Grouped MTP speculative decoding (`180.2 tok/s` Nano / `88.9 tok/s` Flash solo, `361.7` / `155.1 tok/s` aggregate at `c=4` on M5 Ultra 80c), Cooler SSD expert streaming, and standalone `bento` packing.
- **DeepSeek-V4.1-1214 stability & M5 verify speedups**: Adds a zero-runtime-tax non-BOS 22-expert guard fixing short-prompt output collapse on `DeepSeek-V4.1-Flash-1214` (both on config metadata and checkpoint fingerprint), cuts speculative verify latency with 1-load `PAIR1` MoE, 4-split NAX attention, BF16 NAX `lm_head`, and `NAX_K32` multi-row EXL3 kernels, runs DeepSeek image prompts through macro prefill, restores layer-major macro Engram prefill throughput on streamed Macs, fixes the M1/M2 Engram threadgroup cap, and raises joined NAX decode up to 192 rows.
- **Parallel downloads & serving ergonomics**: `sushi pull` and the Web UI now download shards over multiple parallel connections (default 2), `sushi serve` adds `--alias` to override the served model ID, `/count_tokens` accelerates BPE tokenization with compiled integer-ID tables and lock-free memoization, `sushi update` restores 1.x `--guest-manifest` compatibility, and layer-major calibration captures `head_rows` by default.
- **Cooler, Metal & speculative hardening**: Fixes cross-thread Metal `Pass` autorelease-pool crashes, explicit `Trunk` engine-hold lifecycle symmetry, Cooler SDPA attention sinks and mixed-float matmul promotion, KV disk restore buffer cleanup, atomic `row_store` fault recovery, zero-copy `ssm_cache` transfers, resident speculative `fast_backoff` spirals, streamed cold-start DSpark backoff, PLD copy-backoff contamination, Qwen4 160K `WideFull` QSA sizing cliffs, streamed static prefill rung flips, Looped-ready WebUI pill visibility, and Tensor Parallel `TpLost` shutdown / `/health` 503 reporting; upgrades `bento` with hybrid M5 NAX Hessians, orthogonal clamped Fisher allocation, and 8-bit embedding support.
- **Thanks**: Pull requests from `@STRML` (1-load `PAIR1` MoE, 4-split NAX attention, BF16 NAX `lm_head`, `NAX_K32` EXL3 kernels, resident speculative backoff fixes, 192-row DSv4.1 joined decode, 2 MiB RDMA staging, and zero-spawn multi-wire JACCL all-reduce), `@jasontitus` (compiled integer-ID BPE and lock-free piece memo for `/count_tokens`, plus the M2 Max Engram threadgroup and streamed static prefill rung reports), `@odokododok` (DeepSeek-V4.1 image macro prefill and test hardening), and `@avion23` (DSv4.1 non-finite decode softmax guard and drafter copy guard); and issue reports / feature requests from `@huanghao-coco` (parallel `sushi pull`), `@WWDM-LLC` (`--alias` flag), `@Cianidos` (TP2 `TpLost` shutdown and `/health` 503), `@datanerdie` (Qwen4 160K `WideFull` QSA prefill), `@aartiles` (`sushi update` 1.x compatibility and 64 GB streamed DSpark backoff), `@fastumkruk` (streamed DeepSeek-V4.1 macro Engram prefill), and `@klopfer` (Looped-ready WebUI pill visibility).

---

## v1.10.0 — DeepSeek-V4.1-1214, Low-RAM Engram, Standalone Bento & M5 Speedups (2026-12-16)

Includes everything from `v1.10.0-dev1` below (experimental SSD KV offload, packed multi-request prefill, 64-row concurrency, and M5 Ultra NAX kernels) plus DeepSeek-V4.1-1214 pack support, explicit low-RAM Engram controls, standalone zero-MLX `bento`, single-dylib `mlx-serve` integration, and broad M5/streaming speedups.

- **DeepSeek-V4.1-Flash-1214 catalog & 64 GB+ recommendation**: `sushi pull`, `sushi list`, and the Web UI Available list now ship both `DeepSeek-V4.1-Flash-1214` STQ packs (`1.75bpw` recommended for 64 GB+ Macs, `2.7bpw` for 256 GB+ Macs) while retiring the older `1017` packs from auto-discovery (explicit full-repo pulls continue to work).
- **Explicit, low-RAM Engram cache controls & lossless 2-bit scales**: Replaces the hidden ~15 GB DeepSeek Engram cache default with explicit CLI flags (`--engram-cache-rows`, `--engram-resident-scales`), Web UI Advanced button groups showing exact per-model GB tradeoffs, startup RAM logging across all Engram models, and 4× lossless 2-bit scale compression (`6.14 GB → 1.54 GB`). Benchmark-verified defaults cut Engram RAM by 26× on DeepSeek-V4.1 (`15.02 GB → 0.57 GB`) and 4× on Hy4-Flash (`3.36 GB → 0.84 GB`) with zero decode penalty.
- **Standalone zero-MLX `bento` converter with zero-bubble conversion**: Splits the STQ converter into a standalone `bento` binary with Fisher-weighted LDLQ, `PAIR1-W18` / mixed-window support, INT8-aware default search, Apple Accelerate SME Hessians, indirect GPU fallback, and inter-layer double-buffering — cutting DeepSeek-V4.1 conversion time by over 2× with zero GPU bubbles.
- **Single-dylib `mlx-serve` integration**: Ships `libsushi_engine.dylib` inside the release tarball as the single unified way for `mlx-serve` to run Sushi as its native engine.
- **M5 Ultra/Max GPU, streaming & telemetry upgrades**: Adds honest Effective Memory Bandwidth (% of SoC peak) and live SSD Read GB/s telemetry in the Web UI, configurable MCP Board thinking watchdogs, layer-major macro-streamed DeepSeek prefill, P0/P1 NVMe arbitration with non-blocking two-phase prefetch, and lower-register M5 NAX / GDN / split-K attention kernels across DeepSeek-V4.1, Qwen4, and Qwen3.8-Flash-Next.
- **Hardening & formal verification**: Broad pre-release hardening across sampler/logits sanitization, prefix-cache & SSM teardown, Metal 4 queue recovery, TP handshakes, and encoder overflow/barrier guards backed by Lean 4 formal proofs.
- **Thanks**: Outside contributions from `@ddalcu` (`libsushi_engine.dylib` `mlx-serve` integration), `@STRML` (9× faster PAIR1 encoder foundations, 2-OTPT shared-NAX decode funnel, SSD-parked cache export, and TP Markov/concurrency fixes), `@odokododok` (layer-major macro-streamed DeepSeek prefill, P0/P1 NVMe arbitration, non-NAX/indexer fast paths, and host-tools build fix), and `@joshuaswarren` (REPL `/cd` folder open fix).

---

## v1.10.0-dev1 — Experimental SSD KV Offload, Packed Prefill, 64-Row Concurrency & M5 Ultra NAX (2026-12-13)

### Features & Architecture
- **Experimental SSD KV Offload (`--kv-offload on|off`, default `off`) (#848, #1016):** Engine-neutral SSD KV offload manager, slab pool, ClockRing, DiskTier `.kvp` two-FD prefix cache sidecars, async SSD I/O governor, D97 auto-billing & disk-space preflight, Zero-Event GPU-Direct `page_lut` with seamless SSD transition across Qwen4 (`qwen4_moe` + `qwen4_exp`), Step-5, and DeepSeek-V4.1, and Experimental controls in both CLI (`[Experimental]` help + runtime warning) and Web UI (Settings -> Advanced).
- **Packed multi-request prefill (`#993`, `#1002`, `#1008`, `#1016`):** Packs concurrent waiting prefill prompts (`PACKED_GROUP_MIN_ROWS=2`, DeepSeek-V4.1 up to 16k packed rows, Qwen4/Flash-Next fixed-ring support, stepped-restore safe recruitment, and automatic gating when live KV offload is active).
- **mlx-serve engine dylib:** the release tarball ships `lib/libsushi_engine.dylib`, Sushi's serve path built without MLX and exported as mlx-serve's engine table (`mlx_serve_engine_v1`), so mlx-serve can serve Qwen, DeepSeek, and Hy4-Flash packs on Sushi Cooler in its own process; it is now the only way a host runs Sushi, so `--guest-manifest` (and the tarball's `guest.json`), `--parent-pid` and the vendorable `sushi_exl3` contract (`zig build exl3-host-check`) are removed.
- **64-row concurrency & M5 NAX kernel wave (`#992–#1015`):** `GROUP=4 OTPT=2` SNAX experts, 64-row paired INT8 shared gate/up, BN=128 INT8 NAX MoE (`#1011`), 8 KiB `vqmm` TG scratch (`#1012`), dense quantized-KV split-K solo & batched attention on `hd=256` (`#1014`), GPU-core-scaled dense K-split folding (`#1015`), batched Markov draft uploads + pick-vector reuse (`#1009`), and 64-row verify/MTP planner parity.

### Reliability & Hardening
- **SSD-backed cache export after default model unload/evict:** Archives parked Cooler sessions to an unlinked temp file on SSD (up to 4 GiB) when the default adaptive model unloads or is evicted, keeping `/v1/cache/export` and `/v1/cache/rdma/offer` working while unloaded or running a non-adaptive sidecar until the model (or another adaptive model) loads.
- **Metal 4 queue recovery & multi-runtime offload hardening (#1013, #1016):** Recovers stalled Metal 4 queues, discards failed open passes on non-stall GPU faults, advances monotonic `MTLSharedEvent` watermarks cleanly across Qwen4/Step-5/DS4.1 `resetAfterAbort()`, pins production `.kvp` sidecars in `DiskTier.kvp_pins`, and fixes Step-5 warmup slot reset, joined MTP-3 pool gating, DS4.1 offload sub-tile arena growth, and auto-context load-preview parity.

---

## v1.9.3 — Metal 4 Backend, M5 Split-K NAX, 16k Prefill, Faster Streaming & Hardening (2026-12-09)

Includes everything from `v1.9.3-dev1` below plus the full M5/Metal 4 performance wave, LAN admin & MCP Board, SIMD/Zig 0.14 serving speedups, and multi-round pre-release hardening.

### Metal 4, M5 NAX & Apple Silicon GPU Performance
- **Runtime-gated Metal 4 (`MTL4*`) backend + Metal 3 unretained CBs & pooled fences (#764, #770, #772):** Automatically uses `MTL4CommandQueue`, reusable `MTL4CommandAllocator`/`MTL4CommandBuffer`, `MTL4ArgumentTable`, and persistent residency sets on macOS 26.2+ / Metal 4 GPUs (`-35%` to `-55%` kernel sys CPU, `-13%` to `-17%` wall time) with 0 compile-time `MTL4` symbols, 100% M1–M4 compatibility (`SUSHI_METAL4=0/1`), per-commit `fb_ring` fault tracking, and unretained Metal 3 CBs with pooled `MTLFence` recycling.
- **Split-K M5 NAX (`M=4..64`), STQ `Class.d` tuning & 256-TG QSA (#765, #770, #772, #775):** Extends M5 NAX Split-K across dense BF16 (`1.17×–2.95×`) and FP32-partial quantized (`aff4`/`aff8`/`mxfp8`, `1.12×–3.20×`), adds `Class.d` STQ `ultra_all` (`320` TGs avoiding the 160-TG wave cliff), lifts `QSA_ATTN_ULTRA_TARGET_TGS_CAP` to `256`, eliminates MSL §6.9 warp-divergent barriers across dense/quantized/gather NAX kernels, and pre-warms sealed sibling pipelines.
- **Opt-in `prefill_chunk_max` up to `16384` (16k) (#766, #771):** Raises the opt-in prefill chunk ceiling across CLI, settings API, and Web UI up to 16k (preserving all unflagged defaults `<= 8192` and GLM-5's 2048 ceiling) with `hc_prefill_mix` 16k `long`-offset support (`+7%` warm / `+1.5–1.9%` cold 16k–24k prefill on Qwen4-35B-A3B-4bpw).
- **DeepSeek-V4.1 & Qwen4 GPU/loop speedups (#654–#656, #686, #690, #714–#721, #777):** 2-microbatch GPU‖RDMA encoder, NAX MLA/indexer/HC/router kernels, deep adaptive `SpecGate`/`SpecHistory` with zero-lock spec-hit fast path and multi-layer CB coalescing, thinner loop extra-pass QSA checkpoints, default DSv4.1 loop (`3 / 0.15 / prev`) and Qwen4 loop (`2 / 0.25`), and zero-reload `kld --loop-sweep`.
- **TB5 RDMA / JACCL collective speedups (#652, #676, #776, #779):** Wide sliding-window TB5 RDMA, NEON collective reductions, hardened JACCL teardown, and restricting `WidePool` to multi-rank fused RS+AG above 4 MiB/shard (`25.7–26.3 GB/s` on 4× M5 Ultra).

### Streaming, Vision, Serving & Web UI
- **8 serving fill workers for streamed experts (#763):** Doubles the SSD expert streaming fill pool from 4 to 8 threads with billed bounce buffers so streamed models (especially 16 GB–32 GB Macs) fill misses faster.
- **Unconditional Engram/PLE `F_NOCACHE=1` + centralized `RowCache` (#723, #733, #736):** Eliminates macOS page-cache thrashing and steady SSD read storms on Engram/PLE workloads while centralizing `engram_store` uncached I/O, `BatchPool`, and tiered `RowCache` sizing.
- **macOS `ImageIO` vision decode (#762, #771):** Routes JPEG (`2.3×–2.8×` faster) and `>2 MiB` PNG (`1.56×`, bit-exact) decoding through macOS `ImageIO` with structural EOI/chunk/CRC/scanline validation and `stb_image` fallback on truncated inputs.
- **LAN & SSH-forwarded WebUI admin + `--admin-key` (#702, #768, fixes #653):** Separates admin control-plane auth (`--admin-key`) from inference auth (`--api-key`), supports SSH loopback port-forwarding and `.local` mDNS origins, and enforces admin auth separation on `--mcp-port`.
- **Native MCP Message Board & Web UI enhancements (#643, #644, #696, #713, #739, #749):** Centralized MCP message board and native worker pool with live non-interrupting `max_turns` control, `@only-actives`/`@only-idlers` state-filtered broadcasts, conversation fork button, offered-tools sidebar, and pinning the last-loaded model to the top of the Models list when none is loaded.
- **CPU / SIMD / Zig 0.14 serving & text engine speedups (#663–#687, #691–#706, #723, #737, #738, #753–#761):** Broad `@Vector` SIMD vectorization across text, templates, JSON/SSE, UTF-8, tokenizer, regex CSR (`4B` packed edges + `u64` `StackBitSet`), prefix cache, vision, Engram/PLE, EXL3, and KLD; zero-alloc hot SSE emitters (`writableSlice`/`writableArray`), `StaticStringMap` route/builtin dispatch, `std.Deque` FIFOs, branchless binary search, labeled-switch `ChunkDecoder`/JSON scanners, and `std.atomic.cache_line` isolation on contended control-plane/pool atomics.

### Reliability, Codebase Cleanup & Multi-Round Hardening
- **Media-aware prefix cache reuse (#650, fixes #640):** Respells multimodal prompts against text-only live prefix records with lazy post-respell M-RoPE so tool-result image turns reuse the cached prefix.
- **Qwen4 MTP concurrency & Cooler unload reliability (#688, #731, #750, fixes #661, #712):** Spills MTP fixed-ring slots across all pre-allocated rows, releases round tensors before pre-drafting, surfaces `TensorUnsupported` refusal details, unwinds Cooler state cleanly on failed ticks, and logs unload slot breakdowns.
- **Codebase dead-code removal (#741–#748):** Verified and removed dead wrappers, legacy kernels, unused paths, and stale helpers across serving, runtime, tensor/EXL3, and all model architectures.
- **Multi-round 1.9.3 DeepHunt & gate hardening (#724–#732, #740, #750–#752, #767–#780):** Fixed `tp.takeDown()` GPU UAF under Metal 3/4, `DecodeOverlap` unleased slab races, `hcPreNax` ~160 MiB layer-scope leak, `splitOfNax` `u5` overflow, QSA/PLE loop state & rollback atomicity, disk KV/prefix-cache rollback safety, MCP `WorkerPool.spawn` TOCTOU & worker OOM truncation, HTTP/SSE/WebSocket/KLD/settings/template/grammar edge cases, and full 9,830-test release gate greenness.

---

## v1.9.3-dev1 — Faster Looped Reasoning, Adaptive Early Exit, 16 GB Qwen4 & Stability Hardening (2026-12-06)

### Looped Reasoning & Performance
- **Zero-copy loop pass transitions:** Zero-copy `PassFixed` loop transitions, direct-destination `loop_ops`, and zero-alloc `Selection` across pass boundaries (#511).
- **Token-level adaptive early exit:** First-class CLI (`--loop-exit-cos`), per-model setting (`loop_exit_cos`, `0.95..1.0`), and Web UI (`95.0–100.0%`, recommending `98.0%`) convergence gating for DeepSeek-V4.1 looped decoding with synchronized skipped-pass KV rings (#509, #522).
- **Loop KV ring windowing & wide batched `LoopCD-Hidden`:** Opt-in `SUSHI_LOOP_RING_WINDOW` capping extra loop passes (`q >= 1`) and safe `> 32`-row batched `LoopCD-Hidden` masking (#510).
- **Fused loop & EXL3 STQ kernels:** 2-stage full-GPU `delta_rms_match`, zero-copy mid broadcast, NAX prefill, 1-dispatch counted split-K `loraDown`, multi-TG `loraUpAddRmsNorm`, grouped direct-BF16 counted launches (`groups >= 1`), stacked `shared_gu` STQ bank, fused `wq_b` LoRA tail-RoPE, fused shared-expand down-reduce, and shared-expert LoRA folded into fused `rate_groups` decode (#484, #490, #491, #493, #494, #499).
- **Manifest-driven `delta_rms_match` on DeepSeek-V4.1:** Parses optional `delta_rms_match` from `loop.json` with backward-compatible pipeline and prefix-cache salting (#524).
- **DeepSeek-V4.1 8-world voxel benchmark write-up:** Published stock vs. looped (`T = 3, ω = 0.15`) renders, per-world breakdown, and wall-time extrapolation chart ([blog/dsv41-8-world-voxel.md](https://github.com/beamivalice/sushi/blob/main/blog/dsv41-8-world-voxel.md)) (#512, #513, #515, #516).

### Features & Performance
- **16 GB Mac tier & streaming guide:** Recommends `Qwen4-35B-A3B-Sushi-STQ-2.25bpw` (streamed) on 16 GB Macs with a dedicated 16 GB streaming guide (#531).
- **Streamlined tool-call auto-correct:** Removed weak-model heuristics for faster, leaner tool-schema normalization (#530).
- **Qwen4 / QSA / stock kernel speedups:** `BN=64` padded `qsa_score` NAX slab and `float4` `qsa_select` walks (#514), plus 4-row dense router GEMV, 4-way unrolled QSA tiled gather, and dilated `depthwise_conv_1d` (#529).
- **Adaptive TP1/TP2/TP4 serving, TB5 RDMA cache transfer & smaller metallib:** Adaptive tensor-parallel serving, Thunderbolt 5 RDMA cache transfer, and directional ablation (#500 — thanks @STRML / Samuel Reed), plus `-8.72 MB` `sushi.metallib` reduction by folding adaptive TP `_columns`/`_resident` kernels into base function constants (#503).
- **`sushibar` looped-reasoning indicator:** Displays the active looped-reasoning mode badge beneath the model name (#501).
- **Clean public model discovery:** Hides `tiny-models` and legacy `test-fixtures` from `sushi list`, model discovery, and the Web UI by default (`--include-fixtures` opt-in for development) (#528, #531).

### Reliability & Bug Fixes
- **Strict model routing & served-model reporting (#659):** Reject unknown or non-matching `model` names with `404` (`model_not_found` / `"Unknown model id"`) across all model-backed endpoints instead of silently falling back to the default pack (omitted `model` and `"sushi"` still select the default; registered paths still resolve via `peekByPath`), and always report the actual served pack id in the response `model` field and `X-Sushi-Model` header.
- **Pre-release stability & audit hardening (#485–#489, #496–#498, #504, #506, #507, #525–#527, #532–#534):** Fixed looped Qwen4 prefix-cache GDN overwrite, `cache_rdma` `quiesce`/`handlePull` UAF, Metal `waitForFence` ordering and RDMA pass/pool sync deadlocks, `Conn.close()` 5-minute connection-slot exhaustion DoS, WebSocket `/v1/responses` stalled-turn thread leak, streaming broken-image `view_image` request storm, split-K LoRA late Metal PSO compiles, `Tokenizer.encodeRequest` NFC normalization and linear scan cursor, `ssmFreeSpecCapture` extra-pass GDN leak, `mimo2` pick-tolerance prefix salting, corrupt loop manifest handling, widthExact/TP early-exit gating, KV restore/truncate bounds, pre-load loop/drafter billing and Cooler pool-trim accounting, EXL3 dispatch predicate alignment, STQ encoder/CLI/launcher validation, and Web UI / settings edge cases.

---

## v1.9.2 — Looped Qwen4-35B-A3B, 2× Faster DSv4.1 Loops & Cooler Reliability (2026-12-05)

### Headline: Looped Reasoning on `Qwen4-35B-A3B`

Sushi `v1.9.2` adds Cooler-native **Open-Channel `v4` (`delta_rms_match`) looped reasoning** for **`Qwen4-35B-A3B`** (`qwen4_moe`, layers `12..27` recurrent core, `*_tanh` safetensors keys, `sushi_compat` prefix-cache salting, bit-exact MLX parity, and `0` late Metal pipelines; #476 — thanks @sliderforthewin / Jason Titus for training and open-sourcing [`Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)), alongside **one-click Web UI `/loop` adapter detection, download, and version-controlled updates** across `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, and `DeepSeek-V4.1-Flash` (#479).

![Qwen4-35B-A3B Looped Reasoning on LiveCodeBench v6 (128k)](https://raw.githubusercontent.com/beamivalice/sushi/main/blog/assets/qwen4-35b-loop-lcb10.png)

On a 10-problem LiveCodeBench v6 slice (`n = 10`: `5 Medium`, `5 Hard`, **`128k` token cap**, `Qwen4-35B-A3B-Sushi-STQ-4bpw`, M5 Ultra, `KV8 + MTP`, `1.05M` generated tokens, `0` cap hits, `0` late pipelines):

| Arm | Effective Layers | Passed (`128k`, `n=10`) | Med / Hard | Total Tokens | vs Stock Tok | Wall Time | Eff. tok/s |
| --- | :---: | :---: | :---: | ---: | :---: | ---: | ---: |
| **`stock`** (`--no-loop`) | 40 | **6/10** | 4/5 · 2/5 | 180,919 | — | 17.6m | 171.4 |
| **`loop_t2`** (`T = 2`) | 56 | **10/10** | 5/5 · 5/5 | 175,265 | **-3.1%** | 22.5m | 129.7 |
| **`loop_t2_cd`** (`T = 2`, `ω = 0.15`) | 56 | **9/10** | 5/5 · 4/5 | 160,577 | **-11.2%** | 20.6m | 130.0 |
| **`loop_t3`** (`T = 3`) | 72 | **9/10** | 5/5 · 4/5 | 193,784 | +7.1% | 31.8m | 101.5 |
| **`loop_t3_cd`** (`T = 3`, `ω = 0.15`) | 72 | **10/10** | 5/5 · 5/5 | **156,553** | **-13.5%** | 25.3m | 103.1 |
| **`loop_t3_cd03`** (`T = 3`, `ω = 0.30`) | 72 | **8/10** | 4/5 · 4/5 | 178,739 | -1.2% | 28.2m | 105.5 |

- **Everyday Macs (`M1 Max 32 GB`, `STQ-4bpw`, `4k–16k`, MTP on):** `Loop T = 2` holds **`54.4 / 46.7 / 51.1 tok/s`** code decode (**`76–88%` of stock**) and **`35.3 / 36.6 / 32.3 tok/s`** prose decode at a steady `1296 MHz`.
- **Quantization × depth (`M5 Max 40c`, `STQ-2.25bpw`, Hard `3770` @ `128k`):** Only **`T = 2`** (`99.1k` tok, `81.2 tok/s`) and **`T = 2, ω = 0.15`** (`105.9k` tok, `84.4 tok/s`) converged and passed strictly, while `stock`, `T = 3`, and `T = 3, ω = 0.15` hit the `128k` cap — making **`--loop --loop-depth 2`** the best general default across `2.25bpw` / `3bpw` / `4bpw`, and **`--loop --loop-depth 3 --loopcd-omega 0.15 --loopcd-ref first`** the lowest-token option on `4bpw`.
- **Full write-up & charts:** [blog/qwen4-35b-loop.md](https://github.com/beamivalice/sushi/blob/main/blog/qwen4-35b-loop.md).

![Qwen4-35B-A3B Everyday Macs & 2.25bpw Convergence](https://raw.githubusercontent.com/beamivalice/sushi/main/blog/assets/qwen4-35b-loop-apple-silicon.png)

### Enhancements & Performance
- **Halved DeepSeek-V4.1 loop LoRA overhead (`-50%`, `240 µs → 120 µs / adapted layer`):** Added fused Cooler Metal loop kernels (`loraUpPairSwiglu`, `loraUpAddRmsNorm`, `loraAddRowMajor`, `loraAddExpand`, fused `v4` `delta_rms_match`), bit-exact BF16-in → FP32-out STQ launches (killing `.trainer` FP32-input cascades and restoring counted + stacked `in_shared`), and safe final-pass `settleLast` skip (#475, #477, #478). On `DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw` (M5 Ultra, `0` late pipelines, bit-exact `.trainer` parity):
  - **`T = 2`:** `45.2 → 49.0 tok/s` (`20.41 ms/tok`, `-18.5%` GPU energy)
  - **`T = 3`:** `33.7 → 38.2 tok/s` (`26.18 ms/tok`, `+13.4%`, `-16%` CPU instructions)
- **Web UI one-click `/loop` adapter manager:** Automatic `<model-dir>/loop/` folder detection, official catalog support (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `DeepSeek-V4.1-Flash`), content-addressed `.sushi-loop-meta.json` version checking (respecting `pack_update_check`), and atomic Download / Update buttons with rollback safety (#479).
- **Adaptive QSA split-K `nsplit` by GPU core count:** Scales QSA split-K `nsplit` on `>= 32`-core Apple Silicon GPUs (targeting `128` threadgroups when `mtp == null`) to lift long-context Qwen4 attention utilization (#468, closes #417 — thanks @ostegmann).
- **Disable pack YaRN back to native RoPE (`yarn_factor = 1`):** Accepts `--yarn-factor 1` / `"off"` / `"native"` (and Web UI / `model-settings.json` equivalent) to bypass pack YaRN overrides back to native RoPE (#471, fixes #470 — thanks @johnnyasantoss).

### Bug Fixes
- **Fixed Sushi Cooler memory solver vs. ledger admission mismatch:** Trims Cooler free-pool memory at `static_bill.open` (~1.9 GiB), releases transient stacked STQ trunk projections (~1.0 GiB), streams `rerankCoarseBill`, and aligns `bills_ledger` `pinned_context` / `max_given` accounting while preserving all multi-slot concurrency invariants (#473, fixes #469 — thanks @johnnyasantoss).
- **Fixed `sushibar` 30–50% idle CPU loop:** Replaced the `NSTextField` status-bar readout with a custom `NSView` so macOS no longer spins `NSStatusItem` layout/redraw ticks (#480).
- **Fixed DeepSeek-V4.1 trailing coda LoRA miss** during looped decode (#477).

---

## v1.9.1 — Qwen4-35B-A3B, DeepSeek-V4.1 Streamed Fix & Qwen4 Kernel Optimizations (2026-12-04)

### Bug Fixes
- Fixed streamed DeepSeek-V4.1 (STQ 2.7bpw) decode regression vs `1.8.1` by replacing mid-forward `mlx_array_eval` drains with Cooler `waitWritten` async readbacks, keeping solo copy rounds in the narrow verify arena, keeping single-request streamed DSv4.1 at one row (`--max-concurrent 1`), and adding working-set headroom to `streamedRowsCap` (#450, #457 — thanks @PominoBell).
- Fixed `--memory-budget-gb` filling routed experts before reserving `--max-concurrent` slots (#418, #421 — thanks @nikolay-bratanov).
- Fixed `sushibar` covering the clock on macOS 27 multi-display setups by falling back to `NSStatusItem` (#419, #426 — thanks @nikolay-bratanov).
- Fixed Sushi Cooler refusing explicit `--ctx-size` above `serve_defaults.context` up to the model's window, e.g. `1048576` on DeepSeek-V4.1 (#420, #427 — thanks @nikolay-bratanov).
- Fixed streamed Qwen3.8 looped reasoning (`--loop-depth >= 2`) crashing during warmup by guarding batched GDN decode (#424, #425 — thanks @theblackport and @seanryanjohnston).
- Fixed `GenerationOutOfMemory` on long-context Sushi Cooler sessions by trimming Cooler `pool.free` across restore/reserve/write-through, borrowing QSA history zero-copy, and eagerly freeing slot GPU state (#428, #437 — thanks @balr0g).
- Fixed `sushi convert stq` failing on tensors `> 2 GiB` on macOS by chunking `source.preadAll` at 1 GiB (#433, #434 — thanks @Cianidos).
- Fixed Qwen4 BF16 checkpoints (`qwen4_moe` / `Qwen4-35B-A3B` and `qwen4_exp`) forcing SSD streaming and counting the 38.1 GiB PLE table in `bytes_on_disk`: BF16 now loads resident by default with PLE left on SSD, keeping vision, 32 Cooler rows, and MTP active (#452).
- Hardened the STQ encoder (`hy4`/`step5` revision hashing, pre-flight input parity, Engram bounds, header validation, `errdefer` leaks, crash-durable publish, and capture loads opting out of Cooler) (#446, #451).
- Gated Web UI / API loop availability on Sushi Cooler eligibility, clarified STQ-only `loop/` packs in docs, and fixed Qwen4 `tokenizer-compat/chat_template.jinja` fallback (#429, #432, #439).

### Enhancements & Performance
- Added day-1 `Qwen4-35B-A3B` (`qwen4_moe`) runtime & catalog support (`sushi pull qwen4-35b-a3b:3bpw` for 24 GB Macs and `qwen4-35b-a3b:4bpw` for 32 GB Macs), `128|256` QSA Metal kernels, GQA `8..16` NAX gather kernels, direct BF16 n-gram safetensors shards, and switched `qwen3.8-flash-next` catalog defaults to STQ while dropping legacy affine-EXL3 Qwen3.8 and MiMo from recommendations (#438, #441, #444, #448, #462).
- Major Qwen4 & Qwen4-MoE kernel optimizations across NAX (M5) and non-NAX (M1–M4):
  - Pure-SIMD `gdn_pipelined` & guarded `verifySharedHardware()`, fused Indexer Q (`HD=128|256`), fused batched KV quant append, and dynamic `blocks_shape[2]` in `qsa_nax` (`+74%` NAX `budget=4096` prefill) (#430, #436).
  - `4q × gqa` tiled block-union exact QSA prefill gather (`+6.0–14.9%` non-NAX prefill) and fused off-NAX `sushi_qsa_score_simd` block scorer (`-35.9%` indexer ms @ 32k, `-192 MiB/slot @ 128k`) (#447, #453).
  - Resident BF16 fused MoE decode/verify kernels (`rows=1..16`, `1.20–1.29×` on `qwen4_moe`) and streamed `rows=1` `down+reduce` (`1.26–1.51×`) (#455).
  - BF16 & 4D STQ 3-bit/gs64 coarse MTP draft rerank + exact top-32 rescore and calibrated STQ MTP cost priors (`+11.6%` NAX `code 4k`, `+11.9%` `prose 16k`, `+5.0%` off-NAX, 100% exact acceptance) (#456).
  - Pure-SIMD `shared_trellis` Part-B (`exl3_fz_simd`), BF16 `.stored` `countedFits`, register-lean `ROWS_SMAT`, and `hwJoinedRowsMax 8 -> 16` off-NAX (`+7.1–8.4%` decode, `+11.8%` batched `N=16` off-NAX) (#459).
- Standardized expert cache bias presets (`off|low|medium|high|max`) across CLI, engine, and Web UI, including BF16 `qwen4_moe` (#449, #460).
- Added mixed-precision `--k-rule`/`--recipe` and 3D/sharded `--hessians` to `sushi convert stq`, plus vectorized STQ encoder Metal search/PAIR1 kernels (#422 — thanks @STRML; #431).
- Included build-time `git describe --tags --always --dirty` in `sushi --version` and updated bug/performance issue templates (#461).

## v1.9.0 — Cooler-Native Looped Reasoning, 32-Row NAX Decode, STQ Tensor Quantizer & 5x Faster Test Suite (2026-12-03)

- **Cooler-native Looped Reasoning (experimental) on DeepSeek-V4.1 & Qwen3.8-Flash-Next**: adds test-time recurrent depth across CLI, Web UI, and baked `loop/` pack weights with fused precompiled Metal kernels, LoopCD-Hidden contrastive decoding, prefix-cache key salting, DSpark/MTP speculative verify rollback, bit-exact `T=1` parity with Stock, and 0 late PSO / 0 PlanEscape across all 10 verified M5 Ultra A/B arms.
- **Non-NAX Apple Silicon (M1–M4) Qwen3.8 Cooler fix & 4-arch Cooler arena standardization**: fixes non-NAX `WideFull` on Qwen3.8 Cooler loads without MTP (`narrowMaxRows` gating, `8->9` non-NAX cliff probing, narrow vs wide refusal labels, automatic `qwen4-v2` envelope invalidation), unifies narrow/wide dispatch, hardware cliff probes, streaming/loop envelope keys, and `planReach` across DeepSeek-V4.1, Hy4-Flash, Qwen3.8, and Step-5, and fixes Qwen4 DFlash 16-row verify/rollback wide arena & fixed-ring retention, non-STQ DeepSeek-V4.1 joined decode logits, and KV-mismatch drafter arena routing.
- **Tool-calling, constrained JSON, and API security & reliability hardening**: prevents `<function=` payload hijacking inside JSON/XML/fenced tool-call arguments, fixes `<channel|>` inside closed `<think>` blocks, unwraps nested `function` tools on `/v1/responses`, fixes `tool_schema` coerce-before-hoist & `$ref` preservation, enforces RFC 3629 UTF-8 / UTF-16 surrogate pairing and recursive `anyOf` depth in constrained JSON decoding, aligns streamed `finish_reason` on stop+`max_tokens` boundaries, and fixes Jinja metering, media alignment, WebUI ReDoS, and CLI validation.
- **Multi-model admission, residency, billing, and disk-cache hardening**: eliminates cross-model head-of-line admission starvation via per-ledger FIFO, fixes resident `memory-bill` MTP/concurrency parity, `ModelRegistry` static-ledger floor accounting under `--max-resident-mem`, dual-tier RAM+SSD `copy_cap` across `qwen4`/`step5`/`hy4flash`, `FileCache` FD ownership, `CheckpointCatalog` path-traversal rejection, and SSD prefix restore/persist rollback safety.
- **Architecture-agnostic `sushi convert stq` tensor quantizer**: converts safetensors weights to pair-major STQ packs using configurable codebooks and `--hessians` calibration without model-specific wiring ([docs/usage-stq.md](docs/usage-stq.md)).
- **Native Gemini API surface & `sushi launch agy`**: serves native Gemini generateContent/streaming endpoints alongside OpenAI and Anthropic routes and launches Antigravity (`agy`) against local Sushi servers.
- **Architecture/scheduler cleanup, Engram quarantine, and security/reliability hardening**: completes Track G scheduler/model extractions and removes 83 production `anytype` parameters (`#303`), adds Engram read-timeout worker quarantine (preserving `EngramReadTimeout` through Hy4 disk gather), and ships multi-wave HTTP/streaming/memory hardening.
- **5x faster test & build suite and `v1.9.0-dev3` 6-pack baselines**: introduces `-Dtest-profile=80g|200g`, POSIX `flock` 3-lane concurrency throttling, LPT wave balancing, `-Dstrip=true` ReleaseFast DWARF stripping, auto-scoped arch test domains, and 3-way `test-host` splitting (`122s` warm 200G / `148s` warm 80G / `340s` cold 80G full 73-step suite on M5 Ultra; [docs/process-test-optimization.md](docs/process-test-optimization.md)), alongside 6-pack M5 Ultra context ladders (`4k–128k`) and the 10-arm looped-reasoning A/B ([docs/bench/v1.9.0-dev3/summary.md](docs/bench/v1.9.0-dev3/summary.md)).

- **32-row joined decode on Hy4-Flash (`NAX_ROWS_MAX = 32`)**: grouped DFly2 on M5 Macs now verifies and drafts up to 32 total rows per tick (up to 4 rows/slot across 8 concurrent requests or 2 rows/slot across 16) by routing 17–32-row dense EXL3 trunk and `lm_head` projections through precompiled `sushi_exl3_dense_row32_i8` (`projectRowsI8`) with zero new `sushi.metallib` functions, zero late pipeline compilations, `2×16` `hy4_row` chunking for bit-exact f32 router/indexer/Engram linears, and per-request `logits_fixed` / `hy4_ledger` storage decoupled at `max_concurrent_slots = 16`.
- **32-row joined decode and verify on Qwen3.8-Flash-Next (Sushi Cooler, M5 NAX)**: resident Qwen3.8 Cooler loads now join up to 32 concurrent decode rows and up to 32 total grouped-verify rows on M5 Macs (legacy MLX `--qwen-mlx-engine` stays capped at 16, SIMD/M1 at 8), routing 17–32-row unstacked EXL3 STQ projections (`fa.o`, `la.out`, `mw.shared_down`, `lm_head`) through precompiled `sushi_exl3_dense_row32_i8` (`projectRowsI8`) and keeping stacked STQ banks (`projectRowsSegmented`) and Affine trunks (`mtp_qmv`, `sushi_hc_read_*`) at +0 B `sushi.metallib` delta and 0 late pipelines while decoupling MTP/verify-only fixed rings (`max_mtp_joined_slots = 16`).
- **Per-model SSD and RAM prefix-cache controls and Hy4-Flash RAM-only reuse**: each model can now configure `prefix_cache_disk_gb` (whole GiB, `0` = off) and `prefix_cache_mem_gb` (0–512 GiB, up to 1 decimal place, `0` = off) in `model-settings.json` and the WebUI alongside server defaults (`server.prefix_cache_disk_gb`, `server.prefix_cache_mem_gb`) with 4-tier precedence (`flag > model > server > default`), live per-model SSD tier resizing, zero cross-talk between co-loaded models, `sushi memory-bill --prefix-cache-disk/--prefix-cache-mem` support, and seat-backed RAM prefix reuse on Hy4-Flash even when the SSD tier is off.
- **32-row joined decode on DeepSeek-V4.1 (`NAX_ROWS_MAX = 32`)**: grouped DSpark on M5 Macs now verifies and drafts up to 32 total rows per tick (up to 4 rows/slot across 8 concurrent requests) by routing 17–32-row dense EXL3 projections through precompiled `sushi_exl3_dense_row32_i8` (`projectRowsI8`) with zero new `sushi.metallib` functions, zero late pipeline compilations, decoupled 16-slot `PassFixed` / per-request `logits_fixed` storage, and Hy4-Flash / Qwen4 / Step-5 kept capped at 16 rows.
- **Experimental Step-5 (`step5_vl`) architecture support (no published pack yet)**: adds Sushi Cooler-only runtime, compiled Metal 4.0 kernels (sliding-window and DSA sparse attention with E4M3fn block-8 summaries, FP32 residual stream, post-SiLU clamped SwiGLU in `sushi_exl3`), native MTP-3 speculative and grouped decoding, `perception_encoder` vision with `Step3p7ImageProcessor` crop+overview parity, static memory bill (`step5_bill.zig`), SSD-first prefix cache (`step5-state-v1`), layer-major calibration capture (`MLX_ENABLE_TF32=0`), and `sushi convert exl3` / `convert vision-affine8` encoder support (`pair_major` STQ + `bf16_split` streaming). Verified on tiny BF16 and STQ fixtures; no full-scale STQ pack has been published yet.
- **Faster four-node DeepSeek-V4.1 tensor-parallel decode (+11.6% at 4k, +12.5% at 32k on 4x M5 Ultra)**: four-rank hidden-row sums and gathers now run in one direct Thunderbolt 5 RDMA exchange without readiness-credit round-trips alongside byte-identical Sushi Cooler decode kernel optimizations, while exact/joined decode keeps the one-row shared-expert sum order and grouped verify validates locally before broadcasting to followers.
- **A long cold DeepSeek-V4.1 prompt no longer fails with WideFull**: the wide prefill region now holds a chunk at every aligned start, and its large blocks keep one offset whatever the chunk start, where it used to be sized from three sampled starts and could fall short at a chunk start in between.
- **Faster INT8 NAX prefill with fused producer kernels on M5 Macs**: Affine, MXFP8, and STQ packs prefill faster on M5 GPUs with lower peak activation memory, combining fused norm/activation-to-INT8 Metal kernels across DeepSeek-V4.1, Qwen3.8, GLM-5.3, and Hy4-Flash with double-buffered dense STQ INT8 NAX and precompiled `sushi.metallib` coverage so warm and cold prefills compile nothing late.
- **Offline memory breakdown and multi-model load preview**: `sushi memory-bill <pack>` prints a pack's memory breakdown without waking the GPU or loading weights (text and `--json`), and `/v1/models/load-preview` plus the WebUI Models view preview how a new load fits beside already-resident models before loading it.
- **More cached experts per layer on Hy4-Flash**: Hy4-Flash now fills expert slabs in place and sizes its vision encode arena in closed form, freeing multi-gigabyte staging memory for additional cached expert slots per layer on streamed loads.
- **Stronger runtime, admission, and HTTP/WebSocket hardening**: fixes admission free-memory saturation checks, Cooler pool lifetime and alias teardown safety, MTP/streaming lifecycle handling, HTTP/WebSocket timeout and framing limits, EXL3 host-side stream scoping, and removes legacy dead code while splitting the core scheduler, billing, model-load, HTTP ingress, EXL3, and architecture modules behind acyclic layering lints.
- **Correct prefill and decode speeds for JSON-schema and forced tool-call requests**: on Sushi Cooler, the time a grammar-constrained or forced-tool-call request spent reading the end of its prompt is no longer counted as decode time, so its logged and reported prompt speed is no longer inflated and its decode speed no longer deflated.
- **Reading a long conversation back from SSD no longer holds up other replies**: a Hy4-Flash or DeepSeek-V4.1 conversation restored from the SSD cache is read in a few large reads in the order it lies on the disk instead of one small read per block, and the requests already streaming keep streaming between its parts; every model's cache files load with fewer reads.
- **DeepSeek-V4.1 with several requests drafting at once**: grouped DSpark rounds now run on the model's fixed memory plan like single-request rounds, and their GPU kernels are built at load, so the first such round no longer compiles inside a request; a rebuilt `sushi.metallib` always invalidates the saved pipeline cache.
- **A conversation's next turn reuses the whole last reply more often, and the SSD cache keeps more of it**: a prompt whose history the tokenizer spells differently from the tokens the model generated is now matched to the cached reply by its text, so the turn restores at the reply's end instead of prefilling the reply again and storing a second copy; the SSD budget counts bytes on the disk (shared rows once) and evicts the conversation that frees room, after dropping restore points no later turn can use; a DeepSeek-V4.1 or Hy4-Flash prefill writes restore points only on the 8192-token grid; Qwen keeps two restore points in memory for each request it serves at once; and `reasoning_tokens` counts the tokens the model generated.
- **Rewound turns and cached speculative replies keep only what they use**: a Hy4-Flash turn that rewinds its conversation (an edit, a regenerate) after a reply that reserved more room than it used reuses its live state again, and a Qwen3.8-Flash-Next reply cached with speculative decoding no longer holds the memory its `max_tokens` reserved.
- **Concurrent Qwen requests speculate again and keep their reply's cache point**: Qwen3.8-Flash-Next requests decoding at once no longer lose speculative decoding for the rest of the server's run after another request's prefill; a turn that ends while it decodes beside others leaves its restore point at the end of its reply, so the next turn re-reads none of it; and on Sushi Cooler a turn that ended on a speculative round resumes its MTP head there.
- **Cleaner tool-call, stop-sequence and multi-thought handling**: a `<tool_call|>` closer a model quotes no longer hides a later tool call, client `stop` sequences match across structural tags in both streamed and whole replies, stored history, continued thoughts, reasoning budgets and reasoning token counts carry no internal markers or split UTF-8 bytes, a stray closer before `<|channel>` or `<think` no longer routes visible text into reasoning, and streamed replies match whole replies across multi-thought turns and unfinished tool calls inside closed thoughts.
- **Logs and metrics that add up under concurrent requests**: the log file stamps each line with the time since the server started, and every line about a request ends with its `req=N`; `/v1/responses` logs its prompt and reply lines like chat; `/metrics` separates waiting, prefilling and decoding requests, counts held-restore-point hits apart, and its histograms reach 300 s and 1M tokens; `/props` reports the model's `max_concurrent` as `total_slots`, the ledger's own memory peak, and the drafter that really drafts; `timings.prompt_ms` no longer includes the prefix-cache restore.
- **A conversation's next turn starts without reading its cache back**: a DeepSeek-V4.1 load that batches requests and a Hy4-Flash load now keep each conversation's state in memory between turns, one for each request the load runs at once and given back oldest first when a request needs the room, and with `--prefix-cache-mem` set the RAM tier keeps one conversation per concurrent request the same way, protecting entries held live by active requests and asking concurrent callers to wait and retry instead of refusing them as too large while those entries stay pinned.
- **Requests no longer queue behind a long prompt**: while one request reads a long prompt, a request that arrives starts between two chunks of it where memory and the model's request limit allow, a short one answers first, and a reply that finishes frees its slot immediately instead of waiting for the other prompt to be read.
- **Think penalty and logit bias removed**: `--think-penalty`, per-model `think_penalty` / `logit_bias_file`, the Shorter thinking WebUI control, and vocab logit biasing are removed; saved `model-settings.json` files holding those keys load with a warning, non-zero `think_penalty` or non-empty `logit_bias` request fields return 400, and `tool_choice: "none"` ends the turn at the call opener across all models.
- **Long image conversations keep their cache**: a DeepSeek-V4.1 conversation with many images no longer fails its prefill over the memory cap after restoring from the SSD, and a follow-up turn that adds an image reuses the cached rows past the earlier images instead of prefilling half the context again, and Hy4-Flash reuses them the same way (thanks @InfernalDread for the report and @lin16303 for the log, #135).
- **Faster model loads with no kernel compiles**: every Sushi Cooler kernel ships precompiled in `sushi.metallib`, and a repeat load of a pack makes its GPU pipelines from a cache on disk instead of compiling them, so Hy4-Flash STQ 2.25bpw is ready in 53 s on a first load (84 s before) and a repeat load compiles nothing; a repeat Hy4-Flash load also reads back its memory plans instead of recording them, so it is ready in seconds. The download grows by about 84 MB.
- **The models folder picker says why a folder will not open**: a folder on an external drive that macOS privacy settings keep from sushi is no longer called "Not a folder"; the picker names the permission and where to allow it in System Settings, and a saved folder it cannot read is no longer swapped for a parent folder.
- **DeepSeek-V4.1-Flash STQ 2.7bpw on 64 GB Macs**: `sushi pull` and `sushi list` count it as fitting from 64 GB, where its experts stream with `--expert-cache-bias` as Samuel Reed's guide shows; it is still recommended from 256 GB, where every expert stays resident.

---

## v1.8.1 — Hy4-Flash on 64 GB Macs

- **Hy4-Flash 2.25bpw runs on 64 GB Macs with no extra flags**: a 48 or 64 GB Mac now picks its own SSD budget for a streamed
  DeepSeek-V4.1 or Hy4-Flash pack, fully resident where free memory holds it, else the largest streamed budget that fits,
  and the log names the budget it chose. On an idle 64 GB Mac, `--no-vision --no-mtp` loads Hy4-Flash 2.25bpw fully resident.
- **Loads that just fit now load**: a model load no longer asks for 1 GiB of free memory beyond what it holds.
- **Reasoning stays in the thought**: a think tag a model quotes in plain text while reasoning no longer ends its thought
  early or leaks the rest of the reasoning into the answer, and streamed and whole replies split the same.
- **Faster streamed DeepSeek-V4.1 prefetch**: `--ssd-prefetch` engages under a small read budget, measures the SSD's read
  rate without first-touch page faults, and prefetches the experts `--expert-cache-bias` would pick. Thanks @STRML.
- **Steadier memory across reloads**: a model that unloads and loads again, as idle eviction does, no longer grows host
  memory per reload.
- **Clearer `kv_quant` refusal**: a request that names another `kv_quant` than a Hy4-Flash load serves is refused with one
  text that names the width the load serves.

---

## v1.8.0 — Hy4-Flash support

- **Hy4-Flash is here**: `sushi pull hy4-flash` downloads its Sushi STQ packs, 4bpw for a 96 GB Mac and 2.25bpw for a
  64 GB Mac or a 48 GB Mac streaming its experts, with a recommended launch for each. It runs on Sushi Cooler, sushi's
  own engine: its kernels are made at load, so no request waits on a compile, and its memory bill counts exactly what
  it holds, so a request that would run out of memory is refused by name. DFly2 speculation is on by default, about
  5.5% faster than plain decode; it reads images, calls tools (`tool_choice` none and a forced tool are honoured), ends
  a thought early at its reasoning budget, and loads on M1 and M2 Macs too.
- **Hy4-Flash serves several requests at once, each with its own text**: up to 16 requests decode together in joined
  rows, every row the same bytes it would get alone, and a row whose partner ends first carries on alone. Two requests
  that draft with DFly2 run as a pair about 24% faster. Switching between two Hy4-Flash packs unloads the first
  instead of refusing.
- **Each model sets how many requests run at once and how many tokens they may hold**: `max_concurrent` (1 by default;
  a server-wide value sets every model's default, a model's own outranks it, `--max-concurrent` outranks both) and
  `max_kv_tokens`, both in the web UI. A request that does not fit waits; one that never could is refused with the
  numbers. The cap holds the context: a context above it is refused at launch naming the cap, lowered on a settings save (never one a
  `--ctx-size` flag holds) and held under a lowered cap on reload. The RAM prompt cache keeps `max_concurrent`
  conversations, and `--prefix-cache-entries` is removed.
- **You bound the prefill chunk**: every model takes `--prefill-chunk-max` and `--prefill-chunk-min` (512 to 8192 rows)
  and their settings keys; `--prefill-chunk` is removed and refused with the two flags named. A min the model cannot
  run is refused on a settings save, and a launch whose memory cannot hold the min is refused at start with how to
  lower it. Hy4-Flash's chunk defaults to 4096 rows, leaving more memory for the context.
- **See a prompt being read**: `"return_progress": true` streams llama.cpp's `prompt_progress` chunks, and sushibar and
  the web UI show the read as a measured percentage, the web UI with its time estimate (`4% (est. 26 s)`); sushibar's
  icon also shows a model loading and a reply generating, and a reply continued after its thought counts as one request in
  `/metrics` and the web UI's decode tile, whose speed chart no longer spikes when a reply ends. Thanks @eliaskg for `return_progress`.
- **Clearer memory facts**: a pack's in-memory size leaves out the Engram tables that stay on the SSD
  (`76.1 GiB in memory · 194 GiB total`), every load refusal names its numbers rounded so a need never reads as
  fitting, `--wired-margin-gib 0` plans to the wired limit itself, a streamed `--vision` load reserves the memory of
  the tallest image Hy4-Flash admits, and a cache folder linked to another volume works.
- **Packs and tools**: `sushi convert exl3` writes DeepSeek-V4.1 and Hy4-Flash packs pair-major directly and refuses a
  flag its source's writer does not read, `sushi repack` migrates Hy4-Flash STQ packs, `sushi kld` refuses what the
  server refuses before it loads, every routed shard's stamp is checked before a weight loads, and a fully resident
  DeepSeek load decodes several requests at once up to 8% faster with the same text. A tool call's arguments keep
  every byte the model wrote, and a call that lost its close never swallows the finished call after it. A stopped
  `sushi pull` or Downloads update resumes in the folder it began in, and two Sushi binaries sharing one cache keep
  each their kernel manifest.

---

## v1.7.4 — DeepSeek 2.7bpw for 256 GB Macs, and a faster DeepSeek

- **DeepSeek-V4.1-Flash STQ 2.7bpw for 256 GB Macs**: `sushi pull deepseek-v4.1-flash:2.7bpw` fetches the 400 GB pack
  (KLD 0.0607 against the 1.75bpw pack's 0.1525), which keeps every expert resident; `sushi list` and the web page list
  it and recommend it on 256 GB Macs, and the bare name still pulls 1.75bpw. On an M5 Ultra it decodes 13-20% faster
  than on 1.7.3.
- **DeepSeek decodes faster with the same text**: DSpark picks its draft rounds better (a low-confidence draft no longer
  buys a verify row, drafts shorten while they miss) and a verify reads each shared-expert weight once for all its rows:
  up to 14% and 8% faster on the M5 Ultra; the release bench on an M5 Max reads 104.9 tok/s code decode at 4k on the
  1.75bpw pack, against 95.3 on 1.7.3.
- **DeepSeek prefills faster**: prose prompts 17-22% faster and the first prompt after a load up to twice as fast (Engram
  reads use 25x less CPU, and the GPU warms when a model loads: a cold 4k code prompt 1,135 to 1,517 tok/s on an M5 Max),
  and attention 3.4-6.5% faster on both STQ packs.
- **Several DeepSeek requests at once, each with its own text**: a fully resident load serves them up to 14% faster
  (2.7bpw on an M5 Ultra: 108 to 124 tok/s at 8 requests, 117 to 134 at 16), and 9 to 16 joined requests, or a long
  DSpark reply, now get exactly the tokens they would alone.
- **Current Codex runs on sushi again, and tool calls split the same everywhere**: `/v1/responses` serves Codex's
  `namespace` tool and refuses a hosted `web_search` by name, and `sushi launch codex` turns that search off; a thought
  holding call markup, a mangled quote, braces in a string or a stray backtick now reads the same on a stream as on the
  whole reply.
- **Memory bills match what runs**: on Sushi Cooler a request reserves its whole reply up front and the prompt cache
  keeps only the rows it used (a short chat that asked for a long reply no longer holds gigabytes there); a request is
  billed for its larger phase, not both (up to 0.5 GB less), and a decode step's KV rebuild (up to 2.0 GB) and a failed
  DeepSeek row-store grow are billed where they happen.
- **Smaller changes**: sushibar's menu bar icon shows whether a model is absent, loading or ready; a server asked to stop
  closes its connections at once; logprobs are no longer served, and a request for them is a 400 naming
  the field; `sushi launch aider` is gone.

---

## v1.7.3 — Claude Code and tool calls that hold, requests checked end to end

Bugs fixed in this release, by severity and area:

| Severity | Memory & admission | Server & API | Models & loads | Engine & tests | Total |
|---|---|---|---|---|---|
| High | 3 | 4 | 5 | 1 | 13 |
| Medium | 9 | 12 | 5 | 7 | 33 |
| Low | 7 | 9 | 3 | 9 | 28 |
| Total | 19 | 25 | 13 | 17 | 74 |

- **Claude Code sessions run again, and long tool calls keep streams alive**: `/v1/messages` takes a `system`
  message inside `messages` again and reads it into the prompt where it sits, as 1.7.1 did
  ([#115](https://github.com/beamivalice/sushi/issues/115)). While the model writes a long tool call, every surface
  now sends the call's opening and an empty arguments event every 5 s, so clients whose idle watchdog counts events
  (not keepalive comments) no longer give up and retry mid-call.
- **Every request field is checked and read from one table, per surface**: a field a surface would have dropped, or
  one of the wrong shape, is a 400 naming it, where it was silently ignored (a `top_k` of 2.5 is refused, not served
  as 2; a Responses `stop` is read). Newly refused: OpenAI's legacy `functions` and `function_call`, the `grammar`
  and `guided_*` constraint fields, and Messages tools of any type but `custom`. Responses now serves
  `stream_options`; Codex's `store`, `service_tier`, `safety_identifier` and `metadata` stay accepted.
- **Tool calls come out right in a dozen more shapes**: calls cut short or left open by the model's own end,
  backticked, spelling their own closer or `</think>` in a value, bare JSON after prose, and MiniCPM5, `<invoke>`,
  `<tool>` and DSML markup are each shipped as written or declined by name, never sent half-made or leaked into the
  reply's text; a reply of hundreds of calls settles in milliseconds again.
- **Memory bills match what runs**: cache regrows, KV rebuild copies, MiMo's ring compaction and DeepSeek's row
  stores are billed where they happen, so a request never holds more than it was admitted for. A resident DeepSeek
  STQ 8,192-row chunk bills 9.30 GB, not 10.78; a DeepSeek request makes its row stores at its last row (a 1M-token
  request bills 2.51 GB of state, not 2.91); with the prefix cache off no SSM checkpoints are billed; a Sushi Cooler
  refusal names a context that is then admitted.
- **Concurrent speculation holds up**: Qwen3.8-Flash-Next streams keep their grouped MTP speculation beside a
  DeepSeek-V4.1 request or a row that cannot join them, and concurrent speculative requests on Sushi Cooler no longer
  fail with `PoolOverBudget`.
- **The model list, downloads and web UI stay current**: Rescan drops a deleted or unservable model and refreshes a
  replaced one ([#114](https://github.com/beamivalice/sushi/issues/114)); a finished download shows within seconds,
  and Stop or shutdown during its last step no longer misreports or crashes; the web UI never shows an older answer
  over a newer one. `--expert-cache-bias` (0 to 2) now serves streamed Qwen STQ packs, and `sushi kld capture` always
  captures with exact routing.
- **Thanks** @catalinb13 for the debug line that names every term of a prefill's memory bill (`--log-level debug`).

---

## v1.7.2 — Memory you can count on, faster concurrent Qwen

Bugs fixed in this release, by severity and area:

| Severity | Memory & admission | Server & API | Models & loads | Engine & tests | Total |
|---|---|---|---|---|---|
| High | 21 | 10 | 2 | 2 | 35 |
| Medium | 21 | 16 | 8 | 4 | 49 |
| Low | 17 | 21 | 7 | 6 | 51 |
| Total | 59 | 47 | 17 | 12 | 135 |

- **The context sushi names is the context it admits**: requests are checked against the GPU limit macOS declares
  (`iogpu.wired_limit_mb`) less one safety margin, as in 1.6.0, not against free RAM that other apps move. A 64 GB Mac
  at the recommended limit serves Qwen3.8-Flash-Next STQ 2.75bpw at a 262K context with kv8 and images. A request that
  fits once the running ones finish now waits its turn instead of being refused, and the margin is a setting
  (`--wired-margin-gib`, Settings › GPU memory).
- **Concurrent Qwen requests are faster on Sushi Cooler**: sampled requests draft with MTP again (up to 28% more
  throughput at two rows), four joined requests read their hyper-connections in one pass (11% faster), and prefill no
  longer waits between chunks. DeepSeek-V4.1 prefills 8,192 tokens a chunk by default.
- **A thinking model never ends on an empty turn**: when a model stops inside its thought with no answer or tool call,
  sushi closes the thought and lets it continue once, on chat completions, `/v1/messages` and Responses, and says so in
  `finish_details`. On by default; turn it off in Settings › Replies or with `--no-continue-after-thought`. A client can
  also continue a reply that holds only its thought.
- **Exact memory bills**: every request reserves its cache at its last row before anything writes, the prefill's last
  forward is billed at its full width, and a DeepSeek-V4.1 prompt of a million tokens is admitted and runs. Cached
  conversations restored on the MLX engine no longer copy their cache every token.
- **Stricter, clearer APIs**: logprobs list exactly the text a reply returns; a field of the wrong type is refused by
  name; a reply cut inside a tool call never returns half a call; HTTP heads, chunked bodies and WebSocket frames follow
  the protocol to the byte; every request after a shutdown gets the shutdown error.
- **Model management you can trust**: one folder is one model however its path is spelled, `--max-resident-models` holds
  while two models load, a failed load names its own failure, and `sushi kld` without `--ssd-budget-gb` takes serve's
  memory default (fully resident on a 192 or 256 GB Mac).
- **Thanks** to @balr0g and @NikolaKrstic94 for the logs that found both memory causes, and to @yanun0323 for the
  thinking-turn report and the Strata numbers behind it.

---

## v1.7.1 — Sushi Cooler, made right: memory, refusals, long conversations

Bugs fixed in this release, by severity and area:

| Severity | Memory & admission | Refusals & UI | Server & API | Engine & tests | Total |
|---|---|---|---|---|---|
| High | 14 | 13 | 5 | 4 | 36 |
| Medium | 10 | 8 | 1 | 8 | 27 |
| Low | 7 | 2 | 2 | 8 | 19 |
| Total | 31 | 23 | 8 | 20 | 82 |

- **Every request stays inside the memory it was admitted with**: Qwen3.8's speculative requests are now billed for what
  their draft rounds hold (a short one needs up to about 560 MB more free; the advertised context does not move),
  DeepSeek counts its memory margin once, and a raised `--wired-margin-gib` applies once again, under the wired limit,
  as on 1.6.0. Leaks after a failed speculative request, after joined requests with a logit bias, and after every reload
  of an EXL3 or STQ pack are closed; concurrent and sampled requests decode together on Sushi Cooler again, and a
  failure fails only the requests it touched. Where free RAM rather than the GPU limit binds, the advertised context is
  now the one a request at that length is admitted at, so it can come out smaller.
- **Long Qwen3.8 conversations keep going**: when a turn shares the last turn's cached entry and nothing else frees
  enough room, the turn takes that entry over instead of being refused, whether it adds to the conversation, is shorter
  or regenerates the last reply (on a 32 GB Mac, a 131k-token turn that was refused is now served); turns that share
  part of an entry keep their restore points and prefill less.
- **DeepSeek-V4.1 is steadier**: a long prompt no longer re-reads decoder layers from the SSD while other requests
  decode or after a failed memory borrow, regenerating a reply reuses the conversation, a cancelled turn no longer
  costs its retry the cache (or hands it another conversation's), and an image request is no longer refused for memory
  a prompt of the same size gets. A greedy or seeded DSpark request on the release checkpoint repeats its text: on an
  M5 Ultra 256 GB with its experts streamed at `--ssd-budget-gb 200`, 26.6 tok/s decode cold and 38.6 tok/s repeated.
- **Refusals say what to do**: a request or load refused for memory names the `max_tokens`, context and SSD streaming
  memory that fit, offers streaming when a pack only fits streamed, names the Settings label beside each flag, prints
  one unit with the need rounded up and what is available rounded down, and never suggests a wired limit past the Mac's
  RAM. Sushibar shows the whole reason, the web page keeps it on screen until dismissed, every request to a refused
  model gets it, and a load the GPU limit refuses answers at once.
- **APIs and server**: errors on `/v1/messages` come in Anthropic's shape; a Responses WebSocket turn refused before it
  runs ends with an error frame, and `store: false` is echoed as sent; a client that stops reading no longer blocks an
  unload (a busy unload answers 409 within 30 s); a large SSD prompt cache
  no longer stops new connections; the web page's Thinking panel stays where you scroll it. The HTTP request-size limit
  is a setting, `server.max_request_mb` (Settings > Server, 1-1,024 MiB, 128 by default): thanks @Cianidos.
- **On the MLX route** (`--qwen-mlx-engine`, GLM-5.3-Flash, MiMo): a kv8, kv6 or kv4 cache grows on MLX's page grid, so
  its appends are never copied past the bill; a bill moves by a few MB, and on a tight Mac the advertised context can
  drop by a few hundred tokens. Sushi Cooler is unchanged by this.
- **Known issue**: DeepSeek-V4.1-Flash's FP8 release checkpoint does not load at its default SSD streaming memory on a
  256 GB Mac; set `--ssd-budget-gb 215` (the refusal names it). Thanks @nikolay-bratanov, @younesehb, @NikolaKrstic94
  and @cyrilmhansen for the reports behind this release.

---

## v1.7.0 — Sushi Cooler by default, faster DeepSeek, a lighter prompt cache

- **Qwen3.8 and DeepSeek-V4.1 run on Sushi Cooler, sushi's own Metal engine, by default**: every Qwen3.8 STQ pack and
  its BF16 checkpoint, and every DeepSeek-V4.1-Flash pack including its own release checkpoint, prefill, decode, batch
  concurrent requests and read images on it, on M1 through M5 Macs, with the tokens MLX gives. A repeat start skips the
  engine's warm-up, and nothing compiles mid-request. `--qwen-mlx-engine`, `--ds41-mlx-engine` or the model's Cooler
  checkbox keeps a model on MLX.
- **DeepSeek-V4.1-Flash is faster and steadier**: about 3% faster decode, faster long-prompt prefill, about a third less
  CPU while generating, cached turns that answer about 120 ms sooner, and agent turns that no longer re-read their
  previous reply. Sampled replies no longer slip in a random token (1.6.1-dev2 and 1.7.0-dev1), and greedy answers no
  longer depend on drafting or chunk size. On a Mac that streams its experts from the SSD, a new opt-in setting, "Faster
  SSD streaming (not exact)" in the web UI or `--expert-cache-bias`, trades a little answer quality for speed: the
  router favours an expert already in memory over a slightly better one it would read from the SSD (about 2x faster
  decode at 0.2 on a 64 GB Mac, about 30% at 0.5 on a 32 GB Mac whose cache holds far fewer experts; off by default, so
  answers stay exact). Thanks @odokododok for it.
- **A lighter prompt cache**: a Qwen3.8 conversation writes about three quarters less to the SSD (six turns on the STQ
  4bpw pack: 370 MB instead of 1,409 MB, same replies), holding its newest restore points in up to 250 MB of RAM so a
  regenerated answer restores at once, even after a restart. The SSD cache is back to full speed when saving and
  restoring, and stays within its budget on disk.
- **Less CPU, sooner answers**: about 20% less CPU over a full benchmark on Qwen3.8-Flash-Next with decode about 5%
  faster, and a 400-turn tool-calling conversation builds its prompt in 2 to 4 ms instead of up to 0.6 s.
- **Every request runs inside its memory budget**: a wide prefill no longer runs a 32 GB Mac out of memory, a 1536²
  image on Qwen3.8 takes 1.9 GB instead of 22.8 GB, and what does not fit is refused by name instead of crashing.
- **Exact prompts and tool calls on every API**: chat, Anthropic Messages and Responses render one prompt and say one
  reply; tool arguments arrive spelled as the model wrote them; GLM's forced tool calls are enforced as Qwen's are; a
  strict JSON schema is enforced as written or refused with a reason; `min_p` sampling joins every API and the chat
  page.
- **Removed: `--mtp-typical`, `--mtp-tokenv3` and `--mtp-greedy-tail`**, with their settings: speculative decoding
  accepts drafts by the exact rule only, so a seeded request repeats its text. A settings file that still names them
  loads with a warning.

---

## v1.6.0 — Stability, UI and Architecture Refactor

- **Qwen3.8-Flash-Next prefill keeps its speed on 64 GB Macs**: when macOS pushes the n-gram table out of memory beside
  the weights, prefill now keeps its parallel reads instead of walking the table from the SSD, which had halved its
  speed since 1.5.1; `QWEN4_PLE_PREFETCH_PREFILL=1` is no longer needed. Thanks @wjjchen for the report.
- **Context extension is a per-model setting**: the Models page runs Qwen3.8-Flash-Next with YaRN ×2 or ×4 over its
  native window (`yarn_factor` in `model-settings.json`), shows the resulting window before loading, and keeps separate
  prompt-cache entries per setting, so a 256 GB Mac can serve the BF16 pack or a custom pack at long context. A
  `--ctx-size` above the window is refused. Thanks @Cianidos for the request.
- **Nothing is silently clamped or ignored**: a request value out of range (`temperature`, `top_p`, `top_k`, penalties,
  `logprobs`, `seed`, a negative `max_tokens`) or a strict `json_schema` the server cannot enforce is a 400 that says
  why, and a launch flag that cannot work as given (`--mtp` with `--no-mtp`, an empty `--api-key`,
  `--max-concurrent 0`) exits with an error instead of being overridden.
- **A failure no longer outlives its cause**: a model refused for its SSD budget or memory limit loads again once the
  setting is lowered, with no restart; Load retries a failed model with the current settings; a refused Save clears when
  the value is fixed; and an SSD prompt cache declined at load (a full volume) re-attaches by itself. A model's page
  shows the Mac's three wired-memory limits with one copyable `sudo sysctl` command (thanks @Cianidos).
- **A sturdier web page**: settings are checked before they are sent, errors name their remedy instead of showing
  Offline, the chat opens on the model loaded last and follows the loaded model, a message can be edited and resent,
  each pack shows its in-memory and full weight size, the models folder is picked on the Models page, and the markdown
  renderer draws task lists, strikethrough, table alignment and bare links.
- **Fewer first-chat failures**: the first chat after loading a Flash-Next pack that streams its experts, an unloaded
  DeepSeek-V4.1-Flash missing from the chat page, a burst of reloads that loaded one model twice, and an MLX error left
  over from a load no longer fail a request; a request that fails inside the engine now logs why.
- **For hosts that vendor the engine**: each architecture is a self-contained module (`-Darchs` builds without any of
  them), `sushi_exl3` names no architecture, its deprecated aliases are gone, and its re-vendor contract is written down
  with a `version` constant. Model output is unchanged.

---

## v1.5.1 — Thinking effort settings, fuller prompt-cache reuse, faster Qwen trellis packs

- **Thinking effort is a setting**: Settings › Inference › Thinking effort sets, for Qwen, DeepSeek and GLM, which
  effort words are offered, what each one asks the model for and how many thinking tokens it may spend, from the next
  request with no reload. DeepSeek-V4.1-Flash gains real `medium` and `xhigh` levels, and Qwen set to think off stays
  off. `--reasoning-budget` is removed: use the table, or a request's own `reasoning_budget_tokens` / `budget_tokens`;
  a numeric `reasoning_effort` is now refused instead of ignored.
- **Follow-up turns reuse the whole conversation**: Qwen3.8-Flash-Next restores the previous reply on the next turn
  instead of reading it again, which halved the prompt work across our eight-category test conversations, in the RAM
  and the SSD prompt cache. A full memory cache now trims an idle session back to a restore point instead of dropping
  it, and DeepSeek-V4.1 restores an image conversation after a restart again. Thanks @cyrilmhansen for the report.
- **Faster Qwen trellis packs, and DeepSeek prefill**: Qwen3.8-Flash-Next packs with a trellis trunk decode code about
  15% faster with prompt lookup and about 6% faster overall, prefill long prompts up to 10% faster, and answer the
  first prompt after a load about twice as fast. DeepSeek-V4.1 prefills 2-3% faster, and its first long prompt after
  an update about 9% faster. Output is unchanged.
- **A clearer web page and menu bar**: the Dashboard has fourteen charts you can pick and order, which move only when
  something changes; the web page and sushibar share plain labels (Generation speed, Prompt speed, Prompt cache), and
  every chart, setting and badge explains itself in a tooltip that also names the engineering term. A page opened at
  a LAN address of a `--host 0.0.0.0` server can now load and unload models. A Cancel button stops a running request
  (thanks @chuaaron), and `/metrics` reports speculative decoding and prompt cache tiers.
  Settings gains "Skip the memory check before loading" for a Mac whose model fits but is refused (thanks @Cianidos).
- **Download packs from the web page**: Models › Available lists the published Sushi packs, recommends one for this
  Mac and downloads it with progress, Stop and Resume. A pack that is being updated, or whose update stopped half way,
  cannot load until it is complete, and Settings can turn every automatic update check off.
- **sushibar does more**: Log, Update and Quit buttons, a status card that says why a server stopped, servers bound to
  a Tailscale or LAN address, a Listen on LAN switch for the servers it starts (thanks @corysus), and a Port menu
  that keeps the ports you use. The default port is a setting.
- **MiMo-V2.6-Flash leaves the supported list**: it still loads and serves, but releases no longer test, benchmark or
  tune it; 1.5.0 was its last supported release.

---

## v1.5.0 — Menu bar, new dashboard, 10x lighter DeepSeek cache, trustworthy pack updates

- **`sushibar` puts sushi in the menu bar**: a native app beside `sushi` shows live decode speed and a status card
  (model, memory, prefill, GPU clock, a five-minute decode graph), starts and stops the server on any port, opens the
  dashboard and chat, and installs sushi updates.

  <p><img src="https://raw.githubusercontent.com/beamivalice/sushi/main/docs/assets/sushibar-running.png" alt="sushibar with a model running" width="316"> <img src="https://raw.githubusercontent.com/beamivalice/sushi/main/docs/assets/sushibar-stopped.png" alt="sushibar with the server stopped" width="312"></p>

- **DeepSeek-V4.1's SSD prefix cache writes about 10x less**: each context row reaches the SSD once per conversation
  instead of once per turn, so a turn's write no longer grows with the context. Over a week of long agent sessions 1.4
  wrote 120 GB to the cache, about 100 MB a turn; 1.5.0 writes about 9 MB a turn, and a 30-turn session from 72k to 176k
  tokens wrote 0.8 GB instead of 3.8 GB with the same restore after a restart. Caches from earlier versions are not
  read; clear them in Settings.
- **A new web page that opens on the Dashboard**: Dashboard, Chat, Models and Settings tabs (Cmd+1 to Cmd+4); a Compact
  view with one point per finished request and the GPU clock beside utilization; Models and Settings edit each model's
  settings and the SSD prefix cache, offering only what that model honours and naming the volume the cache writes to
  with its free space (thanks @cyrilmhansen). The page answers while a model is still loading, and metrics are on by
  default.
- **Pack updates you can trust**: `sushi pull` compares file contents instead of sizes and verifies every download, a
  pack folder that mixes two uploads is refused at load naming the file, and `sushi list`, the Models tab and `sushibar`
  say when a newer revision of your pack is published.
- **DeepSeek-V4.1 pair-major packs**: a new expert layout the streaming engine reads straight into its pools; `sushi
  repack <pack>` converts a downloaded pack in place, or `sushi pull` fetches the new revision once it is published.
  Versions before 1.5.0 refuse a pair-major pack by name.
- **Faster, steadier DeepSeek-V4.1 decode**: DSpark verifies up to seven copied tokens a round when a reply echoes its
  context (ported from CommunityServe/plugins, thanks @STRML), greedy text no longer varies between runs, decode spends
  less CPU per token, streamed experts fill faster with identical output, and `--ssd-prefetch N` makes expert prefetch
  opt-in under an SSD read cap.
- **Smaller fixes**: DeepSeek-V4.1 raw-text `/v1/completions` no longer stops at the first token, `sushi bench` no
  longer needs sudo, redirected output appends instead of overwriting, `sushi update --check` names a network failure,
  and the Models list hides test fixtures and no longer counts linked Engram shards as the pack's size.

## v1.4.1 — Faster DeepSeek prefill, DeepSeek with no flags

- **DeepSeek-V4.1 prefills up to 47% faster and decodes up to 13% faster**: on an M5 Max with the 1.75bpw pack at 128K
  tokens of code, prefill goes from 829 to 1,217 tok/s and decode from 63.7 to 72.0. The attention core runs on the
  matrix units, the shared expert rides the routed experts' launches, a prompt chunk another chunk follows skips the
  decoder tail, and the hyper-connection mix runs on a better tile; only the attention change moves output, at rounding
  level with KLD unchanged within noise.
- **DeepSeek-V4.1 runs with no flags**: a 1,000,000-token context, a 256,000-token answer budget, and an SSD budget from
  the Mac's RAM: 80 GB on a 96 GB Mac, 96 GB on a 128 GB Mac (108 GB with `iogpu.wired_limit_mb` at 120000 or more),
  fully resident on a 192 or 256 GB Mac. `--ctx-size`, `--max-tokens` and `--ssd-budget-gb` still override them.
- **DeepSeek-V4.1 needs less memory and runs on more Macs**: prefill takes about 8 GB less, the token embedding is read
  from SSD, the routers stay as stored and the image tower is half the size, all returned to the expert cache; M1 and M2
  Macs no longer abort, seeded requests repeat exactly, and a JSON schema keeps DSpark on.
- **Qwen and GLM do less work per token with byte-identical output**: fewer GPU launches per MoE layer, agent turns no
  longer prefill the previous thought again, SSD restore points every 8192 tokens up to 1M, and a reasoning budget keeps
  MTP and DSpark speculating through the answer.
- **Streams match the non-streamed answer in more cases**: `<think>` tags quoted in code and thoughts re-opened
  mid-answer stream as the non-streamed reply holds them, five more malformed tool-call shapes parse, `/v1/responses`
  keeps the model's reasoning across a tool loop, and a chat template that fails is refused by name.
- **Server additions**: `/v1/messages/count_tokens` for Claude Code, `POST /metrics/enable` and SSD-cache write metrics
  on the dashboard, a queued request says so, GIF and BMP images, idle models unload before a long prompt is refused,
  and a running stream keeps a quarter of the time while another request prefills.
- **Code for models sushi does not serve is gone**: `/v1/embeddings`, the nvfp4 quantization mode, GGUF discovery and
  unused tool-call dialects; a GGUF path is still refused by name.
- **Thanks** to @stooit for the batched-decode `!` fix (#74), @cosmic-quokka for `count_tokens`, @cyrilmhansen for the
  cache-write metrics request, and @STRML for the plugin attention work this release ports.

---

## v1.4.0 — DeepSeek-V4.1-Flash, Qwen STQ 2.75bpw, sushi bench

- **DeepSeek-V4.1-Flash on a 128 GB Mac**: the new DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw pack (332 GB with its Engram tables) streams its routed experts from the SSD within `--ssd-budget-gb`, with DSpark speculative decoding, image input on by default, up to 1M tokens of context, DSML tool calls, thinking at high effort by default and `--drop-expert` to trade a few re-routed experts for memory. Greedy DSpark output is the same from run to run on the same Mac (`SUSHI_DSV41_DSPARK_EXACT=0` trades that for a plain step about 0.3 ms faster). On an M5 Max it decodes 76.6 tok/s at 4k on code and 49.3 on prose, and prefills 1,024 tok/s (sushi bench, `--ssd-budget-gb 108`).
- **Long agent sessions on DeepSeek resume where they left off**: the SSD prefix cache keeps a restore point every 8192 tokens, a follow-up turn that diverges inside the last answer rolls the live state back in place with no SSD read, a thinking turn restores from its own thought, and a request may carry up to 1024 images, of which only those the restored prefix does not hold are decoded and encoded again.
- **Qwen3.8-Flash-Next Sushi-STQ-2.75bpw** replaces Sushi-2.6bpw and Sushi-3bpw as the 64 GB recommendation (`sushi pull qwen3.8-flash-next`, KLD 0.0692 at 16x512). Qwen now thinks at medium effort by default, runs Claude-style `<function_calls>` markup as tool calls, and skips the MTP head's 1.2 GB at load under `--no-mtp`. `sushi pull` and `sushi list` use the token `hf auth login` saved, so a private pack you have access to lists with its size and pulls without `HF_TOKEN`. Thanks to [@bobosola](https://github.com/bobosola) for the report (#63).
- **Faster speculative decoding**: Qwen verifies 2 to 8 rows at an even price per row (an eight-row verify about 16% faster), DFlash2 now serves Qwen's image, video and sampled requests (about 1.7-2x plain decoding), GLM-5.3-Flash gets adaptive DFlash2 over 2 to 8 rows, and Macs without matrix units verify 3 to 8 rows up to 2x faster, all with output byte-identical to before.
- **Memory you can trust**: admission plans under the GPU memory other apps hold and counts MLX's command buffers, a Metal out-of-memory failure no longer fails the request after it, DFlash2 reserves exactly what it uses (about 2.8 GB more fits at 1M context), and DeepSeek keeps MLX's buffer pool inside its budget. Thanks to [@holistech](https://github.com/holistech) for the report (#61).
- **`sushi bench`** drives a running server through the release bench: one cold prefill in 8k restore windows up to 128k and three decode samples a rung, on a code and a prose corpus, with the GPU clock read beside every request. `frequency_penalty` now follows OpenAI's definition.
- **`sushi convert exl3 --codebook` is now `--expert-codebook`** (breaking): `--codebook mcg` becomes `--expert-codebook exl3-mcg` and `--codebook mul1` becomes `--expert-codebook exl3-mul1`; packs and resumable runs are unchanged.

## v1.3.0 — Qwen EXL3 Quantizer, Adaptive DFlash2, KV6, Dashboard

- **Qwen3.8-Flash-Next EXL3 quantizer**: `sushi convert exl3` writes a Sushi pack from the BF16 checkpoint at the rate you pick, with the trunk in the format the packs serve; runs resume where they stopped, keep finished layers and packs, and fit their Metal threadgroups to any Apple GPU. Check the result with `sushi kld`. Thanks to [@cosmic-quokka](https://github.com/cosmic-quokka) for the M2 Pro report (#57).
- **Adaptive DFlash2 for Qwen3.8-Flash-Next**: point `--drafter` at the DFlash2 drafter and Qwen verifies 2 to 8 draft rows per round as the drafter's confidence pays, up to 20% faster than MTP on Sushi-2.6bpw and level with it on Sushi-4bpw (`--drafter-min-depth` / `--drafter-max-depth`); MTP stays the default. Thanks to [@1RAFAL](https://github.com/1RAFAL) for the request (#59).
- **`--kv-quant 6` on all three models**: a 6-bit KV cache between kv4 and kv8 for Qwen, MiMo and GLM, also as `kv_quant` 6 in `model-settings.json` and per request; GLM stores its MLA latent at 6 bits and keeps DFlash2 and prefix reuse.
- **Web UI Dashboard**: a Chat | Dashboard switch in the top bar with live throughput, requests, GPU and memory charts plus sessions and models tables (needs `--metrics`); switching never interrupts a chat. Thanks to [@cosmic-quokka](https://github.com/cosmic-quokka) for the dashboard (#55).
- **Requests that used to fall back now run as asked**: MTP stays on with `presence_penalty` and `repeat_penalty`; Qwen serves `high` and `max` effort as `xhigh`, GLM serves `medium` as `high` and `xhigh` as `max`, each with a notice in the log and the response.

## v1.2.4 — Faster Qwen3.8-Flash-Next, more context admission, image cache

- **Qwen3.8-Flash-Next Sushi-2.6bpw decodes faster with the same output**: its expert kernels run about 10% faster
  per layer, about 2-4% per forward when MTP verifies drafts.
- **Twice the context on a 32 GB Mac**: Qwen3.8-Flash-Next streamed from the SSD stops billing memory it never
  uses, so Sushi-2bpw on a 32 GB Mac advertises 261k tokens instead of 140k and serves a 250k-token prompt, and a
  context that loads is one its own requests admit.
- **An interrupted `sushi pull` resumes instead of reporting the pack downloaded**: `sushi pull` now checks every file
  against the pack's listing, which also finishes a folder an earlier version left short, and `sushi list` no longer
  shows a pack as downloaded while a pull of it is unfinished.
- **Qwen3.8-Flash-Next decodes long prompts faster with the same output**: decode without MTP runs about 5% faster
  from 4k to 32k tokens of context.
- **Image conversations keep their prompt cache across a restart**: an SSD prefix-cache record now carries the images
  it was computed under, so a text -> image -> text conversation restores past its images instead of re-reading
  everything after the first one, and a changed image still invalidates only what follows it.
- **A thinking budget in the web UI**: a budget box beside the effort menu shows the chosen effort's thinking-token
  cap and takes a typed value for the request.
- **Quoted control tokens in a message no longer end the turn**: `<think>`, `</think>` or `<|im_end|>` written as text
  in a user, system or tool message (a source file Claude Code read) stays text instead of reading as a real boundary.

## v1.2.3 — Faster GLM, 32-bit Qwen GDN state

- **GLM-5.3-Flash is faster with the same output**: decode without DFlash2 runs about 9% faster and prompt processing
  about 5% faster, token for token identical to before.
- **Qwen3.8-Flash-Next forgets at its true rate**: the linear-attention decay gate and recurrent state are now f32,
  which a bf16 gate rounded to "never forget" for the slowest heads. A cached checkpoint grows by 54 MB and four-stream
  throughput drops about 2%, so `--qwen-gdn 16` keeps the bf16 state (the gate stays f32) to save memory on smaller
  Macs, and the 32 GB, 48 GB and 64 GB launch lines use it. `--qwen-gdn` now takes `32` or `16`: drop a v1.2.2
  `--qwen-gdn fp32`, which is the default now. The Qwen SSD prefix cache starts empty on the first boot after this
  change, since older entries hold a bf16 gate.
- **64 GB Macs boot the recommended context again**: the load check no longer asks for 1 GB more than the requested
  context needs, which could refuse the documented 64 GB launch (`--ctx-size 250000`) in v1.2.2.
- **GLM keeps its speed in `sushi run`**: DFlash2 now stays on for requests that carry `logit_bias` or
  `tool_choice: "none"`, which every `sushi run` turn sends, so thinking answers there decode about 40% faster.
- **Less memory per request with the SSD prefix cache**: Qwen and GLM write each prefill checkpoint to the SSD as they
  go and keep only the newest two in memory, where they held up to 16 and 9. A long Qwen request bills about 1.7 GiB
  less (0.9 GiB at `--qwen-gdn 16`) and a GLM one about 1.3 GB less, so a 48 GB Mac now reaches 200k tokens on
  Sushi-2bpw (was 160k) and a 64 GB Mac 528k on Sushi-2.6bpw (was 480k). With a RAM prefix cache beside the SSD,
  Qwen, GLM and MiMo keep only an entry's newest two restore points in RAM. Restores from the SSD give the same output,
  and a long GLM prompt sent again restores from its very end instead of re-reading its last 2k tokens.
- **Small Macs get the context they advertise**: Qwen's auto context is now the largest one its request admission
  accepts, so a prompt within the advertised context is no longer refused on a tight Mac, and the load check honors a
  raised `iogpu.wired_limit_mb` instead of refusing a model that limit fits.

---

## v1.2.2 — GLM on 96 GB, faster loads, built-in file editing

- **GLM-5.3-Flash on 96 GB Macs**: the new Sushi-2bpw pack serves GLM-5.3-Flash with DFlash2 and images on a 96 GB
  Mac, with a 512K context at 8-bit KV (300K at BF16). `sushi list` shows every Sushi pack with its size, whether this
  Mac fits it and which one to pick; `sushi pull` warns before pulling a pack that will need `--ssd-budget-gb`.
- **Faster loads**: weights load without filling the macOS file cache, so a large load no longer compresses or swaps
  the weights already in memory. GLM-5.3-Flash Sushi-2.4bpw is serving in 12 s instead of 22 s and MiMo-V2.6-Flash
  in 15 s instead of 26 s, with about 57 GB less memory compression each. Thanks @ViRb3.
- **Built-in file editing**: the chat page and `sushi run` can let the model create and edit files inside the folder
  you choose, switched per conversation with the Edit chip or `/edit on|off`; every write stays inside that folder.
  Thanks @lukadisanto for asking for it.
- **Agents and APIs**: Claude Code no longer counts cached context twice and compacts at half its real size;
  `/v1/messages` streams thinking live when tools are on; `tool_choice: "none"` stops stray tool calls; structured
  output follows `$ref`, so nested Pydantic and Zod models are enforced; a repetition loop inside a thought now ends
  the thought and lets the model answer; chat responses report their reasoning tokens; `sushi launch opencode` works
  with OpenCode builds without `--standalone`, and its `--think <effort>` is checked against what the model advertises,
  with `--persist` merging it into your OpenCode config behind a backup. Thanks @felk-dev.
- **Speed**: GLM-5.3-Flash drafts about 6% faster per DFlash2 round, EXL3 prefill no longer waits on the GPU to build
  host-side expert tables, and expert rates from 1.5 bits per weight take the fast kernels, all with identical output.
  On a slower GPU, a GLM DFlash2 commit no longer copies its whole reserved cache when it should append in place.
  Thanks @davidtai.
- **Memory and reliability**: the load check bills what each model really allocates plus 1 GiB instead of a flat
  7 GiB, and the available-memory figure no longer counts a resident model twice, so loads that fit are no longer
  refused. A stalled client is dropped after 30 seconds, model-load races are fixed, and a broken SSD cache entry is
  dropped instead of failing every later match.
- **Leaner engine**: 12% less source code, a 12% faster release build and a test build in half the time. `--help` lists every flag, and a bad value or stray argument stops before
  anything loads. `--fast`, prompt lookup decoding (`--pld*`), `--expert-cache-gb` (use `--ssd-budget-gb`),
  `--logit-bias-file`, `--embedding-max-length`, `--kv-attn-mode`, `--decode-attn-quant` and other flags with no real
  choice are gone; `--no-prefix-cache-ram` is now `--prefix-cache-mem off`. `sushi pull` downloads only from the
  `beamster` org, and over a hundred internal environment switches are removed. New: `--qwen-gdn fp32` keeps Qwen's
  recurrent state in f32.

---

## v1.2.1 — Safer prompt cache and server hardening

- **Prompt cache**: two sushi processes on the same model no longer share one SSD cache folder, which could return
  another session's answer; a restart on a nearly full disk keeps the cache, and loading a second model no longer
  deletes the first one's entries.
- **Crash fixes**: an empty `/v1/completions` prompt, deeply nested JSON and oversized WebSocket messages are refused
  with a 400 instead of stopping the server.
- **GLM-5.3-Flash**: after a client disconnects, the next request on a streamed GLM no longer fails; `sushi pull`
  now fetches the DFlash2 assistant, and deleting its BF16 source keeps DFlash2 on.
- **Tools and structured output**: earlier tool calls with empty or non-object arguments render in the model's own
  format, `anyOf`/`oneOf`/`$ref` parameters get their real types, and JSON-schema output stops cleanly on numbers and
  bounded arrays; `logit_bias: null` is accepted again.
- **CLI**: `sushi launch` quotes model names, `sushi serve` without `--model` honours the sampling flags, `update`
  no longer logs the API key, and `sushi run` accepts long pasted lines and filters terminal escapes from model output.
- **mlx-serve**: the guest manifest now lists GLM-5.3-Flash.

---

## v1.2.0 — GLM-5.3-Flash, 32 GB streaming, zero-RAM prompt cache

- **GLM-5.3-Flash**: the new Sushi-2.4bpw pack runs on 128 GB Macs (KLD 0.074 against the BF16 model) with image and
  video input, the full 1M context and DFlash2 drafting: 42–55 tok/s decode on an M5 Max. Up to four requests decode
  together.
- **Streaming with MTP**: `--ssd-budget-gb` streams any model's experts from the SSD, so Qwen3.8 Sushi-2bpw runs on a
  32 GB Mac at about 20 tok/s.
- **Prompt cache with 0 GB of RAM**: prompts are reused across turns from an SSD cache that sizes itself (up to 20 GB);
  keeping them in RAM is now opt-in with `--prefix-cache-mem`.
- **Faster**: MiMo decodes about 12% and prefills about 15% faster, Qwen3.8-Flash-Next prefills faster, and concurrent
  requests decode together on every model.
- **Agents and API**: `sushi launch grok` is new and opencode 2.x works again; streamed and non-streamed answers match
  byte for byte; penalties, `repetition_penalty` and `ignore_eos` work; GLM history renders exactly as its template.
- **Flags**: `--mtp-min-depth`/`--mtp-max-depth` replace `--mtp-depth`; new `--no-mtp-lookup` and `--gpu-warm-secs`;
  `--wired-margin-gib` defaults to 4 GiB.
- **Reliability**: long GLM sessions, memory pressure and restarts are handled cleanly, and an idle streamed server no
  longer uses CPU.

Thanks @cnsiva (request-budget defaults, `repetition_penalty`), @jasontitus (unique response IDs, the M1–M4 GLM fix,
portable GLM tests), @ShoichiTect (idle SSD-read workers) and @gomezvd (MTP on streamed Qwen).

---

## v1.1.1 — Long MiMo prompts and agent sessions

- **MiMo long prompts are admitted again**: a resident MiMo server now sizes requests against the GPU limit you set
  (`iogpu.wired_limit_mb`), not against what other apps happen to leave free, so a long agent session no longer gets
  "requires ~N MB GPU memory" on a 768k server; the prompt cache gives its memory back to a request that needs it.
- **`--prefill-chunk` is a maximum**: a request that does not fit at your chunk steps down to a narrower one instead
  of being refused. 2048 is the recommended value; wider chunks cost memory without prefilling faster.
- **Warm agent turns stop spiking memory**: a turn that reuses the cached conversation grows its KV buffers during the
  prefill, one layer at a time, instead of all at once on the first reply token, so long agent sessions stay admitted.
- **Claude Code on a local model**: `sushi launch claude` keeps each turn on one streamed request, and a request whose
  client disconnects now stops generating instead of running on for nobody.
- **Homebrew gets each release right away**: `brew upgrade sushi` sees a new version as soon as it is published.

---

## v1.1.0 — MiMo-V2.6-Flash and SSD streaming

- **MiMo-V2.6-Flash**: sushi's second model. `MiMo-V2.6-Flash-Sushi-2.3bpw` serves text and image input from one
  resident pack with native MTP, up to its full 1M-token context on a 128 GB Mac.
- **Sushi packs stream from SSD**: `--ssd-budget-gb N` keeps the trunk resident and streams the routed experts from
  SSD, so a Mac with less memory than the pack can serve it; replies are identical to a resident load. Every Sushi
  Qwen pack and MiMo-V2.6-Flash-Sushi-2.3bpw stream, and Sushi-2bpw serves on a 32 GB M1 Max at a 20 GB budget.
- **Faster Flash-Next**: on an M5 Max, Sushi-4bpw decodes 8% faster (83 -> 89 tok/s) and prefills a 10k-token prompt
  19% faster (1,796 -> 2,139 tok/s). oMLX's tensor-unit sparse attention now serves prefill from the first sparse
  chunk, GDN prefill runs a software-pipelined recurrence, batched decode overlaps GPU work with graph building, and
  `--prefill-decode-share` keeps decoders moving while a long prompt prefills. Thanks @STRML and @cowboycoderhq.
- **Better and smaller packs**: new expert weights for Sushi-4bpw (KLD 0.0632 -> 0.0592) and Sushi-3bpw
  (0.1047 -> 0.1036), and Sushi-2bpw for 48 GB Macs.
- **Live sessions on `/metrics.json`**: every in-flight request and every cached conversation, with its phase,
  context against the model's limit and the GPU memory its KV holds. Thanks @yoyo930021 and @ddalcu.
- **Updates itself**: `sushi update` installs the newest release after checking its SHA-256 and signature and keeps
  the old one for `--rollback`; a daily check, one-click update from the chat page, or `brew install
  beamivalice/tap/sushi`.
- **Fixes**: MiMo long-context memory returns to the OS, SSD prompt-cache restores keep one copy, JSON-constrained
  logprobs pair with their tokens, and a failed model load can be retried after a rescan. Thanks @brandondyal and
  @jasontitus; the EXL3 engine is now a module mlx-serve builds against, thanks @ddalcu.

---

## v1.0.5 — Sushi-2.6bpw at full speed

- **Sushi-2.6bpw for 64 GB Macs, as fast as Sushi-3bpw**: the new Qwen3.8-Flash-Next pack carries 43.95 GiB of
  weights, 5.4 GiB less than Sushi-3bpw, so a 64 GB Mac serves 250k tokens of context at 8-bit KV. Its experts now run
  on the same fast kernels as Sushi-3bpw's: 18% faster decode and 12% faster prompts on an M5 Max, output unchanged.
- **Faster Flash-Next decoding**: when a reply copies text already in the conversation (a file returned with an edit,
  a tool call carrying a file), speculative decoding drafts from that text, 16-21% faster file edits and 9-11% faster
  file writes; linear attention, hyper-connections and the sparse-attention indexer also take fewer GPU dispatches.
  Output is unchanged; several of these are ported from mlx-serve, thanks @STRML.
- **Long conversations stay cached**: by default the RAM prompt cache holds a whole conversation where memory allows,
  a session longer than the cache keeps the longest prefix that fits, and sessions past about 250k tokens restore
  from the SSD cache with half the memory. Ported in part from mlx-serve, thanks @STRML, @brandondyal and
  @celestial-rose.
- **Forced tool calls that work**: `tool_choice` `required` (Anthropic `any`) or a named function now makes
  Qwen3.8-Flash-Next call one of the declared tools on every API, after its thinking; naming an undeclared function
  is a 400. Streamed and non-streamed thinking are now the same text, and a continued reply resumes after its
  closed think block.
- **`--preserve-thinking on|off`**: keep every turn's thinking in the prompt (the default) or only the latest turn's,
  per model in model-settings.json or per request with `chat_template_kwargs.preserve_thinking`.
- **`sushi run qwen3.8-flash-next`**: `sushi run` and `sushi pull` name the Sushi packs (`:2.6bpw`, `:4bpw`, 3bpw by
  default) instead of models sushi does not serve.
- **Thanks, @jasontitus**: for this release's faster MTP verification on Flash-Next (hyper-connection weights read
  once per group of draft tokens), the fix that stops long prompts being refused while the GPU finishes earlier work,
  and the build-from-source docs, and, belatedly, for v1.0.4's 4x faster prompts on M1–M4 Macs and parallel n-gram
  reads on 64 GB Macs.

---

## v1.0.4 — Faster prompts and browser chat

- **Faster prompts on M1–M4**: Macs without the M5's neural accelerators read prompts about 4x faster on the EXL3
  packs (M2 Max, 3–4k-token prompts, default settings).
- **Faster Flash-Next prompts on 64 GB Macs**: when the n-gram table cannot stay in memory beside the model, prompt
  processing reads it in parallel by default instead of one row at a time.
- **Smaller contexts need less free memory to load**: resident Flash-Next EXL3 packs without separate sidecars or
  ANE now size load headroom from the chosen context instead of always asking for 7 GB above the weights.
- **Chat in your browser**: `sushi serve` and `sushi run` serve a chat page at `http://127.0.0.1:12345/` that streams
  replies, shows the model's thinking, takes images for vision models and keeps your conversations in the browser.
- **`/cd <folder>` in `sushi run`**: moves the folder the file tools and relative `/image` paths read from, the prompt
  always shows that folder and whether tools are on, and a model that asks for a file outside it now suggests `/cd`.

---

## v1.0.3 — Hotfixes

- **Prompt cache**: re-packing a model in place no longer restores stale SSD cache entries, and the RAM cache stays
  within its cap when every entry is in use.
- **Video and labels**: multi-part videos that fit are no longer refused, and `/v1/models` names an EXL3 pack's
  expert rate beside its dense width.

---

## v1.0.2 — Hotfixes

- **Stability**: two cached conversations can no longer share a prompt-cache key, a failed long-context cache copy no
  longer frees memory twice, and very low temperatures behave the same with and without MTP.
- **Memory and loading**: two resident models no longer over-commit memory at admission, and packs with invalid EXL3
  rate stamps are refused by name.

---

## v1.0.1 — Hotfixes

- **Tool calls and streaming**: streamed tool calls are always valid JSON, the reasoning budget applies to tool replies
  and Anthropic streams, and a disconnected Responses request is no longer stored as completed.
- **Prefix cache and loading**: fixes for SSD cache restores and failed cache writes, and malformed pack configs are
  refused by name.

---

## v1.0.0 — Qwen3.8-Flash-Next, sushi-packed

![Sushi-3bpw decode and prefill from 4k to 1M tokens on an M5 Max](https://raw.githubusercontent.com/beamivalice/sushi/main/docs/assets/perf-sushi3bpw-1m.png)

- **Two Qwen3.8-Flash-Next packs, EXL3 experts**: Sushi-3bpw (49.3 GiB, for 64 GB Macs) and Sushi-4bpw (63.7 GiB, for
  96 GB and up). At about 50 GiB, Sushi-3bpw has half the KLD of mlx-serve's iQ-MLX 3.3bpw; Sushi-4bpw matches oMLX
  oQ5e's quality in 20 GiB less memory.
- **Up to 1M tokens of context on one Mac**: 94 tok/s decode and about 1,900 tok/s prefill on an M5 Max, still 57 tok/s
  at 1M, with the 8-bit KV cache and the model's own MTP draft head on by default. `--mtp-typical 0.2` makes sampled
  decoding 15-20% faster.
- **Images in every API**: OpenAI chat and Responses, Anthropic messages and tool results all carry images to the
  vision tower, each where it was sent, and a large image needs about half the memory it did.
- **A drop-in local server**: OpenAI- and Anthropic-compatible HTTP on `127.0.0.1:12345`, clear of mlx-serve's 11234.
  `sushi run` chats in the terminal with read-only web and file tools, `sushi launch` sets up Claude Code, pi, omp,
  opencode and codex, and one thinking-effort vocabulary (off to max) works across every API.
- **Memory you can plan**: a load that would not fit is refused by name, concurrent long prompts wait instead of
  crashing, an unload answers once its memory is free, and `/v1/models` reports the real resident size.
- **Install with curl**: one ad-hoc signed binary for Apple Silicon on macOS 26.2 or later, with no Python at serve time.

---
