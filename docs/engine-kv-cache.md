# Engine: KV cache, kv-quant, and SSD KV offload

KV cache storage layouts, affine quantization (`kv8`/`kv6`/`kv4`/dense BF16), growth and reservation rules, GDN recurrent state widths, experimental SSD KV page offload, and byte-stability rules.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [engine-prefix-cache](engine-prefix-cache.md), [qwen4-qsa-long-context](qwen4-qsa-long-context.md), [mimo2-arch](mimo2-arch.md), [engine-memory-admission](engine-memory-admission.md), [engine-kernels](engine-kernels.md).

## Code map

| File | Role |
|---|---|
| `src/kv_cache.zig` | `KVCache`, `KVCacheEntry`, `DenseKVView`, `SlidingView`, `Hold`, `nextCapacityPolicy`, `heldRows`, `reservedTokens`, `shrinkToRows`, `ringCheckpoint` |
| `src/kv_quant_config.zig` | Pure host-tier `Scheme` (`off`, `affine`), `KVQuantConfig` (`engine_default = kv8`), `KvCacheChoice`, packed geometry (`packedWords`, `unpackedDim`) |
| `src/kv_quant.zig` | Affine quantize/dequantize (`mlx_quantize`/`mlx_dequantize`, group 64) and fused Metal quantize-and-append kernel (`sushi_kv_quant_append`) |
| `src/kv_offload/{mod,pool,store,io_engine,window,warmup,types}.zig` | Engine-neutral host-testable SSD KV page-offload manager, slab pool, `.kvp`/`.kvi` delta/base store, async `pread` I/O engine, encode-ahead window ring |
| `src/arch/kv_offload.zig` | Comptime `KvOffloadTraits` dispatch for page geometry, `.kvp` spill bills, and auto-context clamping |
| `src/billing/{policy,ledger_plan,legacy_mlx}.zig` | Static-bill `ledgerArch` vs legacy `kvDequantScratchBytes` and cache-capacity billing |

## Defaults and flags

- **`kv8` is the engine default** (`KVQuantConfig.engine_default`: 8-bit affine, group 64). Loads log `[kv-cache] <kv8|kv6|kv4|off> (<default|--kv-quant|model-settings.json>)`; `/props` reports `settings.kv_cache` and `/v1/models` reports `meta.kv_cache`.
- **Flag & precedence**: `--kv-quant 8|6|4|16` (`16` / `off` / `0` = dense BF16; `KvCacheChoice.resolve`): per-request `kv_quant` (`parseKvQuantOverride`, supported on all generation endpoints including `/v1/completions`) > `--kv-quant` > `model-settings.json` `kv_quant` > `kv8` default. `kld capture|compare` teachers stay dense; the Qwen4 MTP head KV stays dense unless `--mtp-head-kv-quant` is passed.
- **Per-arch KV width rules**:
  - **GLM (`glm5_next`)**: uses `kv8` by default on its MLA latent backend (`glm5_latent.zig`, 544 B/row for 512-wide latent); `kv6` is supported (416 B/row); `kv4` is refused.
  - **Mistral 5 (`mistral5`)**: requires `kv8` (`--kv-quant 8` only) for its FP8 DSA cache; its MTP head KV defaults to FP8 (`src/mistral5/mistral5_flags.zig`).
  - **Hy4-Flash (`hy_v4_flash`)**: latent cache supports `kv8` or `off` (`16`/`0`) only (`kv6`/`kv4` refused).
  - **Step-5 (`step5_vl`)**: supports `kv8`/`kv6`/`kv4`/`off` on 64-aligned `head_dim`; **DeepSeek-V4.1 (`deepseek_v41`)** has no KV cache to quantize and refuses `--kv-quant`.

## The kv-quant contract

- **Single read boundary**: every attention path (including batched) reads through `KVCache.denseView` (or `denseViewPacked`). `DenseKVView` exposes the affine triple `(q, scales, biases)` (`has_quant_triple`) for packed kernels or dequantizes to the scales' activation dtype (preserving f16 without widening through bf16).
- **Prefix-cache isolation**: entries record `Entry.quant_config`; a request never restores an entry committed at a different KV width (`tests/test_kv_quant_per_request.sh`).
- **Bit widths (`group_size = 64`)**:
  - `kv8` (8.5 bits/elem): 4 values/word (`D / 4` u32 words).
  - `kv6` (6.5 bits/elem): 4 values per 3 bytes (`D * 6 / 32` words; custom readers unpack bytewise via `sushi_kv_unpack8` or 3-word units in matmul2d; GLM uses `sushi_latent6`). Batched affine append and fused MiMo QKV prep support `kv6` and `kv8`; `kv4` appends per slot.
  - `kv4` (4.5 bits/elem): 8 values/word (`D / 8` u32 words).
  - Memory bill scales generically as `(2 * bits + 1) / 32` of dense BF16.
- **Packed readers**:
  - `qwen4` QSA decode/verify arms read packed directly ([qwen4-qsa-long-context](qwen4-qsa-long-context.md)).
  - `mimo2` global-layer decode reads packed at `t_q == 1` past `packedDecodeServesFrom` (4096 keys) via matmul2d and fused prefill ([mimo2-arch](mimo2-arch.md#attention-kernels)).
  - `glm5` MLA kernels dispatch `kv8`/`kv6` from `Latent.bits()`.
  - All other paths use the dense view.
- **Dequant scratch billing**: off-ledger MLX loads (`glm5`, `mimo2`, `--qwen-mlx-engine`, affine/MXFP4/DFlash2) bill one layer's dense rebuild via `billing/legacy_mlx.kvDequantScratchBytes`. Static-bill Cooler loads (`billing/ledger_plan.ledgerArch`: `qwen4` STQ/BF16, `dsv41`, `hy4flash`, `step5`) size dequant scratch inside the D97 shared wide arena via dry probes (`mistral5` runs Cooler-only off-ledger via per-hook `billing_traits`).
- **Quality & throughput (`kv6` vs `kv8`/`kv4`, M5 Max)**:
  - KLD to first EOS: Qwen3.8-Flash-Next `kv8` 0.1143 / `kv6` 0.1156 (+1.2%) / `kv4` 0.1239 (+8.4%); MiMo-V2.6 `kv8` 0.0860 / `kv6` 0.0888 (+3.3%) / `kv4` 0.1137 (+32.1%); GLM-5.3 `kv8` 0.0747 / `kv6` 0.0739 (vs BF16 0.0733).
  - Serial decode at 2k–64k: `kv6` stays within ~2% of `kv8` on Qwen and MiMo.

## Experimental SSD KV offload

- **Controls**: `--kv-offload on|off` (default `off`) and `--kv-offload-dir <abs-dir>` (settings: `server.kv_offload`, `server.kv_offload_dir`; CLI flags beat saved settings). Default directory (`disk_placement.kvOffloadDir`): `<SUSHI_PREFIX_CACHE_DIR>/kv_offload`, else `$HOME/.cache/sushi/kv_offload`.
- **Supported architectures (`src/arch/kv_offload.zig`)**: **`qwen4`, `dsv41`, `step5`, and `mistral5`** (each declares `pub const kv_offload` on Cooler). `glm5`, `mimo2`, and `hy4flash` do not declare KV offload.
- **Paging lifecycle (`src/kv_offload/mod.zig`)**:
  - D97 sizes the RAM slab pool (`n_slabs` over `MTLStorageModeShared` backing) and checks free disk space minus the 4 GiB reserve (`arch/kv_offload.loadSpillBill`) before load, shrinking auto-context if needed.
  - Tokens append into a pinned tail frame (`allocTail`); full pages seal as dirty (`sealTail`). Background flushing begins only above `flush_watermark_percent` (75%, zero SSD writes while active pages fit) when `ssd_io_governor` reports no active reads.
  - Sparse attention `fetch` pins resident slab hits for free and reads offset-sorted misses in `W <= 16` batches straight into slabs. `endRequest` seals the delta `.kvp`/`.kvi` sidecar (paired with prefix cache manifest v13 `kvp_bytes`/`kvp_base`) via `rename()` or discards it. Restored base chains keep one `.kvp` descriptor per chain entry; `Base.close()` (and failed opens) release all descriptors.
- **Arch-specific constraints**:
  - `qwen4`: offloads trunk attention while keeping its optional MTP head RAM-only bounded to `indexer_budget` (priming only the trailing half-budget); extra loop passes keep KV/checkpoints in RAM. `qwen4` and `dsv41` prefill prompts individually while offloading; 16-slot projected attention requires dense cache views, while projected slices up to 64 rows append/resolve their own pages.
  - Multi-model safety: each offload runtime registers its own Cooler callbacks until final GPU sync, suspension checks all live runtimes for pending waits/pins, shared queue failure wakes every listener, and `step5` / `dsv41` detach sparse layers and clear runtime references on requests outliving seats or failed loads.

## Growth, reservation, and lifetime

- **Growth rule**: proportional `nextCapacityPolicy` (+25%, capped at 8192) clamped never to exceed the request's bound `KVCache.bound` (`requestEnd` = prompt + clamped `max_tokens` + speculative rows). Every request binds before writing (`generate.reserveRequestCapacity`, or `Trunk.bindOwnRows` for non-request paths); unbound growth fails with `KvCacheUnbound` / `QsaHistoryUnbound`.
- **Reservation**:
  - **Sushi Cooler**: every request reserves `requestEnd` up front (`prefill_plan.reservedPrefillTokens`) so decode never grows a buffer. When RAM prefix retention is enabled (`hc.ram_enabled`), `prefix_ops.shrinkForCommit` trims to used rows (`KVCache.shrinkToRows`); skipped under default SSD-only.
  - **MLX**: prompts `>= RESERVE_MIN_TOKENS` (32768) or ringed archs reserve up front (`KVCache.reservedTokens`); shorter multi-chunk prompts reserve prompt length. Grown MLX capacities snap to MLX's 16 KiB page grid (`heldRows`) so appends donate in place.
- **Shared restore copy**: if a shared prefix buffer exceeds the request's reservation, the first append copies into a request-sized buffer (`copiesSharedRestore`); donated checkouts own buffers (`adoptRestored`) and append in place. Off-grid trimmed copies expose only held rows as `inPlaceCapacity`.
- **Error safety**: `KVCache.reinit` builds before swapping; handles freed before fallible ops reset immediately (`updateDense`). Lazily copied side-channel states (e.g. `conv1dWithCache` tail) must be named in `evalCadencePoint`.

<a id="gdn"></a>
## GDN trunks

- A GDN trunk's `KVCache.step` stays 0 (layer 0 is linear): batched RoPE offsets read `moe_seq_offset` and the pad-waste cap reads `KVCache.kvLenForBatching`.
- **Gate & state precision**: decay gate `g` is always computed in f32 (`ModelConfig.gdnGateDtype`; bf16 rounded slow heads to `1.0`). Recurrent state defaults to f32 (`ModelConfig.gdnStateDtype`, ~115.5 MB/checkpoint on Qwen); `--qwen-gdn 16` stores recurrent state in bf16 (~58.8 MB/checkpoint, gate stays f32) for 32/48/64 GB recipes and casts across widths on restore. GLM's KDA state is f32 by construction and ignores `--qwen-gdn`.

## Byte stability

- Greedy byte-identity requires: no speculation + `--kv-quant off` (or `8` against `8`) + `--prefix-cache-mem off --prefix-cache-disk off`.
- INT4 long-greedy divergence is expected float-noise; hybrid prefix restores are not bit-identical ([engine-prefix-cache](engine-prefix-cache.md)).
- Multi-chunk prompts are byte-stable only at a fixed prefill chunk width: static-bill Cooler loads (`ledgerArch`: `qwen4` STQ/BF16, `dsv41`, `hy4flash`, `step5`) fix `static_prefill_chunk` once at load within `--prefill-chunk-min`..`--prefill-chunk-max`; off-ledger loads (MLX loads and Cooler-only `mistral5` via `prefill_chunk_cap`) narrow per request when memory is tight.

## Guards

`tests/test_kv_quant_per_request.sh`, `tests/glm5/test_glm_prefix_reuse.sh`, `zig build test-host` (`kv_quant_config.zig`, `kv_offload/mod.zig`), `zig build test-mlx` (`kv_cache_test.zig`, `kv_offload_gpu_test.zig`).
