# Engine: KV cache, kv-quant, and SSD KV offload

KV cache storage layouts, symmetric and affine quantization (`kv8`/`kv6`/`kv4`/dense BF16), growth and reservation rules, GDN recurrent state widths, experimental SSD KV page offload, and byte-stability rules.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [engine-prefix-cache](engine-prefix-cache.md), [qwen4-qsa-long-context](qwen4-qsa-long-context.md), [engine-memory-admission](engine-memory-admission.md), [engine-kernels](engine-kernels.md).

## Code map

| File | Role |
|---|---|
| `src/kv_cache.zig` | `KVCache`, `KVCacheEntry`, `DenseKVView`, `SlidingView`, `Hold`, `nextCapacityPolicy`, `heldRows`, `reservedTokens`, `shrinkToRows`, `ringCheckpoint` |
| `src/kv_quant_config.zig` | Pure host-tier `Scheme` (`off`, `affine`, `sym_i8`), `KVQuantConfig` (`engine_default = kv8`), `KvCacheChoice`, packed geometry (`packedWords`, `unpackedDim`) |
| `src/kv_quant.zig` | Symmetric (group 16) and affine (group 64) quantize/dequantize and fused Metal quantize-and-append kernel (`sushi_kv_quant_append`) |
| `src/kv_offload/{mod,pool,store,io_engine,window,warmup,types}.zig` | Engine-neutral host-testable SSD KV page-offload manager, slab pool, `.kvp`/`.kvi` delta/base store, async `pread` I/O engine, encode-ahead window ring |
| `src/arch/kv_offload.zig` | Comptime `KvOffloadTraits` dispatch for page geometry, `.kvp` spill bills, and auto-context clamping |
| `src/billing/{policy,ledger_plan}.zig` | Static-bill `ledgerArch`, `kvDequantScratchBytes`, and cache-capacity billing |

## Defaults and flags

- **`kv8` is the engine default** (`KVQuantConfig.engine_default`: signed symmetric INT8, group 16). Loads log `[kv-cache] <kv8|kv6|kv4|off> (<default|--kv-quant|model-settings.json>)`; `/props` reports `settings.kv_cache` and `/v1/models` reports `meta.kv_cache`.
- **Flag & precedence**: `--kv-quant 8|6|4|16` (`16` / `off` / `0` = dense BF16; `KvCacheChoice.resolve`): per-request `kv_quant` (`parseKvQuantOverride`, supported on all generation endpoints including `/v1/completions`) > `--kv-quant` > `model-settings.json` `kv_quant` > `kv8` default. `kld capture|compare` teachers stay dense; the Qwen4 MTP head KV stays dense unless `--mtp-head-kv-quant` is passed.
- **Per-arch KV width rules**:
  - **Mistral 5 (`mistral5`)**: requires `kv8` (`--kv-quant 8` only) for its `sym_i8_gs16` DSA cache; its MTP head KV defaults to `sym_i8_gs16` (`src/mistral5/mistral5_flags.zig`).
  - **DeepSeek-V4.1 (`deepseek_v41`)**: defaults to stock NVFP4 compressed KV (`288 B/row`) when `--kv-quant` is omitted, accepts explicit `--kv-quant 8` (`sym_i8_gs16`, `576 B/row`, f16 scales; skips FP4 QAT on `comp` KV unless `SUSHI_DSV41_I8_KEEP_FP4_QAT=1`), and refuses `4`/`6`/`off`/`16`.
  - **Hy4.1-Flash (`hy_v4_flash`)**: defaults to `kv8` (`sym_i8_gs16`: `c_codes: i8 [512]` + `c_scales: f16 [32]` + `k_pe: bf16 [64]` = `704 B/tok/L`, zero biases), accepts `off`/`0`/`16` (BF16), and refuses `4`/`6` (`src/hy4flash/hy4_flags.zig`).

Hy4.1-Flash bills the full request end but reserves sparse KV incrementally. Prefix restore targets prompt length plus 512 rows, capped at the request end, deferring shrink until rollback or restore when an evicted seat holds more live rows. Forwards grow before arena entry in powers of two through 4,096 rows and multiples of 4,096 thereafter. Parking trims latent and pooled stores asynchronously to live rows plus the billed row-store slack (draining once no other seat is active). Prefix rollback drops stale reach while verify replay keeps its reservation.

## The kv-quant contract

- **Single read boundary**: every attention path (including batched) reads through `KVCache.denseView` (or `denseViewPacked`). `DenseKVView` exposes codes and scales plus biases for affine caches. Symmetric scales are FP16 and the cache records the dense activation dtype separately.
- **Prefix-cache isolation**: entries record `Entry.quant_config`; a request never restores an entry committed at a different scheme, group size, or KV width (`tests/test_kv_quant_per_request.sh`).
- **Bit widths**:
  - `kv8` stores 4 signed bytes per word and one FP16 scale per 16 elements. K and V together cost 576 B per token per KV head at D=256 and 432 B at D=192. Nonfinite inputs encode as zero. Codes round to nearest even after division by the stored scale.
  - `kv6` (6.5 bits/elem): 4 values per 3 bytes (`D * 6 / 32` words; custom readers unpack bytewise via `sushi_kv_unpack8` or 3-word units in matmul2d). Batched affine append supports `kv6`; `kv4` appends per slot.
  - `kv4` (4.5 bits/elem): 8 values/word (`D / 8` u32 words).
  - Symmetric storage costs `9/16` of dense BF16. Affine group-64 storage costs `(2 * bits + 1) / 32` of dense BF16.
- **Packed readers**:
  - `qwen4` QSA decode/verify arms can gather packed rows and dequantize the selected subset ([qwen4-qsa-long-context](qwen4-qsa-long-context.md)).
  - All other paths use the dense view.
- **Dequant scratch billing**: static-bill Cooler loads (`billing/ledger_plan.ledgerArch`: `qwen4`, `dsv41`, `hy4flash`) size dequant scratch inside the D97 shared wide arena via dry probes (`mistral5` runs Cooler-only off-ledger via per-hook `billing_traits`).
- **Historical quality & throughput (affine KV, M5 Max)**:
  - KLD to first EOS: Qwen3.8-Flash-Next `kv8` 0.1143 / `kv6` 0.1156 (+1.2%) / `kv4` 0.1239 (+8.4%).
  - Serial decode at 2k–64k: `kv6` stays within ~2% of `kv8` on Qwen.

## Experimental SSD KV offload

- **Controls**: `--kv-offload on|off` (default `off`) and `--kv-offload-dir <abs-dir>` (settings: `server.kv_offload`, `server.kv_offload_dir`; CLI flags beat saved settings). Default directory (`disk_placement.kvOffloadDir`): `<SUSHI_PREFIX_CACHE_DIR>/kv_offload`, else `$HOME/.cache/sushi/kv_offload`.
- **Supported architectures (`src/arch/kv_offload.zig`)**: **`qwen4`, `dsv41`, and `mistral5`** (each declares `pub const kv_offload` on Cooler).
- **Paging lifecycle (`src/kv_offload/mod.zig`)**:
  - D97 sizes the RAM slab pool (`n_slabs` over `MTLStorageModeShared` backing) and checks free disk space minus the 4 GiB reserve (`arch/kv_offload.loadSpillBill`) before load, shrinking auto-context if needed.
  - Tokens append into a pinned tail frame (`allocTail`); full pages seal as dirty (`sealTail`). Background flushing begins only above `flush_watermark_percent` (75%, zero SSD writes while active pages fit) when `ssd_io_governor` reports no active reads.
  - Sparse attention `fetch` pins resident slab hits for free and reads offset-sorted misses in `W <= 16` batches straight into slabs. `endRequest` seals the delta `.kvp`/`.kvi` sidecar (paired with prefix cache manifest v13 `kvp_bytes`/`kvp_base`) via `rename()` or discards it; `Delta.seal` flattens inherited chains at `max_chain_depth` (8) or ancestor ID reuse into a fresh depth-1 root entry. Restored base chains keep one `.kvp` descriptor per chain entry; `Base.close()` (and failed opens) release all descriptors.
- Qwen4 SSD page offload requires `--kv-quant 4`, `6`, or `16`. Its slab writer requires affine or dense storage. Ordinary SSD prefix caching supports symmetric KV8.
- **Arch-specific constraints**:
  - `qwen4`: offloads trunk attention while keeping its optional MTP head RAM-only bounded to `indexer_budget` (priming only the trailing half-budget); extra loop passes keep KV/checkpoints in RAM. `qwen4` and `dsv41` prefill prompts individually while offloading; 16-slot projected attention requires dense cache views, while projected slices up to 64 rows append/resolve their own pages.
  - Multi-model safety: each offload runtime registers its own Cooler callbacks until final GPU sync, suspension checks all live runtimes for pending waits/pins, shared queue failure wakes every listener, and `dsv41` detaches sparse layers and clears runtime references on requests outliving seats or failed loads.

## Growth, reservation, and lifetime

- **Growth rule**: proportional `nextCapacityPolicy` (+25%, capped at 8192) clamped never to exceed the request's bound `KVCache.bound` (`requestEnd` = prompt + clamped `max_tokens` + speculative rows). Every request binds before writing (`generate.reserveRequestCapacity`, or `Trunk.bindOwnRows` for non-request paths); unbound growth fails with `KvCacheUnbound` / `QsaHistoryUnbound`.
- **Reservation**: admission bills full `requestEnd` (`prefill_plan.reservedPrefillTokens`). On Qwen4 (`longCtxGated`), physical reservation (`prefill_plan.requestHold`, `KVCache.bindRequest`) holds `min(requestEnd, prompt + 512)` up front so prefill incurs zero grow copies, and `KVCache.forwardHold` / `qwen4_store.reserveFor` expand incrementally (+25%, floored at 512, capped at 8192) before arena entry up to `end_tokens`. Other `reservesKvCapacity` archs reserve `requestEnd` up front. When RAM prefix retention is enabled (`hc.ram_enabled`), `prefix_ops.shrinkForCommit` trims to used rows (`KVCache.shrinkToRows`); skipped under default SSD-only.
- **Shared restore copy**: if a shared prefix buffer exceeds the request's reservation, the first append copies into a request-sized buffer (`copiesSharedRestore`); donated checkouts own buffers (`adoptRestored`) and append in place. Off-grid trimmed copies expose only held rows as `inPlaceCapacity`.
- **Error safety**: `KVCache.reinit` builds before swapping; handles freed before fallible ops reset immediately (`updateDense`). Lazily copied side-channel states (e.g. `conv1dWithCache` tail) must be named in `evalCadencePoint`.

<a id="gdn"></a>
## GDN trunks

- A GDN trunk's `KVCache.step` stays 0 (layer 0 is linear): batched RoPE offsets read `moe_seq_offset` and the pad-waste cap reads `KVCache.kvLenForBatching`.
- **Gate & state precision**: decay gate `g` is always computed in f32 (`ModelConfig.gdnGateDtype`; bf16 rounded slow heads to `1.0`). Recurrent state defaults to f32 (`ModelConfig.gdnStateDtype`, ~115.5 MB/checkpoint on Qwen); `--qwen-gdn 16` stores recurrent state in bf16 (~58.8 MB/checkpoint, gate stays f32) for 32/48/64 GB recipes and casts across widths on restore.

## Byte stability

- Greedy byte-identity requires: no speculation + `--kv-quant off` (or `8` against `8`) + `--prefix-cache-mem off --prefix-cache-disk off`.
- INT4 long-greedy divergence is expected float-noise; hybrid prefix restores are not bit-identical ([engine-prefix-cache](engine-prefix-cache.md)).
- Multi-chunk prompts are byte-stable only at a fixed prefill chunk width: static-bill Cooler loads (`ledgerArch`: `qwen4`, `dsv41`, `hy4flash`) fix `static_prefill_chunk` once at load within `--prefill-chunk-min`..`--prefill-chunk-max`; off-ledger Cooler `mistral5` narrows per request via `prefill_chunk_cap` when memory is tight.

## Guards

`tests/test_kv_quant_per_request.sh`, `zig build test-host` (`kv_quant_config.zig`, `kv_offload/mod.zig`), `zig build test` (`kv_cache_test.zig`, `kv_offload_gpu_test.zig`).
