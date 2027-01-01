# Engine: Trellis / STQ experts (`expert_layout == .trellis_k4`)

How routed experts and dense trunk matrices in Trellis/STQ format are decoded and multiplied: rates, codebooks,
windows, unified dispatch policy, prefill GEMMs, decode chains, and parity bars. Read this before touching `src/trellis/`,
`src/expert_store.zig`, or `moeTrellis`.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [pack-format](pack-format.md),
[engine-kernels](engine-kernels.md), [engine-expert-streaming](engine-expert-streaming.md),
[perf-baselines](qwen4-perf.md#exl3), [quality-kld](quality-kld.md).

## Code map

| File | Role |
|---|---|
| `src/expert_store.zig` | Expert layout detection from packed shapes (`.quantized_split` vs `.trellis_k4`); affine `(bits, group_size)` solved from geometry (`src/expert_quant.zig` re-exports) |
| `src/device.zig` | Module `sushi_device`: GPU family/generation detection and silicon class (`Class`, `Profile`, `.matrix_g17`), imported by `sushi_trellis` |
| `src/trellis/root.zig`, `client.zig`, `types.zig`, `sigs.zig`, `call.zig`, `exports.zig` | `sushi_trellis` API (`parseExpertQuant`, `parseQuantBlock`, `moe*`, `dropHostArrays`) and zero-impl `-Dunits=true` C-ABI client/export seam (`trellis.o`) |
| `src/trellis/sources/policy.zig` | Pure, host-testable dispatch policy (`SharedMode`, `Geometry`, `Overrides`, `DecodePolicy`, `UniformDecodePolicy`, `MoeI8Schedule`, `RowsMode`, `RowsGeom`, `NAX_TUNED`, `NAX_ULTRA_K4`/`K5`/`K6`/`K6_WIDE`, `NAX_ULTRA_SCALAR_R1`, `SIMD_TUNED`, `SIMD_SCALAR_TUNED`) |
| `src/trellis/pack.zig` | Std-only Trellis/STQ pack index helpers: tensor keys (`TRELLIS_PREFIXES`), bank completeness, tile order, `LayerGroups`, `groupedLayerSpans` |
| `src/trellis/layout.zig` | Rate-group constants (`max_groups = 32`, `pad_prefix = "__pad__."`, `page = 16384`), `Name`, `Layout`, `tileMajor` / `tileMajorInverse` |
| `src/trellis/sources/codebook_tables.zig` | STQ named codebook tables (`pair1-w16-v1`, `pair1-w18-v3`, `spec1-w15`, `spec1-w16`, `std1`), pinned digests, `resolve` and refusals |
| `src/trellis/sources/expert_trellis.zig` | Host reference decoders (MUL1, MCG, alpha, STD1, SPEC1, PAIR1), `Rate`, `Window`, `TileOrder`, `Decode`, fixtures |
| `src/trellis/host_side.zig`, `side_cache.zig` | Module-side host bridge (2 sides for Cooler/test) and per-side GPU/host cache (`dropAll`) |
| `src/trellis/sources/` (`kernels_source_{f16,i8,fused}.zig`, `rate_groups_kernels.zig`, `project_rows_source.zig`, `*_source.zig`, `moe_i8.zig`, `kernel_helpers.zig`) | Zero-host `sushi_trellis_sources` module (zero `tensor_host` or arch imports, enforced by `scripts/lint/trellis_layer_import.zig`): F16/INT8/fused MSL sources, rate-group & dense-row templates, imported directly by `gen-metallib`, `metallib_resolve.o`, and `litegpu` |
| `src/trellis/moe_i8_{bm32,bn64,bn128}.zig` | INT8 NAX routed MoE kernel schedules (`BM=32 BN=64`, `BM=64 BN=64`, `BM=16 BN=128`) |
| `src/trellis/kernel_source.zig` | Kernel source assembly: codebook/decode helpers, built-kernel slot table, `CfgCache` |
| `src/trellis/expert_trellis_kernels.zig`, `*_test.zig` | Host dispatch, PSO caches, NAX probes, prefill GEMM (NAX FP16/INT8, simdmat, scalar), uniform decode chains (`moeSwigluFused`), parity tests |
| `src/trellis/rate_groups.zig`, `*_kernels.zig`, `*_test.zig` | Rate-grouped `Ragged` banks, mixed-rate decode/verify/prefill dispatch, fused shared stages, Metal templates, GPU parity tests |
| `src/trellis/project_rows*.zig` | Dense multi-row projections (`project_rows.zig`, `_dispatch`, `_finish`, `_i8`, `_source`, `_test`) backing `linear.zig` |
| `src/trellis/linear.zig`, `trunk.zig`, `trunk_gemm.zig` | Dense trellis linears (`Geo`, `linearShared*`, `linearPair`, `linearExpanded`), STQ trunk wrapper (`matmul*`, `fuse`), wide decoded prefill GEMM (`>= 1024` rows) |
| `src/trellis/stq_bank.zig`, `stq_embed.zig` | STQ bank loading/views and trellis-quantized token embedding gather |
| `src/trellis/sorted_windows.zig`, `prefill_grid.zig` | GPU window table + sorted-inverse finish (`gpuWindowPrefillOn`) and physical grid transpose |
| `src/trellis/fuse.zig`, `shared_trellis.zig`, `fold_{clamped,gated}.zig`, `riders_gated.zig`, `coop_rows2.zig` | Two-kernel launch fusion, trellis/affine shared-expert riders (clamped and sigmoid-gated), cooperative 2–4 row verify |
| `src/trellis/{f32_truth,synth,geometry_5120x2304_test}.zig` | Shared f32-truth helpers, synthetic random banks, 5120×2304 rate-group parity cases |
| `src/trellis_ubench/` | `sushi_trellis_ubench` module (`ubench.zig`, `bench_util.zig`) run by `sushi-ubench` |
| `src/expert_bf16_kernels.zig` | BF16 selected-expert kernels (`gateUpSwiglu`, `downReduce`) for unquantized checkpoints |

**Module boundary:** `src/trellis` is the standalone `sushi_trellis` module (`src/trellis/root.zig` in monolithic/test/`trellis.o` builds; zero-impl `src/trellis/client.zig` in `-Dunits=true` caller units), while `src/trellis/sources/root.zig` is the zero-host `sushi_trellis_sources` module consumed directly by `gen-metallib`, `metallib_resolve.o`, and `litegpu`. Every Sushi runtime root (`src/main.zig`, `src/engine_dylib.zig`, `src/bento_host.zig`, `src/trellis_unit_host.zig`, `src/tests.zig`) reaches `sushi_trellis` via a `tensor_host` import exposing `pub const tensor`, `log`, and `io_util`. It never imports Sushi files by path.
Tests build per area of `trellis_test_bins` in `build/test_plan.zig` (`test-trellis-experts` split into 4 steps,
`test-trellis-trunk`, `test-trellis-format`) plus the pure-host `test-trellis-policy-host` step in `build.zig`. The NAX
compile-probe regression test deliberately latches dispatch off before probing the real kernel so a prior SIMD fallback
cannot mask a broken NAX kernel.

## Unified policy core (`src/trellis/sources/policy.zig`)

Every Trellis MoE, shared-expert, and dense-rows dispatch decision lives in pure, host-testable `src/trellis/sources/policy.zig`
(re-exported as `sushi_trellis.policy`, tested on host tier). Callers resolve their arm strictly from tensor `Geometry`,
`SharedMode` (`.none`, `.ungated_fused`, `.gated_rider`), row/slot counts, `device.Profile`, and explicit `Overrides`
— never by architecture name.

Key policy constants and rules:
- **Row ceilings:** `DECODE_ROWS_MAX = 16`, `PREPARED_GROUPED_ROWS_MAX = 32` (widened `g2_2` window for uniform
  `2048×512` at `2..32` rows and ragged `2560×640` `.none` at `9..32` rows), `PROJECT_ROWS_MAX = 8` (SIMD scalar
  dense rows), `ROWS_NAX_BF16_MAX = 16` / `ROWS_SMAT_MAX = 16`, `NAX_ROWS_MAX = 64` (joined decode on NAX),
  `NAX_WIDE_JOINED_MAX = 192` (wide joined verify on NAX), `REDUCE_MAX_TOPK = 32` (`31` for `.ungated_fused`).
- **Grouping (`group = 2`):** enabled for prepared multi-row decode up to `DECODE_GROUP_MAX_SLOTS = 512`. Narrow
  `2560×640` and `2048×512` stay ungrouped across `2..8` rows and engage `group = 2` from `rows >= 9`
  (`groupedMinRows`). Outside `preparedGroupedWindowOn`, `17..32`-row SIMD fallbacks widen to `group = 4` (`OTPT = 1`).
  On `Class.d` with `shared_nax`, pair-major `E >= 384`, `topk == 6`, `rows = 9..16`, and `nslots < 128`, the fused
  SNAX path widens to `group = 4`. `lowRegPairG2` selects the low-register accumulator-reuse group-2 SIMD pair GEMV
  (`_lr` in `sushi.metallib` and JIT) on `generation >= 17` and keeps the unrolled two-output-tile body on earlier
  generations (excluding `_snax`/`_smat`).
- **Shared NAX / SMAT:** `.ungated_fused` requires `isWidePreparedGeometry` (`hidden == 5120`, `inter >= 512`,
  `inter % 128 == 0`, guarding TP4 `576` and sub-512 slices). `sharedNaxActive` runs `1..16` rows on `.matrix_g17`;
  non-NAX uses `sharedSmatActiveFor` (`9..16` rows under `dspark_exact=true`, or `4..16` under non-exact
  `SUSHI_DSV41_DSPARK_EXACT=0` / explicit `SUSHI_TRELLIS_SHARED_SMAT_MIN_ROWS` on `Class.s/.c/.d` + `tile_major` +
  `isWideSgsGeometry`). On `Class.d` + `shared_nax` + `tile_major` with `group <= 2` and `isWideSgsGeometry`
  (`5120×2304` or TP2 `5120×1152`), `decodePolicy` selects wide-SG prepared decode (`pair_sgs = 16`,
  `pair_nsplit = 1`, `down_sgs = 6`; `NSG in {4, 6, 8, 16}` with barrier-free Part-B `sg >= 4u` guard); `group = 4`
  (`wide_snax`) keeps `pair_sgs = 4`, `pair_nsplit = 2`, `down_sgs = 6`. On non-NAX `Class.s/.c/.d` + `tile_major` +
  `isWideSgsGeometry`, exact `1..8` stays bit-exact (`NSG = 4, NSPLIT = 2`) while `shared_smat` (`rows >= 9` default,
  or `rows >= 4` when non-exact/overridden) runs `NSPLIT = 1, pair_sgs = 8, down_sgs = 4` (`group <= 2`), and non-exact
  `rows == 2..3` uses non-SMAT `SHARED_ROWS` (`NSPLIT = 1, NSG = 4/4`); base `Class.g` and narrower shapes remain on
  `NSG = 4`, `NSPLIT = 2`.
- **Sorted NAX redirect (`routedNaxPrefillOn` / `routedNaxI8PrefillOn`):**
  - BF16 NAX (`routedNaxPrefillOn`): `rows >= 9` (`9..16` for `.ungated_fused`, `9..192` for `.none`),
    `nslots >= 96`, 128-aligned `(hidden, inter)`, `1..512` experts, no exactness overrides. On `Class.d` (M5 Ultra)
    with `E >= 384`, `rows <= 16` requires `nslots >= 128`.
  - INT8 NAX (`routedNaxI8PrefillOn`): `rows >= 5`, same hardware/alignment/guard rules; at `rows <= 16`, requires
    `nslots >= 5 * experts` (and `DecodePolicy.wantsRoutedI8` keeps FP activations at `rows <= 16` unless explicitly
    forced); past 16 rows requires `nslots >= 96`.
- **INT8 MoE schedule (`moeI8ScheduleFor`):**
  - `rows <= 16` or `nslots <= 16 * E`: `.bm16_bn128` (register-direct `16×32×32`, 4 SGs, 0 B TG).
  - `Class.d` (M5 Ultra) and `nslots > 16 * E`: `.bm64_bn64_4sg` (tile-major) or `.bm64_bn32` (pack order).
  - Non-`Class.d` (e.g. M5 Max `Class.s`): `17..24 * E` -> `.bm32_bn64` (`32×16×32`, 4 SGs, 0 B TG);
    `> 24 * E` -> `.bm64_bn64_8sg` (8 SGs, 16 KiB TG).
- **Dense-rows tables:** `NAX_TUNED`, `NAX_ULTRA_K4`, `NAX_ULTRA_K5`, `NAX_ULTRA_K6`, `NAX_ULTRA_K6_WIDE`,
  `SIMD_TUNED`, and `SIMD_SCALAR_TUNED` (including non-NAX Qwen4 and 5120-hidden DSv4.1 trunk shapes) hold per-shape `(kph, nsplit)` pairs; `NAX_ULTRA_SCALAR_R1` explicitly lists
  wide 3072-hidden shapes routed to scalar SIMD at `rows == 1` on `Class.d`; shared-expert shapes stay off
  `NAX_TUNED`/`SIMD_TUNED` so `shared_trellis` receives `kph == 1` and `nsplit >= 2`.

## Format as the engine sees it

- **Layout:** routed experts are stacked per layer on axis 0 (`[E, IT, OT, n]` pack order or `[E, OT/2, IT, 2, n]`
  `pair_major`, 16×16 tiles, `suh`/`svh` with `H128`). `config.json` carries `expert_quant` (`format: exl3` for
  `mul1`/`mcg`/`alpha`, or `format: stq` with `std1`/`spec1`/`pair1`, named table, digest, and `window`). Per-tensor
  rates are read from the trellis shape. `num_experts_per_tok > 32` refuses (`TrellisTopKExceedsReduceBank`).
- **Rate `K = n / 16`:** `n` is the packed halfwords per 256-weight tile (e.g., `n = 36` is K2.25, `n = 48` is K3,
  `n = 64` is K4). Weight `t`'s codeword is the configured window ending at `((t + 1) * n) >> 4`. Every even `n` in
  `[16, 128]` (K1..K8) admits. Every reader, template (`NHW`), and cache key indexes by `n`; printed rates show `K`.
- **Funnel readers:** compile-time bit offsets/shifts from `n` serve every admitted rate (checked by guard tests):
  - *Decode GEMV lane:* 64 bits ending at the lane's last bit, reading a third word unconditionally when a codeword can
    straddle it (`n = 42..62` except `48`) via two 32-bit funnels (never a lane branch or 64-bit OR-shift). PAIR1 W16
    (`trellis_use_p1_4grp`, `n = 24..64`) uses a 4-group split loader (`trellis_p1_load`/`trellis_p1_decode4`): `n = 32`
    `ushort[lane^1]` + `rotate_up`, `n = 24..44 != 32` `packed_uint2` (`trellis_use_p2` cutoff `<= 44`), `n = 46..62`
    2-scalar + `rotate_up` + unmasked `c0`, and `n = 64` zero-shuffle 2-scalar, with constant-offset `extract_bits`,
    4-load-first hoisting, single-`if` tails, and a bank-free coalesced `PLANE` epilogue (`SGS > 4` uses `block2`).
  - *Single-rate PAIR1 W18 GEMV:* The runtime and [microbenchmark](process-ubench.md) share the ordered reader at
    K2 and K4.125 through K5. At K2 two lanes load the same 32-bit word. The even lane gets the preceding halfword
    from its neighbour. Above K4 each lane loads two adjacent words and sends the word its successor needs via
    `simd_shuffle_rotate_up`. Lane 31 supplies lane 0. Permuted dense readers and mixed rates keep their own paths.
    The `pair1-w18-v3` digest keys the kernel cache and selects the per-rate constants for both projections.
  - *simdgroup-matrix group:* 1–2 32-bit funnels split at the widest weight whose first codeword still fits.
  - *NAX fragment:* 1 funnel per weight quad (`> n50` reads 64 bits from 3 words; `nax_win2` uses two 32-bit funnels
    below `n64`; `n80` builds 4 pairs from 4 adjacent words via `nax_k5_frag`). PAIR1 at every 4-multiple rate
    `(N & 3) == 0` uses branch-free aligned `uint2` + scalar `uint` loads (`nax_wfrag_k` / `nax_wfrag_fc`).
- **Codebook and window follow the model per dispatch:** `trellis.moe` calls `kernels.setDecodeParams` before each
  dispatch so multiple Trellis/STQ packs can coexist. Kernel slots key on `(codebook, window, table)`.
  - `window`: absent = `16`; `8..16` for scalar codebooks; `16`, `18` (`n = 44..64` on v1, `32..80` on W18 v3), or `"16+18"` (`W16` for `n < 48`,
    `W18` for `n = 48..64`) for `pair1`. Unrecognized windows refuse (`TrellisWindowUnsupported`).
  - `alpha` (`andonly` alias), `std1`, and `spec1` decode via `HashMask` (`mult`, `mask`, `scale = 4096`): `std1`/`spec1`
    look up `trellis_hash_row_at(N)` from the pack's table (`Decode.table`). Their `2^12` rescale is folded out of GEMV
    decodes (`trellis_decode2` divides it out; `trellis_out` reapplies it on the stored f32 sum — never after an f16 store).
    `trellis_pairh` (MMA operand) keeps the `2^12` so matrix units never see subnormals.
  - `pair1` decodes weights `2j` and `2j+1` from weight `2j+1`'s window (`cw.y`) using compile-time per-rate rows
    (`Decode.pairForRate`). The `2^12` rescale folds like `std1`/`spec1`.
  - Lane, one-row, cooperative-rows, and prefill-grid fast paths serve `Codebook.servesLaneFastPaths` (`mcg`, `alpha`,
    `std1`, `spec1`, `pair1`; `mul1` uses the generic reader).
- **Shard validation:** `pack_index.validateTileOrderCatalog` validates `tile_order` across all `.trellis_k4` packs ([pack-format](pack-format.md#the-shard-stamp)).

## Kernels

### Prefill and wide verify

- **Windowed sorted GEMM:** run-aligned 32-row windows (64-row for INT8 NAX), K-generic cooperative readers, native
  `16×32×32` FP16 NAX (`GEMM_NAX[_TM]_SOURCE`, plus lossless F16 `KPAR=8/4` `GEMM_NAX_KPAR[_TM]_SOURCE` on `Class.d`
  PAIR1 `tile_major` when `nslots <= 16 * E`, overridable via `SUSHI_TRELLIS_M16_F16`), `uint4` 8 KiB TG + `grid_yx`
  `16×32×32` INT8 NAX (`GEMM_NAX_I8[_TM]_SOURCE`), and shared-B `2× 16×32×32` dense INT8 NAX (`denseI8FastBody`); one
  compiled GEMM config is reused across window counts. On `gpuWindowPrefillOn` geometries (`4096×2048` E≤256 k=8;
  `2560×640` E≤512 k=10), a single threadgroup builds the window table and inverse sort map on GPU and finish-reduce
  reads through that inverse; other geometries build the table on host.
- **NAX body invariants:** `x` pointers clamp into the valid range once per run (branch-free loads), k-loop is
  unswitched on the second 16-row half and unrolled by 2.
- **Off-NAX prefill (M1–M4):** 8×8 `simdgroup_matrix` body (`D = W^T X^T`) with compile-time block count
  `(WIN+7)/8` (data-dependent bounds spill matrix registers ~2.6× slower); requires f16 `x` and 128-multiple widths,
  else falls back to scalar.
- **Joined verify (`17..64` rows, up to `192` on ragged `.none`):** uses sorted NAX GEMMs on Cooler with `matrix_g17`
  and a healthy probe (`nslots >= 96`, 128-aligned dims, `1..512` experts). Eligible uniform and ragged projections
  default to INT8 NAX (`WIN = 64`; opt out via `SUSHI_TRELLIS_INT8_MOE=0` to select FP16 NAX); ordinary uniform prefill
  retains FP16. `moe_i8_bn128.zig` (`BM=16, BN=128`, 4 SGs, 0 B TG) runs sparse verify (`n <= 4*E` pack / `<= 2*E`
  pair-major on uniform; `<= 16*E` on ragged via `moeI8ScheduleFor`). Unavailable NAX or
  `SUSHI_TRELLIS_ROUTED_NAX_OFF=1` keeps verify on SIMD decode.
- **PAIR1 sparse INT8:** In the pair-major `BM=16, BN=128` kernel, Metal unrolls the four 32-wide matrix products
  in each 128-weight block. The first product initializes the accumulator and the next three add to it before
  rescaling. Pack-order weights and scalar codebooks keep the original loop. On Class.d the sparse FP16 path
  still takes precedence where eligible. Set `SUSHI_TRELLIS_M16_F16=0` to benchmark the INT8 path.
- **Class.s routed INT8 prefill gate (`policy.routedInt8PrefillOn`):** pair-major (`tile_major`) banks keep lossless
  F16/bf16 sorted GEMM at every width; pack-order (`tile_major=false`) banks engage routed INT8 only at
  `nslots >= 32 * E` (32 tokens/expert; DSv4.1 `E=384, k=6`: rows >= 2048), otherwise the existing prepared F16/bf16
  sorted GEMM (`use_m16_f16=false`). Shared-expert INT8 stays capability-based, so a routed F16 fallback keeps shared
  INT8 when it serves. `force_bf16`/`SUSHI_TRELLIS_M16_F16` win; `SUSHI_TRELLIS_INT8_MOE=1` forces routed INT8 past the
  gate and `=0` disables it. The rate-grouped prefill bill (`billing.policy.rateGroupedPrefillBytesPerRow` via
  `prefillStreamBytesPerToken(config, rows)`) follows the same gate at the actual forward width, while request-level
  bills (`billing.ledger_plan`, `dsv41_bill`, `dsv41_config.chunkCap`), D97 arena cliffs/warmups
  (`policy.routedInt8GateWarmRowsFor`), Cooler manifests (`cooler_pipelines.addRecipeEnv`), and macro MoE batching
  (`dsv41_macro.moeMergeCount`) preserve monotonicity, bit-exactness, and zero-late-compile coverage across the
  `32 * E` boundary. Measured on M5 Max (ReleaseFast, quiet `sushi-ubench`, `dsv41.experts` arms
  `fused`/`fused_f16`/`fused_i8`, M5/M30 layouts, base `181ca7c2f` + this change): pair-major F16 beat routed INT8 at
  rows 17..8192 (INT8 up to 33% slower on M5; M30 showed only narrow 3-13% wins at 2560..3072, 5-8% slower at 4096,
  and parity within noise at 6144..8192); pack-order `dsv41.shared_prefill` INT8 was slower at rows 1024..1792 (up to
  36%) and 8-15% faster at 2048..2560. The proposed `16 * E` floor was rejected because rows 1025..1792 were slower.
- **Ruled out for NAX prefill (all slower at equal bytes):** 48/64-row FP16 windows, threadgroup double-buffered shared
  decode (prefill is MMA-bound ~72% of launch), prefetching tile `k+1` before MMA, threadgroup LUTs, unroll 4,
  per-k-step barriers, counting sort replacing argsort.

### Decode chains

- **Uniform decode (`moeSwigluFused`):** 4 dispatches per MoE layer — pair prepare (when `uniformPairPrepared`),
  split-K pair GEMV with f32 inner planes, fused mid+down GEMV, f32 finish reduce (5 dispatches on prepared-mid
  geometries with separate `pairPrepare` + `midSwigluPrep`). Prepared pair inputs use `LANE_ORDER_SLOT` so each lane
  loads a single `half4`. Root entry points hold decode through `DECODE_ROWS_MAX` (16) and MTP rows refuse wider
  (`TrellisMtpRowsExceedDecode`).
- **Streamed and gated shared folds:**
  - `moeWithShared`: folds an already gated shared output into the finish reduce on decode widths (rounding the routed
    sum to output dtype before adding, bit-identical to separate store+add).
  - `moeWithGatedShared`: folds `sigmoid(gate) * down` into bf16 finish reduce on decode widths (matching bf16
    sigmoid step-by-step, removing 3 dispatches).
- **Lane funnel arms (`gemvLayout`):** two output tiles per threadgroup, loading both k-tiles before decoding. Every
  rate stays on the funnel (`[trellis] n<n> funnel engaged arm=<arm>`); the generic reader is ~40% slower. Time decode
  rates with `sushi-ubench run shared.exl3_decode_chain`.
- **Expert-grouped verify (`pairGroupedSource`, `downGroupedSource`):** slots sharing an expert lead buckets of 2
  (default; buckets 2/4/8/16 built up to 512 slots; buckets > 2 drop to 1 output tile/TG outside SNAX) and decode each
  weight once while preserving per-slot accumulation order. Time with `sushi-ubench run shared.exl3_grouped_decode`.
- **SwiGLU precision and clamping:**
  - Gate, up, SiLU, and their product stay in f32 through the down `suh` multiply (f16 overflowed MiMo activations to
    `inf`).
  - **Pre-SiLU (`limit > 0`, `1..128`):** `silu(min(g, L)) * clamp(u, -L, L)` (DeepSeek-V4.1, GLM-5.3, Hy4-Flash at
    `L = 10`).
  - **Post-SiLU (`limit < 0`, `|limit| in 1..128`):** `min(silu(g), L) * clamp(u, -L, L)` encoded on `S_CLAMP_LIMIT`
    (`FC_I41`) as `256 + L` (`signedClampLimit(.post_silu)`). Non-whole limits refuse
    (`SwigluLimitNotWhole`); out-of-range limits fail (`InvalidTrellisClamp`); distinct limits per process cap at 8.
- **Ruled out for decode GEMVs:** 4/8 tiles per TG, software prefetch, 2 simdgroups, threadgroup LUTs, 24-bit multiply
  splits, `half2` input reads, dynamic-offset bitfield extracts, `for` tail loops.
- **Memory safety:** shared-expert adds must release the consumed routed output immediately; owned-copy hidden captures
  at chunk boundaries; drop kernel configs on error paths.

### Runtime levers and diagnostics

- `SUSHI_TRELLIS_GEMM_WIN`, `SUSHI_TRELLIS_WIN_ALIGN`: prefill window geometry overrides (legacy `SUSHI_EXL3_*`).
- `SUSHI_TRELLIS_MOE_SHAPE_GRID=0`: disable `grid_yx` (column-tile-fastest) switching on gate/up tables with `>= 32768`
  padded rows.
- `SUSHI_TRELLIS_INT8_MOE=1|0`, `SUSHI_TRELLIS_INT8_PREFILL=0`: `=1` forces routed INT8 past the `Class.s` gate, `=0`
  disables routed INT8 MoE, `INT8_PREFILL=0` disables shared/dense INT8 prefill.
- `SUSHI_TRELLIS_ROUTED_NAX_OFF=1`: force routed narrow/verify batches back to SIMD decode.
- `SUSHI_TRELLIS_M16_F16=0|1`: override lossless F16 `16×32×32` `KPAR=8/4` prefill (`GEMM_NAX_KPAR_TM_SOURCE`, default on for `Class.d` PAIR1 `tile_major` `nslots <= 16 * E`).
- `SUSHI_TRELLIS_PAIR_NSG`, `SUSHI_TRELLIS_DOWN_NSG`, `SUSHI_TRELLIS_PAIR_NSPLIT`: override prepared `NSG` (`4`/`6`/`8`/`16`) and pair K-splits (`rate_groups.zig`; defaults `16`/`6`/`1` on DS4.1 `Class.d` `group <= 2`, `4`/`6`/`2` on `group == 4`).
- `SUSHI_TRELLIS_STAGE_PROFILE`, `SUSHI_TRELLIS_UNION_HIST`, `SUSHI_TRELLIS_SWIGLU_MAXABS`, `SUSHI_TRELLIS_PARITY_TRACE`:
  diagnostics (`sushi-ubench run shared.exl3_prefill_gemm --opt counts=<file>` replays `[trellis-counts]` logs).

<a id="rate-groups"></a>
## Rate-grouped layers (`.gN`)

- **Ragged bank (`Ragged`):** concatenates each projection's `.gN` trellises into one flat U16 buffer and six scale
  planes, indexed by a per-expert 32-byte `u32` metadata table (`[gate_n, up_n, down_n, group, offsets..., local_id]`).
  Uniform layers do not build one; archs without group support refuse (`TrellisRateGroupsUnsupported`).
- **SIMD decode/verify:** one pair GEMV and one fused-mid down over all rate classes. The pair kernel switches once per
  threadgroup on the expert's `(gate_n, up_n)` class with both projections unrolled (a switch inside the projection
  loop was +40% slower; per-group dispatches lost at every group count).
- **Prefill:** runs each GEMM once per group over its bank view and segment (`g * C + base_g`, dispatching
  `min(n, C + E_g)` windows, `C = ceil(n / WIN)`, up to 512 experts). A combine dispatch (≤24 planes) joins group
  planes; the folded DeepSeek chain (`moePrefillSharedFusedEarly`, ≤6 groups) reads group planes in place via
  `meta[eid * 8 + 3]`, skipping the combine copy. Gate/up tables with `>= 32768` padded rows use `gemmGridYx`.
- **Narrow routed NAX (`9..16` rows):** `rate_groups.moeDecodeClampedWith` and `moeDecodeClampedSharedFusedWith`
  redirect eligible `9..16`-row batches (`policy.routedNaxPrefillOn`, `nslots >= 96`, 128-aligned dims, `E <= 512`,
  zero new metallib functions) onto the precompiled sorted BF16 NAX prefill chain (`< 0.5%` relative RMS). Exactness
  guards (`routed_nax_off`, `shared_nax_off`, `keep != null`, `expand != null`, `limit < 0`, `funnel_off`,
  `prepared`/`group` overrides) keep SIMD decode. `root.moeRagged` sets `routed_nax_off = true` through 16 rows.
- **Streaming and tile-major pools:** SSD streaming (`Ragged.initPools`, plus prefill-only `Ragged.initSplit` on
  overflow) serves Flash-Next and DeepSeek-V4.1. Pair-major packs (`Ragged.tile_major`, `[OT/2][IT][2][n]`)
  stream directly into slabs (`_tm` kernels, bit-identical to pack order); `moeDecodeClamped` refuses tile-major when
  the funnel is off (`TrellisTileMajorNeedsFunnel`).
- **Benchmarks:** `sushi-ubench run shared.exl3_rate_groups`, `shared.exl3_rate_groups_rows` (`moeGroups` is a ubench-only
  masked reference, not a served path).

<a id="dense-rows"></a>
## Dense multi-row projection (`project_rows*.zig`)

- `projectRows` computes dense `y = svh * H128(W · H128(suh * x))`, decoding each weight once across all rows with at
  most 8 KiB (`ROWS_TG_BYTES`) threadgroup staging per chunk.
- **Arm selection (`policy.rowsGeometry`):**
  - Unpinned: 1 row takes SIMD scalar (`ROWS_SOURCE`); `2+` rows take NAX (`ROWS_NAX_SOURCE`, `16×32×16` padded to 16
    rows) on `.matrix_g17`, else SIMD (`ROWS_SOURCE` at `1..8`, `ROWS_SMAT` at `9..16` and Qwen4 shared-expert banks).
  - **Exact rows (`RowsMode.exact`):** pins 1..`exactRowsMax` (`16` on NAX, `8` on SIMD) to one row-invariant arm so a
    row beside others is bit-identical to itself alone. Vocab heads stay SIMD in exact mode unless `lm_head_nax`
    (`rows > 8`) or `lm_head_nax_all` (`1..16`) is set.
  - <a id="verify-rows16"></a>**Wide verify (`RowsMode.wide` + `exact`):** serves up to `NAX_ROWS_MAX` (64) rows on NAX
    (`1..16` BF16 NAX tile, `17..32` `i8_row32` INT8 NAX or `2×16` BF16, `33..64` chunked) and `ROWS_SMAT_MAX` (16) on
    non-NAX.
- **Split policy:** fallback splits `in_dim` into `<= 512` chunks over `>= 320` threadgroups plus one finish dispatch;
  wide outputs (`out_dim / 128 * groups >= 1024`, e.g. `lm_head`) fold finish (`nsplit = 1`). Tuned shapes use
  `NAX_TUNED` / `NAX_ULTRA_K4` / `NAX_ULTRA_K5` / `NAX_ULTRA_K6` / `NAX_ULTRA_K6_WIDE` / `SIMD_TUNED` / `SIMD_SCALAR_TUNED`.
- <a id="nax-rows-walk"></a>**NAX rows walk:** unrolls 2 k-tiles ahead (`unr = 2`), uses 32-bit funnels (`r32`,
  `nax_win2` for `n = 62..102` except `64`), and shared-word loads at `n96` (`sw`: 4 words once for 4 windows instead
  of 6). Cooler's non-folded single-partition NAX kernel writes aligned `float4` partials in 128-column tiles without
  a post-MMA barrier. TP2/TP4 K5 `wq_b`/`wo_b` share prep across 256 output columns (8 SGs) where measured faster.
- **Ruled out:** folding all K-splits into one TG across every shape, threadgroup-major/pair-major dense addressing,
  unroll 4, TG-staging k-tile words, `extract_bits`, `packed_uint3`, separate prep dispatch on TP4.

<a id="dense-linears"></a>
## Dense trellis linears (`linear.zig`, `trunk.zig`, `trunk_gemm.zig`)

- **Cached launch geometry (`linear.Geo`):** `Geo.get` caches shapes, rates, and pinned kernel configs per
  `(shape, exact)` for `1..16` rows; `trunk.matmulGeo` / `linearSharedGeo` launch directly without shape queries.
- **Counted self-finishing launches (`<= 3` rows, `COUNTED_ROWS_MAX`):** on Cooler streams with a counter page,
  `matmulThruBf16` / `matmulThruBf16Normed` / `matmulThruBf16Stored` / `matmulThruBf16Swiglu` finish K-split partials
  via relaxed device atomics inside the main launch (1 dispatch instead of 2; used by Hy4-Flash).
- **Wide decoded prefill (`trunk_gemm.zig`, `>= 1024` rows):** when `Opts.decoded_billed` is set (Flash-Next) and
  `denseOrderMatches` holds (excluding split-K regimes and `lm_head` > `DECODED_MAX_WEIGHTS`), decodes the one-bank
  trellis once to f16 and multiplies via GEMM (inner plane byte-identical to sorted NAX GEMM). DeepSeek keeps sorted
  GEMM on its 512–2048-row trunk chunks.
- **Fused finishes and stacked inputs:**
  - `linearShared`: stacks up to 4 projections sharing an input along the output (128-aligned boundaries).
  - `linearSharedNormed` (`sushi_trellis_rows_finish_rms`): fuses `rms_norm` on segment 0 (width `<= 4096`; uses `fma` to
    match stock `rms_norm` in f32).
  - `RowsMode.thru_bf16` (`matmulThruBf16*`): reads f32 rounded to bf16 and writes bf16-rounded f32 without cast
    dispatches (`matmulThruBf16Parts` leaves `[rows * nsplit, out]` f32 partials for downstream fusion).
  - `linearPair` (`_rows_pend` / `_rows_nax_pend`): reads the preceding launch's K-split partials directly (1-row win).
  - `linearExpanded` (`_rows_finish_expand`) and `linearGroupedRows` (`_rows_finish_row_major`): fuse hyper-connection
    stream expand or `[rows, G * out]` transpose into the finish dispatch.
  - Grouped banks `[G, in/16, out/16, n]` (e.g. `wo_a`) ride grid `z`.
- **Metal rule:** 0-D inputs arrive as scalars, not pointers; pass 1-element arrays for indexed constants. Always apply
  `trellis_out` to `trellis_decode2` sums (test every new reader on `std1`/`spec1`/`pair1`, not just MCG).

<a id="dsv41-stq"></a>
## DeepSeek-V4.1 STQ dispatch and shared-expert fusion

| Tensor (per layer) | Codec, `n` | Shape (`in -> out`) | Decode / verify (`1..16`) | Prefill |
|---|---|---|---|---|
| Routed gate/up, down | PAIR1 (`n24..64`, rate groups) | `5120 -> 2304` / `2304 -> 5120` (E=384, top-6) | Prepared grouped chain (`moeDecodeClamped*`) | Per-group NAX GEMM (`moePrefillClamped*`) |
| Shared expert `w1`/`w3`/`w2` | SPEC1 `n64` | `5120 -> 2304` / `2304 -> 5120` | Fused into routed launches (below) or standalone | Rows (`<=8`) / sorted GEMM |
| Trunk (`wq_a`, `wkv`, `wq_b`, `wo_a`×8, `wo_b`, indexer) | SPEC1 `n64` or `n80` | Various (128-aligned; `weights_proj` stays FP8) | `projectRows` (grouped for `wo_a`) | Sorted GEMM |
| Head | SPEC1 `n96` | `5120 -> 129280` | `projectRows` (folded finish) | Sorted GEMM |
| DSpark stage experts | PAIR1 `n32` (resident, E=128) | `5120 -> 2304` / `2304 -> 5120` (top-3) | Same chain (rows 1–5) | n/a |

- <a id="dsv41-shared-fused"></a>**Shared expert riding routed decode (`moeDecodeClampedSharedFused`, 1–16 rows):**
  `fuse.zig` concatenates the SPEC1 shared-expert threadgroups with the PAIR1 routed threadgroups on each of the 4
  prep/GEMV/mid launches (with renamed `s_`/`S_`/`sx_trellis_` symbols) and adds one simdgroup per threadgroup to the
  finish reduce, cutting 10 launches/layer to 5 at identical bytes. `moeDecodeClampedSharedFusedExpand` fuses the
  4-copy HC expand into the reduce; `moeDecodeClampedSharedRedo` (`Kept`) recomputes only cache-missed picks on
  route-spec settles. A folded expand reads the replacements in pick order in `sushi_trellis_down_reduce_fused_expand_redo[_fp32]`.
  A plain sum uses `sushi_trellis_down_reduce_fused_shared_redo`.
- <a id="dsv41-shared-prefill"></a>**Shared expert riding routed prefill (`moePrefillClampedSharedFused`):** folds the
  shared expert's pair prepare, SwiGLU middle, and finish reduce (`PREFILL_REDUCE_PLANES_SOURCE`, zeroing sentinel
  slots `eid >= svh_shape[0]` before the barrier) onto the routed launches using runtime grid splits
  (`fuse.sourceRuntime`). The shared expert's three GEMMs stay separate launches; `moePrefillSharedFusedEarly` (≤6
  groups) reads group planes in place without a combine copy.
- **Benchmarks:** `sushi-ubench run dsv41.experts`, `dsv41.shared_prefill`, `dsv41.tail_routed`,
  `shared.exl3_trunk_rows`, `shared.shared_expert_fold`.

## Parity bars

- `scripts/air_equiv_gate.sh` uses `GEN_METALLIB` when set. It resolves relative `gen_metallib` paths from the candidate manifest directory before falling back to the Zig cache.
- **Quality bar:** KLD against the lossless teacher (`sushi kld capture|compare`), never byte-identity against an
  affine pack (Trellis kernels round once). MTP uses the chip's generic depth row ([engine-mtp](engine-mtp.md#round-cost-table)).
- **Summand-relative GEMM/GEMV bar (`TrellisGemmParity`):** error is normalized by summand magnitude `sum |w · x|`, never
  the cancelled output magnitude. Element ceiling = 1 f16 store + f32 accumulation `in_dim` deep; whole-tensor RMS
  `<= 3×` stock f16 matmul over decoded weights (`measureInnerGemmParity`), swept across `PARITY_SEEDS`.
- **Wide verify bars:** finite output, relative RMS vs SIMD `< 5%` for INT8 NAX and `< 0.5%` for FP16/BF16 NAX;
  16-row decode tests compare row-by-row byte-identically against serial decode.
- **True f32 oracle at real magnitudes:** test every arm against an f32 host oracle (not an f16-mirroring oracle) with
  finiteness checks at realistic outlier activations (`1e4..1e5`). Score Metal arms on real pack bytes (`DSV41_RT_PACK`
  in `dsv41_stq_real_test.zig`; `exl3_k2p5_mcg_w12_linear.safetensors` certifies window 12).
- **Triage rule:** if reference decoders agree on a "systematically wrong but finite" pack, inspect live-path
  activation magnitudes (overflow/clamp) or converter-side weight/Hessian scaling rather than the bit layout.
