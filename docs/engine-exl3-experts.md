# Engine: EXL3 trellis experts (`expert_layout == .exl3_k4`)

How routed experts in turboderp's EXL3 trellis format are decoded and multiplied: the rate, codebook and window a
pack names, the prefill GEMM and the four-dispatch decode chain, and the parity bars their tests hold. Read this
before touching `src/exl3/`, `src/expert_store.zig` or `moeExl3`.

Index: [CLAUDE.md](../CLAUDE.md#docs-index). Related: [pack-format](pack-format.md) (the on-disk contract),
[engine-kernels](engine-kernels.md), [engine-expert-streaming](engine-expert-streaming.md),
[perf-baselines](qwen4-perf.md#exl3), [quality-kld](quality-kld.md).

## Code map

| File | Role |
|---|---|
| `src/expert_store.zig` | Expert layout detection from PACKED shapes: `.quantized_split` (affine banks) vs `.exl3_k4` (trellis); affine (bits, group_size) solved from geometry. `src/expert_quant.zig` re-exports it |
| `src/exl3/pack.zig` | EXL3/STQ pack reading, std only: tensor keys, bank completeness, tile order, `LayerGroups`, the span plan of a rate-grouped layer |
| `src/exl3/root.zig` | The `sushi_exl3` module's public names ([mlx-serve-integration](mlx-serve-integration.md) lists them): `expert_quant` parse (`parseExpertQuant`), `admitTopK`, `trellisAdmitted`, `moe` (the one dispatch), `moeRagged` (a rate-grouped layer), `version` |
| `src/exl3/host_min.zig`, `src/exl3/host_side.zig` | The minimal host root `zig build exl3-host-check` compiles the module against (`mlx`, `log`, `io_util`) and the module-side host bridge |
| `src/exl3/device.zig` | GPU family/generation detection and compute-unit dispatch policy (`Unit`, `unit_rows`) |
| `src/exl3/policy.zig` | Pure, MLX-free, host-testable policy core (`SharedMode`, `Geometry`, `Overrides`, `DecodePolicy`, `UniformDecodePolicy`, `NAX_TUNED` / `NAX_ULTRA_K6`) unifying ragged/uniform decode, shared-expert NAX/splits, grouping, prefill routing, and dense-rows launch selection |
| `src/exl3/layout.zig` | Rate-group constants (`max_groups = 32`), `pad_prefix = "__pad__."`, `page = 16384`, and `tileMajor` layout helpers |
| `src/exl3/codebook_tables.zig` | STQ's named codebook tables: rows, pinned digests, per-table rate range, `resolve` and its refusals |
| `src/exl3/rate_groups_kernels.zig` | Pure Metal source templates, mixed-rate codegen builders (`mixedSource`, `mixedGroupedSource`, `combineSource`), and stage/slot layout constants (`MID_PLANES_INS`, `REDUCE_PLANES_INS`, `PREFILL_PAIR_PREP*_SOURCE`, `MID_PLANES_MULTI*_SOURCE`); imports only `std` and `kernels_source_*` |
| `src/exl3/rate_groups.zig`, `src/exl3/rate_groups_test.zig` | Rate-grouped layers: the ragged bank (`Ragged`), host dispatch/planning/execution for mixed-rate decode, fused shared stages (incl. `.prep_shared_i8` / `.mid_shared_i8`), and per-group prefill GEMMs; unit & GPU parity tests in `rate_groups_test.zig` |
| `src/exl3/expert_exl3.zig` | Host reference decoders (MUL1, MCG, alpha, STD1, SPEC1, PAIR1), `Rate`, `Window`, `Decode`, fixtures |
| `src/exl3/kernels_source_f16.zig`, `src/exl3/kernels_source_i8.zig`, `src/exl3/kernels_source_fused.zig` | Pure Metal codegen/source leaves (zero `mlx_host`, `expert_exl3.zig`, policy, or arch imports): F16/generic GEMM + prepare/finish/mid/reduce (`_f16`), INT8 NAX GEMM + Hadamard-to-INT8 quantization (`_i8`), and fused/grouped/lane/coop decode templates (`_fused`), locked acyclic by `scripts/lint/exl3_layer_import.zig` |
| `src/exl3/expert_exl3_kernels.zig`, `src/exl3/expert_exl3_kernels_test.zig` | Host dispatch, PSO caches, NAX probes, tuning, and shared bench/parity fixtures for prefill GEMM (NAX f16 & INT8, simdmat, scalar) and decode chains (`moeSwigluFused`), `DECODE_ROWS_MAX` (16), `usesPrefillArm`; unit & GPU parity tests in `expert_exl3_kernels_test.zig` |
| `src/exl3/kernel_source.zig` | Kernel source assembly: codebook and decode helpers, the slot table of built kernels, `CfgCache` |
| `src/exl3/side_cache.zig` | Process-wide GPU/host array side cache (`dropAll`) partitioned by host vs engine side |
| `src/exl3/linear.zig` | Dense trellis linears (`Geo`, `GemmScope`, `linearShared`, `linearSharedNormed`, `linearPair`, `linearExpanded`) over `project_rows.zig` |
| `src/exl3/trunk.zig` | Dense STQ trunk projections (`Shared`, `matmul`, `matmulGeo`, `matmulThruBf16*`, `fuse`) over affine-triple slots |
| `src/exl3/trunk_gemm.zig` | Wide prefill GEMM (`>= 1024` rows): decodes a one-bank trunk linear once to f16 and multiplies via MLX GEMM (`denseOrderMatches`, `DECODED_MAX_WEIGHTS`) |
| `src/exl3/fuse.zig`, `src/exl3/shared_trellis.zig` | Two-kernel launch fusion (`fuse.zig`) and trellis-stored shared experts fused into routed decode chains (`shared_trellis.zig`) |
| `src/exl3/project_rows.zig` | The dense multi-row projection (`projectRows`, `PROJECT_ROWS_MAX`, the per-call `Mode`) behind `linear.zig` |
| `src/exl3/sorted_windows.zig` | The GPU window table and the sorted-inverse finish (`gpuWindowPrefillOn`) that every model's prefill rides |
| `src/exl3/coop_rows2.zig` | Cooperative-rows kernels: the lane layout, serial reduction and grouped down for 2 to 4 verify rows (was `glm_group2`) |
| `src/exl3/fold_clamped.zig` | The affine shared expert folded into the routed lane chain's launches, with the clamped SwiGLU (was `glm_fold`) |
| `src/exl3/riders_gated.zig`, `src/exl3/fold_gated.zig` | An affine shared expert with a sigmoid gate logit riding the routed launches of a one-bank layer (were `qwen_riders`, `qwen_fold`) |
| `src/exl3/prefill_grid.zig` | The physical grid transpose of a full routed prefill chunk (was `glm_prefill_grid`) |
| `src/exl3/geometry_5120x2304_test.zig`, `src/exl3/f32_truth.zig`, `src/exl3/synth.zig` | The synthetic 5120 x 2304 rate-group parity cases, the f32-truth helpers they share with `src/dsv41/dsv41_exl3_real_test.zig` (real shards, `DSV41_RT_PACK`), and the random banks both and the benches build |
| `src/exl3_ubench/` | The module `sushi_exl3_ubench` (`ubench.zig`, `bench_util.zig`): the kernel microbenches `sushi-ubench` runs. Not part of the vendorable unit; it imports `sushi_exl3` by its public names |
| `src/expert_bf16_kernels.zig` | bf16 selected-expert kernels over a slab (`gateUpSwiglu`; `downReduce`) for the unquantized HF checkpoint |

**`src/exl3` is a module** (`sushi_exl3`), so another MLX host (mlx-serve) can serve EXL3 packs through the same code.
It reaches `mlx`, `log` and `io_util` through an `mlx_host` import whose root file exposes them as `pub const`; here that
root is `src/main.zig` (and `src/tests.zig` for tests), and it can never import a Sushi file by path. Its tests run as
their own artifacts on `zig build test`, one per area of `exl3_test_bins` in `build.zig`: `test-exl3-experts`,
`test-exl3-trunk` and `test-exl3-format`. A new file with tests is listed there, or the build refuses it by name.
`zig build exl3-host-check` compiles the module and walks its public declarations against `host_min.zig`, a host that
exports exactly those three names, so a fourth `mlx_host` name is a build error. The vendorable unit, its names and its
hidden state are [mlx-serve-integration](mlx-serve-integration.md); `root.version` is the Sushi version it was cut at
(a literal, checked against `build.zig.zon` by a test in `src/version.zig`).

The NAX compile-probe regression test checks hardware capability independently
of the runtime failure latch. It deliberately latches dispatch off before
probing the real kernel, so an earlier SIMD fallback cannot hide a broken NAX
kernel on supported hardware.

## Unified policy core (`src/exl3/policy.zig`)

Every EXL3 MoE, shared-expert, and dense-rows dispatch decision lives in the pure, MLX-free `src/exl3/policy.zig`
module (re-exported as `sushi_exl3.policy`, exercised on the host tier by both `zig build test-host` and
`test-exl3-format`, and verified against `src/exl3/host_min.zig` by `zig build exl3-host-check`). Callers in
`rate_groups.zig`, `expert_exl3_kernels.zig`, `sorted_windows.zig`, `project_rows.zig`, and `riders_gated.zig`
resolve their arm purely from tensor `Geometry`, `SharedMode` (`.none`, `.ungated_fused`, `.gated_rider`), row/slot
counts, `device.Profile`, and explicit `Overrides` — never by architecture name. Unifying `.none`, `.ungated_fused`,
`.gated_rider`, and uniform decode under `decodePolicy` / `uniformDecodePolicy` keeps prepared-chain selection,
`group = 2` deduplication (skipped across all modes on `2560x640`), TP1/TP2/TP4 `inter >= 512` + 128-multiple NAX
guards, funnel/tile-major admission, and `NAX_TUNED` / `NAX_ULTRA_K6` dense-rows tuning on one single source of truth.

## Format as the engine sees it

- Routed experts are stacked per layer as `[E, ...]` so gather kernels index expert e on axis 0; 16x16 tiles,
  `suh`/`svh` with the H128 Hadamard; `config.json` carries `expert_quant = {format: exl3, k, codebook: mul1|mcg|alpha}`, or `format: stq` with `codebook: std1|spec1|pair1` and a
  named table (plus `window`); per-tensor rate read from the trellis shape. Every other module stays the affine pack's.
- **A rate is K = n/16**, n the packed halfwords per 256-weight tile (36 = K2.25, 48 = K3, 64 = K4): weight t's
  codeword is the 16-bit window ending at `((t+1)*n)>>4`, so its fresh bits follow from n and the pattern is never
  stored. Even n in [16, 128] admits (K1 to K8); `expert_quant.k` may be fractional JSON.
- **Every reader keys on n, never on an integer K** (`exl3.Rate`, kernel template `NHW`, cache keys,
  `exl3ExpertBytes`); a K printed anywhere reads 2.25, not 36.
- **Every fast path serves every admitted n; a guard test enumerates them** (`every admitted rate reads exactly on
  every reader, and the sorted GEMM takes the fast arms`). The funnel readers take their word indices and shifts from n at compile time: eight weights span n/2 whole
  bits, and 16 weights span n. The decode GEMVs read every n through them; the prefill readers every n below 64,
  where a packed K4 branch does the same reads at a word-aligned rate:
  - decode GEMV lane: 64 bits ending at the lane's last bit (at n64, two whole words). A third word is read only
    when the first codeword can start before the two words (every n from 42 to 62 but 48), and then on every lane:
    a branch around that load on the lane's bit alignment kept every byte and doubled the n42 pair GEMV
    ([perf-baselines](perf-baselines.md#exl3-lane-third-word)). The decode GEMVs are ALU-bound, so the third word
    is merged as two 32-bit funnels of adjacent words, never OR-ed into a 64-bit shift (10% of the one-row chain at
    n42); a register shuffle, selects or a branch to save the load cost more than the load
    ([perf-baselines](perf-baselines.md#exl3-lane-funnel)). PAIR1 at n56 (K3.5) is the exception: there the bits under
    a lane's window are the preceding lane's, and a shuffle of them beats the loads
    ([perf-baselines](perf-baselines.md#m5u-stq27)).
  - simdgroup-matrix group: one or two 32-bit funnels, split at the widest weight whose first codeword still fits.
  - NAX fragment: one funnel per quad of weights; above n50 a quad's codewords pass 32 bits, and the funnel reads 64
    bits from three words. PAIR1 at every 4-multiple rate `(N & 3) == 0` (`n = 28, 36, 40, 44, 48, 52, 56, 60`, since
    `W = N/2` is even and each tile is 8-byte aligned) loads its three words via a **branch-free** aligned `uint2` +
    scalar `uint` load (`nax_wfrag_k` / `nax_wfrag_fc`) rather than a lane-divergent `if (prev_i > 0u)` branch (which
    serialized device loads and cut `n = 40/48/56` NAX throughput ~2.1x on M5 Ultra; the branch-free form recovers
    2.08x–2.26x and shrinks `sushi.metallib` by `-7,568 B`), and n80 builds its four pairs from four adjacent words,
    one funnel each (`nax_k5_frag`: the sorted prefill and the K5 trunk rows; [perf-baselines](perf-baselines.md#m5u-stq27)).
- **The window is a pack field** (`expert_quant.window`, absent = 16, PAIR1 also admits 18 and `16+18`): the codeword is masked to the
  window in the one helper every weight kernel inlines, and kernel slots are keyed by codebook AND window. A w16
  bitstream decodes to different weights at every other window, so a window can never come from a flag.
- **The codebook follows the MODEL at every dispatch**: `exl3.moe` calls `kernels.setDecodeParams`
  (codebook + window) before each dispatch because several EXL3 packs can be resident at once; every weight kernel
  inlines `exl3_pairh` from `codebookHelpers`, built per (codebook, window). A codebook name this build does not decode is refused at load
  ([pack-format](pack-format.md#configjson)). A/B lever:
  `sushi-ubench run shared.exl3_moe_layer` (every codebook on one layer, and MLX's affine-4 `gather_qmm` as the reference).
- **`alpha` is an accepted codebook** (`andonly` is its earlier name), one `HashMask` pair (multiply, mask, scale)
  that the host decoder and the kernel helpers take as a parameter. Its 2^12 rescale is folded out of the
  GEMV decode: `exl3_decode2` is the weight over `foldScale`, and every kernel that reads it passes each stored f32
  sum through `exl3_out`. A power of two, so the bytes are the unfolded ones (`unfolded_for_test` is the
  reference). Never fold after an f16 store (into `svh` or `suh`): the unscaled inner sum underflows f16.
  `exl3_pairh`, the MMA operand, keeps the 2^12, so the matrix units never see a subnormal weight.
  GLM's lane, one-row, group2 and prefill-grid kernels serve the codebooks `Codebook.servesGlmFastPaths` names: MCG,
  alpha, std1, spec1 and pair1, each held to its own bytes.
- **`std1` and `spec1` decode through a (multiplier, mask) row of the pack's table** (`Decode.table`;
  [pack-format](pack-format.md#stq)). The kernels take the row as `exl3_hash_row_at(N)`, a constexpr lookup on the
  kernel's rate `N` placed ahead of the helpers, so each row is an immediate of its own pipeline and a new table needs
  no kernel change. A kernel's name and slot row spell the table, since MLX keys a library by name. No pair is built
  in: a decode without a table row panics on the host and a pack naming no table is refused at load.
  - The 2^12 scale is folded out of the GEMV decode: `exl3_decode2` is the weight over `foldScale`, and every kernel
    that reads it passes each stored f32 sum through `exl3_out`. A power of two, so the bytes are the unfolded ones
    (proven against `unfolded_for_test`; the f32-truth bars hold the folded kernels now). Never fold after an f16 store (into `svh` or `suh`): the unscaled inner
    sum underflows f16. `exl3_pairh`, the MMA operand, keeps the 2^12, so the matrix units never see a subnormal weight.
  - The halves are often subnormal and the half sum rounds on some codewords, the same way on the host and in Metal
    (held over every codeword).
  - The shipping per-rate `spec1-w15` and `spec1-w16` tables (including cross-window tests) hold every reader to its own row.
- **`pair1` decodes a pair from one window.** Weights 2j and 2j+1 both come from the window of weight 2j+1 (`cw.y`;
  `cw.x` is never read), so the bitstream and every reader's codeword reads are the scalar ones. The constants are one
  row per rate (`exl3.pair1Pair`); the kernel header is generated from those rows and the kernel's own `N` picks one at
  compile time (the `exl3_pairh`, `exl3_decode2` and `exl3_slot` macros hand `N` to templates), so a rate has no
  kernel copy of its own and a rate with no row fails to compile. A reader must hand `exl3_pairh` a trellis-adjacent
  (even, odd) pair, which every reader does, and the generic one-tile reader decodes a weight through `exl3_slot`,
  which reads its partner's window. The 2^12 folds like STD1's. For `16+18`, single-rate dispatch resolves the physical width
  before binding the mask. Mixed-rate Metal kernels specialize mask `0x40000` at each constant N, selecting W16
  below n44 and W18 from n44 through n64. The shared projection has its own physical mask.
- **The lane, one-row, cooperative-rows and prefill-grid kernels serve the codebooks `Codebook.servesLaneFastPaths` names**
  (MCG, std1, spec1, pair1), each held to its own bytes.
- **A shard's `__metadata__` stamp is CHECKED against `expert_quant` before upload**
  (`mimo_source.validateShardStamps` delegates to shared `pack_index.validateShardStamps`, also called by `pack_index.validateExl3Catalog` for `PackLayout.stamped` layouts such as `mimo_v2` and `glm5_next`, while `pack_index.validateTileOrderCatalog` validates `tile_order` across all `.exl3_k4` packs): see [pack-format](pack-format.md#the-shard-stamp).
- `num_experts_per_tok` above 32 refuses by name (`Exl3TopKExceedsReduceBank`).

<a id="mimo"></a>
## MiMo EXL3 packs

A MiMo EXL3 pack serves RESIDENT: its banks nest under `model.layers.` (qwen4's under
`language_model.model.layers.`), `expertStreamingRequired` excepts `.exl3_k4`, and the trunk still takes the
source FP8→bf16 loader (`mimo_config.usesSourceTrunk`), billed dense by `mimo2_load.sourceResidentBytes`. The pack checks every arch's EXL3 banks take at load are `pack_index.validateExl3Pack`. See
[mimo2-arch](mimo2-arch.md).

## GLM clamped experts

Moved to [glm5-clamped-experts](glm5-clamped-experts.md).

## Kernels

- **Prefill**: run-aligned 32-row windows, K-generic cooperative readers, the NAX 16x32x16 GEMM body with a K4 fast
  branch; ONE GEMM config reused across window counts (a per-row-count JIT compiled per novel prompt length).
- **At the two served geometries (`gpuWindowPrefillOn`: MiMo, Flash-Next) the routing never leaves the GPU**: one
  threadgroup (a thread per expert, at most 512) builds the window table and the inverse sort order, and the finish
  reduce reads the sorted down plane through that inverse, bytes equal to un-sorting it first. Any other geometry
  builds the table on the host (a sync) and un-sorts with a copy ([perf-baselines](qwen4-perf.md#exl3-gpu-routing-meta)).
- **The NAX body's x loads carry no bounds branch**: a lane's row pointers are clamped into the input once per run
  (a padded row reads a live neighbour whose product is never stored), the k loop is unswitched on the window's
  second 16-row block and unrolled by two. Every row's products are the branch-guarded body's, so its bytes were
  `GEMM_NAX_REFERENCE_SOURCE`'s at every admitted rate when proven; -25% per GEMM at MiMo geometry
  ([perf-baselines](mimo2-perf.md#mimo-prefill-nax-body)).
- **Prefill off NAX** (M1–M4, or NAX declined): the 8x8 `simdgroup_matrix` body computes D = W^T X^T so each lane's
  eight-weight slot group lands straight in its A fragments (the tile layout is the MMA fragment layout). f16 x and
  128-multiple widths only; anything else takes the scalar body. Not byte-identical to the scalar body (sum order).
- The funnel readers' codewords and decoded weights equal the host tile decode's at every n, so the GEMM
  accumulation order and output bytes are unchanged (n32..36 read a group through one funnel, wider rates two).
- **Its block count is compile-time** (`(WIN+7)/8`), never the run's: a data-dependent bound over the
  `simdgroup_matrix` arrays spilled them, 2.6x slower. Short runs pay the padding and still win
  ([perf-baselines](qwen4-perf.md#m2max-64gb)).
- **Decode**: four dispatches per MoE layer — pair prepare, split-K pair GEMV with f32 inner planes, fused mid+down
  GEMV, f32 finish reduce (`moeSwigluFused`; top-k ≤ 32, named refusal above). On MiMo geometry the SwiGLU mid is
  prepared once per (row, expert) (`preparedMidOn`, disabled for Qwen; like `gpuWindowPrefillOn` it keys on geometry,
  never on the rate), and the pair input too, in its own dispatch (`pairPrepare`): five dispatches. A pair
  threadgroup would otherwise re-derive its K span of x (64 times per slot). The root entry points keep this
  chain through `DECODE_ROWS_MAX` (16) and for verify outside the sorted NAX conditions below. Wider ordinary
  inputs take `moePrefill`. The MTP head's MoE rows ride the decode chain and refuse wider
  (`Exl3MtpRowsExceedDecode`).
- **Joined verify at 17–64 rows** uses the existing sorted NAX GEMMs on Cooler with `matrix_g17` and a healthy
  GEMM probe. The standalone policy requires at least 96 slots, 128-aligned dimensions, 1–512 experts and
  supported top-k. Both 2560×640 (512 experts, K=10) and 2048×512 (256 experts, K=8) qualify throughout.
  Eligible uniform and ragged projections use INT8 NAX by default with `WIN = 64`. For `n = rows * topk`
  slots, uniform GEMMs dispatch `min(n, ceil(n/WIN) + E)` windows across E experts. Ragged GEMMs dispatch
  `min(n, C + E_g)` per group, where `C = ceil(n/WIN)` and `E_g` counts that group's experts.
  For 17–64 input rows, `moe_i8_bn128.zig` selects BN=128 when `n <= 4 * E` in pack order or
  `n <= 2 * E` in pair-major order, using the full bank's expert count. Four simdgroups each decode
  32 columns directly into registers and walk the same run in 16-row slices without threadgroup
  storage or barriers. Denser traffic and longer prefills keep the existing BN=32 or pair-major
  BN=64 paths. Both grid orders support resident tile slices and disjoint writes into a shared plane.
  The 512-slot grouping limit applies only to SIMD decode.
  Uniform verify requires unclamped routing, aligned GPU windows and no folded shared tail. Wider shared
  tails run separately. `SUSHI_EXL3_INT8_MOE=0` or unavailable INT8 support selects FP16 NAX when sorted
  NAX is available. Ordinary uniform prefill retains FP16 even with INT8 MoE enabled. Both precisions
  return the requested dtype (BF16 for BF16 inputs).
  Legacy MLX, unavailable NAX, forced SIMD and `SUSHI_EXL3_ROUTED_NAX_OFF=1` keep verify on decode.
  Wide verify tests require finite results and relative RMS error against SIMD below 5% for INT8 and
  below 0.5% for FP16. The 16-row tests compare each row byte-for-byte with serial decode.
- **The prepared pair input is stored in GEMV lane order** (`LANE_ORDER_SLOT`: each 16-row tile keeps rows 2q,
  2q+1, 2q+8, 2q+9 at 4q..4q+3), so a lane reads its four as one half4 (`laneQuadReads`). Same values in the same
  order: the pair planes kept the self-preparing kernel's bytes when proven. The same layout for the prepared middle measured no
  gain on the down (mid + down 52.1 vs 51.7 us at 1 row, 145.1 vs 145.9 at 4) and is not taken.
- **Streamed serial decode** can add its already gated shared expert in the finish reduce, removing a dependent
  elementwise dispatch. The routed sum is rounded to its output dtype before the shared addition, matching the
  separate store and add bit for bit. Other widths, mixed gate/up rates and dtype mismatches retain the separate add.
- **Resident bf16 serial decode folds the whole shared-expert tail** (`moeWithGatedShared`): the finish reduce reads
  the shared down projection and the gate logit and adds `sigmoid(logit) * down`, removing Sigmoid, Multiply and Add
  (three dependent dispatches per MoE layer). The gate follows MLX's bf16 Sigmoid step by step (precise exp, then
  reciprocal, then `1 - r` for a non-negative logit, each rounded to bf16) and the product rounds to bf16 before the
  add; the unit test sweeps every bf16 logit against the MLX ops. Other widths and dtypes run the three ops.
- **The decode GEMVs are bound by fixed per-tile work, not DRAM** (64-bit index math, two word loads and a 64-bit
  shift, four input reads, loop control). The lane-funnel arms (`gemvLayout`: every n) carry two output
  tiles per threadgroup, load both k-tiles of an iteration before decoding, and bump pointers; the per-tile
  accumulation order is unchanged, so the bytes equalled the one-tile generic reader's (`FUNNEL=0`) when proven. A layout that changes which simdgroup sums which k-tile (8 simdgroups) is NOT bit-identical.
- A rate on the generic reader decodes ~40% slower per GEMV than on the funnel, with no other symptom. The engagement
  line `[exl3] n<n> funnel engaged arm=<arm>` names the rate and arm in a live log.
- A decode rate kept off the lane layout keeps every byte and loses its speed: n64's own packed branch (one tile and
  one k-tile per step) ran the one-row chain 1.27x n62's; through the funnel it runs 0.93x.
- **A reader change is timed on every served pack's decode before it lands** (forward meter, against its parent): the
  byte-identity and engagement tests pass on a reader that runs at half speed. Speed is owed to K1.5 to K4, the
  range the converters write: `sushi-ubench run shared.exl3_decode_chain` times the decode chain of every even n from
  24 to 64, and of K4.5/5/6/7/8, against n32, n48 and n64 in one process at Flash-Next geometry (MCG and SPEC1, 1, 3 and
  4 rows), and each even n from 24 to 64 stays within 1.12x of n48's chain. Rates below K1.5 and above K4 stay admitted
  and tested for correctness (SPEC1 at every reader, GEMM, chain and f32-truth bar on `spec1-w15`'s rows).
- **Rates above K4 on the M5 Max** (pre-port tree, GPU lock, QUIET, fans max, AC, `taskpolicy -a`). The one-row chain,
  SPEC1 over SPEC1's K2, median of 7 repeats: K4.5 1.10, K5 1.13, K6 1.22, K6.5 1.27, K7 1.52, K7.5 1.73, K8 1.52.
  - There are two reader cliffs, the same on MCG: n110-112 (about 70 us against 61 at n108) and n114-126 (about 80 us,
    above n128's 70).
  - At 512 experts, ratios over K4 in one process:

    | rate | decode, 1 row | verify, 3-4 rows | prefill GEMM |
    |---|---|---|---|
    | K4.5 | 1.11 | 1.14-1.15 | 1.19-1.29 |
    | K5 | 1.09 | 1.20-1.24 | 1.19-1.23 |
    | K6 | 1.21 | 1.15-1.23 | 1.27-1.29 |
    | K7 | 1.56 | 1.55-1.61 | 1.26-1.27 |
    | K8 | 1.56 | 1.29-1.60 | 1.06-1.17 |
  - A DeepSeek trunk at K5 (`--trunk-k 5`, n80) runs on the same compiled rows kernels as K4 and K6 (the rate is a template
    argument), not a fallback: a tiny pack converted at n80 loads and decodes through the engine (`dsv41 convert`, the rates a run
    names). Its speed is timed by `sushi-ubench run shared.exl3_trunk_rows` (`wq_b_k5`, `wo_a_k5`, `wo_b_k5` beside the n64 shapes).
- **Verify rows share an expert's weight reads** (`pairGroupedSource`, `downGroupedSource`; prepared-mid geometry,
  2+ rows): among an expert's slots, each slot whose rank is a multiple of the bucket leads itself and the next
  bucket - 1, decodes each weight once and feeds every member in the single-slot order, so every row's bytes are its
  one-row decode tick's. MiMo and DeepSeek's short verify batches use buckets of 2. On class D with shared NAX,
  pair-major top-6 banks with at least 384 experts and fewer than 128 slots use buckets of 4 at 9–16 rows.
  For the 2-member shared-NAX fused kernels (`fz_pair_g2_snax`, `fz_down_g2_snax`), both output tiles and the
  two-K-tile loop stay fused (latency-bound short verify on wide sparse MoE); 4-member SNAX kernels keep the
  singleton two-K-tile funnel while narrowing wider rungs (triples and quads use sequential output tiles), and
  standalone `rg_*_g2` / uniform `g2` keep narrowed K-step and sequential-tile loops to stay under 64 GPRs at
  high concurrency. Prepared loops guard the final pointer advance so the last expert stays within its allocation.
  The general grouped kernels are built for 2, 4, 8 and 16 members for any slot count up to
  512 (one ballot per 32 slots), on every codec, and byte-tested at the served 2 (MCG, MUL1, PAIR1, SPEC1): outside SNAX a bucket above 2 runs one output tile per
  threadgroup, a block of `m` members takes the smallest rung (1, 2, 3, 4, 6, 8, 12, 16) that holds it, and rungs
  above 8 decode a weight once and sweep the members over it. `sushi-ubench run shared.exl3_grouped_decode` times
  ungrouped, prepared, pairs and the member capacity sized to the rows in one process at 1-8 rows on Flash-Next and
  DeepSeek geometry.
  DeepSeek geometry, `stq36`, `e27483db`, us a call (ungrouped fused / prepared / pairs / sized): 4 rows with half the
  picks shared 555 / 476 / 458 / 455, 6 rows 813 / 692 / 641 / 622, 8 rows 1,076 / 912 / 823 / 1,014; with no pick
  shared pairs lead sized at every width (683 against 720 at 6 rows, 891 against 932 at 8). Pairs stay: a wider bucket
  wins 3% at one rung and loses 23% at the next. On the release bench's code rounds a pass applies 69% as many distinct
  experts as picks at 5 to 6 rows and 49 to 60% at 8 to 15.
- **A decode GEMV slot is bound by its own FMA and input path**, not the weight decode or DRAM, so deduplicating
  shared experts recovers only 4-7% of the expert kernels at 3-4 rows.
- **GLM's one-row decode GEMVs are latency-bound, not ALU-bound**: two tiles per group and two k-tiles per iteration
  took the chain from 179 to 141 µs per layer ([glm5-clamped-experts](glm5-clamped-experts.md#glm)); judge a decode
  GEMV change on the whole chain meter (`sushi-ubench run glm5.routed_t1`), not on an instruction count.
- Dead for the decode GEMVs (microbenched): 4 or 8 tiles per threadgroup, software prefetch, 2 simdgroups, a
  threadgroup LUT decode, a 24-bit multiply split, half2 input reads, bitfield extracts.
- Dead for the prefill GEMM on the NAX body (MiMo and Flash-Next, outputs bit-identical, all slower): 64-row windows
  with one decode feeding 4 MMAs (+7-18%), a threadgroup-shared double-buffered decode (+30%), decoding tile k+1
  before tile k's MMA (+27%), 256- or 64-thread groups (+12% at 2048 rows); on the branch-free body: a threadgroup
  LUT decode of the w12 codebook (+32%), a per-k-step threadgroup barrier (+9%), unroll 4 (+20% over unroll 2),
  64-row windows again (+9-13% on gate/up). The kernel is register/occupancy bound: added live state loses.
- **The Qwen prefill GEMM is MMA-bound, so a shared-decode tile cannot win.** A turboexl3 (MIT) port, its 64-row
  shared-decode mixed kernel (fragment-order double-buffered stage, A pre-laid) and its 128-row-tile launch, ran against
  the served body in one process at Flash-Next geometry (E 512, top-10, 2560/640, lognormal routing sigma 0.7, MCG w15,
  one projection per launch, 2048/4096/8192 tokens, base 2db0e8d5, GPU lock, fans auto, arms interleaved A B B A). The
  64-row kernel is within -3..+9% of ours at n32 to n50 and n64 (n64 4096 tokens: 1.02 gate, 0.99 down); the 128-row
  tiles are +7-22% slower. With its decode skipped the 64-row kernel saves 6.5% (n64 gate, 4096 tokens), with its MMAs
  skipped it keeps 28%: the MMA step is ~72% of the launch (~62 TFLOP/s), so the 2x decode saving the larger tile buys
  is under 7%, which is why every shared-decode attempt above lost.
- **Above n50 the decode, not the tile, was the gap.** n52 and n56 to n62 ran 15-25% above their neighbours (n64,
  n54 aside) because a quad's 64-bit funnel is emulated; turbo's shared decode hid it, +6-20% over ours. `nax_win2`
  builds the window as two 32-bit funnels below n64 (the weights lie within 32 bits of the last and 16 bits earlier),
  same bytes (every reader byte test, every rate and codebook). Ours before -> after, 4096 tokens, one projection:
  n56 -17% (turbo parity), n52 -6%, n58 -7%, n60 -5%, n62 -4%; n32, n42, n64 unchanged. n52, n58, n60, n62 stay
  3-15% above turbo's flat curve (not the decode share; unroll 1 does not move them).
- **Wider routed windows lose at DeepSeek's geometry too** (5120/2304, PAIR1 n24 to n40, 384 experts, top-6, lognormal
  routing sigma 0.7, a throwaway ubench on a7242135, GPU lock, QUIET, `taskpolicy -a`, A B C
  interleaved, outputs bit-identical): the routed chain with 48- and 64-row windows against 32 is 1.03 / 1.10 at 2048 rows,
  1.11-1.18 / 1.32-1.37 at 4096 and 1.0-1.2 / 1.35-1.52 at 8192 (layers 2 and 23, the larger rungs on a hot die). Replacing
  the decode arithmetic by a word reinterpretation in the 32-row body saves only 3% of the chain at 2048 rows (5% at 4096),
  so the ceiling of sharing decodes is below the register cost of four 16x32 accumulators.
- Dead for prefill routing: a counting sort (histogram, scan, stable scatter) in place of the argsort, exact with
  ties: -0.03 to -0.16 ms per MoE layer as a component, yet Qwen 2.6bpw prefill 5-10% slower in an A B B A (de867e94 era).
- **The SwiGLU chain is f32**: gate, up, sigmoid, SiLU and their product stay in f32 registers through the multiply
  by the down suh. In f16, MiMo's activations put gate and up near 400 each and the product past 65504, so a whole
  routed row became inf. The next ceiling is the f16 down inner plane (about 2x above the measured peak).
- **The shared-expert add must free the routed output it consumed**: it once retained 1920 MiB per 8192-token chunk
  (the 48k prefill cliff). Owned-copy hidden captures at the chunk boundary; kernel configs dropped on their error
  paths.
- **Levers**: `SUSHI_EXL3_GEMM_WIN`, `SUSHI_EXL3_WIN_ALIGN` (window geometry A/B); diagnostics
  `SUSHI_EXL3_STAGE_PROFILE`, `SUSHI_EXL3_UNION_HIST`, `SUSHI_EXL3_SWIGLU_MAXABS`. `sushi-ubench run
  shared.exl3_prefill_gemm` times the served GEMM body against the reference body, a rate against n32 and n64, at
  Flash-Next and MiMo shapes; `--opt counts=<file>` replays the per-layer `[exl3-counts]` lines `SUSHI_EXL3_UNION_HIST`
  logs on a prefill, and `--opt nax=off` times the non-NAX bodies on a NAX chip.

<a id="rate-groups"></a>
## Rate-grouped layers (`.gN`)

- **The load builds a ragged bank from the pack's `.gN` tensors** (`Ragged`, in `loadSwitchMlpBank`; the pack format
  is unchanged). Each projection's group trellises are concatenated into one flat U16 bank and the six scale planes
  over all experts. A per-expert u32 table holds the gate, up and down n, the group, the three word offsets and the
  index in the group. The `.gN` tensors become views of that storage, so the stored bytes stay resident once, plus 32
  bytes per expert, which the Qwen and MiMo bills count. A layer without `.gN` names never builds one: every uniform
  pack is served as before. GLM's loader binds one bank per layer and does not serve groups
  (`Exl3RateGroupsUnsupported`, at preflight).
- **On the SIMD path, decode and verify rows are ONE pair GEMV and ONE fused-mid down** over the layer's rate classes. Each is the
  served body with N constant per `case`, the rate read per threadgroup from the table. The served finish reduce
  follows, folding the shared tail where a uniform layer does.
  - Every slot's planes were the served kernels' bytes at its own rate, and a layer whose groups share one rate the
    uniform layer to the byte, when proven; the f32-truth bar holds them now, per codebook.
  - The served body is taken verbatim apart from N and the trellis offset, and the layout comes from `gemvLayout`,
    so a change to the uniform decode GEMVs (e.g. K4 onto the lane funnel) reaches every class with no edit here.
- **The pair kernel switches ONCE, on the expert's (gate n, up n) class, with both projections unrolled in a case.**
  A switch inside its projection loop kept the loop rolled: +40% at 21 rates. The class switch costs 1.5-3% at 12-21
  classes ([perf-baselines](perf-baselines.md#exl3-rate-groups)).
- **A pass per group lost at every group count**: a dispatch costs a fixed ~10 us in the chain however few of its
  threadgroups work, and it lost even with host-compacted slot lists (1.10x the one dispatch at 2 groups, 4.4x at 20).
- **Prefill runs each GEMM once per group** over the group's bank view at local expert ids and its own segment of a
  GPU-built window table. Each segment reserves `C + E_g` entries starting at `g * C + base_g`, with
  `n = rows * topk` and `C = ceil(n/WIN)`. Only `min(n, C + E_g)` windows dispatch. A combine dispatch
  (24 planes at most) joins the planes. N stays compile-time in the NAX body. Prepare, mid and the inverse-indexed
  finish run once over the concatenated scales. Bytes equalled the uniform prefill when the groups share one rate (proven, then cut). Up to
  512 experts (one window threadgroup). The folded DeepSeek chain (`moePrefillSharedFusedEarly`, up to 6 groups) skips the
  combine: its mid and finish kernels take every group's plane and read a row from the plane of its expert's group
  (`meta[eid * 8 + 3]`), the bytes the combine copied.
- **A group's gate and up GEMMs run column tiles fastest once its window table holds >= 32768 padded rows**
  (`kernels.gemmGridYx`, `nwin * win`; f16 and INT8 BN=64/128). Down and smaller tables keep windows fastest, and grid
  order changes no byte. M5 Ultra, `d4597ffe`, 4096-row DeepSeek block on the pack's 325/37/17/5 split: f16 -2.3% to
  -4.1%, INT8 BN=64 -6.8% to -12.9% against f16; an even 96x4 split stays within 1%. `SUSHI_EXL3_MOE_SHAPE_GRID=0` turns it off.
- **Zero-bloat `9..16`-row routed-MoE BF16 NAX path (`policy.routedNaxPrefillOn`)**: on matrix-unit GPUs (`matrix_g17`),
  `rate_groups.moeDecodeClampedWith` and `moeDecodeClampedSharedFusedWith` redirect `rows = 9..16` (strictly past the
  `1..8` verify window) whenever `nslots = rows * topk >= 96`, `(hidden, inter)` are 128-multiples, and `experts <= 512`
  directly onto the existing precompiled sorted BF16 NAX prefill chain (`force_bf16 = true` for both routed and shared,
  keeping `< 0.5%` relative RMS parity and **0 new `sushi.metallib` functions**). Exactness and fused-tail guards keep
  SIMD decode whenever `routed_nax_off`, `shared_nax_off`, `keep != null`, `expand != null`, `limit < 0`
  (`moeDecodePostSiluClamped`), `funnel_off`, `prepared_force`, or `group_force` is set; `root.moeRagged` keeps
  `routed_nax_off = true` through 16 rows for one-row exactness, `dsv41_stream.warmDecodeFallback` warms
  `rows = DECODE_ROWS_MAX` before Cooler seals, and Hy4-Flash joined ticks (`hy4_joined.zig`) opt in on unseeded
  non-greedy batches (`rows_lm_head_nax = true`) while exact/greedy joined ticks keep byte-identical SIMD decode.
  On M5 Ultra (`tile_major = true`, Cooler stream, `zipf_8agent`, post-`PAIR1` branch-free fix): BF16 NAX beats `group=2`
  SIMD decode by **-13.5% to -37.0%** on Hy4-Flash latent (`1536x1536, E=512, k=16`, `r=9..16`: `346.5->299.9`,
  `464.8->353.7`, `565.0->355.8 us`), **-8.5% to -22.7%** on `3072x1536, k=8` (`r=12..16`), **-8.1% to -23.2%** on
  DSv4.1-256 (`5120x1536, k=8`, `r=12..16`), and **-11.2% to -12.2%** on DSv4.1-Flash (`5120x2304, k=6`, `r=16`), while
  also cutting `rows = 24..32` by **-26% to -64.6%** vs SIMD (`INT8` sorted NAX is +28%–43% slower than BF16 NAX across
  `rows = 8..32` because `BM=64` idles 3/4 simdgroups).
- **`moeGroups` is not a served path (ubench only)**: it decodes every out-of-group slot at local expert 0
  with weight 0, sums each group's slots in f32 and adds the group totals in f32. Its output differs from the
  served path by at most one rounding of the output dtype; a KLD gate judges that.
- **SSD streaming of a grouped layer** (Flash-Next, DeepSeek-V4.1, and Hy4-Flash) keeps one slot pool per rate group and builds this `Ragged` bank
  over the slabs (`Ragged.initPools`); MiMo and GLM refuse it ([engine-expert-streaming](engine-expert-streaming.md#rate-groups)).
  A wide route through an overflowing group gets a prefill-only bank (`Ragged.initSplit`): the group's cache pool
  and its spill in the union workspace as two pools, scales concatenated per route; the decode kernels refuse it.
- **Tile-major pools** (`Ragged.tile_major`, DeepSeek-V4.1 and Hy4-Flash STQ): the fill lands each trellis projection
  of an expert as `[OT/2][IT][2][n]` (`layout.tileMajor`) instead of the pack's `[IT][OT][n]`, so an output tile pair's
  whole K range is one run. Only the first tile and the k stride of a reader change (`retile` over the decode funnel
  arms, `GEMM_NAX_TM_SOURCE`, `GEMM_SIMDMAT_TM_SOURCE`, `GEMM_SORTED_TM_SOURCE`, `TileOrder`); the words, the decode and
  the FMA order are the pack order's, so every plane is the same bytes (proven at 1-16 and 256 rows, every body, PAIR1
  and SPEC1; the decode and prefill f32-truth bars now run a tile-major copy too). A pair-major pack ([pack-format](pack-format.md#tile-order)) is stored in that order, and Hy4-Flash reads only such packs (resident banks too, `owned_weights.raggedOwned(.pair_major)`); the DSpark stage's resident bank and every other arch's pack keep the pack order.
  A kernel keyed on a tile-major bank carries a `_tm` name. The non-funnel decode arms and a bank made by `Ragged.init`
  stay in pack order; `moeDecodeClamped` refuses a tile-major bank when the funnel is off (`Exl3TileMajorNeedsFunnel`).
- Timing: `sushi-ubench run shared.exl3_rate_groups` (decode rows 1 and 4, prefill chunks, against uniform n32 and the
  masked `moeGroups`); `sushi-ubench run shared.exl3_rate_groups_rows` times a DeepSeek layer with every expert routed the
  same 1 to 48 rows.

<a id="dense-rows"></a>
## Dense multi-row projection

- `projectRows` computes `projectIndexed`'s dense `y = svh * H128(W . H128(suh * x))` for 1 to 8 rows of one matrix and
  decodes each weight once for all of them. Each threadgroup prepares its own k range for every row in threadgroup
  memory, in chunks of at most 8 KiB.
- **At 4 rows the lane GEMV is bound by its per-row FMAs, not the decode.** Ablations at 10240x2560 K7: dropping
  rows 2-4's FMAs took 67.9 to 51.6 us; stubbing the decode took 67.9 to 66.4 us. At 1 row it is memory-bound.
- Two or more rows therefore take `ROWS_NAX_SOURCE` where NAX exists: the NAX GEMM's weight fragments and one
  16x32x16 `matmul2d` per k-tile, rows padded to 16. Its 4 rows cost about what its 1 row does. At 1 row the lane GEMV
  (`ROWS_SOURCE`) is about 5% faster.
- **Launch geometry is chosen on dependent chains, never on independent calls.** Independent one-dispatch calls
  overlap, which hides a threadgroup that walks the whole k range. Example, 10240x2560 at 4 rows: 64 us independent,
  162 us chained.
  - Policy: k is split into ranges of at most 512 over at least 320 threadgroups, then one finish dispatch.
  - An output of at least 1024 128-blocks (lm_head) folds the finish into a single dispatch.
  - Time the served geometry with `sushi-ubench run shared.exl3_trunk_rows` (SPEC1 n64 at rows 1, 2, 3, 5, 8).
- **Exact rows** (`project_rows.Mode.exact`, a per-call option of `linear.Opts`): every row, up to `PROJECT_ROWS_MAX`, and the serial one-row tick take ONE
  arm, chosen by the hardware: NAX where `gemmNaxOn()`, else SIMD. Each arm is row-invariant on its own (k split from the
  shape alone; NAX pads to a 16-row tile and runs 1 row too), so a row beside others is bit-identical to the same row
  alone on that arm, stacked or folded, rows 1 to 8 (`with exact rows a row has the same bytes ... at Flash-Next's trunk
  shapes`). NAX and SIMD may differ from each other (the accepted cross-hardware rule). Unpinned, one row takes SIMD and
  two or more take NAX, so a row beside others need not equal itself alone. The
  Flash-Next trunk passes it on each trellis projection (`exl3/trunk.zig`); DeepSeek's scopes carry it through its
  DSpark verify. No launch mode is a process global: a host running several models cannot leak one into another.
- **NAX holds every exact width on DeepSeek's trunk, though it loses at one row** (M5 Max, `shared.exl3_trunk_rows`
  simd arm, 057a5b52): one row costs 5-35% more per shape on NAX, while SIMD loses 12-90% at 5 to 8 rows. Weighted by a
  served DSpark request's widths (one row in 8 of 26 forwards), the best arm per shape saves 1.0% of the trunk's
  projection time and changes bytes, so it is dropped. Only a joined-rows load without a drafter is mostly one row.
- Qwen trunk per token against MLX affine-8, independent calls (f8657939, w15, M5 Max, quiet):
  - Multi-row MCG K6/K7/K8: 0.83/0.96/1.05 at 1 row, 0.95/1.04/1.10 at 3, 0.95/1.03/1.09 at 4.
  - `projectIndexed`: 1.25/1.40/1.45, 2.42/2.56/2.19, 2.90/3.08/2.58.
  - Chained, multi-row K7: 1.00/1.05/1.05 at 1/3/4 rows.
- The parity bar scores each 128-wide output block in inner space: its error L2 (divided by svh) against the L2 of the
  block's summand magnitudes. The output transform is an orthonormal rotation, so this keeps the inner GEMV bar's
  scale. The composite is `projectIndexed` per row, which shares the bitstream, so it cannot convict a codeword flip;
  the host decode tests own that.

- **Clamped SwiGLU (pre-SiLU and post-SiLU)**:
  - **Pre-SiLU (`limit > 0`, `1..128`):** `moeDecodeClamped` / `moePrefillClamped` cap the gate at `limit` before SiLU and clip the up branch to `±limit` after their output scales (DeepSeek-V4.1, GLM-5.3, Hy4-Flash at `limit = 10`); the clamp is spliced into the down kernel's fused mid and the prefill mid takes `CLAMP_LIMIT`. The plain entry points pass `0` and keep their kernels untouched.
  - **Post-SiLU (`limit < 0`, `|limit| in 1..128`):** encoded on the `S_CLAMP_LIMIT` function constant (`FC_I41`) as `POST_SILU_CLAMP_BIAS + |limit| = 256 + L` (zero extra `.ct_*` metallib functions; resolves `sushi_exl3_rg_mid_pclamp<L>` across `DECODE_MID`, `DOWN_FUSED`, and `DECODE_MID_LINEAR`), computing `min(silu(gate), L) * clamp(up, -L, L)` (Step-5 at `L = 7`, `signedClampLimit(.post_silu)`). Non-whole limits are refused (`SwigluLimitNotWhole`) and out-of-range limits fail with `InvalidExl3Clamp`. Distinct limits per process are capped at 8 (`mid_kernels`).

<a id="dense-linears"></a>
## Dense trellis linears (`linear.zig`)

A trunk weight stored as a one-bank (or, for a grouped projection, G-bank) trellis projection: prepare (suh, H128),
inner product, finish (H128, svh), out in x's dtype, rounded once from the f32 result (`projectRows`,
`finishIndexedAs`). Up to `PROJECT_ROWS_MAX` (8) rows take the multi-row kernel
(`projectRows`: two dispatches, each weight decoded once for every row; the NAX kernel from two rows, the SIMD one at one
row, which measured 1.2-4x faster than NAX there); wider chunks the sorted GEMM over a window table built on the host,
or from 1024 rows the decoded path below.
`decodeDense` is the host twin a test multiplies beside it.

- **A trunk bank carries its launch (`linear.Geo`).** `Geo.get(trellis, bounds, mode)` reads a one-bank (or stacked)
  trellis's shape and rate once, and for each row count 1 to 16 the launch geometry of `mode.exact` (the trunk binds the
  exact mode; the non-exact one-row launch is the SIMD arm, and `linearGeo` declines a launch of the other mode) and its
  kernel configs, pinned for good (`project_rows.pinCfg`); banks of one shape share one geo, kept for the process. `trunk.matmulGeo` and
  `linear.linearSharedGeo` launch from it for bf16 inputs up to the multi-row arm's rows and cost the activation's
  shape and dtype; `trunk.fuse` fills a stack's `Shared.geo`. Anything else (another dtype, wider rows, the `force_arm`
  seam, an empty geo, a NAX launch once `gemm_nax_failed` is set) runs `matmul` / `linearSharedWith` as before, with the
  same bytes (`project_rows.projectRowsWith` is `launchRows` after it reads the shapes). The geometry follows
  `gemmNaxOn()` as read when the bank was bound; the latch is checked again on every launch.
- **On a stream with a counter page a through launch of up to three rows finishes its own partials**
  (`trunk.matmulThruBf16`, `matmulThruBf16Normed`, `matmulThruBf16Stored`, `linear.linearCounted`,
  `project_rows.launchRowsCounted`, `COUNTED_ROWS_MAX`): the k-split partials leave by
  relaxed device atomics and each 128-wide output block's last threadgroup to count in finishes it as `rows_finish_thru`
  does (f32 rows), as `rows_finish` does (bf16 rows of f32 rows read through bf16), or then, normed, the launch's last
  block to finish norms each row as `rows_finish_rms_thru` does: the same bytes in one dispatch. Past three rows the
  finisher's tail outweighs the finish launch; 4..8-row blocks, MLX's stream (no page) and a launch with more blocks
  than the page's counters (the head) keep the finish. Only Hy4 reads its trunk through bf16; DeepSeek's and Qwen's
  `matmul` keep their launch and finish. A SwiGLU's gate and up of one shape over one input are one counted launch
  (`trunk.matmulThruBf16Swiglu`, `project_rows.launchRowsPair`): grid z picks the bank, each at one bank's geometry,
  and a block's last of both banks' threadgroups finishes both and leaves `silu(g) · u`.

- **From 1024 rows a billed one-bank linear decodes its bank once to f16 and runs MLX's GEMM** (`trunk_gemm`, Flash-Next's
  `trunk.matmul` passes `Opts.decoded_billed`). The sorted GEMM decodes the whole bank again for each 32-row window. MLX's
  regular NAX GEMM sums each output in the same order (16x32x16 MMAs, k ascending, one f32 accumulator, stored f16), so
  the inner plane is byte-identical. Tests: `the dense decode is the host tile decode ...` (n48 MCG, n64, n96, 33 to
  4096 rows) and `a billed one-bank linear past the decoded width ...`. MLX splits K when K is large against the output
  (K >= 3 max(M, N), or max(M, N) <= 1024 with K > 2 max(M, N); mlx 0.32.3). That changes the order, so
  `denseOrderMatches` keeps those shapes on the sorted GEMM, as it does the lm_head (`DECODED_MAX_WEIGHTS`) and rows under
  1024, where the decode pass does not pay. On MLX (`--qwen-mlx-engine` / off-ledger), the f16 bank and the previous one MLX's cache may hold are billed
  (`bills.trunkDecodeScratchBytes`, 128 MB); on Qwen4 Cooler (`ledgerArch`), the legacy `forwardMomentsBilled` estimator was removed (`1442db7e`) and wide decoded-trunk scratch is measured via `qwen4_plan.zig` D97 dry probes inside `linear.GemmScope`. An MLX
  bump re-runs these tests.
  - `sushi-ubench run shared.exl3_trunk_prefill --rungs k=6`, 5481a90e, GPU lock, QUIET, fans max, AC, `taskpolicy -a`, 7 rounds
    x 4 steps, us a call at 4096 rows. Columns: sorted / decoded / affine-8 `quantized_matmul` / dense bf16 ceiling.

    | shape | sorted | decoded | affine 8 | dense bf16 |
    |---|---|---|---|---|
    | gdn qkv 10240x2560 | 4869 | 3917 | 3947 | 3387 |
    | gdn z 6144x2560 | 3001 | 2397 | 2401 | 2042 |
    | gdn out 2560x6144 | 2698 | 2288 | 2203 | 1925 |
    | attn q 12288x2560 | 5743 | 4680 | 4970 | 4059 |
    | attn k, v 512x2560 | 318 | 285 | 216 | 184 |
    | indexer 640x2560 | 410 | 335 | 278 | 239 |

    At 512 rows the two arms tie (qkv 651 / 628); at 128 rows and below the decode pass loses (qkv 187 / 329).
  - Ruled out: a threadgroup sharing one decode across 4 to 8 row blocks through threadgroup memory, bytes equal. Every
    variant, single- or double-buffered, lost to the decoded path, and on K = 6144 it lost to the sorted GEMM too.
- Linears that read the same rows can share one launch (`linearShared`, `projectRowsSegmented`): their trellises stacked
  along the output, `suh` one row per linear, `svh` concatenated, up to four, every boundary a multiple of 128 so a
  threadgroup never straddles two. A threadgroup shifts `suh` to its linear's row (`SB1..SB3`), and the output is
  segment-major: each linear's `[rows, width]` contiguous. Its k split follows the stacked width, so a row's sum order
  may differ from the linear's own launch; each holds its own f32-truth bar (`linears sharing their input`).
- The plain, RoPE and RMS/KV-ring split-K finishes read four consecutive f32 columns per lane. The first two H128
  butterfly stages run in registers and the next five exchange lanes. The ring finish keeps those four values for
  the RMS sum of squares, so each SIMD group shares only its norm subtotal.
- **A stacked launch can leave its first linear rms-normed** (`linearSharedNormed`, `project_rows.launchRowsNormed`,
  kernel `sushi_exl3_rows_finish_rms`): one threadgroup a row finishes the row and norms its first segment as MLX's
  `rms_norm` does, sum for sum, so the finish and the norm are one dispatch. Bytes equal the launch, its finish and
  `mlx_fast_rms_norm` in bf16 and in f32, on MLX's stream, the engine's and the SIMD arm (`a stacked launch whose
  first linear leaves rms-normed`). It serves a one-bank launch with a finish whose row is at most 4096 wide.
- **A launch can take f32 rows and give f32 rows through bf16** (`project_rows.Mode.thru_bf16`, `trunk.matmulThruBf16`;
  kernels `sushi_exl3_rows_thru`, `_rows_nax_thru`, `_rows_finish_thru`): each input element is rounded to bf16 where the
  prepare reads it, and each output is stored f32 as its bf16 rounding (OutT bf16 into f32 rows). Bytes equal casting
  the rows to bf16, the bf16 launch and casting its rows back, with no cast dispatch (`a launch through bf16 ...`).
  Past the rows arm the call is those casts around the GEMM. With a norm (`trunk.matmulThruBf16Normed`,
  `sushi_exl3_rows_finish_rms_thru`) the finish rounds each output to bf16, widens it and norms the row in f32 over the
  weight widened as stored: MLX's f32 `rms_norm` after the through launch (`... whose rows leave rms-normed ...`).
  Hy4-Flash's trunk takes both ([hy4-flash-arch](hy4-flash-arch.md#decode-on-cooler)).
- **A kernel's 0-d input arrives as a scalar, not a pointer**: an `eps[0]` read of a shape-`[]` array fails the Metal
  compile ("subscripted value is not an array"). A constant a kernel indexes is a one-element array.
- **MLX's compiled `rms_norm` fuses its multiply-add** (`acc += x * x` is one `fma`). A kernel that repeats it writes
  `fma`; with a separate multiply the sum is an ulp off, which an f32 output shows and a bf16 output rounds away. A
  byte test of a norm needs its f32 arm.
- **A launch can read the launch before it as partials** (`linearPair`, `launchRowsParts`, `launchRowsFrom`, kernels
  `sushi_exl3_rows_pend` and `_rows_nax_pend`): where it reads its input it sums that launch's k-split partials,
  applies the output H128 and svh and rounds, as `rows_finish` does, so the finish dispatch (and the transpose of a
  grouped bank) is gone at equal bytes (`a pair whose second launch sums the first's partials`). The finish then runs
  again in every threadgroup of the reader: it pays at one row only ([perf-baselines](perf-baselines.md#decode-fusions)).
  On M5 Max and Ultra, the one-row K5 scalar reader for 2048 or 4096 inputs and 5120 outputs prepares the eight
  input partials once per four output tile pairs. Its K split and the order of the four K phases stay fixed.
- **A one-bank launch through bf16 can leave its partials to another kernel** (`linearParts`, `trunk.matmulThruBf16Parts`):
  `[rows * nsplit, out]` f32, for a reader that finishes them in `rows_finish_thru`'s order; null where the launch folds
  its finish. Hy4-Flash's route launch finishes its latent down this way.
- **A launch's finish can do the small step after it.** `linearExpanded` (and `linearPair` with an expand; kernel
  `sushi_exl3_rows_finish_expand`) leaves a one-bank launch's rows as `hc` streams,
  `fma(post[i], y, sum over j of fma(comb[j][i], x[j], acc))`, `y` rounded to the dtype first: the hyper-connection
  expand of a block's last projection, at no dispatch (`a launch whose finish expands its rows into streams`, against
  a host oracle, bf16 and f32). `linearGroupedRows` (`sushi_exl3_rows_finish_row_major`) leaves a bank launch as
  `[rows, G * out]`, the transposed copy without the copy. Each is its own kernel: the plain finish's text is unchanged.
- The rows kernel takes a bank `[G, in/16, out/16, n]` with `x` `[G * rows, in]` (the grouped `wo_a`): groups ride
  grid z (`GROUPS`), each shifting its own `x`, trellis, `suh`, `svh` and output. `x` is f16, bf16 or f32 (the load is
  `float(x[..])`, the output f16).
- A kernel that reads `exl3_decode2` must pass its stored f32 sum through `exl3_out` (the 2^12 fold of the tabled
  codebooks). MCG folds nothing, so no MCG test can see a missing one: a new reader gets a std1/spec1/pair1 case at its
  first test.
<a id="verify-rows16"></a>
- **A spec verify of 9 to 16 rows stays on the NAX rows arm** (`project_rows.Mode.wide`, passed by Flash-Next's single-stream
  verify forward; `rowsMax`): the kernel's 16-row MMA tile took rows 0-7 and zeros, and now feeds rows 8-15 from the staged
  input, so each row keeps its one-row decode tick's bytes. Before, a 9-row verify (an 8-draft prompt lookup) took the
  sorted GEMM, one launch per projection and another sum order. Prefill chunks of 9 to 16 rows keep the GEMM. Tests: `at 9
  to 16 rows every row equals the one-row launch`, `a 9- to 16-row spec verify keeps each row's decode tick bytes`.
  DeepSeek's lm_head (5120 x 129280) keeps the SIMD arm in exact mode, whose launch holds 8 rows: `projectRows` sends
  its 9 to 16 rows in two halves, each row still its one-row launch (`at the lm_head's shape a wide exact verify ...`).
  Meter: [qwen4-perf](qwen4-perf.md#verify-rows9).
- A row's bytes are the same at widths 2 to 8 (NAX); the one-row SIMD kernel and the GEMM differ from them in sum order
  only. All three hold the f32-truth bar 1.5e-3 past the output dtype's own rounding of the truth, added in quadrature
  (worst kernel error measured 4.1e-4: spec1 n64/n96, pair1 n32, mcg, G 1/2/8, rows 1 to 70, f16/bf16/f32; the test
  now holds each codebook and dtype on its served arm).
- Both arms store bf16 and f32 rows as such: an f16 store capped an output at 65504 and cost a cast dispatch per
  linear. Two f16 stores remain: the prepared input (`H128(suh * x) / sqrt(128)`; real trunk suh is 0.005 to 0.4) and,
  on the GEMM arm only (prefill), the inner products before the output H128 + svh (shared with the expert prefill
  kernels; real trunk svh is 0.1 to 5, so an output saturates there only past about 6500 to 3e5). The multi-row
  kernel sums in f32 to the end. No real-magnitude capture of the trunk activations exists yet.
- The SIMD arm (no NAX) decodes each k-tile into registers once and loops the rows over it in groups of at most four
  (a longer row loop compiles 2-3x slower); from two rows a threadgroup spans two output tile pairs. Its bytes were the
  pre-split kernel's at every width when proven, and a row equals the one-row launch bit for bit. Timings: [perf-baselines](perf-baselines.md#simd-rows).
- DeepSeek shapes at 2 to 8 rows (a launch-geometry sweep, chained, on a loaded box so +-50% noise): the NAX policy is within noise of the best geometry at every shape and width; the SIMD kernel wins only some
  two-row cells, by less than the noise. The policy stands.

<a id="nax-rows-walk"></a>
- **The NAX rows walk reads two k-tiles' fragments ahead of their MMAs, on 32-bit funnels** (`RowsGeom.unr` 2 at kph 1,
  `r32` on every NAX launch; `rows_wfrag` takes `nax_win2`'s two 32-bit funnels where a quad's codewords fit them, n62 to
  n102 but n64, else `nax_wfrag_k`). The MMAs run in the one-tile walk's order into the same accumulator, so every byte was the
  old walk's when proven; the multi-row truth tests now run the served geometries and readers at every rate.
  At n96 (`RowsGeom.sw`) a lane loads the four words its 112 bits span once (`wm`, `w0`..`w2`; only the first group wraps)
  and cuts its four windows from them with 64-bit funnels, where two `nax_win2` calls loaded six words: the windows ending
  at `end` and `end + 32` share one shift, those ending at `end - 16` and `end + 48` the next.
  - Cooler’s dynamic NAX kernel writes non-folded, single-K-partition partials as aligned `float4` vectors in
    128-column tiles. Only folding or a local K reduction reuses the preparation buffer and needs the post-MMA barrier.
  - A one-row trunk launch is bound by the fragment reads and their decode, not the MMA or DRAM: on Flash-Next's qkv+z
    an MMA-free kernel kept ~95% of the time, while the same bytes read as coalesced words with no decode ran at the
    streaming floor. The served launch reads at 60-77% of that floor; affine-8 `quantized_matmul` streams at about it.
  - Quiet A/B (`sushi-ubench run shared.exl3_trunk_launches --rungs rows=1,4 --rounds 11`, GPU lock, QUIET, fans max,
    die 50 C, AC, `taskpolicy -a`, arms interleaved; c1f263d3, its `exact` then also taking the 32-bit reader at n64), old
    walk -> new, 1 and 4 rows: K6 GDN out and attention o -7 to -8%, q+k+v -3%, qkv+z -2%, indexer -10 to -14%, lm_head
    -1 to -2%. Unrolling gives most of it; the 32-bit reader adds 1-2% at n96 and lost 1-2% at n64, which keeps
    `nax_wfrag`. K4 (unroll alone): q+k+v -12%, indexer -30%, shared gate+up -8%, down -13 to -30%, GDN out +3 to +6%.
    DeepSeek's kph-1 linears ran -4 to -9% at 2 to 8 rows in a contended check, its tuned linears and head within noise.
  - Quiet A/B of the shared-word reader (`--rungs rows=1,k=6,4 --rounds 11 --arms exact,own`, same settings, d42fd4fb;
    `own` is the unroll-2 32-bit walk with each window loading its own words), us a call, own -> served: K6 qkv+z
    61.6 -> 52.6 (-15%), GDN out 29.5 -> 26.9 (-9%), q+k+v 58.9 -> 52.0 (-12%), o 20.7 -> 17.8 (-14%), lm_head 941 -> 832
    (-12%); K4 within +-2% (n64 keeps `nax_wfrag`). A K6 token at one row (36 GDN, 12 attention, the head) is 0.65 ms
    shorter; the big launches now read at 90-98% of the streaming floor, lm_head at 98%. The 32-bit versus 64-bit funnel
    was a contended interleaved call (64-bit -4 to -16% across the five big launches).
  - Ruled out (bytes unchanged, contended interleaved A/Bs at the exploration commit 33fe7c71): a threadgroup spanning every k split of a 128-wide block that folds the finish
    in split order (one dispatch, 10-60% slower: the same simdgroups in 5x fewer threadgroups; two splits per simdgroup
    2-5x); threadgroup-major `[OT/8][IT][8][n]` or pair-major addressing (within -3..+6%); four k-tiles ahead (+10-25%);
    staging 4 or 8 k-tiles' words through threadgroup memory by coalesced 16-byte loads (K4 +10-20% at one row, K6 +-5%).
  - Ruled out on the shared-word reader (bytes unchanged, interleaved): the weight scale left out of the MMA operand and
    applied once to the f32 sum (within 0.5%); `extract_bits` for the codeword (+3%); one `packed_uint3` load for the three
    adjacent words (0 to +7%); a pointer-increment k loop (-1 to -2% alone, nothing on top). The K6 decode is bound by
    the load and funnel instructions per lane, not by the hash multiply.
- **Flash-Next's trellis trunk against the affine-8 trunk** (`shared.exl3_trunk_launches --rungs rows=1 --rounds 11`, quiet
  as above, 0417ad5b; us a call, median; affine 8 is one `quantized_matmul` per part at the pack's group, the trellis one
  stacked launch; old -> new walk):

  | launch, 1 row | affine 8 | K4 old / new | K6 old / new | K6 floor |
  |---|---|---|---|---|
  | GDN qkv+z 16384x2560 | 79.9 | 44.9 / 46.1 | 72.0 / 73.3 | 55.2 |
  | GDN out 2560x6144 | 27.0 | 15.6 / 17.2 | 28.7 / 26.0 | 17.9 |
  | attention q+k+v 13312x2560 | 67.4 | 41.7 / 37.7 | 62.0 / 60.8 | 45.5 |
  | attention o 2560x6144 | 31.8 | 19.2 / 20.7 | 32.3 / 29.8 | 21.4 |
  | indexer 640x2560 | 2.9 | 3.5 / 2.7 | 4.0 / 3.5 | |
  | shared gate+up 1280x2560 | 5.2 | 4.4 / 4.6 | 7.1 / 7.2 | 2.1 |
  | shared down 2560x640 | 2.9 | 3.0 / 2.4 | 3.8 / 3.2 | |
  | lm_head 248320x2560 (K6) | 1116 | | 956 / 943 | 817 |

  A token at one row (36 GDN, 12 attention, 48 shared experts, the head): affine 8 6.6 ms, K4 4.3, K6 6.3 -> 6.15. Each
  call has a per-rung link floor subtracted, which moves the small launches by a few us between runs (a run four minutes
  earlier put every arm's sum 0.8 ms lower); the differences between arms hold. K4 wins every launch but the indexer
  and shared down (tied); K6 wins the large launches and the head, and loses the shared expert (1.1-1.4x) and the indexer
  (1.3x): latency-bound launches that pay a second dispatch, the k-split finish, that affine 8 does not. The contended
  runs of this work had put K6 and the head behind affine 8: a contended number is a smoke.
- **DeepSeek trunk by width** (`SUSHI_DSV41_TRUNK_UBENCH=1 MLX_MAX_OPS_PER_BUFFER=16`, exl3 test binary at `d810c50c`; now `sushi-ubench run shared.exl3_trunk_rows`, M5 Max, GPU
  lock, QUIET, fans max, die under 50 °C, `taskpolicy -a`, best of 7 rounds of 96 calls chained over distinct banks): us a call,
  finish included, the served arm (SIMD at 1 row, NAX from 2) and the NAX arm at 1 row, against the same bytes streamed by
  16-byte loads. Without the buffer cap the host's encode time reads as kernel time.

  | shape (MB) | floor | R1 SIMD | R1 NAX | R2 | R4 | R8 |
  |---|---|---|---|---|---|---|
  | `wq_b` (21.0) | 36.6 | 43.8 | 45.4 | 47.9 | 53.1 | 61.3 |
  | `wo_a` (16.8) | 29.8 | 38.2 | 45.5 | 46.8 | 49.9 | 55.3 |
  | `wo_b` (21.0) | 36.5 | 46.1 | 49.1 | 50.2 | 53.0 | 58.2 |
  | `wq_a`+`wkv` (4.6) | 9.2 | 16.7 | 19.4 | 20.0 | 22 | 23.3 |
  | `idx_wq_b` (2.6) | 5.9 | 10.9 | 11.3 | 11.9 | 12.7 | 14.3 |
  | head n96 (496) | 838 | | | 1001 | | 1137 |

  A layer's four trunk calls sum to 145 / 165 / 178 / 198 us at R1 (SIMD) / R2 / R4 / R8, so the trunk over 40 layers is 5.8 /
  6.6 / 7.1 / 7.9 ms: the SIMD-to-NAX switch costs 0.8 ms of the R1-to-R2 step, not the whole step (the routed experts grow
  faster). `wq_a`+`wkv` is host-bound in a chain and reads ±3 us.
- **What bounds the NAX rows kernel.** At 2 rows `wq_b` with decode, MMA and prepare ablated (loads only) takes 46.9 us against 47.9
  for the whole kernel: decode and MMA hide behind the loads, whatever the load width (8+4 bytes, 8, 16) or batch depth. The
  gap to the floor is launch, the partial stores and the finish dispatch. From 2 to 8 rows `wq_b` grows 13 us: finish 7, partial
  stores 5.5, prepare 1.5. The k split is fixed by the output bytes (the finish sums the partials in split order), so the
  levers below keep it.
  - Ruled out, bit-identical, no gain: weight loads issued 2/4/8 tiles ahead (0 / +15-45% / +30-100% worse), 8- and 16-simdgroup
    threadgroups (±1%), float4 partial stores (0), one coalesced word load plus `simd_shuffle` for the fragment words
    (+8 us), the finish folded into the launch (the last threadgroup of an output block sums its partials in split order,
    arrival counters in a persistent buffer: 0 of 9e7 values differ, `wq_b` -1.1 / -2.6 us at 2 / 8 rows, `wo_b` ±1,
    `wq_a`+`wkv` +2.4 us at 8 rows with 40 splits).
- **Share prep across 256 output columns on one-row NAX trunk shards.** TP2/TP4 `wq_b` and split-input `wo_b`
  use eight simdgroups on their measured K5 shapes. They stage at most 512 halves and keep the original K splits
  and FP32 partials. On M5 Max (TP4 dimensions, `taskpolicy -a`, GPU lock, 16 ABBA blocks), the generated TP4
  kernels save 2.89 µs for `wq_b` and 3.30 µs for `wo_b` per dispatch, with 16 out of 16 paired blocks faster
  in each case. On M5 Ultra (`taskpolicy -a`, GPU lock, 16 ABBA blocks), the TP4 `wq_b` arm lost 0.740 µs in
  all 16 blocks, so it keeps four simdgroups; TP4 `wo_b` saves 0.071 µs, and the TP2 `wq_b` and `wo_b` shapes
  save 0.148 µs and 0.799 µs per dispatch. All partial bytes matched over 12 seeded banks per shape. A separate
  prep dispatch lost on all four TP4 trunk shapes, and folding the original K splits into one threadgroup kept
  the bytes and lost time.
- **k sliced across the simdgroups of a threadgroup (sum order changes).** The NAX rows kernel takes `kph` slices of
  four simdgroups each: slice j walks the k-tiles with `(tk - tk0) % kph == j`, the slices sum in threadgroup memory in
  slice order, and `nsplit` 1 folds the finish into the launch (one dispatch, no partials). A row's bytes still do not
  depend on the row count: the geometry reads the shape alone (`NAX_TUNED`: wq_a+wkv k4 s5, wq_b k4 s1, wo_a k4 s8,
  wo_b k2 s4, head k1 s2; other shapes keep one slice and the split policy). Test: a row has the same bytes at widths 2
  to 8 under kph 1/2/3/4/8 (kph 3 convicted a slice assignment read from the row-dependent chunk). On the widest
  desktop class (M5 Ultra) a K5 bank takes its own split (`ultra_k5`: wq_b k2 s1, wo_a k4 s2, wo_b k2 s8), which sums
  in another order: an owner-approved output change ([perf-baselines](perf-baselines.md#m5u-stq27)).
  Sweep (`SUSHI_DSV41_TRUNK_UBENCH`, 642d8ba6, `MLX_MAX_OPS_PER_BUFFER=16`, GPU lock, QUIET, fans max, `kph` 1/2/4/8 x
  every divisor `nsplit`, 7-12 rounds, same session as the "before"): the spread inside a shape is
  2 to 3 us at the top, so only the shapes below move.

  | us a call, R2 / R4 / R8 | before | after | floor |
  |---|---|---|---|
  | `wq_a`+`wkv` | 20.1 / 21.2 / 23.5 | 17.3 / 19.0 / 20.3 | 9.2 |
  | `wq_b` | 48.5 / 53.6 / 61.8 | 48.1 / 49.9 / 54.0 | 35-37 |
  | `wo_a` | 47.5 / 50.8 / 55.8 | 41.5 / 44.6 / 49.8 | 29.8 |
  | `wo_b` | 50.8 / 54.2 / 59.5 | 48.1 / 51.2 / 57.0 | 36.5 |
  | `idx_wq_b` (not tuned: 8 layers, best arm -0.7 us) | 11.9 / 12.6 / 14.2 | 11.9 / 12.7 / 14.1 | 5.9 |
  | head n96 | 1040 / 1112 / 1204 | 1011 / 1030 / 1089 | 853 |

  A layer's four calls: 167 / 180 / 201 us before, 155 / 165 / 181 after (40 layers: -0.5 / -0.6 / -0.8 ms). The rest of the
  gap to the floor is the load pattern (1 KB runs at a 256 KB stride), not the sum. `idx_wq_b` stacked with `wq_b` would
  save a launch in 8 of 40 layers, about 0.06 ms a token: not taken. The NAX arm at one row is no faster than the SIMD
  arm (wq_b 47.7 vs 43.8 us), so one row stays SIMD.

<a id="dsv41-stq"></a>
## DeepSeek-V4.1 STQ pack: shapes, arms, status

`dsv41-stq-d4` (plan `d4-four-2.5`): routed experts PAIR1 (`pair1-w16-v1`, window 16) at K1.5/1.625/2/2.5 = n24/26/32/40,
four groups per layer (five where one expert's down sits below its gate/up: layer 23 has gate/up n32, down n26), streamed;
trunk SPEC1 (`spec1-w15`) n64, head n96, DSpark stage experts PAIR1 n32 resident, embedding affine 4/64.

The one-row 640- and 512-wide FFN shards schedule all shared gate/up and down groups first. A 16-block interleaved M5 Max microbenchmark found median gate/up time reductions of 9.22% and 17.57% at those widths and down reductions of 3.53% and 4.06%, with all ten mixed-rate banks matching byte for byte.

| tensor (per layer) | codec, n | in -> out | 1 row | verify 2-8 | prefill |
|---|---|---|---|---|---|
| routed gate, up / down | PAIR1 n24, n26, n32, n40 (+ mixed class) | 5120 -> 2304 / 2304 -> 5120, 384 experts, top-6 | grouped pair GEMV, fused-mid down, reduce (`moeDecodeClamped`) | same chain, up to 16 rows | per-group NAX GEMM (`moePrefillClamped`, <= 512 experts) |
| shared expert w1, w3 / w2 | SPEC1 n64 | 5120 -> 2304 / 2304 -> 5120 | one-expert fused chain (`moeClamped`, 5 launches), or inside the routed chain's launches ([below](#dsv41-shared-fused)) | same | w1, w3, SwiGLU ops, w2 (rows kernel to 8, GEMM past) |
| `wq_a`, `wkv`, compressor `wkv`/`wgate` | SPEC1 n64 | 5120 -> 1280 / 512 / 512 / 512 | rows kernel | rows kernel | sorted GEMM |
| `wq_b` | SPEC1 n64 | 1280 -> 32768 | rows kernel | rows kernel | sorted GEMM |
| `wo_a` (8 groups) | SPEC1 n64 | 4096 -> 1024 each | rows kernel, grouped | same | sorted GEMM, grouped |
| `wo_b` | SPEC1 n64 | 8192 -> 5120 | rows kernel | rows kernel | sorted GEMM |
| indexer `wq_b`, `wk` | SPEC1 n64 | 1280 -> 4096, 512 -> 128 | rows kernel | rows kernel | sorted GEMM |
| head | SPEC1 n96 | 5120 -> 129280 | rows kernel (one dispatch: wide output) | rows kernel | sorted GEMM |
| DSpark stage experts | PAIR1 n32, resident, 128 experts | as routed, top-3 | one group, same chain | rows 5 (the block) | n/a |

**Rows prepare once per slot** (`rate_groups.preparedOn`: 1 to 16 rows at 5120/2304, bytes equal to the self-preparing
chain's). A pair threadgroup re-derived its K span of x (the Hadamard) and a down threadgroup the whole SwiGLU mid and
its Hadamard, 72 and 160 times a slot; the chain now runs `pairPrepare` and a mid kernel (`midMixed`, the clamp in it)
once per slot and the pair and down GEMVs read them through the same rate-class switch. Chain per layer, interleaved
in one process (`sushi-ubench run dsv41.experts`, commit 301fb175, QUIET, lock): rows 2/3/4/5/6/16 =
285/413/544/672/798/2286 us self-preparing, 241/348/456/561/665/1878 prepared (0.82-0.85x) on layers 2, 5 and 23 and
the DSpark stage bank; about 5 ms off a 6-row verify. Live, interleaved per sweep cycle in one boot (idle box, 180 s fans-max idle, ~1250 rounds), the verify ms are 2 to 7 ms lower at rows 2..8 (1k context: 2-row 53 -> 50, 4-row 75 -> 72, 6-row 103 -> 97; 16k inside noise). A repeated expert costs the same as a new one (the `shared` mode of
the ubench, every row picks the same six: 273/395/515/734/1065 us at rows 2..6, level with distinct experts), so the slot
is bound by its own prepare and FMA path and a grouped-by-expert kernel can only save the weight-decode share (about 1.6 us
of ~26 us a pick), as MiMo's two-member grouping found (4-7%). The one-row chain prepares once too (serial decode, layer 23 bank, interleaved in one process: 153 us self-preparing, 130 us prepared; `pairPrepare` 4, pair 76, mid 4, down 44, reduce 2), which took 23 us off each of 40 layers of a serial token.

**Verify rows decode each distinct expert once** (`groupFor` in `rate_groups.zig`; prepared chain, 2 to 16 rows, up to 512
slots): the pair and down kernels of the chain are the expert-grouped ones (see "Verify rows share an expert's weight reads" above),
rewritten per rate class like the one-slot kernels. The slots of one expert share a slot id and so a rate class; the
threadgroup that leads them reads and decodes each weight once and feeds every member in the one-slot order, as a pair
(bucket 2, two output tiles per threadgroup): an expert picked by three rows is led twice. Buckets 4 and 8 halve the
tiles per threadgroup and measured live (real pack, DSpark sweep, median verify ms, grouped / per-slot) 5 / 7 / 14%
slower at 5 / 6 / 8 rows, level at 2 to 4, so they are built and byte-tested but not served.
Decoding each distinct expert once for all its members (upstream mlx-serve's affine shape) cannot keep the byte bar:
a member's per-lane sums live across the threadgroup's whole k span (8 KiB a member), so caching the decoded span
(~320 KiB at DeepSeek's shapes) overflows threadgroup memory; a two-tile register arm of up to four members was level
at 2 to 3 rows and 8-24% slower at 4 to 8 (M5 Max, `shared.exl3_grouped_decode`, c5e46626), so it is not kept.
Tested bit-exact against the one-slot chain (`group_force = 0`) at 2, 9 and 16 rows, random, all-rows-equal, disjoint
and core-plus-private routes, PAIR1, four rate groups with a mixed gate/up/down class, on the served bucket.
The saving is the weight
decode and trellis read of the repeats, bounded by the unit measurement above (decode is about 1.6 us of a ~26 us pick).

Every row has a kernel; nothing falls to a generic reader (`every K1.5 to K2 rate decodes exactly on every reader at the window ends, and the sorted GEMM
takes the fast arms` covers n26). The
indexer's `weights_proj` (32 x 5120) stays FP8 off the 128 grid.

Parity at the pack's geometry: `dsv41 geometry` (5120/2304 PAIR1 n24/26/32/40 and the mixed class, rows 1, 5, 16, 33;
the shared expert chain at 5120/2304 and the tiny pack's 256/128, bytes equal across widths 1 to 16) and, with
`DSV41_RT_PACK=<pack>`, `dsv41 real` (every trunk linear of converted layers 0 and 2 on their own bytes, two experts of
every rate group of layer 2): all against a dense f64 product of the host tile decode, bar 2e-3 / 5e-3.

Timing, beside the running conversion (best of 40 four-step dependent chains per cell, link floor removed, no GPU lock;
ratios and orderings are usable, absolute microseconds are not; commit and settings in
[perf-baselines](perf-baselines.md#dsv41-stq)): `sushi-ubench run shared.exl3_trunk_rows` (trunk linears over distinct banks: the
served arm, NAX at every width, the indexed GEMV, mxfp8, affine-4 and a streaming floor; `--rungs shape=`, `--steps`,
`--rounds`); and `sushi-ubench run dsv41.experts` (the grouped chain at the plan's layers 2, 5, 23 and the stage).

<a id="dsv41-shared-fused"></a>
**The shared expert rides the routed chain's launches** (`rate_groups.moeDecodeClampedSharedFused`, 1 to 16 rows, the
prepared chain at 5120/2304). The shared expert is a SPEC1 n64 one-expert chain of five launches (lane prepare, one-row
or lane pair, mid, one-row or lane down, finish); the routed chain over PAIR1 groups is five more. Each of the first four
routed launches (`pairPrepare`, pair GEMV, mid, down GEMV) now carries the matching shared kernel's threadgroups after
its own (`fuse.zig`: A's and B's threadgroups laid end to end on one grid; B's inputs, outputs, template ints and codec
helpers renamed `s_`, `S_`, `sx_exl3_`, so SPEC1's decoder lives beside PAIR1's), and the finish reduce takes one more
simdgroup per threadgroup for the shared down finish and adds its bf16 result, rounded as the shared chain's own reduce
rounded it. Every part runs its own statements and its own K split, so the output is the bytes of the shared chain folded
into `moeDecodeClamped`'s reduce.
On the native one-row 5120×1152, top-6 PAIR1 gate/up path, the default grid places a shared threadgroup before each of the first pairs of routed threadgroups. The remaining routed groups retain their original order.
At width 1152 the shared down projection also runs first. In the six-expert reduction, four SIMD groups each finish 32 columns of the H128 block, preserving the routed summation order. On the M5 Max the dependent down/reduce pair saved a median 1.181 µs per layer (2.77%, 15 of 16 interleaved blocks), with all 18 reduction dtype variants matching byte for byte over 72 configurations.
- **Proof** (`exl3 rate groups: the shared expert riding ...`): bytes equal to `moeClamped` plus the folded reduce at 1
  to 16 rows (512/256 over four rate groups with a mixed class), a DSpark stage's one group at top-3, and the real
  5120/2304 geometry at 1, 2, 4 and 6 rows, with either part's threadgroups first, and five launches per layer.
- **The reduce writes the new stream** (`moeDecodeClampedSharedFusedExpand`, DeepSeek's route-spec queue): the finish reduce takes the
  stream `x [rows, 4, hidden]`, `post` and `comb` and stores `hcExpand`'s result (the sum rounded to the stream dtype, operands truncated to 10
  mantissa bits, uncontracted) instead of the sum, so the bf16 cast and the expand kernel are gone. Proof: `exl3 rate groups: the shared expert
  riding ...` compares the stream with a host expand of the unfused sum; ubench in [dsv41-arch](dsv41-arch.md).
- **A route-spec settle recomputes only the picks that missed** (`moeDecodeClampedSharedRedo`, `Kept`): the queued chain's
  down planes (`[rows * topk, hidden]` f16) and the shared expert's are kept (`moeDecodeClampedSharedFusedKeep`, handles on
  the chain's own outputs, no launch or copy on the common path). The bad picks run as rows of their own, one pick a row
  (a gather of the row's `x`, then `pairPrepare`, the pair GEMV, mid and down, ungrouped: the chain's kernels at a smaller
  grid, each pick's plane being a function of its expert and its row's input only, which `groupFor`'s byte-exactness
  against the one-slot chain already pins), and `sushi_exl3_down_reduce_fused_shared_redo` (the plain reduce's source with
  the plane's row source switched by `redo[slot]`) sums the kept and new planes in the plain reduce's order. A queue that
  folds the stream (`...FusedExpand`) keeps the same planes; the settle returns the sum as before. Proof: `exl3 rate
  groups: a settle recomputing only the picks that missed ...` (1 and 16 rows; one, two, three and every pick
  stale; mixed rate groups at 512/256 and the real 5120/2304; with and without the folded queue), `dsv41 stq: a settle that
  recomputes only the picks off the map ...` (through the stream hook, forced off the cache map). Ubench
  `dsv41.settle_redo` (layer 2 and 23 plans, `c8543034`, ReleaseFast, GPU lock, QUIET, `taskpolicy -a`, AC, fans max, die 49 C,
  median of 9 interleaved rounds of 16 dependent steps, us a settle; layer 2, layer 23 within 3%): the whole chain 152 / 286 /
  547 at 1 / 2 / 4 rows, only the missed picks 40 / 60 / 75 with 1 / 2 / 3 bad picks at 1 row (39 to 42 for one bad pick at
  any of 1, 2, 4 rows; 0.26x of the whole chain at 1 row, 0.08x at 4); the queued chain keeping its planes against not
  keeping them 1.00x at every rung (same kernels, handles only). Five launches either way; the redo's gather is an MLX op.
- **Launches**: 10 a layer become 5, so 200 fewer per serial token (40 layers) and per verify round, and 15 fewer on a
  drafting round (three DSpark stage layers). A launch costs ~1.76 us of gap; the saving is larger because the shared
  chain's tails fill with routed work.
- **Chain per layer** (`sushi-ubench run shared.shared_expert_fold --rungs model=dsv41` times the routed-first order; this table, base `2db0e8d5`, ReleaseFast, GPU lock, QUIET,
  `taskpolicy -a`, fans auto, M5 Max, median of 21 interleaved rounds of 16 dependent steps, layer 2 plan, us):

  | rows | shared separate | fused (routed first) | fused (shared first) | routed only | fused / separate |
  |---|---|---|---|---|---|
  | 1 | 174.2 | 153.5 | 155.4 | 130.1 | 0.881 |
  | 2 | 326.5 | 288.2 | 283.8 | 240.8 | 0.869 |
  | 3 | 443.9 | 418.7 | 413.9 | 348.6 | 0.932 |
  | 4 | 581.0 | 543.2 | 534.7 | 451.1 | 0.920 |
  | 6 | 834.9 | 794.7 | 799.5 | 660.9 | 0.952 |
  | 8 | 1096.8 | 1045.6 | 1036.1 | 871.0 | 0.945 |

  Layer 23's five-group plan gives the same ratios (rows 1: 180.7 / 159.7; rows 6: 857.5 / 808.8). The shared chain alone
  is 42 us at one row and the fused launches take 20 of them back; the rest is the ALU-bound SPEC1 decode, which a launch
  cannot hide behind the ALU-bound PAIR1 decode. Which part's threadgroups lead moves the chain by 1% and is not a lever.
- **Live** (661d485e, DeepSeek STQ-1.75bpw, budget 108, 512 tokens on a 14k-char code prompt, AC, fans max, one A then
  one B, GPU lock): `--no-mtp` 46.5 -> 47.4 tok/s, DSpark 50.2 -> 52.4, both arms byte-identical.
- **Where it applies**: the route-spec queue (`Experts.Spec.queue`, serial decode and every verify round) and the DSpark
  stage layers pass the shared expert to `stqRouted` as a layer (`SharedOp.layer`), so a pack that does not fit (not
  SPEC1 n64 lane shapes, a hidden width off the prepared geometry) builds it as before. A settle that rebuilds a layer
  builds the shared expert then from the kept input. The waiting schedule and the host-fed apply keep it as a chain of its
  own, queued behind the picks so the GPU runs it while the host fills misses.

<a id="dsv41-shared-prefill"></a>
**The shared expert rides the routed prefill launches** (`rate_groups.moePrefillClampedSharedFused`, rows past the decode
width, bf16 `x`, SPEC1 n64 shared bank). Three launches carry its threadgroups after the routed ones: the token pair prepare
(w1 and w3 inputs), the SwiGLU middle and the finish. The middle is one kernel for what the forward builds as two finishes,
f32 op chain and a down prepare: the routed `MID_SOURCE` with the shared linears' bf16 rounding of gate and up, and one more
bf16 rounding of the SwiGLU before the down prepare. The finish (`PREFILL_REDUCE_PLANES_SOURCE`, one more simdgroup per
threadgroup) stores the f32 sum of the routed bf16 sum and the shared bf16 down result, the add the forward made after
both, and zeroes sentinel slots (`eid >= svh_shape[0]`) before the barrier so masked picks never read `meta`/`svh` OOB
or propagate `NaN * 0` from untouched planes. The grid split
rides an input array (`fuse.sourceRuntime`), so a chunk of another width reuses the compiled kernel. The shared expert's
three GEMMs stay launches of their own, on the trunk's window table; riding the routed GEMM launches is not built: what
the fold leaves of the shared stage is those GEMMs (2.2 to 2.6 ms of a 2048-row layer against the routed chain alone).
- **Proof** (`exl3 rate groups: the shared expert riding the prefill launches ...`): bytes equal to `moePrefillClampedSharedSeparate`
  (the forward's two-step sum: `moePrefillClamped`, `sharedPrefillSeparate`, f32 add) at 17 and 600 rows (512/256,
  four groups with a mixed class, x scaled to engage and to stay under the clamp) and at 17 and 2048 rows on the
  release geometry (5120/2304, 384 experts in five groups, SPEC1 n64 shared). A deliberately wrong arm (the SwiGLU rounding
  left out of one lane) fails both tests.
- **Served path** (proven at 0e709341, then the test went): the tiny STQ pack's two wide chunks (20 rows, then the rest)
  ran with `Model.shared_fold` off and on; the fold was taken on the second arm only, and the logits and the captured
  state were byte-equal; the wrong-arm SwiGLU failed it.
- **Per layer** (`sushi-ubench run dsv41.shared_prefill`, 73aac2a9, ReleaseFast, GPU lock, QUIET, `taskpolicy -a`, AC, fans
  auto, die 49 C at start, median of 7 interleaved rounds of 16 steps, synthetic uniform top-6 routes, us; the L5 and L23
  2048-row rungs ran at 80+ C):

  | layout, rows | shared separate | fused | routed only | fused / separate |
  |---|---|---|---|---|
  | L2, 17 | 3051 | 2830 | 2754 | 0.928 |
  | L2, 128 | 9732 | 9662 | 9505 | 0.993 |
  | L2, 512 | 12905 | 12627 | 11987 | 0.978 |
  | L2, 2048 | 26539 | 25129 | 22621 | 0.947 |
  | L5, 2048 | 30143 | 28779 | 25392 | 0.955 |
  | L23, 2048 | 30468 | 29300 | 25926 | 0.962 |

  The fold takes 1.2 to 1.4 ms off a 2048-row layer and 0.07 to 0.28 ms off the narrower ones; the other rungs follow the same order.
- **Live** (resident 32K stage profile, `--drop-expert 128 --ssd-budget-gb 94`, `SUSHI_DSV41_PREFILL_PROFILE=1`, AC, fans max,
  die 49 C at boot, GPU lock, one A then one B, A = e7a7571c, B = 73aac2a9's engine, a 32768-token code prompt, one cold
  prefill each): the 2048-row chunk at position 28672 takes 1369.0 ms on A (shared 81.8 + routed 466.7) and 1326.3 ms on B
  (the shared stage is folded into routed, 515.2: 548.5 -> 515.2), prefill 1460.3 -> 1494.1 tok/s (+2.3%), same first token.
- **Planes read in place** (no combine copy of the gate, up and down planes; bytes equal the combine path at 17 to 2500
  rows, five groups with a mixed class at 5120/2304 up to 2048 rows): `sushi-ubench run dsv41.shared_prefill`, a7242135 + this change
  (combine arm = the same kernels fed the combined plane in every slot), ReleaseFast, GPU lock, QUIET, `taskpolicy -a`, AC,
  die 49 C at start (87 C at the end), median of 9 interleaved rounds of 16 steps, us:

  | layout, rows | combined | in place | in place / combined |
  |---|---|---|---|
  | L2, 2048 | 25279 | 24481 | 0.968 |
  | L2, 4096 | 44398 | 42535 | 0.958 |
  | L5, 2048 | 26323 | 25350 | 0.963 |
  | L5, 4096 | 52961 | 51372 | 0.970 |
  | L23, 2048 | 26556 | 25360 | 0.955 |
  | L23, 4096 | 54743 | 52793 | 0.964 |

  0.8 to 1.2 ms off a 2048-row layer; at 512 rows 0.7 to 1.5% (an earlier 7-round run). Not built: the clamped SwiGLU in the gate/up
  GEMM's epilogue. It would save the f16 gate and up planes' write and read (about 0.45 ms a 2048-row layer, 1.5% of a chunk) but needs two
  trellis accumulators and a 128-wide Hadamard on one NAX tile, against "the kernel is register/occupancy bound" above.
  Live (`tests/bench.sh --rungs 4k,8k,16k,32k`, STQ 1.75bpw pair-major pack, default budget, debug log, fans max, GPU lock,
  `taskpolicy -a`; one boot each, A a7242135, B d989d9ea, about 90 min apart): code prefill windows 8k-32k 1377-1420 -> 1443-1493
  tok/s, median 2048-row chunk 1483 -> 1407 ms, of which ~40 ms is a shorter SSD fill in B (run-to-run), not this change.

**The trunk GEMM is not a prefill lever (DeepSeek, 512 rows).** Flash-Next's 4096-row chunks take the decoded path
([dense linears](#dense-linears)); DeepSeek's linears do not bill it and keep the sorted GEMM. At 512 rows the sorted trellis GEMM matches MLX's mxfp8 GEMM and comes
within ~15% of affine-4. Times in µs, trellis GEMM / mxfp8 / affine-4, interleaved:
- `wq_b`: 837 / 828 / 730.
- `wo_b`: 870 / 968 / 869.
- `wo_a`: 785 / 766 / 681.
- shared `w1`: 297 / 346 / 300.

A decode-once dense arm (the layer's weights decoded once into f16, then an MLX matmul) is slower at 512 rows
(`wq_b` 1005, `wo_b` 1182) and only draws level at 2048. It was not landed. **A decode-once dense GEMM does not
give the trellis GEMM's bytes** (the dense twin of `decodeDense` at `ea8941a7`, SPEC1 n64 random banks on the
trunk shapes, 2048 bf16 rows, GPU lock, `taskpolicy -a`): with the weight stored bf16, 43% of the output elements
differ (relRms 2.6e-3 between the arms); stored f16, 17% (1.6e-3). Against an f32 CPU product of the same decoded
weight (8 rows a bank) the trellis GEMM sits at 1.7e-3, the dense arm at 2.3e-3 (bf16) and 1.7e-3 (f16): the arms are
equally close to the truth in f16 and the bytes still move, so it is an output-changing variant for the KLD gate.
mxfp8 trunk linears (source-FP8 packs, no shipped pack) are not byte-safe either: `dequantize` to bf16 plus a dense GEMM
equals `quantized_matmul` at 2048 rows on every trunk shape, but at 1024 and 1300 rows `wq_a` and `wkv` (K 5120) differ in
0.02% of the elements, so a row threshold would have to be shape-keyed. mlx-serve PR 1019's "lossless" covers the weight
values only. Not landed. The trunk is ~10% of a chunk; the routed
experts are about half ([dsv41-arch](dsv41-arch.md#ced)).

## Parity bars

- **Quality bar**: KLD vs the bf16 teacher (`sushi kld capture|compare`), never bytes against the affine pack.
  The EXL3 kernel arms are not byte-identical to any composite (they round once). MTP: EXL3 packs take the chip's
  generic depth row ([engine-mtp](engine-mtp.md#round-cost-table)).
- **A GEMM/GEMV parity bar is relative to the SUMMANDS, never the result** (`Exl3GemmParity`): a trellis dot product
  cancels orders below sum|w·x|, so a result-magnitude floor is seed-locked. Element ceiling = one f16 store + an
  f32 accumulation `in_dim` deep; whole-tensor RMS no worse than 3x mlx's own f16 matmul over the decoded weights
  (`measureInnerGemmParity`). A parity case sweeps `PARITY_SEEDS`, never one chosen seed.
- **Test every arm at REAL magnitudes against a TRUE f32 oracle** with a finiteness assert (outlier residual
  channels, products in the 1e4..1e5 range). A host oracle that mirrors the kernel's own f16 stores cannot see a
  saturation. When a pack "mostly works", capture per-layer max|x|, max|gate*up|, max|down inner| on a real prompt
  first.
- **Score the Metal arms on a real pack's own bytes** (real suh vectors span four decades), not only synthetic
  trellises. The w12 fixture (`exl3_k2p5_mcg_w12_linear.safetensors`) certifies the window convention against the
  converter's own decode.
- A "systematically wrong but not garbage" pack whose reference decoders agree points at live-path numerics OR at
  the pack's own weights along real activations (a converter-side defect; converter details live in the private
  repo), not the bit layout.
