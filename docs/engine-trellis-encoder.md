# Trellis / STQ encoder core

The numerical core, Metal search kernels, and shard writers in `src/bento/` powering the standalone zero-MLX `bento`
binary. CLI commands, calibration, tuning, and resume are in [encoder](encoder.md); the on-disk contract is
[pack-format](pack-format.md).

`sushi_encoder` (`src/bento/root.zig`) imports `sushi_trellis` for codebooks and decoders, leaf `sushi_mxfp8`
(`src/bento/codecs/mxfp8.zig`, tested by `test-host-mxfp8`), `sushi_device`, and the zero-MLX host root
(`src/bento_host.zig` / `src/tests_encoder_host.zig`) for direct Metal (`src/bento/core/metal_ctx.zig` over
`src/metal.zig`), pure-Zig SIMD affine quantization (`src/bento/codecs/affine.zig`), Cooler Metal ops, tokenizer, KLD
loader, and MoE tap — linking zero `libmlxc`, zero `libmlx`, and zero `libc++`.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [engine-trellis-experts](engine-trellis-experts.md),
[encoder](encoder.md), [pack-format](pack-format.md).

## 5-layer DAG (`scripts/bento_dag.py --bento-dag`)

`src/bento/` is a strict acyclic 5-layer domain hierarchy (68 `.zig` files, 0 cycles, 0 upward or cross-arch edges):

| Layer | Path | Allowed internal imports | Contents |
|---|---|---|---|
| Layer 0 | `src/bento/core/` | `core` | `metal_ctx`, `safetensors`, `safetensors_dir`, `shard`, `pack`, `source`, `calib`, `fisher`, `pool`, `stages`, `convert_threads`, `trunk_from`, `test_expect` |
| Layer 1 | `src/bento/codecs/` | `core`, `codecs` | `encode_common`, `encode`, `pair_search`, `pair_kernel`, `spec1_kernel`, `metal_search`, `metal_ops`, `quantize`, `gpu_factor`, `target`, `affine`, `gptq`, `stq_tensor`, `fast_dense`, leaf `mxfp8` (`sushi_mxfp8`) |
| Layer 2 | `src/bento/pipeline/` | `core`, `codecs`, `pipeline` | `convert`, `hessians`, `rate_plan`, `cooler_ops`, `stq_driver` |
| Layer 3 | `src/bento/arch/` | `core`, `codecs`, `pipeline`, same arch family | `qwen4*`, `dsv41*`, `mistral5_*` (zero cross-arch edges) |
| Parallel | `src/bento/tune/` | `core`, `tune` | `tune_*.zig` (`tune_nax_test.zig` split out to keep `tune_nax -> tune_ops` acyclic); compiled as standalone `bento_tune.o` via `src/bento/tune_unit.zig` (`sushi_bento_tune_run` C-ABI seam) |
| Top-level | `src/bento/` | all | `root.zig`, `cli.zig`, `ubench.zig`, `tune_unit.zig` (`tune_unit.zig` transitive closure stays within `core/` + `tune/`) |

## Trellis search (`codecs/encode.zig`, `codecs/encode_common.zig`, `codecs/metal_search.zig`, `codecs/spec1_kernel.zig`)

One 16×16 tile at a time. `codecs/encode.zig` is the CPU oracle (sharing tile packing and vectorized argmin with
`codecs/pair_search.zig` via leaf `codecs/encode_common.zig`): two-pass tail-biting Viterbi (a free pass over `pin_pass`
positions on each side of the wrap selects the closing register; a second pass pinned to it emits the path). It mirrors
the Metal kernel's arithmetic (f32 squared error, f16 path costs) and matches the Metal search
code-for-code at every admitted rate and window; every packed tile decodes to the exact values the search scored.

- SPEC1 (`spec1-w15` and `spec1-w16`) supports even `n = 24..128` at windows `12..16`. For PAIR1, standalone
  [tensor quantization](usage-stq.md#pair1-tables) defaults to `pair1-v2` at even `n = 16..80`. Model packs
  default to `pair1-w16-v1` at even `n = 24..64`. Explicit `pair1-w18-v3` supports even `n = 32..80`.
- **Threadgroup sizing:** `spec1_kernel.planFor` starts from `cap_in = 1024` threads/TG and clamps against the compiled
  Metal pipeline's `max_threads` (`MTLComputePipelineState.maxTotalThreadsPerThreadgroup` in `metal_ctx.zig`), dropping
  1024-thread single-cost plans to 256-thread plans on narrower GPUs while producing identical codes. When the carried
  state is 13 bits (e.g. w15 at `K2..K2.875`) and predecessor costs fit in registers, a tile runs 1024 threads over one
  TG cost row using a hash-filled decode table (`half4` loads); other plans use two cost rows.

<a id="pair1-search"></a>
### PAIR1 pair search (`codecs/pair_search.zig`, `codecs/pair_kernel.zig`)

PAIR1 decodes weights `2j` and `2j+1` from the window ending at weight `2j+1`, so the search steps once per pair (128
steps per tile) with a 16-bit (or 18-bit) window state:
- Each pair step takes `floor((j + 1) * n / 8) - floor(j * n / 8)` fresh bits (2 at K1, 10 at K5) and scores `2^W`
  `(state, candidate)` edges via `fma(d1, d1, fma(d0, d0, prev))` with f16 path costs (lowest candidate breaks ties).
- `expandScalar` expands the 128 pair codewords into 256 scalar windows so the scalar packer and engine decoders stay
  unchanged.
- For v1, host search matches reference fixtures byte-for-byte across all 21 rates at pins 64 and 32
  (`pair1_search_pin{64,32}.bin`, dumped by `tests/dump_pair1_search_fixtures.py`); `pair_kernel.zig` matches host
  bytes at every rate and pin; quantized tensors match the CPU quantizer; tiny PAIR1 packs decode through the engine to
  host decoder weights.

The host stores the winning branch in a `u16` because K5 has 1,024 choices. The predecessor is `cw >> kc` even
when consecutive steps add more bits than the window holds. W18 v3 and the v2 rows at `n = 16..24` and `48..80` use the two-pass
Metal search with f32 scoring by default. For these rows, the CPU and GPU bound search targets to ±11 and
map NaN to zero. With decoded weights below four in magnitude, the worst path costs at most
`256 × (11 + 4)² = 57,600` before rounding. This keeps a spike from saturating every f16 path.
Reported reconstruction error still uses the original input.

### Dense W18 search

Bento builds one 1 MiB lookup table per W18 rate, table version and scoring mode on first use. Each of the
262,144 entries holds the pair of half weights used for scoring. Four or eight tiles share each load.
The search still evaluates every candidate in f32 and saves the same f16 path costs for traceback.
This applies to explicit v3 and to v2 when it uses the dense W18 search. Batches below 48 full
threadgroups keep the one-tile hash kernel. It also handles devices with too few lanes for the group.

| `n` | Tiles | Threads | Cost rows |
|---|---:|---:|---|
| 32 to 46 | 4 | 1,024 | Read and write traceback scratch directly |
| 48 to 54 | 4 | 512 | One row per tile in threadgroup memory |
| 56 to 62 | 8 | 512 | One row per tile in threadgroup memory |
| 64 to 80 | 8 | 256 | Two rows per tile in threadgroup memory |

At K2, a single tile has 16,384 states. Even one row takes 32 KiB. Using the existing traceback
buffer lets four tiles share a lookup. A device memory barrier makes the previous step visible before
the next step reads it. For a single row in threadgroup memory, a barrier protects the reads before
any lane overwrites a cost. The tile stride and padding follow the same plan through packing.

### Optional W18 shortcuts

For `pair1-w18-v3` at K2 through K5 and mixed-window `pair1-v2` at K3 through K5, Bento keeps
the two-pass result unless you enable a shortcut. Both shortcuts can change the packed weights.
The decoder and file format stay the same. Legacy rows keep their existing settings.

* Set `SUSHI_ENCODER_PAIR1_WAVA=1` (32-pair default warm-up) or `8..64` for an explicit warm-up.
  The wrap-around Viterbi algorithm scores candidates in FP32, stores FP16 path costs and retries
  tiles that fail to close with a pinned pass. At `n = 48..80` (K3 through K5), W18 WAVA uses a
  cached ~2 MiB circular 2D-grid sphere kernel (1 tile/TG, all-TG state, per-rate radius
  `0.56..0.21`, every-step FP16 cost renormalization, and fast 128-step sphere scale probes)
  unless `SUSHI_ENCODER_PAIR1_SPHERE=0` or a custom plan override is set. At `n = 32..46` (and
  when sphere is off), dense W18 WAVA re-centers FP16 costs every 8 steps on the same lookup
  table and batch thresholds as two-pass search. With `0` or a nondefault pin length, Bento skips WAVA.
* Set `SUSHI_ENCODER_PAIR1_BEAM` to 16, 32, 64 or 128 to keep a limited set of paths. Beam
  takes precedence over WAVA. `SUSHI_ENCODER_PAIR1_BEAM_COLD` overrides the width through K2.5.
  At K3 and above, widths 16 and 32 share the dense lookup table. W18 keeps all 18 bits of each
  codeword in a 32-bit traceback entry. Narrow beams can raise error
  substantially. At high rates a wide beam can take longer than two passes.

Both paths use the selected codebook and scoring mode. `SUSHI_ENCODER_PAIR1_FP16` only affects W16.

### W16 search

Below `n = 24`, a single row of 16,384 half costs fills 32 KiB of threadgroup memory. A barrier ensures every
thread has read its predecessors before overwriting the row.

At the other rates the two-pass Metal kernel holds both cost rows in TG memory, stores per-step f16 costs to device scratch (re-scoring on
traceback instead of keeping backpointers), and either hashes each candidate or reads a 256 KiB `half2` decode table in
device memory (`pair_kernel.planFor`, verified by `isValidPlan`, timed/overridden via `sushi-ubench run enc.pair1` with
`--opt plan=<tiles>,<threads>,<table_rows>`):

| `n` | `planFor` (`tiles`, `threads`, `table_rows`) | Notes |
|---|---|---|
| `24..30` | `1, 1024, 0` (hash) | Keeps `best[8]` in registers (`n = 30` at 512t spilled `best[16]` 4.4× slower) |
| `32..38` | `2, 256, 256` (table) | `threads >= 256` enables `uint4` table loads (`vw = 4`) |
| `40..46` | `4, 256, 256` (table) | `vw = 4` across 4 tiles |
| `48..64` | `4, 128, 0` (hash) | Hash directly without table reads |

**FP-WAVA, sphere pruning, indirect fallback, and BP4:**
- FP-WAVA defaults to a 32-pair warm-up (`defaultPairWavaWarm = 32`) on both W16 and W18, re-centering dense
  FP16 costs every 8 steps (`((step + roll) & 7) == 0`). On W16 `n = 48..64` (`K = 3.0..4.0`), Polar 24×24
  sphere pruning runs 4 tiles/TG with zero TG barriers and every-step cost renormalization (`n = 48..62`
  pull-SOA with `M = 8/10/14` for `k = 6/7/8`; `n = 64` scatter with `K = 2048`), plus matching 128-step
  fast scale probes. Non-closing tiles and their pins are recorded in a lane-wide list (global IDs for dense
  chunks, local IDs for sphere chunks). In the same command buffer, `pair1_prep_fb_indirect` caps dispatch to
  available scratch and `pair1_fb128` recovers that prefix; the host drains any overflow in bounded batches.
  A failed wait or recovery fails the search permanently. Env overrides: `SUSHI_ENCODER_PAIR1_INDIRECT_FB=0`
  (host recovery), `SUSHI_ENCODER_PAIR1_LANES=1` (single WAVA lane).
- With `SUSHI_ENCODER_PAIR1_FP16=1`, W16 `n24` can store 4-bit parents (BP4) on 1024-thread groups (`0..7` =
  predecessor, `8` = dead hop routed to pinned recovery). W18 keeps wide traceback and FP32 scoring. Re-centering fences
  device writes before replacing the preceding row, and traceback waits on the last stored row.

## Quantizer and GPU factor (`codecs/quantize.zig`, `codecs/gpu_factor.zig`)

`codecs/quantize.zig` maps a public weight `[in, out]` (both 128-multiples) and its input Hessian to packed tiles, `suh`, and
`svh`:
- Block-RMS input scales, optional output scales (e.g. Fisher), SplitMix64 sign vectors (`signs(seed, name, len)`,
  deterministic by tensor name including expert index), and the 128-point Hadamard transform produce the inner matrix.
- The Hessian is rotated into the Hadamard basis in f64, symmetrized and damped by `0.025 * mean(diag)` in f64, and
  factored via a 16-row block LDL in f64 (`cblas_dtrsm` on macOS, portable `invertLowerBlock` fallback) with a
  `cond_sqrt = max(diag(B)) / min(diag(B)) <= 1e7` retry guard that doubles `sigma_reg` on ill-conditioning before
  narrowing strictly block-lower `L` to f32 (`SUSHI_BENTO_GSCALE_V2=0` restores legacy f32 damping and unguarded
  retries). Each 16×16 diagonal Cholesky block `B_b` (`n * 16` f32) is retained for post-LDLQ `svh` refit. Host f64
  loops join products with `@mulAdd`. `--factor-precision 32` runs the block-LDL on direct Metal in f32
  (`gpu_factor.zig`: 3 fixed `MTLMathModeSafe` pipelines `ldl_full`, `ldl_panel`, `ldl_syrk` exporting `B_b` with
  `cond_sqrt <= 1e7` host check, retry, and f64 fallback).
- Reverse LDLQ feeds each 16-row group's quantization error back through the factor (`prepareBatch` on CPU threads,
  `finishBatch` on GPU, `Search.submit`/`collect` overlapping CPU prep with GPU search; blocked 128-row feedback
  matches row-at-a-time `@mulAdd` bit-for-bit).
- Each tensor samples distinct wrapped diagonal tiles, then the highest and lowest RMS tiles remaining
  (up to `min(128, max(8, diag_len * 3 / 16))` per side). Opposite flat-index tie breaks keep both sets disjoint.
  The ten coarse scales from 0.1 to 1.9 use every third sample. Five fine scales at offsets up to ±0.15
  (step 0.075, floor 0.01) use all samples. A fitted parabolic vertex gets a separate full-sample probe and
  must match or beat the discrete minimum. The scale folds into `suh` (`inner *= g`, `suh /= g`).
  `SUSHI_BENTO_GSCALE_V2=0` restores legacy golden section over [0.5, 1.5] and legacy factorization independently of refit.
- After LDLQ, `svh` refit accepts a signed FP16 scale within 0.25–4 times its initial value only when the
  computed weighted squared error does not increase. Zero scales stay zero. Identity encoding uses public
  weights directly. CPU and batched LDLQ use the **damped** rotated Hessian represented by the stored f32
  factors. Applying `B^T (I + L)^T` to both operands accounts for the metric, with the reconstruction corrected
  for the stored FP16 `suh`. For a diagonal shift λ in the rotated basis, the equivalent public Hessian is
  `H + λ diag(1 / suh²)` before factor rounding, assuming no dead-diagonal repair. `refitSvhWithH` is the
  explicit-H reference. Batch unpack reuses each product row after its final feedback read.
  `SUSHI_BENTO_SVH_REFIT=0` disables refit independently of scale search.

## Sources, affine/dense quantization, and writers

- **Sources (`core/source.zig`, `core/safetensors_dir.zig`):** identifies supported architectures (`Arch`: `qwen4_exp`,
  `deepseek_v41`, `mistral5`) and streams BF16, FP8 e4m3 (128×128
  block scales), and MXFP4 into f32 one tensor/expert at a time; `core/safetensors_dir.zig` provides indexed safetensors
  directory reads shared by Mistral 5 packing and tuning.
- **Affine, FAST6/8 & MXFP8 quantization (`codecs/affine.zig`, `codecs/gptq.zig`,
  `codecs/fast_dense.zig`, `codecs/mxfp8.zig`):** pure-Zig SIMD affine quantization/dequant (`bits ∈ {2,3,4,5,6,8}`,
  `group_size ∈ {32,64,128}`), bit-for-bit identical to MLX's CPU `mlx_quantize(..., "affine")` with zero MLX
  dependency, used by trunk RTN and GPTQ helpers.
  `codecs/fast_dense.zig` holds reusable FAST8 / FAST6-G1 quantization primitives; leaf `codecs/mxfp8.zig`
  (`sushi_mxfp8`, standalone `test-host-mxfp8`) shares BF16→FP8 E4M3/UE8M0 rounding between the Mistral 5 loader and
  packer.
- **Shard writers (`core/shard.zig`, `core/pack.zig`, `codecs/stq_tensor.zig`, `arch/*.zig`, `tune/tune_*.zig`):**
  `shard.writeLayer` writes a layer's 9 tensors (`trellis`/`suh`/`svh` for gate/up/down) to `layer-{L}.safetensors` or
  `mtp-{L}.safetensors` via temp file + `link` (refusing overwrite with `ShardExists`, leaving no truncated shards on
  crash). Architecture drivers (`arch/qwen4.zig`, `arch/qwen4_trunk_stq.zig`, `arch/dsv41.zig`,
  `arch/mistral5_lossless_pack.zig`, `arch/mistral5_stq_pack.zig`), generic tensor STQ
  (`codecs/stq_tensor.zig`), adapter folding (`arch/dsv41_loop_fold.zig`, `arch/qwen4_loop_fold.zig`,
  `arch/dsv41_dspark_fold.zig`), and E2E KL tuning (`tune/tune_*.zig`, linked as `bento_tune.o`) build on the same core.

## Fixtures (`src/bento/fixtures/`)

Seven committed fixtures pin the encoder core:
- `trellis_encode_pinpass.safetensors`: 12 tiles and SPEC1 shortened pin-pass codes (`tests/dump_encoder_pinpass_fixture.py`).
- `trellis_encode_tensor.safetensors`: 256×128 weight, SPD Hessian, regularized scales, global scale, and packed codes.
- `trellis_encode_sources.safetensors`: BF16, FP8-block, and MXFP4 tensors with reference dequants.
- `gptq_affine8.safetensors`: reference affine-8 GPTQ rounding fixture (`gptq.zig`).
- `dsv41_expert.safetensors`: one DeepSeek-V4.1 expert with numpy dequant (`tests/dump_dsv41_expert_fixture.py`).
- `pair1_search_pin32.bin`, `pair1_search_pin64.bin`: PAIR1 pair codewords and decoded weights across all 21 rates at
  pins 32 and 64 (`tests/dump_pair1_search_fixtures.py`).
