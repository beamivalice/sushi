# EXL3 / STQ encoder core

The numerical core, Metal search kernels, and shard writers in `src/encoder/` powering the standalone zero-MLX `bento`
binary. CLI commands, calibration, tuning, and resume are in [encoder](encoder.md); the on-disk contract is
[pack-format](pack-format.md).

`sushi_encoder` imports `sushi_exl3` for codebooks and decoders and the zero-MLX host root (`src/bento_host.zig` /
`src/tests_encoder_host.zig`) for direct Metal (`src/encoder/metal_ctx.zig` over `src/metal.zig`), pure-Zig SIMD
affine quantization (`src/encoder/affine.zig`), Cooler Metal ops, tokenizer, KLD loader, and MoE tap — linking zero
`libmlxc`, zero `libmlx`, and zero `libc++`.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [engine-exl3-experts](engine-exl3-experts.md),
[encoder](encoder.md), [pack-format](pack-format.md).

## Trellis search (`encode.zig`, `metal_search.zig`, `spec1_kernel.zig`)

One 16×16 tile at a time. `encode.zig` is the CPU oracle: two-pass tail-biting Viterbi (a free pass over `pin_pass`
positions on each side of the wrap selects the closing register; a second pass pinned to it emits the path). It mirrors
the Metal kernel's arithmetic (f32 squared error, f16 path costs, 1-byte backpointers) and matches the Metal search
code-for-code at every admitted rate and window; every packed tile decodes to the exact values the search scored.

- **Admitted search rates and windows:** even `n` in `24..128` (`K1.5..K8` in 0.125-bit steps); SPEC1 (`spec1-w15` /
  `spec1-w16`) at windows `12..16`; PAIR1 (`pair1-w16-v1`) at `n = 24..64` (`K1.5..K4`) with window `16`, `18`
  (`n = 44..64`), or `16+18` (`W16` for `n < 48`, `W18` for `n = 48..64`). Invalid rates, windows, codebooks, or
  lengths fail with named errors (`encode.Error`).
- **Threadgroup sizing:** `spec1_kernel.planFor` starts from `cap_in = 1024` threads/TG and clamps against the compiled
  Metal pipeline's `max_threads` (`MTLComputePipelineState.maxTotalThreadsPerThreadgroup` in `metal_ctx.zig`), dropping
  1024-thread single-cost plans to 256-thread plans on narrower GPUs while producing identical codes. When the carried
  state is 13 bits (e.g. w15 at `K2..K2.875`) and predecessor costs fit in registers, a tile runs 1024 threads over one
  TG cost row using a hash-filled decode table (`half4` loads); other plans use two cost rows.

<a id="pair1-search"></a>
### PAIR1 pair search (`pair_search.zig`, `pair_kernel.zig`)

PAIR1 decodes weights `2j` and `2j+1` from the window ending at weight `2j+1`, so the search steps once per pair (128
steps per tile) with a 16-bit (or 18-bit) window state:
- Each pair step takes `floor((j + 1) * n / 8) - floor(j * n / 8)` fresh bits (3 at K1.5, 8 at K4) and scores `2^W`
  `(state, candidate)` edges via `fma(d1, d1, fma(d0, d0, prev))` with f16 path costs (lowest candidate breaks ties).
- `expandScalar` expands the 128 pair codewords into 256 scalar windows so the scalar packer and engine decoders stay
  unchanged.
- **Proof:** host search matches reference fixtures byte-for-byte across all 21 rates at pins 64 and 32
  (`pair1_search_pin{64,32}.bin`, dumped by `tests/dump_pair1_search_fixtures.py`); `pair_kernel.zig` matches host
  bytes at every rate and pin; quantized tensors match the CPU quantizer; tiny PAIR1 packs decode through the engine to
  host decoder weights.

The two-pass Metal kernel holds both cost rows in TG memory, stores per-step f16 costs to device scratch (re-scoring on
traceback instead of keeping backpointers), and either hashes each candidate or reads a 256 KiB `half2` decode table in
device memory (`pair_kernel.planFor`, verified by `isValidPlan`, timed/overridden via `sushi-ubench run enc.pair1` with
`--opt plan=<tiles>,<threads>,<table_rows>`):

| `n` | `planFor` (`tiles`, `threads`, `table_rows`) | Notes |
|---|---|---|
| `24..30` | `1, 1024, 0` (hash) | Keeps `best[8]` in registers (`n = 30` at 512t spilled `best[16]` 4.4× slower) |
| `32..38` | `2, 256, 256` (table) | `threads >= 256` enables `uint4` table loads (`vw = 4`) |
| `40..46` | `4, 256, 256` (table) | `vw = 4` across 4 tiles |
| `48..64` | `4, 128, 0` (hash) | Hash directly without table reads |

**FP-WAVA, indirect fallback, and BP4:**
- FP-WAVA records non-closing tiles and their pins in a lane-wide list (global IDs for dense chunks, local IDs for
  sphere chunks). In the same command buffer, `pair1_prep_fb_indirect` caps dispatch to available scratch and
  `pair1_fb128` recovers that prefix; the host drains any overflow in bounded batches. A failed wait or recovery fails
  the search permanently. Env overrides: `SUSHI_ENCODER_PAIR1_INDIRECT_FB=0` (host recovery),
  `SUSHI_ENCODER_PAIR1_LANES=1` (single WAVA lane).
- With `SUSHI_ENCODER_PAIR1_FP16=1`, W16 `n24` can store 4-bit parents (BP4) on 1024-thread groups (`0..7` =
  predecessor, `8` = dead hop routed to pinned recovery). W18 keeps wide traceback and FP32 scoring. Re-centering fences
  device writes before replacing the preceding row, and traceback waits on the last stored row.

## Quantizer and GPU factor (`quantize.zig`, `gpu_factor.zig`)

`quantize.zig` maps a public weight `[in, out]` (both 128-multiples) and its input Hessian to packed tiles, `suh`, and
`svh`:
- Block-RMS input scales, optional output scales (e.g. Fisher), SplitMix64 sign vectors (`signs(seed, name, len)`,
  deterministic by tensor name including expert index), and the 128-point Hadamard transform produce the inner matrix.
- The Hessian is rotated into the Hadamard basis in f64, damped by `0.025 * mean(diag)`, and factored via a 16-row
  block LDL (blocked Cholesky in Zig; trailing update tiled 2×4 preserving exact lane order). Host f64 loops join
  products with `@mulAdd`. `--factor-precision 32` runs the block-LDL on direct Metal in f32 (`gpu_factor.zig`: 3 fixed
  `MTLMathModeSafe` pipelines `ldl_full`, `ldl_panel`, `ldl_syrk` with retry + f64 fallback).
- Reverse LDLQ feeds each 16-row group's quantization error back through the factor (`prepareBatch` on CPU threads,
  `finishBatch` on GPU, `Search.submit`/`collect` overlapping CPU prep with GPU search; blocked 128-row feedback
  matches row-at-a-time `@mulAdd` bit-for-bit).
- One global scale per tensor is found by batched golden-section search (initial pair + 7 refinements, folded into
  `suh`: `inner *= g`, `suh /= g`).

## Sources, affine quantization, and writers

- **Sources (`source.zig`):** identifies supported architectures (`Arch`: `qwen4_exp`, `mimo_v2`, `glm5_next`,
  `deepseek_v41`, `hy_v4_flash`, `step5_vl`, `mistral5`) and streams BF16, FP8 e4m3 (128×128 block scales), and MXFP4
  into f32 one tensor/expert at a time.
- **Affine quantization (`affine.zig`, `gptq.zig`, `vision_affine.zig`):** pure-Zig SIMD affine quantization/dequant
  (`bits ∈ {2,3,4,5,6,8}`, `group_size ∈ {32,64,128}`), bit-for-bit identical to MLX's CPU `mlx_quantize(..., "affine")`
  with zero MLX dependency. Used by trunk RTN, `bento vision` (Hy4-Flash / Step-5 affine-8 vision), and GPTQ helpers.
- **Shard writer (`shard.zig`, `pack.zig`, `stq_tensor.zig`, `mistral5_*`, `tune_*.zig`):** `shard.writeLayer` writes a
  layer's 9 tensors (`trellis`/`suh`/`svh` for gate/up/down) to `layer-{L}.safetensors` or `mtp-{L}.safetensors` via
  temp file + `link` (refusing overwrite with `ShardExists`, leaving no truncated shards on crash). Architecture
  drivers (`driver.zig`, `dsv41.zig`, `hy4.zig`, `step5.zig`, `trunk_stq.zig`, `mistral5_lossless_pack.zig`,
  `mistral5_stq_pack.zig`), generic tensor STQ (`stq_tensor.zig`), adapter folding (`dsv41_loop_fold.zig`,
  `qwen4_loop_fold.zig`, `dsv41_dspark_fold.zig`), and E2E KL tuning (`tune_*.zig`) build on the same core.

## Fixtures (`src/encoder/fixtures/`)

Seven committed fixtures pin the encoder core:
- `exl3_encode_pinpass.safetensors`: 12 tiles and SPEC1 shortened pin-pass codes (`tests/dump_encoder_pinpass_fixture.py`).
- `exl3_encode_tensor.safetensors`: 256×128 weight, SPD Hessian, regularized scales, global scale, and packed codes.
- `exl3_encode_sources.safetensors`: BF16, FP8-block, and MXFP4 tensors with reference dequants.
- `gptq_affine8.safetensors`: reference affine-8 GPTQ rounding fixture (`gptq.zig`).
- `dsv41_expert.safetensors`: one DeepSeek-V4.1 expert with numpy dequant (`tests/dump_dsv41_expert_fixture.py`).
- `pair1_search_pin32.bin`, `pair1_search_pin64.bin`: PAIR1 pair codewords and decoded weights across all 21 rates at
  pins 32 and 64 (`tests/dump_pair1_search_fixtures.py`).
