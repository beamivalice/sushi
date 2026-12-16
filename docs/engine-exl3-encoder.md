# EXL3 encoder core

The numerical core and the writers in `src/encoder/` powering the standalone zero-MLX `bento` binary. The commands, the pack it writes, calibration and resume are
[encoder](encoder.md); the format the engine reads is [pack-format](pack-format.md). The module imports `sushi_exl3` for the
codebooks and decoders and the zero-MLX host root (`bento_host.zig` / `tests_encoder_host.zig`) for Sushi Cooler Metal ops, the tokenizer, the KLD loader and the MoE tap (zero `libmlxc` / `libmlx` / `libc++`).

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [engine-exl3-experts](engine-exl3-experts.md).

## Search

One 16x16 tile at a time. `encode.zig` is the CPU oracle: a two-pass tail-biting Viterbi. A free pass over the tile rolled by
half picks the closing register, a second pass pinned to it writes the path. It follows the Metal kernel's arithmetic
(float32 squared error, float16 path costs, one-byte backpointers) because that is the reference the fixtures come from.
`metal_search.zig` is the Metal kernel; a test proves it picks the same codes as the oracle at every admitted rate and
window, and another that every packed tile decodes to the values the search scored. When the carried state (window minus
the smallest fresh-bit count) is 13 bits, as at w15 from K2 to K2.875, and every phase's predecessor costs fit in
registers, a tile runs 1024 threads over one
cost row in threadgroup memory (read the predecessors, barrier, write) and reads each codeword's value from a decode table
the hash itself fills, a packed word's edges as half4 loads; other plans keep two cost rows and hash. Every edge scores
the same candidates in the same order either way, so the codes do not change. Rates are the
even halfword counts the loader admits (`n` 24..128, K1.5 to K8), SPEC1 windows 12..16 and PAIR1 at n24..64 with W16, W18 (n44..64), or `16+18` (W18 from n48). A bad rate, window, codebook,
or packed length is a named error.

A launch starts at 1024 threads per threadgroup and never assumes a pipeline accepts them: MLX refuses a launch above the
compiled kernel's own limit (384 to 832 on an M2 Pro) and names it, so `gpu_factor` and `metal_search` read the limit from
that refusal and relaunch at the largest count they support below it. The factor's output does not depend on the count; the
search drops the 1024-thread plans (single-cost, and K1.5 w15 paired) for the 256-thread plan, which picks the same codes.

<a id="pair1-search"></a>
### PAIR1 pair search

PAIR1 reads only the window ending at each pair's odd weight. So the search steps once per pair (`pair_search.zig`),
and its state is that 16-bit window.
- A pair step takes the two weights' fresh bits: floor((j+1)n/8) - floor(jn/8), 3 at K1.5 and 8 at K4.
- Each step scores 2^16 (state, candidate) edges with both weights' errors, `fma(d1, d1, fma(d0, d0, prev))`. Path costs
  are float16, the lowest candidate wins a tie, and the pin is chosen as in the scalar search over A/2 pairs.
- The edge count equals a w15 scalar search's (128 x 2^16 = 256 x 2^15), but each edge costs more.
- `expandScalar` turns the 128 pair codewords into the 256 scalar windows (even = the previous pair's window shifted by
  weight 2j's bits), so the scalar packer and the engine's tile decode are unchanged.

What is proven:
- The host search writes another implementation's pair codewords and decoded weights byte for byte at all 21 rates and
  at both 64 and 32 pairs (fixtures `pair1_search_pin{64,32}.bin`, dumped by `tests/dump_pair1_search_fixtures.py`).
- The Metal kernel (`pair_kernel.zig`, one source per rate) packs the host search's bytes at every rate and both pins.
- A tensor quantizes to the CPU quantizer's bytes.
- A tiny PAIR1 pack decodes through the engine's MoE to the host decoder's weights.

The two-pass kernel:
- Holds both cost rows in threadgroup memory.
- Stores every step's half costs to device scratch and re-scores the traced state's candidates on traceback, instead of
  keeping backpointers.
- Hashes each candidate's pair (the wide-state low rates `n = 24..30`, 1 tile per threadgroup) or
  reads a 256 KiB half2 decode table in device memory built on the host from `format.decodePair` (shared across 2–4 tiles per threadgroup).

The per-rate plan (`tiles`, `threads`, `table_rows` in `pair_kernel.planFor`) does not change the codes; `pair_kernel.isValidPlan` checks admissibility. Time or override plans with `sushi-ubench run enc.pair1` (interleaved against an alternate plan via `--opt plan=<tiles>,<threads>,<table_rows>` and SPEC1 w15, with byte-identity verification):

| n | plan (`tiles`, `threads`, `table_rows`) | note |
|---|---|---|
| 24–30 | 1 tile, 1024 threads, hash (`0`) | keeps `best[8]` in registers (`n=30` at 512 threads doubled to `best[16]` and hit a 4.4× spill cliff on M5 Max, #814/#817) |
| 32–38 | 2 tiles, 256 threads, table (`256`) | `threads >= 256` unlocks `uint4` table loads (`vw = 4`) and halves `best[64]` → `best[32]` vs the old `n=36, 38` (128t) slot |
| 40–46 | 4 tiles, 256 threads, table (`256`) | `vw = 4` across 4 tiles |
| 48–64 | 4 tiles, 128 threads, table (`256`) | includes `n=64` (previously fell into `else` at 2 tiles) |

Hashing every edge bounds K1.5 to K1.875 (`n = 24..30`): the exact fma order leaves nothing to factor out of an edge.

FP-WAVA records non-closing tiles and their pins in a lane-wide list. Dense chunks append global tile IDs.
Sphere chunks use local IDs and finish recovery before resetting the list. In the same command buffer,
`pair1_prep_fb_indirect` limits the dispatch to the available scratch and `pair1_fb128` recovers that prefix.
The host submits any remaining records in bounded batches. A failed wait or recovery permanently fails that search.
Set `SUSHI_ENCODER_PAIR1_INDIRECT_FB=0` for host recovery or `SUSHI_ENCODER_PAIR1_LANES=1` for a single WAVA lane.

With `SUSHI_ENCODER_PAIR1_FP16=1`, W16 n24 can store four-bit parents (BP4) on 1024-thread groups. Values 0–7
identify predecessors. Value 8 sends a dead traceback hop to pinned recovery. W18 retains
wide traceback and FP32 scoring. Dense WAVA needs the final endpoint but can omit its device row. Pinned recovery
already knows the endpoint, so row 126 is its last forward row. Re-centering fences device writes before replacing
the preceding row, and traceback waits for the last stored row.

## Quantizer

`quantize.zig` turns a public weight `[in, out]` and its input Hessian into the packed tiles, `suh` and `svh`. `in` and `out`
are multiples of 128. Block-RMS scales, optional output scales, sign vectors and the 128-point Hadamard give the inner matrix.
The Hessian is rotated into that basis, damped by `0.025 * mean(diag)` and factored as a 16-row block LDL (a blocked Cholesky in Zig whose trailing update is
tiled two rows by four columns, each element keeping its own lane order, so tiling does not move a bit; `--factor-precision 32`
runs it on the GPU in float32, see [encoder](encoder.md#float32-factor)). The float64 host kernels (the factor, the
target's solves, GPTQ's inverse) join each product to its sum with `@mulAdd`: Zig never fuses `acc += x * y` by itself.
Reverse LDLQ feeds each 16-row group's error back through that factor. One global scale per tensor is a golden-section
search over the codebook's bracket, folded into `suh` (`inner *= g`, `suh /= g`). The batched search scores the initial
pair and seven refinements. Its eighth bracket update needs only the midpoint and still advances the preceding bank.
`metal_search.zig` runs the same pipeline
with the tile searches on the GPU: `prepareBatch` is the host half (no MLX call, any thread), `finishBatch` the GPU half,
and `Search.submit`/`collect` let the host work while a launch runs. The feedback of a finished 128-row chunk is blocked
over rows and columns with each element summed in row order, one `@mulAdd` per term as in the CPU quantizer's
loops, so it equals the row-at-a-time loop bit for bit.

Sign vectors are splitmix64 streams seeded by the tensor name, which includes the expert index; `signs(seed, name, len)` is
byte-identical for the same arguments.

## Shard writer

`shard.writeLayer` writes one layer's nine tensors (`trellis`, `suh`, `svh` for gate, up and down) to
`layer-{L}.safetensors`, or `mtp-{L}.safetensors` for the MTP head's bank. `prefix` is `language_model.model` or
`language_model.mtp`. Lengths must match `E`, `in`, `out` and `n`. The file goes to a temp name and is published with `link`,
so a second write is `ShardExists` and a crash leaves no truncated shard. The stamp is `format`, `k`, `codebook`, `window`
plus the caller's provenance pairs.

## Sources and trunk

`source.zig` identifies the architecture and reads BF16, FP8 e4m3 with 128x128 block scales and MXFP4 into f32, streaming one
tensor or one expert at a time, each pinned against the source's own dequant by a fixture. `quantizeAffineBf16` is MLX's
affine quantizer through `mlx_quantize`, pinned bit for bit. `pack.zig` writes the Qwen trunk, the n-gram table, the config
and index.

## Fixtures

`src/encoder/fixtures/` holds five small safetensors files and two PAIR1 binary fixtures (seven files total). `exl3_encode_pinpass` holds twelve tiles and, for SPEC1 configs, the codes a Metal search with a shortened pin pass chose (`tests/dump_encoder_pinpass_fixture.py`). `exl3_encode_tensor` is one 256x128 weight, one SPD Hessian
and the regularized scales, global scale and packed codes at five points. `exl3_encode_sources` holds a BF16, an FP8-block
and an MXFP4 tensor with their reference dequant. `gptq_affine8.safetensors` holds the reference affine-8 GPTQ rounding fixture tested in `gptq.zig`. `dsv41_expert` is one DeepSeek-V4.1 expert in the release's own layout with its
numpy dequant (`tests/dump_dsv41_expert_fixture.py`). The two binary fixtures `pair1_search_pin32.bin` and `pair1_search_pin64.bin` (`pair_search.zig`, [above](#pair1-search)) pin PAIR1 search codewords and decoded weights at all 21 rates (`tests/dump_pair1_search_fixtures.py`). The other dumpers stay outside this repo.
