# Quantizing Any Tensor to STQ (`bento quant` / `verify` / `dequant`)

`bento` (standalone zero-MLX Zig+Metal converter shipped beside `sushi`) quantizes, verifies, and dequantizes arbitrary `.safetensors` files or sharded directories into **Sushi Trellis Quant (STQ)** format on Apple Silicon Metal — with zero model-architecture assumptions.

## Quickstart

```bash
# Quantize any .safetensors file (defaults: SPEC1 K=4.0, window 16, pair-major 16 KiB aligned)
bento quant --in weights.safetensors --out weights.stq.safetensors

# Quantize with PAIR1 at 2 bpw (lightest decode codec, window 16, pair-major default)
bento quant --in weights.safetensors --out weights.pair1.safetensors \
  --codebook pair1 --k 2

# Quantize a sharded model directory (rebuilds model.safetensors.index.json automatically)
bento quant --in model-bf16/ --out model-stq/ --codebook spec1 --k 4

# Measure per-tensor and weighted NMSE + compression ratio against the source
bento verify --in weights.safetensors --stq weights.stq.safetensors

# Reconstruct back to BF16 / F16 / F32 (un-pads and restores original shapes)
bento dequant --in weights.stq.safetensors --out recon.bf16.safetensors --dtype bf16
```

## DeepSeek-V4.1 expert scales

For a model pack with a layer-major capture, choose one [Fisher mode](encoder.md#fisher-and-target) on `bento pack`.
Omit the Fisher flags for the default scales. These options apply only to backbone experts and require separate output directories.

```bash
# Offline gate, up and down Fishers by source expert
bento pack --model model/ --capture calib/ --out pack-offline/ --fisher-dir fishers/

# Local gate and up Fishers from routed inputs
bento pack --model model/ --capture calib/ --out pack-local/ --fisher-swiglu

# Local gate and up with offline down, using a shared clamp
bento pack --model model/ --capture calib/ --out pack-combo/ \
  --fisher-swiglu --fisher-dir fishers/ --fisher-down-only --fisher-max-ratio 1.5
```

For an 8-bit affine embedding, add `--embed-bits 8` to any of these commands. The default is 4 bits. Both use groups of 64.

## Choosing a Codebook

| Codebook | Supported `K` (bpw, `0.125` steps) | Window | Best For |
|---|---|---|---|
| `spec1` *(default)* | `1.5` – `8.0` | `16` *(default)* or `15` | Highest accuracy across all rates (dense linears, embeddings, `lm_head`, general weights) |
| `pair1` | `1.5` – `4.0` | `16`, `18` (K2.75–4 only), or `16+18` | Fastest Metal decode (decodes 2 weights from 1 codeword; ideal for low-bit 1.5–4 bpw weights) |

Prefixes (`stq-spec1`, `stq-pair1`) are also accepted. Retired codebooks (`mcg`, `mul1`, `std1`, `exl3-*`) are refused by `bento` (existing packs continue to serve in `sushi`).

### Decode Cost (Heaviest → Lightest)

Measured on Apple Silicon Metal GPU (Flash-Next MoE geometry: 16 experts, `2560×640`, top-10, 1 row, `×4096` folded into the outer tile scale):

| Rank | Codebook | Core Decode Ops / Pair (2 weights) | Per-Weight Breakdown | Bitstream Unpack / Notes | M5 Max Decode Chain (`K=2.0 / 2.5 / 3.0 / 4.0`) |
|---:|---|---|---|---|---|
| **1 (Heaviest)** | **EXL3 `MUL1`** | **~20 ops** (`2 imul, 6 and, 4 shr, 6 add, 2 fma`) | ~10 ops/wt (~14–15 asm ops) | Extracts 2 codewords + sums all 4 bytes of `cw * mult` + FP16 FMA; does not use lane fast paths | ~1.08–1.25× slower GEMV than MCG |
| **2** | **EXL3 `MCG`** | **8 ops** (`2 imul, 2 and, 2 xor, 2 hadd`) | 4 ops/wt | Extracts 2 codewords; `+2 and` when `w < 16` | `49.1 / 50.4 / 52.0 / 50.3 µs` (`1.00×`) |
| **3** | **STQ `SPEC1`** | **6 ops** (`2 imul, 2 and, 2 hadd`) | 3 ops/wt | Drops MCG's `xor`; `×4096` folded into outer scale (`0` ops/wt); at `w16` (`& 0xffffu` folds free into Apple AGX `.u16` operands), `0` mask ops; per-rate `(mult, mask)` compiles as a PSO constant | `46.3 / 47.8 / 48.2 / 47.3 µs` (**−5 to −7%** vs MCG) |
| **4 (Lightest)** | **STQ `PAIR1`** | **6 ops** (`1 imul, 1 rotl, 2 and, 2 hadd`) | **3 ops/wt, ½ the `imul`s** | **2 weights from 1 odd codeword** — halves bitstream extractions (`4` vs `8` per lane), replaces 2nd `imul` with `rotate`, measured at `w16` (`0` mask ops) | **`45.2 / 45.1 / 45.8 / 45.0 µs`** (**−8 to −11%** vs MCG; up to **−16%** at `K=2.625`) |

### Compression & Accuracy: STQ `SPEC1` & `PAIR1` vs EXL3 (MSRE / NMSE)

Measured on 16,384 held-out Gaussian tiles at each codebook's own best scale (MSRE / NMSE = $\|W - \hat{W}\|_F^2 / \|W\|_F^2$, lower is better; `Eq. Saving` is the equivalent bit-rate saving interpolated along the measured EXL3 curve).

#### `SPEC1` — Window 16 (`spec1-w16`, default)

| K (bpw) | EXL3 MCG MSRE | EXL3 MUL1 MSRE | STQ SPEC1 MSRE | SPEC1 vs MCG | Eq. Saving vs MCG | SPEC1 vs MUL1 | Eq. Saving vs MUL1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5 | `1.3530e-01` | `1.3722e-01` | `1.3433e-01` | **−0.72%** | +0.005 bpw | **−2.11%** | +0.015 bpw |
| 2.0 | `6.8502e-02` | `6.8342e-02` | `6.7818e-02` | **−1.00%** | +0.007 bpw | **−0.77%** | +0.006 bpw |
| 2.5 | `3.4553e-02` | `3.4551e-02` | `3.4304e-02` | **−0.72%** | +0.005 bpw | **−0.71%** | +0.005 bpw |
| 3.0 | `1.7408e-02` | `1.7392e-02` | `1.7285e-02` | **−0.71%** | +0.005 bpw | **−0.62%** | +0.005 bpw |
| 3.5 | `8.8694e-03` | `8.8022e-03` | `8.7860e-03` | **−0.94%** | +0.007 bpw | **−0.18%** | +0.001 bpw |
| 4.0 | `4.5298e-03` | `4.4489e-03` | `4.4479e-03` | **−1.81%** | +0.014 bpw | **−0.02%** | +0.000 bpw |
| 4.5 | `2.3238e-03` | `2.2548e-03` | `2.2758e-03` | **−2.07%** | +0.016 bpw | +0.93% | −0.007 bpw |
| 5.0 | `1.1923e-03` | `1.1478e-03` | `1.1612e-03` | **−2.61%** | +0.020 bpw | +1.17% | −0.009 bpw |
| 5.5 | `6.1508e-04` | `5.8606e-04` | `5.8936e-04` | **−4.18%** | +0.032 bpw | +0.56% | −0.004 bpw |
| 6.0 | `3.1786e-04` | `2.9973e-04` | `3.0091e-04` | **−5.33%** | +0.042 bpw | +0.39% | −0.003 bpw |
| 6.5 | `1.6528e-04` | `1.5478e-04` | `1.5439e-04` | **−6.59%** | +0.052 bpw | **−0.25%** | +0.002 bpw |
| 7.0 | `8.5984e-05` | `8.0492e-05` | `7.9196e-05` | **−7.89%** | +0.064 bpw | **−1.61%** | +0.013 bpw |
| 7.5 | `4.4883e-05` | `4.1666e-05` | `4.0750e-05` | **−9.21%** | +0.075 bpw | **−2.20%** | +0.017 bpw |
| 8.0 | `2.3421e-05` | `2.1202e-05` | `2.1106e-05` | **−9.88%** | +0.080 bpw | **−0.45%** | +0.003 bpw |

#### `SPEC1` — Window 15 (`spec1-w15`)

| K (bpw) | EXL3 MCG MSRE | EXL3 MUL1 MSRE | STQ SPEC1 MSRE | SPEC1 vs MCG | Eq. Saving vs MCG | SPEC1 vs MUL1 | Eq. Saving vs MUL1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | `2.6765e-01` | `2.7036e-01` | `2.6577e-01` | **−0.70%** | +0.005 bpw | **−1.70%** | +0.013 bpw |
| 1.5 | `1.3642e-01` | `1.3736e-01` | `1.3518e-01` | **−0.91%** | +0.007 bpw | **−1.59%** | +0.012 bpw |
| 2.0 | `6.8968e-02` | `6.9075e-02` | `6.8356e-02` | **−0.89%** | +0.007 bpw | **−1.04%** | +0.008 bpw |
| 2.5 | `3.5066e-02` | `3.4976e-02` | `3.4672e-02` | **−1.12%** | +0.008 bpw | **−0.87%** | +0.006 bpw |
| 3.0 | `1.7802e-02` | `1.7678e-02` | `1.7541e-02` | **−1.47%** | +0.011 bpw | **−0.77%** | +0.006 bpw |
| 3.5 | `9.0803e-03` | `8.9769e-03` | `8.9363e-03` | **−1.59%** | +0.012 bpw | **−0.45%** | +0.003 bpw |
| 4.0 | `4.6428e-03` | `4.5236e-03` | `4.5343e-03` | **−2.34%** | +0.018 bpw | +0.24% | −0.002 bpw |
| 4.5 | `2.3882e-03` | `2.3111e-03` | `2.3261e-03` | **−2.60%** | +0.020 bpw | +0.65% | −0.005 bpw |
| 5.0 | `1.2285e-03` | `1.1755e-03` | `1.1774e-03` | **−4.16%** | +0.033 bpw | +0.16% | −0.001 bpw |
| 5.5 | `6.3598e-04` | `6.0070e-04` | `6.0603e-04` | **−4.71%** | +0.037 bpw | +0.89% | −0.007 bpw |
| 6.0 | `3.2956e-04` | `3.0785e-04` | `3.0996e-04` | **−5.95%** | +0.048 bpw | +0.69% | −0.005 bpw |
| 6.5 | `1.7237e-04` | `1.6157e-04` | `1.6076e-04` | **−6.74%** | +0.054 bpw | **−0.50%** | +0.004 bpw |
| 7.0 | `8.9986e-05` | `8.3918e-05` | `8.2330e-05` | **−8.51%** | +0.070 bpw | **−1.89%** | +0.015 bpw |
| 7.5 | `4.7389e-05` | `4.3676e-05` | `4.3138e-05` | **−8.97%** | +0.074 bpw | **−1.23%** | +0.009 bpw |
| 8.0 | `2.4913e-05` | `2.2161e-05` | `2.2196e-05` | **−10.91%** | +0.088 bpw | +0.16% | −0.001 bpw |

#### `PAIR1` — Window 16 (`pair1-w16-v1`, `K = 1.5–4.0`)

Measured on 8,192 held-out Gaussian tiles and real weight modules against production EXL3 `MCG` (`w15`) and `SPEC1` (`w16`):

| K (bpw) | EXL3 MCG (w15) MSRE | STQ SPEC1 (w16) MSRE | STQ PAIR1 (w16) MSRE | PAIR1 vs MCG (Gaussian) | PAIR1 vs MCG (Real Weights) | PAIR1 vs SPEC1 (w16) | Eq. Saving vs MCG |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5 | `1.3642e-01` | `1.3433e-01` | `1.3496e-01` | **−1.07%** | **−1.13%** | +0.47% | +0.008 bpw |
| 1.75 | `9.7103e-02` | `9.5655e-02` | `9.6336e-02` | **−0.79%** | **−0.88%** | +0.71% | +0.006 bpw |
| 2.0 | `6.8968e-02` | `6.7818e-02` | `6.8637e-02` | **−0.48%** | **−0.54%** | +1.21% | +0.004 bpw |
| 2.25 | `4.9192e-02` | `4.8281e-02` | `4.9000e-02` | **−0.39%** | **−0.30%** | +1.49% | +0.003 bpw |
| 2.5 | `3.5066e-02` | `3.4304e-02` | `3.4947e-02` | **−0.34%** | **−0.19%** | +1.87% | +0.003 bpw |
| 2.625 | `2.9619e-02` | `2.8933e-02` | `2.9572e-02` | **−0.16%** | **−0.22%** | +2.21% | +0.001 bpw |
| 2.75 | `2.5000e-02` | `2.4368e-02` | `2.5055e-02` | +0.22% | +0.13% | +2.82% | −0.002 bpw |
| 3.0 | `1.7802e-02` | `1.7285e-02` | `1.7925e-02` | +0.69% | +0.48% | +3.70% | −0.005 bpw |
| 3.25 | `1.2726e-02` | `1.2326e-02` | `1.2888e-02` | +1.27% | +1.14% | +4.56% | −0.009 bpw |
| 3.5 | `9.0803e-03` | `8.7860e-03` | `9.2501e-03` | +1.87% | +1.79% | +5.28% | −0.014 bpw |
| 3.75 | `6.4925e-03` | `6.2614e-03` | `6.6477e-03` | +2.39% | +2.18% | +6.17% | −0.018 bpw |
| 4.0 | `4.6428e-03` | `4.4479e-03` | `4.7839e-03` | +3.04% | +3.31% | +7.56% | −0.022 bpw |

*Note: `SPEC1` beats EXL3 `MCG` at every rate (`−0.7%` to `−10.9%` MSRE / `+0.005` to `+0.088` bpw) with fewer ALU ops, and at `w16` matches or beats EXL3 `MUL1` at `K ≤ 4.0` and `K ≥ 6.5` while decoding in 3 ops/wt instead of ~10 ops/wt. `PAIR1` beats EXL3 `MCG` (`w15`) across `K = 1.5–2.625` while decoding 2 weights per codeword (sweet spot for low-bit routed experts); above `K = 2.75`, `SPEC1` (`w16`) pulls ahead on MSRE.*

## Tile Order (`pair-major` Default)

By default (`--tile-order pair-major`), `bento quant` writes **pair-major** trellis tensors ready for zero-copy `mmap` on Apple Silicon GPUs:
- Tensor name: `<name>.trellis_pm`, shape `[OT/2, IT, 2, n]` (2D) or `[E, OT/2, IT, 2, n]` (3D)
- Every `.trellis_pm` tensor and the header end are aligned to **16 KiB page boundaries** using explicit zero-hole `__pad__.` U8 tensors (100% compatible with Hugging Face `safetensors.safe_open`)
- File `__metadata__` records `"tile_order": "pair_major"`

Pass `--tile-order pack` to emit legacy pack-order `.trellis` tensors (`[IT, OT, n]` or `[E, IT, OT, n]`). Both `bento verify` and `bento dequant` read either layout automatically.

## Fast Data-Free (`H = I`) vs Calibrated LDLQ (`--hessians`)

- **Default (fast data-free `H = I`):** Runs `H128` Hadamard rotation, channel scaling, global scale search, and parallel Metal Viterbi search without allocating an `in × in` Hessian or running Cholesky.
- **Calibrated LDLQ (`--hessians <file|dir>`):** Supply a `.safetensors` file (or a directory holding one `<shard>.safetensors` Hessian file per input shard, with optional `hessians.safetensors` fallback) containing `F32`/`F64`/`F16`/`BF16` input Gram matrices $H = X^\top X$:
  - **2D tensors:** `[orig_in, orig_in]` keyed by `<name>`, `<name>.H`, `<base>`, or `<base>.H` (where `<base>` strips `.weight`).
  - **3D tensors (`[E, out, in]` MoE expert stacks):** matches stacked 3D `[E, orig_in, orig_in]` Grams (streamed slice-by-slice via positional `pread`), per-slice 2D Grams (`<name>.<e>{,.H}`, `<base>.<e>{,.H}`, `<name>[<e>]{,.H}`), or a shared 2D `[orig_in, orig_in]` Gram.
  - Any matching tensor/slice runs full Cholesky/LDLQ error feedback; unmatched tensors fall back to fast `H = I`.

```bash
bento quant --in model-bf16/ --hessians grams/ --out model-stq/ --codebook spec1 --k 4
```

## Mixed-Precision Recipes (`--k-rule`, `--recipe`)

Each tensor's exact rate, codebook, table, and window are stored independently in `__metadata__.stq_tensors`, so a single run can mix fast low-bit `pair1` routed experts with higher-bit `spec1` dense/head matrices:

- **`--k-rule <glob>=<spec>`** (repeatable, up to 32): `<spec>` is `<K>[:<codebook>[:<table>]]` or `skip`. Last matching rule wins.
- **`--recipe <file.json>`**: JSON object with a `"rules"` array of `{"match": "<glob>", "k": <K>, "codebook": "...", "codebook_table": "...", "window": 12..16}` or `{"match": "<glob>", "skip": true}` entries. PAIR1 rules can also set `"window":18` or `"window":"16+18"`. Applied before `--k-rule`, so CLI flags override a recipe file.

```bash
# Mix K2/K3 PAIR1 routed experts with K5 SPEC1 attention/shared and K6 SPEC1 lm_head
bento quant --in model-bf16/ --out model-stq/ --hessians grams/ \
  --codebook pair1 --k 3 \
  --k-rule '*lm_head*=6:spec1' \
  --k-rule '*self_attn*=5:spec1' \
  --k-rule '*shared_*=5:spec1' \
  --k-rule 'layers.?.experts.up_proj*=2:pair1' \
  --k-rule '*router*=skip'
```

## Shapes, Orientation, and Filtering

- **Dtypes:** Quantizes `F32`, `F16`, and `BF16` 2D (`[out, in]`) and 3D (`[E, out, in]`) tensors. All other tensors (1D norms/biases, integer tensors, existing STQ `.trellis`/`.trellis_pm`/`.suh`/`.svh` tensors, tensors below `--min-numel`, or excluded/skipped names) pass through verbatim.
- **Arbitrary dimensions:** Non-multiples of 128 are zero-padded up to `alignUp(dim, 128)` for `H128` rotation and tiled encoding, then sliced back to exact `orig_shape` on `bento dequant` / `bento verify`.
- **Orientation:** Defaults to PyTorch/Hugging Face `[out, in]` layout (transposes to `[in, out]` on quantize and restores on dequantize). Pass `--no-transpose` if your input matrices are already `[in, out]`.
- **Filters:** Use repeatable `--include <glob>` and `--exclude <glob>` (supports `*` and `?`) plus `--min-numel <n>` (default `16384`).

```bash
# Quantize only MLP weights, skipping norms and lm_head
bento quant --in model/ --out model-stq/ \
  --include '*.mlp.*.weight' --exclude '*norm*' --exclude 'lm_head*' \
  --codebook pair1 --k 2.5
```

## Self-Describing STQ Format

Every quantized tensor `<name>` is stored as three tensors:
- `<name>.trellis_pm` (`U16`, pair-major) or `<name>.trellis` (`U16`, pack order)
- `<name>.suh` (`F16`, `[..., padded_in]`)
- `<name>.svh` (`F16`, `[..., padded_out]`)

The file's `__metadata__` carries top-level provenance (`format`, `stq_version`, `codebook`, `codebook_table`, `codebook_digest`, `window`, `k`, `tile_order`, `encoder`) plus `stq_tensors` — a JSON object mapping each original tensor name to its exact decode specification (`orig_shape`, `padded_in`, `padded_out`, `n`, `codebook`, `table`, `window`, `tile_order`, `transposed`). Mixed-codec shards emit `"codebook": "mixed"` (omitting top-level `codebook_table`, `codebook_digest`, and `window`) and widest `"k"`, with exact per-tensor specs in `stq_tensors`.

## Flag Reference

| Flag | Default | Description |
|---|---|---|
| `--in <file\|dir>` | required | Source `.safetensors` file or sharded directory |
| `--out <file\|dir>` | required *(`quant` / `dequant`)* | Output `.safetensors` file or new directory |
| `--stq <file\|dir>` | required *(`verify`)* | STQ file or directory to compare against `--in` |
| `--k <K>` | `4` | Bits per weight (`1.5`–`8.0` in `0.125` steps; `1.5`–`4.0` for `pair1`) |
| `--codebook <name>` | `spec1` | `spec1` or `pair1` (`stq-` prefix accepted) |
| `--codebook-table <name>` | auto | `spec1-w16`, `spec1-w15`, or `pair1-w16-v1` |
| `--window <12..16>` | `16` | Trellis search window (`pair1` defaults to `16`) |
| `--pair1-window <16\|18\|16+18\|auto>` | `16` | With PAIR1, `16+18` (alias `auto`) selects W16 through K2.875 and W18 from K3 for each bank, including mixed rate plans. Fixed `18` requires K2.75–4.0 throughout. The packed size stays the same. Both windows use `--pair1-i8-aware` for host and Metal search. |
| `--tile-order <order>` | `pair-major` | `pair-major` (16 KiB aligned `.trellis_pm`) or `pack` (`.trellis`) |
| `--pair1-i8-aware <mode>` | `blend` | PAIR1 search in `quant` and `pack`. Use the FP16 and INT8 midpoint (`blend`), INT8 alone (`pure`), or legacy FP16 (`off`). The pack format and decoder stay the same. |
| `--pin-pass <16..128>` | `64` | Tail-biting search pin pass width (multiple of 16; `128` = full) |
| `--hessians <file\|dir>` | none | Optional `.safetensors` file or per-shard directory of `[in, in]` / `[E, in, in]` Grams for LDLQ |
| `--k-rule <glob>=<spec>` | none | Per-tensor override `<K>[:<codebook>[:<table>]]` or `skip` (repeatable, up to 32; last match wins) |
| `--recipe <file>` | none | JSON mixed-precision rules file (applied before `--k-rule`) |
| `--include <glob>` | all 2D/3D floats | Only quantize matching tensor names (repeatable, up to 16) |
| `--exclude <glob>` | none | Skip matching tensor names (repeatable, up to 16) |
| `--min-numel <n>` | `16384` | Minimum element count to quantize |
| `--no-transpose` | off | Treat inputs as `[in, out]` instead of PyTorch `[out, in]` |
| `--seed <u64>` | `0` | Deterministic Hadamard sign seed |
| `--dtype <bf16\|f16\|f32>` | `bf16` | Output dtype for `bento dequant` |
