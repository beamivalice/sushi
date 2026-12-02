# Quantizing Any Tensor to STQ (`sushi convert stq`)

`sushi convert stq` quantizes, verifies, and dequantizes arbitrary `.safetensors` files or sharded directories into **Sushi Trellis Quant (STQ)** format on Apple Silicon Metal — with zero model-architecture assumptions.

## Quickstart

```bash
# Quantize any .safetensors file (defaults: SPEC1 K=4.0, window 15, pair-major 16 KiB aligned)
sushi convert stq --in weights.safetensors --out weights.stq.safetensors

# Quantize with PAIR1 at 2 bpw (lightest decode codec, window 16, pair-major default)
sushi convert stq --in weights.safetensors --out weights.pair1.safetensors \
  --codebook pair1 --k 2

# Quantize a sharded model directory (rebuilds model.safetensors.index.json automatically)
sushi convert stq --in model-bf16/ --out model-stq/ --codebook spec1 --k 4

# Measure per-tensor and weighted NMSE + compression ratio against the source
sushi convert stq --verify --in weights.safetensors --stq weights.stq.safetensors

# Reconstruct back to BF16 / F16 / F32 (un-pads and restores original shapes)
sushi convert stq --dequantize --in weights.stq.safetensors --out recon.bf16.safetensors --dtype bf16
```

## Choosing a Codebook

| Codebook | Supported `K` (bpw, `0.125` steps) | Window | Best For |
|---|---|---|---|
| `spec1` *(default)* | `1.5` – `8.0` | `15` (or `16` for `K ≤ 4`) | Highest accuracy across all rates (dense linears, embeddings, `lm_head`, general weights) |
| `pair1` | `1.5` – `4.0` | `16` (fixed) | Fastest Metal decode (decodes 2 weights from 1 codeword; ideal for low-bit 1.5–4 bpw weights) |
| `std1` | `1.5` – `4.0` | `12` – `16` | Single standardized `(mult, mask)` pair across all rates |
| `mcg` / `mul1` | `1.5` – `8.0` | `12` – `16` | Legacy EXL3 compatibility |

Prefixes (`stq-spec1`, `stq-pair1`, `stq-std1`, `exl3-mcg`, `exl3-mul1`) are also accepted.

## Tile Order (`pair-major` Default)

By default (`--tile-order pair-major`), `sushi convert stq` writes **pair-major** trellis tensors ready for zero-copy `mmap` on Apple Silicon GPUs:
- Tensor name: `<name>.trellis_pm`, shape `[OT/2, IT, 2, n]` (2D) or `[E, OT/2, IT, 2, n]` (3D)
- Every `.trellis_pm` tensor and the header end are aligned to **16 KiB page boundaries** using explicit zero-hole `__pad__.` U8 tensors (100% compatible with Hugging Face `safetensors.safe_open`)
- File `__metadata__` records `"tile_order": "pair_major"`

Pass `--tile-order pack` to emit legacy pack-order `.trellis` tensors (`[IT, OT, n]` or `[E, IT, OT, n]`). Both `--verify` and `--dequantize` read either layout automatically.

## Fast Data-Free (`H = I`) vs Calibrated LDLQ (`--hessians`)

- **Default (fast data-free `H = I`):** Runs `H128` Hadamard rotation, channel scaling, global scale search, and parallel Metal Viterbi search without allocating an `in × in` Hessian or running Cholesky.
- **Calibrated LDLQ (`--hessians grams.safetensors`):** Supply a `.safetensors` file holding `[orig_in, orig_in]` (`F32` or `F64`) input Gram matrices $H = X^\top X$ keyed by `<tensor_name>`, `<tensor_name>.H`, `<base>`, or `<base>.H` (where `<base>` strips `.weight`). Any matching 2D tensor automatically uses full Cholesky/LDLQ error feedback; unmatched tensors fall back to fast `H = I`.

```bash
sushi convert stq --in model-bf16/ --hessians grams.safetensors --out model-stq/ --codebook spec1 --k 4
```

## Shapes, Orientation, and Filtering

- **Dtypes:** Quantizes `F32`, `F16`, and `BF16` 2D (`[out, in]`) and 3D (`[E, out, in]`) tensors. All other tensors (1D norms/biases, integer tensors, tensors below `--min-numel`, or excluded names) pass through verbatim.
- **Arbitrary dimensions:** Non-multiples of 128 are zero-padded up to `alignUp(dim, 128)` for `H128` rotation and tiled encoding, then sliced back to exact `orig_shape` on `--dequantize` / `--verify`.
- **Orientation:** Defaults to PyTorch/Hugging Face `[out, in]` layout (transposes to `[in, out]` on quantize and restores on dequantize). Pass `--no-transpose` if your input matrices are already `[in, out]`.
- **Filters:** Use repeatable `--include <glob>` and `--exclude <glob>` (supports `*` and `?`) plus `--min-numel <n>` (default `16384`).

```bash
# Quantize only MLP weights, skipping norms and lm_head
sushi convert stq --in model/ --out model-stq/ \
  --include '*.mlp.*.weight' --exclude '*norm*' --exclude 'lm_head*' \
  --codebook pair1 --k 2.5
```

## Self-Describing STQ Format

Every quantized tensor `<name>` is stored as three tensors:
- `<name>.trellis_pm` (`U16`, pair-major) or `<name>.trellis` (`U16`, pack order)
- `<name>.suh` (`F16`, `[..., padded_in]`)
- `<name>.svh` (`F16`, `[..., padded_out]`)

The file's `__metadata__` carries top-level provenance (`format`, `stq_version`, `codebook`, `codebook_table`, `codebook_digest`, `window`, `k`, `tile_order`, `encoder`) plus `stq_tensors` — a JSON object mapping each original tensor name to its exact decode specification (`orig_shape`, `padded_in`, `padded_out`, `n`, `codebook`, `table`, `window`, `tile_order`, `transposed`).

## Flag Reference

| Flag | Default | Description |
|---|---|---|
| `--in <file\|dir>` | required | Source `.safetensors` file or sharded directory |
| `--out <file\|dir>` | required *(quantize / dequantize)* | Output `.safetensors` file or new directory |
| `--stq <file\|dir>` | required *(with `--verify`)* | STQ file or directory to compare against `--in` |
| `--k <K>` | `4` | Bits per weight (`1.5`–`8.0` in `0.125` steps; `1.5`–`4.0` for `pair1`) |
| `--codebook <name>` | `spec1` | `spec1`, `pair1`, `std1`, `mcg`, or `mul1` |
| `--codebook-table <name>` | auto | `spec1-w15`, `spec1-w16`, `pair1-w16-v1`, or `std1` |
| `--window <12..16>` | `15` (`16` for `pair1`) | Trellis search window |
| `--tile-order <order>` | `pair-major` | `pair-major` (16 KiB aligned `.trellis_pm`) or `pack` (`.trellis`) |
| `--pin-pass <16..128>` | `64` | Tail-biting search pin pass width (multiple of 16; `128` = full) |
| `--hessians <file>` | none | Optional `.safetensors` of `[in, in]` Grams for LDLQ |
| `--include <glob>` | all 2D/3D floats | Only quantize matching tensor names (repeatable, up to 16) |
| `--exclude <glob>` | none | Skip matching tensor names (repeatable, up to 16) |
| `--min-numel <n>` | `16384` | Minimum element count to quantize |
| `--no-transpose` | off | Treat inputs as `[in, out]` instead of PyTorch `[out, in]` |
| `--seed <u64>` | `0` | Deterministic Hadamard sign seed |
| `--dequantize` | off | Reconstruct STQ tensors back to dense floats |
| `--dtype <bf16\|f16\|f32>` | `bf16` | Output dtype for `--dequantize` |
| `--verify` | off | Report per-tensor & weighted NMSE and compression ratio |
