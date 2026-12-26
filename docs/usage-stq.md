# Quantizing Any Tensor to STQ (`bento quant` / `verify` / `dequant`)

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [encoder](encoder.md), [pack-format](pack-format.md), [engine-trellis-encoder](engine-trellis-encoder.md).

`bento` is the standalone zero-MLX Zig+Metal converter shipped beside `sushi`. Its `quant`, `verify`, and `dequant` subcommands convert arbitrary `.safetensors` files or sharded directories to and from **Sushi Trellis Quant (STQ)** with no model-architecture assumptions. Run `bento <command> --help` for per-command flags.

## Quickstart

```bash
# SPEC1 K=4, window 16, pair-major 16 KiB aligned (defaults)
bento quant --in weights.safetensors --out weights.stq.safetensors

# PAIR1 at K1.25 (W16) with the head at K5 (W18)
bento quant --in weights.safetensors --out weights.pair1.safetensors --codebook pair1 --k 1.25 --k-rule '*lm_head*=5'

# Sharded directory (rebuilds model.safetensors.index.json when >1 shard or source had one)
bento quant --in model-bf16/ --out model-stq/ --codebook spec1 --k 4

# Per-tensor and element-weighted NMSE, max abs error, compression ratio
bento verify --in weights.safetensors --stq weights.stq.safetensors

# Reconstruct dense BF16 / F16 / F32 at original shapes
bento dequant --in weights.stq.safetensors --out recon.safetensors --dtype bf16
```

`--out` must differ from `--in` and must not already exist (a directory must be new or empty). Directory mode processes only `*.safetensors` files (symlinked files such as Hugging Face Hub snapshots are followed); copy `config.json` and tokenizer files separately. `verify` requires both paths to be files or both directories, pairing shards by filename.

## Choosing a Codebook

| Codebook | `--k` (bpw, `0.125` steps) | Window | Best For |
|---|---|---|---|
| `spec1` *(default)* | `1.5`–`8.0` | `--window 12`–`16` *(default `16`)* | Highest accuracy at every rate (dense linears, embeddings, `lm_head`) |
| `pair1` | `1.0` to `5.0` | `--pair1-window auto` (default), `16`, `18` or `16+18` | Two weights per codeword, including low-bit routed experts |

- Aliases `stq-spec1` and `stq-pair1` are accepted. Retired codebooks (`mcg`, `mul1`, `alpha`, `std1`) and the `std1` table are refused by `bento` (existing packs continue to serve in `sushi`).
- `spec1` defaults to `spec1-w16` at window 16 and `spec1-w15` at windows 12 to 15. `pair1` defaults to `pair1-v2` (`8ce0c41f`). Passing `--codebook-table` alone selects the table’s default window. Bento refuses mismatched codebook and table pairs.
- For `pair1`, `auto` and `16+18` choose W16 below K3 and W18 from K3 per tensor. The window changes which weights decode from the same bytes. It leaves the tensor size unchanged.

### PAIR1 tables

| Table | W16 | W18 |
|---|---|---|
| `pair1-v2` | K1 to K2.875 | K2.75 to K5 |
| `pair1-w16-v1` | K1.5 to K4 | K2.75 to K4 |
| `pair1-w18-v3` | Unsupported | K2 to K5 |

`pair1-v2` uses separate W16 rows at K1 through K1.5 and W18 rows at K3 through K5. It keeps the old rows in between. If you force W16 and leave the table unspecified, Bento uses v1 at K3 through K4. To reproduce a v1 conversion, pass `--codebook-table pair1-w16-v1` and the original window (W16 by default).

`bento verify` and `bento dequant` read the table stored with each tensor. Older PAIR1 tensors without a table still decode as v1. Sushi serves v1 and explicit W18 v3 packs. The v2 table remains for standalone tensors.

Select `--codebook pair1 --codebook-table pair1-w18-v3 --k 2.5` to quantize a tensor with the [W18 pack table](encoder.md#pair1). It has its own constants from K2 through K3 and the v2 W18 rows above K3. Its only window is 18.

### Decode Cost (Heaviest → Lightest)

Measured on M5 Max Metal GPU (Flash-Next MoE geometry: 16 experts, `2560×640`, top-10, 1 row; `×4096` folded into the outer tile scale):

| Rank | Codebook | Core Ops / Pair (2 weights) | Notes | M5 Max GEMV (`K=2.0 / 2.5 / 3.0 / 4.0`) |
|---:|---|---|---|---|
| 1 | EXL3 `MUL1` | ~20 (`2 imul, 6 and, 4 shr, 6 add, 2 fma`) | Sums all 4 bytes of `cw * mult` + FP16 FMA; no lane fast paths | ~1.08–1.25× MCG |
| 2 | EXL3 `MCG` | 8 (`2 imul, 2 and, 2 xor, 2 hadd`) | `+2 and` when `w < 16` | `49.1 / 50.4 / 52.0 / 50.3 µs` |
| 3 | STQ `SPEC1` | 6 (`2 imul, 2 and, 2 hadd`) | Drops `xor`; `w16` mask folds free into AGX `.u16` operands; `(mult, mask)` is a PSO constant | `46.3 / 47.8 / 48.2 / 47.3 µs` (−5 to −7% vs MCG) |
| 4 | STQ `PAIR1` | 6 (`1 imul, 1 rotl, 2 and, 2 hadd`) | 2 weights from 1 odd codeword: ½ bitstream extractions and ½ `imul`s (measured at `w16`) | `45.2 / 45.1 / 45.8 / 45.0 µs` (−8 to −11% vs MCG; −16% at `K=2.625`) |

### Accuracy: STQ vs EXL3 (MSRE)

MSRE = $\|W - \hat{W}\|_F^2 / \|W\|_F^2$ (lower is better), measured at each codebook's own best scale on 16,384 held-out Gaussian tiles (8,192 tiles for `PAIR1`).

#### `SPEC1` Window 16 (`spec1-w16`, default)

| K | EXL3 MCG | EXL3 MUL1 | STQ SPEC1 | vs MCG | vs MUL1 |
|---:|---:|---:|---:|---:|---:|
| 1.5 | `1.3530e-01` | `1.3722e-01` | `1.3433e-01` | **−0.72%** | **−2.11%** |
| 2.0 | `6.8502e-02` | `6.8342e-02` | `6.7818e-02` | **−1.00%** | **−0.77%** |
| 2.5 | `3.4553e-02` | `3.4551e-02` | `3.4304e-02` | **−0.72%** | **−0.71%** |
| 3.0 | `1.7408e-02` | `1.7392e-02` | `1.7285e-02` | **−0.71%** | **−0.62%** |
| 3.5 | `8.8694e-03` | `8.8022e-03` | `8.7860e-03` | **−0.94%** | **−0.18%** |
| 4.0 | `4.5298e-03` | `4.4489e-03` | `4.4479e-03` | **−1.81%** | **−0.02%** |
| 4.5 | `2.3238e-03` | `2.2548e-03` | `2.2758e-03` | **−2.07%** | +0.93% |
| 5.0 | `1.1923e-03` | `1.1478e-03` | `1.1612e-03` | **−2.61%** | +1.17% |
| 5.5 | `6.1508e-04` | `5.8606e-04` | `5.8936e-04` | **−4.18%** | +0.56% |
| 6.0 | `3.1786e-04` | `2.9973e-04` | `3.0091e-04` | **−5.33%** | +0.39% |
| 6.5 | `1.6528e-04` | `1.5478e-04` | `1.5439e-04` | **−6.59%** | **−0.25%** |
| 7.0 | `8.5984e-05` | `8.0492e-05` | `7.9196e-05` | **−7.89%** | **−1.61%** |
| 7.5 | `4.4883e-05` | `4.1666e-05` | `4.0750e-05` | **−9.21%** | **−2.20%** |
| 8.0 | `2.3421e-05` | `2.1202e-05` | `2.1106e-05` | **−9.88%** | **−0.45%** |

#### `SPEC1` Window 15 (`spec1-w15`)

The table includes a K1.0 row. `bento quant` accepts K ≥ 1.5 for SPEC1.

| K | EXL3 MCG | EXL3 MUL1 | STQ SPEC1 | vs MCG | vs MUL1 |
|---:|---:|---:|---:|---:|---:|
| 1.0 | `2.6765e-01` | `2.7036e-01` | `2.6577e-01` | **−0.70%** | **−1.70%** |
| 1.5 | `1.3642e-01` | `1.3736e-01` | `1.3518e-01` | **−0.91%** | **−1.59%** |
| 2.0 | `6.8968e-02` | `6.9075e-02` | `6.8356e-02` | **−0.89%** | **−1.04%** |
| 2.5 | `3.5066e-02` | `3.4976e-02` | `3.4672e-02` | **−1.12%** | **−0.87%** |
| 3.0 | `1.7802e-02` | `1.7678e-02` | `1.7541e-02` | **−1.47%** | **−0.77%** |
| 3.5 | `9.0803e-03` | `8.9769e-03` | `8.9363e-03` | **−1.59%** | **−0.45%** |
| 4.0 | `4.6428e-03` | `4.5236e-03` | `4.5343e-03` | **−2.34%** | +0.24% |
| 4.5 | `2.3882e-03` | `2.3111e-03` | `2.3261e-03` | **−2.60%** | +0.65% |
| 5.0 | `1.2285e-03` | `1.1755e-03` | `1.1774e-03` | **−4.16%** | +0.16% |
| 5.5 | `6.3598e-04` | `6.0070e-04` | `6.0603e-04` | **−4.71%** | +0.89% |
| 6.0 | `3.2956e-04` | `3.0785e-04` | `3.0996e-04` | **−5.95%** | +0.69% |
| 6.5 | `1.7237e-04` | `1.6157e-04` | `1.6076e-04` | **−6.74%** | **−0.50%** |
| 7.0 | `8.9986e-05` | `8.3918e-05` | `8.2330e-05` | **−8.51%** | **−1.89%** |
| 7.5 | `4.7389e-05` | `4.3676e-05` | `4.3138e-05` | **−8.97%** | **−1.23%** |
| 8.0 | `2.4913e-05` | `2.2161e-05` | `2.2196e-05` | **−10.91%** | +0.16% |

#### `PAIR1` Window 16 (`pair1-w16-v1`)

| K | EXL3 MCG (w15) | STQ SPEC1 (w16) | STQ PAIR1 (w16) | vs MCG (Gaussian) | vs MCG (real) | vs SPEC1 |
|---:|---:|---:|---:|---:|---:|---:|
| 1.5 | `1.3642e-01` | `1.3433e-01` | `1.3496e-01` | **−1.07%** | **−1.13%** | +0.47% |
| 1.75 | `9.7103e-02` | `9.5655e-02` | `9.6336e-02` | **−0.79%** | **−0.88%** | +0.71% |
| 2.0 | `6.8968e-02` | `6.7818e-02` | `6.8637e-02` | **−0.48%** | **−0.54%** | +1.21% |
| 2.25 | `4.9192e-02` | `4.8281e-02` | `4.9000e-02` | **−0.39%** | **−0.30%** | +1.49% |
| 2.5 | `3.5066e-02` | `3.4304e-02` | `3.4947e-02` | **−0.34%** | **−0.19%** | +1.87% |
| 2.625 | `2.9619e-02` | `2.8933e-02` | `2.9572e-02` | **−0.16%** | **−0.22%** | +2.21% |
| 2.75 | `2.5000e-02` | `2.4368e-02` | `2.5055e-02` | +0.22% | +0.13% | +2.82% |
| 3.0 | `1.7802e-02` | `1.7285e-02` | `1.7925e-02` | +0.69% | +0.48% | +3.70% |
| 3.25 | `1.2726e-02` | `1.2326e-02` | `1.2888e-02` | +1.27% | +1.14% | +4.56% |
| 3.5 | `9.0803e-03` | `8.7860e-03` | `9.2501e-03` | +1.87% | +1.79% | +5.28% |
| 3.75 | `6.4925e-03` | `6.2614e-03` | `6.6477e-03` | +2.39% | +2.18% | +6.17% |
| 4.0 | `4.6428e-03` | `4.4479e-03` | `4.7839e-03` | +3.04% | +3.31% | +7.56% |

`SPEC1` beats `MCG` at every rate (−0.7% to −10.9% MSRE) with fewer ALU ops, and at `w16` matches or beats `MUL1` at K ≤ 4.0 and K ≥ 6.5. `PAIR1` beats `MCG` (w15) across K1.5–2.625 with half the codeword extractions; above K2.75 `SPEC1` (w16) pulls ahead.

## Tile Order, Orientation, Padding, and Filtering

- **Tile order:** `--tile-order pair-major` (default; `pair_major` also accepted) writes `<name>.trellis_pm` (`U16`, `[OT/2, IT, 2, n]` for 2D or `[E, OT/2, IT, 2, n]` for 3D) with the header end and every `.trellis_pm` tensor aligned to **16 KiB** via zero-filled `U8` `__pad__.<stem>.<i>` tensors (valid safetensors). `--tile-order pack` writes `<name>.trellis` (`[IT, OT, n]` or `[E, IT, OT, n]`) with 8-byte header alignment. `verify` and `dequant` read both.
- **Eligibility:** Quantizes `F32`, `F16`, and `BF16` 2D (`[out, in]`) and 3D (`[E, out, in]`) tensors with `numel >= --min-numel` (default `16384`) matching any `--include` glob and no `--exclude` glob (up to 16 each; `*` matches any bytes including `.`, `?` matches one byte). Existing STQ companion tensors (`.trellis`, `.trellis_pm`, `.suh`, `.svh`) and `__pad__.` tensors are never quantized. All other tensors pass through unchanged.
- **Orientation & padding:** Inputs default to PyTorch `[out, in]` (transposed to `[in, out]` on quantize; pass `--no-transpose` if already `[in, out]`). Both dimensions are zero-padded to multiples of **128** for H128 rotation and 16×16 tiling; `dequant` and `verify` slice back to `orig_shape`.

## Data-Free (`H = I`) vs Calibrated LDLQ (`--hessians`)

- **Default (`H = I`):** H128 Hadamard rotation (`--seed`), channel scaling, global scale search, and Metal Viterbi search with no `in × in` Hessian allocation or Cholesky.
- **`--hessians <file|dir>`:** `.safetensors` file (or directory with `<shard>.safetensors`, falling back to `hessians.safetensors`) of `F32`/`F64`/`F16`/`BF16` input Gram matrices $H = X^\top X$:
  - **2D:** `[in, in]` keyed `<name>`, `<name>.H`, `<base>`, or `<base>.H` (`<base>` strips `.weight`).
  - **3D (`[E, out, in]`):** checks the same keys first for stacked `[E, in, in]` (streamed slice-by-slice) or shared 2D `[in, in]`; otherwise looks up per-slice 2D `<name>.<e>`, `<name>[<e>]`, `<base>.<e>`, or `<base>[<e>]` (with or without `.H`).
  - Matched tensors/slices run Cholesky/LDLQ error feedback; unmatched ones fall back to `H = I`. Wrong Hessian shapes fail with `HessianShapeMismatch`.

## Mixed-Precision Recipes (`--k-rule`, `--recipe`)

Per-tensor rate, codebook, table, and window are stored independently in `stq_tensors`. Rules are validated up front and apply after `--include`/`--exclude`/`--min-numel`:

- **`--k-rule <glob>=<spec>`** (repeatable, up to 32): `<spec>` is `skip` or `<K>[:<codebook>[:<table>]]`.
- **`--recipe <file.json>`:** `{"rules": [...]}` where each entry has `"match"` and either `"skip": true` or at least one of `"k"`, `"codebook"`, `"codebook_table"`, `"window"` (`12`–`16` for `spec1`; `16`, `18`, or `"16+18"` for `pair1`). Unknown keys are refused.
- Recipe rules apply before `--k-rule` and the last match wins. Explicit CLI settings apply to rules using the same codebook. When a rule selects another PAIR1 table and the CLI leaves the window unspecified, the rule uses that table’s default window.

```bash
bento quant --in model-bf16/ --out model-stq/ --hessians grams/ \
  --codebook pair1 --k 3 \
  --k-rule '*lm_head*=6:spec1' --k-rule '*self_attn*=5:spec1' \
  --k-rule 'layers.?.experts.up_proj*=2:pair1' --k-rule '*router*=skip'
```

## Self-Describing STQ Format

Each quantized tensor `<name>` becomes three tensors: `<name>.trellis_pm` (or `.trellis`, `U16`; `n = 16·K`, `IT = padded_in/16`, `OT = padded_out/16`), `<name>.suh` (`F16`, `[..., padded_in]`), and `<name>.svh` (`F16`, `[..., padded_out]`).

Shard `__metadata__` keys (non-STQ source string keys are preserved except stale `codebook_table`/`codebook_digest`/`window`):
- `format` (`stq`), `stq_version` (`1`), `codebook` (`spec1`, `pair1`, or `mixed`), `k` (widest K in shard), `tile_order` (`pair_major` or `pack`), `encoder` (`sushi-encoder-1`).
- `codebook_table`, `codebook_digest`, `window` (omitted when `codebook` is `mixed`; `window` may be `16+18`).
- `stq_tensors` records the `codebook_digest` for each v2 tensor, including in mixed shards. The map also stores `orig_shape`, `padded_in`, `padded_out`, `n`, `codebook`, `table`, `window` (resolved bits: `16` or `18` under `16+18`), `tile_order`, `transposed`.

`bento dequant` restores each tensor to `orig_shape` and original orientation, strips `__pad__.` tensors, copies non-STQ tensors unchanged, and writes `{"dequantized_from": "stq"}` in `__metadata__`.

## DeepSeek-V4.1 Expert Scales (`bento pack`)

When packing a DeepSeek-V4.1 checkpoint from a layer-major capture, choose one [Fisher mode](encoder.md#fisher-and-target) on `bento pack` (omit for native scales). Fisher options apply only to backbone routed experts (not DSpark or trunk) and require a separate `--out` directory:

```bash
# Offline gate/up/down Fishers (fisher-LL.npz per layer)
bento pack --model model/ --capture calib/ --out pack-offline/ --fisher-dir fishers/

# Local gate/up Fishers from routed capture inputs
bento pack --model model/ --capture calib/ --out pack-local/ --fisher-swiglu

# Local gate/up + offline down with shared clamp
bento pack --model model/ --capture calib/ --out pack-combo/ \
  --fisher-swiglu --fisher-dir fishers/ --fisher-down-only --fisher-max-ratio 1.5
```

- `--fisher-down-only` requires `--fisher-dir`; combining `--fisher-swiglu` and `--fisher-dir` requires `--fisher-down-only`.
- `--fisher-power <f>` sets the exponent in `(0, 0.5]` (default `0.25`); `--fisher-max-ratio <f>` clamps the centered factor to `[1/f, f]` for `f >= 1` (default unclamped; `1` restores native scales). Both require `--fisher-dir` or `--fisher-swiglu`.
- `--embed-bits <4|8>` (DeepSeek-V4.1 only, default `4`) sets affine embedding width (both use group size 64).

## Flag Reference

| Flag | Command | Default | Description |
|---|---|---|---|
| `--in <file\|dir>` | all | required | Source `.safetensors` file/dir (STQ input for `dequant`) |
| `--out <file\|dir>` | `quant`, `dequant` | required | New output file or new/empty directory (must differ from `--in`) |
| `--stq <file\|dir>` | `verify` | required | STQ file/dir to compare against `--in` |
| `--k <K>` | `quant` | `4` | Bits per weight in `0.125` steps, `1.5` to `8` for SPEC1 and `1` to `5` for PAIR1 |
| `--codebook <name>` | `quant` | `spec1` | `spec1` or `pair1` (`stq-` prefix accepted) |
| `--codebook-table <name>` | `quant` | auto | `spec1-w16`, `spec1-w15`, `pair1-v2`, `pair1-w18-v3`, or `pair1-w16-v1` |
| `--window <12..16>` | `quant` | `16` | `spec1` trellis window (`pair1` accepts `16` only) |
| `--pair1-window <16\|18\|16+18\|auto>` | `quant` | `auto` for v2, `16` for v1, `18` for v3 | W18 starts at K2 for v3 and K2.75 for v1 and v2. `auto` selects W18 from K3. |
| `--tile-order <order>` | `quant` | `pair-major` | `pair-major`/`pair_major` (16 KiB aligned `.trellis_pm`) or `pack` (`.trellis`) |
| `--pair1-i8-aware <mode>` | `quant` | `blend` | PAIR1 search objective (`=` form also accepted): `blend`, `pure`, or `off` (format/decoder unchanged) |
| `--pin-pass <16..128>` | `quant` | `64` | Tail-biting pass-0 width per side of wrap (multiple of 16; `128` = full; `pair1` counts pairs) |
| `--hessians <file\|dir>` | `quant` | none (`H = I`) | Gram matrices for LDLQ (`.safetensors` file or per-shard directory) |
| `--k-rule <glob>=<spec>` | `quant` | none | `<K>[:<codebook>[:<table>]]` or `skip` (repeatable, up to 32; last match wins) |
| `--recipe <file>` | `quant` | none | JSON mixed-precision rules file (applied before `--k-rule`) |
| `--include <glob>` | `quant` | all eligible | Only quantize matching tensor names (repeatable, up to 16) |
| `--exclude <glob>` | `quant` | none | Skip matching tensor names (repeatable, up to 16) |
| `--min-numel <n>` | `quant` | `16384` | Minimum element count to quantize |
| `--no-transpose` | `quant` | off | Treat inputs as `[in, out]` instead of PyTorch `[out, in]` |
| `--seed <u64>` | `quant` | `0` | Deterministic Hadamard sign seed |
| `--dtype <bf16\|f16\|f32>` | `dequant` | `bf16` | Output floating-point dtype |
