# Encoder: `bento`

Standalone zero-MLX Zig+Metal converter and tuner (`src/bento_main.zig`, `src/bento/cli.zig`) turning source
checkpoints into Sushi STQ/FAST6/FAST8 packs, folding adapters, quantizing generic `.safetensors`, and running E2E KL
tuning. Organized as an acyclic 5-layer DAG under `src/bento/{core,codecs,pipeline,arch,tune}/` (verified by
`python3 scripts/bento_dag.py --bento-dag`), with `src/bento/tune/*.zig` compiled into a standalone parallel object
(`bento_tune.o`, C-ABI seam `sushi_bento_tune_run` in `src/bento/tune_unit.zig`) linked into `bento`. The on-disk
contract is [pack-format](pack-format.md); the numerical core is [engine-exl3-encoder](engine-exl3-encoder.md).

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [quality-kld](quality-kld.md),
[engine-expert-streaming](engine-expert-streaming.md), [flags](flags.md).

## Subcommands (`bento <command> [options]`)

| Command | Purpose |
|---|---|
| `pack` | Convert a source checkpoint (`qwen4_exp`/`qwen4_moe`, `mimo_v2`, `glm5_next`, `deepseek_v41`, `hy_v4_flash`, `step5_vl`/`step5`) into a Sushi STQ pack |
| `quant` | Architecture-agnostic STQ quantizer for any 2D/3D `.safetensors` file or directory (`SPEC1` or `PAIR1`) |
| `dequant` | Reconstruct STQ `.safetensors` back to `bf16`, `f16`, or `f32` |
| `verify` | Measure per-tensor and element-weighted NMSE + compression ratio of STQ `.safetensors` vs source |
| `fold loop` | Fold a LoRA loop adapter into a DeepSeek-V4.1 or Qwen4 pack's core/coda trunk (`folded_trunk.safetensors`) |
| `fold dspark` | Fold a DSpark LoRA adapter into a DeepSeek-V4.1 pack's MTP drafter (`folded_dspark.safetensors`) |
| `tune` | E2E KL tuning of selected pack tensors against a captured teacher plan (DeepSeek-V4.1, Mistral 5) |
| `vision` | Quantize a Hy4-Flash or Step-5 pack's vision tower to affine 8 (`model-vision.safetensors`) |
| `pack-mistral5` | Convert a Mistral 5 checkpoint to `mistral5_lossless_v1` (FAST6-G1/FAST8 dense + lossless MXFP4 UE8M0 experts) |
| `pack-mistral5-stq` | Pack Mistral 5 PAIR1 experts (`mistral5_stq_v1`, default 2.00 bpw) with FAST6-G1 trunk/embed/head and FAST8 vision |
| `probe-mistral5-stq` | Estimate full-pack KLD from committed PAIR1 shards via GPU `sushi kld compare` |
| `backfill-mistral5-tokens` | Rebuild calibration `tokens.bin` on CPU from source tokenizer and capture JSONL |
| `vision-mistral5` | Repack Mistral 5 vision matrices to FAST8 in place |

Run `bento --help`, `bento --version`, or `bento <command> --help` for full option summaries.

## `bento pack`

```sh
bento pack --model <source dir> --out <pack dir> [options]
```

| Flag | Default | Meaning |
|---|---|---|
| `--model <dir>` | required | Source checkpoint (BF16, FP8 block, or MXFP4); `qwen4_exp`/`qwen4_moe`, `mimo_v2`, `glm5_next`, `deepseek_v41`, `hy_v4_flash`, `step5_vl`/`step5` only (Mistral 5 uses `pack-mistral5*`) |
| `--out <dir>` | required | New pack directory; refused if non-empty unless `--resume` |
| `--experts-k <K>` | `2.5` | Routed-expert rate in bpw: `1.5..4` for `pair1`, `1.5..8` for `spec1`, in `0.125` steps; fallback rate for layers omitted by `--rate-plan` |
| `--rate-plan <file>` | none | JSON (`exls-rate-plan-1`) per-expert `gate_up` and `down` rates per layer; writes [rate groups](#rate-groups) |
| `--expert-codebook pair1\|spec1` | `pair1` | Routed-expert codec (`stq-pair1`/`stq-spec1` aliases accepted; retired `mcg`/`mul1`/`std1`/`alpha`/`exl3-*` refused) |
| `--expert-codebook-table <name>` | auto | `pair1-w16-v1` (default for `pair1`), `spec1-w16`, or `spec1-w15` |
| `--trunk-codebook spec1` | `spec1` | With `--trunk stq`, trunk and `lm_head` codec (only `spec1` accepted) |
| `--trunk-codebook-table <name>` | `spec1-w15` | With `--trunk stq`, trunk table (only `spec1-w15` accepted) |
| `--trunk-k 4\|5\|6` | `4` (Hy4/Step-5: `6`) | With `--trunk stq`, trunk bank rate (`n = 64, 80, 96`); `lm_head` (and Hy4/Step-5 `embed_tokens`, Step-5 untied MTP head) stays K6. Always requires `--trunk stq` |
| `--drafter-k 4\|5\|6` | trunk's | Hy4-Flash (DFly2) and DeepSeek-V4.1 (DSpark trunk) only (`DrafterKUnsupported` elsewhere) |
| `--drafter-experts-k <K>` | `2` | DeepSeek-V4.1 only (`DrafterExpertsKDsv41Only`): DSpark routed experts on PAIR1 grid `1.5..4` in `0.125` steps |
| `--window <12..16>` | `16` | SPEC1 trellis search window |
| `--pair1-window <16\|18\|16+18\|auto>` | `16` | PAIR1 window (`18` requires `K2.75..4`; `16+18`/`auto` uses W16 through `K2.875` and W18 from `K3` per bank) |
| `--calib <file>` | built-in mix | Calibration text (default: 64k tokens, half WikiText-103 raw, half `src/bento/calib/code.txt`) |
| `--calib-tokens <n>` | `65536` | Calibration token count (`>= 2048`) |
| `--calib-ids <file>`, `--calib-windows <file>` | none | Pre-tokenized u32 LE ids + JSON `lengths` array; replaces `--calib` |
| `--capture <dir>` | none | DeepSeek-V4.1 (required), Hy4-Flash, and Step-5: `calib/` directory of a layer-major capture |
| `--synthetic-codes` | off | Hy4-Flash and Step-5 only: dev pack with random codes and RMS-matched scales (no search; stamps `"synthetic": true`) |
| `--identity-hessian` | off | Hy4-Flash and Step-5 only: LDLQ + Metal trellis search against `H = I` (no capture) |
| `--embed-bits 4\|8` | `4` | DeepSeek-V4.1 only: affine embedding bits (group 64) |
| `--fisher-dir <dir>` | none | Per-layer `fisher-LL.npz` output Fishers for [Fisher-weighted scales](#fisher-and-target) |
| `--fisher-swiglu` | off | DeepSeek-V4.1 backbone only: local gate/up sensitivity from capture (with `--fisher-dir`, requires `--fisher-down-only`) |
| `--fisher-down-only` | off | Apply `--fisher-dir` to down projections only |
| `--fisher-power <p>` | `0.25` | Fisher exponent `-p`, `0 < p <= 0.5` |
| `--fisher-max-ratio <R>` | unclamped | Clamp centered Fisher factor to `[1/R, R]` (`R >= 1`; `1` restores native scales) |
| `--target none\|compensated` | `none` | `compensated`: round routed experts toward the [compensated BF16 target](#fisher-and-target) |
| `--target-boundaries <dir>` | none | Pre-recorded BF16 layer inputs (`boundary-LL.u16`); implies `--target compensated` |
| `--trunk gptq\|stored\|rtn\|stq` | `gptq` | Trunk rounding mode: GPTQ along quantized path, copy from `--trunk-from`, RTN affine, or [STQ trellis](#stq-trunk) |
| `--trunk-from <pack>` | none | Qwen4 only: copy-on-write clone non-expert shards and `ngram_table.bin` from a served pack (refuses `--trunk-bits`/`--trunk-group`, and refuses rate-grouped packs under `--trunk gptq`) |
| `--trunk-bits <n>`, `--trunk-group <n>` | arch default (Qwen `8`, `64`) | Trunk affine bits (`2,3,4,5,6,8`; GPTQ supports `2,4,8` only) and group (`32,64,128`) |
| `--batch <1..64>` | `16` | Experts quantized per bank (bytes do not depend on it) |
| `--factor-precision 64\|32` | `64` | Hessian block-LDL: `64` on CPU in f64 (default/oracle), `32` on Metal GPU in f32 (changes pack bytes) |
| `--pair1-i8-aware blend\|pure\|off` | `blend` | PAIR1 objective: FP16/INT8 midpoint (`blend`), INT8 only (`pure`), or legacy FP16 (`off`); changes pack bytes and resume key |
| `--pin-pass <16..128>` | `64` | Pass-0 positions each side of wrap (multiple of 16; `128` = full pass; PAIR1 counts `A/2` pairs; changes pack bytes) |
| `--layer-cooldown <s>` | `0` | Generic driver only (Qwen/GLM/MiMo): idle seconds after each written layer (does not affect bytes or resume key) |
| `--cpu-threads <n>` | all cores | Cap on encoder CPU worker pools (`>= 1`; does not affect bytes) |
| `--single-buffer` | off | DeepSeek-V4.1 only: disable inter-layer double-buffered trunk prep and async shard writes (lower RAM; same bytes) |
| `--resume` | off | Continue an interrupted conversion in `--out` |

Invalid flags, unsearchable rates, missing `--rate-plan` (`RatePlanFileMissing`), or missing per-layer
`fisher-LL.npz` / `boundary-LL.u16` fail before work starts.

<a id="what-is-written"></a>
### What is written

On the generic driver (Qwen4), routed experts (`layer-{L}.safetensors`) and MTP experts (`mtp-0.safetensors`) are
written as STQ (`pair1` or `spec1`); the trunk (`model-trunk-{N}.safetensors`) is written as MLX-compatible affine
(default 8-bit group 64, pure-Zig SIMD `src/bento/codecs/affine.zig`), the n-gram table as 4-bit group-32
`ngram_table.bin`, and `model.safetensors.index.json` + `config.json` last.

Every expert shard carries engine stamps (`format`, `k`, `codebook`, `window`, plus `tile_order` for pair-major) and
provenance (`encoder`, `quantizer`, `global_scale_search`, `calib_sha256`, `calib_tokens`, `hessian_min_rows`, and
`pin_pass` when `!= 128`). `config.json`'s `expert_quant` records the same plus pack-wide keys (`rate_plan_sha256`,
`out_scales_mode`, `target`, `trunk`). Own-writer STQ drivers (DeepSeek-V4.1, Hy4-Flash, Step-5) write pair-major
routed shards, SPEC1 trunk shards, and `pack_revision` stamps.

<a id="rate-groups"></a>
### Rate groups, PAIR1, and `--trunk-from`

- `--rate-plan` reads `"format": "exls-rate-plan-1"` (`layers: {"L": {"gate_up": [...], "down": [...]}}`). Experts
  sharing `(gate_up, down)` rates form `.gN` groups ordered widest-first, ascending source ID within each group.
  Router rows (and bias where present) are permuted to match; capture maps back to source IDs so each expert's
  Hessian, signs, and bytes equal a uniform run at its rate. `expert_quant.k` and shard `k` stamp the widest rate.
- <a id="pair1"></a>`pair1` (table `pair1-w16-v1`, digest `c089b4eb`, `format: stq`) runs the 128-step pair trellis at
  even `n = 24..64` (`K1.5..K4`; outside refuses with `Pair1RateUnsupported`). Default `--pin-pass 64` runs 32 pairs;
  `--pin-pass 128` runs the full tile.
- `--trunk-from` clones every non-expert shard and `ngram_table.bin` copy-on-write, reordering planned routers in
  place. Rate-grouped packs are refused under `--trunk gptq` (`TrunkFromRateGrouped`), but allowed under `--trunk stq`.

<a id="fisher-and-target"></a>
<a id="fisher-weighted-output-scales-and-the-compensated-target"></a>
### Fisher scales and compensated target

- `--fisher-dir`: per-layer `fisher-LL.npz` (`fisher_gate`, `fisher_up` `[E, inter]`, `fisher_down` `[E, hidden]`) sets
  output scales `t_j = c_j^(1/4) * (F_j + 0.01 * mean(F))^(-p)` (default `p = 0.25`, geometric-mean normalized; optional
  clamp `[1/R, R]` via `--fisher-max-ratio`), applied as `W / t` with `svh` carrying `t`.
- `--fisher-swiglu` (DeepSeek-V4.1 backbone only): computes local gate/up Fishers from `mlp-in-LL.bf16`, source
  weights, down-column norms, and `route-w-LL.f32` without a reverse sweep (down and unreached experts fall back to
  zero-Fisher RMS unless paired with `--fisher-dir --fisher-down-only`). Both modes exclude DSpark and trunk.
- `--target compensated` / `--target-boundaries`: carries or reads the BF16 layer boundaries (`boundary-LL.u16`; at 1M
  tokens, ~21 GiB per boundary, ~42 GiB while advancing; PLE reads source BF16 n-gram shards) and rounds each expert
  toward `W* = W + a (M W - W)` where `M = (X~^T X~ + 0.01 mean diag)^-1 X~^T X` (`src/bento/codecs/target.zig`, f64
  solves; `a` ramps linearly from `0` at `<= 2560` rows to `0.2` at `>= 4 * in_dim`). Gate/up banks round before down
  banks; `EarlyDown` overlaps down Hessian/target work during gate/up waits.

<a id="stq-trunk"></a>
### STQ trunk (`--trunk stq`)

`--trunk stq --trunk-from <pack>` (`src/bento/arch/qwen4_trunk_stq.zig`) rounds a Qwen4 pack's 128-grid trunk linears
(attention, GDN, shared expert) onto SPEC1 `spec1-w15` (`--trunk-k 4|5|6`, `lm_head` always K6) while copy-on-write
cloning routed experts, routers, embedding, `ngram_table.bin`, MTP head, and vision tower. Off-grid tensors (GDN `a`/`b`
gates, HC mixes, PLE key/value, routers, norms, embedding, MTP, vision) stay as stored. Writes
`trunk-stq-LNN.safetensors` / `trunk-stq-head.safetensors`, strips converted affine triples from `trunk-*.safetensors`,
and adds `trunk_quant` to `config.json`. `SUSHI_ENCODER_STQ_LAYERS=n` encodes only the first `n` layers for timing.
Verify with `tests/verify_qwen_stq_trunk.py <base> <new>`.

<a id="gptq-trunk"></a>
### GPTQ trunk (`--trunk gptq`)

Rounds every trunk linear layer-by-layer in its affine format (`src/bento/codecs/gptq.zig`: per-row/group bf16 scale+bias,
left-to-right column rounding with error feedback through damped inverse Gram `0.01 * mean(diag)`, blocks of 128) in
execution order: pass A (attention half), pass B (MLP HC + shared gate/up + routed gate/up rows), pass C (shared down +
routed down rows), then final mixer and `lm_head`. Grams accumulate every fourth 8192-token forward batch via
`Transformer.linear_tap` and run concurrently on a host thread.

## Calibration, Hessians, and operational tuning

- **Calibration (`core/calib.zig`):** default 64k tokens (2048-token windows, no chat template): half WikiText-103 raw
  (downloaded once into `~/.sushi/cache` with pinned SHA-256) and half `src/bento/calib/code.txt`.
  `--calib-ids`/`--calib-windows` digest as SHA-256 of LE `i32` ids + LE `i64` window lengths.
- **Hessian rotation and Gram backends (`pipeline/hessians.zig`):** Hessians are rotated into the Hadamard basis in f64 (f32
  GPU rotation perturbed eigenvalues by `±2.5%` of mean diagonal, comparable to the `0.025` damping) and factored via a
  blocked Zig Cholesky (never Accelerate `dpotrf_`). Experts with `< hessian_min_rows` (64) rows fall back to `H = I`.
  - Default ordinary routed captures form FP32 Grams on CPU via Accelerate (up to 8 single-threaded workers) overlapping
    GPU search; `SUSHI_ENCODER_CPU_HESSIAN=0` restores the Metal Gram path (recorded in resume key).
  - `SUSHI_ENCODER_CPU_HESSIAN=hybrid` runs gate/up on Accelerate and down on Metal (`SUSHI_ENCODER_CPU_DOWN_PCT=0..100`
    shifts down banks to CPU; on DeepSeek-V4.1 BF16 captures, Apple10 tries Metal 4 MPP -> BF16 SIMD -> standard Metal,
    controlled by `SUSHI_ENCODER_NO_NAX=1` and `SUSHI_ENCODER_EXACT_FP32_DOWN=1`).
- <a id="pin-pass"></a>**Pin pass (`--pin-pass`, default `64`):** `64` positions per side of the wrap matches full-pass
  (`128`) KLD within seed noise while speeding up search ~13%; verified against `exl3_encode_pinpass.safetensors`
  (`tests/dump_encoder_pinpass_fixture.py`). Any value `!= 128` is stamped as `pin_pass` and bound into the resume key.
- <a id="float32-factor"></a>**Float32 factor (`--factor-precision 32`):** runs block-LDL on direct Metal (`codecs/gpu_factor.zig`,
  with diagonal retry and f64 fallback, bound into resume key). Because the default f64 host factor now runs two banks
  ahead off the GPU critical path, `64` stays the default.
- **Thermal / concurrency note:** sustained full-model conversions hit laptop chassis thermal clamp; neither
  `--layer-cooldown` nor capping `--cpu-threads` improves wall time, so defaults stay `0` and all cores.
- **Resume:** every shard publishes atomically via temp file + rename; `config.json` and the index write last.
  `convert-progress.json` binds the policy (encoder version, rates, codebook, window, trunk, calibration, factor
  precision, Gram backend, pin pass, Fisher/target modes). `--resume` refuses an empty/missing dir
  (`ResumeNothingToResume`), a completed pack (`ResumePackComplete`), or a policy mismatch, and reads/writes
  `.capture/hidden-N.bin` in 1 GiB chunks (macOS 2 GiB I/O cap). Mixed PAIR1 runs started with the old K2.75 cutoff
  must restart in a fresh directory.

## Architecture-specific `bento pack` drivers

### DeepSeek-V4.1 (`src/bento/arch/dsv41.zig`)

Converts from a layer-major capture (`--capture <calib dir>`, required; no forward propagation). Writes pair-major
routed rate groups (`model-layer-LL.safetensors`, `trellis_pm` on 16 KiB pages, PAIR1 default), SPEC1 `spec1-w15` trunk
banks (`model-trunk-LL.safetensors`, `--trunk-k 4|5|6`, default `4`; `wo_a` as 8 groups), SPEC1 K6 head, affine
embedding (`--embed-bits 4|8`, group 64), and DSpark stages from `dspark-in-37..39` (`--drafter-k`,
`--drafter-experts-k` default `2`). Engram shards are copy-on-write cloned as `engram-model-*`. `convert-progress.json`
and `.dspark/` are deleted after `config.json` publishes. `SUSHI_ENCODER_DSV41_LAYERS=0,5` converts a subset for timing.

<a id="hy4-flash"></a>
### Hy4-Flash (`src/bento/arch/hy4.zig`)

Writes the [Hy4-Flash STQ layout](pack-format.md#hy4-stq): pair-major PAIR1 (or SPEC1) routed rate groups
(`model-layer-LL`, splitting source `gate_up_proj` into gate `0..I` / up `I..2I` and permuting router + correction
bias), SPEC1 `spec1-w15` K6 trunk (`model-trunk-LL`), DFly2 drafter (`model-dfly`, `--drafter-k`), K6 embedding and
head (`model-globals`), and copy-on-write `engram-model-*` (`EngramCloneFailed` across volumes). Requires exactly one
code source (`Hy4NeedsCodes` otherwise):
- `--capture <calib dir>`: validates every MoE layer's routes/rows (`mlp-in-LL.{bf16,f32}`, `route-LL.u16`) and
  `trunk-LL`/`trunk-head` sums up front; computes clamped SwiGLU down Hessians; embedding and DFly2 use `H = I`. End-to-end
  test: `tests/test_hy4_capture_convert.sh`.
- `--synthetic-codes` or `--identity-hessian`: dev/fixture packs without a capture.

Same-shape trunk banks batch across layers (up to 24 GiB working memory) for GPU utilization without changing bytes.
`--resume` validates `pack_revision` and `tile_order` on existing shards; `SUSHI_ENCODER_HY4_LAYERS=<L,...>` converts a
subset.

<a id="step5"></a>
### Step-5 (`src/bento/arch/step5.zig`)

Writes the `pair_major`-only [Step-5 STQ layout](pack-format.md#step5-stq): routed experts (`layers 3..90`, skipping
dense `0..2`, `91`) as `trellis_pm` PAIR1/SPEC1 rate groups from 3D `bf16_split` source banks with router/bias
permuted; large 128-grid trunk linears (`self_attn.{q,o}_proj`, dense `mlp.*`, `share_expert.*`) as SPEC1 `spec1-w15`
(default K6; `--trunk stq --trunk-k 4|5|6`), `lm_head` and `model.embed_tokens` at K6; `k`/`v`/`g_proj`, all DSA
`sparse_indexer_*`, `ssmax_s`, off-grid linears, and norms kept BF16/F32. Optional MTP-3 layers (`92..94`) write to
`model-mtp-LL.safetensors` (`eh_proj`, `q`/`o_proj`, `mlp.*` at `trunk_rate`; untied `shared_head.output` at K6;
refuses `--drafter-k`). Code source: `--capture <calib dir>` (verifies source hashes, enforces `MLX_ENABLE_TF32=0`,
uses post-SiLU clamped SwiGLU `limit = 7` for down Hessians), `--identity-hessian`, or `--synthetic-codes`.
`SUSHI_ENCODER_STEP5_LAYERS=<L,...>` encodes a subset. End-to-end test: `tests/test_step5_pack_recipe.sh`.

## `bento vision`

```sh
bento vision --pack <pack> --out <dir>
```

Creates a copy of a Hy4-Flash or Step-5 pack whose vision tower is quantized to affine 8 in `model-vision.safetensors`
using pure-Zig SIMD (`src/bento/codecs/affine.zig`, bit-for-bit identical to MLX affine-8), cloning all untouched files
copy-on-write on the same volume (`CloneFailed` across volumes) and stamping `vision_quant` in `config.json`
([Hy4](pack-format.md#hy4-vision-affine8), [Step-5](pack-format.md#step5-stq)). Refusals:
`ArchitectureNotConvertible`, `Hy4NoVisionTower` / `Step5NoVisionTower`, `VisionAlreadyAffine`, `VisionShardExists`,
`IndexMissing`, `VisionMatrixShape`, `OutputNotEmpty`.

## Generic STQ (`bento quant`, `dequant`, `verify`) and `bento fold`

- **`bento quant --in <file|dir> --out <file|dir>`** (`src/bento/codecs/stq_tensor.zig`): quantizes any 2D/3D `F32`/`F16`/`BF16`
  tensors (`numel >= --min-numel`, default `16384`, filtered by up to 16 `--include`/`--exclude` globs) to STQ
  (`--codebook spec1|pair1`, default `spec1`; `--k`, default `4`; `--tile-order pair-major|pack`, default `pair-major`
  on 16 KiB pages with `__pad__.<stem>.<i>`; transposes `[out, in]` unless `--no-transpose`; zero-pads to 128 multiples and
  records `orig_shape`/`transposed` in `__metadata__.stq_tensors`). Repeatable `--k-rule <glob>=<K>[:<cb>[:<table>]]|skip`
  (up to 32) and `--recipe <file.json>` configure mixed precision. Defaults to fast GPU `H = I`, or calibrated LDLQ
  with `--hessians <file|dir>`.
- **`bento dequant --in <stq> --out <file|dir> [--dtype bf16|f16|f32]`**: reconstructs STQ tensors and passes through
  others.
- **`bento verify --in <src> --stq <stq>`**: prints per-tensor and element-weighted NMSE and compression ratio.
- **`bento fold loop --pack <dir>`** (`arch/dsv41_loop_fold.zig` / `arch/qwen4_loop_fold.zig`, auto-detected from `config.json`):
  folds a LoRA loop adapter into core/coda trunk banks via calibrated LDLQ (`--loop`, `--base-model`, `--calib`,
  `--out`, `--rate` default `80` = K5, `--max-tokens`, `--pin-pass` default `64`, `--expert-cache-gb` default `16`).
- **`bento fold dspark --pack <dir> --adapter <dir>`** (`arch/dsv41_dspark_fold.zig`): folds a DSpark LoRA adapter into a
  DeepSeek-V4.1 drafter (`--loop`, `--base-model`, `--grams`, `--out`, `--rate` default `80`, `--block-size`,
  `--pin-pass`).

## Mistral 5 (`pack-mistral5`, `pack-mistral5-stq`, `probe-mistral5-stq`, `vision-mistral5`, `backfill-mistral5-tokens`)

- **`bento pack-mistral5 --model <source> --out <empty-dir>`** (`arch/mistral5_lossless_pack.zig`, `codecs/fast_dense.zig`, leaf `sushi_mxfp8` in `codecs/mxfp8.zig`): converts a Mistral 5 checkpoint to
  `mistral5_lossless_v1` (`--trunk-codec fast6_g1|fast8`, default `fast6_g1`; `--output-codec fast8|bf16|fast6_g1`,
  default `fast8`; `--embed-codec fast8|fast6_g1`, default `fast8`; `--vision-codec fast8|bf16`, default `fast8`;
  `--workers 1..128`, default `4`).
- **`bento vision-mistral5 --model <pack-dir> [--workers N]`**: repacks vision matrices to FAST8 in place.
- **`bento pack-mistral5-stq --model <source> --out <dir> --capture <calib-dir>`**: packs `mistral5_stq_v1` with
  FAST6-G1 trunk/embed/output, FAST8 vision, and PAIR1 experts (`--target-bpw 2.00..4.00`, default `2.00`;
  `--rates <bpw,...>` 2–21 strictly increasing PAIR1 grid values in `1.5..4.0` at `0.125` steps;
  `--floor-max-frac 0..1`, default `0.30`; `--w1-bonus 0..2.5` in `0.25` steps, default `0.5`, splitting W1/W2 on the
  full PAIR1 grid for both Nano and Flash while preserving each expert's mean rate; `--scrub-floor auto|on|off`,
  default `auto` enables layer dead-channel floors for Flash 2.40 only: `>=50%` dead -> highest rate, `25%..<50%` ->
  second highest, returning `OverBudget` if minima cannot fit; `--workers`, `--resume`). Resume markers (`.mistral5-stq`,
  published after planning succeeds) and portable shard provenance hash the effective rate palette, `scrub_floor`, and
  `floor_max_frac`. For Flash at `--target-bpw 2.4`, the 36 trunk MoE banks use mean rates 2/2.25/2.625/3 bpw (default
  W1/W2 split `36/28`, `40/32`, `46/38`, `52/44`) under a 120 GB cap (including padded channels, signs, dense weights,
  metadata, and the 2 bpw MTP bank).
  - **Multi-host layer-range sharding (`--layer-range <start>..<end>` or `<n>`, 1-based inclusive, MTP = layer `N`):**
    computes the full deterministic plan and exact `consolidated-000NN.safetensors` indices without writing non-expert
    shards, `params.json`, or the index, and records `.mistral5-stq-metrics.jsonl` (W1/W2 HMSE and clamped `sqrelu`
    indicators) plus portable `__metadata__.sushi_m5_provenance` digests. To finalize, copy worker shards and append
    their `.mistral5-stq-metrics.jsonl` into the primary `--out` and rerun without `--layer-range` with `--resume`.
- **`bento probe-mistral5-stq --partial <dir> --base <lossless-pack> --ref <teacher-dir>`**: runs GPU `sushi kld compare`
  over committed PAIR1 layers plus base MXFP4 for remaining layers (`--capture` for Fisher weighting, `--baseline-kld`
  default `0.0052` for FAST6-G1 Nano, `--ctx-size` default `2048`, `--sushi`, `--out-json`, `--keep-tmp`; flags `WATCH`
  `>1%`, `HIGH_DRIFT` `>3%`). Estimate only; use a full-pack compare for release gates.
- **`bento backfill-mistral5-tokens --model <source> --prompts <prompts.jsonl> --capture <capture/calib>`**: rebuilds
  `tokens.bin` atomically on CPU for older Mistral 5 captures after verifying prompt indices, lengths, and offsets
  against `windows.jsonl`.

## `bento tune`

E2E KL tuning of selected pack tensors against a captured teacher plan (`src/bento/tune/tune_trainer.zig`; registered
adapters: DeepSeek-V4.1 in `src/bento/tune/tune_dsv41.zig` and Mistral 5 in `src/bento/tune/tune_mistral5.zig`). The
`src/bento/tune/` domain compiles as standalone `bento_tune.o` (`src/bento/tune_unit.zig`, 1-fn C-ABI seam
`sushi_bento_tune_run`) in parallel with `bento` and `sushi`.

```sh
bento tune --pack pack --source source --plan capture --work work --mode preflight
bento tune --pack pack --source source --plan capture --mode probe --probe-window 0
bento tune --pack pack --source source --plan capture --work work --groups ebn --epochs 2
bento tune --mode write --pack pack --work work --which auto --out tuned
```

- **Modes:** `preflight` (checks geometry and shard rewrites), `probe` (sweeps cotangent targets `2^16..1` in 4-bit
  steps), `run` (default; holds out last `--val-windows`; skips nonfinite units and halves `--cotangent-target`;
  exports if `--out` given), and `write` (exports and verifies a new pack; `--which auto|best|final|best-scored|eigen-swa`).
  Add `--json-out FILE` for machine-readable output.
- **Parameter groups (`--groups`, default `ebn`):** `e` experts (`--lr`), `b` trunk banks (`--trunk-lr`), `n` norms and
  sinks / `h` mixes (`--norm-lr`), `g` group scales (`--group-scale-lr`), `r` routers (`--router-lr`), with
  `--weight-decay`, `--lr-schedule cosine|constant`, `--eigen-swa` (opt-in AdamW curvature-conditioned trailing-EMA
  candidate saved as `work/eigen-swa.safetensors`, scored on `--val-windows`, and promoted for `--which auto` when it
  beats `best`), `--coverage-stride`, `--min-expert-tokens`, `--soft-coverage-tau`,
  `--batch-tokens`, `--eval-batch-tokens`, `--head-chunk`, `--seed`, `--epochs`, `--max-steps`, `--evals-per-epoch`.
- **Resume & safety:** rerun the same command (`work/run.json` binds inputs and policy; checkpoints at evals, epoch
  boundaries, and `--checkpoint-every N`). Creating `work/PAUSE` or dropping free+inactive RAM below `--min-free-gb`
  (default 30 GiB, `0` disables) saves after the current step and exits `75`. `--resident-codes-gb 0` forces streaming.
- **TB5 data parallelism:** run one process per Mac over TCP with identical inputs/policy, `--dp-world N`,
  `--dp-rank 0..N-1`, `--dp-master HOST:PORT` (rank 0 owns checkpoints/export), and `--dp-timeout` seconds; gradients
  weight by local token count.
- **Mistral 5 notes:** pass the parent of `calib/` to `--plan`; requires PAIR1 + FAST6-G1 pack and original source.
  Checkpoints 3 residual streams per mixer block, detaches the hard indexer shortlist, and tiles frozen-head teacher/student
  KL by `--head-chunk`. Sparse MQA processes up to 512 query rows/dispatch; indexer scores `<= 128 MiB` at a time.
- **Adding an adapter:** implement `ArchAdapter` (`tune/tune_types.zig`) in one `src/bento/tune/tune_<arch>.zig` file
  (importing only `core/` and `tune/`, verified by `scripts/bento_dag.py --bento-dag`) and register its opener in
  `tune/tune_trainer.zig`, `src/bento/root.zig`, and `build.zig` (`test-host-encoder` filter list).
