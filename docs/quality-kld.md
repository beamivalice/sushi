# Quality: KLD against the teacher

How pack quality is measured: `sushi kld capture|compare`, teacher fixtures, lossless teacher rules, layer-major
calibration captures, and release-gate KLD baselines.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [perf-baselines](perf-baselines.md),
[pack-format](pack-format.md#quality-bar), [engine-trellis-experts](engine-trellis-experts.md#parity-bars).

<a id="the-tool"></a>
## `sushi kld` (`src/kld.zig`, `src/kld_fixture.zig`, `src/arch/offline.zig`)

```sh
sushi kld capture --model <dir> --prompts <src> --out <dir> [options]
sushi kld compare --model <dir> --fixture <dir> [options]
```

- **Prompt sources (`--prompts`):** `standard4` (bundled 2 code + 2 prose prompts), an existing fixture directory, a
  directory of `*.txt` files (sorted by name), or `.jsonl` lines with `{"id": ..., "prompt": ...}` or raw
  `"prompt_ids": [...]` (plus optional `"continuation_ids": [...]` for teacher-forced scoring at arbitrary depth, where
  `--tokens` is ignored and `--json` records `per_position_kld`; read `mean_kld` instead of to-first-EOS on
  continuation fixtures).
- **Architecture hooks (`src/arch/offline.zig`):** each arch's `kld` module overrides `hiddenCaptureWidth`, `refuse`,
  `beforeLoad`/`afterUnload`, `tryRun`, `afterLoad`, `setLoopArm`, `capturePromptChunks`, and `imatrix_naming`.
  Launch flags pass through `model_load/settings.launchRefusal` before loading weights; `kld` always uses the served
  loader (`model.loadWeightsForConfig`).
- **Key options:**
  - Core: `--tokens <n>` (default 64), `--top-k <n>` (default 10), `--label <s>`, `--limit` / `--max-windows <n>`,
    `--no-template`, `--json <file>`, `--ctx-size <n>`, `--kv-quant <16|8|6|4|off>` (default dense `off` for capture),
    `--qwen-gdn <32|16>` (default 32 = f32 state; DeepSeek/Step-5 refuse `16`), `--mtp` / `--no-mtp` (default
    off), `--think` / `--no-think` (default off), `--no-logits` (capture only: skip `logits.f32`, keep NLL/PPL/entropy).
  - Streaming & memory: `--memory-budget-gb <n[.d]>`, `--weight-budget-gb <n[.d]>` (composable when `W <= M`; backwards-compatible alias `--ssd-budget-gb <n>`),
    `--engram-cache-rows`, `--engram-resident-scales`, `--ssd-prefetch <0..100|auto>`, `--wired <auto|on|off>`,
    `--wired-margin-gib <n>`.
  - Lossy compare-only (all refused on `capture` with `TeacherMustBeLossless`): `--drop-expert <n>` (multiple of 8,
    uses `expert_usage.json`), `--expert-pick-tolerance <0..0.6>`, `--expert-cache-bias <off|low|medium|high|max|auto|n>`
    (DeepSeek-V4.1, Qwen4, Mistral 5, Step-5; active presets auto-calibrate per layer on DeepSeek-V4.1 STQ,
    Qwen4, and Mistral 5).
  - Layer-major calibration (`--layer-major`, `--tokens 1`): `--batch-windows <n>`, `--imatrix-windows <n>`,
    `--pause-file <path>`, `--no-head-rows`.
  - Looped decoding: `--loop [<dir|off>]`, `--no-loop`, `--loop-depth <1..8>`, `--loopcd-omega <0..4>`,
    `--loopcd-ref <prev|first>`, `--loop-exit-cos <0.95..1>`, repeatable `--loop-sweep <spec|@file>` (zero-reload
    multi-arm sweep writing per-arm outputs + `sweep.json`).
- **Output metrics:** `compare` reports **to-first-EOS** (the standard quoted reading), all-positions, and a
  confidence split by teacher top-256 softmax mass (`confident >= 0.995` vs `uncertain`, which captures loss-masked
  template tokens; `--json` records `confident_*`, `uncertain_*`, `worst_kld`, `teacher_rope`, `student_rope`).
  `capture` writes atomically via `<out>.partial` and records RoPE config in `baseline.json`.
- **Prompt chunking:** capture and compare prefill in each arch's `prefillStartWidth` (Flash-Next 4096, DeepSeek 8192).
- **Hidden boundary capture (`src/hidden_capture.zig`):** `SUSHI_HIDDEN_OUT=<abs dir>` appends raw BF16
  `boundary-00..LL.bin` (width `hc_count * hidden_size` for Qwen4) and `tokens.bin`
  (u32 IDs written only after all boundaries complete). Spool mode (`SUSHI_HIDDEN_SPOOL_BYTES=<budget>`,
  `SUSHI_HIDDEN_SPOOL_FIRST=<n>`) writes atomic `w-<8-digit n>/` windows and back-pressures on budget.

## Architecture capture and calibration modes

<a id="layer-major"></a>
<a id="dsv41-kld"></a>
### DeepSeek-V4.1 (`src/dsv41/kld_capture.zig`)

- Generic `capture`/`compare` uses serve's RAM default (`withRamDefault`). Omit `--kv-quant` for stock teacher captures. Saved serving KV settings do not affect KLD.
  Explicit `--kv-quant 8` selects `sym_i8_gs16` (`sym_i8_gs16-qat` with `SUSHI_DSV41_I8_KEEP_FP4_QAT=1`) for evaluation. Other explicit widths are refused
  (`Dsv41KvQuantUnsupported`). Also refuses `--qwen-gdn 16`, `--hidden-out`, and non-layer-major `SUSHI_IMATRIX_OUT`. `compare`
  supports `--drop-expert`, `--expert-pick-tolerance`, and `--expert-cache-bias` on decode steps.
  `SUSHI_DSV41_COMPOSED=1` runs op chains in place of fused kernels for A/B verification.
- <a id="dsv41-capture"></a>**Layer-major calibration (`--layer-major --tokens 1 --no-template`):** pins each layer's
  384 FP4 experts once per batch (`2048`-row chunks, byte-identical fixture to window-major) and writes `<out>/calib/`:
  `mlp-in-LL.bf16`, `route-LL.u16`, `route-w-LL.f32`, `trunk-LL.safetensors` / `trunk-head.safetensors` (`X^T X` f32
  Grams + `.rows` I64 for `attn_in`, `q_lora`, `index_latent`, `wo_a_in`, `wo_b_in`, `ffn_in`, `shared_act`,
  `engram_in`, `head_in`), `imatrix.safetensors`, `dspark-in-LL.bf16`, `head-in.bf16` (on by default; opt out via
  `--no-head-rows` or `SUSHI_DSV41_HEAD_ROWS=0`; lean head-only mode via `SUSHI_DSV41_CAPTURE_LEAN=1`), `tokens.bin`,
  and `layout.json`. Resumable via `layer-major.json` and `windows.jsonl`.

<a id="step5-kld"></a>
### Step-5 (`src/step5/step5_kld_capture.zig`, `step5_layer_major.zig`)

- Generic `capture`/`compare` supports BF16 (`off|16`) and affine group-64 `kv8`/`kv6`/`kv4`; refuses other KV widths
  (`Step5KvQuantUnsupported`), `--qwen-gdn 16`, `--hidden-out`, `SUSHI_IMATRIX_OUT`, `--expert-pick-tolerance`, and
  `--drop-expert`. `beforeLoad` enforces `SUSHI_ENABLE_TF32=0` (`Step5KldNeedsTf32Off` / `Step5KldTf32AlreadyRead`).
  Verified end to end on `STEP5_BF16_TINY_STQ` / `STEP5_STQ_TINY` (`tests/test_step5_pack_recipe.sh`).
- <a id="step5-capture"></a>**Layer-major calibration (`--layer-major --tokens 1 --no-template`):** runs `W <= 128`
  windows pinning each MoE layer's (`3..90`) 352-expert `bf16_split` union once per batch, writing `mlp-in-LL.{bf16,f32}`,
  `route-LL.u16`, `route-w-LL.f32`, `trunk-LL`/`trunk-head`, and `head-in.f32` (default on; `--no-head-rows` /
  `SUSHI_STEP5_HEAD_ROWS=0` disables; `SUSHI_STEP5_CAPTURE_LEAN=1` for lean mode). Refuses quantized KV,
  `--tokens != 1`, `--hidden-out`, imatrix, template, `--mtp`, or non-zero wired margin.

### Mistral 5 calibration capture (`src/mistral5/mistral5_calib_capture.zig`)

`--layer-major --tokens 1 --no-template` on a resident Mistral 5 checkpoint streams per-layer routed inputs and Fisher
energies per prefill chunk into `calib_meta.json` (committing `tokens`, `windows`, and `fisher`), `mlp-in-LL.bf16`,
`routes-LL.u32`, `weights-LL.f32`, optional `mtp-in-00.bf16` / `mtp-routes-00.u32` / `mtp-weights-00.f32` (when `--mtp`
is enabled), and `head-in.bf16` (unless `--no-head-rows`). Resumable by truncating binary streams to `calib_meta.json`'s
committed token count.

## Bundled four-prompt screen & standard reading

```sh
SUSHI_ENABLE_TF32=0 sushi kld capture --model "$TEACHER_MODEL" --prompts standard4 \
  --out teacher-standard4 --tokens 512 --no-template --kv-quant off
sushi kld compare --model "$STUDENT_MODEL" --fixture teacher-standard4 \
  --json comparison.json --kv-quant off
```

- `standard4` is a quick 4-prompt screen (2 code, 2 prose), not a release verdict.
- **Standard reading:** 16 prompts × 512 tokens, scored **to first EOS**.
- **Rounding-flip noise floor:** differences `< ~1%` on a single pack are inside the deterministic 1-ulp bf16
  rounding-flip floor (measured `-0.5%..+0.55%`); always compare arms on the same binary.
- **NAX vs SIMD policy:** NAX and SIMD accumulate in different orders and produce slight KLD differences. Provided a
  NAX kernel passes its f32 parity test, this delta is accepted hardware noise, not a regression.

<a id="teacher-path"></a>
## Lossless teacher rules

- Teacher captures add **no quantization** of their own (`--kv-quant off`; FP8 trunks decode to BF16/F16 or run native
  FP8 without affine requantization; Qwen GDN state/gate stay f32, `qwen38-flash-next-bf16-gdnf32-v1`).
- Say "original checkpoint through path X", never "bf16 teacher", unless the checkpoint is BF16.
- `SUSHI_NGRAM_BF16_DIR=<hf checkpoint>` serves a Flash-Next pack with the source BF16 n-gram table to isolate PLE
  quantization loss.

<a id="release-gate"></a>
## Release gate

Each release scores the gate packs with `sushi kld compare --tokens 512 --ctx-size 8192`, read to first EOS, holding
within `~1%` of the previous release (public pack cards use the [8-category reading](#eight-category)):

| Pack | Fixture | Flags | 1.5.0 | 1.5.1 | 1.6.0 | 1.7.0 | 1.7.3 | 1.7.4 | 1.8.0 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw | `qwen38-flash-next-bf16-code8-prose8-16x512` | `--kv-quant 8` | 0.065924 (91.94%) | 0.065924 (91.94%) | 0.061834 (92.30%, rev 2.0) | 0.061793 (92.48%) | 0.061793 (92.48%) | · (moved to 4bpw) | · |
| Qwen3.8-Flash-Next-Sushi-STQ-4bpw | `qwen38-flash-next-bf16-code8-prose8-16x512` | `--kv-quant 8` | · | · | · | 0.031214 (94.42%) | · | 0.031214 (94.42%) | 0.031214 (94.42%) |
| DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw | `deepseek-v41-flash-1017-native-v1` | — | 0.223124 (85.49%) | 0.209123 (86.84%, rev 2.0) | 0.210305 (86.46%) | 0.210682 (86.38%) | 0.210682 (86.38%) | 0.209273 (86.78%) | 0.209273 (86.78%) |

Notes: Qwen = 7061 positions, DeepSeek = 7533 positions. Both packs moved to pack revision 2.0 between 1.5.0 and 1.6.0;
1.7.0+ runs on Sushi Cooler matching MLX within `< 0.7%` (noise floor).

<a id="eight-category"></a>
## Eight-category reading

16 prompts × 512 tokens across 8 categories (2 prompts each: `code`, `math`, `reasoning`, `design`, `wikitext`,
`multilingual` across 8 scripts, `story`, `stem`). Stored as `prompt_ids` (chat template with thinking on for
math/reasoning/stem, off for code/design/multilingual/story; raw WikiText-2 for wikitext; non-wikitext prompts are
original and n-gram clean vs calibration/tune corpora). Rank packs on the position-weighted `all` row; summarize
compare JSONs with `tests/kld_by_category.py [--csv-dir DIR] <compare.json>...`.

## Lossy expert pick (`--expert-pick-tolerance`)

- **Qwen4 (Sushi-2bpw, 20 GiB cache, kv8, 16×128 vs exact routing):** tolerance `0` -> KLD `0` (100% top-1, 81.6% hit);
  `0.2` -> `0.0216` all / `0.0298` first-EOS (94.5% top-1, 83.2% hit; GPU pick matches host to 9 digits); `0.3` ->
  `0.0264` all / `0.0355` first-EOS (93.7% top-1, 83.8% hit). Repetition: distinct 4-grams `0.997–0.999` across 48 runs.

## Model-specific KLD tables

- Flash-Next (16×512): [qwen4-kld](qwen4-kld.md)
