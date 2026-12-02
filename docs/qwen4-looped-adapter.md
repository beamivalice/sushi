# Looped (`gated_workspace`) Qwen3.8-Flash-Next packs

A looped pack keeps the base weights frozen and ships a small pre-folded adapter that makes the middle layers run
more than once. This document covers how the engine loads such a pack, the invariant each extra pass holds, how it
is validated, and the deliberate limits.

## Enabling the loop

The adapter follows the engine-wide loop contract (`loop_spec.zig`, `ModelConfig.loop`):

- `<model-dir>/loop/loop_adapter_mlx.json` (baked), or
- `--loop <dir>` pointing at the adapter directory (e.g. `<pack>/mlx/default_t2`), or
- `loop: true` / `loop_depth` in `model-settings.json`.

Looping is off unless requested: an inactive load probes nothing and allocates nothing. The arch declares
`supports_loop` in `qwen4_flags.zig`, so `--loop`, `--loop-depth`, `--loopcd-omega` and `--loopcd-ref` are accepted.

`model_load/settings.zig:stampLoopAvailability` reads the MLX manifest's `num_passes`/`core_start`/`core_end` before
the bills run and stamps `loop_core_start/end` and `loop_extra_layers = (depth-1) * (core_end - core_start)` on the
config. The bills then size every per-slot state block and KV cache for both passes: `attnCacheLayersBilled` and
`linearLayersBilled` feed `kvBytesPerToken`, the QSA terms, `ssmCheckpointBytes`, `kvPerTokenLayerCount`, the Qwen
head terms and the disk/commit terms. `attnCacheLayerCount()` stays the physical count.

The adapter ships `loop_adapter_mlx.{json,safetensors}`: the workspace entry (`entry_a_t`, `entry_b_t`, `gs_tanh`,
`gm`, norm weights), per-pass `one_plus_dkappa`/`gamma` mixers, per-pass LoRA pairs, coda LoRA and the LoopCD omega.
Nothing is applied by algebra at run time; the export already folds the pass/horizon gates.

## Execution

Visit plan: prelude `L0..core_start-1` once, the core `[core_start, core_end)` `T` times, coda `core_end..` once.
Pass 0 is the frozen base. The reference wiring is:

1. `anchor` = the stream entering the core on pass 0 (after the prelude's last layer).
2. Pass 0's core exit is `s_0`; `s_prev = s_0`.
3. Each extra pass `p`: `h = applyWorkspaceEntry(p, anchor, s_prev)`, then for every core layer
   `h = applyMixer(p, layer, h, s_prev)` before the layer, then the layer with its LoRA deltas; after the pass,
   `s_prev = h`.
4. Before the coda, `LoopCD-Hidden` extrapolates from the last pass's exit against `s_0` (this release implements the
   `prev` reference; `omega = 0` is the identity).

Per-slot state:

- One contiguous block: the backbone's entries ++ `loop_extra_layers` entries for the extra passes. Checkpoints,
  restores, QSA-history handoff, reset and the cancelled-prefill path cover the whole slice.
- KV cache holds `num_hidden_layers + loop_extra_layers` layers; a pass `p >= 1` writes full-attention KV at
  `layer + num_hidden_layers - core_start` (`ForwardCtx.cache_layer_offset`), then the offset is cleared for the coda.
- Every allocation that carries per-layer state (`Trunk.cache`, `Trunk.ssm_entries`, scheduler slots, warm/dry
  slots) is sized with the same extra count; a miss here is an out-of-bounds KV write at the first extra visit.

LoRA sites: GDN `in_proj_qkv/_z/_a/_b`, `out_proj`; attention `q/k/v/o`; router `mlp.gate.lora_proj`; shared expert
`gate/up/down`; coda LoRA on `core_end..core_end+coda_lora_layers-1`. During loop visits the fused/stacked/prequant
fast paths are declined where they would bypass the deltas, and the packed `in_proj_a|b` pair gets both rank-16
deltas concatenated on the packed projection.

## Speculative decoding

MTP and DFlash verify through `forwardQwen4VerifyRows`, which follows the same visit plan per row: per-pass entries,
the KV offset, workspace/mixer/LoopCD transitions, and a per-row MoE for loop visits (the grouped verify kernel runs
the base pass only). Partial accepts roll back the whole combined state slice, so the extra pass rewinds with the
base (`QsaHistoryGap` no longer occurs).

Grouped row/padded decode is declined for looped packs (`qwen4_sched.batchArm`): its kernels run the base pass only,
so concurrent slots serialize through the loop-aware single-row forward.

## Validation

- **Zeroed adapter** (`one_plus_dkappa = 1`, every other delta 0) at `T = 2` produces a byte-identical token stream to
  `T = 1` at temperature 0 (128 tokens), so the plumbing adds nothing when the adapter is zero.
- **Real adapter**: `SUSHI_LOOP_MODEL=<pack> zig build test -Dmodel=qwen4 -Dtest-filter="qwen4 loop"` compares the
  workspace entry, a mixer and a LoRA site against an f64 reference at the real dimensions (rel-RMS < 5e-3) and
  asserts the billed layer counts.
- **MTP**: 32-token run at depth 1-2, 77.3 % per-draft acceptance, 29.1 tok/s on an M1 Max; no rollback errors.
- **Bills**: env-gated assertions on `loop_extra_layers`, billed attention layers, KV bytes/token and checkpoint
  bytes.

Measured on an M1 Max (MLX engine, 128 generated, temp 0, same prompt): `T = 1` 31.0 tok/s vs `T = 2` 17.5 tok/s
decode; the extra pass costs the second core visit plus the mixer/LoRA graph.

## Not in this PR

- A grouped (multi-row) looped decode kernel; looped packs serialize decode.
- `loop_cd_ref = "first"`; only the `prev` reference is written (equal to `first` at `T = 2`).
- Depths other than the export's trained passes: the loader refuses `--loop-depth` that differs from `num_passes`.
- Token-level parity against the Python reference on a Sushi STQ pack; validation is f64 per-op parity plus the
  end-to-end invariants above.
- Ringed archs (`swaRingTokens() > 0`) do not scale their ring bill by the loop's extra layers; no looped ringed
  family exists today.
