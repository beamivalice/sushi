# Inkling-2 (`inkling2`)

## Status

Functional end to end. The trunk loads from safetensors (`inkling2_load.zig`), the forward runs on GPU ops
(`inkling2_ops.zig` primitives chained by `inkling2_forward_ops.zig`), the STQ routed experts stream from the pack
one layer at a time (`inkling2_experts.zig`, `inkling2_real.zig`), and `sushi serve` serves completions and chat
through the registry (`arch.zig`, `inkling2_chat.zig`, `inkling2_reply.zig`). The decode state is module-owned
(`ownsModuleDecodeState`), so one load serves a single request at a time.

Validated against the CPU oracle on the tiny config (`fixtures/inkling2_small.json`): prefill and incremental
decode match `inkling2_ref_model.zig`.

Validated on real output (2026-12-09) with the rebuilt expert pack (`-v2`, gate/up taken from the interleaved
rows of `w13`): greedy from "The capital of France is" gives " Paris. It is a beautiful city with many famous
landmarks", "1, 2, 3, 4, 5," gives " 6, 7, 8, 9,", and "La capital de Puerto Rico es" gives " San Juan. La capital
de la República Dominicana es Santo". The first pack split `w13` in halves, which pairs gate/up wrongly and yields
nonsense: use the `-v2` pack.

## Files

One line per file of `src/inkling2/`:

- `arch.zig` — the arch's one public face: registry slots (config, chat, load, media, drafter, prefix, bill), `init`
  (trunk + experts), `forward`, module-owned decode state, expert-stream traits.
- `arch_tests.zig` — the list of test files, read by `src/tests_inkling2.zig` as text.
- `build_roots.zon` — build option `inkling2-generate` (the offline generator).
- `fixtures/` — the tiny config (`inkling2_small.json`), the release chat template and pre-tokenizer.
- `inkling2_census.zig` — tensor census of the release (1,854 tensors) mapped to loader roles; refuses unknown names.
- `inkling2_chat.zig` — chat face: effort words, the release template, the o200k pre-tokenizer.
- `inkling2_cli.zig` — the offline generator CLI: `inkling2-generate <model_dir> <pack_dir> <max_new> <prompt...>`.
- `inkling2_config.zig` — `config.json` parse and refusals (MLX-free).
- `inkling2_experts.zig` — STQ expert pack: per-layer `pread` into a Ragged, full-layer and subset loaders, the
  routed softcapped MoE combine.
- `inkling2_fixtures.zig` — committed reference fixtures (MLX-free).
- `inkling2_flags.zig` — launch face: words for `--think`.
- `inkling2_forward_ops.zig` — prefill and decode as graphs of the ops primitives, in the oracle's layer order,
  with the dense-MoE and the STQ-MoE paths and the decode `GpuState`.
- `inkling2_load.zig` — trunk weight loader: non-expert `model.llm.*` tensors from safetensors into MLX arrays.
- `inkling2_media.zig` — media slot: text only, no tower claimed.
- `inkling2_ops.zig` — the GPU primitives: shortConv, dynamicConv, l2Clip, depthAttend, softcapSwiGLU, route,
  attention, each checked against its oracle op.
- `inkling2_real.zig` — real-config bridge (`refConfig`, `gpuWeightsFromTrunk`), the greedy `generate`, the
  profiler, and the opt-in real-weights tests.
- `inkling2_ref_attn.zig` — CPU oracle: one layer's attention (local/global, relative bias, sinks, gate).
- `inkling2_ref_model.zig` — CPU oracle: the whole forward, prefill and incremental decode.
- `inkling2_ref_ops.zig` — CPU oracle: the plain ops (convs, l2 clip, depth attention, softcapped SwiGLU, routing).
- `inkling2_reply.zig` — rewrites Inkling-2's special-token stream into Qwen-style THINK / text / TOOLCALL blocks.
- `inkling2_sched.zig` — scheduler face: batches nothing, every slot ticks alone.

## Running

Serve (the pack comes from the env, the model dir from the flag):

```sh
SUSHI_INKLING2_PACK=/Volumes/Modelos/Inkling-2-Small-Sushi-STQ-2.0bpw-expertos-v2 \
  sushi serve --model /Volumes/Modelos/Inkling-2-Small
```

Offline tool (raw prompt, greedy): `zig build -Dinkling2-generate=true` produces `zig-out/bin/sushi`, run as
`sushi <model_dir> <pack_dir> <max_new> <prompt...>` (`inkling2_cli.zig`).

Env vars: `SUSHI_INKLING2_PACK` (required: the STQ expert pack directory), `SUSHI_INKLING2_REAL` (opt-in: the
real-weights tests, ~16 GB trunk + 137 GB experts, ~4 min), `SUSHI_INKLING2_PROFILE` (times the decode phases).

## Performance today

Prefill ~20 s for a short prompt; decode ~1 token/s warm. Of one token, ~70% is building the picked experts'
Ragged (`pread` + upload from the pack); the STQ kernels themselves are 6%. Tried and rejected: a host byte cache of
the picked experts (the pack is already in the page cache) and a GPU-resident per-expert cache rebuilt by concat
(slower on misses).

## Known limits / next

- Expert streaming is bolted onto the arch; it should go through sushi's expert-streaming infrastructure.
- No custom Metal kernels: every op is a graph of standard MLX ops.
- No prefix cache, no batching (the scheduler ticks every slot alone), no MTP drafter.
- The resident-load bill is a measured constant: ~16 GiB trunk + ~3 GiB (one-layer expert cache margin), no MTP.

## References

- SGLang's Inkling model (the source of truth for the forward): `inkling_common/`, `configs/inkling.py`,
  `configs/inkling2.py`, kept outside the repo.
- The CPU oracle in `src/inkling2/`: `inkling2_ref_ops.zig` (short and dynamic conv, l2 clip, depth attention,
  softcapped SwiGLU, routing), `inkling2_ref_attn.zig` (local/global attention with relative bias, sinks and gate) and
  `inkling2_ref_model.zig` (the whole forward, prefill and incremental decode). The GPU forward is held to it.
