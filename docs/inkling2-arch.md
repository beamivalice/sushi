# Inkling-2 (`inkling2`)

Status: registered, forward not ported. `inkling2` is an arch of the registry (`src/arch/registry.zig`, `guest =
false`): its config parses (`inkling2_config.zig`, the release geometry in `fixtures/inkling2_small.json`) and its chat
face serves (`inkling2_chat.zig`, `inkling2_reply.zig`), but `init` refuses every load and `forward`/`lmHeadForDraft`
return `error.Inkling2NotPorted`. Text only: the `media` slot claims no tower. No drafter, no prefix codec, no own bill
terms yet.

## Reference

- SGLang's Inkling model (the source of truth for the forward): `inkling_common/`, `configs/inkling.py`,
  `configs/inkling2.py`, kept outside the repo.
- The CPU oracle in `src/inkling2/`: `inkling2_ref_ops.zig` (short and dynamic conv, l2 clip, depth attention,
  softcapped SwiGLU, routing), `inkling2_ref_attn.zig` (local/global attention with relative bias, sinks and gate) and
  `inkling2_ref_model.zig` (the whole forward, prefill and incremental decode). The GPU forward is held to it.

## Tests

`zig build test -Dmodel=inkling2` (the `inkling2` domain, root `src/tests_inkling2.zig`) runs `arch.zig`'s tests;
the oracle and the chat face run in the host tier (`zig build test-host -Dtest-filter=nkling`).

## Herramienta offline

Generador offline (prompt crudo, greedy): `zig build -Dinkling2-generate=true` produce `zig-out/bin/sushi`, que se
corre como `sushi <model_dir> <pack_dir> <max_new> <prompt...>` (`src/inkling2/inkling2_cli.zig`).
