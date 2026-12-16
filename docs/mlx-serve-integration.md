# mlx-serve integration: the engine dylib

mlx-serve runs Sushi one way: it loads `libsushi_engine.dylib` into its own process as an engine. Nothing else couples
the two repos: mlx-serve vendors no Sushi source, runs no `sushi` child process and pins no Sushi commit; it takes a
release tarball and checks it against the tarball's `.sha256`.

## Build and release

`zig build engine-dylib -Doptimize=ReleaseFast -Denable-mlx=false -Darchs=qwen4,dsv41,hy4flash` builds
`zig-out/lib/libsushi_engine.dylib` (an MLX build is refused by name). The release ships it in the CLI tarball's `lib/`,
beside `sushi.metallib` and the webp libraries it reads, under the tarball's licenses, signature and notarization
(`tests/test_release_workflow_gates.sh`). It links no MLX and exports one symbol, `mlx_serve_engine_v1`: mlx-serve's
engine table, version 1 (its `src/abi/engine.zig`), whose layouts `src/engine_abi.zig` vendors and pins by test. It
finds `sushi.metallib` beside its own image (`metallib_path.imagePath`), not beside the host's executable.

## The table

- `probe`: the pack's config parses, its model type is one a host may route (`registry.guest_model_types`: the
  built archs whose registry line is marked `guest`) and it loads on Sushi Cooler (`cooler_side.sideOf`), as the dylib
  links no MLX: a GLM pack, or a Qwen pack in a format Cooler does not run, is refused with the reason.
- `load_bytes` is 0: Sushi bills its own load at `open` (`[preflight]`) and refuses one that does not fit by name, so
  the host frees no room for it.
- `open` runs `sushi --serve --model <dir> --no-vision --timeout 0 [--ctx-size <context>] [--max-concurrent <n>]` on its own thread with no
  listener, its log in `~/.sushi/logs/sushi-engine.log` and the host's SIGINT/SIGTERM left alone
  (`ServerConfig.hosted`), ignoring `~/.sushi/model-settings.json`, and returns once the model serves: the pinned context,
  `max_concurrent` and the EOS ids.
  One model per process; a second `open`, concurrent or not, is `busy`. A refusal on the way (a pack it cannot read,
  a wired limit the host's own models already fill) returns `error.RefusalLogged` where the CLI exits: `open` fails,
  naming the log that holds the reason, and the host lives on.
- `submit` resolves the job a streaming `/v1/completions` of token ids does (`completions.idsJob`) and reads its slot
  on a thread of its own, so the scheduler, kernels, speculative arms and memory admission are the server's. Events
  reach the sink from that thread (`own_thread`); `no_drafts` turns the drafter and MTP off. A failure reaches the
  host under the names it quotes: a prompt past the context is `PromptPastServedContext` with its tokens and the
  context, a prefill that does not fit `PrefillDoesNotFit` with the bytes needed and available.
- Caps: penalties, batches, drafts, prefix cache. The host owns the tokenizer and template; a request that needs
  logprobs, logit bias, grammar, a think budget, a tool gate or an image is refused by name.
- `cancel` cancels the slot (within 50 ms in a prefill); `close` cancels every request, waits for them, ends the serve.

## Open gaps

A host with library validation loads the dylib only under its own signature or with validation off. `open` reports no
load progress (`Host.progress`), and a request's `cache` hint is not read.
