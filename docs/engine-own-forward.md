# The engine of our own (`src/tensor/`)

The engine of our own ships as **Sushi Cooler**: users read that name in the settings page, `--help`, the load line and
the release notes; the code and these internal docs keep their names.

Sushi Cooler runs decode, prefill, vision, and sampling on our own Metal queue (`src/tensor/`) instead of MLX's,
behind `src/mlx.zig` so shared trunk and model code speaks the same stream seam: the stream a call carries says which
side runs it. **Hy4-Flash** is Cooler-only (no MLX arm), **DeepSeek-V4.1** and **Qwen3.8-Flash-Next** (STQ and BF16
without `--drafter`) default to Cooler across every forward, and **GLM-5.3** plus unsupported **MiMo-V2.6** stay on
legacy **MLX**, which is frozen in `1.x` and **scheduled for removal in Sushi 2.0** ([hy4-parity](hy4-parity.md#matrix),
[flags](flags.md)).

## Where it serves

One decision at the load for every arch, `cooler_side.sideOf` / `cooler_side.onEngine`, which the bills ask too; the load
line names the side and, on MLX, the reason (`cooler_side.Side`: `.engine`, `.mlx_no_engine`, `.mlx_by_flag`,
`.mlx_by_setting`, `.mlx_gap`, `.mlx_in_test`). Where an arch carries a `1.x` MLX fallback, a user opts out up front,
never per forward: `--ds41-mlx-engine` / `ds41_cooler: false` (DeepSeek-V4.1) and `--qwen-mlx-engine` /
`qwen_cooler: false` (Qwen3.8-Flash-Next) — both wired to the settings page's `"Use Sushi's Cooler Engine instead of MLX"`
checkbox, ticked by default — move every forward of that arch to legacy MLX at the next load (the flag outranks the
settings file; both opt-outs are temporary in `1.x` and removed in Sushi 2.0). **Hy4-Flash** declares
`cooler.opt_out = null` and has no MLX arm to opt out to. There is no fallback after a start: a forward of the engine
that fails is the request's error.

Decode, prefill (every chunk width), vision, and sampling all follow the load's side (`cooler_side.onEngine` /
`Model.onEngine()`): a pack on Cooler runs every forward on Cooler, and a pack on legacy MLX runs every forward on
MLX.

| pack and GPU | forwards on the engine |
|---|---|
| **Hy4-Flash** (`hy4flash`), STQ or BF16 release, any GPU | **Cooler-only** (`.opt_out = null`, no MLX arm): every forward — decode, DFly2 draft and verify, every prefill chunk, vision tower, and sampling; NAX arms on M5, SIMD arms on M1–M4 |
| **DeepSeek-V4.1** (`dsv41`), STQ or the release's own FP8 trunk and MXFP4 experts, any GPU | every forward by default (legacy opt-out `--ds41-mlx-engine` / `ds41_cooler: false`): decode, DSpark draft and verify, every prefill chunk (wider than 16 rows or not), vision tower, and sampling; on M5 the NAX arms, on M1–M4 the SIMD arms of the same kernels and stock tiles |
| **Qwen3.8-Flash-Next** (`qwen4`), STQ or BF16 checkpoint without `--drafter`, any GPU | every forward by default (legacy opt-out `--qwen-mlx-engine` / `qwen_cooler: false`): decode, MTP draft and verify, every prefill chunk, Qwen3-VL vision tower, and sampling; `qwen4_cooler.coolerGap` routes non-STQ/BF16 (affine/MXFP4) checkpoints and `--drafter` (DFlash2) loads to legacy MLX |
| **GLM-5.3** (`glm5`) and unsupported **MiMo-V2.6** (`mimo2`) | none (`cooler` undeclared): stay on legacy **MLX** (frozen in `1.x`, scheduled for removal in **Sushi 2.0**) |

The release's own layout reaches two ops an STQ pack does not, both MLX's plans on `sushi.metallib`'s kernels
(`tensor/quantized.zig`): `quantized_matmul` in `mxfp8` (every trunk linear, the grouped output projection as a batch
of weights) with the vector, quad, wide, split-K and tile plans MLX picks by rows, and `gather_qmm` in `mxfp4` (the
routed experts: `gather_qmv` for a decode row, the tiles for many rows a pick, and the sorted `gather_qmm_rhs` with
`gather_mm_offsets` for a wide chunk). On the tiny release-layout fixture (`DSV41_TINY`) a Cooler load asks nothing of
MLX from load to unload; it gave the MLX route's logits and DSpark tokens at each round-width mix when it was proven,
and a small expert cache now gives the cached load's bytes. A verify wider than one row takes other product plans
than a one-row step on either route, so greedy tokens on that random model depend on the round mix.

Qwen's BF16 checkpoint reaches the dense gathered product (`tensor/gather_mm.zig`, MLX's `gather_mm`): `gather_mv` for
a single row per pick (`m == 1`, both kernel orientations), held to MLX's bytes. Multi-row dense products (`m > 1`) and
MLX's sorted one-row kernels (`gather_mm_rhs`) are refused by name: no caller asks for them, since every dense expert
caller dispatches one row per pick (`m == 1`) and MLX's dense sorted path gives wrong rows (`gatherExpertMm`).

The vision tower of an image request on any Cooler load (DeepSeek-V4.1 `dsv41_vision.zig`, Qwen3.8 `qwen4_media.zig` /
`qwen_vision.zig`, and Hy4-Flash `hy4_media.zig` / `hy4_vision.zig`, warmed by `warmEngine`) runs on the engine whole:
the table's `quantized_matmul`, attention, and `erf` / GELU rows. DeepSeek and Qwen requantize BF16 tower weights to
affine 8-bit in groups of 128 at load (`stock.quantize` unless `--vision-bf16`), whereas Hy4-Flash serves its vision
weights as stored (BF16 or `vision_quant` affine codes); the built weights are the engine's tensors, not imports.

A forward that splices image rows runs on the engine across all three Cooler architectures (on DeepSeek also while a
DSpark verify is open after a failed round), with no op on MLX. On DeepSeek, an image row takes the non-queued route (a
routing bias read row by row, the Engram write masked by row), whose pipelines a load with the image bias warms at
every decode width and at a prefill width (`dsv41_model.warmOwnImages`).

A wide chunk asks nothing of MLX: the slabs, their views and the union workspace of a spilled route are the engine's
own on a Cooler load.

A DSpark round's verdict, greedy or sampled, is decided on the engine wherever its verify ran there.

## Speed against MLX

Qwen3.8 STQ 2.75bpw, the decode-forward meter (`SUSHI_DECODE_FWD_UBENCH=30`, `_S=1,7`, `_KV`), M5 Max, AC, one boot an
arm in one session, ms a forward (one row; seven, a verify):

| keys | Cooler before | Cooler | MLX |
|---|---:|---:|---:|
| 4,096 | 16.4 / 32.5 | | 16.2 / 33.2 |
| 131,072 | 33.3 / 58.7 | 16.4 / 37.2 | 17.4 / 34.7 |

- "Before" built each full-attention layer's dense KV pair every forward, whole range, unread past the indexer's budget
  (`affine_dequantize` 25 a forward at 382 µs each, and the strided triples' copies ahead of it, at 131k).
- A verify still grows 4.7 ms from 4k to 131k on Cooler against 1.5 ms on MLX: open.

Release bench (`tests/bench.sh --tokens 256`, `--ssd-budget-gb 108 --ctx-size 1000000 --max-tokens 128000`), M5 Max,
AC, DeepSeek-V4.1 STQ 1.75bpw, decode tok/s, median of 3. MLX: the same tree with decode on MLX (the host overhead
patch in), two sessions on 90c83d71 and 537e8e91. Engine: two runs of this change on 84f901ad, one session.

| rung | code MLX | code engine | prose MLX | prose engine |
|---|---:|---:|---:|---:|
| 4k | 99.5 / 101.2 | 97.5 / 97.5 | 55.8 / 55.9 | 55.2 / 55.1 |
| 8k | 101.8 / 102.9 | 97.9 / 102.5 | 60.4 / 59.8 | 59.1 / 58.7 |
| 16k | 79.9 / 80.5 | 77.2 / 76.1 | 51.3 / 51.5 | 51.6 / 51.5 |
| 32k | 89.9 / 90.3 | 86.7 / 86.3 | 52.4 / 52.1 | 51.5 / 51.4 |
| 64k | 85.1 / 83.2 | 83.5 / 82.4 | 52.4 / 49.9 | 49.8 / 49.2 |
| 128k | 74.9 / 75.0 | 77.5 / 75.1 | 54.8 / 54.8 | 50.6 / 49.9 |

- The arms are from different sessions, so a gap under about 4% is not decided: the same MLX arm read 87.2 to
  101.2 at code 4k across sessions. Prose at 128k is behind by 8% in both runs.
- A greedy request gives the same tokens on both sides, and prefill was MLX's on both in this bench.
- While decoding, the server takes 19% of one core against 32% (prose) and 10% against 15% (code).
- The round-cost policy picks row counts from measured times, so two runs of one request can take different
  rounds; compare `[spec-stats]` round mixes before reading a tok/s gap as a kernel's.

The release's own checkpoint (`DeepSeek-V4.1-Flash-1017`, mxfp8 trunk, mxfp4 experts), `--ssd-budget-gb 76`, M5 Max,
greedy 160 tokens, binary of cooler-p4 01b25a4c, one boot per arm in one session (engine, MLX by
`--ds41-mlx-engine`, engine), decode tok/s:

| prompt | engine | MLX | engine |
|---|---:|---:|---:|
| prose (47 tokens) | 6.48 | 6.88 | 7.38 |
| code (57) | 6.47 | 6.41 | 7.11 |
| copy (88) | 7.58 | 7.26 | 7.72 |
| 4,856 tokens, three 2048-row chunks | 6.96 (prefill 161) | 6.64 (163) | 7.10 (166) |

- Every reply is the same bytes in all three boots; the engine boots ran 0 ops on MLX and compiled nothing after the
  load. The two engine boots differ by up to 14%, more than any engine-MLX gap: parity.

## A prefill chunk on the engine

A chunk of any width goes through the engine (`forwardDsv41With`), a state-only chunk (`extendState`) included. On the tiny STQ fixture a chunk of 17 to 513
rows, a prompt cut in chunks with restore points between and state-only chunks, and the decode after it give MLX's
restore-point digests, last-row logits and tokens. What the wide path reached that decode does not: `abs`, `logaddexp`
(the router's softplus) and an unsigned `floor_divide` (the routed slots' rows). The pack's indexer `weights_proj` is
dense, so `quantized_matmul` is not reached on an STQ pack; the release's layout reaches it (above).

A wide chunk whose experts stream (cache below the pack) cannot hand the GPU the engine's whole open pass at a rate
group's start (`EarlyPlanes.start`, the MLX arm's way): the engine encodes each op into the pass as it is called, so the
groups not yet filled would go with it, where MLX evaluates only the planes asked for. The test with a stalled fill on a
three-expert cache (`DSV41_STQ_TINY`) is the guard; a cache holding every expert never reaches the route.

The engine enforces the rule: a slab being filled is marked (`fill_marks`, set at `PageSlab.tryBeginFill`, cleared at
`publish`), and `commitPass` drops a pass that binds any marked bytes and fails with `ReadsFillingSlab`. With no fill in
flight the check is one atomic load per commit; with one (the prefetcher's) it is one lock and a compare per bound
range. The bytes compared are the ones a bind reads: a slab the engine wraps is one store that all its views share, so
a pass records the range of each view it binds (`pass_mapped`, `Tensor.reach`), and a fill of one part of a slab does
not refuse a pass that reads another. A refused pass never runs, so the buffers it bound stop waiting for it
(`refuseFillingReads` sets their last pass back by one): left waiting, a freed buffer could not leave the pool until a
later pass ran, and a request whose first buffer needed that room was refused for good.

The engine's wide chunk reads its experts group by group (`rate_groups.moePrefillStaged`, beside the MLX arm's
`...Early` functions, which are untouched; `StqStream.applyScored`):
`Engine.stageScales` first, then `stageGroup(g)` just before the chain encodes group g's gate and up planes, which it
hands to the GPU at once, so the GPU runs group g while the host reads group g+1; `stageEnd` publishes and leases. The
route marks the ranges each stage writes (`Staged.marks`, one covering range per stage and slab, in `fill_marks`)
instead of the slabs whole, so the guard lets a pass bind a group that has landed and still refuses one that binds a
group still being read. `StqStream.stage_on_engine` (test only) restores the old order, which the guard refuses.
The route hands the open pass to the GPU before each of its reads (`mlx.engine.submit`): the prep and the shared
expert's GEMMs encoded ahead of the first group would otherwise wait in the pass for the SSD
(`StqStream.held_at_read` counts dispatches a read found unsubmitted; a served route leaves it 0).

The load also runs the wide forwards a prompt reaches (`warmWide`: a full-width state-only and head chunk, head chunks
whole, part and not at all on the GEMM tiles, the held-back tail, one chunk per pick-sort size and one per
compressed-row count under 17), so a request compiles no kernel; on Cooler loads `dsv41_model.warmKernelsFor` skips
MLX prefill completely (`if (m.onEngine() and scope == .mlx) return;`), and vision forwards warm and run on Cooler.

All three Cooler architectures (`dsv41`, `qwen4`, and `hy4flash`) now serve on `bills.ledgerArch` (`ledgerTerms` in
`dsv41_bill.zig`, `qwen4_bill.zig`, and `hy4_ledger.zig`) with pre-allocated static plan arenas (`dsv41_plan.zig`,
`qwen4_plan.zig`, `hy4_plan.zig`) and `arch/cooler.zig` `restCap == 0` (`dsv41_serving.zig` skips `dsv41_borrow`
whenever `m.plans != null or self.config.static_ledger != null`, keeping `dsv41_borrow` only for legacy MLX /
non-ledger paths). *(Historical pre-ledger finding: before the static plan arenas, splitting state growth to MLX under
a removed `forwardCapMlx` helper under-capped the pool by 0.18 GB at 225k tokens and 0.58 GB at 1M, and non-ledger warm
forwards ran under `warm_budget` / `splitOf` so an under-billed forward failed the load with `PoolOverBudget` instead
of a Metal OOM in a request.)*

A ranged route builds its bank on the engine once stage 0 has landed (`Engine.stageBank`, called through
`FillStages.scales`): the union's slab views (`rate_groups.rowsView` slice and reshape) are engine ops over the slabs,
and the scale concatenation (`concatAxis0`) is one dispatch that reads the landed scales. The old
route and the MLX arm still build the bank at prepare time.

## The seam

- **The stream decides the side.** An op on `engine.stream()` runs on the engine; an op the engine lacks is refused
  by name (`[engine] <op>: ...`), never handed to MLX. An op on an MLX stream runs on MLX.
- **An entry takes MLX's dtype rule from `dtype_rule.zig`** (the cast to `at_least_float`, a sum's or a scan's output
  type, an affine product's promotion), never one of its own; a dtype the engine refuses is named through
  `core.refusing`, and lint rule `refusal-unnamed` holds it.
- **`engine.active`** is on while a forward of ours runs. An MLX stream inside it is refused by name
  (`an MLX stream inside a forward of the engine`): a stray stream would silently move work back to MLX.
- **`engine.enabled`** turns on at the first load whose decode the engine serves, before that load's first kernel
  is made, and stays on for the process. Off, every call is mlx-c's and no kernel is recorded, so an arch that does
  not use the engine runs the code it ran before; after such a load a later model's calls pass one test of their
  arguments more on the way to mlx-c.
- A handle of ours is a tagged pointer (low bit set); the makers that take no stream (a host array, a vector) make
  engine objects while `active` is on.
- **A host array can be refused.** MLX's maker never fails; the engine's hands back an empty handle when the pool
  refuses the buffer, which unchecked crashed at the next shape read or reached MLX as a call at rest. Code a Cooler
  load runs makes them with `mlx.newData`/`newInt`/`newFloat`/`newBool` (`host_side.made` in the EXL3 module), which
  return `error.HostArrayRefused`; lint rule `host-maker-unchecked` holds it, and `mlx.shapeOf` reads a rank it
  checks. The contract's pool sweep refuses each pool ask site of a request, at its first and last ask: the request
  fails by its error and the next one says the same tokens, with the engine's pool as it was.
- **A best-effort path never declines on the engine.** MLX-side fallbacks that drop a feature on a failed launch (the
  MTP coarse rerank's build and shortlist) return the error on the engine's stream, so a refusal fails that request or
  load and never leaves later ones on a different path.
- **A call that takes a handle takes it on every path, an error's too** (`Trunk.spliceVisionRows`): taken only on
  success, each caller owed an `errdefer`, and the warm's image splice had none, so a Cooler load refused there kept a
  pool buffer. A handle such a call takes is made last, just before it.
- **An array a checked call filled has an owner before the next `try`** (an `errdefer`, a hand-off, an owner's slot):
  a later failure leaves it in the pool for the process. So does one a local took out of its owner's field
  (`applyQsaHistoryAt`'s `own`, which an SSD restore refused mid-overlay kept). Lint rule `array-unowned-across-try`;
  pinned by the contract's `speculative rows failed at any checked MLX call site ... at its first call or its last`
  and `a served Qwen takeover turn refused at each pool site it reaches, under a roomy and a tight RAM budget ...`.
- A kernel, its config and its lists of names made while the engine is on are objects of the engine's (tagged
  handles), so making and filling them calls nothing in mlx-c. A module keeps the kernels and configs it builds and
  may launch one on MLX's side later: MLX's kernel and config (the twins) are made at that first launch, the config
  filled in the order its maker filled it, and a config's twin is dropped when its outputs or template values change
  (a new grid or threadgroup is passed on to it). A config that cannot hold an output or a template argument refuses
  it by name. A kernel or config MLX made (the engine was off; a test turned it on later) is still mirrored as filled.
- **A launch finds its pipeline without building the instance key** (`[engine] since load:` counts the keys built;
  a decode forward, a draft and a verify round build none once they have run). Two layers: a mirrored config that
  outlives its launch remembers its last pipeline (`Config.last`; cleared by `addOutput` and `addTemplate`, checked
  against the kernel's never-reused id and the inputs' dtypes and passing), and each kernel keeps its last 16
  instantiations, compared field by field (template values, output dtypes, input signature), for the configs the
  DeepSeek kernels make anew on every launch. A launch with more than 16 template arguments takes the key every
  time. A new way to change a mirrored config must clear `last` too.
- **`mlx.calls` counts every entry into mlx-c from Zig**, the measure of the move off MLX: `mlx.engine.mlxCalls()`
  is the `; N MLX calls` that ends the `[engine] since load:` line. Each mlx-c symbol is declared once in `src/mlx.zig`
  through `counted` (or `routed`, on its MLX branch), which is one relaxed atomic add and the call; atomic because
  the gauge sampler and request threads call MLX beside the inference thread. A call the seam answers on the engine
  is not counted; a call the engine itself makes into MLX (an import, a retired import's free) is. An empty
  handle (`mlx_array_new`, `mlx_stream_new`, `mlx_device_new`, `mlx_string_new`, `mlx_device_info_new`) is a zero
  `ctx` made in Zig, no call. It cannot see MLX's own threads, work before the load, or the Metal objects MLX already
  made. Another file declaring an `mlx_*` extern fails the `mlx-extern` lint; an address of the library for `dladdr`
  is `mlx.libraryAnchor()`, never a wrapper's address. A request on each tiny fixture makes no call into mlx-c
  (the contract's `a Cooler load's request and unload ask nothing of MLX`).
- **A Cooler load, its requests and its unload ask nothing of MLX, pinned phase by phase** (the census test in
  `dsv41_generate_test.zig`: the load, a greedy and a seeded request in rounds, serial steps with a penalty, a restore
  point captured and restored, a step after it, an image prompt, the unload; the SSD tier has its own test, with the
  restored state compared byte for byte). Every row is zero calls, and a change that adds one fails it.
  `SUSHI_DSV41_CENSUS_TRACE=1` prints a phase's calls by entry point. The free of an empty handle is no call
  (`mlx_array_free` in the seam): mlx-c holds nothing for one. The census counts a load that is not the process's
  first (it opens and closes the pack once before): what a process asks once (the device's description) is its first
  load's, and with that kept out a row reads the same alone and after other tests. The census reads MLX's allocator
  before the load it counts, as a served process does at the end of its boot. Dispatches
  still follow what the process ran before (a 12-token request read 7,336 as a process's only load and 7,017 after
  other loads).
- **A Cooler load holds the engine's scope from its first tensor to its unload** (`engine.hold`, `engine.unhold`,
  counted, so a second load's unload leaves the first one's). One shared scope does a load's engine steps for every
  arch (`arch_cooler.LoadScope`: the engine on, regions wrapped and no earlier cap while `loadWeightsForConfig`
  reads, the hold, no earlier cap and the seal lifted while `arch_life.init` builds; lint `engine-lifecycle`): one arch's step the other
  lacked made a second Cooler load's warm count as late. Its trunk's stream is the engine's (`cooler_side.stream`), so `xfm.s`, `m.s` and
  `Trunk.outStream` are one stream, every host array, scalar and vector made for the load is the engine's wherever it
  is made, and an op that reaches an MLX stream is refused by name instead of lending a tensor. What a held scope
  turned up, each of which had been a call or an import per round or per request: the `-inf` scalar of the greedy
  verify's reserved-token mask (`spec_types.verifyArgmax`), the warm-up's token arrays, an
  image's patch array, the trunk shell's scalar constants. The `[engine] since load` line counts the refusals; a
  served request counts none.
- **MLX's allocator is not asked under a hold** (`mlx.zig`, "MLX's allocator"; `engine.MlxAtRest`). A hold begins
  with MLX's pool emptied and its allocator read once (active, cache, peak, external: five calls), unless nothing has
  changed in MLX since the last such reading (`mlx.changes` counts every call but a reading of the allocator or the
  device): then the reading still holds and no call is made. A served process reads at the end of its boot
  (`mlx.noteAllocator`), so its Cooler loads ask nothing; a load after an MLX-route model reads once more. Nothing of
  MLX's is made or freed under a hold, so the readings stay true to its end and the seam answers with them on any
  thread: the gauges, the bills, a request's headroom. A pool clear, a peak reset and a limit
  (`mlx_set_cache_limit`, the transient cap, the command-buffer budget of `DecodeBuffers`) are no call, a limit
  handing back the value given; a pool clear and the pool's cap are owed to MLX's next turn (`payOwed`, as the
  wired limit is), never dropped. A model on MLX that goes (`model_load.retire`) clears MLX's pool in its own turn:
  its freed buffers are back before the load that evicted it reads memory.
  These were the last calls of a request: 300 to 700 each on the real pack.
- **The hold begins with the load job** (`model_load.doLoadOnInferenceThread`, for an arch that brings its own
  stream; the model keeps a hold of its own from `initDsv41` to its unload). What the job did on MLX before the
  model was made is under it: the readings around the weights, the wired limit. The ledger's cap of MLX's pool is
  an MLX load's alone (`capMlxPool`): a Cooler load swallowed it, and an MLX model loaded after it ran uncapped.
- **Another model takes a turn** (`engine.turnTo`, `Turn.end`; `arch_handle.turnFor`, `model_load/cooler_lifecycle.JobTurn`). While a
  Cooler load holds, work for a model that is not the engine's steps out of the scope and of the allocator at rest
  for its span and steps back at its end: the scheduler's prefill, decode ticks, slot cleanup and live-state flush,
  an image encode, a cache clear, and the load, evict and unload jobs. Inside a turn MLX is asked as it always was;
  after it the hold reads MLX's allocator again (MLX changed). A Cooler model's forwards after another model's turn
  ask nothing of MLX (pinned: `beside a resident Cooler model, a model on MLX loads, runs and unloads`).
- **What the two sides share is kept per side.** A config MLX made, or the MLX twin of a config of ours, takes a new
  grid or threadgroup when it next launches on MLX (`Config.behind`), never from inside the engine's scope. The EXL3
  module asks its host which side a stream is (`src/exl3/host_side.zig`, which names no engine: `gen-metallib`'s
  host has none) and keeps its GEMM input ring and zero-slot rows one per side.
- **A kernel is noted in a served process whatever the engine's state**, so a kernel or config a module made before
  the first Cooler load launches on the engine like one made after it.
- **A Cooler pack loads again after its unload** (the contract's `requests, repeated, ...`, load after load).
  `arch/cooler.zig` `unloadModel` leaves the pool empty and uncapped, and `LoadScope` / model init sets the budget
  and unseals the pipelines before proving kernels (`initDsv41` / `prepareGemmNax`). The NAX GEMM arm proven on the
  engine's side stays proven: a later build that fails there is an error, never a switch to another arm.
- **The device is asked once a process** (`mlx.deviceArchitecture`, `maxRecommendedWorkingSet`; `main` asks what a
  load would, the NAX question of the EXL3 kernels included, above every GPU command: `sushi kld` loads too). A live Cooler process (STQ 1.75bpw, 348b99fb plus this
  change) makes 27 calls into mlx-c, all in its boot: the device, the default device and seed, the pool cap, one
  allocator reading. Its load, its requests and its unload make none. `SUSHI_MLX_CALLS_TRACE=1` prints the tally by
  entry point at both ends of a load and after a request ([envvar](envvar.md)).
- **A trial that picks a kernel arm runs on the load's stream.** The attention and index-scan matrix-unit trials
  (`kernels.attnNaxTrial`, `indexNaxTrials`) ran on MLX's stream with MLX's normal draw; inside a held scope both
  were refused, the refusal read as "the trial differs", the SIMD and scalar kernels served and four of five live
  replies changed bytes. On the engine's stream the inputs are made on the host (`trialValues`). One rule for every
  arch, `arm_trial.run`: on the engine's stream a trial that cannot run fails the load; on MLX's a failed launch
  declines the arm, as a GPU without matrix units needs, and drops what it latched. A verdict is kept per side
  (`arm_trial.Verdict`), so a trial on MLX's side decides nothing for a later Cooler load.
- **A tower the engine cannot run refuses a Cooler load** (`error.VisionTowerNotPorted`, with what
  `engineGap` found); it no longer stays on MLX beside the engine. The MLX route serves such a pack. The image
  encoder's own stream is the tower's (`Tower.ownStream`): the patch arrays and the join of several images' spans are
  the engine's there.
- **A Cooler load runs no forward on MLX.** The load's warm used to run three prefill chunks through MLX whatever
  the decode side; they only built the state the engine's own warms start from. Where prefill is the engine's they
  run on the engine, and with the pipelines read from a manifest they do not run at all.

- **At rest MLX is asked nothing and told nothing, and both are counted.** A call that reaches mlx-c while MLX's
  allocator is at rest is a break (`mlx.rest_breaks`); a setting asked there (a pool clear, a limit, a peak reset)
  reaches nothing and is counted (`mlx.rest_swallows`). Both are zero in the census, and a Cooler unload warns when
  they are not. An array of MLX's that reaches an op of ours at rest is refused by name (`MlxAtRest`), as is a lend.
- **Work for MLX asked at rest is owed, not dropped** (`mlx.payOwed`): the free of a config's MLX twin and the wired
  limit a load asks for are paid at MLX's next turn or at the last unhold. Before MLX goes to rest the engine frees
  the MLX arrays it retired (`core.settleMlxAliases`).
- **A turn that changes nothing asks nothing.** A turn of the engine's inside another reads nothing; MLX's pool is
  emptied by the first hold only, and its allocator is read again only by the turn that woke it.
- **The scope's state has one owner** (`src/tensor/route.zig`): `enable`, `makers(own)`, `unsealed()`, `enter`,
  `turnTo`, `hold` and `unhold` are guards that give back what they found. No other file writes `engine.active` or
  `engine.enabled` (lint rule `scope-state`).
- **The last Cooler unload leaves nothing of the engine's in use**: the pool is empty and the EXL3 module's arrays of
  the engine's side (its GEMM input ring, a unit scalar) go with it (`sushi_exl3.dropHostArrays`). Pinned from zero:
  the contract's `requests, repeated, leave the engine as they found it, and an unload gives back everything`.
  So does a Cooler load that fails after its warm made them: every hold ends in `arch_handle.engineHoldEnd`, which
  drops them when no hold is left (lint rule `engine-hold-end`); a failed load's own unhold kept up to 393 KB in the
  pool, unbilled, until the next Cooler load and unload. Pinned by `a Cooler load refused at any of its pool buffers`.
  It also leaves no pool cap in force (a cap is a forward's), however a test's or a failed load's path ended the last hold:
  `engineHoldEnd` lifts it, pinned by `the last hold's end leaves no cap in force`.
  The last unload of a model on MLX gives back MLX's side the same way (`arch_handle.adopt` counts them, `destroy`
  drops at zero), pinned from zero by `the last model on MLX's side gives back the arrays the EXL3 module cached`.

### Tensor parallelism over Thunderbolt 5

The direct JACCL transport posts each receive for the peer's padded wire length. A peer sends data after the receiver
announces its posted window. Each queue pair reserves a fixed-size readiness receive after each window of up to two payloads.
To check both physical ranks, run `zig build test-host -Doptimize=ReleaseFast -Dtest-filter="two TB5 ranks"` on each,
with its serving values for `MLX_RANK`, `MLX_WORLD_SIZE=2`, `MLX_IBV_DEVICES` and `MLX_JACCL_COORDINATOR`.

**Thunderbolt Bridge (`bridge0`) and host-sysctl parity:** On macOS, a Thunderbolt 5 link (`en3`, RDMA device `rdma_en3`)
reports `PORT_ACTIVE` and runs JACCL RDMA cleanly even while `en3` remains a member of macOS's default `bridge0`
(Thunderbolt Bridge) — you do not need to remove `en3` from `bridge0` or tear down the bridge to run TP over TB5.
All participating ranks must also agree on `sysctl iogpu.wired_limit_mb` (and `--wired-margin-gib` / KV-offload settings):
these memory-ceiling inputs are hashed into `tpConfigDigest` so mismatched ranks fail immediately at startup handshake with
`SushiTpConfigMismatch` rather than planning divergent graphs and timing out during warmup.

On four ranks, a BF16 sum of up to 32 KiB, or a gather that fits one registered buffer, is one padded exchange. Every
rank posts and announces its receives, sends one payload to each peer, then adds the four buffers in rank order and
rounds to bf16 after each add. The ARMv8.6 path runs when `FEAT_BF16` is present. The software path gives the same bits for
every result that is not NaN; where two NaNs meet, the vector path may keep either payload.
The 5,120-element hidden-row sum that every decode layer makes skips the readiness credit. At startup each peer pair
opens a second queue with two 10,240-byte receives posted. A rank re-posts the slot it consumed before its next send,
so a peer runs at most one sum ahead. If any rank cannot open these queues, all four ranks stay on the credit mesh.
On 4x M5 Ultra this fixed-slot exchange cut plain 4k decode from 10.21 to 9.77 ms/tok, and together with the TP4
decode kernel improvements raised DeepSeek-V4.1 STQ 2.7bpw plain decode from 95.37 to 106.45 tok/s (+11.6% at 4k) and
from 94.25 to 106.03 tok/s (+12.5% at 32k), 128 greedy tokens, byte-identical to `main`. To check all four ranks, run
`-Dtest-filter="four TB5 ranks"` on each with `MLX_WORLD_SIZE=4`.

## Crossing between the two

- **MLX reads ours (lend).** A tensor of ours goes to an MLX op as an MLX array over the same bytes; our queue is
  waited on first, for the pass that wrote those bytes only. The store stays alive until MLX's last reference goes
  (MLX may drop it on a Metal completion thread: the stores come back through a locked list).
- **We read MLX's (import).** A pass of ours binds MLX's own `MTLBuffer` at the array's offset, with the array's
  strides; the store keeps a handle to the array. A tensor whose bytes MLX made goes back to MLX as MLX's own array.
- **An append is written in place when no one else reads the bytes.** `slice_update` returns a share of its base with
  the update pending; the write happens at first use, into the base's bytes when the store has one holder
  (`core.sole`), else into a copy. For bytes MLX made the test is MLX's own rule for writing in place
  (`_mlx_array_is_donatable`): the handle is the only holder of the array and of its buffer, a command buffer of
  MLX's still in flight counted. A write never goes through a broadcast axis.
- **A request's rings are made on the engine's stream on a Cooler load** (`dsv41_model.newState`). A ring of MLX's
  zeros met the engine's first step while MLX's own command buffer could still be in flight, so that step copied the
  ring into the pool or wrote it in place by timing, and an in-place one asked MLX who holds it at every later step.
  No forward of a Cooler load runs on MLX.
- **Nothing keeps MLX's queue in use under a Cooler load.** While a request's end still ran on MLX, a queue left
  unused for about a second made that end wait 0.56 to 0.77 s, and one MLX op per warm tick kept it
  (`keepMlxQueue`, now deleted). No part of a request runs on MLX, so nothing waits on its queue: the idle tick
  (`mlx.gpuTouch`) passes the engine's queue alone under a held scope.
- The two accessors (`patches/mlxc-metal-buffer.patch`) are temporary aids of the transition; they go when decode no
  longer reads memory that MLX holds.

## Metal rules the engine follows

Each one cost a wrong result or a large slowdown before it was a rule.

- **The engine runs every op it is given; MLX skips an unread graph.** Code that builds an array "for free because MLX
  is lazy" pays on the engine whether or not it is read. A quantized KV view's dense pair is the case that cost: Qwen's
  attention dequantized every full-attention layer's whole range each forward, read only by the mask and prefill arms
  (about 2.4 KB of scratch per token of context, and its bandwidth). A reader of the triples takes
  `KVCache.updatePacked` and builds the pair only on the arms that read it (`DenseKVView.dense`).
- **A fused elementwise chain rounds each step itself.** MLX's ops round every intermediate to the dtype in memory; one
  kernel does not, and a bfloat product keeps float precision even when cast back to bfloat. A chain
  (`tensor/chains.zig`, `route.fusedChain`) rounds a step as `$0(float(a) * float(b))`, which gives the ops' bytes; it
  takes bf16 and f16 only, since an f32 chain may contract into an fma. The chain test pins 1, 7 and 4,096 rows.
- **A host read waits for the pass that wrote the bytes, a host write for every pass that binds them**
  (`core.hostRead`, `core.hostBytes`): a store's sequence number is stamped by every bind, reads included, so a read of
  the token ids at Qwen's PLE layer drained the embedding and layers 0-1 with them, once a forward, on the engine only.
  A sampled token's pass is handed over before the forward encodes on it (`qwen4_hc.handOverIdsWriter`), so that read
  waits for the sample alone.
- **A reshape is a view where MLX's is** (`ops.viewStrides`, MLX's `prepare_reshape`): only a reshape that does not
  split into the input's runs of joined axes copies. An elementwise op over contiguous or one-element inputs takes the
  flat arm (32-bit indices, four elements a thread); strided or broadcast inputs take the strided location, on 32-bit
  integers when the output and every input reach under 2^31 elements (`generalSource`), and a grid of three axes or
  fewer reads each location straight off the thread's position (`_g3`, MLX's `g3`), with no divide.
- **Packed copies require aligned Metal addresses** including slab and view offsets. `take` packs contiguous
  trailing groups of 2- or 4-byte elements when every table step preserves 8-byte alignment. A row-contiguous
  `concatenate` of 2–16 same-dtype parts can pack 2-byte elements when each part spans whole words per outer row.
  Warmup prepares both widths before seal, including when the first result is empty.
- **A float scalar is made on the host in its dtype** (`mlx_util.scalarOf`, rounded to nearest even as the GPU's cast):
  a constant costs no dispatch.
- **Load and wide passes commit after 512 dispatches** even with a busy queue. Narrow passes retain their planned bounds.
- **Metal 4 waits check fault feedback every 250 ms** if the shared event stops advancing. The failed request keeps its
  Metal diagnostic. A late signal permits reuse only after all submissions finish, quarantine empties, the stalled
  commit has no feedback error and a two-second probe succeeds. Otherwise the inference thread probes a fresh
  Metal 4 queue, then tries Metal 3 once. Old queues retain their residency sets until work and callbacks settle.
  Idle and load-completion touches also trigger recovery.
- **An open pass is handed over once it has freed `pass_freed_cap` (64 MB) it still binds**: the pool hands no
  buffer the open pass binds out again, so a pass grown by the kicks' doubling held every intermediate it freed (a
  4096-row tiny-STQ chunk grew the pool 1.9 GB, over its bill). MLX commits a command buffer by bytes too.
- **The pool keeps no more free bytes than MLX's cache may** (`core.free_cap`, set beside `mlx_set_cache_limit` by
  `gpu_mem`): past it a freed buffer's class is released at once. Without it a Qwen prefill chunk on the 32 GB M1 held
  2.3 GB of free buffers of sizes nothing asked for again.
- **A prefill chunk holds no more than its bill** (now enforced by pre-allocated static plan arenas under
  `bills.ledgerArch` across `dsv41`, `qwen4`, and `hy4flash`; historically governed by `dsv41_borrow.enterForward` /
  `budget(forwardCap(rows, seq))` before the ledger migration, where `arch/cooler.zig` no longer exposes `enterForward`
  or `readoutCap`): the pool gives up free buffers before asking Metal for more. *(Historical pre-ledger measurements:
  uncapped, the Qwen STQ 2.75 cut's 4096-row chunk held 4.95 GB on 2.93 GB in use against a 3.51 GB bill, and the real
  pack's 8162-row chunk held 8.52 GB against 7.03; capped, 3.48 and 6.84 GB, with trims waiting ~0.5% on the real pack's
  8.5k prefill and ~5% on the cut's isolated 4096-row chunk; the STQ 4bpw cut stayed inside its bill uncapped.)*
- **A trim waits only for the passes that free enough** (`core.pendingFrees`): the oldest pass after whose end the free
  buffers still bound bring the pool under the cap, not every pass in flight, so the later ones keep the GPU busy while
  the host builds on. Waiting for all of them drained the queue at each trim: on DeepSeek STQ 1.75bpw (M5 Ultra, 29k
  tokens) GPU idle 254 to 140 ms a request at 2048-row chunks and 1,063 to 364 ms at 8192 rows.
- **A wide forward that reads out every row must account for its readout:** a served chunk sets `skip_lm_head` (so does
  the decode meter's prefill, `model_load/warmup.meterPrefill`), while `sushi kld` reads out the whole chunk (logits
  `rows x vocab x 2` plus head scratch) and runs uncapped off the static ledger. *(Historical pre-ledger finding: before
  readout billing and static plan arenas, a 418-row KLD prompt on the STQ 2.75 pack hit `PoolOverBudget` at the head's
  `sushi_exl3_finish_h128` under the bare chunk cap.)*
- **Hand the GPU nothing a layer early.** On the engine an async eval commits the open pass, and the next one waits on
  its fence; the kicks already start the GPU. A resident expert route that handed each layer over cut a decode
  forward into 52 command buffers and left the GPU idle 2.2 ms a forward on an M1 Max (`Stats.handovers` counts them).
- **Bind MLX's buffer, never a second buffer over MLX's memory.** A second no-copy buffer over pages MLX wires counts
  again toward the wired limit; past it every command buffer wires its buffers again (1.4 s per forward at the full
  expert budget).
- **An untracked buffer needs a fence between passes.** Our buffers are untracked, as MLX's are. Each pass waits the
  fence of the pass before it and of any unfinished pass that wrote a store it binds; without that a pass reads
  stale bytes, or never completes.
- **A pass encodes its dispatches by dependency level** (`metal.Recorder`): each dispatch is held with its bindings at
  its level in the pass (after the writes it reads; a write after the reads and writes before it), and each hand-over,
  kicks included, encodes them level by level with one barrier between levels, so work made later runs beside earlier
  work it does not touch. Launches that write disjoint rows of one tensor (`kernel.launchInto`, `launchDisjoint`: a
  rate-grouped bank's groups into one plane) bind it as writes only (`core.bindOutDisjoint`): they order after its
  reads and whole writes, not after each other, and the first reader after waits for them all. Levels trust the binds
  alone: a kernel binds what it reads with `bind` and what it writes with `bindOut`. A slot set as bytes after a buffer
  (or the reverse) drops the other from the snapshot. MLX's rule, a barrier before any dispatch that meets the bytes of
  one since the last barrier, serialized by encode order: a Hy4 decode token on the tiny STQ pack made 518 barriers
  against a critical path of 308 (317 by level). Hy4-Flash STQ 4bpw, M5 Ultra, all experts resident, decode forward
  at 4096 keys (`SUSHI_DECODE_FWD_UBENCH=64`, off/on/on/off, on 13c8fa96): 25.24 / 19.84 / 19.97 / 25.23 ms, GPU busy
  24.91 / 19.58 / 19.55 / 24.96 ms, 3,779 barriers to 2,124, idle between passes ~0.3 ms in both; logits equal on the
  Hy4, DeepSeek and Qwen tinies.
- **A last-arrival counter lives in the engine's counter page** (`core.counterPage`, `kernel.launchCounted`,
  `mlx.kernelApplyCounted`): 8,192 words Metal zeroes, held for the process outside the pool. A counted launch's last
  output is the page, bound read and write, so counted launches run in the order made; its first 256 words are counters
  each launch leaves zero (a failed pass zeroes them), the rest its scratch. No threadgroup waits for another: the last to
  count itself in does the rest, so nothing rests on forward progress across threadgroups, which Metal does not promise.
  MLX's stream has no page (`kernelApplyCounted` is null there). Hy4's iHC mix (`hy4_hc`) and its trunk launches of up
  to three rows (`project_rows.launchRowsCounted`) count in.
- **A host read waits for the pass that wrote the bytes, not for the queue.** Waiting for everything in flight loses
  the layer the forward queued ahead (25.5 against 20.4 ms per forward).
- The pool never hands out a store the open pass binds.
- **Every custom kernel is precompiled in `sushi.metallib` with MLX's bfloat preamble.** `src/tensor/metallib_custom.zig` emits
  MLX's bfloat math and simd overloads (`mlx_bf16_math.metal`) at build time into each generated unit (compiled with
  `-fmetal-math-mode=safe` so FP32 math matches `MTLMathModeSafe` bit-for-bit): without them `metal::abs` on a bfloat
  does not compile and `metal::exp` returns float where MLX rounds to bfloat. At runtime `kernel.zig` resolves every
  launch through `src/metallib_catalog.zig` to a precompiled function and `[[function_constant]]` table — never compiling
  Metal source — and refuses any unregistered kernel or failed launch by name.
- **Residency is kept the way MLX keeps it** (`metal.zig`, after mlx/backend/metal/resident.cpp): every buffer of
  ours sits in a residency set attached to our queue with a standing request, and the sets are capped at 5% of the
  working set (floor 64 MiB, at most 32, first fit; a buffer over the cap has a set of its own). The cap bounds what
  one lost set costs to wire again: macOS decides residency a set at a time. A set attached to no queue loses its
  residency within half a minute even with a standing request, and so does a queue that runs nothing: while the
  engine wraps mappings, the warm tick runs a four-byte pass on our queue too (`core.touch`, from `mlx.gpuTouch`).
- **A slab is unmapped only after the engine has waited.** A slab's buffer outlives the tensor that held it until the
  last pass that binds it has run, and `SlabOperand.destroy` closes the engine first (`mlx.engine.close()`, a no-op
  while `enabled` is off, so no other architecture reaches it). A slab MLX wraps gets 32 tries of MLX's wait, then
  stays mapped for good; a slab the engine wraps is given back by the store's own release and asks MLX nothing.
- **A Cooler load's expert slabs, slot maps and rate tables are the engine's** (`expert_io.importHostBytes` with
  `ImportOptions.engine`, `SlabOperand.create*`, `LayerState.refreshSpec`, `rate_groups.metaTable`). The load gives the
  expert stream the engine's stream, and what the stream makes follows the stream it holds: a slab is wrapped like a
  weight (`core.wrapMapped`, counted in `mapped_bytes`, in our residency sets), its views are engine ops, and a map or
  a table is a host array made under `engine.enter(s)`. On MLX's stream every one of them is MLX's, as before. On the
  tiny STQ fixture a 12-token request fell from 19,532 calls into mlx-c to 146 and the load from 107,984 to 11,059,
  with the same dispatches. Live (this change on 66f98656, STQ 1.75bpw, `--ssd-budget-gb 108`, M5 Max, fans at max,
  GPU lock, one load a side against b5a0ee9b, same replies): a 20k-token prefill 697,799 calls to 42,877 at 126,611
  dispatches against 125,610, and 1,335 tok/s against 650 to 855 on the earlier trees, because the host no longer
  waits on an MLX evaluation of every slab view; decode tok/s unchanged; a new binary's load 30.9 s against 44.4 s.
- **An array cached for the process belongs to one side** (`rate_groups.unitScore`): a constant made once and kept in
  a global is MLX's or the engine's by whoever made it first, and the other side then imports or lends it at every
  launch. A cached array lives in a `sushi_exl3.side_cache.SideCache`: kept per side, chosen by the stream of the op
  that takes it, an empty handle refused at `put`, and enrolled by its first `put` in the list
  `sushi_exl3.dropHostArrays(side)` drops when that side's last model goes, so no cache is left off by hand.
  A model never drops a side itself while it is served (Hy4's `Sources.served`): another model of the side shares it.
- **The engine runs each op as it is built; MLX runs it at the eval.** A leaf MLX lets a caller fill after the graph is
  built (Qwen's deferred n-gram gather) is read empty on the engine: on the engine's stream it is filled first
  (`qwen4_hc.pleEmbedding`).
- **A kernel arm's verdict is the GPU's, kept for the process.** The QSA probes run on the load's stream; a probe the
  engine refuses fails the load (`error.QsaProbeRefused`) instead of reading as "the arm differs".
- **An MLX error is never a fallback.** A fused arm returns null when it does not apply and an error when a call failed;
  `catch null` before the fallback ran a failed request on through the composed chain (lint `error-fallback`).
- **Every draw on the engine takes the engine's key** (`sampler.drawRowsLogProbs`, lint `random-draw-seam`): MTP's
  proposal and its correction drew with MLX's key, so every sampled MTP round on a Qwen Cooler load failed.
- **A Cooler load's cache arrays live on its side** (`prefix.arraysOn`, the shared `cooler_side.stream`): Qwen's did not
  declare it when each arch did, and the first SSD
  restore of a served Cooler load read its checkpoint on MLX's CPU stream inside the request and crashed.
- **A Cooler load compiles no MLX closure** (`model_load/weights.compileClosures`; `qwen4_hc.hcReadPreparedWidth` declines on
  the engine's stream): a closure applied on the engine's arrays leaves the engine, and crashed the request. The engine
  runs each such chain as one kernel where `tensor/chains.zig` has it (shared gate tail, hc inject and write, SiLU, the
  attention output gate, the PLE gate) and op by op otherwise, MLX's unfused chain byte for byte; only the f32 GDN gate's compiled
  kernel differs from that chain, by a few ulps.
- **Every width MLX takes, before a real pack needs it**: Qwen's MTP rerank reads a 3-bit coarse head, so affine
  bits 3, 5 and 6 are served (MLX's own kernels, its `qmv_fast` K step per width); a served request refused there, in
  the middle of a reply. `where` promotes its values and reads its condition as bool, as MLX does.
- **A cached kernel config never names a freed one.** A rebuild that failed after freeing the old config left the slot
  naming it under its old key; the next call launched freed memory. A cache builds, then puts (`QsaCfgCache`; lint
  `config-free-stale`).
- **A route is a load's for its life**: no load mixes an MLX forward with the engine's weights or slabs. A test that
  runs a model on MLX beside a Cooler load opens it on the MLX route (`EngineFixture.openMlx`). One forward of the load's warm had stayed on MLX (the context chunk of `warmOwnBlocks`, 536 rows
  on the 1.75bpw pack; the tiny fixture's geometry skips that step): with the slabs the engine's it built its bank on
  the engine while its fill was in flight, the guard refused it and the whole warm was dropped, so every kernel
  compiled inside the first requests. It runs on the engine now, and the order a wide route reads its fill in follows
  the stream its chain is encoded on (`StqStream.applyScored`), not a scope flag a caller may not have set;
  `StqStream.mlx_order_routes` counts the routes read in MLX's order, none on a Cooler load.
- **A fill refusal names its bytes** (`core.refused_fill`): the message gives the pass's dispatches, the bytes one of
  them binds and the range the fill is writing, which is what told a scale slab's first rows from a whole-slab fill.
- **A thread never ends with a pass open** (`core.close`): Metal asserts when the thread's autorelease pool drains
  an encoder still open. A request's end, an unload and the inference loop's exit close it.
- **A pass handed to an idle queue starts 60 to 70 us later, whatever the idle; one handed over behind a pass that
  has not finished starts as that one ends.** So after a host wait the first four dispatches go at once and the
  rest follow in steps that double, without waiting for the GPU to run dry (`core.pass`): waiting for it cost each
  DSpark draft the start latency a second time (0.2 ms a round). Past ~5 ms of idle the latency is ~350 us.
- **MLX's residency sets attached to a second queue cost every commit on it**: with them on our queue a forward's
  CPU went from 5.6 to 6.8 ms (its 20 sets) and 7.9 ms (one set). Left off, a bind of an MLX buffer costs 0.2 us of
  system CPU per command buffer. A set of our own on our own queue costs nothing per commit, whatever it holds: a
  decode forward's process CPU read 5.181 ms with the weights and slabs in MLX's sets and 5.170 ms with all 111.6 GB
  of them in one set on our queue (same binary, same reply).
- **What a lost set costs** (exp branch `exp-e1-residency` 4aa24b0c on main aad856bc, M5 Max 128 GB, macOS 27.0, GPU
  lock; DeepSeek-V4.1-Flash STQ 1.75bpw, `--ssd-budget-gb 108`, and a probe of 9.49 GB in 608 no-copy regions): a
  set on no queue, or on a queue with no 500 ms tick, lost its residency within 30 s; wiring again takes 6 to 7 ms
  a GB on the committing thread; after 120 s idle the next short request paid 0.75 s more with MLX's twenty-odd
  sets of 5% and 1.61 s more with one set of everything, 2.1 times slower. Hence the cap.
- **A Cooler load's weights are the engine's own buffers** (`core.wrapMapped`, `metal.Device.wrap`; decided with
  the decode side, `cooler_side.sideOf`). Every large DeepSeek weight is a page-aligned mapping sushi fills and
  hands over without a copy at one place, `model.wrapRegion`; there the engine wraps it (a no-copy Metal buffer of
  the tensor's bytes, in our residency sets) instead of MLX, and the load binds, slices and casts the weights on the
  engine's stream. A tensor under the mapping size (`model.import_min_bytes`, 1 MiB) is a copy either way; on a
  Cooler load the copy is a pool buffer of the engine's (`readTensorArray`), where an MLX array was imported at every
  load-time use and freed through MLX at the unload (tiny STQ fixture: the load 11,059 calls into mlx-c to 2,517, the
  unload 485 to 103). The store gives the mapping back once the last pass that binds it has run, so an unload needs no
  MLX wait; it is never written in place (`sole` is false). On the tiny STQ fixture that took a one-row step from
  5497 calls into mlx-c to 1366 and a 12-token request from 94,508 to 19,602; live, STQ 1.75bpw, a request made 3
  to 4 times fewer, with the same dispatches, waits and imports of slabs.
- **A lend of a wrapped weight lasts one call** (`core.lendsOnce`). MLX counts and wires every buffer it wraps for as
  long as it holds it, and a tensor keeps the array a lend made (its twin): for a weight that was the whole load,
  so one load-time op (the tower's requantization, a widening) left 4.6 GB billed and wired twice, and the first
  request released expert cache to fit. A wrapped mapping keeps no twin; the seam frees the lend when the MLX call
  that took it returns. `Stats.mapped_lends` counts them, a served load names each lending op once
  (`mlx.noteWeightLend`), and no request makes one.
- **Pool buffers and wrapped mappings never share a residency set** (`metal.Kind`): the pool's buffers come and go
  with every forward's budget, and a set that also listed gigabytes of weights was dirtied by each of them.
- **A load step moved to the engine's stream is checked by its decisions and its counts, never only by its bytes.**
  The fused hyper-connection kernel's load probe built inputs with MLX's random; on the engine's stream that was
  refused, the probe swallowed the refusal and read it as "this GPU's matmul differs": same text, 12 to 25% more
  dispatches a request. The probe's inputs are host-made, and a probe that cannot run says why. Compare
  `[dsv41] fused kernels ..., hc expand kernel ...` and a request's dispatch count with the MLX route's.
- **A release is told to its set at once when no pass follows** (`metal.commitResident`, from the engine's sync, a
  trim, `close` and the warm tick): a set that still lists a released buffer keeps its pages wired, and after an
  unload no pass of ours may come. **MLX's wired limit gives up what the engine wires** (`mlx.applyWiredPolicy`
  subtracts `mappedTotal`), so the two sets of residency together stay under the working set.
<a id="memory"></a>
- **The pool is the engine's allocator**: a tensor's bytes are a Metal buffer of whole pages, in sizes sixteen to an
  octave, so a buffer is under 1/16 larger than what was asked. A dropped buffer waits in the pool for the next tensor
  of its size.
- **The pool's bytes are published for other threads**: `core.poolTotal` and `core.poolFree` mirror `Stats.pool_bytes` and
  `pool_free` as atomics, stored where the pool changes; `gpu_mem` adds them to MLX's counters
  ([engine-memory-admission](engine-memory-admission.md#gpu-memory-readers)).
- **A forward runs under a budget** (`core.budget`): Metal holds for the pool at most the budget beyond the buffers
  the tensors in use hold when it goes in, free buffers and the size rounding of what is made after included. Counted
  from what those tensors ask, the rounding of a restored long request's whole state (257 MB over 9.1 GB, under 1/16
  a buffer) came off its next chunk's cap (r-70). A new buffer that would pass it first takes the
  room of free ones, the largest first (waiting for a pass that still binds them); with none left the op is refused
  (`PoolOverBudget`).
- **What is made between forwards and outlives them asks for room** (`core.room`): a restore point's copies are taken
  under the cap the last forward left, which covers a forward's scratch and not state that stays. The capture names
  the sizes it is about to copy and the cap rises by their buffers; the next forward's cap starts from what is in use
  then. A request's cache a forward grows (a cold prefill's first chunk to the reservation) asks the same way
  (`engine.roomFor`): admission bills it as the request's commit. A restore point's absent slots share one placeholder. The vision tower's requantized codes, scales and biases
  are made the same way, after the model's warm left its cap (`dsv41_vision.lin`). State read back from the SSD tier
  has no sizes to name ahead: the cap is lifted for the read and the install and comes back raised by the buffers
  that came into use (`core.uncapped`, `core.capped`).
- **A scope of the engine's is given back as it was found.** `engine.enter(s)` and `Scope.end` nest; a hand-set
  `active = false` at the end of a callee closed its caller's scope, and every host array the caller made after it
  was MLX's (the wide warm's token arrays, a prefill chunk's scalars). A forward's scope counts its depth on the model
  (`ownBegin`, `ownEnd`), and DeepSeek's `Scope` makes a scalar or a host array on the side of its own stream,
  whether or not a forward is open. Under a Cooler load what they find, and give back, is the load's held scope.
- **A failed decode step leaves the generator's lookahead with its one owner.** `generate.Pending` holds the step's
  logits and the lazy token whose forward is already in the cache; a step reads it, stores the next one only once its
  forward succeeded, and a failure returns its error with the old one still on the generator, which `deinit` frees. A
  failed lazy forward ends the request by name: its old fallback leaked that token (a 16 KB page a step) and emitted
  the token after it in its place.
- **Maps are the engine's inside its scope** (`route.zig`: names to arrays, names to strings, the iterator): a map
  made under `engine.enter` is tagged like a vector, every call that takes one follows it, and a name it lacks
  answers 2 with no error latched, as mlx-c does. The SSD tier's readers hand tensors around in them.
- **One seam owns the pool for every Cooler arch** (`arch/cooler.zig`, backed by `bills.ledgerArch`): every Cooler
  architecture (`hy4flash`, `dsv41`, `qwen4`) implements `ledgerTerms` (`hy4_ledger.zig`, `dsv41_bill.zig`,
  `qwen4_bill.zig`) and serves on the static bill with planned narrow/wide arenas (`hy4_plan.zig`, `dsv41_plan.zig`,
  `qwen4_plan.zig`; `planLoad` / `planRecord` / `planArena`), so `arch/cooler.zig` `restCap` returns `0` for every
  Cooler arch (no `cooler_own_caps` / `coolerRestCap` hooks remain). Shared Cooler plan primitives live in
  `src/tensor/plan/fixed_ring.zig` (fixed-ring allocation, sole-slot selection, and in-place retention across
  `qwen4`, `dsv41`, `hy4flash`, `ssm_cache`, and `sample_arena`), `src/tensor/plan/probe_driver.zig` (two-fill
  dry-probe runner, mismatch checking, and guarded need folding), `src/tensor/plan/sample_arena.zig` (token ring,
  single and grouped speculative verdict probes), `src/arch/cooler_pipelines.zig` (`saveCachedEnvelope`), and
  `src/arch/cooler.zig` (`sampleJoinedRows` and `sampleRowsBatchable`). A request's end closes its pass and leaves `0` free
  buffers in the pool, and an unload (or the last Cooler hold's end) leaves the pool empty. *(Historical pre-ledger note:
  before static plan arenas landed across all three archs, shared trim-only limits refused a Qwen verify after a 10k
  prefill at 762 MB in use vs a 1290 MB limit while DeepSeek used `dsv41_borrow` hard forward caps; today
  `dsv41_serving.zig` skips `dsv41_borrow` whenever `m.plans != null or self.config.static_ledger != null`, keeping
  `dsv41_borrow` only for legacy MLX / non-ledger test paths.)*
- **A forward whose logits nobody reads asks for no head** (`skip_lm_head`, a prefill chunk before the tail): MLX
  never evaluates such logits, an eager engine does (344 MB at 700 rows on the tiny fixture, ~4 GB at an 8k chunk).
- **`matmulInto` writes a product into a slice of a larger buffer** (`route.matmulInto` / `matmul.matmulInto`;
  `freshArray` makes the buffer unwritten): the kernel and bytes are `matmul`'s at that shape; Hy4's verify rows fill
  one block result this way instead of a concat.
- **A Hy4 request's logits pair is `logits_rows` x vocab on every path and turn** (`Model.makeRequestLogits`,
  `writeGroupBlock`, `forwardServed`): a block of another shape is remade, and a view left unfreed makes the next write
  copy, an ask no plan recorded.
- **`launchInPlace` writes a custom kernel's outputs into existing engine tensors** (`route.launchInPlace` /
  `kernel.launchInPlace` / `metal_def.launchInPlace`): it settles a pending update first and copies a shared or strided
  destination before writing, so no other holder sees the write.

## Load

- **A weight the load builds is owned, never an op's result.** On a Cooler load an op's tensor is the pool's, and every
  forward's cap counts the pool: the DSpark mxfp4 banks stacked by an op held 7.5 GB of it on the release pack and the
  load warm's first sampled verdict was refused; the fp8 block scales held 231 MB. Both are host copies into owned
  regions, and a Cooler load maps every weight, small ones included ([dsv41-memory](dsv41-memory.md#owned-weights)).
- **A Cooler model's budget is its own.** Each trunk keeps the engine budget it last installed (`cooler_budget`);
  `arch_handle.turnFor` makes that slot the turn's (`engine.turnToModel`), `engine.budget` records into it, and a
  turn puts it back when another model installed the cap in force. Two Cooler models in one process never run under
  each other's cap; one model alone sees its own cap with what `core.room` added, untouched.
- **A load decides its side for its life.** The side is its config's (`cooler.ask` in `src/cooler_side.zig`, or a test's
  `cooler.for_test` set before the load) and every hook reads it through `cooler_side.onEngine` / `Model.onEngine`, so
  no switch can flip it over a load. A Cooler load holds the engine's scope until it is freed, and its seal ends with
  the last hold: a test that leaves either open fails by name after it ends (the test runner's rest check,
  [testsuite](testsuite.md)).
- **A pipeline is compiled per side.** MLX's warm at load compiles MLX's; the engine's are its own, so the load runs
  the engine's decode widths too (`dsv41_model.warmOwn`). Without it the first verify of each width paid its compile
  inside a request (up to 2 s), and the round-cost policy stopped drafting for the rest of that request.
- **A load with no drafter warms widths 2 to 16 itself** (`warmOwn`), from a state of some rows, of none and of one:
  a forward's attention over no compressed row or a single one takes other kernels (a gemv), and a short first prompt
  meets them. The pin sweeps positions 0 to 8 and 30.
- **On a Cooler load, `warmKernelsFor` runs no MLX forwards.** In `src/dsv41/dsv41_model.zig`, `if (m.onEngine() and scope
  == .mlx) return;` skips MLX prefill completely when on Cooler (every decode, DSpark, prefill, and image forward runs
  on Sushi Cooler; under `scope == .mlx` after a same-key manifest preload, nothing remains on MLX to warm). Only
  legacy MLX-route loads warm MLX decode and prefill widths.
- **The vision tower warms itself on a first load only** (`Dsv41Vision.warmEngine`, from `VisionEncoder.init`, after the
  model's seal): one block over five patch counts, the seal lifted for its span. Its recipes ride the manifest with a
  `marker` recipe (`vision tower`, keyed by the tower's widths) that says the warm is whole; a same-key load makes the
  recipes with the rest, trusts the marker, and runs no tower warm. A load that ran the warm writes the manifest again
  (`cooler_pipelines.rewriteLate`). A manifest whose recipes did not all make drops its markers. A tower that warms before its load's manifest settles (Hy4-Flash and
  Qwen, with the weights) records its marker for the next settle, and an unload (`cooler_pipelines.modelUnloaded`) closes the
  manifest: nothing rewrites it until a load settles the next. The tower's load is
  inside the lifted seal too (`Dsv41Vision.init`): its requantization makes one stock kernel, whose recipe rides the
  manifest with the warm's.
- **Every warm forward of the engine runs under a request's budget** (`dsv41_model.warmBudget`, before each decode-width
  forward; `warmWide` through `forwardDsv41With`). The decode cap follows the position the forward is at, so the
  long-context steps of `warmOwnBlocks` and `warmOwnLong` are billed as a request there is.
- **The NAX GEMM kernel is proven on the stream that runs it** (`kernels.prepareGemmNax(dec, order, s)`, called by
  `initDsv41` for the expert and trunk decodes under the load's hold). The proof is a one-tile launch; it used to run
  on MLX's stream before the hold, the last two kernels a Cooler load made and ran on MLX. A forward that meets a
  kernel not yet built proves it on its own stream the same way.
- **A failed launch declines a kernel arm only before that arm has ever worked** (`kernels.gemm_nax_worked`). After
  one launch has run, a failure is the launch's own (a pass the engine refuses by name, memory) and is returned: taken
  as "the arm is unavailable" it switched the whole process to another arm, with other bytes, without a word.
- **Every Cooler kernel loads from `sushi.metallib` (zero runtime Metal source compilation), and repeat loads load
  their GPU machine code from `archive.bin`** (`MTLBinaryArchive` beside `manifest.bin`): on an M5 Max, a same-key load
  creates ~1,200–1,800 pipelines across 8 worker threads in **~130–260 ms** even when macOS's system Metal shader cache
  is cold or disabled ([sushi.metallib](#sushi-metallib), [the pipeline manifest](#the-pipeline-manifest)).
- **A kernel has one signature.** MLX binds an input under 8 elements as a `constant` reference and a longer one
  as a `device` pointer, so one source is two pipelines; ours binds every array as a `device` pointer.
- **The warm runs every shape that names a pipeline** (`warmOwn`, `warmOwnFills`, `warmOwnBlocks`, `warmOwnLong`,
  `warmOwnStream`):
  a verify of every width to the ring's slack (a copy round is wider than the block), each with the routed chains
  queued and waiting, the block indexer at a context it can afford (fewer candidate blocks kept), a draft at every
  fill of the stages' windows (MLX picks a matmul tile and a row reduction by the row count, so a prompt shorter
  than the window is other kernels), and the kernels a step takes from 131072 keys (the one-row index scan on the
  matrix units by lowering `Model.index_nax_keys` for one step, the split top-k on scores of its own), and a chunk
  whose index top-k streams over key tiles, by lowering `Model.index_stream_tile` to its smallest (a prompt streams
  only past 32768 keys; the fold of a second tile takes ids along an axis, a pipeline no shorter prompt makes).
- **A path a prompt reaches only past a threshold is warmed by lowering the threshold**, never left to the first long
  prompt: the count must be no kernel's template value, and a test seals the engine and runs the path at that setting.
- **A round whose rows take two attention split counts is warmed by telling the rounds to split** (`Model.attn_apart`,
  `DecodeArgs.apart`): the split count steps with the context (768, 1408 and 2048 tokens on the release pack), a round
  across a step launches its rows in parts on pipelines keyed by each part's row count, and no context of the warm
  reaches a step. The warm runs every width once more with row 0 launched apart from the rows after it.
- **A kernel a request needs only at some positions is warmed at a position that needs it, by construction**: a
  restore point copies a layer's open pooling group, which holds no row where the layer's ratio divides the position,
  so `warmOwnCapture` takes the point where the warm forwards left the state and one row on. Taken once "where the
  warm left it", the copy of the ratio-4 layers' pending rows was made or not by the row count of the warm before it.
- **A route only a lent pool takes is made ahead, never lent** (`dsv41_model.warmLentRoutes`, after `warmWide`): a prefill that does not fit the free memory lends decoder pools, and a lent layer reads through the union workspace, so its plain router launch and the combine of its gate and up planes at the expert width are kernels no forward over resident pools makes. A pipeline is keyed by template values and dtypes, so one row of zeros makes the request's with no forward, no pool lent and no read; the manifest records them with the warm's.
- **The sampled verdict is warmed** (`dsv41_serving.warmSampledVerdict`, after `warmKernels`): `sampledDraws`, the
  function a round calls, runs on the engine's stream over zero logits of `[1, w, vocab]` f32 for every verify width
  with a suppress mask. The draw is one kernel (`sampler_draw`) whose temperature, top-k and top-p are inputs and whose
  only template values are the vocabulary and the logits' dtype, so one setting warms every request's filters; a seeded
  request differs only in its root.
- **The serial sampler is warmed** (`warmSerialSampler`, with the sampled verdict): a first-token or serial draw,
  sampled and greedy, with and without the suppress mask, the three penalty mixes, a grammar mask,
  and a verify block of every width under the penalties and a row mask.
- **A kernel reached only past a threshold of context is found by a bench at that context**, not by the tiny
  fixture: the 128k rung showed three compiles (0.26 s) inside its first decode step.
- **Every Cooler load ends its warm with served requests** (`cooler_warm.warmServed`): the Generator as the scheduler
  runs it across narrow widths (`1..narrow_max` to 33 rows), wide edges (`100` and `128` rows), optional interleave
  `beside` width, a real billed `longest` request (`WarmOverBill`) that allocates/grows caches and exercises real SSD
  expert fills, post-budget narrow widths (`narrowAfterOn`), and `archWarmPackedGather`, plus sampling/verdict
  warming (`warmSamplerPipelines`) with greedy and filtered sampled checks and one sampled request per drafter arm.
  Where the loaded arch declares `warmDryPipelines` (Hy4-Flash's `hy4_plan.makeWarmPipelines` over
  `hy4_plan.coveringProbes`), `warmServed` runs dry pipeline discovery with `core.dry_makes = true` (`dry` stage) across
  every narrow width `1..narrow_cap` (`@min(sampler_draw.max_rows * 2 + 1, reach)`), verifier/replay depth,
  group/window/threshold/straddle boundary, and wide chunk/span/tail edge without running throwaway GPU forwards or SSD
  expert fills, skipping the redundant `narrow` (`1..narrow_max`), `wide`, `beside`, and `narrow_after` real forward
  sweeps while still running `longest` (`warm_cache_only = false` for `WarmOverBill`) and `archWarmPackedGather`; all
  other architectures keep their full real-forward sweeps unchanged. Directly in shared sampler
  warming, `cooler_warm.warmSamplerPipelines` exercises step, sync, `seq_len > 1`, grammar, penalty (`shiftRows` on
  both `int32` and `int64` `verify_input` ids across `2..max_v_rows`, bounded by `sampler_draw.max_rows`), `sampleRows`,
  `probsAtLastPos` / `logitsStepProposal` (including `mtpDraftSamplingFor` over penalized targets at `seq_len == 1`), and
  `verdict`/`glue` pipelines over synthetic logits in the architecture's native output dtype(s) (`logitsDtypesForArchName`),
  gating `sampler_draw` (`verifyDraws`) to engine streams (`mlx.engine.isStream`), running `probsAllPositions` /
  `probsAtLastPos` unconditionally for `filter_list` on `!spec.drafter_on` (`warmGlueVerdict`), and using
  `probsAllPositions` across the full `sp_list` filter set as the `!mlx.engine.isStream(s)` fallback in
  `warmVerdictOnce` (`spec.drafter_on`) and `warmGlueShiftOnce`. On
  streamed expert loads, `warmServed` enables `Engine.setWarmCacheOnly(true)` across every remaining non-`longest` stage
  so uncached routed ids clamp to ready cached slots within the same rate group, avoiding throwaway SSD reads while
  keeping real fills and `WarmOverBill` accounting on `longest`; a `[warm] stages:` line reports per-stage duration,
  pipelines, forwards, and SSD GB read. The contract holds it: after the warm no prompt of 1 to 40 tokens compiles a
  pipeline.
- **A path no text request takes is made ahead by the warm** (`cooler_warm`): each penalty kind, greedy and sampled,
  with the drafter and without; every concatenate part count and the contiguous copy at each state dtype
  (`makeCopiesAhead`); one small image splice (`spliceAhead`), whose kernels follow the dtypes, not the rows; and on an
  M-RoPE model one image request with the drafter (`imageRequest`): its prefill and every verify row after it splice
  the tower's rows (a verify's ids take other dtypes than a prefill's) and rotate by M-RoPE, whose negated half is a
  strided 4-D read no text request makes.
- **Joined rows are warmed as the scheduler runs them**: drafter rounds as the planner tick does
  (`cooler_warm.joinedRounds`, two and three rows, greedy and sampled: one batched draft chain over every row's head,
  one grouped verify), and plain decode rows at every row count the load joins, with and without the hidden rows a
  planner's plain tick keeps (`joinedRows`, through `arch/sched.rowsForward`). The head's rows kernels and the trunk's
  one-row shared-expert launches run only there; the cut fixtures do not reach the latter (the real packs' codebooks).
- **The warm crosses the indexer's budget with the drafter and prompt lookup off** (a prompt 8 short of it, 48
  tokens): below the budget attention is dense, and from 1024 keys on a Max or an Ultra it takes two passes
  (`attention.planOf`), a pipeline no shorter prompt and no request past the budget reaches. The warm's prompts repeat
  a span, which the real model continues, so with lookup on its rounds draft by lookup alone and the head's chains past
  the budget never ran: a 60k request then compiled the head's split-K attention in its first head chain.
- **The warm's widest chunk is what fits the live headroom** (`bills.widestChunkAdmitted`, nothing borrowed): it runs
  before the server installs a request's adaptive width and borrow, so a fixed widest chunk (8192 rows, 23.6 GB billed)
  wired past a `--ssd-budget-gb 108` DeepSeek load and the watchdog panicked the box (2026-11-17). DeepSeek's warm
  forwards run on its static planned arena when `m.plans != null`, or under `servedWarmBegin` (`dsv41_borrow.warm_budget`)
  on non-ledger paths.
- **A synthetic prompt stays inside the vocabulary; `Generator` refuses an id past it** (`PromptTokenOutOfVocab`): the
  embedding gather reads past its table, and on a tiny fixture (vocab 96) the warm's ids up to 1420 fed the router
  whatever an earlier load left there, so a DeepSeek warm failed `ExpertOutOfRange` one run in two.
- **A tiled product's first launch before the seal makes every tile its dtype takes, in every layout** (`matmul.completeFamily`):
  M, N and K choose split-K or fused, the tile and its K step, so a warm width of 2346 rows took split-K and a 4096-row
  chunk then compiled its fused tile inside the request. Row counts alone were not enough: on the real Hy4 4bpw pack at
  8192-row chunks a 4096-token request compiled an f16 tile whose K step turns where K passes M + N, which no warm
  product took. Every tile any M, N and K pick is prepared, in every alignment, once per dtype (sizes on both sides of
  each chooser's turn), in all four layouts, batched and not: a layout no warm forward runs, a prefix's restored keys
  taken transposed, made its first pipeline inside the request on a load that skipped its warm. The kernels not made
  yet are noted first and made on worker threads, as a manifest's are. A dry recording (the plans', the region's)
  makes no pipeline and completes no dtype: the warm's first real product does. So are a matrix-vector product's tiles by
  output length and each elementwise op's two sizes.
- **The warm verifies as wide as a round can** (`Generator.mtpWarmVerifyCap`): a prompt-lookup chain drafts past the
  MTP head's depth cap (8 drafts against 6 on an M5 Max), so the warm's verify cap is the wider of the two, and the
  contract pins every such width past a sparse indexer's budget on the served-geometry cut.
- **A Cooler load whose warm fails does not serve** (`model_load/warmup.warmLoad`): a forward that fails in the warm fails in a
  request. A warm that ends seals the engine and trims its transients (`arch_cooler.warmEnded`), for every Cooler arch;
  a model torn down before its warm ended puts back the seal its build lifted (`Trunk.warm_seal`), so a failed load
  beside a sealed model leaves the engine sealed.
- **A pipeline made after the warm is logged** (`engine.seal`): `[engine] compiled inside a request (N ms): <name>`
  at warning level, and the request-end debug line counts them. The count is 0 on the release pack.
- **In a test it fails the test that made it, by name** (`core.noteLate`, read by `route.leftByTest` after each
  test): ` N pipeline(s) compiled after the seal, the first <name>`. Two named ways out: a load that sealed with no
  warm (`ModelConfig.test_skip_warm`; `Trunk.warm_skipped`, counted by `engine.warmSkipped`), whose requests make
  every pipeline, for as long as that load lives and no longer; and a test that compiles after the seal on purpose
  says so with its reason (`mlx.engine.allowLatePipelines(why)`), for that test alone. A warmed load is held to its
  warm once no light load lives beside it. Counting `latePipelines()` one test at a time left every other test
  blind to a warm's miss. Late-name readers (`core.late_names.snapshot` / `copy`) copy out under `late_mu` rather
  than returning a slice into shared mutable storage.
<a id="dry-makes"></a>
- **A dry execution can make its pipelines** (`core.dry_makes`): a dry recording looks no pipeline up and caches none
  (`core.dry_pipeline`); with the flag each kernel site makes the pipeline a real launch would (`kernel.launchPipeline`,
  `stock.kernel*`, the `ops` kernels, a matmul dtype's family) and the dispatch is still dropped. A warm can then be
  read off recorded plans with no forward run: DeepSeek's grouped DSpark ticks (`dsv41_plan.makeGroupPipelines`,
  [dsv41-arch](dsv41-arch.md)) and Hy4-Flash's covering warm (`hy4_plan.makeWarmPipelines` over `coveringProbes`,
  [hy4-flash-arch](hy4-flash-arch.md)) are warmed so. A cache that keeps a pipeline takes the made one, never the dry one
  (`stock.kernelMade` into `kernel.instanceOf`): a kept dry pipeline is a null state at the next real launch. Guards:
  `a dry pass told to make its pipelines`, `kernel: a dry pass that makes its pipelines leaves a real launch`.

<a id="sushi-metallib"></a>
### Precompiled kernels (`sushi.metallib`)

Every Sushi Cooler kernel — stock MLX ops, generated elementwise/gather/cast `ops`, and every custom shared, EXL3/STQ,
and per-arch kernel — ships precompiled in `zig-out/lib/sushi.metallib` (`build.zig:addSushiMetallib`). Cooler never
calls `newLibraryWithSource` at runtime and never falls back to `mlx.metallib`:

- **Single source of truth.** `build.zig:addSushiMetallib` compiles **39 units** (**50,197,936 B /
  47.87 MiB**, **2,855** kernel functions): **17** lean stock MLX units in `src/tensor/metallib/*.metal` (compiled
  with `-fno-fast-math` to match MLX, with small ops consolidated into `stock_small_{a,b}.metal`), **1** whole-file
  MLX kernel (`fence`, which uses `#pragma METAL internals : enable`) in `lib/mlx-src`, and **21** generated Cooler
  units emitted at build time by `src/metallib_gen_main.zig` (18 shared/EXL3/NAX/`ops` shards plus 3 per-arch
  `arch_{dsv41,hy4flash,qwen4}_simd` units) from `src/tensor/metallib_spec.zig` (`ops` / chains) and
  `src/metallib_catalog.zig` (`src/tensor/metallib_shared.zig`, `src/tensor/metallib_exl3.zig` backed by acyclic
  `metallib_exl3_{common,dense,moe,rg}.zig`, and each enabled arch's
  `src/<arch>/metallib.zig` registered in `src/arch/registry.zig`), compiled with `-fmetal-math-mode=safe` so FP32
  transcendentals match `MTLCompileOptions.mathMode = Safe` bit-for-bit.
- **Function-constant-first `KernelSpec` design.** Register every new or changed Cooler custom kernel in
  `metallib_shared.zig`, `metallib_exl3_{dense,moe,rg}.zig` (via `metallib_exl3.zig`), or `src/<arch>/metallib.zig`. **Default to Metal function constants
  (`fc_int` / `fc_bool` / `fc_dtype` / `fc_io_dtype`, `[[function_constant]]`) for most parameters** — rates (`FC_NHW`),
  dimensions, row/tile counts (`R`, `RT`, `TL`), threadgroup sizes (`TG`), partition counts (`NPART`), mode flags,
  direct per-rate codec constants, and (when a kernel has a high-arity dtype cross-product like `sushi_hy4_rms`) raw-byte
  (`uint8_t*`) buffer-erased `.fc_dtype` / `.fc_io_dtype` selectors with hoisted typed row pointers — instead of
  `.ct_int` / `.ct_bool` compile-time sweeps. Metal specializes, constant-folds, and dead-code-eliminates branches at
  PSO creation time and persists the specialized machine code in `archive.bin` (`compiled=0` on warm loads), keeping
  `sushi.metallib` compact, fast to build, and fast to load. Reserve `.ct_int` / `.ct_bool` strictly for:
  1. Buffer element types (`T` / `OUT_T`) or distinct buffer argument signatures (e.g., `_wide` extra output buffers).
  2. MSL/MPP template literals that strictly require `constexpr` (`matmul2d_descriptor(M, N, K)`, `simdgroup_matrix`
     tile dimensions).
  3. Small static `threadgroup` capacity buckets when one worst-case cap would cross the occupancy cliff (e.g.,
     `CAP ∈ {2, 4, 9}` in `gdn_verify_fold` to preserve wave overlap, or `IH <= 16` in `hy4_index_wide`).
  Mark NAX (`MetalPerformancePrimitives`) specs `.nax = true` so they isolate into `*_nax` units and non-NAX GPUs
  (M1–M4) load cleanly. Any kernel or specialization missing from the catalog is refused by name (`error.MetalCompile`,
  surfaced via `metal.lastError()`). See [function-constant design rules](engine-kernels.md#function-constant-design)
  for unrolling, SROA, bounds guards, and occupancy checks.
- **Completeness by construction.** `stock metallib` in `src/tensor/stock_test.zig` walks `metallib_spec.visitOps` and
  `metallib_catalog.visitAll` (the exact same tables `gen-metallib` emits from) and verifies every function resolves in
  `sushi.metallib` plus named refusal of unknown custom kernels.
- **Parallel build and codegen gating.** `zig build` builds `sushi` and `sushi.metallib` concurrently.
  `build.zig:addSushiMetallib` builds `gen-metallib` in `.Debug` (emitting generated units in parallel across up to 16
  threads), shards heavy EXL3 units by instantiation, compiles every `.metal` unit directly to its own `.metallib` in
  parallel (parallelizing `air-lld`), and stitches all per-unit `.metallib`s with
  `xcrun metallib --split-module-without-linking`, which links nothing, in place of one serial `air-lld`. Only `gen-metallib` compiles with `build_options.metallib_codegen = true`; `sushi`,
  `sushi-ubench`, and all test binaries set it `false` so Zig skips analyzing and optimizing build-time-only Metal
  codegen closures (`custom.codegenFn` / `custom.is_codegen`).
- **Library discovery (`src/metallib_path.zig`).** One search serves both the loader and the round-cost stamp:
  `SUSHI_METALLIB` if set (test steps point it at `zig-out/lib/sushi.metallib`), else `sushi.metallib` beside the
  binary (`lib/`, `../lib/`, or flat). A shipped binary never probes a checkout's `zig-out/`, and a missing library is
  logged once with every searched path.

<a id="the-pipeline-manifest"></a>
### The pipeline manifest and binary archive

A complete warm leaves two files in `~/.sushi/cache/pipelines/<scope>-<build>/`:
1. `manifest.bin` (`src/pipeline_manifest.zig`): the recipe of each engine pipeline the process made
   (`tensor/pipeline_registry.zig`, recorded at `stock.kernel`, `stock.kernelFlags`, and `stock.kernelConstants`). A
   recipe names a `sushi.metallib` function and its boolean and int `[[function_constant]]` values (legacy `.source`
   recipes are rejected by `pipeline_cache` with `error.MetalCompile`). A `marker` recipe makes no pipeline: it says
   that a warm (`served warm`, `vision tower`, `hy4 arch warm`, `qwen4 trunk warm`, `qwen4 spec warm`,
   `dsv41 trunk warm`) is whole in the file. The file ends in a SHA-256 of itself; a short, changed or foreign file is
   refused by name and never read partly.
2. `archive.bin` (`MTLBinaryArchive`, `src/metal.zig`, `src/tensor/pipeline_cache.zig`): the compiled GPU pipeline
   machine code for every recipe in the manifest, written atomically (temp + rename) beside `manifest.bin` whenever
   missing, after the recipe count grows, or after a load made a recipe it did not hold: a manifest a request wrote
   again with a pipeline it compiled late names a recipe the archive was not written with, so a load asks the archive
   for each by name (`Report.archive_missed`) and never takes the manifest's count for the archive's. It inherits
   `<scope>-<build>` (binary SHA-256, `sushi.metallib` SHA-256, GPU architecture, OS build, manifest version) and
   is pruned together with older build directories by `manifest.prune`.
   `model_load/warmup.warmLoadWith` stores the manifest and binary archive once vision and served warm complete (`if (plan) |p| p.store() else cooler_pipelines.finalizeLate()` at `src/model_load/warmup.zig:125`) so all ~1,210+ pipelines land in one pass.

- **Every Cooler load keeps one** (`arch/cooler_pipelines.zig`): the arch names its scope (`coolerPipelineScope`, or
  DeepSeek's own load, which also decides from it which warm forwards run); `model_load/cooler_lifecycle.beginPipelinesAsync` kicks off
  manifest preload (`Plan.startAsync`) before weight reads so pipeline creation overlaps with SSD I/O, joining via
  `Plan.await` before `initTrunk`. Pipelines already present in `stock` (`stock.has`) are skipped on reloads, `buildKey`
  is memoized per process, and warm loads whose `pipeline_registry` generation did not advance skip rewriting
  `manifest.bin` and `archive.bin` (`settleMarkers` advances `generation` whenever it drops prior-load markers so stale
  markers are rewritten away). A request that made a pipeline late writes the manifest again
  (`arch_cooler.endRequest`), so the next load makes it ahead. Both the served warm (`served warm`) and the
  architecture-specific warmups (`hy4 arch warm`, `qwen4 trunk warm`, `qwen4 spec warm`, `dsv41 trunk warm`) record
  keyed markers, so a same-key warm load skips redundant warm forwards while preserving live headroom checks. The
  `served warm` marker's key is the manifest's scope plus what the requests are made of: widths, KV scheme and group,
  drafter, the MTP settings its rounds read (`--no-mtp-lookup`, `--max-mtp-ctx`, `--mtp-min-depth`, `--mtp-max-depth`;
  keyed only for a load with a drafter), its bill and the pool settings; a load of another key warms in full. A marker
  is one manifest's: each settle replaces the markers the process holds with that manifest's own, and a manifest is
  written with its load's markers only. A same-key manifest keeps every marker it held, so a warm of another key, or a
  load that failed, never costs a later load of the first its skip (pinned by `cooler contract: a served warm this build
  ran whole`). `matmul.completeFamily` keys by `(dtype, use_nax)` so cold loads capture both `tf32` and `exact_f32`
  `float32` tile families once and warm loads never rewrite `archive.bin`.
- **Direct parallel weight and bulk expert loading with phase overlap**:
  - Resident weights across shards are sorted by `(shard_idx, offset)` and read directly into mapped regions in parallel
    via `expert_io.preadBatch` (up to 8 workers, 16 MiB chunks, zero bounce copies) in both `model_weights.zig` and
    `weights_where.zig`, with single-pass `streamedSplit` metadata scans (`hy4_load.zig`, `dsv41_source.zig`).
  - Rate-grouped expert engines load `loadResident()` and `warmCache()` through `expert_stream.bulkFillGrouped`: a
    single cross-layer coalesced `preadBatch` pass (up to 16 MiB contiguous runs, zero bounce copies, one thread-pool
    barrier across all layers; `fill_marks` tracks up to 2,048 concurrent in-flight slabs).
  - Warm DeepSeek-V4.1 loads overlap `startAsyncWarmCache` with `plan.settle()`, `dsv41_model.init()`, and
    `VisionEncoder.init()`. Resident Hy4-Flash and Qwen3.8 loads overlap `startAsyncResidentLoad` with model/drafter
    init and `ownBuiltWeights`, then call `mlx.engine.touchSync()` to synchronously wire `MTLResidencySet`s before
    background page-cache warms (`ngram table warm`) or first-request serving.
  - All architectures emit the `[load]` phase-timing summary line (`headers`, `read`, `build`, `pipelines`,
    `warm forwards`, `wired`, `expert cache`, `other`, `total`).
- **Key.** `scope` (16 hex) is the pack identity (config.json, index, shard names and sizes) and what shapes the warm
  (context, window, YaRN factor, candidate blocks, drafter, tile order, expert-cache and SSD bytes, resident or
  streamed, dropped experts, and `recipe_env`). `build` (16 hex) is the SHA-256 of the running binary, the SHA-256
  of `sushi.metallib`'s bytes, the GPU architecture, the OS build, and the manifest version. The library's bytes, not
  its size and mtime: a manifest under a build's own key once named a function its library lacked, and a kernel whose
  body changed under its name keeps both. Diagnostics that change no recipe are not in it.
- **Same key.** `Plan.settle` opens `archive.bin` when present (logging a warning and falling back to `sushi.metallib`
  AIR if unreadable) and creates all pipelines on up to 8 worker threads (`(binary archive)` in the `[pipelines]` log
  line, with `N not in it` when the archive was short: those are made from AIR and the load writes it again); the
  inference thread installs them into `pipeline_registry`. Every launch takes its pipeline from the preloaded table
  (`core.pipelines_preloaded`), logging **0 `[engine] compiled` lines** on a warm load. The engine's
  warm forwards are skipped (`WarmScope.mlx` for DeepSeek; `[warm] served requests skipped` for every Cooler arch). A
  reload reads the same recipes again, so `pipeline_registry.putStock` keeps one copy per key, and `encode` allocates
  its buffer once at its exact size so reload loops do not climb in RSS.
- **Plan envelopes** (`pipeline_manifest.PlanEnvelope`, `src/pipeline_manifest.zig`): `<32-hex>.plan.bin` (magic
  `SUSHIPLN`, trailing SHA-256) beside `manifest.bin` inside `<root>/<scope>-<build>/`, shared across all three Cooler
  architectures (`hy4flash`, `dsv41`, and `qwen4` via per-arch `envelopeKeyFor` and
  `cooler_pipelines.loadPlanEnvelope` / `savePlanEnvelope`). Each envelope persists the load's static-bill narrow,
  encode, and wide arena needs plus any arch-private extra payload (e.g. latched GPU kernel grants) keyed by the
  manifest key and all load facts (config, reach, KV width, joined rows, vision bounds, masks), replacing the legacy
  `book-*.bin` format. A repeat warm load (`trusted_warm`, outside `SUSHI_VERIFY_PLAN=1`) reads and verifies the
  envelope instead of re-probing plans.
- **DeepSeek D97 across pipeline builds.** The plan uses the same scope and load facts, with a separate build
  digest covering host engine and arch sources (including dispatch wrappers), build knobs, schema, GPU profile,
  RAM, OS product version and build, and pack layout (config, index, shard sizes, metadata and tensor headers).
  The host digest skips standalone Metal and multiline Metal runs in four audited EXL3 modules.
  A change to the surrounding Zig restores full-file hashing until the compacted SHA-256 in
  `build/engine_digest.zig` is re-audited. The pipeline digest always includes the original shader bytes.
  Unknown GPU architecture, core count, RAM or OS version disables plan reuse. Keep all buffer sizing in the
  hashed host code. Include shader probe results that change allocations in the envelope key and warm marker.
  DeepSeek distinguishes the HC expand chain, TF32 fusion and FP32 fusion even outside tensor parallelism.
  When the newest other build of this scope has a valid manifest and its recipes load successfully, a matching
  checksummed envelope can carry forward to the new directory. Warm forwards still run. Missing identity,
  mismatched or corrupt data, and `SUSHI_VERIFY_PLAN=1` force dry probes.
- **A load whose manifest is the one it found** writes none, and still prunes the older builds of its scope.
- **Another build of the same scope.** The newest such manifest's recipes are preloaded from `sushi.metallib` AIR on
  worker threads, then the full warm runs and writes the new build's `manifest.bin` and `archive.bin`; older build
  directories (beyond the newest other one) and stale manifest-less directories of the same scope (older than
  `orphan_grace_ns`, 1 hour, across directory and entry mtimes) are pruned. A manifest rewritten after load opens
  its root again from the path so a recreated root is never a stale handle (`cooler_pipelines` `reopenRoot`).
- **A warm gap hides behind another build's manifest.** Check warm changes on two same-key loads in a row: both must
  report `0 kernels compiled after the load` (and `0` `[engine] compiled` lines on the warm load).
- **No manifest, or one that cannot be read** (the reason is named): full warm runs, then writes `manifest.bin` and
  `archive.bin`. Any recipe that fails to create from a same-key manifest marks it untrusted and falls back to the full
  warm.
- Written only after a warm that returned without error, through a process-unique temp file and atomic rename. One
  `[pipelines]` line says which case ran. A later warm (the tower's) rewrites the manifest only where a complete one
  stands.
- **A Cooler load whose warm fails does not serve**: a forward of the engine's that fails in the warm fails in a
  request. On MLX a failed warm is a warning and costs requests their compiles.
- **A launch the warm must reach on the release shape is tested at that shape.** The tiny fixtures hold no 5120 x 129280
  head, so the head's 9- to 16-row launch failed only on the release pack and the load warned and served.

## What a forward costs

- `[engine] since load:` (debug, at a request's end) and the decode meter's `[fwd-ubench] engine:` line carry
  dispatches, command buffers, waits, imports, the pool, and the GPU's own times: busy, idle between passes, and
  that idle by pause length and by what the host was building (forward, draft, verify, round end).
- **Every request's end states the GPU time since the last such line at info**: `[engine] GPU busy N ms, idle between
  passes M ms (P% busy) since the last request's line`, the union of the command buffers' spans in that window as
  Metal timed them (`engine.gpuTimeTaken`, reset when the load seals). The window holds every row's work: it is one
  request's own only when that request ran alone. It is the engine's own reading: the dashboard's "busy" is the
  whole Mac's GPU as IOKit reports it.
- **`SUSHI_ENGINE_KERNEL_PROF=1` prices each kernel**: every op's pass is handed over as its own command buffer when
  the next op begins, without a wait, so the GPU stays fed and an op's time runs from the end of the buffer before to
  the end of its own (an op of several dispatches is one row, its kernel names joined by ` + `). A row is a kernel at
  one site: the return addresses of the code that made it, logged as the executable's own addresses for
  `atos -i -o <binary>`, with the bytes its dispatches bind to read and to write (each store once a dispatch; a
  gather's whole table counts). The `[engine-prof] <name>: <n> dispatches, <ms> ms total, <us> us each, reads <r> B,
  writes <w> B a forward; at <addresses>` lines (debug; the top 40 by total GPU time and one remainder line) follow
  `[engine] since load:` and the decode meter's `[fwd-ubench] engine:` line, the latter per forward. Each buffer
  carries Metal's few microseconds of start, so a small op reads high; read shares and large kernels, not the
  forward's wall time. Waiting per op, as it did before, let the clock fall between ops (one untouched kernel read
  57 to 207 us across three loads).
- **`SUSHI_ENGINE_KERNEL_DOUBLE=<text>` prices a kernel inside the forward**: every dispatch whose pipeline name holds
  the text runs a second time behind a barrier (`stats.doubled` counts them), so the decode meter's difference against a
  load without it is what that kernel costs where it runs, overlap and all, at the forward's own clock. The profile above
  times kernels alone at a clock its waits lower. A kernel that reads what it writes is not doubled meaningfully.
  `0`, `off` or empty is off; a bare number or any character but letters, digits and `_` fails the engine's start.
- **Dispatches a forward, one row at 4096 keys, M5 Max, STQ 1.75bpw** (`SUSHI_DECODE_FWD_UBENCH` S=1 and S=3,
  `SUSHI_ENGINE_KERNEL_PROF=1`, `--ssd-budget-gb 108`, 100 forwards, one load each): 1140 on 97995014, 1043 with three glue ops folded into the kernel before them
  (slots of the picks in the router's launch, the window row's ring write in `dsv41_rope_kv_ring`, the index picks' mask in the
  top-k); three rows 1292 and 1154. The profile's GPU ms differ 3.6 times between loads by the clock state the idle gaps leave the GPU in
  (the untouched `fz_down` kernel read 207, 144 and 57 us in three loads), so compare kernels by their time scaled to an untouched
  kernel's, not across loads: the glue removed at one row is `sushi_take` 0.39 ms, `sushi_copy_into` 0.32, `sushi_bin_less` +
  `sushi_where` 0.16 in the base load's clock, and the three fused kernels cost what their first halves did (route 1.080 against 1.079 ms,
  rope 0.632 against 0.669, top-k 0.253 against 0.256).
- **At 131,072 keys the forward grows by the index scan alone** (the same tree with the three folds, same settings, `SUSHI_DECODE_FWD_UBENCH_KV=131072`,
  S=1 and 3 in one load, 60 forwards): 1071 and 1172 dispatches against 1043 and 1154. The attention kernels (`attn_split`, `attn_merge`)
  hold their share (7.7% to 6.2% at one row, 8.8% to 9.0% at three: window plus top-k rows, not keys); the index family
  (`index_scores_*`, `topk*`, `cand_keys`, `pack_fp4`) goes from 2.1 to 5.2% at one row and 2.5 to 4.9% at three, a candidate source
  scanning in full and four later layers scoring only its blocks through `index_scores_gather`. Shares are scaled to `fz_down` within a
  load; the one-row 4096 and 131k loads sat at different clocks (144 and 55 us), so only the three-row ratios are steady.
- **Fusing a dependent pair needs the consumer to read only what its own threadgroup wrote.** `gate` into `route_split` (48 threadgroups
  into one), `attn_split` into `attn_merge` (the S partials), `rows` into `rows_finish` (the k-split partials) and each stage of the
  routed chain fail that test; a last-arrival counter passes it with bytes equal, through a counted launch (Metal rules, above).
- **GPU busy and idle are read from the command buffers** (`GPUStartTime`, `GPUEndTime`), which Metal fills after
  the completion signal: a finished buffer is read at a later prune, in order.
- **The round's verdict stays on the engine** (`dsv41_serving.verdictStream`): the masked argmax over the verify's
  logits is our op, so the host waits once for the picks instead of lending the logits to MLX first. A sampled round
  (temperature, top-k, top-p, seeded or not) takes the same stream: `sampler.probsAllPositions` and the draws run on
  the engine, the filters unchanged and the draws under keys of the engine's own (see Random above); a round puts no
  op on MLX and lends nothing for its draws.

## Proving a change

- A new op: a case in `route.zig` beside its family, red before the op exists.
- DeepSeek: `dsv41 engine:` tests on the tiny STQ fixture hold every verify row to the serial step's bits and one text
  serial and in rounds of any width; Sushi Cooler is proven against MLX, so no test holds it to MLX's bytes.
- **An op takes every count MLX takes.** `stack`, `concatenate` and a kernel's inputs held their parts in a fixed
  64-slot buffer; the release's DSpark bank stacks 256 experts, which no tiny fixture has. A cap is the kernel's own
  (`kernel.max_inputs`), named where it refuses; the real-pack test (`SUSHI_DSV41_REAL_PACK`) runs before a phase closes.
- **A refusal says what it refuses**: an op returns `core.refusing(why, err)`, and the route's message carries the
  restriction (`[engine] quantized_matmul: TensorUnsupported: a mode other than affine, mxfp4 and mxfp8 (nvfp4) is not ported`) and counts it in
  `refusals`. A caller's int is read with `std.math.cast`: a negative group size is a named refusal, not a wrapped cast.
- **A shape is built with `core.Dims`**, whose pieces past `max_dims` are `TensorShape`: split-K wrote index 8 of an
  8-entry buffer for an 8-axis x. A `[max_dims]c_int` written at an offset is the lint rule `shape-offset-write`.
  Split-K's partial sums are `[split, M, N]`, so it takes rows given as any number of axes, as MLX does.
- `src/tensor/` is in `build.zig`'s test scan; a new folder under `src/` has to be added there or its tests never
  compile.
- **In a test the engine takes TF32 from what MLX does, not from the environment** (`matmul.mlxTf32`): MLX reads
  `MLX_ENABLE_TF32` once per process, and in a full `zig build test` it ends up off while the variable is unset, so
  the two matmul and DSpark byte tests failed by rounding only there. A server reads the variable as MLX does.
  A pin or bound that holds on the TF32 tiles keys on `mlx.engine.tf32Units()` (matrix units and TF32 on), never on
  `matrixUnits()`: with `MLX_ENABLE_TF32=0` those boxes run f32 products exactly.
- **A request's wall time is compared on both sides, not only its tok/s**: the decode clock stops at the last token,
  so a wait at the request's end (0.6 s here) showed in no bench column, only in the time to the last stream chunk.
- **A cleanup is checked by the full suite**: a filter compiles only the tests it names, and a type removed as
  unused was still a test's.

- **Error paths are swept by site, not reasoned about or sampled**: one clean run records where each checked call or
  pool ask sits (`mlx.sweepPoints`, `mlx.sweepSites`: the stack above it, hashed), and the sweep fails every site once,
  at its first call and, where the run is short, its last; every armed point must fire. A request is told by the op
  and its three callers; a load by phase, from each phase's root: `load` four frames deep, the warm three (its
  forwards are the request sweeps'), and a fixture whose phase makes another's very calls is not swept twice. A pool
  ask is armed as a site's n-th (`fault.armAt`), since a speculative request's asks do not come in one order. The
  sampled sweeps before reached about 0.04% of a load's 300k to 740k calls and stepped over a request's last token. A tensor released twice is latched and counted (`core.double_releases`), never returned to the pool twice.
- **A handle used after its release is refused by name** (`core.ready`: `TensorUnsupported`): its box waits for the
  next tensor and its store may already be another's. DeepSeek's `Scope.concat` of one part returned the part itself,
  which a joined decode freed and then forwarded; a scope op that makes nothing new returns a handle of its own
  (`Scope.share`), as every other op does.
- **A read of bytes nothing wrote is caught by poison** (`mlx.engine.poison`): every buffer the pool hands out and
  every free one written over, the forwards and requests must give the clean bytes.
- **A zero fill is paid only where bytes are read before they are written.** A buffer new from the device is zeros
  already (`Store.known_zero`, cleared on reuse and under poison), so `ops.zeros` over one writes nothing
  (`Stats.zero_fill_bytes` counts the fills made). A row store's reserve is rows written before they are read, so it
  is made with no fill at all (`ops.reserve` through `mlx_pages.reserveBuffer` and `grownReserve`: `row_store`,
  DeepSeek's `Rows`). A read of a row past the ones held shows under poison: the row store's own test, and a served
  Hy4 conversation (cold, continued and rolled back on its seat, plain and DFly2) and DeepSeek's served decode say
  their clean tokens with 0xFF over every buffer. MLX has no such constructor and still gives zeros.
- **The census counts the engine's work too**: every phase of a Cooler load's life dispatches the same at a later
  load of the process, so a one-time cost that slipped into a request shows as a difference.
- **Kernels are held to MLX over the edges, in tables**: the special floats and every exponent through each
  elementwise op, cast, reduction, sort and scan, and each op over a turned view, a strided slice, a slice of a
  slice, a broadcast and an empty view (`engine elementwise ops, casts, ...`, `engine ops give MLX's bytes over ...`).
  What MLX itself gets wrong or refuses is named in the test ([engine-mlx-gotchas](engine-mlx-gotchas.md#what-mlxs-bytes-depend-on)).
- An op whose result has no elements returns it without a dispatch; a reduction over an axis of no elements into a
  result that has some is refused by name. An MLX array of no elements imports as an empty tensor of ours.
- **`arange` does MLX's arithmetic**: the length from the f64 arguments, the step rounded to the
  dtype as `T(start + step) - T(start)`, each element one fused multiply-add in the dtype; an f64 product cast after
  differed in the bits at a fractional step. A step of 0, a NaN or infinite bound and a count over `INT_MAX` are
  refused by name, as MLX refuses them, and so is an int32 range whose start or first step has no int32 value
  (`engine arange gives MLX's bytes ...`). The stock-op, dense-product and
  gather grids against MLX are `engine reductions, softmax, ...`, `engine dense products ...` and `engine gathers ...`.

## Ruled out

- **Starting the next step before a one-row round's verdict is read.** The next step's embedding and layer 0 were
  queued on the verdict tensor, as MLX's lazy start does for a serial decode. It engaged on about 40 of 100 prose
  rounds (only a round the policy already runs plain predicts a plain successor), verify time per round stayed at
  21.1 to 21.2 ms against 21.0 to 21.1, and prose tok/s stayed inside noise at every rung (M5 Max, AC, STQ 1.75bpw,
  in-process `sushi bench --prose-only --tokens 128`, the change on 537e8e91). The pause between one-row rounds is
  not where prose is won: a one-row verify is 20 to 21 ms on both sides, so it needs less GPU work in the forward.
