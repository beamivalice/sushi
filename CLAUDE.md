The engine is your own code base and you will keep working on this, any defect you did not address today will resurface for you to maintain as debt in the future.

# Sushi — project context for AI

A native Zig inference engine for Apple Silicon serving Qwen3.8-Flash-Next (`qwen4_exp`), GLM-5.3-Flash (`glm5_next`),
DeepSeek-V4.1-Flash (`deepseek_v41`) and, from 1.8.0, Hy4-Flash (`hy_v4_flash`). MiMo-V2.6-Flash (`mimo_v2`) is unsupported from 1.5.1: still served, never
release-gated (no test, bench or tuning for a release). Qwen and MiMo use native MTP and affine8 KV by
default. GLM batches up to four requests over an affine8 MLA latent and FP32 KDA state, with DFlash2; its MTP stays off.
DeepSeek serves one request at a time with streamed experts and DSpark. OpenAI/Anthropic-compatible HTTP, no Python at
serve time. Fork of ddalcu's mlx-serve.

- **sushi** is public code: every change ships with its license, NOTICE and docs story.
- **sashimi** is the PRIVATE quant-creation stack. This repo keeps only the CONSUMER contract (`docs/pack-format.md`,
  the shard-stamp check, `src/fixtures/`, `sushi kld`) and the oracle fixture dumpers (`tests/dump_*_fixtures.py`).
  Converter knowledge goes to `docs/private/`, never a committed file.
- `src/` holds only the five served architectures and their shared machinery. Any other `model_type` is refused by
  name (`ArchitectureUnsupported` → 503), as is an unsupported file format (`ModelFormatUnsupported` → 503).
- Target: an architecture is `src/<arch>/` plus one `src/arch/registry.zig` line, the only place outside its folder
  that names it; shared code names formats, never archs. Adding or dropping one:
  [engine-arch-seam](docs/engine-arch-seam.md).

<a id="docs-index"></a>
## Docs index

This file holds rules and the map. Knowledge, measurements and lessons live in `docs/<category>-<topic>.md`; read the
doc for the area before changing it, and update it in the same landing. A doc about ONE served architecture takes
that architecture as its prefix (`qwen4-`, `mimo2-`, `glm5-`, `dsv41-`); `engine-`, `server-` and the rest are shared.

| doc | what it holds |
|---|---|
| [docs/source-map.md](docs/source-map.md) | which `src/` file holds what, and the doc for each |
| [docs/engine-arch-seam.md](docs/engine-arch-seam.md) | the arch seam: registry, `arch.zig`, `-Darchs`, adding and dropping an arch, the drop test |
| [docs/qwen4-arch.md](docs/qwen4-arch.md) | Flash-Next trunk, hyper-connections, n-gram PLE, oracle and ties, packs |
| [docs/qwen4-perf.md](docs/qwen4-perf.md) | Flash-Next tok/s: decode/MTP ladders, GDN/QSA/HC kernel A/Bs, M1/M2 Max |
| [docs/qwen4-kld.md](docs/qwen4-kld.md) | Flash-Next KLD of every served pack, the KV-width reading |
| [docs/qwen4-qsa-long-context.md](docs/qwen4-qsa-long-context.md) | QSA arms per query width, indexer, long-context admission and bills |
| [docs/mimo2-arch.md](docs/mimo2-arch.md) | MiMo checkpoint, FP8 trunk, rank-local QKV, routing/sinks, sliding ring, bills |
| [docs/mimo2-perf.md](docs/mimo2-perf.md) | MiMo tok/s: context ladders, verify rows, prefill, attention kernels, TTFT |
| [docs/mimo2-kld.md](docs/mimo2-kld.md) | MiMo KLD of the served packs |
| [docs/mimo2-mtp.md](docs/mimo2-mtp.md) | MiMo's three MTP heads, chain and acceptance |
| [docs/glm5-arch.md](docs/glm5-arch.md) | GLM geometry, serving, DFlash2, bills, speed, KLD, lessons |
| [docs/glm5-kernels.md](docs/glm5-kernels.md) | GLM kernels, exactness rules, drift screen, ruled-out list |
| [docs/glm5-perf.md](docs/glm5-perf.md) | GLM tok/s: DFlash2 round levers, three/four-row verify, prefill chunk, long context |
| [docs/glm5-kld.md](docs/glm5-kld.md) | GLM KLD against the native BF16 teacher |
| [docs/glm5-prefix-cache.md](docs/glm5-prefix-cache.md) | GLM cache keys, latent and KDA state, restore, spec state |
| [docs/glm5-clamped-experts.md](docs/glm5-clamped-experts.md) | GLM clamped EXL3 experts |
| [docs/dsv41-arch.md](docs/dsv41-arch.md) | DeepSeek-V4.1-Flash: geometry, FP8 trunk + streamed experts, Engram, CED prefill, oracle, kernels, DSpark, STQ, `--drop-expert`, prefix cache, images |
| [docs/dsv41-memory.md](docs/dsv41-memory.md) | DeepSeek-V4.1 ledger, per-layer cache split, 1M-token state, prefill borrow, resident load |
| [docs/dsv41-64gb-mac.md](docs/dsv41-64gb-mac.md) | DeepSeek-V4.1 STQ 2.7bpw on 64 / 96 / 48 GB Macs: build, wired limits, launch profiles, KLD and speed (Samuel Reed's guide) |
| [docs/dsv41-parity.md](docs/dsv41-parity.md) | DeepSeek-V4.1 against Qwen: feature matrix, larger gaps, live checks |
| [docs/hy4-flash-arch.md](docs/hy4-flash-arch.md) | Hy4-Flash (served from 1.8.0): forward on Sushi Cooler, seams, bills, pack, parity, 1.8.0 parts |
| [docs/hy4-parity.md](docs/hy4-parity.md) | Hy4-Flash against Qwen and DeepSeek: feature matrix, larger gaps, live checks |
| [docs/engine-exl3-experts.md](docs/engine-exl3-experts.md) | EXL3 rate/codebook/window, prefill GEMM, decode chain, f32 SwiGLU, parity bars |
| [docs/encoder.md](docs/encoder.md) | `sushi convert exl3`: flags, what a pack holds, trunk rules, calibration, Hessians, resume, stamps |
| [docs/engine-exl3-encoder.md](docs/engine-exl3-encoder.md) | EXL3 encoder core: trellis search, LDLQ, signs, shard writer, Qwen BF16 reader |
| [docs/mlx-serve-integration.md](docs/mlx-serve-integration.md) | how mlx-serve vendors `sushi_exl3`, the API it calls, what the host owes |
| [docs/mlx-serve-sync.md](docs/mlx-serve-sync.md) | upstream mlx-serve review ledger: cursor, verdicts, how to run the next pass |
| [docs/engine-expert-streaming.md](docs/engine-expert-streaming.md) | SSD budget ledger, per-layer LRU, slab I/O, imatrix capture, discovery |
| [docs/engine-mtp.md](docs/engine-mtp.md) | MTP head, verify invariant, draft re-scoring, round-cost table |
| [docs/engine-kv-cache.md](docs/engine-kv-cache.md) | kv8 default, kv-quant contract, growth, GDN step, byte-stability settings |
| [docs/engine-prefix-cache.md](docs/engine-prefix-cache.md) | hot cache, hybrid restore, trimming, SSD tier, SSD-first, checkouts, spec state |
| [docs/engine-kernels.md](docs/engine-kernels.md) | decode/MoE/prefill/verify kernels, NAX/MPP pitfalls, proving and timing a kernel |
| [docs/engine-own-forward.md](docs/engine-own-forward.md) | the engine of our own (`src/tensor/`): the stream seam, lending and importing, in-place appends, Metal rules, the kernel table against MLX, load warm |
| [docs/engine-mlx-gotchas.md](docs/engine-mlx-gotchas.md) | MLX errors, dtype promotion, barriers, views vs copies, allocator, Zig/tokenizer traps |
| [docs/engine-memory-admission.md](docs/engine-memory-admission.md) | Metal OOM, preflight, auto-context, prefill chunk, admission |
| [docs/bill_redesign.md](docs/bill_redesign.md) | the static Cooler bill's masterplan: plans recorded from the forward, one arena at offsets, storage-owned state, the ledger, the build order and spikes; Hy4 pilot for 1.8.0 |
| [docs/bill_redesign_prompt.md](docs/bill_redesign_prompt.md) | the brief for the engineer who continues the static bill: where it stands, the first assignment, what is fixed, the traps |
| [docs/stage3prompt.md](docs/stage3prompt.md) | the brief for stage 3 of the static bill (Hy4's narrow phases on the arena): what stage 2 left, what is decided, the traps, the tests |
| [docs/server-http-apis.md](docs/server-http-apis.md) | API contracts, streaming, sampling, reasoning budget, constrained JSON, launcher |
| [docs/server-webui.md](docs/server-webui.md) | web UI design: tokens and contrast, salmon accent, motion, logo, tooltips |
| [docs/server-tool-calling.md](docs/server-tool-calling.md) | templates, tool-call parse chain and invariants, think tags, loop stops |
| [docs/server-lifecycle.md](docs/server-lifecycle.md) | arch gate, weight loader, settings precedence, scheduler/batching, threads, media, sushibar |
| [docs/envvar.md](docs/envvar.md) | every env var the engine reads, by kind: read site and cost, docs, flag twins, reads to fix, removed list |
| [docs/flags.md](docs/flags.md) | every launch flag: default, who it is for, keep/cut recommendation, cut list, owner calls |
| [docs/pack-format.md](docs/pack-format.md) | what a pack owes the engine: tensors, `expert_quant`, metadata stamp, window, loader rules |
| [docs/perf-baselines.md](docs/perf-baselines.md) | method, roofline, shared EXL3 kernel timings, release ladders |
| [docs/perf-gpu-power.md](docs/perf-gpu-power.md) | GPU efficiency against clock, the power ceiling macOS moves, a 60 W limit walk; sushi never limits the GPU |
| [docs/bench/v1.4.0/summary.md](docs/bench/v1.4.0/summary.md) | release context ladder and per-model benchmark reports |
| [docs/quality-kld.md](docs/quality-kld.md) | `kld` tool, teacher fixtures, the 16x512 reading, lossless teacher rule |
| [docs/process-ubench.md](docs/process-ubench.md) | `sushi-ubench`: microbench registry, CLI, rungs x arms tables, JSON and compare, the quiet-box steps it takes |
| [docs/process-measurement.md](docs/process-measurement.md) | GPU lock, binary stamp, QoS, cooling, waiting, baseline lookup, recording a number, the release bench, build environment |
| [docs/process-bug-hunt.md](docs/process-bug-hunt.md) | the bug hunt: surfaces, hunters and their scratch tests, the report, synthesis (refactor or normal fix), closing a finding |
| [docs/testsuite.md](docs/testsuite.md) | what a test may be, tiers (`test-host`, gpu, pack, bench), placement, how a test is built, what a change runs |
| [tests/CLAUDE.md](tests/CLAUDE.md) | the integration-test matrix (auto-loads in `tests/`) |

**Private, local-only** (`docs/private/`, gitignored, main checkout only: a worktree reads them from there). Never
link to or quote them from a committed file.

| doc | what it holds |
|---|---|
| `docs/private/sashimi-workflow.md` | converting with sashimi: venv, subcommands, served-pack recipes, imatrix files, stamps, lessons |
| `docs/private/sashimi-codebooks.md` | MCG decision, decoder dead ends, fractional-rate trellis |
| `docs/private/quality-kld-research.md` | KLD of every intermediate and experimental pack, sweeps, how packs were made |
| `docs/private/measurement-raw.md` | the raw-file path behind every committed measurement, keyed by doc and section |
| `docs/private/future.md` | future repo work; read at each release; an entry leaves when it starts or lands |
| `docs/private/fail/` | one file per failed experiment: the numbers that killed it, where its code lives |
| `docs/private/hf-upload.md` | publishing a pack to Hugging Face: staging, card, upload, verification |

Skills: `/release` (release order, gates, CHANGELOG, contributor credit), `/bench` (methodology, claim etiquette),
`/splithunt` (split hunter -> stash -> fresh fixer cycle using `.claude/agents/`), `/deephunt` (parallel file-disjoint hunter-fixer PRs with gated static-first refactor license and independent review-fixer/merger).

## Stack and building

Zig 0.17.1 (`scripts/fetch-zig.sh` stages it at `.zig-toolchain/`); mlx + mlx-c are pinned submodules built NAX-enabled
by `scripts/build-mlx.sh` into `lib/mlx/` (FFI `src/mlx.zig`); chat templates render in Zig (`src/template/`). Min
macOS 26.2. Boxes, macOS 27: M5 Max 128 GB (40-core GPU) and M5 Ultra 256 GB (64-core GPU, about twice the bandwidth,
holds a DeepSeek STQ pack resident, never throttles). A number names its box and compares only with that box's. Bumping
mlx: [process-measurement](docs/process-measurement.md#build-environment-notes).

- **ALWAYS `zig build -Doptimize=ReleaseFast`, never bare `zig build`** (Debug is 2–4× slower ⇒ fake regressions).
  `zig build test` does NOT refresh `zig-out/bin/sushi`: rebuild before any live A/B.
- `zig build` builds `sushi` and `zig-out/lib/sushi.metallib` in parallel (`zig build sushi-metallib` builds the library
  alone). `sushi.metallib` precompiles every Sushi Cooler kernel (stock MLX, `ops`/chains, and all custom EXL3/shared/arch
  kernels); Cooler never compiles Metal source at runtime and never falls back to `mlx.metallib`.
- The MLX host overhead patch and the Metal-buffer accessor are temporary aids of the move off MLX, decode first;
  no other new patch goes on mlx or mlx-c ([engine-mlx-gotchas](docs/engine-mlx-gotchas.md#host-overhead)).
- A git worktree lacks `.zig-toolchain/`, `lib/mlx/` and `lib/mlx-src/`: symlink them from the main checkout. After
  a toolchain/SDK change `rm -rf .zig-cache` (configure-time output is cached).

## Testing — TDD is mandatory

Order: (1) failing test FIRST, for the right reason; (2) minimum code to green; (3) the subset that
[testsuite](docs/testsuite.md#what-a-change-runs) names; (4) refactor. A live curl is NOT a test. A landing runs the
tests its diff can break, once, by name (`-Dtest-filter=` per cell, `SUSHI_CONTRACT_FIXTURE` per fixture, in the
brief); a family filter or all fixtures is full-suite work. No rerun on a no-op rebase.
The full suite runs once at the end of a series of landings and at a version bump. The arch drop test
(`tests/test_arch_drop.sh`) runs only when an architecture joins the family or one is really dropped. A run that
fails is never restarted whole: fix, then run the failed test, the fix's module and the parts not yet reached.

Feature = unit test that fails without it (+ integration script if HTTP-observable). Bug fix = regression test
red→fix→green. Refactor = characterization test first. A live failure revealing a CLASS ships the instance test plus a
corpus entry or invariant in `src/format_corpus_test.zig` plus a rule in the matching doc.

`zig build test-host` runs the MLX-free tier beside a live server. Hermetic: `-Dtest-filter="format corpus"`,
`-Dtest-filter="tool traffic"`. Live scripts and their matrix: `tests/CLAUDE.md`.

- **A test never writes to stdout**: under `zig build test` fd 1 is the build runner's protocol pipe; one stray line
  hangs the runner.
- **A PASSING test prints NOTHING, on either stream**: Zig renders any test stderr as a failure. Diagnostics ride an env
  switch (`SUSHI_EXL3_PARITY_TRACE`). Guard: `tests/test_test_runner_quiet.sh`.
- **A test checks behaviour, never source text** (no `@embedFile` + "this string appears").
- **A source pattern we never want is a lint rule**, as clippy does: one file in `scripts/lint/` on `std.zig.Ast`
  (never a regex), a red probe in `tests/test_lint.sh`, a reason per allowlist entry. `zig build lint` runs in every
  test step.
- **An integration assertion that a MODEL must think/answer/call is a checkpoint expectation**: assert the INVARIANT,
  branch on the model's choice.
- **A test exists to catch an error a change can make.** A parity test against another engine goes once the new one
  is proven, as does a drafter's or MTP head's reference parity (speed, never text; [testsuite](docs/testsuite.md));
  no check repeats over fixtures, lengths or arms on one code path.
- **No unreliable test**: a test whose verdict varies run to run on the same tree is made deterministic (a fixed seed,
  a bounded wait, a structural reading) or removed, naming what still covers it; never rerun until green. No blanket
  long wait: a read waits for its own measured work, a model load once, and a timeout names what it waited for.

## Releases and packs

`/release` holds the process; the perf gate is `tests/bench.sh` on the FINAL tree, on the M5 Ultra, STQ packs only
(from 1.7.4: Qwen STQ 4bpw, DeepSeek STQ 2.7bpw; Hy4 STQ 4bpw from 1.8.0). An EXL3-class pack is benched only for a PR or
release item about it. Deferred repo work goes to `docs/private/future.md`, never agent memory.
- A pack reaches Hugging Face only as the staged, checked copy that `docs/private/hf-upload.md` describes, with an
  owner-approved card.
- **Pair-major only** ([tile order](docs/pack-format.md#tile-order)): every pack we make, convert, re-quantize or repack
  stores its routed experts pair-major, and every serving and streaming path we add or change reads them so; legacy
  Qwen3.8-Flash-Next STQ packs are the one exemption.
- **Adding a pack** (pair-major: [tile order](docs/pack-format.md#tile-order)) updates, in the same landing, its
  `packs` row in `src/<arch>/arch.zig` (`Alias.tier_gb`, `recommend_gb`), the tier table and recommended launch in
  `docs/usage.md`, and the README pack line.

## Conventions

- Minimal DRY Zig; tests at the bottom of each source file; shell integration tests in `tests/`.
- No tracked file names a box's own directories: packs are `${SUSHI_MODELS_DIR:-$HOME/.sushi/models}/<pack>`, run
  outputs `~/.sushi/runs/` (guard: `tests/test_no_local_paths.sh`).
- **Env vars** ([envvar](docs/envvar.md)): a temporary A/B knob is fine while developing; once the answer is known it
  goes with its losing arm. Only diagnostics and live dev levers stay, read once via `diagEnvOn`. A user tradeoff or
  machine-fit setting is a flag, never an env twin.
- **Flags** ([flags](docs/flags.md)): every parsed flag is in `--help`, none hidden; a bad value or unknown argument
  exits with an error before anything runs. Adding, cutting or changing a flag is the owner's decision.
- **Diffs are read by a human: keep them small.** A comment says what the code cannot (a non-obvious WHY, a contract,
  a unit) in one to three lines; never bug history, measurements, dates, PR numbers or a restatement of the code.
- **One story per gotcha, one line per rule**, in the matching doc. CHANGELOG: one user-facing sentence per change,
  no provisional numbers.
- One squash commit per PR, rebased onto main. Its author is the human who takes responsibility for it (an outside PR:
  the contributor's GitHub identity); no AI author or Co-Authored-By trailer.

## Engine invariants (never break; the doc has the why)

- The inference thread is the SOLE mlx caller, even for frees ([engine-mlx-gotchas](docs/engine-mlx-gotchas.md)).
- The weight loader is ONE decision, `model.loadWeightsForConfig` ([server-lifecycle](docs/server-lifecycle.md)).
- An explicit launch flag outranks `model-settings.json`, which outranks the default
  ([server-lifecycle](docs/server-lifecycle.md#settings)).
- A bill follows the storage in the SAME commit; under-billing is a Metal OOM
  ([engine-memory-admission](docs/engine-memory-admission.md)). On Sushi Cooler, which owns its memory, a bill is the
  exact bytes held plus one small, named safety margin: never a hidden multiplier or calibrated uplift.
- Every request runs with a concrete max context and max_tokens (omitted: `--max-tokens`, else the model's default,
  else 32,768); the engine never guesses and the bill uses them ([server-http-apis](docs/server-http-apis.md)).
- A stream and a non-stream answer are the SAME BYTES; emitted tool `arguments` are ALWAYS valid JSON
  ([server-http-apis](docs/server-http-apis.md), [server-tool-calling](docs/server-tool-calling.md)).
- A pack is judged by KLD against a lossless teacher, never by bytes against another pack
  ([quality-kld](docs/quality-kld.md)).
- No lower precision than the reference: a product the model's reference computes in f32 (router, indexer,
  mixes, attention scores where it keeps them f32) stays f32 on every path; no bf16, f16 or split-bf16 arm for it.
- A new or changed Cooler kernel is registered in `src/tensor/metallib_{shared,exl3}.zig` or `src/<arch>/metallib.zig`;
  an unregistered one is refused by name, and `stock metallib` checks completeness. **Function-constant-first by default:**
  parameterize numeric/mode knobs (rates, dimensions, row counts, threadgroup/partition counts, flags) with Metal function
  constants (`fc_int` / `fc_bool`) rather than `.ct_int` / `.ct_bool` sweeps; reserve `.ct_int` / `.ct_bool` strictly for
  buffer/dtype signatures, `constexpr` tile/MPP descriptors, or small static threadgroup capacity buckets required for
  occupancy ([engine-own-forward](docs/engine-own-forward.md#sushi-metallib),
  [engine-kernels](docs/engine-kernels.md#function-constant-design)).
- The engine reads only aggregate machine load and its own I/O timings, states them only in a visible log line, and
  never names another program ([server-lifecycle](docs/server-lifecycle.md#machine-state)).

## Debugging

Server log `~/.sushi/logs/sushi-<port>.log` is THE post-mortem file (`--log-level debug`). Grep its tags:
`jinja render failed`, `[load] chat template:`, `<- N+M tokens`, `tool_msgs=`, `[cache]`, `[spec-stats]`, `[mtp-planner]`,
`[loop-stop]`, `[tool-parse]`, `[admission]`, `[kv-cache]`, `[expert-stream]`, `[disk-cache]`, `[hot-cache]`, `[prefill-trace]`, `[engine]`, `[load]`, `[pipelines]`. Capture traffic: `SUSHI_RAW_DUMP_FILE=<abs>` →
`tests/harvest_tool_traffic.py`. Reproduce tool bugs `stream:false` first; stop your own server by PID, never
`pkill`. `/props` reports `active_bytes`,
`memory.cache_bytes`, `batching`; RSS is blind to Metal.

<a id="team-process"></a>
## Team process

Procedures and examples: [docs/process-measurement.md](docs/process-measurement.md).

**GPU sharing.** The lock is for a quiet run, a recorded timing and a big job whose memory beside the rest could OOM
the box, never to block others; a conversion, tune, KLD, comparison, build or test runs beside its holder when memory
fits (`scripts/gpu-lock.sh rule`, with the M5 Ultra's memory sum).
- Take the lock right before EACH run: `scripts/gpu-lock.sh run <owner> [--max-min N] -- <cmd>` (releases on any
  exit). Declare `--max-min` over ~15 min; model-free tests never take it; `status` shows holder, age, queue.
- Never hold it across a batch, or while analysing, editing, building or waiting. An A B B A re-acquires per arm.
  Every brief that runs on the GPU names the lock.
- A dead `run` holder frees itself. An OVERDUE or idle holder: workers report it; the coordinator verifies, stops it,
  runs `gpu-lock.sh break <holder>`.

**Baselines.** Never rerun an already-recorded old-code baseline: run only the new arm and compare with the recorded
number (within a session, inherit the previous one); run an old baseline only in a clean session or when none exists
for that setting, and say which. Existing pack shards are a converter's byte-identity baseline. Committed docs cite
commit + settings beside every new number; raw-file paths go to `docs/private/measurement-raw.md`.

**Landing perf.** A speedup is real when it is outside run-to-run noise with arms interleaved in one session.
- A real speedup that leaves output bit-identical lands whatever its size.
- A prefill, decode or batching lever worth 2.5% or more is built and tested, never only noted, serial decode and
  spec verify first; one that changes output goes through the KLD gate ([quality-kld](docs/quality-kld.md)).
- A lever is sized as the combined gain of its set (every fusion of one forward, every step of one chain), never one
  step at a time: a set over the bar is built even when no single step is.
- At the gate, lower KLD (closer to the teacher) is always welcome, and KLD need not be exact: shifts up to 3%
  further from the teacher are allowed (under 1% passes; 1–3% needs its own speed-gain justification, not instant
  rejection); a rise past 3% goes to the owner with its speed gain to decide.
- The parity test proves a lot and is trusted for structural exactness; if KLD proves exact on the real pack, no
  separate real-pack exactness rerun is needed to re-verify.
- Exactness is judged on one hardware path: a NAX arm whose bytes differ from the SIMD arm's (new vs old hardware) is
  not an output change. Bytes that diverge by GPU class or generation are hardware divergence: we never chase identical
  bits across GPUs, and a byte pin holds on the GPU class it was proven on.
- An output-changing tweak whose whole set is worth about 1% of a token or less is dropped, not queued.
- Judge a tweak on top of the change it builds on, not alone against the old code.
- An optimization lever is decided by a micro indicator (bytes, a count, `sushi-ubench` arms in one process), confirmed
  by the fast bench (`tests/bench.sh --rungs 4k,8k`, once per landing) and recorded by the release bench (once per
  series; fans at max, no wait for thermal parity): [three tiers](docs/process-measurement.md#optimization-tiers).
- Less work at equal speed is a win: a change that lowers host CPU joules or work counts per token at the same bytes
  and tok/s lands like a speedup ([energy per token](docs/process-measurement.md#energy-per-token)). GPU joules per
  token are a record, never a verdict: a higher clock always costs more per token ([gpu power](docs/perf-gpu-power.md)).

**Measurement hygiene.**
- Rebuild ReleaseFast from the head under test right before any live number; stamp commit + binary mtime beside it.
- Run every CPU-heavy agent job (builds, tests, conversions, timings) under `taskpolicy -a`, and state the QoS, lock
  and baseline beside every number.
- Quiet window: a timed run first touches `~/.sushi/runs/QUIET` and waits until no `zig`/`clang` runs; no worker
  starts a build or test while that file exists. The GPU lock does not stop compiles.
- `QUIET` stalls every worker on the box, so it is requested from the coordinator first, who judges the run before
  granting it: needed, redundant, too much or too little. A reading that load cannot move (bytes, counts, instructions)
  takes the lock, not `QUIET`.
- Once granted, whoever sets `QUIET` broadcasts it at once to the coordinator and every live worker (who, what for, how
  long), writes the same notice into the marker file, and says so again when it clears; workers check the file before
  every build or test, not once per session.
- Measure only what the diff touches: no arm whose code path is unchanged, no metric the change cannot move.
- Bench thermal (M5 Max): [cool the box](docs/process-measurement.md#4b-cool-the-box-before-a-bench) before each server
  and between arms; never slot a GPU job into a bench's cooldown idle. The M5 Ultra needs no cooldown.
- Wait on END markers, PIDs or `pgrep -x`, never `pgrep -f <string>` (the waiting shell matches itself).
- Detach a long job with `nohup perl -e 'use POSIX; POSIX::setsid(); exec @ARGV' zsh <script> > <log> 2>&1 < /dev/null &`
  (macOS has no `setsid`; plain `nohup … &` dies with the tool's session); END marker from an EXIT trap.
- An agent never leaves `sushibar` or a server running for the owner's use: agent shells run reniced, children
  inherit it, and the GPU clocks down ([QoS](docs/process-measurement.md#4-restore-qos-for-agent-launched-jobs)).
- Confirm the load lines (`[kv-cache]`, `[mtp]`, engagement lines) show the intended arm.
- Reported KLD: the eight-category 16x512 fixture to first EOS; a prose-only fixture is a gate, never reported. The
  teacher carries no lossy step of its own.

**Coordinator.** Reports partial work to the owner every :00 and :30 while work runs; relays owner decisions and rule
changes to ALL live workers at once; checks each landing updated its matching doc, and this index when a doc appears.

**Remote CI.** Only `release.yml`: a clean checkout builds, packages, signs. Every other check runs locally: a
landing's subset, the full suite at a series' end, `tests/gate.sh` on the commit a release cuts.

**Workers.** Report progress and blockers to the coordinator; commit per step; don't push or merge unless told; put new
knowledge in the matching doc in the branch.

**Agent memory.** Nothing is saved to agent memory unless the owner says so: a rule goes in this file, knowledge in
`docs/`, deferred work in `docs/private/future.md`.

**Bug hunt** ([process-bug-hunt](docs/process-bug-hunt.md)). New code is closed by a hunt before its phase is called done.
- Three hunters unless the owner sets otherwise, one surface each, each in its own worktree at the head, write and
  run scratch tests on the tiny fixtures; they report, never fix, and name the bug class and its sibling sites for
  every finding.
- The coordinator synthesizes: per component, refactor when the class repeats, has siblings or is made possible by
  the structure; a normal fix only for a one-off. The long-term codebase decides, not today's diff.
- A finding closes by a fix with its regression test, or a test proving the contract: never by argument, never by
  moving it to a later phase. A class a rule can name becomes a lint rule.
- One wave per agent: a hunter or fixer that finishes its round or its batch of findings retires, and a fresh agent
  takes the next surface or batch (no queues carried across waves); the owner sets the team size. A fixer on LOW or
  MED findings in one area may take more tickets there; the coordinator decides which.

**Clean up.** Once a branch lands, remove its worktree and branch (local and remote). When a job ends, stop by PID every
process it started (servers, watchers, `tail -F`, samplers) and delete what it made under `~/.sushi/runs/` and
`~/.claude/jobs/`, keeping only the raw files a committed number cites; packs need the owner.

**Growth policy (ENFORCED).** This file holds rules and links only and stays under 30 KB; every rule bullet is
≤ 3 lines. Knowledge, measurements and war stories go to `docs/` (converter knowledge to `docs/private/`); commit
messages carry the story of a change.

## Licensing

Ported kernels + vendored code are enumerated in `NOTICE` (the ONE place); `LICENSE`/`LICENSE-APACHE-2.0`/`NOTICE`
ride every packaging path (`tests/test_release_workflow_gates.sh`). To enumerate ports, grep comments for
`mlxfast|oMLX|MTPLX|mlx-lm|port`.
