The engine is your own code base and you will keep working on this, any defect you did not address today will resurface for you to maintain as debt in the future.

# Sushi — Agent & Project Guide

A native Zig inference server for Apple Silicon (version `1.11.1` in `build.zig.zon`; Zig 0.17.1; macOS 26.2+, M1+),
OpenAI/Anthropic/Gemini HTTP, no serve-time Python; a detached fork of `ddalcu/mlx-serve`, and its guest engine
(`libsushi_engine.dylib`). **Sushi Cooler** (`src/tensor/`, precompiled `sushi.metallib`) is the primary Metal engine;
legacy MLX stays in `1.x` only and **is cut in Sushi 2.0**.

Seven architectures are registered in `src/arch/registry.zig` (`guest` = mlx-serve may route the model type here):

| arch | `model_type` | engine | speculative | status |
|---|---|---|---|---|
| `qwen4` | `qwen4_exp`, `qwen4_moe` | Cooler (`--qwen-mlx-engine` MLX opt-out, 1.x) | MTP | shipped, guest |
| `dsv41` | `deepseek_v41` | Cooler (`--ds41-mlx-engine` MLX opt-out, 1.x) | DSpark | shipped, guest |
| `hy4flash` | `hy_v4_flash` | Cooler only | DFly2 | shipped (1.8.0+), guest |
| `mistral5` | `mistral5`, `mistral_large5` | Cooler only | MTP | shipped (NemoChonk, 1.11.0+), guest |
| `glm5` | `glm5_next` | legacy MLX | DFlash2 | shipped, legacy (cut in 2.0) |
| `step5` | `step5_vl` | Cooler only | MTP-3 | experimental, no published pack |
| `mimo2` | `mimo_v2` | legacy MLX | MTP | unsupported from 1.5.1 (packs still load) |

- **sushi** is public code: every change ships with its license, NOTICE and docs story.
- **sashimi** is the PRIVATE quant-creation stack. This repo keeps only the CONSUMER contract (`docs/pack-format.md`,
  the shard-stamp check, `src/fixtures/`, `sushi kld`, `bento`) and the oracle fixture dumpers (`tests/dump_*_fixtures.py`).
  Converter knowledge goes to `docs/private/`, never a committed file.
- Any other `model_type` is refused by name (`ArchitectureUnsupported`), as is an unknown file format
  (`ModelFormatUnsupported`).
- Target: an architecture is `src/<arch>/` plus one `src/arch/registry.zig` line, the only place outside its folder
  that names it; shared code names formats, never archs ([engine-arch-seam](docs/engine-arch-seam.md)).

## Delivery Workflow (Mandatory)

Every change follows one gated lifecycle — authors **never** push directly to `main` or self-merge:

```text
branch (isolated worktree) -> PR -> DeepReview or FastTrack -> fix -> squash-merge -> cleanup
```

1. **Branch in a file-disjoint worktree** from `origin/main`:
   ```bash
   git worktree add ../sushi-wt-<topic> -b <type>/<topic> origin/main
   cd ../sushi-wt-<topic>
   ln -sfn <main-checkout>/.zig-toolchain .zig-toolchain
   ln -sfn <main-checkout>/lib/mlx lib/mlx
   mkdir -p lib/mlx-src && ln -sfn <main-checkout>/lib/mlx-src/mlx lib/mlx-src/mlx
   ```
   Never commit `.zig-toolchain`, `lib/mlx`, or `lib/mlx-src`.
2. **Build & verify locally** (`./.zig-toolchain/zig`, under `taskpolicy -a`):
   - Shipped binary & GPU tests: `zig build -Doptimize=ReleaseFast`. Assert checks: `-Doptimize=ReleaseSafe`.
   - Live-fixture GPU tests: source `tests/lib/fixture_envs.sh`, pass `-Dfixture-cut=true`; every passing Zig test
     step prints **0 B stdout + 0 B stderr** (`tests/test_test_runner_quiet.sh`).
   - Swarm discipline: keep `>= 20 GiB` free RAM (`[ram-claim]` / `[ram-release]` around builds/tests), honor
     `~/.sushi/runs/QUIET`, share the GPU for tiny-fixture tests (`scripts/gpu-lock.sh` for timed benches, big packs).
3. **Pre-PR test-optimization pass (`<= 10 min`, mandatory):** one pass over added/touched tests to cut avoidable
   slowness without weakening coverage or tolerances ([process-test-optimization](docs/process-test-optimization.md)).
4. **Open a clean PR:** 1 human squash commit rebased onto `origin/main` (no AI `Co-Authored-By`, no `docs/private/`
   or local paths, clean `git merge-tree --write-tree origin/main HEAD`, `AGENTS.md < 30 KB`, matching `docs/` updated).
5. **Independent review — pick the gate:**
   - **DeepReview** (default: production, build, lint, bugfix, kernel, metallib, structural PRs): audit every line for
     correctness, invariants, memory/precision/metallib contracts, lint bypasses, leaks; run the guards
     (`tests/test_doc_links.sh`, `tests/test_no_local_paths.sh`, `tests/suite_guards.py`), `zig build lint`,
     `tests/test_lint.sh`, `test-host` (`ReleaseSafe`), `zig build -Doptimize=ReleaseFast`, and every affected
     GPU/server/late suite (`0B/0B`). Reviewers may add repro tests and fix on the PR branch.
   - **FastTrack** (`<= 10 min`, pure test-speed PRs, 0 production edits): verify no production change, no weakened
     assertion or dropped coverage axis, no `-Dtest-filter=` breakage; run the modified filters, `zig build lint`,
     `tests/suite_guards.py`. Any production edit escalates to DeepReview.
   - Approval requires **0 open P0/P1/P2**.
6. **Fix → delta review:** fix every P0/P1/P2 with a regression test, squash to 1 commit, `--force-with-lease`; the
   same reviewer re-reviews the delta.
7. **Merge & cleanup (coordinator only):** check live `headRefOid` = approved SHA, `gh pr merge <N> -R
   beamivalice/sushi --squash --delete-branch`, fast-forward `main`, remove worktree and branch, update issues.

<a id="docs-index"></a>
## Docs index

This file holds rules and the map. Knowledge, measurements and lessons live in `docs/<category>-<topic>.md`; read the
doc for the area before changing it, and update it in the same landing. A doc about ONE architecture takes its prefix
(`qwen4-`, `dsv41-`, `hy4-`, `mistral5-`, `glm5-`, `step5-`, `mimo2-`); `engine-`, `server-` and the rest are shared.

| doc | what it holds |
|---|---|
| [docs/source-map.md](docs/source-map.md) | which `src/` file holds what, and the doc for each |
| [proof/index.md](proof/index.md) | Lean 4 proof index for bug hunters: what is proved, open hazards |
| [docs/usage.md](docs/usage.md) | install, `sushibar`, `pull`/`list`, per-Mac launches, flags, coding agents |
| [docs/usage-streaming.md](docs/usage-streaming.md) | pack choice, GPU/user-wire `sysctl` limits, `--memory-budget-gb` + `--weight-budget-gb`, streaming numbers |
| [docs/usage-loop.md](docs/usage-loop.md) | looped reasoning (`--loop`, `LoopCD-Hidden`) on DeepSeek-V4.1 and Qwen STQ packs |
| [docs/usage-stq.md](docs/usage-stq.md) | `bento quant\|dequant\|verify`: codebooks, `pair_major` layout, `--hessians`, flags |
| [docs/flags.md](docs/flags.md) | launch flags: defaults, audience, 2.0 cuts, owner calls |
| [docs/envvar.md](docs/envvar.md) | env vars by kind: read site, cost, flag twins, removed list |
| [docs/engine-arch-seam.md](docs/engine-arch-seam.md) | registry, `arch.zig` traits, `-Darchs`, adding and dropping an arch, the drop test |
| [docs/qwen4-arch.md](docs/qwen4-arch.md) | Qwen trunk, hyper-connections, n-gram PLE, oracle, packs |
| [docs/qwen4-perf.md](docs/qwen4-perf.md) | Qwen tok/s: decode/MTP ladders, GDN/QSA/HC kernel A/Bs |
| [docs/qwen4-kld.md](docs/qwen4-kld.md) | Qwen KLD of every served pack |
| [docs/qwen4-qsa-long-context.md](docs/qwen4-qsa-long-context.md) | QSA arms, indexer, long-context admission and bills |
| [docs/dsv41-arch.md](docs/dsv41-arch.md) | DeepSeek-V4.1: geometry, Cooler forward, Engram, DSpark, STQ, `--record-expert-usage`/`--expert-usage-ranking`, prefix cache, images |
| [docs/dsv41-memory.md](docs/dsv41-memory.md) | DeepSeek-V4.1 ledger, per-layer cache split, 1M-token state, resident load |
| [docs/dsv41-memory-plan.md](docs/dsv41-memory-plan.md) | DeepSeek-V4.1 phase-aware memory plan: what landed, what was dropped |
| [docs/dsv41-64gb-mac.md](docs/dsv41-64gb-mac.md) | DeepSeek-V4.1 STQ 2.7bpw on 48/64/96 GB Macs (Samuel Reed's guide) |
| [docs/dsv41-parity.md](docs/dsv41-parity.md) | DeepSeek-V4.1 feature matrix against Qwen, open gaps |
| [docs/hy4-flash-arch.md](docs/hy4-flash-arch.md) | Hy4-Flash: Cooler forward, seams, bills, pack, DFly2 |
| [docs/hy4-parity.md](docs/hy4-parity.md) | Hy4-Flash feature matrix against Qwen and DeepSeek, open gaps |
| [docs/mistral5-arch.md](docs/mistral5-arch.md) | Mistral 5 (NemoChonk): GDP/DSA attention, MXFP4/FAST6/PAIR1 experts, MTP, vision, bill |
| [docs/step5-arch.md](docs/step5-arch.md) | Step-5 (experimental): Cooler forward, DSA sparse attention, MTP-3, bill, capture |
| [docs/glm5-arch.md](docs/glm5-arch.md) | GLM geometry, serving, DFlash2, bills, KLD, lessons |
| [docs/glm5-kernels.md](docs/glm5-kernels.md) | GLM kernels, exactness rules, ruled-out list |
| [docs/glm5-perf.md](docs/glm5-perf.md) | GLM tok/s: DFlash2 levers, verify rows, prefill chunk, long context |
| [docs/glm5-kld.md](docs/glm5-kld.md) | GLM KLD against the BF16 teacher |
| [docs/glm5-prefix-cache.md](docs/glm5-prefix-cache.md) | GLM cache keys, latent and KDA state, restore |
| [docs/glm5-clamped-experts.md](docs/glm5-clamped-experts.md) | GLM clamped EXL3 experts |
| [docs/mimo2-arch.md](docs/mimo2-arch.md) | MiMo (unsupported): checkpoint, FP8 trunk, routing, sliding ring, bills |
| [docs/mimo2-perf.md](docs/mimo2-perf.md) | MiMo tok/s and attention kernels |
| [docs/mimo2-kld.md](docs/mimo2-kld.md) | MiMo KLD |
| [docs/mimo2-mtp.md](docs/mimo2-mtp.md) | MiMo's three MTP heads |
| [docs/engine-own-forward.md](docs/engine-own-forward.md) | Sushi Cooler: Metal queue/arenas, dry pipelines, warm reload, metallib |
| [docs/engine-kernels.md](docs/engine-kernels.md) | decode/MoE/prefill/verify kernels, NAX/MPP pitfalls, proving and timing a kernel |
| [docs/metallib-trim-plan.md](docs/metallib-trim-plan.md) | `sushi.metallib` layout rules and completed trim record |
| [docs/engine-mlx-gotchas.md](docs/engine-mlx-gotchas.md) | legacy MLX (cut in 2.0), mlx-c and Zig traps |
| [docs/engine-memory-admission.md](docs/engine-memory-admission.md) | Metal OOM, preflight, auto-context, prefill chunk, admission |
| [docs/bill_redesign.md](docs/bill_redesign.md) | static Cooler bill: recorded plans, D97 arena, ledger, residency |
| [docs/bill_redesign_prompt.md](docs/bill_redesign_prompt.md) | static bill status note (points to bill_redesign) |
| [docs/stage3prompt.md](docs/stage3prompt.md) | Hy4 arena stage 3 status note (points to bill_redesign) |
| [docs/engine-expert-streaming.md](docs/engine-expert-streaming.md) | SSD budget ledger, per-layer LRU, slab I/O, imatrix capture |
| [docs/engine-mtp.md](docs/engine-mtp.md) | speculative heads (MTP, DSpark, DFly2, DFlash2, MTP-3), verify invariant |
| [docs/engine-kv-cache.md](docs/engine-kv-cache.md) | kv8 default, kv-quant contract, growth, GDN step |
| [docs/engine-prefix-cache.md](docs/engine-prefix-cache.md) | hot cache, hybrid restore, SSD tier, checkouts, spec state |
| [docs/engine-exl3-experts.md](docs/engine-exl3-experts.md) | EXL3 rate/codebook/window, prefill GEMM, decode chain, parity bars |
| [docs/engine-exl3-encoder.md](docs/engine-exl3-encoder.md) | EXL3 encoder core: trellis search, LDLQ, signs, shard writer |
| [docs/encoder.md](docs/encoder.md) | `bento pack`/`vision`/`fold`/`tune`: flags, pack contents, calibration, stamps |
| [docs/pack-format.md](docs/pack-format.md) | what a pack owes the engine: tensors, `expert_quant`, stamp, window, loader rules |
| [docs/quality-kld.md](docs/quality-kld.md) | `sushi kld`, teacher fixtures, the 16x512 reading, lossless teacher rule |
| [docs/server-http-apis.md](docs/server-http-apis.md) | API contracts, streaming, sampling, reasoning budget, constrained JSON |
| [docs/server-tool-calling.md](docs/server-tool-calling.md) | templates, tool-call parse chain and invariants, think tags, loop stops |
| [docs/server-lifecycle.md](docs/server-lifecycle.md) | arch gate, weight loader, settings precedence, scheduler, threads, sushibar |
| [docs/server-webui.md](docs/server-webui.md) | web UI design tokens, contrast, motion, logo |
| [docs/mlx-serve-integration.md](docs/mlx-serve-integration.md) | `libsushi_engine.dylib`: engine ABI, build, release |
| [docs/mlx-serve-sync.md](docs/mlx-serve-sync.md) | upstream `mlx-serve` review ledger |
| [docs/perf-baselines.md](docs/perf-baselines.md) | method, roofline, shared kernel timings, release ladders |
| [docs/perf-gpu-power.md](docs/perf-gpu-power.md) | GPU efficiency against clock and power; sushi never limits the GPU |
| [docs/ane_research.md](docs/ane_research.md) | M5 Max ANE vs GPU NAX probes, `IOReport` audit |
| [docs/bench/v1.11.0/summary.md](docs/bench/v1.11.0/summary.md) | latest release ladder (M5 Ultra); older ones beside it in `docs/bench/` |
| [docs/process-measurement.md](docs/process-measurement.md) | GPU lock, binary stamp, QoS, cooling, baselines, release bench, build environment |
| [docs/process-ubench.md](docs/process-ubench.md) | `sushi-ubench`: microbench registry, CLI, JSON compare |
| [docs/process-bug-hunt.md](docs/process-bug-hunt.md) | bug hunt: surfaces, hunters, scratch tests, synthesis, closing findings |
| [docs/process-pr-review.md](docs/process-pr-review.md) | PR flow and review gates |
| [docs/process-test-optimization.md](docs/process-test-optimization.md) | test profiles, `flock` lanes, LPT waves, pre-PR speed checklist |
| [docs/testsuite.md](docs/testsuite.md) | what a test may be, tiers, placement, what a change runs |
| [tests/AGENTS.md](tests/AGENTS.md) | the integration/guard script matrix (auto-loads in `tests/`) |

**Private, local-only:** `docs/private/` (gitignored, main checkout only: KLD research, raw-measurement paths,
`future.md`, failed experiments). Never link to or quote it from a committed file.

Skills (`skills/`): `/release` (release order, gates, CHANGELOG, credit), `/bench` (methodology, claim etiquette),
`/splithunt` (read-only hunters → fresh fixers, `skills/agents/`), `/deephunt` (parallel file-disjoint hunter-fixer PRs).

## Stack and building

Zig 0.17.1 (`scripts/fetch-zig.sh` → `.zig-toolchain/`), Sushi Cooler (`src/tensor/`, `zig-out/lib/sushi.metallib`,
`MTLBinaryArchive`), Zig chat templates (`src/template/`). Boxes (macOS 27): M5 Max 128 GB (40-core GPU) and M5 Ultra
256 GB (~2x bandwidth, never throttles); numbers compare only per box.

- **ALWAYS `zig build -Doptimize=ReleaseFast`, never bare `zig build`** (Debug is 2–4× slower: fake regressions).
  `-Dstrip` defaults true on ReleaseFast/ReleaseSmall (`-Dstrip=false` for DWARF). `zig build test` does NOT refresh
  `zig-out/bin/sushi`: rebuild before live A/Bs.
- `zig build` installs `sushi`, `sushibar`, `bento` (`src/bento/{core,codecs,pipeline,arch,tune}/`, strict 5-layer DAG
  checked by `scripts/bento_dag.py`, trainer split into `bento_tune.o` via `sushi_bento_tune_run`) and
  `zig-out/lib/sushi.metallib`. Narrower steps: `bento`, `sushi-metallib`, `engine-dylib` (needs `-Denable-mlx=false`),
  `ubench` (`sushi-ubench`), `arch-slice -Dslice-arch=<arch>`; `-Darchs=<a,b>` builds a subset.
- `sushi.metallib` precompiles every Cooler kernel (stock, ops/chains, EXL3/shared/arch); Cooler never compiles Metal
  source at runtime. Dry pipeline discovery (`src/pipeline_manifest.zig`, `src/arch/cooler_pipelines.zig`) loads
  pipelines beside weight I/O and reloads plan envelopes ([engine-own-forward](docs/engine-own-forward.md)).
- **Legacy MLX (cut in 2.0):** `lib/mlx/` (built by `scripts/build-mlx.sh` from the `lib/mlx-src`/`lib/mlxc-src`
  submodules, FFI `src/mlx.zig`, patches in `patches/`) serves GLM, MiMo and the Qwen/DeepSeek opt-outs only; no new
  MLX patches or features ([engine-mlx-gotchas](docs/engine-mlx-gotchas.md)).
- Worktrees lack `.zig-toolchain/`, `lib/mlx/`, `lib/mlx-src/` (needed for `sushi.metallib` headers): symlink them.
  After a toolchain/SDK change `rm -rf .zig-cache`.
- **Shared Zig cache** (`--cache-dir <dir>/zig-cache`): add `<dir>/lib/mlx -> <main>/lib/mlx` (`tests/gate.sh`);
  pure-Zig targets hit across worktrees, C/MLX targets only at a fixed worktree path.

## Testing — TDD is mandatory

Order: (1) failing test FIRST, for the right reason; (2) minimum code to green; (3) the subset
[testsuite](docs/testsuite.md#what-a-change-runs) names; (4) refactor. A live curl is NOT a test. A landing runs the
tests its diff can break, once, by name (`-Dtest-filter=` per cell, `SUSHI_CONTRACT_FIXTURE` per fixture); a family
filter or all fixtures is full-suite work. No rerun on a no-op rebase. The full suite runs at the end of a series and
at a version bump; the arch drop test (`tests/test_arch_drop.sh`) only when an arch joins or is dropped. A failed run
is never restarted whole: fix, then run the failed test, the fix's module and the parts not yet reached.

Feature = unit test that fails without it (+ integration script if HTTP-observable). Bug fix = regression test
red→fix→green. Refactor = characterization test first. A live failure revealing a CLASS ships the instance test, a
corpus entry or invariant in `src/format_corpus_test.zig`, and a rule in the matching doc.

- `zig build test-host`: the MLX-free tier, runs beside a live server (hermetic: `-Dtest-filter="format corpus"`,
  `-Dtest-filter="tool traffic"`). `zig build test-litegpu`: zero-MLX Metal shader tests (`-Dlite-arch=`,
  `-Dlite-filter=`). Live scripts: [tests/AGENTS.md](tests/AGENTS.md).
- `test`/`test-host` memoize passing steps in `.zig-cache/test-results/` (bypass: `-Dtest-cache=false` or
  `SUSHI_TEST_CACHE=0`). Use `test_expect.expectError` (lint-enforced), never `std.testing.expectError`.
- **A test never writes to stdout**: under `zig build test` fd 1 is the build runner's protocol pipe.
- **A PASSING test prints NOTHING on either stream**; diagnostics ride an env switch (e.g. `SUSHI_EXL3_PARITY_TRACE`).
- **A test checks behaviour, never source text** (no `@embedFile` + "this string appears").
- **A source pattern we never want is a lint rule**: one file in `scripts/lint/` on `std.zig.Ast` (never a regex), a
  red probe in `tests/test_lint.sh`, a reason per allowlist entry. `zig build lint` runs in every test step.
- **An assertion that a MODEL must think/answer/call is a checkpoint expectation**: assert the invariant, branch on
  the model's choice.
- **A test exists to catch an error a change can make.** Parity against another engine goes once the new one is
  proven; no check repeats over fixtures, lengths or arms on one code path.
- **No unreliable test**: make it deterministic (fixed seed, bounded wait, structural reading) or remove it, naming
  what still covers it; never rerun until green. No blanket long waits; a timeout names what it waited for.

## Releases and packs

`/release` holds the process; the perf gate is `tests/bench.sh` on the FINAL tree, on the M5 Ultra, STQ packs only.
An EXL3-class pack is benched only for a PR or release item about it. Deferred work goes to `docs/private/future.md`.
- A pack reaches Hugging Face only as the staged, checked copy the private `sashimi` repo describes, with an
  owner-approved card.
- **Pair-major only** ([tile order](docs/pack-format.md#tile-order)): every pack we make or repack stores routed
  experts pair-major and every path we add reads them so; legacy Qwen3.8-Flash-Next STQ packs are the one exemption.
- **Adding a pack** updates, in the same landing, its `packs.aliases` row in `src/<arch>/arch.zig` (`tier_gb`,
  `recommend_gb`, `streams_experts`), the catalog test in `src/arch/config.zig`, the tier table and launch line in
  `docs/usage.md`, and the README pack line.

## Conventions

- Minimal DRY Zig; tests at the bottom of each source file; shell integration tests in `tests/`.
- No tracked file names a box's own directories: packs are `${SUSHI_MODELS_DIR:-$HOME/.sushi/models}/<pack>`, run
  outputs `~/.sushi/runs/` (guard: `tests/test_no_local_paths.sh`).
- **Env vars** ([envvar](docs/envvar.md)): a temporary A/B knob leaves with its losing arm once the answer is known.
  Only diagnostics and live dev levers stay, read once via `diagEnvOn`. A user tradeoff is a flag, never an env twin.
- **Flags** ([flags](docs/flags.md)): every parsed flag is in `--help`, none hidden; a bad value or unknown argument
  exits with an error before anything runs. Adding, cutting or changing a flag is the owner's decision.
- **Diffs are read by a human: keep them small.** A comment says what the code cannot (a WHY, a contract, a unit) in
  one to three lines; never bug history, measurements, dates, PR numbers or a restatement of the code.
- **One story per gotcha, one line per rule**, in the matching doc. CHANGELOG: one user-facing sentence per change.
- One squash commit per PR, rebased onto main, authored by the responsible human (an outside PR: the contributor's
  GitHub identity); no AI author or Co-Authored-By trailer.

## Engine invariants (never break; the doc has the why)

- The inference thread owns Sushi Cooler execution and, until MLX is cut, is the sole caller of MLX, even for frees
  ([engine-mlx-gotchas](docs/engine-mlx-gotchas.md)).
- The weight loader is ONE decision, `model_weights.loadWeightsForConfig` ([server-lifecycle](docs/server-lifecycle.md)).
- An explicit launch flag outranks `model-settings.json`, which outranks the default
  ([server-lifecycle](docs/server-lifecycle.md#settings)).
- A bill follows the storage in the SAME commit; under-billing is a Metal OOM
  ([engine-memory-admission](docs/engine-memory-admission.md)). On Cooler a bill is the exact bytes held plus one
  small, named safety margin: never a hidden multiplier or calibrated uplift.
- Every request runs with a concrete max context and max_tokens (omitted: `--max-tokens`, else the model's setting,
  else `ENGINE_DEFAULT_MAX_TOKENS` = 32,768 in `src/request_policy.zig`); the bill uses them.
- A stream and a non-stream answer are the SAME BYTES; emitted tool `arguments` are ALWAYS valid JSON
  ([server-http-apis](docs/server-http-apis.md), [server-tool-calling](docs/server-tool-calling.md)).
- A pack is judged by KLD against a lossless teacher, never by bytes against another pack
  ([quality-kld](docs/quality-kld.md)).
- No lower precision than the reference: a product the reference computes in f32 (router, indexer, mixes, attention
  scores where it keeps them f32) stays f32 on every path.
- A new or changed Cooler kernel is registered in `src/tensor/metallib_*.zig` or `src/<arch>/metallib.zig`; an
  unregistered one is refused by name ([engine-own-forward](docs/engine-own-forward.md)).
- **Function-constant-first:** numeric/mode knobs (rates, dims, rows, flags) are `fc_int`/`fc_bool`; `.ct_*` only for
  buffer/dtype signatures, `constexpr` tile/MPP descriptors or threadgroup capacity buckets
  ([engine-kernels](docs/engine-kernels.md)).
- The engine reads only aggregate machine load and its own I/O timings, states them only in a visible log line, and
  never names another program ([server-lifecycle](docs/server-lifecycle.md)).

## Debugging

Server log `~/.sushi/logs/sushi-<port>.log` is THE post-mortem file (`--log-level debug`). Grep its tags:
`jinja render failed`, `[load]`, `<- N+M tokens`, `tool_msgs=`, `[plan]`, `[warm]`, `[spec-stats]`, `[mtp-planner]`,
`[loop-stop]`, `[tool-parse]`, `[admission]`, `[kv-cache]`, `[expert-stream]`, `[disk-cache]`, `[hot-cache]`,
`[prefill-trace]`, `[engine]`, `[ledger]`, `[pipelines]`, `[batched]`, `[grammar]`. Capture traffic:
`SUSHI_RAW_DUMP_FILE=<abs>` → `tests/harvest_tool_traffic.py`. Reproduce tool bugs `stream:false` first; stop your
own server by PID, never `pkill`. `/props` reports `memory.active_bytes`, `cache_bytes`, `process_metal_bytes`,
`ledger` and `batching`; RSS is blind to Metal.

<a id="team-process"></a>
## Team process

Procedures: [docs/process-measurement.md](docs/process-measurement.md).

**GPU sharing.** The lock is for a quiet run, a recorded timing, or a big job that could OOM the box beside the rest,
never to block others; builds, tests, KLD and conversions run beside its holder when memory fits
(`scripts/gpu-lock.sh rule`).
- Take it right before EACH run: `scripts/gpu-lock.sh run <owner> [--max-min N] -- <cmd>` (releases on any exit).
  Declare `--max-min` over ~15 min; model-free tests never take it; `status` shows holder, age, queue.
- Never hold it across a batch or while analysing, editing, building or waiting. An A B B A re-acquires per arm.
- A dead `run` holder frees itself; an overdue or idle holder is reported, and the coordinator runs
  `gpu-lock.sh break <holder>`.

**Baselines.** Never rerun a recorded old-code baseline: run the new arm and compare with the recorded number; run an
old baseline only in a clean session or when none exists, and say which. Committed docs cite commit + settings beside
every number; raw-file paths go to `docs/private/`.

**Landing perf.** A speedup is real when outside run-to-run noise with arms interleaved in one session.
- A real bit-identical speedup lands whatever its size.
- A prefill, decode or batching lever >= 2.5% is built and tested, never only noted; output-changing levers pass the
  KLD gate: rises < 1% pass, 1–3% need a speed justification, > 3% go to the owner.
- Size a lever as the combined gain of its set; drop an output-changing tweak whose whole set saves <= ~1%.
- Exactness is per hardware path: NAX vs SIMD divergence is hardware divergence; byte pins hold on the GPU class they
  were proven on. If KLD is exact on the real pack, skip redundant real-pack exactness reruns.
- Decide by micro indicator (bytes, counts, `sushi-ubench`), confirm with fast bench (`tests/bench.sh --rungs 4k,8k`),
  record with release bench ([three tiers](docs/process-measurement.md#optimization-tiers)).
- Less host CPU work at equal bytes and tok/s lands like a speedup; GPU joules/token are a record, never a verdict
  ([perf-gpu-power](docs/perf-gpu-power.md)).

**Measurement hygiene.**
- Rebuild ReleaseFast right before any live number; stamp commit + binary mtime beside it.
- Run CPU-heavy jobs under `taskpolicy -a`; state QoS, lock and baseline.
- `QUIET`: timed runs touch `~/.sushi/runs/QUIET` (request it from the coordinator, broadcast set/clear) and wait for
  `zig`/`clang` to drain; nobody builds or tests while it is set. Load-insensitive reads (bytes, counts) take the lock only.
- Measure only what the diff touches; on the M5 Max cool the box before each server and between arms
  ([process-measurement](docs/process-measurement.md)); the M5 Ultra needs no cooldown.
- Wait on END markers, PIDs or `pgrep -x`, never `pgrep -f <string>`. Detach long jobs with
  `nohup perl -e 'use POSIX; POSIX::setsid(); exec @ARGV' zsh <script> > <log> 2>&1 < /dev/null &`; an EXIT trap writes END.
- Never leave `sushibar` or servers running for the owner (agent shells are reniced, GPU clocks down).
- Confirm load lines (`[kv-cache]`, `[mtp]`, engagement lines) match the arm. Report 8-category 16x512 KLD to first
  EOS; teachers carry no lossy step.

**PR & review:** the Delivery Workflow above ([process-pr-review](docs/process-pr-review.md)).

**Coordinator & workers.** The coordinator reports partial work every :00/:30, relays owner rules to every live worker,
verifies doc/index updates and merges approved PRs. Workers report progress and blockers, commit per step, never
push/merge unless told, and update matching docs. Remote CI is `release.yml` (plus `issue-label-check.yml`); tests run
locally (`tests/gate.sh` on a release cut).

**Agent memory.** Save nothing unless the owner asks: rules here, knowledge in `docs/`, deferred work in
`docs/private/future.md`.

**Bug hunt** ([process-bug-hunt](docs/process-bug-hunt.md)). Close new code with a hunt: hunters in separate worktrees
write scratch tests on tiny fixtures and report bug classes without fixing; the coordinator refactors repeating classes
or fixes one-offs; every finding closes by fix + test, never by argument or deferral.

**Clean up.** After merge, delete worktree and local/remote branch. Stop started processes by PID and clear temp files
under `~/.sushi/runs/` (keep raw files cited by committed numbers); packs need the owner.

**Growth policy (ENFORCED).** Rules and links only, strictly < 30 KB, ≤ 3 lines per bullet. Knowledge goes to
`docs/` (converter notes to `docs/private/`); commits carry change history.

## Licensing

Ported kernels and vendored code are enumerated in `NOTICE` (the ONE place); `LICENSE`, `LICENSE-APACHE-2.0` and
`NOTICE` ride every packaging path (`tests/test_release_workflow_gates.sh`). To enumerate ports, grep comments for
`mlxfast|oMLX|MTPLX|mlx-lm|port`.
