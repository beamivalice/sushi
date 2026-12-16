The engine is your own code base and you will keep working on this, any defect you did not address today will resurface for you to maintain as debt in the future.

# Sushi — Agent & Project Guide

A native Zig engine (`1.9.0` in `build.zig.zon`) for Apple Silicon serving Qwen3.8-Flash-Next (`qwen4_exp`), GLM-5.3-Flash (`glm5_next`),
DeepSeek-V4.1-Flash (`deepseek_v41`), Hy4-Flash (`hy_v4_flash`, from 1.8.0), and experimental Step-5 (`step5_vl`, unshipped — no published STQ pack yet); MiMo-V2.6-Flash (`mimo_v2`) is unsupported from 1.5.1 (never
release-gated). **Sushi Cooler** is the primary Metal engine: Hy4-Flash (`DFly2`, `kv8`, `32`/`16` NAX/SIMD rows or `streamedRowsCap`) and Step-5 (`MTP-3`, `kv8`/`kv6`/`kv4`, `32`/`16` NAX/SIMD rows or `streamedRowsCap`) are
Cooler-only; Qwen (`rowCap 32/16`, MTP, `kv8`) and DeepSeek (`DSpark`, `32`/`16` resident or `streamedRowsCap` when `slots >= 2 * top_k`)
default to Cooler. Legacy MLX opt-outs on Qwen/DeepSeek plus GLM (batch `4`, `kv8` MLA, FP32 KDA, DFlash2), MiMo (`4`, MTP, `kv8`),
and the encoder stay in `1.x` only; **MLX will be cut off in Sushi 2.0**. OpenAI/Anthropic HTTP, no serve-time Python; fork of `ddalcu/mlx-serve`.

- **sushi** is public code: every change ships with its license, NOTICE and docs story.
- **sashimi** is the PRIVATE quant-creation stack. This repo keeps only the CONSUMER contract (`docs/pack-format.md`,
  the shard-stamp check, `src/fixtures/`, `sushi kld`) and the oracle fixture dumpers (`tests/dump_*_fixtures.py`).
  Converter knowledge goes to `docs/private/`, never a committed file.
- `src/` holds only the six registered architectures (five shipped plus experimental/unshipped Step-5) and their shared machinery. Any other `model_type` is refused by
  name (`ArchitectureUnsupported` → 503), as is an unsupported file format (`ModelFormatUnsupported` → 503).
- Target: an architecture is `src/<arch>/` plus one `src/arch/registry.zig` line, the only place outside its folder
  that names it; shared code names formats, never archs. Adding or dropping one:
  [engine-arch-seam](docs/engine-arch-seam.md).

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
2. **Build & verify locally** (always `./.zig-toolchain/zig` 0.17.1 under `taskpolicy -a`):
   - **Shipped binary & GPU tests:** `zig build -Doptimize=ReleaseFast` (`-Dstrip=true` default on `ReleaseFast`, pass `-Dstrip=false` for DWARF; `zig build sushi-metallib` builds `zig-out/lib/sushi.metallib` alone; `-Darchs=<arch>` scopes single-arch builds).
   - **Assert/invariant checks:** `-Doptimize=ReleaseSafe` (defaults `-Dstrip=false`).
   - **Live-fixture GPU tests:** source `tests/lib/fixture_envs.sh`, pass `-Dfixture-cut=true`, and verify **0B stdout + 0B stderr** on every passing Zig test step (`tests/test_test_runner_quiet.sh`).
   - **Shared Zig cache:** `--cache-dir <dir>/zig-cache` (with sibling `<dir>/lib/mlx -> <main>/lib/mlx`).
   - **Swarm resource discipline:** keep `>= 20 GiB` free RAM (`[ram-claim]` / `[ram-release]` around builds/tests), honor `~/.sushi/runs/QUIET` during timed benches, share the GPU for tiny-fixture tests (reserve `scripts/gpu-lock.sh` for quiet timed benches and large-pack jobs).
3. **Pre-PR test-optimization pass (`<= 10 min`, mandatory):** before submitting any PR, run one fast pass over added or touched tests to eliminate avoidable slowness (redundant cold warms/prefills, serial PSO compiles, excess decode/loop iterations) without weakening coverage or tolerances ([docs/process-test-optimization.md](docs/process-test-optimization.md)).
4. **Open a clean PR:** 1 human squash commit rebased onto `origin/main` (zero AI `Co-Authored-By` trailers, zero `docs/private/` or local paths, clean `git merge-tree --write-tree origin/main HEAD`, `AGENTS.md < 30 KB`, matching `docs/` updated). Keep the worktree intact until merged.
5. **Independent Review — choose the exact gate:**
   - **DeepReview (default — ALL production, build, lint, bugfix, kernel, metallib, and structural PRs):** Independent reviewer audits every line for correctness, invariants, memory/precision/metallib contracts, AST-lint bypasses, and leaks; independently runs guards (`tests/test_doc_links.sh`, `tests/test_no_local_paths.sh`, `tests/suite_guards.py`), `zig build lint`, `tests/test_lint.sh`, `exl3-host-check`, `test-host` (`ReleaseSafe`), `zig build -Doptimize=ReleaseFast`, and all affected GPU/server/late suites (`0B/0B`). **DeepReviewers are not limited to read-only:** they may write repro/regression tests to expose bugs, fix them directly on the PR branch right away, and run `-OReleaseFast` micro-probes to expose inefficiencies before approving. Approval requires **0 open P0/P1/P2**.
   - **FastTrack Review (`<= 10 min` cap — pure test-speed PRs ONLY, 0 production edits):** Independent reviewer verifies zero production code changed, audits coverage integrity & correctness (no weakened assertions/tolerances, no dropped coverage axes, no cross-test state leaks or `-Dtest-filter=` breakage), and runs targeted modified filters + `zig build lint` + `tests/suite_guards.py` (`0B/0B`), skipping full `zig build` and unrelated suites. Approval still requires **0 open P0/P1/P2**; any production edit escalates immediately to DeepReview.
6. **Fix → Delta Review:** On `REQUEST_CHANGES`, author fixes every P0/P1/P2 with regression tests, rebases if needed, squashes to 1 commit, force-pushes (`--force-with-lease`), and the same reviewer runs a delta review until **0 open P0/P1/P2**.
7. **Merge & Cleanup (coordinator only):** Verify live PR `headRefOid` matches the approved SHA, squash-merge (`gh pr merge <N> -R beamivalice/sushi --squash --delete-branch`), fast-forward `main`, remove the worktree and local branch, update tracker issues, and retire the worker.

<a id="docs-index"></a>
## Docs index

This file holds rules and the map. Knowledge, measurements and lessons live in `docs/<category>-<topic>.md`; read the
doc for the area before changing it, and update it in the same landing. A doc about ONE served architecture takes
that architecture as its prefix (`qwen4-`, `mimo2-`, `glm5-`, `dsv41-`, `hy4-`, `step5-`); `engine-`, `server-` and the rest are shared.

| doc | what it holds |
|---|---|
| [docs/source-map.md](docs/source-map.md) | which `src/` file holds what, and the doc for each |
| [proof/index.md](proof/index.md) | machine-checked Lean 4.37.0 proof index for bug hunters (what is proved vs open hazards) |
| [docs/usage.md](docs/usage.md) | install, `sushibar`, `pull`/`list`, WebUI downloads, per-Mac launches, flags, coding agents |
| [docs/usage-streaming.md](docs/usage-streaming.md) | pack choice, GPU/user-wire `sysctl` limits, `--memory-budget-gb`, streaming benchmarks |
| [docs/usage-stq.md](docs/usage-stq.md) | `bento quant\|dequant\|verify` quick usage, codebooks, `pair_major` layout, `--hessians`, flags |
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
| [docs/dsv41-memory-plan.md](docs/dsv41-memory-plan.md) | DeepSeek-V4.1 STQ phase-aware memory plan: ranked tradeoffs, landed pieces (1–6), dropped phase swaps |
| [docs/dsv41-64gb-mac.md](docs/dsv41-64gb-mac.md) | DeepSeek-V4.1 STQ 2.7bpw on 64 / 96 / 48 GB Macs: build, wired limits, launch profiles, KLD and speed (Samuel Reed's guide) |
| [docs/dsv41-parity.md](docs/dsv41-parity.md) | DeepSeek-V4.1 against Qwen: feature matrix, larger gaps, live checks |
| [docs/hy4-flash-arch.md](docs/hy4-flash-arch.md) | Hy4-Flash (served from 1.8.0): forward on Sushi Cooler, seams, bills, pack, parity, 1.8.0 parts |
| [docs/hy4-parity.md](docs/hy4-parity.md) | Hy4-Flash against Qwen and DeepSeek: feature matrix, larger gaps, live checks |
| [docs/step5-arch.md](docs/step5-arch.md) | Step-5 (`step5_vl`, experimental/unshipped): Cooler forward, precision contract, DSA sparse attn, MTP-3, prefix cache, static bill, capture |
| [docs/engine-exl3-experts.md](docs/engine-exl3-experts.md) | EXL3 rate/codebook/window, prefill GEMM, decode chain, f32 SwiGLU, parity bars |
| [docs/encoder.md](docs/encoder.md) | `bento pack` / `vision` / `fold`: flags, what a pack holds, trunk rules, calibration, Hessians, resume, stamps |
| [docs/engine-exl3-encoder.md](docs/engine-exl3-encoder.md) | EXL3 encoder core: trellis search, LDLQ, signs, shard writer, Qwen BF16 reader |
| [docs/mlx-serve-integration.md](docs/mlx-serve-integration.md) | how legacy `mlx-serve` vendors `sushi_exl3`, the API it calls, what the MLX host owes |
| [docs/mlx-serve-sync.md](docs/mlx-serve-sync.md) | upstream `mlx-serve` review ledger (legacy MLX reference): cursor, verdicts, next pass |
| [docs/engine-expert-streaming.md](docs/engine-expert-streaming.md) | SSD budget ledger, per-layer LRU, slab I/O, imatrix capture, discovery |
| [docs/engine-mtp.md](docs/engine-mtp.md) | MTP head, verify invariant, draft re-scoring, round-cost table |
| [docs/engine-kv-cache.md](docs/engine-kv-cache.md) | kv8 default, kv-quant contract, growth, GDN step, byte-stability settings |
| [docs/engine-prefix-cache.md](docs/engine-prefix-cache.md) | hot cache, hybrid restore, trimming, SSD tier, SSD-first, checkouts, spec state |
| [docs/engine-kernels.md](docs/engine-kernels.md) | decode/MoE/prefill/verify kernels, NAX/MPP pitfalls, proving and timing a kernel |
| [docs/engine-own-forward.md](docs/engine-own-forward.md) | Sushi Cooler (`src/tensor/`): Metal queue/arenas, dry pipelines & warm reload, metallib, stock kernels |
| [docs/engine-mlx-gotchas.md](docs/engine-mlx-gotchas.md) | legacy MLX (cut in 2.0), mlx-c, and Zig traps: dtypes, barriers, views, allocator, tokenizer |
| [docs/metallib-trim-plan.md](docs/metallib-trim-plan.md) | `sushi.metallib` audit and completed trim record (88.54 → 47.87 MiB, 5,362 → 2,855 funcs, 54 → 39 units) |
| [docs/engine-memory-admission.md](docs/engine-memory-admission.md) | Metal OOM, preflight, auto-context, prefill chunk, admission |
| [docs/bill_redesign.md](docs/bill_redesign.md) | static Cooler bill masterplan: recorded plans, D97 arena, storage-owned state, ledger, build order |
| [docs/bill_redesign_prompt.md](docs/bill_redesign_prompt.md) | static bill continuation brief: status, assignment, fixed decisions, traps |
| [docs/stage3prompt.md](docs/stage3prompt.md) | stage 3 brief (Hy4 narrow phases on arena): stage 2 handoff, decisions, traps, tests |
| [docs/server-http-apis.md](docs/server-http-apis.md) | API contracts, streaming, sampling, reasoning budget, constrained JSON, launcher |
| [docs/server-webui.md](docs/server-webui.md) | web UI design: tokens and contrast, salmon accent, motion, logo, tooltips |
| [docs/server-tool-calling.md](docs/server-tool-calling.md) | templates, tool-call parse chain and invariants, think tags, loop stops |
| [docs/server-lifecycle.md](docs/server-lifecycle.md) | arch gate, weight loader, settings precedence, scheduler/batching, threads, media, sushibar |
| [docs/envvar.md](docs/envvar.md) | env vars by kind: read site and cost, docs, flag twins, reads to fix, removed list |
| [docs/flags.md](docs/flags.md) | launch flags: defaults, audience, keep/cut calls (incl. 2.0 MLX/flag cuts), owner calls |
| [docs/pack-format.md](docs/pack-format.md) | what a pack owes the engine: tensors, `expert_quant`, metadata stamp, window, loader rules |
| [docs/perf-baselines.md](docs/perf-baselines.md) | method, roofline, shared EXL3 kernel timings, release ladders |
| [docs/perf-gpu-power.md](docs/perf-gpu-power.md) | GPU efficiency against clock, the power ceiling macOS moves, a 60 W limit walk; sushi never limits the GPU |
| [docs/ane_research.md](docs/ane_research.md) | M5 Max ANE (`h17g`) vs GPU NAX cleanroom Zig probes, `IOReport` privilege audit, ObjC ABI/error & oracle patterns |
| [docs/bench/v1.9.0-dev3/summary.md](docs/bench/v1.9.0-dev3/summary.md) | release context ladders (`v1.4.0–v1.9.0-dev3`) and per-model benchmark reports |
| [docs/quality-kld.md](docs/quality-kld.md) | `kld` tool, teacher fixtures, the 16x512 reading, lossless teacher rule |
| [docs/process-ubench.md](docs/process-ubench.md) | `sushi-ubench`: microbench registry, CLI, rungs x arms tables, JSON and compare, the quiet-box steps it takes |
| [docs/process-measurement.md](docs/process-measurement.md) | GPU lock, binary stamp, QoS, cooling, waiting, baseline lookup, recording, release bench, build environment |
| [docs/process-bug-hunt.md](docs/process-bug-hunt.md) | bug hunt: surfaces, hunters and scratch tests, report, synthesis (refactor vs normal fix), closing findings |
| [docs/process-pr-review.md](docs/process-pr-review.md) | PR flow (`branch -> PR -> DeepReview or FastTrack -> fix -> merge`), build & swarm review gates |
| [docs/process-test-optimization.md](docs/process-test-optimization.md) | test profiles (`80g`/`200g`), `flock` lanes, LPT waves, `-Dstrip`, M5 Ultra timings, pre-PR speed checklist |
| [docs/testsuite.md](docs/testsuite.md) | what a test may be, tiers (`test-host`, gpu, pack, bench), placement, how a test is built, what a change runs |
| [tests/AGENTS.md](tests/AGENTS.md) | the integration-test matrix (auto-loads in `tests/`) |

**Private, local-only** (`docs/private/`, gitignored, main checkout only; converter/upload notes moved to private `sashimi` repo). Never link to or quote them from a committed file.

| doc | what it holds |
|---|---|
| `docs/private/quality-kld-research.md` | KLD of every intermediate and experimental pack, sweeps, how packs were made |
| `docs/private/measurement-raw.md` | raw-file paths behind committed measurements, keyed by doc and section |
| `docs/private/future.md` | future repo work; read at each release; entries leave when started or landed |
| `docs/private/webui-audit.md` | web UI (`src/webui/`) audit and optimization report |
| `docs/private/fail/` | one file per failed experiment: the numbers that killed it, where its code lives |

Skills: `/release` (release order, gates, CHANGELOG, contributor credit), `/bench` (methodology, claim etiquette),
`/splithunt` (split hunter -> stash -> fresh fixer cycle using `skills/agents/`), `/deephunt` (parallel file-disjoint hunter-fixer PRs with gated static-first refactor license and independent review-fixer/merger).

## Stack and building

Zig 0.17.1 (`scripts/fetch-zig.sh` -> `.zig-toolchain/`) + **Sushi Cooler** (`src/tensor/`, `zig-out/lib/sushi.metallib`,
`MTLBinaryArchive` `archive.bin`), Zig chat templates (`src/template/`), min macOS 26.2. Boxes, macOS 27: M5 Max 128 GB
(40-core GPU) and M5 Ultra 256 GB (64-core GPU, ~2x bandwidth, holds DeepSeek STQ resident, never throttles); numbers compare only per box.

- **ALWAYS `zig build -Doptimize=ReleaseFast`, never bare `zig build`** (Debug is 2–4× slower ⇒ fake regressions; `ReleaseFast`
  defaults to `-Dstrip=true`, pass `-Dstrip=false` for DWARF). `zig build test` does NOT refresh `zig-out/bin/sushi`: rebuild before live A/Bs.
- `zig build` builds `sushi`, `sushibar`, `bento`, and `zig-out/lib/sushi.metallib` in parallel (`zig build bento` builds `bento` + `sushi.metallib` alone; `zig build sushi-metallib` builds the library alone). `sushi.metallib` precompiles every Cooler kernel (stock MLX, `ops`/chains, EXL3/shared/arch); Cooler never compiles Metal source at runtime or falls back to `mlx.metallib`.
- Dry pipeline discovery (`manifest.bin`, `archive.bin`, `<key>.plan.bin` via `cooler_pipelines.zig` / `pipeline_manifest.zig`)
  overlaps pipeline loading with weight I/O (`beginPipelinesAsync`) and reloads D97 plan envelopes (`loadPlanEnvelope` /
  `readPlanEnvelope`); `cooler_warm.zig` runs served warm sweeps (`warmServed`) and `plan_api.zig` drives `choose`/`bound` probes.
- **Legacy MLX (cut off in Sushi 2.0):** `mlx + mlx-c` (`lib/mlx/` built NAX-enabled by `scripts/build-mlx.sh`, FFI `src/mlx.zig`, patches in `patches/`) are frozen `1.x` transition aids only (GLM, MiMo, encoder, Qwen/DeepSeek opt-outs); no new MLX patches or features ([engine-mlx-gotchas](docs/engine-mlx-gotchas.md#host-overhead), [process-measurement](docs/process-measurement.md#build-environment-notes)).
- Worktrees lack `.zig-toolchain/`, `lib/mlx/`, and `lib/mlx-src/` (required by `build.zig` for `sushi.metallib` headers and
  whole-file MLX units): symlink them from the main checkout (`lib/mlxc-src/` only if rebuilding legacy `lib/mlx/`). After a toolchain/SDK change `rm -rf .zig-cache`.
- **Shared Zig cache (`--cache-dir <dir>/zig-cache` / `ZIG_LOCAL_CACHE_DIR`):** add `<dir>/lib/mlx -> <main>/lib/mlx` for
  `@loader_path/../../../lib/mlx/lib` (`tests/gate.sh`); pure-Zig targets hit across worktrees, C/MLX targets hit at a fixed worktree path.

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
`-Dtest-filter="tool traffic"`. Live scripts and their matrix: `tests/AGENTS.md`.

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
- A pack reaches Hugging Face only as the staged, checked copy described in the private `sashimi` repo (`hf-upload`), with an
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

- The inference thread owns **Sushi Cooler** execution and, until **MLX is cut off in Sushi 2.0**, remains the sole caller of legacy MLX, even for frees ([engine-mlx-gotchas](docs/engine-mlx-gotchas.md)).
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
  an unregistered one is refused by name, and `stock metallib` checks completeness ([engine-own-forward](docs/engine-own-forward.md#sushi-metallib)).
- **Function-constant-first:** parameterize numeric/mode knobs (rates, dims, rows, partitions, flags) with `fc_int`/`fc_bool`
  over `.ct_int`/`.ct_bool`; reserve `.ct_*` for buffer/dtype signatures, `constexpr` tile/MPP descriptors, or static
  threadgroup capacity buckets ([engine-kernels](docs/engine-kernels.md#function-constant-design)).
- The engine reads only aggregate machine load and its own I/O timings, states them only in a visible log line, and
  never names another program ([server-lifecycle](docs/server-lifecycle.md#machine-state)).

## Debugging

Server log `~/.sushi/logs/sushi-<port>.log` is THE post-mortem file (`--log-level debug`). Grep its tags:
`jinja render failed`, `[load] chat template:`, `<- N+M tokens`, `tool_msgs=`, `[plan]`, `[warm]`, `[spec-stats]`, `[mtp-planner]`,
`[loop-stop]`, `[tool-parse]`, `[admission]`, `[kv-cache]`, `[expert-stream]`, `[disk-cache]`, `[hot-cache]`, `[prefill-trace]`, `[engine]`, `[ledger]`, `[pipelines]`, `[batched]`, `[grammar]`. Capture traffic: `SUSHI_RAW_DUMP_FILE=<abs>` →
`tests/harvest_tool_traffic.py`. Reproduce tool bugs `stream:false` first; stop your own server by PID, never
`pkill`. `/props` reports `memory.active_bytes`, `memory.cache_bytes`, `memory.process_metal_bytes`, `memory.ledger`, and `batching`; RSS is blind to Metal.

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

**Landing perf.** A speedup is real when outside run-to-run noise with arms interleaved in one session.
- A real bit-identical speedup lands whatever its size.
- A prefill, decode or batching lever >= 2.5% is built and tested, never only noted, serial decode and spec verify
  first; output-changing levers pass the KLD gate ([quality-kld](docs/quality-kld.md)).
- Size a lever as the combined gain of its set (all fusions/steps of one forward/chain), not one step at a time.
- KLD gate: lower KLD is always welcome; rises < 1% pass, 1–3% need speed-gain justification, > 3% go to owner with speed gain to decide.
- Parity tests prove structural exactness; if KLD is exact on the real pack, skip redundant real-pack exactness reruns.
- Exactness is per hardware path: NAX vs SIMD divergence is hardware divergence, never chased across GPU classes;
  byte pins hold on the GPU class they were proven on.
- Drop an output-changing tweak whose whole set saves <= ~1% of a token; judge tweaks on top of what they build on.
- Decide optimization levers by micro indicator (bytes, counts, `sushi-ubench` in one process), confirm with fast bench
  (`tests/bench.sh --rungs 4k,8k`, per landing), record with release bench (per series, fans max): [three tiers](docs/process-measurement.md#optimization-tiers).
- Less work at equal speed wins: lower host CPU joules/work at equal bytes and tok/s lands like a speedup ([energy per token](docs/process-measurement.md#energy-per-token)).
  GPU joules/token are a record only, never a verdict ([gpu power](docs/perf-gpu-power.md)).

**Measurement hygiene.**
- Rebuild ReleaseFast right before any live number; stamp commit + binary mtime beside it.
- Run CPU-heavy agent jobs (builds, tests, conversions, timings) under `taskpolicy -a`; state QoS, lock, baseline.
- `QUIET`: timed runs touch `~/.sushi/runs/QUIET` and wait for `zig`/`clang` to drain; no worker builds/tests while set.
  Request `QUIET` from coordinator first; reads load cannot move (bytes, counts, instructions) take lock only, not `QUIET`.
- Broadcast `QUIET` (who, what, duration) to coordinator + live workers when set/cleared, write notice to marker, and
  check `~/.sushi/runs/QUIET` before every build or test.
- Measure only what the diff touches; on M5 Max [cool the box](docs/process-measurement.md#4b-cool-the-box-before-a-bench)
  before each server and between arms (never slot GPU work into cooldown; M5 Ultra needs no cooldown).
- Wait on END markers, PIDs or `pgrep -x`, never `pgrep -f <string>`. Detach long jobs via
  `nohup perl -e 'use POSIX; POSIX::setsid(); exec @ARGV' zsh <script> > <log> 2>&1 < /dev/null &`; EXIT trap writes END.
- Never leave `sushibar` or servers running for owner's use (agent shells are reniced, GPU clocks down: [QoS](docs/process-measurement.md#4-restore-qos-for-agent-launched-jobs)).
- Confirm load lines (`[kv-cache]`, `[mtp]`, engagement lines) match the arm. Report 8-cat 16x512 KLD to first EOS
  (prose-only is gate only); teachers carry no lossy step.

**PR & review** ([process-pr-review](docs/process-pr-review.md), [AGENTS.md](AGENTS.md)). Flow: `branch (worktree) -> PR -> DeepReview or FastTrack -> fix -> squash-merge -> cleanup`; authors never self-merge.
- **Pre-PR test-speed pass** (≤ 10 min, mandatory): before submitting any PR, run one quick pass over added/touched tests to trim avoidable slowness (redundant warms/prefills, serial PSO compiles, excess loops) without weakening coverage.
- **DeepReview** (default — all prod/build/lint/bugfix/kernel/structural PRs): independent reviewer (not read-only: may write repro tests, fix bugs directly, & run micro-probes) audits diff/invariants, runs builds/tests (`0B`), approves at 0 open P0/P1/P2.
- **FastTrack** (≤ 10 min — pure test-speed PRs, 0 prod edits): independent reviewer checks coverage integrity & correctness and runs targeted modified filters + `zig build lint` + `tests/suite_guards.py` (`0B`); 0 open P0/P1/P2.

**Coordinator & workers.** Coordinator reports partial work every :00/:30, relays owner rules to ALL live workers, verifies doc/index updates, and merges approved PRs. Workers report progress/blockers, commit per step, never push/merge unless told, and update matching docs. Remote CI is `release.yml` only; tests run locally (`tests/gate.sh` on release cut).

**Agent memory.** Save nothing unless owner asks: rules here, knowledge in `docs/`, deferred work in `docs/private/future.md`.

**Bug hunt** ([process-bug-hunt](docs/process-bug-hunt.md)). Close new code with a hunt before phase done: 3 hunters in separate worktrees write/run scratch tests on tiny fixtures, reporting bug classes + siblings without fixing; coordinator refactors repeating classes or fixes one-offs; every finding closes by fix+test (never argument/deferral); one wave per agent.

**Clean up.** After merge, delete worktree + local/remote branch. Stop started processes by PID and clear temp files under `~/.sushi/runs/` and `~/.claude/jobs/` (keep raw files cited by committed numbers); packs need the owner.

**Growth policy (ENFORCED).** Rules and links only, strictly < 30 KB, ≤ 3 lines per bullet. Knowledge/war stories go to `docs/` (converter notes to `docs/private/`); commits carry change history.

## Licensing

Ported kernels + vendored code are enumerated in `NOTICE` (the ONE place); `LICENSE`/`LICENSE-APACHE-2.0`/`NOTICE`
ride every packaging path (`tests/test_release_workflow_gates.sh`). To enumerate ports, grep comments for
`mlxfast|oMLX|MTPLX|mlx-lm|port`.
