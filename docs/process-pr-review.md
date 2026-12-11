# PR, Build, and Review Workflow

Canonical delivery workflow for coordinators, authors, and independent reviewers working in `sushi` (single-agent or multi-agent swarm). Root engineering rules and the docs index live in [CLAUDE.md](../CLAUDE.md); quick agent bootstrap lives in [AGENTS.md](../AGENTS.md).

## End-to-End Lifecycle

Every change — feature, bugfix, refactor, build improvement, doc rule, or test optimization — follows the same gated pipeline:

```text
branch (isolated worktree)
  -> implement + TDD + local verification
  -> quick test-speed pass (<= 10 min on added/touched tests, zero coverage loss)
  -> 1 clean human squash commit -> push -> open PR
  -> independent review: DeepReview (default) OR FastTrack (pure test-speed PRs only)
  -> fix loop (if REQUEST_CHANGES: fix P0/P1/P2 + regression test -> force-push -> delta review)
  -> APPROVE (0 open P0/P1/P2)
  -> coordinator squash-merges -> fast-forward main -> remove worktree & branch -> retire worker
```

### 1. Branch & Worktree Setup

- Always branch from current `origin/main` in a dedicated sibling git worktree so parallel workers never collide on build caches or dirty trees:
  ```bash
  git worktree add ../sushi-wt-<topic> -b <type>/<topic> origin/main
  cd ../sushi-wt-<topic>
  ln -sfn <main-checkout>/.zig-toolchain .zig-toolchain
  ln -sfn <main-checkout>/lib/mlx lib/mlx
  mkdir -p lib/mlx-src && ln -sfn <main-checkout>/lib/mlx-src/mlx lib/mlx-src/mlx
  ```
- Keep `lib/mlx-src` as a real directory containing the `mlx` symlink so `git status` stays clean; **never** commit `.zig-toolchain`, `lib/mlx`, or `lib/mlx-src`.
- Parallel waves MUST assign **strictly file-disjoint** ownership across active authors. Check `git merge-tree --write-tree origin/main HEAD` before opening or merging any PR.

### 2. How We Build & Verify

- **Toolchain & QoS:** Always invoke `./.zig-toolchain/zig` (Zig `0.17.1`, fetched by `scripts/fetch-zig.sh`) wrapped in `taskpolicy -a` so agent shells do not stay reniced on efficiency cores.
- **ReleaseFast default:** Always build the shipped binary and run perf/GPU tests with `-Doptimize=ReleaseFast` (never bare Debug `zig build` for timings).
  - `ReleaseFast` defaults to `-Dstrip=true` (fast LLVM emit, low RSS); pass `-Dstrip=false` when DWARF symbols are needed.
  - `Debug` and `ReleaseSafe` default to `-Dstrip=false`; run targeted `-Doptimize=ReleaseSafe` tests whenever invariants or `std.debug.assert` paths are touched.
- **Single-arch & metallib:**
  - `zig build -Doptimize=ReleaseFast` builds `sushi`, `sushibar`, and `zig-out/lib/sushi.metallib` in parallel (`zig build sushi-metallib` builds the metallib alone).
  - Pass `-Darchs=<arch>` (e.g. `-Darchs=dsv41`, `-Darchs=qwen4`) when verifying single-arch drop/scoping isolation.
  - Unless a PR intentionally adds/removes Metal kernels, verify `zig-out/lib/sushi.metallib` stays byte-identical (`+0 B`) and `latePipelines() == 0`.
- **Shared Zig cache:** Pass `--cache-dir <dir>/zig-cache` (or `ZIG_LOCAL_CACHE_DIR`) with a sibling `<dir>/lib/mlx -> <main>/lib/mlx` symlink to reuse pure-Zig artifacts across worktrees.
- **Live fixtures & quiet output:**
  - Source `tests/lib/fixture_envs.sh` before live-fixture GPU test runs (`-Dfixture-cut=true` where cut fixtures apply).
  - Every passing Zig test step MUST produce **0 bytes** on both stdout and stderr (`tests/test_test_runner_quiet.sh`).
- **RAM, GPU, and `QUIET` coordination (multi-agent swarms):**
  - Keep at least **20 GiB free RAM** headroom on the host; workers post `[ram-claim]` before builds/tests and `[ram-release]` immediately on completion.
  - Check `~/.sushi/runs/QUIET` before every build/test; pause if `QUIET` is set for a timed benchmark.
  - Tiny-fixture GPU tests share the GPU freely (no `scripts/gpu-lock.sh`); reserve `scripts/gpu-lock.sh` for quiet timed benches and large-pack jobs that could OOM beside other work.

### 3. PR Hygiene (Before Requesting Review)

- **Quick test-optimization pass (`<= 10 min`, mandatory):** before submitting any PR, run one fast pass over newly added or modified tests to trim avoidable slowness (redundant cold warms/prefills, serial PSO compiles, over-long decode/sweep loops) without weakening coverage, tolerances, or standalone `-Dtest-filter=` behavior.
- **1 clean human squash commit**, rebased onto current `origin/main`.
- Author/committer is the responsible human (external PRs keep the contributor's GitHub identity); **zero** AI `Co-Authored-By` trailers.
- **Zero** `docs/private/` references or local machine paths (`tests/test_no_local_paths.sh`), valid doc/test links (`tests/test_doc_links.sh`), `CLAUDE.md` strictly `< 30 KB`, and matching `docs/` updated in the same PR.
- Authors **never self-merge**; keep the worktree intact until the coordinator merges so follow-up fixes are instant.

---

## Review Modes: DeepReview vs. FastTrack

Every PR is reviewed by an **independent reviewer** (never the author). The coordinator selects the review mode based on the PR's scope:

| Dimension | DeepReview (Default) | FastTrack Review |
|---|---|---|
| **Eligible PRs** | All production code, kernels, metallib, bills/memory, scheduler, HTTP/API, build system (`build.zig`), lint rules (`scripts/lint/`), bugfixes, refactors, and doc/contract changes | **Strictly pure test-speed / test-harness optimization PRs** with **0 production code edits** |
| **Time budget** | Thorough (no artificial cap) | **≤ 10 minutes wall-clock cap** |
| **Primary focus** | Adversarial correctness, edge cases, invariants, security/bypass resistance, memory/precision/metallib contracts, full independent verification | **Coverage integrity & correctness** (zero weakened assertions/tolerances, zero dropped coverage axes, zero cross-test state leaks or filter regressions) |
| **Verification scope** | Full diff-relevant verification: guards, `zig build lint`, `tests/test_lint.sh`, `exl3-host-check`, `test-host` (`ReleaseSafe`), `zig build -Doptimize=ReleaseFast` (+ metallib check), and all affected GPU / late-pipeline / server suites (`ReleaseFast` + `ReleaseSafe` as relevant) | Targeted verification ONLY: `tests/test_doc_links.sh`, `tests/test_no_local_paths.sh`, `tests/suite_guards.py`, `zig build lint`, and the modified test steps / filters in `ReleaseFast -Dfixture-cut=true` (skip full `zig build` and unrelated suites) |
| **Approval bar** | **0 open P0 / P1 / P2** | **0 open P0 / P1 / P2** |

### DeepReview Protocol (Default — Mandatory for Production PRs)

1. **Hygiene & mergeability:** Verify 1 clean human squash commit, zero AI trailers, zero forbidden/local paths, `lib/mlx-src` untouched, clean `git merge-tree --write-tree origin/main HEAD`, `CLAUDE.md < 30 KB`, and strictly scoped files.
2. **Adversarial diff audit (non-read-only):** Read every changed line looking for real defects — memory/bill/ledger under-billing, f32 precision regressions, error-path resource/CF/Metal leaks, race conditions, silently skipped tests, AST-lint bypasses (empirically probe any new lint rule against the compiled `lint` binary), algorithmic inefficiencies, or weakened test bars. **DeepReviewers are not limited to read-only:** they may write repro/regression tests to expose bugs, apply fixes directly on the PR branch right away, and run noise-free `-OReleaseFast` micro-probes to expose inefficiencies or performance regressions (commit cleanly without AI `Co-Authored-By` trailers and re-run full verification).
3. **Independent local execution:** Never trust the author's reported test output alone. Independently run guards, lint, host tests (`ReleaseSafe`), `zig build -Doptimize=ReleaseFast` (verifying `sushi.metallib` size), and every diff-relevant GPU/server/late-pipeline suite, asserting `0B/0B` stdout/stderr on every passing Zig step.
4. **Structured verdict:** Classify findings as `P0` (crash/corruption/security/broken build), `P1` (correctness bug, missed invariant, coverage hole, bypass), `P2` (edge-case defect, resource leak, fragile fallback), or non-blocking nit.
   - Any open `P0`/`P1`/`P2` → **`REQUEST_CHANGES`** with concrete file:line repros and fixes.
   - Zero open `P0`/`P1`/`P2` → **`APPROVE`** with exact verified SHA and command summary.

### FastTrack Review Protocol (≤ 10 min — Pure Test-Speed PRs Only)

1. **Strict scope gate:** Confirm **zero production code edits**. If a test block or test-only helper lives inside a production `.zig` file, verify every modified line is strictly test-only (`test "..."` blocks or test-only helpers unreachable from production). If any production logic changed, escalate immediately to **DeepReview**.
2. **Coverage integrity & correctness audit:** Verify that every speedup (deduplicating probes, sharing prefills/fixtures, parallelizing PSO compilation, switching `loadServed` → `loadLight` when only ledger state is tested, trimming redundant decode steps, hoisting invariant references) preserves:
   - Exact assertions, tolerances (`rel_rmse`, byte equality, `latePipelines() == 0`, `Sheet.now()`), and error-path checks.
   - All kernel/dtype/width/branch coverage axes without blind spots.
   - Standalone `-Dtest-filter=` execution and clean state restore (`defer` cleanup, zero cross-test pollution, zero data races in parallel test helpers).
3. **Targeted independent verification (≤ 10 min):** Run `tests/test_doc_links.sh`, `tests/test_no_local_paths.sh`, `python3 tests/suite_guards.py`, `zig build lint`, and the modified test steps / filters in `ReleaseFast -Dfixture-cut=true` (strict `0B/0B` stdout/stderr). Skip full `zig build` and unrelated suites.
4. **Verdict:** Any coverage regression, weakened bar, flake, or race condition is still `REQUEST_CHANGES`; otherwise **`APPROVE`** with verified SHA and measured timings.

---

## Fix Loop, Merge, and Cleanup

1. **Fix → Delta Review:** On `REQUEST_CHANGES`, the author fixes every `P0`/`P1`/`P2` finding, adds regression tests/probes, rebases cleanly onto latest `origin/main` if needed, squashes to 1 clean commit, force-pushes (`--force-with-lease`), and notifies the same reviewer. The reviewer runs a focused **delta review** verifying each finding is closed + clean mergeability + affected verification steps.
2. **Merge (Coordinator Only):**
   - Confirm the PR's live GitHub `headRefOid` matches the exact SHA the reviewer `APPROVE`d.
   - Squash-merge via `gh pr merge <N> -R beamivalice/sushi --squash --delete-branch`.
   - Fast-forward local `main` (`git fetch origin main && git pull --ff-only origin main`).
3. **Cleanup:**
   - Remove the author's worktree and local branch (`rm -rf <worktree> && git worktree prune && git branch -D <branch>`).
   - Check off completed items in the active milestone tracker issue and retire the worker.
   - Run the full suite (`zig build test-build` + `zig build test -Doptimize=ReleaseFast -Dfixture-cut=true` with `tests/lib/fixture_envs.sh`) once at the end of a wave or before a release cut (`tests/gate.sh`).
