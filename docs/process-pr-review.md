# PR, Build, and Review Workflow

Canonical delivery workflow for coordinators, authors, and independent reviewers in `sushi`. Root engineering rules and
the docs index live in [AGENTS.md](../AGENTS.md).

## End-to-End Lifecycle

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

- Branch from current `origin/main` in a dedicated sibling git worktree so parallel workers never collide on build
  caches or dirty trees:
  ```bash
  git worktree add ../sushi-wt-<topic> -b <type>/<topic> origin/main
  cd ../sushi-wt-<topic>
  ln -sfn <main-checkout>/.zig-toolchain .zig-toolchain
  ln -sfn <main-checkout>/lib/mlx lib/mlx
  mkdir -p lib/mlx-src && ln -sfn <main-checkout>/lib/mlx-src/mlx lib/mlx-src/mlx
  ```
- Keep `lib/mlx-src` as a real directory containing the `mlx` symlink so `git status` stays clean; **never** commit
  `.zig-toolchain`, `lib/mlx`, or `lib/mlx-src`.
- Parallel waves MUST assign **strictly file-disjoint** ownership across active authors. Check
  `git merge-tree --write-tree origin/main HEAD` before opening or merging any PR.

### 2. How We Build & Verify

- **Toolchain & QoS:** Invoke `./.zig-toolchain/zig` (Zig `0.17.1`, fetched by `scripts/fetch-zig.sh`) under
  `taskpolicy -a` so agent shells are not pinned to efficiency cores.
- **Optimization & strip defaults (`build.zig`):**
  - Build the shipped binary and run perf/GPU tests with `-Doptimize=ReleaseFast`.
  - `-Dstrip` defaults to `true` on `ReleaseFast`/`ReleaseSmall` and `false` on `Debug`/`ReleaseSafe`; pass
    `-Dstrip=false` when DWARF symbols are needed.
  - Run targeted `-Doptimize=ReleaseSafe` tests whenever invariants or `std.debug.assert` paths are touched.
- **Default install, single-arch, & metallib:**
  - `zig build -Doptimize=ReleaseFast` builds and installs `sushi`, `sushibar`, `gen-metallib`,
    `zig-out/lib/sushi.metallib`, and `zig-out/lib/sushi.metallib.manifest.json` (`zig build sushi-metallib` builds the
    metallib alone).
  - Pass `-Darchs=<arch>` (e.g. `-Darchs=dsv41`, `-Darchs=qwen4`) when verifying single-arch drop/scoping isolation.
  - Unless a PR intentionally adds/removes Metal kernels, verify `zig-out/lib/sushi.metallib` stays byte-identical
    (`+0 B`) and `latePipelines() == 0`.
- **Shared Zig cache:** Pass `--cache-dir <dir>/zig-cache` (or `ZIG_LOCAL_CACHE_DIR`) with a sibling
  `<dir>/lib/mlx -> <main>/lib/mlx` symlink to reuse pure-Zig artifacts across worktrees.
- **Live fixtures & quiet output:**
  - Source `tests/lib/fixture_envs.sh` before live-fixture GPU runs (`-Dfixture-cut=true` when `QWEN4_TEST_MODEL`
    points to a Qwen cut or pack).
  - Every passing Zig test step MUST produce **0 bytes** on both stdout and stderr (`tests/test_test_runner_quiet.sh`).
- **RAM, GPU, and `QUIET` coordination (multi-agent swarms):**
  - Keep >= **20 GiB free RAM** headroom; workers post `[ram-claim]` before builds/tests and `[ram-release]` on exit.
  - Check `~/.sushi/runs/QUIET` before every build/test; pause if `QUIET` is set for a timed benchmark.
  - Tiny-fixture GPU tests share the GPU freely; reserve `scripts/gpu-lock.sh` for quiet timed benches and large-pack
    jobs that could OOM beside other work.

### 3. PR Hygiene (Before Requesting Review)

- **Quick test-optimization pass (`<= 10 min`, mandatory):** Trim avoidable slowness in added/touched tests (redundant
  cold warms/prefills, serial PSO compiles, excess decode/sweep loops) without weakening coverage, tolerances, or
  standalone `-Dtest-filter=` behavior ([process-test-optimization](process-test-optimization.md)).
- **1 clean human squash commit**, rebased onto current `origin/main`, authored by the responsible human (external PRs
  keep the contributor's GitHub identity), with **zero** AI `Co-Authored-By` trailers.
- **Zero** `docs/private/` references or local paths (`tests/test_no_local_paths.sh`), valid doc/test links
  (`tests/test_doc_links.sh`), `AGENTS.md < 30 KB`, and matching `docs/` updated in the same PR.
- Authors **never self-merge**; keep the worktree intact until merged so follow-up fixes are immediate.

---

## Review Modes: DeepReview vs. FastTrack

Every PR is reviewed by an **independent reviewer** (never the author):

| Dimension | DeepReview (Default) | FastTrack Review |
|---|---|---|
| **Eligible PRs** | All production code, kernels, metallib, bills/memory, scheduler, HTTP/API, `build.zig`, `scripts/lint/`, bugfixes, refactors, and doc/contract changes | **Strictly pure test-speed / test-harness optimization PRs** with **0 production code edits** |
| **Time budget** | Thorough (no cap) | **<= 10 min wall-clock cap** |
| **Primary focus** | Adversarial correctness, edge cases, invariants, bypass resistance, memory/precision/metallib contracts, full independent verification | **Coverage integrity & correctness** (no weakened assertions/tolerances, no dropped coverage axes, no cross-test state leaks or filter regressions) |
| **Verification** | `tests/hermetic_guards.sh`, `zig build lint`, `tests/test_lint.sh`, `test-host` (`ReleaseSafe`), `zig build -Doptimize=ReleaseFast` (+ metallib check), and all diff-relevant GPU / late-pipeline / server suites | Targeted only: `tests/test_doc_links.sh`, `tests/test_no_local_paths.sh`, `zig build lint`, and modified test steps/filters in `ReleaseFast -Dfixture-cut=true` |
| **Approval bar** | **0 open P0 / P1 / P2** | **0 open P0 / P1 / P2** |

### DeepReview Protocol (Default)

1. **Hygiene & mergeability:** 1 clean human squash commit, zero AI trailers, zero local/private paths, `lib/mlx-src`
   untouched, clean `git merge-tree --write-tree origin/main HEAD`, `AGENTS.md < 30 KB`, strictly scoped files.
2. **Adversarial diff audit (non-read-only):** Inspect every changed line for bill/ledger under-billing, `f32`
   precision regressions, error-path resource/CF/Metal leaks, races, silent skips, AST-lint bypasses (probe new rules
   against the compiled `lint` binary), inefficiencies, or weakened tests. Reviewers may write repro/regression tests,
   apply fixes directly on the PR branch, and run noise-free `-OReleaseFast` micro-probes (commit cleanly without AI
   trailers and re-verify).
3. **Independent local execution:** Never rely on author-reported results. Run guards, lint, `test-host`
   (`ReleaseSafe`), `zig build -Doptimize=ReleaseFast` (checking `sushi.metallib` size), and all affected GPU/server
   suites, asserting `0B/0B` stdout/stderr on every passing Zig step.
4. **Verdict:** Classify findings as `P0` (crash/corruption/security/broken build), `P1` (correctness bug, missed
   invariant, coverage hole, bypass), `P2` (edge-case defect, leak, fragile fallback), or nit. Any open `P0`/`P1`/`P2`
   -> **`REQUEST_CHANGES`** with file:line repros; 0 open -> **`APPROVE`** with verified SHA and command summary.

### FastTrack Review Protocol (<= 10 min, Pure Test-Speed PRs Only)

1. **Scope gate:** Confirm **zero production code edits** (any modified line in a production `.zig` file must be inside
   `test "..."` or a test-only helper unreachable from production); otherwise escalate immediately to **DeepReview**.
2. **Coverage & isolation audit:** Verify every speedup (deduplicating probes, sharing warms/fixtures, parallel PSO
   compiles, `loadServed` -> `loadLight` for ledger-only checks, trimming redundant steps) preserves exact assertions,
   tolerances (`rel_rmse`, byte equality, `latePipelines() == 0`, `Sheet.now()`), all kernel/dtype/width/branch axes,
   standalone `-Dtest-filter=` execution, and clean `defer` state restore with zero races.
3. **Targeted verification (<= 10 min):** Run `tests/test_doc_links.sh`, `tests/test_no_local_paths.sh`,
   `zig build lint`, and the modified test steps/filters in `ReleaseFast -Dfixture-cut=true` (`0B/0B` stdout/stderr).
   Skip full `zig build` and unrelated suites.
4. **Verdict:** Any coverage drop, weakened bar, flake, or race -> **`REQUEST_CHANGES`**; else **`APPROVE`** with
   verified SHA and measured timings.

---

## Fix Loop, Merge, and Cleanup

1. **Fix -> Delta Review:** On `REQUEST_CHANGES`, fix every `P0`/`P1`/`P2`, add regression tests, rebase onto
   `origin/main`, squash to 1 clean commit, force-push (`--force-with-lease`), and notify the same reviewer for a
   focused delta review.
2. **Merge (Coordinator Only):** Confirm live GitHub `headRefOid` matches the `APPROVE`d SHA, squash-merge via
   `gh pr merge <N> -R beamivalice/sushi --squash --delete-branch`, and fast-forward local `main`
   (`git fetch origin main && git pull --ff-only origin main`).
3. **Cleanup:** Remove worktree and branch (`rm -rf <worktree> && git worktree prune && git branch -D <branch>`), update
   the milestone tracker, retire the worker, and run the full suite (`zig build test-build` +
   `zig build test -Doptimize=ReleaseFast -Dfixture-cut=true` with `tests/lib/fixture_envs.sh`) at wave end or before
   release (`tests/gate.sh`).
