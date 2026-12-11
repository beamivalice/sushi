# Sushi — Agent & Coordinator Guide

> **Canonical engineering rules & docs index:** read [CLAUDE.md](CLAUDE.md) first (all engine invariants, TDD rules, measurement hygiene, and the full `docs/` map live there). Full PR/review checklists live in [docs/process-pr-review.md](docs/process-pr-review.md).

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
4. **Open a clean PR:** 1 human squash commit rebased onto `origin/main` (zero AI `Co-Authored-By` trailers, zero `docs/private/` or local paths, clean `git merge-tree --write-tree origin/main HEAD`, `CLAUDE.md < 30 KB`, matching `docs/` updated). Keep the worktree intact until merged.
5. **Independent Review — choose the exact gate:**
   - **DeepReview (default — ALL production, build, lint, bugfix, kernel, metallib, and structural PRs):** Independent reviewer audits every line for correctness, invariants, memory/precision/metallib contracts, AST-lint bypasses, and leaks; independently runs guards (`tests/test_doc_links.sh`, `tests/test_no_local_paths.sh`, `tests/suite_guards.py`), `zig build lint`, `tests/test_lint.sh`, `exl3-host-check`, `test-host` (`ReleaseSafe`), `zig build -Doptimize=ReleaseFast`, and all affected GPU/server/late suites (`0B/0B`). **DeepReviewers are not limited to read-only:** they may write repro/regression tests to expose bugs, fix them directly on the PR branch right away, and run `-OReleaseFast` micro-probes to expose inefficiencies before approving. Approval requires **0 open P0/P1/P2**.
   - **FastTrack Review (`<= 10 min` cap — pure test-speed PRs ONLY, 0 production edits):** Independent reviewer verifies zero production code changed, audits coverage integrity & correctness (no weakened assertions/tolerances, no dropped coverage axes, no cross-test state leaks or `-Dtest-filter=` breakage), and runs targeted modified filters + `zig build lint` + `tests/suite_guards.py` (`0B/0B`), skipping full `zig build` and unrelated suites. Approval still requires **0 open P0/P1/P2**; any production edit escalates immediately to DeepReview.
6. **Fix → Delta Review:** On `REQUEST_CHANGES`, author fixes every P0/P1/P2 with regression tests, rebases if needed, squashes to 1 commit, force-pushes (`--force-with-lease`), and the same reviewer runs a delta review until **0 open P0/P1/P2**.
7. **Merge & Cleanup (coordinator only):** Verify live PR `headRefOid` matches the approved SHA, squash-merge (`gh pr merge <N> -R beamivalice/sushi --squash --delete-branch`), fast-forward `main`, remove the worktree and local branch, update tracker issues, and retire the worker.
