---
name: deephunt
description: Run a parallel multi-area sushi bug hunt and fix cycle as the coordinator — measure churn since a base tag or commit, partition into N strictly file-disjoint areas in isolated worktrees, launch end-to-end area hunter-fixers (with a static-first small-refactor license behind a coordinator challenge gate) that each open a verified PR, then route every finished PR through an independent adversarial review-fixer and merger with automatic worktree and branch cleanup on merge. Use when asked for a deephunt, multi-area post-release bug hunt with PRs, or parallel churn sweep. (For classic split read-only hunter -> stash -> fresh fixer hunts, use /splithunt.)
---

# Deep hunt and fix cycle (`deephunt`)

Coordinator procedure for hunting, fixing, reviewing, and landing bugs across broad codebase churn (e.g. `<tag>..origin/main`) with zero context-handoff tax between hunters and fixers, while keeping strict separation of duties at the PR review-and-merge gate. For surgical single-surface hunts with separate read-only hunters and fresh fixers, use `/splithunt`.

Read first:
- `proof/index.md`: machine-checked Lean 4.37.0 invariants (skip re-hunting proved properties; target listed open hazards and unproved surfaces).
- `docs/process-bug-hunt.md`: what counts as a finding, severity scale, fault injectors, closing rules.
- `docs/testsuite.md`: test tiers, domains, fixtures, quiet test rule.

## 1. Measure churn and cut file-disjoint areas

1. Fetch latest `origin/main` and measure changed lines by subsystem since `<base>`:
   ```bash
   git fetch origin main --tags --quiet
   git diff --numstat <base>..origin/main -- src/ scripts/
   ```
2. Partition the highest-risk churn into **N areas** (typically 3–4, within the owner's agent cap) with **strictly disjoint file ownership**.
3. Name each area's exact **owned paths** and **excluded paths** in its brief so the N PRs never conflict with each other.
4. Out-of-scope bonus bugs an agent discovers are reported back to the coordinator and **never** edited on that worker's branch.

## 2. Launch end-to-end area hunter-fixers

1. Give each area its own git worktree and branch off `origin/main`, with `.zig-toolchain`, `lib/mlx`, and `lib/mlx-src/mlx` linked from the main checkout:
   ```bash
   git worktree add -b hunt/<scope>-<area> ../<repo>-hunt-<area> origin/main
   ```
2. Launch all N area hunter-fixers in parallel in the background. Never poll in a loop; wait reactively.
3. Each area hunter-fixer:
   - Audits `<base>..HEAD` changes deeply in its owned area (memory safety, UAF/double-free, leaks, integer overflow, races, math/shader mismatches, error-unwind corruption, billing/state drift).
   - Writes targeted regression tests (red-first where practical) and fixes every confirmed bug cleanly in logically grouped commits by explicit pathspec (owner's git identity, no `Co-Authored-By` or AI trailers; never touch `lib/mlx-src`, `lib/mlxc-src`, `.codegraph/`, `.tmp/`).
   - Verifies after final edit:
     - `zig build -Doptimize=ReleaseFast` and `zig build lint -Doptimize=ReleaseFast`
     - `zig build test-host` in **both `ReleaseFast` and `ReleaseSafe`**
     - Static guards: `bash tests/test_lint.sh`, `./tests/test_doc_links.sh`, `./tests/test_no_local_paths.sh`, `python3 tests/suite_guards.py`
     - Targeted GPU suites in **both `ReleaseFast` and `ReleaseSafe`** (serialized cleanly via `scripts/gpu-lock.sh` when multiple workers run GPU tests concurrently on the same box).
   - Pushes its branch (`git push -u origin <branch>`) and opens a PR against `main` (`gh pr create`) with a complete bug ledger, root causes, tests added, and exact verification runs. **Never merges its own PR.**

## 3. Small-refactor license and Coordinator Challenge Gate

Arm every deephunt hunter-fixer with a license to propose a **relatively small, surgical refactor** inside its owned files when eliminating a recurring bug class is cleaner than piling on point patches.

- **Design rule (mandatory):** **static/comptime first, explicit types and contracts, less hacky.** Prefer compile-time traits and invariants, tagged unions over in-band sentinel flags/tombstones, explicit parameter/return structs over mutable side-channels, RAII/`errdefer` ownership, and net-simpler code over added abstraction layers.
- **Pitch before coding:** Before implementing any refactor beyond straightforward fixes, the hunter-fixer sends the coordinator a concise pitch stating:
  1. Exact bug class / flakiness eliminated,
  2. Exact files touched (strictly inside its disjoint scope) and approximate `+/-` LOC,
  3. Proof it net-reduces complexity and bugginess without breaking on-disk formats or out-of-scope contracts.
- **Challenge gate:** The coordinator adversarially challenges every pitch (hidden state invariants, out-of-scope callers, existing test contracts, boundary/alignment limits, format compatibility) and replies **Approved** (with concrete guardrails) or **Rejected / Scoped Down**.

## 4. Independent adversarial review-fixer and merger

Route each finished PR immediately to a **separate review-fixer/merger** agent running in a dedicated detached worktree (never the hunter-fixer that authored the PR). Process PRs sequentially through the merger so every merge lands cleanly on latest `origin/main`:

1. Fetch and rebase cleanly onto latest `origin/main`, preserving all intervening upstream fixes.
2. Adversarially verify every claim, edge case, concurrency ordering, error-unwind path, and resource lifetime line-by-line against the live code.
3. Fix any unsound, incomplete, or conflicted code directly on the PR branch (clean commits, no `Co-Authored-By`).
4. Re-verify `ReleaseFast` + `ReleaseSafe` host and targeted GPU suites, lint, and static guards.
5. Push the verified PR branch, rebase-merge the PR into `main` so GitHub records it as `MERGED`, and run a post-merge sanity check on detached `origin/main`.

## 5. Clean up as PRs merge

Immediately after each PR merges into `origin/main`:
- Remove its worktree (`git worktree remove` after confirming no unexpected uncommitted edits), delete its local branch (`git branch -D`), run `git worktree prune`, and fast-forward local `main` to `origin/main` (never deleting unrelated dirty worktrees).
- Log any deferred out-of-scope bonus findings for follow-up once the sweep finishes.

## Box rules

- Never wrap `tests/run.sh --tier live` in the GPU lock: it takes the lock itself.
- Stop processes by PID. Never touch a server you did not start.
