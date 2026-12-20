# Bug hunt

A bug hunt closes a body of new code: hunters attack it with scratch tests, and a synthesizer decides what the findings
say about the design. It ends when every finding is fixed with a regression test, or refuted by a test proving the
behavior is the contract.

Rules: [AGENTS.md](../AGENTS.md#team-process). Tests and tiers: [testsuite](testsuite.md).

## When

- Before a phase of work is called done (a port, new kernel family, or new serving path) and before a release carrying
  one.
- After a live failure that exposes a defect class: one hunt on the component it came from.

## The round

1. **Head.** Commit the code under hunt on one branch; every hunter starts from that commit.
2. **Surfaces.** The coordinator partitions the code into non-overlapping surfaces by failure mode:
   - state and lifecycle (event orderings, failed/repeated loads, models side by side),
   - memory and long-lived state (pool, caps, bills against storage, caches, leaks),
   - computation (kernels vs reference at edge shapes, determinism, rollback, sampling).
3. **Hunters.** Three unless the owner sets otherwise, launched together. Agent prompts live in `skills/agents/`
   (`hunter.md`, `fixer.md`, `issue-fixer.md`); the coordinator runs `/splithunt` (split read-only hunters + fresh
   fixers) or `/deephunt` (parallel file-disjoint hunter-fixer PRs with independent review-fixer/merger). Each hunter
   works in its own git worktree at head (`.zig-toolchain`, `lib/mlx`, and `lib/mlx-src/mlx` symlinked from the main
   checkout) with its own temp directory. One wave per agent: a hunter retires after its round and a fixer after its
   batch (exception: a fixer handling LOW/MED tickets in one area may take additional LOW/MED tickets in that area;
   HIGH findings or another area go to a fresh fixer).
4. **Proof index & known list.** Every hunter reads [proof/index.md](../proof/index.md) first to skip properties already
   machine-proved in Lean 4.37.0 and focus on open report hazards and unproved runtime/GPU/IO seams. The brief lists
   known open/fixed defects so hunters spend effort on new defects and deeper siblings.
5. **Report -> synthesis -> fixes -> worktree cleanup.**

## What a hunter may do

- Write and run **scratch tests** at the bottom of an existing domain test file on tiny fixtures with `-Dtest-filter`.
  Scratch tests may print to stderr (never stdout) and are exempt from the quiet-test rule.
- Leave a one-line local proof marked `// SCRATCH PROOF`.
- Exercise error paths via the fault injectors:
  - `mlx.fault.arm(k)` fails the k-th checked MLX call (`src/mlx.zig`);
  - `mlx.engine.fault.arm(k)` makes the Cooler pool refuse its k-th buffer (`src/tensor/core.zig`; `armEvery()` refuses
    every buffer until `disarm()`, for fallback paths).
  - Sweep by site, never by guessing call numbers: `mlx.sweepPoints` or `mlx.sweepSites` (armed with `armAt`) records a
    clean run and returns each site's first/last call; assert each armed point fired (`mlx.fault.didFire()`, or
    `!mlx.engine.fault.armed()`).
- Detect uninitialized reads with `mlx.engine.poison`: set `mlx.engine.poison.byte`, and call `mlx.engine.poison.free(b)`
  to overwrite free pool buffers; clean bytes must still come back.

A hunter never commits, pushes, stashes, or edits product code, never loads a real pack, boots the `sushi` binary, uses
the real server port, or takes the GPU lock, and checks `~/.sushi/runs/QUIET` before every build. In-process test
harnesses on ephemeral listeners are allowed for hunting served paths.

## What counts

Wrong results, crashes, hangs, leaks, storage the bill under-covers, broken engine invariants, silent fallbacks, dirty
state after error/cancel, or non-determinism on identical requests. A red scratch test is a finding only when its
expectation matches the contract (cite the doc line, comment, or sibling test). Non-reproducing suspicions are noted in
one line.

Severity:
- **HIGH:** crash, corruption, wrong output, hang, or a bill that under-covers storage.
- **MED:** wrong-but-safe user-visible behavior, over-bill refusing work that fits, wrong answer type.
- **LOW:** currently unreachable, wording, or doc/contract ambiguity.

## Report and synthesis

Per finding (most severe first): severity and reproduction status, location and mechanism, scratch test + command +
trimmed output, suggested fix, and **bug class** (the structural property that allowed it, plus every sibling site of
the same shape). End with **component health** (which components keep producing the same class and what type/ownership
redesign eliminates it) and the scratch tests worth keeping.

The coordinator synthesizes alone with all reports in hand:
1. **Verify** each finding by reproduction or code trace (a hunter's test can be wrong).
2. **Group by class** across hunters and earlier rounds.
3. **Decide per component: refactor vs normal fix.** Refactor when a class has recurred, has sibling sites, or is
   structurally enabled (ownerless state, side-channel mode, unchecked result); escalate to the owner only if a refactor
   changes another architecture's behavior, a CLI flag, or a public contract. Use a normal fix for a one-off in a
   component that held under attack.
4. **Report to the owner:** component health table (component, recurring issue, evidence, verdict), healthy components,
   and any prior claims the hunt disproved.
5. **Fix by blast radius:** crashes/corruption -> wrong results -> leaks/bills -> rest.

## Closing a finding

- Close only with a fix + regression test, or a test proving the behavior is the contract — never by argument or
  deferral.
- Convert kept scratch tests into quiet, asserting regression tests placed per [testsuite](testsuite.md).
- Turn nameable defect classes into AST lint rules under `scripts/lint/` so recurrences fail `zig build lint`.
- Add one-line rules to the matching doc, and delete hunt worktrees and temp files once fixes land.
