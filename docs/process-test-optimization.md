# Test & Build Optimization Playbook

Architecture, measurements, and pre-PR checklist for keeping Sushi's build and full GPU test suite fast without weakening coverage, tolerances, or standalone `-Dtest-filter=` isolation. Related docs: [testsuite](testsuite.md), [process-pr-review](process-pr-review.md).

## Verified M5 Ultra Measurements

Measured on a quiet **Apple M5 Ultra (256 GB unified memory)** at commit `99af57e93`, `73` run steps, `ReleaseFast -Dfixture-cut=true`, `taskpolicy -a`, all steps passing with `0B/0B` stdout/stderr:

| Run | Profile | Compile state | Wall time | Result |
|---|---|---|---:|---|
| Cold full suite | `-Dtest-profile=80g` (`--maxrss 80G`) | Cold Zig cache | **340s (`5m 40s`)** | `rc=0` |
| Warm full suite (80G) | `-Dtest-profile=80g` (`--maxrss 80G`) | Warm Zig cache | **148s (`2m 28s`)** | `rc=0` |
| Warm full suite (200G) | `-Dtest-profile=200g` (`--maxrss 200G`) | Warm Zig cache | **122s (`2m 02s`)** | `rc=0` |

### Top Step Timings & Peak RSS (`80g-warm` / `200g`)

Reported wall times include any POSIX slot-pool wait under load; `MaxRSS` is host process RSS (Metal device buffers sit outside RSS, so `run_gib` leaves Metal headroom).

| Step | Lane | `80g` warm | `200g` warm | `MaxRSS` | Declared `run_gib` |
|---|---|---:|---:|---:|---:|
| `test-qwen-core` | `.gpu` | 1m | 1m | 10 GiB | 12 (`cut`) |
| `test-deepseek-generate` | `.gpu` | 1m | 1m | 382 MiB | 3 |
| `test-kernels-core` | `.pso` | 1m | 58s | 852 MiB | 4 |
| `test-glm` | `.gpu` | 34s | 1m | 1 GiB | 3 |
| `test-exl3-experts-groups-rows` | `.pso` | 40s | 52s | 3 GiB | 6 |
| `cooler-late-qwen-tinies` | `.pso` | 41s | 47s | 646 MiB | 2 |
| `test-encoder` | `.gpu` | 37s | 47s | 6 GiB | 7 |
| `test-exl3-experts-kernels` | `.pso` | 46s | 37s | 730 MiB | 4 |
| `test-hy4-plan` | `.gpu` | 39s | 38s | 741 MiB | 3 |
| `test-deepseek-core` | `.gpu` | 25s | 41s | 268 MiB | 3 |
| `test-deepseek-core-model` | `.gpu` | 17s | 37s | 7 GiB | 9 |
| `cooler-held-restore` | `.pso` | 18s | 36s | 7 GiB | 12 (`cut`) |
| `test-server` | `.gpu` | 29s | 34s | 792 MiB | 3 |
| `cooler-pool` | `.pso` | 28s | 34s | 7 GiB | 12 (`cut`) |
| `test-hy4-request` | `.gpu` | 35s | 31s | 415 MiB | 3 |
| `test-deepseek-generate-kld` | `.gpu` | 35s | 31s | 124 MiB | 3 |
| `test-load` | `.gpu` | 28s | 19s | 6 GiB | 7 |
| `cooler-held-requests` | `.pso` | 21s | 25s | 7 GiB | 12 (`cut`) |

Cold compile peaks stay bounded per binary (`test-server` 5 GiB, `test-load`/`test-generate` 4 GiB, `test-deepseek`/`test-cooler`/`test-hy4`/`test-encoder` 3 GiB, smaller domains 2 GiB).

---

## Optimization Architecture

### 1. Test Profiles (`-Dtest-profile`) & Resource-Lane `flock` Throttle

Unbounded parallel Metal tests thrash `MTLCompilerService` (PSO specialization) and GPU queues long before host RAM hits `--maxrss`. `build.zig` classifies all 73 run steps into three resource lanes and passes lane limits on argv to `scripts/test_runner.zig`:

- **`.cpu`** — pure host/UI steps (`test-host-*`, `test-sushibar`): run unthrottled with zero Metal locks.
- **`.gpu`** — steady GPU compute domains (`qwen`, `deepseek`, `glm`, `mimo`, `hy4`, `step5`, `generate`, `load`, `server`, `prefix-cache`, `encoder`, `exl3-trunk`, `cooler-prefill-bill`): acquire one GPU slot.
- **`.pso`** — heavy Metal pipeline compilation steps (`alone_tests`, `cooler`, `cooler-requests`, `kernels`, `exl3-experts-*`, `exl3-format`): acquire a PSO slot **before** a GPU slot in strict total order (`pso < gpu`) so deadlock is impossible.

| Profile | GPU slots | PSO slots | Notes |
|---|---:|---:|---|
| `32g` | 4 | 2 | 32–48 GB Macs |
| `80g` | 12 | 6 | 64–128 GB Macs (default multi-step `auto`) |
| `200g` | 20 | 8 | 192–512 GB Macs (`M5 Ultra`) |
| `auto` | 12 / 0 | 6 / 0 | Defaults to `80g` on full suites; bypasses caps (`0/0`) on targeted single-step or `-Dtest-filter=` runs |
| `off` | 0 | 0 | Unthrottled; overrides `-Dgpu-jobs=<n>` / `-Dpso-jobs=<n>` still work |

Key implementation invariants in `scripts/test_runner.zig` & `build.zig`:
- **Safe slot dir:** `/tmp/sushi-test-slots-<uid>` (`0o700`, verified via `O_DIRECTORY|O_NOFOLLOW` + `fstat` uid/mode), per-slot `O_CLOEXEC` files (`0o600`), non-blocking round-robin scan with short sleep/retry so locks release immediately on exit or crash.
- **Lazy acquire:** Slots are acquired *after* `.query_test_metadata` and `.test_started`, preventing Zig's 60s test-runner protocol handshake timeout from killing queued processes.
- **Gate `--continue` key stability:** `--lane`, `--gpu-slots`, and `--pso-slots` travel on argv only (never in `test-plan.json`'s `env`), and `SUSHI_TEST_SLOTS` is in `ENV_SKIP` in `tests/lib/test_keys.py`, so switching profiles or bypassing locks via `SUSHI_TEST_SLOTS=0` never invalidates cached step keys.
- **`tests/gate.sh` auto-profile:** Derives `--test-profile` from `BUDGET_GIB` (`>= 144` → `200g`, `>= 64` → `80g`, `< 64` → `32g`) unless explicitly passed.

### 2. LPT Wave Ordering (`weight` & `long_pole_min_weight`)

Zig's build runner (`Maker.zig`) shuffles direct step dependencies and drains `memory_blocked_steps` LIFO, which can let tiny steps grab `--maxrss` slots ahead of 60s long poles. `build.zig` sorts `scheduled_runs` descending by `weight` (approximate quiet wall seconds) and splits the unfiltered full suite into two waves:

- **Wave 1 (`weight >= long_pole_min_weight`)** starts at `t=0` without waiting on `lint_step`, claiming RSS and lane slots first.
- **Wave 2 (`weight < long_pole_min_weight`)** depends on `lint_step` (~0.3s), backfilling slots as Wave 1 steps release memory and lanes.
- **Enforced balance guard:** `zig test build.zig` verifies Wave 1 holds `>= 10` steps, fits `<= 72 GiB` with `-Dfixture-cut=true` (including the 3 ungated host buckets), and balances `4..6` `.pso` and `4..6` `.gpu` poles (`<= 12` total).

### 3. Build Speedups

- **ReleaseFast DWARF stripping (`-Dstrip=true`):** Defaults to `true` on `ReleaseFast`/`ReleaseSmall` and `false` on `Debug`/`ReleaseSafe`, propagated to every Zig and translated-C module while keeping stack tracing intact. Pass `-Dstrip=false` when DWARF symbols are needed.
- **Auto-scoped arch test domains:** The 6 arch-owned domains (`deepseek`, `qwen`, `hy4`, `step5`, `glm`, `mimo`) declare `.scoped_arch` and compile only their own architecture when `-Darchs` is unset, cutting compile time 37–57% and peak compile RSS 60–68%.
- **3-way `test-host` split:** `test-host` compiles and runs as 3 parallel MLX-free binaries (`test-host-text`, `test-host-bills`, `test-host-core`) behind the `-Dtest-step=test-host` umbrella alias, cutting wall time 57% and peak RSS 71%.
- **Zero-subprocess configure & shared cache:** Fast `/opt/homebrew/opt/<dep>` symlink version parsing and `SDKROOT` lookup avoid spawning `brew`/`xcrun` on every configure; worktrees reuse pure-Zig artifacts via `--cache-dir <dir>/zig-cache` (with sibling `<dir>/lib/mlx` symlink).
- **Shared C/ObjC shim libs & single `ibv_shim` `translate-c` (#1221):** Compiles shared `.pic` static C/ObjC shim archives once and reuses a single `ibv_shim` `translate-c` module across targets instead of rebuilding per binary.
- **Payload-discarding `test_expect.expectError` (#1227):** Replaces raw `std.testing.expectError` (whose `{any}` formatter instantiates large printers per payload type and inflates `ReleaseFast` compile RSS) with `src/test_expect.zig`'s type-name-only helper, enforced by the `testing-expect-error` lint rule.
- **Fail-closed local step memoization (#1223):** `zig build test` and `test-host` cache passing step results by SHA-256 in `.zig-cache/test-results/`. Opt out with `-Dtest-cache=false` (passes `--no-test-cache`) or `SUSHI_TEST_CACHE=0`; inspect cache decisions with `SUSHI_TEST_CACHE_VERBOSE=1`. `tests/gate.sh` auto-bypasses via `SUSHI_TEST_LOG`.

### 4. Zero-MLX Shader Runner (`zig build test-litegpu`)

`zig build test-litegpu` builds and runs a standalone pure-Metal GPU shader test runner (`src/litegpu_main.zig`) with zero MLX/libc++ linkage so shader correctness checks stay fast and safe alongside a live server:

- **Memory safety guards:** Hard `32 MiB` GPU buffer cap (`canary.default_gpu_cap_bytes`) plus `64`-byte leading and trailing canary zones around payload buffers to catch 1-byte OOB writes on unaligned sizes.
- **Targeting flags:** `-Dlite-arch=all|shared|dsv41|qwen4` selects the metallib suite(s) and `-Dlite-filter=<substr>` filters cases by name; supports `-Dtest-cache=false` to bypass memoization when enabled.

### 5. Test-Body Patterns (Zero Coverage Loss)

- **Parallel PSO specialization:** When a test compiles many independent Metal kernels or tile shapes, specialize pipelines concurrently before dispatching rather than compiling serially inside a loop.
- **Fixture & warm sharing:** Reuse process-local held loads (`heldLoad` in `cooler_held_*_test.zig`), `ManifestCache` (keeping only `"served warm"` markers on repeated fault sweeps), or `loadLight` when a test only verifies ledger/admission state rather than served decode.
- **Probe deduplication & step splits:** Split multi-minute binaries on `SUSHI_TEST_SELECT` boundaries (e.g., `test-exl3-experts-{kernels,kernels-nax,groups,groups-rows}`, `test-deepseek-{generate,generate-kld,core,core-model}`, `test-qwen-{core,qsa}`) while preserving umbrella `-Dtest-step=` aliases and `test-count-guard`.

---

## Pre-PR Test-Speed Checklist (`<= 10 min`)

Run this pass on added or modified tests before opening any PR:

1. **Time touched steps in `ReleaseFast`:** Run `./.zig-toolchain/zig build test -Doptimize=ReleaseFast -Dtest-step=<step> -Dfixture-cut=true` (with `tests/lib/fixture_envs.sh` sourced) and check wall time + `MaxRSS`.
2. **Eliminate redundant cold warms:** Share immutable tiny-fixture loads or warm manifests across sub-cases; use `loadLight` instead of `loadServed` when only load/bill/refusal behavior is under test.
3. **Avoid serial PSO storms:** Keep late-pipeline checks in `alone_tests` (`lane = .pso`), and avoid gratuitous grid/dtype Cartesian products that recompile identical kernels without adding a new branch.
4. **Trim excess iterations, never coverage:** Keep every branch, dtype, edge width, tolerance (`rel_rmse`, byte equality, `latePipelines() == 0`, `Sheet.now()`), and error path intact.
5. **Verify standalone filter & quiet output:** Confirm `-Dtest-filter="<test name>"` passes in isolation with `0B` stdout and `0B` stderr (`tests/test_test_runner_quiet.sh`), zero cross-test state leaks, and `python3 tests/suite_guards.py` green.

---

## Refreshing `build.zig` Step Weights

Re-calibrate `weight` and `run_gib` in `build.zig` after major test-speed waves or before release cuts:

1. Run quiet full suites on `80g` (warm) and `200g` (warm) in `ReleaseFast -Dfixture-cut=true` (`--summary all`), saving logs.
2. Compare each step's representative wall seconds (ignoring pure slot-wait spikes on 1-test skipped steps) and `MaxRSS` against `weight` and `run_gib` in `build.zig` (`test_domains`, `alone_tests`, `exl3_test_bins`, and `test-encoder`).
3. Keep `run_gib` generously above `MaxRSS` for Metal-heavy steps (`cut_run_gib = 12` for Qwen-cut holders; never lower below measured RSS + Metal headroom).
4. Adjust `long_pole_min_weight` if needed so Wave 1 captures the real top `.pso` and `.gpu` poles, then verify:
   ```bash
   taskpolicy -a ./.zig-toolchain/zig test build.zig
   python3 tests/suite_guards.py
   ```
