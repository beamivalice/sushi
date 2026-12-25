# Test & Build Optimization Playbook

Architecture, profiling snapshot, and pre-PR checklist for keeping Sushi's build and full GPU test suite fast without weakening coverage, tolerances, or standalone `-Dtest-filter=` isolation. Related docs: [testsuite](testsuite.md), [process-pr-review](process-pr-review.md).

## Historical M5 Ultra Snapshot (`2026-12-03`, commit `99af57e93`)

Dated baseline on a quiet **Apple M5 Ultra (256 GB)** at commit `99af57e93` (`73` run steps at that commit; current `zig-out/test-plan.json` has `75` run steps), `ReleaseFast -Dfixture-cut=true`, `taskpolicy -a`, `0B/0B` stdout/stderr:

| Run | Profile | Compile state | Wall time | Result |
|---|---|---|---:|---|
| Cold full suite | `-Dtest-profile=80g` (`--maxrss 80G`) | Cold Zig cache | **340s (`5m 40s`)** | `rc=0` |
| Warm full suite (80G) | `-Dtest-profile=80g` (`--maxrss 80G`) | Warm Zig cache | **148s (`2m 28s`)** | `rc=0` |
| Warm full suite (200G) | `-Dtest-profile=200g` (`--maxrss 200G`) | Warm Zig cache | **122s (`2m 02s`)** | `rc=0` |

Representative top poles in that snapshot (wall times include slot-pool wait; `MaxRSS` is host RSS only, excluding Metal device buffers): `test-qwen-core` (1m, 10 GiB), `test-deepseek-generate` (1m, 382 MiB), `test-kernels-core` (58s–1m, 852 MiB), `test-trellis-experts-groups-rows` (40–52s, 3 GiB), `cooler-late-qwen-tinies` (41–47s, 646 MiB), `test-encoder` (37–47s, 6 GiB), `test-trellis-experts-kernels` (37–46s, 730 MiB), `test-hy4-plan` (38–39s, 741 MiB), `test-deepseek-core-model` (17–37s, 7 GiB), and `cooler-held-restore` / `cooler-pool` (18–36s, 7 GiB).

---

## Optimization Architecture

### 1. Test Profiles (`-Dtest-profile`) & Resource-Lane `flock` Throttle

Unbounded parallel Metal tests thrash `MTLCompilerService` (PSO specialization) and GPU queues before host RAM hits `--maxrss`. `build/test_plan.zig` (wired by `build.zig`) classifies all **75** run steps in `test-plan.json` (plus the two `test-host`-only steps `test-host-encoder` and `test-trellis-policy-host`) into three lanes and passes limits on argv to `scripts/test_runner.zig`:

- **`.cpu`** — pure host/UI steps (`test-host-*`, `test-trellis-policy-host`, `test-sushibar`): unthrottled, zero Metal locks.
- **`.gpu`** — steady GPU compute domains (`qwen`, `deepseek`, `mistral5`, `hy4`, `generate`, `load`, `server`, `prefix-cache`, `encoder`, `trellis-trunk`, `cooler-prefill-bill`, `test-kv-offload-gpu`): acquire one GPU slot.
- **`.pso`** — heavy Metal pipeline compilation steps (`alone_tests`, `cooler`, `cooler-requests`, `kernels` except `test-kv-offload-gpu`, `trellis-experts-*`, `trellis-format`): acquire a PSO slot **before** a GPU slot (`pso < gpu` strict total order, deadlock-free).

| Profile (`-Dtest-profile`) | GPU slots | PSO slots | Notes |
|---|---:|---:|---|
| `32g` | 4 | 2 | 32–48 GB Macs |
| `80g` | 12 | 6 | 64–128 GB Macs (default multi-step `auto`) |
| `200g` | 20 | 8 | 192–512 GB Macs |
| `auto` | 12 / 0 | 6 / 0 | `80g` on multi-step runs; uncapped (`0/0`) when `-Dtest-filter=` is set or a single `-Dtest-step=` is given |
| `off` | 0 | 0 | Uncapped; explicit `-Dgpu-jobs=<n>` / `-Dpso-jobs=<n>` overrides still apply |

Key invariants in `scripts/test_runner.zig`, `build/test_plan.zig`, and `tests/gate.sh`:
- **Safe slot dir:** `/tmp/sushi-test-slots-<uid>` (`0o700`, verified with `O_DIRECTORY|O_NOFOLLOW` + `fstat` uid/mode), per-slot `O_CLOEXEC` files (`0o600`), non-blocking round-robin `flock` with 5 ms backoff so locks release immediately on exit or crash.
- **Lazy acquire:** Slots are acquired *after* `.query_test_metadata` and `.test_started`, avoiding Zig's 60 s test-runner handshake timeout while queued.
- **Gate `--continue` key stability:** `--lane`, `--gpu-slots`, and `--pso-slots` travel on argv only (never in `test-plan.json`'s `env`), and `SUSHI_TEST_SLOTS` is in `ENV_SKIP` in `tests/lib/test_keys.py`, so switching profiles or setting `SUSHI_TEST_SLOTS=0` never invalidates cached step keys.
- **`tests/gate.sh` auto-profile:** Derives `-Dtest-profile` from `BUDGET_GIB` (`>= 144` → `200g`, `>= 64` → `80g`, `< 64` → `32g`) unless `--test-profile` is passed.

### 2. LPT Wave Ordering (`weight` & `long_pole_min_weight`)

Zig's build runner shuffles direct step dependencies and drains `memory_blocked_steps` LIFO, which can let tiny steps claim `--maxrss` slots ahead of slow poles. `build.zig` sorts `scheduled_runs` descending by `weight` (approximate quiet wall seconds) and splits unfiltered runs (`test_filter == null` and no `-Dtest-step=`) into two waves around `long_pole_min_weight = 35` (`build/test_plan.zig`):

- **Wave 1 (`weight >= 35`)** starts at `t=0` without waiting on `lint_step`, claiming RSS and lane slots first.
- **Wave 2 (`weight < 35`)** depends on `lint_step`, backfilling slots as Wave 1 steps finish.
- **Enforced balance guard:** `taskpolicy -a ./.zig-toolchain/zig test build.zig` verifies Wave 1 holds `>= 9` steps, fits `<= 72 GiB` with `-Dfixture-cut=true` (including the 7 ungated `host_buckets`), and balances `4..6` `.pso` and `3..6` `.gpu` poles (`<= 12` total).

### 3. Build & Run Speedups

- **ReleaseFast DWARF stripping (`-Dstrip`):** Defaults to `true` on `ReleaseFast`/`ReleaseSmall` and `false` on `Debug`/`ReleaseSafe` across Zig and translated-C modules, keeping frame-pointer stack traces intact (`allow_stack_tracing = true`). Pass `-Dstrip=false` for DWARF symbols.
- **Auto-scoped arch test domains:** All 4 arch-owned domains (`deepseek`, `qwen`, `mistral5`, `hy4`) set `.scoped_arch` in `build/test_plan.zig` and compile only their own architecture when `-Darchs` is unset.
- **Parallel host-only `test-host`:** Splits host tests across 7 `host_buckets` (`test-host-text`, `test-host-mcp`, `test-host-bills`, `test-host-bills-dsv41`, `test-host-bills-arch`, `test-host-core`, `test-host-net`) plus `test-host-device`, `test-host-webp`, `test-host-mxfp8` (`src/bento/codecs/mxfp8.zig`), `test-host-encoder`, and `test-trellis-policy-host`, all selectable via `-Dtest-step=test-host`.
- **Parallel `-Dunits=true` compilation (36 `.o` units + 29 shared `*_test.o` units) & acyclic `src/bento/` DAG:** On macOS `-Dunits=true` defaults on, compiling 36 independent production `.o` units concurrently (`shared_cells`, `host_http`, `host_net_tls`, `host_cli_ops`, `mcp`, `server_api_infer`, `server_api_admin`, `scheduler`, `model_load_billing`, `trunk_kld`, `text_chat`, `engram`, `media`, `kv_cache_io`, `expert_io_tp`, `cooler`, `trellis`, 11 per-arch, 7 `bento*` incl. `bento_tune.o` & `bento_hy4.o`, and `metallib_resolve`; every serving unit `<= 1.35 MiB __text` via `zig build units-budget`, 0 duplicated globals via `units-check`) behind C-ABI seams and sharing them across `sushi`, `bento`, and `libsushi_engine.dylib`. `test-build` shares a dedicated 29-unit `test_seams=true` `*_test.o` set (`TestSharedUnits`, audited by `zig build test-units-check` for 0 duplicated globals, with cross-unit test seams centralized in `src/test_seam_cells.zig`, 0 bytes in production) and pairs short GPU Wave-2 compiles 1-to-1 behind Wave-1 poles to avoid `std.Io.Threaded.groupAsyncEager` head-of-line blocking; `scripts/bento_dag.py --bento-dag` enforces `src/bento/`'s 5-layer DAG. Uncontended Apple M5 Max (18-core, `taskpolicy -a`, commit `2ced3cf46`, `ReleaseFast`): cold `sushi` `72.62s` (`49.43s` Zig-only with `sushi.metallib` cached, `12.04s` warm 1-file incremental), cold `bento` `63.10s` (`4.25s` warm `.link`), cold `test-build` `202.11s` (down from `428.6s`).
- **Wave-1 metallib scheduling & Debug `webui-gen`:** `build/metallib.zig` defers the 17 short stock `.metal` compiles (`16` `sushi_units` + `fence.metal`) behind `gen_run` so they do not flood Wave 1 and starve heavy `.o`/executable compiles (`sushi`, `bento`, `bento_tune`); `build/webui_gen.zig` compiles the `webui-gen` host tool in `Debug` instead of `ReleaseFast`.
- **Manifest-driven configure & shared cache:** Unfiltered configures read only `src/tests*.zig` and `src/<arch>/arch_tests.zig` without scraping implementation files (`build/test_plan.zig`); `build/deps_check.zig` checks `SDKROOT` before falling back to `xcrun`; worktrees share pure-Zig artifacts via `--cache-dir <dir>/zig-cache`.
- **Shared C/ObjC shim libs & single `ibv_shim` `translate-c`:** `build.zig` compiles shared `.pic` static C/ObjC shim archives once and reuses one `ibv_shim` `translate-c` module across targets.
- **Payload-discarding `test_expect.expectError`:** Replaces raw `std.testing.expectError` (whose `{any}` formatter bloats `ReleaseFast` compile RSS) with `src/test_expect.zig`, enforced by the `testing-expect-error` lint rule.
- **Fail-closed local step memoization (`scripts/test_memo.zig`):** Caches clean all-pass, zero-skip step digests under `.zig-cache/test-results/` by SHA-256. Opt out with `-Dtest-cache=false` (`--no-test-cache`) or `SUSHI_TEST_CACHE=0`; inspect hits with `SUSHI_TEST_CACHE_VERBOSE=1`. Auto-bypasses on `SUSHI_TEST_LOG` (`tests/gate.sh`), `SUSHI_FIXTURE_ENVS`, `DYLD_*`, and external model/fixture/kernel envs.

### 4. Zero-MLX Shader Runner (`zig build test-litegpu`)

`zig build test-litegpu` builds and runs `src/litegpu_main.zig` with zero MLX/libc++ linkage so shader correctness checks stay fast and safe beside a live server:

- **Memory guards (`src/litegpu/canary.zig`):** Hard `32 MiB` GPU buffer cap (`default_gpu_cap_bytes`) plus `64`-byte (`guard_bytes`) leading and trailing canaries to catch 1-byte OOB writes.
- **Targeting flags:** `-Dlite-arch=all|shared|dsv41|qwen4`, `-Dlite-filter=<substr>`, and `-Dtest-cache=false`.

### 5. Test-Body Patterns (Zero Coverage Loss)

- **Parallel PSO specialization:** Specialize independent Metal pipelines concurrently before dispatching instead of compiling serially in a loop.
- **Fixture & warm sharing:** Reuse process-local held loads (`heldLoad` in `cooler_held_*_test.zig`), `ManifestCache` (keeping only `"served warm"` markers across repeated fault sweeps), or `loadLight`/`openLight` when testing load/bill/refusal paths rather than served decode.
- **Step splits:** Split heavy binaries on `SUSHI_TEST_SELECT` boundaries (e.g. `test-trellis-experts-{groups,groups-rows,kernels,kernels-nax}`, `test-deepseek-{generate,generate-kld,core,core-model,stream}`, `test-qwen-{shared,core,qsa}`, `test-glm-{capture,attn,core}`, `test-hy4-{stq,plan,request,core}`, `test-kernels-{stock,nax,core,affine-f16,affine-bf16,route}`) while preserving umbrella `-Dtest-step=` aliases and `test-count-guard`.
- **Bench gating & hot-loop hygiene:** Gate print-only microbenchmark tests behind explicit opt-in envs (`SUSHI_RUN_TUNE_BENCH=1` in `src/bento/tune/tune_{m5_nax,nax,ops}.zig` keeps the >438 s `tune_m5_nax` bench out of `test-encoder`, cutting `test-encoder` from 59.1 s to 27.9 s), hoist reusable buffers out of test loops (`tokenizer_test.zig`), cache immutable machine limits (`wired_limit_bytes_cached` in `src/billing/machine.zig`), and use exact fast host helpers (e.g. deterministic 64-bit Miller-Rabin in `src/engram.zig`) while keeping every dispatch boundary, dtype, sub-tile residue, page seal, tolerance, and `0B/0B` quiet output intact.

---

## Pre-PR Test-Speed Checklist (`<= 10 min`)

Run on added or modified tests before opening a PR:

1. **Time touched steps in `ReleaseFast`:** Run `./.zig-toolchain/zig build test -Doptimize=ReleaseFast -Dtest-step=<step> -Dfixture-cut=true` (with `tests/lib/fixture_envs.sh` sourced) and inspect wall time and `MaxRSS`.
2. **Eliminate redundant cold warms:** Share immutable tiny-fixture loads or warm manifests across sub-cases; use `loadLight` instead of `loadServed` when only load/bill/refusal behaviour is under test.
3. **Avoid serial PSO storms:** Keep late-pipeline checks in `alone_tests` (`lane = .pso`) or tagged `[alone]`, and avoid Cartesian grid/dtype sweeps that recompile identical kernels without covering a new branch.
4. **Trim excess iterations, never coverage:** Keep every branch, dtype, edge width, tolerance (`rel_rmse`, byte equality, `latePipelines() == 0`, `Sheet.now()`), and error path intact.
5. **Verify isolation, quiet output, and lint:** Confirm `-Dtest-filter="<test name>"` passes alone with `0B/0B` stdout/stderr (`tests/test_test_runner_quiet.sh`), zero cross-test leaks, and `zig build lint` green.

---

## Refreshing `build/test_plan.zig` Step Weights

Re-calibrate `weight` and `run_gib` in `build/test_plan.zig` (and `test-encoder` in `build.zig`) after major test-speed changes or before release cuts:

1. Run quiet full suites on `80g` (warm) and `200g` (warm) in `ReleaseFast -Dfixture-cut=true --summary all`, saving logs.
2. Compare representative wall seconds (ignoring pure slot-wait spikes on 1-test skipped steps) and `MaxRSS` against `weight` and `run_gib` in `test_domains`, `alone_tests`, `trellis_test_bins`, and `test-encoder`.
3. Keep `run_gib` above `MaxRSS` with Metal headroom (`cut_run_gib = 12` for Qwen-cut holders).
4. Adjust `long_pole_min_weight` if needed so Wave 1 captures the real top `.pso` and `.gpu` poles, then verify:
   ```bash
   taskpolicy -a ./.zig-toolchain/zig test build.zig
   taskpolicy -a ./.zig-toolchain/zig build lint
   ```
