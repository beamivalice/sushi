# Test suite

A test earns its place by catching a failure nothing else catches, on code a served model reaches. Supported models are Flash-Next (`qwen4`), GLM (`glm5`), DeepSeek (`dsv41`), Hy4-Flash (`hy4flash`), and Mistral 5 (`mistral5`); Step-5 (`step5`) is registered as experimental/unshipped. MiMo (`mimo2`) still loads and keeps its tests, but is unsupported from 1.5.1 (no release gate). TDD order and change classes: [AGENTS.md](../AGENTS.md#testing--tdd-is-mandatory); script matrix: [tests/AGENTS.md](../tests/AGENTS.md).

## What a test may be

Every test has exactly one purpose; anything else is deleted.

| purpose | proves | example |
|---|---|---|
| contract | a public behaviour: HTTP route, CLI flag, `pub` API, refusal | GGUF path refused by name |
| exactness | two arms give the same bytes: kernel vs oracle, stream vs whole, batched vs solo, warm vs cold | grouped MTP == serial |
| bill | the memory bill matches what the code stores | DeepSeek trunk bill == loaded bytes |
| regression pin | a real past bug, red before the fix | name states what failed |
| invariant | a property over a corpus of real inputs | `format_corpus_test.zig`, tool-traffic replay |

## What a test may not be

- A source scan (`@embedFile` + text match). Test behaviour, or add an AST rule under [Lint](#lint).
- A struct literal read back, compile-shape check, or "does not crash" / "is finite" smoke with no oracle.
- A wall-clock assertion. Timing belongs in `sushi-ubench` ([process-ubench](process-ubench.md)); keep only the exactness half in a test.
- A test of dead/unreached code: delete dead code and its tests in the same commit.
- An assertion that a model must think, answer, or call a tool: assert the invariant and branch on the model's choice.
- A non-deterministic verdict ([AGENTS.md](../AGENTS.md#testing--tdd-is-mandatory)): feed fixed tokens through stream and whole-reply mirrors (`format_corpus_test.zig`).
- A duplicate check on the same input with no stronger assertion.
- A post-proof parity test between two engines (Cooler vs MLX, new vs replaced kernel) or a post-proof reference parity test of a speed-only part (drafter, MTP head — error costs acceptance, spec-equals-serial holds output), or a fixture pinned against our own engine's past dump. Exception: fused-kernel cells against the MLX op chain at release shapes stay (cheap, and tiny fixtures never reach release shapes).
- A repetition over fixtures, lengths, or fault points exercising the same code path: one input per distinct path/error site.
- A read of an unset `= undefined` field: in ReleaseFast it is garbage (including `config.arch.tag`). Build hand-made trunks via `test_support.testTrunk(model_type)` and schedulers/slots via `Scheduler.initForTest`, `Slot.initForTest`, or `submitTestScheduler` (enforced by `undefined-nested-write`, `scheduler-hand-built`, `undefined-scheduler-slot`).

## Tiers

| tier | means | where it runs |
|---|---|---|
| host | touches no MLX array; reaches no `mlx.zig` | `zig build test-host` (anywhere, beside a live server, no GPU lock) |
| gpu | Metal kernels on small synthetic tensors; opens with `try mlx.requireGpu();` | `zig build test` |
| pack | needs a fixture or pack named by an env var; skips when unset | `zig build test` with fixture envs set |

### Host tier (`zig build test-host`)

Builds with `build_options.host_tier = true` (zero MLX linkage: live GPU reads in `src/gpu_mem.zig` panic; `src/nax_gate.zig` NAX probes return false) and runs `zig build lint` first:

- **3 shared host buckets** (`host_buckets` in `build/test_plan.zig`, also run in `zig build test` and listed in `zig-out/test-plan.json`): `test-host-text` (`src/tests_host_text.zig`), `test-host-bills` (`src/tests_host_bills.zig`, carries each arch's `pub const host_tests` from `src/<arch>/arch_tests.zig` plus every `*_bill.zig` via `*_bill.test.`), and `test-host-core` (`src/tests_host_core.zig`). Selected by exact `<dotPrefix>test.` prefixes (`buildHostSelection`). Live-GPU bill tests live in `src/billing/bills_live_test.zig` (or `<arch>_bill_test.zig`) in the MLX tier.
- **3 standalone host binaries** (also in `zig build test` and `test-plan.json`): `test-host-device` (`src/device.zig`), `test-host-webp` (`src/webp/root.zig`), and `test-host-mxfp8` (`src/bento/codecs/mxfp8.zig`, `sushi_mxfp8` leaf module).
- **2 host-only binaries** (run in `test-host`, not duplicated in `test` because `test-encoder` and `test-exl3-format` cover them): `test-host-encoder` (explicit CPU-only `cpu_filters` subset of `src/bento`, keeping `pair_kernel:`, `hessians_cpu:`, `metal_search_cpu:`, Hessian/Fisher/embedding/tune/PAIR1/Mistral 5 dead-bank CLI checks CPU-only) and `test-exl3-policy-host` (`src/exl3/policy.zig`).
- `zig build build-encoder-nomlx` compiles `zig-out/tests/test-encoder-nomlx` (`enable_mlx=false`, zero `libmlxc` linkage) without running it; `zig build test-encoder-nomlx` builds and runs it.

### Full suite (`zig build test`)

Runs `lint`, the 6 shared host binaries, the **14 MLX domain binaries** (`test_domains` in `build/test_plan.zig`), the **3 EXL3 binaries** (`exl3_test_bins`), `test-encoder` (defaults to `-Dencoder-no-mlx=true`; print-only tune microbenches in `src/bento/tune/tune_{m5_nax,nax,ops}.zig` are gated behind `SUSHI_RUN_TUNE_BENCH=1`), and `test-sushibar` (`src/sushibar_main.zig`, AppKit views, no MLX) — **87 run steps** in `zig-out/test-plan.json`:

| binary | root / scope | run steps (`SUSHI_TEST_SELECT` splits) |
|---|---|---|
| `test-cooler`, `test-cooler-requests` | `src/tests_cooler.zig`, `src/tests_cooler_requests.zig` (both selected by `-Dtest-step=test-cooler`) | `cooler-{pool,manifest,load-fault-mlx,load-fault-pool,load,prefill-bill}`, `cooler-{held-requests,held-restore,requests-fault-spec,requests-fault-rows,requests,restore}`, plus late `alone_tests` (`cooler-late-*`, `hy4-late-{bf16-served,stq-served,span-tail-warm}`, `step5-late-bf16-served`) |
| `test-deepseek`, `test-qwen`, `test-glm`, `test-mimo`, `test-hy4`, `test-step5`, `test-mistral5` | `src/tests_<domain>.zig`, auto-scoped to their `src/<arch>/` when `-Darchs` is unset | `deepseek` (6 steps + 5 late), `qwen` (4 steps + 5 late), `glm` (`capture`, `attn`, `core`), `mimo` (1), `hy4` (`stq`, `plan`, `request`, `core` + 4 late), `step5` (`test-step5`, `test-step5-kv-offload`), `mistral5` (1) |
| `test-kernels` | `src/tests_kernels.zig` (`src/tensor/` and shared kernels) | `test-kernels-{stock,nax,core,affine-f16,affine-bf16,route}`, `test-kv-offload-gpu`, plus 3 `kernels-late-*` steps |
| `test-generate`, `test-load`, `test-server`, `test-prefix-cache` | `src/tests_{generate,server,prefix_cache}.zig` and `src/tests.zig` (`load`) | 1 step each: scheduler/spec/caches/trunk, `src/arch/`+loader+live bills+Cooler side, HTTP/CLI/launch, prefix cache + CAS SSD |
| `test-exl3-{experts,trunk,format}` | `exl3_test_bins` (`src/tests_exl3_host.zig`) | `experts` (`groups`, `groups-rows`, `kernels`, `kernels-nax`), `trunk` (`linear`, `trunk`, `trunk_gemm`), `format` (`root`, `policy`, `kernel_source`, `codebook_tables`, `side_cache`, `layout`, `pack`, `stq_bank`) |
| `test-encoder`, `test-sushibar` | `src/tests_encoder_host.zig`, `src/sushibar_main.zig` | 1 step each; built only if `-Dtest-filter` matches (or is unset) |

- **Manifest-driven configure & filters:** Unfiltered configures never scrape implementation files; `build/test_plan.zig` reads only `src/tests*.zig` and `src/<arch>/arch_tests.zig` (`dependOnFileContents`), keeping compile-time `.filters` static. When `-Dtest-filter=<substr>` (repeatable, OR semantics) is passed, configure scans matching files on demand to prune unrelated binaries/steps and passes the substrings at runtime via `SUSHI_TEST_FILTER` (reusing compiled binaries and handling quotes/apostrophes natively). Duplicate host-bucket entries and unknown `-Dtest-step` / `-Dtest-skip-step` names fail configure; unlisted or unrooted test files fail `zig build lint` (`arch-test-unlisted`, `test-unrooted`).
- **Empty-binary guard (`scripts/test_count_guard.zig`):** Queries each scanned binary's test list over the Zig server protocol without running tests and fails by binary name if zero named tests remain (anonymous `test { ... }` blocks do not count). Skipped on host binaries when `-Dtest-filter=` is set. Pinned by `tests/test_test_count_guard.sh`.
- **Zero-MLX shader runner (`zig build test-litegpu`):** Pure-Metal runner (`src/litegpu_main.zig`, zero MLX/libc++ linkage) with a `32 MiB` GPU buffer cap and `64`-byte leading/trailing canaries; flags `-Dlite-arch=all|shared|dsv41|qwen4`, `-Dlite-filter=<substr>`, `-Dtest-cache=false`.

### Test runner (`scripts/test_runner.zig`) & memoization (`scripts/test_memo.zig`)

- **At-rest checks:** After every test, `sushi_after_each` (`src/test_rest.zig`) fails the test by name if it left a hold, turn, budget slot, forward scope, seal, armed fault, opt-out, or latched MLX error, then resets state. On exit, `sushi_after_all` verifies held loads unloaded cleanly.
- **Per-test log (`-Dtest-log=<abs path>`):** Appends under an exclusive file lock `<UTC>\t<step>\t<PASS|SKIP|FAIL>\t<ms>\t<test name>` (plus an optional 6th field `parts skipped: <what>` written by `test_note.notePartSkipped`) and `<UTC>\t<step>\tDONE\t<ms>\t<p> pass, <s> skip, <f> fail` on process exit; prints nothing to stdio. Leaks and logged errors count as `FAIL`. Find slow tests with `sort -t$'\t' -k4,4rn <file> | head`.
- **Selection, sharding, and isolation:** `SUSHI_TEST_SELECT` takes newline-separated `<prefix>`, `*<substr>`, and `!<prefix>` rules (failing the step if zero tests match). `SUSHI_TEST_FILTER` applies runtime substring OR-filters; `SUSHI_TEST_SHARD=idx/total` shards tests; `SUSHI_TEST_NO_GPU=1` hides Metal so `requireGpu` skips. A test carrying `[alone]` in its name runs automatically in a fresh subprocess (`--alone-child`) without needing an `alone_tests` table entry.
- **Clean fds and live env:** On startup the runner closes every inherited fd `> 2` except `ZIG_PROGRESS` (preventing macOS pipe inheritance hangs). Step-owned vars (`SUSHI_TEST_STEP`, `SUSHI_TEST_SELECT`, `SUSHI_TEST_FILTER`, `SUSHI_TEST_FIXTURE_CUT`, `SUSHI_TEST_LOG`, `SUSHI_METALLIB`, `QWEN_PREPROCESS_FIXTURE`, per-step `MLX_ENABLE_TF32=0`) travel on `--env=NAME=VALUE` argv instead of `run.setEnvironmentVariable`, so live invocation envs always reach tests; a conflicting invocation value is refused by name (`tests/test_build_cache_env.sh` via `SUSHI_TEST_ENV_DUMP`).
- **Local step memoization (`scripts/test_memo.zig`):** Caches clean all-pass, zero-skip step digests under `.zig-cache/test-results/` by SHA-256 of binary, metallib, MLX libs, tracked fixtures, OS/HW, and relevant env. Fail-closed bypass on `-Dtest-cache=false` (`--no-test-cache`), `SUSHI_TEST_CACHE=0|false`, `SUSHI_TEST_LOG`, `SUSHI_FIXTURE_ENVS`, `DYLD_*`, or external model/fixture/kernel envs (`SUSHI_TEST_CACHE_VERBOSE=1` prints `[cached] <step>`).
- **RSS bounds, lanes, and waves:** Every compile/run step declares `max_rss` (`compile_gib`, `run_gib`, `cut_run_gib = 12` under `-Dfixture-cut=true`, `alone_run_gib = 2`, `host_run_gib = 1` in `build/test_plan.zig`) so `--maxrss` bounds peak concurrency. Steps holding the Qwen cut carry `SUSHI_TEST_FIXTURE_CUT` (`0` refuses a set `QWEN4_TEST_MODEL` before the first test); non-cut steps set `.holds_cut = false`. Resource lanes (`.cpu`/`.gpu`/`.pso` via `/tmp/sushi-test-slots-<uid>`, `-Dtest-profile=auto|32g|80g|200g|off`, `-Dgpu-jobs`, `-Dpso-jobs`, bypassed by `SUSHI_TEST_SLOTS=0`) and two-wave LPT ordering (`long_pole_min_weight = 35`) are detailed in [process-test-optimization](process-test-optimization.md).

### Cooler contract, late pipelines, held loads, and GPU rehearsal

- **Cooler contract (`src/cooler_contract_test.zig`):** Aspect cells (`cooler_{load,load_fault,manifest,pool,prefill_bill,requests,requests_fault,held_requests,restore,held_restore,late}_test.zig`, `hy4flash/hy4_late_test.zig`, `step5/step5_late_test.zig`) run on every arch declaring `cooler_contract`: owned weights, zero MLX calls during requests/teardown, greedy/speculative exactness, `coolerRows`/`greedyRows`, fault sweeps (`firstAsks`, `past_fault`), and no late compiles. Use `Load.openLight` / `loadLight` (`test_skip_warm`) unless testing warms, manifests, pipelines, or grown pool buffers (`loadServed`). Scope cells by path diversity (`eachFixture`, `eachLayout`, `eachResidency`, `eachArch`, `eachTinyFixture`, `onTheCut`); narrow one run with `SUSHI_CONTRACT_FIXTURE=<ENV1,ENV2>`. Three legacy pool/restore regression cells in `cooler_pool_test.zig` (`headPrefillWithinStorage`, `oneTokenRequestHeld`) and `cooler_restore_test.zig` still exercise `cooler = false` on `QWEN4_STQ_TINY` until MLX removal.
- **Late pipelines & bills:** Any pipeline compiled after a load's seal fails the test via `route.leftByTest` ([engine-own-forward](engine-own-forward.md#dry-makes)) unless light-loaded or explicitly exempted (`mlx.engine.allowLatePipelines(why)`). Bill tests pin probed arms (`qsaScoreFusedOffGuard` and kin).
- **Held loads (`heldLoad`):** Request cells that do not test load/pool lifecycle live in `cooler_held_*_test.zig` and share per-step held loads checked by `sushi_after_each` and unloaded by `sushi_after_all`. Contract `prompt` builders must make no MLX op.
- **Ledger loads:** Pool-cap cells skip static-bill loads via `requirePoolCap`; raw ops past seal take `test_support.openTurn`, warm steps take `warmBegins`, and a second load beside a ledger load is refused (`expectRefusedBesideLedger`).
- **Alone steps & arch gating:** Fresh-pipeline-cache proofs live in `alone_tests` (`build/test_plan.zig`, `.pso` lane) or carry `[alone]` in their test name. Shared tests reading an arch's config/fixture start with `test_note.needArchs(&.{...})` so `-Darchs=<one>` skips cleanly.
- **Cross-GPU rehearsal:** `MLX_METAL_GPU_ARCH=applegpu_g13s` runs binaries as an M1 Max (`tests/dsv41/test_g13_rehearsal.sh`). Branch on device capability (`device.current().has(.matrix_g17)`), never a chip name.

### Pack-tier envs and real-weight runs

Tiny fixtures live under `${SUSHI_MODELS_DIR:-$HOME/.sushi/models}/tiny-models/` (`source tests/lib/fixture_envs.sh`; refuses legacy `test-fixtures/` naming the `mv`):

- **Exported by `tests/lib/fixture_envs.sh`:** `QWEN4_STQ_TINY`, `QWEN4_BF16_TINY` (`qwen4-bf16-tiny-hd256`), `DSV41_STQ_TINY`, `DSV41_STQ_TINY_PM`, `DSV41_STQ_TINY_ADAPTIVE`, `DSV41_TINY` (`dsv41-dspark-tiny`), `DSV41_EPI_TINY`, `HY4_BF16_TINY`, `HY4_STQ_TINY`, `HY4_BF16_TINY_STQ` (`tests/dump_hy4_fixtures.py`; `test-hy4` and `hy4-late-*` set `MLX_ENABLE_TF32=0`), and `QWEN4_TEST_MODEL` (`qwen4-stq-cut`, `tests/qwen4/cut_qwen4_pack.py`). Conditionally exported when present on disk: `STEP5_BF16_TINY`, `STEP5_BF16_TINY_MTP`, `STEP5_BF16_TINY_STQ`, `STEP5_STQ_TINY` (`tests/dump_step5_fixtures.py`; `test-step5`, `cooler-late-step5`, and `step5-late-bf16-served` set `MLX_ENABLE_TF32=0`).
- **Manual / real-pack envs:** `MISTRAL5_TINY` (`tests/dump_mistral5_tiny.py`, not set by `fixture_envs.sh`), `DSV41_INDEX_SCANS` (saved decode index scans), `MIMO_V2_MODEL`, `SUSHI_DSV41_REAL_PACK` (width probe, ~40 GB, GPU lock; knobs in [envvar](envvar.md)).
- **Unscripted real-weight runs:**
  - Encoder capture: `SUSHI_ENCODER_REAL_MODEL=1 SUSHI_MODELS_DIR=<root> zig build test -Doptimize=ReleaseFast -Dmodel=enc`
  - Qwen real-pack MTP verify: `QWEN4_TEST_MODEL=<pack> zig build test -Doptimize=ReleaseFast -Dfixture-cut=true -Dmodel=qwen4` with `-Dtest-filter=` `qwen4 checkpoint affine8 and dense projections`, `qwen4 verify history row and cache identity`, `qwen4 MTP verify token values`, `qwen4 deferred PLE: the captured hidden`
  - Decoded trunk GEMM (GPU lock): `QWEN4_TEST_MODEL=<pack> zig build test -Doptimize=ReleaseFast -Dfixture-cut=true -Dtest-filter="trunk gemm: real pack trunk banks"`
- **Model scopes (`-Dmodel=`):** `qwen4`, `mimo2`, `glm5`, `dsv41`, `hy4flash`, `step5`, `mistral5`, `exl3`, `enc`.

## Folder map and scope guards

A test's model is its folder. Snapshot from `python3 tests/suite_guards.py --map` (rerun to refresh; host = listed in `src/tests_host*.zig`, `arch_tests.zig` `host_tests`, or `*_bill.zig`; pack = body references `SkipZigTest`/`getenv`/`packPath`; gpu = `requireGpu`; cpu = rest):

| folder | model | test files | host | gpu | pack | cpu | tests |
|---|---|---|---|---|---|---|---|
| `src/` | shared (every model) | 263 | 1870 | 394 | 295 | 2861 | 5420 |
| `src/exl3/` | shared (the sushi_exl3 module) | 20 | 0 | 54 | 100 | 230 | 384 |
| `src/bento/` | shared (the encoder, `-Dmodel=enc`) | 61 | 33 | 88 | 53 | 492 | 666 |
| `src/dsv41/` | dsv41 | 52 | 173 | 313 | 204 | 262 | 952 |
| `src/glm5/` | glm5 | 60 | 17 | 149 | 64 | 151 | 381 |
| `src/hy4flash/` | hy4flash | 50 | 20 | 244 | 83 | 135 | 482 |
| `src/mimo2/` | mimo2 | 20 | 5 | 19 | 24 | 90 | 138 |
| `src/mistral5/` | mistral5 | 31 | 77 | 56 | 2 | 128 | 263 |
| `src/qwen4/` | qwen4 | 50 | 128 | 284 | 133 | 365 | 910 |
| `src/step5/` | step5 | 33 | 31 | 62 | 13 | 62 | 168 |
| total | | 640 | 2354 | 1663 | 971 | 4776 | 9764 |

- **Arch-test scope (`arch-test-scope`):** Enforced by `scripts/lint/arch_test_scope.zig` during `zig build lint` (verified by `tests/test_lint.sh`). Any test naming an arch (`qwen`, `mimo`, `glm`, `dsv41`/`deepseek`, `hy4`/`hy_v4`, `step5`/`step-5`/`step_5`, or any discovered `src/<arch>/`) must live in `src/<arch>/` or be allowlisted in `tests/guards/lint.allow` (`src/bento/` exempt).
- **Bento 5-layer DAG (`scripts/bento_dag.py --bento-dag`):** Statically checks `src/bento/{core,codecs,pipeline,arch,tune}/` for zero cycles (SCCs `> 1`), zero upward layer edges, zero cross-arch imports, and `tune_unit.zig` closure within `core/` + `tune/`.
- **Shell guard (`tests/shell_guards.py`, tested by `tests/test_shell_guards.py`):** Refuses early-exit pipe readers (`grep -q`/`-m N`, `head`, `sed` `q`, `awk` `exit`) under `set -o pipefail` in `tests/` and `scripts/` (and `tests/lib/`) to avoid SIGPIPE 141 failures, and refuses shebang scripts not committed as `100755` (sourced files carry `# sushi-test: tier=lib`).
- **Arch seam:** Enforced by the type system via `tests/test_arch_drop.sh` ([engine-arch-seam](engine-arch-seam.md)).

## Lint

`zig build lint` runs `scripts/lint/main.zig` over every `.zig` file under `src/`, parsing each once with `std.zig.Ast` (no Sema) and running all **82** registered rules. Both `zig build test` and `zig build test-host` depend on it. Findings print as `file:line:col [rule] fn: message`.

- **Allowlist:** `tests/guards/lint.allow` holds `<rule> <file>:<fn> <reason>` lines. Stale or reasonless entries fail `zig build lint`, so the list only shrinks.
- **Rule families:**
  - *Memory, lifetime & Zig safety:* `const-write`, `double-free`, `errdefer-handover`, `array-unowned-across-try`, `returned-handle-unguarded`, `owned-insert-arg`, `result-field-free`, `slice-after-clear`, `config-free-stale`, `min-narrowed-arith`, `undefined-nested-write`, `undefined-partial-pass`, `undefined-scheduler-slot`, `scheduler-hand-built`, `unused-import`, `std-xxhash3`, `cwd-make-dir`, `log-line-end`, `yield-wait-unbounded` ([engine-mlx-gotchas](engine-mlx-gotchas.md#zig)).
  - *Engine, Cooler & MLX seam:* `mlx-extern` (only `src/mlx.zig`), `scope-state`, `engine-hold-end`, `engine-lifecycle`, `cooler-side-query`, `cooler-no-mlx-import`, `closure-compile-seam`, `random-draw-seam`, `pack-state-seam`, `refusing-eager`, `refusal-unnamed`, `unchecked-mlx-eval`, `caught-error-unsettled`, `in-place-write`, `cache-room`, `cache-gpu-stream`, `disk-read-stream`, `entry-checkout`, `promise-active` ([engine-memory-admission](engine-memory-admission.md#gpu-memory-readers)), `ceiling-raw-read`, `detached-global-read`, `host-maker-unchecked`, `device-probe` (only `src/device.zig`; [the device profile](engine-kernels.md#the-device-profile)), `shape-offset-write`, `folder-bytes-compare`.
  - *Templates, UTF-8, JSON & HTTP:* `template-runtime-safety`, `template-superlinear-std`, `template-text-search`, `template-unchecked-utf8`, `utf8-decode-raw`, `json-unchecked-shape`, `tag-lead-named`, `reply-bypass`, `error-body-literal` (28 probes in `tests/guards/error_body_probes.txt`), `error-fallback`, `request-bool-read`, `response-store-field`, `usage-hand-built`, `conn-read-unbounded`.
  - *Module layer DAGs & arch seams:* `arch-model-leaf-import`, `bills-leaf-import`, `cache-cycle-layer`, `chat-parse-layer`, `cli-layer-import`, `exl3-layer-import`, `expert-stream-leaf-import`, `generate-layer-import`, `kv-offload-leaf-import`, `memory-bill-arch-seam`, `model-layer-import`, `model-load-leaf-import`, `qwen4-forward-leaf-import`, `scheduler-leaf-import`, `server-ingress-layer`, `shared-arch-seam`, `spec-layer-import`, `tensor-leaf-import`, `text-layer-import`.
  - *Test & bench hygiene:* `arch-test-scope`, `arch-test-unlisted`, `test-unrooted`, `bench-no-tests`, `testing-expect-error` (use `src/test_expect.zig` to avoid `{any}` compile-RSS bloat).
- **Adding a rule:** Add a file in `scripts/lint/` exporting `name`, `reason`, and `check(arena, tree, report)`, register it in `scripts/lint/main.zig`, and add red/green probes in `tests/test_lint.sh`. Token scans must handle empty/comment-only files and count upward with `while`.

## Characterization tapes

`tests/tape.sh record|check <pack> <dir>` ([matrix row](../tests/AGENTS.md)) is the byte-identity proof for decoupling stages: a logit tape (`sushi kld capture`, `cmp`) and a serving tape (HTTP cases kept only when repeated recordings agree). Tapes live under `~/.sushi/runs/tapes/<base-commit>/<pack>/`, never in the repo; not a release gate.

## Microbenches

`sushi-ubench` is not a test tier: `zig build test` never builds it, `tests/gate.sh` only compiles it (`zig build ubench`, always `ReleaseFast`), and `bench-no-tests` forbids `test` blocks in bench files. Output is ms across rungs, never pass/fail; see [process-ubench](process-ubench.md).

## Where a test lives

- Beside the code it tests, at the bottom of that file; cross-module scenarios or capture tables use `<topic>_test.zig`. Test-only helpers never live outside `test` blocks in shared production files.
- Arch tests live in `src/{qwen4,mimo2,glm5,dsv41,hy4flash,step5,mistral5}/` and are listed in that folder's `arch_tests.zig` (`pub const tests` or `host_tests`, never in a root file; lint `arch-test-unlisted`). Shared tests are imported from their domain root (`src/tests_<domain>.zig`, `src/tests.zig` for `load`, or `src/tests_host_{text,bills,core}.zig`; lint `test-unrooted`).
- `-Dmodel=<arch>` builds one arch's step plus shared steps; `-Dtest-step=<step>` (repeatable) runs only the named step/group/alias from `zig-out/test-plan.json` (unknown names fail configure).
- **In-process server concurrency (`src/server_test.zig`):** Embedded client over socketpairs on each arch's servable tiny (`cooler_contract.serverDir`), poisoning allocator, `test_skip_warm`, skipped `unwire_wait_max_ms`. Wait on events (`PrefillHold`, state/connection hooks), never fixed sleeps. Declare needs via `Needs.{cold,tiny2,loads,decodes}`, wired limits via `setWiredFloor`, and streamed SSD budgets via `cooler_contract.server_ssd_budget_gb`. A failure with live connection threads (`ConnectionsOutliveShutdown`) prints and exits immediately without tearing down active threads.
- Integration scripts in `tests/` cover only HTTP/process behaviour unit tests cannot reach.

## How a test is built

- Smallest input that reaches the arm under test; table-driven tests for multi-case functions; share one fixture load per process; combine multi-model scenarios into phases on one load pair.
- Pin MTP depth (`mtp_depth_bounds.active`) when counting speculative calls/pool asks; pin `Generator.drafter_timing` when injecting `drafter_policy.cost`; read hardware/load-decided shapes from config (`Config.wide_arms`) or `parseText`, never globals.
- No fixed sleeps for synchronization: bound waits with `test_wait.Bounded` (2 s default hang guard; lint `yield-wait-unbounded`), and join spawned threads on error before stack locals unwind.
- Deterministic and order-independent: restore global overrides in `defer`; tie f32 GPU tolerances to `matmul.gpu().tf32` or ulps; assume nothing about binary paths (`tests/gate.sh` builds in an external cache).
- Passing tests print **0 bytes** on stdout and stderr (diagnostics behind env switches or `errdefer`).
- Regression pins are written red first and named for what failed (never issue numbers/dates). Test names are single-line (`test "name" {`).

## What a change runs

| change | runs before commit |
|---|---|
| host files only (chat, parsers, grammar, tokenizer, pure planners) | `zig build test-host` |
| one arch's product code | `zig build test -Dmodel=<qwen4\|mimo2\|glm5\|dsv41\|hy4flash\|step5\|mistral5>` + touched live scripts (`tests/run.sh --tier live --model <arch> --only <glob>`) |
| one arch's test files only | `zig build test -Dmodel=<arch> -Dtest-step=test-<step>` (`test-deepseek` for `dsv41`), plus `-Dtest-filter=` for one test |
| `src/exl3` or `src/bento` only | `zig build test -Dmodel=exl3` or `-Dmodel=enc` |
| broad shared area | `-Dmodel=` or `-Dtest-filter=` (stays parallel) |
| docs or test scripts only | `tests/run.sh --check` and touched scripts (no Zig build) |
| landing on `main` | matching row above with tiny fixtures (`source tests/lib/fixture_envs.sh`), `zig build -Doptimize=ReleaseFast`, `tests/hermetic_guards.sh`, and touched scripts |
| end of a series (shared files, `build.zig`, `mlx.zig`) | full `zig build test` with tiny fixtures + `QWEN4_TEST_MODEL` cut (`-Dfixture-cut=true` on >= 64 GB boxes) |
| version bump (release step 1) | `tests/gate.sh` on the pushed bump commit |
| architecture added or dropped | `tests/test_arch_drop.sh` (optional `--since <ref>` scopes to touched archs; drops and single-arch builds run in parallel) |

Compare full-suite test totals against the previous full run: an unexplained drop means tests were not built and blocks push.

**The local gate (`tests/gate.sh`).** Usage: `tests/gate.sh [--test-budget-gib N] [--test-profile auto|80g|200g|32g|off] [--continue <prior-ref>] [<ref>]` (default `origin/main`). Refuses if the GPU lock is held, if `lib/mlx/.version` does not match `<ref>`'s submodule pins, or if `SUSHI_GATE_PYTHON` lacks PyYAML; scrubs inherited `SUSHI_TEST_*` envs (keeping `SUSHI_GATE_*`) and enforces `SUSHI_GATE_MIN_TESTS` (default `1000`). In a clean worktree at `~/.sushi/runs/gate/worktree` (sharing `~/.sushi/runs/gate/zig-cache`), under `taskpolicy -a`, it runs:

1. `tests/hermetic_guards.sh` in parallel (fails on any skip),
2. `zig build install lint ubench test-build test-plan -Doptimize=ReleaseFast`,
3. `zig build test -Doptimize=ReleaseFast --summary all` with `tests/lib/fixture_envs.sh`, `-Dtest-log`, `--maxrss` (default budget: 192 GiB on >= 256 GiB, 144 GiB on >= 192 GiB, 72 GiB on >= 96 GiB, 20 GiB + `-j8` on >= 32 GiB), `-Dtest-profile` (`>= 144` -> `200g`, `>= 64` -> `80g`, `< 64` -> `32g`), and `-Dfixture-cut=true` when `QWEN4_TEST_MODEL` is set.

`tests/lib/test_log.py` streams results and prints the per-step table, 10 slowest tests, any `parts skipped` tests, and failure blocks. `--continue <prior-ref>` keys each step via `tests/lib/test_keys.py` (Mach-O code/data without UUID/signature/symtab, step env, `sushi.metallib` + `src/tensor/metallib/*.h`, OS/chip, `lib/mlx`, tracked fixtures under `src/**/fixtures/**`, `src/bento/calib/**`, `tests/fixtures/**`, and fixture dirs) and skips unchanged completed steps via `-Dtest-skip-step`; `version_options` is wired only into `sushi`, `test-host-core`, and `test-server`, keeping other test binaries reusable across version bumps. Green writes `~/.sushi/runs/gate/<sha>.json` (and `<sha>.logs/tests.tsv`, `step-keys.tsv`), which `./release.sh` requires for `origin/main` before dispatching `.github/workflows/release.yml` (which verifies the gated commit SHA, builds from pins, runs staged-MLX smoke and `tests/test_no_local_paths.sh`, signs, and packages; `--dry-run` needs no gate record).

## Integration scripts

Live scripts default to packs under `${SUSHI_MODELS_DIR:-$HOME/.sushi/models}`, skip loudly (exit 3) when missing, and must have a row in [tests/AGENTS.md](../tests/AGENTS.md).

**Header.** Line after shebang (`#` for sh/py, `//` for cjs/mjs): `sushi-test: key=value ...` (optional second line: `needs=<cmd,...>`). Scope is the folder (`tests/qwen4`, `mimo2`, `glm5`, `dsv41`, `hy4`; root is shared).

| key | values |
|---|---|
| `tier` | `hermetic` (no binary), `host` (binary, no weights/lock), `pack` (weights; `run.sh` takes GPU lock), `live` (HTTP over pack); `bench`, `tool`, `lib` are never run |
| `boot` | `live` only: `api`, `exact`, `ram`, `knobs` (shared boot); `own` (self-boot) |
| `pack` | `own`/`pack`: `default`, `each`, model key/alias; attach (`api`/`exact`/`ram`) may name one pass (`qwen4\|glm5\|dsv41\|hy4\|mimo2`) for server-only properties (`tests/test_metrics.sh`, `tests/test_timings.sh`) |
| `boots` | `own` only: scripted boot count |

Exit codes: `0` pass, `1` fail, `3` SKIP (one line naming what is missing).

**Boot helper (`tests/lib/boot.sh`, flags in `tests/lib/profiles.sh`, Python `tests/lib/sushi_test.py` and `tests/lib/sushi_boot.py`).** `sushi_boot <label> <pack> [flags]` takes the GPU lock, boots on a free port with private `HOME` and `SUSHI_PREFIX_CACHE_DIR` under `SUSHI_RUN_DIR`, and waits for `/health` + `Model ready`; `sushi_stop` stops by PID and writes `<label>.END` (set `SUSHI_EXPECT_GONE=1` before intentional stops). Attach scripts call `sushi_attach`, read `sushi_log_since` (or full `$SUSHI_LOG` for once-per-process lines), run client calls via `sushi_cli`, check capabilities with `sushi_require <mtp|vision|video|batching|stq|thinking|spec|ledger>`, and read static-bill KV scheme via `sushi_kv_scheme`. Override packs via `SUSHI_TEST_PACK_<MODEL>`; tune timeouts via `SUSHI_BOOT_TIMEOUT_S` and `SUSHI_STOP_WAIT_S`. Scripts invoking `--serve` without `tests/lib/boot.sh` must pass explicit `--port` and `--log-file off` (`tests/run.sh --check` refuses bare `--serve`).

**Runner (`tests/run.sh`).** `tests/run.sh [--tier hermetic,host,pack,live|all] [--model qwen4|mimo2|glm5|dsv41|hy4|shared|all] [--only glob] [--list] [--check] [--no-matrix] [--keep-going] [--no-build] [--out dir]` (default: `--tier hermetic,host --model all`). Empty selections exit `2`; `--list` prints the plan; `--check` validates headers, matrix rows (`--no-matrix` waives), attach isolation, and `--port` usage. Live passes build `ReleaseFast`, hold the GPU lock per boot, reboot once on crash, halt on failure unless `--keep-going`, and write `summary.txt` + `END` in `--out` (default `~/.sushi/runs/tests-<ts>/`). Self-tested without a GPU by `tests/test_run.sh`.

## Cutting a test

- Dead code goes with its tests in the same commit.
- A regression pin goes only when the guarded code is gone or a named stronger test catches the same failure.
- A merge keeps every input row of the tests it replaces.
