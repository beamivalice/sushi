# Engine: MLX and Zig gotchas

> **Legacy backend (frozen in 1.x; scheduled for removal in Sushi 2.0):** MLX (`lib/mlx/`, `src/mlx.zig`, and `patches/`) is retained only for architectures not on [Sushi Cooler](engine-own-forward.md) (`glm5`, unsupported `mimo2`), Qwen3.8 non-STQ/BF16 or `--drafter` (DFlash2) gaps, the encoder, and temporary `1.x` opt-outs (`--ds41-mlx-engine`, `--qwen-mlx-engine`; removed in **Sushi 2.0**, see [hy4-parity](hy4-parity.md#matrix) and [flags](flags.md)). `hy4flash`, `step5`, and `mistral5` are Cooler-only. No new patches go onto MLX or mlx-c.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [engine-own-forward](engine-own-forward.md), [engine-kernels](engine-kernels.md), [engine-memory-admission](engine-memory-admission.md), [server-lifecycle](server-lifecycle.md).

## Runtime Revision, Patches & Build Hygiene

Sushi pins MLX 0.32.3 (`lib/mlx-src` `64ea011c`) and mlx-c (`lib/mlxc-src` `56b2d39`), built into `lib/mlx/` by `scripts/build-mlx.sh`. The stage stamp (`lib/mlx/.version`) hashes both submodule SHAs, all 6 patches under `patches/`, and the deployment target; `tests/test_mlx_staged_nax.sh` checks those fields, NAX symbols, and min-OS.

- `patches/mlxc-gather-qmm-global-scale.patch` supplies MLX 0.32.3's optional global-scale arg in C++ `gather_qmm` without changing the C ABI.
- Library presence alone does not qualify a staged dylib (older builds had a sorted-row overflow above 32K). Sorted `gather_qmm` requires ascending expert IDs in that bank's own ID space; after slab remapping, sort each reference arm separately and invert its output permutation before comparing bytes.
- **`zig build test` does not detect a rebuilt `lib/mlx/` dylib** (cached on the Zig test binary): after `scripts/build-mlx.sh` changes the stage, `rm -rf .zig-cache` before trusting a test run.

<a id="transient-cap"></a>
### Transient Cap Patch (`patches/mlx-transient-cap.patch`, `patches/mlxc-transient-cap.patch`)

Stock `MetalAllocator` counts imported no-copy buffers in `active_memory_` and never refuses `malloc`. The patch tracks `external_memory_` (imported bytes; `transient = active - external`) and adds `mlx_set_transient_limit` (`0` = off), `mlx_get_transient_peak`, and `mlx_reset_transient_peak`.

- When a non-pool allocation would exceed the limit, MLX trims its pool by the excess and otherwise throws `std::runtime_error` starting `[mlx-transient-cap]`.
- `mlx.checkError` turns that latch into `error.TransientCapExceeded` (HTTP 503 naming the cap), consumed by `settledErrorName`. After a refusal, drain with `mlx_synchronize` and clear the latch; the failed array stays valid once room returns.
- Limits and peaks are absolute, so a legacy MLX phase installs `active - external + bill` at entry (`dsv41_borrow`, [dsv41-memory](dsv41-memory.md#transient-caps)). `SUSHI_TRANSIENT_PEAK=1` logs `[transient-peak]` per forward phase.

<a id="metal-buffer"></a>
### Metal-Buffer Accessor Patch (`patches/mlxc-metal-buffer.patch`, temporary)

Adds `_mlx_array_metal_buffer` (evaluated array's `MTLBuffer` + byte offset) and `_mlx_array_is_donatable` (sole owner of array and buffer, including in-flight command buffers) for Cooler/MLX interop and transition paths; removed with MLX in Sushi 2.0.

<a id="host-overhead"></a>
### Host Overhead Patch (`patches/mlx-host-overhead.patch`, `patches/mlxc-host-overhead.patch`, temporary)

Cuts legacy MLX host CPU per GPU op without changing output bytes ([qwen4-perf](qwen4-perf.md#host-cpu)):

- Batches buffer holds in `CommandEncoder::hold` so one commit completion handler releases them instead of one per evaluated array.
- Caches custom `metal_kernel` `Instance` (name, source, library name) per instantiation key instead of rebuilding/hashing source every call, and reads mlx-c kernel configs in place.
- Exposes `mlx_metal_set_max_mb_per_buffer` and `mlx_metal_command_buffer_count` (`mlx.DecodeBuffers`). Note that MLX's `"MB"` budget counts **elements** (`data_size()`), not bytes (50 = 100 MiB bf16 / 200 MiB f32). Decode ticks lift the budget so weight/KV reads do not fragment command buffers; prefill keeps the budget because its transient bill depends on that commit cadence.

## Threading & Error Latch

- **Single MLX thread:** The inference thread is the sole mlx-c caller (including frees). Connection threads (`Slot.deinit`) record marks for the inference thread to free; pointer-keyed caches invalidate via atomic marks.
- **Error handler & latch hygiene:** `mlx.installErrorHandler` (called once in `main`) overrides mlx-c's default `exit(-1)` handler. Check errors per prefill chunk (`checkError`, before snapshot/persist) and per decode tick (`checkErrorDecode`); a latched error never returns HTTP 200.
- **No latch may outlive its request or load:** Swallowed failures must drop only latches they raised via `dropLatchedErrorUnless(had_error)` (guarded by `tests/test_mlx_error_recovery.sh`). Name errors with `mlx.settledErrorName(err)` (lint `caught-error-unsettled`). Loads end with `settleLoadLatch`, and any step whose result matters must return `error.MlxError` through `mlx.check`. Validate client paths before crossing into mlx-c.
- **Unit tests:** A test that runs a decode tick asserts `!mlx.errorPending()` first; tests that can latch errors clean up with `errdefer mlx.dropLatchedErrorUnless(had_error)`.

## Dtypes, Custom Kernels & Laziness

- **f32 scalar promotion:** An f32 scalar array widens every bf16 operand it touches. Build scalars with `scalarOf(v, dtype)` and load-time tables with `constTableAs`; dtype-gate any `mlx_array_data_float32` read.
- **Small kernel inputs (< 8 elements):** Legacy MLX binds `metal_kernel` inputs under 8 elements in the `constant` address space, so never assign an input to `const device T*` (`auto p = in + off`). (Cooler binds all array inputs as `device` pointers.)
- **Template args cause runtime JIT on legacy MLX:** Never pass dynamic row/pick/split/context counts as template args (`SUSHI_KERNEL_BUILD_LOG=1` logs each new key). Read them from `threads_per_grid`, `_shape`, or a small input buffer. `mlx_fast_metal_kernel_new` minifies source/headers once (`metal_minify.zig`; disable with `SUSHI_KERNEL_RAW_SOURCE=1`) and copies config metadata, so build configs on a short-lived arena rather than leaking `page_allocator` entries.
- **`mlx_matmul` is not row-count invariant:** `M == 1` runs GEMV, `M >= 2` runs GEMM with a different reduction order. Use a fixed custom kernel whenever row-count invariance is required.
- **Laziness & barriers:** A host read inside a layer loop forces a GPU barrier — batch non-consumed reads into one eval. A prefill chunk's eval must include every state written (`ssm_cache.appendEvalArrays`) or lazy nodes pin chunk intermediates. Any weight skipped by warmup stays lazy until serve time (`appendWeightArrays`). Prefer `_axis` ops over per-slice loops and offset-truncating rollbacks over re-forwards.

<a id="what-mlxs-bytes-depend-on"></a>
## What MLX's Bytes Depend On

Exact behavioral quirks uncovered while proving [Sushi Cooler](engine-own-forward.md#proving-a-change) byte-for-byte against MLX:

- **`steel_matmul` kernel selection depends on `(M, N, K)`:** Split-K NAX engages when `k >= 3 * max(m, n)` or (`max(m, n) <= 1024` and `k > 2 * max(m, n)`), changing FP32 reduction order as row count crosses thresholds (e.g. DeepSeek router between 1,024 and 2,048 rows). Use fixed tiles when rows must be independent of batch/chunk size.
- **Sorted `gather_qmm` with broadcast `x`:** `GatherQMM::eval_gpu` computes `M = x.size() / K` before broadcast, leaving broadcast rows uninitialized in MLX. Cooler computes all pairs explicitly; never rely on broadcast `x` in sorted `gather_qmm`.
- **`cumsum` stride selection:** Stride-1 scans take the contiguous kernel; any other stride takes the strided kernel with a different float reduction order. Contiguous transposes scan in place; gapped/broadcast views copy row-major.
- **`bfloat16` math rounds per op:** `bf16_math.h` computes `exp`/`abs`/etc. in f32 and rounds back to bf16 after every step, so bf16 `sigmoid` differs from single-rounded f32.
- **Bool casts:** `float32` and `bfloat16` cast to `bool` by testing any non-sign bit (denormals are `true`); `float16` uses Metal's cast.
- **Broadcast sort & empty arrays:** MLX's sort walks stride 0 on broadcast axes (returning element 0 everywhere; Cooler copies row-major first), and MLX faults/refuses on empty pad, matmul, max, argmax, and RMS norm.

## Views, Copies & Allocator Pool

- **Views vs owned copies:** `mlx_contiguous` and `Copy` are view ops when already contiguous; slices outliving their parent must use `materializedOwnedCopy` (and slice-born quantized weights must materialize at load). Evaluate lazy transpose/broadcast views before inspecting strides/data pointers (`takeContig`). `mlx_array_new_data` copies bytes; `iterator_next` returns a +1 ref; a retained weights map pins every weight buffer.
- **Donation & in-place writes:** MLX donates only when a buffer has a sole owner and no in-flight command buffer holds it. Refcount-shared snapshots force whole-buffer copies on subsequent appends (avoid `KVCache.snapshot` when offset truncation suffices; keep speculative tails separate). `mlx_eval` returns before its command buffer releases outputs, so chained in-place writes require `mlx_synchronize`. Imported host buffers release asynchronously.
- **Pool clearing & page alignment:** Legacy MLX clears its cache once per chunk and on a non-skippable 256-step interval (`Generator.advanceStep`). Cooler keeps its own pool across prefill chunks (`prefill_plan.clearsPoolAfterChunk`) and trims after the last chunk. Watch `memory.cache_bytes` when RSS climbs while `active` is flat. Because MLX's pool rounds allocations up to 2 pages over and donates only within 1 page (16 KiB), in-place appended buffers must keep whole-page capacities via `mlx_pages.pagedRows`/`pagedCount` and `mlx_pages.InPlace` (lint `in-place-write`).

<a id="zig"></a>
## Zig Pitfalls

- **Memoized generic structs:** A struct inside a generic function that captures no comptime parameter is memoized to a single type.
- **ReleaseFast UB traps:** Guard `openDirAbsolute` against empty/relative paths; validate `std.json.Value` tags before `.string`; guard `for (a..b)` against `a > b` (use `while` or check bounds); never rely on `std.debug.assert` in ReleaseFast (rerun failing filtered tests in `ReleaseSafe`).
- **Never write through `*const` / `@constCast`:** LLVM marks `*const T` readonly in ReleaseFast and may drop stores through `@constCast`. Put lazily filled state behind a mutable pointer or module global (enforced by `zig build lint` rule `const-write`).
- **Narrow `@min` arithmetic:** `@min(x, 4095)` has type `u12`; widen before `*`, `+`, or `<<` (lint `min-narrowed-arith`). Compute memory bills in `u64`, never `c_int`.
- **Symlinked leaf directories:** `std.Io.Dir.createDirPath` returns `NotDir` when the final component is a symlink to a directory (e.g. `~/.sushi/kv-cache`). Always use `io_util.makeDirPath` (lint `cwd-make-dir`).
- **Safe-build poisoning & alignment:** `clearRetainingCapacity` poisons bytes (`0xAA`) in safe builds — use `items.len = 0` if a returned slice still aliases `list.items`. Copy embedded fixture bytes to aligned storage instead of `@alignCast`ing embedded slices.
- **Compile time & binary size:** Avoid comptime byte-wise `++` or `comptimePrint` on large kernel templates (`zig build --time-report` identifies slow decls). Prefer `test_expect.expectError` / `expect(a == b)` over `std.testing.expectEqual` on large structs/pointers (avoids generating large `{any}` printers). Every new test file must belong to a domain or host bucket in `build/test_plan.zig`.

## Tokenizer & DeepSeek Scope

- **Model-local pretokenization:** Special-token splitting uses first-byte buckets in `Tokenizer.encode`; digit grouping (`digit_group`) and Unicode 16.0 general-category word rules (`\p{L}+` vs `[\p{L}\p{M}]+`, generated by `scripts/gen-tokenizer-unicode.py`) are keyed strictly by exact `tokenizer.json` pipeline signatures — never by language or arch name. Exact token IDs matter (round-trip decode does not prove segmentation); verify with `tests/test_tokenizer_reference.sh`.
- **NFC normalization & `ignore_merges`:** `Tokenizer.nfc_input` (`tokenizer_nfc.zig`, oracle `src/fixtures/nfc_cases.json`) normalizes request inputs (system/user/tool messages and tool schemas) but leaves assistant text untouched so replies re-encode identically. GLM's `ignore_merges` reads `model.vocab` only so added tokens are never merged from raw client text. Unhandled `tokenizer.json` components are logged in one `[load]` line.
- **DeepSeek `Scope.out` ownership:** A `block` output chained across a loop inside a `Scope` must be adopted with `sc.keep` or it leaks on every iteration (guarded by `DSpark requests leave the MLX active memory flat` in `src/dsv41/dsv41_generate_test.zig`).
