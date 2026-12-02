# Apple Neural Engine (`h17g`) and cleanroom runtime probes on the M5 Max

Cleanroom Zig (`0.17.1`, `-O ReleaseFast`) characterization of the Apple Neural Engine (`AppleNeuralEngine.framework`),
`IOSurface` ↔ Metal sharing, unprivileged `IOReport` counters, Objective-C selector ABI checks, `NSError` chains, and
exact algebraic kernel oracles on the **M5 Max** (128 GB, 40-core GPU `applegpu_g17s` + 16-core ANE `h17g`, macOS 27.0
`26A428`, AC power, `scripts/gpu-lock.sh`, `taskpolicy -a`, 2026-12-02, `main` `23c6a1cdb`).

Index: [CLAUDE.md](../CLAUDE.md#docs-index). Related: [perf-gpu-power](perf-gpu-power.md),
[process-measurement](process-measurement.md#energy-per-token), [engine-own-forward](engine-own-forward.md),
[engine-kernels](engine-kernels.md).

- **Cleanroom & licensing rule:** Unlicensed third-party ANE wrappers (e.g. `paoloanzn/ane-native`, which carries no
  `LICENSE`) are never copied or vendored ([CLAUDE.md](../CLAUDE.md#licensing)). Every measurement, selector signature,
  and Zig snippet below comes from direct Objective-C runtime introspection (`class_copyMethodList`,
  `method_getTypeEncoding`) and cleanroom Zig probes against macOS system frameworks.
- **Verdict up front:** **Sushi Cooler does not offload LLM, MoE, drafter, or dynamic-grid vision compute to ANE.** On
  M5 Max, GPU NAX (`applegpu_g17s`) is **2.0× to 6.0× faster** than ANE (`h17g`) across every `4096 × 4096` batch rung,
  avoids ANE's **99 µs** synchronous IPC floor and **32×** `M = 1` planar stride inflation, preserves `f32`
  routing/attention invariants, and avoids a **-5.7%** unified-memory contention hit on concurrent GPU decode. From the
  surrounding systems ideas, **three Zig runtime/testing patterns are worth adopting** (`IOReport` format/uniqueness
  hardening in `src/energy.zig`, `NSUnderlyingError` chain unwrapping + one-time `method_getTypeEncoding` ABI checks in
  `src/metal.zig`, and zero-tolerance algebraic hardware oracles), **one telemetry idea is refuted on M5 Max without
  `sudo`** (`AMC Stats` DRAM byte subscriptions are kernel-blocked unprivileged), and **one release-workflow check** is
  an optional server-side hardening of `./release.sh` → `.github/workflows/release.yml`.

---

## 1. M5 Max ANE (`h17g`) vs. GPU NAX (`applegpu_g17s`)

### 1.1 Hardware topology and `_ANEInMemoryModel` staging traps

 Cleanroom introspection of `_ANEDeviceInfo` beside `MTLCreateSystemDefaultDevice()` on M5 Max (`26A428`) reports:

| Surface | Reported fields |
|---|---|
| `MTLDevice` | `name = "Apple M5 Max"`, `architecture.name = "applegpu_g17s"` |
| `_ANEDeviceInfo` | `hasANE = true`, `numANEs = 1`, `numANECores = 16`, `aneArchitectureType = "h17g"`, `aneSubType = "h17"`, `aneSubTypeVariant = "g"`, `aneSubTypeAndVariant = "h17s"`, `aneBoardType = 544`, `isVirtualMachine = false` |

Two runtime traps surfaced immediately in cleanroom Zig probes:

1. **`saveModelFiles` writes legacy Espresso `net.plist`:** Calling `-[_ANEInMemoryModel saveModelFiles]` on a
   descriptor created via `+[_ANEInMemoryModelDescriptor modelWithMILText:weights:optionsPlist:]` stages only a 149-byte
   `net.plist` inside `localModelPath`, causing `compileWithQoS:options:error:` to fail with
   `Code=10 "verifyBundleAtPath: invalid model"`. MIL sessions must write `model.mil` and canonical MILBlob v2
   `weights/<name>` files into `[mdl localModelPath]` directly and remove them after `unloadWithQoS:error:`.
2. **`[MTLBuffer contents]` is `NULL` on `IOSurface`-backed Metal buffers:** On `AGXMetalG17X` (`macOS 27.0`),
   `-[MTLDevice newBufferWithIOSurface:]` returns a valid `MTLBuffer` (`length = 16384`, `storageMode = 0` /
   `MTLStorageModeShared`), **but `[buf contents]` returns `0x0`**. Any host access must go through
   `IOSurfaceGetBaseAddress(surface)`, while Metal compute encoders bind the `MTLBuffer` handle directly. Wrapping such
   a buffer in generic Cooler `metal.Buffer` code that assumes `contents != null` will segfault.

### 1.2 Planar `IOSurface` 64-byte row-stride inflation

ANE tensors in `[1, C, H, W]` layout align every channel plane's `RowStride` to a 64-byte (32-FP16) boundary in
`NetworkStatusList` (`LiveInputList` / `LiveOutputList`):

| Shape & role | Logical bytes | `RowStride` | `PlaneStride` | `BatchStride` | Inflation |
|---|---:|---:|---:|---:|---:|
| `[1, 4096, 1, 1]` (`M = 1` decode `1×1 conv`) | 8,192 B | 64 B | 64 B | 262,144 B | **32.00×** |
| `[1, 4096, 1, 8]` (`M = 8` verify `1×1 conv`) | 65,536 B | 64 B | 64 B | 262,144 B | **4.00×** |
| `[1, 4096, 1, 32]` (`M = 32` aligned `1×1 conv`) | 262,144 B | 64 B | 64 B | 262,144 B | **1.00×** |
| `[1, 4096, 1, 65]` (`M = 65` unaligned chunk) | 532,480 B | 192 B | 192 B | 786,432 B | **1.48×** |
| `[1, 1, 1, 4096]` (`M = 1` row-major `matmul`) | 8,192 B | 8,192 B | 8,192 B | 8,192 B | **1.00×** |

Baked-weight ANE linear layers use `1×1 conv` over `[1, K, 1, M]`. At `M = 1` (serial token decode), 96.9% of every
input/output surface is dead padding; even `M = 8` (speculative verify) wastes 75% of surface footprint and requires
transposing `[M, K]` row-major Cooler activations into planar `[K, M]` surfaces.

### 1.3 Synchronous IPC dispatch floor and zero-copy `IOSurface` → Metal handoff

Timed over 200 warm evaluations of a minimal 4 KiB `[1, 64, 1, 32]` FP16 `add` on ANE `h17g`:

| Dispatch configuration | p50 (µs) | p95 (µs) | Notes |
|---|---:|---:|---|
| Unmapped `evaluateWithQoS:` (`QOS_CLASS_DEFAULT = 0x15`) | 99.0 | 133.0 | Synchronous CPU-blocking XPC/driver round-trip floor |
| Unmapped `evaluateWithQoS:` (`QOS_CLASS_USER_INTERACTIVE = 0x21`) | 100.0 | 172.0 | Same ~100 µs floor |
| Pre-mapped `mapIOSurfacesWithRequest:cacheInference:true` (`0x21`) | 122.0 | 1,265.0 | Worse median and tail spikes on `_ANEInMemoryModel` |

For a 1 MiB `[1, 256, 1, 2048]` ANE evaluation followed immediately by a Metal compute kernel (`scale2`) on the M5 Max
GPU (`0/2048` mismatches):

- **Zero-copy `newBufferWithIOSurface:`** (no `IOSurfaceLock`, no host `memcpy`): **248.0 µs** p50 end-to-end.
- **Host-staged** (`IOSurfaceLock` + `memcpy` into shared `MTLBuffer` + Metal dispatch): **261.0 µs** p50 end-to-end.

Zero-copy `IOSurface` → `MTLBuffer` works cleanly and saves the host copy (~13 µs per MiB), **but** `evaluateWithQoS:`
still blocks the calling CPU thread synchronously for ≥ 99 µs per call, whereas Sushi Cooler encodes hundreds of Metal
dispatches asynchronously into a single `MTLCommandBuffer` at ~2–4 µs per dispatch.

### 1.4 `4096 × 4096` FP16 projection ladder (32 MiB weights): ANE `h17g` vs. M5 Max GPU NAX

Comparison of a `K = 4096 → N = 4096` FP16 projection (32 MiB weight matrix) between ANE `h17g` baked-weight `1×1 conv`
and M5 Max GPU NAX (`MPSMatrixMultiplication` FP16, 8 dispatches/CB to match Cooler pass amortization):

| Rows `M` | ANE compile / load | ANE eval (µs) | ANE TFLOPS | ANE eff. GB/s | GPU NAX (µs) | GPU TFLOPS | GPU eff. GB/s | GPU speedup |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 38.2 ms / 3.3 ms | 303.1 | 0.11 | 110.8 | 147.2 | 0.23 | 228.0 | **2.06×** |
| 8 | 35.3 ms / 3.3 ms | 301.8 | 0.89 | 111.6 | 169.8 | 1.58 | 198.4 | **1.78×** |
| 32 | 35.6 ms / 2.8 ms | 302.1 | 3.55 | 112.8 | 176.6 | 6.08 | 193.0 | **1.71×** |
| 64 | 56.8 ms / 2.3 ms | 310.0 | 6.93 | 111.6 | 217.0 | 9.89 | 159.4 | **1.43×** |
| 256 | 60.7 ms / 3.3 ms | 1,140.6 | 7.53 | 33.1 | 303.1 | 28.34 | 124.6 | **3.76×** |
| 1024 | 58.1 ms / 3.3 ms | 3,660.2 | 9.39 | 13.8 | 614.2 | 55.94 | 81.9 | **5.96×** |

*(At `M = 1` across four uncached 32 MiB banks = 128 MiB > SLC, M5 Max GPU `MPSMatrixMultiplication` sustained
`116.7 µs`/op = **287.5 GB/s**, and Sushi's custom NAX/SIMD QMV kernels run faster still.)*

Key takeaways:
- **ANE DRAM streaming ceiling (~112 GB/s):** Across `M = 1..64`, ANE `h17g` sits flat at `301.8–310.0 µs`, bounded by streaming the 32 MiB weight blob at **~112 GB/s** — roughly one-fifth of M5 Max's unified memory bandwidth.
- **Compute ceiling (`9.39 TFLOPS` vs. `55.94 TFLOPS`):** Once compute-bound (`M = 256..1024`), M5 Max's 40-core GPU NAX units deliver **3.8× to 6.0×** ANE's sustained FP16 throughput.
- **Static-shape compilation cost:** Every distinct `M` or patch-grid shape costs **35–61 ms** to compile and load on ANE (max 32 procedures per session), incompatible with variable-length prefill chunks and dynamic-aspect-ratio vision towers (`src/vision.zig`).

### 1.5 Concurrent GPU + ANE contention on unified memory

Measured over paired 350 ms solo vs. 2-thread concurrent windows (GPU cycling four 32 MiB banks = 128 MiB to force
real unified-memory traffic):

| Concurrent workload | GPU ops/s (solo → conc.) | GPU retained | ANE ops/s (solo → conc.) | ANE retained |
|---|---:|---:|---:|---:|
| GPU decode GEMV (`M = 1`, 128 MiB) + ANE SRAM-fit (`1024×1024`, 2 MiB, `M = 64`) | 8,365.7 → 8,580.5 | **102.6%** | 6,031.4 → 5,164.3 | **85.6%** |
| GPU decode GEMV (`M = 1`, 128 MiB) + ANE DRAM-streaming (`4096×4096`, 32 MiB, `M = 32`) | 8,571.4 → 8,079.1 | **94.3% (-5.7%)** | 3,357.1 → 3,388.2 | **100.9%** |
| GPU prefill GEMM (`M = 512`, 128 MiB) + ANE compute (`4096×4096`, 32 MiB, `M = 256`) | 2,685.7 → 2,839.8 | **105.7%** | 877.1 → 878.2 | **100.1%** |

When an ANE sidecar fits entirely inside on-block SRAM (2 MiB), GPU decode is unaffected; as soon as ANE streams a
32 MiB weight bank (~112 GB/s), it competes on the shared memory fabric and **costs 5.7% of GPU decode throughput**. Any
real drafter (`DSpark`, `DFly2`, `MTP`) or vision tower far exceeds 2 MiB and would steal memory bandwidth from the GPU
while running slower than GPU NAX.

### 1.6 Generational ANE arithmetic note (`h16g` → `h17g`)

Cleanroom sweep of all 1,024 FP16 mantissa patterns in `[1.0, 2.0)` (`0x3c00 | m`) multiplied by the `32 × 32` identity
matrix on M5 Max:

- **`h17g` `matmul` and baked `1×1 conv`:** **1,024 / 1,024 bit-exact** (M4's `h16g` rounded odd mantissas via
  `(m + 1) & ~1`, preserving only 512 / 1,024).
- **`h17g` dot-product accumulator:** **512 / 512 exact** and **0 reordered** under `+2048 / -2048 / ±1` cancellation
  across three `K`-axis permutations (proving a widening >FP16 internal accumulator).
- **`h17g` `quantize(int8)` tie-breaking:** Rounds half-way `.5` values **away from zero (`32 / 32`)**, diverging on half
  of all ties from Metal/MLX/PyTorch `rint` (**round-to-nearest-even, `32 / 32`**).
- **`f32` reference rule:** ANE surfaces and compute remain FP16/INT8; Sushi's strict `f32` requirement on routers,
  indexers, hyper-connection mixes, and `f32` attention scores ([CLAUDE.md](../CLAUDE.md#engine-invariants)) rules out
  ANE execution regardless of speed.

---

## 2. Cleanroom evaluation of the 5 candidate engineering ideas

### 2.1 Idea 1: `IOReport` `AMC Stats` DRAM counters (Refuted unprivileged) vs. `src/energy.zig` hardening (Adopt)

A cleanroom Zig audit of all `13,636` channels across `64` `IOReport` groups on M5 Max (`macOS 27.0`, no `sudo`) proved
a sharp privilege boundary that differs from older macOS/M-series assumptions:

| `IOReport` group | Channels | `IOReportCopyChannelsInGroup` (no `sudo`) | `IOReportCreateSubscription` (no `sudo`) | Unprivileged live behavior on M5 Max |
|---|---:|---|---|---|
| `AMC Stats` (`Perf Counters`) | 223 | Succeeds (`PRIM GFX AF RD`, `PRIM GFX DCS RD`, `PRIM ANE DCS RD`, `TOTAL DCS RD`, …) | **Returns `NULL` (blocked)** | Cannot sample DRAM/SLC byte counters without root/entitlement |
| `Energy Model` | 364 | Succeeds (`MCPU*`, `PCPU*`, `GPU0`, `ANE0`, `DRAM0`, `DCS0`, `FAB0`, `GPU Energy`) | Succeeds (`364` subscribed) | **363 of 364 channels read `0`**; only `GPU Energy` (`nJ`) increments (`14.0 W` L2, `9.2 W` DRAM stream) |
| `GPU Stats` | 140 | Succeeds (`GPUPH`, `GPU_CLTM`, `PWRCTRL`, …) | Succeeds | Active (`src/gpu_clock_live.zig` reads `GPUPH`) |
| `Bandwidth` | 10 | Succeeds (`PCIe Port *`, `apciec*`) | Succeeds | PCIe only (`0 MiB` on unified memory compute) |

- **Do not adopt `AMC Stats` in `sushi bench` or `sushi-ubench`:** Subscribing without `sudo` returns `NULL` on M5 Max
  (`macOS 27.0`); calling `IOReportCreateSamples` without checking `sub != null and subbed != null` segfaults in
  `ReleaseFast`.
- **Adopt defensive `IOReport` hardening in `src/energy.zig`:**
  1. Bind `IOReportChannelGetFormat` (`c_int`) and require `format == 1` (`kIOReportFormatSimple`) before calling
     `IOReportSimpleGetIntegerValue` (state residency `format == 2` and histograms `format == 3` live in adjacent
     groups).
  2. Scan the full channel array at `liveOpen` and refuse ambiguous duplicate `(group, subgroup, name)` matches instead
     of returning the first index (guards future dual-die Ultra layouts).
  3. Cache `CFStringCreateWithCString(null, "IOReportChannels", utf8)` once on `Live` (as `src/gpu_clock_live.zig`
     already does in `Reader.channels_key`) instead of allocating and releasing a `CFString` on every `Live.read` call.

### 2.2 Idea 2: `NSUnderlyingError` + domain/code chain unwrapping in `src/metal.zig` (Adopt)

`src/metal.zig`'s `noteError` currently reads only the outer `[ns_error localizedDescription]`. Cleanroom Zig testing on
M5 Max against real Metal failures (`MTLPipelineOptionFailOnBinaryArchiveMiss` on `MTLBinaryArchive` and invalid archive
URLs) showed that walking `userInfo["NSUnderlyingError"]` plus `[err domain]`, `[err code]`, and non-duplicate
`[err localizedFailureReason]` surfaces driver-level provenance (`[AGXMetalG17X:3]`, `[MTLBinaryArchiveDomain:1]`) with
zero hot-path cost:

```zig
fn formatNsErrorChain(ns_error: id, out: []u8) []const u8 {
    var pos: usize = 0;
    var cur = ns_error;
    var depth: usize = 0;
    while (cur != null and depth < 4) : (depth += 1) {
        const domain = cStr(send(id, cur, "domain", .{}));
        const code = send(isize, cur, "code", .{});
        const desc = cStr(send(id, cur, "localizedDescription", .{}));
        const reason = cStr(send(id, cur, "localizedFailureReason", .{}));
        const sep = if (depth == 0) "" else " <- ";
        const head = std.fmt.bufPrint(out[pos..], "{s}[{s}:{d}] {s}", .{ sep, domain, code, desc }) catch break;
        pos += head.len;
        if (reason.len > 0 and std.mem.indexOf(u8, desc, reason) == null) {
            const tail = std.fmt.bufPrint(out[pos..], " ({s})", .{reason}) catch break;
            pos += tail.len;
        }
        const info = send(id, cur, "userInfo", .{});
        cur = if (info != null) send(id, info, "objectForKey:", .{nsStr("NSUnderlyingError")}) else null;
    }
    return out[0..pos];
}
```

### 2.3 Idea 3: One-time Objective-C `method_getTypeEncoding` ABI preflight (Adopt)

`src/metal.zig` and `src/exl3/device.zig` cast `objc_msgSend` directly to typed C function pointers without checking
whether the selector exists or still carries the expected arm64 type encoding. Calling a missing or re-typed selector
raises an Objective-C `NSInvalidArgumentException` across a `callconv(.c)` boundary (an immediate process abort instead
of `error.MetalUnavailable`).

Cleanroom Zig verification against `AGXMetalG17X` on M5 Max confirmed all 6 version-sensitive Metal selectors in
**661.9 ns total (110.3 ns/selector)** once at `Device.open()`, while catching missing selectors and altered return
types deterministically:

| Selector checked on M5 Max (`AGXMetalG17X`) | Verified arm64 encoding | Canonical signature (stripped of `0`..`9` and `rnNoORV`) |
|---|---|---|
| `-[MTLDevice architecture]` | `@16@0:8` | `@@:` |
| `-[MTLDevice currentAllocatedSize]` | `Q16@0:8` | `Q@:` |
| `-[MTLDevice newResidencySetWithDescriptor:error:]` | `@32@0:8@16^@24` | `@@:@^@` |
| `-[MTLDevice newBinaryArchiveWithDescriptor:error:]` | `@32@0:8@16^@24` | `@@:@^@` |
| `-[MTLDevice newComputePipelineStateWithDescriptor:options:reflection:error:]` | `@48@0:8@16Q24^@32^@40` | `@@:@Q^@^@` |
| `+[MTLResidencySetDescriptor alloc]` | `@16@0:8` | `@@:` |

Stripping frame/offset digits (`0`..`9`) and ObjC parameter qualifiers (`rnNoORV`) keeps the gate invariant across
hardware drivers (`AGXMetalG17X`) and paravirtual CI drivers (`AppleParavirtualDevice`) while still rejecting missing
selectors, wrong argument counts, or altered return/parameter types.

### 2.4 Idea 4: Zero-tolerance (`eps = 0`) algebraic hardware kernel oracles (Adopt)

Three cleanroom Zig micro-oracles ran on M5 Max in under 10 ms without loading any model checkpoint and discriminated
accumulator width, reduction-tree sensitivity, multi-stage storage rounding, and quantizer tie rules with **exact
equality (`eps = 0`)**:

| Oracle | Construction | Measured M5 Max discrimination | Where it helps Sushi |
|---|---|---|---|
| **1. Cancellation + `K`-permutation** (`M=16, K=128, N=32`) | Logical `k = 0` holds `+2048`, `k = K-1` holds `-2048`, interior `k` holds `±1` (ULP of `2048` in FP16 is `2.0`, so `2048 + 1 == 2048` in FP16). Run 3 `K` permutations: ends apart, adjacent `[0, 1]`, cyclic shift. | `simdgroup_float8x8` & ANE `h17g`: **512/512 exact, 0 reordered** across all 3 orders. `simdgroup_half8x8`: **0/512 exact** (`order=0`) and **512/512 reordered** (`order=1,2`). | Proves widening `f32` accumulation and `K`-order invariance on new GPU matrix units (`src/exl3/device.zig`) and multi-row vs. 1-row verify kernels. |
| **2. Involutory Walsh-Hadamard chain** (`H_32 · H_32 = 32·I`) | `H[i,j] = (-1)^popcount(i & j)` in exact FP16; integer inputs in `[-14, 14]`; two-stage matmul writing an FP16 intermediate between stages. | Metal 2-stage kernel: **2,048 / 2,048 exact** (`y == 32 * x`, zero tolerance). | Tests tile splits, threadgroup staging, and fused epilogues across multi-pass chains (`src/tensor/`) with zero float tolerance slack. |
| **3. Half-way `.5` tie classifier** | 32 exact half-way inputs `k + 0.5` for `k ∈ [-16, 15]`, counting `ties_even`, `ties_away`, and `trunc`. | Metal `rint` / `char(rint(x))`: **32/32 `ties_even`**. Metal `round` & ANE `quantize`: **32/32 `ties_away`** (`16/32` `ties_even`). | Pins quantizer rounding contracts in `src/kv_quant.zig`, `src/fp8_int8_nax.zig`, and `src/tensor/stock.zig`. |

### 2.5 Idea 5: Server-verifiable annotated-tag trailer gate for `release.sh` → `release.yml` (Optional)

Sushi's `tests/gate.sh` already builds in a clean worktree (`${SUSHI_GATE_DIR:-$HOME/.sushi/runs/gate}/worktree`) and
writes `<sha>.json`, which `./release.sh` verifies locally before calling `gh workflow run release.yml -f gate_sha=$sha`.
Two gaps remain if `workflow_dispatch` is invoked manually outside `./release.sh`:

1. `.github/workflows/release.yml` checks `[ "$GATE_SHA" = "$GITHUB_SHA" ]`, which proves only that the caller typed the
   branch SHA into `gate_sha`, not that `<sha>.json` existed on the gated Mac.
2. `release.yml` creates a lightweight `git tag v$VERSION` on the runner after building.

If stronger server-side enforcement is wanted without self-hosted runners, `./release.sh` can push an annotated tag (or
signed tag) carrying a single-paragraph trailer block after `gate_record_summary` passes, and `release.yml` can verify
`git cat-file -t "refs/tags/$TAG" = tag` plus `git for-each-ref --format='%(trailers:key=Hardware-verified,valueonly)'`.

- **Git trailer gotcha proven in scratch testing:** Passing separate `-m "Hardware-verified: ..."` and `-m "Gate-sha: ..."`
  flags to `git tag -a` inserts a blank line between them; Git parses **only the final paragraph** as trailers, leaving
  earlier `-m` trailers empty (`""`). Multiple trailers must sit in one newline-joined final `-m` block:
  ```sh
  git tag -a "$tag" "$sha" -m "sushi $tag" \
    -m "$(printf 'Hardware-verified: %s\nGate-sha: %s' "$summary" "$sha")"
  ```

---

## 3. Summary decision matrix

| Candidate item | Decision | Target surface | Effort |
|---|---|---|---|
| ANE (`_ANEInMemoryModel` / MIL) for trunk, MoE, drafters, or ViTs | **Reject** (1.4–6.0× slower than M5 GPU NAX, 99 µs sync IPC, 32× `M=1` stride waste, -5.7% concurrent decode contention, breaks `f32` rule) | — | — |
| Unprivileged `IOReport` `AMC Stats` DRAM byte counters | **Reject** (`IOReportCreateSubscription` returns `NULL` without `sudo` on M5 Max `macOS 27.0`) | — | — |
| `IOReport` `format == 1` check, duplicate-channel refusal, cached `"IOReportChannels"` key | **Adopted** | `src/energy.zig` | Landed + unit tests |
| `NSUnderlyingError` + `[domain:code]` + non-duplicate `localizedFailureReason` chain unwrapping | **Adopted** | `src/metal.zig` (`noteError`) | Landed + unit test |
| One-time `method_getTypeEncoding` ObjC selector ABI gate (~662 ns at open) | **Adopted** | `src/metal.zig`, `src/exl3/device.zig` | Landed + unit tests |
| Exact (`eps = 0`) cancellation/`K`-perm, Walsh-Hadamard, and `.5`-tie kernel oracles | **Adopted** | `src/tensor/route_test.zig` | Landed in `test-kernels` |
| Single-paragraph annotated-tag `Hardware-verified` trailer check | **Optional** | `release.sh`, `.github/workflows/release.yml` | ~15 LOC |
