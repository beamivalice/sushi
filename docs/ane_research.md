# Apple Neural Engine (`h17g`) and cleanroom runtime probes on the M5 Max

Cleanroom Zig (`0.17.1`, `-O ReleaseFast`) characterization of `AppleNeuralEngine.framework`, `IOSurface` <-> Metal
sharing, unprivileged `IOReport` counters, Objective-C selector ABI checks, `NSError` chains, and exact algebraic kernel
oracles on the **M5 Max** (128 GB, 40-core GPU `applegpu_g17s` + 16-core ANE `h17g`, macOS 27.0 `26A428`, AC power,
`scripts/gpu-lock.sh`, `taskpolicy -a`, `2026-12-02`, `main` `23c6a1cdb`).

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [perf-gpu-power](perf-gpu-power.md),
[process-measurement](process-measurement.md#energy-per-token), [engine-own-forward](engine-own-forward.md),
[engine-kernels](engine-kernels.md).

- **Cleanroom rule:** Unlicensed third-party ANE wrappers (e.g. `paoloanzn/ane-native`, no `LICENSE`) are never copied
  or vendored ([AGENTS.md](../AGENTS.md#licensing)). All selectors, measurements, and patterns below come from direct
  Objective-C runtime introspection (`class_copyMethodList`, `method_getTypeEncoding`) and cleanroom Zig probes.
- **Verdict:** **Sushi Cooler does not offload LLM, MoE, drafter, or dynamic-grid vision compute to ANE.** On M5 Max,
  GPU NAX (`applegpu_g17s`) is **1.4× to 6.0× faster** than ANE (`h17g`) across every `4096 × 4096` batch rung, avoids
  ANE's **99 µs** synchronous IPC floor and **32×** `M = 1` planar stride inflation, preserves `f32` routing/attention
  invariants, and avoids a **-5.7%** unified-memory contention hit on concurrent GPU decode.
- **Systems findings (status):** Four patterns from this audit are **landed** (`src/energy.zig` `IOReport` hardening,
  `src/metal.zig` `NSUnderlyingError` chain unwrapping, `src/metal.zig` + `src/device.zig` one-time
  `method_getTypeEncoding` ABI preflight, and `src/tensor/route_test.zig` exact `eps = 0` algebraic oracles);
  unprivileged `AMC Stats` DRAM counters are **refuted** on M5 Max without `sudo`; an annotated-tag release trailer
  check remains **optional**.

---

## 1. M5 Max ANE (`h17g`) vs. GPU NAX (`applegpu_g17s`)

### 1.1 Hardware topology and staging traps

| Surface | Reported fields (`26A428`) |
|---|---|
| `MTLDevice` | `name = "Apple M5 Max"`, `architecture.name = "applegpu_g17s"` |
| `_ANEDeviceInfo` | `hasANE = true`, `numANEs = 1`, `numANECores = 16`, `aneArchitectureType = "h17g"`, `aneSubType = "h17"`, `aneSubTypeVariant = "g"`, `aneSubTypeAndVariant = "h17s"`, `aneBoardType = 544`, `isVirtualMachine = false` |

Two runtime traps confirmed in cleanroom probes:

1. **`saveModelFiles` writes legacy `net.plist`:** Calling `-[_ANEInMemoryModel saveModelFiles]` on a MIL descriptor
   (`+[_ANEInMemoryModelDescriptor modelWithMILText:weights:optionsPlist:]`) stages only a 149-byte `net.plist`,
   causing `compileWithQoS:options:error:` to fail (`Code=10 "verifyBundleAtPath: invalid model"`). MIL sessions must
   stage `model.mil` and MILBlob v2 `weights/<name>` directly in `[mdl localModelPath]` and clean them up after unload.
2. **`[MTLBuffer contents]` is `NULL` for `IOSurface`-backed buffers:** On `AGXMetalG17X` (`macOS 27.0`),
   `-[MTLDevice newBufferWithIOSurface:]` returns a shared `MTLBuffer` whose `[buf contents]` is `0x0`. Host access
   must use `IOSurfaceGetBaseAddress(surface)`; Metal compute encoders bind the `MTLBuffer` handle directly.

### 1.2 Planar `IOSurface` 64-byte row-stride inflation

ANE `[1, C, H, W]` tensors align each channel plane's `RowStride` to 64 bytes (32 FP16 elements):

| Shape & role | Logical bytes | `RowStride` | `BatchStride` | Inflation |
|---|---:|---:|---:|---:|
| `[1, 4096, 1, 1]` (`M = 1` `1×1 conv`) | 8,192 B | 64 B | 262,144 B | **32.00×** |
| `[1, 4096, 1, 8]` (`M = 8` `1×1 conv`) | 65,536 B | 64 B | 262,144 B | **4.00×** |
| `[1, 4096, 1, 32]` (`M = 32` `1×1 conv`) | 262,144 B | 64 B | 262,144 B | **1.00×** |
| `[1, 4096, 1, 65]` (`M = 65` unaligned) | 532,480 B | 192 B | 786,432 B | **1.48×** |
| `[1, 1, 1, 4096]` (`M = 1` row-major `matmul`) | 8,192 B | 8,192 B | 8,192 B | **1.00×** |

At `M = 1` decode, 96.9% of baked-weight `1×1 conv` surfaces are dead padding (75% at `M = 8`), plus row-major-to-planar
transposes.

### 1.3 Synchronous IPC floor and zero-copy `IOSurface` -> Metal handoff

Over 200 warm evaluations of a 4 KiB `[1, 64, 1, 32]` FP16 `add` on ANE `h17g`:

| Dispatch configuration | p50 (µs) | p95 (µs) | Notes |
|---|---:|---:|---|
| Unmapped `evaluateWithQoS:` (`0x15` default) | 99.0 | 133.0 | Synchronous CPU-blocking XPC/driver round-trip floor |
| Unmapped `evaluateWithQoS:` (`0x21` user-interactive) | 100.0 | 172.0 | Same ~100 µs floor |
| Pre-mapped `mapIOSurfacesWithRequest:cacheInference:true` (`0x21`) | 122.0 | 1,265.0 | Worse median and tail spikes |

For a 1 MiB `[1, 256, 1, 2048]` ANE op followed by a Metal compute kernel (`0/2048` mismatches), zero-copy
`newBufferWithIOSurface:` ran in **248.0 µs** p50 vs **261.0 µs** host-staged (`IOSurfaceLock` + `memcpy`), saving
~13 µs/MiB — but `evaluateWithQoS:` still blocks the CPU thread for >= 99 µs/call, vs ~2–4 µs/dispatch for async
Cooler command-buffer encoding.

### 1.4 `4096 × 4096` FP16 projection ladder (32 MiB weights)

ANE `h17g` baked-weight `1×1 conv` vs M5 Max GPU NAX (`MPSMatrixMultiplication` FP16, 8 dispatches/CB):

| Rows `M` | ANE compile / load | ANE (µs) | ANE TFLOPS | ANE GB/s | GPU NAX (µs) | GPU TFLOPS | GPU GB/s | GPU speedup |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 38.2 ms / 3.3 ms | 303.1 | 0.11 | 110.8 | 147.2 | 0.23 | 228.0 | **2.06×** |
| 8 | 35.3 ms / 3.3 ms | 301.8 | 0.89 | 111.6 | 169.8 | 1.58 | 198.4 | **1.78×** |
| 32 | 35.6 ms / 2.8 ms | 302.1 | 3.55 | 112.8 | 176.6 | 6.08 | 193.0 | **1.71×** |
| 64 | 56.8 ms / 2.3 ms | 310.0 | 6.93 | 111.6 | 217.0 | 9.89 | 159.4 | **1.43×** |
| 256 | 60.7 ms / 3.3 ms | 1,140.6 | 7.53 | 33.1 | 303.1 | 28.34 | 124.6 | **3.76×** |
| 1024 | 58.1 ms / 3.3 ms | 3,660.2 | 9.39 | 13.8 | 614.2 | 55.94 | 81.9 | **5.96×** |

*(Over 4 uncached 32 MiB banks = 128 MiB > SLC at `M = 1`, GPU MPS sustained `116.7 µs`/op = **287.5 GB/s**.)*
ANE hits a **~112 GB/s** DRAM streaming ceiling across `M = 1..64`, tops out at **9.39 TFLOPS** vs GPU's **55.94 TFLOPS**
at `M = 1024`, and pays **35–61 ms** static compile/load per distinct `M` or patch grid (max 32 procedures/session),
incompatible with dynamic prefill lengths and variable-aspect vision towers (`src/vision.zig`).

### 1.5 Concurrent GPU + ANE memory contention

Paired 350 ms solo vs 2-thread concurrent windows (GPU cycling four 32 MiB banks = 128 MiB):

| Concurrent workload | GPU ops/s (solo -> conc.) | GPU retained | ANE ops/s (solo -> conc.) | ANE retained |
|---|---:|---:|---:|---:|
| GPU decode (`M=1`, 128 MiB) + ANE SRAM-fit (`1024×1024`, 2 MiB, `M=64`) | 8,365.7 -> 8,580.5 | **102.6%** | 6,031.4 -> 5,164.3 | **85.6%** |
| GPU decode (`M=1`, 128 MiB) + ANE DRAM (`4096×4096`, 32 MiB, `M=32`) | 8,571.4 -> 8,079.1 | **94.3% (-5.7%)** | 3,357.1 -> 3,388.2 | **100.9%** |
| GPU prefill (`M=512`, 128 MiB) + ANE compute (`4096×4096`, 32 MiB, `M=256`) | 2,685.7 -> 2,839.8 | **105.7%** | 877.1 -> 878.2 | **100.1%** |

Any real drafter (`DSpark`, `DFly2`, `MTP`) or vision tower exceeds ANE SRAM (~2 MiB), steals unified memory bandwidth
from GPU decode (**-5.7%**), and runs slower than GPU NAX.

### 1.6 Arithmetic notes (`h16g` -> `h17g`)

- **FP16 mantissas (`[1.0, 2.0)` × `I_32`):** `h17g` preserves **1,024 / 1,024** bit-exact (M4 `h16g` rounded odd
  mantissas, keeping 512 / 1,024) and passes `+2048 / -2048 / ±1` cancellation across 3 `K` permutations (**512/512 exact**,
  proving >FP16 internal accumulation).
- **INT8 tie-breaking:** `h17g` `quantize(int8)` rounds `.5` ties **away from zero (32/32)**, diverging on half of ties
  from Metal/MLX/PyTorch `rint` (**ties-to-even, 32/32**).
- **`f32` invariant:** ANE remains FP16/INT8, which violates Sushi's `f32` requirement on routers, indexers,
  hyper-connection mixes, and attention scores ([AGENTS.md](../AGENTS.md#engine-invariants-never-break-the-doc-has-the-why)).

---

## 2. Cleanroom systems findings and repo status

### 2.1 Unprivileged `IOReport` audit on M5 Max (`macOS 27.0`, no `sudo`)

Across all `13,636` channels in `64` groups:

| `IOReport` group | Channels | `CopyChannelsInGroup` | `CreateSubscription` | Unprivileged live behavior |
|---|---:|---|---|---|
| `AMC Stats` (`Perf Counters`) | 223 | Succeeds | **Returns `NULL`** | Blocked without root/entitlement; do not subscribe in `sushi bench` / `sushi-ubench` |
| `Energy Model` | 364 | Succeeds | Succeeds | **363/364 read `0`**; only `GPU Energy` (`nJ`) increments |
| `GPU Stats` | 140 | Succeeds | Succeeds | Active (`src/gpu_clock_live.zig` reads `GPUPH`) |
| `Bandwidth` | 10 | Succeeds | Succeeds | PCIe only (`0 MiB` on unified memory compute) |

### 2.2 Landed runtime & test hardening

1. **`IOReport` hardening (`src/energy.zig`):** Binds `IOReportChannelGetFormat` and enforces `format == 1`
   (`kIOReportFormatSimple`), scans the full channel array to refuse ambiguous duplicate `"GPU Energy"` entries, and
   caches `"IOReportChannels"` on `Live` (`channels_key`, matching `src/gpu_clock_live.zig`).
2. **`NSUnderlyingError` chain unwrapping (`src/metal.zig:noteError`):** Walks `userInfo["NSUnderlyingError"]` and
   formats `[domain:code] localizedDescription` plus non-duplicate `localizedFailureReason` (surfacing driver codes like
   `[AGXMetalG17X:3]` and `[MTLBinaryArchiveDomain:1]`).
3. **One-time ObjC selector ABI preflight (`src/metal.zig`, `src/device.zig`):** Checks version-sensitive Metal
   selectors via `method_getTypeEncoding` (stripping arm64 frame/offset digits `0..9` and qualifiers `rnNoORV` so the
   check stays invariant across `AGXMetalG17X` and paravirtual CI drivers) in **~662 ns total** at device open, failing
   cleanly instead of aborting on `NSInvalidArgumentException`.
4. **Zero-tolerance (`eps = 0`) algebraic hardware oracles (`src/tensor/route_test.zig`, run in `test-kernels-core`):**
   - *Cancellation + `K`-permutation* (`+2048 / -2048 / ±1` across 3 `K` orders): proves `f32` accumulation and `K`-order
     invariance on f16/bf16 matmuls (`512/512` exact vs `0/512` on `simdgroup_half8x8`).
   - *Two-stage Walsh-Hadamard* (`H_32 · H_32 = 32·I`): reproduces `32*X` bit-for-bit across an FP16 intermediate.
   - *Half-way `.5` tie classifier* (`k + 0.5`, `k ∈ [-16, 15]`): distinguishes affine quantize ties-away from INT8 NAX
     `rint` ties-even (`src/kv_quant.zig`, `src/fp8_int8_nax.zig`, `src/tensor/stock.zig`).

### 2.3 Optional release-tag trailer hardening

`tests/gate.sh` writes `${SUSHI_GATE_DIR:-$HOME/.sushi/runs/gate}/<sha>.json`, which `./release.sh` checks before
calling `gh workflow run release.yml -f gate_sha=$sha`. `.github/workflows/release.yml` checks
`[ "$GATE_SHA" = "$GITHUB_SHA" ]` and tags `git tag v$VERSION` on the runner. If stronger server-side proof is ever
wanted without self-hosted runners, `./release.sh` can push an annotated tag with a single-paragraph trailer block
(multiple `-m` flags insert blank lines, and Git parses only the final paragraph as trailers) verified by `release.yml`.

---

## 3. Summary decision matrix

| Item | Decision | Surface |
|---|---|---|
| ANE (`_ANEInMemoryModel` / MIL) for trunk, MoE, drafters, or ViTs | **Rejected** | — |
| Unprivileged `IOReport` `AMC Stats` DRAM byte counters | **Rejected** (`NULL` without `sudo`) | — |
| `IOReport` `format == 1`, duplicate refusal, cached `channels_key` | **Landed** | `src/energy.zig` |
| `NSUnderlyingError` + `[domain:code]` + `localizedFailureReason` | **Landed** | `src/metal.zig` (`noteError`) |
| One-time `method_getTypeEncoding` ObjC selector ABI gate | **Landed** | `src/metal.zig`, `src/device.zig` |
| Exact (`eps = 0`) cancellation/`K`-perm, Walsh-Hadamard, `.5`-tie oracles | **Landed** | `src/tensor/route_test.zig` (`test-kernels-core`) |
| Annotated-tag `Hardware-verified` trailer check | **Optional** | `release.sh`, `.github/workflows/release.yml` |
