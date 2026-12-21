# PAIR1 Kernel Research Handoff (`research/pair1-kernels`)

Portable handoff for testing, parity verification, and A/B benchmarking of the `research/pair1-kernels` branch (forked from `main` at `f882384d5`) on **Apple M5 Max (NAX, `Class.c`)** and **Apple M1 Max (non-NAX, SMAT + SIMD)** machines.

> All paths below use `$REPO_DIR`, `$MODEL_DIR`, and `$ZIG` placeholders — replace them with your local paths.

---

## 1. What Changed vs `main` (`f882384d5`)

13 modified source files (`+2838 / -835` lines, including host + 21-rate GPU parity tests and a `-739` net LOC debloat pass):

| Area | Files | Key Upgrades |
|---|---|---|
| **EXL3 PAIR1 M=1 / Grouped Decode (Track A + B)** | `src/exl3/kernel_source.zig`, `src/exl3/kernels_source_fused.zig`, `src/exl3/rate_groups_kernels.zig`, `src/tensor/metallib_exl3_common.zig`, `src/tensor/metallib_exl3_rg.zig` | Unified 4-group PAIR1 W16 (`N = 24..64` step 2) loader (`p14grpHelpers`, `exl3_use_p2 <= 44 && != 32`, constant-offset `extract_bits`, 4-load-first hoisting, single-`if` tails); bank-free (`1w`) `PLANE` epilogue; unified `g24Source(2\|4)` (deleted `snaxFour` & `vectorizeSnaxGrouped`); `withNsg` wide-SG support (`NSG in {4, 6, 8, 16}`). |
| **EXL3 NAX Prefill & Dense INT8 (Track C)** | `src/exl3/kernels_source_f16.zig`, `src/exl3/kernels_source_i8.zig`, `src/exl3/expert_exl3_kernels.zig`, `src/exl3/policy.zig`, `src/exl3/rate_groups.zig`, `src/tensor/metallib_exl3.zig`, `src/tensor/metallib_exl3_dense.zig` | Upgraded `GEMM_NAX[_TM]_SOURCE` to native `16×32×32` F16 MMA; added compact lossless F16 `16×32×32` `KPAR=8/4` (`GEMM_NAX_KPAR[_TM]_SOURCE`, `BN=32`, 256t, `8 KiB` TG, default on `Class.d` PAIR1 `tile_major` `nslots <= 16 * E`); upgraded `GEMM_NAX_I8[_TM]_SOURCE` to 128-bit `uint4` `8 KiB` TG + `grid_yx`; upgraded `denseI8FastBody` to shared-B `2× 16×32×32`; DS4.1 `Class.d` defaults `NSG=16/6, NSPLIT=1` (`group <= 2`) and `NSG=4/6, NSPLIT=2` (`group == 4`). |
| **Mistral 5 / Chonk PAIR1 MoE (Decode + Prefill)** | `src/mistral5/mistral5_pair1_moe.zig` | Upgraded `sushi_m5_p1_decode` to 4-group OT2 (32 cols/TG) multi-SG `block2` (`DOWN`/`SINGLE`/`NSG`, `w2` single-pass `NSG=16` for `K >= 1024`, deferred `*4096.0f`, `constant uint4* mp`, hoisted `x0/x1`, `EstRegs ~56 LOW`, `0 B Alloca`); upgraded `sushi_m5_p1_int8` / `_down` to zero-shuffle 21-rate cooperative 4-SG `BM=64 BN=32` `8 KiB` `uint4` TG (`WIN=64`, `grid_yx=1`, 1 barrier/`K=128`, 0 user outlined calls); upgraded `sushi_m5_p1_int8_single` / `_down_single` to register-direct `KPAR=4/8` single-pass (`parts=1`); lifted `sushi_m5_p1_mid_int8` to 8 SGs/TG (`prep_group=256`). |

### Runtime Override Env Vars (for M5 Max `Class.c` & Diagnostic Sweeps)

- `SUSHI_EXL3_M16_F16=0|1` — override lossless F16 `16×32×32` `KPAR=8/4` sparse prefill (`GEMM_NAX_KPAR_TM_SOURCE`; default ON for `Class.d` PAIR1 `tile_major` `nslots <= 16 * E`, default OFF on `Class.c` M5 Max unless set to `1`).
- `SUSHI_EXL3_PAIR_NSG=4|6|8|16`, `SUSHI_EXL3_DOWN_NSG=4|6|8|16`, `SUSHI_EXL3_PAIR_NSPLIT=1|2` — override EXL3 prepared decode `NSG` and pair K-splits (defaults `16`/`6`/`1` on DS4.1 `Class.d` `group <= 2`, `4`/`6`/`2` on `group == 4`, `4`/`4`/`2` on `Class.c` M5 Max unless overridden).
- `SUSHI_M5_P1_UP_NSG=4|8|16`, `SUSHI_M5_P1_DOWN_NSG=4|8|16`, `SUSHI_M5_P1_SPLITK=0|1` — override Mistral 5 PAIR1 OT2 decode `NSG` (defaults `4` up / `16` down for `K >= 1024`, single-pass `splitk=0`).
- `SUSHI_FORCE_GPU_FAMILY_FALLBACK=1` — forces the non-NAX (M1–M4 SMAT + SIMD) path on M5 hardware for A/B verification.

---

## 2. Apple M5 Ultra Reference Results (`main` `f882384d5` vs `research/pair1-kernels`)

Measured back-to-back paired warm-archive on M5 Ultra (64-core GPU, `Class.d`) using `sushi bench --rungs 4k --tokens 128 --code-only`.

### 2.1 NAX (Default — M5 Neural Accelerators)

| Model | Mode | Base Prefill (t/s) | Cand Prefill (t/s) | **Δ Prefill** | Base Decode (t/s) | Cand Decode (t/s) | **Δ Decode** | GPU MHz (B→C) | GPU mJ/t (B→C) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| **DS4.1 2.7bpw** | `--no-mtp` | 3,195 | **3,385** | **+5.9%** *(31t: +14.5%)* | 64.1 | **64.5** | **+0.6%** *(cool: 66.9)* | 1620→1614 | 1428.1→1461.8 |
| **DS4.1 2.7bpw** | MTP (DSpark) | 3,240 | **3,428** | **+5.8%** | 109.1 | **111.9** | **+2.6%** *(req1: 114.7)* | 1613→1610 | 1174.0→1155.0 |
| **Chonk Flash 2.4bpw** | `--no-mtp` | 1,610 | **1,820** | **+13.0%** | 52.5 | **53.9** | **+2.7%** | 1620→1616 | 2131.5→2310.6 |
| **Chonk Nano 2bpw** | `--no-mtp` | 4,804 | **5,393** | **+12.3%** | 147.5 | 145.6 | -1.3% *(req3: 147.9)* | 1608→1617 | 672.0→685.6 |
| **Chonk Nano 2.75bpw** | `--no-mtp` | 4,883 | **5,413** | **+10.9%** | 137.8 | **146.1** | **+6.0%** | 1619→1618 | 689.1→676.7 |
| **DS4.1 1.75bpw** | `--no-mtp` | 3,340 | **3,498** | **+4.7%** *(31t: +28.0%)* | 72.5 | **74.4** | **+2.6%** *(req3: 75.6)* | 1606→1612 | 1335.6→1346.2 |
| **DS4.1 1.75bpw** | MTP (DSpark) | 3,291 | **3,431** | **+4.3%** | 156.8 | 151.1\* | *`round_ms`: **-8.3%*** | 1608→1594 | 912.9→918.8 |

*\*DS4.1 1.75bpw MTP: per-round `verify_ms` dropped `28.8 -> 26.6 ms` (`round_ms 30.2 -> 27.7 ms`, `-8.3%` faster per round); median reflected a `1508 MHz` req2 dip + lower `avg_per_round` (`3.27` vs `3.57`), while `req3` reached `156.3 t/s` at `1597 MHz`.*

### 2.2 Non-NAX (`SUSHI_FORCE_GPU_FAMILY_FALLBACK=1` — M1–M4 SMAT + SIMD Path)

| Model | Mode | Base Prefill (t/s) | Cand Prefill (t/s) | **Δ Prefill** | Base Decode (t/s) | Cand Decode (t/s) | **Δ Decode** | GPU MHz (B→C) | GPU mJ/t (B→C) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| **DS4.1 2.7bpw** | `--no-mtp` | 1,072 | **1,097** | **+2.3%** | 66.5 | **67.7** | **+1.8%** | 1603→1612 | 1271.8→1287.2 |
| **DS4.1 2.7bpw** | MTP (DSpark) | 1,077 | **1,092** | **+1.4%** | 112.9 | **117.5** | **+4.1%** | 1606→1619 | 1170.9→1114.1 |
| **Chonk Flash 2.4bpw** | `--no-mtp` | 522 | 521 | -0.2% | 51.0 | **52.8** | **+3.5%** | 1615→1610 | 2153.9→2138.6 |
| **Chonk Nano 2bpw** | `--no-mtp` | 1,866 | 1,866 | 0.0% | 144.0 | **145.4** | **+1.0%** | 1619→1618 | 609.2→522.2 |
| **Chonk Nano 2.75bpw** | `--no-mtp` | 1,843 | **1,849** | +0.3% | 138.8 | **143.6** | **+3.5%** | 1618→1617 | 652.1→641.6 |
| **DS4.1 1.75bpw** | `--no-mtp` | 1,090 | **1,095** | +0.5% | 75.0 | **78.4** | **+4.5%** | 1619→1618 | 1188.5→1192.0 |
| **DS4.1 1.75bpw** | MTP (DSpark) | 1,082 | **1,099** | **+1.6%** | 108.0 | **112.7** | **+4.4%** | 1610→1605 | 1242.9→1227.6 |

### 2.3 Key Kernel-Level Wins (`insight --diff`, M5 Ultra)

- **DS4.1 2.7bpw prefill:** `k4_gemm_nax_kpar_tm` (lossless F16 `16×32×32 KPAR=8/4`) vs `moe_i8_bn128_tm`: **`486.3 -> 246.5 ms` (`1.97×`, `-239.8 ms`)**; `dense_i8_gemm_fused_bf16` (`2× 16×32×32`): **`183.9 -> 159.2 ms` (`-13.4%`, `-24.7 ms`)**.
- **Chonk Flash 2.4bpw prefill:** `sushi_m5_p1_int8` **`-29.3%` (`401.8 -> 284.1 ms`)**, `sushi_m5_p1_int8_down` **`-25.5%` (`371.4 -> 276.5 ms`)**, `sushi_m5_p1_mid_int8` **`-23.3%` (`71.2 -> 54.6 ms`)**.
- **DS4.1 2.7bpw M=1 decode:** `fz_pair_snax` **`79.2 -> 73.8 µs` (`-6.8%`)**, `fz_down_snax` **`43.4 -> 42.2 µs` (`-2.8%`)**.

### 2.4 Parity & KLD Verification Summary

- **Offline Gates:** `zig fmt --check`, `zig build lint`, full `zig build test-host`, `zig build install -Doptimize=ReleaseFast`, and `insight air --manifest --no-cache` (`0 B Alloca`, `MaxThr=1024`, `TG <= 8192 B`, `MaxWay=1w`) — **ALL PASS**.
- **GPU Parity Tests (8/8 PASS):** `exl3 PAIR1 4-group` (21 rates), `M5 PAIR1` (OT2 decode + `BM=64 TG` + `KPAR=4/8 INT8 NAX`, 21 rates + tiny-block negative scale), `real 5120x2304 geometry`, `prefill launches at 5120x2304`, `NAX shared expert matches lane reference`, `INT8 routed prefill` (100% byte-identical), `decode rows hold the f32-truth bar`, `exl3_bn64`.
- **KLD Parity Gate (`sushi kld compare`, `standard4` × 32 tokens, Cand vs Base — 4/4 PASS):**
  - Chonk Nano 2.75bpw (NAX): `mean KLD = 0.000742`, `top1 = 127/128 (99.2%)`, `cos = 0.99959`
  - Chonk Nano 2.75bpw (non-NAX): `mean KLD = 0.000400`, `top1 = 128/128 (100.0%)`, `cos = 0.99984`
  - DS4.1 2.7bpw (NAX): `mean KLD = 0.011149`, `top1 = 124/128 (96.9%)`, `NLL = 0.20630`, `worst_kld = 0.1368` (more accurate than Base self-compare `0.012727` / `121/128` / `NLL 0.21317` / `worst_kld 0.3118` due to lossless F16 `k4_gemm_nax_kpar_tm`)
  - DS4.1 2.7bpw (non-NAX): `mean KLD = 0.000000000`, `top1 = 128/128 (100.0%)`, `cos = 1.000000000` (100% bit-exact)

---

## 3. Verification & Benchmark Playbook — Apple M5 Max (NAX, `Class.c`)

### 3.1 Setup & Build (Baseline + Candidate)

```bash
export ZIG="${REPO_DIR}/.zig-toolchain/zig"   # or `zig` in PATH (0.15.x)
export MODEL_DIR="<path-to-models-root>"
export BENCH_TMP="/tmp/pair1_m5max"
mkdir -p "$BENCH_TMP/bin_base" "$BENCH_TMP/bin_cand"

# 1. Build baseline (`main` at f882384d5) into $BENCH_TMP/bin_base
cd "$REPO_DIR"
git fetch origin
git worktree add "$BENCH_TMP/wt_base" f882384d5
(cd "$BENCH_TMP/wt_base" && "$ZIG" build install -Doptimize=ReleaseFast)
cp -a "$BENCH_TMP/wt_base/zig-out/." "$BENCH_TMP/bin_base/"

# 2. Checkout & build candidate (`research/pair1-kernels`)
git checkout research/pair1-kernels
git pull --ff-only origin research/pair1-kernels
"$ZIG" build lint
"$ZIG" build test-host
"$ZIG" build install -Doptimize=ReleaseFast
cp -a zig-out/. "$BENCH_TMP/bin_cand/"
```

### 3.2 GPU Parity Tests (M5 Max NAX)

Run strictly sequentially with no server running:

```bash
cd "$REPO_DIR"
for filt in \
  "exl3 PAIR1 4-group" \
  "M5 PAIR1" \
  "real 5120x2304 geometry" \
  "prefill launches at 5120x2304" \
  "NAX shared expert matches lane reference" \
  "INT8 routed prefill" \
  "decode rows hold the f32-truth bar" \
  "exl3_bn64"; do
  echo "=== GPU TEST: $filt ==="
  "$ZIG" build test -Dtest-filter="$filt"
done
```

### 3.3 KLD Parity Gate (M5 Max NAX)

```bash
# Chonk Nano 2.75bpw (or whichever PAIR1 pack fits in M5 Max RAM)
MODEL="$MODEL_DIR/<chonk-nano-2.75bpw-pack>"
"$BENCH_TMP/bin_base/bin/sushi" kld capture "$MODEL" --suite standard4 --tokens 32 --out "$BENCH_TMP/kld_base_nano.bin"
"$BENCH_TMP/bin_cand/bin/sushi" kld compare "$MODEL" --ref "$BENCH_TMP/kld_base_nano.bin"

# Repeat with DS4.1 pack if available on M5 Max (testing both default and SUSHI_EXL3_M16_F16=1):
# MODEL="$MODEL_DIR/<dsv41-stq-pack>"
# "$BENCH_TMP/bin_base/bin/sushi" kld capture "$MODEL" --suite standard4 --tokens 32 --out "$BENCH_TMP/kld_base_ds41.bin"
# SUSHI_EXL3_M16_F16=1 "$BENCH_TMP/bin_cand/bin/sushi" kld compare "$MODEL" --ref "$BENCH_TMP/kld_base_ds41.bin"
```

### 3.4 Paired A/B Benchmarks + `Class.c` (M5 Max) Policy Sweep

Run strictly one process at a time (paired Base immediately followed by Cand on each model):

```bash
for m in "<chonk-nano-2bpw-pack>" "<chonk-nano-2.75bpw-pack>" "<chonk-flash-2.4bpw-pack>"; do
  echo "=== M5 Max NAX A/B: $m ==="
  "$BENCH_TMP/bin_base/bin/sushi" bench "$MODEL_DIR/$m" --rungs 4k --tokens 128 --code-only --no-mtp
  "$BENCH_TMP/bin_cand/bin/sushi" bench "$MODEL_DIR/$m" --rungs 4k --tokens 128 --code-only --no-mtp
done

# Optional DS4.1 (streaming or resident) + Class.c M5 Max override sweep:
# Note: M5 Max is Class.c, so Class.d defaults (M16_F16=1, PAIR_NSG=16, DOWN_NSG=6, PAIR_NSPLIT=1)
# are OFF by default on M5 Max. Sweep them explicitly to verify whether Class.c should also opt in!
DS_MODEL="$MODEL_DIR/<dsv41-stq-pack>"
"$BENCH_TMP/bin_base/bin/sushi" bench "$DS_MODEL" --rungs 4k --tokens 128 --code-only --no-mtp
"$BENCH_TMP/bin_cand/bin/sushi" bench "$DS_MODEL" --rungs 4k --tokens 128 --code-only --no-mtp
SUSHI_EXL3_M16_F16=1 "$BENCH_TMP/bin_cand/bin/sushi" bench "$DS_MODEL" --rungs 4k --tokens 128 --code-only --no-mtp
SUSHI_EXL3_M16_F16=1 SUSHI_EXL3_PAIR_NSG=16 SUSHI_EXL3_DOWN_NSG=6 SUSHI_EXL3_PAIR_NSPLIT=1 \
  "$BENCH_TMP/bin_cand/bin/sushi" bench "$DS_MODEL" --rungs 4k --tokens 128 --code-only --no-mtp
SUSHI_EXL3_M16_F16=1 SUSHI_EXL3_PAIR_NSG=8 SUSHI_EXL3_DOWN_NSG=6 SUSHI_EXL3_PAIR_NSPLIT=1 \
  "$BENCH_TMP/bin_cand/bin/sushi" bench "$DS_MODEL" --rungs 4k --tokens 128 --code-only --no-mtp
```

---

## 4. Verification & Benchmark Playbook — Apple M1 Max (non-NAX, SMAT + SIMD)

M1 Max automatically uses the non-NAX SMAT + SIMD path (`matrix_g17 == false`), so no `SUSHI_FORCE_GPU_FAMILY_FALLBACK` variable is needed.

### 4.1 Setup & Build (Baseline + Candidate)

```bash
export ZIG="${REPO_DIR}/.zig-toolchain/zig"   # or `zig` in PATH (0.15.x)
export MODEL_DIR="<path-to-models-root>"
export BENCH_TMP="/tmp/pair1_m1max"
mkdir -p "$BENCH_TMP/bin_base" "$BENCH_TMP/bin_cand"

# 1. Build baseline (`main` at f882384d5)
cd "$REPO_DIR"
git fetch origin
git worktree add "$BENCH_TMP/wt_base" f882384d5
(cd "$BENCH_TMP/wt_base" && "$ZIG" build install -Doptimize=ReleaseFast)
cp -a "$BENCH_TMP/wt_base/zig-out/." "$BENCH_TMP/bin_base/"

# 2. Checkout & build candidate (`research/pair1-kernels`)
git checkout research/pair1-kernels
git pull --ff-only origin research/pair1-kernels
"$ZIG" build lint
"$ZIG" build test-host
"$ZIG" build install -Doptimize=ReleaseFast
cp -a zig-out/. "$BENCH_TMP/bin_cand/"
```

### 4.2 Non-NAX GPU Parity Tests (M1 Max)

NAX-only tests skip cleanly on M1 Max; all 21-rate PAIR1 SIMD/SMAT decode and prefill tests run natively:

```bash
cd "$REPO_DIR"
for filt in \
  "exl3 PAIR1 4-group" \
  "M5 PAIR1" \
  "real 5120x2304 geometry" \
  "decode rows hold the f32-truth bar"; do
  echo "=== M1 Max GPU TEST: $filt ==="
  "$ZIG" build test -Dtest-filter="$filt"
done
```

### 4.3 KLD Parity Gate (M1 Max non-NAX)

Expected: **near-0 / 100% top-1** on Chonk PAIR1 and **0.000000000 bit-exact** on EXL3 DS4.1 PAIR1:

```bash
MODEL="$MODEL_DIR/<chonk-nano-2.75bpw-pack>"
"$BENCH_TMP/bin_base/bin/sushi" kld capture "$MODEL" --suite standard4 --tokens 32 --out "$BENCH_TMP/kld_base_nano.bin"
"$BENCH_TMP/bin_cand/bin/sushi" kld compare "$MODEL" --ref "$BENCH_TMP/kld_base_nano.bin"

# If a DS4.1 STQ pack is available on M1 Max:
# DS_MODEL="$MODEL_DIR/<dsv41-stq-pack>"
# "$BENCH_TMP/bin_base/bin/sushi" kld capture "$DS_MODEL" --suite standard4 --tokens 32 --out "$BENCH_TMP/kld_base_ds41.bin"
# "$BENCH_TMP/bin_cand/bin/sushi" kld compare "$DS_MODEL" --ref "$BENCH_TMP/kld_base_ds41.bin"
```

### 4.4 Paired A/B Benchmarks (M1 Max non-NAX)

Run strictly sequentially (paired Base then Cand on each model; use `--rungs 4k` or `--rungs 1k,4k` depending on RAM):

```bash
for m in "<chonk-nano-2bpw-pack>" "<chonk-nano-2.75bpw-pack>" "<chonk-flash-2.4bpw-pack>"; do
  echo "=== M1 Max non-NAX A/B: $m ==="
  "$BENCH_TMP/bin_base/bin/sushi" bench "$MODEL_DIR/$m" --rungs 4k --tokens 128 --code-only --no-mtp
  "$BENCH_TMP/bin_cand/bin/sushi" bench "$MODEL_DIR/$m" --rungs 4k --tokens 128 --code-only --no-mtp
done

# Optional Chonk M1 Max decode NSG sweep (verify default NSG=4 up / 16 down on M1 Max's 32-core GPU):
# SUSHI_M5_P1_DOWN_NSG=8 "$BENCH_TMP/bin_cand/bin/sushi" bench "$MODEL_DIR/<chonk-nano-2.75bpw-pack>" --rungs 4k --tokens 128 --code-only --no-mtp

# Optional DS4.1 STQ (resident or streamed):
# DS_MODEL="$MODEL_DIR/<dsv41-stq-pack>"
# "$BENCH_TMP/bin_base/bin/sushi" bench "$DS_MODEL" --rungs 4k --tokens 128 --code-only --no-mtp
# "$BENCH_TMP/bin_cand/bin/sushi" bench "$DS_MODEL" --rungs 4k --tokens 128 --code-only --no-mtp
# "$BENCH_TMP/bin_base/bin/sushi" bench "$DS_MODEL" --rungs 4k --tokens 128 --code-only
# "$BENCH_TMP/bin_cand/bin/sushi" bench "$DS_MODEL" --rungs 4k --tokens 128 --code-only
```

### 4.5 Cleanup

```bash
cd "$REPO_DIR"
git worktree remove "$BENCH_TMP/wt_base"
rm -rf "$BENCH_TMP"
```
