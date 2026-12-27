# Performance baselines: Qwen3.8-Flash-Next (`qwen4_exp`) & Qwen4-MoE (`qwen4_moe`)

Current release baselines, kernel attribution, speculative-decoding takeaways, and hardware-specific findings for
Qwen3.8-Flash-Next and Qwen4-MoE. Methodology, roofline, shared Trellis timings, and cross-arch ladders:
[perf-baselines](perf-baselines.md). Architecture: [qwen4-arch](qwen4-arch.md). Quality: [qwen4-kld](qwen4-kld.md).

## Current release baseline (Sushi 1.11.0, M5 Ultra 256 GB)

Apple M5 Ultra (80c, 256 GB), AC, ReleaseFast (`82b43b5b`), `taskpolicy -a`, GPU lock, shipping defaults (Sushi Cooler,
MTP on, `--tokens 512` code / `128` prose; `0` warnings, `0` late PSO compiles, `0` `PlanEscape`;
[v1.11.0 summary](bench/v1.11.0/summary.md)):

| Qwen3.8-Flash-Next-Sushi-STQ-4bpw | | 4k | 8k | 16k | 32k | 64k | 128k |
|---|---|---:|---:|---:|---:|---:|---:|
| **code** | Prefill (tok/s) | 5,532 | 4,995 | 5,065 | 5,078 | 4,959 | 4,183 |
|  | Decode (tok/s) | 334.9 | 296.3 | 240.5 | 284.0 | 288.3 | 251.4 |
| **prose** | Prefill (tok/s) | 5,382 | 4,970 | 5,079 | 4,979 | 4,798 | 4,059 |
|  | Decode (tok/s) | 108.7 | 153.8 | 126.5 | 135.9 | 141.0 | 149.0 |

### 1M-context scaling reference (M5 Max 128 GB, Sushi-3bpw, `--ctx-size 1048576 --kv-quant 8 --mtp`)

Historical MLX-era 1M ladder (`725b76ca`, quiet box, fans max, 4 min pre-cooldown; 11.9% thermal slide over 38 min)
remains the reference for 256k–1M scaling behavior (never compare across thermal states — a hot box reads 20–33% lower):

| context | 4k | 16k | 64k | 131k | 262k | 524k | 1004k |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decode (tok/s) | 96.1 | 93.2 | 80.7 | 80.9 | 73.4 | 55.1 | 56.6 |
| Prefill (tok/s) | 1,702 | 1,949 | 1,945 | 1,900 | 1,826 | 1,686 | 1,465 |
| First token (s) | 2.5 | 8.4 | 33.7 | 69.0 | 143.7 | 311.1 | 685.2 |

## Kernel & runtime attribution

<a id="exl3"></a>
### Trellis decode and prefill attribution

- **Decode roofline**: Flash-Next MCG K3 reads ~5.58 GB/token (trunk 4.01 GB affine-8, `lm_head` 0.66, routed 0.91 →
  107 tok/s ceiling at 600 GB/s). Serial decode is launch-overhead sensitive: fusing pair-prepare + SIMD tile reduce
  cut EXL3 K4 decode 18.35 → 17.45 ms; half4 activation loads + one window table per layer lifted 9.6k prefill
  1600 → 1850 tok/s; the `n = 48` lane funnel covers every non-MUL1 codebook.
- **Ruled out (do not retry without a new reason)**: 64-row GEMM windows (+10%, register pressure), k-loop
  unroll/prefetch, MUL1 ALU trims, higher split-K, `MLX_MAX_OPS_PER_BUFFER` (25/100/200 all slower than 50),
  `MLX_METAL_FAST_SYNCH`. Decode memory loads and ALU do not overlap.

<a id="stq-prefill-profile"></a>
### STQ prefill breakdown: K6 trellis trunk vs affine-8 (`QWEN4_PROFILE_FWD=all`, M5 Max)

Per 4096-row chunk (ms; profiled with per-block sync, ~10% overhead over unprofiled):

| pack, kv | total | PLE | HC read | GDN | attention | HC write | MoE | indexer | q/k/v + rope | QSA | o |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v2.0 K6, 20k | 1,852 | 47 | 191 | 518 | 343 | 83 | 670 | 26 | 105 | 170 | 42 |
| affine-8, 20k | 1,931 | 277 | 193 | 413 | 310 | 82 | 655 | 24 | 81 | 170 | 34 |
| v2.0 K6, 127k | 2,041 | 40 | 201 | 536 | 496 | 85 | 683 | 117 | 109 | 228 | 43 |
| affine-8, 127k | 2,116 | 294 | 195 | 421 | 459 | 83 | 664 | 110 | 83 | 231 | 35 |

- The K6 trunk adds ~150 ms/chunk over affine-8 (GDN +105, attn projs +33, shared expert +15) independent of context;
  long context grows only attention (indexer +90 ms, QSA +58 ms from 20k to 127k).
- **Cold-first-prefill warmup**: without a prefill warmup at load, the first 4096-row chunk paid ~3.5 s of first-use
  compilation (695 tok/s on the cold 4k window). Warming `SPEC_WARM_PREFILL_ROWS = 64` rows during spec warmup lifted
  the cold 4k window from 695 → 1,467 tok/s (TTFT 5.97 → 3.05 s) with zero output change.

<a id="non-nax-simdmat-64"></a>
### Non-NAX 64-row simdmat prefill windows

- On a non-NAX GPU (`!gemmNaxOn()`), f16 prefill GEMMs of an `out_dim % 64 == 0` bank build 64-row sorted
  windows and run the precompiled `WIN=64` `k4_gemm_simdmat` variant (`GEMM_SIMDMAT_WINDOW_MAX_ROWS`,
  `prefillGemmWindowRows`), halving the weight-decode passes per column block. Qwen4-35B-A3B STQ-2.25bpw,
  M4 10-core / 16 GB, 7753-token prompt: prefill 405.6 -> 421.3 and 414.5 -> 421.3 tok/s across two A/B pairs
  (+2.8% mean), greedy output sha256 identical.

<a id="ple-prefill-prefetch"></a>
### PLE next-chunk prefill prefetch (non-NAX, 16 GB)

- On small-RAM hosts the bf16 n-gram PLE table (38.1 GB for Qwen4-35B-A3B) stays on the external SSD with
  `F_NOCACHE`, so each 2048-row prefill chunk's gather is ~1.5–1.75 s of random 256-byte preads.
- `pleFillFromIds` now starts the next chunk's row warm right after the current chunk's gather
  (`NgramTable.warmRowsAheadAsync`), so those SSD reads run on `BatchPool.read_pool` while the rest of the current
  chunk's layers execute on the GPU. The next matching gather waits for the warm job (`wait_full`) instead of cancelling
  it and harvests every resolved row from the staging buffer.
- M4 10-core GPU, 16 GB, 4064-token prompt (`--no-vision --kv-quant 4 --ctx-size 65536 --kv-offload off
  --mtp-max-depth 2 --prefix-cache-disk 0`): second chunk 6.10 → 4.34 s (-1.76 s); prefill 341.6 → 401.4 tok/s
  (+17.5%); greedy outputs byte-identical on 5028- and 5902-token prompts; peak memory unchanged. Host test
  `ngram warmRowsAsync` covers the wide heap-staged warm + wait/harvest path.

<a id="exl3-gpu-routing-meta"></a>
### GPU routing metadata & inverse-indexed finish

Building the Trellis prefill window table and inverse on the GPU (one threadgroup, eliminating the per-layer host round
trip and the `[rows × 10, 2560]` f16 un-sort buffer — 210 MB at 4096 rows, 420 MB at 8192) saves ~106–109 ms per chunk
(-4.8% at 4096 rows, -2.8% at 8192 rows) bit-identically.

<a id="hc-row-group"></a>
### Hyper-connections: row grouping & M1 8-bit decode

- **Row-grouped HC read**: grouping HC reads across verify rows (weights read once per group, configs cached per width)
  cut 4- and 7-row verify forwards by 5.2–5.4% on M5 Max (+3.2% live MTP decode, bit-identical). Passing row count as
  a scalar D/U input was 1–4% slower and discarded.

<a id="qwen4-hc-fast8"></a>
- **M1 Max 8-bit HC decode (`sushi_hc_read_{n8,d8,u8}`)**: for `HC = 4, BITS = 8, H in [512, 4096]` step 512,
  `R % 64 == 0, R * 16 >= H, GS % 16 == 0` (both `qwen4_moe` and `qwen4_exp`), `hcReadFused` (`src/qwen4/qwen4_hc.zig`)
  routes to three precompiled kernels in `sushi.metallib` (`+288 KB`, `0` late pipelines): 1-pass `n8` RMSNorm +
  pending write, 128-thread `uint4`/`uchar4` `metal::dot` `d8` down-proj + distributed `iw` partials (identical
  reduction tree at `ROWS == 1` and `ROWS >= 2`), and 8-lane/col `u8` up-proj + sigmoid-mix. Fusing `n8 + d8` (`nd8`)
  regressed on M1/G13 due to software `bfloat` rounding across 64 TGs and was ruled out.
  - M1 Max 32 GB (`Qwen4-35B-A3B-Sushi-STQ-4bpw`, interleaved A/B): `--no-mtp` decode `49.30 → 51.05 tok/s` (+3.55%),
    GPU busy `-2.34%`, kernel-profiled HC time `4.246 → 3.548 ms/tok` (**-16.4%**, `d8 -26.3%`).

<a id="gdn-decode-recur"></a>
### GDN kernels: decode fold, verify fold, pipelined prefill, and f32 cost

- **Fused prework + recurrence**: fusing GDN prework into the recurrence removes 36 dispatches/forward (~0.35–0.45 ms
  saved at 1–7 rows, +2.8% serial `--no-mtp` decode, bit-identical).

<a id="gdn-verify-fold"></a>
- **GDN verify/decode epilogue folds**: `S = 1` non-speculative decode folds norm-gate via `gdn_decode.stepFoldDecode`
  (`sushi_gdn_decode_fold`); `S = 2` (`gdnVerifyFoldFor` default) folds norm-gate + `conv_in` + `state_seq` capture via
  `gdn_decode.stepFold` (-2.25% at 2 rows, removing 72 ops); `S = 3..9` (`gdn_decode.MAX_SEQ = 9`) folds norm-gate +
  `conv_in` without `state_seq` via `gdn_decode.stepFoldNocap` + `spec_replay`. Capturing `state_seq` at `S >= 3`
  regressed (+3.1% at 5 rows) and is kept off by default.

<a id="gdn-pipelined"></a>
- **Pipelined GDN prefill**: the only `qwen4_exp` prefill route on NAX (+3.8–4.9% at 8k–32k prefill over blocked GDN;
  dot order differs, KLD inside noise floor `0.0588` vs `0.0592`). Blocked GDN serves non-NAX GPUs and other archs.
  Balanced split-K QSA (`SUSHI_QSA_ATTN_BALANCED=1`) diverged greedily at long context with no speedup and was removed.

<a id="gdn-f32-cost"></a>
- **f32 GDN gate and state cost** (quality in [qwen4-kld](qwen4-kld.md#gdn-f32-teacher)):
  - The f32 decay gate (always on) has no measurable speed cost.
  - The default f32 recurrent state (`--qwen-gdn 32`) adds **54.0 MB per persisted SSM checkpoint** and costs ~2% on
    4-stream aggregate decode (`93.9–94.5` vs `95.8–96.0 tok/s` on Sushi-2.6bpw); `--qwen-gdn 16` reclaims both on
    smaller Macs (used in the 32/48/64 GB recipes).

<a id="qsa"></a>
### QSA sparse attention, pool-rope, and loader simdgroups

- **Wide verify & prefill gather**: on packed kv8 (`S = 16`, 12 layers), QSA gather cut attention `42.2 → 3.8 ms` at 8k
  and `24.0 → 4.1 ms` at 256k; prefill gather over rebuild beat the mask arm `227 → 81 ms` at 8k (`S = 1024`).
  Attention + indexer is ~6–13% of serial decode and 4–8% of depth-3 verify.

<a id="qsa-pool-rope"></a>
- **QSA pooled-key upkeep (`sushi_qsa_pool_rope`)**: fuses block mean, key norm, and partial RoPE bit-identically
  (-0.33 to -0.65 ms/forward at 64k context, removing 42–165 graph ops).

<a id="serial-decode-loaders"></a>
- **Loader simdgroups & shared-expert tail fold**: at decode width (`seq_len * h_kv * nsplit <= 32`), adding 14
  tile-staging loader simdgroups (16 total) cut QSA split-K from 92–95 → 56 µs/layer (`-0.6 ms/forward`, +4.6–4.7% live
  serial decode at 4k–32k; kept at 2 simdgroups for verify rows 2–8 where 16 SGs was 3–8% slower). Folding
  `sigmoid(gate) * shared` into the finish reduce removed 144 dispatches/token.

<a id="shared-fold"></a>
### Shared expert riding routed launches (affine & trellis)

<a id="shared-fold-trellis"></a>
- `moe_shared_fold.folded` (`trellis/riders_gated.zig`, `trellis/fold_gated.zig`, `trellis/shared_trellis.zig`,
  `rate_groups.moeGatedSharedFolded`) runs both **affine-8** and **trellis (K6)** shared experts as extra threadgroups
  inside the routed pair, fused-mid down, and finish-reduce launches — cutting resident MoE launches from 7+ → **3 per
  layer** (192+ fewer launches/token, bit-identical to the separate chain at 1..8 rows; declined on streamed MoE,
  joined multi-request `moeVerifyRows`, MTP head, and prefill).
- Microbench (`sushi-ubench run shared.shared_expert_fold --rungs model=qwen4`, M5 Max, µs/layer):
  - Affine shared (grouped): 1/2/4/8 rows `129.9 → 118.8`, `227.1 → 164.8`, `241.6 → 201.4`, `379.2 → 341.1` (-9% to -27%).
  - Trellis K6 shared (grouped): 1/2/4/8 rows `137.5 → 113.6`, `154.2 → 128.1`, `229.9 → 198.8`, `359.0 → 332.7`
    (-7% to -17%); live K6 decode meter dropped `17.90 → 16.80 ms` (-1.1 ms / -6% at 1 row, -0.9 ms at 2–4 rows).
- **Load-time binding**: `bindSharedGeometry`, `bindSwitchParams`, and `bindHcLinears` solve shapes/params once at load,
  cutting per-tick metadata queries from ~10.7k–12.3k → ~9.1k.

<a id="cooler-joined-trellis"></a>
### Joined rows on Sushi Cooler (trellis trunk & joined HC verify)

- **Joined trellis trunk**: running each trellis projection over all joined rows in one launch (plus fixing the sampled
  MTP cost-table key and precompiling 8/16-row runtime-count speculative pipelines to avoid late JIT stalls) lifted M5
  Ultra 4-row decode on STQ 2.75bpw from `115 → 155 tok/s` plain (+35%) and `117 → 169 tok/s` sampled MTP (GPU time
  52 → 38 ms for a 4-row plain tick).
- **Joined HC verify**: fusing `hcReadJoined` on Cooler's stream cut a 4-request `{2,2,2,2}` round from ~360 → ~94 HC
  launches, lifting M5 Ultra 4-row plain decode `155 → 172 tok/s` (+11%) and sampled MTP `154 → 168 tok/s`.

<a id="host-cpu"></a>
### Host CPU overhead

Sushi Cooler eliminates graph-construction and dynamic-encoding CPU overhead on served loads altogether (compared to the legacy MLX baseline of 12.6 ms process CPU per 1-row forward on M5 Max).

## Speculative decoding: MTP, prompt lookup, and coarse rerank

<a id="mtp"></a>
### Native MTP baseline & verify cost scaling

- Verify accounts for ~89–92% of an MTP round's wall time. On M5 Max (STQ-2.75bpw), per-row verify cost is ~2.5–3.3 ms;
  on M2 Max (no NAX), a verify row costs ~16 ms (~47% of a 1-row forward), so MTP nets ~1.1–1.35× there vs ~1.5–2.5× on
  M5.

<a id="mtp-lookup"></a>
### Prompt lookup inside the MTP round

`tests/bench_mtp_lookup.sh` (M5 Max, Sushi-3bpw, greedy / sampled; opt-out `--no-mtp-lookup`):
- **Copy / rename / bug-fix / `write_file`**: +9% to +21% decode tok/s (+18% to +24% behind 32k–64k context), landing
  ~7.5/8 drafts per lookup round vs ~5.5 for MTP alone.
- **Line-boundary rule**: prevents diff `-`/`+` line prefixes from triggering wasted lookup rounds (cutting diff
  regression from -11.5% sampled to noise). Novel code and prose are unchanged (0–1 lookup rounds).
- **Copy-round cap independent of MTP depth (`--mtp-lookup-max-depth <n>`)**: with a shallow MTP head
  (`--mtp-max-depth 2` on non-NAX), prompt-lookup drafts were capped at 2 too although they skip the neural head.
  `--mtp-lookup-max-depth 7` lets strong copy matches (`suffix >= STRONG_SUFFIX`) draft up to 7 tokens (8 verify
  rows, inside `exactRowsMax = 8` on SIMD) while weaker matches stay capped and priced at `--mtp-max-depth`. M4
  10-core 16 GB greedy continuation-copy (1145 + 256 tok): 70.1 → 99.2 tok/s (+41.5%, identical hash; MTP head
  rounds stayed depth 2, avg 1.31 accepted). M1 Max `Qwen4-35B-A3B` STQ-4bpw (`--mtp-max-depth 2` vs `+
  --mtp-lookup-max-depth 7`): copy-edit (1304 + 512 tok) 112.5–113.1 → 131.6 tok/s (+16.7%), normal prose (44 + 256
  tok) 82.1–82.3 → 82.7 tok/s (+0.6%), exact SHA-256 parity.

<a id="mtp-depth-policy"></a>
### MTP depth policy (lesson)

A single-chunk below-8k EMA depth planner (`c3f29b8e`, no chunk B) over-drafted on Sushi-4bpw (`m_avg ~5.1` at 43–48 ms
vs `2.4–3.1` with chunk B at 32–37 ms), regressing decode ~10% and was reverted. Keep the two-chunk adaptive planner.

<a id="verify-rows8"></a>
### Verify scaling across 1..9 rows

<a id="verify-rows9"></a>
Eliminating the 4→5 row cliff (prepared HC graph widened to `SINGLE_VERIFY_ROWS_MAX = 9`, `mtp_dense_rows` at every
width, row-streaming `mtp_qmv` arms at 5–8 rows with per-GPU 7-row arm `s1x4` on NAX / tile on M1, GDN final-state +
replay instead of per-row 113 MB f32 capture, and NAX rows arm widened past 8 rows for 8-draft prompt lookups) flattened
verify scaling on M5 Max (STQ-2.75bpw, ms/forward at 1k–8k context):

| pack / state | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Affine-8 trunk, before (`4d7f575c`, 8k) | 17.93 | 21.47 | 23.82 | 27.60 | 32.82 | 35.48 | 39.85 | 44.45 | — |
| Affine-8 trunk, after (`8044906b`, 8k) | 17.52 | 20.57 | 22.43 | 24.99 | 27.07 | 30.81 | 34.15 | 37.36 | 43.14 |
| K6 STQ trunk, 9-row NAX + GDN/HC (`850d8d8b+`, 1k) | 16.28 | 19.02 | 21.07 | 23.94 | 26.72 | 29.48 | 31.77 | 33.50 | **36.45** |

- 8 rows dropped 44.5 → 33.5–37.4 ms (-16% to -25%); 9 rows on K6 STQ dropped from 56.99 ms (prefill-GEMM fallback) →
  **36.45 ms** (-36%), lifting 4k code decode (with 8-draft prompt lookups) from 146 → 170 tok/s.
- Remaining per-row slope is routed experts (~1.8 ms/row on M5 Max); `riders_gated.max_rows` stays at 8.

<a id="qwen4-stq-rerank-prior"></a>
### Coarse draft rerank (BF16 & 4D STQ) + calibrated STQ MTP cost prior

`buildRerankCoarse` / `rerankShortlistRow` (`src/mtp.zig`) builds a 3-bit/gs64 coarse draft head for both dense BF16
and 4D STQ trellis `lm_head` (`requantizeStqRows` + `rescoreStqTop32`, 65–88 ms build, zero new Metal kernels, 100.0%
top-32 recall; 2-bit lost 5.8–6.8% code acceptance and was rejected). `qwen4_cost_profile.zig` replaces `.generic` on
STQ packs with `QWEN4_STQ_NAX_SURFACE` and `QWEN4_STQ_SIMD_SURFACE`.

Cooler A/B on M5 Ultra (`Qwen3.8-Flash-Next-Sushi-STQ-2bpw`, kv8, `--mtp --no-loop --no-vision --ctx-size 32768
--tokens 128`, `de70da75f` base vs PR):

| Hardware | Rung | Base tok/s | PR tok/s | Delta | GPU mJ/tok |
|---|---|---:|---:|---:|---:|
| Native NAX | code 4k / 16k | 213.3 / 253.7 | **238.1 / 268.2** | **+11.6% / +5.7%** | -7.9% / -2.3% |
| Native NAX | prose 4k / 16k | 112.1 / 124.2 | **124.5 / 139.0** | **+11.1% / +11.9%** | -10.5% / -14.5% |
| Non-NAX (`FALLBACK=1`) | code 4k / 16k | 215.7 / 258.5 | **226.4 / 264.6** | **+5.0% / +2.4%** | -4.2% / -5.1% |
| Non-NAX (`FALLBACK=1`) | prose 4k / 16k | 106.0 / 134.8 | **111.7 / 139.0** | **+5.4% / +3.1%** | -5.1% / -3.0% |

Fixed-depth `d = 3` draft chain dropped `2.64 → 2.21 ms/round` (-16.3% NAX) and `3.00 → 2.27 ms/round` (-24.3% non-NAX)
with identical acceptance.

## Hardware profiles & PLE residency

<a id="ngram-arm"></a>
### PLE n-gram gather arm & residency gate (`RESIDENT_MIN = 99%`)

<a id="ple-resident"></a>
- **Measured per load**: a cold table favors pooled `BatchPool` by 7.7–11.3×; a warm page-cached table favors serial
  `mmap` walk by 5–10×. Forcing a warm read past the residency cap (e.g. 95.4 GB 4bpw table on 128 GB) is 8–17% slower
  and buys nothing.
- **Eviction recovery (issue 93)**: on 64 GB Macs where the OS evicts a ~30 GB warmed table back out beside ~48 GB of
  weights, a serial walk halved prefill (220 → 102 tok/s). `poolPreferred` now samples `mincore` residency (256 rows ×
  3 regions = ~484 µs/chunk) and switches to `POOLED` whenever residency drops below `RESIDENT_MIN = 99%`, recovering
  1.9–2.0× prefill under memory pressure (1,749–1,958 vs 915–983 tok/s in a 42 GB ballast rig) with zero cost when
  resident.

### M1 Max 32 GB: streamed Sushi-2bpw decode

Streamed decode (`kv8`, 20 GB budget): async expert handoff + GPU cache-map queueing + deferred verification across
one GDN successor lifted exact decode from **12 → 19.3 tok/s** (byte-identical, KLD 0), and `--expert-pick-tolerance 0.2`
reached **22.3 tok/s** (cutting misses from ~18 to ~7/token; ~0.63 ms/miss, GPU work ~31 ms/token: MoE ~13, GDN ~9,
HC ~5, attn ~3; >4 fill workers is slower).

<a id="m2max-64gb"></a>
### M2 Max 64 GB (no NAX): SIMD prefill and decode attribution

<a id="m2max-decode"></a>
- **Simdgroup-matrix EXL3 prefill**: replacing the scalar sorted GEMM (previously 90.7% of prefill GPU time) gave
  18–22× faster MoE GEMM at 2048 rows and 9× end-to-end 2k prefill (`38 → 345 tok/s`; 16.3k TTFT `419 → 46 s`, with
  pooled PLE adding another 1.8–2.1× on 64 GB). User-reported v1.0.4 reference on M2 Max 64 GB: ~399–413 tok/s prefill,
  34–38.6 tok/s MTP decode.
- **Decode stand-in attribution** (`QWEN4_STANDIN` at 1 / 7 rows, baseline ~33.7 / 128 ms): MoE 9.4 ms + 8.6/row,
  GDN 8.7 + 3.0/row, attention 6.7 + 2.0/row, HC 4.2 + 2.5/row. Sampled GPU shader profilers misattribute decode (e.g.
  HC read 13% sampled vs ~2% ablated) — always attribute by stand-in or A/B ablation.
- **Ruled out on M2 Max**: vectorized affine-8 `uint2` reader (-2% to -4% live despite microbench win) and MiMo's
  grouped gate/up GEMV (-0.8% to -1.3% live despite 20–47% verify expert overlap).

<a id="m1-max-64-gb-what-a-long-context-tool-calls-prefill-actually-costs-2026-11-20"></a>
### M1 Max 64 GB: long-context tool-call prefill vs restore attribution

Measured on STQ-2.75bpw (`kv8`, `--qwen-gdn 16`, `--ctx-size 250000`, 4 concurrent slots; note current Cooler loads
use the static ledger in `src/billing/static_bill.zig` with load-fixed `static_prefill_chunk`):

- **Cold prefill is nearly flat with context**: 315.5 tok/s at 4k, 304.0 at 17k, 270.1 at 34k (-14% over 8.5× context).
- **Per-token decode is flat with context**: ~22.8 ms/tok at 16–32k vs 24.6 ms/tok at 128–256k (~33.3 tok/s solo).
- **Reported `prompt_per_second` drops at 150k+ because of restore + admission wait** (which divide only new tokens by
  total `prompt_ms`): quiet SSD restore took 0.74–0.90 s at 159k (2.4–4.6 s under contention on the inference thread),
  and two concurrent 155k requests (~5.5 GB each: 1.9 GB KV, 1.52 GB Cooler chunk envelope, 0.90 GB checkpoints, 0.50 GB
  dequant, 0.41 GB linear state, 0.26 GB MTP KV) serialized inside ~11 GB headroom on 64 GB.
- **Effective levers on 64 GB**: `--ssm-checkpoint-max 4` (cuts 898 → 224 MB retained checkpoints with zero impact on
  SSD restore points), `--max-tokens 8192` (reclaims ~0.3 GB KV reservation per slot), `--prefill-decode-share 0.5`
  (halves decoder stalls behind another request's prefill), and keeping active sessions under ~110k tokens.
