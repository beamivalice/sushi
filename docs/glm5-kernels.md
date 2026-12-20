# Engine: GLM-5.3 native kernels

Native `glm5_next` forward kernels across prefill, decode, and DFlash2 verification on the **legacy MLX** backend (`guest = false`, `src/glm5/arch.zig` has no `cooler` hook; slated for cutoff/migration in Sushi 2.0). Every native path is always on for eligible shapes; anything else falls back to staged MLX. Architecture & bills: [glm5-arch](glm5-arch.md); routed experts: [glm5-clamped-experts](glm5-clamped-experts.md#glm).

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [engine-kernels](engine-kernels.md), [engine-mlx-gotchas](engine-mlx-gotchas.md).

## Code map (`src/glm5/`)

| File | Role |
|---|---|
| `glm5_forward.zig` | `Model`/`Request`, layer loop, routing, async2 prefill & async4 decode schedules, captures |
| `glm5_model.zig` / `glm5_next.zig` | KDA layer, dense MLP, bound `Linear` (`int8NaxEnabled`, `fp8Int8NaxEnabled`), HC collapse/expand |
| `glm5_attention.zig` / `glm5_latent.zig` | IndexPool state, absorbed latent attention, `SUSHI_LATENT` BF16/kv8/kv6 dequant helper |
| `glm5_attention_nax_packed.zig` / `glm5_indexpool_nax.zig` | Head-packed sparse prefill attention (B16/B32); NAX prefill index scores |
| `glm5_attention_decode_batch.zig` / `glm5_attention_overlay.zig` | Native B1/B3/B4 decode & verify attention; branch-local verify latent overlays |
| `glm5_mla_prefill_batch.zig` / `glm5_mla_verify_batch.zig` | Head-batched MLA prefill projections; 2..8-row query/value verification |
| `glm5_kda_{prework,value_rows,fused,project,prefill_cluster}.zig` | KDA prework, R4 recurrence, 1-token body + fused projections, FA/GA/beta cluster |
| `glm5_a6_dense_once.zig` / `glm5_decode.zig` / `glm5_router.zig` / `glm5_activation.zig` | T2048 A6 expansion; copy-free QKV; FP32 router; BF16 sigmoid-table activation |
| `glm5_hc_prefill.zig` / `glm5_hc_collapse_simd32.zig` / `glm5_hc_expand_norm.zig` | RMS-fused HC prefill projection; 1..8-row SIMD32 collapse; fused expand+norm carry |
| `glm5_dflash*.zig` | DFlash2 adapter, tree, layerwise verifier, KDA tape, FFN, row streaming (`2..8`), reserve, cache |
| `glm5_stream.zig` / `glm5_vision.zig` | BF16 expert streaming (teacher); native vision tower & processor |

## Contracts

- **Exactness:** "exact" means bit-identical output and state to the staged chain (or serial row for verify) on real checkpoint captures, proven by engagement counters.
- **Four numerics-changing paths** (BF16 operands, FP32 accumulators, NAX reduction order): head-batched MLA prefill projections, NAX prefill index scores, packed prefill attention, and B1/B3 decode attention. Accepted via drift checks (MLA projections 4K/64 mean KL `0.0116`; prefill trio 16K/32 mean KL `0.0040`). Drift screen: two frozen 16,384-ID prompts (code, prose), 24 late-prefix + 192 forced rows; per-prompt mean KL `<= 0.01`, max KL `<= 0.15`, top-1 `>= 95%`, mean NLL delta `<= 0.02`, zero new nonfinites.
- **State safety:** append swaps request state handles only after graph construction; lazy eval failure marks the request failed until reset. Scalar fallback attention runs FP32 online softmax (index plane `<= 2 MiB`, partials `<= 8 MiB`, zero full score tensor).
- **kv8 / kv6 latent:** append quantizes once (MLX affine g64). All native readers dequantize via `SUSHI_LATENT` (bit-exact to MLX); verify tails round-trip quantize-dequantize so verify equals serial decode.
- **Bound `Linear` (`glm5_model.Linear.of`):** binds storage `kind` (`fp8`, `affine`, `affine_a6`, `dense_bf16`, `dense`) and `bits` once at load (cutting per-call `mlx.query_count` from 22 -> 0 on affine, 22 -> 2 on `affine_a6`). `Hc.of` binds `rms_mix` once.
- **INT8 NAX prefill (`glm5_model.int8NaxEnabled`, `fp8Int8NaxEnabled`):** on NAX serving runs (never teacher/reference), affine g128 and FP8 block-128 prefill projections route through zero-copy INT8 NAX with Wave-3 producer -> `int8` fusion (clamped SwiGLU -> `int8`, KDA norm-gate -> `int8`, RMSNorm -> `int8`).
- **Model gate:** component wins count only when loaded-model ABBA gains exceed control drift `|A_last - A_first| / mean(A)`.

## Prefill (chunk 2048, two layers pending)

- **Chunk width:** auto chunk caps at `2048` (`glm5_forward.prefill_chunk`) for numerics; identity comparisons require matching chunk widths. Every layer queues asynchronously while waiting on the layer `interval - 1` back.
- **Cold MLA (`<= 2051` tokens, `> 8` rows, BF16):** expands latent through per-head K/V banks into native causal SDPA D256 (`force_fused`).
- **Absorbed MLA projections (`T = 128..2048`):** head-batched `[64, T, D]` native affine NAX QMM on A6 g128 (or BF16 batched GEMM for teacher; query `13.69 -> 1.69 ms`, value `19.45 -> 1.64 ms`).
- **IndexPool scoring & selection:**
  - Tree scorer (decode, verify, outside NAX window): 1 lane/head with `simd_sum` XOR-butterfly order, bit-exact (`16×32K` pools `4.4 -> 0.93 ms`; decode 32K `0.42 -> 0.20 ms`).
  - NAX window (`9–16` rows, `3584–8192` pools): tiled Q × pooled-key with scalar epilogue; tiles stay lazy until packed tile settles (avoiding `95 vs 21 ms` host stalls).
  - Radix-16 selection ranks top-512 pools in one dispatch/row (stable order matching ArgPartition); 32-row tiles score, rank, and expand in one pass.
- **Packed sparse attention:** gathers 512 pools + raw tail (`2051` rows) per query into one BF16 K/V bank for native SDPA (scale `1/16`); B32 handles 32-row tiles with 2 graphs in flight (settle-one-behind). Invalid/future slots are zeroed before load.
- **KDA & HC:** at `T = 2048`, FA/GA/beta run as one prepared BF16 `[320, 4096]` NAX GEMM (`85 MiB` resident); when `int8NaxEnabled()` is off, A6 QKV/O and MLA `q_a`/`q_b`/`kv_a`/`wq_b` expand to BF16 once (`glm5_a6_dense_once`, [glm5-perf](glm5-perf.md#glm-a6-trunk-dense)). KDA prework fuses conv4, BF16 SiLU, Q/K L2, FP32 decay, and beta (`-74%`, reading Q/K/V in place from 128 rows; conv tail copies raw BF16 bits via integer views to preserve `-0.0`/subnormals). Recurrence processes 4 value rows/simdgroup (`R4`, `-34%` at T2048) with fused RMS+sigmoid output epilogue. HC fuses widening + RMS + 24-output mix for 2 rows/threadgroup from 128 rows (`-51%`).

## Decode (one evaluation per token, submitted every four layers)

- **KDA:** `glm5_kda_project.zig` fuses copy-free A5/A6/A8 QKV + dense BF16 `f_a`/`g_a`/`beta` into `[q|k|v|beta]` directly; fused 1-token body runs conv4, SiLU, L2, decay, delta recurrence, gated output norm, and in-kernel dense BF16 `f_b`/`g_b` (`K = 128`, exact MLX GEMV order; unary ops probed at startup).
- **Shared expert fold (`#shared-fold`):**
  - <a id="shared-fold"></a>`exl3/fold_clamped.zig` (`glm5_shared.folded`) appends shared A5/A6/A8 g128 gate/up and down threadgroups onto the routed pair and down launches via `fuse.zig`, cutting layer dispatches from `7 -> 5` (serial) and `9 -> 5` (`2..8` verify/batched rows; routed threadgroups must lead — shared-first loses up to 8%). Bit-exact to separate chain; saves `10 / 58 / 46 / 44 / 31 / 17 µs/layer` at `1 / 2 / 3 / 4 / 6 / 8` rows (`sushi-ubench run shared.shared_expert_fold --rungs model=glm5`). Declines streaming, covariance tap, `9..16` rows, mixed gate/up bit-widths, or dense/FP8 shared experts.
- **Router & activation:** FP32 GEMV + sigmoid/bias + stable top-8 (2 dispatches); dense/shared activation uses a 128 KiB exhaustive BF16 sigmoid table.
- **MLA decode attention:** B1/B3/B4 gather (`[B, 2051, 512]`) + block-masked FP32 GEMMs + precise softmax on every GPU (block-masked GEMM never takes TF32 on NAX, keeping `<= 1` BF16 ulp vs FP64 oracle and identical B3/B4 to B1; replaced lossy fused D512 NAX SDPA). Serial 1-row (`runRow`) combines gather, query scaling, and pool expansion into fewer dispatches (`32 MiB`/pending layer).
- **HC collapse & carry:** `1..8`-row SIMD32 collapse runs Sinkhorn in one subgroup (`-6.1%` serial, `-4.7%` T2, `-3.3%` T4, bit-exact); serial decode carries the expansion's FP32 normalized output directly into the next collapse (`serialHcEligible`).

## DFlash2 verification

- **Bit-exact across `2..8` rows ([glm5-perf](glm5-perf.md#glm-eight-row-verify)):**
  - `glm5_dflash_rows.zig` streams `2..8` rows through one A5/A6 g128 weight read in exact `qmv_fast` order (A8 and `9..16` rows use 4-row affine row tiles; [A5 verify](glm5-perf.md#glm-a5-verify)).
  - HC collapse and fused expand+norm cover `1..8` rows; `coop_rows2` lane experts run 2 output tiles/threadgroup at every slot count (3-member reuse at 3 rows / 24 slots, [output tiles](glm5-perf.md#glm-three-output-tiles)); dense KDA column batch and MLA absorbed query/value banks cover `2..8` rows ([value/norm](glm5-perf.md#glm-three-value-norm), [prepared inputs](glm5-perf.md#glm-three-prepared-input), [verify final](glm5-perf.md#glm-verify-final)).
  - `decodeSelectedRows` batches sparse selection for tree rows sharing pool and tail counts.
- **KDA & MLA tree state:** KDA holds parent-indexed prework and replays only the accepted path (caching the first-child leaf: `4 MiB`/layer, `-25%`, 59% hit rate at 8K). MLA uses branch-local `State.pool_tail` overlays (`<= 8` nodes) so verify never copies the reserved pooled buffer (live branch scratch capped at `256 MiB`). Commit drains the stream and hands off latent/pooled buffers for in-place append; failure after hand-over marks the request failed.
- **Grouped forward (`verifyGroups`):** runs multiple requests' trees (`<= 16` rows) in one layer loop, bit-exact to solo verify.
- **Assistant optimizations ([round levers](glm5-perf.md#glm-round-levers), [draft tuning](glm5-perf.md#glm-draft-ten-percent)):** crops context to `2047` rows (`50 MiB` cap), trims final-layer readout to usable tree depth, pipelines layers 0..3, fuses 2-tap BF16 convs, fuses A4 g64 gate/up/SiLU (8 & 3 rows) and 8-row FFN weight reuse on M5, shares sliding masks, and uses 2-pass top-16 lattice selection.

<a id="without-nax"></a>
## Without NAX (M1–M4)

- Controlled by `glm5_model.naxArms()` (`verifyQmmNaxAvailable()`, overridden by `SUSHI_FORCE_GPU_FAMILY_FALLBACK=1`).
- **Off NAX:** MLX has no fused D512 SDPA; packed sparse tiles (8 rows, `67 MB`) and decode B1/B3/B4 (each branch through B1 GEMM because MLX's split-K depends on batch size) use the FP32 composite GEMM path (`[glm-attn] FP32 composite ... engaged`, matching scalar accuracy at 2–3× speed, [glm5-perf](glm5-perf.md#glm-nonnax)). NAX index scores (tree scorer used), KDA cluster, A6 dense-once, INT8 NAX, MLA head batches, and T2048 expert grid (simdgroup-matrix body used) turn off, dropping their transient bills.
- Plain SIMD kernels (KDA body/prework/post, FP32 router, decode expert lanes, `coop_rows2`) run on every GPU (1024-thread KDA body uses 24 GPRs on G13/G14; all others `<= 256` threads). Full M1–M4 rehearsal on M5 pairs `SUSHI_FORCE_GPU_FAMILY_FALLBACK=1` with a NAX-less `libmlx`.

<a id="teacher-nax"></a>
## BF16 teacher on NAX

`glm5_model.enterTeacher()` sets `teacher = true` (keeps latent BF16, disables INT8 NAX) and `reference_numerics = !naxArms()`, so NAX GPUs capture teachers with the same serving arms (B1 FP32 composite decode attention on `standard4`; BF16 MLA head batches also supported). `glm5_stream.armsReserve` bills one pending layer of active arms.

## Ruled out

- **Prefill attention/index:** masked full-history NAX D512 (+37%), indexed K/V loads (+85%), decode radix top-512 (slower at 256K), overlapping next-tile select with SDPA (erratic), vectorized 8-code kv8 gather (memory-bound ~365 GB/s), ring depth > 2, NAX cap > 8192 pools (code max KL `0.345`), 4-query shared-bank retrieval (code mean KL `0.513`), cold absorbed D512 (+523%), steady 4096-row chunks (code mean KL `0.034`), hi/lo head-batch restoration (several× slower).
- **Prefill KDA/trunk:** staged TG recurrence (+8–65%), R8 value rows (negligible), 128-tok temporal tiles (+12%), joined N=24576 QKV GEMM (+0.7 ms exposed dequant), A6 expansion below T2048 (+3.1% model gate), 8.5 GiB request-lifetime BF16 copies (noise), 4-output HC expand (noise), factored RMS after BF16 NAX (failed drift).
- **Decode & verify:** whole-HC-prep fusion on top of SIMD32 (0 to +2%), joined 3–4 row QKV (noise), 24-coeff A5 hoist (2× slower), per-node packed NAX decode (+23–60%), short-row NAX index (+14%), fused T3 KDA core (noise), retaining all 3 T3 endpoints (`+272 MiB` for noise), head-rebatched 3-row MLA value (`qmv_wide`, not exact), draft head shortlists (2-row readout is only 1.3 ms of 5.3 ms draft), split-buffer assistant SDPA (+27%), N1 (slower than N2), fixed N3/N4 (verify grows faster than accepts; superseded by adaptive 2..8-row policy).
- **Profiling traps:** synchronizing verifier markers halve throughput; `xctrace` Metal System Trace lacks per-kernel intervals on MLX command buffers.
