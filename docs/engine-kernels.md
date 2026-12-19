# Engine: custom Metal kernels

The rules every custom kernel in this engine follows: which decode, MoE, prefill and verify kernels exist and when
each engages, how a kernel is proven correct, and the Metal/NAX pitfalls that cost days. On Sushi Cooler (`dsv41`,
`qwen4` STQ/BF16 without `--drafter`, and `hy4flash`), custom kernels are registered in `src/tensor/metallib_shared.zig`,
`src/tensor/metallib_exl3.zig`, or `src/<arch>/metallib.zig`, resolved by name through `src/metallib_catalog.zig`, and
precompiled at build time into `sushi.metallib`; runtime `mlx_fast_metal_kernel` source compilation applies only to
legacy MLX-side paths (`glm5`, `mimo2`, and `1.x` opt-outs/gaps until MLX removal in Sushi 2.0) and `ubench`. Read
this before adding or changing any Cooler kernel spec, legacy `mlx_fast_metal_kernel` source, or eligibility predicate.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [engine-exl3-experts](engine-exl3-experts.md),
[engine-mlx-gotchas](engine-mlx-gotchas.md), [qwen4-qsa-long-context](qwen4-qsa-long-context.md),
[engine-kv-cache](engine-kv-cache.md), [perf-baselines](perf-baselines.md).

## Decode kernels

- **Keep the router reduction order when splitting work.** Mistral 5 gate logits assign one expert per
  threadgroup and rows `sg` and `sg + 4` to each SIMD group. Splitting K across groups changes FP32
  rounding and can reorder close experts. A singleton tile with K divisible by eight keeps two alternating
  accumulators per lane.

- **Fold a small step into a small kernel, never into a heavy kernel's input staging.** A dependent dispatch costs 3.4
  to 4.4 us, but work folded into the staging of a kernel with many threadgroups runs again in each of them and sits
  on its critical path: about 1.1 us a staging iteration on DeepSeek's `wo_b`, +2.2 us at one row and +12.3 us at
  three for a 4 us finish saved. The expert chain measured the same earlier (a self-preparing pair is 23 us a layer
  slower than a prepare dispatch). Price a folded step at its repeated cost before building it
  ([perf-baselines](perf-baselines.md#decode-fusions)).
- **Look for work a kernel repeats in every threadgroup, and move it to a kernel that does it once.** DeepSeek's FFN
  stage rebuilt the attention's expand in each of its 25 threadgroups (14.5 us at one row, 27.6 at three); written
  once by the small finish before it, the stage is the plain 10 us kernel. That fold alone is half of the stack's gain.
- **Independent work rides a launch that outlasts it, as extra threadgroups.** A new dispatch for it loses (its encode
  is GPU idle), and a carrier shorter than the rider waits for it: the 9 us hc split added 0.9 us to the 7 us
  rotation launch and nothing to the 27 us attention launch.
- **A threadgroup barrier is cheap; count the work behind it.** The router's top-k went from twelve barriers to two for
  about 1 us of its 9.7, inside the noise of a forward: it lands in the stack, it would not have been built alone.
- **Small bytes-equal folds are built as a stack and measured once**, arms alternating every 8 forwards in one load:
  one fold reads 0.2 to 0.5% and drowns in heat, seven read 3.3% and 3.7% the same way three loads running.
- **A kernel of one thread a row of work fills few cores at decode; split each row over lanes that keep its order.**
  The indexer's scores ran a key a thread (4 threadgroups at 1,024 keys, each thread 2,048 products);
  `hy4_index.scores` gives a key 16 lanes, a head each, and its first lane sums the heads in order: the same bytes.
- **A threadgroup is one GPU core's work.** A kernel that reduces a whole row in one group (1024 threads, its limit)
  pays 24 to 33 us for every walk of a 129k-wide row whatever the walk computes (127 ids a thread), and about 2 us a
  barrier: such a kernel is sized by its walks. The sampled draw (`sampler_draw.zig`) went from 70 walks (a bit of
  the key a round: 739 to 1,250 us) to 9 to 16 (five bits a round: 346 to 476 us) to 3 (top value, a count by whole
  nats below it, collect a shortlist of at most 1,024 ids and rank it in the group: 115 to 121 us); the descents stay
  as the route of a row whose shortlist would not fit. Numbers: [perf-baselines](perf-baselines.md#sampled-draw-as-one-kernel-micro-indicator).
- **A uniform made from hash bits with a half step keeps 23 of them.** `(float(h >> 8) + 0.5) * 2^-24` rounds to 1.0
  at the top hash, whose Gumbel is +inf: once in 2^24 ids, so 0.76% of the unfiltered draws of a 129k-wide row were an
  id of any mass. `(float(h >> 9) + 0.5) * 2^-23` is exact, inside (0, 1) (`sampler_draw.zig`).
- **A value that enters `exp(v - max)` is made finite where it is made.** A +inf logit (a repeat penalty near 1e-38,
  which the API accepts, divides a positive one past the float range) made the row's top +inf and its nucleus mass
  NaN: under a nucleus near zero the draw fell to id 0, and the host rule did so under any nucleus. `sushi_draw_val`
  reads +inf as the largest float and NaN as -inf, once, so every exponent and bin after it is finite.
- A custom kernel can be LATENCY-bound rather than op-bound (qwen4 fused hc read; `hcWrite`
  DEFERS into the next read).
- A kernel keyed on `batch*seq == 1` declines every verify row AND batched slot, so the grid carries the rows
  (`HC_FUSED_MAX_ROWS`/`GDN_FUSED_MAX_ROWS` 16).
- GDN decode = three fused dispatches (S 1..9 bit-identity is SAMPLING). At B=1,
  decode (S=1) and capturing verify (S 2..9) run two: `gdn_decode.step` (prework + recurrence, mlx-serve #517)
  then the norm-gate, bit-identical to the chain, ~0.4 ms per forward
  ([perf-baselines](qwen4-perf.md#gdn-decode-recur)). A/B'd in one process on the forward meter.
- Capturing GDN verify (B=1, S=2, separate projections) folds the norm-gate and rollback convolution history
  into the recurrence. A per-width pipeline probe uses independent inputs so a deferred PLE leaf stays lazy;
  an unsupported threadgroup limit falls back to the existing recurrence and epilogue (an M1 declines S 3..8 and
  folds S=2), so the parity test skips a declined width above two. Parity includes every
  captured state. Wider captures keep the existing path after the S=5 regression
  in [the width sweep](qwen4-perf.md#gdn-verify-fold). Same-process A/B on the forward meter.
- A fused kernel that replaces a capture chain carries the chain's per-step STORE rounding:
  `gated_delta_step_seq` carries the state at its stored width to the next token, so serial decode and rollback agree;
  Qwen stores f32 by default, so the rule bites at `--qwen-gdn 16` only, where upstream's verbatim verify kernel (it
  carries f32) differs from verify row 1 on.
- The GDN prework and norm-gate serve bf16 activations only. The recurrence kernels, the prework (`GT`) and
  `gdn_decode` (K1, K1S, fold) take the stored state's width (`StT`) and the gate's (`GT`) as template args, so the f32
  state (the default; `--qwen-gdn 16` stores bf16) runs the fused step too; every gate producer rounds `g` once, at
  `ModelConfig.gdnGateDtype()` (f32 on every Qwen load: the compiled gate closure, `gdnGateChain`, the prework kernel,
  K1/K1S/fold), and the recurrence reads it as f32 whatever it holds. An f32 gate also adds `a + dt_bias` in f32, as the
  HF reference does. Its precise-exp kernels and MLX's exp differ by ulps of `g`, so f32 gate probes allow 1e-6
  relative; the bf16 gate arms stay exact.
- The qwen4 fused HC read groups verify rows (`HC_ROW_GROUP` 8 per D/U dispatch group), so each weight word is read
  once per group. Configs are cached per (row count, inject, pending write): MTP alternates widths every round, and
  the first read, reads after a flush and the mixer differ in the other two. The row count stays a template argument:
  as a scalar input it cost 1-4% per verify forward ([perf-baselines](qwen4-perf.md#hc-row-group)).
- A GEMV that beats MLX's qmv in a chained in-graph ubench can still lose inside the forward: a vectorized affine-8
  reader 10-57% faster in-graph was 2-4% slower per decode forward on an M2 Max
  ([perf-baselines](qwen4-perf.md#m2max-decode)). Judge a decode kernel by the decode meter. The affine-8 verify
  rows kernel takes two output rows per simdgroup: four rows and four simdgroups won an isolated microbench and lost
  in the forward ([perf-baselines](mimo2-perf.md#mimo-verify-2p3)).
- A dependent-kernel cut that REDISTRIBUTES a reduction into every threadgroup loses; a routing-independent chain
  the GPU already OVERLAPS is not a dispatch to fuse. Meter: `SUSHI_DECODE_FWD_UBENCH`.
- A matmul2d decode tile of 16 query rows is latency-bound: its barriers and small matmuls cost more than its
  reads. `sushi_qkv_mpp` runs 4 simdgroups, not 8, and holds packed words in registers one phase ahead.
  Tried with no gain: more splits, 64-key pages, split K/V tiles, vector tile stores, transposed QK, a fused merge.
  Numbers: [perf-baselines](mimo2-perf.md#mimo-attn-kernels).
- Decode on this box is dispatch-gap bound: ~860 kernels per Flash-Next token, kernel time ~9.8 of ~18 ms, ~7 us
  per boundary. `MLX_MAX_OPS_PER_BUFFER` and `MLX_METAL_FAST_SYNCH` gave nothing; decode wins come from fewer,
  denser kernels ([perf-baselines](qwen4-perf.md#exl3)).
- **Two kernels in one launch** (`exl3/fuse.zig`): part A's threadgroups, then part B's, each running its own statements on
  its own inputs, outputs, template ints and (renamed) codec helpers, so every output has the bytes of its kernel run alone.
  DeepSeek's shared expert rides the routed decode chain this way, 5 launches a layer fewer
  ([engine-exl3-experts](engine-exl3-experts.md#dsv41-shared-fused)). Idea from turboexl3's shared expert in its decode
  launches (MIT); no code is ported. A chained ubench shows the saving only if the two chains do not already overlap there.
- At one decode row the shared-expert gate's dot runs on the router kernel's idle simdgroups in MLX's own
  `dot_product` order (bit-equal to the matmul; declines at 32 or fewer experts, K % 8 != 0 or K > 16384).
- A split-K grid too small to fill the GPU (QSA at one decode row: 32 threadgroups) waits on its tile loads. Extra
  simdgroups that only stage tiles cut it 40% with the output unchanged. They lose at verify widths, so the count is
  per grid size ([qwen4-perf](qwen4-perf.md#serial-decode-loaders)). Because M1/M2 grant `sushi_attn_qsa256_qsplit`
  (BK 16) 384 threads a group while 16 simdgroups ask 512, `attn_kernels.grantedNsgt` probes and halves loader
  simdgroups down to what the GPU grants (`qwen4_qsa_attn.settleQsaAttnWidth` settles it before `qwen4_plan.record`).
- The decode meter splits eval into `mlx_async_eval` wall time and thread CPU. Wall far above CPU means the encoder is
  blocked on in-flight buffers. Host work still counts: the GPU starts each buffer when the host has encoded it, and
  cutting 2 ms of host CPU from a 17 ms forward made it 1.5 ms faster ([qwen4-perf](qwen4-perf.md#host-cpu)).
- **A chain of small ops becomes one kernel that repeats each op's arithmetic in order**, so its bytes are the chain's
  (Hy4's rope: MLX's `rope.metal` pair math over a strided view, the passthrough copied, the output at the dtype the
  next cast wanted; its norm: `rms_single_row` with the BF16 weight widened in the register and an add folded in). Its unit cell compares it against the chain behind the seam and pins its one dispatch.
- The meter's `process CPU` is every thread of the process per forward: the inference thread and Metal's submit and
  completion queues. It is the number to judge a host-side change by; `command buffers/forward` is what the queues'
  share follows.

## Trunk linears

- `src/linear.zig` holds `Linear`, the kind a trunk weight is stored in, decided once when the weight is bound:
  `dense` (bf16 `[in, out]`), `affine` (w, scales, biases, and the bits, group size and mode), `fp8_block` (u8 codes and
  f32 tile scales) or `trellis` (the bank, its decode and its `Geo`). A projection is `Trunk.qmatmul(x, &lin)`: one tag
  switch, no dtype query on the weight and no hash probe.
- `layer_weights.bindLayer` binds a layer's `Linear` fields from their `_w`, `_s`, `_b` arrays at the end of
  `initMoeLayers`, after the arrays are transposed, scaled and stacked; a trunk's head is bound in `initTrunk`. The
  arrays stay beside it for the kernels that read them (stacks, fused decode, verify rows). A `Linear` borrows its
  arrays and never frees them. A test that builds a weight struct by hand, or edits an array of a bound one, calls
  `bindLinears` again; an unbound projection fails with `LinearUnbound`.
- An affine bank's bits, group size and mode are solved by its first projection from the activation's inner dimension
  (a tensor whose group differs from the model's needs it) and kept in a cell the `Linear` points at, so every copy of
  it shares them. The cache keyed on the scales pointer (`quantParamsHinted`) stays for the embedding gather, the
  routed experts and the fused hyper-connection kernels (`qwen4_hc.zig`), which read the arrays, not a `Linear`.
- A projection holds `*const Linear` (and `*const Trunk`), which the compiler may assume is never written: state a
  first use fills or a readout retires lives behind a pointer the owner holds (the affine cell, a `Geo`, the trunk's
  `TrunkCells`: params cache, scalar constants, shortlist state), never a `@constCast` write and never a module global
  for per-model state (several trunks are alive at once). A hand-built test trunk has null cells and resolves every
  call. A weight struct switches by pointer capture (`|*fa|`), as a by-value capture copies a struct of several KB per
  layer.
- A trellis bank's `linear.Geo` (`sushi_exl3.linear.Geo.get`) holds its shape, rate and, per row count, the launch
  geometry and the pinned kernel configs of the multi-row arm for bf16 inputs. Banks of one shape share one, and a
  `Linear` holds a pointer (about 100 bytes). `trunk.matmulGeo` and `linear.linearSharedGeo` launch from it and read
  only `x`'s shape and dtype. A call it does not hold (rows past the multi-row arm, another dtype, a `force_arm` seam,
  a NAX launch once the NAX latch is set) runs the entry point that reads the operands, with the same bytes. Geos and
  pinned configs are never freed: one per distinct shape and launch, bounded by the model's shapes; bind and launch on
  the MLX-owning thread.
- The joined verify and decode-row kernels serve affine banks only; a group of projections (q/k/v, qkv/z/a/b) looks at
  its kinds once before it joins its inputs.
- `mlx.query_count` counts shape, size and dtype queries (each an FFI call) in test builds only, leaving out the kernel-key
  tracking of `mlx_kernel_keys.zig`. `linear.zig`'s count test pins the queries of a one-row bf16 projection per kind
  (4-bit affine tensors, 256 wide). Before is the pre-binding `qmatmul` at 36184601, after the binding at 1d20b3f3:

  | kind | before (36184601) | after (1d20b3f3) |
  |---|---|---|
  | trellis bank | 21 | 3 |
  | stacked trellis pair | 16 | 3 |
  | affine 4-bit | 12 | 8 |
  | dense | 15 | 11 |
  | FP8 block | 12 | 11 |

  The trellis bank's before is the 19 queries of the shape-reading `trunk.matmul` plus the two dtype queries of the
  old `qmatmul`; the test measures the 19 and the pair's 16 (`sharedProject` without a geo) on every run. The dense and
  FP8 "before" are the after-count plus the removed dtype and `lastDim` calls. A trellis bank's 3 are its activation's
  shape and dtype. The rest of a dense, affine or FP8 projection is the queries of `qmatmulBits` and the FP8 launch,
  which the binding leaves.

### FAST8 and FAST6-G1 dense projections

`fast8_dense.zig` and `fast6_dense.zig` register their kernel specs in the shared catalog.
FAST8 uses signed int8 rows with FP16 scales per 64 or 128 columns. `linearF32Out` writes
FP32 logits directly from GEMV or NAX. For 128-column groups, `gatherDequantRows` takes
one-dimensional uint32 IDs and returns BF16 embeddings in ID order. Each SIMD group
rescales and inverts one H128 block. Out-of-range IDs produce zero rows.

FAST6-G1 uses packed int32 rows and one FP32 scale per output channel. The row stride
includes padded block metadata, so use `inDimFor` with the scales to recover the input
width. `fast6_g1_tables.zig` holds the shared decode tables. GEMV uses split K for
outputs up to 1024 channels. The NAX path uses register tiles through 64 rows and
threadgroup tiles above that. The GEMV row count and NAX tile size specialize static
array bounds and thread assignments. For BF16 inputs at 2–8 rows, NAX uses native
8×8 SIMD groups when K is at least 768 and N exceeds 1024 and is divisible by eight.

At 512 or more rows on non-NAX devices, the FP16 GEMM path dequantizes up to
128 MiB of weights at a time. Larger projections split N at 64-channel boundaries.
Cooler writes each tile directly into the full output and warms both FP16 and BF16
inputs for BF16 output. Legacy MLX slices the last axis of either scale shape
(`[N]` or `[1, N]`) and concatenates tile outputs when they fit the 128 MiB limit.

Mistral 5 fuses H128 rotation and INT8 row quantization into the residual read or
MLP activation only on NAX above eight rows. The activation kernel covers widths
through 16,896. Flash's 24,576-wide activation uses standalone quantization on
NAX. Non-NAX devices use W6A16 for FAST6-G1 projections.

Mistral 5 PAIR1 uses SIMD decode for one token on every device and through 24
tokens on non-NAX devices. W2 splits into four FP32 planes for bank widths
of at least 4096 with up to 80 routed rows, otherwise two for widths of at
least 256 with up to 160 rows. Multi-token NAX uses one SIMD group through
512 routed rows and two W2 planes there for widths of at least 256. Each
plane scatters to original route order before finish sums the planes and
applies H128. Scratch sizing checks short tails at each split boundary.

## Batched Qwen4 decode overlap

- Qwen4 batched S=1 forwards submit the live residual and pending MLP output every fourth layer. An explicit
  `SUSHI_DECODE_ASYNC_LADDER` setting overrides the stride; serial decode remains off when it is unset.
- A deferred host PLE leaf is filled before early evaluation only when its token IDs are already available;
  otherwise that forward skips the ladder and retains its normal terminal evaluation.
- The `[qwen4] batched decode ladder engaged` line distinguishes the batched path from a serial opt-in ladder.
  Model-free parity tests cover eager/lazy IDs, N=2 logits, per-slot PLE history and an unfilled-leaf negative control.

## MoE kernels (affine)

- Fused gate+up made `gatherQmv` the decode default (eligibility = the kernel's OWN conditions,
  `useGatherQmvDecode`, never a model_type list).
- Down+reduce is ONE dispatch splitting each row over 8 lanes with packs hoisted (bar = fp32-truth RMS no worse than
  the composed chain). A 16-lane variant with f32 scores passes the bar but is slower at every width on MiMo; parked.
- 3-bit is a BYTE TRIPLE (`sushi_qpack`). MoE PREFILL uses `_gather_sort`.
- The grouped-expert NAX tile at verify widths is a measured LOSS (parked upstream).
- **Dense BF16 MoE (`src/expert_bf16_kernels.zig`, `src/trunk_moe.zig`, `src/moe_stream_compute.zig`):**
  - Resident BF16 decode/verify (`rows = 1..16`, `silu` SwiGLU, zero-copy transposed `[E, in, out]` banks with `strides[1] == 1`) runs `residentMoeFused` via `moeDecodeResidentBf16` (`self.expert_bf16_kernels`, `switch_*_s.ctx == null`):
    - `rows * topk < 40` (`rows = 1..4` at `K=8`, `rows = 1..3` at `K=10`): 2-dispatch direct path (`sushi_expert_bf16_res_gateup_swiglu` + `sushi_expert_bf16_down_reduce_reg`, 32-lane `vec<bfloat, 4>` coalesced loads with scalar FP32 accumulators; `SSG` splits top-k experts across simdgroups at `rows <= 2` and runs zero-barrier `SSG = 1` at `rows >= 3`).
    - `rows * topk >= 40` (`rows = 5..16` at `K=8`, `rows = 4..16` at `K=10`): 4-dispatch GPU worklist path (`sushi_expert_bf16_route_pack` sorts `M <= 512` `(expert, slot)` pairs into max-4-token uniform chunks -> `sushi_expert_bf16_res_gateup_grouped` -> `sushi_expert_bf16_res_down_grouped` -> `sushi_expert_bf16_weighted_sum`) to share loaded expert weights across duplicate expert hits without per-TG straggler loops.
  - Streamed BF16 (`src/moe_stream_compute.zig`): `DOWN_KERNEL_MIN_ROWS = 1` engages `downReduceStreamed` (`sushi_expert_bf16_down_reduce_reg` on contiguous `[U, H, I]` slabs with native `.bfloat16`/`.float32` weights, removing the `mlx_astype` dispatch and `rows = 1` `gather_mm` fallback; host-validated slots compile with `EXPERTS = 0` so normal `layer.slabs[1]` and overflow `union_slabs[1]` share one Cooler PSO).
  - All BF16 MoE kernels are precompiled in `src/tensor/metallib_shared.zig` using `fc_int` function constants (0 late Cooler pipelines across NAX and non-NAX).
- EXL3 expert kernels: [engine-exl3-experts](engine-exl3-experts.md).

## Prefill kernels

- `sushi_attn_pd` at (qk,v) 256/256 and 192/128 — the widths MLX's steel kernel lacks (band always fused; q_len < 16
  declined); a width `prefillHeadDimFused` lists owes a dispatch at EVERY prefill site scoring at it.
- On NAX the 192/128 widths (MiMo global + sliding layers) run `sushi_attn_pd_nax` (`src/kernels/attn_pd_nax.metal`):
  16 query rows per simdgroup, 16x32x16 matmul2d, K/V fragments read from device.
  - Causal: the four simdgroups walk the threadgroup's key range in lockstep, with MLX's barriers, so each K/V block
    serves all four while it is in cache.
  - Band: each simdgroup walks its own rows' band, with no barriers.
  - Loads past the last row clamp to it, so the loads carry no branches.
  - Same inputs, fp32 carries and slices as the SIMD kernel. A 4x dispatch budget (`ATTN_PD_NAX_DISPATCH_BUDGET`,
    ~20 ms per dispatch at qL 4096) cuts the carries 4x.
  - A chunked chain is bit-identical to one dispatch on either arm.
  - Gate `attnPdNaxServes`: NAX + macOS 26.3 + a one-tile probe of both instantiations (causal, band + sinks)
    against an f32 reference; a failed probe declines to the SIMD kernel by name.
- At 128k keys its time is ~69% matmul issue, ~18% load instructions (Q reloaded each key block, K/V fragments per
  simdgroup) and ~12% softmax; K/V memory traffic is ~1% (kernel ablations,
  [perf-baselines](mimo2-perf.md#mimo-longctx-prefill-attn)).
- Each fragment row is ONE 8-byte vector load (`SushiNax::load2`); element-wise reads cost ~5% of the kernel
  ([perf-baselines](mimo2-perf.md#mimo-longctx-prefill-attn) has the ruled-out load layouts).
- Contract: every q/k/v row the engine hands it starts 8-byte aligned (views slice only the token axis). A misaligned
  row reads correctly on M5 (unit test), but a misaligned vector load is undefined in MSL.
- Its PV feeds P as ONE f16 term (P is in [0, 1]; f16 keeps 11 bits): 16x512 KLD -0.19%, inside the rounding-flip
  floor ([quality-kld](quality-kld.md#the-standard-reading)). Parity bar: per element vs fp64 no
  worse than the SIMD kernel beyond a store rounding flip plus 2^-11 of max|V|. A float P operand into the relaxed
  matmul is truncated (~1e-3).
- Its ceiling is the matrix units' issue rate for 16x32x16 ops (~55 TFLOPS issued on the M5 Max, the rate MLX's hd-128
  NAX sdpa also reaches), so a P that costs a second PV pass costs ~20% of the kernel. The f16 P pays only
  together with the lockstep walk and the branch-free loads ([perf-baselines](mimo2-perf.md#mimo-attn-kernels)).
- The SIMD kernel stages K^T with consecutive lanes on consecutive KEY rows: lanes spread over head-dim chunks
  stride 8*LDK halves, one bank. Bit-identical output.
- hd 256 stays off the NAX attn_pd arm: the same kernel at 256/256 (O in 128 registers per lane) ran 3.2x slower
  than MLX's stock NAX sdpa (2048x16384: 150.9 vs 45.9 ms), which already serves hd-256 causal prefill.
- On NAX the stock sdpa is the hd-256 kernel (`naxSdpaPreferred`).
- MLX sdpa has a WIDTH WALL at hd 256 (dense causal q 6..9 ride `splitCausalSdpa`); `use_fallback` has NO fused arm
  for an hd-256 ARRAY mask (`splitMaskedSdpa256`).
- MiMo's FP8 trunk at 9-128 rows (`fp8_block` tile, serving forwards only, NAX only): 8 simdgroups split K over
  32 stored rows; each step a simdgroup writes the dequant route's own `bf16(code x block scale)` into a 16x32
  threadgroup tile and runs 16x32x16 matmul2d against up to 8 sixteen-row tiles of x (wider inputs split rows over
  grid z). Same operands as the dequant route, f32 sums in another order: KLD-gated, never byte-identical
  ([quality-kld](mimo2-kld.md#mimo)). Past ~128 rows it is issue-bound (~22 TFLOPS against MLX GEMM's 58) and
  the dequant + MLX GEMM route serves. `kld capture` keeps that route at every width (`fp8_block.reference_route`),
  so teacher fixtures reproduce; GLM's raw-FP8 trunk keeps `fp8_block.linear`.
  [perf-baselines](mimo2-perf.md#mimo-fp8-tile) has the audit.
- Zero-copy `int8 x int8` NAX prefill (`src/fp8_int8_nax.zig`, NAX GPUs only, precompiled in `sushi.metallib` for Cooler
  and warmed via `warmMlxKernels` on legacy MLX): replaces BF16 weight materialization + GEMM on `fp8_block` (128x128
  block-scaled E4M3 dense, split-QKV, and routed gather) and stock `mlx_quantized_matmul` on `mxfp8` (32x1 E8M0 E4M3
  dense and batched projections), quantizing activations once into `int8` (`GS=128` for `fp8_block`, `GS=32` for `mxfp8`)
  and decoding weights on the fly into threadgroup memory (`BK=128, BKP=144` double-buffered, `WM=BM/16, WN=1` full-width
  `16x64x32` NAX `matmul2d`, `BM=64` 128t for `M < 128` and `BM=128` 256t for `M >= 128`).
  - Weight decode uses the exact exponent-cancelled `half2` identity `as_type<half>(ushort(b & 0x7fu) << 7) == |E4M3(b)| / 256.0`
    with a 128-entry `half` inverse-amax LUT (`SUSHI_FP8_INV_H_LUT`) and a uniform FP32 fallback for ultra-tiny blocks
    (`mcode < 0x30`, where `127 / amax_raw` would overflow FP16), direct `tensor<device int8_t>` `tA`, and
    `#pragma clang loop unroll(disable)` on the inner `mxfp8` loop to avoid Clang's register-occupancy cliff.
  - Default routing bounds (measured on `shared.fp8_int8_prefill`): `fp8_block` dense `M >= 129` (uncapped above),
    `fp8_block` gather `avg_rows >= 8`, `mxfp8` dense `M >= 64` with `K >= 1024` (uncapped above), `mxfp8` batched
    `M >= 512` with `K >= 1024`, and `mxfp8` gather disabled by default (`mlx_gather_qmm` stays faster). Bypassed under
    `fp8_block.reference_route`, `glm5_model.reference_numerics`, `glm5_model.teacher`, and `dsv41_model.exact_matmul`.
    Eliminates per-layer BF16 dequant transient buffers in the prefill memory bills (`glm5_bill`, `mimo_bill`).
- Wave-3 INT8 NAX Producer → `int8` Activation Fusion (`src/affine_int8_nax.zig`, `src/fp8_int8_nax.zig`, `src/linear.zig`,
  `src/trunk_ops.zig`, `src/trunk_moe.zig`, `src/glm5/*`, `src/mimo2/*`, `src/qwen4/*`; precompiled in `sushi.metallib` +
  warmed in `warmMlxKernels`): eliminates live BF16/F16 intermediate activation tensors AND standalone `quantizeRows` passes
  before INT8 NAX GEMMs by fusing activation producers directly into per-group symmetric `int8` + fp32 `(scale[, qsum])`:
  - **Fused `SwiGLU → int8`** (`sushi_affine_swiglu_int8_quant` for `GS in {64, 128}`, `sushi_fp8_swiglu_int8_quant` for
    `GS in {32, 128}`, optional `CLAMP` function constant + scalar `limit` for GLM clamped SwiGLU): feeds dense FFN
    `down_proj` (`trunk_ops.denseMLP`, `glm5_model.DenseMlp`), shared expert `down_proj` (`trunk_moe.moeSharedDown`),
    and sorted MoE `down_proj` (`trunk_moe.moeMLP2WithRouter`, `glm5_stream.fp8RoutedInt8`) via `qmatmulPreQuant` /
    `gatherQmmPreQuant` / `blockQmmPreQuant` / `blockGatherPreQuant` / `mxfp8QmmPreQuant` / `mxfp8GatherPreQuant` +
    `Linear.applyPreQuant`. Eliminates `[M, intermediate]` and `[M * top_k, moe_intermediate]` BF16 buffers.
  - **Fused `RMSNorm → int8` and `Add + RMSNorm → (sum, int8)`** (`sushi_affine_rmsnorm_int8_quant`,
    `sushi_affine_add_rmsnorm_int8_quant`, `sushi_fp8_rmsnorm_int8_quant`, `sushi_fp8_add_rmsnorm_int8_quant`): single-pass
    register-resident for `K <= 4096` (`tg <= 512`, 8 elems/thread) with uniform multi-pass fallback for `K > 4096`. Feeds
    MiMo-2 QKV (`mimoAttnWithPreQuant`, carried across layers via `Add+RMSNorm -> (sum, qa)`), MiMo-2 dense MLP (`denseMLPPreQuant`),
    GLM-5 MLA `qa_norm -> (qb, iq)`, GLM-5 dense FFN `norm_ffn -> (gate, up)`, GLM-5 `headLogits`, and Qwen4 MTP
    `pre_norm_emb -> fc_emb` when all consumers are guaranteed to take INT8 NAX (`Linear.sharedPreQuantPlan`).
  - **Fused GLM-5 KDA norm-gate → `int8`** (`sushi_glm_kda_post_int8` in `src/glm5/glm5_kda_fused.zig`): maps each 128-dim
    KDA head (1 simdgroup of 32 lanes × 4 elems) directly onto one `GS=128` quantization group with zero extra barriers,
    matching `post + quantizeRows` bit-for-bit and eliminating the `[1, T, 64, 128]` BF16 `gated` buffer before KDA `o_proj`.
  - **Fused Qwen4 prefill producer → `int8`** (`src/qwen4/metallib.zig`, all precompiled with `fc_int` specialization for
    0 late Cooler pipelines, envelope-keyed via `int8_nax_flags` in `src/qwen4/qwen4_plan.zig`):
    - `sushi_gdn_normgate_int8` (`src/qwen4/qwen4_gdn.zig`): 1 simdgroup (32 lanes × 4 elems) per 128-dim GDN value head,
      fusing `rms_norm(y) * gate(z)` (`swish` or `sigmoid`) directly into `(xq, xs)` for `la.out` (`GS in {32, 64, 128}`),
      freeing `y_bthd` and `z_proj` before `la.out.applyPreQuant`.
    - `sushi_qwen4_attn_gate_int8` (`src/qwen4/qwen4_attn_kernels.zig`): fuses `[B, H, S, D]` transpose and optional sigmoid
      output gate (`GATED=2` directly from packed `[B, S, H, 2*D]` `q_gate_r`, avoiding strided split/transpose copies) into
      `(xq, xs)` for `fa.o`, freeing `attn_out`/`gate`/`q_gate_r` before `fa.o.applyPreQuant`.
    - `sushi_qwen4_hc_mix_int8` (`src/qwen4/qwen4_hc.zig`): fuses hyper-connection stream mix directly into `(xq, xs)` before
      GDN (`qkv`/`z`/`ab`), FullAttn (`q`/`k`/`v` + QSA `idx_qk`), dense MLP (`gate`/`up` -> `swigluDownPreQuant`), and final
      mixer → `lm_head` whenever every consumer shares a `PreQuantPlan`, releasing `qa` before recurrence/QSA/SDPA; PLE
      `key`/`value` also share prefill INT8 quantization via `qmatmulShared`.
  - Preserves exact `tiny_grp` negative-scale subnormal handling, NaN/±Inf semantics, and strict fallback gates
    (`reference_route`, `reference_numerics`, `teacher`, `linear_tap`, `qwen4_trace`, `imatrix`, non-NAX, decode widths).
    Peak prefill memory reductions are wired into `glm5_bill` (`glm5ProducerFusionSavedBytes` netting routed `qa_act` +
    shared FP8 scratch), `mimo_bill` (unfused `o_proj`-only `fp8Scratch`), and `qwen4_bill` (`qwen4ProducerFusionSavedBytes`,
    `transientReserve`, `fp8Scratch`). Benchmarked on `shared.int8_producer_fusion` and `glm5.kda_post_fusion`.
- Qwen4 HC + GDN prefill fusions take the chunk WIDTH as a scalar INPUT.
- GDN prefill (S >= 64) takes one of three recurrences (`GdnRoute`): stock, blocked-seq, or oMLX's software-pipelined
  kernel (mlx-serve #641; 8 lanes per value row, 12-token blocks prefetched, pure Metal SIMD), the route of `qwen4_exp`
  on both NAX and non-NAX GPUs; MiMo and GLM take the blocked kernel. Not bit-identical to it (dot order); prefill
  +3.8% at 32K on NAX ([qwen4-perf](qwen4-perf.md#gdn-pipelined), 9b3369a6, Sushi-4bpw kv8 `--no-mtp`) and -70 to
  -110 ms/4k on non-NAX. GDN decode/verify prework and norm-gate fusions (`gdnPreworkFused`, `gdnNormGateFused`) cover
  all `batch * seq <= 16` widths (`S=1..16`), pure-SIMD `verifySharedHardware()` serves all Apple GPUs off-NAX while
  preserving the dual-die Ultra (`class == .d`) `rows >= 2` guard, and `sushi_qsa_idx_q_norm_rope` fuses QSA indexer Q
  `slice + RMSNorm + transpose + partial RoPE + YaRN mscale` into one pure-SIMD metallib kernel (`HD in {128, 256}`,
  `RD in {32, 64, 128, 256}`, `RD <= HD`) serving both `qwen4_exp` (`idx_hd=128`) and `qwen4_moe` (`idx_hd=256`) on NAX
  and non-NAX.
- Off-NAX QSA fused block scoring (`src/qwen4/qwen4_qsa_select.zig`, `sushi_qsa_score_simd`, precompiled in
  `src/qwen4/metallib.zig` with `.fc_int` params `ARM`, `NHVAL`, `KDIMVAL in {128, 256}`) replaces the 4-dispatch FP32
  `qsaScoreSheetComposed` chain on non-NAX Apple Silicon (M1–M4 / `SUSHI_FORCE_GPU_FAMILY_FALLBACK=1`) while keeping
  `sushi_qsa_score` untouched on NAX: `ARM == 0` (`S = 1..15` decode/verify) uses 4 simdgroups (1 SG/block, single
  coalesced `uint2`/`uint4` BF16 `POOL` load into FP32 regs, 0 barriers); `ARM == 1` (`S >= 16` prefill) uses 8
  simdgroups (`4×2` over `32×64`, 9.0 KiB bank-conflict-free transposed BF16 `ktile[64*72]`, bitwise BF16→FP32 unpack
  into `simdgroup_float8x8` FP32 MMA, zero TG epilogue scratch). Because `qsaScoreFusedActiveFor` now returns `true`
  off-NAX after startup probe (`qsaScoreFusedArm` pre-warms all 4 `(ARM, KDIMVAL)` PSOs before Cooler seals), the FP32
  `score_bank` allocation drops to `0 B/tok` (`-192 MiB/slot` @ 128k for `HD=128`, `-384 MiB/slot` for `HD=256`).
- Off-NAX QSA prefill gather (`src/qwen4/qwen4_qsa_gather.zig`, `q_len >= 4`, `gqa in 1..16`, `head_dim == 256`, `32 % ratio == 0`)
  pairs `sushi_qsa_tile_union` (64-thread pivot-partitioned 4-way deduplicated merge of up to 4 queries' sorted block lists
  plus per-query partial causal tails into deterministic `U_max`-bounded `unique_blocks`, 4-bit `row_mask`, and `tile_counts`)
  with `sushi_attn_qsa256_tiled` (dense BF16) and `sushi_attn_qsa256_tiled_packed` (packed KV2/3/4/6/8 TG unpack):
  `4q × gqa` rows per threadgroup (`NSG = ceil(4*gqa/8)`: 0% MMA row padding at `gqa = 8, 12, 16`), 16.9 KiB shared K/V TG tile,
  `vec<T, 2>` Q fragments, 4-way unrolled `dd`-outer QK MMA (`static_assert(KT == 4)` with unbranched `kt_active == 0xFu` fast path),
  and per-`kt` active-query skipping (`kt_active`), leaving the native NAX kernels untouched when `use_nax`.
- Multi-row BF16 router/gate verify (`src/mtp_dense_rows.zig`, `src/mtp_qmv.zig`): `mtp_dense_router_rows` shares each
  weight load across up to 4 activation rows using explicit scalar/`float4` register accumulators (bit-exact to 1-row MLX
  `bm4_bn1` `gemv` for general `16 <= N < 4096`, `N % 16 == 0`, `K >= 128`, `K % 128 == 0`, `K < 16 * N`, covering both
  `qwen4_exp` `2560×512` and `qwen4_moe` `2048×256`), `mtp_dense_gate_rows` generalizes `dot_product` to any `K <= 16384`
  (`K % 8 == 0`), and `mtp_qmv.denseMatmul` leaves `rows == 1` on native `gemv`/`dot_product`.
- Dilated depthwise conv1d (`src/tensor/stock.zig`, `src/tensor/metallib/stock_small_a.metal`): `dilatedDepthwiseConv1d`
  (Qwen4 PLE conv1d) runs `depthwise_conv_1d_{float32,float16,bfloat16}` with an explicit dilation step `strides[3] = stride_t * dilation`
  instead of `implicit_gemm_conv_2d_*`, preserving MLX output bytes while dropping the 3 dead steel conv kernels from `sushi.metallib`.

### DeepSeek-V4.1 fused gather-attention (`dsv41_attn_fused`)

- One threadgroup per (query row, 16 heads); the row's window keys and picked compressed rows load 16 at a time
  straight into each simdgroup's `simdgroup_matrix` fragments (no threadgroup staging, 11,392 B of static threadgroup
  memory), shared by the 16 heads (MQA), and eight simdgroups each own 64 of the 512 channels of both products: a
  tile's key fragments score `K * Q^T` into `sp[NSG * KT * (HB + 4)]`, then serve `P * V`. The softmax is online in f32
  (`exp2`) and seeded with the sink as a zero-valued key.
- P reaches the matrix unit as one f32 operand (`O += P * V` in a single pass); the heads stay within 3e-5 of peak of
  the CPU f32 `attnCore` (`attn_nax_bar`), the GPU `attnCore` 3.5e-4 to 7e-4 (its f32 matmul keeps ~11 bits). The NAX
  arm (`dsv41_attn_nax`) feeds P as a high and a low bf16 part (two MMAs, ~16 bits; a single bf16 P would be 2^-9).
- An f32 operand that is not a bf16 value reaches the unit the same way, scaled first so the low part is a normal
  half (`sushi_hc_mix_nax`: the weights times 1024 as two halves, 6e-7 of peak against the f64 truth where the strict
  ALU sum reads 2.5e-7). A sum of squares of the same rows stays on the ALUs and crosses lanes by `simd_shuffle_xor`.
- A matrix's per-lane (row, column) is `fm = (lane / 4 & 4) + (lane / 2) % 4`, `fn = (lane / 4 & 2) * 2 + (lane % 2) * 2`
  with `thread_elements()`: the online rescale and the output store use it instead of a threadgroup round trip.
- Release shape (64 heads x 512, window 128, 512 picks), best of 16 interleaved on the M5 Max, `sushi-ubench run dsv41.attn_span`:
  span 256 core 13-15 ms, f16 `attnWide` 5.9-6.8 ms, fused 2.7-3.3 ms; span 128
  core 6.3-7.2, wide 2.8-3.2, fused 1.5-1.7; window-only span 256 core 3.6-4.0, wide 2.1, fused 0.7-1.0. Peak bytes beyond
  the inputs a span: core 897 MB, wide 284 MB, fused 16 MB (the output). Four simdgroups were 15% slower than eight.
  The box was shared with other Metal compiles, so the fused arm spread up to 2x between runs; core and wide hold.
- `dsv41_attn_fused_fp4` reads the picked rows straight from the packed FP4 store (codes and scales, by original row id)
  and decodes each lane's pair into its register fragment as `unpackFp4` does, so its heads equal the unpack-and-gather
  path's byte for byte; it replaces the gather on wide bf16 spans. When `L > 16` rows reuse the picked rows at least
  4x, `attnFusedPacked` dequantizes the live rows once (`dsv41_dequant_comp_fp4`, `D` in `{256, 512}`) and runs the
  bf16 kernel instead, on NAX and SIMD GPUs alike. `sushi-ubench run dsv41.picks_span` (c5fec957 + this kernel, quiet box, AC, 7
  rounds): span 256 3.4 ms against 6.1 for gather + fused, span 128 1.8 against 3.1; peak beyond the inputs 16 MB
  against 182 MB. Resident 32K prefill (`--drop-expert 128`, one boot an arm, profiled): 1016.5 to 1078.4 tok/s.
- `dsv41_attn_nax` (`_fp4`, `Model.attn_nax`, on where `attnNaxFits` holds and the load's trial `attnNaxTrial` against the SIMD kernel passes (`arm_trial.run`)) runs both products on NAX `matmul2d`
  fragments (16 keys x 16 heads over 32-channel steps for the scores, the keys the left operand so a lane reads a tile's key fragments
  once and reuses them as the right operand of P x V; 16 heads x 32 channels for P x V, lo then hi P), everything else
  as the fused kernel: the epilogue store maps the 16 x 16 fragment (a lane holds four contiguous columns of rows `r` and `r + 8`, the
  same lane groups for the fp8 amax shuffles). Design after CommunityServe/plugins PR #6 (@STRML, MIT). Error against the CPU f32
  `attnCore` 3.0e-6 to 6.6e-6 of peak; packed rows and the epilogue store are byte-equal to its gather and op chain. `ubench`
  `dsv41.picks_span` arm `packed_nax`: 3.2 to 1.7 ms (span 256), 1.7 to 1.0 (span 128); resident 32K prefill +14.0%.
  With the keys as the scores' left operand (04b1498a against the source tree of this change on a7fd31db, quiet, 7 rounds):
  1.6-1.7 to 1.5-1.6 ms (span 256), 0.9-1.0 to 0.9 (span 128), the same heads byte for byte (64 rows x 64 heads x 512 in f32,
  512 picks with gaps, compared at the landing).
  The trial is the probe-and-decline pattern above: a failed one is recorded by not setting the arm, never re-run per call. A Metal type name (`half`) as a loop variable fails the JIT compile and surfaces only as a failed test.
- `hy4_attn` (Hy4-Flash's wide-span core, `src/hy4flash/hy4_attn.zig`) is that tiling on a 576-wide key row whose first 512
  channels are the values: 8 simdgroups own 64 latent channels (one affine group) and a ninth the 64 rope channels, 16
  heads a threadgroup (a layer's heads padded to a block), a row a threadgroup, 32 keys a tile and two barriers. The query
  is f32 and the keys bf16, so the scores split the query into three bf16 parts (f32's range and 24 bits) and the value
  sum splits P, which sits in [0, 1], into two. A
  split's error is the kernel's error: two bf16 parts (2^-18) sat 4 to 10 times off the f64 truth beyond the op chain's,
  and a model amplified it (a tiny's logits KL 1e-2 to 1e-1 off the chain's); `hy4 attn` holds the heads to the truth,
  not to the chain. **An f16 part never carries an activation**: an f16 low part of the query (times 512) overflows at
  |q| of 32,752, the absorbed query reaches it, and the head silently collapses onto its sink (finite: the softmax
  starts at the sink), which put the real pack's KLD 16.7% over the chain's while every synthetic cell passed. The
  kernel is bound by its matrix-unit passes: P at two parts instead of three is 6.4% less prefill time a chunk. Dequantizing a kv8 key row inside the kernel
  costs more than its dot (a layer's 2,048 picks a row: 35 ms against 17): the store is read to bf16 once a layer
  and chunk (`hy4_latent.rangeBf16`) and picks index into that copy.
  On non-NAX GPUs (`M1`–`M4`), `hy4_attn` dispatches the `simdgroup_float8x8` `V1-half` arm
  (`sushi_hy4_attn_simd_{range,picks}`): `NSG = L/32` (16 SGs = 512 threads at `L = 512`), `DT = 4`, `KT = 16`, rope
  folded into SGs `0..R/8-1` (no idle rope SG during `PV`), padded `sp[NSG * 16 * 17]` (~18.4 KiB TG memory), and
  exact IEEE f32 `simdgroup_float8x8` MMA (4.23 TF/s sliding / 5.00 TF/s sparse-dense on M1 Max, 1.18x over the op
  chain, 20/20 `f64` parity). **Apple M1 (`G13`) barrier caveat**: `metal::simdgroup_barrier` does not fence
  `simdgroup_load` from threadgroup memory on G13; use `threadgroup_barrier(mem_flags::mem_threadgroup)` for shared
  score/P handoffs.
- **M1–M4 EXL3 register/occupancy specialization** (`src/exl3/kernels_source_{f16,fused}.zig`; transformed at build time into
  `FC_NHW` function-constant kernels in `sushi.metallib` by `src/tensor/metallib_exl3_common.zig` and `metallib_exl3_{dense,moe,rg}.zig` via `fcCleanSource`,
  `exl3_lane_fc`, `smat_group_fc`, and `nax_wfrag_fc`):
  - `GEMM_SIMDMAT_SOURCE` specializes the run loop via `SMAT_RUN(MB_R)` (`MB_R = 1..4`) with a hoisted `xrun` base
    pointer and `fn_off`/`r0_last`/`r1_last` offsets instead of an `size_t xo[4][2]` table and fixed `acc[4][4]`,
    lifting PSO `maxThreads` from 512 to 576–640 on M1 Max (`flash_gate_up n36` 13.10 → 9.90 ms, 1.32x; `attn_o`
    8.87 → 8.15 ms, 7.91 TF/s = 97% of dense BF16).
  - Decode funnel kernels (`DOWN_FUSED_SOURCE`, `PAIR_GEMV_SOURCE`, `pairGroupedSource`, `downGroupedBody`,
    `pairPreparedGroupedBody`) halve `acc[...][8]` to `acc[...][4]` (`ai = p & 2u`), keep staged inputs as `half ins`
    with `half4` device loads, replace `const device half *pm[mc]` pointer arrays with `pbase + po[mc]` 32-bit offsets,
    and scalarize `members[j]` (`mj`) + `#pragma clang loop unroll(full)` in `groupEpilogue`, lifting M1 Max PSO
    `maxThreads` on `rg_pair_prepared_g2_pair1_2_2` from 576 to 768 (+50% active TGs/core), `g2_1` from 704 to 1024,
    and `down_g2_2` from 640 to 832 with bit-exact outputs.
  - Dense trunk scalar SIMD (`!nax and !smat`, `src/exl3/policy.zig` `SIMD_SCALAR_TUNED`, `src/exl3/project_rows.zig`,
    `src/tensor/metallib_exl3_dense.zig`): replaces the generic `tgrp=1/2, kph=4` fallback (`32/64` cols/TG, `BT=4/2`)
    with row-invariant `tgrp=4, kph=2` (`128` cols/TG, `256` threads/TG, `BT=1`) across `rows=1..8` on Qwen4-MoE
    (`2048->12288` folded `nsplit=1`, `4096->2048` `nsplit=8`, `2048->9216` `nsplit=4`, `2048->640` `nsplit=16`) and
    Qwen4-exp (`2560->16384/13312/640`, `6144->2560`) trunk shapes, guarded `if (c0 != tk0)` in `ROWS_CHUNK_OPEN`, and
    extended `countedKernelFits` + `sushi.metallib` filters (`+382 KB`, `0` late pipelines) for `tgrp=4, kph=2`. On M1
    Max 32 GB (`Qwen4-35B-A3B-Sushi-STQ-4bpw`, `--ctx-size 4096 --no-mtp --no-vision --temp 0 --max-tokens 128`, 3x
    interleaved vs `3b9c992d8`): decode lifted `51.47 -> 53.37 tok/s` (`+3.69%`, GPU busy `2511 -> 2415 ms`, `-0.75
    ms/tok`; `SUSHI_ENGINE_KERNEL_PROF=all` 4 trunk shapes `4.924 -> 4.133 ms/tok`, `-16.1%`; `--mtp` `49.5 -> 54.4
    tok/s`). NAX (`M5`) paths are untouched.
- `hy4_absorb` wide-span FP32 `simdgroup_float8x8` kernels (`sushi_hy4_absorb_q_sg`, `v_sg`, `v_sg_gated`,
  `v_sg_prepared_into`; `src/hy4flash/hy4_absorb.zig`, landed on `75a20f8b`) replace the composed wide-span
  absorb GEMMs and separate gate + Hadamard-128 `W_o` prepare launches while keeping exact FP32 accumulation (an earlier
  3-part bf16 NAX absorb failed the real-pack 8-category KLD gate on wikitext and was reverted).
  `v_sg_prepared_into` runs a double-buffered `BM=64, BN=128, BK=16, WM=2, WN=4` tile (256 threads, 32 barriers/TG,
  register-prefetched BF16 `kvb` loads, 2x less `kvb` traffic than single-buffered `BM=32`) with a 2-pass `32x128` 8-SG
  parallel Hadamard-128 epilogue written directly into the chunk's `W_o` input buffer; warmed beside
  `hy4_chain.gatedPreparedInto` in `warmSpanTails`, exact to the byte (`hy4_absorb` parity) and 9-digit identical on
  8-category KLD.
- **On M5 Ultra, SLC-resident small attention beats custom direct-BF16/KV8 drafter kernels**: a custom DFly2 attention
  stack (`sushi_hy4_dfly_{scores,sink_softmax,values}`) tested against the served `sharedRows + concat + MLX steel_gemm`
  regressed `draft_ms` (+0.2 to +0.3 ms) and prose acceptance (50.5% to 48.6%) because DFly2's 4.2 MB shared keys fit
  entirely in the M5 Ultra's SLC (~68 us/layer total for attention vs ~2.86 ms for STQ K4/K6 linears and `lm_head`).
  The custom DFly2 attention stack was not landed.
- Both kernels take an `Epilogue` (`attnEpilogueFits`: head width a multiple of 256): the store does what `attnOut` did to the
  heads, in the same order, so the bytes are the op chain's: round to the activation dtype, the tail's inverse rotation
  (`ropeTail`'s math, `meta[4] + row` the position), the fp8 / 32 / ue8m0 round trip over each 32 channels (four lanes of
  a matrix row, `simd_shuffle_xor` 1 and 8), written `[og, L, H * D / og]` for the grouped `wo_a`. A span's heads concatenate
  on axis 1; `m.trace` keeps the unfused chain. Pinned by `dsv41 attention epilogue` (five release span shapes, both row
  sources, QAT on and off, positions to 1M; a rotation by the wrong position must differ).
  `dsv41 attention epilogue: a prefill ...` (`DSV41_EPI_TINY`, `--geometry epilogue`) takes two wide chunks through `attention()` on and off
  `Model.attn_epilogue` and compares every logit row and the captured state bytes. `sushi-ubench run dsv41.attn_epilogue` (a9d1ac0e,
  AC, 9 rounds, median ms per span, op chain against the store): 256 x 512 picks 3.8 to 3.2, 128 x 512 2.0 to 1.7, 256 x 0 1.8 to 1.2; peak beyond
  the inputs 48 to 16 MB (256 rows). Resident 32K prefill (`--drop-expert 128 --ssd-budget-gb 94`, `SUSHI_DSV41_PREFILL_PROFILE=1`, one boot an arm, ea8941a7
  then a9d1ac0e): 1168.6 to 1186.9 tok/s; mean over the 16 full chunks `attn_out` 181.9 to 143.7 ms, `core` 468.7 to 484.6 (the store's work), chunk
  total 1489.7 to 1466.6 ms.

## Verify lanes

- `vqmmLaneFor`: split-K M 2–7 / wide tile N≥100K / NAX m16 M 8–64 (multi-M-tile `grid.z = ceil(M/16)`); parity = fp32-dequant per width, never vs
  stock's worst element (`VerifyQmmParity`); a verify lane is never byte-identical to stock. Sub-4-bit weights fall
  outside it (a 4/5/6-bit specialisation).
- **STQ row-32 INT8 NAX dense projection (`sushi_exl3_dense_row32_i8`, Stage 2 wired for `NAX_ROWS_MAX = 32`)**: `DENSE_ROW32_I8_SOURCE`
  (`src/exl3/kernels_source_i8.zig`), dispatched by `projectRowsI8` / `projectRowsI8Prepared` (`src/exl3/project_rows.zig`,
  precompiled in `src/tensor/metallib_exl3_dense.zig` for `SPEC1`/`PAIR1` × `{f16, bf16, f32}`). In Stage 2,
  `NAX_ROWS_MAX` rises to `32` (`ROWS_NAX_BF16_MAX = 16` kept trim so `sushi.metallib` adds 0 new functions):
  `projectRows` routes `17..32`-row dense EXL3 projections with `Mode.i8_row32 = true` (DeepSeek-V4.1 joined decode/verify
  and `lm_head`, unless `exact_matmul = true`, and Qwen3.8 Cooler unstacked joined decode/verify/LM-head projections via
  `Linear.applyJoinedTrellis`) through `projectRowsI8` (with `Row32Scope` slot caching paired into
  `GemmScope` for zero-escape D97 reuse), while exact-BF16 / `thru_bf16` / segmented / non-INT8 `17..32`-row calls fall
  back cleanly to balanced `2×16` BF16 NAX or `ceil(rows / 8)` SIMD chunking. Runs 8 simdgroups (256 threads), `BN=128` (16 cols/SG), dual `16x16x32` (`M <= 16`) / `32x16x32`
  (`M = 17..32`) INT8 NAX `matmul2d` over L2-resident pre-quantized `(x, xs)` from `prepareIndexedI8`
  (`32 × idim` bytes = 40–256 KiB, zero DRAM round-trip), zero K-loop threadgroup barriers, `8,192 B` TG memory
  (`maxTotalThreadsPerThreadgroup = 1024`), fused `H128 * svh` epilogue when `NSPLIT == 1` (`FOLD != 0`), and
  `ROWS_FINISH_SOURCE`-compatible f32 partials when `NSPLIT > 1` (`GROUPS >= 1`).
  - **Why L2 pre-quant + fused epilogue beats naive single-pass**: repeating `H128` + BF16 subnormal/NaN-safe INT8
    quantization + 2 TG barriers in every threadgroup (`ROWS_NAX_I8_SINGLE_SOURCE` / `projectRowsI8SinglePass`) is
    1.20–1.51x slower than `2xM=16` BF16 on M5 Ultra (consistent with the decode-kernel rule above), whereas
    `prepareIndexedI8` + `sushi_exl3_dense_row32_i8` eliminates both the 2x weight reads of `2xM=16`, the 75% `BM=128`
    waste, and the 39 MB FP32 `finish` trip of 3-pass `i8_nax`.
  - **M5 Ultra microbench gate (`sushi-ubench run shared.exl3_row32_i8_bench`, `ReleaseFast`, 5 rounds × 10 steps)**:
    at `M = 32` across `2.25–4 bpw` (`n24..n64`), `i8_row32` delivers **1.71–2.36x** over `2xM=16` BF16
    (`lm_head_qwen` 267.7–326.2 us, 76–93 TOPS / up to 682 GB/s; `lm_head_dsv41` 479.3–518.9 us, 82–88 TOPS;
    `dsv41_wq_b` 74.8–92.0 us; `dsv41_wo_b` 81.1–92.3 us; `qwen_qkv` 71.4–72.7 us; `dsv41_shared` 47.2–48.2 us),
    **1.24–1.86x** over fused `1xM=32` BF16 (`projectRowsNax32`), **1.05–1.24x** over L2-pre-prepared `1xM=32` BF16
    (`projectRowsNax32Prepared`), **1.15–1.80x** over 3-pass `i8_nax`, up to **2.79x** at tail `M = 24`, and
    **1.23–1.39x** even at `M = 16` (up to 876 GB/s). Tiny `<1 MB` narrow shapes (`hy4_ffn [640x2560]`) are MLX
    launch-bound (~29 us vs 25 us for 2-launch `bf16_1x32`); shared-input projections can amortize `prepareIndexedI8`
    via `projectRowsI8Prepared`.

## The device profile

`src/exl3/device.zig` (`sushi_exl3.device`) reads the GPU once and every kernel arm is chosen from what it holds.

- **A kernel arm is written for a `Unit`**: `simd` (the shader cores' SIMD groups, every Apple GPU) or `matrix_g17` (the
  matrix units of generation 17, through `matmul2d`). A gate asks `device.current().has(unit)` and adds its own
  conditions (a shape, a dtype, an OS floor of its own such as QSA's 26.3).
- **`unit_rows` is the only place a generation is named**: the first generation with the unit (18 on a phone), the OS
  whose Metal reaches it, and `until` when a later chip's unit stops running these kernels. A chip with a unit of its
  own is one `Unit` tag, one row and the arms written for it; a kernel without the new arm keeps its best old one.
- A generation past the table keeps the newest row's units, as MLX's dispatch assumes; `Profile.untested` says so.
- `Profile.chip` is what the chip has; `Profile.units` is what a kernel may use (less what the OS is too old for, and
  `simd` alone under `SUSHI_FORCE_GPU_FAMILY_FALLBACK=1`). The engine's stock ops (`tensor/matmul.gpu`) read `units`, so a
  withheld unit or a test's profile is theirs too; with only the QA switch they no longer match MLX's NAX tiles, which MLX
  keeps. Their SIMD arms are held to MLX's bytes by running the tests as another GPU (`MLX_METAL_GPU_ARCH`,
  `tests/dsv41/test_g13_rehearsal.sh`).
- **A kernel's threadgroup is a `ThreadLadder`** where a GPU may grant it fewer threads than it asks (an M1 grants the
  sampler's draw 768): a launch the GPU refuses for size steps the process down one rung, and the kernel gives the rule's
  answer at every rung (`sampler_draw`; the hyper-connection kernels keep `hc_tg`'s own halving, and Hy4's
  one-threadgroup mixes halve per pipeline, `hy4_hc.applyNarrow`). A load that records its plans settles each rung first
  (`sampler_draw.settle`, `Model.probeWide`): a recording keeps the rung it met, so a later step-down misses the plan.
- **A width one arch's load settles is not settled for another**: the shared top-k kernels launch at `topk_tg`, which
  every arch that launches them settles at its own load through the one probe (`sparse_select.probeTopk`; Hy4 adds its
  pick, `hy4_index.probeTopk`). A test that launches one outside a load settles it first, or it passes only after a
  neighbour's load: only a real chip shows its grants (an M1 Max: 576 to 640 threads a group).
- **A probe that provokes a size refusal declares it** (`mlx.expected_refusal`): MLX's raise is logged at debug, and the
  probe names the rung it settled on in one info line; only the last rung's refusal logs as an error.
- The name is MLX's: `MLX_METAL_GPU_ARCH` when set, else the system GPU's, so the profile and MLX's dispatch agree.
- **A byte pin holds on the GPU class it was proven on**: a test gates it on `device.systemChip()`, the hardware's own
  units, which a rehearsal as another GPU leaves as they are (a real M1 sums the tiny pack's two-head op chain otherwise).
- **A test's GPU is `device.withProfile(p)`**, ended by its scope (`device.simdOnly()` withholds the matrix units of the
  box it runs on; `device.forceMatrix(on)` moves the matrix units alone, `true` for a routing or bill test only, since on
  a box without them no arm may be built). It is the one seam: the per-gate overrides of the verify lane and of the
  hd-256 SDPA are gone, and a withheld unit withholds the EXL3 GEMM arm with them. A test never sets the QA switch's env:
  the profile is read once.
- Nothing else reads the GPU's name, the OS version or the QA switch (lint rule `device-probe`).

## NAX and Metal pitfalls

- **A template value a request varies compiles inside the request**: the warm compiles only the values it meets. A
  speculative group's joined row total is any sum of its rows' widths, so its EXL3 rows launch reads the count at run
  time (`project_rows.dyn_rows`: two pipelines, at eight rows and at the cap, past eight decided at compile time on the
  first); a plain group's total, its row count, stays a template value, since the warm joins every count and a run-time
  count costs a plain tick about 3%.
- **Sushi Cooler kernels compile at build time into `sushi.metallib`** (`zig build sushi-metallib`), so MSL syntax or
  type errors fail the build with exact `.metal` lines instead of at serve time; register every new Cooler custom
  kernel in `src/tensor/metallib_shared.zig`, `src/tensor/metallib_exl3.zig`, or `src/<arch>/metallib.zig`
  ([engine-own-forward](engine-own-forward.md#sushi-metallib)). On legacy MLX-side paths (non-Cooler archs), a Metal
  compile error is cut at 400 characters and kills the process at first eval: assemble the snippet into a `[[kernel]]`
  wrapper and compile offline with `xcrun -sdk macosx metal -std=metal4.0 -c`. A Zig `\\` string joins its lines with
  no final newline, so a `#define` or `#pragma` at a snippet's end swallows the next snippet's first line: join
  snippets with `"\n"`.
- **A cooperative-tensor template arg is `metal::remove_addrspace_t<decltype(t)>`**, never `decltype(t)` (the
  macOS 27 MPP header rejects the `thread` qualifier).
- **Sushi Cooler vs legacy MLX-side kernel loading.** On Cooler (`dsv41`, `qwen4` STQ/BF16 without `--drafter`,
  `hy4flash`), `prepareGemmNax` (`src/exl3/expert_exl3_kernels.zig`) proves the precompiled `sushi.metallib` NAX GEMM
  pipeline on a one-tile launch at load on the engine's stream (`gemm_nax_worked` records the first success, after
  which any later failure is returned as an error rather than switching arms), and calls such as `mlx_fast_metal_kernel_new`
  in Cooler paths (`src/qwen4/gdn_decode.zig`, `src/qwen4/metallib.zig`) resolve by name through
  `src/metallib_catalog.zig` into `sushi.metallib` rather than compiling MSL strings at runtime. On **legacy MLX-side
  paths** (`glm5`, `mimo2`, `1.x` opt-outs/gaps until MLX removal in Sushi 2.0, or `ubench`), Metal JIT-compiles at
  first EVAL rather than apply, so `buildNaxGemmKernel` probes on a one-tile problem before trusting an optional NAX arm,
  recording a failed probe once (`gemm_nax_failed`, GLM's per-window `failed`) so the sorted arm serves without
  re-probing per layer (each probe eval drains the GPU).
- Every matmul2d tile in the engine is f16/bf16 (EXL3 expert GEMM, QSA gather, attention); int8 NAX would need int8
  activations (W8A8) and is not planned. An int8 x bf16 op costs the same as bf16 x bf16.
- A cooperative tensor's layout depends on the element types and the precision flag. Read it with
  `get_multidimensional_index`, never assume it. A STRICT (unrelaxed) float operand changes all three operands'
  layouts. It also runs ~1.4x slower than two bf16 ops, because it is emulated.
- **A `simdgroup_matrix` array under a data-dependent loop bound spills**: loop to a compile-time count and predicate
  the stores ([engine-exl3-experts](engine-exl3-experts.md#kernels), 2.6x on the non-NAX GEMM).
- Cooperative-only matmul2d takes M, N, K in {16, 32}, with at least one of them 32. Larger tiles are the 16x16
  fragments concatenated. A K=32 op runs no faster than two K=16 ops.
- **A per-row FMA loop over more than four rows compiles 2 to 3x slower** (the accumulators leave registers; M5, the
  SIMD multi-row projection): split the rows into loops of at most four over the same decoded weights.
- **Metal caps each compiled kernel's threads per threadgroup by its register use**; MLX throws at a dispatch above it.
  M3 and later grant every kernel 1024, so an M5 never sees it; M1/M2 grant 1024 up to 52 GPRs, down to 384 at 128.
  A group above 384 threads probes and declines (`sushi_gdn_verify_fold`), or its GPRs come from a `metal-tt` G13 build.
  mlx-c exposes no per-pipeline limit; the encoder's launches read it off that throw and retry below it ([engine-exl3-encoder](engine-exl3-encoder.md#search)).
- **Threadgroups that meet at one counter order their partials by device atomics and fences, never by waiting**: relaxed
  atomic stores of the partials, `atomic_thread_fence(mem_device, seq_cst, thread_scope_device)` before and after the
  counter's `atomic_fetch_add`, then atomic loads in the last threadgroup ([counter page](engine-own-forward.md#metal-rules-the-engine-follows)).
  Metal promises no forward progress to a threadgroup another spins on.
- **On the M5 Ultra keep each counter's threadgroups inside one half of the grid**: Hy4's wide iHC mix (eight threadgroups
  a row) ran 3 to 8 us a launch slower at 3, 5 and 7 rows than at 2, 4, 6 and 8 until the grid took an even row count,
  its padding row returning at once (`hy4_hc`; in-process chained launches, GPU busy a launch, the change on 01871ac7).
- **On legacy MLX-side custom kernels, a source that fails to compile kills the process** at its first eval (mlx-c
  `array.cpp:352`, exit 255). Cooler kernels never compile at runtime — `zig build sushi-metallib` catches compile
  errors at build time and `stock metallib` checks every registered kernel by construction.
- **A `uint4` K/V staging load needs a 16-byte aligned BASE, not only aligned strides**: a last-axis slice of a padded
  cache (`[3,259)` of 264) passes the stride gates and reads wrong values. `attn256Base16Aligned` declines it before the
  p256 and QSA gather kernels; a lazy array has no address and passes.
- MSL takes no arrays of cooperative tensors ("cannot declare array of non-constant size type"). Name one per row:
  `sushi_qkv_mpp_rows` expands a macro per row.
- `matmul2d::run` and a cooperative tensor's `store` take lvalue tensors: bind a `slice<...>(...)` to a name before
  passing it.

<a id="function-constant-design"></a>
## Function-constant (`fc_int` / `fc_bool`) design rules

New and refactored Cooler kernels default to Metal function constants (`fc_int` / `fc_bool`) for numeric and mode
parameters rather than `.ct_int` / `.ct_bool` build-time sweeps ([sushi.metallib](engine-own-forward.md#sushi-metallib)):

- **Small structural leaf arms.** Structure rate/mode dispatch as shallow `if (N == ...)` / `if (MODE == ...)` leaf arms
  on function constants (as in single-rate EXL3 `FC_NHW` readers `exl3_lane_fc`, `smat_group_fc`, and `nax_wfrag_fc`,
  with direct per-rate codec constants in FCs) so Metal constant-folds shifts/masks and dead-code-eliminates every unused
  arm and vector channel at PSO specialization time. Keep runtime multi-rate switches (mixed-rate MoE) on `FC_I46/47`
  rate-mask bitfields so only the pack's active rates survive specialization.
- **Keep inner K-loop loads branch-free and reuse precompiled NAX chains before adding new kernel families.** Inside
  `nax_wfrag_k` / `nax_wfrag_fc`, a 3-way lane-divergent `if (prev_i > 0u)` branch for `PAIR1` `N = 40/48/56`
  serialized device loads and cut NAX GEMM throughput ~2.1x on M5 Ultra; replacing it with a branch-free aligned
  `uint2 + uint` load for `(N & 3) == 0` recovered 2.08x–2.26x while shrinking `sushi.metallib` by `-7,568 B`. With that
  fix in place, redirecting `rows = 9..16` (`nslots >= 96`) ragged MoE decode calls onto the existing sorted BF16 NAX
  prefill chain (`policy.routedNaxPrefillOn`) delivers `-11%..-37%` per layer with **0 new metallib functions** and
  only ~16 us multi-group dispatch overhead.
- **Unroll fixed-cap loops and hoist small tables for SROA.** When an `fc_int` bounds a register-array loop (`R`, `RT`,
  `DT`, `TL`, lane codewords), write a fixed compile-time upper bound with `#pragma clang loop unroll(full)` and an early
  `if (i >= FC) break;` (and hoist small lookup arrays like `const uint sh[8]` outside the `tk` loop). Without full
  unrolling, Metal can fail to SROA the array and spill registers.
- **Never `break` across a `threadgroup_barrier`.** In FC-bounded loops containing a barrier, predicate work per thread
  or keep the early exit outside the barriered region so every thread in the threadgroup reaches every barrier.
- **Guard every static cap in Zig.** When replacing a `.ct_int`-sized `threadgroup` or register array with a fixed static
  cap (`t_y[3072]`, `sm[5160]`, `pes[8 * 128]`, `MAX_R`), enforce the exact same upper bound (and `>= 1` / alignment
  invariants) in every Zig entry point and startup probe (`probeForms`) so direct callers cannot cause GPU OOB writes or
  silent truncation.
- **Check PSO occupancy and TG SRAM on every converted kernel.** Static `threadgroup` memory must stay `<= 16 KiB` (or
  use a small `.ct_int` capacity bucket like `CAP ∈ {2, 4, 9}` when smaller TG SRAM preserves wave overlap); verify every
  specialized PSO holds `maxTotalThreadsPerThreadgroup = 1024` on M3+/M5. An M1 Max grants less, by kernel: 640 or more
  where a launch may ask it, and 384 to 576 for the 128- and 256-thread kernels (QSA's split core, which probes down from
  512 to 256 there via `grantedNsgt`, the FP8 block gemvs, the gathered down-reduce, DeepSeek's fused FP4 attention, and
  PAIR1 `sushi_exl3_k4_gemm_simdmat_pair1`). The rule there is the launch's own width, measured on the chip: a rehearsal
  as another GPU (`MLX_METAL_GPU_ARCH`) does not show its grants.

## Proving a kernel

- GPU parity = no-worse-than fp32 ground truth, never kernel-vs-kernel; a parity loop asserts FINITENESS before it
  diffs; every shape an eligibility predicate adopts gets its own A/B.
- A "no further from truth than the composed chain" bar needs an f32 floor: without NAX the composed GEMMs are true f32
  and the kernel's own accumulation noise exceeds them (CI's GPU and an M1; an M5's TF32 core hides it). A kernel test
  whose launch geometry a load probes (`probeHc`) runs that probe too.
- Drive a parity case at the model's REAL activation magnitudes, not synthetic unit-scale inputs, and score it
  against a TRUE f32 oracle (an oracle that mirrors the kernel's own f16 stores cannot see a saturation).
- On **legacy MLX-side paths** (until Sushi 2.0), a `metal_kernel` config is cached by FULL SHAPE (`ShapeKey`), where a
  per-token-varying TEMPLATE value forces a fresh runtime JIT per value; on **Sushi Cooler**, kernels are precompiled in
  `sushi.metallib` and specialized via `[[function_constant]]` (`archive.bin`), so ramping values belong in inputs or
  function constants rather than `.ct_int` sweeps.
- Threadgroup memory is an OCCUPANCY decision (≤ ~10 KiB).
- `-fno-fast-math` vs `-fmetal-math-mode=safe` (`MTLMathModeSafe`) transcendentals disagree: stock MLX units compile
  with `-fno-fast-math`, while generated Cooler custom units compile with `-fmetal-math-mode=safe` to match MLX's
  `fast::metal_kernel` bit-for-bit (a 16-bit domain is swept ENTIRELY, `swigluSigTable`).
- A custom kernel's signature comes from each input's ACTUAL dtype; <8-element arrays land in `constant`; every new
  kernel ships a one-shot "engaged" log + parity on the LIVE dtype.

## Reproducing MLX

- Reproducing an MLX op means reproducing its REDUCTION TREE and ACCUMULATOR; `mlx_compile` on the same math is NOT
  output-preserving; a weight-layout fusion changes which KERNEL runs; a fusion pays only if it shortens the
  DEPENDENCY CHAIN.
- A lever that pays in another harness may pay for a constraint we don't have — a DEFAULT belongs to the engine that
  MEASURED it.
- MLX's mean over a NON-last axis sums a column in row order only while that axis is <= 8 (`col_reduce_small`,
  threadgroup_y = min(8, R)); longer columns pre-sum at stride 8 or in trees, so a serial mirror declines past 8.
- On an M5 (NAX) MLX's f32 `matmul` is TF32-class: both operands keep their top 10 mantissa bits (truncated, not
  rounded), the products are exact, and a K = 4 sum is `(p0 + p1) + (p2 + p3)`. A kernel that reproduces such a matmul
  truncates the operands the same way and is bit-identical (DeepSeek's `hcExpand`, `sushi_hc_expand`); a fma chain, a
  sequential sum or round-to-nearest operands differ in 9% of bf16 and every f32 element. A true-f32 GPU (M1) does not
  match, so the fused arm is gated by a load probe against the chain.
- A kernel that reproduces MLX's single-row reduction inside a wider (or narrower) threadgroup runs MLX's threads as
  virtual lanes, `tid + r·TG`, so each `simd_sum` sees the same 32 values in the same lanes (`hy4_hc` back form).
- `mlx_fast_rope` is not the composed rope: it keeps cos/sin in f32 and rounds once; the chain rounds the bf16 table,
  each product and the sum.

## Timing a kernel

- Interleave A/B kernels in ONE process (separate runs drift 15%); one-shot per-kernel ubench timings are not
  evidence (codebook-free kernels swung 20-40% between arms from clock ramp).
- A bench of independent calls lets one-dispatch launches overlap, so it flatters a launch with few threadgroups.
  Time a decode-shaped kernel's geometry on a chain as well, each call fed by the previous output
  ([engine-exl3-experts](engine-exl3-experts.md#dense-rows)).
- Size every probe and config cache for all the arms of an A/B. A full cache re-probes on every call, which added
  ~170 us per call to the dev arms. An ablation that skips a tile's only reader lets the compiler drop the tile's
  stores and their loads.
- Attribute DECODE by `QWEN4_STANDIN` ablations under the decode meter, never by shader samples: the profiler
  under-samples short kernels and mis-shares the rest ([perf-baselines](qwen4-perf.md#m2max-decode)).
- A Metal System Trace: `xcrun xctrace record --template 'Metal System Trace' --instrument 'Metal GPU Counters'
  --attach <pid>`, then export `metal-shader-profiler-intervals` (the profiler under-samples short kernels).
- Time a prefill chunk with the load-time meter `SUSHI_PREFILL_UBENCH=<iters>` (**iteration count**, e.g. `3`–`6`,
  never token count; pass chunk width via `_ROWS=<tokens>`, capped at the admitted chunk; `_KV=<n>` for a chunk
  after n tokens; `_TEXT=<file>` for real routing; `_ARMS=0,1,0,1` alternates the EXL3 NAX reference and served
  bodies in one boot).
- Time MiMo's prefill attention for one chunk with `sushi-ubench run mimo2.prefill_attn` (`--rungs ql=...`, `--rungs kl=...`;
  kL = qL is the chunk alone): a global layer's served chain against pre-dequantized K/V, and a sliding layer's fused band
  kernel against the composed SDPA. MiMo's global decode attention (dense, dequant rebuild, matmul2d, split-K, kv 2k to
  512k) is `sushi-ubench run mimo2.global_decode_attn`.
- On a box another GPU job holds (`--contended`), a link-chain floor timed per sample adds its own noise to every sample
  (negative times); subtract one per-rung median link, read the min and the per-round paired ratio, and call nothing
  under ~5% ([engine-exl3-experts](engine-exl3-experts.md#nax-rows-walk)).
- Every timing run takes the GPU lock and restores QoS ([AGENTS.md, Team process](../AGENTS.md#team-process)).
