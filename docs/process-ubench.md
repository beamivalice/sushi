# Process: microbenches (`sushi-ubench`)

A microbench times one kernel or one forward across its rungs. It is a measurement, never a test: it lives in its own
binary, `zig build test` never builds or runs it, and its exit code says whether it measured, never how fast. A test
never asserts on time ([testsuite](testsuite.md)). The release bench ([process-measurement](process-measurement.md#release-bench))
covers shipped models end to end; a microbench answers the per-kernel question, as time across rungs.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [process-measurement](process-measurement.md),
[perf-baselines](perf-baselines.md).

## Build and run

```sh
./.zig-toolchain/zig build ubench          # zig-out/bin/sushi-ubench + zig-out/lib/sushi-ubench.metallib, always ReleaseFast
zig-out/bin/sushi-ubench list [scope]      # the registry: one bench per line with axes, arms and opts
taskpolicy -a zig-out/bin/sushi-ubench run <name|scope:all> [flags]
taskpolicy -a zig-out/bin/sushi-ubench run dsv41.experts --rungs rows=1,2,4 --rounds 9
zig-out/bin/sushi-ubench compare a.json b.json
```

| flag | meaning |
|---|---|
| `--rungs <axis>=<v,..>` | rungs to time on one axis (repeat per axis); default every rung the bench declares |
| `--rounds N` | same-process rounds per rung (default 7, at most 1000) |
| `--steps N` | dependent calls per round (default: the bench's `steps`) |
| `--arms a,b`, `--ref arm` | arms to time (default all), and the arm ratios are read against (default the bench's) |
| `--pack <dir>` | the pack a pack bench loads; without it a pack bench is SKIPPED with a warning |
| `--opt <k>=<v>` | a knob the bench declares (repeat for several) |
| `--out <dir>` | where the JSON goes (default `~/.sushi/runs/ubench`, file `<bench>-<commit7>-<time>.json`) |
| `--contended` | keep only the GPU lock; the result is stamped CONTENDED |

Exit codes: 0 measured; 1 bench error, an invalid run (arms disagreed or a check failed; the JSON is kept), or
`compare` refused; 2 bad flag or value (refused before anything runs); 3 the box refused the run (including a
non-ReleaseFast build); 130 interrupted.

The binary points `SUSHI_METALLIB` at the `sushi-ubench.metallib` beside it (unless set), so ubench-only kernels never
ship in `sushi.metallib`.

<a id="quiet-box"></a>
## The quiet box, taken by the binary

Implemented in `src/ubench_main.zig` with the shared steps in `src/bench_box.zig`:

1. Before the lock, refuse (exit 3): a binary built from a commit other than HEAD, a dirty tree (`git status
   --porcelain --untracked-files=no`, so untracked files do not count), base priority under 31 (run under
   `taskpolicy -a`), or battery power.
2. Take the GPU lock as `ubench:<bench>` through `scripts/gpu-lock.sh acquire` (queueing behind a holder), then wait up
   to 60 s for a live `sushi`, `sushi-repack` or `sushi-grid` to exit; one still live refuses the run.
3. Touch `~/.sushi/runs/QUIET` and wait until no `zig`, `clang`, `clang++` or `ld` runs; re-check AC power.
4. Fans to max (`fanctl max --ttl 900`, renewed every 5 min during the run), idle until the hottest `fanctl status` die
   is under 50 °C (at most 180 s; skipped when `fanctl` gives no reading), run, fans back to auto, remove QUIET,
   release the lock.

`--contended` skips everything but the lock. A contended number is a smoke, never a recorded baseline.

## Reading a result

- One table per bench: rows are rungs, columns are arms. A cell is the median (min-max) of N rounds in one process,
  the arm order rotated each round, plus the ratio to the reference arm and the bench's metric columns (MB read, GB/s,
  TFLOP/s, share of roofline).
- The header stamps commit, dirty flag, binary SHA-256 prefix and mtime, chip, memory and macOS, QoS (base priority),
  power source, die temperature at start and end (`unread` without `fanctl`) and the lock owner.
- `compare` intersects the rungs and arms of two results of one bench and marks overlapping ranges `~` (noise, not a
  verdict). It warns when chip, QoS, dirty state or rounds x steps differ, and refuses two different benches or a
  contended-vs-quiet pair.
- Record a number the [process-measurement](process-measurement.md#7-record) way: commit and settings beside it, the
  JSON path in the private raw-file index.

## Adding a bench

- A bench is a `report.Bench` (`src/ubench_report.zig`): name `<scope>.<what>` with scope one of `qwen4`, `mimo2`,
  `glm5`, `dsv41`, `hy4`, `step5`, `enc`, `shared`; kind (`kernel` on synthetic tensors, or `pack`); unit; steps;
  axes; arms; reference arm; opts; and a body.
- Register it in `src/ubench_main.zig`'s `registry`, or for an architecture in that arch's `ubench` module (declared as
  `pub const ubench` in `src/<arch>/arch.zig`; its `benches` are pulled in for every built arch). A duplicate name is
  a compile error.
- The body calls `run.interleave(label, ctx, f)` per rung, then `run.metric` / `run.invalid`. Chains of dependent calls
  come from `src/exl3_ubench/bench_util.zig`, so launch latency counts as it does in a forward.
- A bench file holds no `test` block: lint rule `bench-no-tests` (`scripts/lint/bench_no_tests.zig`) refuses one in
  any `*ubench*` file or `exl3_ubench/` file; `ubench_report.zig` and `*_test.zig` keep the harness's tests. A bench's
  correctness half (bytes against an oracle) stays a test beside the code.
- Knobs are `--opt` flags, never env vars.

## Registry

`sushi-ubench list` is authoritative. Arch benches are present only when their arch is built (`-Darchs`). Pack
benches are marked (pack).

| bench | what it times |
|---|---|
| `dsv41.experts` | the 384-expert PAIR1 chain at the plan's layers: decode rows, verify widths, prefill, the DSpark bank |
| `dsv41.tail_routed` | the CED decoder tail's routed experts: prefill sorted GEMM against the multi-row decode chain, by rows |
| `dsv41.shared_prefill` | the shared expert beside the routed prefill chain: its own chain, riding the routed launches, absent |
| `dsv41.experts_hist` | MoE at 16/24/32 rows, correlated 8-agent Zipfian vs uniform picks: `moePrefillSharedFused` vs grouped per-pick decode |
| `dsv41.joined_decode` (pack) | resident joined decode, one prefilled state per request rolled back per round; stage breakdown and solo parity |
| `dsv41.joined_shape` (pack) | 16 to 32 rows split as requests x width (`16x1` .. `1x16`, `5x4`, `8x3`, `8x4`) with per-round KV rollback |
| `dsv41.index_decode` | a decode block's indexer stages over packed keys, scalar and integer-matrix kernels, by keys and rows |
| `dsv41.index_peak` | one wide span's indexer, whole scores vs streamed top-k, by context; peak MB (min and max) |
| `dsv41.index_block_peak` | a 16-row decode block's indexer with and without the candidate mask; peak MB |
| `dsv41.rows_growth` | a full row store growing by one chunk: time, held MB and peak beyond them |
| `dsv41.attn_span` | one attention span at release geometry: composed core, f16 wide arm, fused kernel; peak MB |
| `dsv41.attn_decode` | one decode token's attention core (64 x 512 heads, window 128, 512 or 64 picks, 4k or 250k rows) |
| `dsv41.attn_epilogue` | one prefill span's heads as `wo_a` takes them: rotation, fp8 round trip and transpose as ops vs in the kernel's store |
| `dsv41.picks_span` | one attention span over a packed compressed store: unpack and gather then fuse, vs the kernel reading packed |
| `dsv41.picks_glue` | a decode layer's picks glue (512 FP4 rows) as 40 dependent layers: op chain vs one kernel |
| `dsv41.topk` | decode top-k over index scores: one threadgroup a row vs the served split |
| `dsv41.hc_expand` | hyper-connection expand of a wide chunk (hc 4 x 5120, bf16): op chain vs fused kernel, 512 and 2048 rows |
| `dsv41.hc_expand_decode` | hyper-connection expand of one decode row, 40 chained calls: thread a column vs thread an element |
| `dsv41.hc_stages` | the wide chunk's hyper-connection dispatches one by one; mix kernel on ALUs vs matrix units |
| `dsv41.launch_fusions` | decode kernel pairs fused into one launch, as 40 dependent layers, bytes checked equal, 1 and 4 rows |
| `dsv41.markov_chain` | a draft block's Markov chain (vocab 129280, rank 256, block 5): op chain vs one kernel a token |
| `dsv41.reduce_expand` | layer 2's chain with the shared expert: reduce, bf16 cast and hc expand as three launches vs reduce writing the stream |
| `dsv41.settle_redo` | a route-spec settle at layers 2 and 23: whole chain vs only the missed picks, with and without kept planes |
| `dsv41.seg_ffn_decode` | cold-weight 40-layer decode FFN/attention entry kernels: `segFfnIn` vs `hcStageFastEx` vs `hcStageFast` vs 3 dispatches |
| `dsv41.wo_pair` | attention output (`wo_a` G8 4096->1024, `wo_b` 8192->5120): the pair launch vs two launches |
| `glm5.routed_t1` | GLM's one-row routed chain (E288, top-8, clamp 10, MCG w14) per phase: lane GEMVs vs cooperative one-row |
| `glm5.verify_qmm` | verify-row projections per stored width: serial qmv rows, row-streaming kernel, row tiles |
| `glm5.a6_trunk` | A6 g128 trunk projections at 2048 rows: qmm vs dequantize + dense NAX GEMM, with differing bf16 count |
| `glm5.nax_arms` | NAX-shaped arms on this GPU's MLX kernels vs staged arms, with output distance |
| `glm5.kda_prefill` | one synthetic T2048 KDA layer stage by stage, the whole reference layer and two GEMM probes |
| `glm5.kda_post_fusion` | KDA norm-gate -> int8 before the affine GS=128 `o_proj`: unfused vs fused `postQuantAffine` + `qmatmulPreQuant` |
| `glm5.mla_decode_attn` | one decode row's MLA attention as a dependent layer chain, cumulative stages |
| `glm5.mla_chunk_attn` | sparse MLA attention of one short chunk on kv8: scalar, packed FP32, packed fused NAX, served |
| `glm5.mla_chunk_stages` | a long chunk's index scores, top-512 selection and whole attention on kv8 |
| `hy4.span_linears` | a layer's attention gate and `W_o` through trellis banks: one launch per span vs one over the chunk |
| `hy4.attn_core` | one layer's attention core over a chunk ending at 32K keys: per-span op chain vs matrix-unit core, useful TFLOP/s |
| `hy4.joined_decode` (pack) | resident joined decode, one prefilled state per request; stage breakdown and solo logit check |
| `hy4.joined_shape` (pack) | resident 16-row joined forwards across request x width shapes (`16x1` .. `1x16`) |
| `mimo2.global_decode_attn` | global-layer decode attention (64/4 heads, qk 192 / v 128) as a layer chain: dense SDPA, dequant, matmul2d, split-K |
| `mimo2.prefill_attn` | one prefill chunk: global layer served vs pre-dequantized K/V; sliding ring band kernel vs SDPA (`--ref band`) |
| `mimo2.fp8_gemv` | FP8 trunk linear at per-rank shapes: GEMV and tile vs bf16 and affine-8 |
| `mimo2.vision_encode` (pack) | MiMo-ViT encode of one image on the real tower: ms and scratch peak |
| `step5.attn_core` | GQA-16 D=192 sliding attention over SWA-512 keys: fused kernel (NAX/SIMD) vs stock ops |
| `shared.exl3_decode_chain` | EXL3 decode chain at Flash-Next geometry: a rate vs n32, n48, n64, 1 to 4 rows |
| `shared.exl3_grouped_decode` | decode chain at 1 to 8 rows with verify rows sharing expert reads |
| `shared.exl3_moe_layer` | a Flash-Next MoE layer (E512, top-10, K4) per codebook vs MLX affine-4 `gather_qmm` x3 |
| `shared.exl3_prefill_gemm` | sorted prefill GEMM of one projection: served body vs reference, a rate vs n32 and n64 |
| `shared.exl3_dense_i8_prefill` | dense prefill linear: f16 decoded+matmul, f16 NAX, zero-middleman int8 NAX |
| `shared.exl3_moe_i8_prefill` | sorted MoE prefill linear: f16 NAX vs zero-middleman int8 NAX |
| `shared.exl3_row32_i8_bench` | row-16..32 dense STQ projection: BF16 M=16 x2 vs M=32 vs 3-pass, fused and prequant int8 |
| `shared.exl3_trunk_rows` | DeepSeek-V4.1 and Flash-Next trunk linears by width over distinct banks vs NAX, indexed GEMV, mxfp8, affine-4, floor |
| `shared.exl3_trunk_launches` | Flash-Next trellis trunk launches (K4, K6) vs affine-8 qmv per part and the one-tile NAX walk |
| `shared.exl3_trunk_hy4` | Hy4-Flash K6 trunk launches: `hy4` (cast around the launch) vs `thru` (rounding in the launch), with and without the norm |
| `shared.exl3_rate_groups` | rate-grouped Flash-Next MoE layer vs uniform n32 and masked `moeGroups`, decode rows and prefill chunks |
| `shared.exl3_rate_groups_rows` | DeepSeek-V4.1 layer (384 experts, four PAIR1 groups) through the grouped prefill chain by rows per expert |
| `shared.shared_expert_fold` | one MoE layer with the shared expert separate, folded into the routed launches, and absent (qwen4, glm5, dsv41) |
| `shared.kernel_launch` | host us of one custom-kernel launch with a 1k or 32k header: apply alone, and apply plus share of one eval |
| `shared.exl3_trunk_prefill` | one trunk projection at prefill width: sorted trellis GEMM and the billed path vs affine-8 and a dense bf16 ceiling |
| `shared.read_bandwidth` | sustained streaming read of a 1, 8 or 16 GB buffer by coalesced 16-byte loads, GB/s |
| `shared.gemm_peak` | MLX dense matmul at Hy4-Flash prefill shapes and square 8192, bf16 and f16, TFLOP/s |
| `shared.fp8_int8_prefill` | prefill crossover: zero-copy int8 x int8 NAX vs baseline across fp8_block and mxfp8 shapes |
| `shared.int8_producer_fusion` | unfused SwiGLU/RMSNorm + `quantizeRows` + int8 GEMM vs fused producer + PreQuant GEMM, latency and peak MiB |
| `enc.factor` | block-LDL factor of a Hessian bank: f32 GPU vs f64 CPU oracle, ms per matrix |
| `enc.search` | trellis search at K2.5 (n40, MCG, window 15) over 4096 random tiles, us per tile |
| `enc.pair1` | PAIR1 trellis search per rate (n24..n64): shipped plan vs `--opt plan=<m,t,r>` and SPEC1 w15, us per tile |
