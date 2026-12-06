# Architecture: Qwen3.8-Flash-Next (`qwen4_exp`)

How the engine serves Qwen3.8-Flash-Next: the three blocks it adds around the qwen3_5 GDN+MoE trunk, which
module state is shared, where the oracle lives, and the facts a change to this arch must respect. Read this before
touching `forwardQwen4With`, `src/qwen4/qwen4_exp.zig` or `src/hc_prefill.zig`.

Index: [CLAUDE.md](../CLAUDE.md#docs-index). Related: [engine-exl3-experts](engine-exl3-experts.md),
[engine-expert-streaming](engine-expert-streaming.md), [engine-mtp](engine-mtp.md),
[qwen4-qsa-long-context](qwen4-qsa-long-context.md), [perf-baselines](perf-baselines.md),
[quality-kld](quality-kld.md).

## The model

125B-A6B MoE + 51B n-gram table + 4B MTP head. Dispatch is on `config.json` `model_type`; a qwen4_exp checkpoint
is NOT a qwen3_5 pack: three blocks sit around the qwen3_5 GDN+MoE trunk. 48 layers, 512 routed experts, top-k 10,
hidden 2560, expert intermediate 640. Served STQ packs and the BF16 checkpoint default to **Sushi Cooler**
(`static_bill` + `bills.ledgerArch`, [On Sushi Cooler](#on-sushi-cooler)), with legacy `--qwen-mlx-engine` /
`qwen_cooler: false` (cut in Sushi 2.0) and `--drafter` DFlash2 gaps falling back to MLX via `qwen4_cooler.coolerGap`.

The same engine also serves `qwen4_moe` and `qwen4_moe_text` checkpoints. Their indexed-attention
configuration can use a 256-dimensional indexer or the 128-dimensional variant. The loader derives the
attention cadence from the layer types and accepts checkpoints with no PLE layers. When the tokenizer
or chat template is missing from the checkpoint root, Sushi looks for that file in `tokenizer-compat/`.

## Code map

| File | Role |
|---|---|
| `src/qwen4/qwen4_forward.zig` / `qwen4_common.zig` / `qwen4_attn_kernels.zig` / `qwen4_attn.zig` / `qwen4_moe.zig` / `qwen4_mtp.zig` / `qwen4_plan_exec.zig` / `qwen4_plan.zig` / `qwen4_hc.zig` / `qwen4_qsa*.zig` | Flash-Next trunk coordinator (`forwardQwen4With`, decode/verify/batched rows) over strict acyclic leaves (enforced by `qwen4-forward-leaf-import` lint): diagnostics/standins/trace/closures/YaRN (`qwen4_common.zig`), QK-norm+RoPE Metal kernels & SDPA splits (`qwen4_attn_kernels.zig`), gated full attention & joined projections (`qwen4_attn.zig`), MTP/dense MoE & deferred streamed rollback (`qwen4_moe.zig`), plan execution handle (`qwen4_plan_exec.zig`, decoupling `qwen4_forward`/`qwen4_mtp` from `qwen4_plan.zig`), native MTP head & draft rerank (`qwen4_mtp.zig`), hyper-connections + PLE (`qwen4_hc.zig`), and the 4-tier acyclic QSA DAG (`qwen4_qsa_state` -> `qwen4_qsa_select` / `qwen4_qsa_gather` -> `qwen4_qsa_attn` -> `qwen4_qsa`, with cross-tier tests in `qwen4_qsa_test.zig`) |
| `src/trunk.zig` / `src/trunk_ops.zig` / `src/trunk_moe.zig` / `src/trunk_kernels.zig` / `src/model_handle.zig` | shared `Trunk`, `ForwardCtx`, arch dispatch; EXL3 MoE = `moeExl3`; `KVCache` is in `src/kv_cache.zig`, the SSM cache in `src/ssm_cache.zig` |
| `src/qwen4/qwen4_state.zig` | What Flash-Next keeps beside the trunk: `State` in `Trunk.arch_state.qwen4` (n-gram model, mixer, MTP head, QSA consts and pooled rope, GDN constants, compiled closures, persistent SSM group; loaded by `State.init`) and `Ctx` in `ForwardCtx.arch_ctx.qwen4` (M-RoPE table, QSA mask/blocks/arms, head entry, pending PLE rows, stream capture); the trunk ops shared code calls are `State` functions (`arch/arch_state.zig`) |
| `src/qwen4/qwen4_exp.zig` | Host side: n-gram hash (splitmix multipliers, per-head primes, eos-segment shifts) + the mmapped safetensors shard or `ngram_table.bin` row gather (2/3/4/5/6/8-bit or raw bf16) + `PrefetchPool`/`startWarm` |
| `src/hc_prefill.zig` | Fused hyper-connection norm/mix prefill kernels (chunk width as a scalar INPUT, never a template) |
| `src/trunk_stq.zig`, `src/exl3/trunk.zig` | Trunk projections stored as trellis banks: the loader (`load`, `trunk_stq`), the one-launch stacking (`fuse`, `sharedProject`) and the matmul (`exl3/trunk.zig`, re-exported by `trunk_stq`) |
| `src/mtp.zig` | Shared MTP machinery (depth caps, cost profiles, draft rerank); the head itself is `Qwen4Mtp` in `qwen4_mtp.zig`, its G17 cost profiles and pack fingerprint in `qwen4_cost_profile.zig`, see [engine-mtp](engine-mtp.md) |
| `src/qwen4/qwen4_load.zig` | The load hooks (`arch/load.zig`): PLE-excluded resident BF16 weight billing, the PLE placement check, the verify warm-up at every draft width, and the native fused BF16 checkpoint's key map and delta-norm list for resident and streamed loads |
| `src/qwen4/arch.zig` `kernels` | The kernel arms shared code sizes by (`arch/kernels.zig`): the batched QSA gather and its KV floor, the fused score bank, the env warm-up, the `QWEN4_STANDIN` MoE stand-ins |
| `src/qwen4/qwen4_bill_test.zig` / `qwen4_bill_live_test.zig` | The Flash-Next bill tests: host tier (QSA mask, sheet and history, MTP head, long-context admission) and the live-memory ones |
| `src/qwen4/qwen4_loop.zig` / `qwen4_loop_rt.zig` / `qwen4_loop_test.zig` | Cooler-native looped reasoning: pure MLX-free `mlx_serve_looped_qwen4_exp_v1` loader & SHA-256 validator (`qwen4_loop.zig`), fused GPU runtime (`qwen4_loop_rt.zig`, `+0 B` metallib over `src/tensor/loop_ops.zig`), and GPU parity/integration tests (`qwen4_loop_test.zig`) |

## Trunk rules

- **Trunk**: 4 hyper-connection streams (`hcRead`/`hcWrite`, norms folded by the converter), n-gram PLE at layer 1
  (host gather from `ngram_table.bin`, never resident), QSA sparse attention past 2048 tokens (`qsaMask`),
  `hyper_connection_mixer` replaces `model.norm`. The residual stream is bf16 like the checkpoint; the f32 fixture
  is the MATH oracle (`QWEN4_STREAM_F32=1`).
- **Module state is READ-ONLY**: text slots batch-decode, prefix cache ON. A resident pack runs the slots as rows of one
  forward (`forwardQwen4DecodeRows`), each byte-identical to its solo tick (hermetic: `qwen4 per-row batched decode == solo
  ticks bit for bit`); a streamed pack keeps the padded `forwardMoeBatchedDecode`. Vision
  (Qwen3-VL tower, `model.visual.` prefix, added at conversion) decodes serially; a streamed load carries it
  only under `--vision` ([engine-expert-streaming](engine-expert-streaming.md#vision)).
- **The deferred PLE leaf is filled before anything evaluates the build**: see [engine-mtp](engine-mtp.md#ple-defer).
  A host token read inside the graph build serialized the build with the GPU.
- **Decode kernels**: the fused hc read is LATENCY-bound (`hcWrite` DEFERS into the next
  read); HC + GDN prefill fusions take the chunk WIDTH as a scalar input. Each of the 36 GDN layers folds the norm-gate
  (and `conv_in` for verify) into a single recurrence dispatch across `S = 1..9` (`gdn_decode.MAX_SEQ = 9`): `S = 1`
  non-speculative decode runs `gdn_decode.stepFoldDecode` (`sushi_gdn_decode_fold`), `S = 2` (default `gdnVerifyFoldFor`
  capture) runs `gdn_decode.stepFold` (`sushi_gdn_verify_fold` with `state_seq`), and `S = 3..9` runs
  `gdn_decode.stepFoldNocap` (`sushi_gdn_verify_fold_nocap` with `spec_replay`), while `gdn_decode.step` plus a
  separate norm-gate remains as legacy/fallback. A
  full-attention layer's q/k norm and RoPE are one kernel at every width (`fusedQkNormRope256` reads S from q's shape:
  one pipeline, the composed chain's bytes); only M-RoPE image chunks compose. Details in [engine-kernels](engine-kernels.md).
- **Prefill producer → `int8` fusion (NAX + INT8)**: at prefill widths where every downstream consumer shares an affine/FP8/MXFP8
  `PreQuantPlan`, `sushi_qwen4_hc_mix_int8`, `sushi_gdn_normgate_int8`, `sushi_qwen4_attn_gate_int8`, `swigluDownPreQuant`,
  and MTP `pre_norm_emb -> int8` emit `(xq, xs)` directly without materializing BF16 intermediates (`src/qwen4/metallib.zig`,
  envelope-keyed by `int8_nax_flags` in `qwen4_plan.zig`, credited in `qwen4_bill.zig`; non-NAX/STQ/EXL3 fallback is untouched).
  Details in [engine-kernels](engine-kernels.md).
- **Trunk storage is per tensor** ([pack-format](pack-format.md#qwen4-stq)): a projection is the affine/dense `(w, s, b)`
  triple or a trellis bank carried in the same three slots (`w` the U16 trellis `[1, in/16, out/16, n]`, `s` and `b` the
  F16 scales), and `Trunk.qmatmul` tells them apart by `w`'s dtype, so every call site serves a mixed pack. Tensors
  too narrow for a 16x16 tile grid (GDN a/b, the router, HC mixes) stay affine; the embedding stays affine (a row gather).
  - **A row rounds the same beside others as alone**: trellis projections run with `project_rows.Mode.exact` passed
    (one arm per machine at every width up to eight: NAX where the box has it, else SIMD,
    [engine-exl3-experts](engine-exl3-experts.md#dense-linears)), so batched ticks, MTP verify blocks and serial ticks
    agree bit for bit on that arm (hermetic: `a GDN layer on trellis projections verifies bit-identically to serial
    decode`); NAX and SIMD boxes may differ from each other. A chunk past eight rows runs the sorted GEMM, as the affine
    trunk's qmm differs from its qmv.
  - **Stacked launches**: q/k/v, GDN qkv/z, the shared expert's gate/up and a dense layer's gate/up load as one bank each
    (`stackProjs`), up to eight rows one launch, the parts views of it for a wider chunk. `Trunk.initTrunk` consumes the
    stored banks of a stack from the weight map (held once), so a second `initTrunk` on the same map needs a fresh load. A
    stacked row is not bitwise a separate launch's, but it is the same row at every width.
  - **Joined trellis and affine slot rows (up to 32 rows on Sushi Cooler M5 NAX)**: joined attention, GDN
    (`qwen4_attn.verifyRowsJoined` backing `attnDecodeRows`, `attnVerifyRows`, `gdnDecodeRows`, `gdnVerifyRows`),
    `.verify_rows` shared-expert projections (`trunk_moe.moeSharedDown`), hyper-connection reads (`qwen4_hc`,
    `HC_FUSED_MAX_ROWS = 32` via `HC_ROW_GROUP = 8`), and joined LM-head projections (`forwardQwen4DecodeRows`,
    `forwardQwen4VerifyRows`) execute up to **32 total rows** on Sushi Cooler M5 NAX (8 on SIMD; legacy MLX
    `--qwen-mlx-engine` stays capped at 16). Contiguous unstacked `.trellis` linears (`fa.o`, `la.out`, `la.ab`,
    `mw.shared_down`, `head.linear`) route `17..32` rows through precompiled `projectRowsI8`
    (`Linear.applyJoinedTrellis` -> `sushi_exl3_dense_row32_i8` inside `GemmScope`), stacked banks (`qkv_stack`,
    `qkvz_stack`, `shared_gate_up_stack`) chunk cleanly via `projectRowsSegmented` (`2×9..16` BF16 NAX with zero
    weight copies), and affine packs stay on Cooler `mtp_qmv.matmul` (`2..32` rows) with +0 B metallib delta and 0
    late pipelines. MTP/verify-only fixed rings in `qwen4_plan_exec.zig` stay decoupled at `max_mtp_joined_slots = 16`
    unless `max_concurrent > 16`, while `verify_joined_fixed` scales with `min(JOIN_LMHEAD_MAX_ROWS, max(joined, verify_max))`.
    The trellis `lm_head` is read whole by the draft (`fullReadoutArgmax`), with no coarse rerank copy.
  - Load logs `[trunk-stq] N trellis projections (M stacked), lm_head trellis|affine; <codebook> window W`.
- **A GDN trunk's `KVCache.step` is 0 forever**: see [engine-kv-cache](engine-kv-cache.md#gdn).

<a id="vision-tower"></a>
## Vision tower

- **Requantized at load** (`QwenVision.init`, `quantGroupAtLoad`): the packs ship the tower bf16 (333 tensors, 897,862,112
  B); the load turns the 81 block matrices (`attn.qkv`, `attn.proj`, `mlp.linear_fc1`) and the merger's two into MLX
  affine 8-bit and frees each bf16 copy. The group is 128 where the input width divides by 128 (every one of the 83: 1152
  and 4608 wide), else 64, else the matrix stays bf16: `mlp.linear_fc2` reads 4304 wide, so its 27 matrices (268 MB) stay.
  The patch embedding (Conv3d), position table, norms and biases stay. The tower holds 597,327,776 B, which is what
  `indexedResidentSplit` bills, resident or streamed. One `[vision] tower requantized at load: ...` line reports it. `--vision-bf16` keeps the tower as stored (billed as stored, `[vision] tower kept bf16 (--vision-bf16): ...`).
  Against the bf16 tower on house.jpeg stretched to a 40 x 64 grid (640 tokens): merger output cosine 0.99950, max abs
  0.026, relative RMS 0.0317; load 32 ms; encode 211.5 ms against 209.7 ms (a tie; the transient peak is the same,
  0.918 GiB). M5 Max, base 2db0e8d5 plus this change, GPU lock held, QUIET, `taskpolicy -a`, median of 9 interleaved warm
  runs (`SUSHI_VISION_Q8_REPORT=1`, the `requantized tower stays within bf16's drift` test).
- **Every array of an encode or a tower load has one owner on every path**: a refused encode or load (an MLX call, a pool
  buffer, a missing tensor) fails by its error, frees each array once and leaves the engine's pool as it was; a video's
  groups are freed by one `defer` over those built. Pinned by the two `qwen vision: ... on the engine ... refused` sweeps.
- **Attention scores 512 query rows at a time** (`ATTN_QUERY_ROWS`): a block holds [heads, 512, N] f32 sheets, never
  [heads, N, N]. A row's scores, softmax and context reduce along keys only, so the output is the whole sheet's bytes
  (the tiny tower against the old path, MLX and engine; the real 4bpw tower at 96x96 patches, byte for byte).
- **On Sushi Cooler an encode is billed and capped as the engine's pool keeps it** (`EngineHeld`): every buffer at its
  size class, no factor. Each sheet step hands its pass over, so two sheets are live, and the in-use peak is an attention
  step's (rows, f32 q/k/v, chunk outputs, two sheets) or, on small images, the tanh GELU's (fc1 and eight [N, 4304]
  temporaries); the served-widths test pins it to the byte. The bill is the attention step plus the MLP's own buffers
  plus `BILL_MARGIN_BYTES`: a cap at either peak alone evicts the other's buffers every block and makes them again,
  and the test pins that a second encode evicts nothing. A 1536² image (9,216 patches) bills 1.90 GB, down from
  22.8 GB of whole sheets, and holds 0.91 GB in use, down from 11.6 GB. On static-bill Cooler loads (`qwen4_encode_plan`),
  vision encodes run in the pre-sized static arena; off-arena/unplanned Cooler encodes install `mlx.engine.budget(scratchOf(...))`
  directly in `QwenVision.forward` (`src/qwen4/qwen_vision.zig`, when `self.own and !encode_billed and !planned`), so an
  over-run is `PoolOverBudget`, never a Metal OOM (`qwen4_flags.serve` defines no `enterVision` hook, so `vision_queue`'s
  `arch_serve.enterVision` is a no-op for `qwen4`).
- A 1536² encode on the 4bpw-v2.0 tower on Cooler: 2,498 ms whole sheets, 2,280 ms by chunks, same bytes (base
  `80f21021` plus this change, M5 Max, one encode after one warm each, GPU lock held, `taskpolicy -a`, idle box).
- **On MLX the bill stays fitted to the whole sheet**: the lazy graph keeps many chunks' sheets until the block's
  eval (5.6 GB at 9,216 patches against 6.1 GB whole), so `encodeScratchBytes` keeps its N² term there.
- **The resident weights are billed as their side holds them** (`model.indexedResidentSplit`, `engine`): on Sushi
  Cooler a requantized tower matrix is its codes, scales and biases at their pool size classes (`quantizedHeldBytes`)
  and every other tensor, trunk, head and tower, a page-rounded mapping (`readTensorArray`'s own region per tensor). A channels-last patch embedding is held once: its flattened copy replaces it.
- **A Cooler load's tower warms before the seal** (`QwenVision.warmEngine`, from `qwen4_media.initTower`): one block at
  4, 16, 60, 64, 256, 1,020 and 1,024 patches and a two-group video, reaching every product plan of its blocks and its
  merger, so an image or video of any grid compiles nothing inside a request (a video's three- and four-group joins are
  made with the two-group one, by the concatenate rule). A `vision tower` marker keyed by the
  tower's widths rides the manifest as DeepSeek's does. Softmax's looped kernel past 4,096 keys and the context
  product's 64-deep K tile from 8,192 come from shapes alone (`warmContext`): one softmax and one context product of
  four query rows over 8,192 keys, which makes every row count's tiles at every alignment, with no image encoded.
- **The tower evaluates after every block and at its output** (`QwenVision.eval_per_block`): a lazy 27-block graph
  also held every block's transposed weights (~1 GB at any size) and more than one block's score sheets. The MLX
  encode bill (`encodeScratchBytes`: 32 MB + 1.3 x one f32 score sheet + 107 KB per patch) covers the per-block peak
  by 1.26x or more at every measured size; `qwen vision ubench` asserts bill >= peak.
- Measured on main `68001a57` plus this change, with `qwen vision ubench`: Sushi-3bpw tower only, random pixels, 5 reps with the lazy and
  per-block arms interleaved, `taskpolicy -a`, GPU lock held. Times are best-of-5 and CONTENDED: a live Qwen server
  was decoding on the same GPU. Peaks were identical across two runs.

  | grid (patches) | image | lazy time / peak | per-block time / peak | old N² bill | bill |
  |---|---|---|---|---|---|
  | 14x14 (196) | small | 18.3 ms / 1013 MB | 23.8 ms / 21 MB | 14 MB | 58 MB |
  | 46x82 (3772) | 1920x1080 at the packs' 1 Mpx bound | 569 ms / 3280 MB | 557 ms / 1225 MB | 2.8 GB | 1621 MB |
  | 68x120 (8160) | 1920x1080 at the 1536² cap | 2169 ms / 9155 MB | 2122 ms / 4923 MB | 13.1 GB | 6446 MB |
  | 96x96 (9216) | the 1536² cap | 2630 ms / 6112 MB | 2640 ms / 6112 MB | 16.6 GB | 8086 MB |

- The served packs ship no processor config, so their bound is the 1,003,520-pixel default: a 1920x1080 screenshot is
  46x82 patches (943 tokens). Only a checkpoint that declares a larger bound reaches the 1536² cap.

## The n-gram table (PLE)

- The loader reads original BF16 n-gram tensors from indexed safetensors shards. Converted packs can also carry a separate `ngram_table.bin`.
- `mx.quantize` packs DENSELY (element i at bit offset `i*bits`, straddling words at 3/5/6 bits; `dequantRow` tested
  at every width) or raw bf16 (bits-16 arm).
- A random read into a cold 32 GB mmap is a serial SSD fault, so `gather` rides a `PrefetchPool`
  and `startWarm` preads the table at load (`SUSHI_NGRAM_WARM=0`).
- A wide prefill gather walks a resident table serially below `PREFILL_PREFETCH_MIN_KV` (256k) and pools past it;
  `QWEN4_PLE_PREFETCH_PREFILL=0|1` forces either arm, and the one-shot `PLE prefill gather:` line names the reason.
- Which arm a wide gather takes is MEASURED on the table, not predicted from RAM: `calibrateArm` reads 128 random rows
  both ways, on DISJOINT sets so neither arm warms the other's pages, before the warm thread faults the table in, and
  takes the pool only when it wins by 20%; SSD and page-cache state determine the choice on each load.
- A pool chosen on a cold table yields to the serial walk only while the table is RESIDENT: once the warm has read every
  byte, each wide gather below the kv gate samples the OS page cache with `mincore` over the first page of each region of
  256 of its own rows (`residentFraction`) and walks serially at or above `RESIDENT_MIN` (99%), else keeps the pool. A
  table the OS evicts again (a 64 GB Mac: ~30 GB of table beside ~48 GB of weights) therefore keeps the pool. The
  `PLE prefill gather:` line names the sampled residency when it decided and is printed again whenever the arm changes.
- `SUSHI_NGRAM_WARM` preads the whole table, and the residency cap (`ngramCacheLimit` = half of RAM) declines any
  table that cannot be held, bf16 or 4-bit (a 32 GB Mac reads the 4-bit table by row). Calibration and residency measurements: [perf-baselines](qwen4-perf.md#ngram-arm).
- A table under the cap is a page-cache claim from `startWarm` to `close` (`page_cache_claim`), billed as GPU memory
  by the hot cache's unnamed budget ([engine-prefix-cache](engine-prefix-cache.md#budget)): wired KV evicts it.
- The n-gram hash's eos is the TEXT config's (`ngram_eos`).
- `SUSHI_NGRAM_BF16_DIR=<hf checkpoint>` serves any pack with the ORIGINAL bf16 n-gram table, so `kld compare`
  isolates the PLE table's cost.

<a id="dflash2"></a>
## DFlash2 drafter (opt-in; legacy MLX only)

`incoai/Qwen3.8-Flash-Next-DFlash2` (Apache-2.0, 5 layers, block 8) drafts a block per round from five trunk taps; the
trunk verifies it in one forward. MTP is the default. On the default **Sushi Cooler** backend, `--drafter` is refused
(`src/arch/flags.zig` `coolerRefusal`: `DFlash2 runs on MLX only`, and `qwen4_cooler.coolerGap` routes `config.dflash.loaded`
off Cooler), so enabling DFlash2 requires opting out to legacy MLX via `--qwen-mlx-engine` or `qwen_cooler: false` (cut in
Sushi 2.0). The drafter runs only when `--drafter <dir>` names it and the
request does not opt out (`--no-drafter`, `enable_drafter:false`); a drafter beside the pack is never loaded and costs no
memory. The boot log says which decodes (`[spec] Qwen3.8-Flash-Next decodes with MTP (DFlash2: --drafter <path>)` or
`(--no-drafter)`, and `... with DFlash2 (2..N rows per round; --drafter outranks MTP, --no-drafter selects it)` per `qwen4_load.zig`). Fetch it with
`hf download incoai/Qwen3.8-Flash-Next-DFlash2 --local-dir <dir>`. It is the generic `Generator.nextDflash` path, not GLM's
native tree.

- **Taps**: the COMPLETED outputs of layers 5, 15, 25, 35 and 45 (zero-based), each the mean over the four hyper-connection
  streams (`CaptureLayers.hc_mean`), 5 x 2560 features. The raw four-stream tensor is the wrong tap (4x the width).
- **Memory**: the drafter loads A8 (8-bit affine) at load; there is no on-disk cache (A4 saved 1.3% of a round). On a
  streamed load its bytes join the trunk in the ledger, so the expert cache is cut from what remains.
- **Serving**: all-sliding drafter (`sliding_serving`: window trim, block tail, cached mask), the path GLM serves. The
  drafter's context grows by the committed taps only.
- **Verify**: ONE batched forward of `[t1, drafts]` with per-position GDN capture; a partial accept rolls GDN, PLE and
  QSA state back through `ssmRollbackFromCapture`, shared with the MTP verify (rows are decode-identical up to 9).
  Greedy DFlash2 output equals greedy serial output byte for byte (`tests/qwen4/test_dflash2_qwen.sh`: seven prompts incl. an image, stream ==
  non-stream, opt-out, a sampled bank at T1.0 / top_p 0.95 / top_k 20, and that a drafter beside the pack is ignored; run on Sushi-2bpw, 2.6bpw, 4bpw and an STQ SPEC1
  pack, and streamed at historical `--ssd-budget-gb 32` — now `--memory-budget-gb` — on 2.6bpw).
- **Rows**: a verify row is bytes, not dispatches (about 3.3 ms per row on Sushi-2.6bpw). The drafter drafts a block of
  `--drafter-max-depth` - 1 (default 8 rows) and the round verifies only as many rows as `dflash_policy.zig` finds worth
  their cost: acceptance of each draft is learned online from the selector's confidence, and the rows are the argmax of
  expected tokens per ladder cost, never below `--drafter-min-depth` (default 2). Prose and thinking settle near 2-3 rows,
  code, JSON and copy take 8. Equal min and max pin one row count.
- **Yield gate**: a request whose DFlash rounds cost more per token than its serial decode (5% margin, after 8 rounds)
  falls back to plain ticks for the rest of the request, and drops the drafter's window with it (the plain tick does no
  tap capture, window append or drafter forward). The serial price is the round-cost table's width-0 cell of the
  request's own context bucket, never a shorter bucket's (a 24k token costs 17.7 ms, a 90k one about 30); without a
  sample the gate asks for `dflash_policy.breakEvenDraftsFor(qwen4_drafter.dflash_cost_ladder, ...)` at the request's MEAN verified rows, never the block's:
  0.42 accepted drafts at 2 rows, 0.69 at 4, 1.40 at 8.
- **Image and video requests**: served by the drafter like text. The target's verify carries the M-RoPE positions (the
  scalar `offset + delta` RoPE past the position table, as every decode and MTP verify does), so exactness never reads
  the drafter's positions; the drafter keeps a 1-D sequential position over its sliding window, and the tapped hiddens of
  image rows enter its context like any other row. On a DFlash2 server a request is DFlash2 or plain ticks, never MTP.
- **Bill**: `dflashRequestBytes` (window x 4 + tap and encoder rows of one prefill chunk + 64 MiB) joins the request
  bill in the commit that loads the drafter; the weights join the load bill.
- **Lessons**: an accepted-per-round floor that is right for a dense 27B target disabled rounds that beat serial here
  (1.8 drafts against 1.37 needed at 4 rows): gates compare ms per token. A fixed 4-row block lost to MTP at 4k and 128k;
  adaptive rows won 6-20% on Sushi-2.6bpw at every rung and tie on Sushi-4bpw, where novel prose runs 11% under MTP
  (numbers and settings: [qwen4-perf](qwen4-perf.md#dflash2)). That is why MTP stays the default.

## Context extension (YaRN)

- The native window is 262,144. A config that declares `rope_parameters.rope_type: "yarn"` (`factor`,
  `original_max_position_embeddings`) is read whole by `parseYarnRopeParameters`; the Sushi packs ship ×4 (1,048,576).
  Qwen is the only served arch whose RoPE reads YaRN (`Facts.reads_yarn`).
- **`yarn_factor` ("1", "2", or "4") is the per-model setting** (`model-settings.json`, Models page "Context extension").
  Unset, the model's own `config.json` rules. Set to `"1"` (also accepted as `1`, `"off"`, or `"native"` in
  `model-settings.json` and `/v1/settings`, canonicalized to `"1"`), the config is parsed with
  `{"text_config":{"max_position_embeddings":native,"rope_parameters":{"rope_type":"default"}}}` merged in so a pack
  that ships YaRN resets to native RoPE and its `native` window (e.g. 262,144 instead of 1,048,576). Set to `"2"` or
  `"4"`, the config is parsed with `{"text_config":{"max_position_embeddings":native×N,"rope_parameters":{"rope_type":
  "yarn","factor":N,"original_max_position_embeddings":native}}}` merged in
  (`model.yarnOverrideDoc`; a flat config gets the same keys without `text_config`). `native` is the config's
  `original_max_position_embeddings` when it already declares YaRN, else its `max_position_embeddings`, so a factor
  never stacks on a factor: ×2 on a Sushi pack gives 524,288, not 2,097,152. The use is turning off a pack's built-in
  YaRN (`"1"` / Off (native)) to keep the native window, or extending the BF16 source (`rope_type: default`) and custom
  packs that kept the native window.
- **One parse decides it**: `model.parseConfig` (load) and `model.parseConfigText` (the discovery stub's advertised
  `context_cap` and `context_length`) both read the saved factor through `model_settings.yarnFactorOf`, so they cannot
  disagree. `--config-overrides` merges AFTER the per-model overlay and wins key by key; when it names `rope_parameters`
  or `max_position_embeddings`, `/v1/settings` reports `yarn_factor` locked by `--config-overrides`.
- `ctx_size` follows the window: a save that would leave it above the window under the resulting factor is refused, and
  a file already there fails the load by name ([server-lifecycle](server-lifecycle.md#settings)).
- A factor saved for an arch that does not read YaRN is refused by the settings API with the reason, and ignored with
  one `[model-settings]` line if a hand-edited file holds it.
- **The prefix cache is keyed by it**: `disk_placement.modelFingerprintFor` hashes the applied factor beside the global
  `--config-overrides`, so cached KV from one RoPE is never restored under another; with no factor the fingerprint is
  the old one.
- `sushi kld` stamps the RoPE it ran with into `baseline.json` and prints it; `compare` prints the teacher's beside the
  student's ([quality-kld](quality-kld.md#the-tool)).
- Extension can lower quality on short prompts, and the longer window needs more KV memory; the page says both.

<a id="drop-expert"></a>
## Expert drop (`--drop-expert n`)

A quantized pack whose experts stream takes `--drop-expert n` as DeepSeek does
([dsv41-arch](dsv41-arch.md#drop-expert)): the `n` least-used experts of each of the 48 routed layers, by the pack's
`expert_usage.json`, are never read, billed, cached or picked. The BF16 checkpoint refuses it (its fused banks are read whole).
- **Router.** The softmax router adds `Engine.dropMask` (0, or -inf on a dropped expert, in the logits' dtype) to its
  logits before the top-k; it renormalizes over its picks, so the kept picks and their weights are the unmasked ones.
- **Rate groups.** Each layer's smallest groups (5 to 11 experts) are its least routed, so a plain ranking empties them
  past a drop of 24; the drop keeps each group's most-used expert instead ([engine-expert-streaming](engine-expert-streaming.md)).
- **MTP.** The head's layer is past the list and keeps every expert.
- **The list.** The STQ 2.75 pack's file maps the imatrix calibration's routed rows (source order) to the pack's rate-group
  order by router rows. Its counts are flat: 16 kept experts a layer hold about a tenth of the routed rows, so such a drop
  reads decode speed at the served shapes on a box the whole pack does not fit, never quality.
- The contract's drop cell holds a Cooler load dropping three quarters of the tiny STQ pack's experts to the MLX load's tokens.
- **M1 Max 32 GB decode** (STQ 2.75, `--drop-expert 496 --ssd-budget-gb 12` — historical flag, live loads use `--memory-budget-gb`, 4k code rung, 256 tokens, no MTP, one
  load an arm): MLX 30.3 tok/s, Cooler 28.2 on eba96e6d and 29.3 once the resident route stopped handing each layer's
  pass over (52 command buffers a forward to 12, GPU idle 2.2 to 1.2 ms, host CPU 8.7 to 6.2 ms a token).

## On Sushi Cooler

- **Which loads**: an STQ pack (STQ experts, an affine or STQ trunk) and the BF16 checkpoint run on **Sushi Cooler** by
  default on **`static_bill`** (`bills.ledgerArch`, load-fixed `static_prefill_chunk`); any other pack runs on MLX with
  the reason in its `[qwen4] forwards:` load line (`qwen4_cooler.coolerGap`, asked by `cooler_side.sideOf`). Legacy
  `--qwen-mlx-engine` and the model's `qwen_cooler: false` setting keep it on MLX (opt-out removed in Sushi 2.0).
- **What it refuses by name**: `--drafter` (DFlash2 runs on MLX only), as every Cooler load does
  (`src/arch/flags.zig` `archFlagRefusal` / `coolerRefusal`, after the arch's own refusals).
- **Vision**: the tower runs on the load's side (`QwenVision.own`): on Sushi Cooler every op takes the engine's stream
  and gives MLX's bytes (requantized and bf16, asking nothing of MLX), its requantize kernels made under the load's
  lifted seal; the patch arrays and spans take its stream (`ownStream`).
- **Formats** (`qwen4_cooler.Format`): an STQ pack and the release's BF16 checkpoint (resident by default with the PLE
  n-gram table left on SSD via sharded pread, or streamed under `--memory-budget-gb`, through the engine's `gather_mm`,
  with the loader's gate/up split, norm fold, and conv transpose). Affine and MXFP4 packs keep MLX, refused by name.
- **Rows**: a Cooler load joins as many decode rows as on MLX (`qwen4_sched.coolerRows` = `rowCap`, 8 on a
  non-streamed pack), each row its solo request's tokens (the contract's rows test, `qwen4_contract.greedyRows`).
- **A conversation's KV stays in RAM for its next turn only with `--prefix-cache-mem`**: the RAM tier then keeps one
  session for each request the load runs at once (`session_floor`), parked on the ledger and given up to admission
  least recently used first ([engine-prefix-cache](engine-prefix-cache.md#ssd-first)), and a next turn takes its
  entry by move. Without the flag every turn restores its whole KV from the SSD tier; turning retention on by
  default is the owner's call.
- **The contract** (`src/cooler_contract_test.zig`, fixture `QWEN4_STQ_TINY` on the served geometry, head dim 256):
  owned weights, no MLX call in a request or the unload, MTP rounds saying greedy's tokens, every checked failure of a
  load or a request freed, and an unload that gives back everything.
- **Closures**: a Cooler load compiles none; each chain runs op by op, MLX's unfused bytes (the f32 GDN gate's compiled
  kernel sits a few ulps from that chain).

<a id="looped-reasoning"></a>
## Looped reasoning (Cooler-native)

Flash-Next supports Cooler-native looped reasoning (`qwen4_flags.supports_loop = true`) for
`Looped-Qwen3.8-Flash-Next` adapter bundles (`loop_adapter_mlx.json` + `loop_adapter_mlx.safetensors`,
`format == "mlx_serve_looped_qwen4_exp_v1"`). An adapter beside the pack (`<model-dir>/loop/`) is auto-discovered
when `--loop` or per-model `loop: true` is set, or pointed to explicitly via `--loop <dir>` / `--loop-depth <T>`.
When loop is inactive or `depth == 1`, execution takes a zero-overhead `T = 1` bypass (bit-exact stock; `0 B`
extra slot state and unchanged static bills).

- **Validated schemas**: `qwen4_loop.zig` (pure MLX-free, host-tested) verifies SHA-256 against
  `loop_adapter_mlx.safetensors`, `tensor_count`, exact shapes, dtypes, and finiteness for both `default_t2`/`default_t3`
  (`mul_ref_rms` + `core_exit` + `global` LoopCD, gracefully ignoring optional `dflash_bridges.*` tensors) and
  `sft_v21_t3` (`rms_match` + `layer_tap` + `per_stream` LoopCD, optional `float16` adapter weights on a `bfloat16`
  model, and `coda_gate_lora_rank == 0`). Depths above `num_passes` clamp pass-indexed weights to `num_passes - 1`.
- **Zero-new-kernel fused execution (`+0 B` `sushi.metallib`)**:
  - `FourStreamWorkspaceEntry`: load time reorders `entry_a_t` rows once from `[ns_0..ns_{hc-1}, na_0..na_{hc-1}]`
    to interleaved `[ns_0, na_0, ...]` transposed to `[r, 2*hc*D]` and splits `entry_b_t` to `[hc, r, D]`; runtime
    runs `loop_ops.entryNormConcat` -> `loraDown` -> `entryUpMix` with zero intermediate `delta` buffer.
  - `GroupedCrossPassMixer`: load time transposes `mix_a_t` to `[r, hc*D]` and splits `mix_b_t` to `[hc, r, D]`;
    runtime runs `loop_ops.rmsNormOnePlus` -> `loraDown` -> in-place `loop_ops.crossUpMixInto` (reusing existing
    `OP=2`), reading either previous core exit (`core_exit`) or previous pass's per-layer tap (`layer_tap`).
  - **All 13 pre-folded LoRA targets** (`scale = 1.0`, `.sushi` rounding) across core passes `1..num_passes-1` and
    coda layers `core_end..core_end+coda_lora_layers`: GDN `in_proj_{qkv,z,a,b}` + `out_proj`, QSA `{q,k,v,o}_proj`,
    MoE router **`mlp.gate.lora_proj`** (added onto router logits before top-k), and `mlp.shared_expert.{gate,up,down}_proj`.
    Shared-input targets stack into one `loop_ops.loraDown` per group (`qkv+z+a+b`, `q+k+v`, and `mlp.gate+shared_gate+shared_up`)
    plus in-place `loraUpAddInto`.
  - **LoopCD-Hidden**: `loop_ops.loopCdHiddenMode` runs at the final core exit honoring `loop_cd_rms_mode`
    (`.global` / `.per_stream`), `loop_cd_ref` (`.prev` / `.first`), and per-row `thinking_mask: u32` across joined
    multi-row decode (`forwardQwen4DecodeRows`), short-circuiting with 0 dispatches when `omega == 0` or `mask == 0`.
  - **D97 sealed pool**: `LoopRuntime.warmPipelines` pre-warms all loop PSOs (including cross-dtype F16-on-BF16 and
    F32-base router LoRA PSOs) before `core.seal()` for `0` late pipelines and `0` `PlanEscape`.
- **Extra-pass hybrid state, billing & prefix-cache isolation**:
  - Core layers `[core_start, core_end)` keep heap-allocated `LoopLayerExtra` slots (`(depth - 1) * core_len` GDN
    recurrent + QSA KV/history slots; `null` = 0 B when off) on `QsaEntryAccel`, rolled back alongside pass-0 state
    during MTP partial-accept verify via `rollbackQsaAux`.
  - `qwen4_bill.zig` bills extra-pass GDN fixed state, extra-pass QSA KV/history per-token rates, and adapter
    residency (`qwen4_load.residentLoadBytes`); stock `T = 1` bills stay bit-exact.
  - `qwen4_prefix.zig` salts the SSD namespace with `LoopKey{ depth, digest }` (`diskLayoutKey`) and packs/unpacks
    extra-pass GDN and QSA KV/history states on RAM and SSD (`DiskTier`) checkpoints (`captureCheckpoint`), keeping
    `T = 1`, `T = 2`, `T = 3`, and distinct adapters isolated while preserving multi-turn prefix reuse.
  - Streamed packs publish the expanded visit schedule via `expert_stream.setVisitSchedule`.
- **Refusals**: `qwen4_flags.refusal` rejects `--loop` combined with legacy MLX (`--qwen-mlx-engine` /
  `qwen_cooler: false`), non-Cooler formats, `--drafter`, or `--tp`.

## Oracle and fixtures

- `tests/qwen4/dump_qwen4_exp_fixtures.py` is the oracle dumper. HF `hidden_states[i]` is the INPUT of layer i: compare
  layer-i output with stream_{i+1}.
- The converters, allocators and imatrix drivers live in the private converter repo; the format they owe us is
  [pack-format](pack-format.md).
- **Ties**: a tiny MoE oracle ties everywhere and the tie RATE is scale-invariant (relu leaves exact-zero block
  scores). The fixture dumps the reference's OWN margins; `Qwen4Ties` acquits under 3% by those, never by our
  output. Selection coverage for a k < E fixture is the MTP head's one MoE layer (`--topk 2`, `route_gap`).

## Packs on this box

| pack | directory under the models root | notes |
|---|---|---|
| Sushi 2bpw | `Qwen3.8-Flash-Next-Sushi-2bpw` | served, 48 GB tier (32 GB streamed) |
| Sushi STQ 2.75bpw | `Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw` | served, 64 GB tier, the default `qwen3.8-flash-next`; pack revision 2.0 (6-bit STQ trunk) since 2026-11-06 |
| Sushi 4bpw | `Qwen3.8-Flash-Next-Sushi-4bpw` | served, 96 GB tier |
| affine 4/8 control | `Qwen3.8-Flash-Next-MLX-Serve-mixed-4-8bit` | the control column in every table |
| bf16 source | `Qwen/Qwen3.8-Flash-Next` | the KLD teacher; streams (335 GB) |

Bytes read per decoded token on the MCG K3 pack: trunk 4.01 GB (affine-8), lm_head 0.66, routed 0.91 = 5.58 GB,
a 107 tok/s ceiling at 600 GB/s against 61.8 measured (58%). Numbers and their sources: [perf-baselines](perf-baselines.md).
