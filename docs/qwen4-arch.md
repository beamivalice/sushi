# Architecture: Qwen3.8-Flash-Next (`qwen4_exp`) & Qwen4-MoE (`qwen4_moe`)

How the engine serves Qwen3.8-Flash-Next (`qwen4_exp`) and Qwen4-35B-A3B (`qwen4_moe`): the blocks around the GDN+MoE
trunk, shared module state, Sushi Cooler execution, looped reasoning, vision, PLE, and the oracle contract. Read this
before touching `forwardQwen4With`, `src/qwen4/qwen4_exp.zig`, or `src/hc_prefill.zig`.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [engine-exl3-experts](engine-exl3-experts.md),
[engine-expert-streaming](engine-expert-streaming.md), [engine-mtp](engine-mtp.md),
[qwen4-qsa-long-context](qwen4-qsa-long-context.md), [qwen4-perf](qwen4-perf.md),
[qwen4-kld](qwen4-kld.md), [perf-baselines](perf-baselines.md), [quality-kld](quality-kld.md).

## The model

`src/qwen4/arch.zig` serves `qwen4_exp` (**Qwen3.8-Flash-Next**: 125B-A6B MoE + 51B n-gram PLE table + 4B MTP head;
48 layers, 512 routed experts, top-k 10, hidden 2560, expert intermediate 640) and `qwen4_moe` (**Qwen4-35B-A3B**:
hidden 2048, GQA 8). Dispatch is on `config.json` `model_type`. Around the GDN+MoE trunk sit three additions:
4-stream hyper-connections, layer-1 n-gram PLE, and QSA sparse attention past 2048 tokens.

Served STQ/EXL3 packs and the BF16 checkpoint default to **Sushi Cooler** (`static_bill` + `bills.ledgerArch`,
[On Sushi Cooler](#on-sushi-cooler)). Legacy `--qwen-mlx-engine` / `qwen_cooler: false` (removed in Sushi 2.0), pure
affine/MXFP4 packs, and `--drafter` DFlash2 loads fall back to MLX via `qwen4_cooler.coolerGap`.

## Code map

| File | Role |
|---|---|
| `src/qwen4/qwen4_forward.zig` / `qwen4_common.zig` / `qwen4_attn_kernels.zig` / `qwen4_attn.zig` / `qwen4_moe.zig` / `qwen4_mtp.zig` / `qwen4_plan_exec.zig` / `qwen4_plan.zig` / `qwen4_hc.zig` / `qwen4_qsa*.zig` | Trunk coordinator (`forwardQwen4With`, decode/verify/batched rows, packed multi-prompt prefill `forwardQwen4PrefillRows`) over strict acyclic leaves (enforced by `qwen4-forward-leaf-import` lint): diagnostics/stand-ins/trace/closures/YaRN (`qwen4_common.zig`), QK-norm+RoPE Metal kernels & SDPA splits (`qwen4_attn_kernels.zig`), gated full attention & joined projections (`qwen4_attn.zig`), MTP/dense MoE & deferred streamed rollback (`qwen4_moe.zig`), plan execution handle (`qwen4_plan_exec.zig`), native MTP head & draft rerank (`qwen4_mtp.zig`), hyper-connections + PLE (`qwen4_hc.zig`), and the 4-tier acyclic QSA DAG (`qwen4_qsa_state` → `qwen4_qsa_select` / `qwen4_qsa_gather` → `qwen4_qsa_attn` → `qwen4_qsa`, cross-tier tests in `qwen4_qsa_test.zig`) |
| `src/trunk.zig` / `src/trunk_ops.zig` / `src/trunk_moe.zig` / `src/trunk_kernels.zig` / `src/model_handle.zig` | Shared `Trunk`, `ForwardCtx`, arch dispatch; EXL3 MoE = `moeExl3`; `KVCache` (`src/kv_cache.zig`), `SSMCache` (`src/ssm_cache.zig`) |
| `src/qwen4/qwen4_state.zig` | `State` in `Trunk.arch_state.qwen4` (n-gram model, mixer, MTP head, QSA consts/pooled rope, GDN constants, compiled closures, persistent SSM group; `State.init`) and `Ctx` in `ForwardCtx.arch_ctx.qwen4` (M-RoPE table, QSA mask/blocks/arms, head entry, pending PLE rows, stream capture) |
| `src/qwen4/qwen4_exp.zig` | Host PLE: n-gram hash (splitmix multipliers, per-head primes, EOS-segment shifts) + direct `F_NOCACHE=1` `ngram_table.bin` / sharded BF16 row gather (2/3/4/5/6/8-bit or raw BF16) over shared `engram_store.BatchPool` and `RowCache` |
| `src/hc_prefill.zig` | Fused hyper-connection norm/mix prefill kernels (chunk width as a scalar input, never a template; also serves `B=17..64, S=1` batched decode on NAX) |
| `src/qwen4/qwen4_offload.zig` / `qwen4_slab_layout.zig` | Cooler SSD KV-offload runtime bridging `MTLSharedEvent` sync (`src/tensor/api.zig`) with `kv_offload.Manager`: one contiguous 16 KiB-paged `MTLStorageModeShared` slab pool shared across trunk QSA, MTP head, and Looped extra-pass QSA layers with a `W_INFLIGHT = 32` remapped-block indirection ring (`endRequest` always closes the offload session and clears slot/MTP state even on commit error; `qwen4_plan.envelopeKeyForOffload` keys on `lookahead_k`, `lookahead_rows`, and `mtp_layer_ord != null`) |
| `src/trunk_stq.zig`, `src/exl3/trunk.zig` | Trellis trunk banks: loader (`load`), one-launch stacking (`fuse`, `sharedProject`), and matmul (`exl3/trunk.zig`, re-exported by `trunk_stq`) |
| `src/mtp.zig`, `src/qwen4/qwen4_cost_profile.zig` | Shared MTP machinery (depth caps, coarse draft rerank, cost profiles); head in `qwen4_mtp.zig`, STQ/G17 cost surfaces and pack fingerprint in `qwen4_cost_profile.zig` ([engine-mtp](engine-mtp.md)) |
| `src/qwen4/qwen4_load.zig`, `src/qwen4/qwen4_sched.zig`, `src/qwen4/arch.zig` | Load hooks (PLE-excluded resident BF16 billing, PLE placement, verify warm-up, fused BF16 key map/delta norms), scheduler hooks (joined row caps, packed prefill, prefix flush), and kernel arms (`kernels`) |
| `src/qwen4/qwen4_loop.zig` / `qwen4_loop_rt.zig` / `qwen4_loop_test.zig` | Cooler-native looped reasoning: MLX-free `mlx_serve_looped_qwen4_exp_v1` loader & SHA-256 validator (plus optional `folded_trunk.safetensors`), fused GPU runtime (`+0 B` metallib over `src/tensor/loop_ops.zig`), and GPU parity tests |
| `src/qwen4/qwen4_bill.zig` / `qwen4_bill_test.zig` / `qwen4_bill_live_test.zig` | Static-ledger terms, host-tier bill tests (QSA mask/sheet/history, MTP head, long-context admission), and live-memory checks |

<a id="trunk-rules"></a>
## Trunk rules

- **Trunk layout**: 4 hyper-connection streams (`hcRead`/`hcWrite`, norms folded by converter), n-gram PLE at layer 1
  (host gather from `ngram_table.bin`, never resident), QSA sparse attention past 2048 tokens (`qsaMask`),
  `hyper_connection_mixer` replacing `model.norm`. The residual stream is BF16; the f32 fixture is the math oracle
  (`QWEN4_STREAM_F32=1`).
- **Module state is read-only**: text slots batch-decode with prefix cache ON. A resident pack runs slots as rows of
  one forward (`forwardQwen4DecodeRows`), each byte-identical to its solo tick; a streamed pack uses padded
  `forwardMoeBatchedDecode`. Text-only resident Cooler loads also pack multiple short queued prompts into one joint
  chunk (`qwen4_sched.packedPrefillEligible` → `forwardQwen4PrefillRows`). Vision (Qwen3-VL tower, `model.visual.`
  prefix) decodes serially; a streamed load carries it only under `--vision` ([engine-expert-streaming](engine-expert-streaming.md#vision)).
- **Deferred PLE leaf**: filled before anything evaluates the graph build ([engine-mtp](engine-mtp.md#ple-defer)) so
  host token reads never serialize graph construction with the GPU.
- **Decode & prefill kernels**:
  - Fused HC read is latency-bound (`hcWrite` defers into the next read); on M1/SIMD 8-bit HC decode routes to
    `sushi_hc_read_{n8,d8,u8}` ([qwen4-perf](qwen4-perf.md#qwen4-hc-fast8)). HC + GDN prefill fusions take chunk width
    as a scalar input.
  - Each of the 36 GDN layers folds norm-gate (and `conv_in` for verify) into one recurrence dispatch across `S = 1..9`
    (`gdn_decode.MAX_SEQ = 9`): `S = 1` runs `gdn_decode.stepFoldDecode` (`sushi_gdn_decode_fold`), `S = 2` (default
    `gdnVerifyFoldFor` capture) runs `gdn_decode.stepFold` (`sushi_gdn_verify_fold` with `state_seq`), and `S = 3..9`
    runs `gdn_decode.stepFoldNocap` (`sushi_gdn_verify_fold_nocap` with `spec_replay`), keeping `gdn_decode.step` +
    separate norm-gate as fallback.
  - Full-attention Q/K norm and RoPE run in one kernel at every width (`fusedQkNormRope256`); only M-RoPE image chunks
    compose. Details: [engine-kernels](engine-kernels.md).
  - **Prefill producer → `int8` fusion (NAX + INT8)**: where every downstream consumer shares an affine/FP8/MXFP8
    `PreQuantPlan`, `sushi_qwen4_hc_mix_int8`, `sushi_gdn_normgate_int8`, `sushi_qwen4_attn_gate_int8`,
    `swigluDownPreQuant`, and MTP `pre_norm_emb -> int8` emit `(xq, xs)` directly without BF16 intermediates
    (`src/qwen4/metallib.zig`, keyed by `int8_nax_flags` in `qwen4_plan.zig`, credited in `qwen4_bill.zig`).
- **Per-tensor trunk storage** ([pack-format](pack-format.md#qwen4-stq)): each projection is either an affine/dense
  `(w, s, b)` triple or a trellis bank (`w` U16 `[1, in/16, out/16, n]`, F16 scales `s`/`b`); `Trunk.qmatmul` dispatches
  by `w`'s dtype so mixed packs serve seamlessly. Narrow tensors (GDN `a`/`b`, router, HC mixes) and the embedding
  stay affine.
  - **Exact multi-row rounding**: trellis projections pass `project_rows.Mode.exact` (one arm per machine up to 8 rows:
    NAX or SIMD, [engine-exl3-experts](engine-exl3-experts.md#dense-linears)) so batched ticks, MTP verify blocks, and
    serial ticks agree bit-for-bit on that arm. Chunks past 8 rows take the sorted GEMM.
  - **Stacked launches**: `q/k/v`, GDN `qkv/z`, shared-expert `gate/up`, and dense `gate/up` load as one bank each
    (`stackProjs`). `Trunk.initTrunk` consumes stored banks from the weight map (held once), so a second `initTrunk`
    needs a fresh map.
  - **Joined rows (up to 64 on NAX Cooler)**: `qwen4_sched.coolerRows` / `rowCap` scale with `hwJoinedRowsMax()`
    (**64** on M5 NAX, **16** on SIMD; legacy MLX stays capped at `MLX_JOINED_MAX_ROWS = 16`, while
    `qwen4_common.joinedMaxRows` allows 64 on NAX Cooler / 32 on SIMD Cooler / 16 on legacy MLX; `HC_FUSED_MAX_ROWS = 64`
    on NAX, `HC_FUSED_SIMD_MAX_ROWS = 32` on SIMD, and EXL3 trellis joined rows on SIMD cap at `ROWS_SMAT_MAX = 16`).
    Contiguous unstacked `.trellis` linears (`fa.o`, `la.out`, `la.ab`, `mw.shared_down`, `head.linear`) route
    `17..32` rows through precompiled `projectRowsI8` (`sushi_exl3_dense_row32_i8` inside `GemmScope`) and chunk
    `33..64` rows via BF16 NAX (`projectRowsChunked`); stacked banks chunk via `projectRowsSegmented`; affine packs use
    Cooler `mtp_qmv.matmul` (`2..64` rows). MTP-only fixed rings in `qwen4_plan_exec.zig` stay decoupled at
    `max_mtp_joined_slots = 16` unless `max_concurrent > 16`.
  - **Coarse draft rerank**: `buildRerankCoarse` / `rerankShortlistRow` (`src/mtp.zig`, invoked by `qwen4_mtp.zig`)
    builds and rescores a 3-bit/gs64 coarse draft head for both dense BF16 `lm_head` and 4D STQ trellis `lm_head`
    (`requantizeStqRows` + `rescoreStqTop32`, zero new Metal kernels), falling back to `fullReadoutArgmax` when
    declined ([qwen4-perf](qwen4-perf.md#qwen4-stq-rerank-prior)).
  - Load logs `[trunk-stq] N trellis projections (M stacked), lm_head trellis|affine; <codebook> window W`.
- **GDN `KVCache.step`**: 0 forever ([engine-kv-cache](engine-kv-cache.md#gdn)).

<a id="vision-tower"></a>
## Vision tower

- **Requantized at load** (`QwenVision.init`, `quantGroupAtLoad` in `src/qwen4/qwen_vision.zig`): packs ship the
  Qwen3-VL tower in BF16 (333 tensors, 897,862,112 B). At load, the 81 block matrices (`attn.qkv`, `attn.proj`,
  `mlp.linear_fc1`) and both merger matrices convert to MLX affine 8-bit (group 128 for widths 1152/4608, else 64) and
  the BF16 copies are freed; 4304-wide `mlp.linear_fc2` (27 matrices, 268 MB), patch Conv3d, position table, norms, and
  biases stay BF16. Held weight total drops to **597,327,776 B** (billed by `indexedResidentSplit`). `--vision-bf16`
  keeps the tower BF16 as stored. Against BF16 on a 40×64 grid (640 tokens): merger cosine 0.99950, encode time tied
  (~211 ms, transient peak 0.918 GiB).
- **Ownership**: every array of a tower load or encode has a single owner on every error path; video groups are freed
  by one `defer`.
- **Chunked attention**: scores `ATTN_QUERY_ROWS = 512` query rows at a time (`[heads, 512, N]` f32 sheets, never
  `[heads, N, N]`), byte-identical to whole-sheet attention.
- **Billing & Cooler execution**:
  - On Sushi Cooler (`EngineHeld`), buffers are billed per pool size class (attention step + MLP buffers +
    `BILL_MARGIN_BYTES`), dropping a 1536² image (9,216 patches) from 22.8 GB billed / 11.6 GB held to **1.90 GB billed
    / 0.91 GB held** (and faster: 2,280 ms vs 2,498 ms). Static-bill loads run vision encodes in the pre-sized static
    arena (`qwen4_encode_plan`); unplanned Cooler encodes install `mlx.engine.budget(scratchOf(...))` inside
    `QwenVision.forward` (`qwen4_flags.serve` defines no `enterVision` hook).
  - On legacy MLX, `QwenVision.eval_per_block = true` evaluates after every block so `encodeScratchBytes` (32 MB +
    1.3× one f32 score sheet + 107 KB/patch) bounds the peak by ≥1.26× (1.62 GB at 1080p 1 Mpx / 46×82 patches; 8.09 GB
    at 1536² / 96×96 patches). Served packs ship no processor config and default to the 1,003,520-pixel bound.
  - Resident Cooler weights bill requantized matrices at pool size classes (`quantizedHeldBytes`) and all other tensors
    as page-rounded mappings; channels-last patch embedding replaces the raw copy.
  - `QwenVision.warmEngine` (via `qwen4_media.initTower`) warms one block at 4, 16, 60, 64, 256, 1020, and 1024 patches,
    a 2-group video, and `warmContext` (4×8192) before seal so any image or video grid compiles 0 late pipelines.

## The n-gram table (PLE)

- `mx.quantize` packs densely (element `i` at bit offset `i * bits`, straddling words at 3/5/6 bits; `dequantRow`
  tested at every width) or raw BF16 (bits-16 arm).
- Opened tables (`NgramTable.open`, `openBf16`, `Bf16NgramStore.open` in `src/qwen4/qwen4_exp.zig`) use
  `engram_store.openUncachedFd` (`O_RDONLY` + `F_NOCACHE=1` + `F_RDAHEAD=0`, zero `mmap` VMA) and serve gathers via
  shared `engram_store.BatchPool` backed by a scan-resistant 8-way `engram_store.RowCache` (headroom-tiered via
  `engram_store.default_single_table_tiers`: 0 rows under 32 GiB, 256K / 512K / 1M rows at 32 / 64 / 128+ GiB, billed
  in `residentExtra`). Both `qwen4_moe` and `qwen4_exp` with PLE expose [row settings](usage.md#engram-settings).
- When RAM holds the table plus 32 GiB headroom, the loader can `mmap` and warm the OS page cache, suppressing
  `RowCache`; downgrading back to direct `pread` restores the resolved cap. `QWEN4_PLE_PREFETCH_PREFILL=0` forces
  serial `pread`.
- The n-gram hash uses the text config's EOS (`ngram_eos`) and enforces `MAX_NGRAM_VOCAB_BASE = 1 << 30` (plus signed `i64` row/offset bounds). `SUSHI_NGRAM_BF16_DIR=<hf checkpoint>` overrides any pack
  with the original BF16 n-gram table so `sushi kld compare` isolates PLE quantization cost.

<a id="dflash2"></a>
## DFlash2 drafter (opt-in; legacy MLX only)

`incoai/Qwen3.8-Flash-Next-DFlash2` (Apache-2.0, 5 layers, block 8) drafts a block per round from five trunk taps via
the generic `Generator.nextDflash` path. MTP is the default. **Sushi Cooler refuses `--drafter`**
(`src/arch/flags.zig` `coolerRefusal` and `qwen4_cooler.coolerGap`), so DFlash2 requires opting out to legacy MLX via
`--qwen-mlx-engine` or `qwen_cooler: false` (removed in Sushi 2.0). A drafter beside the pack is ignored unless
`--drafter <dir>` is passed (and not disabled by `--no-drafter` / `enable_drafter: false`).

- **Taps**: completed outputs of 0-based layers 5, 15, 25, 35, and 45, mean-pooled across the 4 HC streams
  (`CaptureLayers.hc_mean`, 5 × 2560 features).
- **Memory & billing**: loaded as A8 at load (no on-disk cache); `dflashRequestBytes` joins the request bill and
  weights join the load bill (cutting streamed expert cache on streamed loads).
- **Serving & verify**: all-sliding drafter (`sliding_serving`); target verifies `[t1, drafts]` in one forward with
  per-position GDN capture and `ssmRollbackFromCapture` on partial accept (greedy output byte-identical to serial;
  `tests/qwen4/test_dflash2_qwen.sh`). M-RoPE image/video requests work identically (drafter keeps 1-D sequential
  positions over its sliding window).
- **Adaptive rows & yield gate**: `dflash_policy.zig` selects verify width in `[--drafter-min-depth, --drafter-max-depth]`
  (defaults 2..8) maximizing expected tokens per ladder ms. After 8 rounds, requests costing >5% more ms/token than
  the context bucket's serial price (or missing `dflash_policy.breakEvenDrafts` at mean verified rows) drop to plain
  ticks. See [qwen4-perf](qwen4-perf.md#dflash2) for why MTP remains default.

<a id="context-extension-yarn"></a>
## Context extension (YaRN)

- Native window is 262,144. Configs declaring `rope_parameters.rope_type: "yarn"` (`factor`,
  `original_max_position_embeddings`) are read by `parseYarnRopeParameters`; Sushi packs ship ×4 (1,048,576). Qwen is
  the only served arch with `Facts.reads_yarn`.
- **`yarn_factor` (`"1"`, `"2"`, `"4"`)** is the per-model setting (`model-settings.json`, Models page "Context
  extension"). Unset uses `config.json`; `"1"` (or `1`/`"off"`/`"native"`, canonicalized to `"1"`) resets to native
  RoPE and `native` window; `"2"` / `"4"` merges `yarn` over `native` (`model.yarnOverrideDoc`) so factors never stack.
- **Single parse & cache isolation**: `model.parseConfig` and `model.parseConfigText` both apply `model_settings.yarnFactorOf`;
  `--config-overrides` merges after and locks `yarn_factor` in `/v1/settings` when naming `rope_parameters` or
  `max_position_embeddings`. `ctx_size` above the resulting window is refused. `disk_placement.modelFingerprintFor`
  hashes the applied factor so prefix-cache KV never crosses RoPE factors. `sushi kld` stamps and prints the active
  RoPE ([quality-kld](quality-kld.md#the-tool)).

<a id="drop-expert"></a>
## Expert drop (`--drop-expert n`)

Quantized streamed packs accept `--drop-expert n` ([dsv41-arch](dsv41-arch.md#drop-expert)): the `n` least-used experts
per layer (from `expert_usage.json`) are never read, billed, cached, or picked (BF16 checkpoints refuse it).

- **Router**: softmax router adds `Engine.dropMask` (`0` or `-inf`) to logits before top-k and renormalizes over kept
  picks. Each rate group keeps at least its most-used expert so small groups never empty. The MTP head keeps all
  experts.
- **Usage profile**: `expert_usage.json` counts are flat (16 kept experts hold ~10% of routed rows), so extreme drops
  serve as a speed probe on small-RAM hosts rather than a quality recipe.

<a id="on-sushi-cooler"></a>
## On Sushi Cooler

- **Supported formats** (`qwen4_cooler.Format`): **STQ** (`.std1`/`.spec1`/`.pair1`), **EXL3** (`.mcg`/`.mul1`), and
  the **BF16** checkpoint (resident with PLE on SSD via sharded `pread`, or streamed via `--memory-budget-gb` using
  engine `gather_mm`). Pure affine and MXFP4 packs keep MLX. All Cooler loads run on **`static_bill`**
  (`bills.ledgerArch`, load-fixed `static_prefill_chunk`). Legacy `--qwen-mlx-engine` / `qwen_cooler: false` is removed
  in Sushi 2.0.
- **Refusals**: `--drafter` (DFlash2 runs on MLX only; `src/arch/flags.zig` `coolerRefusal`).
- **Vision**: runs on the load's side (`QwenVision.own`, `ownStream`) with zero MLX calls during requests.
- **Joined rows**: up to `hwJoinedRowsMax()` (**64** on M5 NAX, **16** on SIMD; `qwen4_sched.coolerRows`), each row
  matching solo greedy tokens (`qwen4_contract.greedyRows`).
- **Prefix retention**: RAM retains one live session per concurrent slot (`session_floor`) only with
  `--prefix-cache-mem`; without it, every turn restores KV from the SSD tier
  ([engine-prefix-cache](engine-prefix-cache.md#ssd-first)).
- **Closures & contract**: Cooler compiles no MLX closures (runs op-by-op). `src/cooler_contract_test.zig` (fixture
  `QWEN4_STQ_TINY`, head dim 256) pins owned weights, zero MLX calls in requests/unload, MTP == greedy tokens, error
  cleanup, and clean unload.

<a id="looped-reasoning"></a>
## Looped reasoning (Cooler-native)

Both `qwen4_exp` and `qwen4_moe` support Cooler-native looped reasoning (`qwen4_flags.supports_loop = true`) for
adapter bundles (`loop_adapter_mlx.json` + `loop_adapter_mlx.safetensors`, `format == "mlx_serve_looped_qwen4_exp_v1"`,
plus optional `folded_trunk.safetensors` of format `sushi-qwen4-loop-folded-trunk-v1`, bypassed when `SUSHI_LOOP_LIVE`
is set). An adapter at `<model-dir>/loop/` is auto-discovered when `--loop` or per-model `loop: true` is set, or
selected via `--loop <dir>` / `--loop-depth <T>`. Inactive or `depth == 1` takes a zero-overhead bit-exact stock bypass
(`0 B` extra state, unchanged static bills).

- **Validated schemas** (`qwen4_loop.zig`, pure MLX-free): verifies SHA-256, `tensor_count`, shapes, dtypes, and
  finiteness for both `default_t2`/`default_t3` (`mul_ref_rms` + `core_exit` + `global` LoopCD, ignoring optional
  `dflash_bridges.*`) and `sft_v21_t3` (`rms_match` + `layer_tap` + `per_stream` LoopCD, optional F16 adapter weights
  on BF16 models, `coda_gate_lora_rank == 0`). Depths past `num_passes` clamp pass-indexed weights to `num_passes - 1`.
- **Zero-new-kernel execution (`+0 B` `sushi.metallib`)**:
  - `FourStreamWorkspaceEntry`: load-time reorders `entry_a_t` to interleaved `[r, 2*hc*D]` and splits `entry_b_t` to
    `[hc, r, D]`; runtime runs `loop_ops.entryNormConcat` → `loraDown` → `entryUpMix` with no `delta` buffer.
  - `GroupedCrossPassMixer`: load-time transposes `mix_a_t` to `[r, hc*D]` and splits `mix_b_t`; runtime runs
    `loop_ops.rmsNormOnePlus` → `loraDown` → in-place `loop_ops.crossUpMixInto` (`core_exit` or `layer_tap`).
  - **13 pre-folded LoRA targets** across core passes `1..num_passes-1` and coda layers: GDN `in_proj_{qkv,z,a,b}` +
    `out_proj`, QSA `{q,k,v,o}_proj`, MoE router `mlp.gate.lora_proj`, and `mlp.shared_expert.{gate,up,down}_proj`
    (stacked `loraDown` per shared-input group + in-place `loraUpAddInto`, or bound directly from `folded_trunk.safetensors`).
  - **LoopCD-Hidden**: `loop_ops.loopCdHiddenMode` at final core exit honoring `.global`/`.per_stream`, `.prev`/`.first`,
    and per-row `thinking_mask: u32` across joined decode, short-circuiting with 0 dispatches when `omega == 0` or
    `mask == 0`.
  - **D97 sealed pool**: `LoopRuntime.warmPipelines` pre-warms all loop PSOs (including F16-on-BF16 and F32-base router
    LoRA) before `core.seal()` for 0 late pipelines and 0 `PlanEscape`.
- **Extra-pass state, billing & prefix-cache isolation**:
  - Core layers `[core_start, core_end)` keep heap-allocated `LoopLayerExtra` slots (`(depth - 1) * core_len` GDN + QSA
    KV/history slots; `null` = `0 B` when off) on `QsaEntryAccel`, rolled back alongside pass-0 on MTP partial accept via
    `rollbackQsaAux`.
  - `qwen4_bill.zig` bills extra-pass GDN fixed state, extra-pass QSA KV/history per-token rates, and adapter residency;
    stock `T = 1` bills stay bit-exact.
  - `qwen4_prefix.zig` salts the SSD namespace with `LoopKey{ depth, digest }` (`diskLayoutKey`) and packs/unpacks
    extra-pass states on RAM and SSD checkpoints. Streamed packs publish the expanded visit schedule via
    `expert_stream.setVisitSchedule` (`src/loop_bundle.zig`).
- **Refusals & reconfig**: `qwen4_flags.refusal` rejects `--loop` with legacy MLX (`--qwen-mlx-engine` / `qwen_cooler: false`),
  non-Cooler formats, `--drafter`, `--tp`, or invalid `--loopcd-*` / `--loop-depth` combinations (`probeLoop` validates `qwen4_loop.refusal` before planning; `arch.reconfigLoopParams` refreshes live + folded digests and refuses non-finite `exit_cos`).

## Oracle and fixtures

- `tests/qwen4/dump_qwen4_exp_fixtures.py` is the oracle dumper. HF `hidden_states[i]` is the input of layer `i`
  (compare layer `i` output against `stream_{i+1}`).
- Converters, allocators, and imatrix drivers live in the private converter repo; the public consumer contract is
  [pack-format](pack-format.md).
- **Ties**: tiny MoE oracles tie heavily (ReLU leaves exact-zero block scores); fixtures dump reference margins and
  `Qwen4Ties` acquits under 3% by reference margins, never our output.

## Served packs (`src/qwen4/arch.zig`)

| Alias | Pack | Tier / Notes |
|---|---|---|
| `qwen3.8-flash-next:2bpw` | `Qwen3.8-Flash-Next-Sushi-STQ-2bpw` | 48 GB tier (32 GB streamed) |
| `qwen3.8-flash-next:2.75bpw` (default) | `Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw` | 64 GB tier (rev 2.0, 6-bit STQ trunk) |
| `qwen3.8-flash-next:4bpw` | `Qwen3.8-Flash-Next-Sushi-STQ-4bpw` | 96 GB tier |
| `qwen4-35b-a3b:2.25bpw` / `3bpw` / `4bpw` (default) | `Qwen4-35B-A3B-Sushi-STQ-{2.25,3,4}bpw` | 24 GB (16 GB streamed) / 24 / 32 GB tiers |
| BF16 source | `Qwen/Qwen3.8-Flash-Next` | KLD teacher; streams (335 GB) |

Performance baselines and kernel attribution: [qwen4-perf](qwen4-perf.md) and [perf-baselines](perf-baselines.md).
