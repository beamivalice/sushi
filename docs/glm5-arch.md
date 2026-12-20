# GLM-5.3-Flash (`glm5_next`)

The native GLM path: checkpoint geometry, serving/billing, DFlash2 speculation, recorded speed and quality, and bring-up lessons. Per-kernel contracts and ruled-out alternatives: [glm5-kernels](glm5-kernels.md); clamped EXL3 experts: [glm5-clamped-experts](glm5-clamped-experts.md#glm).

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [engine-memory-admission](engine-memory-admission.md), [quality-kld](quality-kld.md), [engine-expert-streaming](engine-expert-streaming.md).

## Scope

> [!NOTE]
> **Legacy MLX backend (`guest = false`):** `glm5_next` (`gate_rank = 2`, `guest = false` in `src/arch/registry.zig`) executes on the **legacy MLX** backend (`src/glm5/arch.zig` has no `cooler` hook, so `cooler_side.sideOf` resolves to `.mlx_no_engine`); this path is slated for cutoff or migration in Sushi 2.0.

- **Concurrency & MTP:** up to `4` concurrent requests batch as plain rows ([concurrency](#concurrency)). MTP layer 45 is unintegrated (`no_mtp_head = true`, `mtp_unserved = true`).
- **Prefix reuse (RAM, SSD, SSD-only):** KDA checkpoints on an 8192-token grid + prompt end, MLA rows below them, and the DFlash2 assistant window beside them ([glm5-prefix-cache](glm5-prefix-cache.md#glm)). Default RAM tier is `1 GiB` (evicted by admission for long prefills); long reuse belongs on `--prefix-cache-disk` or SSD-only.
- **KV cache (`glm5_flags.zig`):** `kv8` compressed MLA latent + FP32 KDA state (default); `--kv-quant 16`/`off` keeps BF16 latent; `--kv-quant 6` stores 6-bit latent (`416 B/row`); `kv4` is refused (`GlmKvQuantUnsupported`). Pooled index and KDA state stay lossless; KLD teacher capture refuses any kv-quant.
- **Thinking (`glm5_chat.zig`):** `low`, `high` *(Sushi default; HF template defaults to `max`)*, `max`; `medium -> high` and `xhigh -> max` fold with notice. Thinking-off is refused with HTTP 400. Configurable per-word via `effort:glm5_next` ([server-http-apis](server-http-apis.md#effort-tables)).
- **Vision & DFlash2:** native vision tower loads when present (streamed loads only with `--vision`; `--no-vision` drops it). DFlash2 runs for greedy and sampled requests when an assistant is present ([below](#dflash2)). M1–M4 GPUs (non-NAX) use the fallback arms in [glm5-kernels](glm5-kernels.md#without-nax) (`SUSHI_FORCE_GPU_FAMILY_FALLBACK=1`).

## Checkpoint geometry

| Part | Shape |
|---|---|
| Trunk | `45` layers, hidden `4096`, vocab `154880`, `max_position_embeddings` `1,048,576` (`config_types`: `glm5_next`, `glm5_next_text`) |
| Attention mix | `34` KDA layers; `11` MLA layers at `3, 7, …, 43` (every fourth) |
| FFN | layers `0–2` dense (`12288`); `3–44` MoE: `288` routed experts, `top-8`, width `2048`, `1` shared expert |
| Routing | sigmoid scores; FP32 correction bias selects top-8 only; unbiased scores normalized, `× 2.5` |
| Expert activation | gate upper clamp and symmetric up clamp at `10` in FP32 before SwiGLU |
| mHC | `4` residual streams; 2 collapses (24 FP32 mix values from `[4×4096]`, Sinkhorn 20 iters) + 2 expansions per layer |
| KDA | `64` heads × `128`, conv4, per-key-channel FP32 decay `exp(−5·sigmoid(exp(A_log)·(a + dt_bias)))`, beta, FP32 state, gated output norm |
| MLA | NoPE; q LoRA `1536`, `512`-wide compressed latent, `64` heads × `256` q/v; queries absorbed into latent space, scale `1/16` |
| IndexPool | `32` index heads × `128`; keys pooled every `4` tokens; dense through pos `2050`, then top-`512` causal pools (`2048` tok) + `0–3` tail |
| Extras | MTP layer `45` (54 tensors, unused); vision tower (`24` layers, width `1024`, patch `14`, spatial merge `2`, temporal patch `2`) |

Storage dtypes are read from shard headers (never config compute precision): HC mixing matrices, router `[288,4096]`, and small KDA projections are BF16; HC scale/base, decay params, and router bias are FP32.

## Packs and loading

- **Published aliases (`src/glm5/arch.zig`):**
  - `glm-5.3-flash:2.4bpw` *(default, `128 GB`)* — `beamster/GLM-5.3-Flash-Sushi-2.4bpw` (`97.8 GB`, MCG EXL3 W14: K2.25 on L3–36 + MTP, K2.5 on L37–44; affine-6 g128 trunk).
  - `glm-5.3-flash:2bpw` (`96 GB`) — `beamster/GLM-5.3-Flash-Sushi-2bpw` (K2.0 W14 experts, A5 g128 trunk, A6 `lm_head`).
- **Loading (`glm5_load.zig`):** uploads one shard at a time (avoiding FD exhaustion), infers affine 6/8/5-bit from packed shapes, serves raw FP8 block-128 trunks via `fp8_block`, and supports `--memory-budget-gb` + `--weight-budget-gb` expert streaming (`--ssd-budget-gb` kept as a backwards-compatible alias; DFlash2 off, vision only with `--vision`, output bit-identical to resident). Offline tools `-Dglm-ffn-replay`, `-Dglm-trunk-cov`, and `sushi-ubench` `glm5.*` live inside `src/glm5/`.
- **Serving loop:** prefill runs `2048`-token chunks with 2 layers in flight (stepping down to 1024/512 only when tight; chunks ending `<= 2051` use dense expanded K/V, later chunks absorbed sparse). Decode submits every 4 layers. State rides `Trunk.arch_state.glm5` (`glm5_state.State`) and `ForwardCtx.arch_ctx.glm5`.

<a id="dflash2"></a>
## DFlash2

Separate 5-layer draft assistant (hidden `4096`, block `8`, mask token `154856`, noncausal block attention, sliding window `2048`, 2-tap dynamic convs, selector rank `256` with top-16 lattice edges; shares target embedding and `lm_head`; reads the mean of the 4 HC streams after layers `5, 14, 24, 33, 42`).

- **Discovery & first-load cache:** `--drafter <dir>` overrides; `--no-drafter` disables; otherwise checks `dflash2/`, legacy `drafter/`, then `GLM-5.3-Flash-DFlash2/`. A raw BF16 assistant is quantized once on first load to **A4 g64** (`2.18 -> 0.721 GiB`, selector/non-matrix tensors kept BF16) into `dflash2/` under a per-pack lock (falls back to BF16 if unwritable). Supported stored formats: BF16 or uniform A4 g64 / A6 g128 / A8 g128 (`UnsupportedGlmDraftStorage` otherwise).
- **Adaptive tree & verification (`2..8` rows):** `dflash_policy.zig` (`chooseTreeRows`) selects `2..8` rows (bounded by `--drafter-min-depth`/`--drafter-max-depth`, capped by `glm5_dflash.USEFUL_ROWS = 8` and remaining output/context budget) using `glm5_dflash.ladder` and online confidence calibration (`Calibration.observeTree`). Best-first tree nodes (up to 4 children/node) verify layerwise bit-exact to serial decode (KDA replays only the accepted path from a prework tape; IndexPool uses branch-local `pool_tail`; MLA reads committed prefix + ancestry tail).
- **Decisions & stop switch:** greedy matches `--no-drafter` byte-for-byte; sampled requests draw only visited paths with exact serial RNG advance. Constrained, forced-tool, penalized, or explicitly budgeted-thinking requests decode serially. `spec_cost_gate.zig` drops to plain ticks (still committing taps so rounds resume after 64..512 tokens) when two consecutive 8-round windows lose to probed plain-tick cost by `> 5%`.
- **Verbatim lookup chains:** solo DFlash2 requests matching context for `mtp_lookup.STRONG_SUFFIX` tokens verify a 4-row lookup chain (`--no-mtp-lookup` disables).
- **MLA reservation:** reserves `input + max_tokens + 3` (`dflash_rows_past_end`) once after prefill inside the request's clamped admission bill.

<a id="concurrency"></a>
## Concurrency

- Up to `4` slots (`batchGroupCap`) decode as rows of one `verifyGroups` forward (weights read once; KDA recurrence and MLA run per request; bit-identical to solo `verify`). Streamed teacher loads queue.
- Solo requests speculate; grouped ticks run plain rows plus spare rows (up to 4 total) assigned to the highest-landing-rate drafter (`glmTreeNodes`, `GlmRowCost`: ~25 ms base + ~14.5 ms/row).

## Memory

- **Per-token cache:** BF16 latent `11,264` + pooled index `704` = **`11,968 B/tok`**; `kv8` latent `5,984` + `704` = **`6,688 B/tok`** (`kv6` latent `416 B/layer`). Capacity grows on page-aligned steps (`mlx_pages.pagedRows`, `>= 1024` rows past 1024 for kv8/kv6).
- **Fixed per-request state:** `147,619,840 B` (`140.8 MiB`) KDA state + conv ring.
- **Native prefill transients (async2):** on NAX with `glm5_model.int8NaxEnabled()`, zero-copy INT8 group-128 activation scratch (`glm5AffinePrefillTransientBytes`, offset by Wave-3 producer fusion `glm5ProducerFusionSavedBytes`); otherwise A6 dense-once `512 MiB`. Plus B1/B3 decode attention `128 MiB`, KDA cluster `1.25 MiB`/layer, and one pending MLA layer's scratch (head-batched `384 MiB`, packed tiles `256 MiB`, index `8 MiB`, kv8 dequant `3.1 MiB`). Prefix cache adds up to `9` KDA checkpoints (`141 MiB` each; `2` under SSD-only write-through).
- **Measured resident footprint (`iogpu.wired_limit_mb=120000`):** shipped `Sushi-2.4bpw` (`91.1 GiB` on disk) + A4 assistant + vision boots at **`96.62 GB`** active and advertises `max_safe_context = 1,048,576` at kv8 (`e26fd471`). Explicit `--ctx-size` is enforced at request admission rather than load.

## Recorded performance

M5 Max 128 GB (`4fcb541e`, 2026-10-04, Sushi-2.3bpw + A6 assistant, N2, chunk 2048, BF16 MLA, greedy, 192 outputs; newer `sushi serve` quiet-box ladders in [perf-baselines](perf-baselines.md) and [glm5-perf](glm5-perf.md)):

| Context | Ordinary prefill | Ordinary decode | Predictable prefill | Predictable decode |
|---|---:|---:|---:|---:|
| 2K | 869.8 | 46.2 | 918.3 | 50.6 |
| 4K | 844.7 | 39.4 | 844.0 | 49.3 |
| 8K | 769.3 | 46.1 | 779.1 | 49.6 |
| 16K | 730.3 | 42.5 | 722.0 | 48.1 |
| 32K | 660.8 | 43.0 | 663.0 | 47.6 |

With 2..8-row adaptive DFlash2 on shipped `Sushi-2.4bpw` (kv8, A4 assistant, `4bdcaaf2`): headline decode **`56.9 tok/s`** (`74.4` predictable, `40.8` novel), serial decode `~25.4–27.1 ms/tok` (`36.9–39.4 tok/s`).

## Quality

Shipped `Sushi-2.4bpw` (4×512 vs NAX-path BF16 teacher, TF32 off): **KLD `0.0742`**, **top-1 `90.3%`** (`0.0429` code / `0.1055` prose); kv8 and kv6 stay within `<= +1.9%` of BF16 latent. Full tables: [glm5-kld](glm5-kld.md#glm-53-flash-native-bf16-teacher-4x512-2026-10-04). Native teacher supports `SUSHI_HIDDEN_OUT` block-boundary capture (46 boundaries × 16,384 BF16) and byte-identical layer-major replay.

## Lessons

- Gate fast paths on what the kernel needs, never on one pack's parameter (W12-only gates silently sent W14 `Sushi-2.4bpw` to the slow path at `+30%` verify time). Always track engagement counters.
- mHC expansion must contract residual streams first, then add the separately rounded FP32 branch product. SiLU rounds its sigmoid to BF16 before multiplying; FP32 HC mix uses an explicit FP32 dot product to avoid TF32.
- Read storage dtype from safetensors headers, never config compute dtype; materialize KDA conv slices (contiguous slices alias prompt buffers); zero invalid K/V rows before MLX masked SDPA (`0 · NaN` poisons earlier queries).
- Prefill chunk width is a numerics decision (changes GEMM shapes and IndexPool NAX engagement); compare arms at identical chunk widths.
- Replay accepted KDA paths rather than storing per-node KDA state (~2.1 GiB for 16 nodes); load safetensors on the CPU stream, compute on GPU.
