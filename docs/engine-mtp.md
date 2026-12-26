# Engine: speculative decoding (MTP and block drafters)

How Sushi runs speculative decoding across two strictly separated Cooler paradigms (`SpecParadigm`): autoregressive MTP heads (`qwen4`) and shared `drafter_round.Rounds` + `group_sched.Runtime` drafters (`dsv41` DSpark, `mistral5` MTP, `hy4flash` DFly2.1).

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [qwen4-arch](qwen4-arch.md), [dsv41-arch](dsv41-arch.md), [mistral5-arch](mistral5-arch.md), [engine-prefix-cache](engine-prefix-cache.md#spec-state).

## Verify timings

With stage timing or timeline tracing enabled, each request reports mean milliseconds, count and the median of the latest 32 samples for each observed width from 1 through 8. The block drafter records its round verify timer. MTP records forward build time. A grouped sample belongs to each participating request at its own width, so shared work appears in multiple requests. Do not sum these samples to estimate GPU time. The MTP trace cadence prints a cumulative request summary.

## Code map

| File | Role |
|---|---|
| `src/spec/types.zig` | Rank-0 host-tier canonical spec types (`SpecParadigm`, `Kind`, `SpecDisableReason`, `SpecRoundOpts`, `ResumeOutcome`, `MtpEvCosts`, `MtpCostSurface`, `MtpRoundPlan`, depth bounds, `headPositionDrift`) |
| `src/spec/cost_model.zig` | Rank-0 unified cost models & gates (`CostPriors`, `SoloCostPriors`, `SoloCost`, `GroupCost`, `CostLadder`, `Profitability`, `EpisodeGate`, `StickyWarmupGate`, `BucketConfirmGate`, `PriceWindow`, `dualPriceVote`) |
| `src/spec/planner.zig` | Rank-0 verify-width pickers (`chooseRows`, `chooseTreeRows`), 12-bin online confidence `Calibration`, `SoloPolicy`, grouped `GroupSchedState` & width allocator |
| `src/spec/commit.zig`, `src/spec/decode_state.zig`, `src/spec/logprobs.zig` | Shared commit/stop-prefix/pad-cut/acceptance helpers, unified `SpecState` decode telemetry, exact f64 logprobs |
| `src/spec_kind.zig`, `src/spec_cost_gate.zig`, `src/spec_commit.zig`, `src/spec_types.zig`, `src/spec_stats.zig` | Compatibility re-exports of `src/spec/*`, generator-shared runtime structs (`CommittedArgmax`, `MtpHistStash`, `MtpPreDraft`), and metrics counters |
| `src/arch/drafter.zig` | Rank-1 zero-`anytype` `Drafter` (`MtpHeadRef`) and `DraftCache` (`MtpCacheRef`) unions over enabled archs (`usesDrafterRounds`, `kind`, `costSurface`, `dflashCostLadder`, `draftShortlist`) |
| `src/arch/spec_dispatch.zig` | Rank-6 speculation lifecycle dispatch keeping autoregressive MTP and `drafter_round` drafters strictly split (`nextMtp`, `nextDrafterRound`, think-bound resume/caps, stats) |
| `src/mtp.zig`, `src/mtp_policy.zig`, `src/mtp_round.zig`, `src/mtp_tick.zig`, `src/mtp_plan.zig`, `src/mtp_depth_bounds.zig` | Autoregressive MTP machinery (`qwen4`): EV planning, adaptive serial, depth bounds, round build/verify, solo/grouped ticks |
| `src/mtp_acceptance.zig`, `src/mtp_lookup.zig`, `src/mtp_qmv.zig`, `src/mtp_dense_rows.zig`, `src/mtp_group_planner.zig`, `src/mtp_group_cost.zig`, `src/round_cost.zig` | Host exact acceptance (`exactPrefix`), prompt-lookup index, M=1-exact qmv/dense rows, Qwen group verify planner, measured per-width/KV round-cost table |
| `src/drafter_round.zig`, `src/drafter_rows.zig`, `src/group_sched.zig` | Shared `Rounds(A)` draft/verify/finish/rollback loop, solo width/cost policy, and grouped `Runtime(Traits)` for `dsv41`, `mistral5`, `hy4flash` |
| `src/<arch>/*_{drafter,mtp,dspark,dfly}*.zig` | Per-arch drafters: `qwen4` (in-checkpoint MTP), `dsv41` (DSpark), `mistral5` (MTP), `hy4flash` (DFly2.1) |

## Indirect draft dispatch

For resident solo drafts, Chonk gates each next step on the GPU and Qwen gates the extension after chunk A. KV offload keeps the host decision because page updates also mutate host state. Dry probes cover full draft depth and warm the gate separately. The verifier still owns acceptance.

- Each dispatch reads three aligned u32 threadgroup counts. The scheduler tracks the argument store as a read, so replay inserts a barrier after the gate writer. A rejected gate writes zeros even when the buffer held an earlier round's counts.
- Gated flat elementwise operations use a threadgroup width that divides the grid when both widths are multiples of a SIMD group. The grid stays exact, including the 1,408 threads of a 5,632-element residual. Widths outside a gate stay unchanged. A gated pass replayed directly can keep its adjusted width.
- The CPU publishes the original grids before submission. A non-divisible grid, slot overflow or early replay switches the entire pending sequence to direct dispatch. Only speculative tail rows may be overwritten. Chonk never advances the trunk position or GDP during drafts. Qwen always moves retained QSA keys with the host ring cursor, then truncates rejected extensions and restores the draw index.
- Qwen keeps both grid banks and the count on the loaded trunk across narrow glue and head executions. Only temporary confidence and parameter tensors live in glue. Chonk charges the per-pass grid banks, results and parameters in its MTP ledger.
- Dense Qwen draft projections use affine Q8 in checkpoint row order. The dense fallback transposes once. Existing packed weights retain their original format. The Q8 setting participates in the pipeline cache key.

## Architecture matrix

| Arch | Drafter (`Kind`) | Runner | Max verify rows | Default / streamed MTP |
|---|---|---|---|---|
| `qwen4` | In-checkpoint QSA+MoE MTP (`.mtp`) | `mtp_round` / `mtp_tick` | `MAX_DEPTH + 1` (9; 8 on non-NAX STQ) | On; streamed resident on `.trellis_k4` |
| `dsv41` | DSpark block drafter (`.dspark`) | `drafter_round.Rounds` + `group_sched.Runtime` | `verifySlackFor` (`64` resident single-node NAX unseeded sampled BurstEdit; `16` exact/streamed/TP/non-NAX) | On; streamed resident on `.trellis_k4`, `.mxfp4_w123`; supports grammar |
| `mistral5` | Native 1-MoE MTP (`.mtp`, `uses_drafter_rounds`) | `drafter_round.Rounds` + `group_sched.Runtime` | 8 (`exactVerifyRows`: 4 Flash PAIR1 G17, widened to 8 unseeded sampled BurstEdit on resident single-node; G17 ragged/hybrid capped by `exactLosslessRowsG17(naxMinRows(), top_k)`; 8 Nano/raw/SIMD; `checkpoint_depth = 3`, `depth = 7`; early-stop `cum_p < 0.20` / `step_p < 0.28` NAX, `0.30` / `0.38` off-NAX) | On; streamed resident on `.mxfp4_w12`, `.mxfp4_w12_ragged`, `.pair1_w12` |
| `hy4flash` | DFly2.1 5-layer block drafter (`.dfly2`) | `drafter_round.Rounds` + `group_sched.Runtime` (`free_narrow_widths`) | `8` narrow (`dfly_block_size = 8`, `draft = 7`, `sample_from_anchor = true`, rank-128 `logit_correction`); up to `64` unseeded sampled BurstEdit on resident single-node NAX (`.wide`) | On; streamed resident on `.trellis_k4`, `.bf16_fused` |

<a id="the-drafter-seam"></a>
## The drafter seam

- `Drafter` (`src/arch/drafter.zig`) is a comptime union built from `registry.Tag` for every arch declaring a non-void `SpecTypes.Head`; `DraftCache` wraps per-request history. Shared code inspects `kind()`, `usesDrafterRounds()`, `batchesHeadRows()`, and cache drift hooks, never architecture names.
- `spec_dispatch.zig` routes `nextMtp`, `nextDrafterRound` (compile-time checked for `blockDrafter() or uses_drafter_rounds`), and `nextDflash` (`DrafterUnsupported` if `.dflash2` is absent from `kinds`).
- Launch options (`--no-mtp-lookup`, `--max-mtp-ctx`) copy into `Generator.opts` (`spec/types.SpecRoundOpts`) at request start; rounds never read globals.
- **Opt-out & weight skipping**: `--no-mtp` / `"mtp": false` / `enable_mtp: false` disable speculation. On archs with `skips_mtp_weights_when_off` (`qwen4`, `mistral5`) plus `dsv41`, MTP/drafter tensors are never loaded when disabled (`drop_mtp`), and per-request `enable_mtp: true` cannot re-enable an unloaded head.
- **Qwen4 head state**: `Qwen4Mtp` runs QSA+MoE over the pre-mixer stream `[B, L, hc*hidden]`; per-request `Qwen4MtpState` swaps onto the module via `qwen4MtpActivate` before every touch (allowing concurrent non-exclusive MTP slots; `qwen4MtpResetOwned` spares sibling owners on `QsaHistoryGap` retry).

<a id="spec-verify-invariant"></a>
## Spec verify invariant

- **Entry & correction**: on entry `cache.step = prompt_len + emitted`, `t1` is not in cache, verify takes `[t1, draft_0, ...]`, and partial-accept correction reads the original `verify_logits[accepted]`.
- **Pre-commit guards**: block decoders check the entry token via `generate.tokenStops` before drafting; `roundRows` caps to remaining `max_tokens`, stops at EOS, and cuts before a 3rd consecutive pad token `0` (`stopPrefixWithPad`). Every committed argmax passes through `verifyArgmax` (`CommittedArgmax`, masking reserved ids).
- **One exact acceptance rule**:
  - Greedy (`temperature < 0.01`, `sampler.isGreedyTemperature`): exact argmax match (`mtpAcceptRowGreedy`).
  - Sampled: position-keyed draws (`mtpDrawsAtPositions`, `sampler.shortlistDraw` / `sampler.verifyDraws` — also used for unseeded sampled Mistral 5 shortlist drafts because `mistral5_mtp.stochasticDraftEnabled = false`) — a draft stands iff it equals the target's draw at that position (reproducing seeded serial text on row-exact layouts without host PRNG/residual). For GPU Leviathan rejection sampling (e.g. DSpark), `sampler_draw.rejectionVerdict` dispatches the 5-kernel parallel `REJ_P1..P5` pipeline (`G = 16` TGs, `4096 <= vocab <= 2_097_152`, deferred fallback to `sushi_sampler_reject`). Exact `p/q` acceptance with residual correction lives in `mtp_acceptance.exactPrefix`.
  - Lossy rules (`--mtp-typical`, `--mtp-tokenv3`, `--mtp-greedy-tail`) are removed.
- **Penalties, grammars, forced calls**: repeat/presence/frequency penalties shift verify rows immediately after forward (`penaltyShiftRows` using `seen_penalty.apply`, matching serial; drafts stay raw). Grammars and forced tool calls disable spec (except DeepSeek DSpark, which drafts under grammar); DFlash2 refuses penalties. Disabled requests log `mtp=disabled (<reason>)`.
- **Think-bound & forced closers**: `[think-bound]` logs generated tokens excluding forced closer tokens (completion total includes them). Rounds approaching the bound cap drafts to `ThinkBound.room` (`capMtpRoundToThinkBound`, `drafterRowsForRoom`; room 1 runs plain). After `commitForcedTokens` (which flushes pending `t1` alone so width never varies), MTP/block drafters resume (`mtpResumeAfterForced` / `drafterResumeAfterForced`); DFlash2 decodes the answer plain.
- **SSM/GDP rollback & ownership**:
  - Per-position SSM verify captures live on request entries and free on finish, error unwind, or `Slot.deinit`. On Qwen4, GDN rollback replays accepted rows from pre-verify state (`SSMCacheEntry.spec_replay`).
  - Mistral 5 batches adjacent equal-width GDP verify slots in waves of up to 8, finishing shared conv outputs before replay takes row views so slots restore history at the kept prefix without full-buffer copies.
  - Failed mid-encode rounds drain open Cooler dispatches in `endRequest` before freeing slot memory.
- **Single stop-token owner**: `Generator.stop_token` is written only by `endTurnOn` and `rowStop` so `[stop]`, decode-end points, and response readers agree.

## Grouped speculation & cost models

<a id="batched-mtp"></a>
### Qwen4 MTP group planner (`mtp_group_planner.zig`, `mtp_tick.zig`)

- Enabled by default (`enable_batch_mtp: false` opts out); runs per-model via `runPlannerTicks`. Non-batchable slots (penalties, M-RoPE, opt-out, pad-waste) decode outside the planner; non-probing slots (plain, thought room 1, `< 96` tokens left) ride at width 0 without blocking peers.
- **Pricing & ceiling**: rounds are priced strictly by their own tick wall time (excluding scheduler gaps; `[mtp-planner-stats] max_gap_ms` is diagnostic `Slot.decode_ns` delta only). Any chosen shape whose `mean + 2σ` exceeds `sched_policy.STALL_CEILING_MS` (250 ms) is refused.
- **Standing probes**: probes are refused only by standing prices (`MIN_SAMPLES` fresh rounds within `RESEED_GAP`), never by priors or single outliers; refused probes end calibration (`CALIBRATION_DONE`) to prevent prime-refuse loops. Fallback past `mtpCrowdThresholdFor` decodes plain (`mtp_plain_tick`).

### Shared `drafter_round` & `group_sched` (`dsv41`, `mistral5`, `hy4flash`)

- **Solo policy (`src/spec/planner.zig`, `src/spec/cost_model.zig`)**: `Calibration` maintains 12 online bins over `-log10(1 - conf)` (decay `KEEP = 0.97`; `identityCalibration` at offset 0, `tailCalibration` for `k >= 1`); `chooseRows` / `chooseTreeRows` pick the verify width maximizing expected tokens/cost (2% tie preference to cheaper width). `SoloCost` (`default_plain_ms = 28`, `prior_step = 9`, `default_draft_ms = 6`) adjusts smoothed plain cost by `[1/8, 8]` on probes and resets marginal slope bias on `> 10%` shifts; `SoloCostPriors.streamed` explicitly distinguishes streamed backoff from high-`step_ms` non-NAX resident priors (`>= 5 ms`) so resident loads stay on `EpisodeGate` (`min_loss_streak = 3` losing rounds: 1 → 2 → 4 → 8 → 16, clearing on a paying block).
- **Grouped runtime (`src/group_sched.zig`, `src/group_spec_policy.zig`)**: `CostPriors` and `SplitVerifyModel` (decomposing fixed verify-entry intercept `v_entry` from narrow/wide row slopes) support linear or two-cliff piecewise kernel-cliff modeling (`cliff_rows`, `cliff_rows_2`, `rdma_zero_credit_max_rows`), 5-sample rolling-median upward outlier winsorization (`outlier_cap_mult`), and coupon-collector MoE bandwidth decay (`moe_row_decay`, `moe_floor_frac`). Every spec-capable TP model supplies a non-defaulted `TpSpecDescriptor` via `TpModelSpec.specProfile(cfg, tp_world)` (comptime-enforced by `tp/contract.zig:bindModel`), covering DS4.1 (`cliff_1 = 16`, `cliff_2 = 32`, `rdma = 48` on TP2+), Mistral 5 Nano/Flash across `STQ PAIR1`, Raw `MXFP4`, and Lossless Ragged `MXFP4` (`cliff_1 = 4/16, 15, 24`, `cliff_2 = 32`, `rdma = 34/64` on TP2+), and Hy4.1-Flash (`cliff_1 = 16`, `cliff_2 = 32`, `rdma = 80` on TP2+). Shared helpers (`finalizePiecewiseWidths`, `allocateDraftWidthsWithFloor`, `observeVerifySlot`, `shouldSkipPredraft`, `slotCopyEligible`, `ScopedPassPhase` with `verify_rows = total -| active_slots`) eliminate duplicated arch scheduler logic and deduplicate core policy/commit code in `trunk_kld.o`. Mistral 5 adds `cliffAwareDraftWidth` and `verifyGreedyBatchEligible` (`.fast6_g1` all-verifying batches `2 <= total <= 8`, `scope_greedy_ok`, `greedyHeadSupported()` via `Model.forwardGroupsGreedy`); `batchAllowsLmHeadNax` opts joined forwards (`total_rows > PROJECT_ROWS_MAX`) into NAX LM-head projection only when all slots are unseeded and genuinely stochastic (`allSlotsUnseededNonGreedy`).
- **Width-exactness & BurstEdit (`drafterFixedRows`, `BurstArm`, `resolveBurstArm`):** on layouts where verify width can perturb logits, greedy or seeded requests clamp to fixed `drafter_fixed_rows = 3` instead of timing-driven widths; unseeded sampled requests stay adaptive. `drafter_round.resolveBurstArm` standardizes wider prompt-lookup / Predicted-Outputs BurstEdit across `dsv41` (64 rows), `hy4flash` (64 rows in `.wide`), and `mistral5` (8 rows, zero extra RAM): strict-exact requests (`burstStrictExact`: `T=0`, `seed != null`, `top_k == 1`, `top_p <= 1e-4`, `min_p >= 1.0`) never exceed `exact_rows` on `width_exact` arches and never enter burst on non-`width_exact` arches; streamed, TP, and non-NAX loads keep `0` extra burst RAM.
- **Blind-zone PLD**: block drafters opting into `drafterWindow` (`default_drafter_window = 4096`) can substitute prompt-lookup drafts for context beyond their sliding window.

<a id="greedy-shortlist"></a>
## Draft shortlist & re-scoring

- **Draft re-scoring (`buildRerankCoarse` / `rerankShortlist`)**: drafts shortlist top-32 on a coarse `lm_head` copy and re-score exactly from the mixer output (`StepWant.mixed`). Supports affine/MXFP, dense BF16, and 4D STQ trellis heads (`requantizeStqRows` + `rescoreStqTop32` over 32 fixed 128-column Hadamard blocks, `< 1.7%` of vocab, 3-bit default on 5-bpw+ / 2-bit on 3-bpw, billed via `billing/policy.rerankCoarseBill`).

<a id="depth-range"></a>
## Depth range (`src/mtp_depth_bounds.zig`)

- `--mtp-min-depth N` / `--mtp-max-depth N` / `--mtp-lookup-max-depth N` (`1..8`; `min > max` or `min > lookup_max` exits at startup) bound EV plans, windowed controllers, grouped widths, width trials, and prompt-lookup lengths (`--mtp-lookup-max-depth` overrides `--mtp-max-depth` for strong prompt-lookup copies).
- Defaults: min 1, max from cost profile (8 on eligible M5 NAX, else 6, lower on measured silicon rows, 3 if `SUSHI_MTP_ADAPTIVE=0`). Explicit `max` caps trusted-width climbs; arch verify row caps still win over `min`.
- `min == max` pins a fixed depth (disables EV plan, EV seed, depth demotion, sticky disable, and cost-table persistence; emits `acc_idx=` on `[mtp-trace]`).

<a id="lookup"></a>
## Prompt lookup inside the round (`src/mtp_lookup.zig`)

- Enabled by default for `qwen4` (`--no-mtp-lookup` disables): matches last 3 committed tokens + `t1` agreeing `>= 8` tokens back in prompt/output without running a head forward. Matches under 32 tokens require agreement past a line break so unified diffs do not false-trigger.
- Drafts at most `min(8, mtpVerifyDraftsMax, --mtp-lookup-max-depth | --mtp-max-depth)` tokens for strong copies (`suffix >= 32`); weaker matches stay capped at `--mtp-max-depth` when set (trimmed before `gate` pricing; declined below `--mtp-min-depth`, during planner calibration probes, or during adaptive serial).
- Priced from `MtpCostSource` against the request's drafted-per-round EMA; lookup rounds never pollute EV/regime/cost-table state, apply pending `MtpHistStash`, and leave the next MTP round untimed. Greedy output is byte-identical to serial; sampled keeps target distribution (point-mass proposal accepted with probability `p`).
- Logs `[mtp] prompt-lookup drafts engaged` and `[spec-stats] ... lookup=rounds/drafted/landed`. Driver: `tests/bench_mtp_lookup.sh`.

<a id="round-cost-table"></a>
## Round cost table & <a id="adaptive-serial"></a>adaptive serial

- **Live measurement (`src/round_cost.zig`)**: measures single-chunk round wall time per `(model, width, KV bucket)` (`SUSHI_MTP_COST_TABLE=0` uses prior only; `SUSHI_ROUND_COST_PERSIST=1` opts into persistence — always set `=0` on both arms for A/B). KV grids are per arch (`qwen4` to 256k). `[spec-stats] ... stalls=N/max_ms` counts rounds `> 2×` bucket median.
- **Epoch isolation (`Generator.epoch_moved`)**: any prefill unit or cleanup moving the scheduler epoch suppresses timing/gate observations on the next decode tick across MTP, `drafter_round`, and `group_sched` so async prefill tails never poison cost models.
- **Regime gate & EV surfaces**: compares two-chunk vs single-chunk at one base depth over `>= MTP_REGIME_MIN_SAMPLES` rounds. `MtpCostSurface` comes from `drafter.costSurface` (`QWEN4_STQ_NAX_SURFACE` calibrated to `flat_max = 6` on NAX; `QWEN4_STQ_SIMD_SURFACE` off NAX; `.generic` otherwise). `ev_seed` lives per loaded `Qwen4Mtp` (disabled when depth is pinned).
- **Adaptive serial**: engages at `kv >= 32k` on `qwen4` (`Facts.mtp_adaptive_min_kv`). Votes base width against measured serial when both table and 16-round window lose by `>= 5%` for 3 consecutive rounds; re-enters MTP when crossing into a new KV bucket.
- **Telemetry**: `slot_outcome.finishSpec` records `Generator.specTotals` once on finish or cancel and logs one `[spec-stats]` line per request.

## Reproducibility, head KV/norms, and <a id="ple-defer"></a>deferred PLE

- **Row-exactness**: STQ trunk projections match serial bit-for-bit per hardware arm (NAX vs SIMD; non-NAX STQ caps verify at 8 rows via `verifyRowsMax` to avoid sorted-GEMM divergence). Router and shared-expert gate run `mtp_dense_rows` at every width including serial. `tests/test_mtp_equivalence.sh` (`tests/test_mtp_equivalence_strict.py`) verifies strict byte equality against `--no-mtp`.
- **Head KV & norms**: Qwen4 head KV is dense by default; `--mtp-head-kv-quant` adopts `--kv-quant` (sidecars of another scheme decline on restore). Mistral 5's MTP head KV defaults to `sym_i8_gs16` (`--mtp-head-kv-quant` is a no-op alias). Published packs carry folded head norms.
- **Deferred PLE leaf (`ForwardCtx.ple_defer`)**: `flushDeferredPle` fills the deferred PLE leaf before any eval in both `lazyForward` and MTP verify builds, and `pleClaimSpecCapture` claims the spec slot at build time so host token reads never serialize graph construction and captures never observe a zero PLE.

## Guards

`tests/test_mtp_equivalence.sh`, `tests/test_mtp_adaptive.sh`, `tests/test_mtp_batched.sh`, `tests/test_mtp_batch_stops.py`, `tests/test_headless_spec_flags.sh`, `tests/qwen4/test_qwen4_mtp_head_persist.sh`, `tests/bench_mtp_lookup.sh`, `zig build test-host` (`spec/*`, `drafter_rows.zig`, `mtp_depth_bounds.zig`).
