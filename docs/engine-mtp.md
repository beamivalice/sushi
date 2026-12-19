# Engine: MTP speculative decoding (native heads, on by default)

How the native MTP heads draft and verify: Qwen3.8-Flash-Next's one head and MiMo-V2.6's three, their inputs, the
spec-verify invariant, draft re-scoring, the measured round-cost table, head KV and norms. Read this before touching
`src/mtp.zig`, `src/mtp_*.zig`, `src/mimo2/mimo_mtp.zig`, `src/round_cost.zig` or the MTP orchestration in
`src/generate.zig`, `src/mtp_policy.zig` and `src/mtp_round.zig`.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [qwen4-arch](qwen4-arch.md),
[qwen4-qsa-long-context](qwen4-qsa-long-context.md), [engine-prefix-cache](engine-prefix-cache.md#spec-state),
[perf-baselines](qwen4-perf.md#mtp).

## Code map

| File | Role |
|---|---|
| `src/mtp.zig` | shared MTP machinery: depth bounds, draft rerank (the heads live in `qwen4_mtp.zig`, `mimo_mtp.zig`) |
| `src/spec_kind.zig` | pure MLX-free Rank-0 spec types shared by host tests and runtime: `SpecParadigm`, `Kind`, `SpecDisableReason`, `SpecRoundOpts`, `ResumeOutcome`, `MtpEvCosts`, `MtpCostSurface` |
| `src/spec_cost_gate.zig` | unified MLX-free Rank-0 speculation cost gates: `Profitability`, `EpisodeGate` (block-drafter solo + grouped), `StickyWarmupGate` (DFlash2), `BucketConfirmGate` / `PriceWindow` / `dualPriceVote` (MTP adaptive) |
| `src/mtp_acceptance.zig` | the exact acceptance prefix on the host (`exactPrefix`, the p/q ratio) |
| `src/mtp_group_planner.zig` / `src/mtp_group_cost.zig` | grouped verify planner |
| `src/mtp_qmv.zig` | M=1-exact qmv rows |
| `src/mimo2/mimo_mtp.zig` | MiMo's three trained heads (`model.mtp.layers.{0,1,2}`), per-request row state |
| `src/round_cost.zig` | Measured per-model/width/KV-bucket spec round-cost table (`Transformer.round_cost`) |
| `src/mtp_lookup.zig` | Prompt lookup inside the MTP round: the committed-context index and its gate |
| `src/generate.zig` | MTP entry, `commitForcedTokens` |
| `src/spec_commit.zig` | Rank-2 arch-neutral shared commit, budget-cap, stop-prefix, acceptance probability/draw, prompt-lookup index, regime/round observation, and constraint-pending helpers |
| `src/arch/drafter.zig` | Rank-1 zero-`anytype` `Drafter` union (`MtpHeadRef`) and history cache (`MtpCacheRef`): trunk-level head operations, `drafterDiag`, `stageBlock`, `nativeDflashEligible`, `reserveNativeDflash`, answered by each arch's `drafter` module |
| `src/arch/spec_dispatch.zig` | Rank-6 zero-`anytype` speculation lifecycle dispatch seam keeping autoregressive MTP, parallel block drafters, and legacy DFlash2 split (`tickParadigm`, `soloStep`, `resumeAfterForced`, `observePlainTick`, `releasePending`, `detachForPlainBatch`, `finishSlot`, `nextDrafterRound`, `drafterResumeAfterForced`, `nextDflash`, `logNativeRoundStats`) |
| `src/drafter_round.zig`, `src/drafter_rows.zig` | shared drafter round loop (`Rounds`: draft, verify, finish, rollback) and verify-width cost fitting (`drafter_rows`) for DeepSeek DSpark, Hy4-Flash DFly2, and Step-5 MTP-3 |
| `src/dflash_round.zig`, `src/dflash_policy.zig` | generic `.dflash2` round runner (Qwen3.8 and MiMo) and arch-parameterized verify-width / confidence policy (`MAX_ROWS = 16`, `CostLadder`, `DflashGateWindow`, `dflashSerialPrice`) |
| `src/qwen4/qwen4_drafter.zig` | Flash-Next trunk-level drafters: in-checkpoint MTP `Head` / `Cache`, batched head-step hooks (`qwen4_mtp_batch.zig`), measured `.dflash2` `dflash_cost_ladder`, and `.dflash2` support |
| `src/dsv41/dsv41_drafter.zig` | DeepSeek-V4.1 trunk-level drafter metadata (`drafterDiag`, `stageBlock`); Generator-level DSpark rounds live in `dsv41_dspark.zig` (`spec_rounds`) |
| `src/hy4flash/hy4_drafter_head.zig`, `src/hy4flash/hy4_drafter.zig` | Hy4-Flash trunk-level drafter metadata (`hy4_drafter_head.zig`) and Generator-level DFly2 block rounds (`hy4_drafter.zig`, `spec_rounds`) |
| `src/step5/step5_drafter_head.zig`, `src/step5/step5_drafter.zig`, `src/step5/step5_mtp.zig` | Step-5 trunk-level drafter metadata (`step5_drafter_head.zig`, `uses_drafter_rounds`) and Generator-level native MTP-3 rounds (`step5_drafter.zig`, `spec_rounds`; `head_kind = .mtp`, 3 sliding-window MTP layers, `max_verify_rows = 4`, up to 3 drafts) on shared `drafter_round.Rounds` and `group_sched.Runtime` |
| `src/spec_types.zig` | what the round, the policy, the sampler and the drafters share so none imports `generate.zig` or `scheduler.zig`: re-exports `spec_kind.zig` (`RoundOpts`, `Kind`, `SpecDisableReason`, `MtpEvCosts`, `MtpCostSurface`, `ResumeOutcome`) and `spec_cost_gate.zig` (`MtpPriceWindow`, `MtpAdaptive`), plus `EvSeed`, `MtpRoundPlan`, `MtpTrace`, `MtpRegime`, `MtpHistStash`, `MtpPreDraft`, `CommittedArgmax`, `verifyArgmax`, `verifyRows2d`, `isEosId`, `readEnvBool` |
| `src/mtp_policy.zig` | adaptive serial/MTP, regime, EV plan and cost table, depth caps, draft-sampling policy (`mtp_policy.*` free functions over `*Generator`) |
| `src/mtp_round.zig` | round chain build and dispatch, batched accept graphs, serial ticks, group verify (`mtp_round.*` free functions over `*Generator`) |

## The drafter seam

- `Drafter` (`generate.MtpHeadRef`) wraps a union the registry builds: one prong per registered arch whose
  `drafter` declares a `Head` (Flash-Next's in-checkpoint head, MiMo's trained heads, and the `drafter_rounds` drafters — DeepSeek's
  DSpark, Hy4-Flash's DFly2, and Step-5's MTP-3, which declares `head_kind = .mtp` and runs on `drafter_round.Rounds` + `group_sched.Runtime` rather than `mtp_round.zig`, distinguished via `Drafter.usesDrafterRounds()`). `Drafter.Cache` (`MtpCacheRef`) is the per-request committed history of the arches that
  declare a `Cache`. Each operation (`forward`, `appendHistory`, `canRerankDrafts`, `draftSelect`, `draftShortlist`,
  `costSurface`, `dflashCostLadder`, `evSeed`, `setEvSeed`, `moduleOwned`, `makeCache`, `destroyHead`) is answered by the arch's
  `src/<arch>/<arch>_drafter.zig`, published as `drafter` in its `arch.zig`; an operation the module omits has the
  default stated on the method (no step, no shortlist, `MtpCostSurface.generic`, `CostLadder.neutral`). `arch/drafter.zig` imports no arch
  folder. Shared code asks `kind()` (`mtp`, `dspark`, `dfly2`), `batchesHeadRows()` and the cache's `positionDrift`,
  `reseedAfterForcedCommit` and `rebuiltFromTail`, never an arch.
- A DFlash2 round is `spec_dispatch.nextDflash`, which calls the loaded arch's `spec_rounds.nextDflash`: GLM's native round
  (`glm5_generate.nextGlmDflash`), or `dflash_round.zig`, the generic round Flash-Next and MiMo list. An arch whose
  `kinds` lacks `.dflash2` refuses a DFlash sidecar at load (`DrafterUnsupported`) and the round returns the same
  error. Block-drafter rounds (`DSpark` / `DFly2`) run through `spec_dispatch.nextDrafterRound` -> `spec_rounds.nextDrafterRound`. The gate every block drafter shares (`DFLASH_GATE_WARMUP`,
  `DflashGateWindow`, `dflashSerialPrice`) is in `dflash_policy.zig`.
- The launch settings a round reads (`--no-mtp-lookup`, `--max-mtp-ctx`) are copied into `Generator.opts`
  (`spec_types.RoundOpts`, a field every start path must set) when a request starts; no round reads
  `generate.mtp_lookup_disabled` or `generate.max_mtp_ctx`.
- Every MTP slot that reaches `mtp_tick.runMtpGroups` is Flash-Next or MiMo, and both run their rounds solo (a MiMo
  verify keeps a row's decode arithmetic only in its own forward; Flash-Next verify rows are expert bytes), so the
  group is a loop of solo ticks. The planner's batched head tick (`tryPlannerTick`) is the only grouped verify.
- A round's draft and history buffers are bounded by `MAX_DEPTH` and live on the stack; a chain deeper than that
  is `MtpDepthRange`.

## The head

- The head = the checkpoint's own QSA+MoE layer over the PRE-mixer stream (`Qwen4Mtp`, `MtpHeadRef.qwen4`):
  `capture_hidden(_all)` = `[B,L,hc*hidden]`, never the mixed 2560; head row r = (stream at r, token r+1) at query
  position r+1, so QSA takes a `pos_base`. A verify's captures stay lazy (`Ctx.verify_rows`) and ride the lm_head's
  dispatch; only a prefill chunk's settle, to let the chunk go.
- Per-request state is a `Qwen4MtpState` swapped onto the module (`qwen4MtpActivate` before EVERY head touch,
  including `Generator.thoughtPointTake` before `arch_state.markHeadCheckpoint`); nothing is module-owned, so MTP slots
  are not exclusive, and `qwen4MtpResetOwned` (on `QsaHistoryGap` retry, after releasing the retrying slot's own
  `legacy_gen`) leaves the shared module untouched whenever a sibling slot still owns `mtp_owner`.
- `--no-mtp` gates the IN-CHECKPOINT head too (`entry.mtp` reads `mtpChoiceFor`, logged `[mtp] on|off (<source>)`);
  an explicit `--mtp`/`--no-mtp` beats `model-settings.json` `mtp`. Under streaming (`admission.streamedMtpHead`), Qwen3.8 EXL3/STQ (`qwen4_exp` on `.exl3_k4`), DeepSeek-V4.1 (`deepseek_v41` on `.exl3_k4` and `.mxfp4_w123`, DSpark), Hy4-Flash (`hy_v4_flash` on `.exl3_k4` and `.bf16_fused`, DFly2), and Step-5 (`step5_vl` on `.exl3_k4` and `.bf16_split`, MTP-3) keep their head/drafter resident by default ([engine-expert-streaming](engine-expert-streaming.md)); MiMo, GLM, and unsupported layouts (such as Qwen BF16 fused) resolve off.
- An MTP-off Qwen load (resident or streamed) never reads the head's `language_model.mtp.*` tensors
  (`loadWeightsFromOpenDirMode`'s `drop_mtp`), so a head stored as its own shard (`mtp-0.safetensors`, 1.18 GiB on Sushi-STQ-2.75bpw)
  costs no transient and the bill (`indexedResidentSplit`, `mtp_on`) matches. Nothing turns the head on afterwards: a request's
  `enable_mtp:true` is ignored without a loaded head, and the launch flag outranks `model-settings.json`. MiMo's heads
  (`mimo2_load.loadHead`, through `arch/load.zig`) and DeepSeek's DSpark stages (`drafterOn`) already load only when MTP is on.

## MiMo's three heads

Moved to [mimo2-mtp](mimo2-mtp.md).

## Spec verify invariant

Mistral 5 batches adjacent equal-width GDP verify slots in waves of up to eight.
All waves finish writing the shared convolution output before replay takes row views,
so later waves avoid copying the entire buffer. Each slot restores history at the kept
prefix and either swaps in its own final state or replays the prefix from its live state.

- `cache.step = prompt_len + emitted`, t1 NOT in cache on entry, verify input `[t1, draft…]`, partial-accept
  correction from ORIGINAL `verify_logits[accepted]`.
- A block decoder checks its ENTRY token before drafting (`generate.tokenStops`); the token budget is a PRE-COMMIT
  invariant; a committed argmax is a `CommittedArgmax` (only `verifyArgmax` builds one, masking reserved ids).
- The `[think-bound]` log reports the generated token count when the reasoning budget triggers.
  It excludes the tokens the server forces to close the thought. The completion total still includes them.
- A reasoning budget (or loop-recovery close) keeps MTP on for the answer: the forced closer re-seeds the head
  (`mtpResumeAfterForced`: qwen4 head reset; MiMo's three heads take the hole like an adaptive serial block) and the slot
  ramps back through the serial exit. A round before the bound may emit at most the thought room (`decode_constraints.ThinkBound.room`):
  drafts are capped, the last room token runs serial, so the closer lands where serial decode lands it. Grouped rounds
  take the same per-slot cap (`plannerRowCap`, `capMtpRoundToThinkBound`; room 1 is a plain planner row), and a
  planner-owned slot rejoins the planner after the close instead of the serial ramp. DSpark takes the same cut
  (`drafterRowsForRoom`) and resumes by draining the commit (`drafterResumeAfterForced`); DFlash2 still decodes the answer plain.
- A verify's per-position SSM capture sits on the request's own entries and only the round's finish frees it: a round
  that fails before the finish frees it on its way out (`mtpRoundVerify`, `nextDflash`, the grouped `verify_ctx`), and
  `Slot.deinit` frees it with every other entry field. A grouped verify hands every row its outputs before any row's
  bias or penalty shift runs (`mtpGroupVerify`): a shift that fails on one row left the later rows' blocks unowned.
- A round that fails mid-encode leaves its dispatches in the engine's open pass; the cleanup drain's `endRequest` runs
  them before the slot's memory goes, and a buffer that pass binds is handed out again only behind it, so they hold
  and touch nothing past the failed request.
- `commitForcedTokens` forwards a spec exit's pending token alone before the forced ids, as the pipelined state did, so
  the forced ids take one width whichever state the bound fired in; folded in, the width followed the round plan
  (measured round times) and a greedy answer behind the close changed bytes from run to run.
- A repeat/presence/frequency penalty shifts every verify block right after its forward (`penaltyShiftRows`, solo,
  grouped and batched-head alike): row j is penalised over the committed ids plus the verify ids through j with
  the serial tick's own arithmetic (`seen_penalty.apply` over per-id counts), so MTP == serial holds. Drafts stay raw: exact
  acceptance is valid for any proposal, a penalty only lowers acceptance. A plain batched tick samples no penalty,
  so a penalised slot stays out of the planner's and the crowd's plain ticks and keeps its MTP round.
- Qwen3.8-Flash-Next's DFlash2 drafter verifies through the same forward, per-position capture and `ssmRollbackFromCapture`
  (GDN, PLE and QSA state), so the invariant above holds for it unchanged; a drafter named with `--drafter` outranks the head (MTP is the default)
  ([qwen4-arch](qwen4-arch.md#dflash2)).
- A grammar and a forced call disable spec (DeepSeek's DSpark drafts under a grammar, [dsv41-arch](dsv41-arch.md#dspark-grammar)); DFlash and the drafter also refuse a penalty. A request that
  asked for MTP and runs without it logs `mtp=disabled (<reason>)`.

## Cost and acceptance

- **A qwen4 verify row is BYTES, not dispatches**: a second row's own experts are read, so a depth-2 round ≈ 2
  serial forwards and prose accepts ~1.0. On the MCG K3 pack this no longer holds cleanly: verify rows cost
  ~4.6 ms each (28.2 / ~33.5 / ~37.5 ms at 2/3/4 rows) because routed experts are a minority of the bytes; measure
  before relying on either reading.
- **Off NAX (M1-M4) a qwen4 verify row is ~47% of a forward** (~16 ms of ~34 on an M2 Max; the M5 Max ~26%), spread
  over experts, GDN, HC and attention, so MTP nets ~1.1-1.35x there ([perf-baselines](qwen4-perf.md#m2max-decode)).
- Acceptance is a PROMPT-TYPE property (code ≫ prose; `--mtp-min-depth n --mtp-max-depth n` + `acc_idx=` on `[mtp-trace]`).
- **MTP is ON by default for Qwen and MiMo** (GLM keeps its head off and drafts with DFlash2; DeepSeek drafts with DSpark; Hy4-Flash drafts with DFly2) (owner policy, `request_admission.defaultEnableMtp` `served`): a request
  that omits `enable_mtp` runs the loaded head. `--no-mtp`, `"mtp": false` in `model-settings.json` or
  `enable_mtp:false` turn it off; an SSD-streamed pack loads with the head off (`[mtp] off (streaming; default)`,
  `model_load/settings.mtpDefaultOffUnderStreaming`) unless `admission.streamedMtpHead` holds: Qwen3.8 EXL3/STQ (`.exl3_k4`), DeepSeek-V4.1 STQ & MXFP4-W123 (DSpark), and Hy4-Flash STQ & BF16 (DFly2) keep it resident. The load-time bill prices the
  head's KV whenever it runs by default (`bills.mtpHeadDefaultOn`).
- **Concurrent qwen4 MTP streams can share a verify**: the group planner (on by default;
  a request opts out with `enable_batch_mtp:false`) runs a grouped round (`[mtp-planner] rows=N widths=…`, at info when the chosen widths change or a standing choice primes a head, at debug
  for a probe, its prime tick included, and the tick that returns from it; row-axis
  verify) via `mtp_tick.runPlannerTicks` when it prices one cheaper. When the planner declines the
  tick, remaining slots fall back in `scheduler.runSideTick`: two interleave via `mtp_tick.runMtpGroups`, and past `mtp_tick.mtpCrowdThresholdFor` (`sched_policy.crowdFits`) they decode plain (`mtp_plain_tick`).
  **One row never takes the group's speculation with it**: a row that cannot probe (a plain request, a thought room of
  1, under 96 tokens left) rides a calibration or recovery round at width 0 while the rows that can, probe
  (`planProbe` declines when none can, or by price: [below](#batched-mtp)); a row that cannot ride the planner's tick at all (a penalty or
  another non-batchable verdict, M-RoPE, an `enable_batch_mtp:false` opt-out, a context the pad-waste cap leaves out)
  decodes in the regular path while the others group (`plannerRowFits`, `plannerRows`). **A model's rows are a planner
  run of their own** (`runPlannerTicks`, model order as the batched path's): a request of another model decoding in the
  same tick, DeepSeek's included, takes none of the Qwen rows' grouping, and each model's work stays in its own turn's cap.
  A price key names a round as `observeGroupRound` records it: its proposal bit is whether the chain keeps its drafts'
  probabilities (`mtp_policy.mtpKeepsDraftProbs`; a served request draws at positions and keeps none), never the draft
  temperature alone. A key no round writes leaves the planner no price, and it never drafts those rows. Four MTP streams on MCG K3
  aggregate ~85 tok/s; a linear model of the measured verify-row cost predicts ~95-125 with merged verify at depth
  2-3. Measure before any code.
- <a id="batched-mtp"></a>**The planner prices a round by its own work, and one ceiling bounds it**
  (`mtp_group_planner.consider`, `mtp_tick.planProbe`):
  - A price is the round's measured wall (`observeGroupRound`'s tick stopwatch, the plain tick's `price_watch`). The
    time between two of a row's publishes is no part of it: that gap holds whatever the scheduler ran in between (a
    prefill chunk, a restore), which is not a property of the shape. `[mtp-planner-stats] max_gap_ms` is the decode
    time charged to the row between two publishes (`plannerOutputClock`: the `Slot.decode_ns` delta), a reading only.
  - A round the planner chooses is refused when its measured upper bound (mean + 2 sigma) passes
    `sched_policy.STALL_CEILING_MS` (250 ms, no flag), the one constant that names how long a round may hold a row's
    next token back.
  - **A probe is refused only by a standing price** (`Need.standing`: `MIN_SAMPLES` fresh rounds since any reseed, seen
    within the table's last `RESEED_GAP` samples) of its drafting rows (their shape, a narrower one scaled, or their
    halves) plus a standing price of the plain tick for any rows that ride at width 0. The prior drawn from the plain
    tick never refuses one (the probes are what measure it), nor does one round (an outlier), nor a price the table has
    moved past: a refused shape is observed no more, so a refusal that could not lapse would hold for the server's life.
  - **A fresh head is priced by its rows' recurring rounds** (`plannerRecurringInputSame`, `cold`): the round after a
    prime runs at a head history no round is ever recorded at, so a probe priced there alone would always pass.
  - **A probe counts where its sample is recorded** (`recordRound`, `mtpPlannerProbeRecorded`), so the round after a
    prime or a width change, whose sample is dropped, spends none of the row's bounded probes. **A refused probe
    ends the row's calibration** (`CALIBRATION_DONE`, resetting recovery's idle anchor; a refused recovery waits out its
    idle tokens again): it ran no round to count, and without that a prime, one unrecorded round and the refusal would
    repeat while the request decodes. The bounded recovery probes retry once the rows change.
  - Gate a change here on per-slot decode tok/s with the arms interleaved; MTP engagement is a diagnostic.
- **One record of a row's stop** (`Generator.stop_token`; `Slot.stopToken` reads it, the scheduler keeps no copy):
  the `[stop]` line, the decode-end point and the reply's reader take the same token. Two functions write it:
  `endTurnOn` in the generator's own decode paths (an end-of-turn id, the pad that closes a run, a grammar that
  refuses the transition) and `rowStop` for a token a scheduler tick sampled and publishes. A joined plain tick
  forwards the token of the tick before and samples the next, so a row that samples its end of turn stops with
  nothing forwarded past its reply.
- <a id="greedy-shortlist"></a>**A greedy MiMo forward reads the trunk head through the drafts' shortlist**
  (`mimo2_shortlist.readout` through `arch_state.headShortlist`, up to 16 argmax-only rows, serial ticks and verify rows alike): the coarse top-32 per row,
  re-scored through the full head (the same qmv, so each value is the full readout's), every other id -inf. The copy
  exists with MTP or without, so MTP == serial holds by construction. Gate `sampler.argmaxOnlyRequest` (greedy or
  top-1; no penalty, grammar, forced call); `kld` reads the full head. Not certified: a full argmax
  outside the top-32 changes the token; `SUSHI_LMHEAD_SHORTLIST_AUDIT=1` counts such rows, `SUSHI_LMHEAD_FULL=1`
  reads the full head ([perf-baselines](mimo2-perf.md#mimo-lmhead-shortlist)).
- **Drafts shortlist on a coarse lm_head copy and re-score exactly** from the MIXER output
  (`buildRerankCoarse`/`rerankShortlist`/`fullReadoutArgmax`, `StepWant.mixed`). Covers affine/MXFP, dense BF16
  (chunked row quantization + 32-row gather matmul), and 4D STQ trellis heads (`requantizeStqRows` via grouped-bank
  `I_128` decode + `rescoreStqTop32` gathering the 32 fixed 128-column Hadamard blocks, `< 1.7%` of vocab, zero new
  Metal kernels, fixed D97 shapes; 3-bit default on 5-bpw+ heads for 100% top-32 recall, stepping down to 2-bit on
  3-bpw heads, billed uniformly by `bills_policy.rerankCoarseBill`). A greedy target drafts the argmax (byte-identity
  contract); a sampled target draws from the re-scored top-32 (`mtpDraftStepPath`); draft temperature is per family.

<a id="depth-range"></a>
## Depth range

- **`--mtp-min-depth N` / `--mtp-max-depth N` bound every depth the planner picks** (`src/mtp_depth_bounds.zig`): the
  EV plan's base and extension (`mtpPlanInBounds`), the windowed controller, the grouped planner's row widths
  (`plannerWidth`; a plain tick is not a depth and stays), the width trial, and a prompt lookup's draft count. Both are
  1..8; `min > max` exits at startup. The boot logs `[mtp] depth range lo..hi (source)`.
- **Defaults are the planner's own**: min 1, max the cost profile's cap (8 on an eligible M5 NAX target, else 6, lower on
  a measured per-silicon row, 3 under `SUSHI_MTP_ADAPTIVE=0`). An explicit max is also the table's ceiling (no
  trusted-width climb past it), and a min above the default cap lifts it. A MiMo head count or verify row budget below
  `--mtp-min-depth` wins over it.
- **`min == max` pins one depth**: every round drafts it, with no EV plan, EV seed, depth demotion or sticky disable
  (the byte bar's and the acceptance meter's mode, `acc_idx=` on `[mtp-trace]`); the round-cost table is not persisted.
  A `min` above 1 also keeps the depth-1 sticky disable from ever firing.
- **Calibrate per machine**: boot `--mtp-min-depth N --mtp-max-depth N` for each N on one prompt set (same boot rules as
  [process-measurement](process-measurement.md)), read `[spec-stats]` tok/s per N, then set max where the curve turns
  down and min where a shallower round never wins.

<a id="lookup"></a>
## Prompt lookup inside the round

- **A lookup stands in for the chain when the output copies its context** (`mtpLookupChain`, ported from mlx-serve
  #523/#533): the last 3 committed tokens plus t1 matched earlier in the prompt or output, agreeing back 8+ tokens,
  make the drafts with no head forward. On by default for the qwen4 and MiMo heads; `--no-mtp-lookup` turns it off (and GLM DFlash2's lookup chains with it).
- **An ordinary match (suffix under 32) must agree past the start of a line**: a unified diff echoes the file's
  lines behind a `-`/`+`/space prefix, so its matches agree to the end of one line and fail at the next (-4.8% on
  the diff before the rule, -1.6% after). A line's own last token (`):\n`) agrees whatever the next line starts
  with, so a break counts only with agreement after it ([perf-baselines](qwen4-perf.md#mtp-lookup)).
- **At most 8 drafts (9 verify rows)**: `MtpHistStash.host_ids` holds `MAX_DEPTH + 1` committed ids, and 9 rows is
  the widest verify whose rows match the decode tick (`sdpaTickIdenticalGroups`), fewer where the arch's
  `mtpVerifyDraftsMax` says so (7 drafts on a qwen4 trellis trunk without matrix units). Upstream drafts 14.
- **The gate prices both rounds from the planner's own `MtpCostSource`** (measured width row, else the EV surface):
  a lookup of k drafts reads the table's runtime lookup row, else the MTP round at k without its k head steps. The
  lookup row is never stored, and the first round at each draft count is dropped as its compile.
- **The MTP side is priced at the width its rounds draft** (`mtpLookupPriceWidth`: the request's drafted-per-round
  EMA inside [m_lo, m_hi]), the width its acceptance EMA came from. Priced at a two-chunk plan's m_lo, a copy after a
  prose request (m_lo 1 extending to 3, ~2.7 accepted) read MTP as a 3.7-token one-draft round and ran half its lookup
  rounds (MiMo 2.3bpw: 33 vs 66 per 550-token copy; 62 with the fix, same bytes).
- **A lookup round feeds no EV, depth, planner, round-cost, regime or adaptive-serial price state**, and the MTP
  round after one stays untimed; an untimed round ends the regime interval (`mtpRoundUntimed`), or the next MTP
  round is billed for it.
- **A lookup round applies the pending history stash** (`mtpApplyStash`): left pending, it grows across lookup
  rounds into one oversized head forward.
- **On MiMo a lookup drafts no wider than its verify keeps decode rows** (`mtpLookupDraftCap` =
  `mtpVerifyDraftsMax(config)`, from `arch_state.verifyRowsMax`); its stash append is the head-generic `mtpApplyStash`, and a lookup as round 1 leaves the
  prompt's lazy head catch-up to the next head forward, as an MTP round 1 does.
- **Declined** for a batched head and in planner-owned rounds; a serial block (adaptive serial past 32k) runs none
  either. An explicit depth range holds it: at most `--mtp-max-depth` drafts, and a lookup shorter than
  `--mtp-min-depth` is declined, so a pinned depth takes only the lookups that fill it.
- **Output**: greedy is serial byte for byte (every row is a decode tick's); sampled keeps the target distribution; on
  MLX's stream seeded text differs from lookup-off as the draws land elsewhere. A lookup draft is a point mass, kept
  with probability p (no q rides it).
- **Measured on Sushi-3bpw**: copies and edits of a file +16-21%, a write_file tool call +9-11%, long-context edits
  +18-24%; diff, new code and prose inside noise ([perf-baselines](qwen4-perf.md#mtp-lookup)).
- **Measured on MiMo 2.3bpw** at seven drafts (8-row verify): a verbatim copy +23%, a rename +19%, prose unchanged;
  at three drafts it was neutral, since the heads already land ~3.9 tokens per round on a copy
  ([perf-baselines](mimo2-perf.md#mimo-verify-8)).
- Engagement: `[mtp] prompt-lookup drafts engaged: k=… suffix=…` once, `[spec-stats] … lookup=rounds/drafted/landed`
  and `lookup_table=`. A/B driver: `tests/bench_mtp_lookup.sh`.

## Verify price by rows

A verify row costs about 2.9 ms on Flash-Next STQ-2.75 at every width from 2 to 8, with no step at five or seven rows
([qwen4-perf](qwen4-perf.md#verify-rows8)). GDN rollback replays the accepted rows from the pre-verify state
(`SSMCacheEntry.spec_replay`, `ssmRollbackFromCapture`) instead of picking one of R stored states; the S=2 fold and the
chain/group paths still capture per row. A 9-row verify (an 8-draft prompt lookup) is a code round's most common lookup: on a
trellis-trunk pack it once took the prefill GEMM for every trunk projection, 57 ms against 34 at 8 rows
([qwen4-perf](qwen4-perf.md#verify-rows9)). The single-stream verify features (`verifyFeatureEnabled`, the fused GDN step)
serve up to `SINGLE_VERIFY_ROWS_MAX` (9) rows. `dflash_policy.ladderFor(drafter.dflashCostLadder(xfm))` (backed by `qwen4_drafter.dflash_cost_ladder` on Flash-Next) is that table plus the 4 ms a DFlash2 round pays whatever its width.

## Round cost table

- A solo drafter probe adjusts the smoothed plain cost by a factor of ⅛ to 8. A change over 10% corrects
  the marginal row cost toward its prior if the old baseline biased it in the opposite direction.
  Streamed fast backoff keeps its own smoothed plain cost across serial and pipelined samples and one-row
  verifies. A probe can raise that reference, since a warm probe can underprice cold expert reads.

- **Round cost is MEASURED** per model/width/KV bucket from live single-chunk rounds (`round_cost.zig`;
  `SUSHI_MTP_COST_TABLE=0` = prior only); width trials m_lo then m_lo+1 never m_lo−1; the silicon depth row is a
  COLD-START cap.
- **Epoch-moved ticks never feed timing gates or cost tables** (`Generator.epoch_moved`, set by `enterEpoch` whenever
  another prefill unit or cleanup ran between decode ticks): MTP (`mtp_policy`, `mtp_tick`), drafter rounds
  (`drafter_round`: DFly2/DSpark solo + grouped `hy4_sched`/`dsv41_sched`), GLM native DFlash2 (`glm5_generate`), and
  generic DFlash2 (`dflash_round`, excluding `epoch_moved` rounds from both `dflash_wall_ms` and `DflashGateWindow`'s
  clean round/accepted counters) drop timing observations on the first tick after an epoch move so async prefill GPU
  tails cannot poison cost models or trip sticky runtime disables.
- **The KV grid is per arch** (`round_cost.layoutFor`): qwen4 edges to 256k; MiMo on to 512k and 768k, since its global
  layers read every key. On one `32k+` cell MiMo dropped nearly every 64k-256k round as implausible against 32k cells.
- **`[spec-stats] … stalls=N/max_ms`** counts this request's rounds slower than twice the median round at their width
  (`round_cost.RoundLog`), so an info-level log shows a hiccup the table dropped quietly; smooth reads `stalls=0/0`.
- **Totals on the metrics endpoints**: `Generator.specTotals` (the sums `[spec-stats]` prints) is added to the process
  counters by `slot_outcome.finishSpec`, once per request, at the same two seams that log the line (`finishSlot`, the
  cancelled-at-cleanup path), so the decode loop pays nothing. Fields and formulas:
  [server-http-apis](server-http-apis.md#speculative-and-tier-counters).
- **One `[spec-stats]` per request**: `finishSlot` writes it for a finished slot, the cleanup drain for one cancelled
  mid-decode (a streamed stop-sequence cut, a client that left), so streamed rounds are timeable from the log.
- **The regime gate** compares the two round SHAPES at one base depth: two-chunk (draft m_lo, sync on the chain's
  confidence, maybe extend to m_hi) against single-chunk at m_lo, each as round wall over tokens. A round emits 1..m+1
  tokens, so each shape is judged on the running mean of `MTP_REGIME_MIN_SAMPLES` rounds or more; a verdict on one
  round per shape judged acceptance luck (the 40-70 ms/tok first verdicts on Flash-Next, then 128 rounds throttled).
- **The base plan reads the table's realized tokens and keeps the confidence-gated chunk B at every KV.** One chunk
  planned from the acceptance EMAs below 8192 KV (never shipped, reverted) ran depth ~5 rounds on 4bpw's llmprobe decode
  for -11% and won 6% on its 2k rung: a wash ([perf-baselines](qwen4-perf.md#mtp-depth-policy)).
- Persistence is OPT-IN (`SUSHI_ROUND_COST_PERSIST=1`); an A/B with the table live measures the TABLE, so set
  `=0` on BOTH arms. A round's wall is between round ENDS, so an interval the scheduler's loop ran other work in (a
  prefill chunk) is no sample: the clocks carry the loop's epoch ([server-lifecycle](server-lifecycle.md#the-loop)).
- **The EV seed lives on `Qwen4Mtp`** (`ev_seed_accept`/`ev_seed_m_lo`), per loaded model; publish AND consume
  decline under a pinned depth. `spec_kind.MtpCostSurface` (`{ ev_costs, calibrated }`) comes from the arch drafter's
  `costSurface` runtime fingerprint (`qwen4_cost_profile.qwen4G17CostSurfaceForKv`): Qwen4 / Qwen4-MoE STQ packs
  (`.exl3_k4`) engage `QWEN4_STQ_NAX_SURFACE` (`.calibrated = true`, flat to `flat_max = 6`) on NAX and
  `QWEN4_STQ_SIMD_SURFACE` (`.calibrated = false`, preserving per-silicon cap-4 cold-start fences while replacing
  `.generic`'s dense-27B prior) off NAX ([perf-baselines](qwen4-perf.md#qwen4-stq-rerank-prior)); unmeasured packs keep `MtpCostSurface.generic`.
- <a id="adaptive-serial"></a>**Adaptive serial** (qwen4 at kv >= 32k, MiMo at kv >= 64k via
  `arch_config.Facts.mtp_adaptive_min_kv` in `src/mimo2/arch.zig`, read by `mtp_policy.mtpAdaptiveMinKvFor`: below it MiMo's rounds beat serial even on prose,
  [perf-baselines](mimo2-perf.md#mimo-mtp-vs-serial)): the plan's base width is voted against the bucket's measured serial token
  (table AND this request's 16-round window must both lose by 5%, three rounds running). A serial request re-enters
  MTP when its OWN KV bucket changes: the read bucket maps a never-measured bucket back onto the switch's, so a
  request that went serial at 33k stayed serial to 91.8k (main 36ae6d0, Sushi-3bpw, kv8, temp 1 thinking).
  At 211k keys MiMo prose reaches serial speed while code keeps MTP; all eight replayed responses preserve bytes
  and cache counts ([measurement](mimo2-perf.md#mimo-adaptive-serial)).

## Reproducibility

- **Greedy MTP output is serial's byte for byte, auto mode included**: every verify row computes its position with
  the decode tick's arithmetic at any width the plan can pick (`mtpVerifyDraftsMax`: `MAX_DEPTH` drafts on an affine
  qwen4 trunk, at most `rowsMax` rows on a trellis one, `MIMO_VERIFY_ROWS_MAX` rows on MiMo; the load holds its depth
  range there and every round reads the cap again, since a machine can lose its wide arm after the load), so the width
  a round takes cannot flip a greedy token.
- `test_mtp_equivalence.sh` compares full output bytes with `--no-mtp` and acquits nothing
  (`test_mtp_equivalence_strict.py`); its servers boot `--prefix-cache-disk off` (RAM retention is off by default).
- **On the engine a sampled draft stands while it is the target's draw at its position** (`mtpDrawsAtPositions`: a draw
  root): draft and verify row j take the key of the position they predict (`sampler.shortlistDraw`,
  `sampler.verifyDraws`, the serial step's `engineDraws`), so every emitted token is the serial step's draw from its
  row, and where rows are the serial step's bytes (STQ) a seeded request says the serial text whatever the plan; no
  host PRNG, p/q ratio or residual. MLX's stream keeps a draw counter, so its sampled text
  follows the round times: a seeded byte comparison there pins the plan (`SUSHI_MTP_ADAPTIVE=0
  SUSHI_MTP_COST_TABLE=0`, or a pinned depth).
- **Trellis (STQ) trunk projections are row-invariant per arm**: a verify row equals its serial tick bit for bit on the machine's own arm (NAX where present, else SIMD, exact rows); NAX and SIMD boxes may differ from each other, the accepted cross-hardware rule ([engine-exl3-experts](engine-exl3-experts.md#dense-linears)). Without matrix units that arm holds 8 rows (`rowsMax`) and a ninth sends the block to the sorted GEMM, so `qwen4_state.Ctx.verifyRowsMax` (dispatched via `arch_state.verifyRowsMax`) caps an STQ verify there.
- Pinned-depth outputs are byte-equal to the pack's own no-MTP greedy (48/48 on two K3 packs).
- The router and shared-expert gate run the dense-rows kernel at every width, serial decode included, so one arithmetic
  serves a row whether it decodes alone or verifies beside others on any device
  ([qwen4-perf](qwen4-perf.md#verify-rows8)). It replaced `SUSHI_MTP_DENSE_ROWS=1`, which one equivalence run failed
  while it was off by default.

## Head KV and norms

- **Head KV**: dense by default; `--mtp-head-kv-quant` opts qwen4's into `--kv-quant` (billed at its effective width
  either way, `mtpHeadKvBytesPerToken`; MiMo's heads keep their dense window and the boot log says the flag does
  nothing there, `qwen4_flags.mtpHeadKvLine`); a spec sidecar under another scheme is declined at restore and rewritten
  on the next commit. Head persistence with its QSA half: `tests/qwen4/test_qwen4_mtp_head_persist.sh`.
- **One acceptance rule, the exact one.** Temperature < 0.01 (`sampler.isGreedyTemperature`, shared with serial
  sampling) takes the argmax check (`mtpAcceptRowGreedy`); a sampled request keeps a draft while it is the target's
  draw at its position on the engine, and by the p/q ratio with a residual correction on MLX. The lossy `typical` and
  TokenV3 rules and the greedy tail (`--mtp-typical`, `--mtp-tokenv3`, `--mtp-greedy-tail`, settings `mtp_acceptance`
  and `mtp_greedy_tail`) are removed ([flags](flags.md#removed)): they bought sampled speed with text that differs
  from serial, where the position-keyed rule makes a seeded sampled request on the engine repeat the serial text.
- **Norms**: publish packs carry FOLDED head norms (the converter folds them).

<a id="ple-defer"></a>
## The deferred PLE leaf

The deferred PLE leaf is filled before anything evaluates the build (`ForwardCtx.ple_defer` + `flushDeferredPle`,
set + flushed by BOTH `lazyForward` and the MTP verify build; `pleClaimSpecCapture` claims the spec slot at BUILD
time): a host token read inside the graph build serialized the build with the GPU, and a capture evaluated before
the fill saw a zero PLE.
