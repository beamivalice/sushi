const std = @import("std");
const test_note = @import("test_note.zig");
const mlx = @import("mlx.zig");
const model_handle = @import("model_handle.zig");
const trunk = @import("trunk.zig");
const tokenizer_mod = @import("text/tokenizer.zig");
const model_mod = @import("model.zig");
const log = @import("log.zig");
const decode_constraints = @import("text/decode_constraints.zig");
const token_mask = @import("text/token_mask.zig");
const rp_mod = @import("reasoning_protocol.zig");
const stop_seq_mod = @import("stop_sequences.zig");
const io_util = @import("io_util.zig");
const sched_policy = @import("sched_policy.zig");
const mtp_lookup = @import("mtp_lookup.zig");
const mtp_mod = @import("mtp.zig");
const round_cost = @import("round_cost.zig");
const spec_cost_gate = @import("spec_cost_gate.zig");
const spec_stats = @import("spec_stats.zig");
const group_planner = @import("mtp_group_planner.zig");
const seen_penalty = @import("seen_penalty.zig");

const Trunk = trunk.Trunk;
const arch_state = @import("arch/arch_state.zig");
const Tokenizer = tokenizer_mod.Tokenizer;
const ForwardCtx = model_handle.ForwardCtx;
const SSMCheckpoint = trunk.SSMCheckpoint;
const captureSsmCheckpoint = trunk.captureSsmCheckpoint;
const dflash_mod = @import("dflash.zig");
const dflash_policy = @import("dflash_policy.zig");
const drafter_rows = @import("drafter_rows.zig");
const prefix_arch = @import("arch/prefix.zig");
const DflashModel = dflash_mod.DflashModel;
const KVCache = trunk.KVCache;
const sampler = @import("sampler.zig");
const prefill_plan = @import("prefill_plan.zig");
const mtp_plan = @import("mtp_plan.zig");
const degenerate = @import("degenerate.zig");
const drafter = @import("arch/drafter.zig");
const spec_commit = @import("spec_commit.zig");
const spec_kind = @import("spec_kind.zig");
const spec_types = @import("spec_types.zig");
const arch_cooler = @import("arch/cooler.zig");
const Constraint = decode_constraints.Constraint;
const forcedBoundaryCanContinue = decode_constraints.forcedBoundaryCanContinue;
const Pending = spec_types.Pending;
const isEosId = spec_types.isEosId;

/// `--no-mtp-lookup`: no prompt-lookup drafts in MTP rounds or GLM DFlash2 chains .
pub var mtp_lookup_disabled: bool = false;

pub fn tickUbenchN(raw: ?[*:0]const u8) u32 {
    const v = raw orelse return 0;
    if (v[0] == '0') return 0;
    return std.fmt.parseInt(u32, std.mem.sliceTo(v, 0), 10) catch 0;
}

var tick_ubench_left: ?u32 = null;

pub fn tickUbenchArmed() bool {
    if (tick_ubench_left == null) {
        tick_ubench_left = tickUbenchN(std.c.getenv("SUSHI_DECODE_TICK_UBENCH"));
    }
    return tick_ubench_left.? > 0;
}

fn tickUbenchConsume() void {
    if (tick_ubench_left) |*n| {
        if (n.* > 0) n.* -= 1;
    }
}

const TickKind = enum(u2) { fwd, sample, resolve, eval };

const TickProf = struct {
    on: bool,
    wall: io_util.Stopwatch,
    ns: [4]u64 = @splat(0),

    fn begin() TickProf {
        if (!tickUbenchArmed()) return .{ .on = false, .wall = undefined };
        return .{ .on = true, .wall = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io()) };
    }

    fn mark(self: *const TickProf) u64 {
        if (!self.on) return 0;
        return self.wall.read();
    }

    fn add(self: *TickProf, kind: TickKind, t0: u64) void {
        if (!self.on) return;
        self.ns[@backingInt(kind)] += self.wall.read() - t0;
    }

    fn finish(self: *TickProf) void {
        if (!self.on) return;
        const wall = self.wall.read();
        const fwd = self.ns[@backingInt(TickKind.fwd)];
        const sample = self.ns[@backingInt(TickKind.sample)];
        const resolve = self.ns[@backingInt(TickKind.resolve)];
        const eval = self.ns[@backingInt(TickKind.eval)];
        const accounted = fwd + sample + resolve + eval;
        const rest = if (wall > accounted) wall - accounted else 0;
        const ms = struct {
            fn f(n: u64) f64 {
                return @as(f64, @floatFromInt(n)) / 1e6;
            }
        }.f;
        log.info("[tick-ubench] wall={d:.3} ms fwd={d:.3} sample={d:.3} resolve={d:.3} eval={d:.3} rest={d:.3}\n", .{
            ms(wall),
            ms(fwd),
            ms(sample),
            ms(resolve),
            ms(eval),
            ms(rest),
        });
        tickUbenchConsume();
    }
};

/// `--max-mtp-ctx N`: MTP stays off past N context tokens (0 = unlimited). Read by the HTTP
/// admission gate and by `nextMtp` per round (`mtp.mtpCtxWithinLimit`).
pub var max_mtp_ctx: u32 = 0;

/// In tests, the most MLX held as a prefill's chunk starts: the cache and the state the forward carries in, none of a
/// forward's transient.
pub var held_between_chunks_for_test: usize = 0;

pub const MtpHeadRef = drafter.Drafter;
pub const MtpCacheRef = MtpHeadRef.Cache;

/// An MTP committed-history cache restored from the prefix cache, plus the
/// absolute target position its index 0 represents.
pub const MtpRestored = struct { cache: MtpCacheRef, base: usize };

test "decode tick ubench count is off unless a positive integer" {
    try std.testing.expectEqual(@as(u32, 0), tickUbenchN(null));
    try std.testing.expectEqual(@as(u32, 0), tickUbenchN("0"));
    try std.testing.expectEqual(@as(u32, 1), tickUbenchN("1"));
    try std.testing.expectEqual(@as(u32, 8), tickUbenchN("8"));
}

pub const LogprobEntry = struct {
    token_id: u32,
    logprob: f64,
};

pub const TokenLogprob = struct {
    token_id: u32,
    logprob: f64,
    top: []LogprobEntry,

    pub fn deinit(self: TokenLogprob, allocator: std.mem.Allocator) void {
        allocator.free(self.top);
    }
};

/// Generation result (for non-streaming use).
pub const GenerationResult = struct {
    text: []u8,
    token_ids: []u32,
    prompt_tokens: u32,
    completion_tokens: u32,
    finish_reason: []const u8,
    prefill_tps: f64,
    decode_tps: f64,
    /// Wall-clock nanoseconds spent on prefill (prompt processing).
    prefill_ns: u64 = 0,
    /// Wall-clock nanoseconds spent on decode (token generation).
    decode_ns: u64 = 0,
    /// Prompt tokens served from a KV-cache prefix (the hot prefix cache).
    /// `prompt_tokens - cached_tokens`
    /// is what was actually run through the model this turn, so `prefill_tps`
    /// reflects real compute rather than an inflated full-prompt rate.
    cached_tokens: u32 = 0,
    /// Non-null only when the degenerate-tail guard cut this generation:
    /// the `finish_details.type` value emitted beside `finish_reason`
    /// ("stop" for loop cuts — see `slot_outcome.loopStopReason`).
    /// Static string; nothing to free.
    finish_details: ?[]const u8 = null,
    /// Absolute byte offset into `text` where the constrained JSON payload
    /// begins, when a reasoning protocol was active and the payload began.
    /// 0 = direct answer. Null when no protocol ran, the payload never began
    /// (completion cap mid-reasoning), or the boundary fell outside the
    /// emitted (loop-trimmed) tokens.
    constraint_payload_byte: ?usize = null,
    /// Time the prefix lookup and restore took, reported apart from `prefill_ns`; null when no lookup ran.
    restore_ns: ?u64 = null,
    spec_mode: Generator.SpecMode = .none,
    /// Where a stop sequence that ended the generation is read from: a stream's text is cut by its gate (which
    /// carries the match), a non-stream text still holds the stop (`stop_sequences.cut`).
    stop_source: stop_seq_mod.Source = .whole,
    /// Per-token logprobs captured when requested (`logprobs` field on `/v1/completions`), aligned with `token_ids`.
    token_logprobs: ?[]TokenLogprob = null,

    /// Frees everything the result owns, allocated by `allocator`: `text`, `token_ids`, and any `token_logprobs`.
    pub fn deinit(self: GenerationResult, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        allocator.free(self.token_ids);
        if (self.token_logprobs) |tlps| {
            for (tlps) |lp| lp.deinit(allocator);
            allocator.free(tlps);
        }
    }
};

/// Throughput in tokens/sec. Returns 0 when no time elapsed so unmeasured paths
/// report 0 rather than inf / NaN.
pub fn tokensPerSec(tokens: u64, elapsed_ns: u64) f64 {
    if (elapsed_ns == 0) return 0.0;
    const tok_f: f64 = @floatFromInt(tokens);
    const ns_f: f64 = @floatFromInt(elapsed_ns);
    return tok_f * @as(f64, @floatFromInt(std.time.ns_per_s)) / ns_f;
}

/// True prefill compute throughput: divides by the tokens actually pushed through
/// the model (prompt minus the prefix served from KV cache). A near-full cache
/// hit therefore reports the small suffix's real rate, not an inflated
/// full-prompt number. With `cached_tokens == 0` this is just the full-prompt
/// rate, matching the pre-instrumentation behavior.
pub fn prefillTokensPerSec(prompt_tokens: u32, cached_tokens: u32, prefill_ns: u64) f64 {
    const uncached: u32 = if (prompt_tokens > cached_tokens) prompt_tokens - cached_tokens else 0;
    return tokensPerSec(uncached, prefill_ns);
}

/// The assistant window as prefill left it, committed with the prefix.
pub const SpecWindow = struct { snapshot: trunk.KVCacheSnapshot, base_pos: usize };

/// A prefill checkpoint at absolute `pos`: the slot's SSM entries, the GLM request's KDA state, or DeepSeek's whole request state.
/// `to_ssd`: a write-through takes the point to the SSD tier before the next forward, so DeepSeek's shares its rows.
pub fn capturePrefillCheckpoint(allocator: std.mem.Allocator, xfm: *Trunk, ctx: *const ForwardCtx, arch_request: ?arch_state.RequestRef, pos: usize, to_ssd: bool) !SSMCheckpoint {
    if (try prefix_arch.captureCheckpoint(allocator, xfm, ctx, pos, to_ssd)) |cp| return cp;
    if (arch_request) |request| return prefix_arch.captureRequest(allocator, request, pos, xfm.s);
    return captureSsmCheckpoint(allocator, ctx.ssm_entries.?, pos, xfm.s);
}

/// Reserve this request's cache capacity, bound its growth at the request's last row (`max_tokens` is the clamped
/// reply, `past_end` the speculative rows past it, as `bills.cacheCapacityTokens` prices them), and grow the restored
/// layers to the reservation before the prefill's first chunk writes (`KVCache.growToReservation`). Returns the
/// reserved tokens.
pub fn reserveRequestCapacity(cache: *KVCache, config: *const model_mod.ModelConfig, total_ctx: u64, max_tokens: u64, chunk: u64, past_end: u64, s: mlx.mlx_stream) !u64 {
    const reserved = prefill_plan.reservedPrefillTokens(config, total_ctx, max_tokens, chunk, past_end);
    cache.reserve(@intCast(reserved));
    cache.bound(@intCast(KVCache.requestEnd(total_ctx, max_tokens, total_ctx +| max_tokens, past_end)));
    try cache.growToReservation(s);
    return reserved;
}

/// Step-based generator. Call `prefill_job.init` / `PrefillJob` to prefill, then `next` per token.
/// Uses a fully-lazy async pipeline matching mlx-lm: sample + next forward are
/// built as a single lazy computation graph, async_eval'd together. The GPU
/// never idles between token generation steps.
pub const Generator = struct {
    xfm: *Trunk,
    /// Forward-pass context. Stores per-request KVCache pointer, moe_seq_offset
    /// pointer, ssm_entries slice, vision_embeddings handle, and capture_hidden
    /// override. The legacy single-slot path uses `xfm.defaultCtx()` (pointing at
    /// the Trunk's own fields). Phase 2 concurrent batching constructs a
    /// per-slot ForwardCtx pointing at the slot's own KVCache, etc., so multiple
    /// generators can share one Trunk's weights without colliding on
    /// per-request state. Stored by value; `&self.ctx` is what we pass to
    /// `xfm.forwardWith` / `lazyForward` / drafter step.
    ctx: ForwardCtx,
    tok: *const Tokenizer,
    next_token_id: u32,
    step: u32,
    /// `step` at the last `mlx_clear_cache()`. Advanced only by `advanceStep`,
    /// which is the ONE place `step` may move.
    last_cache_clear_step: u32 = 0,
    max_tokens: u32,
    sampling: sampler.SamplingParams,
    prompt_tokens: u32,
    completion_tokens: u32,
    finish_reason: []const u8,
    finish_details: ?[]const u8 = null,
    done: bool,
    /// The EOS (or pad) that ended generation, when one did; never part of `generated_ids`' accounting. The one record
    /// of it: `endTurnOn` and `rowStop` write it, and the slot reads it (`Slot.stopToken`).
    stop_token: ?u32 = null,
    eos_token_ids: []const u32,
    generated_ids: std.ArrayList(u32),
    /// Degenerate-tail detection must not reconsider a reasoning loop after
    /// its boundary has activated the final-answer grammar. The scheduler
    /// scans only this suffix; a later loop in the answer is still handled by
    /// the ordinary repetition-stop policy.
    loop_guard_start: usize = 0,
    loop_guard: degenerate.TailGuard = .{},
    consecutive_pad: u32 = 0, // count of consecutive token-0 (pad) generations
    timeout_ns: u64, // 0 = no timeout; measures SILENCE, not total time (see StallClock)
    stall: degenerate.StallClock = .{},
    timer: io_util.Stopwatch,
    /// The scheduler's epoch as of this request's last tick (`enterEpoch`): it moves whenever the loop ran something
    /// that is not a request's own decode, and a clock below that spans a move has no sample
    /// (`sched_policy.EpochClock`). A Generator no loop drives never moves.
    work_epoch: u64 = 0,
    /// Set by `enterEpoch` when `work_epoch` advances; cleared after the first tick/observation so an async prefill
    /// GPU tail left in the command queue never poisons MTP cost/regime/price tables.
    epoch_moved: bool = false,
    /// The decode pipeline's lookahead, owned here and freed by `deinit` whatever state a failed step left.
    pending: ?Pending = null,
    /// Per-token top-k logprobs requested (`/v1/completions` `logprobs` 0..2048); null = disabled.
    top_logprobs: ?u32 = null,
    pending_logprob: ?TokenLogprob = null,
    token_logprobs: std.ArrayList(TokenLogprob) = .empty,

    // ── Spec-decode shared state ──
    // Post-final-norm hidden state at the last produced token's position.
    // Owned by the Generator (freed in `deinit`). Captured during the prefill
    // final-token forward and every verify forward; the MTP head's h_prev seed.
    last_hidden: mlx.mlx_array = .{},
    has_last_hidden: bool = false,
    /// PRNG for the DFlash stochastic-verify accept test (probability-
    /// ratio requires a uniform draw per draft step). Seeded from
    /// `sampling.seed` when set, otherwise from system time at init.
    prng: std.Random.DefaultPrng = std.Random.DefaultPrng.init(0),

    // Owned copy of the lookup prompt ids: the MTP prompt-lookup index extends from
    // `prompt_ids_owned ++ generated_ids`, and the caller-supplied `prompt_ids` slice is freed after
    // `init` returns. `generated_ids` (above) tracks post-prefill tokens; `prompt_ids_owned` is the
    // immutable prefix.
    prompt_ids_owned: []u32 = &.{},
    /// Allocator that owns `prompt_ids_owned`. Stored so `deinit` can free it
    /// without requiring callers to thread the allocator a second time. (Other
    /// owned slices are freed via the `allocator` argument to `deinit` for
    /// historical reasons; this one is set during `initWithOptions`.)
    prompt_ids_alloc: ?std.mem.Allocator = null,
    /// Tokens proposed per round (the DFlash-resolved block size).
    drafter_block_size: u32 = 4,

    // ── DFlash block-drafter state ──
    // External block-parallel assistant (src/dflash.zig). When
    // `dflash != null`, callers use `nextDflash` instead of `next`. Weights
    // are owned by the server (per-model); the per-request context cache
    // (`dflash_ctx`) is OWNED by the Generator — built during prefill from
    // the trunk's capture_layers hiddens, freed in `deinit`.
    dflash: ?*DflashModel = null,
    dflash_ctx: ?dflash_mod.DflashCtx = null,
    native_dflash: NativeDflashState = .{},
    /// Effective block size (assistant config, capped by the machine's verify lanes).
    /// Drafts per round = dflash_block_size - 1.
    dflash_block_size: u32 = 0,
    dflash_state: DflashState = .{},
    /// This request drafts in drafter rounds (`nextDrafterRound`) over the model's own state (DeepSeek's DSpark,
    /// Hy4-Flash's DFly2).
    drafter_on: bool = false,
    /// Forces the verify width (the `SUSHI_DSV41_DSPARK_ROWS` diagnostic, and the tests).
    drafter_diag: drafter_rows.Diag = .off,
    drafter_policy: drafter_rows.Policy = .{},
    /// Test builds only: this cost's modelled ms stand in for every measured drafter draft and verify, so an injected
    /// cost holds while the gate still decides.
    drafter_timing: ?drafter_rows.Cost = null,
    /// A drafter round commits through the first draft with this id and no further, so the request's state
    /// stands right behind it for the scheduler to checkpoint. The scheduler clears it once taken.
    drafter_round_ends_at: ?u32 = null,
    /// Armed by the scheduler for a hybrid thinking request with tools; the restore point it takes is the last
    /// of `ssm_checkpoints` while `state` is `.taken`.
    thought_point: ?mtp_plan.ThoughtPoint = null,
    /// Armed by the scheduler for a request whose MTP head keeps a recurrent trunk's restore points: the round that carries
    /// an end-of-turn token ends before it, and a natural finish hands the state to the commit (`handOverEndPoint`).
    end_point_armed: bool = false,
    /// The absolute position the trunk stood at when a path last left it right behind the committed tokens, the next
    /// token sampled and not forwarded: an MTP round's end, a joined plain tick's end. Serial decode forwards the token
    /// it samples and leaves this behind.
    trunk_stands_at: ?usize = null,
    /// A constrained drafter-round request: `next_token_id` is sampled under the grammar but not yet emitted or in the
    /// cache, and `pending` is null. Serial decode (`next`) emits it first.
    drafter_pending: bool = false,
    /// One verify mask per row (`row_grammar.plan`), reused across rounds.
    drafter_masks: std.ArrayList(bool) = .empty,
    drafter_serial_logged: bool = false,
    drafter_stats: DrafterStats = .{},
    /// Whether adaptive rounds may draft from the context (`mtp_lookup.matchBest`) ahead of the stage block; a test turns it off.
    drafter_copy: bool = true,
    /// Rows a copy round verifies at most.
    /// Null: the widest exactly verified block.
    drafter_copy_rows: ?usize = null,
    drafter_copy_backoff: mtp_lookup.CopyBackoff = .{},

    // ── Qwen native MTP head state ──
    // The model's own one-layer multi-token-prediction head (src/mtp.zig).
    // When `mtp != null`, callers use `nextMtp` instead of `next`. The head
    // is owned by the server (loaded with the model); the Generator only
    // holds a non-owning pointer. `mtp_cache` is the head's committed-history
    // KV cache — OWNED by the Generator (built during prefill, freed in
    // `deinit`).
    mtp: ?MtpHeadRef = null,
    opts: spec_types.RoundOpts,
    /// Does the model have a usable MTP head? `--no-mtp` clears it; a per-request `enable_mtp:false` does not.
    model_has_mtp: bool = false,
    mtp_cache: ?MtpCacheRef = null,
    /// Absolute target position represented by MTP-cache position 0. Usually
    /// zero; nonzero when the head keeps only a suffix of a restored/long
    /// prompt. Used to map the sidecar's relative offsets into Qwen M-RoPE.
    mtp_position_base: usize = 0,
    /// Snapshot of `mtp_position_base + mtpCommittedHistoryLen()` captured
    /// when `releaseGpuState` frees `mtp_cache`, so post-release telemetry
    /// (`mtpHistoryEnd`) still reports the committed head history end.
    mtp_released_history_end: usize = 0,
    /// CONFIGURED max tokens drafted per round (verify length = depth + 1); the
    /// floor is `depth_bounds.active.min`.
    mtp_depth: u32 = mtp_mod.DEFAULT_DEPTH,
    /// The cap WITHOUT the per-silicon row: an explicit --mtp-max-depth, else
    /// the adaptive default. The row is the cold-start cap; once the table
    /// has trusted widths it may plan up to this instead (the M4 base row
    /// of 4 measured -6% against what the table found at 6).
    mtp_depth_free: u32 = mtp_mod.DEFAULT_DEPTH,
    /// CURRENT adaptive depth (see updateMtpDepth). Starts at the floor,
    /// demoted/promoted per windowed acceptance, always inside floor..`mtp_depth`.
    mtp_depth_current: u32 = mtp_mod.DEFAULT_DEPTH,
    /// Stats: count of nextMtp calls that ran a verify forward.
    mtp_attempted: u64 = 0,
    /// Stats: cumulative draft tokens accepted (excluding always-accepted t1).
    mtp_accepted_tokens: u64 = 0,
    /// Adaptive-depth moving window and promotion-cooldown state.
    mtp_window: MtpDepthWindow = .{},
    /// Cumulative drafted tokens across rounds. The EV controller varies m
    /// per round, so `attempts x depth` no longer measures proposals — this
    /// is the honest per_draft_pct denominator.
    mtp_drafted_tokens: u64 = 0,
    /// Prompt-lookup drafting state (`mtp_lookup`), kept apart from MTP head counters.
    mtp_lookup: MtpLookupState = .{},
    /// Two-chunk MTP extension counter and dry-spell cooldown gate.
    mtp_ext: MtpExtGate = .{},
    /// This request's round walls, for the `stalls=` field.
    mtp_round_log: round_cost.RoundLog = .{},
    /// Speculative rounds that rolled recurrent state back on a partial accept.
    partial_rounds: u64 = 0,
    /// EV controller: conditional acceptance EMA per draft index,
    /// a[i] = P(draft i accepted | drafts 0..i-1 accepted). Optimistic prior;
    /// warmup rounds pull the low indices to reality before it can matter.
    mtp_ev_accept: [mtp_mod.MAX_DEPTH]f32 = @splat(spec_types.MTP_EV_PRIOR),
    /// Rounds seen by the EV controller (drives the legacy-behavior warmup).
    mtp_ev_rounds: u32 = 0,
    /// Last round's planned m_lo (base-depth climb damping: +1/round max).
    mtp_ev_m_lo_prev: u32 = 1,
    /// Round-cost surface selected once for this target+MTP head. The M5/G17
    /// NAX surface requires the measured trunk, native sidecar, and 3-bit
    /// draft-only head; every other combination keeps the M1-M4 surface.
    mtp_ev_costs: spec_types.MtpEvCosts = spec_types.MTP_EV_DEFAULT_COSTS,
    /// Live-cost EMAs (ms), 0 = unseeded. `mtp_ev_sync_ms` is the measured
    /// chunk-A confidence-read sync — updated ONLY on extension-considered
    /// rounds, so it holds the true cost of a sync when one happens (not the
    /// suppressed-round average). `mtp_ev_round_ms` is the realized round
    /// wall-clock. Their ratio drives the cost-aware exploration throttle
    /// (mtpExtDryThresholdFor) so a dry sync tax self-limits to a small
    /// fraction of the round. Always-on; the trace is not required.
    mtp_ev_sync_ms: f32 = 0,
    mtp_ev_round_ms: f32 = 0,
    mtp_regime: spec_types.MtpRegime = .{},
    mtp_regime_verdict: ?bool = null,
    /// Width-trial schedule for the round-cost table (one 2-round block per
    /// period at m_lo+1, so the table learns the next cliff once).
    mtp_width_trial: round_cost.TrialSchedule = .{},
    /// Consecutive plans with the same m_lo (the base has stopped climbing).
    mtp_m_lo_streak: u32 = 0,
    /// Drafts of the previous TWO rounds (0 = serial), every round: a round
    /// is a transition unless both predecessors ran its width (the first
    /// round after a width change is the transition, the second is still
    /// elevated — live, every w4 sample taken beside a trial read 17% high
    /// on the M4 base and fed the churn that produced it).
    spec_round_prev_width: ?u32 = null,
    spec_round_prev_width2: ?u32 = null,
    /// Shape of the previous two MTP rounds: a shape change is a transition too.
    spec_round_prev_two_chunk: bool = false,
    spec_round_prev_two_chunk2: bool = false,
    /// Wall clock between round ends: the regime compares the quantity
    /// tok/s reports, so per-round work OUTSIDE the round stopwatch (token
    /// publish, stop checks, scheduler) must be in the denominator — fewer
    /// rounds is part of a wider shape's win.
    mtp_regime_clock: sched_policy.EpochClock = .{},
    /// True while this generator is the ONLY decoding stream. Contention is
    /// strictly one-sided — it only ADDS time — so a busy server simply
    /// stops feeding the kv-term learner rather than teaching it a lie.
    /// Set per tick by the scheduler.
    spec_cost_solo: bool = true,
    /// Draft-depth cap while this slot verifies inside a batched group (0 = none):
    /// the group's rows must stay on the split-K verify lane (`mtp_tick.mtpGroupRowCap`).
    mtp_group_cap: u32 = 0,
    mtp_planner_owned: bool = false,
    mtp_planner_pending: bool = false,
    mtp_planner_width: ?u8 = null,
    mtp_planner_probe: bool = false,
    mtp_planner_probes: u8 = 0,
    mtp_planner_recovery: group_planner.Recovery = .{},
    mtp_planner_recovering: bool = false,
    mtp_planner_history: group_planner.History = .{},
    mtp_hidden_stale: bool = false,
    mtp_planner_plain_ticks: u32 = 0,
    mtp_planner_prime_ticks: u32 = 0,
    mtp_planner_spec_rounds: u32 = 0,
    mtp_planner_max_gap_ms: f32 = 0,
    /// This slot's next `mtpRoundBegin` inits the chain and returns `.open` so the
    /// scheduler can run the head step for the group in one graph.
    mtp_batch_head: bool = false,
    /// Per-phase wall-time trace (SUSHI_MTP_TRACE=1; else untouched).
    mtp_trace: spec_types.MtpTrace = .{},
    /// Trace-only: stopwatch running across the scheduler gap (round return
    /// → next round entry); bills the `.gap` phase. Null when not tracing.
    mtp_gap_watch: ?io_util.Stopwatch = null,
    /// Deferred committed-history append: the round's (tokens, true verify
    /// hiddens) pair, folded into the NEXT round's first draft step as one
    /// multi-row head forward instead of a separate appendHistory forward.
    /// Rounds with no successor (EOS/length/runtime disable) never pay for
    /// the append; the stash is freed unconsumed in `deinit`.
    mtp_hist_stash: ?spec_types.MtpHistStash = null,
    /// Cross-round pre-draft (round pipelining): the NEXT round's chunk-A
    /// draft chain, built and async-dispatched at the CURRENT round's tail
    /// so the head chain runs on the GPU while the CPU emits tokens. The
    /// build consumes `mtp_hist_stash`, so the two are mutually exclusive
    /// (asserted at consume). Freed unconsumed in `deinit`.
    mtp_pre_draft: ?spec_types.MtpPreDraft = null,

    // ── Phase 1: SSM checkpoints captured during prefill ──
    /// Owned SSM-state snapshots taken at stride-aligned positions during
    /// chunked prefill. Drained by the scheduler in `commitSlotIfApplicable`
    /// via `takeSsmCheckpoints()`. Empty on non-hybrid models or when
    /// `ssm_checkpoint_stride == 0`. Allocator: the Generator's `allocator`
    /// (passed to `initWithOptions`); the same allocator must be passed to
    /// `deinit` for any checkpoint that wasn't taken.
    ssm_checkpoints: std.ArrayList(SSMCheckpoint) = std.ArrayList(SSMCheckpoint).empty,
    /// Allocator used for `ssm_checkpoints` storage and each checkpoint's
    /// per-layer slice. Set during `initWithOptions`. We track it separately
    /// from the `allocator` argument to `deinit` because `takeSsmCheckpoints`
    /// transfers ownership: the consumer (HotPrefixCache) must use the SAME
    /// allocator to free, since the layer-slice backing memory was allocated
    /// here.
    ssm_checkpoint_alloc: ?std.mem.Allocator = null,
    /// Most checkpoints the prefill held at once, counting the copy taken before each thin.
    ssm_cp_peak: u32 = 0,

    // ── Runtime acceptance gate ──
    // Set to true mid-request when the per-request acceptance rate
    // (`*_accepted_tokens / *_attempted`) falls below
    // the DFlash gate threshold after its warmup attempts. When set,
    // `nextDflash` and `nextMtp` short-circuit to `next()` for the
    // remainder of the request — the prompt-time gate could not foresee that
    // the workload's *runtime* draft acceptance rate wasn't paying for the
    // per-step verify overhead. The flag is sticky for the rest of the
    // generation; we never re-enable speculation within a single request.
    spec_disabled_runtime: bool = false,
    /// Why `spec_disabled_runtime` was set, for `[spec-stats]`.
    spec_disable_reason: mtp_plan.SpecDisableReason = .none,
    /// A loop convicted inside the thought already closed it: one recovery per request.
    think_closed_by_loop: bool = false,
    /// Adaptive serial controller: which arm this request is on and the KV bucket it was decided in.
    mtp_adaptive: spec_types.MtpAdaptive = .{},
    /// This request has released the module-owned MTP head (sticky serial arm reached a serial
    /// block boundary). Per request: one slow request must not turn MTP off process-wide.
    mtp_head_released: bool = false,
    /// This request's realized MTP price (ms per emitted token) over a trailing window.
    mtp_price: spec_types.MtpPriceWindow = .{},
    /// Ticks left in a bounded serial block (the serial probe); the slot stays an MTP slot.
    mtp_serial_left: u32 = 0,
    /// Where a serial block sits in its ramp back to `nextMtp`'s entry invariant.
    mtp_serial_exit: spec_types.MtpSerialExit = .none,
    /// Ticks of the current serial block spent warming (the previous round's tail).
    mtp_serial_warm: u32 = 0,
    mtp_serial_giveup_logged: bool = false,
    /// Inter-tick wall clock feeding the table's serial cell. Stopped = the next read seeds.
    mtp_serial_clock: sched_policy.EpochClock = .{},

    /// Native GLM DFlash2 per-request speculation state (draft rate, lookup counters, prefill snapshot,
    /// round phase timings, cost gate, and plain-tick accounting).
    pub const NativeDflashState = struct {
        enabled: bool = false,
        /// Accepted share of a DFlash2 round's drafts, smoothed; the grouped tick prices draft rows with it.
        draft_rate: f32 = 0.8,
        /// Verbatim-copy rounds (`glmLookupChain`) and the drafts they landed, for `[spec-stats]`.
        lookup: struct { rounds: u64 = 0, landed: u64 = 0 } = .{},
        /// The GLM assistant window as prefill left it, committed with the prefix: every GLM restore
        /// point lies at or below the prompt end, which a window cropped at the reply's end can miss.
        prefill_window: ?SpecWindow = null,
        /// Cumulative GLM DFlash2 drafts proposed and round phases, for `[spec-stats]`.
        round: struct { drafted: u64 = 0, draft_ns: u64 = 0, verify_ns: u64 = 0, replay_ns: u64 = 0, commit_ns: u64 = 0 } = .{},
        /// Whether a DFlash2 round pays against a plain one-row tick for this request, and the plain ticks it ran.
        gate: spec_cost_gate.Gate = .{},
        plain: struct { ticks: u64 = 0, verify_ns: u64 = 0, replay_ns: u64 = 0, commit_ns: u64 = 0 } = .{},
    };

    /// External DFlash block-drafter acceptance, calibration, cost-gate window, and per-phase trace state.
    pub const DflashState = struct {
        /// Wall ms of this request's DFlash rounds, for the cost gate.
        wall_ms: f64 = 0,
        gate_window: dflash_policy.DflashGateWindow = .{},
        /// Drafts the verifies of this request carried, and the selector-confidence calibration that picks rows.
        drafts_verified: u64 = 0,
        calib: dflash_policy.Calibration = .{},
        /// Drafts this round ran (0 = serial), read by the table feed.
        round_width: u32 = 0,
        /// Stats: count of nextDflash calls that ran a verify forward.
        attempted: u64 = 0,
        /// Stats: cumulative draft tokens accepted (excluding always-accepted t1).
        accepted_tokens: u64 = 0,
        /// Per-phase wall-time trace (SUSHI_DFLASH_TRACE=1; else untouched).
        trace: DflashTrace = .{},
        /// Trace-only stopwatch across the scheduler gap (round return → next round entry).
        gap_watch: ?io_util.Stopwatch = null,
    };

    /// Prompt-lookup drafting counters, suffix index, and smoothed yield EMAs for MTP rounds.
    pub const MtpLookupState = struct {
        rounds: u64 = 0,
        drafted: u64 = 0,
        accepted: u64 = 0,
        /// Prompt + committed output, indexed up to `gen` generated tokens.
        idx: ?mtp_lookup.Index = null,
        gen: usize = 0,
        /// Landed drafts per round, smoothed, for lookup and MTP rounds (`mtp_lookup.gate`).
        ema: f32 = @floatFromInt(mtp_lookup.MAX_DRAFT),
        round_ema: f32 = 0,
        /// Drafts per MTP round, smoothed: the width `round_ema`'s rounds actually ran.
        round_drafted_ema: f32 = 0,
        /// The previous round was a lookup round.
        after_lookup: bool = false,
        /// The last lookup round landed every draft (`mtp_lookup.gate` streak).
        streak: bool = false,
    };

    /// Adaptive MTP depth moving window and promotion-cooldown state.
    pub const MtpDepthWindow = struct {
        drafted: [spec_types.MTP_DEPTH_WINDOW]u8 = @splat(0),
        accepted: [spec_types.MTP_DEPTH_WINDOW]u8 = @splat(0),
        idx: u32 = 0,
        rounds_since_switch: u32 = 0,
        /// Rounds remaining during which promotion is blocked after a demotion.
        promote_cooldown: u32 = 0,
    };

    /// Two-chunk MTP extension counter and dry-spell cooldown gate.
    pub const MtpExtGate = struct {
        /// Rounds where the confidence gate extended into chunk B.
        rounds: u64 = 0,
        /// Consecutive extension-considered rounds whose confidence gate did not clear.
        dry_streak: u32 = 0,
        /// Single-chunk cooldown triggered by a full dry streak.
        cooldown: u32 = 0,
    };

    /// Verifier rows a round of this request carried on average: the block's until a round has run.
    pub fn dflashMeanRows(self: *const Generator) f32 {
        if (self.dflash_state.attempted == 0 or self.dflash_state.drafts_verified == 0) return @floatFromInt(self.dflash_block_size);
        return 1 + @as(f32, @floatFromInt(self.dflash_state.drafts_verified)) / @as(f32, @floatFromInt(self.dflash_state.attempted));
    }

    /// Emit a stable, easy-to-grep one-line summary of spec-decode acceptance
    /// for this request. External tooling parses the `[spec-stats]` prefix;
    /// keep the format stable.
    ///
    /// No-op when this Generator never ran a speculative path.
    ///
    /// Field semantics:
    /// - `attempts` = number of speculative rounds (one verify forward each).
    /// - `accepts` = total drafted tokens accepted across all rounds (excludes
    ///   the always-committed t1 token at the start of each round).
    /// - `avg_per_round` = accepts/attempts. Bounded by `(block_size - 1)` for
    ///   the drafter.
    /// - `per_draft_pct` (drafter only) = accepts / (attempts × (block_size-1)),
    ///   the per-draft acceptance probability comparable to vLLM's reported
    ///   "62% acceptance rate" metric.
    /// The arch's per-request meters (`arch_state.logMeters`), emitted next to `[spec-stats]`. The process-wide
    /// engaged/declined meters cannot say what ran on THIS request at THIS context length; the tally rides this
    /// request's own ForwardCtx, so concurrent slots never merge into whichever finishes first.
    pub fn logArchMeters(self: *Generator) void {
        arch_state.logMeters(&self.ctx.arch_ctx);
    }

    pub const DrafterStats = struct {
        rounds: u64 = 0,
        plain: u64 = 0,
        drafted: u64 = 0,
        accepted: u64 = 0,
        draft_ns: u64 = 0,
        verify_ns: u64 = 0,
        rows_hist: [drafter_rows.max_drafts + 2]u32 = @splat(0),
        mask_ns: u64 = 0,
        serial: u64 = 0,
        copy_rounds: u64 = 0,
        copy_drafted: u64 = 0,
        copy_accepted: u64 = 0,
        group_plain: u64 = 0,
        group_plain_ns: u64 = 0,
        group_plain_cap: u64 = 0,
        group_plain_gain: u64 = 0,
        group_plain_inelig: u64 = 0,
        group_plain_gate: u64 = 0,
        group_refused_drafts: u64 = 0,
        group_refused_exp_tok: f64 = 0,
    };

    pub const DrafterSpecMetrics = struct {
        total_plain: u64,
        total_tokens: u64,
        total_ns: u64,
        per_round: f64,
        per_draft_pct: f64,
        draft_ms: f64,
        verify_ms: f64,
        round_ms: f64,
        tok_s: f64,
        mask_ms: f64,
    };

    /// Honest block-drafter summary metrics: folds grouped plain slot-ticks into `total_plain`,
    /// `total_tokens`, and `total_ns` without double-counting solo `plain` rounds, and guards `rounds == 0`.
    pub fn drafterSpecMetrics(st: DrafterStats) DrafterSpecMetrics {
        const total_plain = st.plain + st.group_plain;
        const total_tokens = st.rounds + st.accepted + st.group_plain;
        const total_ns = st.draft_ns + st.verify_ns + st.group_plain_ns;
        const rounds: f64 = @floatFromInt(st.rounds);
        return .{
            .total_plain = total_plain,
            .total_tokens = total_tokens,
            .total_ns = total_ns,
            .per_round = if (st.rounds > 0) @as(f64, @floatFromInt(st.accepted)) / rounds else 0.0,
            .per_draft_pct = if (st.drafted > 0) 100.0 * @as(f64, @floatFromInt(st.accepted)) / @as(f64, @floatFromInt(st.drafted)) else 0.0,
            .draft_ms = if (st.rounds > 0) @as(f64, @floatFromInt(st.draft_ns)) / rounds / 1e6 else 0.0,
            .verify_ms = if (st.rounds > 0) @as(f64, @floatFromInt(st.verify_ns)) / rounds / 1e6 else 0.0,
            .round_ms = if (st.rounds > 0) @as(f64, @floatFromInt(st.draft_ns + st.verify_ns)) / rounds / 1e6 else 0.0,
            .tok_s = if (total_ns > 0) @as(f64, @floatFromInt(total_tokens)) * 1e9 / @as(f64, @floatFromInt(total_ns)) else 0.0,
            .mask_ms = if (st.rounds > 0) @as(f64, @floatFromInt(st.mask_ns)) / rounds / 1e6 else 0.0,
        };
    }

    /// Runtime speculation paradigm armed on this Generator (keeps autoregressive MTP,
    /// parallel block drafters, and legacy 1.x DFlash2 strictly split).
    pub fn specParadigm(self: *const Generator) spec_kind.SpecParadigm {
        if (self.dflash != null) return .legacy_dflash;
        if (self.drafter_on) return .parallel_block;
        if (self.mtp != null) return .autoregressive_mtp;
        return .none;
    }

    pub const SpecMode = spec_stats.Mode;

    /// The mode `logSpecStats` reports: the first that drafted.
    pub fn specMode(self: *const Generator) SpecMode {
        if (self.drafter_on and (self.drafter_stats.rounds > 0 or self.drafter_stats.group_plain > 0 or self.drafter_stats.group_refused_drafts > 0)) {
            const kind = drafter.Drafter.roundKindOf(self.xfm) orelse @panic("drafter rounds ran on an arch with no drafter_rounds");
            if (kind == .dflash2) @panic("drafter rounds ran under a dflash2 drafter");
            return spec_stats.Mode.fromKind(kind);
        }
        if (self.mtp != null and (self.mtp_attempted > 0 or self.mtp_lookup.rounds > 0)) return .mtp;
        if (self.dflash != null and self.dflash_state.attempted > 0) return .dflash;
        return .none;
    }

    /// This request's speculative sums: what `logSpecStats` prints and the server's totals add.
    pub fn specTotals(self: *const Generator) spec_stats.Totals {
        const mode = self.specMode();
        if (mode == .none) return .{};
        if (self.drafter_on) {
            return .{ .rounds = self.drafter_stats.rounds, .drafted = self.drafter_stats.drafted, .accepted = self.drafter_stats.accepted, .plain = self.drafter_stats.plain + self.drafter_stats.group_plain };
        }
        return switch (mode) {
            .none => .{},
            .dspark, .dfly2 => .{ .rounds = self.drafter_stats.rounds, .drafted = self.drafter_stats.drafted, .accepted = self.drafter_stats.accepted, .plain = self.drafter_stats.plain + self.drafter_stats.group_plain },
            // A prompt-lookup round is a verify forward too; `[spec-stats]` prints it apart, as `lookup=`.
            .mtp => .{
                .rounds = self.mtp_attempted + self.mtp_lookup.rounds,
                .drafted = self.mtpHeadDrafted() + self.mtp_lookup.drafted,
                .accepted = self.mtp_accepted_tokens + self.mtp_lookup.accepted,
                .plain = self.mtp_planner_plain_ticks,
            },
            .dflash => .{
                .rounds = self.dflash_state.attempted,
                .drafted = if (self.native_dflash.enabled) self.native_dflash.round.drafted else spec_stats.proposed(self.dflash_state.drafts_verified, self.dflash_state.attempted, if (self.dflash_block_size >= 1) self.dflash_block_size - 1 else 0),
                .accepted = self.dflash_state.accepted_tokens,
                .plain = self.native_dflash.plain.ticks,
            },
        };
    }

    fn mtpHeadDrafted(self: *const Generator) u64 {
        return spec_stats.proposed(self.mtp_drafted_tokens, self.mtp_attempted, self.mtp_depth);
    }

    /// Rounds by verifier rows, for the modes that keep it (`drafter_rounds` modes).
    pub fn specRows(self: *const Generator) []const u32 {
        comptime std.debug.assert(@typeInfo(@FieldType(@FieldType(Generator, "drafter_stats"), "rows_hist")).array.len <= spec_stats.rows_cap);
        const mode = self.specMode();
        return if (mode.block() or (self.drafter_on and mode != .none)) &self.drafter_stats.rows_hist else &.{};
    }

    /// `req`: the request these lines are about, their trailing `req=N`.
    pub fn logSpecStats(self: *const Generator, req: u64) void {
        var table_buf: [256]u8 = undefined;
        var lookup_buf: [256]u8 = undefined;
        const mode = self.specMode();
        logEngineStats(req);
        if (mode.block() or (self.drafter_on and mode != .none)) {
            const st = self.drafter_stats;
            const m = drafterSpecMetrics(st);
            var rows_buf: [160]u8 = undefined;
            var rows_w = std.Io.Writer.fixed(&rows_buf);
            for (st.rows_hist, 0..) |n, r| if (n > 0) rows_w.print("{s}{d}:{d}", .{ if (rows_w.end > 0) "," else "", r, n }) catch break;
            log.info(
                "  [spec-stats] mode={s} attempts={d} accepts={d} avg_per_round={d:.2} per_draft_pct={d:.1}% drafted={d} draft_ms={d:.1} verify_ms={d:.1} round_ms={d:.1} tok_s={d:.2} plain={d} rows={s} req={d}\n",
                .{
                    @tagName(mode),
                    st.rounds,
                    st.accepted,
                    m.per_round,
                    m.per_draft_pct,
                    st.drafted,
                    m.draft_ms,
                    m.verify_ms,
                    m.round_ms,
                    m.tok_s,
                    m.total_plain,
                    rows_w.buffered(),
                    req,
                },
            );
            if (st.copy_rounds > 0) log.info("  [spec-stats] mode={s} copy_rounds={d} copy_drafted={d} copy_accepted={d} req={d}\n", .{ @tagName(mode), st.copy_rounds, st.copy_drafted, st.copy_accepted, req });
            if (st.group_plain > 0 or st.group_refused_drafts > 0) log.info(
                "  [spec-stats] mode={s} group_census plain_cap={d} plain_gain={d} plain_inelig={d} plain_gate={d} refused_drafts={d} refused_exp_tok={d:.2} req={d}\n",
                .{ @tagName(mode), st.group_plain_cap, st.group_plain_gain, st.group_plain_inelig, st.group_plain_gate, st.group_refused_drafts, st.group_refused_exp_tok, req },
            );
            if (self.sampling.constraint != null) log.info("  [spec-stats] mode={s} grammar mask_ms={d:.2} per round, serial_ticks={d} req={d}\n", .{ @tagName(mode), m.mask_ms, st.serial, req });
            return;
        }
        const table_bucket = self.xfm.spec.round_cost.bucketOf(self.mtpKvLen());
        if (mode == .mtp) {
            const avg_per_round: f64 = @as(f64, @floatFromInt(self.mtp_accepted_tokens)) /
                @as(f64, @floatFromInt(@max(self.mtp_attempted, 1)));
            // Depth varies per round under the EV controller — the honest
            // denominator is the DRAFTED count, not attempts x cap.
            const drafts_proposed = self.mtpHeadDrafted();
            const per_draft_pct: f64 = if (drafts_proposed > 0)
                100.0 * @as(f64, @floatFromInt(self.mtp_accepted_tokens)) /
                    @as(f64, @floatFromInt(drafts_proposed))
            else
                0.0;
            const stalls = self.mtp_round_log.stalls();
            // The line is at the formatter's 32-argument limit.
            // The line's last two fields as one argument: a format call takes 32.
            var tail_buf: [64]u8 = undefined;
            const tail_txt = std.fmt.bufPrint(&tail_buf, "{d}/{d:.0} req={d}", .{ stalls.count, stalls.max_ms, req }) catch "?";
            log.info(
                "  [spec-stats] mode=mtp attempts={d} accepts={d} avg_per_round={d:.2} per_draft_pct={d:.1}% depth={d} drafted={d} ext_rounds={d} partial_rounds={d} runtime_disabled={s} reason={s} adaptive={s} serial_cell={d:.2} sync_ms={d:.2} round_ms={d:.2} two_ms_tok={d:.2} one_ms_tok={d:.2} verdict_round={d} trials={d} width_trials={d} table={s}:{s} table_drops=t{d}/c{d}/b{d}/i{d} serial_drops=t{d}/c{d}/b{d} lookup={d}/{d}/{d} stalls={s}\n",
                .{
                    self.mtp_attempted,
                    self.mtp_accepted_tokens,
                    avg_per_round,
                    per_draft_pct,
                    self.mtp_depth,
                    self.mtp_drafted_tokens,
                    self.mtp_ext.rounds,
                    self.partial_rounds,
                    if (self.spec_disabled_runtime) "true" else "false",
                    @tagName(self.spec_disable_reason),
                    @tagName(self.mtp_adaptive.arm),
                    self.xfm.spec.round_cost.serialMsPerTok(table_bucket) orelse 0.0,
                    self.mtp_ev_sync_ms,
                    self.mtp_ev_round_ms,
                    if (self.mtp_regime.two_tok > 0) self.mtp_regime.two_ms / self.mtp_regime.two_tok else 0.0,
                    if (self.mtp_regime.one_tok > 0) self.mtp_regime.one_ms / self.mtp_regime.one_tok else 0.0,
                    self.mtp_regime.verdict_round,
                    self.mtp_regime.trials,
                    self.mtp_width_trial.trials,
                    round_cost.bucketName(self.xfm.spec.round_cost.layout, table_bucket),
                    self.xfm.spec.round_cost.formatBucket(table_bucket, &table_buf),
                    self.xfm.spec.round_cost.dropped_transition,
                    self.xfm.spec.round_cost.dropped_contended,
                    self.xfm.spec.round_cost.dropped_bad,
                    self.xfm.spec.round_cost.dropped_implausible,
                    self.xfm.spec.round_cost.serial_dropped_transition,
                    self.xfm.spec.round_cost.serial_dropped_contended,
                    self.xfm.spec.round_cost.serial_dropped_bad,
                    self.mtp_lookup.rounds,
                    self.mtp_lookup.drafted,
                    self.mtp_lookup.accepted,
                    tail_txt,
                },
            );
            if (self.mtp_lookup.rounds > 0) log.info("  [spec-stats] lookup_table={s}:{s} req={d}\n", .{
                round_cost.bucketName(self.xfm.spec.round_cost.layout, table_bucket),
                self.xfm.spec.round_cost.formatLookupBucket(table_bucket, &lookup_buf),
                req,
            });
            return;
        }
        if (mode == .dflash) {
            const avg_per_round: f64 = @as(f64, @floatFromInt(self.dflash_state.accepted_tokens)) /
                @as(f64, @floatFromInt(self.dflash_state.attempted));
            const drafts_proposed = self.specTotals().drafted;
            const per_draft_pct: f64 = if (drafts_proposed > 0)
                100.0 * @as(f64, @floatFromInt(self.dflash_state.accepted_tokens)) /
                    @as(f64, @floatFromInt(drafts_proposed))
            else
                0.0;
            // GLM's native path keeps its historical line: it has no yield gate and prints the old generic bar.
            var gate_buf: [16]u8 = undefined;
            var serial_buf: [32]u8 = undefined;
            const gate_txt = std.fmt.bufPrint(&gate_buf, "{d:.2}", .{if (self.native_dflash.enabled) 1.80 else dflash_policy.dflashBreakEvenAcceptedFor(drafter.dflashCostLadder(self.xfm), self.dflashMeanRows())}) catch "";
            const serial_txt = if (self.native_dflash.enabled) "" else std.fmt.bufPrint(&serial_buf, " serial_ms={d:.2}", .{dflash_policy.dflashSerialPrice(&self.xfm.spec.round_cost, table_bucket) orelse 0.0}) catch "";
            log.info(
                "  [spec-stats] mode=dflash attempts={d} accepts={d} avg_per_round={d:.2} gate_min={s}{s} per_draft_pct={d:.1}% block_size={d} partial_rounds={d} runtime_disabled={s} table={s}:{s} table_drops=t{d}/c{d}/b{d}/i{d} req={d}\n",
                .{
                    self.dflash_state.attempted,
                    self.dflash_state.accepted_tokens,
                    avg_per_round,
                    gate_txt,
                    serial_txt,
                    per_draft_pct,
                    self.dflash_block_size,
                    self.partial_rounds,
                    if (self.spec_disabled_runtime) "true" else "false",
                    round_cost.bucketName(self.xfm.spec.round_cost.layout, table_bucket),
                    self.xfm.spec.round_cost.formatBucket(table_bucket, &table_buf),
                    self.xfm.spec.round_cost.dropped_transition,
                    self.xfm.spec.round_cost.dropped_contended,
                    self.xfm.spec.round_cost.dropped_bad,
                    self.xfm.spec.round_cost.dropped_implausible,
                    req,
                },
            );
            return;
        }
    }

    /// Receiver for SSM checkpoints salvaged out of a cancelled prefill.
    /// `initWithOptions` captures stride checkpoints into a local list that
    /// its errdefer frees — on `error.Cancelled` it instead moves them here
    /// so the scheduler can commit a partial-prefix cache entry. Ownership
    /// transfers either to the hot-cache entry (`commitWithSsm`) or back to
    /// the sink's `deinit`.
    pub const CancelledCheckpointSink = struct {
        /// Absolute prompt-token count forwarded into the KV when the chunk
        /// loop aborted (`ssm_checkpoint_pos_offset + pos`). This — NOT
        /// `cache.step`, which only advances when init completes — is the
        /// authoritative length for a cancelled-prefill commit.
        forwarded: usize = 0,
        checkpoints: []SSMCheckpoint = &.{},
        /// The allocator the checkpoints (and the slice itself) were
        /// allocated with — the same `sch.allocator` family the hot-cache
        /// entry later frees them with.
        alloc: ?std.mem.Allocator = null,

        pub fn deinit(self: *CancelledCheckpointSink) void {
            const a = self.alloc orelse return;
            for (self.checkpoints) |*cp| cp.deinit(a);
            if (self.checkpoints.len > 0) a.free(self.checkpoints);
            self.checkpoints = &.{};
            self.alloc = null;
        }
    };

    pub const InitOptions = struct {
        /// The machine-sized prefill chunk frozen at load
        /// (`ModelConfig.pinned_prefill_chunk`, resolved by
        /// `server.resolvePrefillChunk`). 0 = unpinned, keep the launch width.
        ///
        /// It arrives per REQUEST rather than off `xfm.config` because the
        /// Trunk holds a COPY of the config taken when it was built, and
        /// the pin is written to the registry's config after load — the copy
        /// never sees it. The scheduler reads `slot.model.config`, which IS the
        /// object the admission guard bills against, so bill and forward cannot
        /// disagree. (Live 2026-08-14: pinned 4096, prefilled at 8192.)
        pinned_prefill_chunk: usize = 0,
        /// Number of tokens per draft round. Default 4 (3 drafter steps +
        /// 1 t1 prepend → length-4 verify forward).
        drafter_block_size: u32 = 4,
        /// Enable the DFlash block-drafter. When set, `dflash` must be
        /// non-null and `bind()`-ed to `xfm`. Prefill captures the trunk's
        /// target_layer_ids outputs chunk-by-chunk into the per-request
        /// assistant context cache (`Generator.dflash_ctx`). Same
        /// lazy-pre-forward skip semantics as drafter/MTP.
        dflash_enabled: bool = false,
        /// Non-owning pointer to the loaded DFlash assistant.
        dflash: ?*DflashModel = null,
        /// Effective DFlash block size (loader-resolved: assistant config
        /// capped by the machine's verify lanes). 0 → the assistant config's value.
        dflash_block_size: u32 = 0,
        /// Enable the Qwen native MTP head. When set, `mtp` must be non-null
        /// and `bind()`-ed to `xfm`. Prefill builds the head's committed-
        /// history KV cache chunk-by-chunk (full-hidden capture) and the
        /// final-token forward captures `last_hidden`, exactly like the
        /// drafter path. Same lazy-pre-forward skip semantics as drafter.
        mtp_enabled: bool = false,
        /// Non-owning pointer to the loaded MTP head.
        mtp: ?MtpHeadRef = null,
        /// The model's head before this request's opt-out (the qwen4 weights load with the trunk regardless).
        model_has_mtp: bool = false,
        /// Max tokens drafted per nextMtp round. 0 = auto (`--mtp-max-depth` not
        /// passed): resolved by `resolveMtpDepthCapForSurface` —
        /// MTP_ADAPTIVE_DEFAULT_CAP under the EV controller; DEFAULT_DEPTH in
        /// fixed mode. Explicit depths remain unchanged.
        mtp_depth: u32 = 0,
        /// When set, this slice (rather than `prompt_ids`) becomes the
        /// `prompt_ids_owned` source for the MTP prompt-lookup index. Used by the
        /// server's KV-cache-reuse path to forward only the trailing tokens
        /// while still giving the lookup the full prompt for matching.
        lookup_prompt: ?[]const u32 = null,
        /// Per-slot forward context (Phase 2 concurrent batching). When null,
        /// `initWithOptions` builds one from `xfm.defaultCtx()` so the legacy
        /// single-slot path is unchanged. Phase 2 callers pass a ForwardCtx
        /// whose `cache` / `moe_seq_offset` / `ssm_entries` / `vision_embeddings`
        /// point at the slot's own state. Stored by value on the Generator.
        ctx: ?ForwardCtx = null,
        /// Skip the lazy first-token pre-forward (regular path only). When set,
        /// init samples t1 synchronously and leaves `pending` empty —
        /// cache.step lands at exactly prompt_len with
        /// t1 NOT in cache. The first `next()` call's transition shim will
        /// sync-forward `[t1]` to seed `pending.logits` before the lazy chain.
        /// Used by the Phase 2 scheduler so a slot's cache state matches
        /// `forwardBatchedDecode`'s expectation (cache.step == prompt_len at
        /// the start of every decode tick). PLD / drafter paths already skip
        /// the lazy pre-forward unconditionally; this flag generalizes that
        /// behavior to the regular sampling path. Has no effect when
        /// `drafter_enabled` is true.
        skip_lazy_preforward: bool = false,
        /// Decode with drafter rounds (`drafterEligible`); the pending token is
        /// then not in the cache, as after a skipped lazy pre-forward.
        drafter_enabled: bool = false,
        /// Phase 1 (performance-plan): during prefill, capture an SSM
        /// checkpoint every `ssm_checkpoint_stride` tokens. 0 = disabled.
        /// Snapshots land in `Generator.ssm_checkpoints` for the caller to
        /// drain into the hot prefix cache via `takeSsmCheckpoints()`. Only
        /// effective when the model has hybrid layers (otherwise the
        /// `ssm_entries` slice is empty and snapshots become no-op stubs).
        /// Chunked prefill aligns chunk ends to stride positions so each
        /// snapshot reflects a coherent state.
        ssm_checkpoint_stride: u32 = 0,
        /// Cap on retained checkpoints. Past it the list is thinned span-preservingly
        /// (`trunk.ssmCheckpointDropIndex`): lowest and newest always survive. 0 = unlimited.
        ssm_checkpoint_max: u32 = 16,
        /// Phase 1: absolute position of the FIRST token in `prompt_ids`.
        /// On a cold prefill this is 0. On the warm path (where the
        /// scheduler restored some prefix and now forwards only the tail),
        /// callers pass `hot_matched` so the captured checkpoints stamp
        /// absolute positions usable by future warm-path lookups against
        /// the full prompt.
        ssm_checkpoint_pos_offset: usize = 0,
        /// Placeholder rows inside a restored prefix (prefix-cache hit on an
        /// image prompt): the vision splice starts here, not at row 0.
        vision_rows_before: usize = 0,
        /// A DFlash assistant context restored from the prefix cache, whose
        /// `absLen()` already equals `ssm_checkpoint_pos_offset`. Ownership
        /// transfers to the Generator. Null = start the assistant blind at
        /// the offset (a restore forwards no trunk layers, so a cold context
        /// is what a reused prefix would otherwise get).
        dflash_ctx_restored: ?dflash_mod.DflashCtx = null,
        /// An MTP committed-history cache restored from the prefix cache,
        /// whose `base + cache.step()` already equals
        /// `ssm_checkpoint_pos_offset`. Ownership transfers to the
        /// Generator. Null = start the history blind at the offset (same
        /// contract as `dflash_ctx_restored`).
        mtp_cache_restored: ?MtpRestored = null,
        /// Cooperative abort for abandoned requests: checked between prefill
        /// chunks. The scheduler passes `&slot.cancelled`, set by the conn
        /// thread when the client disconnects mid-prefill. When it flips,
        /// `initWithOptions` returns `error.Cancelled` instead of grinding
        /// out the rest of a multi-minute ghost prefill.
        cancel_flag: ?*const std.atomic.Value(bool) = null,
        /// When the chunk loop aborts on `cancel_flag`, the SSM checkpoints
        /// captured so far move into this sink instead of dying with the
        /// failed construction — the scheduler salvages a partial-prefix
        /// cache commit from them. Null keeps the old drop-everything
        /// behaviour.
        cancelled_checkpoint_sink: ?*CancelledCheckpointSink = null,
        /// Prompt tokens this prefill has forwarded itself (the restored prefix excluded), kept current per chunk so a
        /// prefill that fails or is cancelled still reports them. The scheduler's live gauge sums these per chunk
        /// over the prefills running (`SlotPrefill.publish`), with each job's `loop_end` as what it will forward.
        prefill_computed: ?*u32 = null,
        /// Per-slot live prefill progress (`scheduler.Slot.PrefillProgress`), stored once per chunk and once the final
        /// span is forwarded: absolute prompt tokens processed (the restored prefix included, so it ends at the whole
        /// prompt) and the prefill's forwarding milliseconds so far. Null unless a `return_progress` stream
        /// or the metrics' live rows read it, so an unwatched prefill stores nothing.
        prefill_progress_abs: ?*std.atomic.Value(u64) = null,
        prefill_progress_ms: ?*std.atomic.Value(u64) = null,
        prefill_wake: ?PrefillWake = null,

        /// SSD-first write-through (qwen4_exp and GLM; see `WriteThroughHook`).
        write_through_hook: ?WriteThroughHook = null,
        /// DeepSeek: a prefill chunk whose decoder tail nothing reads leaves state only. False runs every tail, the
        /// full passes the tests compare against.
        skip_unread_tails: bool = true,
        /// The owner re-prices the width at chunk boundaries (`PrefillJob.repriceWidth`), so a chunk may run narrower
        /// than the one before it. NOT the arch gate (`serve` prices process-wide); read `adaptive_chunk_width`.
        width_priced: bool = false,
        /// Is the per-chunk adaptive width live for this request (`server.adaptivePrefillChunkEnabled`)?
        /// The only thing that may widen `tailMergeMaxFor`'s bound.
        adaptive_chunk_width: bool = false,
        /// Per-token top-k logprobs (`0..2048`) to record; null = disabled.
        top_logprobs: ?u32 = null,
    };

    /// Wakes a reader parked on the slot's live prefill progress, once per chunk right after its stores.
    pub const PrefillWake = struct {
        ctx: *anyopaque,
        call: *const fn (ctx: *anyopaque) void,
    };

    /// SSD-first write-through: called at every completed prefill chunk with the absolute KV
    /// position and the SSM checkpoints so far, so a cancelled prefill leaves a restorable prefix.
    /// The hook may `release` a checkpoint whose state it has put on SSD; its position stays listed. `prompt_end`:
    /// the position is the prefill's last, where the prompt's own restore point stands.
    pub const WriteThroughHook = struct {
        ctx: *anyopaque,
        call: *const fn (ctx: *anyopaque, abs_kv_pos: usize, cps: []SSMCheckpoint, prompt_end: bool) void,
    };

    /// An owner's price of the next chunk's width, asked between two steps (`PrefillJob.repriceWidth`, `confirmWiden`).
    pub const WidthPricing = struct {
        ctx: *anyopaque,
        /// The width the next chunk should run at (`cur` unchanged = no change).
        call: *const fn (ctx: *anyopaque, pos: usize, cur: u32, cap: u32, st: *mtp_plan.AdaptiveWidthState) u32,
        /// Re-prices a widen once the owner has run what it runs between two chunks (other requests' decode ticks
        /// allocate). A step-down needs no confirmation: it is the safe direction.
        confirm: *const fn (ctx: *anyopaque, pos: usize, want: u32) bool,
    };

    /// Selects the source slice that `initWithOptions` will dupe into
    /// `prompt_ids_owned`. When `lookup_prompt` is non-null it wins (server
    /// cache-reuse path: full original prompt for the MTP lookup); otherwise the
    /// caller's `prompt_ids` is used (back-compat path).
    pub fn pickLookupPromptSource(prompt_ids: []const u32, lookup_prompt: ?[]const u32) []const u32 {
        return lookup_prompt orelse prompt_ids;
    }

    /// Return the prefill's parked transients once, at the handover to decode.
    /// Shares `advanceStep`'s clock: a clear here is a clear, so the decode
    /// cadence measures its next interval from this point.
    pub fn clearPoolBeforeDecode(self: *Generator) void {
        if (!prefill_plan.clearsPoolAtPrefillEnd(&self.xfm.config)) return;
        clearPool(self.xfm);
        self.last_cache_clear_step = self.step;
    }

    /// The ONE place `step` and `completion_tokens` advance — every decode path
    /// (plain, constrained, drafter, MTP, batched) routes through here.
    ///
    /// Advancing them by hand is how three paths — `nextDrafter`, `nextMtp` and
    /// `scheduler.runBatchedDecodeTick` — ended up never calling
    /// `mlx_clear_cache()` at all (issue #110). MLX parks freed buffers in a
    /// size-keyed pool instead of returning them to the OS, so a decode path
    /// with no clear ratchets the process footprint while `active_bytes` stays
    /// flat: the reporter's process reached 81 GB with the panel reading 19.6.
    /// A `-mtp` checkpoint on a dense trunk defaults straight onto one of them.
    /// The serial-decode test asserts the clock advances on the plain and sampled-sync paths.
    pub fn advanceStep(self: *Generator, n: u32) void {
        self.completion_tokens += n;
        self.step += n;
        if (prefill_plan.shouldClearAllocatorCache(self.step, self.last_cache_clear_step, prefill_plan.CACHE_CLEAR_INTERVAL)) {
            clearPool(self.xfm);
            self.last_cache_clear_step = self.step;
        }
    }

    /// The `cache.step` a partial-accept rollback leaves behind. `step` advances on global layer 0
    /// only: on an attention-first trunk it IS the KV length, so it must advance to the committed
    /// length (`truncate` already set it); on a linear-layer-0 trunk it is a stale counter the model
    /// never reads (positioning is `moe_seq_offset`), so the pre-verify value is preserved for
    /// prefix-cache `kv_step` bookkeeping.
    pub fn partialAcceptCacheStep(self: *const Generator, kv_step_snap: usize, committed_len: usize) usize {
        return if (self.ctx.ssm_entries == null) committed_len else kv_step_snap;
    }

    pub fn hasPrePayloadConstraint(self: *const Generator) bool {
        const constraint = self.sampling.constraint orelse return false;
        return constraint.proto != null and constraint.pstate.phase != .json_body;
    }

    /// The pending reasoning→payload boundary, consumed by the scheduler when
    /// it publishes the token that carries it (same delivery path as the
    /// token itself, so a streaming reader cannot see one without the other).
    pub fn takeConstraintSpan(self: *Generator) ?rp_mod.ConstraintSpan {
        const span = self.sampling.constraint orelse return null;
        const s = span.pending_span orelse return null;
        span.pending_span = null;
        return s;
    }

    pub const ConstraintRecovery = union(enum) {
        /// One forced token was committed through the live forward path; the
        /// caller publishes it like a sampled token.
        committed: u32,
        /// The choice state recovers by answering directly: nothing to
        /// commit, the next sample is JSON-masked.
        activated,
        /// The remaining transition does not fit the completion allowance.
        refused,
    };

    /// Force the reasoning→constrained transition when the protocol has not
    /// reached the JSON body: a reasoning loop, premature EOS, or terminal
    /// padding recovers into a valid final answer when the remaining
    /// completion allowance fits the WHOLE remaining transition plus one
    /// answer token. Commits at most one forced token per call (the next
    /// tick drains the rest), so cancellation, stop sequences, inference
    /// errors, and stalled forwards keep their usual precedence.
    pub fn forceConstraintTransition(self: *Generator, allocator: std.mem.Allocator) !ConstraintRecovery {
        const constraint = self.sampling.constraint orelse return .refused;
        const proto = constraint.proto orelse return .refused;
        std.debug.assert(self.pending == null or self.pending.?.token == null);

        switch (constraint.pstate.phase) {
            .json_body => return .refused,
            .choice => {
                if (constraint.pstate.open_cursor == 0) {
                    // The model never committed a channel and emitted no
                    // opener bytes: a direct constrained answer needs no
                    // transition token at all. The pending logits stay —
                    // they are the distribution the next JSON-masked sample
                    // reads.
                    constraint.pstate.phase = .json_body;
                    constraint.pstate.recovering = false;
                    constraint.pending_span = .{ .token_index = @intCast(self.generated_ids.items.len), .byte_offset = 0 };
                    self.loop_guard_start = self.generated_ids.items.len;
                    log.info("[grammar] reasoning loop at the channel choice; enforcing JSON schema immediately\n", .{});
                    return .activated;
                }
                // Opener bytes are already in the output: starting the JSON
                // here would strand them (the response split reads them as an
                // unclosed opener and files the answer as reasoning).
                // Complete the opener, close it, then constrain. Fall through
                // to the shared planner below.
                log.info("[grammar] completing the generated reasoning opener before the boundary\n", .{});
                self.dropPending();
                if (!constraint.pstate.recovering) {
                    var planned: [rp_mod.MAX_TRANSITION_TOKENS]u32 = undefined;
                    const planned_len = proto.planRecovery(&constraint.pstate, &planned) orelse return .refused;
                    if (!forcedBoundaryCanContinue(self.completion_tokens, self.max_tokens, planned_len)) return .refused;
                    constraint.pstate.recovering = true;
                    constraint.pstate.forced_cursor = 0;
                    constraint.pstate.pending_len = @intCast(planned_len);
                    @memcpy(constraint.pstate.pending[0..planned_len], planned[0..planned_len]);
                }
                return .{ .committed = try self.commitForcedConstraintToken(allocator, constraint) };
            },
            .reasoning, .header => {
                self.drafter_pending = false;
                self.dropPending();
                if (!constraint.pstate.recovering) {
                    var planned: [rp_mod.MAX_TRANSITION_TOKENS]u32 = undefined;
                    const planned_len = proto.planRecovery(&constraint.pstate, &planned) orelse return .refused;
                    if (!forcedBoundaryCanContinue(self.completion_tokens, self.max_tokens, planned_len)) return .refused;
                    constraint.pstate.recovering = true;
                    constraint.pstate.forced_cursor = 0;
                    constraint.pstate.pending_len = @intCast(planned_len);
                    @memcpy(constraint.pstate.pending[0..planned_len], planned[0..planned_len]);
                }
                return .{ .committed = try self.commitForcedConstraintToken(allocator, constraint) };
            },
        }
    }

    /// Commit ONE canonical transition token through the live model state,
    /// then leave its logits pending for the next sample. Called once per
    /// scheduler tick while `pstate.recovering` drains.
    fn commitForcedConstraintToken(self: *Generator, allocator: std.mem.Allocator, constraint: *Constraint) !u32 {
        self.dropPending();
        const seq = constraint.pstate.pending[0..constraint.pstate.pending_len];
        const tok = seq[constraint.pstate.forced_cursor];
        constraint.pstate.forced_cursor += 1;

        try self.generated_ids.append(allocator, tok);
        self.loop_guard_start = self.generated_ids.items.len;
        self.next_token_id = tok;
        self.advanceStep(1);
        self.consecutive_pad = 0;

        const tok_i32: i32 = @intCast(tok);
        const tok_shape = [_]c_int{ 1, 1 };
        const tok_input = try idsArray(self.xfm, @ptrCast(&tok_i32), &tok_shape);
        defer _ = mlx.mlx_array_free(tok_input);
        const next_logits = try self.xfm.forwardWith(&self.ctx, tok_input);
        const arr = [_]mlx.mlx_array{next_logits};
        const vec = mlx.mlx_vector_array_new_data(&arr, 1);
        _ = mlx.mlx_async_eval(vec);
        _ = mlx.mlx_vector_array_free(vec);
        self.pending = .{ .logits = next_logits };

        if (constraint.pstate.forced_cursor >= seq.len) {
            // The transition drained: the next sample is the first constrained
            // payload token. Reset the repetition window at the final-body
            // transition so the drained sequence cannot re-trigger recovery.
            constraint.pstate.recovering = false;
            constraint.pstate.phase = .json_body;
            constraint.pending_span = .{ .token_index = @intCast(self.generated_ids.items.len), .byte_offset = 0 };
            self.loop_guard_start = self.generated_ids.items.len;
        }
        return tok;
    }

    pub fn loopGuardStart(self: *const Generator) usize {
        return @min(self.loop_guard_start, self.generated_ids.items.len);
    }

    /// Test-only minimal `Generator` with every GPU-owning field initialized empty so
    /// `finishSlot` / `releaseGpuState` / `deinit` never read undefined memory.
    pub fn initForTest(xfm: *Trunk, ctx: ForwardCtx, eos: []const u32, io: std.Io) Generator {
        return .{
            .xfm = xfm,
            .ctx = ctx,
            .tok = undefined,
            .next_token_id = 0,
            .step = 0,
            .max_tokens = 0,
            .sampling = .{},
            .prompt_tokens = 0,
            .completion_tokens = 0,
            .finish_reason = "",
            .done = false,
            .eos_token_ids = eos,
            .generated_ids = .empty,
            .timeout_ns = 0,
            .timer = io_util.Stopwatch.init(io),
            .opts = .{},
        };
    }

    /// Releases every GPU-backed buffer owned by this generator (`pending`, `last_hidden`,
    /// speculative draft caches, and unclaimed SSM checkpoints) while keeping scalar counters
    /// and token logs alive for post-release metrics/outcome reporting. Idempotent.
    pub fn releaseGpuState(self: *Generator, allocator: std.mem.Allocator) void {
        self.dropPending();
        if (self.has_last_hidden) {
            _ = mlx.mlx_array_free(self.last_hidden);
            self.has_last_hidden = false;
        }
        if (self.mtp_cache) |*mc| {
            self.mtp_released_history_end = self.mtp_position_base + self.mtpCommittedHistoryLen();
            mc.deinit();
            self.mtp_cache = null;
        }
        if (self.dflash_ctx) |*dc| {
            dc.deinit();
            self.dflash_ctx = null;
        }
        if (self.native_dflash.prefill_window) |*w| {
            w.snapshot.deinit();
            self.native_dflash.prefill_window = null;
        }
        if (self.mtp_hist_stash) |*st| {
            st.deinit();
            self.mtp_hist_stash = null;
        }
        if (self.mtp_pre_draft) |*pd| {
            pd.deinit(allocator);
            self.mtp_pre_draft = null;
        }
        if (self.ssm_checkpoint_alloc) |a| {
            for (self.ssm_checkpoints.items) |*cp| cp.deinit(a);
            self.ssm_checkpoints.deinit(a);
            self.ssm_checkpoints = std.ArrayList(SSMCheckpoint).empty;
            self.ssm_checkpoint_alloc = null;
        } else if (self.ssm_checkpoints.capacity > 0) {
            self.ssm_checkpoints.deinit(allocator);
            self.ssm_checkpoints = std.ArrayList(SSMCheckpoint).empty;
        }
    }

    pub fn deinit(self: *Generator, allocator: std.mem.Allocator) void {
        if (group_planner.enabled() and self.mtp_planner_owned) log.info("[mtp-planner-stats] tokens={d} plain={d} prime={d} spec={d} probes={d} max_gap_ms={d:.2} recovery={d}\n", .{ self.completion_tokens, self.mtp_planner_plain_ticks, self.mtp_planner_prime_ticks, self.mtp_planner_spec_rounds, self.mtp_planner_probes, self.mtp_planner_max_gap_ms, self.mtp_planner_recovery.rounds });
        self.releaseGpuState(allocator);
        if (self.pending_logprob) |lp| {
            lp.deinit(allocator);
            self.pending_logprob = null;
        }
        for (self.token_logprobs.items) |lp| lp.deinit(allocator);
        self.token_logprobs.deinit(allocator);
        self.drafter_masks.deinit(allocator);
        if (self.prompt_ids_alloc) |a| {
            a.free(self.prompt_ids_owned);
            self.prompt_ids_owned = &.{};
            self.prompt_ids_alloc = null;
        }
        arch_state.markTablesStale(self.xfm);
        if (self.mtp_lookup.idx) |*idx| {
            idx.deinit();
            self.mtp_lookup.idx = null;
        }
        // Publish the EV surface for the next request's seed.
        // Only healthy runs qualify — a runtime-disabled or barely-sampled
        // run would poison the next request's plans (inference thread only,
        // same discipline as every other head-state write).
        if (self.mtp) |head| {
            // A pinned-depth run never consulted the EV plan, so its surface
            // is not one the controller chose — publishing it would hand a
            // later ordinary request a diagnostic's numbers.
            if (spec_types.mtpAdaptiveEnabled() and spec_types.mtpPinnedDepth() == null and
                !self.spec_disabled_runtime and self.mtp_attempted >= 8 and
                (!group_planner.enabled() or !self.mtp_planner_owned))
            {
                head.setEvSeed(self.mtp_ev_accept, self.mtp_ev_m_lo_prev);
            }
        }
        self.generated_ids.deinit(allocator);
    }

    /// Transfer ownership of accumulated SSM checkpoints to the caller.
    /// Returns an owned slice; caller must free each `SSMCheckpoint` via
    /// `cp.deinit(allocator)` and the slice itself via `allocator.free`,
    /// where `allocator` is the same one passed to `initWithOptions`.
    /// After return, `ssm_checkpoints` is empty and the Generator owns
    /// nothing related to checkpoints.
    pub fn takeSsmCheckpoints(self: *Generator) []SSMCheckpoint {
        const a = self.ssm_checkpoint_alloc orelse return &[_]SSMCheckpoint{};
        const out = self.ssm_checkpoints.toOwnedSlice(a) catch return &[_]SSMCheckpoint{};
        return out;
    }

    /// Legacy→batched transition (scheduler.runBatchedDecodeTick): consume
    /// the lazy pipeline state so the slot can join a batched tick. The
    /// legacy pipelined decode keeps a lookahead token ALREADY FORWARDED
    /// into the KV cache (`pending.token` / `next_token_id`) plus
    /// `pending.logits` for the position after it. Dropping that state and
    /// re-forwarding `next_token_id` would append a duplicate position to
    /// the cache and re-emit an already-emitted token — corrupting every
    /// stream whose slot enters a batch mid-generation
    /// (tests/test_batched_transition.sh).
    ///
    /// Returns the token to emit this step (the pipelined lookahead), or
    /// null when generation stopped (`checkStop`: EOS / pad-run /
    /// max_tokens / timeout — `finish_reason` is set). On return:
    /// `next_token_id` is sampled but NOT in the cache and pending state is
    /// empty — exactly the batched-tick entry invariant.
    pub fn drainPipelineForBatch(self: *Generator, allocator: std.mem.Allocator) !?u32 {
        try self.resolvePendingToken();
        if (try self.checkStop()) {
            self.dropPending();
            return null;
        }
        // Both pipeline shapes (fresh-from-prefill and post-`next()` fast
        // path) carry `pending.logits` alongside the in-cache lookahead; a
        // lookahead without logits would force a re-forward of an in-cache
        // token, which is the corruption this method exists to prevent.
        if (self.pending == null) return error.MissingPendingLogits;

        const token = self.next_token_id;
        self.advanceStep(1);
        try self.generated_ids.append(allocator, token);

        const step_logits = try self.takeLogits();
        const lazy = blk: {
            defer _ = mlx.mlx_array_free(step_logits);
            break :blk try self.sampleLazy(step_logits);
        };
        defer _ = mlx.mlx_array_free(lazy);
        try mlx.check(mlx.mlx_array_eval(lazy));
        var val: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&val, lazy));
        self.next_token_id = @intCast(val);
        return token;
    }

    /// Resolve the deferred pending token: eval the lazy array and extract the u32 value.
    /// This is called at the START of each iteration, giving the GPU maximum time
    /// to compute since the async_eval at the END of the previous iteration.
    /// The ONE lazy sampler for a slot's own draws: advances the seed draw index.
    pub fn sampleLazy(self: *Generator, logits: mlx.mlx_array) !mlx.mlx_array {
        return self.sampleMasked(logits, null);
    }

    /// `sampleLazy` under the grammar's `mask` (true keeps an id), when given.
    pub fn sampleMasked(self: *Generator, logits: mlx.mlx_array, mask: ?[]const bool) !mlx.mlx_array {
        defer self.sampling.draw +%= 1;
        // A penalised slot reaches here only from the constrained steps and a forced call's
        // name choice, whose logits follow `generated_ids` (`samplesSync`, `draftsRefused`).
        return sampleRun(self.xfm, .{ .logits = logits, .sampling = self.sampling, .generated = self.generated_ids.items, .grammar = mask });
    }

    /// `sampleToken` after the committed ids, the serial draw that reads its token back.
    fn sampleSync(self: *Generator, logits: mlx.mlx_array) !sampler.SampleResult {
        const run = try arch_cooler.beginSample(self.xfm, sampler.syncMix(self.sampling, self.generated_ids.items));
        const r = sampler.sampleToken(logits, self.sampling, self.generated_ids.items, self.xfm.outStream()) catch |e| {
            run.fail();
            return e;
        };
        try run.end();
        return r;
    }

    /// This slot samples on the synchronous serial path (`sampleToken`), never the lazy pipeline.
    pub fn samplesSync(self: *const Generator) bool {
        return sampler.penaltyActive(self.sampling) or self.top_logprobs != null;
    }

    pub fn takeLastLogprob(self: *Generator) ?TokenLogprob {
        if (self.token_logprobs.items.len == 0) return null;
        return self.token_logprobs.pop();
    }

    /// The lazy draw `logits` takes.
    pub fn stepFor(self: *Generator, logits: mlx.mlx_array) sampler.Step {
        return .{
            .logits = logits,
            .sampling = self.sampling,
            .generated = self.generated_ids.items,
        };
    }

    /// Row j of a verify block under the request's repeat, presence and frequency penalties, over the committed
    /// ids and `ids[0..j]` (inclusive): the logits its serial tick would sample. Drafts stay raw.
    pub fn penaltyShiftRows(self: *Generator, logits: *mlx.mlx_array, ids: mlx.mlx_array) !bool {
        if (!sampler.penaltyActive(self.sampling)) return false;
        const glue = try arch_cooler.beginGlue(self.xfm);
        errdefer glue.abort();
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        {
            const host = mlx.engine.enter(self.xfm.outStream());
            defer host.end();
            const shape = mlx.getShape(logits.*);
            const committed = try seen_penalty.buildCounts(std.heap.page_allocator, self.generated_ids.items, @intCast(shape[shape.len - 1]));
            defer _ = mlx.mlx_array_free(committed);
            try seen_penalty.shiftRows(&out, logits.*, ids, committed, sampler.penaltiesOf(self.sampling), self.xfm.outStream());
            try glue.keep(&out);
        }
        try glue.end();
        _ = mlx.mlx_array_free(logits.*);
        logits.* = out;
        return true;
    }

    /// What a forced tool call makes of the next position.
    fn forcedNext(self: *Generator) decode_constraints.CallForce.Decision {
        const cf = self.sampling.call_force orelse return .sample;
        return cf.decide(self.generated_ids.items);
    }

    /// A sample restricted to `ids`, the branch of a forced call's name.
    fn sampleAmong(self: *Generator, allocator: std.mem.Allocator, logits: mlx.mlx_array, ids: []const u32) !mlx.mlx_array {
        const shape = mlx.getShape(logits);
        const mask = try allocator.alloc(bool, @intCast(shape[shape.len - 1]));
        defer allocator.free(mask);
        @memset(mask, false);
        for (ids) |id| {
            if (id < mask.len) mask[id] = true;
        }
        return self.sampleMasked(logits, mask);
    }

    /// While a forced call is armed every successor is decided AFTER its
    /// predecessor is known, so the pipelined fast path stands aside.
    fn callForcePending(self: *const Generator) bool {
        const cf = self.sampling.call_force orelse return false;
        return cf.pending();
    }

    /// Emits nothing: makes a token still in flight `next_token_id`. A failure leaves it with its owner.
    fn resolvePendingToken(self: *Generator) !void {
        const p = if (self.pending) |*p| p else return;
        const t = p.token orelse return;
        try mlx.check(mlx.mlx_array_eval(t));
        var val: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&val, t));
        _ = mlx.mlx_array_free(t);
        p.token = null;
        self.next_token_id = @intCast(val);
    }

    /// Hands the pending logits to the caller. Its token must have been resolved: a token in flight is emitted first.
    pub fn takeLogits(self: *Generator) !mlx.mlx_array {
        const p = self.pending orelse return error.MissingPendingLogits;
        if (p.token != null) return error.UnresolvedPendingToken;
        self.pending = null;
        return p.logits;
    }

    /// Frees the pipeline's lookahead, if any.
    pub fn dropPending(self: *Generator) void {
        if (self.pending) |p| p.deinit();
        self.pending = null;
    }

    const DrainResult = union(enum) {
        /// No pending pipeline state — the spec entry invariant already holds.
        already_clean,
        /// One token was emitted while draining; caller returns it this step.
        drained: u32,
        /// The drained token hit a stop condition — generation is over.
        stopped,
    };

    /// Transition from the pipelined `next()` state back to the spec-decode
    /// entry invariant (next_token_id known but NOT in cache, no pending
    /// state). The pipeline holds `pending.token` (lazy, its forward already
    /// in the cache) and `pending.logits` (logits for the position after it):
    /// resolving the token, emitting it, and sampling its successor from
    /// `pending.logits` WITHOUT forwarding lands exactly on the invariant.
    /// One sync. Also handles the shim-seeded state (`pending.logits` only).
    pub fn drainPipelineForSpec(self: *Generator, allocator: std.mem.Allocator) !DrainResult {
        if (self.pending == null) return .already_clean;
        try self.resolvePendingToken();
        if (try self.checkStop()) return .stopped;
        const token = self.next_token_id;
        self.advanceStep(1);
        try self.generated_ids.append(allocator, token);

        const step_logits = try self.takeLogits();
        // With the latch these checks return instead of ending the process, so the handle needs an owner.
        const val: i32 = blk: {
            const lazy = sampled: {
                defer _ = mlx.mlx_array_free(step_logits);
                break :sampled try self.sampleLazy(step_logits);
            };
            defer _ = mlx.mlx_array_free(lazy);
            try mlx.check(mlx.mlx_array_eval(lazy));
            var v: i32 = 0;
            try mlx.check(mlx.mlx_array_item_int32(&v, lazy));
            break :blk v;
        };
        self.next_token_id = @intCast(val);
        return .{ .drained = token };
    }

    pub const ForcedCommit = struct {
        /// Tokens emitted by this call: any pending token plus every forced
        /// token but the last, which stays as `next_token_id` for the next
        /// regular tick to publish.
        emitted: []const u32,
        stopped: bool,
    };

    /// Commit `forced` through the model as ONE multi-token forward, from any
    /// of the three inter-tick states (pipelined, spec exit, shim-seeded), and
    /// leave the generator in the shim-seeded state a regular `next()` reads.
    /// The caller routes every later tick through the regular path.
    pub fn commitForcedTokens(self: *Generator, allocator: std.mem.Allocator, forced: []const u32) !ForcedCommit {
        if (mlx.engine.isSuspended()) {
            mlx.engine.setRefusal("generate.commitForcedTokens: forced tokens committed while an execution is suspended");
            return error.TensorUnsupported;
        }
        std.debug.assert(forced.len > 0);
        var emitted = std.ArrayList(u32).empty;
        errdefer emitted.deinit(allocator);
        var input = std.ArrayList(u32).empty;
        defer input.deinit(allocator);

        if (self.pending != null) {
            // Pipelined or shim-seeded: `next_token_id` is in the cache, unpublished.
            try self.resolvePendingToken();
            if (try self.checkStop()) return .{ .emitted = try emitted.toOwnedSlice(allocator), .stopped = true };
            try self.generated_ids.append(allocator, self.next_token_id);
            try emitted.append(allocator, self.next_token_id);
            self.advanceStep(1);
            self.dropPending();
        } else {
            // Spec exit: `next_token_id` is decided but not in the cache. It goes in alone, as the pipelined state
            // forwarded it, so the forced ids take one width whichever state the bound fired in.
            const tok_i32: i32 = @intCast(self.next_token_id);
            const tok_shape = [_]c_int{ 1, 1 };
            const tok_input = try idsArray(self.xfm, @ptrCast(&tok_i32), &tok_shape);
            defer _ = mlx.mlx_array_free(tok_input);
            _ = mlx.mlx_array_free(try self.xfm.forwardWith(&self.ctx, tok_input));
            try self.generated_ids.append(allocator, self.next_token_id);
            try emitted.append(allocator, self.next_token_id);
            self.advanceStep(1);
        }
        try input.appendSlice(allocator, forced);
        for (forced[0 .. forced.len - 1]) |f| {
            try self.generated_ids.append(allocator, f);
            try emitted.append(allocator, f);
        }
        self.advanceStep(@intCast(forced.len - 1));
        self.consecutive_pad = 0;
        self.loop_guard_start = self.generated_ids.items.len;

        const ids_i32 = try allocator.alloc(i32, input.items.len);
        defer allocator.free(ids_i32);
        for (input.items, 0..) |t, i| ids_i32[i] = @intCast(t);
        const shape = [_]c_int{ 1, @intCast(input.items.len) };
        const tok_input = try idsArray(self.xfm, ids_i32.ptr, &shape);
        defer _ = mlx.mlx_array_free(tok_input);
        const all_logits = try self.xfm.forwardWith(&self.ctx, tok_input);
        defer _ = mlx.mlx_array_free(all_logits);
        const shp = mlx.getShape(all_logits);
        var logits = mlx.mlx_array_new();
        const start = [_]c_int{ 0, shp[1] - 1, 0 };
        const stop = [_]c_int{ shp[0], shp[1], shp[2] };
        const strides = [_]c_int{ 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&logits, all_logits, &start, 3, &stop, 3, &strides, 3, self.xfm.outStream()));
        const arr = [_]mlx.mlx_array{logits};
        const host = mlx.engine.enter(self.xfm.outStream());
        const vec = mlx.mlx_vector_array_new_data(&arr, 1);
        _ = mlx.mlx_async_eval(vec);
        _ = mlx.mlx_vector_array_free(vec);
        host.end();
        self.pending = .{ .logits = logits };
        self.next_token_id = forced[forced.len - 1];
        self.mtp_hidden_stale = true;
        return .{ .emitted = try emitted.toOwnedSlice(allocator), .stopped = false };
    }

    /// The absolute position the request's state stands at: GLM's request offset, else the model's position counter.
    fn thoughtStatePos(self: *const Generator) usize {
        if (prefix_arch.prefillRequest(&self.ctx)) |request| return request.position();
        return self.ctx.moe_seq_offset.*;
    }

    /// A batched tick keeps the slot's recurrent state in the group's merged arrays, not in its entries.
    fn thoughtStateInGroup(self: *const Generator) bool {
        const entries = self.ctx.ssm_entries orelse return false;
        for (entries) |*e| if (e.group) |g| if (g.live) return true;
        return false;
    }

    /// A speculative round's part in the thought point: how many of its emitted tokens `path` (the first at absolute
    /// position `anchor`) to keep so the state ends where the point sits; null runs the round whole.
    pub fn thoughtRoundCut(self: *Generator, path: []const u32, anchor: usize) ?usize {
        const tp = &(self.thought_point orelse return null);
        if (tp.state != .armed or self.thoughtStateInGroup()) return null;
        switch (mtp_plan.thoughtRound(tp.*, path, anchor)) {
            .whole => return null,
            .skip => {
                tp.state = .passed;
                return null;
            },
            .keep => |n| {
                tp.state = .cut;
                tp.at = anchor + n;
                return n;
            },
        }
    }

    /// After the cut round committed: the state it stands on becomes the newest checkpoint.
    pub fn thoughtPointTake(self: *Generator) void {
        const tp = &(self.thought_point orelse return);
        if (tp.state != .cut) return;
        tp.state = .passed;
        const a = self.ssm_checkpoint_alloc orelse return;
        const pos = self.thoughtStatePos();
        if (pos != tp.at) {
            log.debug("[prefix] no thought restore point: the state stands at {d}, not {d}\n", .{ pos, tp.at });
            return;
        }
        var cp = capturePrefillCheckpoint(a, self.xfm, &self.ctx, prefix_arch.prefillRequest(&self.ctx), pos, false) catch |err| {
            log.warn("[prefix] thought restore point at {d} not taken: {s}\n", .{ pos, @errorName(err) });
            return;
        };
        if (self.mtp_cache) |*mc| {
            mc.activate();
            arch_state.markHeadCheckpoint(self.xfm, pos -| self.mtp_position_base) catch {};
        }
        self.ssm_checkpoints.append(a, cp) catch {
            cp.deinit(a);
            return;
        };
        tp.state = .taken;
        log.info("[prefix] thought restore point at {d} ({d} tokens in)\n", .{ pos, pos - tp.base });
    }

    /// A natural finish: the slot's own state, right behind the committed tokens at `pos`, becomes the newest
    /// checkpoint and supersedes the thought point. Moved, not copied (`handOverSsmCheckpoint`); the slot decodes no
    /// further. The MTP head's pending history is appended first so it reaches the point; a head that cannot is left
    /// short and the restore starts it blind, never the trunk.
    pub fn handOverEndPoint(self: *Generator, pos: usize, head_token: ?u32) mtp_plan.EndPoint {
        if (!mtp_plan.endPointStands(self.trunk_stands_at, self.ctx.moe_seq_offset.*, pos)) return .serial_finish;
        const a = self.ssm_checkpoint_alloc orelse return .failed;
        const entries = self.ctx.ssm_entries orelse return .failed;
        // A joined tick keeps the row's recurrent state in its group's merged arrays. The row leaves the group at its
        // finish either way: here its state goes back to its own entries, which the point takes.
        arch_state.releaseGroup(self.xfm, &self.ctx) catch |err| {
            log.warn("[prefix] decode-end restore point at {d} not taken: leaving the group failed: {s}\n", .{ pos, mlx.settledErrorName(err) });
            return .failed;
        };
        // A release that left the state in the group would hand over what the entries held before it.
        if (self.thoughtStateInGroup()) return .failed;
        self.completeMtpHistory(a, pos, head_token);
        var cp = trunk.handOverSsmCheckpoint(a, entries, pos, self.xfm.s) catch |err| {
            log.warn("[prefix] decode-end restore point at {d} not taken: {s}\n", .{ pos, @errorName(err) });
            return .failed;
        };
        self.dropThoughtPoint();
        self.ssm_checkpoints.append(a, cp) catch {
            cp.deinit(a);
            return .failed;
        };
        return .taken;
    }

    /// A restore at `pos` adopts head rows through the one that reads the token AT `pos`: the end-of-turn token,
    /// which the next prompt repeats only when it is `head_token`. Without that row the head restores blind.
    fn completeMtpHistory(self: *Generator, allocator: std.mem.Allocator, pos: usize, head_token: ?u32) void {
        const mc = if (self.mtp_cache) |*m| m else return;
        if (self.mtp_head_released or !self.has_last_hidden or self.mtp_pre_draft != null) return;
        mc.activate();
        self.mtpApplyStash() catch |err| {
            log.info("[prefix] MTP history not extended to the decode end: {s}\n", .{mlx.settledErrorName(err)});
            return;
        };
        // The commit snapshots the head's KV: realize the lazy appends while their inputs live.
        defer if (mc.kv()) |kv| kv.evalState() catch |err| {
            log.info("[prefix] MTP history not extended to the decode end: {s}\n", .{mlx.settledErrorName(err)});
            mc.deinit();
            self.mtp_cache = null;
        };
        const token = head_token orelse return;
        const rows = self.mtpCommittedHistoryLen();
        if (token != self.next_token_id or self.mtp_position_base + rows + 1 != pos) return;
        // The row's token is one host id: the head's own append writes it into the ids the load planned, so the commit
        // asks the pool for nothing.
        self.mtp.?.appendHistory(self.xfm, mc, &.{token}, self.last_hidden, @intCast(rows), self.mtpMropeContext(), allocator) catch |err| {
            log.info("[prefix] MTP history not extended to the decode end: {s}\n", .{mlx.settledErrorName(err)});
        };
    }

    /// Frees the thought point the commit must not carry.
    pub fn dropThoughtPoint(self: *Generator) void {
        const tp = &(self.thought_point orelse return);
        if (tp.state != .taken) return;
        tp.state = .passed;
        const a = self.ssm_checkpoint_alloc orelse return;
        var cp = self.ssm_checkpoints.pop() orelse return;
        cp.deinit(a);
    }

    /// The ONE place a partial accept rolls recurrent state back from the verify capture:
    /// the loop and the `partial_rounds` count travel together, so a caller cannot take the
    /// rollback without being counted.
    pub fn rollbackSsmFromCapture(self: *Generator, entries: []trunk.SSMCacheEntry, accepted: u32, verify_len: u32, s: mlx.mlx_stream) !void {
        self.partial_rounds += 1;
        for (entries) |*entry| {
            try trunk.ssmRollbackFromCapture(entry, accepted, verify_len, s);
        }
    }

    /// Result of one speculative step: the tokens to emit and how many drafts landed.
    pub const DrafterStepResult = struct {
        /// Tokens to emit this step. On a full accept this is
        /// `[t1, ...all_drafts]` (length `block_size`); on partial accept j
        /// it is `[t1, draft[0..j]]` (length `1+j`). The corrected fallback
        /// becomes `next_token_id` for the next call.
        tokens: []const u32,
        /// Number of *drafted* tokens accepted (excludes always-accepted t1).
        accepted_tokens: u32,
    };

    /// Decision for a pending grammar-constrained token before committing it.
    pub const DrafterPending = union(enum) { commit, stop, forced: u32 };

    /// Prompt + committed-output n-gram lookup index, lazily initialized and caught up to `generated_ids`.
    pub fn ensureLookupIndex(self: *Generator, allocator: std.mem.Allocator) !*mtp_lookup.Index {
        return spec_commit.ensureLookupIndex(
            &self.mtp_lookup.idx,
            &self.mtp_lookup.gen,
            self.tok,
            self.prompt_ids_owned,
            self.generated_ids.items,
            allocator,
        );
    }

    /// Wall time since the previous speculative round ended, or `round_ms` on the first round / epoch move.
    pub fn regimeWallMs(self: *Generator, round_ms: f32) f32 {
        return spec_commit.mtpRegimeWallMs(&self.mtp_regime_clock, self.timer.read(), self.work_epoch, round_ms);
    }

    /// Feeds the model's shared `round_cost.Table` with width/shape transition tracking.
    pub fn observeSpecRound(self: *Generator, width: u32, wall_ms: f32, tokens: f32, observe: bool, shape_changed: bool) void {
        if (!observe) {
            self.spec_round_prev_width2 = self.spec_round_prev_width;
            self.spec_round_prev_width = width;
            return;
        }
        spec_commit.specObserveRound(
            &self.xfm.spec.round_cost,
            &self.spec_round_prev_width,
            &self.spec_round_prev_width2,
            self.mtpKvLen(),
            self.spec_cost_solo,
            width,
            wall_ms,
            tokens,
            true,
            shape_changed,
        );
    }

    /// Evaluates pending constrained `next_token_id` before committing: EOS stops (or forces a reasoning
    /// boundary inside reasoning), as do three consecutive pad tokens.
    pub fn drafterJudgePending(self: *Generator, allocator: std.mem.Allocator, c: *Constraint) !DrafterPending {
        const t = self.next_token_id;
        return switch (spec_commit.judgeConstraintPending(t, self.eos_token_ids, &self.consecutive_pad, c)) {
            .commit => .commit,
            .stop => {
                self.drafter_pending = false;
                self.endTurnOn(t);
                return .stop;
            },
            .force_boundary => {
                self.drafter_pending = false;
                const eos = isEosId(t, self.eos_token_ids);
                return switch (try self.forceConstraintTransition(allocator)) {
                    .committed => |forced| {
                        log.info("[grammar] reasoning boundary forced after {s}\n", .{if (eos) "premature EOS" else "terminal padding"});
                        return .{ .forced = forced };
                    },
                    .activated => unreachable,
                    .refused => {
                        self.endTurnOn(t);
                        return .stop;
                    },
                };
            },
        };
    }

    /// Advances the row-grammar constraint on committed `token` at `index`.
    pub fn drafterObserve(self: *Generator, c: *Constraint, index: usize, token: u32) !void {
        try spec_commit.advanceConstraintToken(c, self.eos_token_ids, index, token, &self.loop_guard_start);
    }

    /// Serial decode taking over from a constrained block-drafter round: emit the pending token, then
    /// forward it to seed `pending.logits` for the next constrained sample.
    pub fn drafterEmitPending(self: *Generator, allocator: std.mem.Allocator) !?u32 {
        const c = self.sampling.constraint.?;
        if (self.checkBudgetStop()) return null;
        switch (try self.drafterJudgePending(allocator, c)) {
            .stop => return null,
            .forced => |t| return t,
            .commit => {},
        }
        self.drafter_pending = false;
        const token = self.next_token_id;
        try self.drafterObserve(c, self.generated_ids.items.len, token);
        self.advanceStep(1);
        try self.generated_ids.append(allocator, token);
        if (self.step >= self.max_tokens) {
            self.done = true;
            self.finish_reason = "length";
            return token;
        }
        const tok_i32: i32 = @intCast(token);
        const tok_input = try mlx.newData(&tok_i32, &[_]c_int{ 1, 1 }, .int32);
        defer _ = mlx.mlx_array_free(tok_input);
        self.pending = .{ .logits = try self.xfm.forwardWith(&self.ctx, tok_input) };
        return token;
    }

    /// Serial decoding for the rest of the request: nothing resumes the drafter, so its window goes now.
    pub fn stopDflash(self: *Generator) void {
        self.spec_disabled_runtime = true;
        if (self.dflash_ctx) |*dc| {
            dc.deinit();
            self.dflash_ctx = null;
        }
    }

    /// Committed history rows currently in the head KV cache (excluding any
    /// pending stash tail or cross-round pre-draft tail).
    pub fn mtpCommittedLen(cache_step: usize, pre_draft_off0: ?usize, stash_off0: ?usize) usize {
        var committed = cache_step;
        if (pre_draft_off0) |o| committed = @min(committed, o);
        if (stash_off0) |o| committed = @min(committed, o);
        return committed;
    }

    /// `mtpCommittedLen` over this Generator's live state; 0 when MTP is
    /// not active.
    pub fn mtpCommittedHistoryLen(self: *const Generator) usize {
        if (self.mtp_cache == null) return 0;
        return mtpCommittedLen(
            self.mtp_cache.?.step(),
            if (self.mtp_pre_draft) |*pd| pd.off0 else null,
            if (self.mtp_hist_stash) |*st| st.off0 else null,
        );
    }

    /// Absolute token position reached by the MTP head's committed history,
    /// preserved after `releaseGpuState` frees `mtp_cache`; 0 when MTP was never active.
    pub fn mtpHistoryEnd(self: *const Generator) usize {
        if (self.mtp_cache != null) return self.mtp_position_base + self.mtpCommittedHistoryLen();
        return self.mtp_released_history_end;
    }

    pub fn mtpMropeContext(self: *const Generator) ?mtp_mod.MropeContext {
        const positions = arch_state.mropeOf(&self.ctx.arch_ctx) orelse return null;
        return .{
            .pos = positions.pos,
            .total = positions.total,
            .delta = positions.delta,
            .base = self.mtp_position_base,
        };
    }

    /// Append the deferred history stash to the head cache now, as a
    /// history-only head forward (lazy; the next head forward realizes it).
    pub fn mtpApplyStash(self: *Generator) !void {
        const late_was = mlx.engine.lateWhere("an MTP history re-append");
        defer _ = mlx.engine.lateWhere(late_was);
        var st = self.mtp_hist_stash orelse return;
        self.mtp_hist_stash = null;
        defer st.deinit();
        const mc = &self.mtp_cache.?;
        try mc.truncate(st.off0, self.xfm.s);
        // A committed-history append: the mixer and the vocab projection are dead work.
        const out = try self.mtp.?.forward(
            self.xfm,
            mc,
            st.ids,
            st.hidden,
            @intCast(st.off0),
            .none,
            self.mtpMropeContext(),
            st.host_ids[0..st.n],
        );
        if (out.logits.ctx != null) _ = mlx.mlx_array_free(out.logits);
        if (out.hidden_next.ctx != null) _ = mlx.mlx_array_free(out.hidden_next);
        if (out.rerank_x.ctx != null) _ = mlx.mlx_array_free(out.rerank_x);
    }

    /// KV length the next verify forward reads.
    pub fn mtpKvLen(self: *const Generator) u32 {
        return @intCast(self.prompt_ids_owned.len + self.generated_ids.items.len);
    }

    /// The scheduler's tick names its epoch: after a move, the last round's width and the serial block's warm-up
    /// are another interval's, as the clocks' open laps are.
    pub fn enterEpoch(self: *Generator, epoch: u64) void {
        if (self.work_epoch == epoch) return;
        self.work_epoch = epoch;
        self.epoch_moved = true;
        self.spec_round_prev_width = null;
        self.mtp_serial_warm = 0;
    }

    // Prompt lookup inside the MTP round, ported from mlx-serve #523/#533 (Samuel Reed).
    comptime {
        // A lookup round commits up to MAX_DRAFT_STRONG drafts into `MtpHistStash`.
        std.debug.assert(mtp_lookup.MAX_DRAFT_STRONG <= mtp_mod.MAX_DEPTH);
    }

    /// Per-phase wall-time accumulator behind SUSHI_DFLASH_TRACE=1.
    /// `nextDflash` stamps phases with a Stopwatch and emits one summary line
    /// every LOG_EVERY rounds. Zero cost when the env is absent.
    pub const DflashTrace = struct {
        pub const LOG_EVERY: u32 = 16;
        pub const Phase = enum(u4) { assist, head, verify, accept, append, gap };
        pub const N_PHASES = @typeInfo(Phase).@"enum".field_names.len;

        rounds: u32 = 0,
        ns: [N_PHASES]u64 = @splat(0),
        accepted: u64 = 0,

        pub fn add(self: *DflashTrace, phase: Phase, dur_ns: u64) void {
            self.ns[@backingInt(phase)] += dur_ns;
        }

        /// Close one round; true when a summary line is due (caller logs,
        /// then calls reset()).
        pub fn endRound(self: *DflashTrace, accepted_n: u32) bool {
            self.rounds += 1;
            self.accepted += accepted_n;
            return self.rounds >= LOG_EVERY;
        }

        pub fn avgMs(self: *const DflashTrace, phase: Phase) f64 {
            if (self.rounds == 0) return 0.0;
            return @as(f64, @floatFromInt(self.ns[@backingInt(phase)])) /
                (@as(f64, @floatFromInt(self.rounds)) * 1e6);
        }

        pub fn totalAvgMs(self: *const DflashTrace) f64 {
            if (self.rounds == 0) return 0.0;
            var total: u64 = 0;
            for (self.ns) |v| total += v;
            return @as(f64, @floatFromInt(total)) / (@as(f64, @floatFromInt(self.rounds)) * 1e6);
        }

        pub fn reset(self: *DflashTrace) void {
            self.* = .{};
        }
    };

    // Adaptive serial: the EV controller picks the best depth but never compares a round with
    // the serial step it replaces, and the acceptance floor is a model fitted where a verify
    // row costs ~0.1 of a forward. On qwen4_exp a verify row is bytes (62.7k prose: 47-58 tok/s
    // speculative vs 55 serial). So the two measured prices are compared per KV bucket:
    //     planned ms/token = roundMs(m_lo) / E[tokens per round at m_lo]
    //     serial  ms/token = the bucket's measured plain-decode token
    // Any missing input is `.undecided`. The only cost a request may pay is a bounded serial
    // probe for a bucket that has never seen a serial token.

    /// Width-trial schedule: same shape as the regime's (explicit
    /// trial_end/next_trial, a 2-round block — transition then measurement),
    /// idempotent per round because `mtpRoundPlan` has two call sites.
    /// Returns the next token ID, or null when generation is finished.
    ///
    /// Pipeline architecture (matches mlx-lm's generator pattern):
    ///
    ///   The KEY to effective pipelining is the ORDER of operations:
    ///   1. Build next step's lazy graph (depends on pending lazy token)
    ///   2. async_eval the next graph — GPU computes pending token as a DEPENDENCY,
    ///      then continues with the forward pass
    ///   3. eval(pending.token) — returns INSTANTLY since GPU already computed it
    ///   4. Return the token while GPU continues computing the next forward pass
    ///
    ///   This mirrors mlx-lm's: _step(y) → async_eval(next_y) → yield y.item()
    ///   where y.item() is instant because async_eval forced y's computation.
    pub fn next(self: *Generator, allocator: std.mem.Allocator) !?u32 {
        var tick_prof = TickProf.begin();
        defer tick_prof.finish();
        if (self.done) return null;
        if (self.sampling.constraint != null) return if (self.drafter_pending) self.drafterEmitPending(allocator) else self.nextConstrained(allocator);

        // Transition shim: speculative-decode paths may exit with
        // `next_token_id` set but `pending.logits` unset (drafter's exit
        // invariant is "t1 NOT in cache" — its hand-off to `next()` would
        // otherwise crash on the slow path which assumes `pending.logits` is
        // always lazily seeded). When we observe that state, synchronously
        // forward `[next_token_id]` to seed `pending.logits` so the fast
        // path picks up cleanly. the speculative exit state already matches `next()`'s
        // invariant, so this only fires for drafter→next runtime-gate
        // fallbacks (and any future spec methods that share drafter's shape).
        if (self.pending == null and self.step < self.max_tokens and !self.samplesSync()) {
            const tok_i32: i32 = @intCast(self.next_token_id);
            const tok_shape = [_]c_int{ 1, 1 };
            const tok_input = try idsArray(self.xfm, @ptrCast(&tok_i32), &tok_shape);
            defer _ = mlx.mlx_array_free(tok_input);
            const t_fwd = tick_prof.mark();
            self.pending = .{ .logits = try self.xfm.forwardWith(&self.ctx, tok_input) };
            tick_prof.add(.fwd, t_fwd);
        }

        // ── Phase 1: Build and submit the NEXT step FIRST ──
        // This forces the GPU to compute the pending token as a dependency,
        // so when we eval it in Phase 2, it's already ready.
        // A failure anywhere in it returns the error with `pending` as the step found it, the new handles freed.
        if (self.pending != null and !self.samplesSync() and self.step + 1 < self.max_tokens and !self.callForcePending()) {
            const p = self.pending.?;
            const t_sample = tick_prof.mark();
            const lazy_token = try self.sampleLazy(p.logits);
            tick_prof.add(.sample, t_sample);

            var adopted = false;
            defer if (!adopted) {
                _ = mlx.mlx_array_free(lazy_token);
            };
            const t_fwd = tick_prof.mark();
            self.ctx.argmax_only = self.ctx.argmax_only and sameMaskHandle(self.sampling.suppress_mask, self.xfm.suppress_mask);
            const next_logits = try lazyForward(self.xfm, &self.ctx, lazy_token, self.ctx.argmax_only);
            tick_prof.add(.fwd, t_fwd);
            defer if (!adopted) {
                _ = mlx.mlx_array_free(next_logits);
            };
            const arr = [_]mlx.mlx_array{ lazy_token, next_logits };
            const host = mlx.engine.enter(self.xfm.outStream());
            const vec = mlx.mlx_vector_array_new_data(&arr, 2);
            const t_eval = tick_prof.mark();
            _ = mlx.mlx_async_eval(vec);
            tick_prof.add(.eval, t_eval);
            _ = mlx.mlx_vector_array_free(vec);
            host.end();

            // NOW resolve the pending token — GPU already computed it as a
            // dependency of the graph we just submitted. Should be instant.
            const t_res = tick_prof.mark();
            try self.resolvePendingToken();
            tick_prof.add(.resolve, t_res);
            self.dropPending();

            // Check stop conditions on the resolved token
            if (try self.checkStop()) return null;

            const token = self.next_token_id;
            self.advanceStep(1);
            try self.generated_ids.append(allocator, token);

            self.pending = .{ .logits = next_logits, .token = lazy_token };
            adopted = true;
            return token;
        }

        // ── Phase 2: Slow path (first token, last token, or pipeline miss) ──
        const t_res = tick_prof.mark();
        try self.resolvePendingToken();
        tick_prof.add(.resolve, t_res);

        if (try self.checkStop()) return null;

        const token = self.next_token_id;
        self.advanceStep(1);
        try self.generated_ids.append(allocator, token);
        if (self.pending_logprob) |lp| {
            self.pending_logprob = null;
            self.token_logprobs.append(allocator, lp) catch |e| {
                lp.deinit(allocator);
                return e;
            };
        }
        if (self.top_logprobs != null and self.pending == null and self.step >= self.max_tokens) {
            return token;
        }

        const step_logits = if (self.pending != null) try self.takeLogits() else blk: {
            const tok_i32: i32 = @intCast(token);
            const tok_shape = [_]c_int{ 1, 1 };
            const tok_input = try idsArray(self.xfm, @ptrCast(&tok_i32), &tok_shape);
            defer _ = mlx.mlx_array_free(tok_input);
            const t_fwd = tick_prof.mark();
            const out = try self.xfm.forwardWith(&self.ctx, tok_input);
            tick_prof.add(.fwd, t_fwd);
            break :blk out;
        };

        // Penalties / logprobs: fully synchronous
        if (self.samplesSync()) {
            defer _ = mlx.mlx_array_free(step_logits);
            const t_sample = tick_prof.mark();
            const result: sampler.SampleResult = switch (self.forcedNext()) {
                .sample => try self.sampleSync(step_logits),
                .force => |id| .{ .token_id = id },
                .choose => |ids| blk: {
                    const lazy = try self.sampleAmong(allocator, step_logits, ids);
                    defer _ = mlx.mlx_array_free(lazy);
                    try mlx.check(mlx.mlx_array_eval(lazy));
                    var v: i32 = 0;
                    try mlx.check(mlx.mlx_array_item_int32(&v, lazy));
                    const id: u32 = @intCast(v);
                    break :blk .{ .token_id = id };
                },
            };
            tick_prof.add(.sample, t_sample);
            if (self.top_logprobs) |lp_k| {
                self.pending_logprob = try computeTokenLogprob(allocator, step_logits, self.xfm.outStream(), result.token_id, lp_k, self.tok.definedVocabSize());
            }
            self.sampling.draw +%= 1;
            self.next_token_id = result.token_id;
            const more_after_next = if (self.top_logprobs != null) self.step + 1 < self.max_tokens else self.step < self.max_tokens;
            if (more_after_next) self.startAsyncForward(result.token_id);
            return token;
        }

        // Last token or pipeline bootstrap
        const t_sample = tick_prof.mark();
        const lazy_token = blk: {
            defer _ = mlx.mlx_array_free(step_logits);
            break :blk switch (self.forcedNext()) {
                .sample => try self.sampleLazy(step_logits),
                .force => |id| try forcedToken(self.xfm, id),
                .choose => |ids| try self.sampleAmong(allocator, step_logits, ids),
            };
        };
        tick_prof.add(.sample, t_sample);

        if (self.step < self.max_tokens) {
            const t_fwd = tick_prof.mark();
            self.ctx.argmax_only = self.ctx.argmax_only and sameMaskHandle(self.sampling.suppress_mask, self.xfm.suppress_mask);
            const next_logits = lazyForward(self.xfm, &self.ctx, lazy_token, self.ctx.argmax_only) catch |e| {
                _ = mlx.mlx_array_free(lazy_token);
                return e;
            };
            tick_prof.add(.fwd, t_fwd);

            const arr = [_]mlx.mlx_array{ lazy_token, next_logits };
            const host = mlx.engine.enter(self.xfm.outStream());
            const vec = mlx.mlx_vector_array_new_data(&arr, 2);
            const t_eval = tick_prof.mark();
            _ = mlx.mlx_async_eval(vec);
            tick_prof.add(.eval, t_eval);
            _ = mlx.mlx_vector_array_free(vec);
            host.end();

            self.pending = .{ .logits = next_logits, .token = lazy_token };
        } else {
            // Freed on the error paths too: a failed read of the last token kept its buffer for the load's life.
            defer _ = mlx.mlx_array_free(lazy_token);
            try mlx.check(mlx.mlx_array_eval(lazy_token));
            var val: i32 = 0;
            try mlx.check(mlx.mlx_array_item_int32(&val, lazy_token));
            self.next_token_id = @intCast(val);
        }

        return token;
    }

    /// Sample one token while the reasoning protocol has not reached the JSON
    /// body: drain a forced recovery sequence, work the unresolved opener
    /// choice under the union mask, or sample unconstrained reasoning while
    /// the close-delimiter matcher watches. The active JSON phase reuses the
    /// existing grammar mask builder.
    fn nextReasoningStep(self: *Generator, allocator: std.mem.Allocator, constraint: *Constraint, proto: *const rp_mod.Protocol) !?u32 {
        // Recovery drain: at most one canonical transition token per tick,
        // through the same forward/accounting path as a sampled token.
        if (constraint.pstate.recovering) {
            return try self.commitForcedConstraintToken(allocator, constraint);
        }
        switch (constraint.pstate.phase) {
            .choice, .header => return self.nextChoiceStep(allocator, constraint, proto),
            .reasoning => {},
            .json_body => unreachable,
        }

        const step_logits = try self.takeLogits();
        var owns_step_logits = true;
        defer {
            if (owns_step_logits) _ = mlx.mlx_array_free(step_logits);
        }

        // Boundary-crossing candidates (tokens carrying the close delimiter
        // plus a payload suffix) are validated BEFORE they can be sampled: a
        // suffix the schema rejects is masked out here, never sampled and
        // degraded afterwards.
        const invalid_crossers = try rp_mod.applyReasoningMask(proto, &constraint.pstate, constraint.grammar, constraint.token_bytes, constraint.mask_buf);
        const lazy = try self.sampleMasked(step_logits, if (invalid_crossers == 0) null else constraint.mask_buf);
        defer _ = mlx.mlx_array_free(lazy);
        try mlx.check(mlx.mlx_array_eval(lazy));
        var val: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&val, lazy));
        const token: u32 = @intCast(val);
        self.next_token_id = token;

        for (self.eos_token_ids) |eos_id| {
            if (token == eos_id and (proto.closer_atomic == null or token != proto.closer_atomic.?)) {
                _ = mlx.mlx_array_free(step_logits);
                owns_step_logits = false;
                switch (try self.forceConstraintTransition(allocator)) {
                    .committed => |forced| {
                        log.info("[grammar] reasoning boundary forced after premature EOS\n", .{});
                        return forced;
                    },
                    .activated => unreachable, // the reasoning phase always needs its close delimiter
                    .refused => {
                        self.endTurnOn(token);
                        return null;
                    },
                }
            }
        }
        if (token == 0) {
            self.consecutive_pad += 1;
            if (self.consecutive_pad >= 3) {
                _ = mlx.mlx_array_free(step_logits);
                owns_step_logits = false;
                switch (try self.forceConstraintTransition(allocator)) {
                    .committed => |forced| {
                        log.info("[grammar] reasoning boundary forced after terminal padding\n", .{});
                        return forced;
                    },
                    .activated => unreachable,
                    .refused => {
                        self.endTurnOn(token);
                        return null;
                    },
                }
            }
        } else {
            self.consecutive_pad = 0;
        }

        const token_bytes = if (token < constraint.token_bytes.bytes.len) constraint.token_bytes.bytes[token] else null;
        const payload_suffix = rp_mod.observeProtocolToken(proto, &constraint.pstate, token, token_bytes);
        if (constraint.pstate.invalid) return error.InvalidProtocolTransition;
        if (payload_suffix) |suffix| {
            // The close delimiter completed inside this token; any bytes after
            // it are the first payload bytes. The pre-sample mask validated
            // every crossing candidate's suffix. A mismatch is an internal
            // error and must never disable the constraint.
            for (suffix) |b| {
                const ok = try constraint.grammar.acceptByte(b);
                if (!ok) {
                    return error.InvalidProtocolPayload;
                }
            }
            constraint.pstate.phase = .json_body;
            // A byte-spelled close shares this token: the payload begins at
            // byte_offset inside it. An atomic close has no bytes at all —
            // the payload begins with the NEXT token (never unwrap the
            // null token bytes).
            constraint.pending_span = if (token_bytes == null)
                .{ .token_index = @intCast(self.generated_ids.items.len + 1), .byte_offset = 0 }
            else
                .{ .token_index = @intCast(self.generated_ids.items.len), .byte_offset = rp_mod.payloadByteOffset(token_bytes, suffix) };
            self.loop_guard_start = self.generated_ids.items.len;
            log.info("[grammar] reasoning boundary reached; enforcing final-answer schema\n", .{});
        }

        self.advanceStep(1);
        try self.generated_ids.append(allocator, token);

        if (self.step < self.max_tokens) {
            const tok_i32: i32 = @intCast(token);
            const tok_shape = [_]c_int{ 1, 1 };
            const tok_input = try idsArray(self.xfm, @ptrCast(&tok_i32), &tok_shape);
            defer _ = mlx.mlx_array_free(tok_input);
            const next_logits = try self.xfm.forwardWith(&self.ctx, tok_input);
            const arr = [_]mlx.mlx_array{next_logits};
            const vec = mlx.mlx_vector_array_new_data(&arr, 1);
            _ = mlx.mlx_async_eval(vec);
            _ = mlx.mlx_vector_array_free(vec);
            self.pending = .{ .logits = next_logits };
        } else {
            self.done = true;
            self.finish_reason = "length";
        }
        return token;
    }

    /// One constrained sample at the unresolved opener choice. The mask is
    /// the union of schema-legal tokens (the direct answer is constrained
    /// from its first byte) and opener-prefix candidates; once opener bytes
    /// are in flight only opener continuations remain. The JSON grammar never
    /// consumes protocol bytes.
    fn nextChoiceStep(self: *Generator, allocator: std.mem.Allocator, constraint: *Constraint, proto: *const rp_mod.Protocol) !?u32 {
        const allowed = if (constraint.pstate.phase == .header)
            try rp_mod.applyHeaderMask(proto, &constraint.pstate, constraint.grammar, constraint.token_bytes, constraint.mask_buf)
        else
            try rp_mod.applyChoiceMask(proto, &constraint.pstate, constraint.grammar, constraint.token_bytes, constraint.mask_buf);
        if (allowed == 0) {
            return error.NoValidProtocolToken;
        }

        const step_logits = try self.takeLogits();
        defer _ = mlx.mlx_array_free(step_logits);

        const lazy = try self.sampleMasked(step_logits, constraint.mask_buf);
        defer _ = mlx.mlx_array_free(lazy);
        try mlx.check(mlx.mlx_array_eval(lazy));
        var val: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&val, lazy));
        const token: u32 = @intCast(val);
        self.next_token_id = token;

        const token_bytes = if (token < constraint.token_bytes.bytes.len) constraint.token_bytes.bytes[token] else null;

        // The choice mask never admits EOS (the grammar is incomplete) and
        // pad tokens carry no admissible bytes; stop the way the constrained
        // path does if one is sampled anyway.
        for (self.eos_token_ids) |eos_id| {
            if (token == eos_id and constraint.pstate.phase != .header) {
                self.endTurnOn(token);
                return null;
            }
        }
        if (token == 0) {
            self.consecutive_pad += 1;
            if (self.consecutive_pad >= 3) {
                self.endTurnOn(token);
                return null;
            }
        } else {
            self.consecutive_pad = 0;
        }

        const outcome: rp_mod.ChoiceOutcome = if (constraint.pstate.phase == .header) blk: {
            const suffix = rp_mod.observeProtocolToken(proto, &constraint.pstate, token, token_bytes);
            if (constraint.pstate.invalid) return error.InvalidProtocolTransition;
            if (suffix) |bytes| break :blk .{ .payload = bytes };
            break :blk if (constraint.pstate.phase == .reasoning) .opened else .progress;
        } else rp_mod.observeChoice(proto, &constraint.pstate, token, token_bytes);
        switch (outcome) {
            .progress => {},
            .opened => {
                self.loop_guard_start = self.generated_ids.items.len;
                log.info("[grammar] reasoning opener generated; reasoning unconstrained\n", .{});
            },
            .json, .payload => {
                const payload = if (outcome == .payload) outcome.payload else token_bytes;
                if (payload) |bytes| {
                    for (bytes) |b| {
                        const ok = try constraint.grammar.acceptByte(b);
                        if (!ok) {
                            return error.InvalidProtocolPayload;
                        }
                    }
                }
                constraint.pstate.phase = .json_body;
                constraint.pending_span = .{
                    .token_index = @intCast(self.generated_ids.items.len + @as(usize, if (token_bytes == null) 1 else 0)),
                    .byte_offset = if (outcome == .payload) rp_mod.payloadByteOffset(token_bytes, outcome.payload) else 0,
                };
                self.loop_guard_start = self.generated_ids.items.len;
            },
        }

        self.advanceStep(1);
        try self.generated_ids.append(allocator, token);

        if (self.step < self.max_tokens) {
            const tok_i32: i32 = @intCast(token);
            const tok_shape = [_]c_int{ 1, 1 };
            const tok_input = try idsArray(self.xfm, @ptrCast(&tok_i32), &tok_shape);
            defer _ = mlx.mlx_array_free(tok_input);
            const next_logits = try self.xfm.forwardWith(&self.ctx, tok_input);
            const arr = [_]mlx.mlx_array{next_logits};
            const vec = mlx.mlx_vector_array_new_data(&arr, 1);
            _ = mlx.mlx_async_eval(vec);
            _ = mlx.mlx_vector_array_free(vec);
            self.pending = .{ .logits = next_logits };
        } else {
            self.done = true;
            self.finish_reason = "length";
        }
        return token;
    }

    /// Synchronous, grammar-constrained sampling step. Used whenever
    /// `sampling.constraint` is non-null. Builds a token mask from the grammar's
    /// current state, applies it to the pending logits, samples, advances the
    /// grammar by the sampled token's bytes, and pre-launches the next forward
    /// pass to overlap with the next mask build.
    pub fn nextConstrained(self: *Generator, allocator: std.mem.Allocator) !?u32 {
        if (self.pending == null) {
            self.done = true;
            return null;
        }
        if (self.stall.expired(self.timer.read(), self.generated_ids.items.len, self.timeout_ns)) {
            self.done = true;
            self.finish_reason = "length";
            self.finish_details = "timeout";
            return null;
        }
        if (self.step >= self.max_tokens) {
            self.done = true;
            self.finish_reason = "length";
            return null;
        }
        const constraint = self.sampling.constraint.?;
        if (constraint.proto) |proto| {
            if (constraint.pstate.phase != .json_body) return self.nextReasoningStep(allocator, constraint, proto);
        }

        var allowed = (try token_mask.buildMask(constraint.grammar, constraint.token_bytes, constraint.mask_buf)).allowed;
        // The tokenizer's EOS is not necessarily the model's only stop id.
        if (constraint.grammar.isComplete()) {
            for (self.eos_token_ids) |eos_id| {
                if (eos_id < constraint.mask_buf.len and !constraint.mask_buf[eos_id]) {
                    constraint.mask_buf[eos_id] = true;
                    allowed += 1;
                }
            }
        }
        if (allowed == 0) {
            // 0 legal bytes is a grammar dead end; otherwise the vocabulary lacks a token for them.
            const legal_bytes = blk: {
                const m = constraint.grammar.allowedBytes() catch break :blk 0;
                var n: u32 = 0;
                for (m.bits) |w| n += @popCount(w);
                break :blk n;
            };
            log.warn("[grammar] no token satisfies the schema at this position ({d} legal bytes) — disabling further mask enforcement\n", .{legal_bytes});
            constraint.grammar.dead = true;
            @memset(constraint.mask_buf, true);
        }

        const step_logits = try self.takeLogits();
        defer _ = mlx.mlx_array_free(step_logits);

        // The next forward is built on the still-lazy sample so the CPU graph
        // build overlaps this step's GPU work; the token is realized after
        // dispatch and only then advances the grammar (the mask for the next
        // logits is built on the next call, off the realized state).
        const lazy = try self.sampleMasked(step_logits, constraint.mask_buf);
        defer _ = mlx.mlx_array_free(lazy);
        var next_logits: ?mlx.mlx_array = null;
        if (self.step + 1 < self.max_tokens) {
            if (lazyForward(self.xfm, &self.ctx, lazy, false)) |nl| {
                const arr = [_]mlx.mlx_array{ lazy, nl };
                const host = mlx.engine.enter(self.xfm.outStream());
                const vec = mlx.mlx_vector_array_new_data(&arr, 2);
                _ = mlx.mlx_async_eval(vec);
                _ = mlx.mlx_vector_array_free(vec);
                host.end();
                next_logits = nl;
            } else |_| {}
        }
        errdefer if (next_logits) |nl| {
            _ = mlx.mlx_array_free(nl);
        };
        try mlx.check(mlx.mlx_array_eval(lazy));
        var val: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&val, lazy));
        const token: u32 = @intCast(val);
        self.next_token_id = token;

        // Stop on EOS — do not advance grammar or include in output. A
        // dispatched forward on the stop token is dropped, as on the lazy path.
        for (self.eos_token_ids) |eos_id| {
            if (token == eos_id) {
                if (next_logits) |nl| _ = mlx.mlx_array_free(nl);
                self.endTurnOn(token);
                return null;
            }
        }
        if (token == 0) {
            self.consecutive_pad += 1;
            if (self.consecutive_pad >= 3) {
                if (next_logits) |nl| _ = mlx.mlx_array_free(nl);
                self.endTurnOn(token);
                return null;
            }
        } else {
            self.consecutive_pad = 0;
        }

        // Advance the grammar by the sampled token's byte sequence. The mask
        // guarantees every byte is accepted (or the token has no byte form, e.g. a
        // special tag) — so a rejection here means a bug we want to surface.
        if (token < constraint.token_bytes.bytes.len) {
            if (constraint.token_bytes.bytes[token]) |bytes| {
                for (bytes) |b| {
                    const ok = try constraint.grammar.acceptByte(b);
                    if (!ok) {
                        log.warn("[grammar] sampled token {d} produced byte 0x{x} that was rejected — disabling further mask enforcement\n", .{ token, b });
                        constraint.grammar.dead = true;
                        break;
                    }
                }
            }
        }

        self.advanceStep(1);
        try self.generated_ids.append(allocator, token);

        if (next_logits) |nl| {
            self.pending = .{ .logits = nl };
        } else if (self.step < self.max_tokens) {
            // Pipeline miss: forward the realized token.
            const tok_i32: i32 = @intCast(token);
            const tok_shape = [_]c_int{ 1, 1 };
            const tok_input = try idsArray(self.xfm, @ptrCast(&tok_i32), &tok_shape);
            defer _ = mlx.mlx_array_free(tok_input);
            const nl = try self.xfm.forwardWith(&self.ctx, tok_input);
            const arr = [_]mlx.mlx_array{nl};
            const vec = mlx.mlx_vector_array_new_data(&arr, 1);
            _ = mlx.mlx_async_eval(vec);
            _ = mlx.mlx_vector_array_free(vec);
            self.pending = .{ .logits = nl };
        } else {
            self.done = true;
            self.finish_reason = "length";
        }

        return token;
    }

    /// The length and stall stops, which no token decides.
    pub fn checkBudgetStop(self: *Generator) bool {
        if (self.step >= self.max_tokens) {
            self.done = true;
            self.finish_reason = "length";
            return true;
        }
        if (self.stall.expired(self.timer.read(), self.generated_ids.items.len, self.timeout_ns)) {
            self.done = true;
            self.finish_reason = "length";
            self.finish_details = "timeout";
            return true;
        }
        return false;
    }

    /// Scheduler preflight; the selected decode path owns token accounting.
    pub fn checkDispatchStop(self: *Generator) !bool {
        if (self.checkBudgetStop()) return true;
        if (isEosId(self.next_token_id, self.eos_token_ids)) {
            self.endTurnOn(self.next_token_id);
            return true;
        }
        return false;
    }

    /// Ends the turn on `token`, the end-of-turn id or the pad that closed a run: never forwarded, published or
    /// counted. With `rowStop`, the only writers of `stop_token`.
    pub fn endTurnOn(self: *Generator, token: u32) void {
        self.done = true;
        self.finish_reason = "stop";
        self.stop_token = token;
    }

    /// Does `token`, sampled by a tick the scheduler publishes, end this row's turn? An end-of-turn id is recorded as
    /// the stop; the caller finishes the slot. A pad run is the generator's own count (`checkStop`).
    pub fn rowStop(self: *Generator, token: u32) bool {
        if (!isEosId(token, self.eos_token_ids)) return false;
        self.stop_token = token;
        return true;
    }

    /// Check all stop conditions. Returns true if generation should stop.
    pub fn checkStop(self: *Generator) !bool {
        if (self.checkBudgetStop()) return true;
        if (tokenStops(self.next_token_id, self.eos_token_ids, &self.consecutive_pad)) {
            self.endTurnOn(self.next_token_id);
            return true;
        }
        return false;
    }

    /// Starts the forward of `token_id` while the host samples on.
    fn startAsyncForward(self: *Generator, token_id: u32) void {
        const tok_i32: i32 = @intCast(token_id);
        const tok_shape = [_]c_int{ 1, 1 };
        const tok_input = idsArray(self.xfm, @ptrCast(&tok_i32), &tok_shape) catch return;
        defer _ = mlx.mlx_array_free(tok_input);

        const logits = self.xfm.forwardWith(&self.ctx, tok_input) catch return;
        const arr = [_]mlx.mlx_array{logits};
        const host = mlx.engine.enter(self.xfm.outStream());
        const vec = mlx.mlx_vector_array_new_data(&arr, 1);
        _ = mlx.mlx_async_eval(vec);
        _ = mlx.mlx_vector_array_free(vec);
        host.end();

        self.pending = .{ .logits = logits };
    }
};

/// `step`'s token, lazy: on a load that plans its samples, one execution of the root its mix names (D24).
fn sampleRun(xfm: *Trunk, step: sampler.Step) !mlx.mlx_array {
    const run = try arch_cooler.beginSample(xfm, step.mix());
    const lazy = sampler.sampleStep(std.heap.page_allocator, step, xfm.outStream()) catch |e| {
        run.fail();
        return e;
    };
    return run.token(lazy);
}

/// Prefill's first token: a forced call's when it owns token 0, else a draw (`firstTokenSample`).
pub fn firstSample(xfm: *Trunk, logits: mlx.mlx_array, sampling: sampler.SamplingParams) !mlx.mlx_array {
    if (sampler.firstForced(sampling)) |id| return try forcedToken(xfm, id);
    return sampleRun(xfm, sampler.firstStep(xfm, logits, sampling));
}

/// First-token sampling outside Cooler sample plans (used by standalone tests).
pub fn firstTokenSample(xfm: *Trunk, logits: mlx.mlx_array, sampling: sampler.SamplingParams, s: mlx.mlx_stream) !mlx.mlx_array {
    if (sampler.firstForced(sampling)) |id| return try forcedToken(xfm, id);
    return sampler.sampleStep(std.heap.page_allocator, sampler.firstStep(xfm, logits, sampling), s);
}

/// Build forward pass from a lazy sampled token array.
/// Reshapes [1] -> [1, 1] and calls transformer forward. All lazy (no eval).
pub fn lazyForward(xfm: *Trunk, ctx: *ForwardCtx, lazy_token: mlx.mlx_array, lazy_logits: bool) !mlx.mlx_array {
    const tok_shape = [_]c_int{ 1, 1 };
    var reshaped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(reshaped);
    try mlx.check(mlx.mlx_reshape(&reshaped, lazy_token, &tok_shape, 2, xfm.outStream()));
    // The graph is built while the previous step still runs on the GPU; an
    // arch with a host-side token lookup (qwen4 n-gram PLE) fills its leaf
    // afterwards, so the one sync on the token comes AFTER the build.
    ctx.lazy_ids = true;
    ctx.lazy_logits = lazy_logits;
    defer {
        ctx.lazy_ids = false;
        ctx.lazy_logits = false;
    }
    const logits = xfm.forwardWith(ctx, reshaped) catch |e| {
        arch_state.discardDeferred(xfm, ctx);
        return e;
    };
    arch_state.flushDeferred(xfm, ctx) catch |e| {
        arch_state.discardDeferred(xfm, ctx);
        _ = mlx.mlx_array_free(logits);
        return e;
    };
    return logits;
}

pub fn sameMaskHandle(a: ?mlx.mlx_array, b: ?mlx.mlx_array) bool {
    if (a == null and b == null) return true;
    if (a == null or b == null) return false;
    return a.?.ctx == b.?.ctx;
}

/// The root of an engine request's draw keys: its seed, else one number from the OS, taken once.
pub fn drawRoot(io: std.Io, seed: ?u64) !u64 {
    if (seed) |v| return v;
    var bytes: [8]u8 = undefined;
    try io.randomSecure(&bytes);
    return std.mem.readInt(u64, &bytes, .little);
}

/// The engine's GPU time since the last request's line, as Metal timed its command buffers (`took`: busy and
/// idle-between-passes ns): every row's work in that window, so one request's own only when it ran alone. Null when
/// the window ran none.
fn gpuShareLine(buf: []u8, took: [2]u64) ?[]const u8 {
    if (took[0] + took[1] == 0) return null;
    return std.fmt.bufPrint(buf, "GPU busy {d} ms, idle between passes {d} ms ({d}% busy) since the last request's line", .{ took[0] / std.time.ns_per_ms, took[1] / std.time.ns_per_ms, took[0] * 100 / (took[0] + took[1]) }) catch null;
}

/// Returns the buffers a request's forwards freed into MLX's pool. A model that forwards on the engine parks none
/// there: its own pool is held to a cap each forward installs (`engine.budget`).
/// `SUSHI_MLX_CALLS_TRACE`: every entry point of mlx-c this process has called, with its count.
/// What the engine of our own has done since the load, where a model runs on it: every request's line, whatever its
/// speculative mode.
fn logEngineStats(req: u64) void {
    if (mlx.engine.enabled) {
        const e = mlx.engine.stats();
        var gpu_buf: [128]u8 = undefined;
        if (gpuShareLine(&gpu_buf, mlx.engine.gpuTimeTaken())) |line| log.info("  [engine] {s} req={d}\n", .{ line, req });
        log.debug("  [engine] since load: {d} dispatches, {d} command buffers, {d} waits, {d} imports, {d} kernel keys built, {d} lends ({d} of a weight the engine wraps), {d} ops on MLX, {d} calls refused; slice updates {d} in place, {d} copied; pool {d} MB, {d} free, {d} asked by tensors in use, {d} buffers released for the budget; {d} kernels compiled after the load; GPU busy {d} ms, idle between passes {d} ms; pauses under 20 us / 100 us / 1 ms / longer: {d} ({d} ms) / {d} ({d} ms) / {d} ({d} ms) / {d} ({d} ms); before other / forward / draft / verify / round end: {d} / {d} / {d} / {d} / {d} ms; {d} MLX calls\n", .{ e.dispatches, e.submits, e.waits, e.imports, mlx.engine.kernelKeyBuilds(), e.lends, e.mapped_lends, mlx.engine.mlx_ops, mlx.engine.refusals, e.updates_in_place, e.updates_copied, e.pool_bytes >> 20, e.pool_free >> 20, e.pool_asked >> 20, e.pool_evictions, mlx.engine.latePipelines(), e.gpu_busy_ns / std.time.ns_per_ms, e.gpu_gap_ns / std.time.ns_per_ms, e.gpu_gap_count[0], e.gpu_gap_sum[0] / std.time.ns_per_ms, e.gpu_gap_count[1], e.gpu_gap_sum[1] / std.time.ns_per_ms, e.gpu_gap_count[2], e.gpu_gap_sum[2] / std.time.ns_per_ms, e.gpu_gap_count[3], e.gpu_gap_sum[3] / std.time.ns_per_ms, e.gpu_gap_phase[0] / std.time.ns_per_ms, e.gpu_gap_phase[1] / std.time.ns_per_ms, e.gpu_gap_phase[2] / std.time.ns_per_ms, e.gpu_gap_phase[3] / std.time.ns_per_ms, e.gpu_gap_phase[4] / std.time.ns_per_ms, mlx.engine.mlxCalls() });
        mlx.engine.logKernelProfile(1);
        mlx.engine.logPoolPeakTrace();
    }
    logMlxCalls();
}

pub fn logMlxCalls() void {
    if (!mlx.callNamesTraced()) return;
    var names: std.ArrayList(mlx.NameCount) = .empty;
    defer names.deinit(std.heap.c_allocator);
    mlx.callsByName(&names, std.heap.c_allocator) catch return;
    log.debug("  [mlx-calls] {d} since the process began\n", .{mlx.calls.load(.monotonic)});
    for (names.items) |n| log.debug("  [mlx-calls] {s} {d}\n", .{ n.name, n.count });
}

/// Between prefill chunks and before decode: the free buffers no pass still binds go back, on either side.
pub fn clearPool(xfm: *const Trunk) void {
    if (mlx.engine.isStream(xfm.outStream())) mlx.engine.trim() else _ = mlx.mlx_clear_cache();
}

/// Token ids as the `[1, n]` int32 array a forward takes, made on the side its output is on (`Trunk.outStream`): the
/// engine's own array for a model that forwards there, with no array of MLX's to take in; on a load whose arch holds its
/// forward input (`arch_cooler.forwardIds`), that block's.
pub fn idsArray(xfm: *Trunk, ids: [*]const i32, shape: *const [2]c_int) !mlx.mlx_array {
    if (try arch_cooler.forwardIds(xfm, ids[0..@intCast(shape[1])])) |a| return a;
    const host = mlx.engine.enter(xfm.outStream());
    defer host.end();
    return mlx.newData(ids, shape, .int32);
}

/// A forced call's token, as the in-flight token the next draw reads (`Generator.ThinkAfter.pending`).
pub fn forcedToken(xfm: *Trunk, id: u32) !mlx.mlx_array {
    return (try arch_cooler.forcedToken(xfm, id)) orelse tokenArray(id);
}

/// A committed token as the `[1]` int32 array a sample would be.
pub fn tokenArray(id: u32) mlx.HostArrayRefused!mlx.mlx_array {
    const v: i32 = @intCast(id);
    return mlx.newData(&v, &.{1}, .int32);
}

/// Token-only stop conditions of `checkStop`; `consecutive_pad` is carried state reset by any real token.
pub fn tokenStops(next_token_id: u32, eos_token_ids: []const u32, consecutive_pad: *u32) bool {
    if (isEosId(next_token_id, eos_token_ids)) return true;
    if (next_token_id != 0) {
        consecutive_pad.* = 0;
        return false;
    }
    consecutive_pad.* += 1;
    return consecutive_pad.* >= 3;
}

// ── Tests ──

const testing = std.testing;

test "GenerationResult fields" {
    // Just verifying the struct shape compiles correctly with all fields
    const result = GenerationResult{
        .text = @constCast("hello"),
        .token_ids = @constCast(&[_]u32{ 1, 2, 3 }),
        .prompt_tokens = 10,
        .completion_tokens = 3,
        .finish_reason = "stop",
        .prefill_tps = 100.0,
        .decode_tps = 35.0,
    };
    try testing.expectEqual(@as(u32, 10), result.prompt_tokens);
    try testing.expectEqual(@as(u32, 3), result.completion_tokens);
    try testing.expectEqualStrings("stop", result.finish_reason);
}

test "tokensPerSec basic and zero-time" {
    // 100 tokens in 1 second = 100 tok/s.
    try testing.expectApproxEqAbs(@as(f64, 100.0), tokensPerSec(100, std.time.ns_per_s), 1e-6);
    // 50 tokens in 0.5s = 100 tok/s.
    try testing.expectApproxEqAbs(@as(f64, 100.0), tokensPerSec(50, std.time.ns_per_s / 2), 1e-6);
    // Zero elapsed → 0, never inf/NaN.
    try testing.expectEqual(@as(f64, 0.0), tokensPerSec(100, 0));
}

test "prefillTokensPerSec divides by uncached tokens" {
    // Cold prefill: 754 tokens, none cached, 2s → 377 tok/s.
    try testing.expectApproxEqAbs(
        @as(f64, 377.0),
        prefillTokensPerSec(754, 0, 2 * std.time.ns_per_s),
        1e-6,
    );
    // Warm prefill: 754-token prompt, 700 cached, only 54 ran. A fast 54-token
    // suffix in 0.1s is 540 tok/s — NOT 7540 (the inflated full-prompt rate).
    try testing.expectApproxEqAbs(
        @as(f64, 540.0),
        prefillTokensPerSec(754, 700, std.time.ns_per_s / 10),
        1e-6,
    );
    // Full cache hit: 0 uncached → 0 tok/s (no compute happened).
    try testing.expectEqual(@as(f64, 0.0), prefillTokensPerSec(754, 754, std.time.ns_per_s));
    // Defensive: cached > prompt (shouldn't happen) clamps to 0, no underflow.
    try testing.expectEqual(@as(f64, 0.0), prefillTokensPerSec(10, 20, std.time.ns_per_s));
}

test "InitOptions.lookup_prompt overrides prompt_ids_owned source" {
    // When the server's cache-reuse path forwards only a trailing-tail
    // prompt slice but supplies the full original prompt via
    // `InitOptions.lookup_prompt`, the lookup buffer must be cloned from
    // the full slice — not the truncated tail.
    const tail = [_]u32{99};
    const full = [_]u32{ 10, 20, 30, 99 };
    const src = Generator.pickLookupPromptSource(&tail, &full);
    try testing.expectEqual(@as(usize, 4), src.len);
    try testing.expectEqualSlices(u32, &full, src);
}

test "InitOptions.lookup_prompt = null preserves existing behavior" {
    // Back-compat path: when callers don't set `lookup_prompt`, the source
    // is the unmodified `prompt_ids` slice — same buffer the Generator
    // received pre-fix.
    const prompt = [_]u32{ 1, 2, 3, 4, 5 };
    const src = Generator.pickLookupPromptSource(&prompt, null);
    try testing.expectEqual(prompt.len, src.len);
    try testing.expectEqualSlices(u32, &prompt, src);
    try testing.expectEqual(@as([*]const u32, prompt[0..].ptr), src.ptr);
}

test "Tokenizer.definedVocabSize: highest defined id + 1, 0 when nothing is defined" {
    const allocator = testing.allocator;
    var tok = Tokenizer.initEmpty(allocator);
    defer tok.deinit();
    try testing.expectEqual(@as(usize, 0), tok.definedVocabSize());
    // Added specials sit ABOVE the base vocab and are not contiguous with it,
    // so the answer is the maximum key, never the entry count.
    try tok.id_to_token.put(0, "a");
    try tok.id_to_token.put(1, "b");
    try tok.id_to_token.put(11, "<|special|>");
    try testing.expectEqual(@as(usize, 12), tok.definedVocabSize());
}

test "a warm prefill grows its restored layers to the reservation before the first chunk writes" {
    try test_note.needArchs(&.{ "qwen4", "mimo2" });
    // seq <= C < R: left to the decode, the first step past C grows every layer inside one forward.
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    const KVC = trunk.KVCache;
    const seq: u64 = 40_000;
    const matched: c_int = 36_000;
    const capacity: usize = 40_960;
    const qwen4 = model_mod.ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 1_048_576 };
    const mimo = model_mod.ModelConfig{ .model_type = "mimo_v2", .has_sliding_window = true, .sliding_window = 128, .head_dim = 192, .max_position_embeddings = 1_048_576 };
    var rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_zeros(&rows, &[_]c_int{ 1, 2, matched, 64 }, 4, .bfloat16, s));
    var tail = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tail);
    try mlx.check(mlx.mlx_zeros(&tail, &[_]c_int{ 1, 2, @intCast(seq - @as(u64, @intCast(matched))), 64 }, 4, .bfloat16, s));
    var one = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(one);
    try mlx.check(mlx.mlx_zeros(&one, &[_]c_int{ 1, 2, 1, 64 }, 4, .bfloat16, s));
    for ([_]*const model_mod.ModelConfig{ &qwen4, &mimo }) |cfg| {
        const ring: u32 = if (cfg.swaRingTokens() > 0) cfg.sliding_window else 0;
        for ([_]trunk.KVQuantConfig{ .dense, .affine(8), .affine(6) }) |kvq| {
            for ([_]bool{ true, false }) |donate| {
                // The previous turn's cache: it reserved C and holds the matched rows. Layer 1 rings on MiMo.
                var donor = try KVC.initWithConfig(t.allocator, 2, kvq);
                defer donor.deinit();
                donor.setSwaRing(ring);
                donor.reserve(capacity);
                donor.bound(capacity);
                for (0..2) |li| {
                    var v = try donor.update(@intCast(li), rows, rows, s, if (li == 1) ring else 0);
                    v.deinit();
                }
                var snap = try donor.snapshotRetained(s);
                defer snap.deinit();
                var warm = try KVC.initWithConfig(t.allocator, 2, kvq);
                defer warm.deinit();
                warm.setSwaRing(ring);
                try warm.restore(&snap);
                if (donate) {
                    snap.releaseHandles();
                    warm.adoptRestored();
                }
                const ring_cap = mlx.getShape(warm.entries[1].keys.array)[2];

                const reserved = try reserveRequestCapacity(&warm, cfg, seq, 32_000, 2048, 0, s);
                try t.expect(seq <= capacity and capacity < reserved);
                try t.expectEqual(@as(c_int, capacity), mlx.getShape(donor.entries[0].keys.array)[2]);
                try t.expect(mlx.getShape(warm.entries[0].keys.array)[2] >= reserved);
                try t.expect(mlx.getShape(warm.entries[0].values.array)[2] >= reserved);
                try t.expectEqual(@as(usize, @intCast(matched)), warm.entries[0].offset);
                if (ring > 0) try t.expectEqual(ring_cap, mlx.getShape(warm.entries[1].keys.array)[2]);

                // The prefill's rows and the first decode step write in place: nothing grows.
                const grows = KVC.kv_cap_buf_grows;
                var pv = try warm.update(0, tail, tail, s, 0);
                pv.deinit();
                var dv = try warm.update(0, one, one, s, 0);
                dv.deinit();
                try t.expectEqual(grows, KVC.kv_cap_buf_grows);
            }
        }
    }
}

test "a block decoder's entry token stops the round before it drafts" {
    // Bar: an EOS or third pad as the round's entry token ends the request before any draft.
    const eos = [_]u32{ 151645, 151643 };
    var pad: u32 = 0;
    try testing.expect(tokenStops(151645, &eos, &pad));
    try testing.expect(tokenStops(151643, &eos, &pad));
    try testing.expect(!tokenStops(17, &eos, &pad));

    // A pad run stops on the third; any real token resets it.
    pad = 0;
    try testing.expect(!tokenStops(0, &eos, &pad));
    try testing.expect(!tokenStops(0, &eos, &pad));
    try testing.expect(tokenStops(0, &eos, &pad));
    pad = 0;
    try testing.expect(!tokenStops(0, &eos, &pad));
    try testing.expect(!tokenStops(9, &eos, &pad));
    try testing.expectEqual(@as(u32, 0), pad);
}

test "gpuShareLine: the GPU time since the last request's line reads as busy, idle and a share, and names that window; a window that ran none says nothing" {
    var buf: [128]u8 = undefined;
    try std.testing.expectEqualStrings("GPU busy 19000 ms, idle between passes 1000 ms (95% busy) since the last request's line", gpuShareLine(&buf, .{ 19_000_000_000, 1_000_000_000 }).?);
    try std.testing.expectEqualStrings("GPU busy 0 ms, idle between passes 2 ms (0% busy) since the last request's line", gpuShareLine(&buf, .{ 0, 2_000_000 }).?);
    try std.testing.expect(gpuShareLine(&buf, .{ 0, 0 }) == null);
}

test "specTotals: the prompt-lookup rounds of an MTP request count beside its head rounds" {
    if (comptime !@import("arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    var g: Generator = undefined;
    g.drafter_on = false;
    g.dflash = null;
    g.mtp = MtpHeadRef.of("qwen4", undefined);
    g.mtp_depth = 3;
    g.mtp_attempted = 0;
    g.mtp_drafted_tokens = 0;
    g.mtp_accepted_tokens = 0;
    g.mtp_planner_plain_ticks = 0;
    g.mtp_lookup = .{ .rounds = 2, .drafted = 16, .accepted = 11 };
    try testing.expectEqual(Generator.SpecMode.mtp, g.specMode());
    try testing.expectEqual(spec_stats.Totals{ .rounds = 2, .drafted = 16, .accepted = 11 }, g.specTotals());
    g.mtp_attempted = 5;
    g.mtp_drafted_tokens = 12;
    g.mtp_accepted_tokens = 7;
    g.mtp_planner_plain_ticks = 4;
    try testing.expectEqual(spec_stats.Totals{ .rounds = 7, .drafted = 28, .accepted = 18, .plain = 4 }, g.specTotals());
}

test "specTotals: a DFlash2 request reports the ticks it ran without a draft as plain rounds" {
    var g: Generator = undefined;
    var model: DflashModel = undefined;
    g.drafter_on = false;
    g.mtp = null;
    g.dflash = &model;
    g.native_dflash = .{
        .enabled = true,
        .round = .{ .drafted = 24 },
        .plain = .{ .ticks = 3 },
    };
    g.dflash_state = .{ .attempted = 6, .accepted_tokens = 9 };
    try testing.expectEqual(Generator.SpecMode.dflash, g.specMode());
    try testing.expectEqual(spec_stats.Totals{ .rounds = 6, .drafted = 24, .accepted = 9, .plain = 3 }, g.specTotals());
}

test "specTotals: a grouped block-drafter request reports its grouped plain rounds beside the solo ones" {
    var xfm = @import("test_support.zig").testTrunk("deepseek_v41");
    const kind = @import("arch/drafter.zig").Drafter.roundKindOf(&xfm) orelse return error.SkipZigTest;
    if (kind != .dspark) return error.SkipZigTest;
    var g: Generator = undefined;
    g.xfm = &xfm;
    g.drafter_on = true;
    g.mtp = null;
    g.dflash = null;
    g.drafter_stats = .{ .rounds = 10, .drafted = 20, .accepted = 15, .plain = 2, .group_plain = 5 };
    try testing.expectEqual(Generator.SpecMode.dspark, g.specMode());
    try testing.expectEqual(spec_stats.Totals{ .rounds = 10, .drafted = 20, .accepted = 15, .plain = 7 }, g.specTotals());
}

test "partialAcceptCacheStep: an attention-first trunk advances cache.step to the accepted length; a linear-layer-0 trunk keeps the pre-verify counter" {
    var cache: trunk.KVCache = undefined;
    var off: usize = 0;
    var g: Generator = undefined;
    g.ctx = .{ .cache = &cache, .moe_seq_offset = &off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    try testing.expectEqual(@as(usize, 7), g.partialAcceptCacheStep(3, 7));
    var entries: [1]trunk.SSMCacheEntry = undefined;
    g.ctx = .{ .cache = &cache, .moe_seq_offset = &off, .ssm_entries = &entries, .capture_hidden = null, .vision_embeddings = null };
    try testing.expectEqual(@as(usize, 3), g.partialAcceptCacheStep(3, 7));
}

test "drafterSpecMetrics: folds group_plain honestly without double-counting solo plain and guards rounds == 0" {
    const solo = Generator.drafterSpecMetrics(.{
        .rounds = 10,
        .plain = 2,
        .drafted = 20,
        .accepted = 15,
        .draft_ns = 100_000_000,
        .verify_ns = 400_000_000,
    });
    try testing.expectEqual(@as(u64, 2), solo.total_plain);
    try testing.expectEqual(@as(u64, 25), solo.total_tokens);
    try testing.expectEqual(@as(u64, 500_000_000), solo.total_ns);
    try testing.expectApproxEqAbs(@as(f64, 50.0), solo.tok_s, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 1.5), solo.per_round, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 75.0), solo.per_draft_pct, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 10.0), solo.draft_ms, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 40.0), solo.verify_ms, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 50.0), solo.round_ms, 1e-9);

    const mixed = Generator.drafterSpecMetrics(.{
        .rounds = 10,
        .plain = 2,
        .drafted = 20,
        .accepted = 15,
        .draft_ns = 100_000_000,
        .verify_ns = 400_000_000,
        .group_plain = 5,
        .group_plain_ns = 250_000_000,
    });
    try testing.expectEqual(@as(u64, 7), mixed.total_plain);
    try testing.expectEqual(@as(u64, 30), mixed.total_tokens);
    try testing.expectEqual(@as(u64, 750_000_000), mixed.total_ns);
    try testing.expectApproxEqAbs(@as(f64, 40.0), mixed.tok_s, 1e-9);

    const group_only = Generator.drafterSpecMetrics(.{
        .group_plain = 4,
        .group_plain_ns = 200_000_000,
    });
    try testing.expectEqual(@as(u64, 4), group_only.total_plain);
    try testing.expectEqual(@as(u64, 4), group_only.total_tokens);
    try testing.expectApproxEqAbs(@as(f64, 0.0), group_only.per_round, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 0.0), group_only.draft_ms, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 0.0), group_only.verify_ms, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 0.0), group_only.round_ms, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 0.0), group_only.mask_ms, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 20.0), group_only.tok_s, 1e-9);

    if (comptime @import("arch/drafter.zig").Drafter.has("dspark")) {
        var xfm = @import("test_support.zig").testTrunk("deepseek_v41");
        var g: Generator = undefined;
        g.xfm = &xfm;
        g.drafter_on = true;
        g.mtp = null;
        g.dflash = null;
        g.drafter_stats = .{ .group_plain = 4, .group_plain_ns = 200_000_000 };
        try testing.expectEqual(Generator.SpecMode.dspark, g.specMode());
        g.drafter_stats = .{};
        try testing.expectEqual(Generator.SpecMode.none, g.specMode());
    }
}

pub fn computeTokenLogprob(
    allocator: std.mem.Allocator,
    logits: mlx.mlx_array,
    s: mlx.mlx_stream,
    chosen_id: u32,
    top_n: u32,
    defined_vocab: usize,
) !TokenLogprob {
    const host = mlx.engine.enter(s);
    defer host.end();

    const shape = mlx.getShape(logits);
    if (shape.len == 0) return error.InvalidLogitsShape;
    const vocab_i = shape[shape.len - 1];
    if (vocab_i <= 0) return error.InvalidLogitsShape;
    const vocab: usize = @intCast(vocab_i);

    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    if (shape.len == 1) {
        try mlx.check(mlx.mlx_reshape(&row, logits, &[_]c_int{vocab_i}, 1, s));
    } else if (shape.len == 2) {
        if (shape[0] == 1) {
            try mlx.check(mlx.mlx_reshape(&row, logits, &[_]c_int{vocab_i}, 1, s));
        } else {
            var sliced = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sliced);
            try mlx.check(mlx.mlx_slice(&sliced, logits, &[_]c_int{ shape[0] - 1, 0 }, 2, &[_]c_int{ shape[0], vocab_i }, 2, &[_]c_int{ 1, 1 }, 2, s));
            try mlx.check(mlx.mlx_reshape(&row, sliced, &[_]c_int{vocab_i}, 1, s));
        }
    } else if (shape.len == 3) {
        if (shape[0] == 1 and shape[1] == 1) {
            try mlx.check(mlx.mlx_reshape(&row, logits, &[_]c_int{vocab_i}, 1, s));
        } else {
            var sliced = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sliced);
            try mlx.check(mlx.mlx_slice(&sliced, logits, &[_]c_int{ shape[0] - 1, shape[1] - 1, 0 }, 3, &[_]c_int{ shape[0], shape[1], vocab_i }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_reshape(&row, sliced, &[_]c_int{vocab_i}, 1, s));
        }
    } else return error.InvalidLogitsShape;

    var row_f32: mlx.mlx_array = .{ .ctx = null };
    defer if (row_f32.ctx != null) {
        _ = mlx.mlx_array_free(row_f32);
    };
    const src_f32: mlx.mlx_array = if (mlx.mlx_array_dtype(row) != .float32) blk: {
        row_f32 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&row_f32, row, .float32, s));
        break :blk row_f32;
    } else row;

    var contiguous = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contiguous);
    try mlx.check(mlx.mlx_contiguous(&contiguous, src_f32, false, s));
    try mlx.check(mlx.mlx_array_eval(contiguous));
    const ptr = mlx.mlx_array_data_float32(contiguous) orelse return error.LogitsUnreadable;
    return computeTokenLogprobFromSlice(allocator, ptr[0..vocab], chosen_id, top_n, defined_vocab);
}

/// The largest finite value of a logits row, 8 lanes at a time; a row with no finite value reports 0.
/// `@max` is order-independent and f32->f64 is exact, so the result equals the scalar `v > max` scan.
fn rowMaxFinite(row: []const f32) f64 {
    const F = @Vector(8, f32);
    const B = @Vector(8, u1);
    const inf: F = @splat(std.math.inf(f32));
    var acc: F = @splat(-std.math.inf(f32));
    var i: usize = 0;
    while (i + 8 <= row.len) : (i += 8) {
        const v: F = row[i..][0..8].*;
        // `v > acc` is already false for a NaN lane; the abs test drops ±inf.
        const gt: B = @bitCast(v > acc);
        const finite: B = @bitCast(@abs(v) != inf);
        acc = @select(f32, @as(@Vector(8, bool), @bitCast(gt & finite)), v, acc);
    }
    var m: f32 = -std.math.inf(f32);
    inline for (0..8) |l| m = @max(m, acc[l]);
    while (i < row.len) : (i += 1) {
        const v = row[i];
        if (!std.math.isFinite(v)) continue;
        if (v > m) m = v;
    }
    return if (std.math.isFinite(m)) @floatCast(m) else 0.0;
}

pub fn computeTokenLogprobFromSlice(
    allocator: std.mem.Allocator,
    raw_logits: []const f32,
    chosen_id: u32,
    top_n: u32,
    defined_vocab: usize,
) !TokenLogprob {
    const valid_vocab: usize = if (defined_vocab > 0) @min(raw_logits.len, defined_vocab) else raw_logits.len;
    const max_val: f64 = rowMaxFinite(raw_logits[0..valid_vocab]);

    var sum_exp: f64 = 0.0;
    for (raw_logits[0..valid_vocab]) |x| {
        const v: f64 = @floatCast(x);
        if (std.math.isFinite(v)) sum_exp += @exp(v - max_val);
    }
    const log_z: f64 = max_val + @log(@max(sum_exp, 1e-300));

    const chosen_lp: f64 = if (chosen_id < raw_logits.len) blk: {
        const v: f64 = @floatCast(raw_logits[chosen_id]);
        if (!std.math.isFinite(v)) break :blk -1e9;
        const lp = v - log_z;
        break :blk if (lp == 0.0) 0.0 else lp;
    } else -1e9;

    const k: usize = @min(@as(usize, top_n), valid_vocab);
    const top = try allocator.alloc(LogprobEntry, k);
    errdefer allocator.free(top);
    if (k == 0) {
        return .{ .token_id = chosen_id, .logprob = chosen_lp, .top = top };
    }

    const Cand = struct { val: f64, id: u32 };
    const isBetter = struct {
        fn f(a: Cand, b: Cand) bool {
            if (a.val != b.val) return a.val > b.val;
            return a.id < b.id;
        }
    }.f;
    const heap = try allocator.alloc(Cand, k);
    defer allocator.free(heap);

    // Offer one candidate to the k-element min-heap, sifting down only when it beats the root.
    const offerTopK = struct {
        fn f(logits: []const f32, idx: usize, kk: usize, hp: []Cand) void {
            const v_raw: f64 = @floatCast(logits[idx]);
            const cand = Cand{ .val = if (std.math.isFinite(v_raw)) v_raw else -std.math.inf(f64), .id = @intCast(idx) };
            if (!isBetter(cand, hp[0])) return;
            hp[0] = cand;
            var cur: usize = 0;
            while (true) {
                const left = cur * 2 + 1;
                if (left >= kk) break;
                const right = left + 1;
                const worst_child = if (right < kk and isBetter(hp[left], hp[right])) right else left;
                if (isBetter(hp[cur], hp[worst_child])) {
                    const tmp = hp[cur];
                    hp[cur] = hp[worst_child];
                    hp[worst_child] = tmp;
                    cur = worst_child;
                } else break;
            }
        }
    }.f;

    var filled: usize = 0;
    var idx: usize = 0;
    // Fill phase: the first k elements, scalar and identical.
    while (idx < valid_vocab and filled < k) : (idx += 1) {
        const v_raw: f64 = @floatCast(raw_logits[idx]);
        const v: f64 = if (std.math.isFinite(v_raw)) v_raw else -std.math.inf(f64);
        heap[filled] = .{ .val = v, .id = @intCast(idx) };
        // Sift up to keep min-heap (root is worst of top-k).
        var cur = filled;
        while (cur > 0) {
            const parent = (cur - 1) / 2;
            if (isBetter(heap[parent], heap[cur])) {
                const tmp = heap[parent];
                heap[parent] = heap[cur];
                heap[cur] = tmp;
                cur = parent;
            } else break;
        }
        filled += 1;
    }
    // Scan phase: a block whose every lane is below the heap root skips the k-way sift entirely.
    // `v >= root` in f32 is exact — the root value came from an f32.
    const F = @Vector(8, f32);
    const B = @Vector(8, u1);
    while (idx + 8 <= valid_vocab) : (idx += 8) {
        const thr: f32 = @floatCast(heap[0].val);
        const v: F = raw_logits[idx..][0..8].*;
        // A NaN lane scores -inf, which still beats an all -inf root on id: keep it then.
        const ge: B = @bitCast(v >= @as(F, @splat(thr)));
        const nan: B = @bitCast(v != v);
        const keep_nan: B = @splat(@intFromBool(thr == -std.math.inf(f32)));
        const hit: @Vector(8, bool) = @bitCast(ge | (nan & keep_nan));
        if (!@reduce(.Or, hit)) continue;
        inline for (0..8) |l| {
            if (hit[l]) offerTopK(raw_logits, idx + l, k, heap);
        }
    }
    while (idx < valid_vocab) : (idx += 1) offerTopK(raw_logits, idx, k, heap);

    std.mem.sort(Cand, heap, {}, struct {
        fn lessThan(_: void, a: Cand, b: Cand) bool {
            return isBetter(a, b);
        }
    }.lessThan);

    for (heap, top) |c, *dst| {
        const lp = if (std.math.isFinite(c.val)) blk: {
            const raw = c.val - log_z;
            break :blk if (raw == 0.0) 0.0 else raw;
        } else -1e9;
        dst.* = .{ .token_id = c.id, .logprob = lp };
    }

    return .{
        .token_id = chosen_id,
        .logprob = chosen_lp,
        .top = top,
    };
}

test "computeTokenLogprobFromSlice: exact f64 log_softmax, descending order, and defined_vocab clamp" {
    const logits = [_]f32{ 1.0, 3.0, 2.0, 100.0 }; // id 3 is past defined_vocab=3
    const res = try computeTokenLogprobFromSlice(testing.allocator, &logits, 1, 2, 3);
    defer res.deinit(testing.allocator);

    // Exact log_softmax([1, 3, 2]) over indices 0..3
    const z = @log(@exp(@as(f64, 1.0) - 3.0) + 1.0 + @exp(@as(f64, 2.0) - 3.0)) + 3.0;
    try testing.expectApproxEqAbs(3.0 - z, res.logprob, 1e-12);
    try testing.expectEqual(@as(usize, 2), res.top.len);
    try testing.expectEqual(@as(u32, 1), res.top[0].token_id);
    try testing.expectEqual(@as(u32, 2), res.top[1].token_id);
    try testing.expectApproxEqAbs(3.0 - z, res.top[0].logprob, 1e-12);
    try testing.expectApproxEqAbs(2.0 - z, res.top[1].logprob, 1e-12);
}

// The pre-vector top-k: every element pushed through the k-element min-heap, no block prefilter.
fn topKReference(allocator: std.mem.Allocator, raw_logits: []const f32, top_n: u32, defined_vocab: usize) ![]u32 {
    const valid_vocab: usize = if (defined_vocab > 0) @min(raw_logits.len, defined_vocab) else raw_logits.len;
    const k: usize = @min(@as(usize, top_n), valid_vocab);
    const out = try allocator.alloc(u32, k);
    if (k == 0) return out;
    const Cand = struct { val: f64, id: u32 };
    const isBetter = struct {
        fn f(a: Cand, b: Cand) bool {
            if (a.val != b.val) return a.val > b.val;
            return a.id < b.id;
        }
    }.f;
    const heap = try allocator.alloc(Cand, k);
    defer allocator.free(heap);
    var filled: usize = 0;
    for (raw_logits[0..valid_vocab], 0..) |x, idx| {
        const v_raw: f64 = @floatCast(x);
        const cand = Cand{ .val = if (std.math.isFinite(v_raw)) v_raw else -std.math.inf(f64), .id = @intCast(idx) };
        if (filled < k) {
            heap[filled] = cand;
            var cur = filled;
            while (cur > 0) {
                const parent = (cur - 1) / 2;
                if (isBetter(heap[parent], heap[cur])) {
                    const tmp = heap[parent];
                    heap[parent] = heap[cur];
                    heap[cur] = tmp;
                    cur = parent;
                } else break;
            }
            filled += 1;
        } else if (isBetter(cand, heap[0])) {
            heap[0] = cand;
            var cur: usize = 0;
            while (true) {
                const left = cur * 2 + 1;
                if (left >= k) break;
                const right = left + 1;
                const worst_child = if (right < k and isBetter(heap[left], heap[right])) right else left;
                if (isBetter(heap[cur], heap[worst_child])) {
                    const tmp = heap[cur];
                    heap[cur] = heap[worst_child];
                    heap[worst_child] = tmp;
                    cur = worst_child;
                } else break;
            }
        }
    }
    std.mem.sort(Cand, heap, {}, struct {
        fn lessThan(_: void, a: Cand, b: Cand) bool {
            return isBetter(a, b);
        }
    }.lessThan);
    for (heap, out) |c, *dst| dst.* = c.id;
    return out;
}

test "computeTokenLogprobFromSlice: the 8-lane prefilter picks the same top-k as the unfiltered heap" {
    const t = std.testing;
    const a = t.allocator;
    const lens = [_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127 };
    var prng = std.Random.DefaultPrng.init(0x70b1_2e44);
    const rnd = prng.random();
    for (lens) |n| {
        const logits = try a.alloc(f32, n);
        defer a.free(logits);
        for (0..7) |kind| {
            switch (kind) {
                0 => for (logits) |*x| {
                    x.* = rnd.floatNorm(f32) * 2.5;
                },
                1 => for (logits) |*x| {
                    x.* = @floatFromInt(rnd.intRangeAtMost(i32, -3, 3));
                },
                2 => @memset(logits, 0),
                3 => @memset(logits, 1.25),
                4 => {
                    for (logits) |*x| x.* = -1.0;
                    if (n > 0) logits[n - 1] = 7.5;
                },
                5 => {
                    for (logits) |*x| x.* = rnd.floatNorm(f32);
                    if (n > 0) logits[0] = std.math.nan(f32);
                    if (n > 1) logits[1] = std.math.inf(f32);
                    if (n > 2) logits[2] = -std.math.inf(f32);
                    if (n > 3) logits[3] = -0.0;
                },
                else => for (logits) |*x| {
                    x.* = rnd.floatNorm(f32) * 0.001;
                },
            }
            for ([_]u32{ 0, 1, 2, 3, 8, 9, 16, 33 }) |top_n| {
                for ([_]usize{ 0, 1, n / 2, n }) |defined| {
                    const want = try topKReference(a, logits, top_n, defined);
                    defer a.free(want);
                    const res = try computeTokenLogprobFromSlice(a, logits, 0, top_n, defined);
                    defer res.deinit(a);
                    try t.expectEqual(want.len, res.top.len);
                    for (want, res.top) |w, e| try t.expectEqual(w, e.token_id);
                }
            }
        }
    }
}

test "rowMaxFinite: the 8-lane scan matches the scalar finite-max over edge lengths and adversarial rows" {
    const t = std.testing;
    const a = t.allocator;
    const lens = [_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127 };
    for (lens) |n| {
        const row = try a.alloc(f32, n);
        defer a.free(row);
        for (0..5) |kind| {
            for (row, 0..) |*x, i| {
                x.* = switch (kind) {
                    0 => @floatFromInt(@as(i32, @intCast(i)) - 3),
                    1 => std.math.nan(f32),
                    2 => std.math.inf(f32),
                    3 => -std.math.inf(f32),
                    else => if (i % 2 == 0) 1.5 else -2.5,
                };
            }
            var want: f64 = -std.math.inf(f64);
            for (row) |x| {
                const v: f64 = @floatCast(x);
                if (std.math.isFinite(v) and v > want) want = v;
            }
            if (!std.math.isFinite(want)) want = 0.0;
            try t.expectEqual(want, rowMaxFinite(row));
        }
    }
}

test "Tokenizer.utf8ReplaceAlloc: maximal subpart U+FFFD replacement matches Python utf-8 replace" {
    const a = testing.allocator;
    const s1 = try Tokenizer.utf8ReplaceAlloc(a, &.{ 'a', 0xF0, 0x9F, 'b' });
    defer a.free(s1);
    try testing.expectEqualStrings("a\xef\xbf\xbdb", s1);

    const s2 = try Tokenizer.utf8ReplaceAlloc(a, &.{ 0x80, 0x80 });
    defer a.free(s2);
    try testing.expectEqualStrings("\xef\xbf\xbd\xef\xbf\xbd", s2);
}

test "L-84: stall timeout keeps finish_reason=length and records finish_details=timeout" {
    var gen: Generator = undefined;
    gen.step = 0;
    gen.max_tokens = 64;
    gen.done = false;
    gen.finish_reason = "stop";
    gen.finish_details = null;
    gen.generated_ids = .empty;
    gen.timeout_ns = 1;
    gen.stall = .{ .last_progress_ns = 0, .last_progress_count = 0 };
    gen.timer = io_util.Stopwatch.init(testing.io);
    while (gen.timer.read() == 0) {}

    try testing.expect(gen.checkBudgetStop());
    try testing.expect(gen.done);
    try testing.expectEqualStrings("length", gen.finish_reason);
    try testing.expectEqualStrings("timeout", gen.finish_details.?);

    // Constrained path sets the same finish_reason and finish_details on stall expiration.
    gen.done = false;
    gen.finish_reason = "stop";
    gen.finish_details = null;
    gen.pending = .{ .logits = .{} };
    try testing.expectEqual(@as(?u32, null), try gen.nextConstrained(testing.allocator));
    try testing.expect(gen.done);
    try testing.expectEqualStrings("length", gen.finish_reason);
    try testing.expectEqualStrings("timeout", gen.finish_details.?);

    // Normal max_tokens cut leaves finish_details null.
    gen.done = false;
    gen.finish_reason = "stop";
    gen.finish_details = null;
    gen.step = 64;
    gen.timeout_ns = 0;
    try testing.expect(gen.checkBudgetStop());
    try testing.expectEqualStrings("length", gen.finish_reason);
    try testing.expectEqual(@as(?[]const u8, null), gen.finish_details);
}

test "mtpHistoryEnd: preserves committed head history end across idempotent releaseGpuState calls" {
    if (comptime !drafter.Drafter.has("mimo2")) return error.SkipZigTest;
    const MimoCache = @FieldType(@FieldType(MtpCacheRef, "u"), "mimo2");
    const MimoState = @typeInfo(@FieldType(MimoCache, "st")).pointer.child;

    var xfm: Trunk = undefined;
    const ctx: ForwardCtx = undefined;

    // Inactive MTP reports 0 even with nonzero mtp_position_base, before and after release.
    var inactive = Generator.initForTest(&xfm, ctx, &.{}, testing.io);
    inactive.mtp_position_base = 100;
    try testing.expectEqual(@as(usize, 0), inactive.mtpHistoryEnd());
    inactive.releaseGpuState(testing.allocator);
    try testing.expectEqual(@as(usize, 0), inactive.mtpHistoryEnd());

    // Live MTP cache: releaseGpuState snapshots base + committed len before freeing
    // mtp_cache and mtp_hist_stash, and a second releaseGpuState call does not clobber it.
    const st = try testing.allocator.create(MimoState);
    st.* = .{ .allocator = testing.allocator, .hid_base = 12, .hid_len = 500 };

    var gen = Generator.initForTest(&xfm, ctx, &.{}, testing.io);
    gen.mtp_position_base = 94;
    gen.mtp_cache = MtpCacheRef.of("mimo2", .{ .st = st });
    try testing.expectEqual(@as(usize, 606), gen.mtpHistoryEnd());

    // A pending stash clamps committed history below the raw cache step (512 -> 506).
    gen.mtp_hist_stash = .{
        .ids = .{ .ctx = null },
        .hidden = .{ .ctx = null },
        .n = 2,
        .off0 = 506,
    };
    try testing.expectEqual(@as(usize, 600), gen.mtpHistoryEnd());

    gen.releaseGpuState(testing.allocator);
    try testing.expect(gen.mtp_cache == null);
    try testing.expect(gen.mtp_hist_stash == null);
    try testing.expectEqual(@as(usize, 0), gen.mtpCommittedHistoryLen());
    try testing.expectEqual(@as(usize, 600), gen.mtpHistoryEnd());

    // Idempotent second release (as in Generator.deinit) must keep the recorded end.
    gen.releaseGpuState(testing.allocator);
    try testing.expect(gen.mtp_cache == null);
    try testing.expectEqual(@as(usize, 600), gen.mtpHistoryEnd());
}
