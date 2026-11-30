const std = @import("std");
const test_note = @import("test_note.zig");
const mlx = @import("mlx.zig");
const gpu_mem = @import("gpu_mem.zig");
const model_handle = @import("model_handle.zig");
const trunk = @import("trunk.zig");
const tokenizer_mod = @import("tokenizer.zig");
const model_mod = @import("model.zig");
const log = @import("log.zig");
const stop_seq_mod = @import("stop_sequences.zig");
const json_grammar = @import("json_grammar.zig");
const json_schema = @import("json_schema.zig");
const token_mask = @import("token_mask.zig");
const rp_mod = @import("reasoning_protocol.zig");
const io_util = @import("io_util.zig");
const sched_policy = @import("sched_policy.zig");
const mtp_lookup = @import("mtp_lookup.zig");
const mtp_mod = @import("mtp.zig");
const round_cost = @import("round_cost.zig");
const spec_cost_gate = @import("spec_cost_gate.zig");
const spec_stats = @import("spec_stats.zig");
const group_planner = @import("mtp_group_planner.zig");
const depth_bounds = @import("mtp_depth_bounds.zig");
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
const arch_drafter_rounds = @import("arch/drafter_rounds.zig");
const prefix_arch = @import("arch/prefix.zig");
const arch_config = @import("arch/config.zig");
const DflashModel = dflash_mod.DflashModel;
const KVCache = trunk.KVCache;
const sampler = @import("sampler.zig");
const prefill_plan = @import("prefill_plan.zig");
const mtp_plan = @import("mtp_plan.zig");
const degenerate = @import("degenerate.zig");
const mtp_policy = @import("mtp_policy.zig");
const mtp_round = @import("mtp_round.zig");
const drafter = @import("arch/drafter.zig");
const spec_types = @import("spec_types.zig");
const registry = @import("arch/registry.zig");
const arch_cooler = @import("arch/cooler.zig");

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

pub const CommittedArgmax = spec_types.CommittedArgmax;
pub const verifyArgmax = spec_types.verifyArgmax;
pub const verifyRows2d = spec_types.verifyRows2d;
pub const isEosId = spec_types.isEosId;
pub const readEnvBool = spec_types.readEnvBool;

pub const MtpHeadRef = drafter.Drafter;
pub const MtpCacheRef = MtpHeadRef.Cache;

/// An MTP committed-history cache restored from the prefix cache, plus the
/// absolute target position its index 0 represents.
pub const MtpRestored = struct { cache: MtpCacheRef, base: usize };

/// Grammar-constrained sampling state. The caller owns `grammar`, `token_bytes`,
/// and `mask_buf`; the generator only reads them. `mask_buf.len` must equal
/// `token_bytes.bytes.len` (the tokenizer's vocab size).
pub const Constraint = struct {
    grammar: *json_grammar.Grammar,
    token_bytes: *const token_mask.TokenBytes,
    mask_buf: []bool,
    /// Final-answer grammars normally apply at token 0 (thinking-off and all
    /// prompt-committed content channels). A reasoning protocol instead makes
    /// generation start in the model's channel machinery: either inside an
    /// already-open reasoning block (prompt-opened) or at the unresolved
    /// opener choice. The protocol state drives the phase switches below.
    proto: ?*const rp_mod.Protocol = null,
    pstate: rp_mod.State = .{},
    /// Where the constrained payload begins in the generated stream — the
    /// authoritative reasoning→answer boundary the response emitters route
    /// on. Set exactly once, at the transition; `null` until then.
    pending_span: ?rp_mod.ConstraintSpan = null,
    /// The loaded model's drafter verifies rows under per-row masks (`row_grammar`), so this request may speculate.
    row_masks: bool = false,

    /// Whether drafter rounds can serve this constraint: the protocol never reaches a channel header or an opener
    /// choice.
    pub fn rowsDraftable(self: *const Constraint) bool {
        if (!self.row_masks) return false;
        const proto = self.proto orelse return true;
        return proto.header_len == 0 and (self.pstate.phase == .reasoning or self.pstate.phase == .json_body);
    }
};

/// Whether a reasoning protocol routes the request's reply (`Constraint.proto`): its payload is authoritative, so marker
/// text inside it is data and no surface normalizes it (`reply.Ask.normalize`), streamed or not.
pub fn payloadRouted(constraint: ?*const Constraint) bool {
    const c = constraint orelse return false;
    return c.proto != null;
}

/// A forced recovery must leave room for the whole remaining transition AND
/// at least one constrained answer token. At the ordinary completion cap the
/// caller keeps the existing length-stop behavior — no reserve is created.
pub fn forcedBoundaryCanContinue(completion_tokens: u32, max_tokens: u32, transition_tokens: usize) bool {
    return completion_tokens +| @as(u32, @intCast(transition_tokens)) + 1 <= max_tokens;
}

/// RAII bundle for grammar-constrained sampling. Owns the parsed schema,
/// grammar state machine, and per-step mask buffer. The embedded `Constraint`
/// holds pointers/slices into the surrounding struct, so this struct must NOT
/// be moved after `initFromValue`. Construct via `var sc: SchemaConstraint =
/// undefined; try sc.initFromValue(...);` and pass `&sc.constraint` to
/// `SamplingParams`.
pub const SchemaConstraint = struct {
    schema: json_schema.Schema,
    grammar: json_grammar.Grammar,
    mask_buf: []bool,
    constraint: Constraint,
    allocator: std.mem.Allocator,

    /// Initialize in-place from a JSON schema value. On failure, any partial
    /// allocations made during this call are freed and the struct is left
    /// undefined (do not call `deinit`).
    pub fn initFromValue(
        self: *SchemaConstraint,
        allocator: std.mem.Allocator,
        schema_value: std.json.Value,
        token_bytes: *const token_mask.TokenBytes,
    ) !void {
        self.allocator = allocator;
        self.schema = try json_schema.parse(allocator, schema_value);
        errdefer self.schema.deinit();

        self.grammar = try json_grammar.Grammar.init(allocator, &self.schema);
        errdefer self.grammar.deinit();

        self.mask_buf = try allocator.alloc(bool, token_bytes.bytes.len);
        errdefer allocator.free(self.mask_buf);

        self.constraint = .{
            .grammar = &self.grammar,
            .token_bytes = token_bytes,
            .mask_buf = self.mask_buf,
        };
    }

    pub fn deinit(self: *SchemaConstraint) void {
        self.allocator.free(self.mask_buf);
        self.grammar.deinit();
        self.schema.deinit();
    }

    /// Route this request through a resolved reasoning protocol. Must be
    /// called before generation starts; the protocol is a per-request value
    /// the caller keeps alive (the Constraint borrows it).
    pub fn deferWithProtocol(self: *SchemaConstraint, proto: *const rp_mod.Protocol) void {
        self.constraint.proto = proto;
        self.constraint.pstate = proto.startState();
        if (self.constraint.pstate.phase == .json_body) self.constraint.pending_span = .{ .token_index = 0, .byte_offset = 0 };
    }
};

test "decode tick ubench count is off unless a positive integer" {
    try std.testing.expectEqual(@as(u32, 0), tickUbenchN(null));
    try std.testing.expectEqual(@as(u32, 0), tickUbenchN("0"));
    try std.testing.expectEqual(@as(u32, 1), tickUbenchN("1"));
    try std.testing.expectEqual(@as(u32, 8), tickUbenchN("8"));
}

test "forced recovery leaves room for the whole transition and one answer token" {
    try std.testing.expect(forcedBoundaryCanContinue(0, 2, 1));
    try std.testing.expect(forcedBoundaryCanContinue(8, 10, 1));
    try std.testing.expect(!forcedBoundaryCanContinue(0, 1, 1));
    try std.testing.expect(!forcedBoundaryCanContinue(9, 10, 1));
    // A multi-token transition plans against the WHOLE sequence.
    try std.testing.expect(forcedBoundaryCanContinue(0, 4, 3));
    try std.testing.expect(!forcedBoundaryCanContinue(0, 3, 3));
    // An in-place activation needs no transition token.
    try std.testing.expect(forcedBoundaryCanContinue(0, 1, 0));
}

/// A forced tool call (`tool_choice` required or named) enforced while
/// decoding: the thought runs free, and the position after its closer (or
/// token 0 when the prompt already closed it) is `forced` instead of a sample.
/// For `required` the name follows as one of `names`, the model choosing among
/// the ids that continue one. Handler-owned like `ThinkBound`; every successor
/// decision consults `decide`, which reads the published tokens incrementally.
pub const CallForce = struct {
    /// Separator ids, then the call's; `call_at` indexes the call, which alone
    /// is committed when whitespace already follows the closer.
    forced: []const u32,
    call_at: usize,
    closer_id: ?u32,
    /// Committed at token 0 in `.open`, where the template leaves the think
    /// opener to the model.
    opener: [1]u32 = .{0},
    phase: Phase,
    /// The token before the next position: the last prompt id until one is published.
    last: u32,
    /// Each declared function's name and closing delimiter as ids; empty when
    /// `forced` already names the function.
    names: []const []const u32 = &.{},
    /// The storage `names` slice into, when allocated.
    names_flat: []const u32 = &.{},
    /// Scratch for a branch's choices, at least `names.len` long.
    choice_buf: []u32 = &.{},
    name_from: ?usize = null,
    cursor: usize = 0,
    queue: []const u32 = &.{},

    pub const Phase = enum { open, thinking, answer, name, done };
    pub const Decision = union(enum) { sample, force: u32, choose: []const u32 };

    pub fn pending(self: *const CallForce) bool {
        return self.phase != .done or self.queue.len > 0;
    }

    /// What the next position must be.
    pub fn decide(self: *CallForce, published: []const u32) Decision {
        while (self.cursor < published.len) : (self.cursor += 1) {
            const id = published[self.cursor];
            if (self.phase == .thinking and self.closer_id != null and id == self.closer_id.?) self.phase = .answer;
            self.last = id;
        }
        if (self.queue.len == 0) switch (self.phase) {
            .open => {
                self.queue = &self.opener;
                self.phase = .thinking;
            },
            .answer => {
                const after_closer = self.closer_id != null and self.last == self.closer_id.?;
                self.queue = if (after_closer) self.forced else self.forced[self.call_at..];
                self.phase = if (self.names.len > 0) .name else .done;
            },
            .name => return self.nextNameToken(published),
            .thinking, .done => return .sample,
        };
        if (self.queue.len == 0) return .sample;
        const id = self.queue[0];
        self.queue = self.queue[1..];
        return .{ .force = id };
    }

    fn nextNameToken(self: *CallForce, published: []const u32) Decision {
        const from = self.name_from orelse published.len;
        self.name_from = from;
        const typed = published[from..];
        var n: usize = 0;
        var complete = false;
        for (self.names) |name| {
            if (name.len < typed.len or !std.mem.eql(u32, name[0..typed.len], typed)) continue;
            if (name.len == typed.len) {
                complete = true;
                break;
            }
            if (std.mem.indexOfScalar(u32, self.choice_buf[0..n], name[typed.len]) == null) {
                self.choice_buf[n] = name[typed.len];
                n += 1;
            }
        }
        if (!complete and n == 1) return .{ .force = self.choice_buf[0] };
        if (!complete and n > 1) return .{ .choose = self.choice_buf[0..n] };
        self.phase = .done;
        return .sample;
    }

    /// Frees what `server.armCallForce` allocated.
    pub fn deinit(self: *CallForce, allocator: std.mem.Allocator) void {
        allocator.free(self.forced);
        allocator.free(self.names_flat);
        allocator.free(self.names);
        allocator.free(self.choice_buf);
    }
};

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
fn capturePrefillCheckpoint(allocator: std.mem.Allocator, xfm: *Trunk, ctx: *const ForwardCtx, arch_request: ?arch_state.RequestRef, pos: usize, to_ssd: bool) !SSMCheckpoint {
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

/// What the caches give the next chunk, read where the width is asked at `kv_len` rows in (`bills.chunkGrowthBytes`
/// prices the growth from it): the KV buffers' rows, the QSA history's and the arch's own row stores' (`Room.rows`).
fn chunkRoom(xfm: *Trunk, ctx: *const ForwardCtx, config: *const model_mod.ModelConfig, kv_len: usize) !trunk.Room {
    var room = ctx.cache.roomAt(kv_len);
    const ratio: u64 = @max(config.indexer_compress_ratio, 1);
    room.state_free = prefix_arch.aux.qsaPooledCapacity(ctx.ssm_entries) -| (kv_len + ratio - 1) / ratio;
    try prefix_arch.rowCaps(xfm, ctx, &room.rows);
    return room;
}

/// What a decode step leaves for the next one. `logits` are for the position after the last token in the cache;
/// `token`, when set, is that last token, sampled lazily and forwarded but not yet emitted. A step takes the whole
/// value and stores a new one only once its forward succeeded, so a failed step leaves one owner of every handle.
pub const Pending = struct {
    logits: mlx.mlx_array,
    token: ?mlx.mlx_array = null,

    pub fn deinit(self: Pending) void {
        _ = mlx.mlx_array_free(self.logits);
        if (self.token) |t| _ = mlx.mlx_array_free(t);
    }
};

/// Step-based generator. Call `init` to prefill, then `next` per token.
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
    native_dflash: bool = false,
    /// Accepted share of a DFlash2 round's drafts, smoothed; the grouped tick prices draft rows with it.
    native_draft_rate: f32 = 0.8,
    /// Verbatim-copy rounds (`glmLookupChain`) and the drafts they landed, for `[spec-stats]`.
    native_lookup: struct { rounds: u64 = 0, landed: u64 = 0 } = .{},
    /// The GLM assistant window as prefill left it, committed with the prefix: every GLM restore
    /// point lies at or below the prompt end, which a window cropped at the reply's end can miss.
    native_prefill_window: ?SpecWindow = null,
    /// Cumulative GLM DFlash2 drafts proposed and round phases, for `[spec-stats]`.
    native_round: struct { drafted: u64 = 0, draft_ns: u64 = 0, verify_ns: u64 = 0, replay_ns: u64 = 0, commit_ns: u64 = 0 } = .{},
    /// Whether a DFlash2 round pays against a plain one-row tick for this request, and the plain ticks it ran.
    native_gate: spec_cost_gate.Gate = .{},
    dflash_plain: struct { ticks: u64 = 0, verify_ns: u64 = 0, replay_ns: u64 = 0, commit_ns: u64 = 0 } = .{},
    /// Effective block size (assistant config, capped by the machine's verify lanes).
    /// Drafts per round = dflash_block_size - 1.
    dflash_block_size: u32 = 0,
    /// Wall ms of this request's DFlash rounds, for the cost gate.
    dflash_wall_ms: f64 = 0,
    dflash_gate_window: dflash_policy.DflashGateWindow = .{},
    /// Drafts the verifies of this request carried, and the selector-confidence calibration that picks rows.
    dflash_drafts_verified: u64 = 0,
    dflash_calib: dflash_policy.Calibration = .{},
    /// Drafts this round ran (0 = serial), read by the table feed.
    dflash_round_width: u32 = 0,
    /// Stats: count of nextDflash calls that ran a verify forward.
    dflash_attempted: u64 = 0,
    /// Stats: cumulative draft tokens accepted (excluding always-accepted t1).
    dflash_accepted_tokens: u64 = 0,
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
    /// Per-phase wall-time trace (SUSHI_DFLASH_TRACE=1; else untouched).
    /// Unlike the MTP trace this one INSERTS eval barriers to attribute a
    /// fully-lazy round — a traced round is slower than a real one by
    /// whatever overlap the barriers destroy. Diagnostic only.
    dflash_trace: DflashTrace = .{},
    /// Trace-only stopwatch across the scheduler gap (round return → next
    /// round entry); bills the `.gap` phase. Null when not tracing.
    dflash_gap_watch: ?io_util.Stopwatch = null,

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
    /// Adaptive-depth moving window: per-round drafted/accepted counts.
    mtp_window_drafted: [mtp_policy.MTP_DEPTH_WINDOW]u8 = @splat(0),
    mtp_window_accepted: [mtp_policy.MTP_DEPTH_WINDOW]u8 = @splat(0),
    mtp_window_idx: u32 = 0,
    mtp_rounds_since_switch: u32 = 0,
    /// Rounds remaining during which promotion is blocked (set after a
    /// demotion so a failed depth excursion isn't immediately retried).
    mtp_promote_cooldown: u32 = 0,
    /// Cumulative drafted tokens across rounds. The EV controller varies m
    /// per round, so `attempts x depth` no longer measures proposals — this
    /// is the honest per_draft_pct denominator.
    mtp_drafted_tokens: u64 = 0,
    /// Prompt-lookup rounds (`mtp_lookup`), kept apart from the MTP counters so the head's
    /// acceptance stats stay the head's.
    mtp_lookup_rounds: u64 = 0,
    mtp_lookup_drafted: u64 = 0,
    mtp_lookup_accepted: u64 = 0,
    /// Prompt + committed output, indexed up to `mtp_lookup_gen` generated tokens.
    mtp_lookup_idx: ?mtp_lookup.Index = null,
    mtp_lookup_gen: usize = 0,
    /// Landed drafts per round, smoothed, for lookup and MTP rounds (`mtp_lookup.gate`).
    mtp_lookup_ema: f32 = @floatFromInt(mtp_lookup.MAX_DRAFT),
    mtp_round_ema: f32 = 0,
    /// Drafts per MTP round, smoothed: the width `mtp_round_ema`'s rounds actually ran.
    mtp_round_drafted_ema: f32 = 0,
    /// The previous round was a lookup round.
    mtp_after_lookup: bool = false,
    /// The last lookup round landed every draft (`mtp_lookup.gate` streak).
    mtp_lookup_streak: bool = false,
    /// Rounds where the confidence gate extended into chunk B.
    mtp_ext_rounds: u64 = 0,
    /// This request's round walls, for the `stalls=` field.
    mtp_round_log: round_cost.RoundLog = .{},
    /// Speculative rounds that rolled recurrent state back on a partial accept.
    partial_rounds: u64 = 0,
    /// Extension dry-spell gate: consecutive extension-CONSIDERED rounds
    /// whose confidence gate did not clear, and the single-chunk cooldown
    /// that a full dry streak triggers (see mtpExtDryAllows).
    mtp_ext_dry_streak: u32 = 0,
    mtp_ext_cooldown: u32 = 0,
    /// EV controller: conditional acceptance EMA per draft index,
    /// a[i] = P(draft i accepted | drafts 0..i-1 accepted). Optimistic prior;
    /// warmup rounds pull the low indices to reality before it can matter.
    mtp_ev_accept: [mtp_mod.MAX_DEPTH]f32 = @splat(mtp_policy.MTP_EV_PRIOR),
    /// Rounds seen by the EV controller (drives the legacy-behavior warmup).
    mtp_ev_rounds: u32 = 0,
    /// Last round's planned m_lo (base-depth climb damping: +1/round max).
    mtp_ev_m_lo_prev: u32 = 1,
    /// Round-cost surface selected once for this target+MTP head. The M5/G17
    /// NAX surface requires the measured trunk, native sidecar, and 3-bit
    /// draft-only head; every other combination keeps the M1-M4 surface.
    mtp_ev_costs: mtp_policy.MtpEvCosts = mtp_policy.MTP_EV_DEFAULT_COSTS,
    /// Live-cost EMAs (ms), 0 = unseeded. `mtp_ev_sync_ms` is the measured
    /// chunk-A confidence-read sync — updated ONLY on extension-considered
    /// rounds, so it holds the true cost of a sync when one happens (not the
    /// suppressed-round average). `mtp_ev_round_ms` is the realized round
    /// wall-clock. Their ratio drives the cost-aware exploration throttle
    /// (mtpExtDryThresholdFor) so a dry sync tax self-limits to a small
    /// fraction of the round. Always-on; the trace is not required.
    mtp_ev_sync_ms: f32 = 0,
    mtp_ev_round_ms: f32 = 0,
    mtp_regime: mtp_policy.MtpRegime = .{},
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
    mtp_trace: mtp_policy.MtpTrace = .{},
    /// Trace-only: stopwatch running across the scheduler gap (round return
    /// → next round entry); bills the `.gap` phase. Null when not tracing.
    mtp_gap_watch: ?io_util.Stopwatch = null,
    /// Deferred committed-history append: the round's (tokens, true verify
    /// hiddens) pair, folded into the NEXT round's first draft step as one
    /// multi-row head forward instead of a separate appendHistory forward.
    /// Rounds with no successor (EOS/length/runtime disable) never pay for
    /// the append; the stash is freed unconsumed in `deinit`.
    mtp_hist_stash: ?mtp_round.MtpHistStash = null,
    /// Cross-round pre-draft (round pipelining): the NEXT round's chunk-A
    /// draft chain, built and async-dispatched at the CURRENT round's tail
    /// so the head chain runs on the GPU while the CPU emits tokens. The
    /// build consumes `mtp_hist_stash`, so the two are mutually exclusive
    /// (asserted at consume). Freed unconsumed in `deinit`.
    mtp_pre_draft: ?mtp_round.MtpPreDraft = null,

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
    mtp_adaptive: mtp_policy.MtpAdaptive = .{},
    /// This request has released the module-owned MTP head (sticky serial arm reached a serial
    /// block boundary). Per request: one slow request must not turn MTP off process-wide.
    mtp_head_released: bool = false,
    /// This request's realized MTP price (ms per emitted token) over a trailing window.
    mtp_price: mtp_policy.MtpPriceWindow = .{},
    /// Ticks left in a bounded serial block (the serial probe); the slot stays an MTP slot.
    mtp_serial_left: u32 = 0,
    /// Where a serial block sits in its ramp back to `nextMtp`'s entry invariant.
    mtp_serial_exit: mtp_round.MtpSerialExit = .none,
    /// Ticks of the current serial block spent warming (the previous round's tail).
    mtp_serial_warm: u32 = 0,
    mtp_serial_giveup_logged: bool = false,
    /// Inter-tick wall clock feeding the table's serial cell. Stopped = the next read seeds.
    mtp_serial_clock: sched_policy.EpochClock = .{},
    pub const dflashBreakEvenAccepted = dflash_policy.dflashBreakEvenAccepted;
    pub const dflashGateShouldDisable = dflash_policy.dflashGateShouldDisable;

    /// Verifier rows a round of this request carried on average: the block's until a round has run.
    pub fn dflashMeanRows(self: *const Generator) f32 {
        if (self.dflash_attempted == 0 or self.dflash_drafts_verified == 0) return @floatFromInt(self.dflash_block_size);
        return 1 + @as(f32, @floatFromInt(self.dflash_drafts_verified)) / @as(f32, @floatFromInt(self.dflash_attempted));
    }

    pub const dflashSerialPrice = dflash_policy.dflashSerialPrice;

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

    pub const SpecMode = spec_stats.Mode;

    /// The mode `logSpecStats` reports: the first that drafted.
    pub fn specMode(self: *const Generator) SpecMode {
        if (self.drafter_on and (self.drafter_stats.rounds > 0 or self.drafter_stats.group_plain > 0 or self.drafter_stats.group_refused_drafts > 0)) {
            // `arch/drafter_rounds.zig` refuses to build an arch whose rounds have no block-drafter kind.
            const kind = drafter.Drafter.blockKindOf(self.xfm) orelse @panic("drafter rounds ran on an arch with no block drafter");
            return switch (kind) {
                .dspark => .dspark,
                .dfly2 => .dfly2,
                .mtp, .dflash2 => @panic("drafter rounds ran under a drafter that drafts no block"),
            };
        }
        if (self.mtp != null and (self.mtp_attempted > 0 or self.mtp_lookup_rounds > 0)) return .mtp;
        if (self.dflash != null and self.dflash_attempted > 0) return .dflash;
        return .none;
    }

    /// This request's speculative sums: what `logSpecStats` prints and the server's totals add.
    pub fn specTotals(self: *const Generator) spec_stats.Totals {
        return switch (self.specMode()) {
            .none => .{},
            .dspark, .dfly2 => .{ .rounds = self.drafter_stats.rounds, .drafted = self.drafter_stats.drafted, .accepted = self.drafter_stats.accepted, .plain = self.drafter_stats.plain },
            // A prompt-lookup round is a verify forward too; `[spec-stats]` prints it apart, as `lookup=`.
            .mtp => .{
                .rounds = self.mtp_attempted + self.mtp_lookup_rounds,
                .drafted = self.mtpHeadDrafted() + self.mtp_lookup_drafted,
                .accepted = self.mtp_accepted_tokens + self.mtp_lookup_accepted,
                .plain = self.mtp_planner_plain_ticks,
            },
            .dflash => .{
                .rounds = self.dflash_attempted,
                .drafted = if (self.native_dflash) self.native_round.drafted else spec_stats.proposed(self.dflash_drafts_verified, self.dflash_attempted, if (self.dflash_block_size >= 1) self.dflash_block_size - 1 else 0),
                .accepted = self.dflash_accepted_tokens,
                .plain = self.dflash_plain.ticks,
            },
        };
    }

    fn mtpHeadDrafted(self: *const Generator) u64 {
        return spec_stats.proposed(self.mtp_drafted_tokens, self.mtp_attempted, self.mtp_depth);
    }

    /// Rounds by verifier rows, for the modes that keep it (the block drafters).
    pub fn specRows(self: *const Generator) []const u32 {
        comptime std.debug.assert(@typeInfo(@FieldType(@FieldType(Generator, "drafter_stats"), "rows_hist")).array.len <= spec_stats.rows_cap);
        return if (self.specMode().block()) &self.drafter_stats.rows_hist else &.{};
    }

    /// `req`: the request these lines are about, their trailing `req=N`.
    pub fn logSpecStats(self: *const Generator, req: u64) void {
        var table_buf: [256]u8 = undefined;
        var lookup_buf: [256]u8 = undefined;
        const mode = self.specMode();
        logEngineStats(req);
        if (mode.block()) {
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
                    self.mtp_ext_rounds,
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
                    self.mtp_lookup_rounds,
                    self.mtp_lookup_drafted,
                    self.mtp_lookup_accepted,
                    tail_txt,
                },
            );
            if (self.mtp_lookup_rounds > 0) log.info("  [spec-stats] lookup_table={s}:{s} req={d}\n", .{
                round_cost.bucketName(self.xfm.spec.round_cost.layout, table_bucket),
                self.xfm.spec.round_cost.formatLookupBucket(table_bucket, &lookup_buf),
                req,
            });
            return;
        }
        if (mode == .dflash) {
            const avg_per_round: f64 = @as(f64, @floatFromInt(self.dflash_accepted_tokens)) /
                @as(f64, @floatFromInt(self.dflash_attempted));
            const drafts_proposed = self.specTotals().drafted;
            const per_draft_pct: f64 = if (drafts_proposed > 0)
                100.0 * @as(f64, @floatFromInt(self.dflash_accepted_tokens)) /
                    @as(f64, @floatFromInt(drafts_proposed))
            else
                0.0;
            // GLM's native path keeps its historical line: it has no yield gate and prints the old generic bar.
            var gate_buf: [16]u8 = undefined;
            var serial_buf: [32]u8 = undefined;
            const gate_txt = std.fmt.bufPrint(&gate_buf, "{d:.2}", .{if (self.native_dflash) 1.80 else dflashBreakEvenAccepted(self.dflashMeanRows())}) catch "";
            const serial_txt = if (self.native_dflash) "" else std.fmt.bufPrint(&serial_buf, " serial_ms={d:.2}", .{dflashSerialPrice(&self.xfm.spec.round_cost, table_bucket) orelse 0.0}) catch "";
            log.info(
                "  [spec-stats] mode=dflash attempts={d} accepts={d} avg_per_round={d:.2} gate_min={s}{s} per_draft_pct={d:.1}% block_size={d} partial_rounds={d} runtime_disabled={s} table={s}:{s} table_drops=t{d}/c{d}/b{d}/i{d} req={d}\n",
                .{
                    self.dflash_attempted,
                    self.dflash_accepted_tokens,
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
            if (self.native_dflash) drafter.logNativeRoundStats(self, req);
            return;
        }
    }

    /// Prefill the prompt and prepare for token-by-token generation.
    /// Backwards-compatible — prefer `initWithOptions` for new callers.
    pub fn init(
        io: std.Io,
        allocator: std.mem.Allocator,
        xfm: *Trunk,
        tok: *const Tokenizer,
        prompt_ids: []const u32,
        max_tokens: u32,
        sampling: sampler.SamplingParams,
        eos_token_ids: []const u32,
    ) !Generator {
        return initWithOptions(io, allocator, xfm, tok, prompt_ids, max_tokens, sampling, eos_token_ids, .{});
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
        /// passed): resolved by `resolveMtpDepthCapForProfile` —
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

    /// A prompt's prefill as a resumable cursor: `init` reserves and plans, each `step` forwards one chunk of the prefix,
    /// and `finish` forwards the final span and hands the state to the Generator. `deinit` is idempotent and frees what
    /// the job still holds: everything before `finish` returned a Generator, its scratch after.
    ///
    /// Borrowed lifetimes: the caller must keep `xfm`, `tok`, `prompt_ids`, `eos_token_ids`, `options.mtp`,
    /// `options.dflash`, the pointees of `options.ctx` (cache/SSM/vision handles), the pointees of `sampling`
    /// (`constraint`, `call_force`, `think_bound`), and any `options` hook/progress/cancel pointers alive from `init`
    /// through `finish` (and keep `xfm` alive through `deinit` on an aborted job, since `mtp_cache.deinit()` releases
    /// its head state from `xfm`).
    pub const PrefillJob = struct {
        io: std.Io,
        allocator: std.mem.Allocator,
        xfm: *Trunk,
        tok: *const Tokenizer,
        prompt_ids: []const u32,
        max_tokens: u32,
        eos_token_ids: []const u32,
        round_opts: spec_types.RoundOpts,
        sampling: sampler.SamplingParams,
        options: InitOptions,
        native_dflash: bool,
        ctx: ForwardCtx,
        ids_i32: []i32,
        /// The Generator's from `finish` on.
        prompt_owned: ?[]u32,

        prefill_chunk: usize,
        has_vision: bool,
        vision_chunked: bool,
        arch_request: ?arch_state.RequestRef,
        want_ssm_cp: bool,
        ssm_cp_stride: usize,
        cp_grid: usize,
        ssm_cp_offset: usize,
        cp_thin: trunk.ThinPolicy,
        mtp_active: bool,
        dflash_active: bool,
        adapt_chunked: bool,
        width_is_adaptive: bool,
        cap_adapt: u32,
        /// The chunk loop covers `prompt_ids[0..loop_end]`; the final span starts at `final_start`.
        loop_end: usize,
        final_start: usize,

        /// Prompt tokens the chunks so far have forwarded.
        pos: usize = 0,
        phase: enum { stepping, prefix_done, finished, failed } = .stepping,
        cur_chunk: usize,
        adapt_state: mtp_plan.AdaptiveWidthState,
        /// The next chunk's width is up for `repriceWidth`: after a wide start and at every boundary.
        reprice_due: bool,
        /// A wider width `repriceWidth` was given, until `confirmWiden`.
        pending_widen: u32 = 0,
        vision_rows_consumed: usize,
        ssm_checkpoints: std.ArrayList(SSMCheckpoint) = std.ArrayList(SSMCheckpoint).empty,
        ssm_cp_peak: u32 = 0,
        mtp_cache: ?MtpCacheRef,
        mtp_position_base: usize,
        mtp_history_started: bool,
        dflash_ctx: ?dflash_mod.DflashCtx,
        dfl_out_buf: []mlx.mlx_array,
        dfl_cl: model_handle.CaptureLayers,

        trace_enabled: bool,
        chunk_peak: bool,
        prefill_sw: io_util.Stopwatch,
        chunked_ns: u64 = 0,
        eval_ns: u64 = 0,
        n_chunks: usize = 0,

        pub const Step = enum { more, done };

        pub fn init(
            io: std.Io,
            allocator: std.mem.Allocator,
            xfm: *Trunk,
            tok: *const Tokenizer,
            prompt_ids: []const u32,
            max_tokens: u32,
            sampling_in: sampler.SamplingParams,
            eos_token_ids: []const u32,
            options_in: InitOptions,
        ) !PrefillJob {
            // Ownership of restored spec caches transfers at entry; free any handle left unadopted on error or when
            // its mode is disabled.
            var mtp_given = options_in.mtp_cache_restored;
            defer if (mtp_given) |*r| r.cache.deinit();
            var dflash_given = options_in.dflash_ctx_restored;
            defer if (dflash_given) |*dc| dc.deinit();
            // The logits forward starts at the prompt's last token; there is none to index.
            if (prompt_ids.len == 0) return error.EmptyPrompt;
            // The embedding gather reads past its table for an id outside the vocabulary; the server refuses one at parse.
            for (prompt_ids) |id| if (id >= xfm.config.vocab_size) return error.PromptTokenOutOfVocab;
            const round_opts: spec_types.RoundOpts = .{ .lookup_disabled = mtp_lookup_disabled, .max_mtp_ctx = max_mtp_ctx };
            // Reserved-token suppression rides the sampling params from HERE —
            // the one chokepoint every init site funnels through — so every
            // sampling path (serial, DFlash/MTP corrections, draft heads,
            // stochastic-verify filters, batched decode via `gen.sampling`)
            // inherits the model's mask without per-site wiring.
            var sampling = sampling_in;
            sampling.suppress_mask = xfm.suppress_mask;
            if (mlx.engine.isStream(xfm.outStream())) sampling.draw_root = try drawRoot(io, sampling.seed);
            var options = options_in;
            options.mtp_cache_restored = null;
            options.dflash_ctx_restored = null;
            if (options.top_logprobs != null) {
                options.drafter_enabled = false;
                options.dflash_enabled = false;
                options.mtp_enabled = false;
                options.skip_lazy_preforward = true;
            }
            const native_dflash = options.dflash_enabled and options.dflash != null and drafter.nativeDflashEligible(xfm, sampling);
            if (arch_state.runsOwnModel(&xfm.arch_state)) {
                options.mtp_enabled = false;
                options.dflash_enabled = native_dflash;
            }
            const s = xfm.s;
            // Per-slot ForwardCtx (Phase 2). Stored by value on the Generator;
            // callers either supply one (scheduler) or fall through to
            // `xfm.defaultCtx()` for the legacy single-slot path. We pass
            // `&ctx` to every forward call below; the cache/moe/ssm fields
            // mutate in-place through their pointers.
            var ctx: ForwardCtx = options.ctx orelse xfm.defaultCtx();

            // lm_head gate: the certified prune and MiMo's coarse shortlist serve
            // the ARGMAX, not the tail distribution, so they engage only when this
            // request consumes nothing else (`argmaxOnlyRequest`). Logprobs needs full logits.
            ctx.want_logprobs = options.top_logprobs != null;
            ctx.argmax_only = if (ctx.want_logprobs) false else sampler.argmaxOnlyRequest(sampling) and sameMaskHandle(sampling.suppress_mask, xfm.suppress_mask);

            const ids_i32 = try allocator.alloc(i32, prompt_ids.len);
            errdefer allocator.free(ids_i32);
            for (prompt_ids, 0..) |id, i| {
                ids_i32[i] = @intCast(id);
            }

            // Clone the lookup prompt for the lifetime of the Generator. The MTP
            // lookup index needs `prompt + generated`, and the caller-owned
            // slice can be freed after init. When `options.lookup_prompt`
            // is set (server cache-reuse path), it carries the full original prompt
            // so the match coverage isn't gutted when only a trailing tail was
            // forwarded into the KV cache. Defaults to `prompt_ids` otherwise.
            // Allocated up front so init's errdefer paths don't have to track
            // partial state.
            const owned_src = pickLookupPromptSource(prompt_ids, options.lookup_prompt);
            const prompt_owned = try allocator.dupe(u32, owned_src);
            errdefer allocator.free(prompt_owned);

            // Split prefill: process first N-1 tokens (cache-only, skip lm_head eval),
            // then the last token (produces logits for sampling). This mirrors mlx-lm's
            // generate_step which avoids the expensive lm_head projection over the full
            // sequence length. For vocab_size=262144, skipping lm_head on N-1 tokens
            // avoids a [N-1, hidden] @ [hidden, 262144] matmul.
            //
            // Chunked prefill: large prompts are processed in PREFILL_CHUNK-sized pieces
            // to bound peak activation memory. Each chunk fills KV cache entries for its
            // positions, gets eval'd, and intermediates are freed before the next chunk.
            // Without chunking, a MoE's stacked layers can spike to
            // ~20 GB of activations alone on a 50k-token prompt, causing Metal OOM.
            // Vision requests skip chunking since image token positions must be visible
            // in a single forward pass for spliceVisionEmbeddings to work correctly.
            //
            // Safety cap: on unfused head dims (>128)
            // the composed SDPA materializes [heads, chunk, total_kv] scores per
            // layer, so the chunk shrinks with the prompt's FINAL KV length to keep
            // that one tensor bounded (boundedPrefillChunk). Warm-path restores
            // start at ssm_checkpoint_pos_offset, so the final KV length is that
            // offset plus everything we're about to forward.
            const total_ctx_for_chunk = options.ssm_checkpoint_pos_offset + prompt_ids.len;
            const PREFILL_CHUNK: usize = prefill_plan.prefillWidth(&xfm.config, total_ctx_for_chunk, options.pinned_prefill_chunk);
            // Where cold prefill time goes (chunked-forward vs eval vs last-token-forward), at debug level.
            const trace_enabled = log.isDebug();
            const chunk_peak = trace_enabled and trunk.diagEnvOn("SUSHI_PREFILL_CHUNK_PEAK");
            const prefill_sw = io_util.Stopwatch.init(io);

            // Phase 1: SSM checkpointing during prefill. When enabled, the chunked
            // prefill loop forces a chunk boundary at every multiple of
            // `ssm_checkpoint_stride`, then snapshots `ctx.ssm_entries` after that
            // chunk evaluates. Snapshots accumulate in `Generator.ssm_checkpoints`
            // for the scheduler to drain in `commitSlotIfApplicable`. Plain-attn
            // models have an empty `ssm_entries` slice, so this becomes a no-op
            // even at stride > 0 — but we still bail early so we never allocate
            // empty checkpoints.
            const has_vision = ctx.vision_embeddings != null;
            const arch_request = prefix_arch.prefillRequest(&ctx);
            const want_ssm_cp = prefill_plan.shouldCheckpointSsmPrefill(
                options.ssm_checkpoint_stride,
                (ctx.ssm_entries != null and ctx.ssm_entries.?.len > 0) or arch_request != null or prefix_arch.restorePointModel(xfm),
                has_vision,
            );
            // The snapshot backoff: a checkpoint AT the prompt end is
            // unreachable next turn.
            const want_state_cp = want_ssm_cp;
            // Coarsen the checkpoint stride so checkpointing never sub-divides the
            // prefill chunk, on ANY arch (see effectiveSsmCheckpointStride: fine
            // strides push every projection under prefillDqGemm's M>=2048 floor and
            // multiply per-chunk fixed costs — 17-25% cold-prefill tax measured on
            // dense AND MoE hybrids). Warm reuse keeps chunk-granularity snapshots
            // plus the always-on end-of-prompt snapshot (the append-growth case
            // llmprobe's cache-hit tests pin — verified green at coarse strides).
            // Coarsen against the UNCAPPED base chunk: the head_dim safety cap
            // above must not densify checkpoint spacing (16× more captures at
            // 255K ctx otherwise). nextChunkEnd already shortens a chunk to land
            // on stride boundaries, so a capped chunk stays compatible.
            // The stride covers the chunk and the load's hold grid (`bills.walkStrideBase`), the bills' own reading.
            const cp_stride_base: usize = @import("bills.zig").walkStrideBase(&xfm.config, PREFILL_CHUNK, options.adaptive_chunk_width);
            const ssm_cp_stride: usize = if (!want_ssm_cp)
                0
            else if (arch_request != null)
                prefix_arch.requestCheckpointStride()
            else
                prefill_plan.effectiveSsmCheckpointStride(@intCast(options.ssm_checkpoint_stride), cp_stride_base);
            // Where a checkpoint is captured: GLM chunks on its chunk grid but keeps points only on the wider
            // restore-point grid.
            const cp_grid: usize = if (arch_request != null and want_ssm_cp) prefix_arch.requestCaptureStride() else ssm_cp_stride;
            // Absolute KV position of `prompt_ids[0]`. Warm-path callers (the
            // scheduler after restoring a checkpoint) pass the matched prefix
            // length so the snapshots stamp positions valid in the full original
            // sequence, not relative offsets inside the tail-only prefill.
            const ssm_cp_offset: usize = options.ssm_checkpoint_pos_offset;

            // Qwen native MTP: build the head's committed-history KV cache during
            // prefill. Entry j pairs (trunk hidden at prompt position j, token at
            // j+1); the (hidden[last], t1) pair is appended by the first nextMtp
            // round. On KV-prefix reuse the history covers only the freshly
            // forwarded tail — RoPE offsets are cache-relative, so a late-starting
            // history is self-consistent (sliding-window history semantics).
            const mtp_active = options.mtp_enabled and options.mtp != null;
            var mtp_cache: ?MtpCacheRef = null;
            var mtp_position_base: usize = ssm_cp_offset;
            var mtp_history_started = false;
            if (mtp_active) {
                if (mtp_given) |restored| {
                    // A restored history already covers [base, ssm_cp_offset);
                    // the tail prefill APPENDS to it (RoPE offsets are
                    // cache-relative, so continuation is self-consistent).
                    std.debug.assert(restored.base + restored.cache.step() == ssm_cp_offset);
                    mtp_cache = restored.cache;
                    mtp_given = null;
                    mtp_position_base = restored.base;
                    mtp_history_started = true;
                } else {
                    mtp_cache = try options.mtp.?.makeCache(allocator);
                }
            } else if (mtp_given) |*r| {
                r.cache.deinit();
                mtp_given = null;
            }
            errdefer if (mtp_cache) |*mc| mc.deinit();

            // DFlash: build the assistant's context cache during prefill — every
            // chunk's target_layer_ids captures project through the encoder and
            // append immediately (the chunk's activation graph then frees with
            // the chunk eval). On KV-prefix reuse the context covers only the
            // freshly forwarded tail (`base_pos = ssm_cp_offset`) — sliding-
            // window semantics, same rule as the MTP history.
            const dflash_active = options.dflash_enabled and options.dflash != null;
            var dflash_ctx: ?dflash_mod.DflashCtx = if (!dflash_active) blk: {
                if (dflash_given) |*dc| {
                    dc.deinit();
                    dflash_given = null;
                }
                break :blk null;
            } else if (dflash_given) |restored| blk: {
                std.debug.assert(restored.absLen() == ssm_cp_offset);
                dflash_given = null;
                break :blk restored;
            } else try dflash_mod.DflashCtx.init(allocator, options.dflash.?, ssm_cp_offset);
            errdefer if (dflash_ctx) |*dc| dc.deinit();
            var dfl_out_buf: []mlx.mlx_array = &.{};
            errdefer if (dfl_out_buf.len > 0) allocator.free(dfl_out_buf);
            var dfl_cl: model_handle.CaptureLayers = .{ .ids = &.{}, .out = &.{} };
            if (dflash_active) {
                dfl_out_buf = try allocator.alloc(mlx.mlx_array, options.dflash.?.config.target_layer_ids.len);
                dfl_cl = .{ .ids = options.dflash.?.config.target_layer_ids, .out = dfl_out_buf, .hc_mean = xfm.config.hc_count };
            }

            // Start of the final (logits) forward's token span. Without SSM
            // checkpointing this is the last prompt token (the classic 1-token
            // logits forward); with checkpointing the chunk loop stops
            // SSM_SNAPSHOT_BACKOFF tokens early so the always-on snapshot lands
            // where the next turn's prefix match can actually reach it (see
            // ssmSnapshotBackoff), and the final forward covers the held-back
            // tail + the last token in the same weight sweep.
            var final_start: usize = prompt_ids.len - 1;
            // Chunked vision prefill (issue #197): placeholder rows consumed by
            // completed chunks, fed to ctx.vision_splice_offset per forward
            // (chunk loop AND final-span forward). Stays 0 on the kill-switch arm
            // so that path is byte-identical to the old whole-prompt behavior.
            const vision_chunked = has_vision and prefill_plan.visionChunkedPrefillEnabled();
            var adapt_state: mtp_plan.AdaptiveWidthState = .{
                .width_min = @intCast(PREFILL_CHUNK),
                .width_max = @intCast(PREFILL_CHUNK),
            };

            const prefix_len = prompt_ids.len - 1;
            const snapshot_backoff = if (prefix_len == 0)
                0
            else if (arch_request != null and want_state_cp)
                prefix_arch.requestCaptureBackoff(options.ssm_checkpoint_max, ssm_cp_offset, prompt_ids.len)
            else
                prefill_plan.snapshotBackoffOf(want_state_cp, prefix_len, ssm_cp_offset > 0, arch_config.snapshotBackoff(&xfm.config, tok, prompt_ids) orelse prefill_plan.SSM_SNAPSHOT_BACKOFF);
            const loop_end = prefix_len - snapshot_backoff;
            // Vision prompts chunk like text (issue #197) — the splice offset
            // below keeps the row scatter chunk-exact. Kill switch restores
            // the whole-prompt forward.
            const default_chunk = if (has_vision and !vision_chunked) loop_end else PREFILL_CHUNK;

            // Every request bounds its caches at its last row before anything writes, a one-token tail (a full hot-cache
            // match) as much as a prompt: an unbound cache cannot grow (`KVCache.grownCapacity`). A grow is not in place,
            // so the whole request's capacity is reserved before the first chunk writes: a long prefill's peak carried a
            // second copy of everything so far (~7.75 GB at 458k on qwen4_exp, #353). Same number the admission guard
            // billed (`KVCache.reservedTokens`), in ABSOLUTE positions: `prompt_ids` is the tail after a prefix-cache hit.
            const past_end = @import("bills.zig").speculativeRowsPastEnd(&xfm.config, .{ .mtp_on = mtp_active });
            const reserved_tokens = try reserveRequestCapacity(ctx.cache, &xfm.config, total_ctx_for_chunk, max_tokens, default_chunk, past_end, s);
            try prefix_arch.bindRows(xfm, &ctx, ctx.cache.end_tokens);
            // The arch's own per-request buffers reserve at the same length; the head reserves its own KV and QSA
            // history inside `mc.reserve` relative to its base so a non-MTP slot never touches another slot's active head.
            if (mtp_cache) |*mc| try mc.reserve(.{ .reserve = reserved_tokens -| mtp_position_base, .end = ctx.cache.end_tokens -| mtp_position_base }, s);
            prefix_arch.aux.reserveQsaHistoryWithHead(
                ctx.ssm_entries,
                null,
                .{ .reserve = reserved_tokens, .end = ctx.cache.end_tokens },
            );

            // Per-chunk adaptive width: the first chunk runs the arch's widest width, and every
            // boundary re-asks the same estimator. `cap_adapt` is the widest this arch forwards
            // for this prompt, never wider than `ssm_cp_stride`.
            const adapt_chunked = !(has_vision and !vision_chunked);
            // The scaled tail-merge bound reads the arch predicate, never `width_priced` (priced process-wide).
            const width_is_adaptive = adapt_chunked and options.adaptive_chunk_width;
            const bounds = @import("bills.zig").chunkBoundsOf(&xfm.config);
            const cap_adapt: u32 = if (!adapt_chunked) 0 else @intCast(@min(prefill_plan.effectivePrefillChunk(
                xfm.config.prefillScoreHeadDim(),
                xfm.config.num_attention_heads,
                total_ctx_for_chunk,
                xfm.config.has_sliding_window,
                xfm.config.isMoe(),
                xfm.config.longCtxGated(),
                0,
                bounds.max,
                bounds.max_given,
            ), @as(usize, bounds.max)));
            // `cp_thin` names this site's previous retention policy.
            const cp_thin: trunk.ThinPolicy =
                if (xfm.config.longCtxGated() or arch_request != null) .min_span_recency else .oldest;
            var cur_chunk: usize = default_chunk;
            var reprice_due = false;

            if (prompt_ids.len > 1) {
                final_start = loop_end;
                adapt_state.width_min = @intCast(default_chunk);
                adapt_state.width_max = @intCast(default_chunk);
                adapt_state.loop_end = ssm_cp_offset + loop_end;

                // Admission billed the request at `default_chunk`; where the hook may, the first chunk starts wider and
                // steps down only where it no longer fits.
                const start_chunk = prefill_plan.firstChunkWidth(&xfm.config, cur_chunk, cap_adapt, width_is_adaptive);
                if (start_chunk > cur_chunk) {
                    cur_chunk = start_chunk;
                    adapt_state.width_min = @intCast(start_chunk);
                    adapt_state.width_max = @intCast(start_chunk);
                    reprice_due = options.width_priced;
                }
            }
            // Clear consumed borrows so `self.options` holds no stale inputs.
            options.lookup_prompt = null;
            options.ctx = null;
            return .{
                .io = io,
                .allocator = allocator,
                .xfm = xfm,
                .tok = tok,
                .prompt_ids = prompt_ids,
                .max_tokens = max_tokens,
                .eos_token_ids = eos_token_ids,
                .round_opts = round_opts,
                .sampling = sampling,
                .options = options,
                .native_dflash = native_dflash,
                .ctx = ctx,
                .ids_i32 = ids_i32,
                .prompt_owned = prompt_owned,
                .prefill_chunk = PREFILL_CHUNK,
                .has_vision = has_vision,
                .vision_chunked = vision_chunked,
                .arch_request = arch_request,
                .want_ssm_cp = want_ssm_cp,
                .ssm_cp_stride = ssm_cp_stride,
                .cp_grid = cp_grid,
                .ssm_cp_offset = ssm_cp_offset,
                .cp_thin = cp_thin,
                .mtp_active = mtp_active,
                .dflash_active = dflash_active,
                .adapt_chunked = adapt_chunked,
                .width_is_adaptive = width_is_adaptive,
                .cap_adapt = cap_adapt,
                .loop_end = loop_end,
                .final_start = final_start,
                .cur_chunk = cur_chunk,
                .adapt_state = adapt_state,
                .reprice_due = reprice_due,
                .vision_rows_consumed = options.vision_rows_before,
                .mtp_cache = mtp_cache,
                .mtp_position_base = mtp_position_base,
                .mtp_history_started = mtp_history_started,
                .dflash_ctx = dflash_ctx,
                .dfl_out_buf = dfl_out_buf,
                .dfl_cl = dfl_cl,
                .trace_enabled = trace_enabled,
                .chunk_peak = chunk_peak,
                .prefill_sw = prefill_sw,
            };
        }

        /// Forwards the next chunk of the prefix, at most `cap` rows of it (0 = its own width: the load's width beside
        /// a decoding request, `ModelConfig.interleave_prefill_chunk`). `.done` once the prefix is in and its end
        /// point is taken.
        pub fn step(self: *PrefillJob, cap: usize) !Step {
            std.debug.assert(self.phase != .finished and self.phase != .failed);
            errdefer self.phase = .failed;
            try self.checkCancelled();
            if (self.phase == .prefix_done) return .done;
            if (self.prompt_ids.len == 1) {
                self.phase = .prefix_done;
                return .done;
            }
            if (self.pos < self.loop_end) {
                try self.forwardChunk(cap);
                if (self.pos < self.loop_end) return .more;
                try self.checkCancelled();
            }
            try self.closePrefix();
            self.phase = .prefix_done;
            return .done;
        }

        /// Abandoned-request abort: the client disconnected and the conn thread flagged the slot.
        /// Salvages forwarded progress and captured SSM checkpoints when chunks have already run (`pos > 0`).
        fn checkCancelled(self: *PrefillJob) error{Cancelled}!void {
            const cf = self.options.cancel_flag orelse return;
            if (!cf.load(.acquire)) return;
            if (self.pos > 0) {
                if (self.options.cancelled_checkpoint_sink) |sink| {
                    sink.forwarded = self.ssm_cp_offset + self.pos;
                    if (self.ssm_checkpoints.items.len > 0) {
                        if (self.ctx.ssm_entries) |ents| {
                            prefix_arch.aux.commitQsaHistoryToLatest(self.ssm_checkpoints.items, ents, self.xfm.s) catch |err| {
                                log.warn("[hot-cache] cancelled prefill QSA handoff failed: {s} — committing without it\n", .{mlx.settledErrorName(err)});
                            };
                        }
                        if (self.ssm_checkpoints.toOwnedSlice(self.allocator)) |owned| {
                            sink.checkpoints = owned;
                            sink.alloc = self.allocator;
                        } else |_| {}
                    }
                }
            }
            return error.Cancelled;
        }

        /// Steps the prefix has left at its width, or at `cap` where that is narrower (0 = none): its chunks, one
        /// while it is not `.done` (and 1 when `.prefix_done` is waiting on its `finish()` unit).
        pub fn stepsLeft(self: *const PrefillJob, cap: usize) u32 {
            if (self.phase == .prefix_done) return 1;
            if (self.phase != .stepping) return 0;
            const rows = self.loop_end -| self.pos;
            const width = @max(if (cap > 0) @min(self.cur_chunk, cap) else self.cur_chunk, 1);
            return @intCast(@max(1, std.math.divCeil(usize, rows, width) catch 1));
        }

        /// Prices the next chunk's width where one is due: after a wide start, and at each boundary of a prefill
        /// whose owner prices (`InitOptions.width_priced`). The owner calls it right before the next step, once
        /// whatever it runs between two chunks has allocated. A narrower width is taken at once; a wider one waits
        /// for `confirmWiden`, which follows.
        pub fn repriceWidth(self: *PrefillJob, pricing: WidthPricing) !void {
            if (!self.reprice_due) return;
            self.reprice_due = false;
            const at = self.ssm_cp_offset + self.pos;
            self.adapt_state.room = try chunkRoom(self.xfm, &self.ctx, &self.xfm.config, at);
            const w = pricing.call(pricing.ctx, at, @intCast(self.cur_chunk), self.cap_adapt, &self.adapt_state);
            if (w == 0 or w == self.cur_chunk) return;
            // The first chunk starts at the arch's widest: nothing wider is priced for it.
            if (w < self.cur_chunk) mtp_plan.commitAdaptiveWidth(&self.cur_chunk, &self.adapt_state, w) else if (self.pos > 0) self.pending_widen = w;
        }

        pub fn confirmWiden(self: *PrefillJob, pricing: WidthPricing) void {
            const want = self.pending_widen;
            if (want == 0) return;
            self.pending_widen = 0;
            if (pricing.confirm(pricing.ctx, self.ssm_cp_offset + self.pos, want)) {
                mtp_plan.commitAdaptiveWidth(&self.cur_chunk, &self.adapt_state, want);
            } else {
                self.adapt_state.supporting = 0;
            }
        }

        fn forwardChunk(self: *PrefillJob, cap: usize) !void {
            const allocator = self.allocator;
            const xfm = self.xfm;
            const options = &self.options;
            const ctx = &self.ctx;
            // An MLX failure in a previous chunk latched instead of killing the process (#353);
            // abandon this request, keep the server. No checkpoint salvage: the state failed.
            try mlx.checkError();
            if (comptime @import("builtin").is_test) {
                // Every buffer the last chunk freed is returned once its passes complete.
                _ = mlx.mlx_synchronize(xfm.s);
                var active: usize = 0;
                _ = mlx.mlx_get_active_memory(&active);
                held_between_chunks_for_test = @max(held_between_chunks_for_test, active);
            }
            // Pick this chunk's end. Normal path: hit the configured chunk
            // size. Phase 1 path: if a checkpoint stride boundary lands
            // inside the would-be chunk, shrink the chunk so it ends
            // exactly on that boundary. That gives us an snapshot-point
            // every `stride` tokens without changing the model's seen
            // input — the forward result is identical to the unchunked
            // version because attention is causal and SSM/conv update
            // chunk-locally. Boundary alignment is in ABSOLUTE position
            // (pos + offset), so the saved snapshot list is correct for
            // the full prompt, not the truncated tail.
            const step_chunk = if (cap > 0) @min(self.cur_chunk, cap) else self.cur_chunk;
            const end = if (self.arch_request != null)
                prefix_arch.requestChunkEnd(self.pos, self.loop_end, step_chunk, self.ssm_cp_stride, self.ssm_cp_offset, self.width_is_adaptive)
            else
                prefill_plan.chunkEndFor(xfm.config.static_prefill_chunk != 0, self.pos, self.loop_end, step_chunk, self.want_ssm_cp, self.ssm_cp_stride, self.ssm_cp_offset, self.width_is_adaptive);
            if (self.has_vision) ctx.vision_splice_offset = self.vision_rows_consumed;
            // The model reads the next forward's Engram rows while this chunk runs: the next chunk, or the final span.
            if (prefix_arch.restorePointModel(xfm)) {
                const ahead_end = if (end < self.loop_end)
                    prefill_plan.chunkEndFor(xfm.config.static_prefill_chunk != 0, end, self.loop_end, step_chunk, self.want_ssm_cp, self.ssm_cp_stride, self.ssm_cp_offset, self.width_is_adaptive)
                else
                    self.prompt_ids.len;
                ctx.ahead_ids = self.ids_i32[end..ahead_end];
                ctx.prefill_rest = self.prompt_ids.len - end;
                // A narrower width can follow the owner's step-down at this boundary, never below the ladder's floor.
                const floor: usize = if (self.adapt_chunked and options.width_priced) @min(self.cap_adapt, prefill_plan.PREFILL_CHUNK_FLOOR) else std.math.maxInt(usize);
                ctx.ahead_min_rows = if (options.skip_unread_tails and end < self.loop_end) @min(ahead_end - end, floor) else 0;
                ctx.holds_point = self.want_ssm_cp and self.cp_grid > 0 and (end + self.ssm_cp_offset) % self.cp_grid == 0;
            }
            defer ctx.ahead_ids = &.{};
            defer ctx.prefill_rest = 0;
            defer ctx.ahead_min_rows = 0;
            defer ctx.holds_point = false;
            const chunk_len: c_int = @intCast(end - self.pos);
            const chunk_shape = [_]c_int{ 1, chunk_len };
            const chunk_input = try idsArray(xfm, @ptrCast(&self.ids_i32[self.pos]), &chunk_shape);
            defer _ = mlx.mlx_array_free(chunk_input);

            const chunk_start_ns = if (self.trace_enabled) self.prefill_sw.read() else 0;
            var chunk_hidden_all = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(chunk_hidden_all);
            if (self.dflash_active) {
                for (self.dfl_out_buf) |*a| a.* = mlx.mlx_array_new();
                ctx.capture_layers = &self.dfl_cl;
            }
            defer if (self.dflash_active) {
                ctx.capture_layers = null;
            };
            errdefer if (self.dflash_active) {
                for (self.dfl_out_buf) |a| _ = mlx.mlx_array_free(a);
            };
            // No row of a chunk before the tail is sampled: MLX never evaluates its logits, an eager engine would.
            ctx.skip_lm_head = true;
            defer ctx.skip_lm_head = false;
            const chunk_logits = if (self.mtp_active) blk: {
                var last_unused = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(last_unused);
                break :blk try xfm.forwardWithCaptureAll(ctx, chunk_input, &last_unused, &chunk_hidden_all);
            } else try xfm.forwardWith(ctx, chunk_input);
            _ = mlx.mlx_array_free(chunk_logits);
            if (self.dflash_active) {
                ctx.capture_layers = null;
                try dflash_mod.appendContext(options.dflash.?, &self.dflash_ctx.?, self.dfl_out_buf, self.ssm_cp_offset + self.pos);
                for (self.dfl_out_buf) |*a| {
                    _ = mlx.mlx_array_free(a.*);
                    a.* = .{ .ctx = null };
                }
            }
            if (self.trace_enabled) {
                const dt = self.prefill_sw.read() - chunk_start_ns;
                self.chunked_ns += dt;
                log.debug(
                    "  [prefill-trace] chunk pos={d} end={d} width={d} ms={d}\n",
                    .{ self.pos, end, end - self.pos, dt / std.time.ns_per_ms },
                );
            }

            // MTP history for this chunk: hiddens [pos, end) pair with
            // tokens [pos+1, end+1) — prompt_ids[end] always exists since
            // the chunk loop spans [0, prefix_len) and prompt_ids has
            // prefix_len + 1 entries.
            if (self.mtp_active) {
                if (!self.mtp_history_started) {
                    std.debug.assert(self.mtp_cache.?.step() == 0);
                    self.mtp_position_base = self.ssm_cp_offset + self.pos;
                    self.mtp_history_started = true;
                }
                const mtp_mrope_ctx: ?mtp_mod.MropeContext = if (arch_state.mropeOf(&ctx.arch_ctx)) |positions| .{
                    .pos = positions.pos,
                    .total = positions.total,
                    .delta = positions.delta,
                    .base = self.mtp_position_base,
                } else null;
                try options.mtp.?.appendHistory(
                    xfm,
                    &self.mtp_cache.?,
                    self.prompt_ids[self.pos + 1 .. end + 1],
                    chunk_hidden_all,
                    @intCast(self.mtp_cache.?.step()),
                    mtp_mrope_ctx,
                    allocator,
                );
            }

            // Eval KV cache — materializes this chunk's K/V, frees activation graph
            const eval_start_ns = if (self.trace_enabled) self.prefill_sw.read() else 0;
            {
                const host = mlx.engine.enter(xfm.outStream());
                defer host.end();
                const eval_vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(eval_vec);
                for (ctx.cache.entries) |*entry| {
                    if (!entry.initialized) continue;
                    _ = mlx.mlx_vector_array_append_value(eval_vec, entry.keys.array);
                    _ = mlx.mlx_vector_array_append_value(eval_vec, entry.values.array);
                }
                if (chunk_hidden_all.ctx != null) {
                    _ = mlx.mlx_vector_array_append_value(eval_vec, chunk_hidden_all);
                }
                // Materialize this chunk's MTP history entries alongside
                // the trunk KV so the chunk's activation graph (incl. the
                // full-hidden capture) can be freed before the next chunk.
                // MiMo's last chunk leaves its heads' catch-up to the first draft chain,
                // which runs after the scheduler streams t1.
                if (self.mtp_cache) |*mc| if (!mc.rebuiltFromTail() or end < self.loop_end) mc.appendEvalArrays(eval_vec);
                // Same discipline for the DFlash context appended above.
                if (self.dflash_ctx) |*dc| dc.appendEvalArrays(eval_vec);
                // Every chunk materializes the state it wrote, checkpointing or not: a snapshot then holds a concrete
                // tensor (a lazy one re-ran the last chunk's GDN scan, -4% on an 8K 27B prefill), and no state keeps
                // the chunk's graph and inputs alive into the next.
                if (ctx.ssm_entries) |entries| for (entries) |*ssm| {
                    if (ssm.initialized) @import("ssm_cache.zig").appendEvalArrays(eval_vec, ssm);
                };
                // A chunk that left nothing to materialize asks for no eval.
                if (mlx.mlx_vector_array_size(eval_vec) > 0) try mlx.check(mlx.mlx_eval(eval_vec));
            }
            if (prefill_plan.clearsPoolAfterChunk(mlx.engine.isStream(xfm.outStream()), end >= self.loop_end)) clearPool(xfm);
            if (self.trace_enabled) {
                const eval_dt = self.prefill_sw.read() - eval_start_ns;
                self.eval_ns += eval_dt;
                var mem_buf: [256]u8 = undefined;
                const line = formatPrefillMemLine(&mem_buf, self.pos, end, eval_dt / std.time.ns_per_ms, prefillMem());
                log.debug("{s}", .{line});
                // The next line's peak is then its own chunk's: what a transient bill is fitted to.
                if (self.chunk_peak) gpu_mem.resetPeak();
            }

            // This chunk's latch, read before anything persists it, snapshots it or yields
            // the thread: Metal returns zeros before it aborts, so a later read let the
            // write-through index garbage and a co-tenant decode eat the latch.
            try mlx.checkError();

            // Phase 1: snapshot SSM state at stride-aligned boundaries.
            // We snapshot AFTER the eval above so the underlying buffers
            // are realized; the snapshot is just a refcount-share of the
            // already-resident state.
            const abs_end_for_cp2 = end + self.ssm_cp_offset;
            if (self.want_ssm_cp and self.cp_grid > 0 and abs_end_for_cp2 % self.cp_grid == 0 and prefix_arch.restorableCheckpoint(self.arch_request, abs_end_for_cp2)) {
                const cp = try capturePrefillCheckpoint(allocator, xfm, ctx, self.arch_request, abs_end_for_cp2, options.write_through_hook != null);
                self.ssm_checkpoints.append(allocator, cp) catch |e| {
                    var doomed = cp;
                    doomed.deinit(allocator);
                    return e;
                };
                self.ssm_cp_peak = @max(self.ssm_cp_peak, @as(u32, @intCast(self.ssm_checkpoints.items.len)));
                // The head's own QSA leftover at this position: its ring is 32 rows and
                // the clamp back to this checkpoint comes a whole generated tail later.
                if (self.mtp_active) {
                    self.mtp_cache.?.activate();
                }
                if (self.mtp_active) arch_state.markHeadCheckpointLogged(xfm, abs_end_for_cp2 -| self.mtp_position_base);
                // Thin the interior, never the oldest (#330): drop-oldest survivors covered only
                // the last `max * stride` tokens and left no affordable trim point.
                prefill_plan.thinHeldCheckpoints(allocator, &self.ssm_checkpoints, options.ssm_checkpoint_max, self.cp_thin);
            }

            if (self.vision_chunked) {
                self.vision_rows_consumed += prefill_plan.countSpliceRows(
                    self.ids_i32[self.pos..end],
                    xfm.config.image_token_id,
                    xfm.config.video_token_id,
                );
            }
            self.pos = end;
            self.n_chunks += 1;
            // Publish progress once per chunk — same cadence discipline as
            // the live-token gauge (once per decode tick), never per token.
            if (options.prefill_computed) |c| c.* = @intCast(self.pos);
            if (options.prefill_progress_abs) |p| p.store(@intCast(self.pos + self.ssm_cp_offset), .monotonic);
            if (options.prefill_progress_ms) |p| p.store(self.prefill_sw.read() / std.time.ns_per_ms, .monotonic);
            if (options.prefill_wake) |w| w.call(w.ctx);
            // Persist this chunk now: the KV bytes for [0, pos) are final.
            if (options.write_through_hook) |wt| {
                wt.call(wt.ctx, self.pos + self.ssm_cp_offset, self.ssm_checkpoints.items, self.pos == self.loop_end);
            }
            // The next chunk's width is priced at this boundary, after the `mlx_clear_cache` (steady state).
            self.reprice_due = options.width_priced and self.adapt_chunked and self.pos < self.loop_end;
        }

        fn closePrefix(self: *PrefillJob) !void {
            const allocator = self.allocator;
            const xfm = self.xfm;
            const options = &self.options;
            const ctx = &self.ctx;
            try mlx.checkError();
            // One line per request when the width moved.
            if (self.adapt_state.transitions > 0) {
                log.info("[prefill] adaptive: {d} chunks, width {d}..{d}, {d} change(s)\n", .{
                    self.n_chunks,
                    self.adapt_state.width_min,
                    self.adapt_state.width_max,
                    self.adapt_state.transitions,
                });
            }

            // Phase 1: always-on snapshot at the post-prefill position
            // (= prefix_len, i.e., prompt_ids.len - 1). The stride loop
            // captures snapshots at [stride, 2*stride, ...]; this final
            // capture covers the most common warm-path case where the next
            // turn's prompt fully matches turn-1's prompt and matched lands
            // at prompt_ids.len. Without this, a stride=256 setup with a
            // 750-token prompt could only restore at position 512 (losing
            // ~234 tokens of potential reuse to the next stride boundary).
            // With it, the cache restores to position 749 (~99% of the
            // prompt) and only the last token + new tail re-forwards.
            // Skipped on `prompt_ids.len == 1` (no prefill chunks ran).
            if (self.want_ssm_cp and self.loop_end > 0) {
                // The snapshot sits at the chunk loop's end — snapshot_backoff
                // tokens BEFORE the prompt end, where the next turn's prefix
                // match can actually reach it (the template's generation
                // suffix renders differently in history, so a match always
                // falls a few tokens short of the full prompt).
                const final_abs = self.loop_end + self.ssm_cp_offset;
                // Skip if we already captured at this exact position (the
                // chunked loop would have done so when loop_end happens
                // to be a stride multiple).
                const already_have = self.ssm_checkpoints.items.len > 0 and
                    self.ssm_checkpoints.items[self.ssm_checkpoints.items.len - 1].pos == final_abs;
                if (!already_have and prefix_arch.restorableCheckpoint(self.arch_request, final_abs)) {
                    // SSM state is already materialized — the chunked loop
                    // evaluated it at every chunk boundary. The final chunk
                    // may have been a stride-aligned one (already evaluated)
                    // or a partial tail (also evaluated). The snapshot is a
                    // cheap refcount-share.
                    const cp = try capturePrefillCheckpoint(allocator, xfm, ctx, self.arch_request, final_abs, options.write_through_hook != null);
                    self.ssm_checkpoints.append(allocator, cp) catch |e| {
                        var doomed = cp;
                        doomed.deinit(allocator);
                        return e;
                    };
                    // DeepSeek's shared point leaves before the final span appends to the rows it views.
                    if (prefix_arch.restorePointModel(xfm)) if (options.write_through_hook) |wt| wt.call(wt.ctx, final_abs, self.ssm_checkpoints.items, true);
                    self.ssm_cp_peak = @max(self.ssm_cp_peak, @as(u32, @intCast(self.ssm_checkpoints.items.len)));
                    // The head's own QSA leftover at this position: its ring is 32 rows and
                    // the clamp back to this checkpoint comes a whole generated tail later.
                    if (self.mtp_active) {
                        self.mtp_cache.?.activate();
                    }
                    if (self.mtp_active) arch_state.markHeadCheckpointLogged(xfm, final_abs -| self.mtp_position_base);
                    prefill_plan.thinHeldCheckpoints(allocator, &self.ssm_checkpoints, options.ssm_checkpoint_max, self.cp_thin);
                }
            }
        }

        /// Forwards the final span and samples the first token. The Generator owns the prompt copy, the restore points
        /// and the draft state from here.
        pub fn finish(self: *PrefillJob) !Generator {
            std.debug.assert(self.phase == .prefix_done);
            errdefer self.phase = .failed;
            const allocator = self.allocator;
            const xfm = self.xfm;
            const options = &self.options;
            const ctx = &self.ctx;
            // Chunked vision: the final-span forward continues the row scatter
            // where the chunk loop left it (an image ending in the final span
            // otherwise re-splices from row 0). One-shot engagement line — the
            // silent-no-op class.
            if (self.has_vision) {
                ctx.vision_splice_offset = self.vision_rows_consumed;
                if (self.vision_chunked and self.n_chunks > 1) log.debug("[vision] chunked prefill: {d} chunks, {d} placeholder rows consumed\n", .{ self.n_chunks, self.vision_rows_consumed });
            }

            // Process the final span — the last token, plus (under SSM
            // checkpointing) the snapshot-backoff tail held back from the chunk
            // loop. One forward, one weight sweep, logits sliced to the last
            // position so every consumer sees the classic [1, 1, V] shape.
            const tail_len: usize = self.prompt_ids.len - self.final_start;
            const last_shape = [_]c_int{ 1, @as(c_int, @intCast(tail_len)) };
            const last_input = try idsArray(xfm, @ptrCast(&self.ids_i32[self.final_start]), &last_shape);
            defer _ = mlx.mlx_array_free(last_input);

            // The MTP head needs the post-final-norm hidden as its first-step h_prev.
            // `forwardWithCapture` captures the LAST position regardless of span
            // length. When the span holds backed-off tokens the head's history must
            // also cover them (a hole right before the generation point is
            // acceptance-critical), so capture ALL positions and append.
            const need_capture = self.mtp_active;
            var captured_hidden: mlx.mlx_array = mlx.mlx_array_new();
            var has_captured_hidden = false;
            // A forward that fails may already have written the capture.
            errdefer _ = mlx.mlx_array_free(captured_hidden);
            const last_start_ns = if (self.trace_enabled) self.prefill_sw.read() else 0;
            const tail_mtp_capture = self.mtp_active and tail_len > 1;
            var tail_hidden_all = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(tail_hidden_all);
            // DFlash context for the tail span (rides ctx into all three forward
            // arms below; the forwardWithCapture* wrappers only override
            // capture_hidden/_all).
            if (self.dflash_active) {
                for (self.dfl_out_buf) |*a| a.* = mlx.mlx_array_new();
                ctx.capture_layers = &self.dfl_cl;
            }
            defer if (self.dflash_active) {
                ctx.capture_layers = null;
            };
            errdefer if (self.dflash_active) {
                for (self.dfl_out_buf) |a| _ = mlx.mlx_array_free(a);
            };
            const raw_logits = if (tail_mtp_capture) blk: {
                has_captured_hidden = true;
                break :blk try xfm.forwardWithCaptureAll(ctx, last_input, &captured_hidden, &tail_hidden_all);
            } else if (need_capture) blk: {
                has_captured_hidden = true;
                break :blk try xfm.forwardWithCapture(ctx, last_input, &captured_hidden);
            } else try xfm.forwardWith(ctx, last_input);
            if (options.prefill_progress_abs) |p| p.store(@intCast(self.prompt_ids.len + self.ssm_cp_offset), .monotonic);
            if (options.prefill_progress_ms) |p| p.store(self.prefill_sw.read() / std.time.ns_per_ms, .monotonic);
            // The prefill's last logits are this function's until a path frees them or hands them to the Generator.
            var held = raw_logits;
            errdefer if (held.ctx != null) {
                _ = mlx.mlx_array_free(held);
            };
            // History entries for the held-back span: (hidden[j], token[j+1]) for
            // j in [final_start, prefix_len) — same pairing as the chunk loop.
            // The last row's pair (hidden[last], t1) is appended by the first
            // nextMtp round, exactly as before.
            if (tail_mtp_capture) {
                if (!self.mtp_history_started) {
                    std.debug.assert(self.mtp_cache.?.step() == 0);
                    self.mtp_position_base = self.ssm_cp_offset + self.final_start;
                    self.mtp_history_started = true;
                }
                var tail_hist_hidden = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(tail_hist_hidden);
                const all_shape = mlx.getShape(tail_hidden_all);
                const start = [_]c_int{ 0, 0, 0 };
                const stop = [_]c_int{ all_shape[0], @intCast(tail_len - 1), all_shape[2] };
                const strides = [_]c_int{ 1, 1, 1 };
                try mlx.check(mlx.mlx_slice(&tail_hist_hidden, tail_hidden_all, &start, 3, &stop, 3, &strides, 3, xfm.s));
                const tail_mrope_ctx: ?mtp_mod.MropeContext = if (arch_state.mropeOf(&ctx.arch_ctx)) |positions| .{
                    .pos = positions.pos,
                    .total = positions.total,
                    .delta = positions.delta,
                    .base = self.mtp_position_base,
                } else null;
                try options.mtp.?.appendHistory(
                    xfm,
                    &self.mtp_cache.?,
                    self.prompt_ids[self.final_start + 1 .. self.prompt_ids.len],
                    tail_hist_hidden,
                    @intCast(self.mtp_cache.?.step()),
                    tail_mrope_ctx,
                    allocator,
                );
            }
            if (self.dflash_active) {
                ctx.capture_layers = null;
                try dflash_mod.appendContext(options.dflash.?, &self.dflash_ctx.?, self.dfl_out_buf, self.ssm_cp_offset + self.final_start);
                for (self.dfl_out_buf) |*a| {
                    _ = mlx.mlx_array_free(a.*);
                    a.* = .{ .ctx = null };
                }
            }
            // Slice to the last position when the span is longer than one token,
            // so downstream sampling/grammar paths see the classic shape.
            const logits = if (tail_len == 1) raw_logits else blk: {
                defer _ = mlx.mlx_array_free(raw_logits);
                held = .{ .ctx = null };
                const lshape = mlx.getShape(raw_logits);
                const glue = try arch_cooler.beginGlue(xfm);
                errdefer glue.abort();
                var sliced = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(sliced);
                const start = [_]c_int{ 0, lshape[1] - 1, 0 };
                const stop = [_]c_int{ lshape[0], lshape[1], lshape[2] };
                const strides = [_]c_int{ 1, 1, 1 };
                try mlx.check(mlx.mlx_slice(&sliced, raw_logits, &start, 3, &stop, 3, &strides, 3, xfm.outStream()));
                try glue.keep(&sliced);
                try glue.end();
                break :blk sliced;
            };
            held = logits;
            if (self.trace_enabled) {
                const last_ns = self.prefill_sw.read() - last_start_ns;
                const total_ns = self.prefill_sw.read();
                const ms = std.time.ns_per_ms;
                log.debug(
                    "  [prefill-trace] tokens={d} chunks={d} chunk_size={d} chunk_widths={d}..{d} chunked={d}ms eval={d}ms last_token={d}ms total={d}ms{s}\n",
                    .{
                        self.prompt_ids.len,
                        self.n_chunks,
                        self.prefill_chunk,
                        self.adapt_state.width_min,
                        self.adapt_state.width_max,
                        self.chunked_ns / ms,
                        self.eval_ns / ms,
                        last_ns / ms,
                        total_ns / ms,
                        if (need_capture) " [capture-hidden]" else "",
                    },
                );
            }

            // Constrained generation skips the lazy first-sample fast path: we cannot
            // sample the first token until we have applied the grammar mask, and we
            // cannot pipeline because grammar advancement depends on the realized id.
            if (self.sampling.constraint != null) {
                // Grammar-constrained requests never speculate; release the MTP
                // history cache / DFlash context if dispatch enabled them anyway.
                if (self.mtp_cache) |*mc| {
                    mc.deinit();
                    self.mtp_cache = null;
                }
                if (self.dflash_ctx) |*dc| {
                    dc.deinit();
                    self.dflash_ctx = null;
                }
                var gen = Generator{
                    .opts = self.round_opts,
                    .xfm = xfm,
                    .model_has_mtp = options.model_has_mtp,
                    .ctx = ctx.*,
                    .tok = self.tok,
                    .next_token_id = 0,
                    .step = 0,
                    .max_tokens = self.max_tokens,
                    .sampling = self.sampling,
                    .prompt_tokens = @intCast(self.prompt_ids.len),
                    .completion_tokens = 0,
                    .finish_reason = "length",
                    .done = false,
                    .eos_token_ids = self.eos_token_ids,
                    .generated_ids = std.ArrayList(u32).empty,
                    .timeout_ns = 0,
                    .timer = io_util.Stopwatch.init(self.io),
                    .last_hidden = if (has_captured_hidden) captured_hidden else mlx.mlx_array_new(),
                    .has_last_hidden = has_captured_hidden,
                    .prompt_ids_owned = self.prompt_owned.?,
                    .prompt_ids_alloc = allocator,
                    .prng = std.Random.DefaultPrng.init(self.sampling.seed orelse @intCast(std.Io.Timestamp.now(self.io, .real).toMilliseconds())),
                    .drafter_on = options.drafter_enabled and drafter_rows.eligible(self.sampling),
                    .drafter_diag = arch_drafter_rounds.drafterDiag(xfm),
                    .drafter_policy = drafter_rows.Policy.init(depth_bounds.active, arch_drafter_rounds.stageBlock(xfm)),
                };
                gen.pending = .{ .logits = logits };
                held = .{ .ctx = null };
                self.handOver(&gen);
                return gen;
            }

            // A forced tool call decides each successor after its predecessor is
            // known, which no draft path does: drafts never start for it.
            if (self.sampling.call_force != null) {
                if (self.mtp_cache) |*mc| {
                    mc.deinit();
                    self.mtp_cache = null;
                }
                if (self.dflash_ctx) |*dc| {
                    dc.deinit();
                    self.dflash_ctx = null;
                }
            }

            // DFlash / MTP path: sample synchronously and DO NOT
            // pre-forward the sampled token. The first nextDflash /
            // nextMtp call needs the cache at exactly prompt_len (last prompt
            // token forwarded; first sampled token deferred). The lazy
            // pre-forward path below would over-advance the cache and corrupt
            // every verify forward.
            if (self.sampling.call_force == null and (self.mtp_active or self.dflash_active)) {
                const sample_lazy = try firstSample(xfm, logits, self.sampling);
                defer _ = mlx.mlx_array_free(sample_lazy);
                _ = mlx.mlx_array_free(logits);
                held = .{ .ctx = null };
                try mlx.check(mlx.mlx_array_eval(sample_lazy));
                var first_val: i32 = 0;
                try mlx.check(mlx.mlx_array_item_int32(&first_val, sample_lazy));

                if (self.native_dflash) try drafter.reserveNativeDflash(&xfm.config, ctx.*, &self.dflash_ctx.?, self.max_tokens, xfm.s);
                var native_window: ?SpecWindow = if (self.native_dflash and self.want_ssm_cp) .{ .snapshot = try self.dflash_ctx.?.cache.snapshot(), .base_pos = self.dflash_ctx.?.base_pos } else null;
                errdefer if (native_window) |*w| w.snapshot.deinit();
                const mtp_cost_profile: mtp_mod.MtpCostProfile = if (self.mtp_active)
                    options.mtp.?.costProfile(xfm, ctx.cache.config)
                else
                    .generic;
                const dflash_bs: u32 = if (self.dflash_active)
                    (if (options.dflash_block_size > 0) options.dflash_block_size else options.dflash.?.config.block_size)
                else if (options.dflash_block_size > 0)
                    options.dflash_block_size
                else
                    0;
                const mtp_cap = resolveMtpDepthCapForProfile(options.mtp_depth, mtp_cost_profile);
                var gen = Generator{
                    .opts = self.round_opts,
                    .xfm = xfm,
                    .model_has_mtp = options.model_has_mtp,
                    .ctx = ctx.*,
                    .tok = self.tok,
                    .next_token_id = @intCast(first_val),
                    .step = 0,
                    .max_tokens = self.max_tokens,
                    .sampling = blk: {
                        var sp = self.sampling;
                        sp.draw = 1; // t1 above was draw 0
                        break :blk sp;
                    },
                    .prompt_tokens = @intCast(self.prompt_ids.len),
                    .completion_tokens = 0,
                    .finish_reason = "length",
                    .done = false,
                    .eos_token_ids = self.eos_token_ids,
                    .generated_ids = std.ArrayList(u32).empty,
                    .timeout_ns = 0,
                    .timer = io_util.Stopwatch.init(self.io),
                    .last_hidden = if (need_capture) captured_hidden else mlx.mlx_array_new(),
                    .has_last_hidden = need_capture,
                    .prng = std.Random.DefaultPrng.init(self.sampling.seed orelse @intCast(std.Io.Timestamp.now(self.io, .real).toMilliseconds())),
                    .prompt_ids_owned = self.prompt_owned.?,
                    .prompt_ids_alloc = allocator,
                    .drafter_block_size = options.drafter_block_size,
                    .dflash = if (self.dflash_active) options.dflash else null,
                    .dflash_ctx = self.dflash_ctx,
                    .native_dflash = self.native_dflash,
                    .native_prefill_window = native_window,
                    .dflash_block_size = dflash_bs,
                    .mtp = if (self.mtp_active) options.mtp else null,
                    .mtp_cache = self.mtp_cache,
                    .mtp_position_base = self.mtp_position_base,
                    .mtp_depth = mtp_cap,
                    .mtp_depth_free = if (xfm.spec.mtp_depth_free != 0) xfm.spec.mtp_depth_free else mtpDepthCapFree(options.mtp_depth),
                    .mtp_ev_costs = mtpEvCostsForProfile(mtp_cost_profile),
                    // Start at the floor (depth 1 by default) and climb with evidence:
                    // the cheap depth is the safe default (1.11x on cold/creative
                    // content), and hot workloads promote within ~8 rounds.
                    .mtp_depth_current = depth_bounds.floorFor(depth_bounds.active, mtp_cap),
                };
                self.mtp_cache = null; // ownership transferred to the Generator
                self.dflash_ctx = null; // ownership transferred to the Generator
                native_window = null;
                // `pending` left empty — the lazy pipeline is
                // skipped under drafter / MTP. The speculative `next*` paths
                // drive every subsequent step with predictable cache offset.
                self.handOver(&gen);
                return gen;
            }

            // Phase 2: scheduler-managed slots ask init to sample t1 synchronously
            // and skip the lazy pre-forward. Cache lands at prompt_len with t1 NOT
            // in cache — matches `forwardBatchedDecode`'s expectation and
            // the drafter init path's invariant. Generator.next's transition
            // shim handles the bootstrap on the first decode tick.
            if (options.skip_lazy_preforward or options.drafter_enabled) {
                const sample_lazy = try firstSample(xfm, logits, self.sampling);
                defer _ = mlx.mlx_array_free(sample_lazy);
                try mlx.check(mlx.mlx_array_eval(sample_lazy));
                var first_val: i32 = 0;
                try mlx.check(mlx.mlx_array_item_int32(&first_val, sample_lazy));
                var pending_lp: ?TokenLogprob = if (options.top_logprobs) |lp_k|
                    try computeTokenLogprob(allocator, logits, xfm.outStream(), @intCast(first_val), lp_k, self.tok.definedVocabSize())
                else
                    null;
                errdefer if (pending_lp) |lp| lp.deinit(allocator);
                _ = mlx.mlx_array_free(logits);
                held = .{ .ctx = null };

                var gen = Generator{
                    .opts = self.round_opts,
                    .xfm = xfm,
                    .model_has_mtp = options.model_has_mtp,
                    .ctx = ctx.*,
                    .tok = self.tok,
                    .next_token_id = @intCast(first_val),
                    .step = 0,
                    .max_tokens = self.max_tokens,
                    .sampling = blk: {
                        var sp = self.sampling;
                        sp.draw = 1; // t1 above was draw 0
                        break :blk sp;
                    },
                    .prompt_tokens = @intCast(self.prompt_ids.len),
                    .completion_tokens = 0,
                    .finish_reason = "length",
                    .done = false,
                    .eos_token_ids = self.eos_token_ids,
                    .generated_ids = std.ArrayList(u32).empty,
                    .timeout_ns = 0,
                    .timer = io_util.Stopwatch.init(self.io),
                    .last_hidden = if (has_captured_hidden) captured_hidden else mlx.mlx_array_new(),
                    .has_last_hidden = has_captured_hidden,
                    .prng = std.Random.DefaultPrng.init(self.sampling.seed orelse @intCast(std.Io.Timestamp.now(self.io, .real).toMilliseconds())),
                    .prompt_ids_owned = self.prompt_owned.?,
                    .prompt_ids_alloc = allocator,
                    .drafter_on = options.drafter_enabled and drafter_rows.eligible(self.sampling),
                    .drafter_diag = arch_drafter_rounds.drafterDiag(xfm),
                    .drafter_policy = drafter_rows.Policy.init(depth_bounds.active, arch_drafter_rounds.stageBlock(xfm)),
                    .top_logprobs = options.top_logprobs,
                    .pending_logprob = pending_lp,
                };
                pending_lp = null;
                self.handOver(&gen);
                return gen;
            }

            // Regular path: sample first token lazily, then build the next forward pass
            const lazy_token = try firstSample(xfm, logits, self.sampling);
            defer _ = mlx.mlx_array_free(lazy_token);

            const next_logits = try lazyForward(xfm, ctx, lazy_token, ctx.argmax_only);
            errdefer _ = mlx.mlx_array_free(next_logits);

            // Async-eval the decode pipeline (single-token graphs, much smaller)
            {
                const host = mlx.engine.enter(xfm.outStream());
                defer host.end();
                const eval_vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(eval_vec);
                _ = mlx.mlx_vector_array_append_value(eval_vec, lazy_token);
                _ = mlx.mlx_vector_array_append_value(eval_vec, next_logits);
                _ = mlx.mlx_async_eval(eval_vec);
            }

            // Sync to get the first token value
            try mlx.check(mlx.mlx_array_eval(lazy_token));
            var val: i32 = 0;
            try mlx.check(mlx.mlx_array_item_int32(&val, lazy_token));
            _ = mlx.mlx_array_free(logits);
            held = .{ .ctx = null };

            var gen = Generator{
                .opts = self.round_opts,
                .xfm = xfm,
                .model_has_mtp = options.model_has_mtp,
                .ctx = ctx.*,
                .tok = self.tok,
                .next_token_id = @intCast(val),
                .step = 0,
                .max_tokens = self.max_tokens,
                .sampling = blk: {
                    var sp = self.sampling;
                    sp.draw = 1; // t1 above was draw 0
                    break :blk sp;
                },
                .prompt_tokens = @intCast(self.prompt_ids.len),
                .completion_tokens = 0,
                .finish_reason = "length",
                .done = false,
                .eos_token_ids = self.eos_token_ids,
                .generated_ids = std.ArrayList(u32).empty,
                .timeout_ns = 0,
                .timer = io_util.Stopwatch.init(self.io),
                .last_hidden = if (has_captured_hidden) captured_hidden else mlx.mlx_array_new(),
                .has_last_hidden = has_captured_hidden,
                .prng = std.Random.DefaultPrng.init(self.sampling.seed orelse @intCast(std.Io.Timestamp.now(self.io, .real).toMilliseconds())),
                .prompt_ids_owned = self.prompt_owned.?,
                .prompt_ids_alloc = allocator,
            };

            gen.pending = .{ .logits = next_logits };

            self.handOver(&gen);
            return gen;
        }

        /// Gives `g`, which `finish` built around the prompt copy, the restore points too. Every path of `finish`
        /// calls this once before it returns, so `deinit` frees neither.
        fn handOver(self: *PrefillJob, g: *Generator) void {
            g.ssm_checkpoints = self.ssm_checkpoints;
            g.ssm_cp_peak = self.ssm_cp_peak;
            g.ssm_checkpoint_alloc = self.allocator;
            self.ssm_checkpoints = .empty;
            self.prompt_owned = null;
            self.phase = .finished;
        }

        pub fn deinit(self: *PrefillJob) void {
            const allocator = self.allocator;
            if (self.dfl_out_buf.len > 0) {
                allocator.free(self.dfl_out_buf);
                self.dfl_out_buf = &.{};
                self.dfl_cl = .{ .ids = &.{}, .out = &.{} };
            }
            if (self.dflash_ctx) |*dc| {
                dc.deinit();
                self.dflash_ctx = null;
            }
            if (self.mtp_cache) |*mc| {
                mc.deinit();
                self.mtp_cache = null;
            }
            for (self.ssm_checkpoints.items) |*cp| cp.deinit(allocator);
            self.ssm_checkpoints.deinit(allocator);
            self.ssm_checkpoints = .empty;
            if (self.prompt_owned) |owned| {
                allocator.free(owned);
                self.prompt_owned = null;
            }
            if (self.ids_i32.len > 0) {
                allocator.free(self.ids_i32);
                self.ids_i32 = &.{};
            }
            self.phase = .finished;
        }
    };

    pub fn initWithOptions(
        io: std.Io,
        allocator: std.mem.Allocator,
        xfm: *Trunk,
        tok: *const Tokenizer,
        prompt_ids: []const u32,
        max_tokens: u32,
        sampling_in: sampler.SamplingParams,
        eos_token_ids: []const u32,
        options_in: InitOptions,
    ) !Generator {
        return initPricingWidth(io, allocator, xfm, tok, prompt_ids, max_tokens, sampling_in, eos_token_ids, options_in, null);
    }

    /// A whole prefill whose every chunk's width `pricing` prices, as the scheduler's loop does between two steps.
    pub fn initPricingWidth(
        io: std.Io,
        allocator: std.mem.Allocator,
        xfm: *Trunk,
        tok: *const Tokenizer,
        prompt_ids: []const u32,
        max_tokens: u32,
        sampling_in: sampler.SamplingParams,
        eos_token_ids: []const u32,
        options_in: InitOptions,
        pricing: ?WidthPricing,
    ) !Generator {
        var options = options_in;
        options.width_priced = pricing != null;
        var job = try PrefillJob.init(io, allocator, xfm, tok, prompt_ids, max_tokens, sampling_in, eos_token_ids, options);
        defer job.deinit();
        while (true) {
            if (pricing) |p| {
                try job.repriceWidth(p);
                job.confirmWiden(p);
            }
            if (try job.step(0) == .done) break;
        }
        return job.finish();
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

    pub fn deinit(self: *Generator, allocator: std.mem.Allocator) void {
        if (group_planner.enabled() and self.mtp_planner_owned) log.info("[mtp-planner-stats] tokens={d} plain={d} prime={d} spec={d} probes={d} max_gap_ms={d:.2} recovery={d}\n", .{ self.completion_tokens, self.mtp_planner_plain_ticks, self.mtp_planner_prime_ticks, self.mtp_planner_spec_rounds, self.mtp_planner_probes, self.mtp_planner_max_gap_ms, self.mtp_planner_recovery.rounds });
        self.dropPending();
        if (self.pending_logprob) |lp| {
            lp.deinit(allocator);
            self.pending_logprob = null;
        }
        for (self.token_logprobs.items) |lp| lp.deinit(allocator);
        self.token_logprobs.deinit(allocator);
        self.drafter_masks.deinit(allocator);
        if (self.has_last_hidden) {
            _ = mlx.mlx_array_free(self.last_hidden);
            self.has_last_hidden = false;
        }
        if (self.prompt_ids_alloc) |a| {
            a.free(self.prompt_ids_owned);
            self.prompt_ids_owned = &.{};
            self.prompt_ids_alloc = null;
        }
        arch_state.markTablesStale(self.xfm);
        if (self.mtp_cache) |*mc| {
            mc.deinit();
            self.mtp_cache = null;
        }
        if (self.dflash_ctx) |*dc| {
            dc.deinit();
            self.dflash_ctx = null;
        }
        if (self.native_prefill_window) |*w| {
            w.snapshot.deinit();
            self.native_prefill_window = null;
        }
        if (self.mtp_hist_stash) |*st| {
            st.deinit();
            self.mtp_hist_stash = null;
        }
        if (self.mtp_pre_draft) |*pd| {
            pd.deinit(allocator);
            self.mtp_pre_draft = null;
        }
        if (self.mtp_lookup_idx) |*idx| {
            idx.deinit();
            self.mtp_lookup_idx = null;
        }
        // Publish the EV surface for the next request's seed.
        // Only healthy runs qualify — a runtime-disabled or barely-sampled
        // run would poison the next request's plans (inference thread only,
        // same discipline as every other head-state write).
        if (self.mtp) |head| {
            // A pinned-depth run never consulted the EV plan, so its surface
            // is not one the controller chose — publishing it would hand a
            // later ordinary request a diagnostic's numbers.
            if (mtpAdaptiveEnabled() and mtpPinnedDepth() == null and
                !self.spec_disabled_runtime and self.mtp_attempted >= 8 and
                (!group_planner.enabled() or !self.mtp_planner_owned))
            {
                head.setEvSeed(self.mtp_ev_accept, self.mtp_ev_m_lo_prev);
            }
        }
        // Free any SSM checkpoints the caller didn't claim. Each layer-slice
        // was allocated by `ssm_checkpoint_alloc` (= the allocator passed to
        // `initWithOptions`), so we use that one. The ArrayList itself was
        // also created with that allocator.
        if (self.ssm_checkpoint_alloc) |a| {
            for (self.ssm_checkpoints.items) |*cp| cp.deinit(a);
            self.ssm_checkpoints.deinit(a);
            self.ssm_checkpoints = std.ArrayList(SSMCheckpoint).empty;
            self.ssm_checkpoint_alloc = null;
        } else {
            // Defensive: if init never set it, the list is empty — but the
            // backing ArrayList state may still need a deinit call. Use the
            // passed allocator as a fallback.
            self.ssm_checkpoints.deinit(allocator);
            self.ssm_checkpoints = std.ArrayList(SSMCheckpoint).empty;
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
        try mlx.check(mlx.mlx_array_eval(lazy));
        var val: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&val, lazy));
        _ = mlx.mlx_array_free(lazy);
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
    fn forcedNext(self: *Generator) CallForce.Decision {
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
        if (mlx.engine.isSuspended()) return error.TensorUnsupported;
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
        if (self.mtpModuleHeadReleased() or !self.has_last_hidden or self.mtp_pre_draft != null) return;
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

    pub const drafterEmitPending = arch_drafter_rounds.drafterEmitPending;
    pub const drafterResumeAfterForced = arch_drafter_rounds.drafterResumeAfterForced;
    pub const nextDrafterRound = arch_drafter_rounds.nextDrafterRound;

    /// One DFlash2 round, answered by the loaded arch's drafter.
    pub fn nextDflash(self: *Generator, allocator: std.mem.Allocator) !?DrafterStepResult {
        return switch (registry.handleOf(self.xfm)) {
            inline else => |_, t| if (comptime @hasDecl(registry.Mod(t).drafter, "nextDflash"))
                registry.Mod(t).drafter.nextDflash(self, allocator)
            else
                error.DrafterUnsupported,
        };
    }

    /// Serial decoding for the rest of the request: nothing resumes the drafter, so its window goes now.
    pub fn stopDflash(self: *Generator) void {
        self.spec_disabled_runtime = true;
        if (self.dflash_ctx) |*dc| {
            dc.deinit();
            self.dflash_ctx = null;
        }
    }

    pub const mtpAcceptRowGreedy = mtp_round.mtpAcceptRowGreedy;
    pub const mtpApplyStash = mtp_round.mtpApplyStash;
    pub const mtpBatchHeadPosition = mtp_round.mtpBatchHeadPosition;
    pub const mtpBatchedAcceptGraph = mtp_round.mtpBatchedAcceptGraph;
    pub const mtpChainBuild = mtp_round.mtpChainBuild;
    pub const mtpChainBuildBatched = mtp_round.mtpChainBuildBatched;
    pub const mtpChainBuildBatchedActive = mtp_round.mtpChainBuildBatchedActive;
    pub const mtpChainDispatch = mtp_round.mtpChainDispatch;
    pub const mtpChainDispatchBatched = mtp_round.mtpChainDispatchBatched;
    pub const mtpChainInit = mtp_round.mtpChainInit;
    pub const mtpCommittedHistoryLen = mtp_round.mtpCommittedHistoryLen;
    pub const mtpCommittedLen = mtp_round.mtpCommittedLen;
    pub const mtpDetachHead = mtp_round.mtpDetachHead;
    pub const mtpDraftActiveRows = mtp_round.mtpDraftActiveRows;
    pub const mtpDraftDraw = mtp_round.mtpDraftDraw;
    pub const mtpDraftGreedyFor = mtp_round.mtpDraftGreedyFor;
    pub const mtpDraftSampling = mtp_round.mtpDraftSampling;
    pub const mtpDraftSamplingFor = mtp_round.mtpDraftSamplingFor;
    pub const mtpDraftStepPath = mtp_round.mtpDraftStepPath;
    pub const mtpDraftTempFor = mtp_round.mtpDraftTempFor;
    pub const mtpDrawsAtPositions = mtp_round.mtpDrawsAtPositions;
    pub const mtpFullAccept = mtp_round.mtpFullAccept;
    pub const mtpGreedyVerdict = mtp_round.mtpGreedyVerdict;
    pub const mtpGroupAccept = mtp_round.mtpGroupAccept;
    pub const mtpGroupAcceptBatchable = mtp_round.mtpGroupAcceptBatchable;
    pub const mtpGroupSampledAccept = mtp_round.mtpGroupSampledAccept;
    pub const mtpGroupSampledDrafts = mtp_round.mtpGroupSampledDrafts;
    pub const mtpGroupVerify = mtp_round.mtpGroupVerify;
    pub const mtpKvLen = mtp_round.mtpKvLen;
    pub const mtpLookupAllowed = mtp_round.mtpLookupAllowed;
    pub const mtpLookupChain = mtp_round.mtpLookupChain;
    pub const mtpLookupCostsFor = mtp_round.mtpLookupCostsFor;
    pub const mtpLookupDraftCap = mtp_round.mtpLookupDraftCap;
    pub const mtpLookupIndex = mtp_round.mtpLookupIndex;
    pub const mtpLookupObserve = mtp_round.mtpLookupObserve;
    pub const mtpLookupPriceWidth = mtp_round.mtpLookupPriceWidth;
    pub const mtpMaybePreDraft = mtp_round.mtpMaybePreDraft;
    pub const mtpMropeContext = mtp_round.mtpMropeContext;
    pub const mtpPreDraftOpenAllows = mtp_round.mtpPreDraftOpenAllows;
    pub const mtpResumeAfterForced = mtp_round.mtpResumeAfterForced;
    pub const mtpRetained = mtp_round.mtpRetained;
    pub const mtpRoundAcceptObserve = mtp_round.mtpRoundAcceptObserve;
    pub const mtpRoundAfterChain = mtp_round.mtpRoundAfterChain;
    pub const mtpRoundBegin = mtp_round.mtpRoundBegin;
    pub const mtpRoundContinue = mtp_round.mtpRoundContinue;
    pub const mtpRoundFinish = mtp_round.mtpRoundFinish;
    pub const mtpRoundOff0 = mtp_round.mtpRoundOff0;
    pub const mtpRoundUntimed = mtp_round.mtpRoundUntimed;
    pub const mtpRoundVerify = mtp_round.mtpRoundVerify;
    pub const mtpRowRerankMode = mtp_round.mtpRowRerankMode;
    pub const mtpSamplingDraw = mtp_round.mtpSamplingDraw;
    pub const mtpSerialCaptureReady = mtp_round.mtpSerialCaptureReady;
    pub const mtpSerialCaptureTick = mtp_round.mtpSerialCaptureTick;
    pub const mtpSerialExitAfterForced = mtp_round.mtpSerialExitAfterForced;
    pub const mtpSerialGiveUp = mtp_round.mtpSerialGiveUp;
    pub const mtpSerialMayResume = mtp_round.mtpSerialMayResume;
    pub const mtpSerialOneToken = mtp_round.mtpSerialOneToken;
    pub const mtpSerialTick = mtp_round.mtpSerialTick;
    /// The scheduler's tick names its epoch: after a move, the last round's width and the serial block's warm-up
    /// are another interval's, as the clocks' open laps are.
    pub fn enterEpoch(self: *Generator, epoch: u64) void {
        if (self.work_epoch == epoch) return;
        self.work_epoch = epoch;
        self.epoch_moved = true;
        self.spec_round_prev_width = null;
        self.mtp_serial_warm = 0;
    }

    pub const mtpSerialWallMs = mtp_round.mtpSerialWallMs;
    pub const mtpStopPrefix = mtp_round.mtpStopPrefix;
    pub const nextMtp = mtp_round.nextMtp;
    pub const specAcceptProb = mtp_round.specAcceptProb;

    // Prompt lookup inside the MTP round, ported from mlx-serve #523/#533 (Samuel Reed).
    comptime {
        // A lookup round commits up to MAX_DRAFT_STRONG drafts into `MtpHistStash`.
        std.debug.assert(mtp_lookup.MAX_DRAFT_STRONG <= mtp_mod.MAX_DEPTH);
    }

    // Serial blocks inside nextMtp. Leaving MTP is cheap; coming back needs `t1 NOT in cache`
    // and an `h_prev` for that position: `drainPipelineForSpec` lands the first, the capture
    // tick the second. The head's committed history does not grow across a serial block
    // (a content gap that costs acceptance for a while); M-RoPE turns never come back.

    pub const mtpAdaptiveArchEligible = mtp_policy.mtpAdaptiveArchEligible;
    pub const mtpAdaptiveBucket = mtp_policy.mtpAdaptiveBucket;
    pub const mtpAdaptiveBucketOf = mtp_policy.mtpAdaptiveBucketOf;
    pub const mtpAdaptiveEnabled = mtp_policy.mtpAdaptiveEnabled;
    pub const mtpAdaptiveHeadEligible = mtp_policy.mtpAdaptiveHeadEligible;
    pub const mtpAdaptiveHeadMayResume = mtp_policy.mtpAdaptiveHeadMayResume;
    pub const mtpAdaptiveKvEligible = mtp_policy.mtpAdaptiveKvEligible;
    pub const mtpAdaptiveMinKvFor = mtp_policy.mtpAdaptiveMinKvFor;
    pub const mtpAdaptiveModelEligible = mtp_policy.mtpAdaptiveModelEligible;
    pub const mtpAdaptiveModelOk = mtp_policy.mtpAdaptiveModelOk;
    pub const mtpAdaptiveRegimeMoved = mtp_policy.mtpAdaptiveRegimeMoved;
    pub const mtpAdaptiveSerialEnabled = mtp_policy.mtpAdaptiveSerialEnabled;
    pub const mtpAdaptiveSerialEnabledFromEnv = mtp_policy.mtpAdaptiveSerialEnabledFromEnv;
    pub const mtpAdaptiveSerialStep = mtp_policy.mtpAdaptiveSerialStep;
    pub const mtpAdaptiveSerialTickFor = mtp_policy.mtpAdaptiveSerialTickFor;
    pub const mtpAdaptiveSyncWindow = mtp_policy.mtpAdaptiveSyncWindow;
    pub const mtpAdaptiveVoteFor = mtp_policy.mtpAdaptiveVoteFor;
    pub const mtpChainLogConf = mtp_policy.mtpChainLogConf;
    pub const mtpCostTableEnabled = mtp_policy.mtpCostTableEnabled;
    pub const mtpCostTableEnabledFromEnv = mtp_policy.mtpCostTableEnabledFromEnv;
    pub const mtpDepthCapForProfile = mtp_policy.mtpDepthCapForProfile;
    pub const mtpDepthCapForProfileChip = mtp_policy.mtpDepthCapForProfileChip;
    pub const mtpDepthCapFree = mtp_policy.mtpDepthCapFree;
    pub const mtpDepthCapResolved = mtp_policy.mtpDepthCapResolved;
    pub const mtpDepthDecision = mtp_policy.mtpDepthDecision;
    pub const mtpEmaMs = mtp_policy.mtpEmaMs;
    pub const mtpEvCostsForProfile = mtp_policy.mtpEvCostsForProfile;
    pub const mtpEvExpectedTokens = mtp_policy.mtpEvExpectedTokens;
    pub const mtpEvMarginalCost = mtp_policy.mtpEvMarginalCost;
    pub const mtpEvMarginalCostAt = mtp_policy.mtpEvMarginalCostAt;
    pub const mtpEvObserve = mtp_policy.mtpEvObserve;
    pub const mtpEvPlanFor = mtp_policy.mtpEvPlanFor;
    pub const mtpEvPlanForAt = mtp_policy.mtpEvPlanForAt;
    pub const mtpEvPlanSrc = mtp_policy.mtpEvPlanSrc;
    pub const mtpEvRoundCost = mtp_policy.mtpEvRoundCost;
    pub const mtpEvRoundCostAt = mtp_policy.mtpEvRoundCostAt;
    pub const mtpExtDryAllows = mtp_policy.mtpExtDryAllows;
    pub const mtpExtDryThresholdFor = mtp_policy.mtpExtDryThresholdFor;
    pub const mtpFloorDisableObserve = mtp_policy.mtpFloorDisableObserve;
    pub const mtpForcedWidth = mtp_policy.mtpForcedWidth;
    pub const mtpHeadDriftNow = mtp_policy.mtpHeadDriftNow;
    pub const mtpHeadPositionDrift = mtp_policy.mtpHeadPositionDrift;
    pub const mtpMaybeReleaseModuleHead = mtp_policy.mtpMaybeReleaseModuleHead;
    pub const mtpModuleHeadReleased = mtp_policy.mtpModuleHeadReleased;
    pub const mtpNextDepth = mtp_policy.mtpNextDepth;
    pub const mtpPinnedDepth = mtp_policy.mtpPinnedDepth;
    pub const mtpPlanInBounds = mtp_policy.mtpPlanInBounds;
    pub const mtpPlannerMode = mtp_policy.mtpPlannerMode;
    pub const mtpPlannerObserve = mtp_policy.mtpPlannerObserve;
    pub const mtpPlannerProbeRecorded = mtp_policy.mtpPlannerProbeRecorded;
    pub const mtpRegimeExplorePeriod = mtp_policy.mtpRegimeExplorePeriod;
    pub const mtpRegimeForce = mtp_policy.mtpRegimeForce;
    pub const mtpRegimeForceAt = mtp_policy.mtpRegimeForceAt;
    pub const mtpRegimeMeasured = mtp_policy.mtpRegimeMeasured;
    pub const mtpRegimeObserve = mtp_policy.mtpRegimeObserve;
    pub const mtpRegimeTwoChunkWorse = mtp_policy.mtpRegimeTwoChunkWorse;
    pub const mtpRegimeVerdict = mtp_policy.mtpRegimeVerdict;
    pub const mtpRegimeWallMs = mtp_policy.mtpRegimeWallMs;
    pub const mtpReleasePending = mtp_policy.mtpReleasePending;
    pub const mtpRoundEndObserve = mtp_policy.mtpRoundEndObserve;
    pub const mtpRoundPlan = mtp_policy.mtpRoundPlan;
    pub const mtpRoundPlanInner = mtp_policy.mtpRoundPlanInner;
    pub const mtpRoundPlanTraced = mtp_policy.mtpRoundPlanTraced;
    pub const mtpSerialProbeArm = mtp_policy.mtpSerialProbeArm;
    pub const mtpSerialProbeUseful = mtp_policy.mtpSerialProbeUseful;
    pub const mtpTraceEnabled = mtp_policy.mtpTraceEnabled;
    pub const mtpTraceOn = mtp_policy.mtpTraceOn;
    pub const mtpTraceRoundEnd = mtp_policy.mtpTraceRoundEnd;
    pub const mtpTraceSub = mtp_policy.mtpTraceSub;
    pub const mtpVerifyDraftsMax = mtp_policy.mtpVerifyDraftsMax;
    pub const mtpWarmVerifyCap = mtp_policy.mtpWarmVerifyCap;
    pub const mtpWidthTrialForce = mtp_policy.mtpWidthTrialForce;
    pub const mtpWidthTrialPeriod = mtp_policy.mtpWidthTrialPeriod;
    pub const mtpWidthTrialPlan = mtp_policy.mtpWidthTrialPlan;
    pub const mtpWidthTrialTarget = mtp_policy.mtpWidthTrialTarget;
    pub const observeSerialTick = mtp_policy.observeSerialTick;
    pub const persistRoundCost = mtp_policy.persistRoundCost;
    pub const regimeFold = mtp_policy.regimeFold;
    pub const resolveMtpDepthCapForProfile = mtp_policy.resolveMtpDepthCapForProfile;
    pub const serialCellWanted = mtp_policy.serialCellWanted;
    pub const specObserveRound = mtp_policy.specObserveRound;
    pub const stickyOnSerialSwitch = mtp_policy.stickyOnSerialSwitch;
    pub const stickyReleaseNow = mtp_policy.stickyReleaseNow;
    pub const updateMtpDepth = mtp_policy.updateMtpDepth;
    pub const updateMtpEvRound = mtp_policy.updateMtpEvRound;

    // ── MTP EV (expected-value) adaptive controller ──
    // Fixed-depth drafting is the warm-decode ceiling: at ~77% per-draft the
    // marginal chain decays with index, so one global depth wastes verify
    // width on hard stretches and leaves easy stretches (code boilerplate
    // where 8/8 accept) under-drafted. The EV controller tracks CONDITIONAL
    // per-index acceptance EMAs a[i] = P(draft i accepted | i-1 accepted) and
    // plans each round as two chunks: a base chunk `m_lo` (the static EV
    // optimum), then — when the head's own confidence on chunk A clears a
    // cost-derived threshold tau — an extension to `m_hi`. Only rounds that
    // CONSIDER extension pay the one bounded chunk-A sync; when the plan
    // collapses to m_lo == m_hi the round is byte-identical in shape to the
    // fixed-depth path (no confidence graph, no sync).
    // Disable via SUSHI_MTP_ADAPTIVE=0 (reverts to the windowed
    // fixed-depth controller above).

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

/// Prefill's first token: a forced call's when it owns token 0, else a draw (`sampler.firstTokenSample`).
fn firstSample(xfm: *Trunk, logits: mlx.mlx_array, sampling: sampler.SamplingParams) !mlx.mlx_array {
    if (sampler.firstForced(sampling)) |id| return try forcedToken(xfm, id);
    return sampleRun(xfm, sampler.firstStep(xfm, logits, sampling));
}

/// Build forward pass from a lazy sampled token array.
/// Reshapes [1] -> [1, 1] and calls transformer forward. All lazy (no eval).
fn lazyForward(xfm: *Trunk, ctx: *ForwardCtx, lazy_token: mlx.mlx_array, lazy_logits: bool) !mlx.mlx_array {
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

fn sameMaskHandle(a: ?mlx.mlx_array, b: ?mlx.mlx_array) bool {
    if (a == null and b == null) return true;
    if (a == null or b == null) return false;
    return a.?.ctx == b.?.ctx;
}

/// The root of an engine request's draw keys: its seed, else one number from the OS, taken once.
fn drawRoot(io: std.Io, seed: ?u64) !u64 {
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
fn clearPool(xfm: *const Trunk) void {
    if (mlx.engine.isStream(xfm.outStream())) mlx.engine.trim() else _ = mlx.mlx_clear_cache();
}

/// Token ids as the `[1, n]` int32 array a forward takes, made on the side its output is on (`Trunk.outStream`): the
/// engine's own array for a model that forwards there, with no array of MLX's to take in; on a load whose arch holds its
/// forward input (`arch_cooler.forwardIds`), that block's.
pub fn idsArray(xfm: *Trunk, ids: [*]const i32, shape: *const [2]c_int) !mlx.mlx_array {
    if (try @import("arch/cooler.zig").forwardIds(xfm, ids[0..@intCast(shape[1])])) |a| return a;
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

/// Convenience: generate all tokens at once (non-streaming).
pub fn generate(
    io: std.Io,
    allocator: std.mem.Allocator,
    xfm: *Trunk,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    max_tokens: u32,
    sampling: sampler.SamplingParams,
    eos_token_ids: []const u32,
    timeout_ns: u64,
) !GenerationResult {
    var timer = io_util.Stopwatch.init(io);
    var gen = try Generator.initWithOptions(io, allocator, xfm, tok, prompt_ids, max_tokens, sampling, eos_token_ids, .{});
    gen.timeout_ns = timeout_ns;
    defer gen.deinit(allocator);

    const prefill_ns = timer.read();
    const prefill_tps: f64 = if (prefill_ns > 0)
        @as(f64, @floatFromInt(prompt_ids.len)) * @as(f64, @floatFromInt(std.time.ns_per_s)) / @as(f64, @floatFromInt(prefill_ns))
    else
        0.0;
    log.debug("Prefill: {d}ms ({d} tokens, {d:.3} tok/s)\n", .{
        prefill_ns / std.time.ns_per_ms,
        prompt_ids.len,
        prefill_tps,
    });

    var output_ids = std.ArrayList(u32).empty;
    defer output_ids.deinit(allocator);

    timer.reset();
    while (try gen.next(allocator)) |token_id| {
        try output_ids.append(allocator, token_id);
    }

    const decode_ns = timer.read();
    const num_decoded = output_ids.items.len;
    const decode_tps: f64 = if (decode_ns > 0)
        @as(f64, @floatFromInt(num_decoded)) * @as(f64, @floatFromInt(std.time.ns_per_s)) / @as(f64, @floatFromInt(decode_ns))
    else
        0.0;
    log.debug("Decode: {d}ms ({d} tokens, {d:.3} tok/s)\n", .{
        decode_ns / std.time.ns_per_ms,
        num_decoded,
        decode_tps,
    });

    const text = try tok.decode(allocator, output_ids.items);
    const token_ids = try output_ids.toOwnedSlice(allocator);

    return .{
        .text = text,
        .token_ids = token_ids,
        .prompt_tokens = gen.prompt_tokens,
        .completion_tokens = gen.completion_tokens,
        .finish_reason = gen.finish_reason,
        .prefill_tps = prefill_tps,
        .decode_tps = decode_tps,
    };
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

/// `pool_in_use` and `pool_in_use_peak`: the engine pool's bytes in use now and at its fullest, free buffers left out:
/// what a Cooler bill prices.
const PrefillMem = struct { active: usize, cache: usize, peak: usize, pool_in_use: usize, pool_in_use_peak: usize };

fn prefillMem() PrefillMem {
    return .{ .active = gpu_mem.activeBytes(), .cache = gpu_mem.cacheBytes(), .peak = gpu_mem.peakBytes(), .pool_in_use = mlx.engine.poolTotal() - mlx.engine.poolFree(), .pool_in_use_peak = mlx.engine.poolPeak(.process) };
}

fn formatPrefillMemLine(buf: []u8, pos: usize, end: usize, eval_ms: u64, mem: PrefillMem) []const u8 {
    return std.fmt.bufPrint(buf, "  [prefill-trace] mem pos={d} end={d} eval_ms={d} active_bytes={d} cache_bytes={d} peak_bytes={d} pool_in_use_bytes={d} pool_in_use_peak_bytes={d}\n", .{
        pos,
        end,
        eval_ms,
        mem.active,
        mem.cache,
        mem.peak,
        mem.pool_in_use,
        mem.pool_in_use_peak,
    }) catch "";
}

test "prefill-trace mem line names active_bytes, cache_bytes and the engine pool's in-use bytes and peak" {
    var buf: [256]u8 = undefined;
    const line = formatPrefillMemLine(&buf, 8192, 16384, 12, .{ .active = 11, .cache = 22, .peak = 33, .pool_in_use = 55, .pool_in_use_peak = 44 });
    try std.testing.expect(std.mem.indexOf(u8, line, "pool_in_use_bytes=55") != null);
    try std.testing.expect(std.mem.indexOf(u8, line, "pool_in_use_peak_bytes=44") != null);
    try std.testing.expect(std.mem.indexOf(u8, line, "active_bytes=11") != null);
    try std.testing.expect(std.mem.indexOf(u8, line, "cache_bytes=22") != null);
    try std.testing.expect(std.mem.indexOf(u8, line, "peak_bytes=33") != null);
    try std.testing.expect(std.mem.indexOf(u8, line, "eval_ms=12") != null);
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

test "CallForce: a required call names one of the declared functions, the model picking among them" {
    const CLOSE: u32 = 901;
    const t = std.testing;
    const head = [_]u32{ 10, 11 }; // the call up to the name
    // Each declared name as ids, its closing delimiter included.
    const get_time = [_]u32{ 20, 21, 30 };
    const get_weather = [_]u32{ 20, 22, 30 };
    const list_files = [_]u32{ 23, 30 };
    const names = [_][]const u32{ &get_time, &get_weather, &list_files };
    var choices: [names.len]u32 = undefined;
    var cf = CallForce{ .forced = &head, .call_at = 0, .closer_id = CLOSE, .phase = .answer, .last = CLOSE, .names = &names, .choice_buf = &choices };

    var gen = std.ArrayList(u32).empty;
    defer gen.deinit(t.allocator);
    for (head) |want| {
        try t.expectEqual(want, cf.decide(gen.items).force);
        try gen.append(t.allocator, want);
    }
    try t.expectEqualSlices(u32, &.{ 20, 23 }, cf.decide(gen.items).choose);
    try gen.append(t.allocator, 20); // the model's pick
    try t.expectEqualSlices(u32, &.{ 21, 22 }, cf.decide(gen.items).choose);
    try gen.append(t.allocator, 22);
    try t.expect(cf.pending());
    try t.expectEqual(@as(u32, 30), cf.decide(gen.items).force);
    try gen.append(t.allocator, 30);
    try t.expect(cf.decide(gen.items) == .sample);
    try t.expect(!cf.pending());
}

test "MtpTrace: per-phase accumulation, round averaging, log cadence, reset" {
    var t = mtp_policy.MtpTrace{};
    // 2 rounds: draft 2ms+4ms, eval 10ms+30ms.
    t.add(.draft, 2_000_000);
    t.add(.eval, 10_000_000);
    try testing.expect(!t.endRound(3, 2, false));
    t.add(.draft, 4_000_000);
    t.add(.eval, 30_000_000);
    try testing.expect(!t.endRound(7, 6, true));
    try testing.expectApproxEqAbs(@as(f64, 3.0), t.avgMs(.draft), 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 20.0), t.avgMs(.eval), 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 0.0), t.avgMs(.sync), 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 23.0), t.totalAvgMs(), 1e-9);
    try testing.expectEqual(@as(u64, 10), t.drafted);
    try testing.expectEqual(@as(u64, 8), t.accepted);
    try testing.expectEqual(@as(u32, 1), t.extended);
    // Log line falls due exactly at LOG_EVERY rounds.
    var i: u32 = 2;
    while (i < mtp_policy.MtpTrace.LOG_EVERY - 1) : (i += 1) {
        try testing.expect(!t.endRound(1, 1, false));
    }
    try testing.expect(t.endRound(1, 1, false));
    t.reset();
    try testing.expectEqual(@as(u32, 0), t.rounds);
    try testing.expectApproxEqAbs(@as(f64, 0.0), t.avgMs(.draft), 1e-9);
}

test "the [mtp-trace] phase summary stays contiguous for its log consumers" {
    const line = try std.fmt.allocPrint(testing.allocator, mtp_policy.MtpTrace.LINE_FMT, .{
        @as(u32, 32), 0.45, 0.0, 0.0,         4.09, 56.86, 0.0,  0.0,   0.03, 0.0,  0.07, 61.57,
        2.0,          1.4,  0.0, "0.91/0.80", 4.09, 7.13,  6.40, 52.28, 0.94, 0.44,
    });
    defer testing.allocator.free(line);
    try testing.expect(std.mem.indexOf(u8, line, "total=61.57 | m_avg=") != null);
    const acc_at = std.mem.indexOf(u8, line, "acc_idx=").?;
    const sub_at = std.mem.indexOf(u8, line, "| sub_ms ").?;
    try testing.expect(acc_at < sub_at);
}

test "MtpTrace sub-laps attribute inside a phase without changing the round total" {
    var t = mtp_policy.MtpTrace{};
    t.add(.verify, 20_000_000);
    t.addSub(.build, 15_000_000);
    t.addSub(.ple, 3_000_000);
    t.addSub(.ple_sync, 2_000_000);
    t.add(.corr, 6_000_000);
    t.addSub(.dispatch, 2_000_000);
    t.add(.eval, 60_000_000);
    t.addSub(.wait, 58_000_000);
    t.add(.gap, 12_000_000);
    t.addSub(.chain, 2_000_000);
    try testing.expect(!t.endRound(2, 2, false));
    try testing.expectApproxEqAbs(@as(f64, 98.0), t.totalAvgMs(), 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 20.0), t.avgMs(.verify), 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 20.0), t.subAvgMs(.build) + t.subAvgMs(.ple) + t.subAvgMs(.ple_sync), 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 58.0), t.subAvgMs(.wait), 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 2.0), t.subAvgMs(.chain), 1e-9);
    t.reset();
    try testing.expectApproxEqAbs(@as(f64, 0.0), t.subAvgMs(.build), 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 0.0), t.totalAvgMs(), 1e-9);
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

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

test "MtpTrace per-index acceptance: index i counts only rounds that drafted it" {
    var t: mtp_policy.MtpTrace = .{};
    _ = t.endRound(3, 3, false); // all three accepted
    _ = t.endRound(3, 1, false); // a0 accepted, a1 rejected, a2 never judged
    _ = t.endRound(1, 0, false); // depth-1 round: only index 0 drafted
    var buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("0.67/0.50/0.50", t.accIdxStr(&buf));
    t.reset();
    try std.testing.expectEqualStrings("", t.accIdxStr(&buf));
}

test "MtpPriceWindow: reads nothing until FULL, skips width trials, prices per TOKEN" {
    const N = mtp_policy.MTP_PRICE_WINDOW;
    var w = mtp_policy.MtpPriceWindow{};
    try testing.expect(w.msPerTok() == null);

    var i: u32 = 0;
    while (i < N - 1) : (i += 1) {
        w.observe(20.0, 2.0, false);
        try testing.expect(w.msPerTok() == null); // still not full
    }
    w.observe(20.0, 2.0, false);
    try testing.expectApproxEqAbs(@as(f32, 10.0), w.msPerTok().?, 1e-4);

    var t = mtp_policy.MtpPriceWindow{};
    i = 0;
    while (i < N * 2) : (i += 1) t.observe(999.0, 1.0, true);
    try testing.expect(t.msPerTok() == null);
    try testing.expectEqual(@as(u32, 0), t.filled);

    var d = mtp_policy.MtpPriceWindow{};
    d.observe(std.math.nan(f32), 2.0, false);
    d.observe(20.0, 0.0, false);
    d.observe(-1.0, 2.0, false);
    try testing.expectEqual(@as(u32, 0), d.filled);

    // Summed over the window: 8 rounds at 1 tok/30 ms + 8 at 4 tok/60 ms = 18.0 ms/tok, not 22.5.
    var m = mtp_policy.MtpPriceWindow{};
    i = 0;
    while (i < N / 2) : (i += 1) m.observe(30.0, 1.0, false);
    while (i < N) : (i += 1) m.observe(60.0, 4.0, false);
    try testing.expectApproxEqAbs(@as(f32, 18.0), m.msPerTok().?, 1e-4);

    i = 0;
    while (i < N) : (i += 1) m.observe(10.0, 2.0, false);
    try testing.expectApproxEqAbs(@as(f32, 5.0), m.msPerTok().?, 1e-4);
    m.reset();
    try testing.expect(m.msPerTok() == null);
}

test "MtpAdaptive: the switch needs CONFIRM consecutive rounds, counted once per round" {
    const need = mtp_policy.MTP_ADAPTIVE_CONFIRM;
    var a = mtp_policy.MtpAdaptive{};
    var r: u32 = 0;
    while (r < need - 1) : (r += 1) {
        try testing.expectEqual(mtp_policy.MtpAdaptiveAction.none, a.round(r, 3, .serial, need));
    }
    try testing.expectEqual(mtp_policy.MtpAdaptiveAction.to_serial, a.round(need - 1, 3, .serial, need));
    try testing.expectEqual(mtp_policy.MtpAdaptiveArm.serial, a.arm);
    try testing.expectEqual(@as(u32, 1), a.switches);

    // `mtpRoundPlan` has two call sites per round: the second call at the same index must not advance the streak.
    var b = mtp_policy.MtpAdaptive{};
    var i: u32 = 0;
    while (i < need - 1) : (i += 1) {
        try testing.expectEqual(mtp_policy.MtpAdaptiveAction.none, b.round(i, 3, .serial, need));
        try testing.expectEqual(mtp_policy.MtpAdaptiveAction.none, b.round(i, 3, .serial, need));
    }
    try testing.expectEqual(mtp_policy.MtpAdaptiveArm.undecided, b.arm);
    try testing.expectEqual(mtp_policy.MtpAdaptiveAction.to_serial, b.round(need - 1, 3, .serial, need));

    var c = mtp_policy.MtpAdaptive{};
    _ = c.round(0, 3, .serial, need);
    _ = c.round(1, 3, .serial, need);
    try testing.expectEqual(mtp_policy.MtpAdaptiveAction.none, c.round(2, 3, .mtp, need));
    try testing.expectEqual(mtp_policy.MtpAdaptiveArm.mtp, c.arm);
    try testing.expectEqual(mtp_policy.MtpAdaptiveAction.none, c.round(3, 3, .serial, need));
    try testing.expectEqual(mtp_policy.MtpAdaptiveAction.none, c.round(4, 3, .serial, need));
    try testing.expectEqual(mtp_policy.MtpAdaptiveAction.to_serial, c.round(5, 3, .serial, need));

    var d = mtp_policy.MtpAdaptive{};
    _ = d.round(0, 3, .serial, need);
    _ = d.round(1, 3, .serial, need);
    try testing.expectEqual(mtp_policy.MtpAdaptiveAction.none, d.round(2, 3, .undecided, need));
    try testing.expectEqual(mtp_policy.MtpAdaptiveAction.none, d.round(3, 3, .serial, need));
    try testing.expectEqual(mtp_policy.MtpAdaptiveArm.undecided, d.arm);

    var e = mtp_policy.MtpAdaptive{};
    _ = e.round(0, 3, .serial, need);
    _ = e.round(1, 3, .serial, need);
    try testing.expectEqual(mtp_policy.MtpAdaptiveAction.none, e.round(2, 4, .serial, need));
    try testing.expectEqual(@as(u32, 1), e.confirm);

    var f = mtp_policy.MtpAdaptive{};
    try testing.expectEqual(mtp_policy.MtpAdaptiveAction.to_serial, f.round(0, 3, .serial, 0));
}

test "MtpAdaptive: only a bucket crossing re-opens the serial decision" {
    var off = mtp_policy.MtpAdaptive{};
    _ = off.round(0, 3, .serial, 1);
    var i: u32 = 0;
    while (i < 1024) : (i += 1) {
        try testing.expectEqual(mtp_policy.MtpAdaptiveAction.none, off.serialTick(3));
    }
    try testing.expectEqual(mtp_policy.MtpAdaptiveArm.serial, off.arm);
    try testing.expectEqual(mtp_policy.MtpAdaptiveAction.to_mtp, off.serialTick(4));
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
    g.mtp_lookup_rounds = 2;
    g.mtp_lookup_drafted = 16;
    g.mtp_lookup_accepted = 11;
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
    g.native_dflash = true;
    g.dflash_attempted = 6;
    g.dflash_accepted_tokens = 9;
    g.native_round = .{ .drafted = 24 };
    g.dflash_plain = .{ .ticks = 3 };
    try testing.expectEqual(Generator.SpecMode.dflash, g.specMode());
    try testing.expectEqual(spec_stats.Totals{ .rounds = 6, .drafted = 24, .accepted = 9, .plain = 3 }, g.specTotals());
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

test "PrefillJob.step returns error.Cancelled on a 1-token prompt and at pos == loop_end with salvage" {
    var cancel = std.atomic.Value(bool).init(true);
    var sink: Generator.CancelledCheckpointSink = .{};
    defer sink.deinit();

    // 1-token prompt: step must return error.Cancelled before setting prefix_done (and salvage nothing since pos == 0).
    var job1: Generator.PrefillJob = undefined;
    job1.allocator = testing.allocator;
    job1.phase = .stepping;
    job1.prompt_ids = &.{42};
    job1.loop_end = 0;
    job1.pos = 0;
    job1.ssm_cp_offset = 10;
    job1.ssm_checkpoints = .empty;
    job1.options = .{ .cancel_flag = &cancel, .cancelled_checkpoint_sink = &sink };
    try testing.expectError(error.Cancelled, job1.step(0));
    try testing.expectEqual(@as(usize, 0), sink.forwarded);

    // pos == loop_end after chunks forwarded: step must abort before closePrefix and salvage forwarded progress.
    var job2: Generator.PrefillJob = undefined;
    job2.allocator = testing.allocator;
    job2.phase = .stepping;
    job2.prompt_ids = &.{ 1, 2, 3 };
    job2.loop_end = 2;
    job2.pos = 2;
    job2.ssm_cp_offset = 10;
    job2.want_ssm_cp = false;
    job2.adapt_state = .{ .width_min = 1, .width_max = 1 };
    job2.ssm_checkpoints = .empty;
    job2.ctx = .{ .cache = undefined, .moe_seq_offset = undefined, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    job2.options = .{ .cancel_flag = &cancel, .cancelled_checkpoint_sink = &sink };
    try testing.expectError(error.Cancelled, job2.step(0));
    try testing.expectEqual(@as(usize, 12), sink.forwarded);
}

test "PrefillJob.init frees unadopted restored DFlash context on early error or disabled mode" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.gpuStream();
    const tag: registry.Tag = @enumFromInt(0);
    const model_type = registry.Mod(tag).model_types[0];
    var xfm = @import("test_support.zig").testTrunk(model_type);
    xfm.arch = tag;
    xfm.config.vocab_size = 1024;
    xfm.config.num_hidden_layers = 1;
    xfm.config.max_position_embeddings = 4096;
    xfm.s = s;
    xfm.allocator = a;
    xfm.suppress_mask = null;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var slot_kv = try KVCache.init(a, 1);
    defer slot_kv.deinit();
    var slot_off: usize = 0;
    const ctx: ForwardCtx = .{
        .cache = &slot_kv,
        .moe_seq_offset = &slot_off,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
    };

    const makeRestored = struct {
        fn call(alloc: std.mem.Allocator, stream: mlx.mlx_stream) !dflash_mod.DflashCtx {
            var kv = try KVCache.init(alloc, 1);
            errdefer kv.deinit();
            kv.bound(1024);
            var rows = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rows);
            try mlx.check(mlx.mlx_zeros(&rows, &[_]c_int{ 1, 2, 1024, 64 }, 4, .bfloat16, stream));
            var view = try kv.update(0, rows, rows, stream, 0);
            defer view.deinit();
            try mlx.check(mlx.mlx_array_eval(kv.entries[0].keys.array));
            try mlx.check(mlx.mlx_array_eval(kv.entries[0].values.array));
            try mlx.check(mlx.mlx_synchronize(stream));
            return .{ .cache = kv, .base_pos = 0 };
        }
    }.call;

    try mlx.check(mlx.mlx_synchronize(s));
    var base_active: usize = 0;
    _ = mlx.mlx_get_active_memory(&base_active);

    // (a) EmptyPrompt
    {
        const restored = try makeRestored(a, s);
        var active_with: usize = 0;
        _ = mlx.mlx_get_active_memory(&active_with);
        try testing.expect(active_with > base_active);
        try testing.expectError(error.EmptyPrompt, Generator.PrefillJob.init(
            io,
            a,
            &xfm,
            &tok,
            &.{},
            4,
            .{ .temperature = 0 },
            &.{},
            .{ .ctx = ctx, .dflash_enabled = true, .dflash_ctx_restored = restored },
        ));
        try mlx.check(mlx.mlx_synchronize(s));
        var active_after: usize = 0;
        _ = mlx.mlx_get_active_memory(&active_after);
        try testing.expectEqual(base_active, active_after);
    }

    // (b) PromptTokenOutOfVocab
    {
        const restored = try makeRestored(a, s);
        try testing.expectError(error.PromptTokenOutOfVocab, Generator.PrefillJob.init(
            io,
            a,
            &xfm,
            &tok,
            &.{1024},
            4,
            .{ .temperature = 0 },
            &.{},
            .{ .ctx = ctx, .dflash_enabled = true, .dflash_ctx_restored = restored },
        ));
        try mlx.check(mlx.mlx_synchronize(s));
        var active_after: usize = 0;
        _ = mlx.mlx_get_active_memory(&active_after);
        try testing.expectEqual(base_active, active_after);
    }

    // (c) Disabled mode (dflash_enabled = false) on happy path
    {
        const restored = try makeRestored(a, s);
        var job = try Generator.PrefillJob.init(
            io,
            a,
            &xfm,
            &tok,
            &.{1},
            4,
            .{ .temperature = 0 },
            &.{},
            .{ .ctx = ctx, .dflash_enabled = false, .dflash_ctx_restored = restored },
        );
        job.deinit();
        try mlx.check(mlx.mlx_synchronize(s));
        var active_after: usize = 0;
        _ = mlx.mlx_get_active_memory(&active_after);
        try testing.expectEqual(base_active, active_after);
    }

    // (d) Allocation failure (ids_i32 OOM) after early validation
    {
        const restored = try makeRestored(a, s);
        var failing = testing.FailingAllocator.init(a, .{ .fail_index = 0 });
        try testing.expectError(error.OutOfMemory, Generator.PrefillJob.init(
            io,
            failing.allocator(),
            &xfm,
            &tok,
            &.{1},
            4,
            .{ .temperature = 0 },
            &.{},
            .{ .ctx = ctx, .dflash_enabled = true, .dflash_ctx_restored = restored },
        ));
        try mlx.check(mlx.mlx_synchronize(s));
        var active_after: usize = 0;
        _ = mlx.mlx_get_active_memory(&active_after);
        try testing.expectEqual(base_active, active_after);
    }
}

test "PrefillJob transitions to .failed on error in step and allows idempotent deinit" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.gpuStream();
    const tag: registry.Tag = @enumFromInt(0);
    const model_type = registry.Mod(tag).model_types[0];
    var xfm = @import("test_support.zig").testTrunk(model_type);
    xfm.arch = tag;
    xfm.config.vocab_size = 1024;
    xfm.config.num_hidden_layers = 1;
    xfm.config.max_position_embeddings = 4096;
    xfm.s = s;
    xfm.allocator = a;
    xfm.suppress_mask = null;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var slot_kv = try KVCache.init(a, 1);
    defer slot_kv.deinit();
    var slot_off: usize = 0;
    const ctx: ForwardCtx = .{
        .cache = &slot_kv,
        .moe_seq_offset = &slot_off,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
    };

    var cancelled = std.atomic.Value(bool).init(true);
    var job = try Generator.PrefillJob.init(
        io,
        a,
        &xfm,
        &tok,
        &.{ 1, 2 },
        4,
        .{ .temperature = 0 },
        &.{},
        .{ .ctx = ctx, .pinned_prefill_chunk = 1, .cancel_flag = &cancelled },
    );
    defer job.deinit();
    try testing.expectEqual(.stepping, job.phase);
    try testing.expectError(error.Cancelled, job.step(0));
    try testing.expectEqual(.failed, job.phase);
    job.deinit();
    try testing.expectEqual(.finished, job.phase);
    job.deinit();
    try testing.expectEqual(.finished, job.phase);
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

    var row_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row_f32);
    if (mlx.mlx_array_dtype(row) != .float32) {
        try mlx.check(mlx.mlx_astype(&row_f32, row, .float32, s));
    } else {
        row_f32 = row;
        row = mlx.mlx_array_new();
    }

    var contiguous = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contiguous);
    try mlx.check(mlx.mlx_contiguous(&contiguous, row_f32, false, s));
    try mlx.check(mlx.mlx_array_eval(contiguous));
    const ptr = mlx.mlx_array_data_float32(contiguous) orelse return error.LogitsUnreadable;
    return computeTokenLogprobFromSlice(allocator, ptr[0..vocab], chosen_id, top_n, defined_vocab);
}

pub fn computeTokenLogprobFromSlice(
    allocator: std.mem.Allocator,
    raw_logits: []const f32,
    chosen_id: u32,
    top_n: u32,
    defined_vocab: usize,
) !TokenLogprob {
    const valid_vocab: usize = if (defined_vocab > 0) @min(raw_logits.len, defined_vocab) else raw_logits.len;
    var max_val: f64 = -std.math.inf(f64);
    for (raw_logits[0..valid_vocab]) |x| {
        const v: f64 = @floatCast(x);
        if (std.math.isFinite(v) and v > max_val) max_val = v;
    }
    if (!std.math.isFinite(max_val)) max_val = 0.0;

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

    var filled: usize = 0;
    for (raw_logits[0..valid_vocab], 0..) |x, idx| {
        const v_raw: f64 = @floatCast(x);
        const v: f64 = if (std.math.isFinite(v_raw)) v_raw else -std.math.inf(f64);
        const cand = Cand{ .val = v, .id = @intCast(idx) };
        if (filled < k) {
            heap[filled] = cand;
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

test "Tokenizer.utf8ReplaceAlloc: maximal subpart U+FFFD replacement matches Python utf-8 replace" {
    const a = testing.allocator;
    const s1 = try Tokenizer.utf8ReplaceAlloc(a, &.{ 'a', 0xF0, 0x9F, 'b' });
    defer a.free(s1);
    try testing.expectEqualStrings("a\xef\xbf\xbdb", s1);

    const s2 = try Tokenizer.utf8ReplaceAlloc(a, &.{ 0x80, 0x80 });
    defer a.free(s2);
    try testing.expectEqualStrings("\xef\xbf\xbd\xef\xbf\xbd", s2);
}
