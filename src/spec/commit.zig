//! Shared Rank 2 pure speculation commit, acceptance, prompt-lookup, round-cost observation,
//! and constrained-pending helpers. Strictly paradigm-neutral (zero arch names, zero `Generator`
//! dependency) so autoregressive MTP, parallel block drafters, and legacy 1.x DFlash2 share
//! common mechanics without cross-paradigm imports.
const std = @import("std");
const decode_constraints = @import("../text/decode_constraints.zig");
const log = @import("../log.zig");
const mtp_lookup = @import("../mtp_lookup.zig");
const round_cost = @import("../round_cost.zig");
const row_grammar = @import("../text/row_grammar.zig");
const rp_mod = @import("../reasoning_protocol.zig");
const sampler = @import("../sampler.zig");
const sched_policy = @import("../sched_policy.zig");
const spec_types = @import("types.zig");
const tokenizer_mod = @import("../text/tokenizer.zig");

const Constraint = decode_constraints.Constraint;
const Tokenizer = tokenizer_mod.Tokenizer;

/// Prefix of accepted drafts ending before any EOS token.
pub const StopPrefix = struct {
    accepted: u32,
    stop: ?u32,
};

/// Caps accepted drafts so `1 + accepted` never crosses the request's `max_tokens` ceiling.
pub fn capAcceptedForBudget(accepted: u32, completion_tokens: u32, max_tokens: u32) u32 {
    const remaining = max_tokens -| completion_tokens;
    if (remaining <= 1) return 0;
    return @min(accepted, remaining - 1);
}

/// Cuts an accepted draft prefix before the first EOS token, leaving that EOS pending for `checkStop`.
pub fn stopPrefix(drafts: []const u32, accepted: u32, eos: []const u32) StopPrefix {
    for (drafts[0..accepted], 0..) |token, i| {
        if (spec_types.isEosId(token, eos)) return .{ .accepted = @intCast(i), .stop = token };
    }
    return .{ .accepted = accepted, .stop = null };
}

/// True when `--max-mtp-ctx` is armed (> 0) and context length has exceeded it.
pub fn maxCtxExceeded(max_mtp_ctx: u32, kv_len: usize) bool {
    return max_mtp_ctx != 0 and kv_len > @as(usize, max_mtp_ctx);
}

/// Full Leviathan acceptance ratio `min(1, p / q)`; `q` clamped so a sampled draft never divides by zero.
pub fn acceptProb(p_target: f32, q_draft: f32) f32 {
    return @min(1.0, p_target / @max(q_draft, 1e-12));
}

/// Allocates the next request-local keyed draw index for non-greedy sampling.
pub fn positionDraw(draw_counter: *u64, params: sampler.SamplingParams) sampler.SamplingParams {
    if (sampler.isGreedyTemperature(params.temperature)) return params;
    var draw = params;
    draw.draw = draw_counter.*;
    draw_counter.* +%= 1;
    return draw;
}

/// Returns `params` keyed to `base_draw +% step` (used for position-keyed draft draws).
pub fn positionDrawAt(base_draw: u64, params: sampler.SamplingParams, step: u32) sampler.SamplingParams {
    var at = params;
    at.draw = base_draw +% step;
    return at;
}

/// Line-boundary predicate adapter for `mtp_lookup.Index.extend`.
pub const LookupLines = struct {
    tok: *const Tokenizer,

    pub fn hasNewline(self: LookupLines, id: u32) bool {
        return self.tok.tokenHasNewline(id);
    }
};

/// Ensures the request's prompt+output n-gram lookup index is initialized and caught up to `generated_ids`.
pub fn ensureLookupIndex(
    idx_slot: *?mtp_lookup.Index,
    indexed_gen: *usize,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    generated_ids: []const u32,
    allocator: std.mem.Allocator,
) !*mtp_lookup.Index {
    const lines = LookupLines{ .tok = tok };
    if (idx_slot.* == null) {
        var idx = mtp_lookup.Index.init(allocator);
        errdefer idx.deinit();
        try idx.extend(prompt_ids, lines);
        idx_slot.* = idx;
        indexed_gen.* = 0;
    }
    try idx_slot.*.?.extend(generated_ids[indexed_gen.*..], lines);
    indexed_gen.* = generated_ids.len;
    return &idx_slot.*.?;
}

/// Inter-round wall time since the previous round ended (falls back to `round_ms` on the first
/// round or after an epoch move).
pub fn mtpRegimeWallMs(clock: *sched_policy.EpochClock, now_ns: u64, work_epoch: u64, round_ms: f32) f32 {
    const ns = clock.lap(now_ns, work_epoch) orelse return round_ms;
    return @as(f32, @floatFromInt(ns)) / @as(f32, std.time.ns_per_ms);
}

/// Feeds the model's shared `round_cost.Table`, tracking the previous two widths so width/shape
/// transitions are marked accurately and rejected outliers log loudly.
pub fn specObserveRound(
    table: *round_cost.Table,
    prev_width: *?u32,
    prev_width2: *?u32,
    kv_len: u32,
    cost_solo: bool,
    width: u32,
    wall_ms: f32,
    tokens: f32,
    observe: bool,
    shape_changed: bool,
) void {
    const transition = shape_changed or
        (if (prev_width.*) |p| p != width else true) or
        (if (prev_width2.*) |p| p != width else true);
    prev_width2.* = prev_width.*;
    prev_width.* = width;
    if (!observe) return;
    const v = table.observe(width, kv_len, wall_ms, tokens, cost_solo, transition);
    if (v == .bad_sample or v == .out_of_range) {
        log.warn("[spec-cost] table rejected sample ({s}): width={d} kv={d} ms={d:.2} tokens={d:.1}\n", .{ @tagName(v), width, kv_len, wall_ms, tokens });
    }
}

/// Decision for a pending grammar-constrained token before committing it.
pub const ConstraintPendingAction = enum {
    commit,
    force_boundary,
    stop,
};

/// Evaluates whether pending constrained `token` should commit, force a reasoning-protocol boundary,
/// or stop the turn (updating `consecutive_pad` only on `.commit`).
pub fn judgeConstraintPending(
    token: u32,
    eos_token_ids: []const u32,
    consecutive_pad: *u32,
    c: *const Constraint,
) ConstraintPendingAction {
    const eos = spec_types.isEosId(token, eos_token_ids);
    const pad_run = token == 0 and consecutive_pad.* + 1 >= 3;
    if (c.pstate.phase == .reasoning) {
        const proto = c.proto.?;
        const closes = eos and proto.closer_atomic != null and token == proto.closer_atomic.?;
        if ((eos and !closes) or pad_run) return .force_boundary;
    } else if (eos or pad_run) {
        return .stop;
    }
    consecutive_pad.* = if (token == 0) consecutive_pad.* + 1 else 0;
    return .commit;
}

/// Builds a `row_grammar.View` for `c` and the request's EOS ids.
pub fn rowGrammarView(c: *Constraint, eos_token_ids: []const u32) row_grammar.View {
    return .{
        .grammar = c.grammar,
        .token_bytes = c.token_bytes,
        .proto = c.proto,
        .pstate = &c.pstate,
        .eos_ids = eos_token_ids,
    };
}

/// Advances `c`'s row-grammar state on committed `token` at `index`, updating `pending_span` and
/// `loop_guard_start` when the reasoning boundary is crossed.
pub fn advanceConstraintToken(
    c: *Constraint,
    eos_token_ids: []const u32,
    index: usize,
    token: u32,
    loop_guard_start: *usize,
) !void {
    const adv = try row_grammar.advance(rowGrammarView(c, eos_token_ids), token);
    if (!adv.crossed) return;
    const bytes = if (token < c.token_bytes.bytes.len) c.token_bytes.bytes[token] else null;
    c.pending_span = if (bytes == null)
        .{ .token_index = @intCast(index + 1), .byte_offset = 0 }
    else
        .{ .token_index = @intCast(index), .byte_offset = rp_mod.payloadByteOffset(bytes, adv.suffix) };
    loop_guard_start.* = index;
    log.info("[grammar] reasoning boundary reached; enforcing final-answer schema\n", .{});
}
