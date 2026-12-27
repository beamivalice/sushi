//! Shared Rank 2 pure speculation commit, acceptance, prompt-lookup, round-cost observation,
//! and constrained-pending helpers. Strictly paradigm-neutral (zero arch names, zero `Generator`
//! dependency) so autoregressive MTP and parallel block drafters share
//! common mechanics without cross-paradigm imports.
const std = @import("std");
const decode_constraints = @import("../text_chat.zig").decode_constraints;
const log = @import("../log.zig");
const logprobs = @import("logprobs.zig");
const metal_keys = @import("../metal_keys.zig");
const mtp_lookup = @import("../mtp_lookup.zig");
const round_cost = @import("../round_cost.zig");
const row_grammar = @import("../text_chat.zig").row_grammar;
const rp_mod = @import("../text_chat.zig").reasoning_protocol;
const sampler = @import("../sampler.zig");
const sched_policy = @import("../sched_policy.zig");
const spec_types = @import("types.zig");
const tokenizer_mod = @import("../text_chat.zig").tokenizer;
const unit_call = @import("../unit_call.zig");
const unit_split = @import("../unit_split.zig");

const Constraint = decode_constraints.Constraint;
const Tokenizer = tokenizer_mod.Tokenizer;

/// Prefix of accepted drafts ending before any stop token (EOS or 3rd consecutive pad).
pub const StopPrefix = struct {
    accepted: u32,
    stop: ?u32,
};

/// Consecutive pad-token (`0`) threshold matching `generate.tokenStops`.
pub const CONSECUTIVE_PAD_LIMIT: u32 = 3;

/// Caps accepted drafts so `1 + accepted` never crosses the request's `max_tokens` ceiling.
/// Branchless form certified by `proof/spec-commit/SpecCommitRollback.lean:cap_branchless`.
pub fn capAcceptedForBudget(accepted: u32, completion_tokens: u32, max_tokens: u32) u32 {
    return @min(accepted, max_tokens -| completion_tokens -| 1);
}

/// Cuts an accepted draft prefix before the first EOS token, leaving that EOS pending for `checkStop`.
pub fn stopPrefix(drafts: []const u32, accepted: u32, eos: []const u32) StopPrefix {
    for (drafts[0..accepted], 0..) |token, i| {
        if (spec_types.isEosId(token, eos)) return .{ .accepted = @intCast(i), .stop = token };
    }
    return .{ .accepted = accepted, .stop = null };
}

/// Advances `consecutive_pad` across committed non-stopping draft tokens, matching `generate.tokenStops`.
pub fn advanceConsecutivePad(consecutive_pad: u32, emitted_drafts: []const u32) u32 {
    var pads = consecutive_pad;
    for (emitted_drafts) |token| {
        pads = if (token == 0) pads +| 1 else 0;
    }
    return pads;
}

/// Cuts an accepted draft prefix before the first serial stop token (EOS or the 3rd consecutive
/// pad token `0`, matching `generate.tokenStops`), leaving that stop token pending for the next
/// tick's `checkStop` without double-incrementing `consecutive_pad`.
///
/// `consecutive_pad` is the carried streak AFTER the round anchor `t1` passed `checkStop`.
/// Pure (does not mutate caller state); callers advance `consecutive_pad` over the finally
/// committed drafts via `advanceConsecutivePad`.
pub fn stopPrefixWithPad(drafts: []const u32, accepted: u32, eos: []const u32, consecutive_pad: u32) StopPrefix {
    var pads = consecutive_pad;
    for (drafts[0..accepted], 0..) |token, i| {
        if (spec_types.isEosId(token, eos)) return .{ .accepted = @intCast(i), .stop = token };
        if (token == 0) {
            if (pads +| 1 >= CONSECUTIVE_PAD_LIMIT) return .{ .accepted = @intCast(i), .stop = token };
            pads += 1;
        } else {
            pads = 0;
        }
    }
    return .{ .accepted = accepted, .stop = null };
}

/// True when `cut` shortened `accepted_raw` solely due to remaining `max_tokens` budget (no stop
/// token), so `completion_tokens + 1 + cut.accepted >= max_tokens` and the request is already full
/// (`proof/spec-commit/SpecCommitRollback.lean:budget_cut_terminal`). Callers can skip the unused
/// residual categorical draw at `drafts[cut.accepted]` (which may have an all-zero residual).
pub fn budgetCutTerminal(accepted_raw: u32, cut: StopPrefix, completion_tokens: u32, max_tokens: u32) bool {
    return cut.stop == null and cut.accepted < accepted_raw and completion_tokens +| 1 +| cut.accepted >= max_tokens;
}

/// True when `--max-mtp-ctx` is armed (> 0) and context length has exceeded it.
pub fn maxCtxExceeded(max_mtp_ctx: u32, kv_len: usize) bool {
    return max_mtp_ctx != 0 and kv_len > @as(usize, max_mtp_ctx);
}

/// Full Leviathan acceptance ratio `min(1, p / q)`; `q` clamped so a sampled draft never divides by zero.
/// Non-finite or non-positive target probabilities (or non-finite / negative draft probabilities) reject (`0.0`).
pub fn acceptProb(p_target: f32, q_draft: f32) f32 {
    if (!std.math.isFinite(p_target) or !std.math.isFinite(q_draft) or p_target <= 0.0 or q_draft < 0.0) return 0.0;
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
    const tb_bytes = @import("../text_chat.zig").token_mask.bytesSliceOf(c.token_bytes);
    const bytes = if (token < tb_bytes.len) tb_bytes[token] else null;
    c.pending_span = if (bytes == null)
        .{ .token_index = @intCast(index + 1), .byte_offset = 0 }
    else
        .{ .token_index = @intCast(index), .byte_offset = rp_mod.payloadByteOffset(bytes, adv.suffix) };
    loop_guard_start.* = index;
    log.info("[grammar] reasoning boundary reached; enforcing final-answer schema\n", .{});
}

// ── Stochastic Speculative Rejection Sampling (Leviathan et al. 2023) ───────────────────────

pub const DRAFT_DRAW_SALT: u64 = 0x51A7_E019_C3D4_8B2F;
pub const ACCEPT_DRAW_SALT: u64 = 0x9E37_79B9_7F4A_7C15;
pub const RESIDUAL_DRAW_SALT: u64 = 0xD1B5_4A32_D192_ED03;
pub const BONUS_DRAW_SALT: u64 = 0xA24B_AED4_963E_E407;

fn mix64(x: u64) u64 {
    var z = x;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    return z ^ (z >> 31);
}

/// Deterministic uniform draw strictly inside `(0, 1)` keyed by `(root, draw, salt)`.
/// Uses 23 bits so `(bits + 0.5) * 2^-23` is exact in f32 and never rounds to 0 or 1.
pub fn drawUniform(root: u64, draw: u64, salt: u64) f32 {
    const h = mix64(mix64(root ^ salt) +% draw *% 0x9E37_79B9_7F4A_7C15);
    const bits: u32 = @truncate(h >> 41);
    return (@as(f32, @floatFromInt(bits)) + 0.5) * 1.1920928955078125e-7;
}

/// Minimum `top_p` treated as genuinely stochastic: at or below `1e-4` (including `0.0` and `1e-6`),
/// nucleus filtering collapses almost every step to the single argmax token (greedy-equivalent).
pub const greedy_top_p_threshold: f32 = 1e-4;

/// True when sampling filters collapse (or practically collapse) sampling to greedy argmax:
/// greedy/non-finite temperature, `top_k == 1`, `top_p <= 1e-4`, or `min_p >= 1.0`.
pub fn isGreedyEquivalent(sampling: sampler.SamplingParams) bool {
    return sampler.isGreedyTemperature(sampling.temperature) or
        sampling.top_k == 1 or
        sampling.top_p <= greedy_top_p_threshold or
        sampling.min_p >= 1.0;
}

/// True when a block-drafter round should draft stochastically from `Q` and verify with exact
/// rejection sampling (unseeded non-greedy, non-degenerate filters, no penalties or grammar).
/// Seeded requests keep position-keyed draws for cross-width deterministic replay.
pub fn stochasticSpecEligible(sampling: sampler.SamplingParams) bool {
    if (isGreedyEquivalent(sampling)) return false;
    if (sampling.seed != null) return false;
    if (std.math.isNan(sampling.top_p)) return false;
    if (std.math.isNan(sampling.min_p)) return false;
    if (sampler.penaltyActive(sampling)) return false;
    if (sampling.constraint != null) return false;
    if (sampling.call_force != null) return false;
    return true;
}

pub const ProbEntry = struct {
    id: u32,
    prob: f32,
};

/// Filtered probability row matching `sampler_draw.hostDraw` (temperature -> top_k -> top_p -> min_p,
/// descending value with ascending id tie-break). Sparse filtered rows keep entries sorted by ascending `id`
/// in an inline 64-entry buffer (zero heap alloc for typical `top_p`/`top_k` supports).
pub const FilteredRow = struct {
    pub const Kind = enum { degenerate, dense, sparse, point_mass };
    const inline_cap: usize = 64;
    const shortlist_cap: usize = 1024;

    kind: Kind = .degenerate,
    small: [inline_cap]ProbEntry = undefined,
    heap: ?[]ProbEntry = null,
    len: usize = 0,
    max_val: f32 = -std.math.inf(f32),
    inv_z: f64 = 0.0,
    inv_t: f32 = 1.0,
    point_id: u32 = 0,

    pub fn pointMass(id: u32) FilteredRow {
        return .{ .kind = .point_mass, .point_id = id };
    }

    /// Fallback token id matching GPU `SD_FALLBACK` / `sampler_draw.hostFallbackId`:
    /// highest raw unsuppressed finite logit (low-id tie), else lowest unsuppressed non-`-inf` id
    /// so an explicitly suppressed (`-inf`) id 0 is never chosen while an unsuppressed token exists,
    /// else 0.
    fn fallbackId(logits: []const f32, suppress: ?[]const bool) u32 {
        var best_raw: f32 = -std.math.inf(f32);
        var best_fin: ?u32 = null;
        var first_nan: ?u32 = null;
        for (logits, 0..) |raw_in, idx| {
            const raw: f32 = if (suppress) |m| (if (idx < m.len and m[idx]) -std.math.inf(f32) else raw_in) else raw_in;
            const i: u32 = @intCast(idx);
            if (raw == raw) {
                if (raw > -std.math.inf(f32) and (best_fin == null or raw > best_raw)) {
                    best_raw = raw;
                    best_fin = i;
                }
            } else if (first_nan == null) {
                first_nan = i;
            }
        }
        return best_fin orelse first_nan orelse 0;
    }

    fn degenerate(logits: []const f32, suppress: ?[]const bool) FilteredRow {
        return .{ .kind = .degenerate, .point_id = fallbackId(logits, suppress) };
    }

    pub fn deinit(self: *FilteredRow, allocator: std.mem.Allocator) void {
        if (self.heap) |buf| allocator.free(buf);
        self.* = .{};
    }

    pub fn entries(self: *const FilteredRow) []const ProbEntry {
        return if (self.heap) |buf| buf[0..self.len] else self.small[0..self.len];
    }

    inline fn scaledVal(logits: []const f32, suppress: ?[]const bool, i: usize, inv_t: f32) f32 {
        if (suppress) |m| if (i < m.len and m[i]) return -std.math.inf(f32);
        const v = logits[i] * inv_t;
        return if (v == v) @min(v, std.math.floatMax(f32)) else -std.math.inf(f32);
    }

    inline fn scaledScalar(comptime has_suppress: bool, raw: f32, suppressed: bool, inv_t: f32) f32 {
        if (comptime has_suppress) {
            if (suppressed) return -std.math.inf(f32);
        }
        const v = raw * inv_t;
        return if (v == v) @min(v, std.math.floatMax(f32)) else -std.math.inf(f32);
    }

    inline fn scaledVec(
        comptime N: usize,
        comptime has_suppress: bool,
        logits: *const [N]f32,
        mask: if (has_suppress) *const [N]bool else void,
        inv_v: @Vector(N, f32),
        neg_inf: @Vector(N, f32),
        max_f32: @Vector(N, f32),
    ) @Vector(N, f32) {
        const raw: @Vector(N, f32) = logits.*;
        const v = raw * inv_v;
        const clamped = @min(v, max_f32);
        const is_nan: @Vector(N, u1) = @bitCast(v != v);
        if (comptime has_suppress) {
            const sup: @Vector(N, u1) = @bitCast(@as(@Vector(N, bool), mask.*));
            const kill: @Vector(N, bool) = @bitCast(sup | is_nan);
            return @select(f32, kill, neg_inf, clamped);
        }
        return @select(f32, @as(@Vector(N, bool), @bitCast(is_nan)), neg_inf, clamped);
    }

    fn scaledMaxSlice(comptime has_suppress: bool, logits: []const f32, mask: []const bool, inv_t: f32) f32 {
        if (comptime has_suppress) std.debug.assert(mask.len == logits.len);
        const F8 = @Vector(8, f32);
        const inv_v: F8 = @splat(inv_t);
        const neg_inf: F8 = @splat(-std.math.inf(f32));
        const max_f32: F8 = @splat(std.math.floatMax(f32));
        var acc: F8 = neg_inf;
        var i: usize = 0;
        while (i + 8 <= logits.len) : (i += 8) {
            const v = scaledVec(
                8,
                has_suppress,
                logits[i..][0..8],
                if (has_suppress) mask[i..][0..8] else {},
                inv_v,
                neg_inf,
                max_f32,
            );
            acc = @max(acc, v);
        }
        var m: f32 = @reduce(.Max, acc);
        while (i < logits.len) : (i += 1) {
            const v = scaledScalar(has_suppress, logits[i], if (has_suppress) mask[i] else false, inv_t);
            if (v > m) m = v;
        }
        return m;
    }

    fn scaledMax(logits: []const f32, suppress: ?[]const bool, inv_t: f32) f32 {
        const masked_len: usize = if (suppress) |m| @min(m.len, logits.len) else 0;
        var max_val: f32 = -std.math.inf(f32);
        if (masked_len > 0) {
            const m = suppress.?;
            max_val = scaledMaxSlice(true, logits[0..masked_len], m[0..masked_len], inv_t);
        }
        if (masked_len < logits.len) {
            const tail_max = scaledMaxSlice(false, logits[masked_len..], &.{}, inv_t);
            if (tail_max > max_val) max_val = tail_max;
        }
        return max_val;
    }

    fn denseSumExpSlice(comptime has_suppress: bool, logits: []const f32, mask: []const bool, inv_t: f32, max_val: f32) f64 {
        if (comptime has_suppress) std.debug.assert(mask.len == logits.len);
        const F4 = @Vector(4, f32);
        const D4 = @Vector(4, f64);
        const inv_v: F4 = @splat(inv_t);
        const neg_inf_f: F4 = @splat(-std.math.inf(f32));
        const max_f32: F4 = @splat(std.math.floatMax(f32));
        const max_d: D4 = @splat(@as(f64, max_val));
        const lim_d: D4 = @splat(89.0);
        const neg_inf_d: D4 = @splat(-std.math.inf(f64));
        var acc: D4 = @splat(0.0);
        var i: usize = 0;
        while (i + 4 <= logits.len) : (i += 4) {
            const v = scaledVec(
                4,
                has_suppress,
                logits[i..][0..4],
                if (has_suppress) mask[i..][0..4] else {},
                inv_v,
                neg_inf_f,
                max_f32,
            );
            const valid_f: @Vector(4, u1) = @bitCast(v > neg_inf_f);
            const v64: D4 = @floatCast(v);
            const diff = max_d - v64;
            const lt89: @Vector(4, u1) = @bitCast(diff < lim_d);
            const keep: @Vector(4, bool) = @bitCast(valid_f & lt89);
            if (@reduce(.Or, keep)) {
                acc += logprobs.expNegF64x4(@select(f64, keep, -diff, neg_inf_d));
            }
        }
        var z: f64 = @reduce(.Add, acc);
        while (i < logits.len) : (i += 1) {
            const v = scaledScalar(has_suppress, logits[i], if (has_suppress) mask[i] else false, inv_t);
            if (v > -std.math.inf(f32)) {
                const diff = @as(f64, max_val) - @as(f64, v);
                if (diff < 89.0) z += @exp(-diff);
            }
        }
        return z;
    }

    fn minPCountSlice(
        comptime has_suppress: bool,
        logits: []const f32,
        mask: []const bool,
        inv_t: f32,
        max_val: f32,
        lmp: f32,
        kept_count: *usize,
        z: *f64,
    ) void {
        if (comptime has_suppress) std.debug.assert(mask.len == logits.len);
        const F8 = @Vector(8, f32);
        const inv_v: F8 = @splat(inv_t);
        const neg_inf: F8 = @splat(-std.math.inf(f32));
        const max_f32: F8 = @splat(std.math.floatMax(f32));
        const max_v: F8 = @splat(max_val);
        const lmp_v: F8 = @splat(lmp);
        var i: usize = 0;
        while (i + 8 <= logits.len) : (i += 8) {
            const v = scaledVec(
                8,
                has_suppress,
                logits[i..][0..8],
                if (has_suppress) mask[i..][0..8] else {},
                inv_v,
                neg_inf,
                max_f32,
            );
            const valid: @Vector(8, u1) = @bitCast(v > neg_inf);
            const ge: @Vector(8, u1) = @bitCast((v - max_v) >= lmp_v);
            const keep: @Vector(8, bool) = @bitCast(valid & ge);
            if (!@reduce(.Or, keep)) continue;
            inline for (0..8) |l| {
                if (keep[l]) {
                    kept_count.* += 1;
                    z.* += @exp(@as(f64, v[l]) - @as(f64, max_val));
                }
            }
        }
        while (i < logits.len) : (i += 1) {
            const v = scaledScalar(has_suppress, logits[i], if (has_suppress) mask[i] else false, inv_t);
            if (v > -std.math.inf(f32) and v - max_val >= lmp) {
                kept_count.* += 1;
                z.* += @exp(@as(f64, v) - @as(f64, max_val));
            }
        }
    }

    fn minPFillSlice(
        comptime has_suppress: bool,
        logits: []const f32,
        mask: []const bool,
        base: usize,
        inv_t: f32,
        max_val: f32,
        lmp: f32,
        inv_z: f64,
        dst: []ProbEntry,
        w: *usize,
    ) void {
        if (comptime has_suppress) std.debug.assert(mask.len == logits.len);
        const F8 = @Vector(8, f32);
        const inv_v: F8 = @splat(inv_t);
        const neg_inf: F8 = @splat(-std.math.inf(f32));
        const max_f32: F8 = @splat(std.math.floatMax(f32));
        const max_v: F8 = @splat(max_val);
        const lmp_v: F8 = @splat(lmp);
        var i: usize = 0;
        while (i + 8 <= logits.len) : (i += 8) {
            const v = scaledVec(
                8,
                has_suppress,
                logits[i..][0..8],
                if (has_suppress) mask[i..][0..8] else {},
                inv_v,
                neg_inf,
                max_f32,
            );
            const valid: @Vector(8, u1) = @bitCast(v > neg_inf);
            const ge: @Vector(8, u1) = @bitCast((v - max_v) >= lmp_v);
            const keep: @Vector(8, bool) = @bitCast(valid & ge);
            if (!@reduce(.Or, keep)) continue;
            inline for (0..8) |l| {
                if (keep[l]) {
                    dst[w.*] = .{ .id = @intCast(base + i + l), .prob = @floatCast(@exp(@as(f64, v[l]) - @as(f64, max_val)) * inv_z) };
                    w.* += 1;
                }
            }
        }
        while (i < logits.len) : (i += 1) {
            const v = scaledScalar(has_suppress, logits[i], if (has_suppress) mask[i] else false, inv_t);
            if (v > -std.math.inf(f32) and v - max_val >= lmp) {
                dst[w.*] = .{ .id = @intCast(base + i), .prob = @floatCast(@exp(@as(f64, v) - @as(f64, max_val)) * inv_z) };
                w.* += 1;
            }
        }
    }

    inline fn floatKey(x: f32) u32 {
        return metal_keys.floatKey(x, .preserve);
    }

    pub fn init(
        allocator: std.mem.Allocator,
        logits: []const f32,
        suppress: ?[]const bool,
        sampling: sampler.SamplingParams,
    ) anyerror!FilteredRow {
        if (comptime unit_split.call_trunk_kld_extern) {
            return unit_call.callTyped("sushi_trunk_kld_spec_filteredRowInit", @TypeOf(initImpl), .{ allocator, logits, suppress, sampling });
        }
        return initImpl(allocator, logits, suppress, sampling);
    }

    pub fn initImpl(
        allocator: std.mem.Allocator,
        logits: []const f32,
        suppress: ?[]const bool,
        sampling: sampler.SamplingParams,
    ) anyerror!FilteredRow {
        if (logits.len == 0 or !(sampling.temperature > 0.0) or !std.math.isFinite(sampling.temperature)) {
            return degenerate(logits, suppress);
        }
        const inv_t: f32 = 1.0 / sampling.temperature;
        if (!std.math.isFinite(inv_t)) {
            return degenerate(logits, suppress);
        }
        const max_val = scaledMax(logits, suppress, inv_t);
        if (!(max_val > -std.math.inf(f32))) return degenerate(logits, suppress);

        const do_k = sampling.top_k > 0 and sampling.top_k < logits.len;
        const do_p = sampling.top_p < 1.0;
        const q_min_p = sampler.effectiveMinP(sampling.min_p);
        const do_m = q_min_p > 0.0;
        const masked_len: usize = if (suppress) |m| @min(m.len, logits.len) else 0;

        if (!do_k and !do_p and !do_m) {
            var z: f64 = 0.0;
            if (masked_len > 0) {
                const m = suppress.?;
                z += denseSumExpSlice(true, logits[0..masked_len], m[0..masked_len], inv_t, max_val);
            }
            if (masked_len < logits.len) {
                z += denseSumExpSlice(false, logits[masked_len..], &.{}, inv_t, max_val);
            }
            if (!(z > 0.0)) return degenerate(logits, suppress);
            return .{ .kind = .dense, .max_val = max_val, .inv_z = 1.0 / z, .inv_t = inv_t };
        }

        if (!do_k and !do_p and do_m) {
            const lmp: f32 = @log(q_min_p);
            var kept_count: usize = 0;
            var z: f64 = 0.0;
            if (masked_len > 0) {
                const m = suppress.?;
                minPCountSlice(true, logits[0..masked_len], m[0..masked_len], inv_t, max_val, lmp, &kept_count, &z);
            }
            if (masked_len < logits.len) {
                minPCountSlice(false, logits[masked_len..], &.{}, inv_t, max_val, lmp, &kept_count, &z);
            }
            if (kept_count == 0 or !(z > 0.0)) return degenerate(logits, suppress);
            var row: FilteredRow = .{ .kind = .sparse, .len = kept_count };
            const dst = try row.allocDst(allocator, kept_count);
            const inv_z = 1.0 / z;
            var w: usize = 0;
            if (masked_len > 0) {
                const m = suppress.?;
                minPFillSlice(true, logits[0..masked_len], m[0..masked_len], 0, inv_t, max_val, lmp, inv_z, dst, &w);
            }
            if (masked_len < logits.len) {
                minPFillSlice(false, logits[masked_len..], &.{}, masked_len, inv_t, max_val, lmp, inv_z, dst, &w);
            }
            return row;
        }

        if (try buildShortlist(allocator, logits, suppress, sampling, inv_t, max_val, do_k, do_p, do_m)) |row| {
            return row;
        }
        return buildFullSorted(allocator, logits, suppress, sampling, inv_t, max_val, do_k, do_p, do_m);
    }

    fn allocDst(self: *FilteredRow, allocator: std.mem.Allocator, count: usize) ![]ProbEntry {
        self.len = count;
        if (count <= inline_cap) {
            self.heap = null;
            return self.small[0..count];
        }
        const buf = try allocator.alloc(ProbEntry, count);
        self.heap = buf;
        return buf;
    }

    const Cand = struct {
        id: u32,
        key: u32,
        val: f32,
        exp_w: f64,
    };

    fn candBefore(_: void, a: Cand, b: Cand) bool {
        return a.key > b.key or (a.key == b.key and a.id < b.id);
    }

    fn entryById(_: void, a: ProbEntry, b: ProbEntry) bool {
        return a.id < b.id;
    }

    fn histPassSlice(
        comptime has_suppress: bool,
        comptime do_k: bool,
        logits: []const f32,
        mask: []const bool,
        base: usize,
        inv_t: f32,
        max_val: f32,
        counts: *[32]u32,
        cands: if (do_k) *[shortlist_cap]Cand else void,
        n_cands: if (do_k) *usize else void,
        dropped: if (do_k) *[31]u32 else void,
    ) void {
        if (comptime has_suppress) std.debug.assert(mask.len == logits.len);
        const F8 = @Vector(8, f32);
        const U8 = @Vector(8, u32);
        const inv_v: F8 = @splat(inv_t);
        const neg_inf: F8 = @splat(-std.math.inf(f32));
        const max_f32: F8 = @splat(std.math.floatMax(f32));
        const max_v: F8 = @splat(max_val);
        const zero8: F8 = @splat(0.0);
        const f31_8: F8 = @splat(31.0);
        const u31_8: U8 = @splat(31);

        var i: usize = 0;
        while (i + 8 <= logits.len) : (i += 8) {
            const v = scaledVec(
                8,
                has_suppress,
                logits[i..][0..8],
                if (has_suppress) mask[i..][0..8] else {},
                inv_v,
                neg_inf,
                max_f32,
            );
            const valid = v > neg_inf;
            const diff = max_v - v;
            const clamped = @min(@max(diff, zero8), f31_8);
            const buckets: U8 = @intFromFloat(@select(f32, valid, clamped, f31_8));
            if (@reduce(.And, valid) and @reduce(.And, buckets == u31_8)) {
                counts[31] += 8;
                continue;
            }
            inline for (0..8) |l| {
                if (valid[l]) {
                    const b: usize = buckets[l];
                    counts[b] += 1;
                    if (comptime do_k) {
                        if (b < 31) {
                            if (n_cands.* < shortlist_cap) {
                                cands[n_cands.*] = .{
                                    .id = @intCast(base + i + l),
                                    .key = floatKey(v[l]),
                                    .val = v[l],
                                    .exp_w = @exp(@as(f64, v[l]) - @as(f64, max_val)),
                                };
                                n_cands.* += 1;
                            } else {
                                dropped[b] += 1;
                            }
                        }
                    }
                }
            }
        }
        while (i < logits.len) : (i += 1) {
            const v = scaledScalar(has_suppress, logits[i], if (has_suppress) mask[i] else false, inv_t);
            if (!(v > -std.math.inf(f32))) continue;
            const diff = max_val - v;
            const b: usize = if (diff >= 31.0) 31 else @intFromFloat(@max(@as(f32, 0.0), diff));
            counts[b] += 1;
            if (comptime do_k) {
                if (b < 31) {
                    if (n_cands.* < shortlist_cap) {
                        cands[n_cands.*] = .{
                            .id = @intCast(base + i),
                            .key = floatKey(v),
                            .val = v,
                            .exp_w = @exp(@as(f64, v) - @as(f64, max_val)),
                        };
                        n_cands.* += 1;
                    } else {
                        dropped[b] += 1;
                    }
                }
            }
        }
    }

    fn rescanSlice(
        comptime has_suppress: bool,
        comptime do_k: bool,
        comptime do_p: bool,
        logits: []const f32,
        mask: []const bool,
        base: usize,
        inv_t: f32,
        max_val: f32,
        cut: usize,
        cands: *[shortlist_cap]Cand,
        n_cands: *usize,
        rest_exp: *f64,
    ) bool {
        if (comptime has_suppress) std.debug.assert(mask.len == logits.len);
        const cut_f: f32 = @floatFromInt(cut + 1);
        const track_rest = comptime (!do_k and do_p);

        if (comptime track_rest) {
            const F4 = @Vector(4, f32);
            const D4 = @Vector(4, f64);
            const inv_v: F4 = @splat(inv_t);
            const neg_inf_f: F4 = @splat(-std.math.inf(f32));
            const max_f32: F4 = @splat(std.math.floatMax(f32));
            const max_f4: F4 = @splat(max_val);
            const cut_v4: F4 = @splat(cut_f);
            const max_d4: D4 = @splat(@as(f64, max_val));
            const lim_d4: D4 = @splat(89.0);
            const neg_inf_d4: D4 = @splat(-std.math.inf(f64));
            var rest_acc: D4 = @splat(0.0);
            var rest_scalar: f64 = 0.0;
            var i: usize = 0;
            while (i + 4 <= logits.len) : (i += 4) {
                const v = scaledVec(
                    4,
                    has_suppress,
                    logits[i..][0..4],
                    if (has_suppress) mask[i..][0..4] else {},
                    inv_v,
                    neg_inf_f,
                    max_f32,
                );
                const valid_u: @Vector(4, u1) = @bitCast(v > neg_inf_f);
                const diff = max_f4 - v;
                const lt_cut_u: @Vector(4, u1) = @bitCast(diff < cut_v4);
                const in_cut: @Vector(4, bool) = @bitCast(valid_u & lt_cut_u);
                if (!@reduce(.Or, in_cut)) {
                    const v64: D4 = @floatCast(v);
                    const d64 = max_d4 - v64;
                    const lt89_u: @Vector(4, u1) = @bitCast(d64 < lim_d4);
                    const in_tail: @Vector(4, bool) = @bitCast(valid_u & lt89_u);
                    if (@reduce(.Or, in_tail)) {
                        rest_acc += logprobs.expNegF64x4(@select(f64, in_tail, -d64, neg_inf_d4));
                    }
                } else {
                    const valid: @Vector(4, bool) = @bitCast(valid_u);
                    inline for (0..4) |l| {
                        if (valid[l]) {
                            if (in_cut[l]) {
                                if (n_cands.* >= shortlist_cap) return false;
                                cands[n_cands.*] = .{
                                    .id = @intCast(base + i + l),
                                    .key = floatKey(v[l]),
                                    .val = v[l],
                                    .exp_w = @exp(@as(f64, v[l]) - @as(f64, max_val)),
                                };
                                n_cands.* += 1;
                            } else {
                                const d64 = @as(f64, max_val) - @as(f64, v[l]);
                                if (d64 < 89.0) rest_scalar += @exp(-d64);
                            }
                        }
                    }
                }
            }
            while (i < logits.len) : (i += 1) {
                const v = scaledScalar(has_suppress, logits[i], if (has_suppress) mask[i] else false, inv_t);
                if (!(v > -std.math.inf(f32))) continue;
                const diff = max_val - v;
                if (diff < cut_f) {
                    if (n_cands.* >= shortlist_cap) return false;
                    cands[n_cands.*] = .{
                        .id = @intCast(base + i),
                        .key = floatKey(v),
                        .val = v,
                        .exp_w = @exp(@as(f64, v) - @as(f64, max_val)),
                    };
                    n_cands.* += 1;
                } else {
                    const d64 = @as(f64, max_val) - @as(f64, v);
                    if (d64 < 89.0) rest_scalar += @exp(-d64);
                }
            }
            rest_exp.* += @reduce(.Add, rest_acc) + rest_scalar;
            return true;
        }

        const F8 = @Vector(8, f32);
        const inv_v: F8 = @splat(inv_t);
        const neg_inf: F8 = @splat(-std.math.inf(f32));
        const max_f32: F8 = @splat(std.math.floatMax(f32));
        const max_f8: F8 = @splat(max_val);
        const cut_v8: F8 = @splat(cut_f);
        var i: usize = 0;
        while (i + 8 <= logits.len) : (i += 8) {
            const v = scaledVec(
                8,
                has_suppress,
                logits[i..][0..8],
                if (has_suppress) mask[i..][0..8] else {},
                inv_v,
                neg_inf,
                max_f32,
            );
            const valid_u: @Vector(8, u1) = @bitCast(v > neg_inf);
            const lt_cut_u: @Vector(8, u1) = @bitCast((max_f8 - v) < cut_v8);
            const in_cut: @Vector(8, bool) = @bitCast(valid_u & lt_cut_u);
            if (!@reduce(.Or, in_cut)) continue;
            inline for (0..8) |l| {
                if (in_cut[l]) {
                    if (n_cands.* >= shortlist_cap) return false;
                    cands[n_cands.*] = .{
                        .id = @intCast(base + i + l),
                        .key = floatKey(v[l]),
                        .val = v[l],
                        .exp_w = @exp(@as(f64, v[l]) - @as(f64, max_val)),
                    };
                    n_cands.* += 1;
                }
            }
        }
        while (i < logits.len) : (i += 1) {
            const v = scaledScalar(has_suppress, logits[i], if (has_suppress) mask[i] else false, inv_t);
            if (!(v > -std.math.inf(f32))) continue;
            if (max_val - v < cut_f) {
                if (n_cands.* >= shortlist_cap) return false;
                cands[n_cands.*] = .{
                    .id = @intCast(base + i),
                    .key = floatKey(v),
                    .val = v,
                    .exp_w = @exp(@as(f64, v) - @as(f64, max_val)),
                };
                n_cands.* += 1;
            }
        }
        return true;
    }

    fn buildShortlistImpl(
        comptime has_suppress: bool,
        comptime do_k: bool,
        comptime do_p: bool,
        allocator: std.mem.Allocator,
        logits: []const f32,
        suppress: ?[]const bool,
        sampling: sampler.SamplingParams,
        inv_t: f32,
        max_val: f32,
        do_m: bool,
    ) !?FilteredRow {
        const masked_len: usize = if (comptime has_suppress) @min(suppress.?.len, logits.len) else 0;
        var counts: [32]u32 = @splat(0);
        var cands: [shortlist_cap]Cand = undefined;
        var n_cands: usize = 0;
        var dropped: [31]u32 = @splat(0);

        if (comptime has_suppress) {
            if (masked_len > 0) {
                const m = suppress.?;
                histPassSlice(
                    true,
                    do_k,
                    logits[0..masked_len],
                    m[0..masked_len],
                    0,
                    inv_t,
                    max_val,
                    &counts,
                    if (do_k) &cands else {},
                    if (do_k) &n_cands else {},
                    if (do_k) &dropped else {},
                );
            }
        }
        if (masked_len < logits.len) {
            histPassSlice(
                false,
                do_k,
                logits[masked_len..],
                &.{},
                masked_len,
                inv_t,
                max_val,
                &counts,
                if (do_k) &cands else {},
                if (do_k) &n_cands else {},
                if (do_k) &dropped else {},
            );
        }

        var cut: usize = 31;
        var total: usize = 0;
        if (comptime do_k) {
            var cc: usize = 0;
            for (0..31) |b| {
                cc += counts[b];
                if (cc >= sampling.top_k) {
                    cut = b;
                    total = cc;
                    break;
                }
            }
        } else {
            var up: [32]f64 = undefined;
            var lo: [32]f64 = undefined;
            var all: f64 = 0.0;
            for (0..32) |b| {
                const c_f: f64 = @floatFromInt(counts[b]);
                up[b] = c_f * @exp(-@as(f64, @floatFromInt(b)));
                lo[b] = if (b < 31) c_f * @exp(-@as(f64, @floatFromInt(b + 1))) else 0.0;
                all += up[b];
            }
            const p_thresh: f64 = @max(sampling.top_p, std.math.floatMin(f32));
            var cc: usize = 0;
            var head: f64 = 0.0;
            var up_cum: f64 = 0.0;
            for (0..31) |b| {
                cc += counts[b];
                head += lo[b];
                up_cum += up[b];
                const tail = @max(0.0, all - up_cum);
                if (head * (1.0 - p_thresh) >= p_thresh * (tail * 1.001 + all * 1e-6)) {
                    cut = b;
                    total = cc;
                    break;
                }
            }
        }
        if (cut >= 31 or total == 0 or total > shortlist_cap) return null;

        var rest_exp: f64 = 0.0;
        var rescan = !do_k;
        if (comptime do_k) {
            for (0..@min(cut + 1, dropped.len)) |b| {
                if (dropped[b] != 0) rescan = true;
            }
            if (!rescan) {
                const cut_f: f32 = @floatFromInt(cut + 1);
                var w: usize = 0;
                for (cands[0..n_cands]) |c| {
                    if (max_val - c.val < cut_f) {
                        cands[w] = c;
                        w += 1;
                    }
                }
                n_cands = w;
            }
        }
        if (rescan) {
            n_cands = 0;
            if (comptime has_suppress) {
                if (masked_len > 0) {
                    const m = suppress.?;
                    if (!rescanSlice(true, do_k, do_p, logits[0..masked_len], m[0..masked_len], 0, inv_t, max_val, cut, &cands, &n_cands, &rest_exp)) {
                        return null;
                    }
                }
            }
            if (masked_len < logits.len) {
                if (!rescanSlice(false, do_k, do_p, logits[masked_len..], &.{}, masked_len, inv_t, max_val, cut, &cands, &n_cands, &rest_exp)) {
                    return null;
                }
            }
        }
        if (n_cands == 0) return degenerate(logits, suppress);
        std.mem.sortUnstable(Cand, cands[0..n_cands], {}, candBefore);

        var kept: usize = if (comptime do_k) @min(n_cands, sampling.top_k) else n_cands;
        if (comptime do_p) {
            var z_all: f64 = if (comptime !do_k) rest_exp else 0.0;
            for (cands[0..kept]) |c| z_all += c.exp_w;
            const pz = @as(f64, @max(sampling.top_p, std.math.floatMin(f32))) * z_all;
            var above: f64 = 0.0;
            var n_p: usize = 0;
            for (cands[0..kept]) |c| {
                if (above < pz) n_p += 1;
                above += c.exp_w;
            }
            if (comptime !do_k) {
                if (n_p == kept and above < pz and rest_exp > 0.0) return null;
            }
            kept = @max(@as(usize, 1), n_p);
        }
        const q_min_p = sampler.effectiveMinP(sampling.min_p);
        if (do_m and q_min_p > 0.0) {
            const lmp: f32 = @log(q_min_p);
            var n_m: usize = 0;
            while (n_m < kept and cands[n_m].val - max_val >= lmp) : (n_m += 1) {}
            kept = @max(@as(usize, 1), n_m);
        }

        var z_kept: f64 = 0.0;
        for (cands[0..kept]) |c| z_kept += c.exp_w;
        if (!(z_kept > 0.0)) return degenerate(logits, suppress);

        var row: FilteredRow = .{ .kind = .sparse };
        const dst = try row.allocDst(allocator, kept);
        const inv_z = 1.0 / z_kept;
        for (cands[0..kept], dst) |c, *o| {
            o.* = .{ .id = c.id, .prob = @floatCast(c.exp_w * inv_z) };
        }
        std.mem.sortUnstable(ProbEntry, dst, {}, entryById);
        return row;
    }

    fn buildShortlist(
        allocator: std.mem.Allocator,
        logits: []const f32,
        suppress: ?[]const bool,
        sampling: sampler.SamplingParams,
        inv_t: f32,
        max_val: f32,
        do_k: bool,
        do_p: bool,
        do_m: bool,
    ) !?FilteredRow {
        const has_suppress = suppress != null and suppress.?.len > 0;
        if (has_suppress) {
            if (do_k) {
                if (do_p) return buildShortlistImpl(true, true, true, allocator, logits, suppress, sampling, inv_t, max_val, do_m);
                return buildShortlistImpl(true, true, false, allocator, logits, suppress, sampling, inv_t, max_val, do_m);
            }
            return buildShortlistImpl(true, false, true, allocator, logits, suppress, sampling, inv_t, max_val, do_m);
        }
        if (do_k) {
            if (do_p) return buildShortlistImpl(false, true, true, allocator, logits, null, sampling, inv_t, max_val, do_m);
            return buildShortlistImpl(false, true, false, allocator, logits, null, sampling, inv_t, max_val, do_m);
        }
        return buildShortlistImpl(false, false, true, allocator, logits, null, sampling, inv_t, max_val, do_m);
    }

    pub fn buildFullSorted(
        allocator: std.mem.Allocator,
        logits: []const f32,
        suppress: ?[]const bool,
        sampling: sampler.SamplingParams,
        inv_t: f32,
        max_val: f32,
        do_k: bool,
        do_p: bool,
        do_m: bool,
    ) !FilteredRow {
        const n = logits.len;
        const order = try allocator.alloc(u32, n);
        defer allocator.free(order);
        const keys = try allocator.alloc(u32, n);
        defer allocator.free(keys);
        const order_tmp = try allocator.alloc(u32, n);
        defer allocator.free(order_tmp);
        const keys_tmp = try allocator.alloc(u32, n);
        defer allocator.free(keys_tmp);

        for (0..n) |i| {
            order[i] = @intCast(i);
            keys[i] = ~floatKey(scaledVal(logits, suppress, i, inv_t));
        }
        var src_o: []u32 = order;
        var src_k: []u32 = keys;
        var dst_o: []u32 = order_tmp;
        var dst_k: []u32 = keys_tmp;
        var pass: u32 = 0;
        while (pass < 4) : (pass += 1) {
            const shift: u5 = @intCast(pass * 8);
            var counts: [256]u32 = @splat(0);
            for (src_k) |k| counts[@as(u8, @truncate(k >> shift))] += 1;
            var offsets: [256]u32 = undefined;
            var acc: u32 = 0;
            for (counts, 0..) |c, b| {
                offsets[b] = acc;
                acc += c;
            }
            for (src_k, src_o) |k, o| {
                const b = @as(u8, @truncate(k >> shift));
                const pos = offsets[b];
                dst_k[pos] = k;
                dst_o[pos] = o;
                offsets[b] = pos + 1;
            }
            const tmp_o = src_o;
            src_o = dst_o;
            dst_o = tmp_o;
            const tmp_k = src_k;
            src_k = dst_k;
            dst_k = tmp_k;
        }
        const sorted = src_o;

        var kept: usize = if (do_k) @min(n, sampling.top_k) else n;
        if (do_p) {
            var z_all: f64 = 0.0;
            for (sorted[0..kept]) |id| {
                const v = scaledVal(logits, suppress, id, inv_t);
                if (v > -std.math.inf(f32)) {
                    const diff = @as(f64, max_val) - @as(f64, v);
                    if (diff < 89.0) z_all += @exp(-diff);
                }
            }
            const pz = @as(f64, @max(sampling.top_p, std.math.floatMin(f32))) * z_all;
            var above: f64 = 0.0;
            var n_p: usize = 0;
            for (sorted[0..kept]) |id| {
                if (above < pz) n_p += 1;
                const v = scaledVal(logits, suppress, id, inv_t);
                if (v > -std.math.inf(f32)) {
                    const diff = @as(f64, max_val) - @as(f64, v);
                    if (diff < 89.0) above += @exp(-diff);
                }
            }
            kept = @max(@as(usize, 1), n_p);
        }
        const q_min_p = sampler.effectiveMinP(sampling.min_p);
        if (do_m and q_min_p > 0.0) {
            const lmp: f32 = @log(q_min_p);
            var n_m: usize = 0;
            while (n_m < kept and scaledVal(logits, suppress, sorted[n_m], inv_t) - max_val >= lmp) : (n_m += 1) {}
            kept = @max(@as(usize, 1), n_m);
        }

        var finite_kept: usize = 0;
        var z_kept: f64 = 0.0;
        for (sorted[0..kept]) |id| {
            const v = scaledVal(logits, suppress, id, inv_t);
            if (!(v > -std.math.inf(f32))) break;
            finite_kept += 1;
            const diff = @as(f64, max_val) - @as(f64, v);
            if (diff < 89.0) z_kept += @exp(-diff);
        }
        if (finite_kept == 0 or !(z_kept > 0.0)) return degenerate(logits, suppress);

        var row: FilteredRow = .{ .kind = .sparse };
        const dst = try row.allocDst(allocator, finite_kept);
        const inv_z = 1.0 / z_kept;
        for (sorted[0..finite_kept], dst) |id, *o| {
            const v = scaledVal(logits, suppress, id, inv_t);
            const diff = @as(f64, max_val) - @as(f64, v);
            const w: f64 = if (diff < 89.0) @exp(-diff) else 0.0;
            o.* = .{ .id = id, .prob = @floatCast(w * inv_z) };
        }
        std.mem.sortUnstable(ProbEntry, dst, {}, entryById);
        return row;
    }

    pub fn probOf(self: *const FilteredRow, logits: []const f32, suppress: ?[]const bool, id: u32) f64 {
        if (comptime unit_split.call_trunk_kld_extern) {
            return unit_call.callTyped("sushi_trunk_kld_spec_filteredRowProbOf", @TypeOf(probOfImpl), .{ self, logits, suppress, id });
        }
        return self.probOfImpl(logits, suppress, id);
    }

    pub fn probOfImpl(self: *const FilteredRow, logits: []const f32, suppress: ?[]const bool, id: u32) f64 {
        return switch (self.kind) {
            .degenerate, .point_mass => if (id == self.point_id) 1.0 else 0.0,
            .dense => blk: {
                if (id >= logits.len) break :blk 0.0;
                const v = scaledVal(logits, suppress, id, self.inv_t);
                if (!(v > -std.math.inf(f32))) break :blk 0.0;
                const diff = @as(f64, self.max_val) - @as(f64, v);
                if (diff >= 89.0) break :blk 0.0;
                break :blk @exp(-diff) * self.inv_z;
            },
            .sparse => blk: {
                const es = self.entries();
                var lo: usize = 0;
                var hi: usize = es.len;
                while (lo < hi) {
                    const mid = lo + (hi - lo) / 2;
                    const mid_id = es[mid].id;
                    if (mid_id == id) break :blk @as(f64, es[mid].prob);
                    if (mid_id < id) lo = mid + 1 else hi = mid;
                }
                break :blk 0.0;
            },
        };
    }

    inline fn denseProbVec4(
        comptime has_suppress: bool,
        logits: *const [4]f32,
        mask: if (has_suppress) *const [4]bool else void,
        inv_t: f32,
        max_val: f32,
        inv_z: f64,
    ) @Vector(4, f64) {
        const F4 = @Vector(4, f32);
        const D4 = @Vector(4, f64);
        const neg_inf_f: F4 = @splat(-std.math.inf(f32));
        const v = scaledVec(4, has_suppress, logits, mask, @splat(inv_t), neg_inf_f, @splat(std.math.floatMax(f32)));
        const valid_u: @Vector(4, u1) = @bitCast(v > neg_inf_f);
        const diff = @as(D4, @splat(@as(f64, max_val))) - @as(D4, @floatCast(v));
        const lt89_u: @Vector(4, u1) = @bitCast(diff < @as(D4, @splat(89.0)));
        const keep: @Vector(4, bool) = @bitCast(valid_u & lt89_u);
        if (!@reduce(.Or, keep)) return @splat(0.0);
        return logprobs.expNegF64x4(@select(f64, keep, -diff, @as(D4, @splat(-std.math.inf(f64))))) * @as(D4, @splat(inv_z));
    }

    inline fn denseProbScalar(comptime has_suppress: bool, raw: f32, suppressed: bool, inv_t: f32, max_val: f32, inv_z: f64) f64 {
        const v = scaledScalar(has_suppress, raw, suppressed, inv_t);
        if (!(v > -std.math.inf(f32))) return 0.0;
        const diff = @as(f64, max_val) - @as(f64, v);
        if (diff >= 89.0) return 0.0;
        return @exp(-diff) * inv_z;
    }

    fn sampleDenseSlice(
        self: *const FilteredRow,
        comptime has_suppress: bool,
        logits: []const f32,
        mask: []const bool,
        base: usize,
        target: f64,
        cdf: *f64,
        last: *u32,
    ) ?u32 {
        if (comptime has_suppress) std.debug.assert(mask.len == logits.len);
        var i: usize = 0;
        while (i + 4 <= logits.len) : (i += 4) {
            const p4 = denseProbVec4(
                has_suppress,
                logits[i..][0..4],
                if (has_suppress) mask[i..][0..4] else {},
                self.inv_t,
                self.max_val,
                self.inv_z,
            );
            const sum4 = @reduce(.Add, p4);
            if (sum4 == 0.0) continue;
            if (cdf.* + sum4 < target) {
                cdf.* += sum4;
                inline for (0..4) |l| {
                    if (p4[l] > 0.0) last.* = @intCast(base + i + l);
                }
                continue;
            }
            inline for (0..4) |l| {
                if (p4[l] > 0.0) {
                    last.* = @intCast(base + i + l);
                    cdf.* += p4[l];
                    if (cdf.* >= target) return last.*;
                }
            }
        }
        while (i < logits.len) : (i += 1) {
            const p = denseProbScalar(has_suppress, logits[i], if (has_suppress) mask[i] else false, self.inv_t, self.max_val, self.inv_z);
            if (p > 0.0) {
                last.* = @intCast(base + i);
                cdf.* += p;
                if (cdf.* >= target) return last.*;
            }
        }
        return null;
    }

    pub fn sample(self: *const FilteredRow, logits: []const f32, suppress: ?[]const bool, u: f32) u32 {
        if (comptime unit_split.call_trunk_kld_extern) {
            return unit_call.callTyped("sushi_trunk_kld_spec_filteredRowSample", @TypeOf(sampleImpl), .{ self, logits, suppress, u });
        }
        return self.sampleImpl(logits, suppress, u);
    }

    pub fn sampleImpl(self: *const FilteredRow, logits: []const f32, suppress: ?[]const bool, u: f32) u32 {
        return switch (self.kind) {
            .degenerate, .point_mass => self.point_id,
            .sparse => blk: {
                const es = self.entries();
                if (es.len == 0) break :blk 0;
                const target: f64 = @as(f64, u);
                var cdf: f64 = 0.0;
                for (es) |e| {
                    cdf += @as(f64, e.prob);
                    if (cdf >= target) break :blk e.id;
                }
                break :blk es[es.len - 1].id;
            },
            .dense => blk: {
                const target: f64 = @as(f64, u);
                var cdf: f64 = 0.0;
                var last: u32 = 0;
                const masked_len: usize = if (suppress) |m| @min(m.len, logits.len) else 0;
                if (masked_len > 0) {
                    const m = suppress.?;
                    if (self.sampleDenseSlice(true, logits[0..masked_len], m[0..masked_len], 0, target, &cdf, &last)) |hit| break :blk hit;
                }
                if (masked_len < logits.len) {
                    if (self.sampleDenseSlice(false, logits[masked_len..], &.{}, masked_len, target, &cdf, &last)) |hit| break :blk hit;
                }
                break :blk last;
            },
        };
    }
};

fn sparseResidualWithQKind(
    comptime q_kind: FilteredRow.Kind,
    p_row: *const FilteredRow,
    p_logits: []const f32,
    q_row: *const FilteredRow,
    q_logits: []const f32,
    suppress: ?[]const bool,
    u: f32,
) u32 {
    const ps = p_row.entries();
    if (ps.len == 0) return 0;
    const qs = if (comptime q_kind == .sparse) q_row.entries() else &[_]ProbEntry{};
    const q_point: u32 = switch (comptime q_kind) {
        .degenerate, .point_mass => q_row.point_id,
        else => 0,
    };

    var total_res: f64 = 0.0;
    var qi: usize = 0;
    for (ps) |pe| {
        const q_val: f64 = switch (comptime q_kind) {
            .sparse => blk: {
                while (qi < qs.len and qs[qi].id < pe.id) : (qi += 1) {}
                break :blk if (qi < qs.len and qs[qi].id == pe.id) @as(f64, qs[qi].prob) else 0.0;
            },
            .degenerate, .point_mass => if (pe.id == q_point) 1.0 else 0.0,
            .dense => q_row.probOf(q_logits, suppress, pe.id),
        };
        total_res += @max(0.0, @as(f64, pe.prob) - q_val);
    }
    if (!(total_res > 0.0) or !std.math.isFinite(total_res)) return p_row.sample(p_logits, suppress, u);
    const target = @as(f64, u) * total_res;
    var cdf: f64 = 0.0;
    var last_pos: u32 = ps[ps.len - 1].id;
    qi = 0;
    for (ps) |pe| {
        const q_val: f64 = switch (comptime q_kind) {
            .sparse => blk: {
                while (qi < qs.len and qs[qi].id < pe.id) : (qi += 1) {}
                break :blk if (qi < qs.len and qs[qi].id == pe.id) @as(f64, qs[qi].prob) else 0.0;
            },
            .degenerate, .point_mass => if (pe.id == q_point) 1.0 else 0.0,
            .dense => q_row.probOf(q_logits, suppress, pe.id),
        };
        const r = @max(0.0, @as(f64, pe.prob) - q_val);
        if (r > 0.0) {
            last_pos = pe.id;
            cdf += r;
            if (cdf >= target) return pe.id;
        }
    }
    return last_pos;
}

fn denseResidualSumSlice(
    comptime q_kind: FilteredRow.Kind,
    comptime has_suppress: bool,
    p_row: *const FilteredRow,
    p_logits: []const f32,
    q_row: *const FilteredRow,
    q_logits: []const f32,
    mask: []const bool,
    base: usize,
    qs: []const ProbEntry,
    qi: *usize,
) f64 {
    if (comptime has_suppress) std.debug.assert(mask.len == p_logits.len);
    if (comptime q_kind == .dense) std.debug.assert(q_logits.len == p_logits.len);
    const D4 = @Vector(4, f64);
    const zero4: D4 = @splat(0.0);
    const q_point: u32 = switch (comptime q_kind) {
        .degenerate, .point_mass => q_row.point_id,
        else => 0,
    };

    var acc: D4 = zero4;
    var i: usize = 0;
    while (i + 4 <= p_logits.len) : (i += 4) {
        const p4 = FilteredRow.denseProbVec4(
            has_suppress,
            p_logits[i..][0..4],
            if (has_suppress) mask[i..][0..4] else {},
            p_row.inv_t,
            p_row.max_val,
            p_row.inv_z,
        );
        const q4: D4 = switch (comptime q_kind) {
            .dense => FilteredRow.denseProbVec4(
                has_suppress,
                q_logits[i..][0..4],
                if (has_suppress) mask[i..][0..4] else {},
                q_row.inv_t,
                q_row.max_val,
                q_row.inv_z,
            ),
            .sparse => blk: {
                const start_id: u32 = @intCast(base + i);
                while (qi.* < qs.len and qs[qi.*].id < start_id) : (qi.* += 1) {}
                if (qi.* >= qs.len or qs[qi.*].id >= start_id + 4) break :blk zero4;
                var qv = [4]f64{ 0.0, 0.0, 0.0, 0.0 };
                while (qi.* < qs.len and qs[qi.*].id < start_id + 4) : (qi.* += 1) {
                    qv[qs[qi.*].id - start_id] = @as(f64, qs[qi.*].prob);
                }
                break :blk qv;
            },
            .degenerate, .point_mass => blk: {
                const start_id: u32 = @intCast(base + i);
                if (q_point < start_id or q_point >= start_id + 4) break :blk zero4;
                var qv = [4]f64{ 0.0, 0.0, 0.0, 0.0 };
                qv[q_point - start_id] = 1.0;
                break :blk qv;
            },
        };
        acc += @max(zero4, p4 - q4);
    }
    var total = @reduce(.Add, acc);
    while (i < p_logits.len) : (i += 1) {
        const id: u32 = @intCast(base + i);
        const p_val = FilteredRow.denseProbScalar(has_suppress, p_logits[i], if (has_suppress) mask[i] else false, p_row.inv_t, p_row.max_val, p_row.inv_z);
        const q_val: f64 = switch (comptime q_kind) {
            .dense => FilteredRow.denseProbScalar(has_suppress, q_logits[i], if (has_suppress) mask[i] else false, q_row.inv_t, q_row.max_val, q_row.inv_z),
            .sparse => blk: {
                while (qi.* < qs.len and qs[qi.*].id < id) : (qi.* += 1) {}
                break :blk if (qi.* < qs.len and qs[qi.*].id == id) @as(f64, qs[qi.*].prob) else 0.0;
            },
            .degenerate, .point_mass => if (id == q_point) 1.0 else 0.0,
        };
        total += @max(0.0, p_val - q_val);
    }
    return total;
}

fn denseResidualPickSlice(
    comptime q_kind: FilteredRow.Kind,
    comptime has_suppress: bool,
    p_row: *const FilteredRow,
    p_logits: []const f32,
    q_row: *const FilteredRow,
    q_logits: []const f32,
    mask: []const bool,
    base: usize,
    qs: []const ProbEntry,
    qi: *usize,
    target: f64,
    cdf: *f64,
    last_pos: *u32,
) ?u32 {
    if (comptime has_suppress) std.debug.assert(mask.len == p_logits.len);
    if (comptime q_kind == .dense) std.debug.assert(q_logits.len == p_logits.len);
    const D4 = @Vector(4, f64);
    const zero4: D4 = @splat(0.0);
    const q_point: u32 = switch (comptime q_kind) {
        .degenerate, .point_mass => q_row.point_id,
        else => 0,
    };

    var i: usize = 0;
    while (i + 4 <= p_logits.len) : (i += 4) {
        const p4 = FilteredRow.denseProbVec4(
            has_suppress,
            p_logits[i..][0..4],
            if (has_suppress) mask[i..][0..4] else {},
            p_row.inv_t,
            p_row.max_val,
            p_row.inv_z,
        );
        const q4: D4 = switch (comptime q_kind) {
            .dense => FilteredRow.denseProbVec4(
                has_suppress,
                q_logits[i..][0..4],
                if (has_suppress) mask[i..][0..4] else {},
                q_row.inv_t,
                q_row.max_val,
                q_row.inv_z,
            ),
            .sparse => blk: {
                const start_id: u32 = @intCast(base + i);
                while (qi.* < qs.len and qs[qi.*].id < start_id) : (qi.* += 1) {}
                if (qi.* >= qs.len or qs[qi.*].id >= start_id + 4) break :blk zero4;
                var qv = [4]f64{ 0.0, 0.0, 0.0, 0.0 };
                while (qi.* < qs.len and qs[qi.*].id < start_id + 4) : (qi.* += 1) {
                    qv[qs[qi.*].id - start_id] = @as(f64, qs[qi.*].prob);
                }
                break :blk qv;
            },
            .degenerate, .point_mass => blk: {
                const start_id: u32 = @intCast(base + i);
                if (q_point < start_id or q_point >= start_id + 4) break :blk zero4;
                var qv = [4]f64{ 0.0, 0.0, 0.0, 0.0 };
                qv[q_point - start_id] = 1.0;
                break :blk qv;
            },
        };
        const r4 = @max(zero4, p4 - q4);
        const sum4 = @reduce(.Add, r4);
        if (sum4 == 0.0) continue;
        if (cdf.* + sum4 < target) {
            cdf.* += sum4;
            inline for (0..4) |l| {
                if (r4[l] > 0.0) last_pos.* = @intCast(base + i + l);
            }
            continue;
        }
        inline for (0..4) |l| {
            if (r4[l] > 0.0) {
                const id: u32 = @intCast(base + i + l);
                last_pos.* = id;
                cdf.* += r4[l];
                if (cdf.* >= target) return id;
            }
        }
    }
    while (i < p_logits.len) : (i += 1) {
        const id: u32 = @intCast(base + i);
        const p_val = FilteredRow.denseProbScalar(has_suppress, p_logits[i], if (has_suppress) mask[i] else false, p_row.inv_t, p_row.max_val, p_row.inv_z);
        const q_val: f64 = switch (comptime q_kind) {
            .dense => FilteredRow.denseProbScalar(has_suppress, q_logits[i], if (has_suppress) mask[i] else false, q_row.inv_t, q_row.max_val, q_row.inv_z),
            .sparse => blk: {
                while (qi.* < qs.len and qs[qi.*].id < id) : (qi.* += 1) {}
                break :blk if (qi.* < qs.len and qs[qi.*].id == id) @as(f64, qs[qi.*].prob) else 0.0;
            },
            .degenerate, .point_mass => if (id == q_point) 1.0 else 0.0,
        };
        const r = @max(0.0, p_val - q_val);
        if (r > 0.0) {
            last_pos.* = id;
            cdf.* += r;
            if (cdf.* >= target) return id;
        }
    }
    return null;
}

fn denseResidualWithQKind(
    comptime q_kind: FilteredRow.Kind,
    p_row: *const FilteredRow,
    p_logits: []const f32,
    q_row: *const FilteredRow,
    q_logits: []const f32,
    suppress: ?[]const bool,
    u: f32,
) u32 {
    const qs = if (comptime q_kind == .sparse) q_row.entries() else &[_]ProbEntry{};
    const masked_len: usize = if (suppress) |m| @min(m.len, p_logits.len) else 0;
    const q_len: usize = if (comptime q_kind == .dense) @min(p_logits.len, q_logits.len) else p_logits.len;

    var total_res: f64 = 0.0;
    var qi: usize = 0;
    if (comptime q_kind == .dense) {
        const m_in_q = @min(masked_len, q_len);
        if (m_in_q > 0) {
            const m = suppress.?;
            total_res += denseResidualSumSlice(.dense, true, p_row, p_logits[0..m_in_q], q_row, q_logits[0..m_in_q], m[0..m_in_q], 0, &.{}, &qi);
        }
        if (m_in_q < q_len) {
            total_res += denseResidualSumSlice(.dense, false, p_row, p_logits[m_in_q..q_len], q_row, q_logits[m_in_q..q_len], &.{}, m_in_q, &.{}, &qi);
        }
        if (q_len < p_logits.len) {
            const m_tail = @max(masked_len, q_len);
            if (q_len < m_tail) {
                const m = suppress.?;
                total_res += denseResidualSumSlice(.sparse, true, p_row, p_logits[q_len..m_tail], q_row, &.{}, m[q_len..m_tail], q_len, &.{}, &qi);
            }
            if (m_tail < p_logits.len) {
                total_res += denseResidualSumSlice(.sparse, false, p_row, p_logits[m_tail..], q_row, &.{}, &.{}, m_tail, &.{}, &qi);
            }
        }
    } else {
        if (masked_len > 0) {
            const m = suppress.?;
            total_res += denseResidualSumSlice(q_kind, true, p_row, p_logits[0..masked_len], q_row, &.{}, m[0..masked_len], 0, qs, &qi);
        }
        if (masked_len < p_logits.len) {
            total_res += denseResidualSumSlice(q_kind, false, p_row, p_logits[masked_len..], q_row, &.{}, &.{}, masked_len, qs, &qi);
        }
    }

    if (!(total_res > 0.0) or !std.math.isFinite(total_res)) return p_row.sample(p_logits, suppress, u);
    const target = @as(f64, u) * total_res;
    var cdf: f64 = 0.0;
    var last_pos: u32 = 0;
    qi = 0;
    if (comptime q_kind == .dense) {
        const m_in_q = @min(masked_len, q_len);
        if (m_in_q > 0) {
            const m = suppress.?;
            if (denseResidualPickSlice(.dense, true, p_row, p_logits[0..m_in_q], q_row, q_logits[0..m_in_q], m[0..m_in_q], 0, &.{}, &qi, target, &cdf, &last_pos)) |hit| return hit;
        }
        if (m_in_q < q_len) {
            if (denseResidualPickSlice(.dense, false, p_row, p_logits[m_in_q..q_len], q_row, q_logits[m_in_q..q_len], &.{}, m_in_q, &.{}, &qi, target, &cdf, &last_pos)) |hit| return hit;
        }
        if (q_len < p_logits.len) {
            const m_tail = @max(masked_len, q_len);
            if (q_len < m_tail) {
                const m = suppress.?;
                if (denseResidualPickSlice(.sparse, true, p_row, p_logits[q_len..m_tail], q_row, &.{}, m[q_len..m_tail], q_len, &.{}, &qi, target, &cdf, &last_pos)) |hit| return hit;
            }
            if (m_tail < p_logits.len) {
                if (denseResidualPickSlice(.sparse, false, p_row, p_logits[m_tail..], q_row, &.{}, &.{}, m_tail, &.{}, &qi, target, &cdf, &last_pos)) |hit| return hit;
            }
        }
    } else {
        if (masked_len > 0) {
            const m = suppress.?;
            if (denseResidualPickSlice(q_kind, true, p_row, p_logits[0..masked_len], q_row, &.{}, m[0..masked_len], 0, qs, &qi, target, &cdf, &last_pos)) |hit| return hit;
        }
        if (masked_len < p_logits.len) {
            if (denseResidualPickSlice(q_kind, false, p_row, p_logits[masked_len..], q_row, &.{}, &.{}, masked_len, qs, &qi, target, &cdf, &last_pos)) |hit| return hit;
        }
    }
    return last_pos;
}

/// Samples a correction token from the exact residual distribution `norm(max(0, P - Q))`,
/// falling back to `P` when total residual mass is zero.
pub fn sampleResidualFromRows(
    p_row: *const FilteredRow,
    p_logits: []const f32,
    q_row: *const FilteredRow,
    q_logits: []const f32,
    suppress: ?[]const bool,
    u: f32,
) u32 {
    return switch (p_row.kind) {
        .degenerate, .point_mass => p_row.point_id,
        .sparse => switch (q_row.kind) {
            .degenerate => sparseResidualWithQKind(.degenerate, p_row, p_logits, q_row, q_logits, suppress, u),
            .point_mass => sparseResidualWithQKind(.point_mass, p_row, p_logits, q_row, q_logits, suppress, u),
            .sparse => sparseResidualWithQKind(.sparse, p_row, p_logits, q_row, q_logits, suppress, u),
            .dense => sparseResidualWithQKind(.dense, p_row, p_logits, q_row, q_logits, suppress, u),
        },
        .dense => switch (q_row.kind) {
            .degenerate => denseResidualWithQKind(.degenerate, p_row, p_logits, q_row, q_logits, suppress, u),
            .point_mass => denseResidualWithQKind(.point_mass, p_row, p_logits, q_row, q_logits, suppress, u),
            .sparse => denseResidualWithQKind(.sparse, p_row, p_logits, q_row, q_logits, suppress, u),
            .dense => denseResidualWithQKind(.dense, p_row, p_logits, q_row, q_logits, suppress, u),
        },
    };
}

/// Samples one draft token on the host from `logits` using the exact same filtered distribution as GPU sampling.
pub fn sampleFromLogits(
    allocator: std.mem.Allocator,
    logits: []const f32,
    suppress_mask: ?[]const bool,
    sampling: sampler.SamplingParams,
    draw_root: u64,
    draw_idx: u64,
) !u32 {
    var row = try FilteredRow.init(allocator, logits, suppress_mask, sampling);
    defer row.deinit(allocator);
    return row.sample(logits, suppress_mask, drawUniform(draw_root, draw_idx, DRAFT_DRAW_SALT));
}

pub const RejectionVerdict = struct {
    accepted: u32,
    pending: u32,
};

/// Exact Leviathan et al. (2023) speculative rejection sampling over `drafts` (`[rows - 1]`):
/// - Positions `0 .. draft_q_rows - 1` use the proposal distribution `Q_k` from `draft_logits[k]`;
///   any trailing drafts past `draft_q_rows` (e.g. context-copy extensions) use point-mass `Q_k = 1_{d_k}`.
/// - Position `k` accepts `d_k` iff `p_k(d_k) > 0` and `u_k * q_k(d_k) <= p_k(d_k)`.
/// - On first rejection at `k`, draws correction token from `norm(max(0, P_k - Q_k))` (fallback `P_k`).
/// - If all drafts accept, draws the bonus token from `P_{rows - 1}`.
pub fn rejectionSampleVerdict(
    allocator: std.mem.Allocator,
    verify_logits: []const f32,
    draft_logits: []const f32,
    drafts: []const u32,
    vocab: usize,
    sampling: sampler.SamplingParams,
    suppress_mask: ?[]const bool,
    draw_root: u64,
    base_draw: u64,
) !RejectionVerdict {
    const n_drafts = drafts.len;
    const rows = n_drafts + 1;
    if (vocab == 0 or verify_logits.len < rows * vocab) return error.SpecDecodeUnsupported;
    const draft_q_rows = @min(n_drafts, draft_logits.len / vocab);

    for (drafts, 0..) |d_k, k| {
        const p_logits = verify_logits[k * vocab .. (k + 1) * vocab];
        var p_row = try FilteredRow.init(allocator, p_logits, suppress_mask, sampling);
        defer p_row.deinit(allocator);
        const p_d = p_row.probOf(p_logits, suppress_mask, d_k);

        var q_row: FilteredRow = undefined;
        const q_logits: []const f32 = if (k < draft_q_rows) draft_logits[k * vocab .. (k + 1) * vocab] else &.{};
        if (k < draft_q_rows) {
            q_row = try FilteredRow.init(allocator, q_logits, suppress_mask, sampling);
        } else {
            q_row = FilteredRow.pointMass(d_k);
        }
        defer q_row.deinit(allocator);
        const q_d = q_row.probOf(q_logits, suppress_mask, d_k);

        const u_acc = drawUniform(draw_root, base_draw +% k, ACCEPT_DRAW_SALT);
        if (p_d > 0.0 and @as(f64, u_acc) * q_d <= p_d) continue;

        const u_res = drawUniform(draw_root, base_draw +% k, RESIDUAL_DRAW_SALT);
        const corr = sampleResidualFromRows(&p_row, p_logits, &q_row, q_logits, suppress_mask, u_res);
        return .{ .accepted = @intCast(k), .pending = corr };
    }

    const bonus_logits = verify_logits[n_drafts * vocab .. (n_drafts + 1) * vocab];
    var bonus_row = try FilteredRow.init(allocator, bonus_logits, suppress_mask, sampling);
    defer bonus_row.deinit(allocator);
    const u_bonus = drawUniform(draw_root, base_draw +% n_drafts, BONUS_DRAW_SALT);
    return .{
        .accepted = @intCast(n_drafts),
        .pending = bonus_row.sample(bonus_logits, suppress_mask, u_bonus),
    };
}

test "FilteredRow: the top_k shortlist keeps the same entries, ids and probabilities as a fresh build" {
    const allocator = std.testing.allocator;
    var logits: [257]f32 = undefined;
    for (&logits, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.5;
    const sampling: sampler.SamplingParams = .{ .temperature = 1.0, .top_k = 40, .top_p = 1.0, .min_p = 0.0 };
    var row = try FilteredRow.init(allocator, &logits, null, sampling);
    defer row.deinit(allocator);
    const es = row.entries();
    try std.testing.expectEqual(@as(usize, 40), es.len);
    var prev_id: u32 = 0;
    for (es, 0..) |e, k| {
        if (k > 0) try std.testing.expect(prev_id < e.id);
        prev_id = e.id;
    }
    var total: f64 = 0;
    for (es) |e| total += @as(f64, e.prob);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), total, 1e-5);
}

test "FilteredRow: a top_k wider than the shortlist takes the full sorted walk" {
    const allocator = std.testing.allocator;
    const n = 1200;
    const logits = try allocator.alloc(f32, n);
    defer allocator.free(logits);
    for (logits, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i));
    const sampling: sampler.SamplingParams = .{ .temperature = 1.0, .top_k = 1100, .top_p = 1.0, .min_p = 0.0 };
    var row = try FilteredRow.init(allocator, logits, null, sampling);
    defer row.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1100), row.entries().len);
    try std.testing.expectEqual(@as(u32, 100), row.entries()[0].id);
    try std.testing.expectEqual(@as(u32, 1199), row.entries()[1099].id);
}

test "FilteredRow: a suppressed bucket-31 tail and top_p still take the full walk" {
    const allocator = std.testing.allocator;
    var logits: [200]f32 = undefined;
    for (&logits, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i));
    const suppress = try allocator.alloc(bool, logits.len);
    defer allocator.free(suppress);
    @memset(suppress, false);
    suppress[199] = true;
    const sampling: sampler.SamplingParams = .{ .temperature = 1.0, .top_k = 0, .top_p = 0.9, .min_p = 0.0 };
    var row = try FilteredRow.init(allocator, &logits, suppress, sampling);
    defer row.deinit(allocator);
    try std.testing.expect(row.entries().len > 0);
    try std.testing.expectEqual(@as(f64, 0.0), row.probOf(&logits, suppress, 199));
    // The top_p nucleus is the largest unsuppressed logit (id 198); the lowest ids fall outside it.
    try std.testing.expect(row.probOf(&logits, suppress, 198) > 0.0);
    for (row.entries()) |e| try std.testing.expect(e.id != 199);
}

/// Builds `logits`' row through `FilteredRow.init` (single-pass shortlist when it applies) and through
/// `buildFullSorted`, and requires the same kind, ids and bit-identical probabilities.
fn expectShortlistParity(allocator: std.mem.Allocator, logits: []const f32, sampling: sampler.SamplingParams) !FilteredRow {
    const inv_t: f32 = 1.0 / sampling.temperature;
    var max_val: f32 = -std.math.inf(f32);
    for (0..logits.len) |i| max_val = @max(max_val, FilteredRow.scaledVal(logits, null, i, inv_t));
    const do_k = sampling.top_k > 0 and sampling.top_k < logits.len;
    const do_p = sampling.top_p < 1.0;
    const do_m = sampling.min_p > 0.0;
    var want = try FilteredRow.buildFullSorted(allocator, logits, null, sampling, inv_t, max_val, do_k, do_p, do_m);
    defer want.deinit(allocator);
    var got = try FilteredRow.init(allocator, logits, null, sampling);
    errdefer got.deinit(allocator);
    try std.testing.expectEqual(want.kind, got.kind);
    const we = want.entries();
    const ge = got.entries();
    try std.testing.expectEqual(we.len, ge.len);
    for (we, ge) |w, g| {
        try std.testing.expectEqual(w.id, g.id);
        try std.testing.expectEqual(@as(u32, @bitCast(w.prob)), @as(u32, @bitCast(g.prob)));
    }
    return got;
}

test "FilteredRow: the top_k single-pass shortlist is bit-exact with the full sorted walk" {
    const allocator = std.testing.allocator;
    const n = 900;
    const logits = try allocator.alloc(f32, n);
    defer allocator.free(logits);
    var state: u64 = 0x9E3779B97F4A7C15;
    for (logits) |*v| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        v.* = @as(f32, @floatFromInt(state >> 40)) / @as(f32, 1 << 20) * 12.0 - 6.0;
    }
    logits[17] = logits[600]; // an exact tie must break by id in both builds
    for ([_]sampling_case{
        .{ .k = 1, .p = 1.0, .m = 0.0 },
        .{ .k = 8, .p = 1.0, .m = 0.0 },
        .{ .k = 40, .p = 1.0, .m = 0.0 },
        .{ .k = 40, .p = 0.9, .m = 0.0 },
        .{ .k = 40, .p = 1.0, .m = 0.05 },
        .{ .k = 40, .p = 0.8, .m = 0.02 },
    }) |c| {
        for ([_]f32{ 0.7, 1.0, 1.5 }) |temp| {
            var row = try expectShortlistParity(allocator, logits, .{ .temperature = temp, .top_k = c.k, .top_p = c.p, .min_p = c.m });
            row.deinit(allocator);
        }
    }
}

const sampling_case = struct { k: u32, p: f32, m: f32 };

test "FilteredRow: top_k entries pushed past the shortlist capacity are recovered by the rescan" {
    const allocator = std.testing.allocator;
    // 1100 low-logit entries (bucket 5) fill the 1024 candidate slots first; the three top-bucket
    // tokens come after index 1024, so the fused pass drops them (`dropped[0] != 0`) and only the
    // rescan can find them.
    const n = 1200;
    const logits = try allocator.alloc(f32, n);
    defer allocator.free(logits);
    for (logits[0..1100], 0..) |*v, i| v.* = -5.5 - @as(f32, @floatFromInt(i % 7)) * 0.01;
    logits[1100] = 0.0;
    logits[1101] = -0.3;
    logits[1102] = -0.7;
    for (logits[1103..], 0..) |*v, i| v.* = -6.5 - @as(f32, @floatFromInt(i)) * 0.001;
    var row = try expectShortlistParity(allocator, logits, .{ .temperature = 1.0, .top_k = 3, .top_p = 1.0, .min_p = 0.0 });
    defer row.deinit(allocator);
    try std.testing.expectEqual(FilteredRow.Kind.sparse, row.kind);
    const es = row.entries();
    try std.testing.expectEqual(@as(usize, 3), es.len);
    try std.testing.expectEqual(@as(u32, 1100), es[0].id);
    try std.testing.expectEqual(@as(u32, 1101), es[1].id);
    try std.testing.expectEqual(@as(u32, 1102), es[2].id);

    // The same shape with top_p and min_p on top still agrees with the full walk.
    var row2 = try expectShortlistParity(allocator, logits, .{ .temperature = 1.0, .top_k = 3, .top_p = 0.9, .min_p = 0.1 });
    row2.deinit(allocator);
}

fn refSampleResidual(
    p_row: *const FilteredRow,
    p_logits: []const f32,
    q_row: *const FilteredRow,
    q_logits: []const f32,
    suppress: ?[]const bool,
    u: f32,
) u32 {
    if (p_row.kind == .degenerate or p_row.kind == .point_mass) return p_row.point_id;
    var total_res: f64 = 0.0;
    for (0..p_logits.len) |i| {
        const id: u32 = @intCast(i);
        total_res += @max(0.0, p_row.probOf(p_logits, suppress, id) - q_row.probOf(q_logits, suppress, id));
    }
    if (!(total_res > 0.0) or !std.math.isFinite(total_res)) return p_row.sample(p_logits, suppress, u);
    const target = @as(f64, u) * total_res;
    var cdf: f64 = 0.0;
    var last_pos: u32 = 0;
    for (0..p_logits.len) |i| {
        const id: u32 = @intCast(i);
        const r = @max(0.0, p_row.probOf(p_logits, suppress, id) - q_row.probOf(q_logits, suppress, id));
        if (r > 0.0) {
            last_pos = id;
            cdf += r;
            if (cdf >= target) return id;
        }
    }
    return last_pos;
}

test "FilteredRow: SIMD scaledMax, dense softmax, min_p, top_p and residual parity with suppress & NaN/inf" {
    const allocator = std.testing.allocator;
    const n = 263; // non-multiple of 4 and 8
    const p_logits = try allocator.alloc(f32, n);
    defer allocator.free(p_logits);
    const q_logits = try allocator.alloc(f32, n);
    defer allocator.free(q_logits);
    var state: u64 = 0x123456789ABCDEF1;
    for (p_logits, q_logits) |*pv, *qv| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        pv.* = @as(f32, @floatFromInt(state >> 40)) / @as(f32, 1 << 20) * 10.0 - 5.0;
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        qv.* = @as(f32, @floatFromInt(state >> 40)) / @as(f32, 1 << 20) * 10.0 - 5.0;
    }
    p_logits[3] = std.math.nan(f32);
    p_logits[9] = -std.math.inf(f32);
    p_logits[17] = 1e38;
    q_logits[5] = std.math.nan(f32);
    q_logits[17] = -std.math.inf(f32);

    const short_sup = try allocator.alloc(bool, 101);
    defer allocator.free(short_sup);
    const full_sup = try allocator.alloc(bool, n + 11);
    defer allocator.free(full_sup);
    for (short_sup, 0..) |*b, i| b.* = (i % 7 == 0) or i == 17;
    for (full_sup, 0..) |*b, i| b.* = (i % 5 == 0) or i == 17;

    const masks = [_]?[]const bool{ null, short_sup, full_sup };
    for (masks) |mask| {
        // Dense softmax parity vs scalar reference
        const dense_s: sampler.SamplingParams = .{ .temperature = 0.85, .top_k = 0, .top_p = 1.0, .min_p = 0.0 };
        var p_dense = try FilteredRow.init(allocator, p_logits, mask, dense_s);
        defer p_dense.deinit(allocator);
        try std.testing.expectEqual(FilteredRow.Kind.dense, p_dense.kind);
        const inv_t: f32 = 1.0 / dense_s.temperature;
        var ref_max: f32 = -std.math.inf(f32);
        for (0..n) |i| ref_max = @max(ref_max, FilteredRow.scaledVal(p_logits, mask, i, inv_t));
        try std.testing.expectEqual(@as(u32, @bitCast(ref_max)), @as(u32, @bitCast(p_dense.max_val)));
        var ref_z: f64 = 0.0;
        for (0..n) |i| {
            const v = FilteredRow.scaledVal(p_logits, mask, i, inv_t);
            if (v > -std.math.inf(f32)) {
                const diff = @as(f64, ref_max) - @as(f64, v);
                if (diff < 89.0) ref_z += @exp(-diff);
            }
        }
        try std.testing.expectApproxEqRel(1.0 / ref_z, p_dense.inv_z, 1e-14);

        // min_p-only, top_p-only, top_k+top_p+min_p parity vs buildFullSorted
        for ([_]sampling_case{
            .{ .k = 0, .p = 1.0, .m = 0.05 },
            .{ .k = 0, .p = 0.85, .m = 0.0 },
            .{ .k = 0, .p = 0.85, .m = 0.03 },
            .{ .k = 32, .p = 1.0, .m = 0.0 },
            .{ .k = 32, .p = 0.85, .m = 0.02 },
        }) |c| {
            const sp: sampler.SamplingParams = .{ .temperature = 0.85, .top_k = c.k, .top_p = c.p, .min_p = c.m };
            const do_k = sp.top_k > 0 and sp.top_k < n;
            const do_p = sp.top_p < 1.0;
            const do_m = sp.min_p > 0.0;
            var want = try FilteredRow.buildFullSorted(allocator, p_logits, mask, sp, inv_t, ref_max, do_k, do_p, do_m);
            defer want.deinit(allocator);
            var got = try FilteredRow.init(allocator, p_logits, mask, sp);
            defer got.deinit(allocator);
            try std.testing.expectEqual(want.kind, got.kind);
            const we = want.entries();
            const ge = got.entries();
            try std.testing.expectEqual(we.len, ge.len);
            for (we, ge) |w, g| {
                try std.testing.expectEqual(w.id, g.id);
                try std.testing.expectEqual(@as(u32, @bitCast(w.prob)), @as(u32, @bitCast(g.prob)));
            }
        }

        // Residual parity across (dense, sparse) x (dense, sparse, point_mass)
        var q_dense = try FilteredRow.init(allocator, q_logits, mask, dense_s);
        defer q_dense.deinit(allocator);
        const sparse_s: sampler.SamplingParams = .{ .temperature = 0.85, .top_k = 24, .top_p = 0.9, .min_p = 0.0 };
        var p_sparse = try FilteredRow.init(allocator, p_logits, mask, sparse_s);
        defer p_sparse.deinit(allocator);
        var q_sparse = try FilteredRow.init(allocator, q_logits, mask, sparse_s);
        defer q_sparse.deinit(allocator);
        const q_point = FilteredRow.pointMass(42);

        for ([_]f32{ 0.05, 0.27, 0.53, 0.81, 0.99 }) |u| {
            try std.testing.expectEqual(
                refSampleResidual(&p_dense, p_logits, &q_dense, q_logits, mask, u),
                sampleResidualFromRows(&p_dense, p_logits, &q_dense, q_logits, mask, u),
            );
            try std.testing.expectEqual(
                refSampleResidual(&p_dense, p_logits, &q_sparse, q_logits, mask, u),
                sampleResidualFromRows(&p_dense, p_logits, &q_sparse, q_logits, mask, u),
            );
            try std.testing.expectEqual(
                refSampleResidual(&p_dense, p_logits, &q_point, q_logits, mask, u),
                sampleResidualFromRows(&p_dense, p_logits, &q_point, q_logits, mask, u),
            );
            try std.testing.expectEqual(
                refSampleResidual(&p_sparse, p_logits, &q_dense, q_logits, mask, u),
                sampleResidualFromRows(&p_sparse, p_logits, &q_dense, q_logits, mask, u),
            );
            try std.testing.expectEqual(
                refSampleResidual(&p_sparse, p_logits, &q_sparse, q_logits, mask, u),
                sampleResidualFromRows(&p_sparse, p_logits, &q_sparse, q_logits, mask, u),
            );
            try std.testing.expectEqual(
                refSampleResidual(&p_sparse, p_logits, &q_point, q_logits, mask, u),
                sampleResidualFromRows(&p_sparse, p_logits, &q_point, q_logits, mask, u),
            );
        }
    }
}

test "FilteredRow SIMD and sampleResidualFromRows: NaN/+inf/-inf/-0.0/floatMax, tail lengths, mismatched q/suppress" {
    const a = std.testing.allocator;
    const nan = std.math.nan(f32);
    const pinf = std.math.inf(f32);
    const ninf = -std.math.inf(f32);
    const fmax = std.math.floatMax(f32);

    // 1. Degenerate / empty / invalid temperatures / all-suppressed / all-NaN / all--inf
    {
        var r_empty = try FilteredRow.init(a, &.{}, null, .{ .temperature = 1.0 });
        defer r_empty.deinit(a);
        try std.testing.expectEqual(FilteredRow.Kind.degenerate, r_empty.kind);

        const all_bad = [_]f32{ nan, ninf, nan, ninf, nan, ninf, nan, ninf, nan };
        var r_bad = try FilteredRow.init(a, &all_bad, null, .{ .temperature = 1.0, .top_k = 4, .top_p = 0.9, .min_p = 0.05 });
        defer r_bad.deinit(a);
        try std.testing.expectEqual(FilteredRow.Kind.degenerate, r_bad.kind);

        const finite_row = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0 };
        const all_sup: [9]bool = @splat(true);
        var r_sup = try FilteredRow.init(a, &finite_row, &all_sup, .{ .temperature = 1.0, .top_p = 0.8 });
        defer r_sup.deinit(a);
        try std.testing.expectEqual(FilteredRow.Kind.degenerate, r_sup.kind);

        for ([_]f32{ 0.0, -1.0, pinf, nan }) |bad_t| {
            var r_t = try FilteredRow.init(a, &finite_row, null, .{ .temperature = bad_t });
            defer r_t.deinit(a);
            try std.testing.expectEqual(FilteredRow.Kind.degenerate, r_t.kind);
        }
    }

    // 2. Adversarial values (NaN, +inf, -inf, -0.0, +0.0, floatMax, -floatMax, normal mix) across lengths 1,7,8,9,15,16,17,1025
    //    and suppress shapes (null, empty, shorter, equal, longer) across all (do_k, do_p, do_m) combos!
    const lens = [_]usize{ 1, 7, 8, 9, 15, 16, 17, 1025 };
    const combos = [_]sampler.SamplingParams{
        .{ .temperature = 0.7, .top_k = 0, .top_p = 1.0, .min_p = 0.0 },
        .{ .temperature = 0.7, .top_k = 0, .top_p = 1.0, .min_p = 0.05 },
        .{ .temperature = 0.7, .top_k = 0, .top_p = 0.85, .min_p = 0.0 },
        .{ .temperature = 0.7, .top_k = 0, .top_p = 0.85, .min_p = 0.05 },
        .{ .temperature = 0.7, .top_k = 5, .top_p = 1.0, .min_p = 0.0 },
        .{ .temperature = 0.7, .top_k = 5, .top_p = 1.0, .min_p = 0.05 },
        .{ .temperature = 0.7, .top_k = 5, .top_p = 0.85, .min_p = 0.0 },
        .{ .temperature = 0.7, .top_k = 5, .top_p = 0.85, .min_p = 0.05 },
    };

    var rng: u64 = 0xFACE_B00C_1337_C0DE;
    for (lens) |n| {
        const logits = try a.alloc(f32, n);
        defer a.free(logits);
        for (logits, 0..) |*v, i| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            v.* = switch (i % 19) {
                0 => -0.0,
                1 => 0.0,
                3 => nan,
                7 => ninf,
                11 => if (n >= 16 and i == 11) pinf else 2.5,
                13 => if (n >= 16 and i == 13) fmax else -120.0,
                17 => -fmax,
                else => @as(f32, @floatFromInt(@as(i32, @intCast(rng % 2000)) - 1000)) * 0.02,
            };
        }
        // Build 5 suppress variants: null, empty, shorter, equal, longer
        const sup_short_len = n / 2;
        const sup_short = try a.alloc(bool, sup_short_len);
        defer a.free(sup_short);
        for (sup_short, 0..) |*b, i| b.* = (i % 5 == 0);
        const sup_eq = try a.alloc(bool, n);
        defer a.free(sup_eq);
        for (sup_eq, 0..) |*b, i| b.* = (i % 7 == 2);
        const sup_long = try a.alloc(bool, n + 11);
        defer a.free(sup_long);
        for (sup_long, 0..) |*b, i| b.* = (i % 9 == 4);

        const sup_variants = [_]?[]const bool{ null, &.{}, sup_short, sup_eq, sup_long };
        for (sup_variants) |sup| {
            for (combos) |sp| {
                const inv_t: f32 = 1.0 / sp.temperature;
                var ref_max: f32 = ninf;
                for (0..n) |i| ref_max = @max(ref_max, FilteredRow.scaledVal(logits, sup, i, inv_t));
                var got = try FilteredRow.init(a, logits, sup, sp);
                defer got.deinit(a);
                if (!(ref_max > ninf)) {
                    try std.testing.expectEqual(FilteredRow.Kind.degenerate, got.kind);
                    continue;
                }
                const do_k = sp.top_k > 0 and sp.top_k < n;
                const do_p = sp.top_p < 1.0;
                const do_m = sp.min_p > 0.0;
                if (!do_k and !do_p and !do_m) {
                    try std.testing.expectEqual(FilteredRow.Kind.dense, got.kind);
                    try std.testing.expectEqual(@as(u32, @bitCast(ref_max)), @as(u32, @bitCast(got.max_val)));
                    var ref_z: f64 = 0.0;
                    for (0..n) |i| {
                        const sv = FilteredRow.scaledVal(logits, sup, i, inv_t);
                        if (sv > ninf) {
                            const d = @as(f64, ref_max) - @as(f64, sv);
                            if (d < 89.0) ref_z += @exp(-d);
                        }
                    }
                    try std.testing.expectApproxEqRel(1.0 / ref_z, got.inv_z, 1e-13);
                } else {
                    var want = try FilteredRow.buildFullSorted(a, logits, sup, sp, inv_t, ref_max, do_k, do_p, do_m);
                    defer want.deinit(a);
                    try std.testing.expectEqual(want.kind, got.kind);
                    const we = want.entries();
                    const ge = got.entries();
                    try std.testing.expectEqual(we.len, ge.len);
                    for (we, ge) |w, g| {
                        try std.testing.expectEqual(w.id, g.id);
                        try std.testing.expectApproxEqRel(@as(f64, w.prob), @as(f64, g.prob), 1e-6);
                    }
                }
            }
        }
    }

    // 3. Mismatched q_logits.len < p_logits.len and q_logits.len > p_logits.len across dense/sparse/point_mass/degenerate!
    {
        var p_logits: [37]f32 = undefined;
        var q_short: [19]f32 = undefined;
        var q_long: [53]f32 = undefined;
        var sup: [25]bool = undefined;
        for (&p_logits, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 11)) * 0.3 - 1.5;
        for (&q_short, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i * 3) % 11)) * 0.25 - 1.0;
        for (&q_long, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i * 5) % 11)) * 0.25 - 1.0;
        for (&sup, 0..) |*b, i| b.* = (i % 6 == 1);

        const sp_d: sampler.SamplingParams = .{ .temperature = 0.8 };
        const sp_s: sampler.SamplingParams = .{ .temperature = 0.8, .top_k = 7, .top_p = 0.9 };
        var p_d = try FilteredRow.init(a, &p_logits, &sup, sp_d);
        defer p_d.deinit(a);
        var p_s = try FilteredRow.init(a, &p_logits, &sup, sp_s);
        defer p_s.deinit(a);
        var qs_d = try FilteredRow.init(a, &q_short, &sup, sp_d);
        defer qs_d.deinit(a);
        var ql_d = try FilteredRow.init(a, &q_long, &sup, sp_d);
        defer ql_d.deinit(a);
        var qs_s = try FilteredRow.init(a, &q_short, &sup, sp_s);
        defer qs_s.deinit(a);
        const q_pt = FilteredRow.pointMass(29);
        const q_deg: FilteredRow = .{ .kind = .degenerate };

        for ([_]f32{ 0.0, 0.01, 0.37, 0.73, 0.9999, 1.0 }) |u| {
            try std.testing.expectEqual(refSampleResidual(&p_d, &p_logits, &qs_d, &q_short, &sup, u), sampleResidualFromRows(&p_d, &p_logits, &qs_d, &q_short, &sup, u));
            try std.testing.expectEqual(refSampleResidual(&p_d, &p_logits, &ql_d, &q_long, &sup, u), sampleResidualFromRows(&p_d, &p_logits, &ql_d, &q_long, &sup, u));
            try std.testing.expectEqual(refSampleResidual(&p_d, &p_logits, &qs_s, &q_short, &sup, u), sampleResidualFromRows(&p_d, &p_logits, &qs_s, &q_short, &sup, u));
            try std.testing.expectEqual(refSampleResidual(&p_d, &p_logits, &q_pt, &q_short, &sup, u), sampleResidualFromRows(&p_d, &p_logits, &q_pt, &q_short, &sup, u));
            try std.testing.expectEqual(refSampleResidual(&p_d, &p_logits, &q_deg, &q_short, &sup, u), sampleResidualFromRows(&p_d, &p_logits, &q_deg, &q_short, &sup, u));
            try std.testing.expectEqual(refSampleResidual(&p_s, &p_logits, &qs_d, &q_short, &sup, u), sampleResidualFromRows(&p_s, &p_logits, &qs_d, &q_short, &sup, u));
            try std.testing.expectEqual(refSampleResidual(&p_s, &p_logits, &qs_s, &q_short, &sup, u), sampleResidualFromRows(&p_s, &p_logits, &qs_s, &q_short, &sup, u));
            try std.testing.expectEqual(refSampleResidual(&p_s, &p_logits, &q_pt, &q_short, &sup, u), sampleResidualFromRows(&p_s, &p_logits, &q_pt, &q_short, &sup, u));
            try std.testing.expectEqual(refSampleResidual(&p_s, &p_logits, &q_deg, &q_short, &sup, u), sampleResidualFromRows(&p_s, &p_logits, &q_deg, &q_short, &sup, u));
        }
    }
}

test "spec/commit proof-anchored: third_pad_bypassed, missing_reset, budget_cut_terminal, cap_branchless, clamp_simplify" {
    const eos = [_]u32{2};

    // proof/spec-commit/SpecCommitRollback.lean:third_pad_bypassed
    // Initial pads=0, anchor=7 (non-pad), drafts=[0,0,0,9]: stop before 3rd pad (accepted=2, stop=0)
    // and leave consecutive_pad=2 so next checkStop increments 2->3 and stops without double-counting.
    const pad_run = [_]u32{ 0, 0, 0, 9 };
    const cut_pad = stopPrefixWithPad(&pad_run, 4, &eos, 0);
    try std.testing.expectEqual(@as(u32, 2), cut_pad.accepted);
    try std.testing.expectEqual(@as(?u32, 0), cut_pad.stop);
    try std.testing.expectEqual(@as(u32, 2), advanceConsecutivePad(0, pad_run[0..cut_pad.accepted]));

    // proof/spec-commit/SpecCommitRollback.lean:missing_reset
    // Initial pads=1, anchor=0 (pads becomes 2), draft=[7]: 7 resets carried pad count to 0 so next 0 passes.
    const reset_draft = [_]u32{7};
    const cut_reset = stopPrefixWithPad(&reset_draft, 1, &eos, 2);
    try std.testing.expectEqual(@as(u32, 1), cut_reset.accepted);
    try std.testing.expectEqual(@as(?u32, null), cut_reset.stop);
    try std.testing.expectEqual(@as(u32, 0), advanceConsecutivePad(2, reset_draft[0..cut_reset.accepted]));

    // Carried pads=2 from anchor=0 stops immediately before draft[0]=0; EOS=0 stops on first 0.
    const at_zero = stopPrefixWithPad(&.{ 0, 9 }, 2, &eos, 2);
    try std.testing.expectEqual(@as(u32, 0), at_zero.accepted);
    try std.testing.expectEqual(@as(?u32, 0), at_zero.stop);
    const eos_zero = stopPrefixWithPad(&.{ 0, 9 }, 2, &.{0}, 0);
    try std.testing.expectEqual(@as(u32, 0), eos_zero.accepted);
    try std.testing.expectEqual(@as(?u32, 0), eos_zero.stop);

    // proof/spec-commit/SpecCommitRollback.lean:budget_cut_terminal
    // completion=9, max_tokens=10, accepted_raw=1, draft=[7]: budget cuts 1->0 with no stop; request is full.
    const budgeted = capAcceptedForBudget(1, 9, 10);
    try std.testing.expectEqual(@as(u32, 0), budgeted);
    const bcut = stopPrefixWithPad(&.{7}, budgeted, &eos, 0);
    try std.testing.expectEqual(@as(u32, 0), bcut.accepted);
    try std.testing.expectEqual(@as(?u32, null), bcut.stop);
    try std.testing.expect(budgetCutTerminal(1, bcut, 9, 10));
    try std.testing.expect(!budgetCutTerminal(0, bcut, 9, 10)); // not shortened by budget
    try std.testing.expect(!budgetCutTerminal(3, cut_pad, 0, 10)); // stopped, not budget-cut

    // proof/spec-commit/SpecCommitRollback.lean:cap_branchless
    try std.testing.expectEqual(@as(u32, 0), capAcceptedForBudget(5, 10, 10));
    try std.testing.expectEqual(@as(u32, 0), capAcceptedForBudget(5, 11, 10));
    try std.testing.expectEqual(@as(u32, 0), capAcceptedForBudget(5, 9, 10));
    try std.testing.expectEqual(@as(u32, 2), capAcceptedForBudget(5, 7, 10));
    try std.testing.expectEqual(@as(u32, 0), capAcceptedForBudget(5, std.math.maxInt(u32), 0));

    // proof/spec-commit/SpecDepthCost.lean:clamp_simplify
    try std.testing.expectEqual(@as(u32, 3), spec_types.clampWidth(6, 5, 3));
    try std.testing.expectEqual(@as(u32, 0), spec_types.clampWidth(6, 5, 0));
    const b: spec_types.Bounds = .{ .min = 3, .max = 7 };
    try std.testing.expectEqual(@as(u32, 0), spec_types.plannerWidth(0, 7, b));
    try std.testing.expectEqual(@as(u32, 3), spec_types.plannerWidth(1, 7, b));
    try std.testing.expectEqual(@as(u32, 2), spec_types.plannerWidth(1, 2, b));
    try std.testing.expectEqual(@as(u32, 0), spec_types.plannerWidth(1, 0, b));
    const pin: spec_types.Bounds = .{ .min = 4, .max = 4 };
    try std.testing.expectEqual(@as(u32, 4), spec_types.plannerWidth(0, 6, pin));
    try std.testing.expectEqual(@as(u32, 2), spec_types.plannerWidth(0, 2, pin));
}

test "splithunt repro: spec/commit FilteredRow bad_min_singleton empties support to id 0" {
    // Anchored to `proof/sampler-stop/SamplerFilters.lean:bad_min_singleton,minP_head`.
    // #1113 fixed GPU `sampler_draw` and `sampler.zig`, but missed CPU `spec/commit.zig:FilteredRow.init`.
    const a = std.testing.allocator;
    const row01 = [_]f32{ 0.0, 1.0 };
    var fr = try FilteredRow.init(a, &row01, null, .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = 2.0 });
    defer fr.deinit(a);
    try std.testing.expectEqual(@as(u32, 1), fr.sample(&row01, null, 0.5));
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), fr.probOf(&row01, null, 1), 1e-9);
}

test "splithunt repro: spec/commit rejectionSampleVerdict emits suppressed id 0 on all_invalid fallback" {
    // Anchored to `proof/sampler-stop/SamplerFilters.lean:all_invalid` and parity with GPU `sampler_draw.rejectionVerdict`.
    // Id 0 is explicitly suppressed (`-inf`), id 1 is unsuppressed (`NaN`): CPU must reject draft 0 and select 1.
    const a = std.testing.allocator;
    const inf = std.math.inf(f32);
    const nan = std.math.nan(f32);
    const v_rows = [_]f32{
        -inf, nan,
        0.0,  1.0,
    };
    const d_rows = [_]f32{ -inf, nan };
    const rv = try rejectionSampleVerdict(a, &v_rows, &d_rows, &.{0}, 2, .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = 0.0 }, null, 1, 0);
    try std.testing.expectEqual(@as(u32, 0), rv.accepted); // suppressed draft 0 must be rejected
    try std.testing.expectEqual(@as(u32, 1), rv.pending); // fallback must pick unsuppressed id 1, not suppressed id 0
}

test "spec/commit: clamped min_p across shortlist/full paths and degenerate fallback with suppress/residual" {
    const a = std.testing.allocator;
    const inf = std.math.inf(f32);
    const nan = std.math.nan(f32);

    // 1. Out-of-range min_p (>1, +inf, NaN, <0) matches effectiveMinP across init, shortlist, and buildFullSorted.
    const row = [_]f32{ 0.0, 2.0, 1.0, -1.0 };
    for ([_]f32{ 2.0, inf }) |big_m| {
        for ([_]sampler.SamplingParams{
            .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = big_m },
            .{ .temperature = 1.0, .top_p = 0.9, .top_k = 3, .min_p = big_m },
        }) |sp| {
            var fr = try FilteredRow.init(a, &row, null, sp);
            defer fr.deinit(a);
            try std.testing.expectEqual(@as(u32, 1), fr.sample(&row, null, 0.5));
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), fr.probOf(&row, null, 1), 1e-9);
            var full = try FilteredRow.buildFullSorted(a, &row, null, sp, 1.0, 2.0, sp.top_k > 0, sp.top_p < 1.0, true);
            defer full.deinit(a);
            try std.testing.expectEqual(@as(u32, 1), full.sample(&row, null, 0.5));
        }
    }
    for ([_]f32{ nan, -1.0 }) |off_m| {
        const sp: sampler.SamplingParams = .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = off_m };
        var fr = try FilteredRow.init(a, &row, null, sp);
        defer fr.deinit(a);
        try std.testing.expectEqual(FilteredRow.Kind.dense, fr.kind);
        try std.testing.expect(fr.probOf(&row, null, 0) > 0.0);
        try std.testing.expect(fr.probOf(&row, null, 1) > fr.probOf(&row, null, 0));
    }

    // 2. Degenerate fallback honors suppress mask (never chooses suppressed id 0) and propagates through residual.
    const sup0 = [_]bool{ true, false, false };
    const sup_nan = [_]f32{ 5.0, nan, -inf };
    var d_nan = try FilteredRow.init(a, &sup_nan, &sup0, .{ .temperature = 1.0 });
    defer d_nan.deinit(a);
    try std.testing.expectEqual(FilteredRow.Kind.degenerate, d_nan.kind);
    try std.testing.expectEqual(@as(u32, 1), d_nan.sample(&sup_nan, &sup0, 0.5));
    try std.testing.expectEqual(@as(f64, 0.0), d_nan.probOf(&sup_nan, &sup0, 0));
    try std.testing.expectEqual(@as(f64, 1.0), d_nan.probOf(&sup_nan, &sup0, 1));

    const sup_fin = [_]f32{ 5.0, 2.0, 3.0 };
    var d_fin = try FilteredRow.init(a, &sup_fin, &sup0, .{ .temperature = 0.0 });
    defer d_fin.deinit(a);
    try std.testing.expectEqual(FilteredRow.Kind.degenerate, d_fin.kind);
    try std.testing.expectEqual(@as(u32, 2), d_fin.sample(&sup_fin, &sup0, 0.5));

    // Residual with non-zero degenerate q_row subtracts mass at q_row.point_id (2), not id 0.
    const p_logits = [_]f32{ 0.0, 0.0, 0.0 };
    var p_dense = try FilteredRow.init(a, &p_logits, &sup0, .{ .temperature = 1.0 });
    defer p_dense.deinit(a);
    try std.testing.expectEqual(@as(u32, 1), sampleResidualFromRows(&p_dense, &p_logits, &d_fin, &sup_fin, &sup0, 0.5));
    try std.testing.expectEqual(@as(u32, 2), sampleResidualFromRows(&d_fin, &sup_fin, &p_dense, &p_logits, &sup0, 0.5));
}

test "splithunt2: spec/commit FilteredRow subnormal temperature inv_t=+inf collapses ordering to lower-id positive logit" {
    const a = std.testing.allocator;
    const logits = [_]f32{ 0.0, 1.0, 10.0 };
    // Tiny positive finite temperature where 1.0 / temperature overflows f32 to +inf.
    // Expected: degenerate/greedy argmax (id 2, logit 10.0), NOT id 1 (logit 1.0) via FLT_MAX tie.
    var fr = try FilteredRow.init(a, &logits, null, .{ .temperature = 1e-40, .top_k = 1, .top_p = 1.0, .min_p = 0.0 });
    defer fr.deinit(a);
    try std.testing.expectEqual(@as(u32, 2), fr.sample(&logits, null, 0.5));
}

test "splithunt3: spec/commit acceptProb must reject NaN and non-finite probabilities instead of returning 1.0" {
    const nan = std.math.nan(f32);
    const pinf = std.math.inf(f32);
    const ninf = -std.math.inf(f32);
    // Zig `@min(1.0, NaN)` returns 1.0 (IEEE minNum), causing 100% unconditional acceptance of corrupted/suppressed drafts!
    try std.testing.expectEqual(@as(f32, 0.0), acceptProb(nan, 0.5));
    try std.testing.expectEqual(@as(f32, 0.0), acceptProb(0.5, nan));
    try std.testing.expectEqual(@as(f32, 0.0), acceptProb(pinf, 0.5));
    try std.testing.expectEqual(@as(f32, 0.0), acceptProb(ninf, 0.5));
    try std.testing.expectEqual(@as(f32, 0.0), acceptProb(-0.1, 0.5));
}

test "repro: spec/commit tiny nonzero residual below 1e-12 samples positive residual token" {
    const a = std.testing.allocator;
    // Swapping tokens 1 and 2 at logit -27.8 yields total_res = exp(-27.8)/(1+exp(-27.8)) ~ 8.45e-13
    // (0 < total_res <= 1e-12). On rejecting draft 1 (p(1)=0), the sole positive-residual token is 2.
    {
        const p_logits = [_]f32{ 0.0, -200.0, -27.8, -200.0 };
        const q_logits = [_]f32{ 0.0, -27.8, -200.0, -200.0 };
        const verify_logits = p_logits ++ p_logits;
        const dense_sp: sampler.SamplingParams = .{ .temperature = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 0.0 };

        const rv = try rejectionSampleVerdict(a, &verify_logits, &q_logits, &.{1}, p_logits.len, dense_sp, null, 42, 0);
        try std.testing.expectEqual(@as(u32, 0), rv.accepted);
        try std.testing.expectEqual(@as(u32, 2), rv.pending);

        var p_dense = try FilteredRow.init(a, &p_logits, null, dense_sp);
        defer p_dense.deinit(a);
        var q_dense = try FilteredRow.init(a, &q_logits, null, dense_sp);
        defer q_dense.deinit(a);
        try std.testing.expectEqual(FilteredRow.Kind.dense, p_dense.kind);
        try std.testing.expectEqual(FilteredRow.Kind.dense, q_dense.kind);
        for ([_]f32{ 1e-6, 0.5, 0.999999 }) |u| {
            try std.testing.expectEqual(@as(u32, 2), sampleResidualFromRows(&p_dense, &p_logits, &q_dense, &q_logits, null, u));
            try std.testing.expectEqual(@as(u32, 2), refSampleResidual(&p_dense, &p_logits, &q_dense, &q_logits, null, u));
        }
        // Identical distributions (total_res == 0.0) still fall back to P (id 0).
        try std.testing.expectEqual(@as(u32, 0), sampleResidualFromRows(&p_dense, &p_logits, &p_dense, &p_logits, null, 0.5));
    }

    // Sparse FilteredRow variant (top_k = 4 on vocab = 5).
    {
        const p_logits = [_]f32{ 0.0, -200.0, -27.8, -200.0, -300.0 };
        const q_logits = [_]f32{ 0.0, -27.8, -200.0, -200.0, -300.0 };
        const verify_logits = p_logits ++ p_logits;
        const sparse_sp: sampler.SamplingParams = .{ .temperature = 1.0, .top_k = 4, .top_p = 1.0, .min_p = 0.0 };

        const rv = try rejectionSampleVerdict(a, &verify_logits, &q_logits, &.{1}, p_logits.len, sparse_sp, null, 42, 0);
        try std.testing.expectEqual(@as(u32, 0), rv.accepted);
        try std.testing.expectEqual(@as(u32, 2), rv.pending);

        var p_sparse = try FilteredRow.init(a, &p_logits, null, sparse_sp);
        defer p_sparse.deinit(a);
        var q_sparse = try FilteredRow.init(a, &q_logits, null, sparse_sp);
        defer q_sparse.deinit(a);
        try std.testing.expectEqual(FilteredRow.Kind.sparse, p_sparse.kind);
        try std.testing.expectEqual(FilteredRow.Kind.sparse, q_sparse.kind);
        for ([_]f32{ 1e-6, 0.5, 0.999999 }) |u| {
            try std.testing.expectEqual(@as(u32, 2), sampleResidualFromRows(&p_sparse, &p_logits, &q_sparse, &q_logits, null, u));
            try std.testing.expectEqual(@as(u32, 2), refSampleResidual(&p_sparse, &p_logits, &q_sparse, &q_logits, null, u));
        }
        try std.testing.expectEqual(@as(u32, 0), sampleResidualFromRows(&p_sparse, &p_logits, &p_sparse, &p_logits, null, 0.5));
    }
}

test "spec/commit: isGreedyEquivalent and stochasticSpecEligible classify top_k=1, top_p<=1e-4, and min_p>=1.0 as greedy-equivalent" {
    const t = std.testing;
    // Greedy / greedy-equivalent configs.
    try t.expect(isGreedyEquivalent(.{ .temperature = 0.0 }));
    try t.expect(isGreedyEquivalent(.{ .temperature = 0.005 }));
    try t.expect(isGreedyEquivalent(.{ .temperature = 1.0, .top_k = 1 }));
    try t.expect(isGreedyEquivalent(.{ .temperature = 1.0, .top_p = 0.0 }));
    try t.expect(isGreedyEquivalent(.{ .temperature = 1.0, .top_p = 1e-6 }));
    try t.expect(isGreedyEquivalent(.{ .temperature = 1.0, .top_p = 1e-4 }));
    try t.expect(isGreedyEquivalent(.{ .temperature = 1.0, .min_p = 1.0 }));
    try t.expect(isGreedyEquivalent(.{ .temperature = 1.0, .min_p = 1.5 }));

    // Stochastic configs remain non-greedy and eligible for stochastic spec when unseeded.
    const stoch: sampler.SamplingParams = .{ .temperature = 1.0, .top_p = 0.95, .top_k = 0, .min_p = 0.0 };
    try t.expect(!isGreedyEquivalent(stoch));
    try t.expect(stochasticSpecEligible(stoch));
    try t.expect(!isGreedyEquivalent(.{ .temperature = 1.0, .top_p = 1e-3 }));
    try t.expect(stochasticSpecEligible(.{ .temperature = 1.0, .top_p = 1e-3 }));

    // Greedy-equivalent filters and NaNs are ineligible for stochastic rejection sampling.
    try t.expect(!stochasticSpecEligible(.{ .temperature = 1.0, .top_p = 1e-6 }));
    try t.expect(!stochasticSpecEligible(.{ .temperature = 1.0, .top_p = 1e-4 }));
    try t.expect(!stochasticSpecEligible(.{ .temperature = 1.0, .top_p = 0.0 }));
    try t.expect(!stochasticSpecEligible(.{ .temperature = 1.0, .top_k = 1 }));
    try t.expect(!stochasticSpecEligible(.{ .temperature = 1.0, .min_p = 1.0 }));
    try t.expect(!stochasticSpecEligible(.{ .temperature = 1.0, .top_p = std.math.nan(f32) }));
    try t.expect(!stochasticSpecEligible(.{ .temperature = 1.0, .min_p = std.math.nan(f32) }));
    try t.expect(!stochasticSpecEligible(.{ .temperature = 1.0, .seed = 42 }));
}
