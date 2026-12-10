//! Shared Rank 2 pure speculation commit, acceptance, prompt-lookup, round-cost observation,
//! and constrained-pending helpers. Strictly paradigm-neutral (zero arch names, zero `Generator`
//! dependency) so autoregressive MTP, parallel block drafters, and legacy 1.x DFlash2 share
//! common mechanics without cross-paradigm imports.
const std = @import("std");
const decode_constraints = @import("../text/decode_constraints.zig");
const log = @import("../log.zig");
const metal_keys = @import("../metal_keys.zig");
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

/// True when a block-drafter round should draft stochastically from `Q` and verify with exact
/// rejection sampling (unseeded non-greedy, non-degenerate filters, no penalties or grammar).
/// Seeded requests keep position-keyed draws for cross-width deterministic replay.
pub fn stochasticSpecEligible(sampling: sampler.SamplingParams) bool {
    if (sampler.isGreedyTemperature(sampling.temperature)) return false;
    if (!std.math.isFinite(sampling.temperature)) return false;
    if (sampling.seed != null) return false;
    if (sampling.top_k == 1) return false;
    if (std.math.isNan(sampling.top_p) or sampling.top_p <= 0.0) return false;
    if (std.math.isNan(sampling.min_p) or sampling.min_p >= 1.0) return false;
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

    inline fn floatKey(x: f32) u32 {
        return metal_keys.floatKey(x, .preserve);
    }

    pub fn init(
        allocator: std.mem.Allocator,
        logits: []const f32,
        suppress: ?[]const bool,
        sampling: sampler.SamplingParams,
    ) !FilteredRow {
        if (logits.len == 0 or !(sampling.temperature > 0.0) or !std.math.isFinite(sampling.temperature)) {
            return .{ .kind = .degenerate };
        }
        const inv_t: f32 = 1.0 / sampling.temperature;
        var max_val: f32 = -std.math.inf(f32);
        for (0..logits.len) |i| {
            const v = scaledVal(logits, suppress, i, inv_t);
            if (v > max_val) max_val = v;
        }
        if (!(max_val > -std.math.inf(f32))) return .{ .kind = .degenerate };

        const do_k = sampling.top_k > 0 and sampling.top_k < logits.len;
        const do_p = sampling.top_p < 1.0;
        const do_m = sampling.min_p > 0.0;

        if (!do_k and !do_p and !do_m) {
            var z: f64 = 0.0;
            for (0..logits.len) |i| {
                const v = scaledVal(logits, suppress, i, inv_t);
                if (v > -std.math.inf(f32)) {
                    const diff = @as(f64, max_val) - @as(f64, v);
                    if (diff < 89.0) z += @exp(-diff);
                }
            }
            if (!(z > 0.0)) return .{ .kind = .degenerate };
            return .{ .kind = .dense, .max_val = max_val, .inv_z = 1.0 / z, .inv_t = inv_t };
        }

        if (!do_k and !do_p and do_m) {
            const lmp: f32 = @log(sampling.min_p);
            var kept_count: usize = 0;
            var z: f64 = 0.0;
            for (0..logits.len) |i| {
                const v = scaledVal(logits, suppress, i, inv_t);
                if (v > -std.math.inf(f32) and v - max_val >= lmp) {
                    kept_count += 1;
                    z += @exp(@as(f64, v) - @as(f64, max_val));
                }
            }
            if (kept_count == 0 or !(z > 0.0)) return .{ .kind = .degenerate };
            var row: FilteredRow = .{ .kind = .sparse, .len = kept_count };
            const dst = try row.allocDst(allocator, kept_count);
            const inv_z = 1.0 / z;
            var w: usize = 0;
            for (0..logits.len) |i| {
                const v = scaledVal(logits, suppress, i, inv_t);
                if (v > -std.math.inf(f32) and v - max_val >= lmp) {
                    dst[w] = .{ .id = @intCast(i), .prob = @floatCast(@exp(@as(f64, v) - @as(f64, max_val)) * inv_z) };
                    w += 1;
                }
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
        // One pass over the vocab: the histogram, plus — when `top_k` alone bounds the row — the
        // candidate entries themselves. `cut` never reaches 31, so every candidate lives in a bucket
        // below 31 and can be kept here instead of re-walking the vocab. The `top_p`-only path needs
        // `rest_exp` accumulated in ascending id order, which needs `cut` first, so it keeps the rescan.
        var counts: [32]u32 = @splat(0);
        var cands: [shortlist_cap]Cand = undefined;
        var n_cands: usize = 0;
        var dropped: [31]u32 = @splat(0);
        for (0..logits.len) |i| {
            const v = scaledVal(logits, suppress, i, inv_t);
            if (!(v > -std.math.inf(f32))) continue;
            const diff = max_val - v;
            const b: usize = if (diff >= 31.0) 31 else @intFromFloat(@max(@as(f32, 0.0), diff));
            counts[b] += 1;
            if (!do_k or b >= 31) continue;
            if (n_cands < shortlist_cap) {
                cands[n_cands] = .{
                    .id = @intCast(i),
                    .key = floatKey(v),
                    .val = v,
                    .exp_w = @exp(@as(f64, v) - @as(f64, max_val)),
                };
                n_cands += 1;
            } else dropped[b] += 1;
        }

        var cut: usize = 31;
        var total: usize = 0;
        if (do_k) {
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
        // `cut` is only known now, and a bucket-31 entry is never a candidate: the fused pass may have
        // to be re-walked when an entry the shortlist needed was dropped for want of room.
        var rescan = !do_k;
        if (do_k) {
            for (0..@min(cut + 1, dropped.len)) |b| {
                if (dropped[b] != 0) rescan = true;
            }
            if (!rescan) {
                var w: usize = 0;
                for (cands[0..n_cands]) |c| {
                    const diff = max_val - c.val;
                    const b: usize = if (diff >= 31.0) 31 else @intFromFloat(@max(@as(f32, 0.0), diff));
                    if (b <= cut) {
                        cands[w] = c;
                        w += 1;
                    }
                }
                n_cands = w;
            }
        }
        if (rescan) {
            n_cands = 0;
            for (0..logits.len) |i| {
                const v = scaledVal(logits, suppress, i, inv_t);
                if (!(v > -std.math.inf(f32))) continue;
                const diff = max_val - v;
                const b: usize = if (diff >= 31.0) 31 else @intFromFloat(@max(@as(f32, 0.0), diff));
                if (b <= cut) {
                    if (n_cands >= shortlist_cap) return null;
                    cands[n_cands] = .{
                        .id = @intCast(i),
                        .key = floatKey(v),
                        .val = v,
                        .exp_w = @exp(@as(f64, v) - @as(f64, max_val)),
                    };
                    n_cands += 1;
                } else if (!do_k and do_p) {
                    const d64 = @as(f64, max_val) - @as(f64, v);
                    if (d64 < 89.0) rest_exp += @exp(-d64);
                }
            }
        }
        if (n_cands == 0) return .{ .kind = .degenerate };
        std.mem.sort(Cand, cands[0..n_cands], {}, candBefore);

        var kept: usize = if (do_k) @min(n_cands, sampling.top_k) else n_cands;
        if (do_p) {
            var z_all: f64 = if (!do_k) rest_exp else 0.0;
            for (cands[0..kept]) |c| z_all += c.exp_w;
            const pz = @as(f64, @max(sampling.top_p, std.math.floatMin(f32))) * z_all;
            var above: f64 = 0.0;
            var n_p: usize = 0;
            for (cands[0..kept]) |c| {
                if (above < pz) n_p += 1;
                above += c.exp_w;
            }
            if (!do_k and n_p == kept and above < pz and rest_exp > 0.0) return null;
            kept = @max(@as(usize, 1), n_p);
        }
        if (do_m) {
            const lmp: f32 = @log(sampling.min_p);
            var n_m: usize = 0;
            while (n_m < kept and cands[n_m].val - max_val >= lmp) : (n_m += 1) {}
            kept = @max(@as(usize, 1), n_m);
        }

        var z_kept: f64 = 0.0;
        for (cands[0..kept]) |c| z_kept += c.exp_w;
        if (!(z_kept > 0.0)) return .{ .kind = .degenerate };

        var row: FilteredRow = .{ .kind = .sparse };
        const dst = try row.allocDst(allocator, kept);
        const inv_z = 1.0 / z_kept;
        for (cands[0..kept], dst) |c, *o| {
            o.* = .{ .id = c.id, .prob = @floatCast(c.exp_w * inv_z) };
        }
        std.mem.sort(ProbEntry, dst, {}, entryById);
        return row;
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
        if (do_m) {
            const lmp: f32 = @log(sampling.min_p);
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
        if (finite_kept == 0 or !(z_kept > 0.0)) return .{ .kind = .degenerate };

        var row: FilteredRow = .{ .kind = .sparse };
        const dst = try row.allocDst(allocator, finite_kept);
        const inv_z = 1.0 / z_kept;
        for (sorted[0..finite_kept], dst) |id, *o| {
            const v = scaledVal(logits, suppress, id, inv_t);
            const diff = @as(f64, max_val) - @as(f64, v);
            const w: f64 = if (diff < 89.0) @exp(-diff) else 0.0;
            o.* = .{ .id = id, .prob = @floatCast(w * inv_z) };
        }
        std.mem.sort(ProbEntry, dst, {}, entryById);
        return row;
    }

    pub fn probOf(self: *const FilteredRow, logits: []const f32, suppress: ?[]const bool, id: u32) f64 {
        return switch (self.kind) {
            .degenerate => if (id == 0) 1.0 else 0.0,
            .point_mass => if (id == self.point_id) 1.0 else 0.0,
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

    pub fn sample(self: *const FilteredRow, logits: []const f32, suppress: ?[]const bool, u: f32) u32 {
        return switch (self.kind) {
            .degenerate => 0,
            .point_mass => self.point_id,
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
                for (0..logits.len) |i| {
                    const p = self.probOf(logits, suppress, @intCast(i));
                    if (p > 0.0) {
                        last = @intCast(i);
                        cdf += p;
                        if (cdf >= target) break :blk last;
                    }
                }
                break :blk last;
            },
        };
    }
};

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
    switch (p_row.kind) {
        .degenerate => return 0,
        .point_mass => return p_row.point_id,
        .sparse => {
            const ps = p_row.entries();
            if (ps.len == 0) return 0;
            const qs = if (q_row.kind == .sparse) q_row.entries() else &[_]ProbEntry{};
            var total_res: f64 = 0.0;
            var qi: usize = 0;
            for (ps) |pe| {
                const q_val: f64 = if (q_row.kind == .sparse) blk: {
                    while (qi < qs.len and qs[qi].id < pe.id) : (qi += 1) {}
                    break :blk if (qi < qs.len and qs[qi].id == pe.id) @as(f64, qs[qi].prob) else 0.0;
                } else q_row.probOf(q_logits, suppress, pe.id);
                const r = @max(0.0, @as(f64, pe.prob) - q_val);
                total_res += r;
            }
            if (!(total_res > 1e-12)) return p_row.sample(p_logits, suppress, u);
            const target = @as(f64, u) * total_res;
            var cdf: f64 = 0.0;
            var last_pos: u32 = ps[ps.len - 1].id;
            qi = 0;
            for (ps) |pe| {
                const q_val: f64 = if (q_row.kind == .sparse) blk: {
                    while (qi < qs.len and qs[qi].id < pe.id) : (qi += 1) {}
                    break :blk if (qi < qs.len and qs[qi].id == pe.id) @as(f64, qs[qi].prob) else 0.0;
                } else q_row.probOf(q_logits, suppress, pe.id);
                const r = @max(0.0, @as(f64, pe.prob) - q_val);
                if (r > 0.0) {
                    last_pos = pe.id;
                    cdf += r;
                    if (cdf >= target) return pe.id;
                }
            }
            return last_pos;
        },
        .dense => {
            const qs = if (q_row.kind == .sparse) q_row.entries() else &[_]ProbEntry{};
            var total_res: f64 = 0.0;
            var qi: usize = 0;
            for (0..p_logits.len) |i| {
                const id: u32 = @intCast(i);
                const p_val = p_row.probOf(p_logits, suppress, id);
                const q_val: f64 = if (q_row.kind == .sparse) blk: {
                    while (qi < qs.len and qs[qi].id < id) : (qi += 1) {}
                    break :blk if (qi < qs.len and qs[qi].id == id) @as(f64, qs[qi].prob) else 0.0;
                } else q_row.probOf(q_logits, suppress, id);
                total_res += @max(0.0, p_val - q_val);
            }
            if (!(total_res > 1e-12)) return p_row.sample(p_logits, suppress, u);
            const target = @as(f64, u) * total_res;
            var cdf: f64 = 0.0;
            var last_pos: u32 = 0;
            qi = 0;
            for (0..p_logits.len) |i| {
                const id: u32 = @intCast(i);
                const p_val = p_row.probOf(p_logits, suppress, id);
                const q_val: f64 = if (q_row.kind == .sparse) blk: {
                    while (qi < qs.len and qs[qi].id < id) : (qi += 1) {}
                    break :blk if (qi < qs.len and qs[qi].id == id) @as(f64, qs[qi].prob) else 0.0;
                } else q_row.probOf(q_logits, suppress, id);
                const r = @max(0.0, p_val - q_val);
                if (r > 0.0) {
                    last_pos = id;
                    cdf += r;
                    if (cdf >= target) return id;
                }
            }
            return last_pos;
        },
    }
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
