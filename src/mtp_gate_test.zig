const std = @import("std");
const envEnabled = @import("mtp_gate.zig").envEnabled;

/// Reference CPU simulator for `sushi_mtp_indirect_gate_step` (used by unit tests to pin exact parity).
pub fn simStepGate(
    state: *[4]u32,
    tokens_out: []u32,
    confs_out: []f32,
    cond: []u32,
    full: []const u32,
    tok: u32,
    conf: f32,
    k: u32,
    max_steps: u32,
    vocab_size: u32,
    cum_p_thr: f32,
    step_p_thr: f32,
) bool {
    const was_alive = state[0];
    var next_go: u32 = 0;
    if (was_alive != 0) {
        tokens_out[k] = tok;
        confs_out[k] = conf;
        state[1] = k + 1;
        if (k + 1 < max_steps) {
            const p: f32 = 1.0 / (1.0 + @exp(-conf));
            const cp: f32 = @as(f32, @bitCast(state[2])) * p;
            state[2] = @bitCast(cp);
            const bad_tok = vocab_size != 0 and tok >= vocab_size;
            const stop = bad_tok or std.math.isNan(conf) or cp < cum_p_thr or (k >= 1 and p < step_p_thr);
            next_go = if (stop) 0 else 1;
        }
        state[0] = next_go;
    }
    if (next_go != 0) @memcpy(cond, full) else @memset(cond, 0);
    return next_go != 0;
}

/// Reference CPU simulator for `sushi_mtp_indirect_gate_chain` (used by unit tests to pin exact parity).
pub fn simChainGate(
    count_out: *u32,
    cond: []u32,
    full: []const u32,
    confs: []const f32,
    m_lo: u32,
    m_hi: u32,
    tau_ln: f32,
) bool {
    var sum: f32 = 0.0;
    for (confs[0..m_lo]) |c| {
        if (std.math.isNan(c)) {
            sum = -std.math.inf(f32);
            break;
        }
        sum += @min(0.0, c);
    }
    const go = m_hi > m_lo and sum >= tau_ln;
    count_out.* = if (go) m_hi else m_lo;
    if (go) @memcpy(cond, full) else @memset(cond, 0);
    return go;
}

test "mtp_gate step simulator matches Chonk early-stop semantics at k=1, k=3, and full depth" {
    const cum_thr: f32 = 0.20;
    const step_thr: f32 = 0.28;
    const cases = [_]struct { ps: []const f32, want: u32 }{
        .{ .ps = &.{ 0.19, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99 }, .want = 1 },
        .{ .ps = &.{ 0.85, 0.27, 0.99, 0.99, 0.99, 0.99, 0.99 }, .want = 2 },
        .{ .ps = &.{ 0.55, 0.55, 0.55, 0.99, 0.99, 0.99, 0.99 }, .want = 3 },
        .{ .ps = &.{ 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85 }, .want = 7 },
    };
    for (cases) |tc| {
        var state: [4]u32 = .{ 1, 0, @bitCast(@as(f32, 1.0)), 0 };
        var toks: [7]u32 = @splat(0);
        var confs: [7]f32 = @splat(0);
        const full = [_]u32{ 1, 1, 1, 4, 2, 1 };
        for (tc.ps, 0..) |p, k| {
            var cond: [6]u32 = @splat(99);
            const c: f32 = @log(p / (1.0 - p));
            const go = simStepGate(&state, &toks, &confs, &cond, &full, @intCast(100 + k), c, @intCast(k), 7, 1000, cum_thr, step_thr);
            if (k + 1 < tc.want) {
                try std.testing.expect(go);
                try std.testing.expectEqualSlices(u32, &full, &cond);
            } else {
                try std.testing.expect(!go);
                try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0, 0, 0, 0 }, &cond);
            }
        }
        try std.testing.expectEqual(tc.want, state[1]);
        try std.testing.expectEqual(@as(u32, 0), state[0]);
    }
}

test "mtp_gate chain simulator matches mtpChainLogConf including NaN poisoning" {
    const full = [_]u32{ 8, 1, 1 };
    var cond: [3]u32 = @splat(0);
    var count: u32 = 0;

    // Passes threshold: copies full grid and sets count = m_hi.
    try std.testing.expect(simChainGate(&count, &cond, &full, &.{ -0.2, 0.3, -0.1 }, 3, 6, -0.5));
    try std.testing.expectEqual(@as(u32, 6), count);
    try std.testing.expectEqualSlices(u32, &full, &cond);

    // Fails threshold: clears the previous grid and sets count = m_lo.
    try std.testing.expect(!simChainGate(&count, &cond, &full, &.{ -0.4, -0.3 }, 2, 5, -0.5));
    try std.testing.expectEqual(@as(u32, 2), count);
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0 }, &cond);

    // NaN poisons to -inf.
    cond = @splat(0);
    try std.testing.expect(!simChainGate(&count, &cond, &full, &.{ 0.0, std.math.nan(f32) }, 2, 5, -100.0));
    try std.testing.expectEqual(@as(u32, 2), count);
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0 }, &cond);
}

test "mtp_gate envEnabled defaults true and parses off/0/false" {
    var cache: ?bool = null;
    try std.testing.expect(envEnabled(&cache, "SUSHI_NONEXISTENT_MTP_GATE_TEST_ENV"));
    try std.testing.expect(cache.?);
}

test "mtp_gate step bounds, non-finite confidence and first-step exemption" {
    const t = std.testing;
    for ([_]f32{ std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32), 0, 0 }, [_]u32{ 1, 1, 1, 1, 2 }, [_]bool{ true, false, false, true, false }) |c, tok, want| {
        var state: [4]u32 = .{ 1, 0, @bitCast(@as(f32, 1)), 0 };
        var ids: [8]u32 = @splat(0);
        var confs: [8]f32 = @splat(0);
        var cond: [3]u32 = @splat(99);
        try t.expectEqual(want, simStepGate(&state, &ids, &confs, &cond, &.{ 1, 1, 1 }, tok, c, 0, 8, 2, 0.2, 0.8));
        try t.expectEqual(tok, ids[0]);
        try t.expectEqual(@as(u32, 1), state[1]);
    }
}
