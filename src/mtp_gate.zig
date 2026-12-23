//! Shared GPU indirect-dispatch early-exit gate helpers for speculative MTP drafting.
//! Reused by NemoChonk (`src/mistral5/mistral5_mtp.zig`) and Qwen4 (`src/mtp_round.zig`).
const std = @import("std");
const api = @import("tensor/api.zig");
const io_util = @import("io_util.zig");

const A = api.Arr;

/// Maximum indirect-dispatch slots recorded for a single gated draft step/chunk.
/// 256 slots * 12 bytes = 3 KiB per gated step.
pub const max_gate_slots: u32 = 256;
pub const step_state_words: usize = 4;

var step_def_cache: ?api.Kernel = null;
var chain_def_cache: ?api.Kernel = null;

pub fn stepKernel() !api.Kernel {
    if (step_def_cache) |k| return k;
    const k = try api.createKernel(
        "sushi_mtp_indirect_gate_step",
        &.{ "tok_in", "conf_in", "full", "params" },
        &.{ "state", "tokens_out", "confs_out", "cond" },
        "",
        "",
        true,
        false,
    );
    step_def_cache = k;
    return k;
}

pub fn chainKernel() !api.Kernel {
    if (chain_def_cache) |k| return k;
    const k = try api.createKernel(
        "sushi_mtp_indirect_gate_chain",
        &.{ "confs", "full", "params" },
        &.{ "count_out", "cond" },
        "",
        "",
        true,
        false,
    );
    chain_def_cache = k;
    return k;
}

pub fn envEnabled(cache: *?bool, name: [:0]const u8) bool {
    if (cache.*) |v| return v;
    const raw = std.c.getenv(name) orelse {
        cache.* = true;
        return true;
    };
    const span = std.mem.span(raw);
    const on = !(span.len == 0 or std.mem.eql(u8, span, "0") or std.ascii.eqlIgnoreCase(span, "false") or std.ascii.eqlIgnoreCase(span, "off"));
    cache.* = on;
    return on;
}

/// Copies recorded CPU grid words directly into a shared-memory GPU buffer slice before `submit()`.
/// Safe only while `core.beginNoKick()` keeps the current pass open (unsubmitted).
pub fn writeSharedWords(dst_arr: A, word_offset: usize, src: []const u32) !void {
    return api.writeSharedWords(dst_arr, word_offset, src);
}

/// Encodes one step-level Chonk early-stop gate (`sushi_mtp_indirect_gate_step`).
/// `cond_slice` is the `[n_words]` u32 slice inside the round's indirect buffer for step `k + 1`
/// (or a dummy 1-word slice on the last step when `n_words == 0`).
pub fn encodeStepGate(
    tok_in: A,
    conf_in: A,
    full_slice: A,
    cond_slice: A,
    state: A,
    tokens_out: A,
    confs_out: A,
    k: u32,
    max_steps: u32,
    vocab_size: u32,
    n_words: u32,
    cum_p_thr: f32,
    step_p_thr: f32,
) !void {
    const params_host = [6]u32{
        k,
        max_steps,
        vocab_size,
        n_words,
        @bitCast(cum_p_thr),
        @bitCast(step_p_thr),
    };
    const params = try api.newData(&params_host, &.{6}, .uint32);
    defer api.free(params);
    const tpg: c_int = 256;
    var cfg: api.KernelConfig = .{ .grid = .{ tpg, 1, 1 }, .group = .{ tpg, 1, 1 } };
    try cfg.addOutput(api.getShape(state), .uint32);
    try cfg.addOutput(api.getShape(tokens_out), .uint32);
    try cfg.addOutput(api.getShape(confs_out), .float32);
    try cfg.addOutput(api.getShape(cond_slice), .uint32);
    try api.launchInPlace(
        try stepKernel(),
        &.{ tok_in, conf_in, full_slice, params },
        &cfg,
        &.{ state, tokens_out, confs_out, cond_slice },
    );
}

/// Encodes one Qwen4 chunk-A -> chunk-B chain log-confidence gate (`sushi_mtp_indirect_gate_chain`).
pub fn encodeChainGate(
    confs: A,
    full_buf: A,
    cond_buf: A,
    count_out: A,
    m_lo: u32,
    m_hi: u32,
    n_words: u32,
    tau_ln: f32,
) !void {
    const params_host = [4]u32{
        m_lo,
        m_hi,
        n_words,
        @bitCast(tau_ln),
    };
    const params = try api.newData(&params_host, &.{4}, .uint32);
    defer api.free(params);
    const tpg: c_int = 256;
    var cfg: api.KernelConfig = .{ .grid = .{ tpg, 1, 1 }, .group = .{ tpg, 1, 1 } };
    try cfg.addOutput(api.getShape(count_out), .uint32);
    try cfg.addOutput(api.getShape(cond_buf), .uint32);
    try api.launchInPlace(
        try chainKernel(),
        &.{ confs, full_buf, params },
        &cfg,
        &.{ count_out, cond_buf },
    );
}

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
    if (next_go != 0) @memcpy(cond, full);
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
    if (go) @memcpy(cond, full);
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
            var cond: [6]u32 = @splat(0);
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
    _ = io_util;
}

test "mtp_gate chain simulator matches mtpChainLogConf including NaN poisoning" {
    const full = [_]u32{ 8, 1, 1 };
    var cond: [3]u32 = @splat(0);
    var count: u32 = 0;

    // Passes threshold: copies full grid and sets count = m_hi.
    try std.testing.expect(simChainGate(&count, &cond, &full, &.{ -0.2, 0.3, -0.1 }, 3, 6, -0.5));
    try std.testing.expectEqual(@as(u32, 6), count);
    try std.testing.expectEqualSlices(u32, &full, &cond);

    // Fails threshold: leaves cond zeroed and sets count = m_lo.
    cond = @splat(0);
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
