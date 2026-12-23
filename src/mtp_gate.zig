//! Shared GPU indirect-dispatch early-exit gate helpers for speculative MTP drafting.
//! Reused by NemoChonk (`src/mistral5/mistral5_mtp.zig`) and Qwen4 (`src/mtp_round.zig`).
const std = @import("std");
const api = @import("tensor/api.zig");

const A = api.Arr;

/// Maximum indirect-dispatch slots recorded for a single gated draft step/chunk.
/// 256 slots * 12 bytes = 3 KiB per gated step.
pub const max_gate_slots: u32 = 256;
pub const step_state_words: usize = 4;

var step_kernel: ?api.Kernel = null;
var chain_kernel: ?api.Kernel = null;

pub fn stepKernel() !api.Kernel {
    if (step_kernel) |k| return k;
    const k = try api.createKernel(
        "sushi_mtp_indirect_gate_step",
        &.{ "tok_in", "conf_in", "full", "params" },
        &.{ "state", "tokens_out", "confs_out", "cond" },
        "",
        "",
        true,
        false,
    );
    step_kernel = k;
    return k;
}

pub fn chainKernel() !api.Kernel {
    if (chain_kernel) |k| return k;
    const k = try api.createKernel(
        "sushi_mtp_indirect_gate_chain",
        &.{ "confs", "full", "params" },
        &.{ "count_out", "cond" },
        "",
        "",
        true,
        false,
    );
    chain_kernel = k;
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

/// Fixed storage for one synchronous chain decision. The owner reuses it only after readback.
pub const ChainBuffers = struct {
    full: A,
    cond: A,
    count: A,

    pub fn init() !ChainBuffers {
        const words = 3 * max_gate_slots * (@import("mtp_depth_bounds.zig").MAX_DEPTH - 1);
        const full = try api.newData(&@as([words]u32, @splat(0)), &.{words}, .uint32);
        errdefer api.free(full);
        const cond = try api.zeros(&.{words}, .uint32);
        errdefer api.free(cond);
        return .{ .full = full, .cond = cond, .count = try api.zeros(&.{1}, .uint32) };
    }

    pub fn deinit(b: ChainBuffers) void {
        api.free(b.full);
        api.free(b.cond);
        api.free(b.count);
    }
};

pub fn warmStep() !void {
    const state = try api.zeros(&.{4}, .uint32);
    defer api.free(state);
    const token = try api.zeros(&.{1}, .uint32);
    defer api.free(token);
    const conf = try api.zeros(&.{1}, .float32);
    defer api.free(conf);
    const ids = try api.zeros(&.{1}, .uint32);
    defer api.free(ids);
    const cs = try api.zeros(&.{1}, .float32);
    defer api.free(cs);
    const cond = try api.zeros(&.{1}, .uint32);
    defer api.free(cond);
    try encodeStepGate(token, conf, token, cond, state, ids, cs, 0, 1, 1, 0, 0, 0);
}

/// Write into the sole parent. launchInPlace would detach a shared slice on write.
pub fn encodeStepGate(
    tok_in: A,
    conf_in: A,
    full_buf: A,
    cond_buf: A,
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
    if (k >= max_steps or max_steps > api.size(tokens_out) or max_steps > api.size(confs_out) or
        api.size(state) < step_state_words or api.size(tok_in) == 0 or api.size(conf_in) == 0 or
        (@as(u64, k) + 1) * n_words > @min(api.size(full_buf), api.size(cond_buf))) return error.TensorShape;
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
    try cfg.addOutput(api.getShape(cond_buf), .uint32);
    try api.launchInPlace(
        try stepKernel(),
        &.{ tok_in, conf_in, full_buf, params },
        &cfg,
        &.{ state, tokens_out, confs_out, cond_buf },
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
    if (m_lo > api.size(confs) or n_words > @min(api.size(full_buf), api.size(cond_buf)) or api.size(count_out) == 0) return error.TensorShape;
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

test "MTP indirect GPU gates overwrite stale grids, stop at the cap and poison NaN" {
    try api.requireGpu();
    const old = api.engine.setEnabled(true);
    defer @import("test_support.zig").restoreEngine(old);
    const scope = api.enter(api.stream());
    defer scope.end();
    const t = std.testing;
    const grids = [_]u32{ 4, 2, 1, 3, 1, 1 };
    const full = try api.newData(&grids, &.{6}, .uint32);
    defer api.free(full);
    const cond = try api.newData(&grids, &.{6}, .uint32);
    defer api.free(cond);
    const token = try api.newData(&@as(u32, 3), &.{1}, .uint32);
    defer api.free(token);
    const state = try api.newData(&[4]u32{ 1, 0, @bitCast(@as(f32, 1)), 0 }, &.{4}, .uint32);
    defer api.free(state);
    const ids = try api.zeros(&.{3}, .uint32);
    defer api.free(ids);
    const cs = try api.zeros(&.{3}, .float32);
    defer api.free(cs);
    const count = try api.zeros(&.{1}, .uint32);
    defer api.free(count);
    for ([_]f32{ 0, -2, std.math.nan(f32) }, 0..) |c, k| {
        const conf = try api.newData(&c, &.{1}, .float32);
        defer api.free(conf);
        try encodeStepGate(token, conf, full, cond, state, ids, cs, @intCast(k), 3, 4, if (k < 2) 3 else 0, 0.01, 0.28);
        if (k == 1) try t.expectEqualSlices(u32, &.{ 4, 2, 1, 0, 0, 0 }, try api.data(u32, cond));
        try encodeChainGate(conf, full, cond, count, 1, 3, 6, -2);
        try t.expectEqual(@as(u32, if (k < 2) 3 else 1), (try api.data(u32, count))[0]);
        try t.expectEqualSlices(u32, if (k < 2) &grids else &.{ 0, 0, 0, 0, 0, 0 }, try api.data(u32, cond));
    }
    try t.expectEqualSlices(u32, &.{ 3, 3, 0 }, try api.data(u32, ids));
    try t.expectEqual(@as(u32, 2), (try api.data(u32, state))[1]);
}

test "MTP indirect dispatch orders the argument read and suppresses an independent writer" {
    try api.requireGpu();
    const scope = api.enter(api.stream());
    defer scope.end();
    const t = std.testing;
    const conf = try api.newData(&@as(f32, -1), &.{1}, .float32);
    defer api.free(conf);
    const zero = [_]u32{ 0, 0, 0 };
    const args = try api.newData(&zero, &.{3}, .uint32);
    defer api.free(args);
    const full = try api.newData(&zero, &.{3}, .uint32);
    defer api.free(full);
    const count = try api.newData(&zero, &.{1}, .uint32);
    defer api.free(count);
    const sink = try api.newData(&zero, &.{3}, .uint32);
    defer api.free(sink);
    for ([_]f32{ -1, 0 }) |tau| {
        const sentinel = try api.newData(&@as(u32, 99), &.{1}, .uint32);
        defer api.free(sentinel);
        var grid: [3]u32 = @splat(0);
        try api.beginNoKick();
        defer api.endNoKick();
        try encodeChainGate(conf, full, args, count, 1, 2, 3, tau);
        try t.expect(try api.beginDispatchGate(args, 0, &grid, 1));
        try encodeChainGate(conf, full, sink, sentinel, 1, 3, 0, -1);
        const result = api.endDispatchGate();
        try t.expectEqual(1, result.slots);
        try t.expectEqual(0, result.bad);
        try t.expectEqualSlices(u32, &.{ 1, 1, 1 }, &grid);
        try api.writeSharedWords(full, 0, &grid);
        try t.expectEqual(@as(u32, if (tau < 0) 3 else 99), (try api.data(u32, sentinel))[0]);
    }
}

test "MTP indirect dispatch gate suppresses rejected writer when rep_stage repeats a dispatch" {
    try api.requireGpu();
    const rep_stage = @import("rep_stage.zig");
    const scope = api.enter(api.stream());
    defer scope.end();
    const t = std.testing;
    const conf = try api.newData(&@as(f32, -1), &.{1}, .float32);
    defer api.free(conf);
    const zero = [_]u32{ 0, 0, 0 };
    const args = try api.newData(&zero, &.{3}, .uint32);
    defer api.free(args);
    const full = try api.newData(&zero, &.{3}, .uint32);
    defer api.free(full);
    const count = try api.newData(&zero, &.{1}, .uint32);
    defer api.free(count);
    const sink = try api.newData(&zero, &.{3}, .uint32);
    defer api.free(sink);
    const sentinel = try api.newData(&@as(u32, 99), &.{1}, .uint32);
    defer api.free(sentinel);
    var grid: [3]u32 = @splat(0);
    try api.beginNoKick();
    defer api.endNoKick();
    try encodeChainGate(conf, full, args, count, 1, 2, 3, 0);
    try t.expect(try api.beginDispatchGate(args, 0, &grid, 1));
    {
        const rep = rep_stage.enterCount(4);
        defer rep.end();
        try encodeChainGate(conf, full, sink, sentinel, 1, 3, 0, -1);
    }
    const result = api.endDispatchGate();
    try api.writeSharedWords(full, 0, &grid);
    try t.expectEqual(@as(u32, 0), result.bad);
    try t.expectEqual(@as(u32, 99), (try api.data(u32, sentinel))[0]);
}
