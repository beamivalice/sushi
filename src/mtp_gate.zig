//! Shared GPU indirect-dispatch early-exit gate helpers for speculative MTP drafting.
//! Reused by NemoChonk (`src/mistral5/mistral5_mtp.zig`) and Qwen4 (`src/mtp_round.zig`).
const std = @import("std");
const api = @import("tensor/api.zig");

const A = api.Arr;

/// Maximum indirect-dispatch slots recorded for a single gated draft step/chunk.
/// 256 slots * 12 bytes = 3 KiB per gated step.
pub const max_gate_slots: u32 = 256;
pub const step_state_words: usize = 4;
/// Threshold between `sigmoid(0.0) = 0.5` (all stopped) and `sigmoid(1.0) = 0.731` (any alive)
/// used when `encodeBatchContinueGate` drives `sushi_mtp_indirect_gate_step` for multi-slot batches.
pub const batch_continue_thr: f32 = 0.6;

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
    const state = try api.zeros(&.{step_state_words}, .uint32);
    defer api.free(state);
    const state2 = try api.zeros(&.{step_state_words}, .uint32);
    defer api.free(state2);
    const token = try api.zeros(&.{1}, .uint32);
    defer api.free(token);
    const conf = try api.zeros(&.{1}, .float32);
    defer api.free(conf);
    const ids = try api.zeros(&.{2}, .uint32);
    defer api.free(ids);
    const cs = try api.zeros(&.{2}, .float32);
    defer api.free(cs);
    const full = try api.zeros(&.{3}, .uint32);
    defer api.free(full);
    const cond = try api.zeros(&.{3}, .uint32);
    defer api.free(cond);
    try encodeStepGate(token, conf, full, cond, state, ids, cs, 0, 1, 1, 0, 0, 0);
    // Warm multi-slot continuation helpers (`concat{2,3,4,8,16}_w4`, `red_max_u32`, `cast_u32_f32`) before `seal(true)`.
    try encodeBatchContinueGate(&.{ state, state2 }, full, cond, token, ids, cs, 0, 2, 3);
    try api.evalAll(&.{cond});
}

/// Pure host reference matching `encodeBatchContinueGate`'s `sigmoid(float(max_i(alive[i]))) >= batch_continue_thr` rule.
pub fn batchContinueDecision(alives: []const u32) bool {
    var m: u32 = 0;
    for (alives) |a| m = @max(m, a);
    const p: f32 = 1.0 / (1.0 + @exp(-@as(f32, @floatFromInt(m))));
    return p >= batch_continue_thr;
}

/// Combines per-slot `state_bufs[i][0]` (`0u` stopped, `1u` alive) across `2..16` slots on the GPU
/// and writes `cond_buf[k * n_words .. (k + 1) * n_words]` from `full_buf` iff at least one slot
/// remains alive (`max_i(state_bufs[i][0]) >= 1`). Reuses stock `concat` + `maxAxis` + `astype` +
/// `sushi_mtp_indirect_gate_step` (zero new MSL files).
pub fn encodeBatchContinueGate(
    state_bufs: []const A,
    full_buf: A,
    cond_buf: A,
    zero_tok: A,
    scratch_tok: A,
    scratch_conf: A,
    k: u32,
    max_steps: u32,
    n_words: u32,
) !void {
    if (state_bufs.len < 2 or state_bufs.len > 16 or k + 1 >= max_steps or n_words == 0) return error.TensorShape;
    var slices: [16]A = @splat(api.none);
    defer for (slices[0..state_bufs.len]) |s| api.free(s);
    for (state_bufs, 0..) |sb, i| {
        if (api.size(sb) < step_state_words) return error.TensorShape;
        slices[i] = try api.slice(sb, &.{0}, &.{1}, &.{1});
    }
    const joined = try api.concat(slices[0..state_bufs.len], 0);
    defer api.free(joined);
    const any_u32 = try api.maxAxis(joined, 0, true);
    defer api.free(any_u32);
    const any_f32 = try api.astype(any_u32, .float32);
    defer api.free(any_f32);
    const gate_state_init = [step_state_words]u32{ 1, 0, @bitCast(@as(f32, 1.0)), 0 };
    const gate_state = try api.newData(&gate_state_init, &.{step_state_words}, .uint32);
    defer api.free(gate_state);
    try encodeStepGate(
        zero_tok,
        any_f32,
        full_buf,
        cond_buf,
        gate_state,
        scratch_tok,
        scratch_conf,
        k,
        max_steps,
        0,
        n_words,
        batch_continue_thr,
        0.0,
    );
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

test "MTP batch continue decision threshold separates all-stopped from any-alive" {
    const t = std.testing;
    try t.expect(!batchContinueDecision(&.{ 0, 0 }));
    try t.expect(!batchContinueDecision(&.{ 0, 0, 0, 0, 0, 0, 0, 0 }));
    try t.expect(batchContinueDecision(&.{ 0, 1 }));
    try t.expect(batchContinueDecision(&.{ 1, 0 }));
    try t.expect(batchContinueDecision(&.{ 0, 0, 1, 0 }));
    try t.expect(batchContinueDecision(&.{ 1, 1, 1, 1 }));
    try t.expect(batchContinueDecision(&.{ 0, 2 }));
}

test "MTP batch continue gate copies grids when any slot is alive and zeroes when all stop" {
    try api.requireGpu();
    const old = api.engine.setEnabled(true);
    defer @import("test_support.zig").restoreEngine(old);
    const scope = api.enter(api.stream());
    defer scope.end();
    const t = std.testing;

    try warmStep();

    const grids = [_]u32{ 4, 2, 1, 7, 3, 1 };
    const full = try api.newData(&grids, &.{6}, .uint32);
    defer api.free(full);
    const cond = try api.newData(&[_]u32{ 9, 9, 9, 9, 9, 9 }, &.{6}, .uint32);
    defer api.free(cond);
    const zero_tok = try api.zeros(&.{1}, .uint32);
    defer api.free(zero_tok);
    const scratch_tok = try api.zeros(&.{3}, .uint32);
    defer api.free(scratch_tok);
    const scratch_conf = try api.zeros(&.{3}, .float32);
    defer api.free(scratch_conf);

    const s0 = try api.newData(&[4]u32{ 0, 1, @bitCast(@as(f32, 0.1)), 0 }, &.{4}, .uint32);
    defer api.free(s0);
    const s1 = try api.newData(&[4]u32{ 1, 1, @bitCast(@as(f32, 0.9)), 0 }, &.{4}, .uint32);
    defer api.free(s1);
    const s2 = try api.newData(&[4]u32{ 0, 1, @bitCast(@as(f32, 0.1)), 0 }, &.{4}, .uint32);
    defer api.free(s2);
    const s3 = try api.newData(&[4]u32{ 0, 1, @bitCast(@as(f32, 0.1)), 0 }, &.{4}, .uint32);
    defer api.free(s3);

    // Step k=0: slot 1 alive -> copies grids[0..3], leaves cond[3..6] untouched.
    try encodeBatchContinueGate(&.{ s0, s1, s2, s3 }, full, cond, zero_tok, scratch_tok, scratch_conf, 0, 3, 3);
    try t.expectEqualSlices(u32, &.{ 4, 2, 1, 9, 9, 9 }, try api.data(u32, cond));

    // Step k=1: all stopped -> zeroes cond[3..6], preserves cond[0..3].
    try encodeBatchContinueGate(&.{ s0, s2, s3 }, full, cond, zero_tok, scratch_tok, scratch_conf, 1, 3, 3);
    try t.expectEqualSlices(u32, &.{ 4, 2, 1, 0, 0, 0 }, try api.data(u32, cond));

    // Verify state buffers remain sole after slicing and can still be updated in-place by encodeStepGate.
    const tok_in = try api.newData(&@as(u32, 5), &.{1}, .uint32);
    defer api.free(tok_in);
    const conf_in = try api.newData(&@as(f32, -5.0), &.{1}, .float32);
    defer api.free(conf_in);
    const ids_out = try api.zeros(&.{3}, .uint32);
    defer api.free(ids_out);
    const confs_out = try api.zeros(&.{3}, .float32);
    defer api.free(confs_out);
    const dummy_cond = try api.zeros(&.{1}, .uint32);
    defer api.free(dummy_cond);
    try encodeStepGate(tok_in, conf_in, zero_tok, dummy_cond, s1, ids_out, confs_out, 1, 3, 16, 0, 0.2, 0.28);
    try t.expectEqual(@as(u32, 0), (try api.data(u32, s1))[0]);
    try t.expectEqual(@as(u32, 2), (try api.data(u32, s1))[1]);
    try t.expectEqual(@as(u32, 5), (try api.data(u32, ids_out))[1]);
}

test "MTP gate keeps a flat 5632-wide BF16 residual indirect and covers its last lane" {
    try api.requireGpu();
    const scope = api.enter(api.stream());
    defer scope.end();
    const t = std.testing;
    const ones: [5632]u16 = @splat(0x3f80);
    const x = try api.newData(&ones, &.{ 1, ones.len }, .bfloat16);
    defer api.free(x);
    var grid: [3]u32 = @splat(0);
    const args = try api.newData(&grid, &.{3}, .uint32);
    defer api.free(args);
    try api.beginNoKick();
    defer api.endNoKick();
    try t.expect(try api.beginDispatchGate(args, 0, &grid, 1));
    const y = api.binary(.add, x, x) catch |err| {
        _ = api.endDispatchGate();
        return err;
    };
    defer api.free(y);
    const result = api.endDispatchGate();
    try api.writeSharedWords(args, 0, &grid);
    const out = try api.data(u16, y);
    try t.expectEqual(0, result.bad);
    try t.expectEqual(1, result.slots);
    try t.expectEqual(ones.len, out.len);
    for (out) |v| try t.expectEqual(@as(u16, 0x4000), v);
}
