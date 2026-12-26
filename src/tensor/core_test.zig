//! Unit and contract tests for `src/tensor/core.zig`.

const std = @import("std");
const metal = @import("../metal.zig");
const mlx = @import("../tensor.zig");
const fill_marks = @import("../fill_marks.zig");
const plan = @import("plan/plan_api.zig");
const matmul = @import("matmul.zig");
const pool_class = @import("pool_class.zig");
const storage = @import("storage.zig");
const pass_mod = @import("pass.zig");
const err_name = @import("../err_name.zig");
const core = @import("core.zig");
const expectError = @import("../test_expect.zig").expectError;

const gpa = storage.gpa;
const PassSeq = core.PassSeq;
const RdmaSeq = core.RdmaSeq;

test "zeros over a buffer new from the device writes nothing, and one over a reused buffer fills it" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const ops = @import("ops.zig");
    try core.sync();
    // A size class the pool holds no free buffer of once trimmed: the first ask is the device's.
    core.trim();
    const shape = [_]c_int{ 3, 1 << 20 };
    const bytes: usize = 3 << 20;
    const filled0 = core.stats().zero_fill_bytes;
    {
        const fresh_zeros = try ops.zeros(&shape, .uint8);
        defer core.release(fresh_zeros);
        try t.expectEqual(filled0, core.stats().zero_fill_bytes);
        try t.expect(std.mem.allEqual(u8, try core.hostBytes(fresh_zeros), 0));
        // What its holder writes goes back to the pool with the buffer.
        @memset(try core.hostBytes(fresh_zeros), 0xa5);
    }
    const reused = try ops.zeros(&shape, .uint8);
    defer core.release(reused);
    try t.expectEqual(filled0 + bytes, core.stats().zero_fill_bytes);
    try t.expect(std.mem.allEqual(u8, try core.hostBytes(reused), 0));
    // A plain ask of a new buffer that its holder wrote is not zeros to the next `zeros` either.
    core.trim();
    {
        const plain = try core.freshForHost(.uint8, &shape);
        defer core.release(plain);
        @memset(try core.hostBytes(plain), 0x5a);
    }
    const after_plain = try ops.zeros(&shape, .uint8);
    defer core.release(after_plain);
    try t.expect(std.mem.allEqual(u8, try core.hostBytes(after_plain), 0));
    // `fresh` and `ops.reserve` clear `known_zero` defensively so callers cannot misuse `takeZero` on them.
    core.trim();
    {
        const f = try core.fresh(.uint8, &.{ 4, 1 << 20 });
        defer core.release(f);
        try t.expect(!f.store.known_zero);
        const r = try ops.reserve(&.{ 6, 1 << 20 }, .uint8);
        defer core.release(r);
        try t.expect(!r.store.known_zero);
    }
    // With poison on, a new buffer is poisoned, so it is filled like any other.
    core.poison.byte = 0x7f;
    defer core.poison.byte = null;
    core.release(try ops.zeros(&.{ 5, 1 << 20 }, .uint8));
    core.trim();
    const filled1 = core.stats().zero_fill_bytes;
    const poisoned = try ops.zeros(&.{ 5, 1 << 20 }, .uint8);
    defer core.release(poisoned);
    try t.expectEqual(filled1 + (5 << 20), core.stats().zero_fill_bytes);
    try t.expect(std.mem.allEqual(u8, try core.hostBytes(poisoned), 0));
}

test "a long open pass holds no more than it uses plus the bytes it may free before it is handed over" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const ops = @import("ops.zig");
    try core.sync();
    core.trim();
    // 8 MB a step, each step's input freed after it: in use stays at two steps while the pass grows.
    const rows = 2048;
    var x = try core.fresh(.float32, &.{ rows, 1024 });
    @memset(try core.hostBytes(x), 0);
    const held0 = core.stats().pool_bytes;
    var step: usize = 0;
    while (step < 400) : (step += 1) {
        const y = try ops.unary(.negative, x);
        core.release(x);
        x = y;
    }
    defer core.release(x);
    const in_use = core.stats().pool_bytes - core.stats().pool_free;
    try t.expect(core.stats().pool_bytes - held0 <= in_use + pass_mod.pass_freed_cap + 2 * 8 * 1024 * 1024);
}

test "a pass encodes its dispatches by dependency level: two chains made one after the other run side by side, one barrier between their two levels" {
    _ = metal.device() catch return error.SkipZigTest;
    const ops = @import("ops.zig");
    try core.sync();
    var x = [2]*core.Tensor{ try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{4}), try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 5, 6, 7, 8 }), .float32, &.{4}) };
    const b0 = core.stats().barriers;
    // Made A1 A2 B1 B2 in one pass (the first kick comes after 4); encoded A1 B1 | A2 B2, where made order gave 2.
    for (0..2) |c| for (0..2) |_| {
        const y = try ops.binary(.add, x[c], x[c]);
        core.release(x[c]);
        x[c] = y;
    };
    try core.sync();
    try std.testing.expectEqual(@as(u64, 1), core.stats().barriers - b0);
    var got: [2][4]f32 = undefined;
    for (x, &got) |t, *g| {
        g.* = std.mem.bytesAsSlice(f32, try core.hostRead(t))[0..4].*;
        core.release(t);
    }
    try std.testing.expectEqualSlices(f32, &.{ 4, 8, 12, 16, 20, 24, 28, 32 }, &@as([8]f32, @bitCast(got)));
}

test "the pool keeps no more free bytes than its free cap, as MLX's cache keeps no more than its limit" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    try core.sync();
    core.trim();
    const was = core.free_cap;
    defer core.free_cap = was;
    core.free_cap = 32 * 1024 * 1024;
    // Buffers of eleven size classes, each freed once no pass binds it: none is asked for again.
    var mb: usize = 1;
    while (mb <= 1024) : (mb *= 2) {
        const a = try core.fresh(.uint8, &.{@intCast(mb * 1024 * 1024 / 4 * 3)});
        core.release(a);
        try t.expect(core.stats().pool_free <= core.free_cap.?);
    }
}

test "a fresh tensor comes from the pool and goes back to it" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const a = try core.fresh(.float32, &.{ 3, 5 });
    try t.expectEqual(@as(usize, 15), a.size());
    try t.expectEqual(@as(usize, 60), a.nbytes());
    try t.expectEqualSlices(usize, &.{ 5, 1 }, a.strides[0..2]);
    try t.expect(a.rowContiguous());
    const first = a.store;
    const pooled = core.stats().pool_bytes;
    core.release(a);
    const b = try core.fresh(.uint8, &.{100});
    defer core.release(b);
    try t.expectEqual(first, b.store);
    try t.expectEqual(pooled, core.stats().pool_bytes);
}

test "a tensor used after its release is refused by name, before its box or store is reused" {
    _ = metal.device() catch return error.SkipZigTest;
    const a = try core.fresh(.uint8, &.{100});
    const h = core.handle(a);
    core.release(a);
    try expectError(error.TensorUnsupported, core.take(h));
    try expectError(error.TensorUnsupported, core.ready(h));
    core.refused_why = null;
}

test "a second release of a tensor is refused by name: its box and its store are given back once" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const a = try core.fresh(.uint8, &.{100});
    core.release(a);
    const free_bytes = core.poolFree();
    const refused = core.doubleReleases();
    core.release(a);
    try t.expectEqual(refused + 1, core.doubleReleases());
    try t.expect(mlx.takeErrorIf("released twice"));
    try t.expectEqual(free_bytes, core.poolFree());
    const b = try core.fresh(.uint8, &.{100});
    defer core.release(b);
    const c = try core.fresh(.uint8, &.{100});
    defer core.release(c);
    try t.expect(b != c and b.store != c.store);
}

test "the pool's held high-water counts the free buffers it keeps, which the in-use one does not" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const mb = 1 << 20;
    try core.sync();
    core.resetPoolPeak(.process);
    try t.expectEqual(core.poolTotal(), core.poolHeldPeak(.process));
    const a = try core.fresh(.uint8, &.{9 * mb + 5});
    core.release(a);
    // `a` is free but kept: what Metal holds stays at its fullest after the in-use bytes fell back.
    const held = core.poolTotal();
    const b = try core.fresh(.uint8, &.{17 * mb + 5});
    core.release(b);
    try t.expect(core.poolHeldPeak(.process) >= held + 17 * mb);
    try t.expect(core.poolHeldPeak(.process) > core.poolPeak(.process));
    core.resetPoolPeak(.process);
    try t.expectEqual(core.poolTotal(), core.poolHeldPeak(.process));
}

test "the pool's high-waters keep what was in use at its fullest, each from its own reset" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const mb = 1 << 20;
    try core.sync();
    core.resetPoolPeak(.process);
    core.resetPoolPeak(.phase);
    const in_use = core.poolTotal() - core.poolFree();
    try t.expectEqual(in_use, core.poolPeak(.process));
    const a = try core.fresh(.uint8, &.{9 * mb + 5});
    const full = core.poolTotal() - core.poolFree();
    try t.expect(full >= in_use + 9 * mb);
    core.release(a);
    try t.expectEqual(full, core.poolPeak(.process));
    core.resetPoolPeak(.phase);
    try t.expectEqual(in_use, core.poolPeak(.phase));
    const b = try core.fresh(.uint8, &.{3 * mb + 5});
    const part = core.poolTotal() - core.poolFree();
    core.release(b);
    try t.expectEqual(part, core.poolPeak(.phase));
    try t.expectEqual(full, core.poolPeak(.process));
}

test "the pool peak trace keeps the tensors in use at the pool's fullest, each with its caller, from the last reset" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const mb = 1 << 20;
    core.peak_trace_hook = true;
    defer core.peak_trace_hook = null;
    try core.sync();
    core.resetPoolPeak(.process);
    const a = try core.fresh(.uint8, &.{5 * mb});
    const b = try core.fresh(.uint8, &.{7 * mb});
    core.release(b);
    const c = try core.fresh(.uint8, &.{mb});
    core.release(c);
    core.release(a);
    // The fullest was a and b together; c came after b went.
    var sum: u64 = 0;
    for (core.peakTrace()) |ask| {
        try t.expect(ask.at[0] != 0);
        sum += ask.len;
    }
    try t.expectEqual(@as(usize, 2), core.peakTrace().len);
    try t.expectEqual(@as(u64, 12 * mb), sum);
    core.resetPoolPeak(.process);
    try t.expectEqual(@as(usize, 0), core.peakTrace().len);
}

test "the pool's byte mirrors follow every allocation, return and release, and an emptied pool reads zero" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const mb = 1 << 20;
    try core.sync();
    core.trim();
    try t.expectEqual(core.stats().pool_bytes, core.poolTotal());
    try t.expectEqual(core.stats().pool_free, core.poolFree());
    const in_use = core.poolTotal() - core.poolFree();
    const a = try core.fresh(.uint8, &.{3 * mb + 5});
    const b = try core.fresh(.uint8, &.{9 * mb + 5});
    try t.expectEqual(core.stats().pool_bytes, core.poolTotal());
    try t.expect(core.poolTotal() - core.poolFree() >= in_use + 12 * mb);
    core.release(a);
    core.release(b);
    try core.sync();
    try t.expectEqual(core.stats().pool_free, core.poolFree());
    try t.expect(core.poolFree() >= 12 * mb);
    core.trim();
    try t.expectEqual(@as(u64, 0), core.poolFree());
    try t.expectEqual(core.stats().pool_bytes, core.poolTotal());
    try t.expectEqual(in_use, core.poolTotal());
}

test "under a budget the pool gives its free buffers up for a new one, and refuses what does not fit" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const s = try core.test_hooks.getState();
    const was = s.pool.pool_limit;
    defer s.pool.pool_limit = was;
    const mb = 1 << 20;
    // Nothing free to start with, so the free lists hold only what this test returns.
    try core.sync();
    try core.budget(0);
    s.pool.pool_limit = null;
    const kept = try core.fresh(.uint8, &.{3 * mb + 5});
    defer core.release(kept);
    const a = try core.fresh(.uint8, &.{5 * mb + 5});
    const b = try core.fresh(.uint8, &.{7 * mb + 5});
    core.release(a);
    core.release(b);
    try core.sync();
    // The budget counts from the buffers of the tensors in use; the free buffers past it go, the largest first.
    const in_use = core.stats().pool_bytes - core.stats().pool_free;
    try core.budget(6 * mb);
    const held = core.stats();
    try t.expect(held.pool_bytes <= in_use + 6 * mb);
    try t.expectEqual(@as(usize, 0), s.pool.free[pool_class.classOf(7 * mb + 5)].items.len);
    try t.expectEqual(@as(usize, 1), s.pool.free[pool_class.classOf(5 * mb + 5)].items.len);
    // A new size inside the budget takes the room of the free buffer.
    const c = try core.fresh(.uint8, &.{4 * mb + 5});
    try t.expectEqual(@as(usize, 0), s.pool.free[pool_class.classOf(5 * mb + 5)].items.len);
    try t.expect(core.stats().pool_bytes <= in_use + 6 * mb);
    // One past it is refused, and the pool is as it was.
    const before = core.stats().pool_bytes;
    try expectError(error.PoolOverBudget, core.fresh(.uint8, &.{9 * mb}));
    try t.expectEqual(before, core.stats().pool_bytes);
    core.release(c);
}

test "a budget bounds what is made after it, never the size rounding of the tensors in use before it" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const s = try core.test_hooks.getState();
    const was = s.pool.pool_limit;
    defer s.pool.pool_limit = was;
    const mb = 1 << 20;
    try core.sync();
    core.trim();
    // A tensor one byte past a size class holds its whole next class: 4 MB more than it asks at 64 MB.
    const held = try core.fresh(.uint8, &.{64 * mb + 1});
    defer core.release(held);
    try t.expect(pool_class.classBytes(pool_class.classOf(64 * mb + 1)) - (64 * mb + 1) > 3 * mb);
    const want = pool_class.classBytes(pool_class.classOf(8 * mb));
    try core.budget(want);
    const made = try core.fresh(.uint8, &.{8 * mb});
    core.release(made);
}

test "under a budget the pool hands the open pass over for the free buffers it binds, rather than refuse" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const ops = @import("ops.zig");
    const s = try core.test_hooks.getState();
    const was = s.pool.pool_limit;
    defer s.pool.pool_limit = was;
    try core.sync();
    core.trim();
    const mb = 1 << 20;
    const x = try core.fresh(.float32, &.{ 2048, 1024 });
    @memset(try core.hostBytes(x), 0);
    // The open pass binds x, so its buffer, freed, cannot go until that pass is handed over.
    const y = try ops.unary(.negative, x);
    defer core.release(y);
    core.release(x);
    try t.expect(s.sched.pass != null);
    const want = pool_class.classBytes(pool_class.classOf(7 * mb));
    s.pool.pool_limit = s.stats.pool_bytes - pool_class.classBytes(pool_class.classOf(8 * mb)) + want;
    const z = try core.fresh(.uint8, &.{7 * mb});
    core.release(z);
    try t.expect(s.stats.pool_bytes <= s.pool.pool_limit.?);
}

test "what is built with the cap lifted stays, and the cap comes back raised by it" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = try core.test_hooks.getState();
    const was = s.pool.pool_limit;
    defer s.pool.pool_limit = was;
    const mb = 1 << 20;
    try core.sync();
    try core.budget(0);
    try expectError(error.PoolOverBudget, core.fresh(.uint8, &.{3 * mb}));
    const lifted = core.uncapped();
    const kept = try core.fresh(.uint8, &.{3 * mb});
    defer core.release(kept);
    const scratch = try core.fresh(.uint8, &.{5 * mb});
    core.release(scratch);
    try core.sync();
    core.capped(lifted);
    // The cap is the old one and what stayed: the scratch's buffer went, and nothing more fits.
    try t.expectEqual(lifted.limit.? + pool_class.classBytes(pool_class.classOf(3 * mb)), s.pool.pool_limit.?);
    try t.expectEqual(@as(usize, 0), s.pool.free[pool_class.classOf(5 * mb)].items.len);
    try expectError(error.PoolOverBudget, core.fresh(.uint8, &.{3 * mb}));
}

test "a tensor handle carries the engine tag while empty handles do not" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const a = try core.fresh(.int32, &.{4});
    defer core.release(a);
    const h = core.handle(a);
    try t.expect(core.isOurs(h));
    try t.expectEqual(a, core.of(h));
    const scalar = mlx.mlx_array_new_float(1);
    defer _ = mlx.mlx_array_free(scalar);
    try t.expect(core.isOurs(scalar));
    try t.expect(!core.isOurs(mlx.mlx_array_new()));
    try t.expect(core.isStream(core.stream()));
}

test "host bytes copied in are the tensor's bytes, and a view shares them" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const data = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const a = try core.fromHost(std.mem.sliceAsBytes(&data), .float32, &.{ 2, 3 });
    defer core.release(a);
    const v = try core.share(a);
    defer core.release(v);
    try t.expectEqual(@as(u32, 2), a.store.refs);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&data), try core.hostBytes(v));
    try expectError(error.TensorShape, core.fromHost(std.mem.sliceAsBytes(&data), .float32, &.{ 2, 2 }));
}

/// A test recording: its recorder and, dry, its driver.
const TestRecording = struct {
    recorder: plan.Recorder,
    driver: plan.Driver,

    fn begin(self: *TestRecording, dry: ?core.Fill) !void {
        self.recorder = plan.Recorder.begin(std.testing.allocator);
        self.driver = .{ .gpa = std.testing.allocator };
        try core.beginRecording(if (dry) |f| .{ .dry = .{ .driver = &self.driver, .fill = f } } else .real, &self.recorder);
    }

    fn deinit(self: *TestRecording) void {
        self.driver.deinit();
        self.recorder.deinit();
    }
};

/// A forward in small: an op's output read back, then a scratch sized by the bytes read when `steer`.
fn readThenAsk(steer: bool) !void {
    const ops = @import("ops.zig");
    const ones = [_]f32{ 1, 1, 1, 1 };
    const a = try core.fromHost(std.mem.sliceAsBytes(&ones), .float32, &.{4});
    defer core.release(a);
    const sum = try ops.binary(.add, a, a);
    defer core.release(sum);
    const ids = try ops.astype(sum, .uint32);
    defer core.release(ids);
    const got = std.mem.bytesAsSlice(u32, try core.hostResult(ids, 8));
    const scratch = try core.fresh(.float32, &.{@intCast(if (steer) 1 + got[0] else 4)});
    core.release(scratch);
}

test "a dry recording refuses a host read of its own GPU work by name, and answers a classified one under its fill" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    const ones = [_]f32{ 1, 1, 1 };
    for ([_]core.Fill{ .zeros, .ramp }) |fill| {
        var r: TestRecording = undefined;
        try r.begin(fill);
        defer r.deinit();
        defer core.endRecording() catch {};
        const a = try core.fromHost(std.mem.sliceAsBytes(&ones), .float32, &.{3});
        defer core.release(a);
        // Bytes the host filled read as they were filled.
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&ones), try core.readBytes(a));
        const b = try ops.binary(.add, a, a);
        defer core.release(b);
        try expectError(error.DryReadback, core.readBytes(b));
        const got = std.mem.bytesAsSlice(u32, try core.hostResult(b, 2));
        try t.expectEqualSlices(u32, if (fill == .zeros) &.{ 0, 0, 0 } else &.{ 1, 0, 1 }, @alignCast(got));
        try t.expectEqual(@as(u32, 2), core.recordingReadbacks().all);
        try t.expectEqual(@as(u32, 1), core.recordingReadbacks().results);
        try expectError(error.DryHostWrite, core.hostBytes(b));
    }
}

test "two fills of a dry recording give one trace where a classified readback steers nothing, and part where it steers a size" {
    const t = std.testing;
    try mlx.requireGpu();
    for ([_]bool{ false, true }) |steer| {
        var under: [2]TestRecording = undefined;
        for (&under, [_]core.Fill{ .zeros, .ramp }) |*r, fill| {
            try r.begin(fill);
            defer core.endRecording() catch {};
            try readThenAsk(steer);
        }
        defer for (&under) |*r| r.deinit();
        const d = plan.trace_mod.firstDifference(under[0].recorder.view(), under[1].recorder.view());
        const want: ?plan.trace_mod.Difference = if (steer) .{ .what = .asks, .at = 3 } else null;
        try t.expectEqual(want, d);
    }
}

test "concatenate coalescing: dry and real recordings match identically on GPU scratch and fromHost bases" {
    const t = std.testing;
    const ops = @import("ops.zig");
    try mlx.requireGpu();
    const vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var recs: [2]TestRecording = undefined;
    for (&recs, [_]?core.Fill{ null, .zeros }) |*r, dry_fill| {
        try r.begin(dry_fill);
        defer core.endRecording() catch {};

        // 1. Host-filled base (`for_host = true`): must NOT coalesce in either `.real` or `.dry`.
        const h = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{ 1, 4, 2 });
        defer core.release(h);
        const h0 = try ops.slice(h, &.{ 0, 0, 0 }, &.{ 1, 2, 2 }, &.{ 1, 1, 1 });
        defer core.release(h0);
        const h1 = try ops.slice(h, &.{ 0, 2, 0 }, &.{ 1, 4, 2 }, &.{ 1, 1, 1 });
        defer core.release(h1);
        const hj = try ops.concatenate(&.{ h0, h1 }, 1);
        defer core.release(hj);
        try t.expect(hj.store != h.store);

        // 2. GPU-scratch base (`ops.binary`): MUST coalesce zero-copy in BOTH `.real` and `.dry`.
        const g = try ops.binary(.add, h, h);
        defer core.release(g);
        const g0 = try ops.slice(g, &.{ 0, 0, 0 }, &.{ 1, 2, 2 }, &.{ 1, 1, 1 });
        defer core.release(g0);
        const g1 = try ops.slice(g, &.{ 0, 2, 0 }, &.{ 1, 4, 2 }, &.{ 1, 1, 1 });
        defer core.release(g1);
        const gj = try ops.concatenate(&.{ g0, g1 }, 1);
        defer core.release(gj);
        try t.expectEqual(g.store, gj.store);
    }
    defer for (&recs) |*r| r.deinit();
    try t.expectEqual(@as(?plan.trace_mod.Difference, null), plan.trace_mod.firstDifference(recs[0].recorder.view(), recs[1].recorder.view()));
}

test "a store a dry recording made, or wrote over, is refused by name where the host reads it after" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    const ones = [_]f32{ 1, 2, 3, 4 };
    const nine = [_]f32{9};
    const one = try core.fromHost(std.mem.sliceAsBytes(&nine), .float32, &.{1});
    defer core.release(one);
    // A write pending from before the recording, on a store it alone holds: settled dry, it writes over that store.
    const owed = blk: {
        const a = try core.fromHost(std.mem.sliceAsBytes(&ones), .float32, &.{4});
        defer core.release(a);
        break :blk try ops.sliceUpdate(a, one, &.{0}, &.{1});
    };
    defer core.release(owed);
    var r: TestRecording = undefined;
    try r.begin(.zeros);
    defer r.deinit();
    const made = blk: {
        defer core.endRecording() catch {};
        try ops.settle(owed);
        break :blk try ops.binary(.add, owed, owed);
    };
    defer core.release(made);
    try expectError(error.DryStore, core.hostRead(made));
    try expectError(error.DryStore, core.hostRead(owed));
    // A store it only read stays the host's to read.
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&nine), try core.hostRead(one));
}

/// `run` recorded dry and sized with first-fit.
fn planOfTest(run: anytype) !plan.region.Need {
    return planOfTestWith(run, 0);
}

fn planOfTestWith(run: anytype, guard: u64) !plan.region.Need {
    var r: TestRecording = undefined;
    try r.begin(.zeros);
    defer r.deinit();
    {
        defer core.endRecording() catch {};
        try run.go();
    }
    var tr = try r.recorder.end();
    defer tr.deinit();
    return plan.region.needWithGuard(std.testing.allocator, &tr, 256, guard);
}

fn arenaOfTest(need: plan.region.Need) !void {
    try core.arenaFor(.{ .g = need.scratch, .h = need.host });
}

/// A forward in small, read out into `out`: `2a^2 + a` of the ramp `a`, with a scratch that dies before a later one is
/// made, so its plan puts both on one place; `keep` leaves the result alive past the forward.
const SmallForward = struct {
    n: c_int,
    out: []f32,
    kept: ?*?*core.Tensor = null,

    fn go(self: SmallForward) !void {
        const ops = @import("ops.zig");
        var ramp: [64]f32 = undefined;
        for (&ramp, 0..) |*v, i| v.* = @floatFromInt(i);
        const n: usize = @intCast(self.n);
        const a = try core.fromHost(std.mem.sliceAsBytes(ramp[0..n]), .float32, &.{self.n});
        defer core.release(a);
        const b = try ops.binary(.add, a, a);
        const c = blk: {
            defer core.release(b);
            break :blk try ops.binary(.multiply, b, a);
        };
        const d = blk: {
            defer core.release(c);
            break :blk try ops.binary(.add, c, a);
        };
        const got = std.mem.bytesAsSlice(f32, try core.hostResult(d, null));
        for (self.out[0..n], got) |*o, v| o.* = v;
        if (self.kept) |k| k.* = d else core.release(d);
    }
};

test "arena: an execution gives the bytes of the pool and asks the pool for nothing" {
    const t = std.testing;
    try mlx.requireGpu();
    var out: [2][8]f32 = undefined;
    const need = try planOfTest(SmallForward{ .n = 8, .out = &out[0] });
    try arenaOfTest(need);
    defer core.arenaRelease() catch {};
    try (SmallForward{ .n = 8, .out = &out[0] }).go();
    try core.sync();
    const before = core.stats();
    try core.beginNarrow();
    try (SmallForward{ .n = 8, .out = &out[1] }).go();
    try core.endNarrow();
    try t.expectEqualSlices(f32, &out[0], &out[1]);
    try t.expectEqual(before.asks, core.stats().asks);
    try t.expectEqual(before.pool_bytes, core.stats().pool_bytes);
    try t.expect(core.stats().arena_asks > before.arena_asks);
    // What the engine counts for the arena is what Metal holds for it: its layout, rounded to the device's pages.
    try t.expectEqual(core.test_hooks.arenaMgrPtr().arena.?.buffer.allocatedSize(), core.arenaTotal());
    const laid = core.test_hooks.arenaMgrPtr().arena.?.layout.arenaBytes();
    try t.expect(core.arenaTotal() >= laid and core.arenaTotal() < laid + 16384);
}

/// Two products of one input where the second lands on the bytes of a scratch the first's reader still reads in the
/// open pass: the pool runs the second beside the first, the arena after that reader.
const Reuse = struct {
    out: []f32,

    fn go(self: Reuse) !void {
        const ops = @import("ops.zig");
        const vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
        const x = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{8});
        defer core.release(x);
        const a = try ops.binary(.add, x, x);
        const c = blk: {
            defer core.release(a);
            break :blk try ops.binary(.multiply, a, a);
        };
        defer core.release(c);
        const b = try ops.binary(.multiply, x, x);
        defer core.release(b);
        const d = try ops.binary(.add, c, b);
        defer core.release(d);
        const got = std.mem.bytesAsSlice(f32, try core.hostResult(d, null));
        for (self.out, got) |*o, v| o.* = v;
    }
};

test "arena: a place whose last tenant is still read in the open pass is written only after that read" {
    const t = std.testing;
    try mlx.requireGpu();
    var out: [2][8]f32 = undefined;
    const need = try planOfTest(Reuse{ .out = &out[0] });
    try arenaOfTest(need);
    defer core.arenaRelease() catch {};
    var barriers: [2]u64 = undefined;
    for (&barriers, 0..) |*b, arm| {
        try core.sync();
        const before = core.stats();
        if (arm == 1) try core.beginNarrow();
        try (Reuse{ .out = &out[arm] }).go();
        if (arm == 1) try core.endNarrow();
        b.* = core.stats().barriers - before.barriers;
        if (arm == 1) try t.expectEqual(before.arena_floors + 1, core.stats().arena_floors);
    }
    try t.expectEqualSlices(f32, &out[0], &out[1]);
    // On the pool x*x runs beside x+x; on its bytes it waits for (x+x)^2, one level more.
    try t.expectEqual(barriers[0] + 1, barriers[1]);
}

/// A host-filled ask and the GPU work on it, nothing read back: the execution's last pass may still be open at its end.
const HostWrite = struct {
    at: *usize,

    fn go(self: HostWrite) !void {
        const ops = @import("ops.zig");
        const vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
        const x = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{8});
        defer core.release(x);
        self.at.* = x.store.at;
        const y = try ops.binary(.add, x, x);
        core.release(y);
    }
};

test "arena: a host-filled ask writes its replica of the ring once the execution two before has run, and waits for nothing else" {
    const t = std.testing;
    try mlx.requireGpu();
    var at: [3]usize = undefined;
    const need = try planOfTest(HostWrite{ .at = &at[0] });
    try arenaOfTest(need);
    defer core.arenaRelease() catch {};
    try core.sync();
    var waits: [3]u64 = undefined;
    for (&at, &waits) |*a, *w| {
        const before = core.stats().waits;
        try core.beginNarrow();
        try (HostWrite{ .at = a }).go();
        try core.endNarrow();
        w.* = core.stats().waits - before;
    }
    try t.expectEqual(at[0], at[2]);
    try t.expect(at[0] != at[1]);
    // The second fills the other replica; the third the first's, whose GPU work it waits for once.
    try t.expectEqualSlices(u64, &.{ 0, 0, 1 }, &waits);
}

test "arena: an ask past the narrow region is refused with WideFull, and nothing is allocated for it" {
    const t = std.testing;
    try mlx.requireGpu();
    try core.arenaFor(.{ .g = 8 << 10, .h = 4 << 10 });
    defer core.arenaRelease() catch {};
    const before = core.stats();
    try core.beginNarrow();
    const a = try core.fresh(.uint8, &.{6 << 10});
    try expectError(error.WideFull, core.fresh(.uint8, &.{4 << 10}));
    try t.expectEqual(@as(u64, 8 << 10), core.refused_wide.?.room);
    try t.expect(!core.refused_wide.?.host);
    try t.expect(core.refused_wide.?.narrow);
    core.release(a);
    try core.endNarrow();
    try t.expectEqual(before.asks, core.stats().asks);
    try t.expectEqual(before.pool_bytes, core.stats().pool_bytes);
}

test "arena: a store alive when its narrow execution ends escapes, and a read of it after is refused by name" {
    try mlx.requireGpu();
    var out: [8]f32 = undefined;
    const need = try planOfTest(SmallForward{ .n = 8, .out = &out });
    try arenaOfTest(need);
    defer core.arenaRelease() catch {};
    var kept: ?*core.Tensor = null;
    try core.beginNarrow();
    try (SmallForward{ .n = 8, .out = &out, .kept = &kept }).go();
    try expectError(error.PlanEscape, core.endNarrow());
    try expectError(error.PlanEscape, core.hostRead(kept.?));
    // A write owed from it to a tensor outside the execution is refused, never bound.
    const ops = @import("ops.zig");
    const zeros: [8]f32 = @splat(0);
    const owner = try core.fromHost(std.mem.sliceAsBytes(&zeros), .float32, &.{8});
    const owed = try ops.sliceUpdate(owner, kept.?, &.{0}, &.{8});
    core.release(owner);
    try expectError(error.PlanEscape, ops.settle(owed));
    core.release(owed);
    // A write owed INTO an escaped destination store is likewise refused by settle instead of panicking in bindOut.
    const fresh_src = try core.fromHost(std.mem.sliceAsBytes(&zeros), .float32, &.{8});
    const owed_dst = try ops.sliceUpdate(kept.?, fresh_src, &.{0}, &.{8});
    core.release(fresh_src);
    try expectError(error.PlanEscape, ops.settle(owed_dst));
    core.release(owed_dst);
    // The arena does not go while the escaped store is alive.
    try expectError(error.TensorUnsupported, core.arenaRelease());
    core.release(kept.?);
    var at: usize = 0;
    const host_need = try planOfTest(HostWrite{ .at = &at });
    try core.arenaFor(.{ .g = host_need.scratch, .h = host_need.host });
    defer core.arenaRelease() catch {};
    try core.beginNarrow();
    const vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const host = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{8});
    core.release(try ops.binary(.add, host, host));
    try expectError(error.PlanEscape, core.endNarrow());
    try expectError(error.PlanEscape, core.hostRead(host));
    core.release(host);
}

/// A chain of `n` one-dispatch ops on a vector of eight, read out into `out`.
const Chain = struct {
    n: usize,
    out: []f32,

    fn go(self: Chain) !void {
        const ops = @import("ops.zig");
        const vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
        var x = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{8});
        defer core.release(x);
        for (0..self.n) |_| {
            const y = try ops.binary(.maximum, x, x);
            core.release(x);
            x = y;
        }
        const got = std.mem.bytesAsSlice(f32, try core.hostResult(x, null));
        for (self.out, got) |*o, v| o.* = v;
    }
};

test "arena: an execution hands a pass over at its bound on dispatches and waits while its bound on passes is in flight" {
    const t = std.testing;
    try mlx.requireGpu();
    var out: [2][8]f32 = undefined;
    const need = try planOfTest(Chain{ .n = 64, .out = &out[0] });
    try arenaOfTest(need);
    defer core.arenaRelease() catch {};
    const was = core.execution_pass_bounds;
    core.execution_pass_bounds = .{ .dispatches = 8, .passes = 2 };
    defer core.execution_pass_bounds = was;
    var highs: [2]@TypeOf(core.takePassHighs()) = undefined;
    for (&highs, 0..) |*h, arm| {
        try core.sync();
        _ = core.takePassHighs();
        if (arm == 1) try core.beginNarrow();
        try (Chain{ .n = 64, .out = &out[arm] }).go();
        if (arm == 1) try core.endNarrow();
        h.* = core.takePassHighs();
    }
    try t.expectEqualSlices(f32, &out[0], &out[1]);
    // On the pool the kicks' doubling grows a pass past the bound; on the arena none passes it.
    try t.expect(highs[0].longest > 8);
    try t.expect(highs[1].longest <= 8);
    try t.expect(highs[1].flying <= 2);
}

/// A scratch written one byte past its end after its dispatch ran, as a kernel that overruns its output would.
const Overrun = struct {
    fn go(_: Overrun) !void {
        const ops = @import("ops.zig");
        const vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
        const x = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{8});
        defer core.release(x);
        const y = try ops.binary(.add, x, x);
        defer core.release(y);
        if (core.dryOn()) return;
        try core.sync();
        y.store.ptr[y.store.len] = 0;
    }
};

test "arena: with poison on, a write past a place is found by its canary, and a forward that writes only its own bytes gives the bytes of the pool" {
    const t = std.testing;
    try mlx.requireGpu();
    core.arena_check.byte = 0xFF;
    defer core.arena_check.byte = null;
    const over = try planOfTestWith(Overrun{}, 256);
    var out: [2][8]f32 = undefined;
    const small = try planOfTestWith(SmallForward{ .n = 8, .out = &out[0] }, 256);
    try core.arenaFor(.{ .g = @max(over.scratch, small.scratch), .h = @max(over.host, small.host), .guard = 256 });
    defer core.arenaRelease() catch {};
    const hits = core.arena_check.hits;
    try core.beginNarrow();
    try (Overrun{}).go();
    try core.endNarrow();
    try t.expectEqual(hits + 1, core.arena_check.hits);
    try (SmallForward{ .n = 8, .out = &out[0] }).go();
    try core.beginNarrow();
    try (SmallForward{ .n = 8, .out = &out[1] }).go();
    try core.endNarrow();
    try t.expectEqual(hits + 1, core.arena_check.hits);
    try t.expectEqualSlices(f32, &out[0], &out[1]);
}

/// A sum over 8192 floats: `reduce.all` asks for its partial sums with its pass already open.
const SumAll = struct {
    out: *f32,

    fn go(self: SumAll) !void {
        var vals: [8192]f32 = undefined;
        for (&vals, 0..) |*v, i| v.* = @floatFromInt(i % 7);
        const x = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{8192});
        defer core.release(x);
        const out = try core.fresh(.float32, &.{1});
        defer core.release(out);
        try @import("reduce.zig").all(.sum, x, out);
        self.out.* = std.mem.bytesAsSlice(f32, try core.hostResult(out, null))[0];
    }
};

test "arena: with poison on, an op that asks for scratch with its pass open keeps every dispatch it encodes" {
    const t = std.testing;
    try mlx.requireGpu();
    var got: [2]f32 = undefined;
    const need = try planOfTestWith(SumAll{ .out = &got[0] }, 256);
    try core.arenaFor(.{ .g = need.scratch, .h = need.host, .guard = 256 });
    defer core.arenaRelease() catch {};
    try (SumAll{ .out = &got[0] }).go();
    core.arena_check.byte = 0xFF;
    defer core.arena_check.byte = null;
    try core.beginNarrow();
    try (SumAll{ .out = &got[1] }).go();
    try core.endNarrow();
    try t.expectEqual(got[0], got[1]);
}

test "arena: its bytes count in the engine's live bytes from its making, as its weights do" {
    const t = std.testing;
    try mlx.requireGpu();
    const gpu_mem = @import("../gpu_mem.zig");
    var out: [8]f32 = undefined;
    const need = try planOfTest(SmallForward{ .n = 8, .out = &out });
    try core.sync();
    const before = gpu_mem.activeBytes();
    const peak_before = gpu_mem.peakBytes();
    try arenaOfTest(need);
    defer core.arenaRelease() catch {};
    try expectError(error.TensorUnsupported, core.arenaFor(.{ .g = need.scratch, .h = need.host, .replicas = 3 }));
    try t.expect(core.arenaTotal() > 0);
    try t.expectEqual(before + core.arenaTotal(), gpu_mem.activeBytes());
    try t.expect(gpu_mem.peakBytes() >= peak_before + core.arenaTotal());
}

test "a closed pool refuses an ask by name and counts it, a census counts and serves it, and a wide phase opens it for its own asks" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    defer core.closePool(.open) catch {};
    const before = core.stats();
    try core.closePool(.refuse);
    try expectError(error.PoolClosed, core.fresh(.uint8, &.{64}));
    try t.expectEqual(before.closed_asks + 1, core.stats().closed_asks);
    try t.expectEqual(before.asks, core.stats().asks);
    {
        const wide = core.widePhase();
        defer wide.end();
        const a = try core.fresh(.uint8, &.{64});
        core.release(a);
    }
    try t.expectEqual(before.closed_asks + 1, core.stats().closed_asks);
    try expectError(error.PoolClosed, core.fresh(.uint8, &.{64}));
    try core.closePool(.census);
    const b = try core.fresh(.uint8, &.{128});
    core.release(b);
    try t.expectEqual(before.closed_asks + 3, core.stats().closed_asks);
    try t.expectEqual(before.closed_ask_bytes + 64 + 64 + 128, core.stats().closed_ask_bytes);
    try core.closePool(.open);
    const c = try core.fresh(.uint8, &.{64});
    core.release(c);
    try t.expectEqual(before.closed_asks + 3, core.stats().closed_asks);
}

/// The region a forward asks by `plan.region.need` over its dry recording: what a wide execution of it places.
fn regionOfTest(run: anytype) !plan.region.Need {
    var r: TestRecording = undefined;
    try r.begin(.zeros);
    defer r.deinit();
    {
        defer core.endRecording() catch {};
        try run.go();
    }
    var tr = try r.recorder.end();
    defer tr.deinit();
    return plan.region.need(std.testing.allocator, &tr, 256);
}

test "wide: an execution gives the bytes of the pool, asks the pool for nothing, and its scratch tops out where its recording's first fit says" {
    const t = std.testing;
    try mlx.requireGpu();
    var out: [2][64]f32 = undefined;
    const need = try regionOfTest(SmallForward{ .n = 64, .out = &out[0] });
    try core.arenaFor(.{ .g = 1 << 20, .h = 64 << 10 });
    defer core.arenaRelease() catch {};
    try (SmallForward{ .n = 64, .out = &out[0] }).go();
    try core.sync();
    const before = core.stats();
    try core.beginWide();
    try (SmallForward{ .n = 64, .out = &out[1] }).go();
    try core.endWide();
    try t.expectEqualSlices(f32, &out[0], &out[1]);
    try t.expectEqual(before.asks, core.stats().asks);
    try t.expectEqual(before.pool_bytes, core.stats().pool_bytes);
    try t.expect(core.stats().wide_asks > before.wide_asks);
    try t.expectEqual(need.scratch, core.stats().wide_high);
}

test "wide: a gap reused while its last tenant is still read in the open pass is written only after that read" {
    const t = std.testing;
    try mlx.requireGpu();
    var out: [2][8]f32 = undefined;
    try core.arenaFor(.{ .g = 1 << 20, .h = 64 << 10 });
    defer core.arenaRelease() catch {};
    var barriers: [2]u64 = undefined;
    for (&barriers, 0..) |*b, arm| {
        try core.sync();
        const before = core.stats();
        if (arm == 1) try core.beginWide();
        try (Reuse{ .out = &out[arm] }).go();
        if (arm == 1) try core.endWide();
        b.* = core.stats().barriers - before.barriers;
        if (arm == 1) try t.expect(core.stats().arena_floors > before.arena_floors);
    }
    try t.expectEqualSlices(f32, &out[0], &out[1]);
    // On the pool x*x runs beside x+x; on its bytes it waits for (x+x)^2, one level more.
    try t.expectEqual(barriers[0] + 1, barriers[1]);
}

test "wide: an ask past the region is refused by name and takes nothing; a store alive at the end is refused by name" {
    const t = std.testing;
    try mlx.requireGpu();
    try core.arenaFor(.{ .g = 8 << 10, .h = 4 << 10 });
    defer core.arenaRelease() catch {};
    const before = core.stats();
    try core.beginWide();
    const a = try core.fresh(.uint8, &.{6 << 10});
    try expectError(error.WideFull, core.fresh(.uint8, &.{4 << 10}));
    try t.expectEqual(@as(u64, 8 << 10), core.refused_wide.?.room);
    try t.expect(!core.refused_wide.?.host);
    try t.expect(!core.refused_wide.?.narrow);
    try expectError(error.WideFull, core.freshHost(.uint8, &.{8 << 10}));
    // The first refusal is the one kept.
    try t.expect(!core.refused_wide.?.host);
    try expectError(error.PlanEscape, core.endWide());
    core.release(a);
    try t.expectEqual(before.asks, core.stats().asks);
    try t.expectEqual(before.pool_bytes, core.stats().pool_bytes);
}

const HostAfterWait = struct {
    at: *[2]usize,

    fn go(self: HostAfterWait) !void {
        const ops = @import("ops.zig");
        const vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
        const x = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{8});
        self.at[0] = x.store.at;
        const y = try ops.binary(.add, x, x);
        core.release(x);
        try core.evalPoint();
        const z = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{8});
        self.at[1] = z.store.at;
        const w = try ops.binary(.add, y, z);
        core.release(y);
        core.release(z);
        try core.evalPoint();
        core.release(w);
    }
};

test "wide: a host-filled ask after an eval takes the host bytes of the asks dead before it, as its recording's region says" {
    const t = std.testing;
    try mlx.requireGpu();
    var at: [2]usize = undefined;
    const need = try regionOfTest(HostAfterWait{ .at = &at });
    try t.expectEqual(@as(u64, 256), need.host);
    try core.arenaFor(.{ .g = 64 << 10, .h = 16 << 10 });
    defer core.arenaRelease() catch {};
    try core.beginWide();
    try (HostAfterWait{ .at = &at }).go();
    try core.endWide();
    try t.expectEqual(at[0], at[1]);
}

test "wide: a host-filled ask takes the host ring's replica of its execution, its scratch the region past the ring" {
    const t = std.testing;
    try mlx.requireGpu();
    try core.arenaFor(.{ .g = 64 << 10, .h = 16 << 10 });
    defer core.arenaRelease() catch {};
    var at: [2]usize = undefined;
    for (&at) |*x| {
        try core.beginWide();
        try (HostWrite{ .at = x }).go();
        try core.endWide();
    }
    // Two executions fill the two replicas in turn.
    try t.expect(at[0] < 2 * (16 << 10) and at[1] < 2 * (16 << 10));
    try t.expect(at[0] / (16 << 10) != at[1] / (16 << 10));
    try core.beginWide();
    const s = try core.fresh(.float32, &.{8});
    try t.expect(s.store.at >= 2 * (16 << 10));
    core.release(s);
    try core.endWide();
}

test "engine: a dispatch's level is its stores' last use, and a later pass starts them over" {
    const t = std.testing;
    try mlx.requireGpu();
    const s = try core.test_hooks.getState();
    const a = try core.fresh(.float32, &.{4});
    defer core.release(a);
    const b = try core.fresh(.float32, &.{4});
    defer core.release(b);
    var p = try core.pass();
    core.bind(p, a, 0);
    core.bindOut(p, b, 0);
    core.test_hooks.runBeforeDispatch();
    try t.expectEqual(@as(u32, 2), s.sched.rec.next_level);
    core.bind(p, b, 0);
    core.test_hooks.runBeforeDispatch();
    try t.expectEqual(@as(u32, 4), s.sched.rec.next_level);
    core.bind(p, b, 0);
    core.bind(p, b, 1);
    core.test_hooks.runBeforeDispatch();
    try t.expectEqual(@as(u32, 4), s.sched.rec.next_level);
    core.bind(p, b, 0);
    core.bindOut(p, b, 1);
    core.test_hooks.runBeforeDispatch();
    try t.expectEqual(@as(u32, 6), s.sched.rec.next_level);
    core.bind(p, b, 0);
    core.test_hooks.runBeforeDispatch();
    try t.expectEqual(@as(u32, 8), s.sched.rec.next_level);
    try core.submit();
    p = try core.pass();
    core.bind(p, b, 0);
    core.test_hooks.runBeforeDispatch();
    try t.expectEqual(@as(u32, 2), s.sched.rec.next_level);
    try core.submit();
}

test "arena tail lease: PlanNeedsLease, arenaTakeLease, ReadsFillingSlab, arenaReturnLease, and arenaRelease" {
    const t = std.testing;
    try mlx.requireGpu();
    const page: usize = @max(std.heap.pageSize(), std.heap.page_size_max);
    try core.arenaFor(.{ .g = 2 * page, .h = page, .keep = page });
    defer core.arenaRelease() catch {};

    const tail = core.arenaTail() orelse return error.TestUnexpectedResult;
    try t.expectEqual(page, tail.len);
    try t.expect(!core.arenaLeaseHeld());

    // Without the tail lease, a wide ask past Layout.keep fails with PlanNeedsLease.
    try core.beginWide();
    const head = try core.fresh(.uint8, &.{page});
    var head_released = false;
    defer if (!head_released) core.release(head);
    try expectError(error.PlanNeedsLease, core.fresh(.uint8, &.{page}));
    core.release(head);
    head_released = true;
    try core.endWide();

    // Holding the lease allows wide asks into the tail, while still guarding against active fill_marks.
    try core.arenaTakeLease();
    try t.expect(core.arenaLeaseHeld());
    try expectError(error.TensorUnsupported, core.arenaRelease());

    try core.beginWide();
    const first = try core.fresh(.uint8, &.{page});
    var first_released = false;
    defer if (!first_released) core.release(first);
    const in_tail = try core.fresh(.uint8, &.{page});
    try t.expectEqual(@as(usize, 2 * page + page), in_tail.store.at);
    var in_tail_released = false;
    defer if (!in_tail_released) core.release(in_tail);
    fill_marks.add(@intFromPtr(tail.ptr), tail.len);
    const pass_open = try core.pass();
    core.bind(pass_open, in_tail, 0);
    core.submit() catch |e| {
        fill_marks.remove(@intFromPtr(tail.ptr));
        if (e != error.ReadsFillingSlab) return e;
        const retry_pass = try core.pass();
        core.bind(retry_pass, in_tail, 0);
        try core.submit();
        core.release(in_tail);
        in_tail_released = true;
        core.release(first);
        first_released = true;
        try core.endWide();
        try core.arenaReturnLease();
        try t.expect(!core.arenaLeaseHeld());
        try core.arenaRelease();
        return;
    };
    fill_marks.remove(@intFromPtr(tail.ptr));
    return error.TestUnexpectedResult;
}

test "arena tail binding: refuses arenaDrop UAF on resize and refuses double-aliasing by a second borrower" {
    const t = std.testing;
    try mlx.requireGpu();
    const page: usize = @max(std.heap.pageSize(), std.heap.page_size_max);
    try core.arenaFor(.{ .g = 2 * page, .h = page, .keep = page });
    defer core.arenaRelease() catch {};

    const tail = try core.arenaBindTail();
    defer core.arenaUnbindTail();
    try t.expectEqual(page, tail.len);

    // A second borrower cannot double-alias the same bound tail.
    try expectError(error.TensorUnsupported, core.arenaBindTail());

    // A second model asking for a larger mapped arena with the same `keep` must not munmap the bound tail!
    try expectError(error.TensorUnsupported, core.arenaFor(.{ .g = 4 * page, .h = page, .keep = page }));

    // Releasing the arena while the tail is still bound must also be refused.
    try expectError(error.TensorUnsupported, core.arenaRelease());

    // The bound tail remains intact and writable.
    tail[0] = 0x5a;
    try t.expectEqual(@as(u8, 0x5a), tail[0]);
}

test "core: resolveAxis and resolveInsertAxis reject out-of-range positive and negative axes" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), try core.resolveAxis(0, 3));
    try t.expectEqual(@as(usize, 2), try core.resolveAxis(-1, 3));
    try t.expectEqual(@as(usize, 0), try core.resolveAxis(-3, 3));
    try expectError(error.TensorShape, core.resolveAxis(3, 3));
    try expectError(error.TensorShape, core.resolveAxis(-4, 3));
    try expectError(error.TensorShape, core.resolveAxis(std.math.minInt(c_int), 3));
    try expectError(error.TensorShape, core.resolveAxis(0, 0));
    try expectError(error.TensorShape, core.resolveAxis(-1, 0));

    try t.expectEqual(@as(usize, 0), try core.resolveInsertAxis(0, 0));
    try t.expectEqual(@as(usize, 0), try core.resolveInsertAxis(-1, 0));
    try expectError(error.TensorShape, core.resolveInsertAxis(1, 0));
    try expectError(error.TensorShape, core.resolveInsertAxis(-2, 0));
    try t.expectEqual(@as(usize, 3), try core.resolveInsertAxis(3, 3));
    try t.expectEqual(@as(usize, 0), try core.resolveInsertAxis(-4, 3));
    try expectError(error.TensorShape, core.resolveInsertAxis(4, 3));
    try expectError(error.TensorShape, core.resolveInsertAxis(-5, 3));
    try expectError(error.TensorShape, core.resolveInsertAxis(std.math.minInt(c_int), 3));
}

test "core: moveToMapped moves a pool store onto mapped storage" {
    const t = std.testing;
    try mlx.requireGpu();
    const page: usize = @max(std.heap.pageSize(), std.heap.page_size_max);
    const noop = struct {
        fn rel(_: ?*anyopaque) callconv(.c) void {}
    }.rel;
    const map2 = std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0) catch return error.OutOfMemory;
    defer std.posix.munmap(map2);
    const vals = [_]f32{ 1, 2, 3, 4 };
    const pooled = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{4});
    defer core.release(pooled);
    try core.moveToMapped(pooled, map2.ptr, map2.len, null, noop);
    try t.expectEqual(core.Store.Origin.mapped, std.meta.activeTag(pooled.store.origin));
    try t.expectEqualSlices(f32, &vals, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(pooled))));
}

test "core: MappedSlab refcounting, wrapMappedSlice bounds/overflow, and moveToMappedSlice PR154 guards" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops_mod = @import("ops.zig");
    const page: usize = @max(std.heap.pageSize(), std.heap.page_size_max);
    try core.sync();
    const mapped0 = core.stats().mapped_bytes;

    const Counter = struct {
        released: usize = 0,
        fn rel(payload: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(payload.?));
            self.released += 1;
        }
    };

    // 1. Slab with 0 wrapped tensors releases cleanly and restores mapped_bytes.
    {
        const map = std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0) catch return error.OutOfMemory;
        defer std.posix.munmap(map);
        var c: Counter = .{};
        try expectError(error.TensorShape, core.createMappedSlab(map.ptr, 0, &c, Counter.rel));
        try t.expectEqual(@as(usize, 0), c.released);
        const slab = try core.createMappedSlab(map.ptr, map.len, &c, Counter.rel);
        try t.expectEqual(mapped0 + map.len, core.stats().mapped_bytes);
        try t.expectEqual(mapped0 + map.len, core.mappedTotal());
        // Out-of-bounds offset and shape overflow must fail without retaining a ref.
        try expectError(error.TensorShape, core.wrapMappedSlice(slab, map.len, .uint8, &.{1}));
        try expectError(error.TensorShape, core.wrapMappedSlice(slab, std.math.maxInt(usize) - 2, .float32, &.{4}));
        try expectError(error.TensorShape, core.wrapMappedSlice(slab, 0, .float32, &.{ 1 << 30, 1 << 30, 1 << 30 }));
        core.releaseMappedSlab(slab);
        try t.expectEqual(@as(usize, 1), c.released);
        try t.expectEqual(mapped0, core.stats().mapped_bytes);
        try t.expectEqual(mapped0, core.mappedTotal());
    }

    // 2. moveToMappedSlice enforces PR #154 guards (released, lent, already_synced with pending GPU op)
    //    and keeps the slab alive while a retired slice is still bound by an open/in-flight pass.
    {
        const map = std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0) catch return error.OutOfMemory;
        defer std.posix.munmap(map);
        var c: Counter = .{};
        const slab = try core.createMappedSlab(map.ptr, map.len, &c, Counter.rel);
        var builder_held = true;
        defer if (builder_held) core.releaseMappedSlab(slab);

        // Released tensor refused.
        const dead = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2 }), .float32, &.{2});
        core.release(dead);
        try expectError(error.TensorUnsupported, core.moveToMappedSlice(dead, slab, 0, true));

        // Pool store moves cleanly onto a sub-allocated slab offset.
        const vals = [_]f32{ 10, 20, 30, 40 };
        const pooled = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{4});
        var pooled_held = true;
        defer if (pooled_held) core.release(pooled);
        try core.moveToMappedSlice(pooled, slab, 256, true);
        try t.expectEqual(@as(usize, 256), pooled.store.at);
        try t.expectEqualSlices(f32, &vals, @alignCast(std.mem.bytesAsSlice(f32, try core.hostRead(pooled))));

        // already_synced = true must STILL sync if a GPU op produced the tensor after caller's last sync.
        const produced = try ops_mod.unary(.negative, pooled);
        var produced_held = true;
        defer if (produced_held) core.release(produced);
        // `produced` is still in the open pass (`store.seq > s.done`); moveToMappedSlice must sync before memcpy.
        try core.moveToMappedSlice(produced, slab, 512, true);
        try t.expectEqualSlices(f32, &[_]f32{ -10, -20, -30, -40 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostRead(produced))));

        // Retire path: encode a GPU read of `produced`, release builder + both tensors BEFORE sync;
        // slab MUST NOT be released until `sync()` finishes the GPU pass!
        const out = try ops_mod.unary(.negative, produced);
        defer core.release(out);
        core.releaseMappedSlab(slab);
        builder_held = false;
        core.release(pooled);
        pooled_held = false;
        core.release(produced);
        produced_held = false;
        try t.expectEqual(@as(usize, 0), c.released);
        try core.sync();
        try t.expectEqual(@as(usize, 1), c.released);
        try t.expectEqualSlices(f32, &vals, @alignCast(std.mem.bytesAsSlice(f32, try core.hostRead(out))));
        try t.expectEqual(mapped0, core.stats().mapped_bytes);
    }
}

test "core: dropStore OOM fallback waits on flying passes even when commitPass fails on OOM" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops_mod = @import("ops.zig");
    try core.sync();
    const s = try core.test_hooks.getState();

    // 1. Mapped store OOM fallback: pass 1 is flying, pass 2 is open and binds the store too.
    // On host OOM, `retired.append` fails and `commitPass` fails; pass 1 MUST still finish before `freeAlias` releases the mapping.
    const page: usize = @max(std.heap.pageSize(), std.heap.page_size_max);
    const map = std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0) catch return error.OutOfMemory;
    defer std.posix.munmap(map);
    const Probe = struct {
        released: bool = false,
        done_at_release: PassSeq = .none,
        flying_at_release: usize = 0,
        pass_open_at_release: bool = false,
        fn rel(payload: ?*anyopaque) callconv(.c) void {
            const p: *@This() = @ptrCast(@alignCast(payload.?));
            const cur = &core.test_hooks.statePtr().*.?;
            p.released = true;
            p.done_at_release = cur.sched.done;
            p.flying_at_release = cur.sched.flying.items.len;
            p.pass_open_at_release = cur.sched.pass != null;
        }
    };
    var probe: Probe = .{};
    const mapped_t = try core.wrapMapped(map.ptr, .float32, &.{4}, &probe, Probe.rel);
    var mapped_released = false;
    errdefer if (!mapped_released) {
        core.release(mapped_t);
        core.sync() catch {};
    };
    const out1 = try ops_mod.unary(.negative, mapped_t);
    defer core.release(out1);
    try core.submit();
    const pass1_seq = s.sched.seq.prev();
    try t.expectEqual(@as(usize, 1), s.sched.flying.items.len);
    const out2 = try ops_mod.unary(.negative, mapped_t);
    defer core.release(out2);
    try t.expect(s.sched.pass != null);
    s.mapped.retired.shrinkAndFree(gpa, s.mapped.retired.items.len);
    s.sched.flying.shrinkAndFree(gpa, s.sched.flying.items.len);
    try t.expectEqual(s.mapped.retired.items.len, s.mapped.retired.capacity);
    try t.expectEqual(s.sched.flying.items.len, s.sched.flying.capacity);
    {
        storage.test_host_alloc.fail_alloc = true;
        defer storage.test_host_alloc.fail_alloc = false;
        mapped_released = true;
        core.release(mapped_t);
    }
    try t.expect(probe.released);
    try t.expect(probe.done_at_release.ge(pass1_seq));
    try t.expectEqual(@as(usize, 0), probe.flying_at_release);
    try t.expect(!probe.pass_open_at_release);
    try core.sync();

    // 2. Pool store OOM fallback: same hazard when `free[class].append` fails while a flying pass and an open pass both bind the store.
    const vals = [_]f32{ 1, 2, 3, 4 };
    const pooled = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{4});
    var pooled_released = false;
    errdefer if (!pooled_released) core.release(pooled);
    const class = pooled.store.origin.pool;
    const pout1 = try ops_mod.unary(.negative, pooled);
    defer core.release(pout1);
    try core.submit();
    const pool_pass1_seq = s.sched.seq.prev();
    try t.expectEqual(@as(usize, 1), s.sched.flying.items.len);
    const pout2 = try ops_mod.unary(.negative, pooled);
    defer core.release(pout2);
    try t.expect(s.sched.pass != null);
    s.pool.free[class].shrinkAndFree(gpa, s.pool.free[class].items.len);
    s.sched.flying.shrinkAndFree(gpa, s.sched.flying.items.len);
    try t.expectEqual(s.pool.free[class].items.len, s.pool.free[class].capacity);
    try t.expectEqual(s.sched.flying.items.len, s.sched.flying.capacity);
    {
        storage.test_host_alloc.fail_alloc = true;
        defer storage.test_host_alloc.fail_alloc = false;
        pooled_released = true;
        core.release(pooled);
    }
    try t.expect(s.sched.done.ge(pool_pass1_seq));
    try t.expectEqual(@as(usize, 0), s.sched.flying.items.len);
    try t.expect(s.sched.pass == null);
    try core.sync();
}

test "core: fault.armEvery refuses every ask until disarmed and stays mutually exclusive with arm and armAt" {
    const t = std.testing;
    defer core.fault.disarm();

    const Probe = struct {
        const Outcome = struct {
            hits: [4]bool = .{ false, false, false, false },
            len: usize = 0,
        };
        noinline fn viaTarget(out: *Outcome, tag: usize) void {
            out.hits[out.len] = core.test_hooks.faultHit();
            out.len += 1;
            std.mem.doNotOptimizeAway(tag +% 11);
        }
        noinline fn viaOther(out: *Outcome, tag: usize) void {
            // Distinct body so ICF cannot fold viaOther into viaTarget.
            out.hits[out.len] = core.test_hooks.faultHit();
            out.len += 1;
            std.mem.doNotOptimizeAway(tag *% 37 +% 5);
        }
        noinline fn viaOtherTail(out: *Outcome, tag: usize) void {
            // Distinct tail site so viaTarget is the sole n == 2 site in Debug as well as ReleaseFast.
            out.hits[out.len] = core.test_hooks.faultHit();
            out.len += 1;
            std.mem.doNotOptimizeAway(tag *% 53 +% 17);
        }
        noinline fn step(out: *Outcome, idx: usize) void {
            viaTarget(out, idx);
            std.mem.doNotOptimizeAway(idx +% 1);
        }
        noinline fn run(out: *Outcome) anyerror!void {
            out.* = .{};
            viaOther(out, 0);
            // Hide the trip count so ReleaseFast cannot unroll `step` into two distinct call sites.
            var n: usize = 2;
            std.mem.doNotOptimizeAway(&n);
            var i: usize = 0;
            while (i < n) : (i += 1) step(out, i);
            viaOtherTail(out, 9);
            std.mem.doNotOptimizeAway(out.len);
        }
        // Extra non-inlined frame above `run` so ReleaseFast captures 4 frames strictly inside Probe
        // (`[viaTarget, step, run, invoke]`) without filling Debug's 4 frames below `viaTarget`.
        noinline fn invoke(out: *Outcome) anyerror!void {
            try run(out);
            std.mem.doNotOptimizeAway(out.len +% 1);
        }
    };

    core.fault.disarm();
    const count0 = core.fault.count();
    try t.expect(!core.fault.armed());
    try t.expect(!core.test_hooks.faultHit());
    try t.expectEqual(count0 + 1, core.fault.count());

    // armEvery refuses every ask and remains armed until disarmed or superseded.
    core.fault.armEvery();
    try t.expect(core.fault.armed());
    for (0..3) |_| {
        try t.expect(core.test_hooks.faultHit());
        try t.expect(core.fault.armed());
    }
    try t.expectEqual(count0 + 4, core.fault.count());

    // disarm clears armEvery.
    core.fault.disarm();
    try t.expect(!core.fault.armed());
    try t.expect(!core.test_hooks.faultHit());

    // armEvery -> arm(k) clears `every` and fires once on the k-th ask.
    core.fault.armEvery();
    core.fault.arm(2);
    try t.expect(core.fault.armed());
    try t.expect(!core.test_hooks.faultHit());
    try t.expect(core.fault.armed());
    try t.expect(core.test_hooks.faultHit());
    try t.expect(!core.fault.armed());
    try t.expect(!core.test_hooks.faultHit());

    // armEvery -> arm(0) disarms cleanly.
    core.fault.armEvery();
    core.fault.arm(0);
    try t.expect(!core.fault.armed());
    try t.expect(!core.test_hooks.faultHit());

    // arm(k) -> armEvery clears `remaining` and refuses immediately on every ask.
    core.fault.arm(3);
    core.fault.armEvery();
    try t.expect(core.fault.armed());
    try t.expect(core.test_hooks.faultHit());
    try t.expect(core.test_hooks.faultHit());
    try t.expect(core.fault.armed());
    core.fault.disarm();

    // Record real site points through Probe.invoke: viaOther(0), viaTarget#1, viaTarget#2, viaOtherTail(9).
    var rec_out: Probe.Outcome = .{};
    const pts = try mlx.sweepSites(t.allocator, &core.fault.sites, &rec_out, Probe.invoke);
    defer t.allocator.free(pts);
    var pt_target_1: ?mlx.FaultSites.SitePoint = null;
    var pt_target_2: ?mlx.FaultSites.SitePoint = null;
    for (pts) |p| if (p.n == 2) {
        pt_target_2 = p;
        pt_target_1 = .{ .site = p.site, .n = 1, .strict = p.strict };
    };
    const pt1 = pt_target_1 orelse return error.MissingSitePoint;
    const pt2 = pt_target_2 orelse return error.MissingSitePoint;

    // armEvery -> armAt(pt2) clears `every`: only the 2nd viaTarget call (index 2) fails, then disarms.
    core.fault.armEvery();
    core.fault.armAt(pt2);
    try t.expect(core.fault.armed());
    var out: Probe.Outcome = .{};
    try Probe.invoke(&out);
    try t.expectEqualSlices(bool, &.{ false, false, true, false }, out.hits[0..out.len]);
    try t.expect(!core.fault.armed());

    // armAt(pt1) -> armEvery clears `sites.target`: every call in Probe.invoke refuses, and stays armed.
    core.fault.armAt(pt1);
    core.fault.armEvery();
    try t.expect(core.fault.armed());
    try Probe.invoke(&out);
    try t.expectEqualSlices(bool, &.{ true, true, true, true }, out.hits[0..out.len]);
    try t.expect(core.fault.armed());

    // armAt(pt1) -> arm(3) clears `sites.target`: fires on overall 3rd ask (index 2), NOT viaTarget#1 (index 1).
    core.fault.armAt(pt1);
    core.fault.arm(3);
    try t.expect(core.fault.armed());
    try Probe.invoke(&out);
    try t.expectEqualSlices(bool, &.{ false, false, true, false }, out.hits[0..out.len]);
    try t.expect(!core.fault.armed());

    // armAt(pt1) -> disarm clears `sites.target`: nothing fires.
    core.fault.armAt(pt1);
    try t.expect(core.fault.armed());
    core.fault.disarm();
    try t.expect(!core.fault.armed());
    try Probe.invoke(&out);
    try t.expectEqualSlices(bool, &.{ false, false, false, false }, out.hits[0..out.len]);
}

test "suspend/resume: mid-wide execution with live scratch and host-ring tensors hosts narrow executions on NarrowArena with bit-identical results" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    try core.sync();

    const vals_a = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const vals_a2 = [_]f32{ 10, 20, 30, 40, 50, 60, 70, 80 };
    // Reference result computed on pool: ((a + a) * a) + a2 = 2*a^2 + a2.
    var ref_wide: [8]f32 = undefined;
    for (vals_a, vals_a2, &ref_wide) |a, a2, *dst| dst.* = (2.0 * a * a) + a2;
    var ref_narrow: [8]f32 = undefined;
    try (SmallForward{ .n = 8, .out = &ref_narrow }).go();
    try core.sync();

    try core.arenaFor(.{ .g = 64 << 10, .h = 16 << 10, .guard = 256 });
    defer core.arenaRelease() catch {};
    const na_b = try core.narrowArenaCreate(.{ .g = 64 << 10, .h = 16 << 10, .guard = 256 });
    defer core.narrowArenaDestroy(na_b) catch {};

    core.arena_check.byte = 0xFF;
    defer core.arena_check.byte = null;
    const hits0 = core.arena_check.hits;
    const before = core.stats();

    try core.beginWide();
    var wide_open = true;
    errdefer if (wide_open) core.abortWide();

    {
        // Live host-ring tensor + scratch gap + live scratch tensor across suspension.
        const w_host = try core.fromHost(std.mem.sliceAsBytes(&vals_a), .float32, &.{8});
        defer core.release(w_host);
        const w_gap = try ops.binary(.add, w_host, w_host);
        const w_mid = try ops.binary(.multiply, w_gap, w_host);
        defer core.release(w_mid);
        core.release(w_gap); // leaves a live first-fit gap inside suspended `region.split`
        // Close open Metal pass (matching route readback / submit before suspension).
        try core.submit();
        try t.expect(core.canSuspendExecution());

        {
            const saved = try core.suspendExecution();
            defer core.resumeExecution(saved);
            try t.expect(core.isSuspended());
            try t.expectEqual(plan.Mode.off, plan.current().mode);

            // Run 5 hosted narrow executions on `na_b`, cycling host-ring replicas multiple times.
            for (0..5) |_| {
                var hosted_out: [8]f32 = undefined;
                try core.beginNarrowOn(na_b);
                var n_open = true;
                errdefer if (n_open) core.abortNarrow();
                try (SmallForward{ .n = 8, .out = &hosted_out }).go();
                try core.endNarrow();
                n_open = false;
                try t.expectEqualSlices(f32, &ref_narrow, &hosted_out);
                try core.submit();
            }
            try t.expect(!core.hasOpenPass());
        }

        try t.expect(!core.isSuspended());
        try t.expectEqual(plan.Mode.wide, plan.current().mode);
        // Resume wide execution: allocate more host + scratch tensors and read back final result.
        const w_host2 = try core.fromHost(std.mem.sliceAsBytes(&vals_a2), .float32, &.{8});
        defer core.release(w_host2);
        const w_final = try ops.binary(.add, w_mid, w_host2);
        defer core.release(w_final);
        const got = std.mem.bytesAsSlice(f32, try core.hostResult(w_final, null));
        try t.expectEqualSlices(f32, &ref_wide, @alignCast(got));
    }
    wide_open = false;
    try core.endWide();
    try t.expectEqual(hits0, core.arena_check.hits);
    try t.expectEqual(before.asks, core.stats().asks);
    try t.expectEqual(before.pool_bytes, core.stats().pool_bytes);
}

test "suspend/resume: mid-narrow execution on NarrowArena A hosts narrow executions on NarrowArena B with bit-identical results" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    try core.sync();

    const vals_a = [_]f32{ 2, 4, 6, 8, 10, 12, 14, 16 };
    const vals_a2 = [_]f32{ 1, 3, 5, 7, 9, 11, 13, 15 };
    var ref_a: [8]f32 = undefined;
    for (vals_a, vals_a2, &ref_a) |a, a2, *dst| dst.* = (2.0 * a * a) + a2;
    var ref_b: [8]f32 = undefined;
    try (SmallForward{ .n = 8, .out = &ref_b }).go();
    try core.sync();

    const na_a = try core.narrowArenaCreate(.{ .g = 64 << 10, .h = 16 << 10, .guard = 256 });
    defer core.narrowArenaDestroy(na_a) catch {};
    const na_b = try core.narrowArenaCreate(.{ .g = 64 << 10, .h = 16 << 10, .guard = 256 });
    defer core.narrowArenaDestroy(na_b) catch {};

    core.arena_check.byte = 0xFF;
    defer core.arena_check.byte = null;
    const hits0 = core.arena_check.hits;
    const before = core.stats();

    try core.beginNarrowOn(na_a);
    var a_open = true;
    errdefer if (a_open) core.abortNarrow();
    const a_exec_before = na_a.executions;
    {
        const a_host = try core.fromHost(std.mem.sliceAsBytes(&vals_a), .float32, &.{8});
        defer core.release(a_host);
        const a_gap = try ops.binary(.add, a_host, a_host);
        const a_mid = try ops.binary(.multiply, a_gap, a_host);
        defer core.release(a_mid);
        core.release(a_gap);
        try core.submit();

        {
            const saved = try core.suspendExecution();
            defer core.resumeExecution(saved);
            for (0..5) |_| {
                var hosted_out: [8]f32 = undefined;
                try core.beginNarrowOn(na_b);
                var b_open = true;
                errdefer if (b_open) core.abortNarrow();
                try (SmallForward{ .n = 8, .out = &hosted_out }).go();
                try core.endNarrow();
                b_open = false;
                try t.expectEqualSlices(f32, &ref_b, &hosted_out);
                try core.submit();
            }
        }

        // `na_a`'s execution counter & host-ring replica were untouched by `na_b`'s 5 hosted ticks.
        try t.expectEqual(a_exec_before, na_a.executions);
        try t.expectEqual(@as(u64, 5), na_b.executions);
        const a_host2 = try core.fromHost(std.mem.sliceAsBytes(&vals_a2), .float32, &.{8});
        defer core.release(a_host2);
        const a_final = try ops.binary(.add, a_mid, a_host2);
        defer core.release(a_final);
        const got = std.mem.bytesAsSlice(f32, try core.hostResult(a_final, null));
        try t.expectEqualSlices(f32, &ref_a, @alignCast(got));
    }
    a_open = false;
    try core.endNarrow();
    try t.expectEqual(hits0, core.arena_check.hits);
    try t.expectEqual(before.asks, core.stats().asks);
    try t.expectEqual(before.pool_bytes, core.stats().pool_bytes);
}

test "suspend/resume: contract failures refuse cleanly" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    try core.sync();

    try core.arenaFor(.{ .g = 64 << 10, .h = 16 << 10 });
    defer core.arenaRelease() catch {};
    const na_a = try core.narrowArenaCreate(.{ .g = 64 << 10, .h = 16 << 10 });
    defer core.narrowArenaDestroy(na_a) catch {};
    const na_b = try core.narrowArenaCreate(.{ .g = 64 << 10, .h = 16 << 10 });
    defer core.narrowArenaDestroy(na_b) catch {};

    // 1. Suspend outside an active narrow/wide execution fails.
    try t.expect(!core.canSuspendExecution());
    try expectError(error.TensorUnsupported, core.suspendExecution());

    const dst = try core.fresh(.float32, &.{4});
    defer core.release(dst);

    try core.beginNarrowOn(na_a);
    var a_open = true;
    errdefer if (a_open) core.abortNarrow();
    {
        const vals = [_]f32{ 1, 2, 3, 4 };
        const x = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{4});
        defer core.release(x);

        // 2. Suspend with an open Metal compute pass fails.
        const y = try ops.binary(.add, x, x);
        defer core.release(y);
        try t.expect(core.hasOpenPass());
        try t.expect(!core.canSuspendExecution());
        try expectError(error.TensorUnsupported, core.suspendExecution());
        try core.submit();
        try t.expect(!core.hasOpenPass());

        // 3. Suspend with armed `into_next` fails.
        {
            const armed = try core.into(dst);
            defer armed.end();
            try t.expect(!core.canSuspendExecution());
            try expectError(error.TensorUnsupported, core.suspendExecution());
        }

        // 4. Valid suspend: verify all forbidden operations while suspended.
        try t.expect(core.canSuspendExecution());
        const saved = try core.suspendExecution();
        defer core.resumeExecution(saved);
        try t.expect(core.isSuspended());

        // 4a. Nested suspend fails.
        try expectError(error.TensorUnsupported, core.suspendExecution());
        // 4b. beginWide while suspended fails.
        try expectError(error.TensorUnsupported, core.beginWide());
        // 4c. beginNarrow without a dedicated NarrowArena fails while suspended.
        try expectError(error.TensorUnsupported, core.beginNarrow());
        // 4d. Re-entering the suspended arena (`na_a`) fails.
        try expectError(error.TensorUnsupported, core.beginNarrowOn(na_a));
        // 4e. Mutating or destroying arenas while suspended fails.
        try expectError(error.TensorUnsupported, core.arenaRelease());
        try expectError(error.TensorUnsupported, core.narrowArenaDestroy(na_a));
        try expectError(error.TensorUnsupported, core.narrowArenaDestroy(na_b));

        // 4f. Nested suspend inside a hosted narrow execution on `na_b` also fails.
        try core.beginNarrowOn(na_b);
        try expectError(error.TensorUnsupported, core.suspendExecution());
        try core.endNarrow();
    }
    a_open = false;
    try core.endNarrow();
    core.refused_why = null;
}

test "narrow arena: exact arenaTotal, gpu_mem.activeBytes, and static_bill.Before.modelBill parity across multi-model mount and unload" {
    const t = std.testing;
    try mlx.requireGpu();
    const gpu_mem = @import("../gpu_mem.zig");
    const static_bill = @import("../billing/static_bill.zig");
    try core.sync();
    core.trim();

    if (core.arenaLayout() != null or core.arenaTotal() != 0) return error.SkipZigTest;

    const before1 = static_bill.Before.now();
    // Model 1: shared wide arena (256 KB + 2*16 KB) + NarrowArena 1 (64 KB + 2*16 KB).
    try core.arenaFor(.{ .g = 256 << 10, .h = 16 << 10 });
    var wide1 = true;
    errdefer if (wide1) core.arenaRelease() catch {};
    const na1 = try core.narrowArenaCreate(.{ .g = 64 << 10, .h = 16 << 10 });
    var na1_live = true;
    errdefer if (na1_live) core.narrowArenaDestroy(na1) catch {};

    const w1 = core.wideArenaTotal();
    const n1 = core.narrowArenaBytes(na1);
    try t.expectEqual(w1 + n1, core.arenaTotal());
    try t.expectEqual(n1, core.narrowArenaTotal());
    try t.expectEqual(before1.active + w1 + n1, gpu_mem.activeBytes());
    const bill1 = before1.modelBill();
    try t.expectEqual(w1 + n1, bill1.arena);
    try t.expectEqual(@as(u64, 0), bill1.pipelines);

    // Model 2 beside Model 1: fits inside shared wide arena (0 wide delta!) + own NarrowArena 2 (96 KB + 2*16 KB).
    const before2 = static_bill.Before.now();
    try core.arenaFor(.{ .g = 128 << 10, .h = 16 << 10 });
    var wide2 = true;
    errdefer if (wide2) core.arenaRelease() catch {};
    const na2 = try core.narrowArenaCreate(.{ .g = 96 << 10, .h = 16 << 10 });
    var na2_live = true;
    errdefer if (na2_live) core.narrowArenaDestroy(na2) catch {};

    const n2 = core.narrowArenaBytes(na2);
    try t.expectEqual(w1, core.wideArenaTotal());
    try t.expectEqual(n1 + n2, core.narrowArenaTotal());
    try t.expectEqual(w1 + n1 + n2, core.arenaTotal());
    const bill2 = before2.modelBill();
    try t.expectEqual(n2, bill2.arena);
    try t.expectEqual(@as(u64, 0), bill2.pipelines);
    try t.expectEqual(before2.active + n2, gpu_mem.activeBytes());

    // Unload Model 2: returns exact `n2` bytes without disturbing shared wide arena or Model 1's NarrowArena.
    try core.narrowArenaDestroy(na2);
    na2_live = false;
    try core.arenaRelease();
    wide2 = false;
    try t.expectEqual(w1, core.wideArenaTotal());
    try t.expectEqual(n1, core.narrowArenaTotal());
    try t.expectEqual(w1 + n1, core.arenaTotal());
    try t.expectEqual(before1.active + w1 + n1, gpu_mem.activeBytes());

    // Unload Model 1: returns exact remaining bytes -> 0.
    try core.narrowArenaDestroy(na1);
    na1_live = false;
    try core.arenaRelease();
    wide1 = false;
    try t.expectEqual(@as(u64, 0), core.wideArenaTotal());
    try t.expectEqual(@as(u64, 0), core.narrowArenaTotal());
    try t.expectEqual(@as(u64, 0), core.arenaTotal());
    try t.expectEqual(before1.active, gpu_mem.activeBytes());
}

test "suspend/resume: matmul.exact_f32 is cleared while suspended and restored on resume" {
    const t = std.testing;
    try mlx.requireGpu();
    try core.sync();

    try core.arenaFor(.{ .g = 64 << 10, .h = 16 << 10 });
    defer core.arenaRelease() catch {};

    const exact = matmul.exactF32();
    defer exact.end();
    // Verify outer scope has exact_f32 enabled.
    try t.expect(matmul.swapExactF32(true));

    try core.beginWide();
    var wide_open = true;
    errdefer if (wide_open) core.abortWide();
    {
        const saved = try core.suspendExecution();
        defer core.resumeExecution(saved);
        // Suspended: exact_f32 MUST be false so hosted models keep their own TF32 mode.
        try t.expect(!matmul.swapExactF32(false));
        // Even if hosted code temporarily toggles exact_f32, resume restores the outer value.
        _ = matmul.swapExactF32(true);
        _ = matmul.swapExactF32(false);
    }
    // Resumed: outer exact_f32 == true is restored.
    try t.expect(matmul.swapExactF32(true));
    wide_open = false;
    try core.endWide();
}

test "arenaUnbindTail: clears Layout.keep so unaliased peer allocates past old keep and larger load resizes cleanly" {
    const t = std.testing;
    try mlx.requireGpu();
    try core.sync();
    if (core.arenaLayout() != null) return error.SkipZigTest;

    const page: usize = @max(std.heap.pageSize(), std.heap.page_size_max);
    // 1. Tail-aliased owner mounts [keep = page, g = 2*page], binds tail.
    try core.arenaFor(.{ .g = 2 * page, .h = page, .keep = page });
    var owner_held = true;
    errdefer if (owner_held) core.arenaRelease() catch {};
    _ = try core.arenaBindTail();
    var tail_bound = true;
    errdefer if (tail_bound) core.arenaUnbindTail();

    // 2. Unaliased peer mounts beside owner (fits inside g = 2*page, h = page).
    try core.arenaFor(.{ .g = 2 * page, .h = page });
    var peer_held = true;
    errdefer if (peer_held) core.arenaRelease() catch {};

    // 3. Unload owner BEFORE peer: unbind tail + release owner refcount.
    core.arenaUnbindTail();
    tail_bound = false;
    try core.arenaRelease();
    owner_held = false;
    try t.expect(core.arenaLayout().?.keep == null);

    // 4. Peer's wide forward allocates past old `keep` (2 * page) without PlanNeedsLease!
    try core.beginWide();
    var w_open = true;
    errdefer if (w_open) core.abortWide();
    {
        const a1 = try core.fresh(.uint8, &.{page});
        defer core.release(a1);
        const a2 = try core.fresh(.uint8, &.{page});
        defer core.release(a2);
        try t.expectEqual(@as(usize, 2 * page + page), a2.store.at);
    }
    w_open = false;
    try core.endWide();

    // 5. Larger unaliased m3 mounts beside peer and resizes the wide arena cleanly (no TensorUnsupported).
    try core.arenaFor(.{ .g = 4 * page, .h = page });
    defer core.arenaRelease() catch {};
    try t.expectEqual(@as(u64, 4 * page), core.arenaLayout().?.g);
    try t.expect(core.arenaLayout().?.keep == null);

    try core.arenaRelease();
    peer_held = false;
}

test "arena_check: guards are purged on ended with byte==null and on narrowArenaDestroy" {
    const t = std.testing;
    try mlx.requireGpu();
    try core.sync();

    const na = try core.narrowArenaCreate(.{ .g = 64 << 10, .h = 16 << 10, .guard = 256 });
    var na_live = true;
    errdefer if (na_live) core.narrowArenaDestroy(na) catch {};

    core.arena_check.byte = 0xFF;
    defer core.arena_check.byte = null;
    const guards_before = core.test_hooks.arenaCheckInnerPtr().guards.items.len;

    try core.beginNarrowOn(na);
    var n_open = true;
    errdefer if (n_open) core.abortNarrow();
    const x = try core.fresh(.float32, &.{4});
    core.release(x);
    try t.expect(core.test_hooks.arenaCheckInnerPtr().guards.items.len > guards_before);
    // Clearing arena_check.byte before endNarrow must still purge `na`'s guards on leaveRegion!
    core.arena_check.byte = null;
    n_open = false;
    try core.endNarrow();
    try t.expectEqual(guards_before, core.test_hooks.arenaCheckInnerPtr().guards.items.len);

    // Destroying na also purges any guards belonging to it.
    try core.test_hooks.arenaCheckInnerPtr().guards.append(gpa, .{ .ar = na, .lo = 0, .hi = 16, .store = null });
    try core.narrowArenaDestroy(na);
    na_live = false;
    for (core.test_hooks.arenaCheckInnerPtr().guards.items) |g| try t.expect(g.ar != na);
}

test "submitForRdma protects D97 arena scratch reuse, hostRead, and host-ring wraparound without host drains" {
    const t = std.testing;
    try mlx.requireGpu();
    const stock = @import("stock.zig");
    const dev = try metal.device();
    const gbuf = try dev.alloc(64);
    defer gbuf.release();
    @memset(gbuf.bytes(), 0);
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    @memset(rbuf.bytes(), 0);
    const gpu_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));

    const Ctx = struct {
        gpu_ptr: *std.atomic.Value(u32),
        rdma_ptr: *std.atomic.Value(u32),
        done: std.atomic.Value(u64) = .init(0),
        src: [*]const u8 = undefined,
        dst: [*]u8 = undefined,
        len: usize = 0,
        fn wait(ptr: *anyopaque, seq: u64) err_name.Result(void) {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            while (c.done.load(.acquire) < seq) std.atomic.spinLoopHint();
            return .of({});
        }
    };
    var ctx: Ctx = .{ .gpu_ptr = gpu_ptr, .rdma_ptr = rdma_ptr };
    const prev_coherent = core.use_input_coherent;
    core.use_input_coherent = true;
    defer core.use_input_coherent = prev_coherent;
    core.setRdmaSync(.{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu_ptr,
        .rdma_done_ptr = rdma_ptr,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("fence_update"),
        .wait_fn = Ctx.wait,
        .ctx = &ctx,
    });
    defer {
        core.sync() catch {};
        core.setRdmaSync(null);
    }

    try core.arenaFor(.{ .g = 64 * 1024, .h = 64 * 1024, .guard = 0 });
    defer core.arenaRelease() catch {};

    try core.beginNarrow();
    var narrow_open = true;
    defer if (narrow_open) core.abortNarrow();

    const ops = @import("ops.zig");
    const a = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{4});
    const xc = try ops.binary(.add, a, a);
    core.release(a);
    const y = try core.freshHost(.float32, &.{4});

    ctx.src = xc.store.ptr + xc.offset;
    ctx.dst = y.store.ptr + y.offset;
    ctx.len = 16;
    const s = try core.test_hooks.getState();
    const seq_before_submit = s.sched.seq;
    try core.submitForRdma(xc, y, 1);
    // Dropping xc returns its scratch to region.split gaps with mark = seq_before_submit.
    core.release(xc);

    // Reusing xc's gap in the next pass arms pass_wait_rdma and binds y without a host wait.
    const next_scratch = try core.fresh(.float32, &.{4});
    const y2 = try ops.binary(.add, y, y);
    try t.expect(s.sched.rdma.pass_wait_rdma.ge(RdmaSeq.from(1)));
    try t.expect(s.sched.rdma.rdma_pending_src_seq.ge(seq_before_submit));

    // Simulate RDMA worker after GPU signals gpu_done_buf = 1.
    const Worker = struct {
        fn run(c: *Ctx) void {
            while (c.gpu_ptr.load(.acquire) < 1) std.atomic.spinLoopHint();
            const src_f: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, c.src[0..c.len]));
            const dst_f: []f32 = @alignCast(std.mem.bytesAsSlice(f32, c.dst[0..c.len]));
            for (src_f, dst_f) |sv, *dv| dv.* = sv * 10.0;
            c.rdma_ptr.store(1, .release);
            c.done.store(1, .release);
        }
    };
    const thr = try std.Thread.spawn(.{}, Worker.run, .{&ctx});
    defer thr.join();

    // hostRead waits on Ctx.wait + GPU pass writing y2 without hanging.
    const got = std.mem.bytesAsSlice(f32, try core.hostRead(y2));
    try t.expectEqual(@as(f32, 40.0), got[0]);
    try t.expectEqual(@as(f32, 160.0), got[3]);

    core.release(next_scratch);
    core.release(y);
    core.release(y2);
    try core.endNarrow();
    narrow_open = false;
}

test "evict and poolStore(for_host) wait for rdma_done_buf even when gpu_waited_rdma advanced at encode time" {
    const t = std.testing;
    try mlx.requireGpu();
    const stock = @import("stock.zig");
    const s = try core.test_hooks.getState();
    const was_stride = core.rdmaCbStride();
    core.setRdmaCbStride(1);
    defer core.setRdmaCbStride(was_stride);
    const was_free_cap = core.free_cap;
    core.free_cap = null;
    defer core.free_cap = was_free_cap;
    const was_limit = s.pool.pool_limit;
    s.pool.pool_limit = null;
    defer s.pool.pool_limit = was_limit;

    try core.sync();
    core.trim();
    const base_pool_bytes = s.stats.pool_bytes;

    const dev = try metal.device();
    const gbuf = try dev.alloc(64);
    defer gbuf.release();
    @memset(gbuf.bytes(), 0);
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    @memset(rbuf.bytes(), 0);
    const gpu_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));

    const Ctx = struct {
        done: std.atomic.Value(u64) = .init(0),
        fn wait(ptr: *anyopaque, seq: u64) err_name.Result(void) {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            while (c.done.load(.acquire) < seq) std.atomic.spinLoopHint();
            return .of({});
        }
    };
    var ctx: Ctx = .{};
    core.setRdmaSync(.{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu_ptr,
        .rdma_done_ptr = rdma_ptr,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("fence_update"),
        .wait_fn = Ctx.wait,
        .ctx = &ctx,
    });
    defer {
        core.sync() catch {};
        core.setRdmaSync(null);
    }
    defer {
        rdma_ptr.store(10, .release);
        ctx.done.store(10, .release);
    }

    const ops = @import("ops.zig");
    const a = try core.fresh(.float32, &.{256 * 1024});
    @memset(try core.hostBytes(a), 0);
    const src = try ops.unary(.negative, a);
    core.release(a);
    const dst = try core.freshHost(.float32, &.{256 * 1024});
    var dst_released = false;
    defer if (!dst_released) core.release(dst);

    const src_store = src.store;
    const src_class = pool_class.classOf(src_store.len);
    const pass10_seq = s.sched.seq;
    try core.submitForRdma(src, dst, 1);

    // Pass 11 binds dst and encodes fence_wait(rdma_done_buf, 1), advancing gpu_waited_rdma = 1
    // while rdma_done_buf is still 0. Release src after y's allocation so y cannot pop src_store.
    const y = try ops.unary(.negative, dst);
    var y_released = false;
    defer if (!y_released) core.release(y);
    core.release(src);
    try core.submit();
    try t.expectEqual(RdmaSeq.from(1), s.sched.rdma.gpu_waited_rdma);

    // Wait only for Pass 10 so src_store.seq <= s.sched.done while RDMA worker is still reading src_store.
    try s.sched.waitFor(pass10_seq, core.test_hooks.makeExecEnv(s));
    try t.expect(src_store.seq.le(s.sched.done));
    try t.expectEqual(@as(u32, 0), rdma_ptr.load(.acquire));

    // Neither evict() nor poolStore(for_host=true) may touch src_store before rdma_done_buf reaches 1.
    try t.expect(!s.pool.evict(base_pool_bytes, &s.sched, core.test_hooks.rdmaSyncPtr().*, &s.stats, core.test_hooks.peaksPtr()));
    try t.expect(std.mem.indexOfScalar(*core.Store, s.pool.free[src_class].items, src_store) != null);
    const host_reuse = try core.freshHost(.float32, &.{256 * 1024});
    try t.expect(host_reuse.store != src_store);
    core.release(host_reuse);

    // Complete RDMA 1; now Pass 11 finishes and evict() can release src_store.
    rdma_ptr.store(1, .release);
    ctx.done.store(1, .release);
    core.release(y);
    y_released = true;
    core.release(dst);
    dst_released = true;
    try core.sync();
    try t.expect(s.pool.evict(base_pool_bytes, &s.sched, core.test_hooks.rdmaSyncPtr().*, &s.stats, core.test_hooks.peaksPtr()));
    try t.expectEqual(@as(?usize, null), std.mem.indexOfScalar(*core.Store, s.pool.free[src_class].items, src_store));
}

test "cross-region beginNarrow -> leaveNarrow -> beginNarrow protects rdma_pending_src_rdma_seq after region.split reset" {
    const t = std.testing;
    try mlx.requireGpu();
    const stock = @import("stock.zig");
    try core.sync();
    core.trim();

    const dev = try metal.device();
    const gbuf = try dev.alloc(64);
    defer gbuf.release();
    @memset(gbuf.bytes(), 0);
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    @memset(rbuf.bytes(), 0);
    const gpu_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));

    const Ctx = struct {
        done: std.atomic.Value(u64) = .init(0),
        fn wait(ptr: *anyopaque, seq: u64) err_name.Result(void) {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            while (c.done.load(.acquire) < seq) std.atomic.spinLoopHint();
            return .of({});
        }
    };
    var ctx: Ctx = .{};
    core.setRdmaSync(.{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu_ptr,
        .rdma_done_ptr = rdma_ptr,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("fence_update"),
        .wait_fn = Ctx.wait,
        .ctx = &ctx,
    });
    defer {
        core.sync() catch {};
        core.setRdmaSync(null);
    }
    defer {
        rdma_ptr.store(10, .release);
        ctx.done.store(10, .release);
    }

    try core.arenaFor(.{ .g = 64 * 1024, .h = 64 * 1024, .guard = 0 });
    defer core.arenaRelease() catch {};

    const ops = @import("ops.zig");
    const s = try core.test_hooks.getState();
    const ar = &core.test_hooks.arenaMgrPtr().arena.?;

    // Execution 1: submitForRdma on scratch xc, endNarrow without any GPU op binding y (gpu_waited_rdma stays 0).
    try core.beginNarrow();
    var narrow_open = true;
    defer if (narrow_open) core.abortNarrow();

    const a = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{4});
    const xc = try ops.binary(.add, a, a);
    core.release(a);
    const xc_at = xc.store.at;
    const y = try core.freshHost(.float32, &.{4});
    try core.submitForRdma(xc, y, 1);
    core.release(xc);
    core.release(y);
    try t.expectEqual(RdmaSeq.none, s.sched.rdma.gpu_waited_rdma);
    try t.expectEqual(RdmaSeq.from(1), s.sched.rdma.rdma_pending_src_rdma_seq);
    try core.endNarrow();
    narrow_open = false;
    try t.expectEqual(RdmaSeq.from(1), ar.rdma.get().scratch);

    // Execution 2: region.split resets to offset 0 (gap_mark == 0), yet pass_wait_rdma must still arm for RDMA 1.
    try core.beginNarrow();
    narrow_open = true;
    try t.expect(s.sched.rdma.pass_wait_rdma.ge(RdmaSeq.from(1)));
    const next_scratch = try core.fresh(.float32, &.{4});
    try t.expectEqual(xc_at, next_scratch.store.at);
    try t.expect(s.sched.rdma.pass_wait_rdma.ge(RdmaSeq.from(1)));
    const z = try ops.unary(.negative, next_scratch);
    try core.submit();
    try t.expect(s.sched.rdma.gpu_waited_rdma.ge(RdmaSeq.from(1)));
    core.release(z);
    core.release(next_scratch);
    rdma_ptr.store(1, .release);
    ctx.done.store(1, .release);
    try core.endNarrow();
    narrow_open = false;

    // Execution 3: once gpu_waited_rdma >= ar.rdma.get().scratch, no redundant wait is armed.
    try core.beginNarrow();
    narrow_open = true;
    try t.expectEqual(RdmaSeq.none, s.sched.rdma.pass_wait_rdma);
    try core.endNarrow();
    narrow_open = false;
}

test "a reformed TP queue reuses narrow rings, pool buffers and live tensors without the retired group's fences" {
    const t = std.testing;
    try mlx.requireGpu();
    const stock = @import("stock.zig");
    try core.sync();
    core.trim();
    const dev = try metal.device();
    const gbuf = try dev.alloc(64);
    defer gbuf.release();
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    const gpu: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const wire: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));
    gpu.store(0, .release);
    // Keep a regressed GPU wait finite. The new queue reports its actual progress via done_seq.
    wire.store(500, .release);
    const Queue = struct {
        done: std.atomic.Value(u64),
        last_wait: u64 = 0,
        fn wait(ctx: *anyopaque, seq: u64) err_name.Result(void) {
            const q: *@This() = @ptrCast(@alignCast(ctx));
            q.last_wait = seq;
            if (seq > q.done.load(.acquire)) return .fail(error.MetalCommand);
            return .of({});
        }
    };
    var first: Queue = .{ .done = .init(500) };
    var second: Queue = .{ .done = .init(1) };
    var rs: core.RdmaSync = .{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu,
        .rdma_done_ptr = wire,
        .rdma_done_seq = &first.done,
        .wait_fn = Queue.wait,
        .ctx = &first,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("fence_update"),
    };
    const prev = core.test_hooks.rdmaSyncPtr().*;
    core.setRdmaSync(rs);
    defer {
        core.sync() catch {};
        core.setRdmaSync(prev);
    }
    const na = try core.narrowArenaCreate(.{ .g = 64 << 10, .h = 512 });
    defer core.narrowArenaDestroy(na) catch {};
    const live = try core.freshHost(.float32, &.{4});
    defer core.release(live);
    @memset(try core.hostBytes(live), 0);
    try core.beginNarrowOn(na);
    {
        errdefer core.abortNarrow();
        const host = try core.fromHost(std.mem.asBytes(&@as(u32, 1)), .uint32, &.{1});
        core.release(host);
        const scratch = try core.fresh(.float32, &.{4});
        defer core.release(scratch);
        try core.submitForRdma(scratch, live, 499);
    }
    try core.endNarrow();
    try t.expectEqual(RdmaSeq.from(499), na.rdma.get().ring[na.host_replica]);
    try t.expectEqual(RdmaSeq.from(499), na.rdma.get().scratch);
    const saved_free = core.free_cap;
    core.free_cap = null;
    defer core.free_cap = saved_free;
    const free_store = blk: {
        const src = try core.freshHost(.float32, &.{4096});
        defer core.release(src);
        try core.submitForRdma(src, live, 500);
        break :blk src.store;
    };
    try core.sync();
    try t.expectEqual(RdmaSeq.from(500), live.store.rdma.get().write_seq);
    core.setRdmaSync(null);
    rs.ctx = &second;
    rs.rdma_done_seq = &second.done;
    core.setRdmaSync(rs);
    const s = try core.test_hooks.getState();
    try core.beginNarrowOn(na);
    {
        errdefer core.abortNarrow();
        try t.expectEqual(RdmaSeq.none, s.sched.rdma.pass_wait_rdma);
        const host = try core.fromHost(std.mem.asBytes(&@as(u32, 7)), .uint32, &.{1});
        core.release(host);
        const scratch = try core.fresh(.float32, &.{4});
        core.release(scratch);
        try t.expectEqual(RdmaSeq.none, s.sched.rdma.pass_wait_rdma);
    }
    try core.endNarrow();
    const reused = try core.freshHost(.float32, &.{4096});
    defer core.release(reused);
    try t.expectEqual(free_store, reused.store);
    _ = try core.hostRead(live);
    try t.expectEqual(@as(u64, 0), second.last_wait);
    const out = try @import("ops.zig").unary(.negative, live);
    defer core.release(out);
    try core.submit();
    try t.expectEqual(RdmaSeq.none, s.sched.rdma.gpu_waited_rdma);
    wire.store(1, .release);
    gpu.store(0, .release);
    try core.submitForRdma(live, reused, 1);
    try t.expectEqual(RdmaSeq.from(1), live.store.rdma.get().last());
    try t.expectEqual(RdmaSeq.from(1), reused.store.rdma.get().write_seq);
    _ = try core.hostRead(reused);
    try t.expectEqual(@as(u64, 1), second.last_wait);
}

test "hostRead and waitWritten flush an open signal pass held by rdma_cb_stride > 1" {
    const t = std.testing;
    try mlx.requireGpu();
    const stock = @import("stock.zig");
    const ops = @import("ops.zig");
    try core.sync();
    core.trim();

    const prev_sync = core.test_hooks.rdmaSyncPtr().*;
    const prev_stride = core.rdmaCbStride();
    defer {
        core.sync() catch {};
        core.setRdmaSync(prev_sync);
        core.setRdmaCbStride(prev_stride);
    }

    const dev = try metal.device();
    const gbuf = try dev.alloc(64);
    defer gbuf.release();
    @memset(gbuf.bytes(), 0);
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    @memset(rbuf.bytes(), 0);
    const gpu_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));

    const Ctx = struct {
        waited: u64 = 0,
        pass_closed_when_waited: bool = false,
        fn waitFn(ctx_p: *anyopaque, seq: u64) err_name.Result(void) {
            const c: *@This() = @ptrCast(@alignCast(ctx_p));
            const st = core.test_hooks.getState() catch |e| return .fail(e);
            c.pass_closed_when_waited = st.sched.pass == null;
            c.waited = seq;
            return .of({});
        }
    };
    var ctx = Ctx{};
    core.setRdmaSync(.{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu_ptr,
        .rdma_done_ptr = rdma_ptr,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("fence_update"),
        .wait_fn = Ctx.waitFn,
        .ctx = &ctx,
    });
    core.setRdmaCbStride(4);

    const a = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{4});
    defer core.release(a);
    const x = try ops.binary(.add, a, a);
    defer core.release(x);
    const y = try core.freshHost(.float32, &.{4});
    defer core.release(y);

    // flushPassForRdma leaves the GPU->RDMA fence update in s.sched.pass because rdma_cb_stride == 4 > 1.
    try core.submitForRdma(x, y, 7);
    const s = try core.test_hooks.getState();
    try t.expect(s.sched.pass != null);

    // Reading or waiting on y must hand over s.sched.pass before calling rdma_sync.wait_fn.
    _ = try core.hostRead(y);
    try t.expect(ctx.pass_closed_when_waited);
    try t.expectEqual(@as(u64, 7), ctx.waited);
    try core.sync();
}

test "commitPass and pass cap flying command buffers below Metal 256 limit across wide and narrow" {
    const t = std.testing;
    try mlx.requireGpu();
    try core.sync();
    core.trim();

    const a = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{4});
    defer core.release(a);
    const s = try core.test_hooks.getState();
    try t.expectEqual(@as(usize, 0), s.sched.flying.items.len);

    // Wide/off mode: submit > 256 consecutive passes without caller sync; flying must stay <= 254.
    var max_seen: usize = 0;
    for (0..265) |_| {
        _ = try core.pass();
        try core.submit();
        max_seen = @max(max_seen, s.sched.flying.items.len);
        try t.expect(s.sched.flying.items.len <= 254);
    }
    try t.expect(max_seen > 0);
    try core.sync();
}

test "arena host ring: narrow bump cursor avoids waits across consecutive executions, skips ring_seq on zero host asks, wraps cleanly, and preserves WideFull" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    try core.sync();

    // (a) 10 consecutive narrow executions writing 16 B each into h=4096 trigger 0 waits and 0 drains,
    //     and zero-host executions do not stamp ring_seq or advance the host cursor.
    {
        const na = try core.narrowArenaCreate(.{ .g = 64 << 10, .h = 4096 });
        defer core.narrowArenaDestroy(na) catch {};
        var outs: [10]*core.Tensor = undefined;
        var built: usize = 0;
        defer for (outs[0..built]) |o| core.release(o);
        for (&outs) |*o| {
            o.* = try core.fresh(.float32, &.{4});
            built += 1;
        }
        try core.sync();
        const waits0 = core.stats().waits;
        const submits0 = core.stats().submits;
        for (0..10) |i| {
            const v: f32 = @floatFromInt(i + 1);
            const vals = [_]f32{ v, v * 2, v * 3, v * 4 };
            try core.beginNarrowOn(na);
            var open = true;
            errdefer if (open) core.abortNarrow();
            {
                const x = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{4});
                defer core.release(x);
                const y = try ops.binary(.add, x, x);
                defer core.release(y);
                const cp = try ops.sliceUpdate(outs[i], y, &.{0}, &.{4});
                core.release(outs[i]);
                outs[i] = cp;
                try ops.settle(outs[i]);
            }
            open = false;
            try core.endNarrow();
        }
        // Interleave narrow executions with zero host asks: ring_seq and host_top stay untouched.
        const ring_before = na.ring_seq;
        const top_before = na.host_top;
        const rep_before = na.host_replica;
        for (0..4) |_| {
            try core.beginNarrowOn(na);
            var open = true;
            errdefer if (open) core.abortNarrow();
            {
                const scratch = try ops.binary(.add, outs[0], outs[0]);
                defer core.release(scratch);
            }
            open = false;
            try core.endNarrow();
        }
        try t.expectEqual(waits0, core.stats().waits);
        try t.expectEqual(ring_before, na.ring_seq);
        try t.expectEqual(top_before, na.host_top);
        try t.expectEqual(rep_before, na.host_replica);
        try t.expect(core.stats().submits - submits0 <= 3); // no per-execution pass flushes
        // Verify every execution's host payload survived intact in the single replica.
        for (outs, 0..) |o, i| {
            const v: f32 = @floatFromInt(i + 1);
            const got = std.mem.bytesAsSlice(f32, try core.hostRead(o));
            try t.expectEqualSlices(f32, &.{ v * 2, v * 4, v * 6, v * 8 }, @alignCast(got));
        }
    }

    // (b) Wrapping past `ar.layout.h` across narrow executions (including mid-execution flip)
    //     synchronizes cleanly on the prior replica with zero data corruption.
    {
        const na = try core.narrowArenaCreate(.{ .g = 64 << 10, .h = 512 });
        defer core.narrowArenaDestroy(na) catch {};
        var outs: [8]*core.Tensor = undefined;
        var built: usize = 0;
        defer for (outs[0..built]) |o| core.release(o);
        for (&outs) |*o| {
            o.* = try core.fresh(.float32, &.{4});
            built += 1;
        }
        try core.sync();
        const waits0 = core.stats().waits;
        // 6 single-slot executions (256 B each): execs 0..1 fill rep 0, execs 2..3 fill rep 1,
        // exec 4 wraps back to rep 0 (waits on rep 0), exec 5 fills rep 0.
        for (0..6) |i| {
            const v: f32 = @floatFromInt(100 + i);
            const vals = [_]f32{ v, v + 1, v + 2, v + 3 };
            try core.beginNarrowOn(na);
            var open = true;
            errdefer if (open) core.abortNarrow();
            {
                const x = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{4});
                defer core.release(x);
                const y = try ops.binary(.add, x, x);
                defer core.release(y);
                const cp = try ops.sliceUpdate(outs[i], y, &.{0}, &.{4});
                core.release(outs[i]);
                outs[i] = cp;
                try ops.settle(outs[i]);
            }
            open = false;
            try core.endNarrow();
        }
        // First 4 executions fill both replicas without waiting; wrapping back to rep 0 waits once.
        try t.expect(core.stats().waits >= waits0 + 1);

        // Now start a single execution with 256 B already occupied in the current replica,
        // asking for 512 B total (2 x 256 B): the second ask must flip replicas mid-execution and succeed!
        try core.beginNarrowOn(na);
        var open = true;
        errdefer if (open) core.abortNarrow();
        {
            const a_vals = [_]f32{ 1, 2, 3, 4 };
            const b_vals = [_]f32{ 10, 20, 30, 40 };
            const a = try core.fromHost(std.mem.sliceAsBytes(&a_vals), .float32, &.{4});
            defer core.release(a);
            const b = try core.fromHost(std.mem.sliceAsBytes(&b_vals), .float32, &.{4});
            defer core.release(b);
            const sum = try ops.binary(.add, a, b);
            defer core.release(sum);
            const cp = try ops.sliceUpdate(outs[6], sum, &.{0}, &.{4});
            core.release(outs[6]);
            outs[6] = cp;
            try ops.settle(outs[6]);
        }
        open = false;
        try core.endNarrow();

        // Also test single-execution overflow past `h = 512` (3 x 256 B > 512 B) from mid-replica -> WideFull.
        try core.beginNarrowOn(na);
        open = true;
        {
            const v = [_]f32{ 7, 7, 7, 7 };
            const a = try core.fromHost(std.mem.sliceAsBytes(&v), .float32, &.{4});
            defer core.release(a);
            const b = try core.fromHost(std.mem.sliceAsBytes(&v), .float32, &.{4});
            defer core.release(b);
            try expectError(error.WideFull, core.fromHost(std.mem.sliceAsBytes(&v), .float32, &.{4}));
            try t.expect(core.refused_wide != null and core.refused_wide.?.host and core.refused_wide.?.narrow);
            try t.expectEqual(@as(u64, 512), core.refused_wide.?.room);
            const sum = try ops.binary(.add, a, b);
            defer core.release(sum);
            const cp = try ops.sliceUpdate(outs[7], sum, &.{0}, &.{4});
            core.release(outs[7]);
            outs[7] = cp;
            try ops.settle(outs[7]);
        }
        open = false;
        try core.endNarrow();

        for (0..6) |i| {
            const v: f32 = @floatFromInt(100 + i);
            const got = std.mem.bytesAsSlice(f32, try core.hostRead(outs[i]));
            try t.expectEqualSlices(f32, &.{ v * 2, (v + 1) * 2, (v + 2) * 2, (v + 3) * 2 }, @alignCast(got));
        }
        try t.expectEqualSlices(f32, &.{ 11, 22, 33, 44 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostRead(outs[6]))));
        try t.expectEqualSlices(f32, &.{ 14, 14, 14, 14 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostRead(outs[7]))));
    }
}

test "abortNarrow and abortWide with no active arena preserve an active recording session and armed into" {
    const t = std.testing;
    try mlx.requireGpu();
    try core.sync();

    // 1. Active dry recording: abortNarrow()/abortWide() with no active arena must leave plan.current().* intact.
    {
        var r: TestRecording = undefined;
        try r.begin(.zeros);
        defer r.deinit();
        defer core.endRecording() catch {};
        try t.expect(core.dryOn());
        try t.expectEqual(plan.Mode.dry, plan.current().mode);
        core.abortNarrow();
        core.abortWide();
        try t.expect(core.dryOn());
        try t.expectEqual(plan.Mode.dry, plan.current().mode);
        try t.expect(plan.current().recorder != null);
    }

    // 2. Armed `into` outside an arena: abortNarrow()/abortWide() must keep `into` armed.
    {
        const dst = try core.fresh(.float32, &.{4});
        defer core.release(dst);
        const armed = try core.into(dst);
        defer armed.end();
        try t.expectEqual(@as(?*const core.Store, dst.store), core.intoArmed());
        core.abortNarrow();
        core.abortWide();
        try t.expectEqual(@as(?*const core.Store, dst.store), core.intoArmed());
    }
}

test "discardOpenPass drains retired mapped aliases, clears stale intra-pass levels, and preserves pass_wait_rdma" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    try core.sync();
    const s = try core.test_hooks.getState();

    const page: usize = @max(std.heap.pageSize(), std.heap.page_size_max);
    const mapped = try std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(mapped);
    @memset(mapped, 0);

    const ReleaseState = struct {
        released: bool = false,
        fn cb(p: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(p.?));
            self.released = true;
        }
    };
    var rel: ReleaseState = .{};
    defer if (!rel.released) core.sync() catch {};

    const m = try core.wrapMappedFillable(mapped.ptr, .float32, &.{@intCast(page / 4)}, &rel, ReleaseState.cb);
    var m_released = false;
    defer if (!m_released) core.release(m);

    // Encode a dispatch reading `m` into the open pass, plus a pending RDMA wait watermark.
    const y = try ops.unary(.negative, m);
    defer core.release(y);
    try t.expectEqual(s.sched.seq, y.store.lev_seq);
    try t.expect(y.store.lev_write > 0);
    const saved_rdma_wait = s.sched.rdma.pass_wait_rdma;
    defer s.sched.rdma.pass_wait_rdma = saved_rdma_wait;
    s.sched.rdma.pass_wait_rdma = RdmaSeq.from(42);

    // Release `m` while the open pass still binds it so `dropStore` queues it onto `s.mapped.retired`.
    core.release(m);
    m_released = true;
    try t.expect(!rel.released);
    try t.expect(s.mapped.retired.items.len > 0);

    // Trigger `ReadsFillingSlab` via `sync()` (`waitFor`): open pass is discarded and `retired` must drain immediately.
    fill_marks.add(@intFromPtr(mapped.ptr), page);
    defer fill_marks.remove(@intFromPtr(mapped.ptr));
    try expectError(error.ReadsFillingSlab, core.sync());

    try t.expect(rel.released);
    try t.expectEqual(@as(usize, 0), s.mapped.retired.items.len);
    try t.expectEqual(PassSeq.none, y.store.lev_seq);
    try t.expectEqual(@as(u32, 0), y.store.lev_write);
    try t.expectEqual(RdmaSeq.from(42), s.sched.rdma.pass_wait_rdma);
    s.sched.rdma.pass_wait_rdma = saved_rdma_wait;
}

test "poolStore removes candidate from free list before poisonHandOut waits, preventing re-entrant evict UAF" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    try core.sync();
    core.trim();

    const s = try core.test_hooks.getState();
    const len: usize = 1 << 20;
    const elems: c_int = @intCast(len / @sizeOf(f32));
    const class = pool_class.classOf(len);
    const bytes = pool_class.classBytes(class);

    const a_in = try core.fresh(.float32, &.{elems});
    defer core.release(a_in);
    const a = try ops.unary(.negative, a_in);
    const a_store = a.store;

    // Bind a page-aligned mapped tensor into the same in-flight pass so its `MappedRelease` callback runs
    // inside `poisonHandOut` -> `sched.waitFor(a_store.seq)` -> `drainRetired`, dropping `b` with `free_cap = 0`
    // so `evict` runs over `free[class]`. Because `a_store` is removed from `free[class]` before `poisonHandOut`,
    // `evict` frees only `b` and never destroys `a_store` out from under `poisonHandOut`.
    const Hook = struct {
        var target: ?*core.Tensor = null;
        var dropped_flag: *bool = undefined;

        fn onRelease(_: ?*anyopaque) callconv(.c) void {
            if (target) |tb| {
                target = null;
                const saved_cap = core.free_cap;
                core.free_cap = 0;
                defer core.free_cap = saved_cap;
                core.release(tb);
                dropped_flag.* = true;
            }
        }
    };
    const page_sz = std.heap.pageSize();
    const mapped_raw = std.c.mmap(null, page_sz, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    try t.expect(mapped_raw != std.c.MAP_FAILED);
    defer _ = std.c.munmap(@alignCast(mapped_raw), page_sz);
    defer core.sync() catch {};
    const trigger_in = try core.wrapMapped(@ptrCast(mapped_raw), .float32, &.{16}, null, Hook.onRelease);
    var trigger_released = false;
    defer if (!trigger_released) core.release(trigger_in);
    const trigger_out = try ops.unary(.negative, trigger_in);
    defer core.release(trigger_out);
    try core.submit();
    const b = try core.fresh(.float32, &.{elems});
    var b_dropped = false;
    defer if (!b_dropped) core.release(b);
    Hook.target = b;
    Hook.dropped_flag = &b_dropped;
    defer Hook.target = null;

    // Retire `trigger_in` (still bound by the unwaited pass) and return `a` to `free[class]`.
    core.release(trigger_in);
    trigger_released = true;
    core.release(a);
    try t.expect(a_store.seq.gt(s.sched.done));

    const env = core.test_hooks.makeExecEnv(s);
    var poison_skipped_local: u64 = 0;
    const got = try s.pool.poolStore(
        len,
        false,
        &s.sched,
        env,
        core.test_hooks.peaksPtr(),
        core.peak_trace_hook,
        &core.refused_budget,
        &core.pool_refusals,
        core.test_hooks.faultInnerPtr(),
        &core.fault.sites,
        0x5a,
        &poison_skipped_local,
    );
    defer s.pool.dropPoolStore(got, @intCast(class), &s.sched, core.test_hooks.makeExecEnv(s), core.test_hooks.peaksPtr(), core.peak_trace_hook, core.free_cap);

    try t.expect(b_dropped);
    try t.expectEqual(a_store, got);
    try t.expect(std.mem.allEqual(u8, got.ptr[0..bytes], 0x5a));
    try t.expectEqual(@as(usize, 0), s.pool.free[class].items.len);
    try core.sync();
}

test "M-25 RdmaState.doneCached and fence epoch rollover stay monotonic past 2^32 on Metal GPU and pool reuse" {
    const t = std.testing;
    try mlx.requireGpu();
    const stock = @import("stock.zig");
    const ops = @import("ops.zig");
    try core.sync();
    core.trim();

    const prev_sync = core.test_hooks.rdmaSyncPtr().*;
    const prev_stride = core.rdmaCbStride();
    defer {
        core.sync() catch {};
        core.setRdmaSync(prev_sync);
        core.setRdmaCbStride(prev_stride);
    }

    const dev = try metal.device();
    const gbuf = try dev.alloc(64);
    defer gbuf.release();
    @memset(gbuf.bytes(), 0);
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    @memset(rbuf.bytes(), 0);
    const gpu_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));

    const pre_epoch: u64 = 0xFFFF_FFFF;
    const post_seq: u64 = 0x1_0000_0000;
    var done_seq = std.atomic.Value(u64).init(pre_epoch);
    var epoch_base = std.atomic.Value(u64).init(pre_epoch);

    const Ctx = struct {
        fn waitFn(_: *anyopaque, _: u64) err_name.Result(void) {
            return .of({});
        }
    };
    var ctx: Ctx = .{};
    const rs: core.RdmaSync = .{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu_ptr,
        .rdma_done_ptr = rdma_ptr,
        .rdma_done_seq = &done_seq,
        .fence_epoch_base = &epoch_base,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("fence_update"),
        .wait_fn = Ctx.waitFn,
        .ctx = &ctx,
    };
    core.setRdmaCbStride(1);
    core.setRdmaSync(rs);

    // 1. Hardware fence token for seq 0x1_0000_0000 after epoch rollover is 1 (never 0).
    try t.expectEqual(@as(u32, 1), rs.fenceTokenSeq(RdmaSeq.from(post_seq)));
    try t.expectEqual(@as(u32, 2), rs.fenceTokenSeq(RdmaSeq.from(post_seq + 1)));
    try t.expectEqual(RdmaSeq.from(pre_epoch), pass_mod.RdmaState.doneCachedSeq(rs));

    // 2. Real Metal fence_update signals gpu_done_buf = 1 (not 0), and downstream GPU op reading y
    //    waits on fence_wait(rdma_done_buf, 1) rather than reading stale memory before RDMA finishes.
    const a = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{4});
    defer core.release(a);
    const x = try ops.binary(.add, a, a);
    defer core.release(x);
    const y = try core.freshHost(.float32, &.{4});
    defer core.release(y);
    @memset(y.store.ptr[y.offset..][0..16], 0);

    try core.submitForRdma(x, y, post_seq);
    // Wait for Metal fence_update to write epoch-relative token 1 into gpu_done_buf.
    while (gpu_ptr.load(.acquire) < 1) std.atomic.spinLoopHint();
    try t.expectEqual(@as(u32, 1), gpu_ptr.load(.acquire));

    // Encode downstream GPU consumer z = y + y; it MUST block inside fence_wait(rdma_done_buf, 1).
    const z = try ops.binary(.add, y, y);
    defer core.release(z);
    try core.submit();
    const s = try core.test_hooks.getState();
    try t.expectEqual(RdmaSeq.from(post_seq), s.sched.rdma.gpu_waited_rdma);

    // Write RDMA payload into y AFTER submitting z, then signal rdma_done_buf = 1 and 64-bit done_seq = 0x1_0000_0000.
    const rdma_vals = [_]f32{ 10, 20, 30, 40 };
    @memcpy(y.store.ptr[y.offset..][0..16], std.mem.sliceAsBytes(&rdma_vals));
    rdma_ptr.store(1, .release);
    done_seq.store(post_seq, .release);

    const z_bytes = try core.hostRead(z);
    const z_f32: *const [4]f32 = @ptrCast(@alignCast(z_bytes.ptr));
    try t.expectEqualSlices(f32, &[_]f32{ 20, 40, 60, 80 }, z_f32);

    // 3. RdmaState.doneCachedSeq returns full 64-bit 0x1_0000_0000, so pool reuse/evict never leaks past 2^32.
    try t.expectEqual(RdmaSeq.from(post_seq), pass_mod.RdmaState.doneCachedSeq(rs));
    try t.expect(y.store.rdma.get().write_seq.le(pass_mod.RdmaState.doneCachedSeq(rs)));

    // 4. Pre-epoch tensor (rdma_write_seq <= epoch_base) never emits a stale fence_wait after rollover.
    const old_t = try core.freshHost(.float32, &.{4});
    defer core.release(old_t);
    const old_vals = [_]f32{ 3, 4, 5, 6 };
    @memcpy(old_t.store.ptr[old_t.offset..][0..16], std.mem.sliceAsBytes(&old_vals));
    old_t.store.rdma.update().write_seq = RdmaSeq.from(pre_epoch);
    s.sched.rdma.gpu_waited_rdma = RdmaSeq.from(pre_epoch - 1);
    rdma_ptr.store(0, .release); // Hardware fence is 0: a stale fence_wait(0xFFFF_FFFF) would deadlock!
    const w = try ops.binary(.add, old_t, old_t);
    defer core.release(w);
    const w_bytes = try core.hostRead(w);
    const w_f32: *const [4]f32 = @ptrCast(@alignCast(w_bytes.ptr));
    try t.expectEqualSlices(f32, &[_]f32{ 6, 8, 10, 12 }, w_f32);
    try core.sync();
}

test "pass.zig encodes waitForFence before replay/encodeSignal across normal & RDMA flushes and checks refuseFillingReads after flushPassForRdma" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    const stock = @import("stock.zig");
    try core.sync();
    core.trim();

    const prev_stride = core.rdmaCbStride();
    defer {
        core.setRdmaSync(null);
        core.setRdmaCbStride(prev_stride);
        pass_mod.test_pass_events = null;
        core.sync() catch {};
    }

    var events: std.ArrayList(pass_mod.TestPassEvent) = .empty;
    defer events.deinit(std.heap.c_allocator);

    // 1. Two consecutive committed passes: Pass 2 MUST emit wait_fence BEFORE replay, and update_fence AFTER replay.
    const a = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{4});
    defer core.release(a);
    const x1 = try ops.binary(.add, a, a);
    defer core.release(x1);
    try core.submit(); // Pass 1 now in flying

    pass_mod.test_pass_events = &events;
    const x2 = try ops.binary(.add, x1, a);
    defer core.release(x2);
    try core.submit(); // Pass 2 waits on Pass 1's fence BEFORE replaying x2
    pass_mod.test_pass_events = null;

    try t.expectEqualSlices(pass_mod.TestPassEvent, &.{ .wait_fence, .replay, .update_fence }, events.items);
    const x2_bytes = try core.hostRead(x2);
    try t.expectEqualSlices(f32, &[_]f32{ 3, 6, 9, 12 }, @as(*const [4]f32, @ptrCast(@alignCast(x2_bytes.ptr))));
    try core.sync();

    // 2. RDMA flushPassForRdma (`rdma_cb_stride > 1`):
    //    (a) encodes prior-pass wait_fence BEFORE replay and encode_signal on the first flush;
    //    (b) commitPassWithSignal STILL runs refuseFillingReads even after pass_rdma_ops > 0.
    const dev = try metal.device();
    const gbuf = try dev.alloc(64);
    defer gbuf.release();
    @memset(gbuf.bytes(), 0);
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    @memset(rbuf.bytes(), 0);
    const gpu_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));
    const Ctx = struct {
        fn waitFn(_: *anyopaque, _: u64) err_name.Result(void) {
            return .of({});
        }
    };
    var ctx: Ctx = .{};
    core.setRdmaSync(.{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu_ptr,
        .rdma_done_ptr = rdma_ptr,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("fence_update"),
        .wait_fn = Ctx.waitFn,
        .ctx = &ctx,
    });
    core.setRdmaCbStride(4);

    // Submit Pass A so flying.len > 0 when Pass B enters flushPassForRdma.
    const p1 = try ops.binary(.add, a, a);
    defer core.release(p1);
    try core.submit();

    const y = try core.freshHost(.float32, &.{4});
    defer core.release(y);
    const p2 = try ops.binary(.add, p1, a);
    defer core.release(p2);

    events.clearRetainingCapacity();
    pass_mod.test_pass_events = &events;
    try core.submitForRdma(p2, y, 1);
    pass_mod.test_pass_events = null;

    const s = try core.test_hooks.getState();
    try t.expect(s.sched.pass != null);
    try t.expectEqual(@as(u32, 1), s.sched.rdma.pass_rdma_ops);
    try t.expect(s.sched.pass_waited_fences);
    try t.expect(s.sched.pass_waited_n >= 1);
    try t.expectEqualSlices(pass_mod.TestPassEvent, &.{ .wait_fence, .replay, .encode_signal }, events.items);

    // Bind a mapped slab AFTER the RDMA flush while fill_marks marks it as actively filling:
    // commitPassWithSignal must refuse the pass with ReadsFillingSlab instead of skipping refuseFillingReads.
    const page: usize = std.heap.pageSize();
    const mapped = try std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(mapped);
    const f32s: [*]f32 = @ptrCast(@alignCast(mapped.ptr));
    for (0..4) |i| f32s[i] = @floatFromInt(i + 1);
    const Rel = struct {
        fn cb(_: ?*anyopaque) callconv(.c) void {}
    };
    var rel: Rel = .{};
    const mt = try core.wrapMappedFillable(mapped.ptr, .float32, &.{4}, &rel, Rel.cb);
    defer core.release(mt);

    const p3 = try ops.binary(.add, mt, a);
    defer core.release(p3);
    fill_marks.add(@intFromPtr(mapped.ptr), page);
    defer fill_marks.remove(@intFromPtr(mapped.ptr));
    try expectError(error.ReadsFillingSlab, core.submit());
    try t.expect(s.sched.pass == null);
    try t.expect(!s.sched.pass_waited_fences);
    try t.expectEqual(@as(usize, 0), s.sched.pass_waited_n);
    try t.expectEqual(@as(u32, 0), s.sched.rdma.pass_rdma_ops);
    try core.sync();
}

test "pass.zig encodes wait_fence strictly before RDMA fence_wait across commitPassWithSignal and flushPassForRdma and fence_wait orders CPU writes" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    const stock = @import("stock.zig");
    try core.sync();
    core.trim();

    const dev = try metal.device();
    const gbuf = try dev.alloc(64);
    defer gbuf.release();
    @memset(gbuf.bytes(), 0);
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    @memset(rbuf.bytes(), 0);
    const gpu_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));
    var done_seq = std.atomic.Value(u64).init(0);

    const Ctx = struct {
        fn waitFn(_: *anyopaque, _: u64) err_name.Result(void) {
            return .of({});
        }
    };
    var ctx: Ctx = .{};

    const prev_stride = core.rdmaCbStride();
    core.setRdmaSync(.{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu_ptr,
        .rdma_done_ptr = rdma_ptr,
        .rdma_done_seq = &done_seq,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("sushi_rdma_fence_update"),
        .wait_fn = Ctx.waitFn,
        .ctx = &ctx,
    });
    defer {
        pass_mod.test_pass_events = null;
        core.sync() catch {};
        core.setRdmaSync(null);
        core.setRdmaCbStride(prev_stride);
    }
    // Runs before `core.sync()` in the defer above so any spinning `fence_wait` always exits on error.
    defer {
        rdma_ptr.store(100, .release);
        done_seq.store(100, .release);
    }

    var events: std.ArrayList(pass_mod.TestPassEvent) = .empty;
    defer events.deinit(std.heap.c_allocator);

    const a = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{4});
    defer core.release(a);

    // 1. commitPassWithSignal: Pass 1 submits RDMA seq 1 and stays in `flying`; Pass 2 reads RDMA output `y1`,
    //    so `encodePassWaitFences` (`wait_fence`) MUST precede `rdma.flushWait` (`fence_wait`), `replay`, `update_fence`.
    core.setRdmaCbStride(1);
    const p1 = try ops.binary(.add, a, a);
    defer core.release(p1);
    const y1 = try core.freshHost(.float32, &.{4});
    defer core.release(y1);
    @memset(y1.store.ptr[y1.offset..][0..16], 0);
    try core.submitForRdma(p1, y1, 1);

    events.clearRetainingCapacity();
    pass_mod.test_pass_events = &events;
    const z1 = try ops.binary(.add, y1, y1);
    defer core.release(z1);
    try core.submit();
    pass_mod.test_pass_events = null;

    try t.expectEqualSlices(pass_mod.TestPassEvent, &.{ .wait_fence, .fence_wait, .replay, .update_fence }, events.items);

    // Pass 2 must remain blocked in `fence_wait(1)` while CPU delays before writing `y1` and publishing
    // `rdma_done = 1`, and once released must observe the CPU-written payload in `z1 = y1 + y1`.
    while (gpu_ptr.load(.acquire) < 1) std.atomic.spinLoopHint();
    const nap1: std.c.timespec = .{ .sec = 0, .nsec = 2 * std.time.ns_per_ms };
    _ = std.c.nanosleep(&nap1, null);
    const y1_vals = [_]f32{ 5, 10, 15, 20 };
    @memcpy(y1.store.ptr[y1.offset..][0..16], std.mem.sliceAsBytes(&y1_vals));
    rdma_ptr.store(1, .release);
    done_seq.store(1, .release);

    const z1_bytes = try core.hostRead(z1);
    try t.expectEqualSlices(f32, &[_]f32{ 10, 20, 30, 40 }, @as(*const [4]f32, @ptrCast(@alignCast(z1_bytes.ptr))));
    try core.sync();

    // 2. flushPassForRdma (`rdma_cb_stride > 1`): Pass A commits RDMA seq 2 so `flying.len > 0`;
    //    Pass B reads `y2` and calls `submitForRdma(..., 3)` -> `flushPassForRdma` MUST emit
    //    `wait_fence` strictly before `fence_wait`, `replay`, and `encode_signal`.
    core.setRdmaCbStride(1);
    const p2 = try ops.binary(.add, a, a);
    defer core.release(p2);
    const y2 = try core.freshHost(.float32, &.{4});
    defer core.release(y2);
    @memset(y2.store.ptr[y2.offset..][0..16], 0);
    try core.submitForRdma(p2, y2, 2);

    core.setRdmaCbStride(4);
    const y3 = try core.freshHost(.float32, &.{4});
    defer core.release(y3);
    @memset(y3.store.ptr[y3.offset..][0..16], 0);

    events.clearRetainingCapacity();
    pass_mod.test_pass_events = &events;
    const z2 = try ops.binary(.add, y2, y2);
    defer core.release(z2);
    try core.submitForRdma(z2, y3, 3);
    pass_mod.test_pass_events = null;

    try t.expectEqualSlices(pass_mod.TestPassEvent, &.{ .wait_fence, .fence_wait, .replay, .encode_signal }, events.items);

    // Commit the open strided pass, verify it waits on `rdma_done = 2` before running `z2` and signaling `gpu_done = 3`.
    try core.submit();
    while (gpu_ptr.load(.acquire) < 2) std.atomic.spinLoopHint();
    const nap: std.c.timespec = .{ .sec = 0, .nsec = 20 * std.time.ns_per_ms };
    _ = std.c.nanosleep(&nap, null);
    try t.expectEqual(@as(u32, 2), gpu_ptr.load(.acquire));

    const y2_vals = [_]f32{ 7, 14, 21, 28 };
    @memcpy(y2.store.ptr[y2.offset..][0..16], std.mem.sliceAsBytes(&y2_vals));
    rdma_ptr.store(2, .release);
    done_seq.store(2, .release);

    while (gpu_ptr.load(.acquire) < 3) std.atomic.spinLoopHint();
    const z2_bytes = try core.hostRead(z2);
    try t.expectEqualSlices(f32, &[_]f32{ 14, 28, 42, 56 }, @as(*const [4]f32, @ptrCast(@alignCast(z2_bytes.ptr))));
    rdma_ptr.store(3, .release);
    done_seq.store(3, .release);
    try core.sync();
}

test "drainRetired defers mapped aliases with pending RDMA under rdma_cb_stride > 1 until syncState" {
    const t = std.testing;
    try mlx.requireGpu();
    const stock = @import("stock.zig");
    try core.sync();
    core.trim();

    const prev_sync = core.test_hooks.rdmaSyncPtr().*;
    const prev_stride = core.rdmaCbStride();
    defer {
        core.setRdmaSync(prev_sync);
        core.setRdmaCbStride(prev_stride);
        core.sync() catch {};
    }

    const dev = try metal.device();
    const gbuf = try dev.alloc(64);
    defer gbuf.release();
    @memset(gbuf.bytes(), 0);
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    @memset(rbuf.bytes(), 0);
    const gpu_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));

    const Ctx = struct {
        rdma_ptr: *std.atomic.Value(u32),
        wait_calls: usize = 0,
        called_with_open_pass: bool = false,
        fn waitFn(ptr: *anyopaque, seq: u64) err_name.Result(void) {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            c.wait_calls += 1;
            const st = core.test_hooks.getState() catch |e| return .fail(e);
            if (st.sched.pass != null) {
                c.called_with_open_pass = true;
                return .fail(error.MetalCommand);
            }
            c.rdma_ptr.store(@truncate(seq), .release);
            return .of({});
        }
    };
    var ctx: Ctx = .{ .rdma_ptr = rdma_ptr };
    core.setRdmaSync(.{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu_ptr,
        .rdma_done_ptr = rdma_ptr,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("fence_update"),
        .wait_fn = Ctx.waitFn,
        .ctx = &ctx,
    });
    core.setRdmaCbStride(4);

    const page: usize = @max(std.heap.pageSize(), std.heap.page_size_max);
    const mapped = try std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(mapped);
    @memset(mapped, 0);

    const Rel = struct {
        released: bool = false,
        fn cb(p: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(p.?));
            self.released = true;
        }
    };
    var rel: Rel = .{};
    defer if (!rel.released) {
        core.setRdmaSync(null);
        core.sync() catch {};
    };

    const src = try core.wrapMapped(mapped.ptr, .float32, &.{4}, &rel, Rel.cb);
    var src_released = false;
    defer if (!src_released) core.release(src);
    const dst = try core.freshHost(.float32, &.{4});
    defer core.release(dst);

    const s = try core.test_hooks.getState();
    try t.expect(src.store.seq.le(s.sched.done));

    // submitForRdma leaves the fence_update uncommitted in s.sched.pass (rdma_cb_stride == 4 > 1)
    // and marks src.store.rdma.read_seq = 1 while src.store.seq <= s.sched.done.
    try core.submitForRdma(src, dst, 1);
    try t.expect(s.sched.pass != null);
    try t.expectEqual(@as(u32, 1), s.sched.rdma.pass_rdma_ops);
    try t.expect(src.store.seq.le(s.sched.done));

    // Releasing src queues it in s.mapped.retired because pending RDMA 1 > doneCached (0).
    core.release(src);
    src_released = true;
    try t.expect(!rel.released);
    try t.expectEqual(@as(usize, 1), s.mapped.retired.items.len);

    // A partial waitFor(upto < s.sched.seq) calls drainRetired while s.sched.pass is still open.
    // drainRetired MUST keep src deferred without invoking wait_fn or freeing the alias prematurely.
    try s.sched.waitFor(s.sched.done, core.test_hooks.makeExecEnv(s));
    try t.expectEqual(@as(usize, 0), ctx.wait_calls);
    try t.expect(!ctx.called_with_open_pass);
    try t.expect(!rel.released);
    try t.expectEqual(@as(usize, 1), s.mapped.retired.items.len);
    try t.expect(s.sched.pass != null);

    // syncState commits s.sched.pass, waits for rdma_seq_submitted (updating rdma_done_ptr), and drains retired cleanly.
    try core.sync();
    try t.expect(!ctx.called_with_open_pass);
    try t.expectEqual(@as(usize, 1), ctx.wait_calls);
    try t.expect(rel.released);
    try t.expectEqual(@as(usize, 0), s.mapped.retired.items.len);
}

test "GuardCheck.handOut commits open RDMA pass before wait_fn under rdma_cb_stride > 1" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    const stock = @import("stock.zig");
    try core.sync();
    core.trim();

    const prev_sync = core.test_hooks.rdmaSyncPtr().*;
    const prev_stride = core.rdmaCbStride();
    const prev_guard = core.arena_check.byte;
    defer {
        core.arena_check.byte = prev_guard;
        core.setRdmaSync(prev_sync);
        core.setRdmaCbStride(prev_stride);
        core.sync() catch {};
    }

    const dev = try metal.device();
    const gbuf = try dev.alloc(64);
    defer gbuf.release();
    @memset(gbuf.bytes(), 0);
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    @memset(rbuf.bytes(), 0);
    const gpu_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));

    const Ctx = struct {
        rdma_ptr: *std.atomic.Value(u32),
        wait_calls: usize = 0,
        pass_closed_when_waited: bool = false,
        fn waitFn(ptr: *anyopaque, seq: u64) err_name.Result(void) {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            c.wait_calls += 1;
            const st = core.test_hooks.getState() catch |e| return .fail(e);
            c.pass_closed_when_waited = st.sched.pass == null and st.sched.rdma.pass_rdma_ops == 0;
            c.rdma_ptr.store(@truncate(seq), .release);
            return .of({});
        }
    };
    var ctx: Ctx = .{ .rdma_ptr = rdma_ptr };
    core.setRdmaSync(.{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu_ptr,
        .rdma_done_ptr = rdma_ptr,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("fence_update"),
        .wait_fn = Ctx.waitFn,
        .ctx = &ctx,
    });
    core.setRdmaCbStride(4);

    const na = try core.narrowArenaCreate(.{ .g = 64 << 10, .h = 16 << 10, .guard = 256 });
    defer core.narrowArenaDestroy(na) catch {};
    core.arena_check.byte = 0xFF;

    try core.beginNarrowOn(na);
    var narrow_open = true;
    defer if (narrow_open) core.abortNarrow();

    {
        const a = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{4});
        defer core.release(a);
        const xc = try ops.binary(.add, a, a);
        defer core.release(xc);
        const y = try core.freshHost(.float32, &.{4});
        defer core.release(y);

        try core.submitForRdma(xc, y, 1);
        const s = try core.test_hooks.getState();
        try t.expect(s.sched.pass != null);
        try t.expectEqual(@as(u32, 1), s.sched.rdma.pass_rdma_ops);

        // Allocating a fresh scratch tensor invokes GuardCheck.handOut with ran == true and pending_rdma == 1.
        // It MUST commit s.sched.pass before calling rs.wait_fn so the RDMA worker is not deadlocked.
        const next_scratch = try core.fresh(.float32, &.{4});
        defer core.release(next_scratch);
        try t.expect(ctx.wait_calls >= 1);
        try t.expect(ctx.pass_closed_when_waited);
    }

    try core.endNarrow();
    narrow_open = false;
}

test "discardOpenPass advances RDMA fences and restores gpu_waited_rdma after flushPassForRdma under rdma_cb_stride > 1" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    const stock = @import("stock.zig");
    try core.sync();
    core.trim();

    const prev_sync = core.test_hooks.rdmaSyncPtr().*;
    const prev_stride = core.rdmaCbStride();
    defer {
        core.setRdmaSync(prev_sync);
        core.setRdmaCbStride(prev_stride);
        core.sync() catch {};
    }

    const dev = try metal.device();
    const gbuf = try dev.alloc(64);
    defer gbuf.release();
    @memset(gbuf.bytes(), 0);
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    @memset(rbuf.bytes(), 0);
    const gpu_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));
    defer rdma_ptr.store(10, .release);
    var epoch_base = std.atomic.Value(u64).init(100);

    const Ctx = struct {
        fn waitFn(_: *anyopaque, _: u64) err_name.Result(void) {
            return .of({});
        }
    };
    var ctx: Ctx = .{};
    core.setRdmaSync(.{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu_ptr,
        .rdma_done_ptr = rdma_ptr,
        .fence_epoch_base = &epoch_base,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("fence_update"),
        .wait_fn = Ctx.waitFn,
        .ctx = &ctx,
    });
    core.setRdmaCbStride(4);

    const s = try core.test_hooks.getState();
    const a = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{4});
    defer core.release(a);
    const y1 = try core.freshHost(.float32, &.{4});
    defer core.release(y1);
    const y2 = try core.freshHost(.float32, &.{4});
    defer core.release(y2);

    // Submit an earlier flying pass so discardOpenPass must wait for self.flying before updating gpu_done_ptr.
    const p0 = try ops.binary(.add, a, a);
    defer core.release(p0);
    try core.submit();
    try t.expectEqual(@as(usize, 1), s.sched.flying.items.len);

    // Simulate a prior RDMA op (seq 101, token 1) that wrote y1 while gpu_waited_rdma is still 100.
    y1.store.rdma.update().write_seq = RdmaSeq.from(101);
    s.sched.rdma.gpu_waited_rdma = RdmaSeq.from(100);

    // Open a new pass reading y1 (arms pass_wait_rdma = 101), then flushPassForRdma for seq 102 (token 2):
    // flushWait bumps gpu_waited_rdma to 101 and clears pass_wait_rdma = 0; fence_update(2) stays uncommitted.
    const p1 = try ops.binary(.add, y1, a);
    defer core.release(p1);
    try t.expectEqual(RdmaSeq.from(100), s.sched.rdma.pass_start_gpu_waited_rdma);
    try core.submitForRdma(p1, y2, 102);
    try t.expect(s.sched.pass != null);
    try t.expectEqual(@as(u32, 1), s.sched.rdma.pass_rdma_ops);
    try t.expectEqual(RdmaSeq.from(101), s.sched.rdma.gpu_waited_rdma);
    try t.expectEqual(RdmaSeq.none, s.sched.rdma.pass_wait_rdma);
    try t.expectEqual(@as(u32, 0), gpu_ptr.load(.acquire));
    try t.expectEqual(@as(u32, 0), rdma_ptr.load(.acquire));

    // Bind a filling mapped slab and trigger ReadsFillingSlab -> discardOpenPass.
    const page: usize = @max(std.heap.pageSize(), std.heap.page_size_max);
    const mapped = try std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(mapped);
    @memset(mapped, 0);
    const Rel = struct {
        fn cb(_: ?*anyopaque) callconv(.c) void {}
    };
    var rel: Rel = .{};
    const mt = try core.wrapMappedFillable(mapped.ptr, .float32, &.{4}, &rel, Rel.cb);
    defer core.release(mt);

    const p2 = try ops.binary(.add, mt, a);
    defer core.release(p2);
    fill_marks.add(@intFromPtr(mapped.ptr), page);
    defer fill_marks.remove(@intFromPtr(mapped.ptr));
    try expectError(error.ReadsFillingSlab, core.submit());

    // discardOpenPass MUST:
    //  1) wait for flying passes to finish before signaling gpu_done_ptr;
    //  2) advance ONLY gpu_done_ptr to fenceToken(102) == 2 (leaving rdma_done_ptr == 0 on healthy discard);
    //  3) restore gpu_waited_rdma to pass_start_gpu_waited_rdma (100) AND preserve the consumed
    //     one-shot wait in pass_wait_rdma (101).
    try t.expect(s.sched.pass == null);
    try t.expectEqual(@as(u32, 0), s.sched.rdma.pass_rdma_ops);
    try t.expect(s.sched.flying.items[0].cmd.ended());
    try t.expectEqual(@as(u32, 2), gpu_ptr.load(.acquire));
    try t.expectEqual(@as(u32, 0), rdma_ptr.load(.acquire));
    try t.expectEqual(RdmaSeq.from(100), s.sched.rdma.gpu_waited_rdma);
    try t.expectEqual(RdmaSeq.from(101), s.sched.rdma.pass_wait_rdma);

    // An unrelated next pass (not re-binding y1) MUST still emit Metal fence_wait(rdma_done_buf, 1)
    // from the preserved pass_wait_rdma and genuinely block on GPU until rdma_ptr reaches 1.
    const p3 = try ops.binary(.add, a, a);
    defer core.release(p3);
    try core.submit();
    try t.expectEqual(RdmaSeq.from(101), s.sched.rdma.gpu_waited_rdma);
    const p3_cmd = s.sched.flying.items[s.sched.flying.items.len - 1].cmd;
    const nap: std.c.timespec = .{ .sec = 0, .nsec = 2 * std.time.ns_per_ms };
    _ = std.c.nanosleep(&nap, null);
    try t.expect(!p3_cmd.ended());
    rdma_ptr.store(1, .release);
    const p3_bytes = try core.hostRead(p3);
    try t.expectEqualSlices(f32, &[_]f32{ 2, 4, 6, 8 }, @as(*const [4]f32, @ptrCast(@alignCast(p3_bytes.ptr))));
    try core.sync();
}

test "Pool.trimTo waits on minimum in-flight RDMA op for free buffers instead of failing with PoolOverBudget" {
    const t = std.testing;
    try mlx.requireGpu();
    const stock = @import("stock.zig");
    try core.sync();
    core.trim();

    const s = try core.test_hooks.getState();
    const prev_sync = core.test_hooks.rdmaSyncPtr().*;
    const prev_stride = core.rdmaCbStride();
    const prev_free_cap = core.free_cap;
    const prev_limit = s.pool.pool_limit;
    defer {
        s.pool.pool_limit = prev_limit;
        core.free_cap = prev_free_cap;
        core.setRdmaSync(prev_sync);
        core.setRdmaCbStride(prev_stride);
        core.sync() catch {};
    }

    const dev = try metal.device();
    const gbuf = try dev.alloc(64);
    defer gbuf.release();
    @memset(gbuf.bytes(), 0);
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    @memset(rbuf.bytes(), 0);
    const gpu_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));

    const Ctx = struct {
        rdma_ptr: *std.atomic.Value(u32),
        last_wait_seq: u64 = 0,
        wait_calls: usize = 0,
        pass_closed_when_waited: bool = true,
        fn waitFn(ptr: *anyopaque, seq: u64) err_name.Result(void) {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            c.wait_calls += 1;
            c.last_wait_seq = seq;
            const st = core.test_hooks.getState() catch |e| return .fail(e);
            c.pass_closed_when_waited = st.sched.pass == null and st.sched.rdma.pass_rdma_ops == 0;
            const cur = c.rdma_ptr.load(.acquire);
            const next: u32 = @truncate(seq);
            if (next > cur) c.rdma_ptr.store(next, .release);
            return .of({});
        }
    };
    var ctx: Ctx = .{ .rdma_ptr = rdma_ptr };
    core.setRdmaSync(.{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu_ptr,
        .rdma_done_ptr = rdma_ptr,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("fence_update"),
        .wait_fn = Ctx.waitFn,
        .ctx = &ctx,
    });
    core.free_cap = null;
    core.setRdmaCbStride(4);

    const base_pool_bytes = s.stats.pool_bytes;
    const len: usize = 1 << 20;
    const elems: c_int = @intCast(len / @sizeOf(f32));
    const class = pool_class.classOf(len);
    const class_bytes = pool_class.classBytes(class);

    // Allocate two 1 MiB pool buffers and submit RDMA ops 1 and 2, then release both to `free[class]`.
    // Ensure their GPU passes are already complete (store.seq <= s.sched.done) while RDMA doneCached is still 0.
    const dst = try core.freshHost(.float32, &.{4});
    defer core.release(dst);
    const b1 = try core.fresh(.float32, &.{elems});
    const b2 = try core.fresh(.float32, &.{elems});
    const b1_store = b1.store;
    const b2_store = b2.store;
    try core.submitForRdma(b1, dst, 1);
    try core.submitForRdma(b2, dst, 2);
    // Keep an uncommitted open pass with pass_rdma_ops == 2, then also verify both stores' GPU seq <= done.
    try t.expect(s.sched.pass != null);
    try t.expectEqual(@as(u32, 2), s.sched.rdma.pass_rdma_ops);
    core.release(b1);
    core.release(b2);
    try t.expectEqual(@as(u32, 0), rdma_ptr.load(.acquire));

    // Set pool_limit to hold dst + 2 * class_bytes so allocating one more 1 MiB buffer (in a different class
    // or forcing eviction via trimTo) requires reclaiming at least 1 * class_bytes from `free[class]`.
    const bytes_with_two = s.stats.pool_bytes;
    try t.expect(bytes_with_two >= base_pool_bytes + 2 * class_bytes);
    s.pool.pool_limit = bytes_with_two;

    // Mid-bind sub-test: while `s.sched.pass` holds uncommitted RDMA fence signals AND a dispatch is
    // partially bound (`next_in != 0`), trimTo MUST bail out (`false`) without committing or calling wait_fn.
    {
        try s.sched.next_in.put(gpa, dst.store, {});
        defer _ = s.sched.next_in.remove(dst.store);
        const mid_bind = try s.pool.trimTo(bytes_with_two - class_bytes, &s.sched, core.test_hooks.makeExecEnv(s), core.test_hooks.peaksPtr());
        try t.expect(!mid_bind);
        try t.expectEqual(@as(usize, 0), ctx.wait_calls);
        try t.expect(s.sched.pass != null);
        try t.expectEqual(@as(u32, 2), s.sched.rdma.pass_rdma_ops);
    }

    // Allocate a buffer of class + 1 (2 MiB) or cap pool_limit so trimming to `bytes_with_two - class_bytes`
    // MUST reclaim exactly 1 MiB: trimTo commits the open pass, waits ONLY for minimum rseq = 1 (not 2!),
    // evicts b1_store, and keeps b2_store in `free[class]`.
    const trimmed = try s.pool.trimTo(bytes_with_two - class_bytes, &s.sched, core.test_hooks.makeExecEnv(s), core.test_hooks.peaksPtr());
    try t.expect(trimmed);
    try t.expectEqual(@as(usize, 1), ctx.wait_calls);
    try t.expectEqual(@as(u64, 1), ctx.last_wait_seq);
    try t.expect(ctx.pass_closed_when_waited);
    try t.expectEqual(@as(?usize, null), std.mem.indexOfScalar(*core.Store, s.pool.free[class].items, b1_store));
    try t.expect(std.mem.indexOfScalar(*core.Store, s.pool.free[class].items, b2_store) != null);

    // Now test the exact `store.seq <= sched.done` + `sched.pass == null` allocation path through `core.fresh`:
    // With pool_limit = s.stats.pool_bytes (still holding b2_store with rseq = 2 > doneCached = 1),
    // allocating a 2 MiB buffer via `core.fresh` must NOT fail with PoolOverBudget: it waits for rseq = 2 and succeeds!
    const big_len: usize = 2 << 20;
    const big_elems: c_int = @intCast(big_len / @sizeOf(f32));
    const big_class_bytes = pool_class.classBytes(pool_class.classOf(big_len));
    s.pool.pool_limit = (s.stats.pool_bytes - class_bytes) + big_class_bytes;
    try t.expect(s.sched.pass == null);
    try t.expect(b2_store.seq.le(s.sched.done));

    const big = try core.fresh(.float32, &.{big_elems});
    defer core.release(big);
    try t.expectEqual(@as(usize, 2), ctx.wait_calls);
    try t.expectEqual(@as(u64, 2), ctx.last_wait_seq);
    try t.expectEqual(@as(?usize, null), std.mem.indexOfScalar(*core.Store, s.pool.free[class].items, b2_store));
}

test "Pool.poisonHandOut commits open RDMA pass before wait_fn under rdma_cb_stride > 1" {
    const t = std.testing;
    try mlx.requireGpu();
    const stock = @import("stock.zig");
    try core.sync();
    core.trim();

    const prev_sync = core.test_hooks.rdmaSyncPtr().*;
    const prev_stride = core.rdmaCbStride();
    defer {
        core.setRdmaSync(prev_sync);
        core.setRdmaCbStride(prev_stride);
        core.sync() catch {};
    }

    const dev = try metal.device();
    const gbuf = try dev.alloc(64);
    defer gbuf.release();
    @memset(gbuf.bytes(), 0);
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    @memset(rbuf.bytes(), 0);
    const gpu_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));

    const Ctx = struct {
        rdma_ptr: *std.atomic.Value(u32),
        wait_calls: usize = 0,
        pass_closed_when_waited: bool = false,
        fn waitFn(ptr: *anyopaque, seq: u64) err_name.Result(void) {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            c.wait_calls += 1;
            const st = core.test_hooks.getState() catch |e| return .fail(e);
            c.pass_closed_when_waited = st.sched.pass == null and st.sched.rdma.pass_rdma_ops == 0;
            c.rdma_ptr.store(@truncate(seq), .release);
            return .of({});
        }
    };
    var ctx: Ctx = .{ .rdma_ptr = rdma_ptr };
    core.setRdmaSync(.{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu_ptr,
        .rdma_done_ptr = rdma_ptr,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("fence_update"),
        .wait_fn = Ctx.waitFn,
        .ctx = &ctx,
    });
    core.setRdmaCbStride(4);

    const src = try core.fresh(.float32, &.{4});
    defer core.release(src);
    const dst = try core.freshHost(.float32, &.{4});
    defer core.release(dst);
    try core.sync();

    const s = try core.test_hooks.getState();
    try t.expect(src.store.seq.le(s.sched.done));

    // Leave fence_update(1) uncommitted in s.sched.pass while src.store.seq <= s.sched.done.
    try core.submitForRdma(src, dst, 1);
    try t.expect(s.sched.pass != null);
    try t.expectEqual(@as(u32, 1), s.sched.rdma.pass_rdma_ops);
    try t.expect(src.store.seq.le(s.sched.done));

    var skipped: u64 = 0;
    const class_bytes = pool_class.classBytes(pool_class.classOf(src.store.len));
    try @import("pool.zig").Pool.poisonHandOut(0x5a, &skipped, &s.sched, core.test_hooks.makeExecEnv(s), src.store, class_bytes);
    try t.expectEqual(@as(usize, 1), ctx.wait_calls);
    try t.expect(ctx.pass_closed_when_waited);
    try t.expectEqual(@as(u64, 0), skipped);
    try t.expect(std.mem.allEqual(u8, src.store.ptr[0..class_bytes], 0x5a));
}

test "RDMA coherent staging ring copies aligned and odd-tail GPU writes and fences slot reuse" {
    const t = std.testing;
    try mlx.requireGpu();
    const stock = @import("stock.zig");
    const ops = @import("ops.zig");
    try core.sync();
    const dev = try metal.device();
    const prev_stride = core.rdmaCbStride();
    defer core.setRdmaCbStride(prev_stride);

    const slots: u32 = 2;
    const slot_bytes: usize = 32 * 1024;
    const gbuf = try dev.alloc(64);
    // LIFO: runs after the buffers below are released.
    defer metal.commitResident();
    defer gbuf.release();
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    const sbuf = try dev.alloc(slots * slot_bytes);
    defer sbuf.release();
    @memset(gbuf.bytes(), 0);
    @memset(rbuf.bytes(), 0);
    @memset(sbuf.bytes(), 0xEE);

    const gpu_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));
    var done_seq: std.atomic.Value(u64) = .init(0);
    const Ctx = struct {
        rdma_ptr: *std.atomic.Value(u32),
        done_seq: *std.atomic.Value(u64),
        fn waitFn(ptr: *anyopaque, seq: u64) err_name.Result(void) {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            c.rdma_ptr.store(@truncate(seq), .release);
            c.done_seq.store(seq, .release);
            return .of({});
        }
    };
    var ctx: Ctx = .{ .rdma_ptr = rdma_ptr, .done_seq = &done_seq };
    const rs: core.RdmaSync = .{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu_ptr,
        .rdma_done_ptr = rdma_ptr,
        .rdma_done_seq = &done_seq,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("sushi_rdma_fence_update"),
        .stage_copy = try stock.kernel("sushi_rdma_stage_copy"),
        .stage_buf = sbuf,
        .stage_ptr = sbuf.bytes().ptr,
        .stage_slots = slots,
        .stage_slot_bytes = slot_bytes,
        .wait_fn = Ctx.waitFn,
        .ctx = &ctx,
    };
    core.setRdmaCbStride(1);
    core.setRdmaSync(rs);
    defer {
        core.sync() catch {};
        core.setRdmaSync(null);
    }
    // Runs first: releases any GPU `fence_wait` spin so `sync` can retire the passes before the buffers are freed.
    defer {
        rdma_ptr.store(10, .release);
        done_seq.store(10, .release);
    }

    // 1. Aligned 30,720-byte tensor (matching DS-V4.1 3-row bf16 hidden state) staged into slot 1.
    const n_u32: usize = 30720 / 4;
    const host_in = try t.allocator.alloc(u32, n_u32);
    defer t.allocator.free(host_in);
    for (host_in, 0..) |*v, i| v.* = @intCast(0x1000_0000 + i);
    const a1 = try core.fromHost(std.mem.sliceAsBytes(host_in), .uint32, &.{@intCast(n_u32)});
    defer core.release(a1);
    const x1 = try ops.binary(.add, a1, a1);
    defer core.release(x1);
    const y1 = try core.freshHost(.uint32, &.{@intCast(n_u32)});
    defer core.release(y1);

    try core.submitForRdma(x1, y1, 1);
    while (gpu_ptr.load(.acquire) < 1) std.atomic.spinLoopHint();

    const p1 = core.rdmaStagePtr(x1, 1).?;
    const got1 = @as([*]const u32, @ptrCast(@alignCast(p1)))[0..n_u32];
    for (got1, 0..) |v, i| {
        const want: u32 = @intCast((0x1000_0000 + i) * 2);
        try t.expectEqual(want, v);
    }

    // 2. Odd non-multiple-of-4 byte length (31 u8 bytes) staged into slot 0 without touching byte 31.
    var odd_in: [31]u8 = undefined;
    for (&odd_in, 0..) |*b, i| b.* = @intCast(i + 1);
    const a2 = try core.fromHost(&odd_in, .uint8, &.{31});
    defer core.release(a2);
    const x2 = try ops.binary(.add, a2, a2);
    defer core.release(x2);
    const y2 = try core.freshHost(.uint8, &.{31});
    defer core.release(y2);

    try core.submitForRdma(x2, y2, 2);
    while (gpu_ptr.load(.acquire) < 2) std.atomic.spinLoopHint();
    const p2 = core.rdmaStagePtr(x2, 2).?;
    for (0..31) |i| try t.expectEqual(@as(u8, @intCast((i + 1) * 2)), p2[i]);
    try t.expectEqual(@as(u8, 0xEE), p2[31]);

    // 3. Slot wrap-around (seq 3 reuses slot 1 from seq 1): GPU must block in fence_wait(1)
    //    so slot 1 keeps seq 1's payload until RDMA signals rdma_done_buf = 1.
    const a3 = try core.fromHost(std.mem.sliceAsBytes(&[_]u32{ 7, 8, 9, 10 }), .uint32, &.{4});
    defer core.release(a3);
    const x3 = try ops.binary(.add, a3, a3);
    defer core.release(x3);
    const y3 = try core.freshHost(.uint32, &.{4});
    defer core.release(y3);

    try core.submitForRdma(x3, y3, 3);
    const s = try core.test_hooks.getState();
    try t.expectEqual(RdmaSeq.from(1), s.sched.rdma.gpu_waited_rdma);
    // Slot 1 still holds seq 1's data while rdma_done_buf == 0.
    try t.expectEqual(@as(u32, 0x2000_0000), got1[0]);
    try t.expectEqual(@as(u32, 2), gpu_ptr.load(.acquire));

    // Advance RDMA completion past seq 1..3 so seq 3 proceeds and writes [14, 16, 18, 20] to slot 1.
    rdma_ptr.store(3, .release);
    done_seq.store(3, .release);
    while (gpu_ptr.load(.acquire) < 3) std.atomic.spinLoopHint();
    const p3 = core.rdmaStagePtr(x3, 3).?;
    const got3 = @as([*]const u32, @ptrCast(@alignCast(p3)))[0..4];
    try t.expectEqualSlices(u32, &[_]u32{ 14, 16, 18, 20 }, got3);
}

test "RDMA staged submit of a chained collective source fences the prior RDMA write and tracks the GPU read" {
    const t = std.testing;
    try mlx.requireGpu();
    const stock = @import("stock.zig");
    const ops = @import("ops.zig");
    try core.sync();
    const dev = try metal.device();
    const prev_stride = core.rdmaCbStride();
    defer core.setRdmaCbStride(prev_stride);

    const slots: u32 = 2;
    const slot_bytes: usize = 4 * 1024;
    const gbuf = try dev.alloc(64);
    // LIFO: runs after the buffers below are released.
    defer metal.commitResident();
    defer gbuf.release();
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    const sbuf = try dev.alloc(slots * slot_bytes);
    defer sbuf.release();
    @memset(gbuf.bytes(), 0);
    @memset(rbuf.bytes(), 0);
    @memset(sbuf.bytes(), 0xEE);

    const gpu_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));
    var done_seq: std.atomic.Value(u64) = .init(0);
    const Ctx = struct {
        rdma_ptr: *std.atomic.Value(u32),
        done_seq: *std.atomic.Value(u64),
        fn waitFn(ptr: *anyopaque, seq: u64) err_name.Result(void) {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            c.rdma_ptr.store(@truncate(seq), .release);
            c.done_seq.store(seq, .release);
            return .of({});
        }
    };
    var ctx: Ctx = .{ .rdma_ptr = rdma_ptr, .done_seq = &done_seq };
    core.setRdmaCbStride(1);
    core.setRdmaSync(.{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu_ptr,
        .rdma_done_ptr = rdma_ptr,
        .rdma_done_seq = &done_seq,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("sushi_rdma_fence_update"),
        .stage_copy = try stock.kernel("sushi_rdma_stage_copy"),
        .stage_buf = sbuf,
        .stage_ptr = sbuf.bytes().ptr,
        .stage_slots = slots,
        .stage_slot_bytes = slot_bytes,
        .wait_fn = Ctx.waitFn,
        .ctx = &ctx,
    });
    defer {
        core.sync() catch {};
        core.setRdmaSync(null);
    }
    // Runs first: releases any GPU `fence_wait` spin so `sync` can retire the passes before the buffers are freed.
    defer {
        rdma_ptr.store(10, .release);
        done_seq.store(10, .release);
    }

    const n: usize = 64;
    const host_in: [64]u32 = @splat(1);
    const a = try core.fromHost(std.mem.sliceAsBytes(&host_in), .uint32, &.{@intCast(n)});
    defer core.release(a);
    const x = try ops.binary(.add, a, a);
    defer core.release(x);
    // `y` is the RDMA destination of job 1 and the source of job 2, with no GPU op in between (`y = sum(x); z = gather(y)`).
    const y = try core.freshHost(.uint32, &.{@intCast(n)});
    defer core.release(y);
    const z = try core.freshHost(.uint32, &.{@intCast(n)});
    defer core.release(z);

    try core.submitForRdma(x, y, 1);
    while (gpu_ptr.load(.acquire) < 1) std.atomic.spinLoopHint();
    const s = try core.test_hooks.getState();
    try t.expectEqual(RdmaSeq.from(1), y.store.rdma.get().write_seq);
    try t.expectEqual(RdmaSeq.none, s.sched.rdma.gpu_waited_rdma);

    // Job 2 stages `y` on the GPU: the pass must `fence_wait` for job 1's RDMA write before `stage_copy` reads it.
    try core.submitForRdma(y, z, 2);
    try t.expectEqual(RdmaSeq.from(1), s.sched.rdma.gpu_waited_rdma);
    // The staged GPU read is tracked as a bind of the pass it ran in, like any dispatch operand.
    try t.expectEqual(s.sched.seq.prev(), y.store.seq);
    try t.expectEqual(s.sched.seq.prev(), y.store.bind_seq);

    // RDMA job 1 has not finished: the GPU spins in `fence_wait(1)` and has not staged or signaled job 2.
    const nap: std.c.timespec = .{ .sec = 0, .nsec = 50 * std.time.ns_per_ms };
    _ = std.c.nanosleep(&nap, null);
    try t.expectEqual(@as(u32, 1), gpu_ptr.load(.acquire));

    // The RDMA worker writes `y`, then completes job 1: job 2 must stage these bytes, not the stale zeros.
    const y_bytes = y.store.ptr[0 .. n * 4];
    for (y_bytes, 0..) |*b, i| b.* = @intCast(0x40 + (i & 0x3f));
    rdma_ptr.store(1, .release);
    done_seq.store(1, .release);
    while (gpu_ptr.load(.acquire) < 2) std.atomic.spinLoopHint();

    const p2 = core.rdmaStagePtr(y, 2).?;
    for (0..n * 4) |i| try t.expectEqual(@as(u8, @intCast(0x40 + (i & 0x3f))), p2[i]);
}

test "core: Store.fillable gates pass_mapped tracking on static weights vs PageSlab mappings and refuseFillingReads" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    const expert_io = @import("../expert_io.zig");
    try core.sync();

    const page: usize = std.heap.pageSize();
    const static_map = try std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(static_map);
    @memset(static_map, 0);

    const fillable_map = try std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(fillable_map);
    @memset(fillable_map, 0);

    const Noop = struct {
        fn cb(_: ?*anyopaque) callconv(.c) void {}
    };

    const s = try core.test_hooks.getState();

    // 1. Static weight (`wrapMapped`): `fillable == false`, binding it must NOT populate `pass_mapped`.
    const static_t = try core.wrapMapped(static_map.ptr, .float32, &.{16}, null, Noop.cb);
    defer core.release(static_t);
    try t.expect(!static_t.store.fillable);
    const out_static = try ops.unary(.negative, static_t);
    defer core.release(out_static);
    try t.expectEqual(@as(usize, 0), s.sched.pass_mapped.items.len);
    try core.sync();

    // 2. Fillable mapping (`wrapMappedFillable`): `fillable == true`, populates `pass_mapped` and trips `ReadsFillingSlab`.
    const fill_t = try core.wrapMappedFillable(fillable_map.ptr, .float32, &.{16}, null, Noop.cb);
    defer core.release(fill_t);
    try t.expect(fill_t.store.fillable);
    const out_fill = try ops.unary(.negative, fill_t);
    defer core.release(out_fill);
    try t.expectEqual(@as(usize, 1), s.sched.pass_mapped.items.len);
    fill_marks.add(@intFromPtr(fillable_map.ptr), page);
    defer fill_marks.remove(@intFromPtr(fillable_map.ptr));
    try expectError(error.ReadsFillingSlab, core.submit());
    try core.sync();

    // 3. Real `expert_io.importSlab` on Cooler sets `Store.fillable = true`.
    const slab = try expert_io.PageSlab.create(t.allocator, page);
    defer slab.destroy();
    var payload: expert_io.ImportPayload = .{};
    const imported = try expert_io.importSlab(slab, &.{16}, .float32, &payload, .{ .engine = true });
    defer {
        _ = mlx.mlx_array_free(imported.array);
        core.sync() catch {};
    }
    const slab_t = core.of(imported.array);
    try t.expect(slab_t.store.fillable);
    const out_slab = try ops.unary(.negative, slab_t);
    defer core.release(out_slab);
    try t.expectEqual(@as(usize, 1), s.sched.pass_mapped.items.len);
    fill_marks.add(@intFromPtr(slab.bytes.ptr), slab.bytes.len);
    defer fill_marks.remove(@intFromPtr(slab.bytes.ptr));
    try expectError(error.ReadsFillingSlab, core.submit());
    try core.sync();
}

test "core: Tensor.row_contiguous cached flag matches computeRowContiguous across views, transposes, slices, broadcasts, and adopt" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    try core.sync();

    var data: [24]f32 = undefined;
    for (&data, 0..) |*v, i| v.* = @floatFromInt(i);
    const base = try core.fromHost(std.mem.sliceAsBytes(&data), .float32, &.{ 2, 3, 4 });
    defer core.release(base);
    try t.expect(base.row_contiguous);
    try t.expectEqual(base.computeRowContiguous(), base.rowContiguous());

    // Transpose swaps non-singleton axes -> non-contiguous.
    const tr = try ops.transpose(base, &.{ 0, 2, 1 });
    defer core.release(tr);
    try t.expect(!tr.row_contiguous);
    try t.expectEqual(tr.computeRowContiguous(), tr.rowContiguous());

    // Double transpose restores row-contiguous layout.
    const tr2 = try ops.transpose(tr, &.{ 0, 2, 1 });
    defer core.release(tr2);
    try t.expect(tr2.row_contiguous);
    try t.expectEqual(tr2.computeRowContiguous(), tr2.rowContiguous());

    // Stepped slice is non-contiguous; contiguous prefix slice along axis 0 stays contiguous.
    const step_sl = try ops.slice(base, &.{ 0, 0, 0 }, &.{ 2, 3, 4 }, &.{ 1, 1, 2 });
    defer core.release(step_sl);
    try t.expect(!step_sl.row_contiguous);
    try t.expectEqual(step_sl.computeRowContiguous(), step_sl.rowContiguous());

    const row_sl = try ops.slice(base, &.{ 1, 0, 0 }, &.{ 2, 3, 4 }, &.{ 1, 1, 1 });
    defer core.release(row_sl);
    try t.expect(row_sl.row_contiguous);
    try t.expectEqual(row_sl.computeRowContiguous(), row_sl.rowContiguous());

    // Squeeze / expandDims preserve contiguity accurately on both contiguous and non-contiguous inputs.
    const sq = try ops.squeeze(row_sl, &.{0});
    defer core.release(sq);
    try t.expect(sq.row_contiguous);
    try t.expectEqual(sq.computeRowContiguous(), sq.rowContiguous());

    const ex_nc = try ops.expandDims(tr, 1);
    defer core.release(ex_nc);
    try t.expect(!ex_nc.row_contiguous);
    try t.expectEqual(ex_nc.computeRowContiguous(), ex_nc.rowContiguous());

    // Broadcast to >1 along a stride-0 axis -> non-contiguous.
    const one_row = try ops.slice(base, &.{ 0, 0, 0 }, &.{ 1, 1, 4 }, &.{ 1, 1, 1 });
    defer core.release(one_row);
    try t.expect(one_row.row_contiguous);
    const bc = try ops.broadcastTo(one_row, &.{ 2, 3, 4 });
    defer core.release(bc);
    try t.expect(!bc.row_contiguous);
    try t.expectEqual(bc.computeRowContiguous(), bc.rowContiguous());

    // Reshape of non-contiguous view (viewStrides path and copy path) + reinterpret + astype.
    const rsh_tr = try ops.reshape(tr, &.{ 2, 4, 3, 1 });
    defer core.release(rsh_tr);
    try t.expectEqual(rsh_tr.computeRowContiguous(), rsh_tr.rowContiguous());

    const rsh_flat = try ops.reshape(tr, &.{24});
    defer core.release(rsh_flat);
    try t.expect(rsh_flat.row_contiguous);
    try t.expectEqual(rsh_flat.computeRowContiguous(), rsh_flat.rowContiguous());

    const ri = try ops.reinterpret(tr, .uint32);
    defer core.release(ri);
    try t.expect(ri.row_contiguous);
    try t.expectEqual(ri.computeRowContiguous(), ri.rowContiguous());

    const as_view = try ops.astype(tr, .float32);
    defer core.release(as_view);
    try t.expect(!as_view.row_contiguous);
    try t.expectEqual(as_view.computeRowContiguous(), as_view.rowContiguous());

    // `adopt` transfers `row_contiguous` from donor to receiver.
    const holder = try ops.transpose(base, &.{ 0, 2, 1 });
    defer core.release(holder);
    try t.expect(!holder.row_contiguous);
    const donor = try ops.contiguousCopy(holder);
    try t.expect(donor.row_contiguous);
    core.adopt(holder, donor);
    try t.expect(holder.row_contiguous);
    try t.expectEqual(holder.computeRowContiguous(), holder.rowContiguous());
}

test "SideCache.put refuses arena-active modes so D97 arena stores never escape into process caches" {
    const t = std.testing;
    const exl3 = @import("sushi_trellis");
    var cache: exl3.side_cache.SideCache(u32, 2) = .{};
    defer cache.deinit();

    const prev = plan.current().*;
    defer plan.current().* = prev;

    try t.expect(!core.planActive());
    try t.expect(!core.arenaActive());

    for ([_]plan.Mode{ .dry, .narrow, .wide }) |m| {
        plan.current().* = .{ .mode = m };
        try t.expect(core.planActive());
        try t.expectEqual(m != .dry, core.arenaActive());
        try expectError(error.CacheFillDry, cache.put(0, 7, mlx.mlx_array_new_int(7)));
    }
    plan.current().* = .{ .mode = .real };
    try t.expect(core.planActive());
    try t.expect(!core.arenaActive());

    plan.current().* = .{ .mode = .off };
    const kept = try cache.put(0, 7, mlx.mlx_array_new_int(7));
    try t.expect(kept.ctx != null);
    try t.expectEqual(kept.ctx, cache.get(0, 7).?.ctx);
}

test "exl3 linear.gemmInputs refuses arena-active cache miss without GemmScope and allows GemmScope inside wide arena" {
    const t = std.testing;
    try mlx.requireGpu();
    const exl3 = @import("sushi_trellis");
    const was = mlx.engine.enabled;
    mlx.engine.enable();
    defer {
        exl3.linear.dropGemmInputs(1);
        mlx.engine.enabled = was;
    }
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    exl3.linear.dropGemmInputs(1);
    {
        try core.beginWide();
        errdefer core.abortWide();
        try t.expect(core.arenaActive());
        try expectError(error.CacheFillDry, exl3.linear.gemmInputs(2, 919, 32));
        // With an open GemmScope, arena-backed inputs are freed on scope.end() before endWide() so zero stores escape.
        {
            const gs = try exl3.linear.GemmScope.begin();
            defer gs.end();
            const made = try exl3.linear.gemmInputs(2, 919, 32);
            try t.expect(mlx.engine.isOurs(made.slots));
        }
        try core.endWide();
    }
}

test "core: wrapMappedAliasedFillable borrows bound arena tail MTLBuffer without duplicate Metal allocation or UAF" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    if (core.arenaLayout() != null) return error.SkipZigTest;
    try core.sync();

    const page: usize = @max(std.heap.pageSize(), std.heap.page_size_max);
    const keep_bytes: u64 = page;
    const part0_len: usize = 2 * page;
    const part1_len: usize = 2 * page;
    const tail_bytes: u64 = part0_len + part1_len;
    const tail_off: usize = @intCast(2 * page + keep_bytes);

    try core.arenaFor(.{ .g = keep_bytes + tail_bytes, .h = page, .replicas = 2, .alignment = 256, .keep = keep_bytes });
    var arena_released = false;
    defer if (!arena_released) {
        core.close();
        core.arenaRelease() catch {};
    };
    const tail = try core.arenaBindTail();
    var tail_bound = true;
    defer if (tail_bound) core.arenaUnbindTail();

    const metal_before = metal.allocatedBytes();
    const aliased_before = core.aliasedMappedTotal();
    const ar = &(core.test_hooks.arenaMgrPtr().arena.?);

    const Rel = struct {
        count: std.atomic.Value(u32) = .init(0),
        fn cb(p: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(p.?));
            _ = self.count.fetchAdd(1, .release);
        }
    };
    var rel0: Rel = .{};
    var rel1: Rel = .{};

    // Write distinct float patterns into two disjoint sub-slices of the arena tail.
    const f0: [*]f32 = @ptrCast(@alignCast(tail.ptr));
    const f1: [*]f32 = @ptrCast(@alignCast(tail.ptr + part0_len));
    for (0..16) |i| {
        f0[i] = @floatFromInt(i + 1);
        f1[i] = @floatFromInt((i + 1) * 10);
    }

    const t0 = try core.wrapMappedAliasedFillable(tail.ptr, .float32, &.{16}, &rel0, Rel.cb);
    var t0_live = true;
    defer if (t0_live) core.release(t0);
    const t1 = try core.wrapMappedAliasedFillable(tail.ptr + part0_len, .float32, &.{16}, &rel1, Rel.cb);
    var t1_live = true;
    defer if (t1_live) core.release(t1);

    // 1. Both stores borrow the arena's single MTLBuffer at their exact byte offsets with zero Metal growth.
    try t.expectEqual(ar.buffer.raw, t0.store.buffer.raw);
    try t.expectEqual(ar.buffer.raw, t1.store.buffer.raw);
    try t.expectEqual(tail_off, t0.store.at);
    try t.expectEqual(tail_off + part0_len, t1.store.at);
    try t.expect(t0.store.origin.mapped.backing == .arena_tail);
    try t.expect(t1.store.origin.mapped.backing == .arena_tail);
    try t.expectEqual(@as(u32, 2), ar.tail.borrowCount());
    try t.expectEqual(metal_before, metal.allocatedBytes());
    try t.expectEqual(aliased_before, core.aliasedMappedTotal());

    // 2. GPU reads both borrowed tensors at their non-zero offsets and produces exact results.
    const neg0 = try ops.unary(.negative, t0);
    defer core.release(neg0);
    const neg1 = try ops.unary(.negative, t1);
    defer core.release(neg1);
    const out0 = std.mem.bytesAsSlice(f32, try core.hostRead(neg0));
    const out1 = std.mem.bytesAsSlice(f32, try core.hostRead(neg1));
    for (0..16) |i| {
        try t.expectEqual(-@as(f32, @floatFromInt(i + 1)), out0[i]);
        try t.expectEqual(-@as(f32, @floatFromInt((i + 1) * 10)), out1[i]);
    }

    // 3. Releasing `t1` while an open pass still binds it retires it; unbinding early keeps the arena undroppable
    //    until `core.sync()` drains `retired` and drops `tail_borrows` to 0.
    const keep_pass = try ops.unary(.negative, t1);
    defer core.release(keep_pass);
    const metal_before_release = metal.allocatedBytes();
    core.release(t1);
    t1_live = false;
    try t.expectEqual(@as(u32, 0), rel1.count.load(.acquire));
    try t.expectEqual(@as(u32, 2), ar.tail.borrowCount());

    core.release(t0);
    t0_live = false;
    try t.expectEqual(@as(u32, 1), rel0.count.load(.acquire));
    try t.expectEqual(@as(u32, 1), ar.tail.borrowCount());

    core.arenaUnbindTail();
    tail_bound = false;
    // Arena must refuse drop and re-bind while the retired borrowed store is still pending GPU completion.
    try expectError(error.TensorUnsupported, core.arenaRelease());
    try expectError(error.TensorUnsupported, core.arenaBindTail());

    try core.sync();
    try t.expectEqual(@as(u32, 1), rel1.count.load(.acquire));
    try t.expectEqual(@as(u32, 0), ar.tail.borrowCount());
    // Dropping borrowed stores must NOT release the arena's MTLBuffer.
    try t.expectEqual(metal_before_release, metal.allocatedBytes());
    try t.expectEqual(@as(?u64, null), core.arenaLayout().?.keep);

    try core.arenaRelease();
    arena_released = true;
    try t.expectEqual(@as(?plan.region.Layout, null), core.arenaLayout());

    // 4. Standalone non-arena `wrapMappedAliased` still wraps via `dev.wrap` and tracks `aliasedMappedTotal`.
    const ext = try std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(ext);
    @memset(ext, 0);
    var rel_ext: Rel = .{};
    const ext_t = try core.wrapMappedAliased(ext.ptr, .uint8, &.{@intCast(page)}, &rel_ext, Rel.cb);
    try t.expect(ext_t.store.origin.mapped.backing == .aliased);
    try t.expectEqual(aliased_before + page, core.aliasedMappedTotal());
    core.release(ext_t);
    try core.sync();
    try t.expectEqual(@as(u32, 1), rel_ext.count.load(.acquire));
    try t.expectEqual(aliased_before, core.aliasedMappedTotal());
}

test "core: tail-borrowed store handles misaligned ptr rejection, discardOpenPass, touch, and unbind-before-return-lease" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    if (core.arenaLayout() != null) return error.SkipZigTest;
    try core.sync();

    const page: usize = @max(std.heap.pageSize(), std.heap.page_size_max);
    const keep_bytes: u64 = page;
    const tail_bytes: u64 = 2 * page;

    try core.arenaFor(.{ .g = keep_bytes + tail_bytes, .h = page, .replicas = 2, .alignment = 256, .keep = keep_bytes });
    var arena_released = false;
    defer if (!arena_released) {
        core.close();
        core.arenaReturnLease() catch {};
        core.arenaUnbindTail();
        core.arenaRelease() catch {};
    };
    const tail = try core.arenaBindTail();
    const ar = &(core.test_hooks.arenaMgrPtr().arena.?);

    const Rel = struct {
        count: std.atomic.Value(u32) = .init(0),
        fn cb(p: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(p.?));
            _ = self.count.fetchAdd(1, .release);
        }
    };

    // 1. Misaligned pointer inside the bound tail must NOT borrow the arena buffer (guaranteed page-aligned `Store.at`).
    var rel_bad: Rel = .{};
    if (core.wrapMappedAliasedFillable(tail.ptr + 1, .uint8, &.{64}, &rel_bad, Rel.cb)) |t_bad| {
        defer {
            core.release(t_bad);
            core.sync() catch {};
        }
        try t.expect(t_bad.store.origin.mapped.backing != .arena_tail);
        try t.expectEqual(@as(usize, 0), t_bad.store.at);
        try t.expectEqual(@as(u32, 0), ar.tail.borrowCount());
    } else |err| {
        try t.expectEqual(error.MetalBuffer, err);
        try t.expectEqual(@as(u32, 0), ar.tail.borrowCount());
    }

    // 2. Tail-borrowed store keeps residency live via core.touch() and releases borrow on idle sync.
    const f0: [*]f32 = @ptrCast(@alignCast(tail.ptr));
    for (0..16) |i| f0[i] = @floatFromInt(i + 1);
    var rel_lend: Rel = .{};
    const t_lend = try core.wrapMappedAliasedFillable(tail.ptr, .float32, &.{16}, &rel_lend, Rel.cb);
    try t.expectEqual(@as(u32, 1), ar.tail.borrowCount());

    // 2a. core.touch() must keep the arena's .mapped residency set live even when mapped_bytes == 0.
    if (core.stats().mapped_bytes == 0 and core.stats().aliased_mapped_bytes == 0) {
        const touches0 = metal.touchesCount();
        core.touch();
        try t.expectEqual(touches0 + 1, metal.touchesCount());
    }

    core.release(t_lend);
    try core.sync();
    try t.expectEqual(@as(u32, 1), rel_lend.count.load(.acquire));
    try t.expectEqual(@as(u32, 0), ar.tail.borrowCount());

    // 3. discardOpenPass (ReadsFillingSlab) on a retired tail-borrowed store cleanly rolls back seq and releases borrow on sync.
    var rel_fill: Rel = .{};
    const t_fill = try core.wrapMappedAliasedFillable(tail.ptr, .float32, &.{16}, &rel_fill, Rel.cb);
    const read_fill = try ops.unary(.negative, t_fill);
    defer core.release(read_fill);
    core.release(t_fill);
    try t.expectEqual(@as(u32, 0), rel_fill.count.load(.acquire));
    try t.expectEqual(@as(u32, 1), ar.tail.borrowCount());
    fill_marks.add(@intFromPtr(tail.ptr), page);
    const sub_res = core.submit();
    fill_marks.remove(@intFromPtr(tail.ptr));
    try expectError(error.ReadsFillingSlab, sub_res);
    try core.sync();
    try t.expectEqual(@as(u32, 1), rel_fill.count.load(.acquire));
    try t.expectEqual(@as(u32, 0), ar.tail.borrowCount());

    // 4. arenaTakeLease + arenaUnbindTail while a retired tail-borrow is still pending -> arenaReturnLease drains retired
    //    and clears Layout.keep once both tail_leased and tail_borrows reach 0.
    var rel_lease: Rel = .{};
    const t_lease = try core.wrapMappedAliasedFillable(tail.ptr, .float32, &.{16}, &rel_lease, Rel.cb);
    const keep_op = try ops.unary(.negative, t_lease);
    defer core.release(keep_op);
    core.release(t_lease);
    try t.expectEqual(@as(u32, 1), ar.tail.borrowCount());
    try core.arenaTakeLease();
    try core.beginWide();
    const w0 = try core.fresh(.uint8, &.{page});
    const w1 = try core.fresh(.uint8, &.{page});
    const p_wide = try core.pass();
    core.bind(p_wide, w1, 0);
    core.release(w1);
    core.release(w0);
    try core.endWide();

    core.arenaUnbindTail();
    // Keep must stay non-null while tail_leased is true.
    try t.expect(core.arenaLayout().?.keep != null);
    try core.arenaReturnLease();
    try t.expect(!core.arenaLeaseHeld());
    try t.expectEqual(@as(u32, 1), rel_lease.count.load(.acquire));
    try t.expectEqual(@as(u32, 0), ar.tail.borrowCount());
    try t.expectEqual(@as(?u64, null), core.arenaLayout().?.keep);

    try core.arenaRelease();
    arena_released = true;
    try t.expectEqual(@as(?plan.region.Layout, null), core.arenaLayout());
}

test "kv_offload Cooler hooks survive either hosted runtime unloading first" {
    const Probe = struct {
        pending: bool = true,
        aborted: u64 = 0,

        fn abort(ctx: *anyopaque, seq: u64) void {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            p.aborted = seq;
        }
        fn inflight(ctx: *anyopaque) bool {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            return p.pending;
        }
        fn drain(ctx: *anyopaque) void {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            p.pending = false;
        }
    };
    defer core.resetKvOffloadForTest();
    for (0..2) |first| {
        var probes: [2]Probe = @splat(.{});
        var hooks: [2]core.OffloadRegistration = undefined;
        for (&hooks, &probes) |*h, *p| h.register(.{ .ctx = p, .abort_fn = Probe.abort, .inflight_fn = Probe.inflight, .drain_fn = Probe.drain });
        const both = core.test_hooks.externalEventAbort().?;
        probes[1].pending = false;
        try std.testing.expect(both.inflight_fn.?(both.ctx));
        both.drain_fn.?(both.ctx);
        try std.testing.expect(!both.inflight_fn.?(both.ctx));
        both.abort_fn(both.ctx, 7);
        hooks[first].unregister();
        try std.testing.expect(core.isKvOffloadActive());
        const remaining = core.test_hooks.externalEventAbort().?;
        remaining.abort_fn(remaining.ctx, 9);
        try std.testing.expectEqual(7, probes[first].aborted);
        try std.testing.expectEqual(9, probes[1 - first].aborted);
        hooks[1 - first].unregister();
        try std.testing.expect(!core.isKvOffloadActive());
        try std.testing.expect(!core.hasExternalEventAbort());
    }
}

test "recoverTickState resets registered and legacy offload hooks" {
    const Probe = struct {
        resets: usize = 0,

        fn abort(_: *anyopaque, _: u64) void {}
        fn reset(ctx: ?*anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.resets += 1;
        }
        fn hook(self: *@This()) core.ExternalEventAbort {
            return .{ .ctx = self, .abort_fn = abort, .reset_fn = reset };
        }
    };
    defer core.resetKvOffloadForTest();
    var a: Probe = .{};
    var b: Probe = .{};
    var one: core.OffloadRegistration = undefined;
    var two: core.OffloadRegistration = undefined;
    one.register(a.hook());
    two.register(b.hook());
    _ = core.recoverTickState();
    two.unregister();
    _ = core.recoverTickState();
    one.unregister();
    try std.testing.expectEqual(2, a.resets);
    try std.testing.expectEqual(1, b.resets);
    core.setExternalEventAbort(b.hook());
    _ = core.recoverTickState();
    try std.testing.expectEqual(2, b.resets);
}

test "arena: ops.settle refuses non-sole persistent store during narrow and wide arenas without escaping" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");

    const init_vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var owner = try core.fromHost(std.mem.sliceAsBytes(&init_vals), .float32, &.{8});
    defer core.release(owner);
    const alias = try core.share(owner);
    defer core.release(alias);
    const orig_store = owner.store;
    try t.expect(owner.store.origin == .pool);

    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    // 1. Wide arena refusal: must refuse BEFORE adopting an arena copy, drop pending arena ref, and endWide cleanly.
    {
        try core.beginWide();
        errdefer core.abortWide();
        {
            const upd_vals = [_]f32{ 10, 20, 30, 40 };
            const src = try core.fromHost(std.mem.sliceAsBytes(&upd_vals), .float32, &.{4});
            defer core.release(src);
            try t.expect(src.store.origin == .arena);
            const cp = try ops.sliceUpdate(owner, src, &.{0}, &.{4});
            core.release(owner);
            owner = cp;
            try expectError(error.PlanEscape, ops.settle(owner));
            _ = core.takeRefusal();
            try t.expect(owner.pending == null);
        }
        try core.endWide();
    }
    try t.expectEqual(orig_store, owner.store);
    try t.expect(owner.store.origin == .pool);
    try t.expect(!owner.store.escaped);

    // 2. Narrow arena refusal: identical invariant under narrow execution.
    {
        try core.beginNarrow();
        errdefer core.abortNarrow();
        {
            const upd_vals = [_]f32{ 9, 8, 7, 6 };
            const src = try core.fromHost(std.mem.sliceAsBytes(&upd_vals), .float32, &.{4});
            defer core.release(src);
            const cp = try ops.sliceUpdate(owner, src, &.{4}, &.{8});
            core.release(owner);
            owner = cp;
            try expectError(error.PlanEscape, ops.settle(owner));
            _ = core.takeRefusal();
            try t.expect(owner.pending == null);
        }
        try core.endNarrow();
    }
    try t.expectEqual(orig_store, owner.store);
    try t.expect(owner.store.origin == .pool);
    try t.expect(!owner.store.escaped);

    // Subsequent dispatch binding `owner` must succeed without panicking at pass.zig:1174 and see original bytes.
    const doubled = try ops.binary(.add, owner, owner);
    defer core.release(doubled);
    try core.sync();
    const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(doubled)));
    try t.expectEqualSlices(f32, &.{ 2, 4, 6, 8, 10, 12, 14, 16 }, got);
}

test "dry mode: bindOut/bindOutDisjoint/dispatch stamp write markers and dry_store_pool drains on unheld endRecording or final release" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    try core.sync();

    const persistent = try core.fresh(.float32, &.{8});
    defer core.release(persistent);
    persistent.store.wrote_gen = 0;
    persistent.store.dry_written = false;

    const persistent2 = try core.fresh(.float32, &.{8});
    defer core.release(persistent2);
    persistent2.store.wrote_gen = 0;
    persistent2.store.dry_written = false;

    // 1. Unheld dry recording: bindOut / bindOutDisjoint stamp persistent stores, dispatch succeeds in dry fast path,
    // and endRecording automatically drains dry_store_pool to 0.
    {
        var rec = plan.Recorder.begin(t.allocator);
        defer rec.deinit();
        var driver: plan.Driver = .{ .gpa = t.allocator };
        defer driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
        defer core.endRecording() catch {};

        const dry_t = try core.fresh(.float32, &.{8});
        const dry_host = try core.freshForHost(.float32, &.{8});
        const p = try core.pass();
        core.bind(p, dry_host, 0);
        core.bindOut(p, dry_t, 1);
        core.bindOut(p, persistent, 2);
        core.bindOutDisjoint(p, persistent2, 3);
        core.dispatch(p, .{ .x = 8 }, .{ .x = 8 });
        core.dispatchGroups(p, .{ .x = 1 }, .{ .x = 8 });

        try t.expect(dry_t.store.wrote_gen != 0);
        try t.expect(!dry_t.store.dry_written);
        try t.expect(persistent.store.wrote_gen != 0);
        try t.expect(persistent.store.dry_written);
        try t.expect(persistent2.store.wrote_gen != 0);
        try t.expect(persistent2.store.dry_written);

        core.release(dry_t);
        core.release(dry_host);
        try t.expect(core.dryStorePoolLen() >= 2);
    }
    try t.expectEqual(@as(usize, 0), core.dryStorePoolLen());

    // 2. Dry tensor released after an unheld endRecording frees immediately instead of leaking into dry_store_pool.
    {
        var survivor: *core.Tensor = undefined;
        {
            var rec = plan.Recorder.begin(t.allocator);
            defer rec.deinit();
            var driver: plan.Driver = .{ .gpa = t.allocator };
            defer driver.deinit();
            try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
            defer core.endRecording() catch {};
            survivor = try core.fresh(.float32, &.{4});
        }
        core.release(survivor);
        try t.expectEqual(@as(usize, 0), core.dryStorePoolLen());
    }

    // 3. Refcounted holdDryStorePool retains recycled stores across endRecording and drains when count drops to 0.
    core.holdDryStorePool();
    core.holdDryStorePool();
    {
        var rec = plan.Recorder.begin(t.allocator);
        defer rec.deinit();
        var driver: plan.Driver = .{ .gpa = t.allocator };
        defer driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
        defer core.endRecording() catch {};
        const a = try core.fresh(.float32, &.{16});
        core.release(a);
    }
    try t.expect(core.dryStorePoolLen() >= 1);
    core.releaseDryStorePool();
    try t.expect(core.dryStorePoolLen() >= 1);
    core.releaseDryStorePool();
    try t.expectEqual(@as(usize, 0), core.dryStorePoolLen());
}

test "indirect dispatch gate accepts narrow and wide, rejects short views and recovers a leaked scope" {
    try mlx.requireGpu();
    const t = std.testing;
    const words: [6]u32 = @splat(0);
    const args = try core.fromHost(std.mem.sliceAsBytes(&words), .uint32, &.{6});
    defer core.release(args);
    const view = try @import("ops.zig").slice(args, &.{1}, &.{4}, &.{1});
    defer core.release(view);
    var full: [3]u32 = @splat(0);
    try core.arenaFor(.{ .g = 1 << 20, .h = 1 << 20 });
    defer core.arenaRelease() catch {};
    for ([_]bool{ true, false }) |wide| {
        if (wide) try core.beginWide() else try core.beginNarrow();
        errdefer if (wide) core.abortWide() else core.abortNarrow();
        try core.beginNoKick();
        defer core.endNoKick();
        try expectError(error.TensorShape, core.beginDispatchGate(view, 4, &full, 1));
        try expectError(error.TensorShape, core.beginDispatchGate(args, 2, &full, 1));
        try t.expect(try core.beginDispatchGate(view, 0, &full, 1));
        try expectError(error.TensorUnsupported, core.beginDispatchGate(view, 0, &full, 1));
        _ = core.takeRefusal();
        _ = core.endDispatchGate();
        try expectError(error.TensorShape, core.writeSharedWords(view, 1, &full));
        if (wide) try core.endWide() else try core.endNarrow();
    }
    try core.beginNoKick();
    try t.expect(try core.beginDispatchGate(args, 0, &full, 1));
    try t.expectEqualStrings("leaked dispatch gate", core.recoverTickState().?);
    try t.expect(core.recoverTickState() == null);
    try core.beginNoKick();
    core.endNoKick();
}

test "core.shouldQuarantineExternalSlab retains slabs while timeout cap or synced work is incomplete" {
    const t = std.testing;
    const inf_rdma = RdmaSeq.from(std.math.maxInt(u64));
    // Timed-out queue always quarantines, even on NoSync batch teardown.
    try t.expect(core.shouldQuarantineExternalSlab(PassSeq.from(3), false, PassSeq.from(5), PassSeq.from(3), .none, inf_rdma));
    try t.expect(core.shouldQuarantineExternalSlab(PassSeq.from(3), true, PassSeq.from(5), PassSeq.from(4), .none, inf_rdma));
    // Synced path quarantines if GPU or RDMA work remained incomplete after syncState failed.
    try t.expect(core.shouldQuarantineExternalSlab(null, true, PassSeq.from(5), PassSeq.from(3), .none, inf_rdma));
    try t.expect(core.shouldQuarantineExternalSlab(null, true, PassSeq.from(5), PassSeq.from(4), RdmaSeq.from(2), RdmaSeq.from(1)));
    // Clean completed state permits freeing.
    try t.expect(!core.shouldQuarantineExternalSlab(null, true, PassSeq.from(5), PassSeq.from(4), RdmaSeq.from(2), RdmaSeq.from(2)));
    try t.expect(!core.shouldQuarantineExternalSlab(null, false, PassSeq.from(5), PassSeq.from(3), .none, inf_rdma));
}

test "P2-T3a: PassSeq and RdmaSeq are distinct branded sequence types with monotonic arithmetic" {
    const t = std.testing;
    comptime {
        std.debug.assert(PassSeq != RdmaSeq);
        std.debug.assert(@sizeOf(PassSeq) == @sizeOf(u64));
        std.debug.assert(@sizeOf(RdmaSeq) == @sizeOf(u64));
    }
    try t.expect(PassSeq.none.isNone());
    try t.expect(!PassSeq.none.isSome());
    try t.expectEqual(PassSeq.none, PassSeq.none.prevSat());
    try t.expectEqual(PassSeq.from(1), PassSeq.none.next());
    try t.expectEqual(PassSeq.from(4), PassSeq.from(5).prev());
    try t.expect(PassSeq.from(3).lt(PassSeq.from(4)));
    try t.expect(PassSeq.from(4).ge(PassSeq.from(4)));
    try t.expectEqual(PassSeq.from(7), PassSeq.from(3).max(PassSeq.from(7)));
    try t.expectEqual(PassSeq.from(3), PassSeq.from(3).min(PassSeq.from(7)));

    try t.expect(RdmaSeq.none.isNone());
    try t.expect(RdmaSeq.from(9).isSome());
    try t.expect(RdmaSeq.from(9).gt(RdmaSeq.from(2)));
    try t.expectEqual(RdmaSeq.from(9), RdmaSeq.from(2).max(RdmaSeq.from(9)));
    try t.expectEqual(@as(u64, 9), RdmaSeq.from(9).raw());
}

test "P2-T3a: Store.Origin.mapped.backing enforces exclusive MappedBacking modes across detachAlias" {
    const t = std.testing;
    const Hooks = struct {
        writer_removed: *usize,
        tail_released: *usize,
        pub fn removeWriter(self: @This(), _: *core.Store) void {
            self.writer_removed.* += 1;
        }
        pub fn releaseTailBorrow(self: @This(), _: *storage.ArenaHandle) void {
            self.tail_released.* += 1;
        }
        pub fn schedDone(_: @This()) PassSeq {
            return PassSeq.from(10);
        }
    };
    const Rel = struct {
        calls: usize = 0,
        fn cb(p: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(p.?));
            self.calls += 1;
        }
    };

    var counters: storage.MappedCounters = .{};
    var stats: core.Stats = .{};
    var dummy_byte: u8 = 0;
    var arena_dummy: usize = 0;
    const arena_handle: *storage.ArenaHandle = @ptrCast(&arena_dummy);

    // 1. `.standalone` backing decrements mapped_bytes, invokes release callback, never releases tail borrow.
    var writer_removed: usize = 0;
    var tail_released: usize = 0;
    var rel_standalone: Rel = .{};
    stats.mapped_bytes = 4096;
    const st_standalone = try gpa.create(core.Store);
    st_standalone.* = .{
        .buffer = .{ .raw = null },
        .at = 0,
        .ptr = @ptrCast(&dummy_byte),
        .len = 4096,
        .origin = .{ .mapped = .{ .payload = &rel_standalone, .release = Rel.cb, .backing = .standalone } },
    };
    const d1 = storage.MappedStorage.detachAlias(&counters, &stats, st_standalone, Hooks{ .writer_removed = &writer_removed, .tail_released = &tail_released });
    d1.unmap.?.invoke(@returnAddress());
    try t.expectEqual(@as(usize, 1), writer_removed);
    try t.expectEqual(@as(usize, 0), tail_released);
    try t.expectEqual(@as(usize, 1), rel_standalone.calls);
    try t.expectEqual(@as(u64, 0), stats.mapped_bytes);

    // 2. `.aliased` backing decrements aliased_mapped_bytes (not mapped_bytes) and invokes release callback.
    var rel_aliased: Rel = .{};
    stats.aliased_mapped_bytes = 8192;
    const st_aliased = try gpa.create(core.Store);
    st_aliased.* = .{
        .buffer = .{ .raw = null },
        .at = 0,
        .ptr = @ptrCast(&dummy_byte),
        .len = 8192,
        .origin = .{ .mapped = .{ .payload = &rel_aliased, .release = Rel.cb, .backing = .{ .aliased = 8192 } } },
    };
    const d2 = storage.MappedStorage.detachAlias(&counters, &stats, st_aliased, Hooks{ .writer_removed = &writer_removed, .tail_released = &tail_released });
    d2.unmap.?.invoke(@returnAddress());
    try t.expectEqual(@as(usize, 0), tail_released);
    try t.expectEqual(@as(usize, 1), rel_aliased.calls);
    try t.expectEqual(@as(u64, 0), stats.aliased_mapped_bytes);

    // 3. `.arena_tail` backing calls releaseTailBorrow, does NOT release buffer, and invokes release callback.
    var rel_tail: Rel = .{};
    const st_tail = try gpa.create(core.Store);
    st_tail.* = .{
        .buffer = .{ .raw = null },
        .at = 4096,
        .ptr = @ptrCast(&dummy_byte),
        .len = 4096,
        .origin = .{ .mapped = .{ .payload = &rel_tail, .release = Rel.cb, .backing = .{ .arena_tail = arena_handle } } },
    };
    const d3 = storage.MappedStorage.detachAlias(&counters, &stats, st_tail, Hooks{ .writer_removed = &writer_removed, .tail_released = &tail_released });
    try t.expect(!d3.released_buffer);
    d3.unmap.?.invoke(@returnAddress());
    try t.expectEqual(@as(usize, 1), tail_released);
    try t.expectEqual(@as(usize, 1), rel_tail.calls);

    // 4. `.slab` backing updates slab.last_seq and decrements slab refcount without invoking standalone unmap.
    var rel_slab: Rel = .{};
    stats.mapped_bytes = 4096;
    const slab = try gpa.create(core.MappedSlab);
    slab.* = .{
        .buffer = .{ .raw = null },
        .ptr = @ptrCast(&dummy_byte),
        .len = 4096,
        .payload = &rel_slab,
        .release_fn = Rel.cb,
        .refs = .init(2),
    };
    const st_slab = try gpa.create(core.Store);
    st_slab.* = .{
        .buffer = .{ .raw = null },
        .at = 0,
        .ptr = @ptrCast(&dummy_byte),
        .len = 4096,
        .seq = PassSeq.from(7),
        .origin = .{ .mapped = .{ .payload = null, .release = Rel.cb, .backing = .{ .slab = slab } } },
    };
    const d4 = storage.MappedStorage.detachAlias(&counters, &stats, st_slab, Hooks{ .writer_removed = &writer_removed, .tail_released = &tail_released });
    try t.expect(d4.unmap == null);
    try t.expectEqual(PassSeq.from(7), slab.last_seq);
    try t.expectEqual(@as(u32, 1), slab.refs.load(.acquire));
    storage.MappedStorage.releaseMappedSlabWithSeq(slab, &counters, &stats, PassSeq.from(10));
    try t.expectEqual(@as(usize, 1), rel_slab.calls);
    try t.expectEqual(@as(u64, 0), stats.mapped_bytes);
}

test "P2-T3a: Arena.TailState clears layout.keep once idle across borrow-first, lease-first, and standalone lease" {
    const t = std.testing;
    const TailState = core.TailState;

    // 1. Bound -> borrow + lease -> unbind (draining) -> borrow finishes first, then lease returns -> keep clears only at idle.
    {
        var layout: plan.region.Layout = .{ .g = 8192, .h = 4096, .keep = 4096 };
        var ts: TailState = .empty;
        ts.leaseMut().leased = true;
        ts.noteEndSeq(PassSeq.from(5));
        ts.bind();
        ts.bound.borrows = 1;
        try t.expect(ts.isBound());
        try t.expect(ts.isLeased());
        try t.expectEqual(PassSeq.from(5), ts.leaseConst().end_seq);
        try t.expectEqual(@as(u32, 1), ts.borrowCount());

        // Transition to draining (unbind): neither borrow nor lease is idle yet.
        ts.beginDrain(&layout);
        try t.expect(ts == .draining);
        try t.expect(layout.keep != null);

        // Borrow releases first: still leased, so keep stays non-null.
        ts.draining.borrows -= 1;
        ts.finishDrainIfIdle(&layout);
        try t.expect(ts == .draining);
        try t.expect(layout.keep != null);

        // Lease returns second: now idle -> layout.keep cleared and state resets to .none.
        ts.draining.lease = .{};
        ts.finishDrainIfIdle(&layout);
        try t.expectEqual(@as(?u64, null), layout.keep);
        try t.expect(ts == .none);
        try t.expect(!ts.isLeased());
    }

    // 2. Reverse order: lease returns first while borrow still pending -> keep clears only when final borrow drains.
    {
        var layout: plan.region.Layout = .{ .g = 8192, .h = 4096, .keep = 4096 };
        var ts: TailState = .{ .draining = .{ .borrows = 1, .lease = .{ .leased = true, .end_seq = PassSeq.from(9) } } };
        ts.draining.lease = .{};
        ts.finishDrainIfIdle(&layout);
        try t.expect(ts == .draining);
        try t.expect(layout.keep != null);
        ts.draining.borrows -= 1;
        ts.finishDrainIfIdle(&layout);
        try t.expectEqual(@as(?u64, null), layout.keep);
        try t.expect(ts == .none);
    }

    // 3. Standalone lease in `.none` preserves `layout.keep` (not draining) and tracks `end_seq`.
    {
        var layout: plan.region.Layout = .{ .g = 8192, .h = 4096, .keep = 4096 };
        var ts: TailState = .empty;
        ts.leaseMut().leased = true;
        ts.noteEndSeq(PassSeq.from(3));
        ts.noteEndSeq(PassSeq.from(12));
        ts.noteEndSeq(PassSeq.from(7));
        try t.expectEqual(PassSeq.from(12), ts.leaseConst().end_seq);
        ts.finishDrainIfIdle(&layout);
        try t.expect(ts == .none);
        try t.expectEqual(@as(?u64, 4096), layout.keep);
    }
}

test "P2-T3a: ExecSession IntoState enforces exclusive armed/taken transitions and recoverTickState unwinds cleanly" {
    const t = std.testing;
    const prev_session = plan.current().*;
    defer plan.current().* = prev_session;
    plan.current().* = .{};

    const sess = core.test_hooks.execSessionPtr();
    defer _ = core.recoverTickState();

    var store_a: core.Store = .{ .buffer = .{ .raw = null }, .at = 0, .ptr = storage.dry_ptr, .len = 16, .origin = .held };
    var store_b: core.Store = .{ .buffer = .{ .raw = null }, .at = 0, .ptr = storage.dry_ptr, .len = 16, .origin = .held };
    var ten_a: core.Tensor = .{ .store = &store_a, .offset = 0, .dtype = .float32, .ndim = 1, .shape = .{ 4, 0, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 } };
    var ten_b: core.Tensor = .{ .store = &store_b, .offset = 0, .dtype = .float32, .ndim = 1, .shape = .{ 4, 0, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 } };

    // 1. Armed -> double-arm refused -> taken -> checkIntoTaken validates exact store -> end clears to idle.
    const guard = try core.into(&ten_a);
    try t.expect(sess.into == .armed);
    try t.expectEqual(@as(?*const core.Store, &store_a), core.intoArmed());
    try expectError(error.TensorUnsupported, core.into(&ten_b));
    _ = core.takeRefusal();
    try expectError(error.TensorUnsupported, guard.taken(&ten_a));
    _ = core.takeRefusal();

    try t.expectEqual(@as(?*core.Tensor, &ten_a), sess.takeArmedInto());
    sess.markIntoTaken(&store_a);
    try t.expect(sess.into == .taken);
    try t.expectEqual(@as(?*const core.Store, null), core.intoArmed());
    try expectError(error.TensorUnsupported, guard.taken(&ten_b));
    _ = core.takeRefusal();
    try guard.taken(&ten_a);
    guard.end();
    try t.expect(sess.into == .idle);

    // 2. recoverTickState clears leaked `.armed`, `.taken`, and `.real` recording states.
    _ = try core.into(&ten_a);
    try t.expectEqualStrings("leaked armed into", core.recoverTickState().?);
    try t.expect(sess.into == .idle);

    sess.markIntoTaken(&store_a);
    try t.expectEqualStrings("leaked armed into", core.recoverTickState().?);
    try t.expect(sess.into == .idle);

    plan.current().* = .{ .mode = .real };
    sess.markIntoTaken(&store_b);
    try t.expectEqualStrings("leaked recording", core.recoverTickState().?);
    try t.expectEqual(plan.Mode.off, plan.current().mode);
    try t.expect(sess.into == .idle);
    try t.expect(core.recoverTickState() == null);
}

test "core: RdmaSync.stagePlan selects fused <=16KiB, multi-TG v4 >16KiB, and legacy unaligned fallback" {
    const t = std.testing;
    var stage_mem: [4 * 64]u8 align(16) = @splat(0);
    var dummy_gpu: std.atomic.Value(u32) = .init(0);
    var dummy_rdma: std.atomic.Value(u32) = .init(0);
    const noopWait = struct {
        fn f(_: *anyopaque, _: u64) err_name.Result(void) {
            return .of({});
        }
    }.f;
    var dummy_ctx: u8 = 0;

    const rs: core.RdmaSync = .{
        .gpu_done_buf = .{ .raw = null },
        .rdma_done_buf = .{ .raw = null },
        .gpu_done_ptr = &dummy_gpu,
        .rdma_done_ptr = &dummy_rdma,
        .fence_wait = .{ .raw = null, .max_threads = 1 },
        .input_coherent = .{ .raw = null, .max_threads = 1 },
        .fence_update = .{ .raw = null, .max_threads = 1 },
        .stage_copy = .{ .raw = null, .max_threads = 1024 },
        .stage_copy_v4 = .{ .raw = null, .max_threads = 1024 },
        .stage_signal = .{ .raw = null, .max_threads = 1024 },
        .stage_buf = .{ .raw = null },
        .stage_ptr = &stage_mem,
        .stage_slots = 4,
        .stage_slot_bytes = 2 * 1024 * 1024,
        .wait_fn = noopWait,
        .ctx = &dummy_ctx,
    };

    var src_store: core.Store = .{
        .buffer = .{ .raw = null },
        .at = 0,
        .ptr = &stage_mem,
        .len = 2 * 1024 * 1024,
        .origin = .{ .pool = 0 },
    };
    var src_t: core.Tensor = .{
        .store = &src_store,
        .offset = 0,
        .dtype = .uint8,
        .ndim = 1,
        .shape = .{ 10240, 0, 0, 0, 0, 0, 0, 0 },
        .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
    };

    // 1. <= 16 KiB (16B-aligned) strictly selects single-TG fused_signal.
    //    c=1 DS4.1 BF16 hidden state (5120 * 2 = 10,240 B) -> 1 TG x 512t.
    const p_10k = rs.stagePlan(&src_t, RdmaSeq.from(1)).?;
    try t.expectEqual(core.RdmaSync.StageMode.fused_signal, p_10k.mode);
    try t.expectEqual(@as(u32, 640), p_10k.nvecs);
    try t.expectEqual(@as(usize, 1), p_10k.grid.x);
    try t.expectEqual(@as(usize, 512), p_10k.group.x);

    //    Exact 16 KiB boundary -> fused_signal (1 TG x 512t).
    src_t.shape[0] = 16 * 1024;
    const p_16k = rs.stagePlan(&src_t, RdmaSeq.from(2)).?;
    try t.expectEqual(core.RdmaSync.StageMode.fused_signal, p_16k.mode);
    try t.expectEqual(@as(u32, 1024), p_16k.nvecs);
    try t.expectEqual(@as(usize, 1), p_16k.grid.x);
    try t.expectEqual(@as(usize, 512), p_16k.group.x);

    //    Tiny 16 B aligned -> fused_signal (1 TG x 32t).
    src_t.shape[0] = 16;
    const p_16b = rs.stagePlan(&src_t, RdmaSeq.from(3)).?;
    try t.expectEqual(core.RdmaSync.StageMode.fused_signal, p_16b.mode);
    try t.expectEqual(@as(u32, 1), p_16b.nvecs);
    try t.expectEqual(@as(usize, 1), p_16b.grid.x);
    try t.expectEqual(@as(usize, 32), p_16b.group.x);

    // 2. > 16 KiB (16B-aligned) NEVER uses single-TG fused_signal; always multi-TG copy_v4.
    src_t.shape[0] = 16 * 1024 + 16;
    const p_over = rs.stagePlan(&src_t, RdmaSeq.from(1)).?;
    try t.expectEqual(core.RdmaSync.StageMode.copy_v4, p_over.mode);
    try t.expectEqual(@as(u32, 1025), p_over.nvecs);
    try t.expectEqual(@as(usize, 9), p_over.grid.x);
    try t.expectEqual(@as(usize, 128), p_over.group.x);

    //    c=4 plain (40 KiB) -> 20 TGs x 128t; c=8 verify (240 KiB) -> 120 TGs x 128t.
    src_t.shape[0] = 40 * 1024;
    const p_40k = rs.stagePlan(&src_t, RdmaSeq.from(1)).?;
    try t.expectEqual(core.RdmaSync.StageMode.copy_v4, p_40k.mode);
    try t.expectEqual(@as(usize, 20), p_40k.grid.x);
    try t.expectEqual(@as(usize, 128), p_40k.group.x);

    src_t.shape[0] = 240 * 1024;
    const p_240k = rs.stagePlan(&src_t, RdmaSeq.from(1)).?;
    try t.expectEqual(core.RdmaSync.StageMode.copy_v4, p_240k.mode);
    try t.expectEqual(@as(usize, 120), p_240k.grid.x);
    try t.expectEqual(@as(usize, 128), p_240k.group.x);

    //    Max 2 MiB slot -> capped at stage_copy_v4_max_tgs (256 TGs x 128t = 64B/thread).
    src_t.shape[0] = 2 * 1024 * 1024;
    const p_2m = rs.stagePlan(&src_t, RdmaSeq.from(1)).?;
    try t.expectEqual(core.RdmaSync.StageMode.copy_v4, p_2m.mode);
    try t.expectEqual(@as(usize, core.RdmaSync.stage_copy_v4_max_tgs), p_2m.grid.x);
    try t.expectEqual(@as(usize, 128), p_2m.group.x);

    // 3. Unaligned length / offset / store.at / stage offset fall back to legacy stage_copy.
    src_t.shape[0] = 31;
    try t.expectEqual(core.RdmaSync.StageMode.legacy, rs.stagePlan(&src_t, RdmaSeq.from(1)).?.mode);

    src_t.shape[0] = 16 * 1024 + 4;
    try t.expectEqual(core.RdmaSync.StageMode.legacy, rs.stagePlan(&src_t, RdmaSeq.from(1)).?.mode);

    src_t.shape[0] = 10240;
    src_t.offset = 4;
    try t.expectEqual(core.RdmaSync.StageMode.legacy, rs.stagePlan(&src_t, RdmaSeq.from(1)).?.mode);
    src_t.offset = 0;

    src_store.at = 8;
    try t.expectEqual(core.RdmaSync.StageMode.legacy, rs.stagePlan(&src_t, RdmaSeq.from(1)).?.mode);
    src_store.at = 0;

    var unaligned_slot = rs;
    unaligned_slot.stage_slot_bytes = 24 * 1024 + 4;
    try t.expectEqual(core.RdmaSync.StageMode.fused_signal, unaligned_slot.stagePlan(&src_t, .none).?.mode);
    try t.expectEqual(core.RdmaSync.StageMode.legacy, unaligned_slot.stagePlan(&src_t, RdmaSeq.from(1)).?.mode);

    var unaligned_ptr = rs;
    unaligned_ptr.stage_ptr = @as([*]u8, &stage_mem) + 4;
    try t.expectEqual(core.RdmaSync.StageMode.legacy, unaligned_ptr.stagePlan(&src_t, .none).?.mode);

    // 4. Missing fused pipeline falls back cleanly to copy_v4, and missing both falls back to legacy.
    var no_fused = rs;
    no_fused.stage_signal = null;
    try t.expectEqual(core.RdmaSync.StageMode.copy_v4, no_fused.stagePlan(&src_t, RdmaSeq.from(1)).?.mode);

    var legacy_only = no_fused;
    legacy_only.stage_copy_v4 = null;
    try t.expectEqual(core.RdmaSync.StageMode.legacy, legacy_only.stagePlan(&src_t, RdmaSeq.from(1)).?.mode);

    // 5. Mock setRdmaSync with null Metal handles leaves auto-load skipped cleanly on host-only runs.
    const prev = core.test_hooks.rdmaSyncPtr().*;
    defer core.setRdmaSync(prev);
    core.setRdmaSync(legacy_only);
    const installed = core.test_hooks.rdmaSyncPtr().*.?;
    try t.expect(installed.stage_copy_v4 == null);
    try t.expect(installed.stage_signal == null);
}

test "RDMA staged submit exercises <=16KiB fused signal, >16KiB multi-TG v4 copy, unaligned fallback, and CPU-visible coherent writes" {
    const t = std.testing;
    try mlx.requireGpu();
    const stock = @import("stock.zig");
    const ops = @import("ops.zig");
    try core.sync();
    const dev = try metal.device();
    const prev_stride = core.rdmaCbStride();
    defer core.setRdmaCbStride(prev_stride);

    const slots: u32 = 4;
    const slot_bytes: usize = 64 * 1024;
    const gbuf = try dev.alloc(64);
    defer metal.commitResident();
    defer gbuf.release();
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    const sbuf = try dev.alloc(slots * slot_bytes);
    defer sbuf.release();
    @memset(gbuf.bytes(), 0);
    @memset(rbuf.bytes(), 0);
    @memset(sbuf.bytes(), 0xEE);

    const gpu_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));
    var done_seq: std.atomic.Value(u64) = .init(0);
    const Ctx = struct {
        rdma_ptr: *std.atomic.Value(u32),
        done_seq: *std.atomic.Value(u64),
        fn waitFn(ptr: *anyopaque, seq: u64) err_name.Result(void) {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            c.rdma_ptr.store(@truncate(seq), .release);
            c.done_seq.store(seq, .release);
            return .of({});
        }
    };
    var ctx: Ctx = .{ .rdma_ptr = rdma_ptr, .done_seq = &done_seq };
    core.setRdmaCbStride(1);
    // Pass only legacy `stage_copy`; `core.setRdmaSync` must auto-load `stage_copy_v4` and `stage_signal`.
    core.setRdmaSync(.{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu_ptr,
        .rdma_done_ptr = rdma_ptr,
        .rdma_done_seq = &done_seq,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("sushi_rdma_fence_update"),
        .stage_copy = try stock.kernel("sushi_rdma_stage_copy"),
        .stage_buf = sbuf,
        .stage_ptr = sbuf.bytes().ptr,
        .stage_slots = slots,
        .stage_slot_bytes = slot_bytes,
        .wait_fn = Ctx.waitFn,
        .ctx = &ctx,
    });
    defer {
        core.sync() catch {};
        core.setRdmaSync(null);
    }
    defer {
        rdma_ptr.store(100, .release);
        done_seq.store(100, .release);
    }

    const active_rs = core.test_hooks.rdmaSyncPtr().*.?;
    try t.expect(active_rs.stage_copy_v4 != null);
    try t.expect(active_rs.stage_signal != null);

    // Helper: run a GPU op (a + a), stage via submitForRdma, spin ONLY on gpu_ptr (no core.sync),
    // and assert CPU immediately observes bit-exact coherent staged writes + untouched sentinel.
    const Cases = [_]struct {
        seq: u64,
        n_u32: usize,
        seed: u32,
        expected_mode: core.RdmaSync.StageMode,
    }{
        .{ .seq = 1, .n_u32 = 10240 / 4, .seed = 0x1100_0000, .expected_mode = .fused_signal }, // 10 KiB c=1
        .{ .seq = 2, .n_u32 = (16 * 1024) / 4, .seed = 0x2200_0000, .expected_mode = .fused_signal }, // 16 KiB boundary
        .{ .seq = 3, .n_u32 = (16 * 1024 + 16) / 4, .seed = 0x3300_0000, .expected_mode = .copy_v4 }, // 16 KiB + 16 B
        .{ .seq = 4, .n_u32 = (64 * 1024) / 4, .seed = 0x4400_0000, .expected_mode = .copy_v4 }, // 64 KiB multi-TG
    };

    for (Cases) |c| {
        const host_in = try t.allocator.alloc(u32, c.n_u32);
        defer t.allocator.free(host_in);
        for (host_in, 0..) |*v, i| v.* = c.seed + @as(u32, @intCast(i));
        const a = try core.fromHost(std.mem.sliceAsBytes(host_in), .uint32, &.{@intCast(c.n_u32)});
        defer core.release(a);
        const x = try ops.binary(.add, a, a);
        defer core.release(x);
        const y = try core.freshHost(.uint32, &.{@intCast(c.n_u32)});
        defer core.release(y);

        try t.expectEqual(c.expected_mode, active_rs.stagePlan(x, RdmaSeq.from(c.seq)).?.mode);
        try core.submitForRdma(x, y, c.seq);
        while (gpu_ptr.load(.acquire) < @as(u32, @truncate(c.seq))) std.atomic.spinLoopHint();

        const p = core.rdmaStagePtr(x, c.seq).?;
        const got = @as([*]const u32, @ptrCast(@alignCast(p)))[0..c.n_u32];
        for (got, 0..) |v, i| {
            const want: u32 = (c.seed + @as(u32, @intCast(i))) * 2;
            try t.expectEqual(want, v);
        }
        const nbytes = c.n_u32 * 4;
        if (nbytes < slot_bytes) try t.expectEqual(@as(u8, 0xEE), p[nbytes]);
        // Complete RDMA seq `c.seq` before releasing `x`/`y` back to the pool so the next iteration
        // reusing those pooled buffers does not block in GPU `fence_wait(c.seq)`.
        rdma_ptr.store(@truncate(c.seq), .release);
        done_seq.store(c.seq, .release);
    }

    // Unaligned fallback #1: non-16B-aligned length (20 B = 5 u32).
    const unaligned_len_in = [_]u32{ 10, 20, 30, 40, 50 };
    const u_a = try core.fromHost(std.mem.sliceAsBytes(&unaligned_len_in), .uint32, &.{5});
    defer core.release(u_a);
    const u_x = try ops.binary(.add, u_a, u_a);
    defer core.release(u_x);
    const u_y = try core.freshHost(.uint32, &.{5});
    defer core.release(u_y);
    try t.expectEqual(core.RdmaSync.StageMode.legacy, active_rs.stagePlan(u_x, RdmaSeq.from(5)).?.mode);
    try core.submitForRdma(u_x, u_y, 5);
    while (gpu_ptr.load(.acquire) < 5) std.atomic.spinLoopHint();
    const u_got = @as([*]const u32, @ptrCast(@alignCast(core.rdmaStagePtr(u_x, 5).?)))[0..5];
    try t.expectEqualSlices(u32, &[_]u32{ 20, 40, 60, 80, 100 }, u_got);
    rdma_ptr.store(5, .release);
    done_seq.store(5, .release);

    // Unaligned fallback #2: 4B-aligned (not 16B-aligned) source offset view (offset = 4, len = 64 B).
    var off_in: [20]u32 = undefined;
    for (&off_in, 0..) |*v, i| v.* = @intCast(100 + i);
    const o_a = try core.fromHost(std.mem.sliceAsBytes(&off_in), .uint32, &.{20});
    defer core.release(o_a);
    const o_x_full = try ops.binary(.add, o_a, o_a);
    defer core.release(o_x_full);
    const o_x = try ops.slice(o_x_full, &.{1}, &.{17}, &.{1});
    defer core.release(o_x);
    const o_y = try core.freshHost(.uint32, &.{16});
    defer core.release(o_y);
    try t.expectEqual(@as(usize, 4), o_x.offset);
    try t.expectEqual(core.RdmaSync.StageMode.legacy, active_rs.stagePlan(o_x, RdmaSeq.from(6)).?.mode);
    try core.submitForRdma(o_x, o_y, 6);
    while (gpu_ptr.load(.acquire) < 6) std.atomic.spinLoopHint();
    const o_got = @as([*]const u32, @ptrCast(@alignCast(core.rdmaStagePtr(o_x, 6).?)))[0..16];
    for (o_got, 0..) |v, i| try t.expectEqual(@as(u32, @intCast((101 + i) * 2)), v);
    rdma_ptr.store(6, .release);
    done_seq.store(6, .release);
}

test "SH-09: moveToMappedSlice must catch freed MappedSlab UAF under SUSHI_MEM_GUARD" {
    const t = std.testing;
    const timeline = @import("../timeline_trace.zig");
    const prev_level = timeline.memGuardLevel();
    timeline.setMemGuardLevelForTest(1);
    timeline.resetGuardFaultCountForTest();
    defer {
        timeline.setMemGuardLevelForTest(prev_level);
        timeline.resetGuardFaultCountForTest();
    }

    const noop = struct {
        fn f(_: ?*anyopaque) callconv(.c) void {}
    }.f;
    var slab_mem: [4096]u8 = @splat(0);
    var src_mem: [256]u8 = @splat(0x5A);
    var fake_slab: storage.MappedSlab = .{
        .buffer = .{ .raw = null },
        .ptr = &slab_mem,
        .len = slab_mem.len,
        .payload = null,
        .release_fn = noop,
        .refs = .init(1),
    };
    storage.registerGuardSlab(&fake_slab, @returnAddress());
    // Detach last ref -> slab is now freed and removed from guard_live_slabs (refs == 0).
    try t.expectEqual(storage.GuardSlabDetach.freed, storage.guardDetachMappedSlab(&fake_slab, PassSeq.from(1), @returnAddress()));
    try t.expectEqual(@as(usize, 0), fake_slab.refs.load(.acquire));
    try t.expectEqual(@as(u64, 0), timeline.guardFaultCount());

    var store: storage.Store = .{
        .buffer = .{ .raw = null },
        .at = 0,
        .ptr = &src_mem,
        .len = src_mem.len,
        .seq = PassSeq.from(1),
        .gen = 1,
        .origin = .{ .pool = 0 },
    };
    var tensor: storage.Tensor = .{
        .store = &store,
        .offset = 0,
        .dtype = .uint8,
        .ndim = 1,
        .shape = .{ 256, 0, 0, 0, 0, 0, 0, 0 },
        .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
        .live = true,
        .gen = 1,
    };
    var why: ?[]const u8 = null;
    const Hooks = struct {
        pub fn done(_: @This()) PassSeq {
            return PassSeq.from(1);
        }
        pub fn sync(_: @This()) storage.Error!void {}
        pub fn untrackPeak(_: @This(), _: *storage.Store) void {}
        pub fn dropStore(_: @This(), old: *storage.Store) void {
            gpa.destroy(old);
        }
    };
    try storage.MappedStorage.moveToMappedSlice(&tensor, .{ .why = &why }, &fake_slab, 0, true, Hooks{});
    // SUSHI_MEM_GUARD>=1 catches use_after_free, like wrapMappedSlice.
    try t.expect(timeline.guardFaultCount() >= 1);
}
