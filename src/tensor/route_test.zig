//! Parity and contract tests for `src/tensor/route.zig` (each Cooler op against the MLX op it replaces).

const std = @import("std");
const mlx = @import("../mlx.zig");
const device = @import("sushi_device");
const route = @import("route.zig");
const core = @import("core.zig");
const ops = @import("ops.zig");
const stock = @import("stock.zig");
const sorting = @import("sort.zig");
const scan = @import("scan.zig");
const random = @import("random.zig");
const quantized = @import("quantized.zig");
const gather_mm = @import("gather_mm.zig");
const attention = @import("attention.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const V = mlx.mlx_vector_array;
const gpa = std.heap.c_allocator;

// ── Tests: each op against the MLX op it replaces ──

const t_std = std.testing;

/// Host data as an MLX array.
fn hostArray(comptime T: type, values: []const T, dims: []const c_int, dtype: mlx.mlx_dtype) A {
    return mlx.raw.mlx_array_new_data(values.ptr, dims.ptr, @intCast(dims.len), dtype);
}

test "a pipeline made after the seal fails the test that made it, by its name, unless the test said it means to make one" {
    var buf: [512]u8 = undefined;
    core.noteLate("sushi_k_first");
    core.noteLate("sushi_k_second");
    var w = std.Io.Writer.fixed(&buf);
    try std.testing.expect(route.leftByTest(&w, route.test_hooks.holdsPtr().*, 0));
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), " 2 pipeline(s) compiled after the seal, the first sushi_k_first ") != null);
    // Said ahead, with its reason: nothing is left.
    route.allowLatePipelines("this test makes a kernel of a new shape after the seal");
    core.noteLate("sushi_k_third");
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expect(!route.leftByTest(&w, route.test_hooks.holdsPtr().*, 0));
    // The allowance ended with that test.
    core.noteLate("sushi_k_fourth");
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expect(route.leftByTest(&w, route.test_hooks.holdsPtr().*, 0));
    // A load that sealed with no warm makes its pipelines in its requests, while it lives; a load of the test
    // process's that did so before this test is set aside for it.
    const lights = core.warmSkippedLoads();
    defer core.setWarmSkippedForTest(lights);
    core.setWarmSkippedForTest(0);
    route.warmSkipped();
    route.warmSkipped();
    core.noteLate("sushi_k_fifth");
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expect(!route.leftByTest(&w, route.test_hooks.holdsPtr().*, 2));
    route.warmSkippedEnd();
    core.noteLate("sushi_k_sixth");
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expect(!route.leftByTest(&w, route.test_hooks.holdsPtr().*, 1));
    route.warmSkippedEnd();
    core.noteLate("sushi_k_seventh");
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expect(route.leftByTest(&w, route.test_hooks.holdsPtr().*, 0));
    core.late_names.clear();
}

test "leftByTest catches and resets leaked warm-skipped loads and dry_makes, and takeLateUnallowed returns an owned first name" {
    var buf: [512]u8 = undefined;
    const lights_before = core.warmSkippedLoads();
    defer core.setWarmSkippedForTest(lights_before);
    core.setWarmSkippedForTest(0);

    // B1: takeLateUnallowed must not alias global late_first_buf after resetting late_unallowed.
    core.noteLate("sushi_k_owned");
    const taken = core.takeLateUnallowed().?;
    core.noteLate("sushi_k_clobbered_by_other_thread");
    try std.testing.expectEqualStrings("sushi_k_owned", taken.first());
    _ = core.takeLateUnallowed();

    // B2: a test that leaks warmSkipped() without warmSkippedEnd() must be reported AND reset by leftByTest so
    // subsequent tests do not have the late-compile guard silently disarmed.
    route.warmSkipped();
    var w = std.Io.Writer.fixed(&buf);
    try std.testing.expect(route.leftByTest(&w, route.test_hooks.holdsPtr().*, 0));
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), " 1 warm-skipped load(s) open;") != null);
    try std.testing.expectEqual(@as(usize, 0), route.warmSkippedLoads());
    core.noteLate("sushi_k_after_leaked_light");
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expect(route.leftByTest(&w, route.test_hooks.holdsPtr().*, 0));

    // Nit 2: core.dry_makes left set must be reported AND cleared by leftByTest.
    core.dry_makes = true;
    w = std.Io.Writer.fixed(&buf);
    try std.testing.expect(route.leftByTest(&w, route.test_hooks.holdsPtr().*, 0));
    try std.testing.expect(!core.dry_makes);
    core.late_names.clear();
}

test "leftByTest resets every leaked global flag even when the report buffer overflows" {
    const holds_before = route.test_hooks.holdsPtr().*;
    const active_before = route.active;
    const depth_before = route.test_hooks.depthPtr().*;
    const sealed_before = core.sealed;
    const own_before = route.own_weights;
    const gate_before = core.poolGate();
    const lights_before = core.warmSkippedLoads();
    const dry_before = core.dry_makes;
    defer {
        route.test_hooks.holdsPtr().* = holds_before;
        route.active = active_before;
        route.test_hooks.depthPtr().* = depth_before;
        core.sealed = sealed_before;
        route.own_weights = own_before;
        core.gatePool(gate_before);
        core.fault.disarm();
        core.setWarmSkippedForTest(lights_before);
        core.dry_makes = dry_before;
        _ = core.takeLateUnallowed();
        core.late_names.clear();
    }

    // Phase 1: holds > kept overflows a 16-byte buffer at the very first write; every later flag must still clear.
    var tiny: [16]u8 = undefined;
    route.test_hooks.holdsPtr().* = holds_before + 1;
    route.test_hooks.depthPtr().* = 1;
    route.own_weights = true;
    core.gatePool(.refuse);
    core.fault.arm(1);
    core.setWarmSkippedForTest(0);
    route.warmSkipped();
    core.dry_makes = true;
    core.noteLate("sushi_k_overflow_1");
    var w = std.Io.Writer.fixed(&tiny);
    try std.testing.expect(route.leftByTest(&w, holds_before, 0));
    try std.testing.expectEqual(@as(usize, 0), route.test_hooks.depthPtr().*);
    try std.testing.expect(!route.own_weights);
    try std.testing.expectEqual(core.PoolGate.open, core.poolGate());
    try std.testing.expect(!core.fault.armed());
    try std.testing.expectEqual(@as(usize, 0), route.warmSkippedLoads());
    try std.testing.expect(!core.dry_makes);
    try std.testing.expect(core.takeLateUnallowed() == null);

    // Phase 2: holds == 0 with active forward scope + sealed + dry_makes + late pipeline also overflows 16 bytes.
    route.test_hooks.holdsPtr().* = 0;
    route.active = true;
    core.sealed = true;
    core.dry_makes = true;
    core.noteLate("sushi_k_overflow_2");
    w = std.Io.Writer.fixed(&tiny);
    try std.testing.expect(route.leftByTest(&w, 0, 0));
    try std.testing.expect(!route.active);
    try std.testing.expect(!core.sealed);
    try std.testing.expect(!core.dry_makes);
    try std.testing.expect(core.takeLateUnallowed() == null);
}

test "late_names copy and snapshot do not alias shared mutable storage across noteLate and clear" {
    defer {
        _ = core.takeLateUnallowed();
        core.late_names.clear();
    }
    core.late_names.clear();
    core.noteLate("sushi_k_snap_first");
    const snap = core.late_names.snapshot();
    var copied_buf: [64]u8 = undefined;
    const copied = core.late_names.copy(&copied_buf);
    var tiny_buf: [8]u8 = undefined;
    const truncated = core.late_names.copy(&tiny_buf);

    core.late_names.clear();
    core.noteLate("sushi_k_overwritten_by_peer");

    try std.testing.expectEqualStrings("sushi_k_snap_first\n", snap.slice());
    try std.testing.expectEqualStrings("sushi_k_snap_first\n", copied);
    try std.testing.expectEqualStrings("sushi_k_", truncated);

    var fmt_buf: [64]u8 = undefined;
    const formatted = try std.fmt.bufPrint(&fmt_buf, "{f}", .{snap});
    try std.testing.expectEqualStrings("sushi_k_snap_first\n", formatted);
}

test "an engine reshape of a strided view is a view where MLX's is, with MLX's strides and bytes, and copies only where MLX copies" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    const vals = ramp(f32, 256, 10, -5);
    const host = hostArray(f32, &vals, &.{ 4, 8, 8 }, .float32);
    defer _ = mlx.mlx_array_free(host);
    // [4, 6, 8] of [4, 8, 8]: its last two axes are one run, the first is not joined to them.
    for ([_][]const c_int{ &.{ 4, 6, 2, 4 }, &.{ 4, 48 }, &.{ 4, 1, 6, 8 }, &.{ 24, 8 }, &.{192} }) |dims| {
        var strides: [2][8]usize = undefined;
        var bytes: [2][192]f32 = undefined;
        var dispatched: u64 = 0;
        for ([_]S{ gpu, core.stream() }, 0..) |s, arm| {
            var src: A = .{};
            defer _ = mlx.mlx_array_free(src);
            try mlx.check(mlx.mlx_contiguous(&src, host, false, s));
            try mlx.check(mlx.mlx_array_eval(src));
            var view: A = .{};
            defer _ = mlx.mlx_array_free(view);
            try mlx.check(mlx.mlx_slice(&view, src, &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ 4, 7, 8 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            const d0 = core.stats().dispatches;
            var r: A = .{};
            defer _ = mlx.mlx_array_free(r);
            try mlx.check(mlx.mlx_reshape(&r, view, dims.ptr, dims.len, s));
            if (arm == 1) dispatched = core.stats().dispatches - d0;
            try mlx.check(mlx.mlx_array_eval(r));
            @memcpy(strides[arm][0..dims.len], mlx.mlx_array_strides(r)[0..dims.len]);
            var c: A = .{};
            defer _ = mlx.mlx_array_free(c);
            try mlx.check(mlx.mlx_contiguous(&c, r, false, s));
            try mlx.check(mlx.mlx_array_eval(c));
            @memcpy(&bytes[arm], mlx.mlx_array_data_float32(c).?[0..192]);
        }
        try t_std.expectEqualSlices(usize, strides[0][0..dims.len], strides[1][0..dims.len]);
        try t_std.expectEqualSlices(f32, &bytes[0], &bytes[1]);
        // A view where MLX's strides are not row-major ones: no copy was made.
        var row_major = true;
        var stride: usize = 1;
        var axis = dims.len;
        while (axis > 0) {
            axis -= 1;
            if (dims[axis] != 1 and strides[0][axis] != stride) row_major = false;
            stride *= @intCast(dims[axis]);
        }
        if (!row_major) try t_std.expectEqual(@as(u64, 0), dispatched);
    }
}

test "an engine concatenate of two to four parts is one dispatch with MLX's bytes, along every axis" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    const va = ramp(u16, 2 * 3 * 4, 7, 3);
    const vb = ramp(u16, 4 * 3 * 4, 11, 5);
    for ([_]c_int{ 0, 1, 2, -1 }) |axis| {
        // Part shapes that differ only along `axis`.
        var sa = [_]c_int{ 2, 3, 4 };
        var sb = [_]c_int{ 2, 3, 4 };
        const ax: usize = @intCast(if (axis < 0) axis + 3 else axis);
        sb[ax] = sa[ax] + 2;
        var na: usize = 1;
        var nb: usize = 1;
        for (sa, sb) |x, y| {
            na *= @intCast(x);
            nb *= @intCast(y);
        }
        var bytes: [2][256]u16 = undefined;
        var n: usize = 0;
        var dispatched: u64 = 0;
        for ([_]S{ gpu, core.stream() }, 0..) |s, arm| {
            const ha = hostArray(u16, va[0..na], &sa, .bfloat16);
            defer _ = mlx.mlx_array_free(ha);
            const hb = hostArray(u16, vb[0..nb], &sb, .bfloat16);
            defer _ = mlx.mlx_array_free(hb);
            var a: A = .{};
            defer _ = mlx.mlx_array_free(a);
            var b: A = .{};
            defer _ = mlx.mlx_array_free(b);
            try mlx.check(mlx.mlx_contiguous(&a, ha, false, s));
            try mlx.check(mlx.mlx_contiguous(&b, hb, false, s));
            try mlx.check(mlx.mlx_array_eval(a));
            try mlx.check(mlx.mlx_array_eval(b));
            const d0 = core.stats().dispatches;
            const vec = mlx.mlx_vector_array_new_data(&[_]A{ a, b }, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            var c: A = .{};
            defer _ = mlx.mlx_array_free(c);
            try mlx.check(mlx.mlx_concatenate_axis(&c, vec, axis, s));
            if (arm == 1) dispatched = core.stats().dispatches - d0;
            try mlx.check(mlx.mlx_array_eval(c));
            n = mlx.mlx_array_size(c);
            @memcpy(bytes[arm][0..n], mlx.mlx_array_data_uint16(c).?[0..n]);
        }
        try t_std.expectEqualSlices(u16, bytes[0][0..n], bytes[1][0..n]);
        try t_std.expectEqual(@as(u64, 1), dispatched);
    }
}

test "an engine concatenate of three to sixteen unequal parts is one dispatch with MLX's bytes" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    const vals = ramp(u16, 2048, 13, 1);
    for (3..17) |count| for ([_]c_int{ 0, 1, 2 }) |axis| {
        const ax: usize = @intCast(axis);
        var shapes: [16][3]c_int = undefined;
        var total: usize = 0;
        for (0..count) |i| {
            shapes[i] = .{ 2, 3, 4 };
            shapes[i][ax] = @intCast(i + 1);
            total += @intCast(shapes[i][0] * shapes[i][1] * shapes[i][2]);
        }
        var bytes: [2][2048]u16 = undefined;
        var dispatched: u64 = 0;
        for ([_]S{ gpu, core.stream() }, 0..) |s, arm| {
            var parts: [16]A = undefined;
            var off: usize = 0;
            for (0..count) |i| {
                const n: usize = @intCast(shapes[i][0] * shapes[i][1] * shapes[i][2]);
                const h = hostArray(u16, vals[off .. off + n], &shapes[i], .bfloat16);
                defer _ = mlx.mlx_array_free(h);
                off += n;
                parts[i] = .{};
                try mlx.check(mlx.mlx_contiguous(&parts[i], h, false, s));
                try mlx.check(mlx.mlx_array_eval(parts[i]));
            }
            defer for (parts[0..count]) |x| {
                _ = mlx.mlx_array_free(x);
            };
            const vec = mlx.mlx_vector_array_new_data(&parts, count);
            defer _ = mlx.mlx_vector_array_free(vec);
            const d0 = core.stats().dispatches;
            var c: A = .{};
            defer _ = mlx.mlx_array_free(c);
            try mlx.check(mlx.mlx_concatenate_axis(&c, vec, axis, s));
            if (arm == 1) dispatched = core.stats().dispatches - d0;
            try mlx.check(mlx.mlx_array_eval(c));
            @memcpy(bytes[arm][0..total], mlx.mlx_array_data_uint16(c).?[0..total]);
        }
        try t_std.expectEqualSlices(u16, bytes[0][0..total], bytes[1][0..total]);
        try t_std.expectEqual(@as(u64, 1), dispatched);
    };
}

test "a host read of an array waits for the pass that wrote it, not for a later pass that only reads it" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    try core.sync();
    const vals = [_]f32{ 1, 2, 3, 4 };
    const host = mlx.mlx_array_new_data(&vals, &[_]c_int{4}, 1, .float32);
    defer _ = mlx.mlx_array_free(host);
    var x: A = .{};
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_add(&x, host, host, core.stream()));
    try mlx.check(mlx.mlx_array_eval(x));
    // A pass that reads `x` and is still open: the bytes `x` holds are already there.
    var y: A = .{};
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_multiply(&y, x, x, core.stream()));
    const before = core.stats().waits;
    const got = mlx.mlx_array_data_float32(x) orelse return error.TestUnexpectedResult;
    try t_std.expectEqualSlices(f32, &.{ 2, 4, 6, 8 }, got[0..4]);
    try t_std.expectEqual(before, core.stats().waits);
    // A read of `y` waits for the pass that writes it.
    const gy = mlx.mlx_array_data_float32(y) orelse return error.TestUnexpectedResult;
    try t_std.expectEqualSlices(f32, &.{ 4, 16, 36, 64 }, gy[0..4]);
    try t_std.expect(core.stats().waits > before);
}

test "work built while the GPU is idle is handed over early, in steps that double, and gives the same value" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    try core.sync();
    const before = core.stats();
    const one = [_]f32{1};
    const host = mlx.mlx_array_new_data(&one, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(host);
    var sum: A = .{};
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, host, host, core.stream()));
    for (0..200) |_| {
        var next: A = .{};
        try mlx.check(mlx.mlx_add(&next, sum, host, core.stream()));
        _ = mlx.mlx_array_free(sum);
        sum = next;
    }
    // Nothing waited, yet the GPU has been given passes; far fewer than the dispatches, since each step doubles.
    const kicks = core.stats().kicks - before.kicks;
    try t_std.expect(kicks >= 1 and kicks <= 8);
    try t_std.expectEqual(before.waits, core.stats().waits);
    var value: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&value, sum));
    try t_std.expectEqual(@as(f32, 202), value);
}

test "once a burst's first pass is handed over, the passes after it follow while the GPU still runs it" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    try core.sync();
    const one = [_]f32{1};
    const host = mlx.mlx_array_new_data(&one, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(host);
    var wide: A = .{};
    defer _ = mlx.mlx_array_free(wide);
    try mlx.check(mlx.mlx_zeros(&wide, &[_]c_int{1 << 25}, 1, .float32, core.stream()));
    try core.sync();
    const before = core.stats();
    // Four long dispatches go first, so the GPU is busy while the short ones behind them are built.
    for (0..4) |_| {
        var next: A = .{};
        try mlx.check(mlx.mlx_add(&next, wide, host, core.stream()));
        _ = mlx.mlx_array_free(wide);
        wide = next;
    }
    var sum: A = .{};
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, host, host, core.stream()));
    for (0..200) |_| {
        var next: A = .{};
        try mlx.check(mlx.mlx_add(&next, sum, host, core.stream()));
        _ = mlx.mlx_array_free(sum);
        sum = next;
    }
    // Handed over by the dispatch count or, as each 128 MB `wide` freed in the pass passes the freed cap, by bytes.
    const after = core.stats();
    try t_std.expect((after.kicks - before.kicks) + (after.freed_kicks - before.freed_kicks) >= 4);
    try t_std.expectEqual(before.waits, core.stats().waits);
    var value: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&value, sum));
    try t_std.expectEqual(@as(f32, 202), value);
}

test "close ends the pass an op of ours left open" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const one = [_]f32{1};
    const host = mlx.mlx_array_new_data(&one, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(host);
    var sum: A = .{};
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, host, host, core.stream()));
    try t_std.expect(!core.idle());
    core.close();
    try t_std.expect(core.idle());
    var first: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&first, sum));
    try t_std.expectEqual(@as(f32, 2), first);
}

fn decodeFloatElem(dt: mlx.mlx_dtype, bytes: []const u8, idx: usize) f32 {
    return switch (dt) {
        .float32 => @bitCast(std.mem.bytesToValue(u32, bytes[idx * 4 ..][0..4])),
        .float16 => @floatCast(@as(f16, @bitCast(std.mem.bytesToValue(u16, bytes[idx * 2 ..][0..2])))),
        .bfloat16 => @bitCast(@as(u32, std.mem.bytesToValue(u16, bytes[idx * 2 ..][0..2])) << 16),
        else => unreachable,
    };
}

/// On non-NAX GPUs asserts byte-exact equality with MLX. On M5 NAX GPUs (`matrix_g17`), where Sushi Cooler
/// intentionally upgrades small-M BF16/FP16/quantized products to Split-K NAX while MLX stays on SIMD/unsplit
/// kernels, asserts exact dtype/shape plus tight numerical parity (within reduction-order ULP bounds).
fn expectArraysEqualOrCloseNax(want_arr: A, got_arr: A) !void {
    const dt = mlx.mlx_array_dtype(want_arr);
    try t_std.expectEqual(dt, mlx.mlx_array_dtype(got_arr));
    try t_std.expectEqualSlices(c_int, mlx.getShape(want_arr), mlx.getShape(got_arr));
    const elems = mlx.mlx_array_size(want_arr);
    const nb = elems * mlx.mlx_array_itemsize(want_arr);
    if (nb == 0) return;
    const wb = mlx.mlx_array_data_uint8(want_arr).?[0..nb];
    const gb = mlx.mlx_array_data_uint8(got_arr).?[0..nb];
    if (!@import("matmul.zig").matrixUnits() or (dt != .bfloat16 and dt != .float16 and dt != .float32)) {
        try t_std.expectEqualSlices(u8, wb, gb);
        return;
    }
    var max_mag: f32 = 0;
    for (0..elems) |i| {
        const w = decodeFloatElem(dt, wb, i);
        if (std.math.isFinite(w)) max_mag = @max(max_mag, @abs(w));
    }
    // Tight ULP bounds (Cooler Split-K NAX reduces in FP32 while MLX's SIMD split-K baseline reduces in T,
    // which introduces up to ~2 BF16 ULP of truncation drift on MLX's reference output).
    const rtol: f32 = switch (dt) {
        .bfloat16 => 0.012,
        .float16 => 0.002,
        .float32 => 1e-4,
        else => unreachable,
    };
    const atol: f32 = switch (dt) {
        .bfloat16 => 0.02,
        .float16 => 0.002,
        .float32 => 1e-4,
        else => unreachable,
    };
    const limit = atol + rtol * max_mag;
    var worst_diff: f32 = 0;
    var worst_want: f32 = 0;
    var worst_got: f32 = 0;
    var ok = true;
    for (0..elems) |i| {
        const w = decodeFloatElem(dt, wb, i);
        const g = decodeFloatElem(dt, gb, i);
        if (std.math.isNan(w) and std.math.isNan(g)) continue;
        if (!std.math.isFinite(g) and w == g) continue;
        const d = @abs(w - g);
        if (!(d <= limit)) {
            ok = false;
            if (!(d <= worst_diff)) {
                worst_diff = d;
                worst_want = w;
                worst_got = g;
            }
        }
    }
    errdefer std.debug.print("expectArraysEqualOrCloseNax ({s}) worst diff {e:.3} (want {e:.3}, got {e:.3}) > limit {e:.3} (max_mag {e:.3})\n", .{ @tagName(dt), worst_diff, worst_want, worst_got, limit, max_mag });
    try t_std.expect(ok);
}

fn expectSameOrCloseNax(comptime build: anytype, inputs: []const A) !void {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);

    var results: [2]A = .{ .{}, .{} };
    defer for (results) |r| {
        if (r.ctx != null) _ = mlx.mlx_array_free(r);
    };
    for ([_]S{ gpu, core.stream() }, 0..) |s, which| {
        const built = try build(s, inputs);
        defer _ = mlx.mlx_array_free(built);
        try mlx.check(mlx.mlx_contiguous(&results[which], built, false, s));
        try mlx.check(mlx.mlx_array_eval(results[which]));
    }
    try t_std.expect(!core.isOurs(results[0]));
    try t_std.expect(core.isOurs(results[1]));
    try expectArraysEqualOrCloseNax(results[0], results[1]);
}

/// Runs `build` on MLX and on the engine over the same MLX inputs and holds the two results to one dtype, one shape
/// and the same bytes.
fn expectSame(comptime build: anytype, inputs: []const A) !void {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);

    var results: [2]A = .{ .{}, .{} };
    defer for (results) |r| {
        if (r.ctx != null) _ = mlx.mlx_array_free(r);
    };
    for ([_]S{ gpu, core.stream() }, 0..) |s, which| {
        const built = try build(s, inputs);
        defer _ = mlx.mlx_array_free(built);
        try mlx.check(mlx.mlx_contiguous(&results[which], built, false, s));
        try mlx.check(mlx.mlx_array_eval(results[which]));
    }
    try t_std.expect(!core.isOurs(results[0]));
    try t_std.expect(core.isOurs(results[1]));
    try t_std.expectEqual(mlx.mlx_array_dtype(results[0]), mlx.mlx_array_dtype(results[1]));
    try t_std.expectEqualSlices(c_int, mlx.getShape(results[0]), mlx.getShape(results[1]));
    const n = mlx.mlx_array_size(results[0]) * mlx.mlx_array_itemsize(results[0]);
    if (n == 0) return;
    try t_std.expectEqualSlices(u8, mlx.mlx_array_data_uint8(results[0]).?[0..n], mlx.mlx_array_data_uint8(results[1]).?[0..n]);
}

fn ramp(comptime T: type, comptime n: usize, scale: f32, shift: f32) [n]T {
    var out: [n]T = undefined;
    var state: u32 = 0x9e3779b9;
    for (&out) |*v| {
        state = state *% 1664525 +% 1013904223;
        const unit = @as(f32, @floatFromInt(state >> 8)) / 16777216.0;
        const x = unit * scale + shift;
        v.* = switch (@typeInfo(T)) {
            .float => @floatCast(x),
            else => @intFromFloat(x),
        };
    }
    return out;
}

test "engine views give MLX's shapes and bytes: reshape, transpose, slice, squeeze, expand, broadcast, casts" {
    const data_f = ramp(f32, 120, 8, -4);
    const x = hostArray(f32, &data_f, &.{ 2, 3, 4, 5 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    const Build = struct {
        fn reshape(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_reshape(&o, in[0], &[_]c_int{ 6, -1, 5 }, 3, s));
            return o;
        }
        fn transposeThenReshape(s: S, in: []const A) !A {
            var turned: A = .{};
            defer _ = mlx.mlx_array_free(turned);
            try mlx.check(mlx.mlx_transpose_axes(&turned, in[0], &[_]c_int{ 3, 1, 0, 2 }, 4, s));
            var o: A = .{};
            try mlx.check(mlx.mlx_reshape(&o, turned, &[_]c_int{ 15, 8 }, 2, s));
            return o;
        }
        fn slice(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_slice(&o, in[0], &[_]c_int{ 1, 0, 1, -4 }, 4, &[_]c_int{ 2, 3, 4, 5 }, 4, &[_]c_int{ 1, 2, 1, 2 }, 4, s));
            return o;
        }
        fn squeezeExpand(s: S, in: []const A) !A {
            var cut: A = .{};
            defer _ = mlx.mlx_array_free(cut);
            try mlx.check(mlx.mlx_slice(&cut, in[0], &[_]c_int{ 0, 1, 0, 0 }, 4, &[_]c_int{ 2, 2, 4, 5 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            var flat: A = .{};
            defer _ = mlx.mlx_array_free(flat);
            try mlx.check(mlx.mlx_squeeze(&flat, cut, s));
            var o: A = .{};
            try mlx.check(mlx.mlx_expand_dims(&o, flat, 1, s));
            return o;
        }
        fn broadcast(s: S, in: []const A) !A {
            var row: A = .{};
            defer _ = mlx.mlx_array_free(row);
            try mlx.check(mlx.mlx_slice(&row, in[0], &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, 1, 4, 5 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            var o: A = .{};
            try mlx.check(mlx.mlx_broadcast_to(&o, row, &[_]c_int{ 3, 2, 4, 5 }, 4, s));
            return o;
        }
        fn castToBf16(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_astype(&o, in[0], .bfloat16, s));
            return o;
        }
        fn castToInt(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_astype(&o, in[0], .int32, s));
            return o;
        }
        fn viewBytes(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_view(&o, in[0], .uint16, s));
            return o;
        }
    };
    inline for (.{ Build.reshape, Build.transposeThenReshape, Build.slice, Build.squeezeExpand, Build.broadcast, Build.castToBf16, Build.castToInt, Build.viewBytes }) |build| {
        try expectSame(build, &.{x});
    }
}

test "engine arithmetic, comparisons, where and reductions give MLX's bytes" {
    const data_a = ramp(f32, 60, 6, -3);
    const data_b = ramp(f32, 5, 2, 0.5);
    const a = hostArray(f32, &data_a, &.{ 3, 4, 5 }, .float32);
    defer _ = mlx.mlx_array_free(a);
    const b = hostArray(f32, &data_b, &.{5}, .float32);
    defer _ = mlx.mlx_array_free(b);
    const Build = struct {
        fn of(comptime f: anytype) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var o: A = .{};
                    try mlx.check(f(&o, in[0], in[1], s));
                    return o;
                }
            }.build;
        }
        fn of1(comptime f: anytype) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var o: A = .{};
                    try mlx.check(f(&o, in[0], s));
                    return o;
                }
            }.build;
        }
        fn pick(s: S, in: []const A) !A {
            var cond: A = .{};
            defer _ = mlx.mlx_array_free(cond);
            try mlx.check(mlx.mlx_less(&cond, in[0], in[1], s));
            var o: A = .{};
            try mlx.check(mlx.mlx_where(&o, cond, in[0], in[1], s));
            return o;
        }
        fn sumMid(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_sum_axis(&o, in[0], 1, true, s));
            return o;
        }
        fn maxLast(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_max_axis(&o, in[0], -1, false, s));
            return o;
        }
    };
    inline for (.{ mlx.mlx_add, mlx.mlx_subtract, mlx.mlx_multiply, mlx.mlx_divide, mlx.mlx_maximum, mlx.mlx_minimum, mlx.mlx_less, mlx.mlx_greater_equal, mlx.mlx_equal }) |f| {
        try expectSame(Build.of(f), &.{ a, b });
    }
    inline for (.{ mlx.mlx_exp, mlx.mlx_sigmoid, mlx.mlx_square, mlx.mlx_floor }) |f| {
        try expectSame(Build.of1(f), &.{a});
    }
    inline for (.{ mlx.mlx_sqrt, mlx.mlx_rsqrt }) |f| {
        try expectSame(Build.of1(f), &.{b});
    }
    try expectSame(Build.pick, &.{ a, b });
    try expectSame(Build.sumMid, &.{a});
    try expectSame(Build.maxLast, &.{a});
}

test "a round's verdict on the engine is MLX's: each row's argmax over a vocabulary with masked ids" {
    try mlx.requireGpu();
    const Build = struct {
        fn build(s: S, in: []const A) anyerror!A {
            const ninf = mlx.mlx_array_new_float(-std.math.inf(f32));
            defer _ = mlx.mlx_array_free(ninf);
            var masked: A = .{};
            defer _ = mlx.mlx_array_free(masked);
            try mlx.check(mlx.mlx_where(&masked, in[1], ninf, in[0], s));
            var o: A = .{};
            try mlx.check(mlx.mlx_argmax_axis(&o, masked, 2, false, s));
            return o;
        }
    };
    const vocab = 70000;
    const values = ramp(f32, 5 * vocab, 6, -3);
    // The largest value of every row is masked, so the verdict is not the plain argmax.
    var mask: [vocab]bool = @splat(false);
    for (0..5) |r| mask[std.mem.indexOfMax(f32, values[r * vocab ..][0..vocab])] = true;
    const logits = hostArray(f32, &values, &.{ 1, 5, vocab }, .float32);
    defer _ = mlx.mlx_array_free(logits);
    const flags = hostArray(bool, &mask, &.{vocab}, .bool_);
    defer _ = mlx.mlx_array_free(flags);
    try expectSame(Build.build, &.{ logits, flags });
}

test "engine sum, max, mean and argmax give MLX's bytes under each of MLX's reduction plans" {
    try mlx.requireGpu();
    const Build = struct {
        fn over(comptime f: anytype, comptime axis: c_int, comptime keep: bool) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var o: A = .{};
                    try mlx.check(f(&o, in[0], axis, keep, s));
                    return o;
                }
            }.build;
        }
        /// The reduction over the first axis of the transposed input: memory does not run along any axis order.
        fn turned(comptime f: anytype) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var t: A = .{};
                    defer _ = mlx.mlx_array_free(t);
                    try mlx.check(mlx.mlx_transpose(&t, in[0], s));
                    var o: A = .{};
                    try mlx.check(f(&o, t, 0, false, s));
                    return o;
                }
            }.build;
        }
    };
    const values = ramp(f32, 5 * 70000, 6, -3);
    // { shape, axis }: a short row, a row of many outputs, a long row, a short column, a long thin column, a
    // column in two passes, a column in one, a whole vector short and long, an inner axis of three.
    const Case = struct { shape: []const c_int, axis: c_int };
    const cases = [_]Case{
        .{ .shape = &.{ 10, 40 }, .axis = -1 },
        .{ .shape = &.{ 64, 200 }, .axis = -1 },
        .{ .shape = &.{ 4, 4096 }, .axis = -1 },
        .{ .shape = &.{ 5, 20, 7 }, .axis = 1 },
        .{ .shape = &.{ 2000, 8 }, .axis = 0 },
        .{ .shape = &.{ 3, 700, 9 }, .axis = 1 },
        .{ .shape = &.{ 100, 64 }, .axis = 0 },
        .{ .shape = &.{300}, .axis = 0 },
        .{ .shape = &.{5000}, .axis = 0 },
        .{ .shape = &.{ 6, 3, 50 }, .axis = 1 },
    };
    inline for (cases) |case| {
        var n: usize = 1;
        for (case.shape) |d| n *= @intCast(d);
        const x32 = hostArray(f32, values[0..n], case.shape, .float32);
        defer _ = mlx.mlx_array_free(x32);
        const x16 = try castByMlx(x32, .bfloat16);
        defer _ = mlx.mlx_array_free(x16);
        inline for (.{ mlx.mlx_sum_axis, mlx.mlx_max_axis, mlx.mlx_argmax_axis }) |f| {
            try expectSame(Build.over(f, case.axis, true), &.{x32});
            try expectSame(Build.over(f, case.axis, false), &.{x16});
            if (case.shape.len == 2) try expectSame(Build.turned(f), &.{x32});
        }
        try expectSame(Build.over(mlx.mlx_mean_axis, case.axis, true), &.{x32});
    }
    // A row per draft over a vocabulary.
    const vocab = hostArray(f32, &values, &.{ 5, 70000 }, .float32);
    defer _ = mlx.mlx_array_free(vocab);
    try expectSame(Build.over(mlx.mlx_argmax_axis, -1, false), &.{vocab});
    try expectSame(Build.over(mlx.mlx_max_axis, -1, false), &.{vocab});
}

test "engine concatenate, take, slice update, arange and zeros give MLX's bytes" {
    const data_a = ramp(u16, 48, 60000, 0);
    const data_b = ramp(u16, 16, 60000, 0);
    const picks = [_]i32{ 2, 0, 5, 5, 1, 3 };
    const a = hostArray(u16, &data_a, &.{ 6, 8 }, .bfloat16);
    defer _ = mlx.mlx_array_free(a);
    const b = hostArray(u16, &data_b, &.{ 2, 8 }, .bfloat16);
    defer _ = mlx.mlx_array_free(b);
    const idx = hostArray(i32, &picks, &.{ 2, 3 }, .int32);
    defer _ = mlx.mlx_array_free(idx);
    const Build = struct {
        fn concat(s: S, in: []const A) !A {
            const v = mlx.mlx_vector_array_new_data(in.ptr, 2);
            defer _ = mlx.mlx_vector_array_free(v);
            var o: A = .{};
            try mlx.check(mlx.mlx_concatenate_axis(&o, v, 0, s));
            return o;
        }
        fn takeRows(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_take_axis(&o, in[0], in[2], 0, s));
            return o;
        }
        fn takeColumns(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_take_axis(&o, in[0], in[2], 1, s));
            return o;
        }
        fn writeRows(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_slice_update(&o, in[0], in[1], &[_]c_int{ 3, 0 }, 2, &[_]c_int{ 5, 8 }, 2, &[_]c_int{ 1, 1 }, 2, s));
            return o;
        }
        fn counting(s: S, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_arange(&o, 0, 4, 1, .int32, s));
            return o;
        }
        fn nothing(s: S, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_zeros(&o, &[_]c_int{ 3, 7 }, 2, .float16, s));
            return o;
        }
    };
    inline for (.{ Build.concat, Build.takeRows, Build.takeColumns, Build.writeRows, Build.counting, Build.nothing }) |build| {
        try expectSame(build, &.{ a, b, idx });
    }
}

test "engine arange gives MLX's bytes at fractional and negative steps in float32 and int32, in uint32, and refuses what MLX refuses" {
    try mlx.requireGpu();
    const Build = struct {
        var start: f64 = 0;
        var stop: f64 = 0;
        var step: f64 = 1;
        var dtype: mlx.mlx_dtype = .float32;
        fn ar(s: S, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_arange(&o, start, stop, step, dtype, s));
            return o;
        }
    };
    for ([_]mlx.mlx_dtype{ .float32, .int32 }) |dtype| for ([_]f64{ 0, 3, 7.5, -2.5, 1000, 123456.25 }) |start| for ([_]f64{ 1, 0.5, 0.1, 0.25, 1.0 / 3.0, 2.5, -0.75 }) |step| for ([_]f64{ 1, 2, 7, 100, 1000 }) |n| {
        Build.dtype = dtype;
        Build.start = start;
        Build.step = step;
        Build.stop = start + step * n - step * 0.5;
        try expectSame(Build.ar, &.{});
    };
    // uint32, the default indices of `gather_qmm`: a start and first step that have a uint32 value.
    Build.dtype = .uint32;
    for ([_]f64{ 0, 3, 7.5, 1000 }) |start| for ([_]f64{ 1, 0.5, 2.5 }) |step| for ([_]f64{ 1, 7, 100 }) |n| {
        Build.start = start;
        Build.step = step;
        Build.stop = start + step * n - step * 0.5;
        try expectSame(Build.ar, &.{});
    };
    // An infinite step toward the stop is one element, the start; away from it, none.
    Build.dtype = .float32;
    for ([_]f64{ std.math.inf(f64), -std.math.inf(f64) }) |step| {
        Build.start = 1.5;
        Build.stop = 9;
        Build.step = step;
        try expectSame(Build.ar, &.{});
    }
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);
    var said: [256]u8 = undefined;
    for ([_][3]f64{ .{ 0, 10, 0 }, .{ nan, 10, 1 }, .{ 0, nan, 1 }, .{ 0, 10, nan }, .{ -inf, 10, 1 }, .{ 0, inf, 1 }, .{ 0, 3e9, 1 } }) |args| {
        var o: A = .{};
        try t_std.expectError(error.MlxError, mlx.check(mlx.mlx_arange(&o, args[0], args[1], args[2], .float32, core.stream())));
        try t_std.expect(std.mem.startsWith(u8, mlx.takeError(&said).?, "[engine] arange: Arange"));
    }
    // An int32 range whose start or first step has no int32 value.
    for ([_][3]f64{ .{ 3e9, 3e9 + 5, 1 }, .{ 0, 5, 3e9 }, .{ -3e9, -3e9 + 5, 1 } }) |args| {
        var o: A = .{};
        try t_std.expectError(error.MlxError, mlx.check(mlx.mlx_arange(&o, args[0], args[1], args[2], .int32, core.stream())));
        try t_std.expect(mlx.takeErrorIf("ArangeOutOfRange"));
    }
}

test "a slice update leaves its base as it was" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const s = core.stream();
    const base_data = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const row = [_]f32{ 9, 9, 9 };
    const base = hostArray(f32, &base_data, &.{ 2, 3 }, .float32);
    defer _ = mlx.mlx_array_free(base);
    const update = hostArray(f32, &row, &.{ 1, 3 }, .float32);
    defer _ = mlx.mlx_array_free(update);
    var ours: A = .{};
    defer _ = mlx.mlx_array_free(ours);
    try mlx.check(mlx.mlx_astype(&ours, base, .float32, s));
    var written: A = .{};
    defer _ = mlx.mlx_array_free(written);
    try mlx.check(mlx.mlx_slice_update(&written, ours, update, &[_]c_int{ 1, 0 }, 2, &[_]c_int{ 2, 3 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    try mlx.check(mlx.mlx_array_eval(written));
    try t_std.expectEqualSlices(f32, &.{ 1, 2, 3, 9, 9, 9 }, mlx.mlx_array_data_float32(written).?[0..6]);
    try t_std.expectEqualSlices(f32, &base_data, mlx.mlx_array_data_float32(ours).?[0..6]);
}

test "a slice update whose write was refused is still owed: the next read of the result writes it" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const s = core.stream();
    const base_data = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const row = [_]f32{ 9, 9, 9 };
    const base = hostArray(f32, &base_data, &.{ 2, 3 }, .float32);
    defer _ = mlx.mlx_array_free(base);
    const update = hostArray(f32, &row, &.{ 1, 3 }, .float32);
    defer _ = mlx.mlx_array_free(update);
    var ours: A = .{};
    defer _ = mlx.mlx_array_free(ours);
    try mlx.check(mlx.mlx_astype(&ours, base, .float32, s));
    try mlx.check(mlx.mlx_array_eval(ours));
    var written: A = .{};
    defer _ = mlx.mlx_array_free(written);
    try mlx.check(mlx.mlx_slice_update(&written, ours, update, &[_]c_int{ 1, 0 }, 2, &[_]c_int{ 2, 3 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    // The base is held, so the write needs a copy, and the pool refuses its buffer.
    core.fault.arm(1);
    const refused = mlx.check(mlx.mlx_array_eval(written));
    core.fault.disarm();
    try t_std.expectError(error.MlxError, refused);
    try t_std.expect(mlx.takeErrorIf("PoolOverBudget"));
    try mlx.check(mlx.mlx_array_eval(written));
    try t_std.expectEqualSlices(f32, &.{ 1, 2, 3, 9, 9, 9 }, mlx.mlx_array_data_float32(written).?[0..6]);
    try t_std.expectEqualSlices(f32, &base_data, mlx.mlx_array_data_float32(ours).?[0..6]);
}

test "a handle of the engine's is freed by the engine after the engine is switched off" {
    try mlx.requireGpu();
    const was = route.enabled;
    const was_active = route.active;
    route.enabled = true;
    route.active = true;
    const values = [_]f32{ 1, 2, 3 };
    const a = mlx.mlx_array_new_data(&values, &[_]c_int{3}, 1, .float32);
    route.active = was_active;
    route.enabled = false;
    defer route.enabled = was;
    try std.testing.expect(route.isOurs(a));
    // A cache may hold the handle past the switch; handing it to MLX's free would read memory MLX never made.
    try std.testing.expectEqual(@as(c_int, 0), mlx.mlx_array_free(a));
}

test "a custom kernel launched on the engine writes what it writes under MLX" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const source =
        \\uint i = thread_position_in_grid.x;
        \\out[i] = T(float(x[i]) * float(SCALE) + float(w[i % uint(w_shape[0])]) + bias);
        \\tail[i] = x_ndim + int(w_strides[0]);
    ;
    const names_in = [_][*:0]const u8{ "x", "w", "bias" };
    const names_out = [_][*:0]const u8{ "out", "tail" };
    const iv = mlx.mlx_vector_string_new_data(&names_in, names_in.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&names_out, names_out.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_test_engine_probe", iv, ov, source, "", true, false);
    defer _ = mlx.mlx_fast_metal_kernel_free(k);

    const xs = ramp(f32, 64, 10, -5);
    const ws = ramp(f32, 16, 3, 0);
    const few = ramp(f32, 4, 3, 0);
    const x = hostArray(f32, &xs, &.{ 8, 8 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    // A wide weight, a weight under 8 elements (the constant address space) and a transposed input (a copy first).
    for ([_]bool{ false, true }) |short| for ([_]bool{ false, true }) |turned| {
        const w = if (short) hostArray(f32, &few, &.{4}, .float32) else hostArray(f32, &ws, &.{16}, .float32);
        defer _ = mlx.mlx_array_free(w);
        var bytes: [2][2][64 * 4]u8 = undefined;
        for ([_]S{ gpu, core.stream() }, 0..) |s, which| {
            route.active = which == 1;
            defer route.active = false;
            var input: A = .{};
            defer _ = mlx.mlx_array_free(input);
            if (turned) try mlx.check(mlx.mlx_transpose(&input, x, s)) else try mlx.check(mlx.mlx_array_set(&input, x));
            const bias = mlx.mlx_array_new_float(0.25);
            defer _ = mlx.mlx_array_free(bias);
            const inputs = mlx.mlx_vector_array_new_data(&[_]A{ input, w, bias }, 3);
            defer _ = mlx.mlx_vector_array_free(inputs);
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{64}, 1, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{64}, 1, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SCALE", 3));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 64, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
            var outs = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(outs);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, k, inputs, cfg, s));
            for (0..2) |o| {
                var y: A = .{};
                defer _ = mlx.mlx_array_free(y);
                try mlx.check(mlx.mlx_vector_array_get(&y, outs, o));
                try mlx.check(mlx.mlx_array_eval(y));
                const n = mlx.mlx_array_size(y) * mlx.mlx_array_itemsize(y);
                @memcpy(bytes[which][o][0..n], mlx.mlx_array_data_uint8(y).?[0..n]);
                if (which == 1) try t_std.expectEqualSlices(u8, bytes[0][o][0..n], bytes[1][o][0..n]);
            }
        }
    };
}

test "a matmul whose batch axis broadcasts (one key head to several query heads) gives MLX's bytes on the engine" {
    const Build = struct {
        fn f(s: S, in: []const A) !A {
            var wide: A = .{};
            defer _ = mlx.mlx_array_free(wide);
            try mlx.check(mlx.mlx_expand_dims(&wide, in[1], 2, s));
            var turned: A = .{};
            defer _ = mlx.mlx_array_free(turned);
            try mlx.check(mlx.mlx_transpose_axes(&turned, wide, &[_]c_int{ 0, 1, 2, 4, 3 }, 5, s));
            var o: A = .{};
            try mlx.check(mlx.mlx_matmul(&o, in[0], turned, s));
            return o;
        }
    };
    const xs = ramp(f32, 2 * 4 * 9 * 256, 2, -1);
    const ys = ramp(f32, 2 * 256 * 9, 2, -1);
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    for ([_]c_int{ 64, 256 }) |dim| for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dt| {
        const a32 = hostArray(f32, xs[0..@intCast(2 * 4 * 9 * dim)], &.{ 1, 2, 4, 9, dim }, .float32);
        defer _ = mlx.mlx_array_free(a32);
        const b32 = hostArray(f32, ys[0..@intCast(2 * 9 * dim)], &.{ 1, 2, 9, dim }, .float32);
        defer _ = mlx.mlx_array_free(b32);
        var a: A = .{};
        defer _ = mlx.mlx_array_free(a);
        var b: A = .{};
        defer _ = mlx.mlx_array_free(b);
        try mlx.check(mlx.mlx_astype(&a, a32, dt, gpu));
        try mlx.check(mlx.mlx_astype(&b, b32, dt, gpu));
        try mlx.check(mlx.mlx_array_eval(a));
        try mlx.check(mlx.mlx_array_eval(b));
        try expectSame(Build.f, &.{ a, b });
    };
}

test "the full attention kernel gives MLX's bytes on the engine at head dimension 256 under a causal mask, keys sliced from a cache or not" {
    const g = try @import("matmul.zig").gpu();
    if (!g.nax) return error.SkipZigTest;
    const Build = struct {
        fn of(comptime forced: bool, comptime sliced: c_int) fn (S, []const A) anyerror!A {
            return struct {
                fn f(s: S, in: []const A) !A {
                    var k = in[1];
                    var v = in[2];
                    var ks: A = .{};
                    defer _ = mlx.mlx_array_free(ks);
                    var vs: A = .{};
                    defer _ = mlx.mlx_array_free(vs);
                    if (sliced > 0) {
                        const start = [_]c_int{ 0, 0, 0, 0 };
                        const stop = [_]c_int{ 1, 2, sliced, 256 };
                        const step = [_]c_int{ 1, 1, 1, 1 };
                        try mlx.check(mlx.mlx_slice(&ks, k, &start, 4, &stop, 4, &step, 4, s));
                        try mlx.check(mlx.mlx_slice(&vs, v, &start, 4, &stop, 4, &step, 4, s));
                        k = ks;
                        v = vs;
                    }
                    var o: A = .{};
                    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o, in[0], k, v, 0.0625, "causal", .{}, .{}, forced, s));
                    return o;
                }
            }.f;
        }
    };
    const vals = try t_std.allocator.alloc(f32, 24 * 1100 * 256);
    defer t_std.allocator.free(vals);
    const pattern = ramp(f32, 4099, 2, -1);
    for (vals, 0..) |*x, i| x.* = pattern[i % pattern.len];
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    const Case = struct { q_len: c_int, k_len: c_int };
    for ([_]Case{ .{ .q_len = 64, .k_len = 64 }, .{ .q_len = 100, .k_len = 100 }, .{ .q_len = 100, .k_len = 340 }, .{ .q_len = 1024, .k_len = 1024 } }) |c| {
        const q32 = hostArray(f32, vals[0..@intCast(24 * c.q_len * 256)], &.{ 1, 24, c.q_len, 256 }, .float32);
        defer _ = mlx.mlx_array_free(q32);
        const k32 = hostArray(f32, vals[5 .. 5 + @as(usize, @intCast(2 * c.k_len * 256))], &.{ 1, 2, c.k_len, 256 }, .float32);
        defer _ = mlx.mlx_array_free(k32);
        const v32 = hostArray(f32, vals[77 .. 77 + @as(usize, @intCast(2 * c.k_len * 256))], &.{ 1, 2, c.k_len, 256 }, .float32);
        defer _ = mlx.mlx_array_free(v32);
        var q: A = .{};
        defer _ = mlx.mlx_array_free(q);
        var k: A = .{};
        defer _ = mlx.mlx_array_free(k);
        var v: A = .{};
        defer _ = mlx.mlx_array_free(v);
        try mlx.check(mlx.mlx_astype(&q, q32, .bfloat16, gpu));
        try mlx.check(mlx.mlx_astype(&k, k32, .bfloat16, gpu));
        try mlx.check(mlx.mlx_astype(&v, v32, .bfloat16, gpu));
        for ([_]A{ q, k, v }) |x| try mlx.check(mlx.mlx_array_eval(x));
        try expectSame(Build.of(true, 0), &.{ q, k, v });
        if (c.q_len >= 1024) try expectSame(Build.of(false, 0), &.{ q, k, v });
        // Keys a slice of a longer cache, a length that is no whole tile: MLX reads them to the tile's end.
        if (c.k_len == 340) try expectSame(Build.of(true, 300), &.{ q, k, v });
    }
}

test "keys sliced from a longer cache back the rows of a whole last tile; keys at the cache's end do not" {
    try mlx.requireGpu();
    const cache = try core.fresh(.bfloat16, &.{ 1, 2, 340, 256 });
    defer core.release(cache);
    const head = try ops.slice(cache, &.{ 0, 0, 0, 0 }, &.{ 1, 2, 300, 256 }, &.{ 1, 1, 1, 1 });
    defer core.release(head);
    try t_std.expect(attention.backsRows(head, 320));
    try t_std.expect(!attention.backsRows(head, 352));
    const tail = try ops.slice(cache, &.{ 0, 0, 30, 0 }, &.{ 1, 2, 330, 256 }, &.{ 1, 1, 1, 1 });
    defer core.release(tail);
    try t_std.expect(!attention.backsRows(tail, 320));
    try t_std.expect(attention.backsRows(tail, 310));
}

test "the vector attention kernels give MLX's bytes on the engine at head dimension 256, causal or not, one and two passes" {
    const Build = struct {
        fn of(comptime mode: [*:0]const u8) fn (S, []const A) anyerror!A {
            return struct {
                fn f(s: S, in: []const A) !A {
                    var o: A = .{};
                    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o, in[0], in[1], in[2], 0.0625, mode, .{}, .{}, false, s));
                    return o;
                }
            }.f;
        }
    };
    const vals = ramp(f32, 2 * 1500 * 256 + 64, 2, -1);
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    for ([_]c_int{ 300, 1500 }) |k_len| for ([_]c_int{ 1, 2 }) |q_len| {
        const q32 = hostArray(f32, vals[0..@intCast(24 * q_len * 256)], &.{ 1, 24, q_len, 256 }, .float32);
        defer _ = mlx.mlx_array_free(q32);
        const k32 = hostArray(f32, vals[3 .. 3 + @as(usize, @intCast(2 * k_len * 256))], &.{ 1, 2, k_len, 256 }, .float32);
        defer _ = mlx.mlx_array_free(k32);
        const v32 = hostArray(f32, vals[61 .. 61 + @as(usize, @intCast(2 * k_len * 256))], &.{ 1, 2, k_len, 256 }, .float32);
        defer _ = mlx.mlx_array_free(v32);
        var q: A = .{};
        defer _ = mlx.mlx_array_free(q);
        var k: A = .{};
        defer _ = mlx.mlx_array_free(k);
        var v: A = .{};
        defer _ = mlx.mlx_array_free(v);
        try mlx.check(mlx.mlx_astype(&q, q32, .bfloat16, gpu));
        try mlx.check(mlx.mlx_astype(&k, k32, .bfloat16, gpu));
        try mlx.check(mlx.mlx_astype(&v, v32, .bfloat16, gpu));
        for ([_]A{ q, k, v }) |x| try mlx.check(mlx.mlx_array_eval(x));
        try expectSame(Build.of(""), &.{ q, k, v });
        try expectSame(Build.of("causal"), &.{ q, k, v });
    };
}

test "an attention call MLX answers with its op chain gives MLX's bytes on the engine: masks, GQA, dtypes" {
    const Build = struct {
        fn of(comptime mode: [*:0]const u8, comptime with_mask: bool) fn (S, []const A) anyerror!A {
            return struct {
                fn f(s: S, in: []const A) !A {
                    var o: A = .{};
                    const mask: A = if (with_mask) in[3] else .{};
                    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o, in[0], in[1], in[2], 0.0625, mode, mask, .{}, false, s));
                    return o;
                }
            }.f;
        }
    };
    const vals = ramp(f32, 8 * 104 * 256, 2, -1);
    const marks = ramp(f32, 64 * 104, 4, -3);
    const AttnCfg = struct { dt: mlx.mlx_dtype, gqa: c_int, q_len: c_int, more: c_int };
    for ([_]AttnCfg{
        .{ .dt = .bfloat16, .gqa = 4, .q_len = 9, .more = 0 },
        .{ .dt = .bfloat16, .gqa = 4, .q_len = 64, .more = 40 },
        .{ .dt = .bfloat16, .gqa = 1, .q_len = 64, .more = 0 },
        .{ .dt = .float32, .gqa = 4, .q_len = 64, .more = 40 },
        .{ .dt = .float32, .gqa = 1, .q_len = 9, .more = 40 },
    }) |cfg| {
        const dt = cfg.dt;
        const gqa = cfg.gqa;
        const q_len = cfg.q_len;
        const more = cfg.more;
        const k_len = q_len + more;
        const heads = 2 * gqa;
        const q32 = hostArray(f32, vals[0..@intCast(heads * q_len * 256)], &.{ 1, heads, q_len, 256 }, .float32);
        defer _ = mlx.mlx_array_free(q32);
        const k32 = hostArray(f32, vals[1 .. 1 + @as(usize, @intCast(2 * k_len * 256))], &.{ 1, 2, k_len, 256 }, .float32);
        defer _ = mlx.mlx_array_free(k32);
        const v32 = hostArray(f32, vals[7 .. 7 + @as(usize, @intCast(2 * k_len * 256))], &.{ 1, 2, k_len, 256 }, .float32);
        defer _ = mlx.mlx_array_free(v32);
        const add32 = hostArray(f32, marks[0..@intCast(q_len * k_len)], &.{ q_len, k_len }, .float32);
        defer _ = mlx.mlx_array_free(add32);
        var q: A = .{};
        defer _ = mlx.mlx_array_free(q);
        var k: A = .{};
        defer _ = mlx.mlx_array_free(k);
        var v: A = .{};
        defer _ = mlx.mlx_array_free(v);
        var add: A = .{};
        defer _ = mlx.mlx_array_free(add);
        var keep: A = .{};
        defer _ = mlx.mlx_array_free(keep);
        const cpu = mlx.gpuStream();
        defer _ = mlx.mlx_stream_free(cpu);
        try mlx.check(mlx.mlx_astype(&q, q32, dt, cpu));
        try mlx.check(mlx.mlx_astype(&k, k32, dt, cpu));
        try mlx.check(mlx.mlx_astype(&v, v32, dt, cpu));
        try mlx.check(mlx.mlx_astype(&add, add32, dt, cpu));
        const zero = mlx.mlx_array_new_float(0);
        defer _ = mlx.mlx_array_free(zero);
        try mlx.check(mlx.mlx_greater_equal(&keep, add32, zero, cpu));
        const in_vec = mlx.mlx_vector_array_new_data(&.{ q, k, v, add, keep }, 5);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        try mlx.check(mlx.mlx_eval(in_vec));
        var batch = try SameBatch.init();
        defer batch.deinit(t_std.allocator);
        try batch.add(t_std.allocator, "sdpa none", Build.of("", false), &.{ q, k, v });
        try batch.add(t_std.allocator, "sdpa causal", Build.of("causal", false), &.{ q, k, v });
        try batch.add(t_std.allocator, "sdpa add", Build.of("array", true), &.{ q, k, v, add });
        try batch.add(t_std.allocator, "sdpa keep", Build.of("array", true), &.{ q, k, v, keep });
        try batch.flush(false);
    }
}

fn sdpaTally(name: []const u8) u64 {
    var got: std.ArrayList(mlx.NameCount) = .empty;
    defer got.deinit(t_std.allocator);
    mlx.callsByName(&got, t_std.allocator) catch return 0;
    var sum: u64 = 0;
    for (got.items) |n| if (std.mem.eql(u8, n.name, name) or (name.len == 0 and std.mem.startsWith(u8, n.name, "sdpa "))) {
        sum += n.count;
    };
    return sum;
}

test "an attention call MLX runs is tallied under its route, mask, head dimension and query rows; one on the engine is not" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    const Call = struct { q_len: c_int, k_len: c_int, dim: c_int, mode: [*:0]const u8, name: []const u8 };
    const calls = [_]Call{
        .{ .q_len = 1, .k_len = 300, .dim = 64, .mode = "", .name = "sdpa vector none D64 q1 k>q gqa4 bfloat16" },
        .{ .q_len = 9, .k_len = 9, .dim = 256, .mode = "causal", .name = "sdpa fallback causal D256 q9-1023 k=q gqa4 bfloat16" },
    };
    for (calls) |c| {
        var q: A = .{};
        defer _ = mlx.mlx_array_free(q);
        var k: A = .{};
        defer _ = mlx.mlx_array_free(k);
        try mlx.check(mlx.mlx_zeros(&q, &[_]c_int{ 1, 8, c.q_len, c.dim }, 4, .bfloat16, gpu));
        try mlx.check(mlx.mlx_zeros(&k, &[_]c_int{ 1, 2, c.k_len, c.dim }, 4, .bfloat16, gpu));
        const before = sdpaTally(c.name);
        for (0..2) |_| {
            var o: A = .{};
            defer _ = mlx.mlx_array_free(o);
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o, q, k, k, 0.125, c.mode, .{}, .{}, false, gpu));
        }
        try t_std.expectEqual(before + 2, sdpaTally(c.name));
    }
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    route.active = true;
    defer route.active = false;
    const xs = ramp(f32, 2 * 4 * 64, 1, 0);
    const x = hostArray(f32, &xs, &.{ 1, 2, 4, 64 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    const before = sdpaTally("");
    var o: A = .{};
    defer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o, x, x, x, 0.125, "", .{}, .{}, false, core.stream()));
    try t_std.expectEqual(before, sdpaTally(""));
}

test "routeOf sends each attention call where MLX sends it: fused kernel, op chain, or MLX's own refusal" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    const g = try @import("matmul.zig").gpu();
    var tmp = t_std.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(t_std.io, &dir_buf)];
    var path_buf: [std.fs.max_path_bytes + 16]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&path_buf, "{s}/graph.txt", .{dir}, 0);
    var msg: [512]u8 = undefined;
    var checked: usize = 0;
    for ([_]usize{ 1, 8, 9, 1023, 1024, 2047, 2048 }) |q_len| for ([_]usize{ 0, 512, 1 }) |more| for ([_]usize{ 64, 128, 192, 256 }) |dim|
        for ([_]attention.MaskKind{ .none, .causal, .array }) |mask| for ([_]usize{ 4, 8 }) |gqa| for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt|
            for ([_]bool{ false, true }) |ff| {
                // `more` 1 gives fewer keys than queries.
                const k_len = if (more == 1) @max(q_len / 2, 1) else q_len + more;
                const ask: attention.Ask = .{ .q_len = q_len, .k_len = k_len, .heads = 2 * gqa, .kv_heads = 2, .q_dim = dim, .v_dim = dim, .dtype = dt, .mask = mask, .force_fused = ff };
                var q: A = .{};
                defer _ = mlx.mlx_array_free(q);
                var k: A = .{};
                defer _ = mlx.mlx_array_free(k);
                var m: A = .{};
                defer _ = mlx.mlx_array_free(m);
                try mlx.check(mlx.mlx_zeros(&q, &[_]c_int{ 1, @intCast(2 * gqa), @intCast(q_len), @intCast(dim) }, 4, dt, gpu));
                try mlx.check(mlx.mlx_zeros(&k, &[_]c_int{ 1, 2, @intCast(k_len), @intCast(dim) }, 4, dt, gpu));
                if (mask == .array) try mlx.check(mlx.mlx_zeros(&m, &[_]c_int{ @intCast(q_len), @intCast(k_len) }, 2, dt, gpu));
                const mode: [*:0]const u8 = switch (mask) {
                    .none => "",
                    .causal => "causal",
                    .array => "array",
                };
                var o: A = .{};
                defer _ = mlx.mlx_array_free(o);
                const rc = mlx.mlx_fast_scaled_dot_product_attention(&o, q, k, k, 0.125, mode, m, .{}, ff, gpu);
                const want = attention.routeOf(g, ask);
                if (rc != 0) {
                    _ = mlx.takeError(&msg);
                    try t_std.expect(want == .invalid);
                    checked += 1;
                    continue;
                }
                const f = std.c.fopen(path, "w") orelse return error.TestGraphFile;
                const outs = mlx.mlx_vector_array_new_value(o);
                defer _ = mlx.mlx_vector_array_free(outs);
                const namer = mlx.mlx_node_namer_new();
                defer _ = mlx.mlx_node_namer_free(namer);
                try mlx.check(mlx.mlx_print_graph(f, namer, outs));
                _ = std.c.fclose(f);
                const said = try tmp.dir.readFileAlloc(t_std.io, "graph.txt", t_std.allocator, .limited(1 << 20));
                defer t_std.allocator.free(said);
                const fused = std.mem.indexOf(u8, said, "ScaledDotProductAttention") != null;
                if (fused != (want == .vector or want == .full)) {
                    std.debug.print("q {d} k {d} D {d} {s} gqa {d} {s} ff {}: MLX {s}, routeOf {s}\n", .{ q_len, k_len, dim, @tagName(mask), gqa, @tagName(dt), ff, if (fused) "fused" else "op chain", @tagName(want) });
                    return error.TestRouteDiffers;
                }
                checked += 1;
            };
    try t_std.expect(checked == 7 * 3 * 4 * 3 * 2 * 2 * 2);
}

test "a refusal on the engine gives its own reason, never one an earlier call left behind" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    route.active = true;
    defer route.active = false;
    var msg: [512]u8 = undefined;
    _ = mlx.takeError(&msg);
    const ws = ramp(f32, 4 * 64, 1, 0);
    const w = hostArray(f32, &ws, &.{ 4, 64 }, .float32);
    defer _ = mlx.mlx_array_free(w);
    var parts: V = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    try mlx.check(mlx.mlx_quantize(&parts, w, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, core.stream()));
    const xs = ramp(f32, 2 * 4 * 64, 1, 0);
    const x = hostArray(f32, &xs, &.{ 1, 2, 4, 64 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    var o: A = .{};
    defer _ = mlx.mlx_array_free(o);
    const ms = ramp(f32, 4 * 4, 1, 0);
    const m = hostArray(f32, &ms, &.{ 4, 4 }, .float32);
    defer _ = mlx.mlx_array_free(m);
    try t_std.expect(mlx.mlx_fast_scaled_dot_product_attention(&o, x, x, x, 0.125, "array", m, .{}, true, core.stream()) != 0);
    const said = mlx.takeError(&msg) orelse return error.TestNoLatchedError;
    try t_std.expect(std.mem.indexOf(u8, said, "group size") == null);
    try t_std.expect(std.mem.indexOf(u8, said, "mask") != null);
}

test "a custom kernel's bfloat math and simd calls compile on the engine to MLX's bytes" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const router = @import("../moe_router.zig");
    const names_in = [_][*:0]const u8{"logits"};
    const names_out = [_][*:0]const u8{ "inds", "scores" };
    const iv = mlx.mlx_vector_string_new_data(&names_in, names_in.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&names_out, names_out.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_moe_router_softmax", iv, ov, router.ROUTER_SOURCES[0], "", true, false);
    defer _ = mlx.mlx_fast_metal_kernel_free(k);
    const xs = ramp(f32, 2 * 8, 4.0, -2.0);
    const x = hostArray(f32, &xs, &.{ 2, 8 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    var ind_bytes: [2][4 * 4]u8 = undefined;
    var score_bytes: [2][4 * 2]u8 = undefined;
    for ([_]S{ gpu, core.stream() }, 0..) |s, which| {
        route.active = which == 1;
        defer route.active = false;
        const inputs = mlx.mlx_vector_array_new_data(&[_]A{x}, 1);
        defer _ = mlx.mlx_vector_array_free(inputs);
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 2, 2 }, 2, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 2, 2 }, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TOUT", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NE", 8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NK", 2));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", 32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NORM", 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, 2, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
        var outs = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(outs);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, k, inputs, cfg, s));
        var inds: A = .{};
        defer _ = mlx.mlx_array_free(inds);
        var scores: A = .{};
        defer _ = mlx.mlx_array_free(scores);
        try mlx.check(mlx.mlx_vector_array_get(&inds, outs, 0));
        try mlx.check(mlx.mlx_vector_array_get(&scores, outs, 1));
        try mlx.check(mlx.mlx_array_eval(inds));
        try mlx.check(mlx.mlx_array_eval(scores));
        @memcpy(&ind_bytes[which], mlx.mlx_array_data_uint8(inds).?[0 .. 4 * 4]);
        @memcpy(&score_bytes[which], mlx.mlx_array_data_uint8(scores).?[0 .. 4 * 2]);
    }
    try t_std.expectEqualSlices(u8, &ind_bytes[0], &ind_bytes[1]);
    try t_std.expectEqualSlices(u8, &score_bytes[0], &score_bytes[1]);
}

test "a custom kernel the engine cannot compile fails by the kernel's own name" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const names_in = [_][*:0]const u8{"x"};
    const names_out = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&names_in, names_in.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&names_out, names_out.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_engine_uncompilable", iv, ov, "out[0] = no_such_function(x[0]);", "", true, false);
    defer _ = mlx.mlx_fast_metal_kernel_free(k);
    const xs = ramp(f32, 4, 1, 0);
    const x = hostArray(f32, &xs, &.{4}, .float32);
    defer _ = mlx.mlx_array_free(x);
    route.active = true;
    defer route.active = false;
    const inputs = mlx.mlx_vector_array_new_data(&[_]A{x}, 1);
    defer _ = mlx.mlx_vector_array_free(inputs);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{4}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 1, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 1, 1, 1));
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try t_std.expect(mlx.mlx_fast_metal_kernel_apply(&outs, k, inputs, cfg, core.stream()) != 0);
    var msg: [512]u8 = undefined;
    const said = mlx.takeError(&msg) orelse return error.TestNoLatchedError;
    try t_std.expect(std.mem.indexOf(u8, said, "sushi_engine_uncompilable") != null);
    try t_std.expect(std.mem.indexOf(u8, said, "MetalCompile") != null);
}

test "a kernel and a config MLX made while the engine was off launch on the engine once it is on, as a served process needs" {
    try mlx.requireGpu();
    const was = route.enabled;
    defer route.enabled = was;
    // A load on MLX comes first: its module keeps the kernel and the config for the life of the process.
    route.enabled = false;
    const names_in = [_][*:0]const u8{"x"};
    const names_out = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&names_in, names_in.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&names_out, names_out.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_test_add", iv, ov, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + float(K);", "", true, false);
    defer _ = mlx.mlx_fast_metal_kernel_free(k);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{8}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", 2));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 8, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 8, 1, 1));
    // Then a load on the engine reaches the same module.
    route.enabled = true;
    const host = route.enter(core.stream());
    defer host.end();
    const xs = ramp(f32, 8, 1, 0);
    const x = hostArray(f32, &xs, &.{8}, .float32);
    defer _ = mlx.mlx_array_free(x);
    const inputs = mlx.mlx_vector_array_new_data(&[_]A{x}, 1);
    defer _ = mlx.mlx_vector_array_free(inputs);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, k, inputs, cfg, core.stream()));
    var y: A = .{};
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    try mlx.check(mlx.mlx_array_eval(y));
    for (mlx.mlx_array_data_float32(y).?[0..8], xs) |got, v| try t_std.expectEqual(v + 2, got);
}

test "a kernel, its name lists and its config made while the engine is on call nothing in mlx-c, and launch on both sides" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const source = "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + float(K);";
    const names_in = [_][*:0]const u8{"x"};
    const names_out = [_][*:0]const u8{"out"};
    const before = mlx.calls.load(.monotonic);
    const iv = mlx.mlx_vector_string_new_data(&names_in, 1);
    const ov = mlx.mlx_vector_string_new_data(&names_out, 1);
    try t_std.expectEqual(@as(usize, 1), mlx.mlx_vector_string_size(iv));
    const k = mlx.mlx_fast_metal_kernel_new("sushi_test_add", iv, ov, source, "", true, false);
    defer _ = mlx.mlx_fast_metal_kernel_free(k);
    _ = mlx.mlx_vector_string_free(iv);
    _ = mlx.mlx_vector_string_free(ov);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{16}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", 3));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 16, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 16, 1, 1));
    {
        const passing = mlx.mlx_fast_metal_kernel_config_new();
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(passing, &[_]c_int{4}, 1, .int32));
        _ = mlx.mlx_fast_metal_kernel_config_free(passing);
    }
    try t_std.expectEqual(before, mlx.calls.load(.monotonic));

    const xs = ramp(f32, 16, 4, -3);
    const x = hostArray(f32, &xs, &.{16}, .float32);
    defer _ = mlx.mlx_array_free(x);
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    var want: [16 * 4]u8 = undefined;
    // The engine first, then MLX's side twice: the second after the config changed under its MLX twin.
    for ([_]S{ core.stream(), gpu, gpu }, 0..) |s, round| {
        route.active = round == 0;
        defer route.active = false;
        if (round == 2) try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 8, 1, 1));
        const inputs = mlx.mlx_vector_array_new_data(&[_]A{x}, 1);
        defer _ = mlx.mlx_vector_array_free(inputs);
        var outs = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(outs);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, k, inputs, cfg, s));
        var y: A = .{};
        defer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
        try mlx.check(mlx.mlx_array_eval(y));
        const got = mlx.mlx_array_data_uint8(y).?[0..want.len];
        if (round == 0) @memcpy(&want, got) else try t_std.expectEqualSlices(u8, &want, got);
    }
    const first: f32 = @bitCast(want[0..4].*);
    try t_std.expectEqual(xs[0] + 3, first);
}

test "a config made while the engine is on refuses by name an output it cannot hold" {
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (0..route.kernel.max_outputs) |_| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{4}, 1, .float32));
    try t_std.expect(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{4}, 1, .float32) != 0);
}

test "a mapped region the engine wraps is bound by a pass without a copy or a call into MLX, and is given back once, after that pass" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const Region = struct {
        var given_back: usize = 0;
        // The engine may call `release` once the test has returned: the span it is handed outlives the test.
        var span: [2]usize = undefined;
        fn release(payload: ?*anyopaque) callconv(.c) void {
            given_back += 1;
            const at: *const [2]usize = @ptrCast(@alignCast(payload.?));
            _ = std.c.munmap(@ptrFromInt(at[0]), at[1]);
        }
    };
    Region.given_back = 0;
    const n = 1000;
    const len = std.mem.alignForward(usize, n * 4, std.heap.pageSize());
    const mapped = std.c.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    try t_std.expect(mapped != std.c.MAP_FAILED);
    const ptr: [*]u8 = @ptrCast(mapped);
    const values: []f32 = @alignCast(std.mem.bytesAsSlice(f32, ptr[0 .. n * 4]));
    for (values, 0..) |*v, i| v.* = @floatFromInt(i);
    Region.span = .{ @intFromPtr(ptr), len };
    try core.sync();
    const calls = mlx.calls.load(.monotonic);
    const before = core.stats().mapped_bytes;

    const t = try core.wrapMapped(ptr, .float32, &.{n}, &Region.span, Region.release);
    try t_std.expectEqual(@intFromPtr(ptr), @intFromPtr(t.store.ptr));
    try t_std.expectEqual(before + n * 4, core.stats().mapped_bytes);
    const x = core.handle(t);
    var sum: A = .{};
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, x, x, core.stream()));
    // The pass that binds it has not run: the mapping stays until it has.
    _ = mlx.mlx_array_free(x);
    try t_std.expectEqual(@as(usize, 0), Region.given_back);
    try mlx.check(mlx.mlx_array_eval(sum));
    const got = mlx.mlx_array_data_float32(sum).?[0..n];
    for (got, 0..) |v, i| try t_std.expectEqual(@as(f32, @floatFromInt(2 * i)), v);
    try core.sync();
    try t_std.expectEqual(@as(usize, 1), Region.given_back);
    try t_std.expectEqual(before, core.stats().mapped_bytes);
    try t_std.expectEqual(calls, mlx.calls.load(.monotonic));
    // Its residency set has been told: a set that still lists the buffer would keep the pages wired with no pass to come.
    try t_std.expect(!@import("../metal.zig").residentDirty());
}

test "a pass that binds the landed half of a wrapped slab runs while the other half fills; one that binds the filling half is refused and leaves the pool its buffers" {
    try mlx.requireGpu();
    const fill_marks = @import("../fill_marks.zig");
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const Region = struct {
        // The engine may call `release` once the test has returned: the span it is handed outlives the test.
        var span: [2]usize = undefined;
        fn release(payload: ?*anyopaque) callconv(.c) void {
            const at: *const [2]usize = @ptrCast(@alignCast(payload.?));
            _ = std.c.munmap(@ptrFromInt(at[0]), at[1]);
        }
    };
    const len = 2 * std.heap.pageSize();
    const n: c_int = @intCast(len / 4);
    const mapped = std.c.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    try t_std.expect(mapped != std.c.MAP_FAILED);
    const ptr: [*]u8 = @ptrCast(mapped);
    const values: []f32 = @alignCast(std.mem.bytesAsSlice(f32, ptr[0..len]));
    for (values, 0..) |*v, i| v.* = @floatFromInt(i);
    Region.span = .{ @intFromPtr(ptr), len };
    const slab = core.handle(try core.wrapMappedFillable(ptr, .float32, &.{n}, &Region.span, Region.release));
    defer _ = mlx.mlx_array_free(slab);
    const s = core.stream();
    const half = @divExact(n, 2);
    var halves: [2]A = .{ .{}, .{} };
    defer for (halves) |h| {
        _ = mlx.mlx_array_free(h);
    };
    for (&halves, 0..) |*h, i| {
        const from: c_int = @intCast(i * @as(usize, @intCast(half)));
        try mlx.check(mlx.mlx_slice(h, slab, &[_]c_int{from}, 1, &[_]c_int{from + half}, 1, &[_]c_int{1}, 1, s));
    }
    fill_marks.add(@intFromPtr(ptr) + len / 2, len / 2);
    {
        var sum: A = .{};
        defer _ = mlx.mlx_array_free(sum);
        try mlx.check(mlx.mlx_add(&sum, halves[0], halves[0], s));
        try mlx.check(mlx.mlx_array_eval(sum));
        try t_std.expectEqual(@as(f32, 6), mlx.mlx_array_data_float32(sum).?[3]);
    }
    // A later test sees no limit.
    defer core.budget(1 << 62) catch {};
    try core.budget(0);
    const held = core.stats().pool_bytes;
    try core.budget(1 << 62);
    {
        var sum: A = .{};
        defer _ = mlx.mlx_array_free(sum);
        const built = mlx.mlx_add(&sum, halves[1], halves[1], s);
        try t_std.expect(built != 0 or mlx.mlx_array_eval(sum) != 0);
        var said: [256]u8 = undefined;
        try t_std.expect(std.mem.indexOf(u8, mlx.takeError(&said) orelse "", "ReadsFillingSlab") != null);
    }
    // The refused pass never ran, so what it bound waits for no pass: a cap with nothing to spare gets its buffers back.
    try core.budget(0);
    try t_std.expectEqual(held, core.stats().pool_bytes);
    try core.budget(1 << 62);
    fill_marks.remove(@intFromPtr(ptr) + len / 2);
    var sum: A = .{};
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, halves[1], halves[1], s));
    try mlx.check(mlx.mlx_array_eval(sum));
    try t_std.expectEqual(@as(f32, @floatFromInt(2 * (half + 3))), mlx.mlx_array_data_float32(sum).?[3]);
}

test "configs made and freed in turn launch the pipeline of their own template value" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const names_in = [_][*:0]const u8{"x"};
    const names_out = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&names_in, names_in.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&names_out, names_out.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_test_add", iv, ov, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + float(K);", "", true, false);
    defer _ = mlx.mlx_fast_metal_kernel_free(k);
    const xs = ramp(f32, 4, 1, 0);
    const x = hostArray(f32, &xs, &.{4}, .float32);
    defer _ = mlx.mlx_array_free(x);
    const inputs = mlx.mlx_vector_array_new_data(&[_]A{x}, 1);
    defer _ = mlx.mlx_vector_array_free(inputs);
    for ([_]c_int{ 5, 9, 9, 5 }) |value| {
        route.active = true;
        defer route.active = false;
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{4}, 1, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", value));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 4, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 4, 1, 1));
        var outs = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(outs);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, k, inputs, cfg, core.stream()));
        var y: A = .{};
        defer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
        try mlx.check(mlx.mlx_array_eval(y));
        const got = @as([*]const f32, @ptrCast(@alignCast(mlx.mlx_array_data_uint8(y).?)))[0..4];
        for (got, xs) |g, want| try t_std.expectEqual(want + @as(f32, @floatFromInt(value)), g);
    }
}

test "an op the engine lacks, and a threadgroup past the pipeline's limit, are refused by name" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const s = core.stream();
    var buf: [512]u8 = undefined;
    _ = mlx.takeError(&buf);
    const a_data = [_]f32{ 1, 2 };
    const b_data = [_]i32{ 1, 2 };
    const a = hostArray(f32, &a_data, &.{2}, .float32);
    defer _ = mlx.mlx_array_free(a);
    const b = hostArray(i32, &b_data, &.{2}, .int32);
    defer _ = mlx.mlx_array_free(b);
    var o: A = .{};
    // A mean over integers keeps MLX's promotion, which the engine has not ported.
    try t_std.expectError(error.MlxError, mlx.check(mlx.mlx_mean_axis(&o, b, 0, false, s)));
    try t_std.expect(std.mem.indexOf(u8, mlx.takeError(&buf).?, "a mean over a dtype that is not float") != null);

    const names_in = [_][*:0]const u8{"x"};
    const names_out = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&names_in, 1);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&names_out, 1);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_test_add", iv, ov, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + float(K);", "", true, false);
    defer _ = mlx.mlx_fast_metal_kernel_free(k);
    route.active = true;
    defer route.active = false;
    const inputs = mlx.mlx_vector_array_new_data(&[_]A{a}, 1);
    defer _ = mlx.mlx_vector_array_free(inputs);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{4096}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 4096, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 4096, 1, 1));
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try t_std.expectError(error.MlxError, mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, k, inputs, cfg, s)));
    try t_std.expect(mlx.takeThreadgroupLimit() != null);
}

test "an MLX op takes a tensor of ours as an array over the same bytes, and the bytes stay until MLX lets go" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    const ours = core.stream();
    // Past one page, so MLX can alias it; a scalar and a strided view go the same road.
    const data_f = ramp(f32, 6000, 8, -4);
    const host = hostArray(f32, &data_f, &.{ 60, 100 }, .float32);
    defer _ = mlx.mlx_array_free(host);
    var doubled: A = .{};
    try mlx.check(mlx.mlx_add(&doubled, host, host, ours));
    try t_std.expect(core.isOurs(doubled));
    const lends = core.stats().lends;
    var turned: A = .{};
    defer _ = mlx.mlx_array_free(turned);
    try mlx.check(mlx.mlx_transpose(&turned, doubled, ours));

    var sum: A = .{};
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, doubled, host, gpu));
    try t_std.expect(!core.isOurs(sum));
    var sum_t: A = .{};
    defer _ = mlx.mlx_array_free(sum_t);
    try mlx.check(mlx.mlx_add(&sum_t, turned, turned, gpu));
    try t_std.expectEqual(lends + 2, core.stats().lends);
    // The array MLX holds is the tensor's own bytes.
    const store = core.of(doubled).store;
    try t_std.expectEqual(@intFromPtr(store.ptr), @intFromPtr(mlx.mlx_array_data_uint8(core.of(doubled).twin).?));
    // A second MLX op reuses the array.
    var again: A = .{};
    defer _ = mlx.mlx_array_free(again);
    try mlx.check(mlx.mlx_multiply(&again, doubled, doubled, gpu));
    try t_std.expectEqual(lends + 2, core.stats().lends);

    // Dropped by us while MLX's graph still reads it: the bytes are not reused before MLX has evaluated.
    _ = mlx.mlx_array_free(doubled);
    const reused = try core.fresh(.float32, &.{ 60, 100 });
    defer core.release(reused);
    try t_std.expect(reused.store != store);
    try mlx.check(mlx.mlx_array_eval(sum));
    try mlx.check(mlx.mlx_array_eval(sum_t));
    try mlx.check(mlx.mlx_array_eval(again));
    const got = mlx.mlx_array_data_float32(sum).?[0..6000];
    const got_t = mlx.mlx_array_data_float32(sum_t).?[0..6000];
    const got_sq = mlx.mlx_array_data_float32(again).?[0..6000];
    for (data_f, 0..) |x, i| {
        try t_std.expectEqual(x + x + x, got[i]);
        try t_std.expectEqual((x + x) * (x + x), got_sq[i]);
        try t_std.expectEqual((x + x) + (x + x), got_t[(i % 100) * 60 + i / 100]);
    }
}

test "a slice update goes into its base's bytes once the base is dropped, as a KV append does" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const s = core.stream();
    const rows = ramp(f32, 12, 8, -4);
    const host = hostArray(f32, &rows, &.{ 4, 3 }, .float32);
    defer _ = mlx.mlx_array_free(host);
    var buf: A = .{};
    defer _ = mlx.mlx_array_free(buf);
    try mlx.check(mlx.mlx_zeros(&buf, &[_]c_int{ 4, 3 }, 2, .float32, s));
    const before = core.stats();
    const first = core.of(buf).store;
    for (0..4) |r| {
        const at: c_int = @intCast(r);
        var row: A = .{};
        defer _ = mlx.mlx_array_free(row);
        try mlx.check(mlx.mlx_slice(&row, host, &[_]c_int{ at, 0 }, 2, &[_]c_int{ at + 1, 3 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var up: A = .{};
        try mlx.check(mlx.mlx_slice_update(&up, buf, row, &[_]c_int{ at, 0 }, 2, &[_]c_int{ at + 1, 3 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        _ = mlx.mlx_array_free(buf);
        buf = up;
    }
    try mlx.check(mlx.mlx_array_eval(buf));
    try t_std.expectEqualSlices(f32, &rows, mlx.mlx_array_data_float32(buf).?[0..12]);
    try t_std.expectEqual(first, core.of(buf).store);
    try t_std.expectEqual(before.updates_in_place + 4, core.stats().updates_in_place);
    try t_std.expectEqual(before.updates_copied, core.stats().updates_copied);
}

test "an append to bytes MLX made goes into them once MLX's other holders are gone, and MLX gets its own array back" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    const s = core.stream();
    const rows = ramp(f32, 12, 8, -4);
    const host = hostArray(f32, &rows, &.{ 4, 3 }, .float32);
    defer _ = mlx.mlx_array_free(host);
    for ([_]bool{ false, true }) |held| {
        var buf: A = .{};
        defer _ = mlx.mlx_array_free(buf);
        // MLX's zeros is one element broadcast; a KV buffer is real bytes.
        var spread: A = .{};
        defer _ = mlx.mlx_array_free(spread);
        try mlx.check(mlx.mlx_zeros(&spread, &[_]c_int{ 4, 3 }, 2, .float32, gpu));
        try mlx.check(mlx.mlx_contiguous(&buf, spread, false, gpu));
        try mlx.check(mlx.mlx_array_eval(buf));
        _ = mlx.mlx_array_free(spread);
        spread = .{};
        const made = mlx.mlx_array_data_float32(buf).?;
        // MLX's command buffer holds the bytes a moment past the eval that waited for it.
        var let_go = false;
        var spins: usize = 0;
        while (!let_go and spins < 1 << 24) : (spins += 1) try mlx.check(mlx._mlx_array_is_donatable(&let_go, buf));
        var other: A = .{};
        defer _ = mlx.mlx_array_free(other);
        if (held) try mlx.check(mlx.mlx_array_set(&other, buf));
        const before = core.stats();
        for (0..4) |r| {
            const at: c_int = @intCast(r);
            var row: A = .{};
            defer _ = mlx.mlx_array_free(row);
            try mlx.check(mlx.mlx_slice(&row, host, &[_]c_int{ at, 0 }, 2, &[_]c_int{ at + 1, 3 }, 2, &[_]c_int{ 1, 1 }, 2, s));
            var up: A = .{};
            try mlx.check(mlx.mlx_slice_update(&up, buf, row, &[_]c_int{ at, 0 }, 2, &[_]c_int{ at + 1, 3 }, 2, &[_]c_int{ 1, 1 }, 2, s));
            _ = mlx.mlx_array_free(buf);
            buf = up;
        }
        try mlx.check(mlx.mlx_array_eval(buf));
        const after = core.stats();
        try t_std.expectEqualSlices(f32, &rows, mlx.mlx_array_data_float32(buf).?[0..12]);
        if (held) {
            // The first append may not touch what `other` still reads; the copy is ours alone from then on.
            try t_std.expectEqual(before.updates_copied + 1, after.updates_copied);
            try t_std.expectEqual(before.updates_in_place + 3, after.updates_in_place);
            for (mlx.mlx_array_data_float32(other).?[0..12]) |v| try t_std.expectEqual(@as(f32, 0), v);
            continue;
        }
        try t_std.expectEqual(before.updates_copied, after.updates_copied);
        try t_std.expectEqual(before.updates_in_place + 4, after.updates_in_place);
        try t_std.expectEqual(made, mlx.mlx_array_data_float32(buf).?);
        // Back on MLX's queue the state is MLX's own array again: no second array over memory MLX holds.
        var sum: A = .{};
        defer _ = mlx.mlx_array_free(sum);
        try mlx.check(mlx.mlx_add(&sum, buf, buf, gpu));
        try mlx.check(mlx.mlx_array_eval(sum));
        try t_std.expectEqual(after.lends, core.stats().lends);
        for (rows, mlx.mlx_array_data_float32(sum).?[0..12]) |want, got| try t_std.expectEqual(want + want, got);
    }
}

test "a slice update of a broadcast base writes one row, whoever holds the bytes" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    const half = [_]f32{ 0.5, 1, 1.5 };
    const new = [_]f32{ 7, 8, 9 };
    const want = [_]f32{ 1, 2, 3, 7, 8, 9, 1, 2, 3, 1, 2, 3 };
    const row = hostArray(f32, &new, &.{ 1, 3 }, .float32);
    defer _ = mlx.mlx_array_free(row);
    const s = core.stream();
    // The one row is the engine's own, then MLX's: either way the update may not land on every row.
    for ([_]S{ s, gpu }) |maker| {
        const host = hostArray(f32, &half, &.{ 1, 3 }, .float32);
        defer _ = mlx.mlx_array_free(host);
        var base: A = .{};
        try mlx.check(mlx.mlx_add(&base, host, host, maker));
        var spread: A = .{};
        try mlx.check(mlx.mlx_broadcast_to(&spread, base, &[_]c_int{ 4, 3 }, 2, maker));
        try mlx.check(mlx.mlx_array_eval(spread));
        _ = mlx.mlx_array_free(base);
        var up: A = .{};
        defer _ = mlx.mlx_array_free(up);
        try mlx.check(mlx.mlx_slice_update(&up, spread, row, &[_]c_int{ 1, 0 }, 2, &[_]c_int{ 2, 3 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        _ = mlx.mlx_array_free(spread);
        var flat: A = .{};
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_contiguous(&flat, up, false, s));
        try mlx.check(mlx.mlx_array_eval(flat));
        try t_std.expectEqualSlices(f32, &want, mlx.mlx_array_data_float32(flat).?[0..12]);
    }
}

test "an MLX stream inside a forward of the engine is refused by name" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    var buf: [512]u8 = undefined;
    _ = mlx.takeError(&buf);
    const data_f = [_]f32{ 1, 2 };
    const a = hostArray(f32, &data_f, &.{2}, .float32);
    defer _ = mlx.mlx_array_free(a);
    var o: A = .{};
    {
        route.active = true;
        defer route.active = false;
        try t_std.expectError(error.MlxError, mlx.check(mlx.mlx_add(&o, a, a, gpu)));
        const said = mlx.takeError(&buf).?;
        try t_std.expect(std.mem.indexOf(u8, said, "mlx_add") != null);
        try t_std.expect(std.mem.indexOf(u8, said, "MLX stream inside a forward of the engine") != null);
        // An op the engine has no kernel for names itself.
        try t_std.expectError(error.MlxError, mlx.check(mlx.mlx_log2(&o, a, core.stream())));
        try t_std.expect(std.mem.indexOf(u8, mlx.takeError(&buf).?, "mlx_log2: the engine has no such op") != null);
    }
    try mlx.check(mlx.mlx_add(&o, a, a, gpu));
    _ = mlx.mlx_array_free(o);
}

/// `a` in `dtype`, made by MLX.
fn castByMlx(a: A, dtype: mlx.mlx_dtype) !A {
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    var o: A = .{};
    try mlx.check(mlx.mlx_astype(&o, a, dtype, gpu));
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

test "engine RMS norm gives MLX's bytes: bf16 and f32, a row under and over the looped limit" {
    try mlx.requireGpu();
    const Build = struct {
        fn norm(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_fast_rms_norm(&o, in[0], in[1], 1e-6, s));
            return o;
        }
    };
    const xs = ramp(f32, 3 * 5120, 6, -3);
    const ws = ramp(f32, 5120, 2, 0.1);
    for ([_][2]c_int{ .{ 12, 1280 }, .{ 3, 5120 }, .{ 240, 64 } }) |dims| {
        const x32 = hostArray(f32, xs[0..@intCast(dims[0] * dims[1])], &dims, .float32);
        defer _ = mlx.mlx_array_free(x32);
        const w32 = hostArray(f32, ws[0..@intCast(dims[1])], &.{dims[1]}, .float32);
        defer _ = mlx.mlx_array_free(w32);
        try expectSame(Build.norm, &.{ x32, w32 });
        const x16 = try castByMlx(x32, .bfloat16);
        defer _ = mlx.mlx_array_free(x16);
        const w16 = try castByMlx(w32, .bfloat16);
        defer _ = mlx.mlx_array_free(w16);
        try expectSame(Build.norm, &.{ x16, w16 });
    }
}

test "engine dequantize gives MLX's bytes: affine 4-bit bf16 and mxfp8 to f32" {
    try mlx.requireGpu();
    const Build = struct {
        fn affine(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_dequantize(&o, in[0], in[1], in[2], mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, .{ .value = .bfloat16, .has_value = true }, s));
            return o;
        }
        fn mxfp8(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_dequantize(&o, in[0], in[1], .{}, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", .{}, .{ .value = .float32, .has_value = true }, s));
            return o;
        }
    };
    const codes = ramp(u32, 3 * 80, 4.0e9, 0);
    const w = hostArray(u32, &codes, &.{ 3, 80 }, .uint32);
    defer _ = mlx.mlx_array_free(w);
    const scale_f = ramp(f32, 3 * 10, 0.2, 0.01);
    const bias_f = ramp(f32, 3 * 10, 2, -1);
    const scales32 = hostArray(f32, &scale_f, &.{ 3, 10 }, .float32);
    defer _ = mlx.mlx_array_free(scales32);
    const biases32 = hostArray(f32, &bias_f, &.{ 3, 10 }, .float32);
    defer _ = mlx.mlx_array_free(biases32);
    const scales = try castByMlx(scales32, .bfloat16);
    defer _ = mlx.mlx_array_free(scales);
    const biases = try castByMlx(biases32, .bfloat16);
    defer _ = mlx.mlx_array_free(biases);
    try expectSame(Build.affine, &.{ w, scales, biases });

    const exps = ramp(u8, 3 * 10, 6, 124);
    const group_scales = hostArray(u8, &exps, &.{ 3, 10 }, .uint8);
    defer _ = mlx.mlx_array_free(group_scales);
    try expectSame(Build.mxfp8, &.{ w, group_scales });
}

test "a hold that finds MLX as its allocator was last read asks it nothing; after a change it reads once more" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.noteAllocator();
    var calls = route.mlxCalls();
    route.hold();
    route.unhold();
    try std.testing.expectEqual(calls, route.mlxCalls());
    // A reading changes nothing in MLX.
    var held_bytes: usize = 0;
    try mlx.check(mlx.mlx_get_active_memory(&held_bytes));
    _ = mlx.maxRecommendedWorkingSet();
    calls = route.mlxCalls();
    route.hold();
    route.unhold();
    try std.testing.expectEqual(calls, route.mlxCalls());
    // An array does.
    {
        var ones = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ones);
        try mlx.check(mlx.mlx_ones(&ones, &[_]c_int{ 1 << 10, 4 }, 2, .float32, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(ones));
    }
    calls = route.mlxCalls();
    route.hold();
    route.unhold();
    try std.testing.expectEqual(calls + 5, route.mlxCalls());
}

test "under a hold MLX's allocator is not asked: its readings are the hold's first, a clear, a reset and a limit are no call, and a clear and the pool's cap are owed to MLX" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    var orig: usize = 0;
    try mlx.check(mlx.mlx_set_cache_limit(&orig, 1 << 30));
    defer {
        var unused: usize = 0;
        _ = mlx.mlx_set_cache_limit(&unused, orig);
    }
    // Something for MLX's pool to hold: the hold empties it as it begins. A host array's buffer goes to the pool as it
    // is freed; an evaluated one's goes when its command buffer's completion runs, which may be after the hold began.
    {
        const bytes: usize = 16 << 20;
        const host = try std.testing.allocator.alloc(u8, bytes);
        defer std.testing.allocator.free(host);
        @memset(host, 1);
        const made = mlx.mlx_array_new_data(host.ptr, &[_]c_int{bytes}, 1, .uint8);
        _ = mlx.mlx_array_free(made);
        var pooled: usize = 0;
        try mlx.check(mlx.mlx_get_cache_memory(&pooled));
        try std.testing.expect(pooled >= bytes);
    }
    route.hold();
    var is_held = true;
    defer if (is_held) route.unhold();
    const calls = route.mlxCalls();
    var now: [4]usize = @splat(1);
    try mlx.check(mlx.mlx_get_active_memory(&now[0]));
    try mlx.check(mlx.mlx_get_cache_memory(&now[1]));
    try mlx.check(mlx.mlx_get_peak_memory(&now[2]));
    try mlx.check(mlx.mlx_get_external_memory(&now[3]));
    try std.testing.expectEqual(@as(usize, 0), now[1]);
    try std.testing.expect(now[2] >= now[0] and now[0] >= now[3]);
    try mlx.check(mlx.mlx_clear_cache());
    try mlx.check(mlx.mlx_reset_peak_memory());
    var peak: usize = 0;
    try mlx.check(mlx.mlx_get_peak_memory(&peak));
    try std.testing.expectEqual(now[0], peak);
    try std.testing.expectEqual(now[0] - now[3], mlx.transientPeak());
    var prev: usize = 0;
    try mlx.check(mlx.mlx_set_cache_limit(&prev, 5));
    try std.testing.expectEqual(@as(usize, 5), prev);
    try std.testing.expectEqual(@as(usize, 7), mlx.setTransientLimit(7));
    const tick = mlx.DecodeBuffers.begin();
    tick.end();
    try std.testing.expectEqual(calls, route.mlxCalls());
    route.unhold();
    is_held = false;
    // Owed, not dropped: the pool's cap reached MLX when the last hold ended.
    var after: usize = 0;
    try mlx.check(mlx.mlx_set_cache_limit(&after, orig));
    try std.testing.expectEqual(@as(usize, 5), after);
}

test "a turn of the engine's inside another asks MLX nothing, though MLX changed since it was read" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    route.hold();
    defer route.unhold();
    var ones = mlx.mlx_array_new();
    {
        const t = route.turnTo(false);
        defer t.end();
        try mlx.check(mlx.mlx_ones(&ones, &[_]c_int{ 1 << 10, 4 }, 2, .float32, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(ones));
    }
    // Work of the model on MLX done outside its turn: the one call counts as a break of MLX's rest.
    const breaks = mlx.rest_breaks.load(.monotonic);
    _ = mlx.mlx_array_free(ones);
    try std.testing.expectEqual(breaks + 1, mlx.rest_breaks.load(.monotonic));
    const calls = route.mlxCalls();
    {
        const outer = route.turnTo(true);
        defer outer.end();
        const inner = route.turnTo(true);
        defer inner.end();
        try std.testing.expect(route.active and route.mlx_at_rest.on.load(.acquire));
    }
    try std.testing.expectEqual(calls, route.mlxCalls());
}

test "beside a held scope a model on MLX finds its pool as its last turn left it" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    var cached: [2]usize = .{ 0, 0 };
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    for (&cached, 0..) |*bytes, held| {
        // What earlier work left on MLX's queue reaches its pool before the pool is emptied.
        try mlx.check(mlx.mlx_synchronize(s));
        _ = mlx.mlx_clear_cache();
        if (held == 1) route.hold();
        defer if (held == 1) route.unhold();
        {
            const t = route.turnTo(false);
            defer t.end();
            var ones = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_ones(&ones, &[_]c_int{ 1 << 18, 4 }, 2, .float32, s));
            try mlx.check(mlx.mlx_array_eval(ones));
            // The buffer is the pool's once the pass that wrote it is done.
            try mlx.check(mlx.mlx_synchronize(s));
            _ = mlx.mlx_array_free(ones);
        }
        const t = route.turnTo(false);
        defer t.end();
        try mlx.check(mlx.mlx_get_cache_memory(bytes));
        _ = mlx.mlx_clear_cache();
    }
    try std.testing.expect(cached[0] >= 4 << 18);
    try std.testing.expectEqual(cached[0], cached[1]);
}

test "an array of MLX's that reaches an op of the engine's at rest is refused by name, with no call into MLX" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    var buf: [512]u8 = undefined;
    _ = mlx.takeError(&buf);
    route.hold();
    defer route.unhold();
    var theirs = mlx.mlx_array_new();
    {
        const t = route.turnTo(false);
        defer t.end();
        try mlx.check(mlx.mlx_ones(&theirs, &[_]c_int{4}, 1, .float32, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(theirs));
    }
    defer {
        const t = route.turnTo(false);
        _ = mlx.mlx_array_free(theirs);
        t.end();
    }
    const xs = ramp(f32, 4, 1, 0);
    const ours = mlx.mlx_array_new_data(&xs, &[_]c_int{4}, 1, .float32);
    defer _ = mlx.mlx_array_free(ours);
    try std.testing.expect(core.isOurs(ours));
    const calls = route.mlxCalls();
    var sum: A = .{};
    try std.testing.expectError(error.MlxError, mlx.check(mlx.mlx_add(&sum, ours, theirs, core.stream())));
    try std.testing.expect(std.mem.indexOf(u8, mlx.takeError(&buf).?, "MlxAtRest") != null);
    try std.testing.expectEqual(calls, route.mlxCalls());
}

test "an array of MLX's the engine still binds when MLX's turn ends is freed inside that turn, not at rest" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    route.hold();
    defer route.unhold();
    const breaks = mlx.rest_breaks.load(.monotonic);
    {
        const t = route.turnTo(false);
        defer t.end();
        var theirs = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&theirs, &[_]c_int{ 1 << 12, 4 }, 2, .float32, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(theirs));
        // A pass of ours reads MLX's array, and both handles go before the pass has run.
        var sum: A = .{};
        try mlx.check(mlx.mlx_add(&sum, theirs, theirs, core.stream()));
        _ = mlx.mlx_array_free(sum);
        _ = mlx.mlx_array_free(theirs);
    }
    // The engine's next work, in its own turn, finds nothing of MLX's left to free.
    const xs = ramp(f32, 4, 1, 0);
    const ours = mlx.mlx_array_new_data(&xs, &[_]c_int{4}, 1, .float32);
    defer _ = mlx.mlx_array_free(ours);
    var twice: A = .{};
    defer _ = mlx.mlx_array_free(twice);
    try mlx.check(mlx.mlx_add(&twice, ours, ours, core.stream()));
    try mlx.check(mlx.mlx_array_eval(twice));
    try core.sync();
    try std.testing.expectEqual(breaks, mlx.rest_breaks.load(.monotonic));
}

test "a kernel config of MLX's freed at rest is owed to MLX's next turn, with no call into MLX until then" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    // A config MLX made while the engine was off, as a shared cache holds one a model on MLX launched.
    route.enabled = false;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    route.hold();
    var is_held = true;
    defer if (is_held) route.unhold();
    const calls = route.mlxCalls();
    try mlx.check(mlx.mlx_fast_metal_kernel_config_free(cfg));
    try std.testing.expectEqual(calls, route.mlxCalls());
    try std.testing.expect(mlx.owes());
    route.turnTo(false).end();
    try std.testing.expect(!mlx.owes());
    route.unhold();
    is_held = false;
}

test "a setting asked of MLX at rest is counted and owed to MLX's next turn; inside MLX's turn it is MLX's and none is counted" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    var orig: usize = 0;
    try mlx.check(mlx.mlx_set_cache_limit(&orig, 3 << 20));
    defer {
        var unused: usize = 0;
        _ = mlx.mlx_set_cache_limit(&unused, orig);
    }
    route.hold();
    var is_held = true;
    defer if (is_held) route.unhold();
    const swallows = mlx.rest_swallows.load(.monotonic);
    const breaks = mlx.rest_breaks.load(.monotonic);
    var prev: usize = 0;
    try mlx.check(mlx.mlx_set_cache_limit(&prev, 5 << 20));
    try mlx.check(mlx.mlx_clear_cache());
    try std.testing.expectEqual(swallows + 2, mlx.rest_swallows.load(.monotonic));
    {
        const t = route.turnTo(false);
        defer t.end();
        try mlx.check(mlx.mlx_set_cache_limit(&prev, 7 << 20));
        // The limit asked at rest reached MLX as its turn began.
        try std.testing.expectEqual(@as(usize, 5 << 20), prev);
        try mlx.check(mlx.mlx_clear_cache());
        // What a model on MLX frees stays in MLX's pool past its turn.
        var ones = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ones);
        try mlx.check(mlx.mlx_ones(&ones, &[_]c_int{ 1 << 20, 4 }, 2, .float32, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(ones));
    }
    try std.testing.expectEqual(swallows + 2, mlx.rest_swallows.load(.monotonic));
    try std.testing.expectEqual(breaks, mlx.rest_breaks.load(.monotonic));
    // A clear asked at rest is owed: MLX's pool empties when the last hold ends.
    try mlx.check(mlx.mlx_clear_cache());
    route.unhold();
    is_held = false;
    var cached: usize = 1;
    try mlx.check(mlx.mlx_get_cache_memory(&cached));
    try std.testing.expectEqual(@as(usize, 0), cached);
    try mlx.check(mlx.mlx_set_cache_limit(&prev, orig));
    try std.testing.expectEqual(@as(usize, 7 << 20), prev);
}

test "the wired limit a load asks for at rest is MLX's at its next turn, less what the engine wraps" {
    try mlx.requireGpu();
    const max_rec = mlx.maxRecommendedWorkingSet();
    if (max_rec == 0) return error.SkipZigTest;
    const was_enabled = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    var orig: usize = 0;
    try mlx.check(mlx.mlx_set_wired_limit(&orig, 1 << 30));
    defer {
        var unused: usize = 0;
        _ = mlx.mlx_set_wired_limit(&unused, orig);
    }
    route.hold();
    var is_held = true;
    defer if (is_held) route.unhold();
    const calls = route.mlxCalls();
    try std.testing.expectEqual(@as(?usize, null), mlx.applyWiredPolicy());
    try std.testing.expectEqual(calls, route.mlxCalls());
    try std.testing.expect(mlx.owes());
    var now: usize = 0;
    {
        const t = route.turnTo(false);
        defer t.end();
        try std.testing.expect(!mlx.owes());
        try mlx.check(mlx.mlx_set_wired_limit(&now, 1 << 30));
        try std.testing.expectEqual(max_rec -| @as(usize, @intCast(route.mappedTotal())), now);
    }
    // Owed again, and no turn of MLX's before the hold ends: the hold's end sets it.
    _ = mlx.applyWiredPolicy();
    route.unhold();
    is_held = false;
    try std.testing.expect(!mlx.owes());
    try mlx.check(mlx.mlx_set_wired_limit(&now, orig));
    try std.testing.expectEqual(max_rec -| @as(usize, @intCast(route.mappedTotal())), now);
}

test "a config MLX launched, dropped in a turn of the engine's, has its twin freed at MLX's next turn" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    const names_in = [_][*:0]const u8{"x"};
    const names_out = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&names_in, names_in.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&names_out, names_out.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_owed_twin_probe", iv, ov, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + 1.0f;", "", true, false);
    defer _ = mlx.mlx_fast_metal_kernel_free(k);
    const xs = ramp(f32, 4, 1, 0);
    const x = hostArray(f32, &xs, &.{4}, .float32);
    defer _ = mlx.mlx_array_free(x);
    const inputs = mlx.mlx_vector_array_new_data(&[_]A{x}, 1);
    defer _ = mlx.mlx_vector_array_free(inputs);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    try std.testing.expect(route.isConfig(cfg));
    {
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{4}, 1, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 4, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 4, 1, 1));
        var outs = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(outs);
        const s = mlx.gpuStream();
        defer _ = mlx.mlx_stream_free(s);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, k, inputs, cfg, s));
        try std.testing.expect(route.configOf(cfg).twin != null);
    }
    route.hold();
    var is_held = true;
    defer if (is_held) route.unhold();
    const calls = route.mlxCalls();
    _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try std.testing.expectEqual(calls, route.mlxCalls());
    try std.testing.expect(mlx.owes());
    {
        const t = route.turnTo(false);
        defer t.end();
        try std.testing.expect(!mlx.owes());
        try std.testing.expectEqual(calls + 1, route.mlxCalls());
    }
    route.unhold();
    is_held = false;
}

test "engine quantize gives MLX's codes, scales and biases: affine 8-bit groups of 128 over bf16 and 4-bit groups of 64 over f32" {
    try mlx.requireGpu();
    const Build = struct {
        fn part(comptime group: c_int, comptime bits: c_int, comptime at: usize) fn (S, []const A) anyerror!A {
            return struct {
                fn f(s: S, in: []const A) !A {
                    var v: V = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(v);
                    try mlx.check(mlx.mlx_quantize(&v, in[0], mlx.mlx_optional_int.some(group), mlx.mlx_optional_int.some(bits), "affine", .{}, s));
                    var o: A = .{};
                    try mlx.check(mlx.mlx_vector_array_get(&o, v, at));
                    return o;
                }
            }.f;
        }
    };
    // Groups that are all positive, all negative, mixed, and all zero: every arm of the scale and bias choice.
    var values: [3 * 512]f32 = undefined;
    for (&values, 0..) |*v, i| {
        const g = i / 128;
        const x = @as(f32, @floatFromInt((i * 37) % 251)) / 251.0;
        v.* = switch (g % 4) {
            0 => x + 0.25,
            1 => -x - 0.5,
            2 => x * 3 - 1.5,
            else => 0,
        };
    }
    const w32 = hostArray(f32, &values, &.{ 3, 512 }, .float32);
    defer _ = mlx.mlx_array_free(w32);
    const wbf = try castByMlx(w32, .bfloat16);
    defer _ = mlx.mlx_array_free(wbf);
    inline for (0..3) |at| {
        try expectSame(Build.part(128, 8, at), &.{wbf});
        try expectSame(Build.part(64, 4, at), &.{w32});
    }
}

test "engine vector-matrix products give MLX's bytes: a row against a transposed weight, a short row against a wide matrix, a matrix against a column" {
    try mlx.requireGpu();
    const Build = struct {
        fn againstTransposed(s: S, in: []const A) !A {
            var wt: A = .{};
            defer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_transpose(&wt, in[1], s));
            var o: A = .{};
            try mlx.check(mlx.mlx_matmul(&o, in[0], wt, s));
            return o;
        }
        fn plain(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_matmul(&o, in[0], in[1], s));
            return o;
        }
    };
    const xs = ramp(f32, 5120, 2, -1);
    const ws = ramp(f32, 32 * 5120, 0.2, -0.1);
    const x32 = hostArray(f32, &xs, &.{ 1, 5120 }, .float32);
    defer _ = mlx.mlx_array_free(x32);
    const w32 = hostArray(f32, &ws, &.{ 32, 5120 }, .float32);
    defer _ = mlx.mlx_array_free(w32);
    try expectSame(Build.againstTransposed, &.{ x32, w32 });
    const x16 = try castByMlx(x32, .bfloat16);
    defer _ = mlx.mlx_array_free(x16);
    const w16 = try castByMlx(w32, .bfloat16);
    defer _ = mlx.mlx_array_free(w16);
    try expectSame(Build.againstTransposed, &.{ x16, w16 });

    const short = hostArray(f32, xs[0..4], &.{ 1, 1, 4 }, .float32);
    defer _ = mlx.mlx_array_free(short);
    const wide = hostArray(f32, ws[0 .. 4 * 5120], &.{ 1, 4, 5120 }, .float32);
    defer _ = mlx.mlx_array_free(wide);
    try expectSame(Build.plain, &.{ short, wide });

    const tall = hostArray(f32, ws[0 .. 48 * 300], &.{ 48, 300 }, .float32);
    defer _ = mlx.mlx_array_free(tall);
    const column = hostArray(f32, xs[0..300], &.{300}, .float32);
    defer _ = mlx.mlx_array_free(column);
    try expectSame(Build.plain, &.{ tall, column });
}

test "engine matrix products give MLX's bytes: rows against a weight, two matrices, a long inner axis, batches, dot products" {
    try mlx.requireGpu();
    const Build = struct {
        fn plain(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_matmul(&o, in[0], in[1], s));
            return o;
        }
        fn againstTransposed(s: S, in: []const A) !A {
            var wt: A = .{};
            defer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_transpose(&wt, in[1], s));
            var o: A = .{};
            try mlx.check(mlx.mlx_matmul(&o, in[0], wt, s));
            return o;
        }
        /// `in[0]` with its first two axes swapped, so its batch is not one run of memory.
        fn swappedBatch(s: S, in: []const A) !A {
            var turned: A = .{};
            defer _ = mlx.mlx_array_free(turned);
            try mlx.check(mlx.mlx_transpose_axes(&turned, in[0], &[_]c_int{ 1, 0, 2, 3 }, 4, s));
            var o: A = .{};
            try mlx.check(mlx.mlx_matmul(&o, turned, in[1], s));
            return o;
        }
    };
    const xs = ramp(f32, 24 * 1024, 2, -1);
    const ws = ramp(f32, 1024 * 200, 1, -0.5);
    const Case = struct { a: []const c_int, b: []const c_int, half: bool, build: fn (S, []const A) anyerror!A };
    const cases = [_]Case{
        // Rows against a transposed weight: one, two and three streams of the weight, then too many rows for that.
        .{ .a = &.{ 3, 64 }, .b = &.{ 128, 64 }, .half = true, .build = Build.againstTransposed },
        .{ .a = &.{ 8, 64 }, .b = &.{ 128, 64 }, .half = true, .build = Build.againstTransposed },
        .{ .a = &.{ 12, 64 }, .b = &.{ 48, 64 }, .half = true, .build = Build.againstTransposed },
        .{ .a = &.{ 16, 64 }, .b = &.{ 128, 64 }, .half = true, .build = Build.againstTransposed },
        .{ .a = &.{ 5, 64 }, .b = &.{ 128, 64 }, .half = false, .build = Build.againstTransposed },
        // Two matrices as they lie.
        .{ .a = &.{ 4, 96 }, .b = &.{ 96, 200 }, .half = false, .build = Build.plain },
        .{ .a = &.{ 70, 96 }, .b = &.{ 96, 200 }, .half = true, .build = Build.plain },
        // An inner axis long against the result: the product is summed from parts.
        .{ .a = &.{ 4, 1024 }, .b = &.{ 64, 1024 }, .half = false, .build = Build.againstTransposed },
        .{ .a = &.{ 20, 1024 }, .b = &.{ 1024, 64 }, .half = true, .build = Build.plain },
        // Batches: one run of memory, a matrix shared by every batch, a batch folded into the rows, a broadcast
        // batch axis, a batch that is not one run of memory, and one row per batch.
        .{ .a = &.{ 2, 4, 5, 32 }, .b = &.{ 2, 4, 32, 7 }, .half = true, .build = Build.plain },
        .{ .a = &.{ 2, 5, 32 }, .b = &.{ 32, 7 }, .half = true, .build = Build.plain },
        .{ .a = &.{ 6, 5, 32 }, .b = &.{ 1, 32, 7 }, .half = true, .build = Build.plain },
        .{ .a = &.{ 2, 3, 5, 32 }, .b = &.{ 3, 32, 7 }, .half = true, .build = Build.plain },
        .{ .a = &.{ 3, 2, 5, 32 }, .b = &.{ 2, 3, 32, 7 }, .half = true, .build = Build.swappedBatch },
        .{ .a = &.{ 2, 3, 1, 32 }, .b = &.{ 2, 3, 32, 7 }, .half = true, .build = Build.plain },
        .{ .a = &.{ 2, 3, 1, 32 }, .b = &.{ 3, 32, 7 }, .half = false, .build = Build.plain },
        // One row against one column, and two vectors.
        .{ .a = &.{ 1, 288 }, .b = &.{ 288, 1 }, .half = false, .build = Build.plain },
        .{ .a = &.{ 1, 20000 }, .b = &.{ 20000, 1 }, .half = true, .build = Build.plain },
        .{ .a = &.{300}, .b = &.{300}, .half = true, .build = Build.plain },
    };
    inline for (cases) |case| {
        var na: usize = 1;
        for (case.a) |d| na *= @intCast(d);
        var nb: usize = 1;
        for (case.b) |d| nb *= @intCast(d);
        const a32 = hostArray(f32, xs[0..na], case.a, .float32);
        defer _ = mlx.mlx_array_free(a32);
        const b32 = hostArray(f32, ws[0..nb], case.b, .float32);
        defer _ = mlx.mlx_array_free(b32);
        if (case.half) {
            const a16 = try castByMlx(a32, .bfloat16);
            defer _ = mlx.mlx_array_free(a16);
            const b16 = try castByMlx(b32, .bfloat16);
            defer _ = mlx.mlx_array_free(b16);
            try expectSameOrCloseNax(case.build, &.{ a16, b16 });
        } else try expectSameOrCloseNax(case.build, &.{ a32, b32 });
    }
}

test "engine softmax, mean, negative, argmax, repeat, stack and take along an axis give MLX's bytes" {
    try mlx.requireGpu();
    const Build = struct {
        fn softLast(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_softmax_axis(&o, in[0], -1, true, s));
            return o;
        }
        fn softMid(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_softmax_axis(&o, in[0], 1, true, s));
            return o;
        }
        fn mean(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_mean_axis(&o, in[0], 1, true, s));
            return o;
        }
        fn negative(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_negative(&o, in[0], s));
            return o;
        }
        fn argmax(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_argmax_axis(&o, in[0], -1, false, s));
            return o;
        }
        fn repeat(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_repeat_axis(&o, in[0], 3, -1, s));
            return o;
        }
        fn stack(s: S, in: []const A) !A {
            const v = mlx.mlx_vector_array_new_data(&[_]A{ in[0], in[0] }, 2);
            defer _ = mlx.mlx_vector_array_free(v);
            var o: A = .{};
            try mlx.check(mlx.mlx_stack_axis(&o, v, 1, s));
            return o;
        }
        fn along(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_take_along_axis(&o, in[0], in[1], 1, s));
            return o;
        }
    };
    const xs = ramp(f32, 4 * 6 * 40, 6, -3);
    const x = hostArray(f32, &xs, &.{ 4, 6, 40 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    const x16 = try castByMlx(x, .bfloat16);
    defer _ = mlx.mlx_array_free(x16);
    inline for (.{ Build.softLast, Build.softMid, Build.negative, Build.argmax, Build.repeat, Build.stack }) |f| {
        try expectSame(f, &.{x});
        try expectSame(f, &.{x16});
    }
    try expectSame(Build.mean, &.{x});
    const picks = ramp(i32, 4 * 3 * 40, 6, 0);
    const idx = hostArray(i32, &picks, &.{ 4, 3, 40 }, .int32);
    defer _ = mlx.mlx_array_free(idx);
    try expectSame(Build.along, &.{ x, idx });
}

test "the engine reads a strided MLX view through its strides" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    const data_f = ramp(f32, 6 * 50, 8, -4);
    const base = hostArray(f32, &data_f, &.{ 6, 50 }, .float32);
    defer _ = mlx.mlx_array_free(base);
    var turned: A = .{};
    defer _ = mlx.mlx_array_free(turned);
    try mlx.check(mlx.mlx_transpose(&turned, base, gpu));
    var view: A = .{};
    defer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_slice(&view, turned, &[_]c_int{ 3, 1 }, 2, &[_]c_int{ 47, 6 }, 2, &[_]c_int{ 2, 1 }, 2, gpu));
    try mlx.check(mlx.mlx_array_eval(view));
    const Build = struct {
        fn doubled(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_add(&o, in[0], in[0], s));
            return o;
        }
        fn rowSums(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_max_axis(&o, in[0], 0, false, s));
            return o;
        }
    };
    try expectSame(Build.doubled, &.{view});
    try expectSame(Build.rowSums, &.{view});
}

/// An add, a vector-matrix product and a sum over an axis on the engine, queued together and read once: their bytes.
fn addMatmulSum() ![492]u8 {
    const gpu_data = ramp(f32, 60, 6, -3);
    const w_data = ramp(f32, 48 * 300, 0.2, -0.1);
    const x_data = ramp(f32, 300, 2, -1);
    const a = hostArray(f32, &gpu_data, &.{ 3, 4, 5 }, .float32);
    defer _ = mlx.mlx_array_free(a);
    const w = hostArray(f32, &w_data, &.{ 48, 300 }, .float32);
    defer _ = mlx.mlx_array_free(w);
    const x = hostArray(f32, &x_data, &.{300}, .float32);
    defer _ = mlx.mlx_array_free(x);
    const s = core.stream();
    var results: [3]A = .{ .{}, .{}, .{} };
    defer for (results) |r| {
        if (r.ctx != null) _ = mlx.mlx_array_free(r);
    };
    try mlx.check(mlx.mlx_add(&results[0], a, a, s));
    try mlx.check(mlx.mlx_matmul(&results[1], w, x, s));
    try mlx.check(mlx.mlx_sum_axis(&results[2], a, 1, true, s));
    var out: [492]u8 = undefined;
    var at: usize = 0;
    for (results) |r| {
        try mlx.check(mlx.mlx_array_eval(r));
        const n = mlx.mlx_array_size(r) * mlx.mlx_array_itemsize(r);
        @memcpy(out[at..][0..n], mlx.mlx_array_data_uint8(r).?[0..n]);
        at += n;
    }
    try t_std.expectEqual(out.len, at);
    return out;
}

test "with the kernel profile on, each dispatch is its own command buffer and the profile names it" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    core.kernel_prof_hook = true;
    defer core.kernel_prof_hook = null;
    try core.sync();
    core.resetKernelProfile();
    const before = core.stats();
    _ = try addMatmulSum();
    const after = core.stats();
    const dispatches = after.dispatches - before.dispatches;
    try t_std.expectEqual(@as(u64, 3), dispatches);
    try t_std.expectEqual(dispatches, after.submits - before.submits);
    var counted: u64 = 0;
    var saw_gemv = false;
    var saw_reduce = false;
    for (core.kernelProfile()) |k| {
        counted += k.dispatches;
        try t_std.expect(k.name.len > 0);
        try t_std.expect(k.total_ns > 0 and k.max_ns > 0 and k.max_ns <= k.total_ns);
        saw_gemv = saw_gemv or std.mem.indexOf(u8, k.name, "gemv") != null;
        saw_reduce = saw_reduce or std.mem.indexOf(u8, k.name, "reduce") != null;
    }
    try t_std.expectEqual(dispatches, counted);
    try t_std.expect(saw_gemv and saw_reduce);
    core.resetKernelProfile();
    try t_std.expectEqual(@as(usize, 0), core.kernelProfile().len);
}

test "with the kernel profile on, each row carries the bytes its op binds to read and write, and no op waits for the one before" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    core.kernel_prof_hook = true;
    defer core.kernel_prof_hook = null;
    const values = ramp(f32, 60, 6, -3);
    const host = hostArray(f32, &values, &.{ 3, 4, 5 }, .float32);
    defer _ = mlx.mlx_array_free(host);
    // x is the engine's own, so each add binds one store twice.
    var x: A = .{};
    try mlx.check(mlx.mlx_add(&x, host, host, core.stream()));
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_array_eval(x));
    core.resetKernelProfile();
    const before = core.stats();
    for (0..3) |_| {
        var y: A = .{};
        try mlx.check(mlx.mlx_add(&y, x, x, core.stream()));
        _ = mlx.mlx_array_free(x);
        x = y;
    }
    const mid = core.stats();
    try t_std.expectEqual(before.waits, mid.waits);
    try mlx.check(mlx.mlx_array_eval(x));
    try t_std.expectEqual(@as(u64, 3), core.stats().submits - before.submits);
    // An unrolled loop makes a site an add: x + x reads x's 240 bytes once and writes 240.
    var sum: core.KernelStat = .{ .name = "", .dispatches = 0, .total_ns = 0, .max_ns = 0 };
    for (core.kernelProfile()) |r| {
        try t_std.expect(std.mem.indexOf(u8, r.name, "add") != null);
        sum.dispatches += r.dispatches;
        sum.total_ns += r.total_ns;
        sum.read_bytes += r.read_bytes;
        sum.write_bytes += r.write_bytes;
    }
    try t_std.expectEqual(@as(u64, 3), sum.dispatches);
    try t_std.expectEqual(@as(u64, 3 * 240), sum.read_bytes);
    try t_std.expectEqual(@as(u64, 3 * 240), sum.write_bytes);
    try t_std.expect(sum.total_ns > 0);
    core.resetKernelProfile();
}

noinline fn profiledAdd(x: A) !A {
    var y: A = .{};
    try mlx.check(mlx.mlx_add(&y, x, x, core.stream()));
    return y;
}

test "with the kernel profile on, one kernel made at two sites is two rows, each holding the return addresses of the code that made it" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    core.kernel_prof_hook = true;
    defer core.kernel_prof_hook = null;
    const values = ramp(f32, 60, 6, -3);
    const host = hostArray(f32, &values, &.{ 3, 4, 5 }, .float32);
    defer _ = mlx.mlx_array_free(host);
    var x: A = .{};
    try mlx.check(mlx.mlx_add(&x, host, host, core.stream()));
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_array_eval(x));
    core.resetKernelProfile();
    const a = try profiledAdd(x);
    defer _ = mlx.mlx_array_free(a);
    const b = try profiledAdd(x);
    defer _ = mlx.mlx_array_free(b);
    try mlx.check(mlx.mlx_array_eval(b));
    const rows = core.kernelProfile();
    try t_std.expectEqual(@as(usize, 2), rows.len);
    // Each row holds a return address into the function that asked for the add; the two differ by the test's call.
    const start = @intFromPtr(&profiledAdd);
    for (rows) |r| {
        const in = for (r.site[0..r.site_n]) |addr| {
            if (addr > start and addr < start + 4096) break true;
        } else false;
        try t_std.expect(in);
    }
    try t_std.expect(!std.mem.eql(usize, rows[0].site[0..rows[0].site_n], rows[1].site[0..rows[1].site_n]));
    core.resetKernelProfile();
}

test "the kernel profile leaves values as they were" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const plain = try addMatmulSum();
    core.kernel_prof_hook = true;
    defer core.kernel_prof_hook = null;
    const profiled = try addMatmulSum();
    try t_std.expectEqualSlices(u8, &plain, &profiled);
}

test "the double switch runs the kernels it names twice and leaves values as they were" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const plain = try addMatmulSum();
    core.kernel_double_hook = "gemv";
    defer core.kernel_double_hook = null;
    const before = core.stats();
    const doubled = try addMatmulSum();
    const after = core.stats();
    try t_std.expectEqual(@as(u64, 3), after.dispatches - before.dispatches);
    try t_std.expectEqual(@as(u64, 1), after.doubled - before.doubled);
    try t_std.expectEqualSlices(u8, &plain, &doubled);
}

test "with the kernel profile off, the profile is empty and the three ops share one command buffer" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    core.kernel_prof_hook = false;
    defer core.kernel_prof_hook = null;
    try core.sync();
    core.resetKernelProfile();
    const before = core.stats();
    _ = try addMatmulSum();
    const after = core.stats();
    try t_std.expectEqual(@as(u64, 3), after.dispatches - before.dispatches);
    try t_std.expectEqual(@as(u64, 1), after.submits - before.submits);
    try t_std.expectEqual(@as(usize, 0), core.kernelProfile().len);
}

// ── The sampled verdict's ops ──

fn build1(comptime f: anytype) fn (S, []const A) anyerror!A {
    return struct {
        fn build(s: S, in: []const A) anyerror!A {
            var o: A = .{};
            try mlx.check(f(&o, in[0], s));
            return o;
        }
    }.build;
}

fn buildAxis(comptime f: anytype, comptime axis: c_int) fn (S, []const A) anyerror!A {
    return struct {
        fn build(s: S, in: []const A) anyerror!A {
            var o: A = .{};
            try mlx.check(f(&o, in[0], axis, s));
            return o;
        }
    }.build;
}

/// `ramp` rounded down to quarters, so a row holds many equal values.
fn tied(comptime T: type, comptime n: usize) [n]T {
    var out = ramp(T, n, 6, -3);
    for (&out) |*v| v.* = @floatCast(@floor(@as(f32, @floatCast(v.*)) * 4) / 4);
    return out;
}

test "engine log gives MLX's bytes: f32 and bf16, over a row with zeros" {
    try mlx.requireGpu();
    var values = ramp(f32, 130, 1, 0);
    values[3] = 0;
    values[77] = 0;
    values[100] = 1;
    const x = hostArray(f32, &values, &.{ 2, 65 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    const x16 = try castByMlx(x, .bfloat16);
    defer _ = mlx.mlx_array_free(x16);
    try expectSame(build1(mlx.mlx_log), &.{x});
    try expectSame(build1(mlx.mlx_log), &.{x16});
}

test "engine sort and argsort give MLX's bytes: ties, one block and many, a block of rows, a strided view" {
    try mlx.requireGpu();
    const Build = struct {
        fn sliced(s: S, in: []const A) !A {
            var order: A = .{};
            defer _ = mlx.mlx_array_free(order);
            try mlx.check(mlx.mlx_argsort_axis(&order, in[0], -1, s));
            var head: A = .{};
            defer _ = mlx.mlx_array_free(head);
            const extent = mlx.getShape(order);
            try mlx.check(mlx.mlx_slice(&head, order, &.{ 0, 0, 0 }, 3, &.{ extent[0], extent[1], 40 }, 3, &.{ 1, 1, 1 }, 3, s));
            var o: A = .{};
            try mlx.check(mlx.mlx_sort_axis(&o, head, -1, s));
            return o;
        }
        fn negated(s: S, in: []const A) !A {
            var neg: A = .{};
            defer _ = mlx.mlx_array_free(neg);
            try mlx.check(mlx.mlx_negative(&neg, in[0], s));
            var o: A = .{};
            try mlx.check(mlx.mlx_argsort_axis(&o, neg, -1, s));
            return o;
        }
    };
    const vocab = 129280;
    const shapes = [_][]const c_int{ &.{ 1, 1, 40 }, &.{ 1, 3, 200 }, &.{ 1, 2, 2309 }, &.{ 1, 1, vocab }, &.{ 7, 1024 } };
    const row = tied(f32, vocab);
    const rows = tied(f32, 2 * 2309);
    const many = tied(f32, 3 * 200);
    const short = tied(f32, 40);
    const wide = tied(f32, 7 * 1024);
    const sources = [_][]const f32{ &short, &many, &rows, &row, &wide };
    for (shapes, sources) |extent, values| {
        const x = hostArray(f32, values, extent, .float32);
        defer _ = mlx.mlx_array_free(x);
        const x16 = try castByMlx(x, .bfloat16);
        defer _ = mlx.mlx_array_free(x16);
        for ([_]A{ x, x16 }) |input| {
            try expectSame(buildAxis(mlx.mlx_argsort_axis, -1), &.{input});
            try expectSame(buildAxis(mlx.mlx_sort_axis, -1), &.{input});
            try expectSame(Build.negated, &.{input});
        }
    }
    const x = hostArray(f32, &rows, &.{ 1, 2, 2309 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    try expectSame(Build.sliced, &.{x});

    // Non-contiguous & non-last-axis views across all five active dtypes (materialized contiguous in sort.zig).
    const ViewSort = struct {
        fn over(comptime axis: c_int, comptime arg: bool, comptime transposed: bool) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var v: A = .{};
                    defer _ = mlx.mlx_array_free(v);
                    if (transposed) {
                        try mlx.check(mlx.mlx_transpose_axes(&v, in[0], &[_]c_int{ 2, 0, 1 }, 3, s));
                    } else {
                        try mlx.check(mlx.mlx_slice(&v, in[0], &[_]c_int{ 0, 1, 1 }, 3, &[_]c_int{ 3, 5, 19 }, 3, &[_]c_int{ 1, 1, 2 }, 3, s));
                    }
                    var o: A = .{};
                    try mlx.check(if (arg) mlx.mlx_argsort_axis(&o, v, axis, s) else mlx.mlx_sort_axis(&o, v, axis, s));
                    return o;
                }
            }.build;
        }
    };
    const grid_vals = tied(f32, 3 * 5 * 19);
    const gx = hostArray(f32, &grid_vals, &.{ 3, 5, 19 }, .float32);
    defer _ = mlx.mlx_array_free(gx);
    inline for (.{ mlx.mlx_dtype.float32, mlx.mlx_dtype.bfloat16, mlx.mlx_dtype.float16, mlx.mlx_dtype.int32, mlx.mlx_dtype.uint32 }) |dt| {
        const gt = if (dt == .float32) gx else try castByMlx(gx, dt);
        defer if (dt != .float32) {
            _ = mlx.mlx_array_free(gt);
        };
        inline for (.{ false, true }) |transposed| inline for (.{ -1, 0, 1 }) |axis| inline for (.{ false, true }) |arg| {
            try expectSame(ViewSort.over(axis, arg, transposed), &.{gt});
        };
    }

    // Non-contiguous multi-block sort/argsort (n > 2048 strided/transposed along last axis) and 1-D/4-D views.
    const mb_vals = tied(f32, 2309 * 2);
    const mb_x = hostArray(f32, &mb_vals, &.{ 2309, 2 }, .float32);
    defer _ = mlx.mlx_array_free(mb_x);
    const MbNonContig = struct {
        fn run(comptime arg: bool) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var tr: A = .{};
                    defer _ = mlx.mlx_array_free(tr);
                    try mlx.check(mlx.mlx_transpose_axes(&tr, in[0], &[_]c_int{ 1, 0 }, 2, s));
                    var o: A = .{};
                    try mlx.check(if (arg) mlx.mlx_argsort_axis(&o, tr, -1, s) else mlx.mlx_sort_axis(&o, tr, -1, s));
                    return o;
                }
            }.build;
        }
    };
    try expectSame(MbNonContig.run(false), &.{mb_x});
    try expectSame(MbNonContig.run(true), &.{mb_x});
    const d1_vals = tied(f32, 37);
    const d1_x = hostArray(f32, &d1_vals, &.{37}, .float32);
    defer _ = mlx.mlx_array_free(d1_x);
    try expectSame(buildAxis(mlx.mlx_sort_axis, 0), &.{d1_x});
    try expectSame(buildAxis(mlx.mlx_argsort_axis, 0), &.{d1_x});
    const d4_vals = tied(f32, 2 * 3 * 5 * 7);
    const d4_x = hostArray(f32, &d4_vals, &.{ 2, 3, 5, 7 }, .float32);
    defer _ = mlx.mlx_array_free(d4_x);
    try expectSame(buildAxis(mlx.mlx_sort_axis, 1), &.{d4_x});
    try expectSame(buildAxis(mlx.mlx_argsort_axis, -3), &.{d4_x});

    // Dropped narrow integer dtypes plus 64-bit ints and bool are refused by name on both sort and argsort.
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const s = core.stream();
    var buf: [512]u8 = undefined;
    _ = mlx.takeError(&buf);
    for ([_]mlx.mlx_dtype{ .uint8, .uint16, .int8, .int16, .int64, .uint64, .bool_ }) |dt| {
        const refused = try castByMlx(gx, dt);
        defer _ = mlx.mlx_array_free(refused);
        var o: A = .{};
        defer if (o.ctx != null) {
            _ = mlx.mlx_array_free(o);
        };
        try expectRefused(mlx.mlx_sort_axis(&o, refused, -1, s), "sort", "dtype");
        try expectRefused(mlx.mlx_argsort_axis(&o, refused, -1, s), "argsort", "dtype");
    }
}

test "engine cumsum gives MLX's bytes: forward exclusive and inclusive, short rows, a vocabulary row, a long row, integers along any axis, and refuses reverse or narrow ints" {
    try mlx.requireGpu();
    const Build = struct {
        fn scan(comptime reverse: bool, comptime inclusive: bool) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var o: A = .{};
                    try mlx.check(mlx.mlx_cumsum(&o, in[0], -1, reverse, inclusive, s));
                    return o;
                }
            }.build;
        }
        fn along(comptime axis: c_int, comptime reverse: bool, comptime inclusive: bool) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var o: A = .{};
                    try mlx.check(mlx.mlx_cumsum(&o, in[0], axis, reverse, inclusive, s));
                    return o;
                }
            }.build;
        }
    };
    const vocab = 129280;
    const shapes = [_][]const c_int{ &.{ 1, 4, 40 }, &.{ 3, 6000 }, &.{ 2, 7000 }, &.{vocab}, &.{ 1, 2, vocab } };
    const a = ramp(f32, 4 * 40, 0.02, 0);
    const b = ramp(f32, 3 * 6000, 0.002, 0);
    const c = ramp(f32, 2 * 7000, 0.002, 0);
    const d = ramp(f32, vocab, 0.0002, 0);
    const e = ramp(f32, 2 * vocab, 0.0002, 0);
    const sources = [_][]const f32{ &a, &b, &c, &d, &e };
    for (shapes, sources) |extent, values| {
        const x = hostArray(f32, values, extent, .float32);
        defer _ = mlx.mlx_array_free(x);
        try expectSame(Build.scan(false, false), &.{x});
        try expectSame(Build.scan(false, true), &.{x});
    }
    // Integers: the last axis and a middle one (materialized contiguous, bit-identical by associativity).
    var counts: [3 * 5 * 300]i32 = undefined;
    for (&counts, 0..) |*v, i| v.* = @intCast(i * 7919 % 13);
    const n = hostArray(i32, &counts, &.{ 3, 5, 300 }, .int32);
    defer _ = mlx.mlx_array_free(n);
    try expectSame(Build.scan(false, true), &.{n});
    try expectSame(Build.scan(false, false), &.{n});
    try expectSame(Build.along(1, false, true), &.{n});
    try expectSame(Build.along(0, false, false), &.{n});
    // `seen_penalty.zig:128` shape `[1, L, V]` int32 along axis 1 (both L=1 and L=4), plus 4-D non-last-axis,
    // 1-D strided slice, and non-last-axis broadcast (0-stride).
    const seen4 = hostArray(i32, counts[0 .. 4 * 512], &.{ 1, 4, 512 }, .int32);
    defer _ = mlx.mlx_array_free(seen4);
    try expectSame(Build.along(1, false, true), &.{seen4});
    try expectSame(Build.along(1, false, false), &.{seen4});
    const seen1 = hostArray(i32, counts[0..512], &.{ 1, 1, 512 }, .int32);
    defer _ = mlx.mlx_array_free(seen1);
    try expectSame(Build.along(1, false, true), &.{seen1});
    try expectSame(Build.along(1, false, false), &.{seen1});
    const n4d = hostArray(i32, counts[0 .. 2 * 3 * 4 * 5], &.{ 2, 3, 4, 5 }, .int32);
    defer _ = mlx.mlx_array_free(n4d);
    try expectSame(Build.along(1, false, true), &.{n4d});
    try expectSame(Build.along(-3, false, false), &.{n4d});
    const ScanViews = struct {
        fn strided1d(s: S, in: []const A) !A {
            var sl: A = .{};
            defer _ = mlx.mlx_array_free(sl);
            try mlx.check(mlx.mlx_slice(&sl, in[0], &[_]c_int{1}, 1, &[_]c_int{60}, 1, &[_]c_int{2}, 1, s));
            var o: A = .{};
            try mlx.check(mlx.mlx_cumsum(&o, sl, 0, false, true, s));
            return o;
        }
        fn broadcastAxis1(s: S, in: []const A) !A {
            var bc: A = .{};
            defer _ = mlx.mlx_array_free(bc);
            try mlx.check(mlx.mlx_broadcast_to(&bc, in[0], &[_]c_int{ 2, 5, 7 }, 3, s));
            var o: A = .{};
            try mlx.check(mlx.mlx_cumsum(&o, bc, 1, false, false, s));
            return o;
        }
    };
    const n1d = hostArray(i32, counts[0..64], &.{64}, .int32);
    defer _ = mlx.mlx_array_free(n1d);
    try expectSame(ScanViews.strided1d, &.{n1d});
    const nbc = hostArray(i32, counts[0 .. 2 * 7], &.{ 2, 1, 7 }, .int32);
    defer _ = mlx.mlx_array_free(nbc);
    try expectSame(ScanViews.broadcastAxis1, &.{nbc});

    // Reverse scans and unsupported dtypes (narrow ints + 64-bit ints) are refused by name.
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const s = core.stream();
    var buf: [512]u8 = undefined;
    _ = mlx.takeError(&buf);
    const x_small = hostArray(f32, &a, &.{ 1, 4, 40 }, .float32);
    defer _ = mlx.mlx_array_free(x_small);
    var o: A = .{};
    defer if (o.ctx != null) {
        _ = mlx.mlx_array_free(o);
    };
    try expectRefused(mlx.mlx_cumsum(&o, x_small, -1, true, false, s), "cumsum", "reverse");
    try expectRefused(mlx.mlx_cumsum(&o, x_small, -1, true, true, s), "cumsum", "reverse");
    try expectRefused(mlx.mlx_cumsum(&o, n, 0, true, false, s), "cumsum", "reverse");
    for ([_]mlx.mlx_dtype{ .uint8, .uint16, .int8, .int16, .int64, .uint64 }) |dt| {
        const refused = try castByMlx(n, dt);
        defer _ = mlx.mlx_array_free(refused);
        try expectRefused(mlx.mlx_cumsum(&o, refused, -1, false, true, s), "cumsum", "dtype");
    }
}

test "engine cumsum over views: exact on unit-stride and integers, numerically exact on strided floats, and refuses reverse" {
    try mlx.requireGpu();
    const Build = struct {
        fn turn(s: S, a: A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_transpose_axes(&o, a, &[_]c_int{ 2, 0, 1 }, 3, s));
            return o;
        }
        fn whole(s: S, a: A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_array_set(&o, a));
            _ = s;
            return o;
        }
        /// Rows 0..3 of the turned view's middle axis: no gap in memory, so unit-stride scans run in place.
        fn turnedDense(s: S, a: A) !A {
            const turned = try turn(s, a);
            defer _ = mlx.mlx_array_free(turned);
            var o: A = .{};
            try mlx.check(mlx.mlx_slice(&o, turned, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 37, 3, 7 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            return o;
        }
        /// Every other element of the turned view's first axis: gaps, so both engines scan a copy.
        fn turnedGaps(s: S, a: A) !A {
            const turned = try turn(s, a);
            defer _ = mlx.mlx_array_free(turned);
            var o: A = .{};
            try mlx.check(mlx.mlx_slice(&o, turned, &[_]c_int{ 1, 0, 0 }, 3, &[_]c_int{ 37, 6, 7 }, 3, &[_]c_int{ 2, 1, 1 }, 3, s));
            return o;
        }
        fn over(comptime view: anytype, comptime axis: c_int, comptime inclusive: bool) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    const v = try view(s, in[0]);
                    defer _ = mlx.mlx_array_free(v);
                    var o: A = .{};
                    try mlx.check(mlx.mlx_cumsum(&o, v, axis, false, inclusive, s));
                    return o;
                }
            }.build;
        }
        fn overAsF32(comptime view: anytype, comptime axis: c_int, comptime inclusive: bool) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    const v = try view(s, in[0]);
                    defer _ = mlx.mlx_array_free(v);
                    var raw: A = .{};
                    defer _ = mlx.mlx_array_free(raw);
                    try mlx.check(mlx.mlx_cumsum(&raw, v, axis, false, inclusive, s));
                    var o: A = .{};
                    try mlx.check(mlx.mlx_astype(&o, raw, .float32, s));
                    return o;
                }
            }.build;
        }
    };
    const values = ramp(f32, 6 * 7 * 37, 8, -4);
    const x = hostArray(f32, &values, &.{ 6, 7, 37 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    var x16: A = .{};
    defer _ = mlx.mlx_array_free(x16);
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    try mlx.check(mlx.mlx_astype(&x16, x, .bfloat16, gpu));
    var counts: [6 * 7 * 37]i32 = undefined;
    for (&counts, 0..) |*v, i| v.* = @intCast(i * 7919 % 13);
    const n = hostArray(i32, &counts, &.{ 6, 7, 37 }, .int32);
    defer _ = mlx.mlx_array_free(n);
    inline for (.{ .{ Build.turn, 0 }, .{ Build.turnedDense, 0 }, .{ Build.turnedGaps, -1 }, .{ Build.whole, -1 } }) |vp| {
        const view = vp[0];
        const unit_axis = vp[1];
        inline for (.{ -1, 0, 1 }) |axis| inline for (.{ false, true }) |inclusive| {
            // Integers are strictly associative so contiguous materialization is bit-identical on every axis.
            try expectSame(Build.over(view, axis, inclusive), &.{n});
            // Floats are bit-identical whenever MLX also takes contiguous_scan, and within rounding when MLX takes strided_scan.
            if (axis == unit_axis) {
                try expectSame(Build.over(view, axis, inclusive), &.{x});
            } else {
                try expectCloseF32(Build.over(view, axis, inclusive), &.{x}, 1e-4, 1e-5);
            }
        };
        try expectSame(Build.over(view, unit_axis, true), &.{x16});
        try expectCloseF32(Build.overAsF32(view, 1, true), &.{x16}, 0.25, 2e-2);
    }
    // A stride wider than one block and an axis longer than one: materialized contiguous scan matches MLX.
    const wide = ramp(f32, 3 * 70 * 45, 0.5, -0.25);
    const w = hostArray(f32, &wide, &.{ 3, 70, 45 }, .float32);
    defer _ = mlx.mlx_array_free(w);
    try expectCloseF32(Build.over(Build.whole, 1, true), &.{w}, 1e-4, 1e-5);
    try expectCloseF32(Build.over(Build.whole, 0, false), &.{w}, 1e-4, 1e-5);
    // One element along the scanned axis, which then has no stride of its own.
    const thin = hostArray(f32, wide[0 .. 6 * 37], &.{ 6, 1, 37 }, .float32);
    defer _ = mlx.mlx_array_free(thin);
    inline for (.{ .{ Build.turn, 0 }, .{ Build.whole, 2 } }) |vp| inline for (.{ 0, 1, 2 }) |axis| {
        if (axis == vp[1] or (vp[1] == 2 and axis == 1) or (vp[1] == 0 and axis == 2)) {
            try expectSame(Build.over(vp[0], axis, true), &.{thin});
        } else {
            try expectCloseF32(Build.over(vp[0], axis, true), &.{thin}, 1e-4, 1e-5);
        }
    };
}

test "engine casts to bool give MLX's bytes for every float: zeros of both signs, denormals, NaN and infinities" {
    try mlx.requireGpu();
    const bits = [_]u32{ 0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007fffff, 0x807fffff, 0x00800000, 0x80800000, 0x33800000, 0x3f800000, 0xbf800000, 0x7f7fffff, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000, 0x7f800001 };
    var values: [bits.len]f32 = undefined;
    for (&values, bits) |*v, b| v.* = @bitCast(b);
    const x = hostArray(f32, &values, &.{bits.len}, .float32);
    defer _ = mlx.mlx_array_free(x);
    // The same patterns as half floats: the smallest and largest denormals, the smallest normal, zeros, NaN, infinities.
    const half_bits = [_]u16{ 0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3c00, 0xbc00, 0x7bff, 0x7c00, 0xfc00, 0x7e00, 0xfe00, 0x7c01 };
    const xh = hostArray(u16, &half_bits, &.{half_bits.len}, .float16);
    defer _ = mlx.mlx_array_free(xh);
    // bfloat16 keeps float32's exponent: its denormals are float32's with the low half cut.
    const brain_bits = [_]u16{ 0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080, 0x3f80, 0xbf80, 0x7f7f, 0x7f80, 0xff80, 0x7fc0, 0xffc0, 0x7f81 };
    const xb = hostArray(u16, &brain_bits, &.{brain_bits.len}, .bfloat16);
    defer _ = mlx.mlx_array_free(xb);
    const Build = struct {
        fn toBool(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_astype(&o, in[0], .bool_, s));
            return o;
        }
    };
    try expectSame(Build.toBool, &.{x});
    try expectSame(Build.toBool, &.{xh});
    try expectSame(Build.toBool, &.{xb});
}

test "engine put_along in place lands the values where put_along_axis puts them in its copy, and leaves the other rows" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = route.stream();
    const scope = route.enter(es);
    defer scope.end();
    var base_vals: [8 * 4]f32 = undefined;
    for (&base_vals, 0..) |*v, j| v.* = @floatFromInt(j);
    const rows = [_]u32{ 6, 1, 3 };
    var idx_vals: [3 * 4]u32 = undefined;
    var upd_vals: [3 * 4]f32 = undefined;
    for (0..3) |r| for (0..4) |c| {
        idx_vals[r * 4 + c] = rows[r];
        upd_vals[r * 4 + c] = -@as(f32, @floatFromInt(r * 4 + c + 1));
    };
    const base = mlx.mlx_array_new_data(&base_vals, &[_]c_int{ 8, 4 }, 2, .float32);
    defer _ = mlx.mlx_array_free(base);
    const idx = mlx.mlx_array_new_data(&idx_vals, &[_]c_int{ 3, 4 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(idx);
    const upd = mlx.mlx_array_new_data(&upd_vals, &[_]c_int{ 3, 4 }, 2, .float32);
    defer _ = mlx.mlx_array_free(upd);
    var want: A = .{};
    defer _ = mlx.mlx_array_free(want);
    try mlx.check(route.mlx_put_along_axis(&want, base, idx, upd, 0, es));
    var got: A = .{};
    defer _ = mlx.mlx_array_free(got);
    try mlx.check(route.mlx_copy(&got, base, es));
    try route.putAlongInPlace(got, idx, upd, 0);
    try mlx.check(mlx.mlx_array_eval(want));
    try mlx.check(mlx.mlx_array_eval(got));
    try std.testing.expectEqualSlices(f32, mlx.mlx_array_data_float32(want).?[0..32], mlx.mlx_array_data_float32(got).?[0..32]);
    try std.testing.expectEqual(@as(f32, 0), mlx.mlx_array_data_float32(got).?[0]);
    try std.testing.expectEqual(@as(f32, -1), mlx.mlx_array_data_float32(got).?[24]);
}

test "engine put_along_axis and pad give MLX's bytes: keep flags scattered along the last axis, a constant border" {
    try mlx.requireGpu();
    const Build = struct {
        fn scatter(s: S, in: []const A) !A {
            const extent = mlx.getShape(in[2]);
            var zeros: A = .{};
            defer _ = mlx.mlx_array_free(zeros);
            try mlx.check(mlx.mlx_zeros(&zeros, extent.ptr, extent.len, .bool_, s));
            var o: A = .{};
            try mlx.check(mlx.mlx_put_along_axis(&o, zeros, in[0], in[1], -1, s));
            return o;
        }
        fn scatterTrue(s: S, in: []const A) !A {
            const extent = mlx.getShape(in[2]);
            var zeros: A = .{};
            defer _ = mlx.mlx_array_free(zeros);
            try mlx.check(mlx.mlx_zeros(&zeros, extent.ptr, extent.len, .bool_, s));
            const yes = mlx.mlx_array_new_bool(true);
            defer _ = mlx.mlx_array_free(yes);
            var o: A = .{};
            try mlx.check(mlx.mlx_put_along_axis(&o, zeros, in[0], yes, -1, s));
            return o;
        }
        fn border(s: S, in: []const A) !A {
            const ninf = mlx.mlx_array_new_float(-std.math.inf(f32));
            defer _ = mlx.mlx_array_free(ninf);
            var fill: A = .{};
            defer _ = mlx.mlx_array_free(fill);
            try mlx.check(mlx.mlx_astype(&fill, ninf, mlx.mlx_array_dtype(in[0]), s));
            var o: A = .{};
            try mlx.check(mlx.mlx_pad(&o, in[0], &[_]c_int{2}, 1, &[_]c_int{0}, 1, &[_]c_int{17}, 1, fill, "constant", s));
            return o;
        }
    };
    const vocab = 300;
    const picks_u = blk: {
        var out: [4 * 40]u32 = undefined;
        for (0..4) |r| for (0..40) |i| {
            out[r * 40 + i] = @intCast((i * 7 + r * 13) % vocab);
        };
        break :blk out;
    };
    var picks_i: [4 * 40]i32 = undefined;
    for (&picks_i, picks_u) |*o, v| o.* = @intCast(v);
    var flags: [4 * 40]bool = undefined;
    for (&flags, 0..) |*f, i| f.* = i % 3 != 0;
    const base = ramp(f32, 4 * vocab, 4, -2);
    const x = hostArray(f32, &base, &.{ 1, 4, vocab }, .float32);
    defer _ = mlx.mlx_array_free(x);
    const x16 = try castByMlx(x, .bfloat16);
    defer _ = mlx.mlx_array_free(x16);
    const idx_u = hostArray(u32, &picks_u, &.{ 1, 4, 40 }, .uint32);
    defer _ = mlx.mlx_array_free(idx_u);
    const idx_i = hostArray(i32, &picks_i, &.{ 1, 4, 40 }, .int32);
    defer _ = mlx.mlx_array_free(idx_i);
    const keep = hostArray(bool, &flags, &.{ 1, 4, 40 }, .bool_);
    defer _ = mlx.mlx_array_free(keep);
    try expectSame(Build.scatter, &.{ idx_u, keep, x });
    try expectSame(Build.scatter, &.{ idx_i, keep, x });
    try expectSame(Build.scatterTrue, &.{ idx_i, keep, x });
    try expectSame(Build.scatterTrue, &.{ idx_u, keep, x });
    try expectSame(Build.border, &.{x});
    try expectSame(Build.border, &.{x16});
}

test "engine random bits, uniform and categorical give MLX's bytes for a key, and a draw without a key is refused" {
    try mlx.requireGpu();
    const Build = struct {
        fn key(seed: u64) A {
            var k: A = .{};
            _ = mlx.mlx_random_key(&k, seed);
            return k;
        }
        fn bits(comptime width: c_int, comptime extent: []const c_int) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var o: A = .{};
                    try mlx.check(mlx.mlx_random_bits(&o, extent.ptr, extent.len, width, in[0], s));
                    return o;
                }
            }.build;
        }
        fn uniform(comptime dtype: mlx.mlx_dtype, comptime extent: []const c_int) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    const lo = mlx.mlx_array_new_float(0);
                    defer _ = mlx.mlx_array_free(lo);
                    const hi = mlx.mlx_array_new_float(1);
                    defer _ = mlx.mlx_array_free(hi);
                    var o: A = .{};
                    try mlx.check(mlx.mlx_random_uniform(&o, lo, hi, extent.ptr, extent.len, dtype, in[0], s));
                    return o;
                }
            }.build;
        }
        fn categorical(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_random_categorical(&o, in[1], -1, in[0], s));
            return o;
        }
    };
    const vocab = 129280;
    var row = ramp(f32, vocab, 8, -4);
    for (row[0..1000]) |*v| v.* = -std.math.inf(f32);
    var block = ramp(f32, 4 * 300, 8, -4);
    block[5] = -std.math.inf(f32);
    const logits = hostArray(f32, &row, &.{ 1, vocab }, .float32);
    defer _ = mlx.mlx_array_free(logits);
    const logits16 = try castByMlx(logits, .bfloat16);
    defer _ = mlx.mlx_array_free(logits16);
    const rows = hostArray(f32, &block, &.{ 4, 300 }, .float32);
    defer _ = mlx.mlx_array_free(rows);
    const rows16 = try castByMlx(rows, .bfloat16);
    defer _ = mlx.mlx_array_free(rows16);
    for ([_]u64{ 0, 42, 0x9E3779B97F4A7C15 }) |seed| {
        const k = Build.key(seed);
        defer _ = mlx.mlx_array_free(k);
        try expectSame(Build.bits(4, &.{1}), &.{k});
        try expectSame(Build.bits(4, &.{1001}), &.{k});
        try expectSame(Build.bits(4, &.{ 3, 5 }), &.{k});
        try expectSame(Build.bits(2, &.{7}), &.{k});
        try expectSame(Build.bits(1, &.{9}), &.{k});
        try expectSame(Build.uniform(.float32, &.{1}), &.{k});
        try expectSame(Build.uniform(.float32, &.{ 7, 3 }), &.{k});
        try expectSame(Build.uniform(.bfloat16, &.{ 7, 3 }), &.{k});
        try expectSame(Build.uniform(.float16, &.{5}), &.{k});
        try expectSame(Build.categorical, &.{ k, logits });
        try expectSame(Build.categorical, &.{ k, logits16 });
        try expectSame(Build.categorical, &.{ k, rows });
        try expectSame(Build.categorical, &.{ k, rows16 });
    }
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);
    var drawn: A = .{};
    defer _ = mlx.mlx_array_free(drawn);
    try t_std.expect(mlx.mlx_random_bits(&drawn, &[_]c_int{4}, 1, 4, .{}, core.stream()) != 0);
    try t_std.expect(mlx.mlx_random_categorical(&drawn, logits, -1, .{}, core.stream()) != 0);
}

test "an engine draw key is one function of a root and a position: no two positions of a root share one, and roots do not collide" {
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(gpa);
    const roots = [_]u64{ 0, 1, 2, 7, 8, 42, 0x9E3779B97F4A7C15, 1 << 63, std.math.maxInt(u64) };
    for (roots) |root| {
        for (0..8192) |position| {
            const key = random.drawKey(root, position);
            try t_std.expectEqual(key, random.drawKey(root, position));
            const fresh = try seen.fetchPut(gpa, @as(u64, key[0]) | @as(u64, key[1]) << 32, {});
            try t_std.expect(fresh == null);
        }
    }
    // Positions far apart and the last representable one keep the one-to-one map.
    var far: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer far.deinit(gpa);
    for ([_]u64{ 0, 1, 1 << 20, 1 << 32, 1 << 40, std.math.maxInt(u64) }) |position| {
        const key = random.drawKey(7, position);
        try t_std.expect((try far.fetchPut(gpa, @as(u64, key[0]) | @as(u64, key[1]) << 32, {})) == null);
    }
}

test "the sampler's filters on the engine's stream give MLX's densities: top-k, top-p, both, neither, a suppress mask" {
    try mlx.requireGpu();
    const sampler = @import("../sampler.zig");
    const vocab = 129280;
    const Chain = struct {
        fn of(comptime temperature: f32, comptime top_k: u32, comptime top_p: f32, comptime masked: bool) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    const params: sampler.SamplingParams = .{ .temperature = temperature, .top_k = top_k, .top_p = top_p, .suppress_mask = if (masked) in[1] else null };
                    return sampler.probsAllPositions(in[0], params, s);
                }
            }.build;
        }
    };
    var values = ramp(f32, 3 * vocab, 12, -6);
    // A cluster of equal maxima: the rank rule, not the value, decides which survive.
    for (0..3) |r| for (0..64) |i| {
        values[r * vocab + i * 1999] = 7.5;
    };
    const logits = hostArray(f32, &values, &.{ 1, 3, vocab }, .float32);
    defer _ = mlx.mlx_array_free(logits);
    const one = hostArray(f32, values[0..vocab], &.{ 1, 1, vocab }, .float32);
    defer _ = mlx.mlx_array_free(one);
    var flags: [vocab]bool = @splat(false);
    for (0..64) |i| flags[i * 1999] = i % 5 == 0;
    const mask = hostArray(bool, &flags, &.{vocab}, .bool_);
    defer _ = mlx.mlx_array_free(mask);
    for ([_]A{ logits, one }) |input| {
        try expectSame(Chain.of(0.8, 40, 1.0, false), &.{ input, mask });
        try expectSame(Chain.of(0.8, 0, 0.95, false), &.{ input, mask });
        try expectSame(Chain.of(0.8, 40, 0.95, false), &.{ input, mask });
        try expectSame(Chain.of(0.8, 0, 1.0, false), &.{ input, mask });
        try expectSame(Chain.of(0.8, 40, 0.95, true), &.{ input, mask });
    }
}

test "a call into mlx-c raises the count by one through every kind of path, and a call the engine answers by none" {
    try mlx.requireGpu();
    const was = route.enabled;
    defer route.enabled = was;
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    const values = [_]f32{ 1, 2, 3, 4 };
    const a = hostArray(f32, &values, &.{4}, .float32);
    defer _ = mlx.mlx_array_free(a);
    var out: A = .{};
    defer _ = mlx.raw.mlx_array_free(out);

    // A routed op on an MLX stream, with the engine off and on.
    for ([_]bool{ false, true }) |on| {
        route.enabled = on;
        const before = route.mlxCalls();
        try mlx.check(mlx.mlx_add(&out, a, a, gpu));
        try t_std.expectEqual(before + 1, route.mlxCalls());
    }
    route.enabled = false;

    var before = route.mlxCalls();
    try mlx.check(mlx.raw.mlx_array_eval(out));
    try t_std.expectEqual(before + 1, route.mlxCalls());

    // A declaration of mlx-c's own, a query of the array, a kernel config and a vector (which allocates).
    var bytes: usize = 0;
    before = route.mlxCalls();
    try mlx.check(mlx.mlx_get_active_memory(&bytes));
    try t_std.expectEqual(before + 1, route.mlxCalls());
    before = route.mlxCalls();
    _ = mlx.mlx_array_ndim(out);
    try t_std.expectEqual(before + 1, route.mlxCalls());
    before = route.mlxCalls();
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    try t_std.expectEqual(before + 1, route.mlxCalls());
    before = route.mlxCalls();
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 1, 1, 1));
    try t_std.expectEqual(before + 1, route.mlxCalls());
    before = route.mlxCalls();
    _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try t_std.expectEqual(before + 1, route.mlxCalls());
    before = route.mlxCalls();
    const vec = mlx.mlx_vector_array_new();
    _ = mlx.mlx_vector_array_free(vec);
    try t_std.expectEqual(before + 2, route.mlxCalls());

    // An empty handle is a zero `ctx` made here.
    before = route.mlxCalls();
    try t_std.expectEqual(@as(?*anyopaque, null), mlx.mlx_array_new().ctx);
    try t_std.expectEqual(@as(?*anyopaque, null), mlx.mlx_stream_new().ctx);
    try t_std.expectEqual(before, route.mlxCalls());

    // The engine's stream: the same op, an eval and the free of a tensor of ours reach MLX not at all.
    route.enabled = true;
    route.active = true;
    const ours = mlx.mlx_array_new_data(&values, &[_]c_int{4}, 1, .float32);
    route.active = false;
    try t_std.expect(route.isOurs(ours));
    var mine: A = .{};
    // Imports an earlier op retired are freed at the next sync, which is MLX's free then.
    try core.sync();
    before = route.mlxCalls();
    try mlx.check(mlx.mlx_add(&mine, ours, ours, core.stream()));
    try mlx.check(mlx.mlx_array_eval(mine));
    try t_std.expect(route.isOurs(mine));
    _ = mlx.mlx_array_free(mine);
    _ = mlx.mlx_array_free(ours);
    try t_std.expectEqual(before, route.mlxCalls());
}

fn rampBuf(comptime T: type, n: usize, scale: f32, shift: f32) ![]T {
    const out = try std.testing.allocator.alloc(T, n);
    var state: u32 = 0x9e3779b9 ^ @as(u32, @truncate(n));
    for (out) |*v| {
        state = state *% 1664525 +% 1013904223;
        const x = @as(f32, @floatFromInt(state >> 8)) / 16777216.0 * scale + shift;
        v.* = switch (@typeInfo(T)) {
            .float => @floatCast(x),
            else => @intFromFloat(x),
        };
    }
    return out;
}

/// A bf16 array of `n` values, made by MLX from f32 ones.
fn bf16Array(n: usize, dims: []const c_int, scale: f32, shift: f32) !A {
    const out = try std.testing.allocator.alloc(u16, n);
    defer std.testing.allocator.free(out);
    var state: u32 = 0x9e3779b9 ^ @as(u32, @truncate(n));
    for (out) |*v| {
        state = state *% 1664525 +% 1013904223;
        const x: f32 = @as(f32, @floatFromInt(state >> 8)) / 16777216.0 * scale + shift;
        const bits: u32 = @bitCast(x);
        v.* = @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
    }
    return hostArray(u16, out, dims, .bfloat16);
}

/// `expectSameLayout`, allowing Split-K NAX vs MLX reduction-order parity on NAX GPUs while keeping exact strides.
fn expectSameLayoutOrCloseNax(comptime build: anytype, inputs: []const A) !void {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    var strides: [2][8]usize = undefined;
    var rank: [2]usize = undefined;
    for ([_]S{ gpu, core.stream() }, 0..) |s, which| {
        const built = try build(s, inputs);
        defer _ = mlx.mlx_array_free(built);
        try mlx.check(mlx.mlx_array_eval(built));
        rank[which] = mlx.mlx_array_ndim(built);
        @memcpy(strides[which][0..rank[which]], mlx.mlx_array_strides(built)[0..rank[which]]);
    }
    try t_std.expectEqual(rank[0], rank[1]);
    try t_std.expectEqualSlices(usize, strides[0][0..rank[0]], strides[1][0..rank[1]]);
    try expectSameOrCloseNax(build, inputs);
}

/// `expectSame`, and the engine's result has MLX's strides as well: a kernel after it picks its plan by them.
fn expectSameLayout(comptime build: anytype, inputs: []const A) !void {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    var strides: [2][8]usize = undefined;
    var rank: [2]usize = undefined;
    for ([_]S{ gpu, core.stream() }, 0..) |s, which| {
        const built = try build(s, inputs);
        defer _ = mlx.mlx_array_free(built);
        try mlx.check(mlx.mlx_array_eval(built));
        rank[which] = mlx.mlx_array_ndim(built);
        @memcpy(strides[which][0..rank[which]], mlx.mlx_array_strides(built)[0..rank[which]]);
    }
    try t_std.expectEqual(rank[0], rank[1]);
    try t_std.expectEqualSlices(usize, strides[0][0..rank[0]], strides[1][0..rank[1]]);
    try expectSame(build, inputs);
}

test "engine erf gives MLX's bytes: f32 under and over the elements MLX takes two to a thread, bf16" {
    try mlx.requireGpu();
    const Build = struct {
        fn erf(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_erf(&o, in[0], s));
            return o;
        }
    };
    for ([_]usize{ 1000, 70000 }) |n| {
        const values = try rampBuf(f32, n, 8, -4);
        defer std.testing.allocator.free(values);
        const x = hostArray(f32, values, &.{@intCast(n)}, .float32);
        defer _ = mlx.mlx_array_free(x);
        try expectSame(Build.erf, &.{x});
        const half = try castByMlx(x, .bfloat16);
        defer _ = mlx.mlx_array_free(half);
        try expectSame(Build.erf, &.{half});
    }
}

test "engine cos, sin, sign and log1p give MLX's bytes: f32 under and over the elements MLX takes two to a thread, bf16, f16, and sign of int32" {
    try mlx.requireGpu();
    named_failures = 0;
    const Build = struct {
        fn of(comptime f: anytype) fn (S, []const A) anyerror!A {
            return struct {
                fn run(s: S, in: []const A) !A {
                    var o: A = .{};
                    try mlx.check(f(&o, in[0], s));
                    return o;
                }
            }.run;
        }
    };
    inline for (.{ .{ "cos", mlx.mlx_cos }, .{ "sin", mlx.mlx_sin }, .{ "sign", mlx.mlx_sign }, .{ "log1p", mlx.mlx_log1p }, .{ "tanh", mlx.mlx_tanh } }) |p| {
        for ([_]usize{ 1000, 70000 }) |n| {
            const values = try rampBuf(f32, n, 8, -4);
            defer std.testing.allocator.free(values);
            const x = hostArray(f32, values, &.{@intCast(n)}, .float32);
            defer _ = mlx.mlx_array_free(x);
            try expectNamed("f32 " ++ p[0], Build.of(p[1]), &.{x});
            inline for (.{ .{ "bf16", mlx.mlx_dtype.bfloat16 }, .{ "f16", mlx.mlx_dtype.float16 } }) |d| {
                const y = try castByMlx(x, d[1]);
                defer _ = mlx.mlx_array_free(y);
                try expectNamed(d[0] ++ " " ++ p[0], Build.of(p[1]), &.{y});
            }
        }
    }
    const ints = [_]i32{ -7, 0, 3, -1, 1, 2147483647, -2147483648, 0 };
    const xi = hostArray(i32, &ints, &.{ints.len}, .int32);
    defer _ = mlx.mlx_array_free(xi);
    try expectNamed("i32 sign", Build.of(mlx.mlx_sign), &.{xi});
    try t_std.expectEqual(@as(usize, 0), named_failures);
}

test "engine logsumexp, tile, split, full, ones, max, all, isfinite and array_equal give MLX's bytes" {
    try mlx.requireGpu();
    named_failures = 0;
    const B = struct {
        fn lse(comptime keep: bool) fn (S, []const A) anyerror!A {
            return struct {
                fn run(s: S, in: []const A) !A {
                    var o: A = .{};
                    try mlx.check(mlx.mlx_logsumexp_axis(&o, in[0], -1, keep, s));
                    return o;
                }
            }.run;
        }
        fn tile(comptime reps: []const c_int) fn (S, []const A) anyerror!A {
            return struct {
                fn run(s: S, in: []const A) !A {
                    var o: A = .{};
                    try mlx.check(mlx.mlx_tile(&o, in[0], reps.ptr, reps.len, s));
                    return o;
                }
            }.run;
        }
        fn split(comptime parts: c_int, comptime axis: c_int, comptime which: usize) fn (S, []const A) anyerror!A {
            return struct {
                fn run(s: S, in: []const A) !A {
                    var v = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(v);
                    try mlx.check(mlx.mlx_split(&v, in[0], parts, axis, s));
                    if (mlx.mlx_vector_array_size(v) != parts) return error.SplitCount;
                    var o = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(o);
                    try mlx.check(mlx.mlx_vector_array_get(&o, v, which));
                    return o;
                }
            }.run;
        }
        fn full(comptime dims: []const c_int, comptime dtype: mlx.mlx_dtype) fn (S, []const A) anyerror!A {
            return struct {
                fn run(s: S, in: []const A) !A {
                    var o: A = .{};
                    try mlx.check(mlx.mlx_full(&o, dims.ptr, dims.len, in[0], dtype, s));
                    return o;
                }
            }.run;
        }
        fn ones(comptime dims: []const c_int, comptime dtype: mlx.mlx_dtype) fn (S, []const A) anyerror!A {
            return struct {
                fn run(s: S, _: []const A) !A {
                    var o: A = .{};
                    try mlx.check(mlx.mlx_ones(&o, dims.ptr, dims.len, dtype, s));
                    return o;
                }
            }.run;
        }
        fn whole(comptime f: anytype, comptime keep: bool) fn (S, []const A) anyerror!A {
            return struct {
                fn run(s: S, in: []const A) !A {
                    var o: A = .{};
                    try mlx.check(f(&o, in[0], keep, s));
                    return o;
                }
            }.run;
        }
        fn finite(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_isfinite(&o, in[0], s));
            return o;
        }
        fn eq(comptime nan: bool) fn (S, []const A) anyerror!A {
            return struct {
                fn run(s: S, in: []const A) !A {
                    var o: A = .{};
                    try mlx.check(mlx.mlx_array_equal(&o, in[0], in[1], nan, s));
                    return o;
                }
            }.run;
        }
    };
    // logsumexp over the last axis: the block kernel (900) and the looped one (past 4096), f32 and bf16.
    for ([_]c_int{ 900, 6000 }) |width| {
        const n: usize = @intCast(3 * width);
        const values = try rampBuf(f32, n, 30, -15);
        defer std.testing.allocator.free(values);
        const x = hostArray(f32, values, &.{ 3, width }, .float32);
        defer _ = mlx.mlx_array_free(x);
        const x16 = try castByMlx(x, .bfloat16);
        defer _ = mlx.mlx_array_free(x16);
        try expectNamed("f32 logsumexp keepdims", B.lse(true), &.{x});
        try expectNamed("f32 logsumexp", B.lse(false), &.{x});
        try expectNamed("bf16 logsumexp", B.lse(true), &.{x16});
    }
    const vals = ramp(f32, 6 * 8, 8, -4);
    const x = hostArray(f32, &vals, &.{ 6, 8 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    const x16 = try castByMlx(x, .bfloat16);
    defer _ = mlx.mlx_array_free(x16);
    try expectNamed("tile 2x1x3", B.tile(&.{ 2, 1, 3 }), &.{x});
    try expectNamed("tile 4", B.tile(&.{4}), &.{x});
    try expectNamed("bf16 tile 3x2", B.tile(&.{ 3, 2 }), &.{x16});
    inline for (0..2) |i| try expectNamed("split 2 on axis 1", B.split(2, 1, i), &.{x});
    inline for (0..3) |i| try expectNamed("split 3 on axis 0", B.split(3, 0, i), &.{x});
    inline for (0..4) |i| try expectNamed("bf16 split 4 on axis -1", B.split(4, -1, i), &.{x16});
    const one = hostArray(f32, &[_]f32{2.5}, &.{}, .float32);
    defer _ = mlx.mlx_array_free(one);
    const row = hostArray(f32, vals[0..8], &.{8}, .float32);
    defer _ = mlx.mlx_array_free(row);
    try expectNamed("full scalar to bf16", B.full(&.{ 4, 7 }, .bfloat16), &.{one});
    try expectNamed("full row", B.full(&.{ 3, 8 }, .float32), &.{row});
    try expectNamed("full scalar to int32", B.full(&.{5}, .int32), &.{one});
    try expectNamed("ones f32", B.ones(&.{ 3, 4 }, .float32), &.{});
    try expectNamed("ones bf16", B.ones(&.{ 2, 3, 5 }, .bfloat16), &.{});
    try expectNamed("ones int32", B.ones(&.{7}, .int32), &.{});
    const edge = edgeF32(301, 0x77);
    const xe = hostArray(f32, &edge, &.{ 7, 43 }, .float32);
    defer _ = mlx.mlx_array_free(xe);
    const fin = ramp(f32, 7 * 43, 100, -50);
    const xf = hostArray(f32, &fin, &.{ 7, 43 }, .float32);
    defer _ = mlx.mlx_array_free(xf);
    try expectNamed("max", B.whole(mlx.mlx_max, false), &.{xf});
    try expectNamed("max keepdims", B.whole(mlx.mlx_max, true), &.{xf});
    try expectNamed("max over specials", B.whole(mlx.mlx_max, false), &.{xe});
    try expectNamed("isfinite f32", B.finite, &.{xe});
    const xe16 = try castByMlx(xe, .bfloat16);
    defer _ = mlx.mlx_array_free(xe16);
    try expectNamed("isfinite bf16", B.finite, &.{xe16});
    const ints = hostArray(i32, &[_]i32{ 1, -2, 3 }, &.{3}, .int32);
    defer _ = mlx.mlx_array_free(ints);
    try expectNamed("isfinite int32", B.finite, &.{ints});
    const yes = hostArray(bool, &[_]bool{ true, true, true, true }, &.{ 2, 2 }, .bool_);
    defer _ = mlx.mlx_array_free(yes);
    const no = hostArray(bool, &[_]bool{ true, true, false, true }, &.{ 2, 2 }, .bool_);
    defer _ = mlx.mlx_array_free(no);
    try expectNamed("all true", B.whole(mlx.mlx_all, false), &.{yes});
    try expectNamed("all with a false", B.whole(mlx.mlx_all, false), &.{no});
    try expectNamed("all keepdims", B.whole(mlx.mlx_all, true), &.{no});
    var other = vals;
    other[13] += 1;
    const xo = hostArray(f32, &other, &.{ 6, 8 }, .float32);
    defer _ = mlx.mlx_array_free(xo);
    try expectNamed("array_equal same", B.eq(false), &.{ x, x });
    try expectNamed("array_equal one differs", B.eq(false), &.{ x, xo });
    try expectNamed("array_equal shapes differ", B.eq(false), &.{ x, row });
    try expectNamed("array_equal NaN, equal_nan off", B.eq(false), &.{ xe, xe });
    try expectNamed("array_equal NaN, equal_nan on", B.eq(true), &.{ xe, xe });
    try expectNamed("array_equal f32 against bf16", B.eq(false), &.{ x, x16 });
    try t_std.expectEqual(@as(usize, 0), named_failures);
}

test "engine depthwise conv1d gives MLX's bytes: prefill and decode widths, dilated as the PLE conv, f32 and bf16, a turned input; any other conv1d is refused by name" {
    try mlx.requireGpu();
    named_failures = 0;
    const B = struct {
        fn conv(comptime dilation: c_int) fn (S, []const A) anyerror!A {
            return struct {
                fn run(s: S, in: []const A) !A {
                    var o: A = .{};
                    const groups: c_int = mlx.getShape(in[0])[2];
                    try mlx.check(mlx.mlx_conv1d(&o, in[0], in[1], 1, 0, dilation, groups, s));
                    return o;
                }
            }.run;
        }
        fn turned(s: S, in: []const A) !A {
            var t: A = .{};
            defer _ = mlx.mlx_array_free(t);
            try mlx.check(mlx.mlx_transpose_axes(&t, in[0], &[_]c_int{ 0, 2, 1 }, 3, s));
            var o: A = .{};
            const groups: c_int = mlx.getShape(t)[2];
            try mlx.check(mlx.mlx_conv1d(&o, t, in[1], 1, 0, 1, groups, s));
            return o;
        }
    };
    const C = 192;
    const K = 4;
    const wv = ramp(f32, C * K, 2, -1);
    const w = hostArray(f32, &wv, &.{ C, K, 1 }, .float32);
    defer _ = mlx.mlx_array_free(w);
    const w16 = try castByMlx(w, .bfloat16);
    defer _ = mlx.mlx_array_free(w16);
    inline for (.{ 3 + K, K, 2048 + K - 1 }) |T| {
        const xv = try rampBuf(f32, 2 * T * C, 8, -4);
        defer std.testing.allocator.free(xv);
        const x = hostArray(f32, xv, &.{ 2, T, C }, .float32);
        defer _ = mlx.mlx_array_free(x);
        try expectNamed("f32 depthwise conv1d", B.conv(1), &.{ x, w });
        const x16 = try castByMlx(x, .bfloat16);
        defer _ = mlx.mlx_array_free(x16);
        try expectNamed("bf16 depthwise conv1d", B.conv(1), &.{ x16, w16 });
    }
    const xt_v = try rampBuf(f32, 2 * C * 9, 8, -4);
    defer std.testing.allocator.free(xt_v);
    const xt = hostArray(f32, xt_v, &.{ 2, C, 9 }, .float32);
    defer _ = mlx.mlx_array_free(xt);
    try expectNamed("depthwise conv1d of a turned input", B.turned, &.{ xt, w });
    // The PLE conv: dilation the n-gram size (3), its state of (K - 1) * 3 rows before the new ones.
    inline for (.{ 9 + 1, 9 + 6, 9 + 300 }) |T| {
        const xv = try rampBuf(f32, T * C, 8, -4);
        defer std.testing.allocator.free(xv);
        const xd = hostArray(f32, xv, &.{ 1, T, C }, .float32);
        defer _ = mlx.mlx_array_free(xd);
        try expectNamed("f32 dilated depthwise conv1d", B.conv(3), &.{ xd, w });
        const xd16 = try castByMlx(xd, .bfloat16);
        defer _ = mlx.mlx_array_free(xd16);
        try expectNamed("bf16 dilated depthwise conv1d", B.conv(3), &.{ xd16, w16 });
    }
    const x2v = try rampBuf(f32, 2 * 40 * C, 8, -4);
    defer std.testing.allocator.free(x2v);
    const x2 = hostArray(f32, x2v, &.{ 2, 40, C }, .float32);
    defer _ = mlx.mlx_array_free(x2);
    try expectNamed("dilation 2, two rows", B.conv(2), &.{ x2, w });
    try t_std.expectEqual(@as(usize, 0), named_failures);

    // A strided conv is neither kernel's: the engine refuses it by name.
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const xv = try rampBuf(f32, 2 * 16 * C, 8, -4);
    defer std.testing.allocator.free(xv);
    const x = hostArray(f32, xv, &.{ 2, 16, C }, .float32);
    defer _ = mlx.mlx_array_free(x);
    var o: A = .{};
    defer if (o.ctx != null) {
        _ = mlx.mlx_array_free(o);
    };
    try t_std.expect(mlx.mlx_conv1d(&o, x, w, 2, 0, 1, C, core.stream()) != 0);
    var said: [256]u8 = undefined;
    const why = mlx.takeError(&said) orelse "";
    try t_std.expect(std.mem.indexOf(u8, why, "conv1d") != null);
}

test "engine rope gives MLX's bytes: partial and whole, a prefill and a decode step, base and freqs, a turned input, per-row offsets, f32 and bf16" {
    try mlx.requireGpu();
    named_failures = 0;
    const B = struct {
        fn rope(comptime dims: c_int, comptime offset: c_int, comptime with_freqs: bool) fn (S, []const A) anyerror!A {
            return struct {
                fn run(s: S, in: []const A) !A {
                    var o: A = .{};
                    const base = if (with_freqs) mlx.mlx_optional_float.none() else mlx.mlx_optional_float{ .value = 1.0e7, .has_value = true };
                    const freqs = if (with_freqs) in[1] else A{};
                    try mlx.check(mlx.mlx_fast_rope(&o, in[0], dims, false, base, 1.0, offset, freqs, s));
                    return o;
                }
            }.run;
        }
        fn turned(comptime dims: c_int) fn (S, []const A) anyerror!A {
            return struct {
                fn run(s: S, in: []const A) !A {
                    var t: A = .{};
                    defer _ = mlx.mlx_array_free(t);
                    try mlx.check(mlx.mlx_transpose_axes(&t, in[0], &[_]c_int{ 0, 2, 1, 3 }, 4, s));
                    var o: A = .{};
                    try mlx.check(mlx.mlx_fast_rope(&o, t, dims, false, .{ .value = 1.0e7, .has_value = true }, 1.0, 11, .{}, s));
                    return o;
                }
            }.run;
        }
        fn rows(comptime dims: c_int) fn (S, []const A) anyerror!A {
            return struct {
                fn run(s: S, in: []const A) !A {
                    var o: A = .{};
                    try mlx.check(mlx.mlx_fast_rope_dynamic(&o, in[0], dims, false, .{ .value = 1.0e7, .has_value = true }, 1.0, in[1], .{}, s));
                    return o;
                }
            }.run;
        }
    };
    const pre_v = ramp(f32, 2 * 4 * 7 * 128, 4, -2);
    const pre = hostArray(f32, &pre_v, &.{ 2, 4, 7, 128 }, .float32);
    defer _ = mlx.mlx_array_free(pre);
    const pre16 = try castByMlx(pre, .bfloat16);
    defer _ = mlx.mlx_array_free(pre16);
    const dec_v = ramp(f32, 3 * 4 * 1 * 64, 4, -2);
    const dec = hostArray(f32, &dec_v, &.{ 3, 4, 1, 64 }, .float32);
    defer _ = mlx.mlx_array_free(dec);
    const dec16 = try castByMlx(dec, .bfloat16);
    defer _ = mlx.mlx_array_free(dec16);
    try expectNamed("prefill partial (32 of 128)", B.rope(32, 5, false), &.{pre});
    try expectNamed("prefill whole", B.rope(128, 5, false), &.{pre});
    try expectNamed("bf16 prefill partial", B.rope(32, 2041, false), &.{pre16});
    try expectNamed("decode step whole", B.rope(64, 300, false), &.{dec});
    try expectNamed("decode step partial", B.rope(16, 300, false), &.{dec});
    try expectNamed("bf16 decode step", B.rope(64, 300, false), &.{dec16});
    var fv: [16]f32 = undefined;
    for (&fv, 0..) |*f, i| f.* = std.math.pow(f32, 1.0e7, -@as(f32, @floatFromInt(i)) / 16.0) * 0.75;
    const freqs = hostArray(f32, &fv, &.{16}, .float32);
    defer _ = mlx.mlx_array_free(freqs);
    try expectNamed("prefill with freqs", B.rope(32, 9, true), &.{ pre, freqs });
    try expectNamed("decode step with freqs", B.rope(32, 9, true), &.{ dec, freqs });
    const seq_v = ramp(f32, 2 * 7 * 4 * 128, 4, -2);
    const seq = hostArray(f32, &seq_v, &.{ 2, 7, 4, 128 }, .float32);
    defer _ = mlx.mlx_array_free(seq);
    try expectNamed("turned heads and sequence, whole", B.turned(128), &.{seq});
    try expectNamed("turned heads and sequence, partial", B.turned(32), &.{seq});
    const offs = hostArray(i32, &[_]i32{ 4, 900, 17 }, &.{3}, .int32);
    defer _ = mlx.mlx_array_free(offs);
    try expectNamed("per-row offsets, decode", B.rows(64), &.{ dec, offs });
    try expectNamed("per-row offsets, partial", B.rows(32), &.{ dec, offs });
    const pre3_v = ramp(f32, 3 * 4 * 5 * 64, 4, -2);
    const pre3 = hostArray(f32, &pre3_v, &.{ 3, 4, 5, 64 }, .float32);
    defer _ = mlx.mlx_array_free(pre3);
    try expectNamed("per-row offsets, verify rows", B.rows(64), &.{ pre3, offs });
    try t_std.expectEqual(@as(usize, 0), named_failures);
}

test "engine exact f32: inside the scope an f32 product of rows keeps every mantissa bit whatever MLX's TF32 reading, and the scope gives back what it found" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const n = 64;
    // 1 + 2^-12 needs more mantissa bits than a TF32 tile keeps: against the identity it comes back 1 there.
    const one_plus: f32 = 1 + 1.0 / 4096.0;
    const rows: [n * n]f32 = @splat(one_plus);
    var eye: [n * n]f32 = @splat(0);
    for (0..n) |i| eye[i * n + i] = 1;
    const a = hostArray(f32, &rows, &.{ n, n }, .float32);
    defer _ = mlx.mlx_array_free(a);
    const b = hostArray(f32, &eye, &.{ n, n }, .float32);
    defer _ = mlx.mlx_array_free(b);
    const tf32_was = (try @import("matmul.zig").gpu()).tf32;
    {
        const exact = route.exactF32();
        defer exact.end();
        var o: A = .{};
        defer _ = mlx.mlx_array_free(o);
        try mlx.check(mlx.mlx_matmul(&o, a, b, core.stream()));
        try mlx.check(mlx.mlx_array_eval(o));
        for (mlx.mlx_array_data_float32(o).?[0 .. n * n]) |v| try t_std.expectEqual(one_plus, v);
    }
    try t_std.expectEqual(tf32_was, (try @import("matmul.zig").gpu()).tf32);
}

test "engine f32 matmul on the SIMD tiles: the first use of a tile before the seal makes every alignment of it, so no length compiles inside a request" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const gpu_scope = device.withProfile(device.simdOnly());
    defer gpu_scope.end();
    const sealed_was = core.sealed;
    defer core.sealed = sealed_was;
    const Product = struct {
        fn run(m: usize, n: usize, k: usize) !void {
            const a_vals = try rampBuf(f32, m * k, 2, -1);
            defer std.testing.allocator.free(a_vals);
            const b_vals = try rampBuf(f32, k * n, 2, -1);
            defer std.testing.allocator.free(b_vals);
            const a = hostArray(f32, a_vals, &.{ @intCast(m), @intCast(k) }, .float32);
            defer _ = mlx.mlx_array_free(a);
            const b = hostArray(f32, b_vals, &.{ @intCast(k), @intCast(n) }, .float32);
            defer _ = mlx.mlx_array_free(b);
            var o: A = .{};
            defer _ = mlx.mlx_array_free(o);
            try mlx.check(mlx.mlx_matmul(&o, a, b, core.stream()));
            try mlx.check(mlx.mlx_array_eval(o));
        }
    };
    // Inner axes under 128 take the fused tile, not split-K.
    core.sealed = false;
    try Product.run(48, 64, 48);
    core.sealed = true;
    const late = core.pipelines_late;
    for ([_]usize{ 64, 100 }) |m| for ([_]usize{ 64, 70 }) |n| for ([_]usize{ 48, 50 }) |k| try Product.run(m, n, k);
    try t_std.expectEqual(late, core.pipelines_late);
}

test "engine bf16 matmul on the NAX tiles: a weight's first product before the seal makes what every row count to the widest chunk picks, so no length compiles inside a request" {
    try mlx.requireGpu();
    const g = try @import("matmul.zig").gpu();
    if (!g.nax) return error.SkipZigTest;
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const sealed_was = core.sealed;
    defer core.sealed = sealed_was;
    const n = 2048;
    const k = 10240;
    var w: A = .{};
    defer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ n, k }, 2, .bfloat16, core.stream()));
    var wt: A = .{};
    defer _ = mlx.mlx_array_free(wt);
    try mlx.check(mlx.mlx_transpose(&wt, w, core.stream()));
    const Product = struct {
        fn run(weight: A, m: c_int) !void {
            var x: A = .{};
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ m, k }, 2, .bfloat16, core.stream()));
            var o: A = .{};
            defer _ = mlx.mlx_array_free(o);
            try mlx.check(mlx.mlx_matmul(&o, x, weight, core.stream()));
            try mlx.check(mlx.mlx_array_eval(o));
        }
    };
    // The warm's widest prompt takes split-K here (K is over three times M); the rows past it take the fused tiles,
    // whose K step changes again where K stops passing M + N.
    core.sealed = false;
    try Product.run(wt, 2346);
    core.sealed = true;
    const late = core.pipelines_late;
    core.late_names.clear();
    for ([_]c_int{ 129, 3500, 4096, 8192 }) |m| try Product.run(wt, m);
    errdefer std.debug.print("engine bf16 NAX matmul: compiled after the seal:\n{f}", .{core.late_names.snapshot()});
    try t_std.expectEqual(late, core.pipelines_late);
}

test "engine f16 matmul on the NAX tiles: a layout's first product before the seal makes every tile any M, N and K pick, so a request's other sizes (a narrower first chunk, a context's keys) compile nothing" {
    try mlx.requireGpu();
    const g = try @import("matmul.zig").gpu();
    if (!g.nax) return error.SkipZigTest;
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const sealed_was = core.sealed;
    defer core.sealed = sealed_was;
    const Product = struct {
        fn run(m: c_int, n: c_int, k: c_int) !void {
            var x: A = .{};
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ m, k }, 2, .float16, core.stream()));
            var w: A = .{};
            defer _ = mlx.mlx_array_free(w);
            try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ n, k }, 2, .float16, core.stream()));
            var wt: A = .{};
            defer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_transpose(&wt, w, core.stream()));
            var o: A = .{};
            defer _ = mlx.mlx_array_free(o);
            try mlx.check(mlx.mlx_matmul(&o, x, wt, core.stream()));
            try mlx.check(mlx.mlx_array_eval(o));
        }
    };
    // The warm's one product; after the seal a request's take other N and K, each picking its K step by M + N against K.
    core.sealed = false;
    try Product.run(512, 256, 512);
    core.sealed = true;
    const late = core.pipelines_late;
    core.late_names.clear();
    for ([_][3]c_int{ .{ 4065, 4096, 8192 }, .{ 4096, 4096, 8192 }, .{ 300, 2048, 16384 }, .{ 5000, 128, 8192 }, .{ 129, 4096, 4096 } }) |p| try Product.run(p[0], p[1], p[2]);
    errdefer std.debug.print("engine f16 NAX matmul: compiled after the seal:\n{f}", .{core.late_names.snapshot()});
    try t_std.expectEqual(late, core.pipelines_late);
}

test "engine f16 matmul on the NAX tiles: a dtype's first product before the seal makes every layout's tiles, so a request's product of a layout the warm never ran (a restored prefix's keys) compiles nothing" {
    try mlx.requireGpu();
    const mm = @import("matmul.zig");
    const g = try mm.gpu();
    if (!g.nax) return error.SkipZigTest;
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const sealed_was = core.sealed;
    defer core.sealed = sealed_was;
    mm.forgetFamiliesForTest();
    const Product = struct {
        /// `[batch, m, k] x [k, n]`, the right side transposed when `wt`.
        fn run(batch: c_int, m: c_int, n: c_int, k: c_int, wt: bool) !void {
            var x: A = .{};
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ batch, m, k }, 3, .float16, core.stream()));
            var w: A = .{};
            defer _ = mlx.mlx_array_free(w);
            try mlx.check(mlx.mlx_zeros(&w, if (wt) &[_]c_int{ n, k } else &[_]c_int{ k, n }, 2, .float16, core.stream()));
            var rhs: A = .{};
            defer _ = mlx.mlx_array_free(rhs);
            if (wt) try mlx.check(mlx.mlx_transpose(&rhs, w, core.stream())) else try mlx.check(mlx.mlx_copy(&rhs, w, core.stream()));
            var o: A = .{};
            defer _ = mlx.mlx_array_free(o);
            try mlx.check(mlx.mlx_matmul(&o, x, rhs, core.stream()));
            try mlx.check(mlx.mlx_array_eval(o));
        }
    };
    // A load's first product is a dry recording's (the plans', the region's), which makes no pipeline; the warm's real
    // one is untransposed; a request's after the seal take the other layout, batched and not.
    core.sealed = false;
    {
        const plan_api = @import("plan/plan_api.zig");
        var recorder = plan_api.Recorder.begin(t_std.allocator);
        defer recorder.deinit();
        var driver: plan_api.Driver = .{ .gpa = t_std.allocator };
        defer driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &recorder);
        Product.run(1, 512, 256, 512, false) catch |e| {
            core.endRecording() catch {};
            return e;
        };
        try core.endRecording();
        var tr = try recorder.end();
        tr.deinit();
    }
    try Product.run(1, 512, 256, 512, false);
    core.sealed = true;
    const late = core.pipelines_late;
    core.late_names.clear();
    for ([_][4]c_int{ .{ 1, 4127, 4096, 1024 }, .{ 1, 4097, 2048, 3072 }, .{ 2, 300, 2049, 4096 }, .{ 4, 129, 4096, 8192 } }) |p| try Product.run(p[0], p[1], p[2], p[3], true);
    errdefer std.debug.print("engine f16 NAX matmul: compiled after the seal:\n{f}", .{core.late_names.snapshot()});
    try t_std.expectEqual(late, core.pipelines_late);
}

test "a dry pass told to make its pipelines makes the one a real launch of its ops takes, so that launch compiles nothing after the seal; a plain dry pass makes none" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const sealed_was = core.sealed;
    defer core.sealed = sealed_was;
    const Op = struct {
        // An elementwise kernel no load makes: the smaller of two int16 arrays.
        fn run() !void {
            var x: A = .{};
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 4, 8 }, 2, .int16, core.stream()));
            var y: A = .{};
            defer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_ones(&y, &[_]c_int{ 4, 8 }, 2, .int16, core.stream()));
            var o: A = .{};
            defer _ = mlx.mlx_array_free(o);
            try mlx.check(mlx.mlx_minimum(&o, x, y, core.stream()));
            try mlx.check(mlx.mlx_array_eval(o));
        }
        fn dry(makes: bool) !void {
            const plan_api = @import("plan/plan_api.zig");
            var recorder = plan_api.Recorder.begin(t_std.allocator);
            defer recorder.deinit();
            var driver: plan_api.Driver = .{ .gpa = t_std.allocator };
            defer driver.deinit();
            core.dry_makes = makes;
            defer core.dry_makes = false;
            try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &recorder);
            run() catch |e| {
                core.endRecording() catch {};
                return e;
            };
            try core.endRecording();
            var tr = try recorder.end();
            tr.deinit();
        }
    };
    core.sealed = false;
    const before = core.pipelines;
    try Op.dry(false);
    try t_std.expectEqual(before, core.pipelines);
    try Op.dry(true);
    const made = core.pipelines;
    core.sealed = true;
    try Op.run();
    try t_std.expectEqual(made, core.pipelines);
}

test "engine kernels a request's lengths pick by size: an elementwise op's and a matrix-vector product's first use before the seal makes every size's, so a long prompt compiles nothing" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const sealed_was = core.sealed;
    defer core.sealed = sealed_was;
    const k = 256;
    const Run = struct {
        fn at(rows: usize) !void {
            const x_vals = try rampBuf(f32, rows * k, 2, -1);
            defer std.testing.allocator.free(x_vals);
            const x = hostArray(f32, x_vals, &.{ @intCast(rows), k }, .float32);
            defer _ = mlx.mlx_array_free(x);
            var xb: A = .{};
            defer _ = mlx.mlx_array_free(xb);
            try mlx.check(mlx.mlx_astype(&xb, x, .bfloat16, core.stream()));
            var c: A = .{};
            defer _ = mlx.mlx_array_free(c);
            try mlx.check(mlx.mlx_cos(&c, x, core.stream()));
            var sum: A = .{};
            defer _ = mlx.mlx_array_free(sum);
            try mlx.check(mlx.mlx_add(&sum, c, x, core.stream()));
            const v_vals = try rampBuf(f32, k, 2, -1);
            defer std.testing.allocator.free(v_vals);
            const v = hostArray(f32, v_vals, &.{ k, 1 }, .float32);
            defer _ = mlx.mlx_array_free(v);
            var vb: A = .{};
            defer _ = mlx.mlx_array_free(vb);
            try mlx.check(mlx.mlx_astype(&vb, v, .bfloat16, core.stream()));
            var o: A = .{};
            defer _ = mlx.mlx_array_free(o);
            try mlx.check(mlx.mlx_matmul(&o, xb, vb, core.stream()));
            try mlx.check(mlx.mlx_array_eval(sum));
            try mlx.check(mlx.mlx_array_eval(o));
        }
    };
    core.sealed = false;
    try Run.at(16);
    core.sealed = true;
    const late = core.pipelines_late;
    core.late_names.clear();
    for ([_]usize{ 300, 600, 2100, 4096, 8191 }) |rows| try Run.at(rows);
    errdefer std.debug.print("engine kernels by size: compiled after the seal:\n{f}", .{core.late_names.snapshot()});
    try t_std.expectEqual(late, core.pipelines_late);
}

test "engine quantized matmul gives MLX's bytes at the tower's shapes: the GPU's tiles, aligned and not, 64 rows and 32, and the vector plans" {
    try mlx.requireGpu();
    const Build = struct {
        fn product(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_quantized_matmul(&o, in[0], in[1], in[2], in[3], true, mlx.mlx_optional_int.some(128), mlx.mlx_optional_int.some(8), "affine", s));
            return o;
        }
    };
    // {rows, inner, outputs}: a block's four linears and the aligner's at the release width, an output not whole 64s,
    // and 20 rows against an output over 4096, which MLX still sends to the tiles.
    // Below them, the vector plans MLX takes for fewer rows: qmv_fast, qmv_wide, qmv_quad.
    const cases = [_][3]usize{ .{ 1509, 1024, 3072 }, .{ 1509, 1024, 1024 }, .{ 1536, 1024, 5632 }, .{ 1509, 2816, 1024 }, .{ 169, 9216, 5120 }, .{ 100, 128, 96 }, .{ 20, 128, 8192 }, .{ 1, 1024, 3072 }, .{ 8, 1024, 1024 }, .{ 8, 128, 64 } };
    for (cases) |c| {
        const m, const k, const n = c;
        const x = try bf16Array(m * k, &.{ @intCast(m), @intCast(k) }, 4, -2);
        defer _ = mlx.mlx_array_free(x);
        const codes = try rampBuf(u32, n * k / 4, 4.0e9, 0);
        defer std.testing.allocator.free(codes);
        const w = hostArray(u32, codes, &.{ @intCast(n), @intCast(k / 4) }, .uint32);
        defer _ = mlx.mlx_array_free(w);
        const scales = try bf16Array(n * k / 128, &.{ @intCast(n), @intCast(k / 128) }, 0.02, 0.001);
        defer _ = mlx.mlx_array_free(scales);
        const biases = try bf16Array(n * k / 128, &.{ @intCast(n), @intCast(k / 128) }, 2, -1);
        defer _ = mlx.mlx_array_free(biases);
        try expectSameLayoutOrCloseNax(Build.product, &.{ x, w, scales, biases });
    }
}

fn affineProduct(comptime group: c_int, comptime bits: c_int) type {
    return struct {
        fn product(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_quantized_matmul(&o, in[0], in[1], in[2], in[3], true, mlx.mlx_optional_int.some(group), mlx.mlx_optional_int.some(bits), "affine", s));
            return o;
        }
    };
}

test "engine quantized matmul in affine bits 3, 5 and 6 gives MLX's bytes: the MTP rerank's coarse head and every plan MLX picks" {
    try mlx.requireGpu();
    // {rows, inner, outputs}: the coarse head (one row and a verify's eight against the vocab at hidden 2560), the
    // quad plan's inner widths, the wide plan, split-K and the tiles, aligned and not.
    const cases = [_][3]usize{ .{ 1, 2560, 248320 }, .{ 8, 2560, 8192 }, .{ 1, 128, 64 }, .{ 4, 64, 256 }, .{ 6, 1024, 3072 }, .{ 13, 5120, 1280 }, .{ 100, 1024, 1000 }, .{ 300, 2048, 1024 } };
    inline for (.{ 3, 5, 6 }) |bits| for (cases, 0..) |c, ci| {
        // The 248320-wide coarse head is built once, at 3 bits; its width is what it adds, and every other plan runs all three.
        if (ci == 0 and bits != 3) continue;
        const m, const k, const n = c;
        errdefer std.debug.print("affine bits {d}: {d} x {d} against {d}\n", .{ bits, m, k, n });
        const x = try bf16Array(m * k, &.{ @intCast(m), @intCast(k) }, 4, -2);
        defer _ = mlx.mlx_array_free(x);
        const codes = try rampBuf(u32, n * k * bits / 32, 4.0e9, 0);
        defer std.testing.allocator.free(codes);
        const w = hostArray(u32, codes, &.{ @intCast(n), @intCast(k * bits / 32) }, .uint32);
        defer _ = mlx.mlx_array_free(w);
        const scales = try bf16Array(n * k / 64, &.{ @intCast(n), @intCast(k / 64) }, 0.02, 0.001);
        defer _ = mlx.mlx_array_free(scales);
        const biases = try bf16Array(n * k / 64, &.{ @intCast(n), @intCast(k / 64) }, 2, -1);
        defer _ = mlx.mlx_array_free(biases);
        try expectSameLayoutOrCloseNax(affineProduct(64, bits).product, &.{ x, w, scales, biases });
    };
}

/// An mx weight of `batch` matrices `[n, k]`: codes with no NaN byte (e4m3 0x7f, 0xff) and e8m0 scales near 2^0.
const MxWeight = struct {
    w: A,
    scales: A,

    fn make(batch: usize, n: usize, k: usize, bits: usize) !MxWeight {
        const words = try rampBuf(u32, batch * n * k * bits / 32, 4.0e9, 0);
        defer std.testing.allocator.free(words);
        if (bits == 8) for (std.mem.sliceAsBytes(words)) |*b| {
            if (b.* & 0x7f == 0x7f) b.* ^= 1;
        };
        const sc = try rampBuf(u8, batch * n * k / 32, 12, 119);
        defer std.testing.allocator.free(sc);
        var wd: [3]c_int = .{ @intCast(batch), @intCast(n), @intCast(k * bits / 32) };
        var sd: [3]c_int = .{ @intCast(batch), @intCast(n), @intCast(k / 32) };
        const from: usize = if (batch == 1) 1 else 0;
        return .{ .w = hostArray(u32, words, wd[from..], .uint32), .scales = hostArray(u8, sc, sd[from..], .uint8) };
    }

    fn free(self: MxWeight) void {
        _ = mlx.mlx_array_free(self.w);
        _ = mlx.mlx_array_free(self.scales);
    }
};

fn mxProduct(comptime mode: [:0]const u8, comptime bits: c_int) type {
    return struct {
        fn product(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_quantized_matmul(&o, in[0], in[1], in[2], .{}, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(bits), mode, s));
            return o;
        }
    };
}

/// `x` (`dims`, the last one k) against `w` `[batch, n, k]` in an mx mode, bytes and strides equal to MLX's.
fn expectMx(comptime mode: [:0]const u8, comptime bits: c_int, dims: []const c_int, batch: usize, n: usize, dtype: mlx.mlx_dtype) !void {
    var elems: usize = 1;
    for (dims) |d| elems *= @intCast(d);
    const k: usize = @intCast(dims[dims.len - 1]);
    const x = try floatArray(elems, dims, 4, -2, dtype);
    defer _ = mlx.mlx_array_free(x);
    const wt = try MxWeight.make(batch, n, k, bits);
    defer wt.free();
    try expectSameLayoutOrCloseNax(mxProduct(mode, bits).product, &.{ x, wt.w, wt.scales });
}

/// Runs `build` on both MLX and the engine, requiring identical shape, `.float32` dtype, and
/// `|got - want| <= atol + rtol * max(|want|)` for every element (handles FP32 reduction-order
/// rounding under cancellation on wide dot products).
fn expectCloseF32(comptime build: anytype, inputs: []const A, atol: f32, rtol: f32) !void {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    var out: [2]A = undefined;
    for ([_]S{ gpu, core.stream() }, &out) |s, *o| {
        const built = try build(s, inputs);
        defer _ = mlx.mlx_array_free(built);
        o.* = .{};
        try mlx.check(mlx.mlx_contiguous(o, built, false, s));
        try mlx.check(mlx.mlx_array_eval(o.*));
    }
    defer for (out) |o| {
        _ = mlx.mlx_array_free(o);
    };
    try t_std.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(out[0]));
    try t_std.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(out[1]));
    try t_std.expectEqualSlices(c_int, mlx.getShape(out[0]), mlx.getShape(out[1]));
    const n = mlx.mlx_array_size(out[0]);
    const want = mlx.mlx_array_data_float32(out[0]).?[0..n];
    const got = mlx.mlx_array_data_float32(out[1]).?[0..n];
    var max_mag: f32 = 0;
    for (want) |w| max_mag = @max(max_mag, @abs(w));
    const limit = atol + rtol * max_mag;
    var worst_diff: f32 = 0;
    var worst_want: f32 = 0;
    var ok = true;
    for (want, got) |w, g| {
        const d = @abs(w - g);
        if (!(d <= limit)) ok = false;
        if (!(d <= worst_diff)) {
            worst_diff = d;
            worst_want = w;
        }
    }
    errdefer std.debug.print("expectCloseF32 worst diff {e:.3} at want {e:.3} > limit {e:.3} (max_mag {e:.3})\n", .{ worst_diff, worst_want, limit, max_mag });
    try t_std.expect(ok);
}

test "engine quantized matmul takes rows given as any number of axes MLX takes, at split-K's plan and the vector one" {
    try mlx.requireGpu();
    // 13 rows of K 5120 against 1280 outputs is split-K; one row is the vector kernel.
    try expectMx("mxfp8", 8, &.{ 1, 1, 1, 1, 1, 13, 5120 }, 1, 1280, .bfloat16);
    try expectMx("mxfp8", 8, &.{ 1, 1, 1, 1, 1, 1, 13, 5120 }, 1, 1280, .bfloat16);
    try expectMx("mxfp8", 8, &.{ 1, 1, 1, 1, 1, 1, 1, 5120 }, 1, 1280, .bfloat16);
    try expectMx("mxfp8", 8, &.{ 13, 5120 }, 1, 1280, .bfloat16);
}

test "engine quantized matmul in the mx modes gives MLX's bytes at every plan MLX picks: vector, quad, wide, split-K, SIMD and NAX tiles, batched" {
    try mlx.requireGpu();
    // {rows, inner, outputs} against one weight, each case named by the plan MLX takes on an M5 Max.
    const one = [_][3]c_int{
        .{ 1, 5120, 1280 }, // qmv_fast
        .{ 1, 160, 20 }, // qmv
        .{ 1, 128, 96 }, // qmv_quad, d 128
        .{ 1, 64, 96 }, // qmv_quad, d 64
        .{ 3, 5120, 1280 }, // qmv_wide, 3 a tile
        .{ 12, 5120, 1280 }, // qmv_wide, 4 a tile
        .{ 13, 5120, 1280 }, // qmm_t_splitk, 10 parts
        .{ 33, 2048, 2000 }, // qmm_t_splitk, outputs not whole 32s
        .{ 32, 128, 16384 }, // qmm_t_nax, bm 32
        .{ 300, 5120, 1280 }, // qmm_t_nax, bm 64
        .{ 2048, 160, 320 }, // qmm_t (K not whole 64s)
        .{ 2048, 160, 300 }, // qmm_t, outputs not whole 32s
    };
    for (one) |c| try expectMx("mxfp8", 8, &.{ c[0], c[1] }, 1, @intCast(c[2]), .bfloat16);
    for ([_][3]c_int{ .{ 1, 5120, 1280 }, .{ 4, 2304, 5120 }, .{ 13, 5120, 2304 }, .{ 300, 2304, 5120 } }) |c|
        try expectMx("mxfp4", 4, &.{ c[0], c[1] }, 1, @intCast(c[2]), .bfloat16);
    // Rows given as leading axes against one weight, and f16 rows on vector & NAX tiles.
    try expectMx("mxfp8", 8, &.{ 1, 1, 5120 }, 1, 1280, .bfloat16);
    try expectMx("mxfp8", 8, &.{ 2, 3, 5120 }, 1, 1280, .bfloat16);
    try expectMx("mxfp8", 8, &.{ 1, 5120 }, 1, 1280, .float16);
    try expectMx("mxfp8", 8, &.{ 300, 5120 }, 1, 1280, .float16);
    // The grouped output projection: one weight a group, as qmv_fast, qmv_wide and the NAX tiles (bf16 & f16).
    for ([_]c_int{ 1, 4, 40, 300 }) |rows| try expectMx("mxfp8", 8, &.{ 8, rows, 4096 }, 8, 1024, .bfloat16);
    try expectMx("mxfp8", 8, &.{ 8, 4, 4096 }, 8, 1024, .float16);
}

test "engine quantized matmul handles 3-D non-contiguous x against 2-D weights via batch_0 and float32 via dequant+matmul" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;

    // 1. Sliced (strided outer axis) and transposed 3-D x against 2-D affine, mxfp4, and mxfp8 weights:
    //    must match contiguous x on the engine bit-for-bit and match MLX numerically.
    const base = try bf16Array(3 * 5 * 256, &.{ 3, 5, 256 }, 4, -2);
    defer _ = mlx.mlx_array_free(base);
    const aw = try AffineWeight.make(1, 128, 256, 4, 64, .bfloat16);
    defer aw.free();
    const mw4 = try MxWeight.make(1, 128, 256, 4);
    defer mw4.free();
    const mw8 = try MxWeight.make(1, 128, 256, 8);
    defer mw8.free();

    const NonContig = struct {
        fn makeView(comptime transposed: bool, comptime make_contig: bool, s: S, x: A) !A {
            var view: A = .{};
            if (!make_contig) {
                errdefer _ = mlx.mlx_array_free(view);
                if (transposed) {
                    try mlx.check(mlx.mlx_transpose_axes(&view, x, &[_]c_int{ 1, 0, 2 }, 3, s));
                } else {
                    try mlx.check(mlx.mlx_slice(&view, x, &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ 3, 4, 256 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                }
                return view;
            }
            defer _ = mlx.mlx_array_free(view);
            if (transposed) {
                try mlx.check(mlx.mlx_transpose_axes(&view, x, &[_]c_int{ 1, 0, 2 }, 3, s));
            } else {
                try mlx.check(mlx.mlx_slice(&view, x, &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ 3, 4, 256 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            }
            var contig: A = .{};
            errdefer _ = mlx.mlx_array_free(contig);
            try mlx.check(mlx.mlx_contiguous(&contig, view, false, s));
            return contig;
        }
        fn runAffine(comptime transposed: bool, comptime make_contig: bool) fn (S, []const A) anyerror!A {
            return struct {
                fn f(s: S, in: []const A) !A {
                    const view = try makeView(transposed, make_contig, s, in[0]);
                    defer _ = mlx.mlx_array_free(view);
                    var o: A = .{};
                    try mlx.check(mlx.mlx_quantized_matmul(&o, view, in[1], in[2], in[3], true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", s));
                    return o;
                }
            }.f;
        }
        fn runMx(comptime mode: [:0]const u8, comptime bits: c_int, comptime transposed: bool, comptime make_contig: bool) fn (S, []const A) anyerror!A {
            return struct {
                fn f(s: S, in: []const A) !A {
                    const view = try makeView(transposed, make_contig, s, in[0]);
                    defer _ = mlx.mlx_array_free(view);
                    var o: A = .{};
                    try mlx.check(mlx.mlx_quantized_matmul(&o, view, in[1], in[2], .{}, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(bits), mode, s));
                    return o;
                }
            }.f;
        }
        fn verify(comptime build_nc: anytype, comptime build_c: anytype, in: []const A) !void {
            const g_s = mlx.gpuStream();
            defer _ = mlx.mlx_stream_free(g_s);
            const raw_mlx = try build_nc(g_s, in);
            defer _ = mlx.mlx_array_free(raw_mlx);
            const raw_eng = try build_nc(core.stream(), in);
            defer _ = mlx.mlx_array_free(raw_eng);
            const raw_eng_c = try build_c(core.stream(), in);
            defer _ = mlx.mlx_array_free(raw_eng_c);

            // Bit-exact against contiguous 3-D input on the engine.
            var eng_b: A = .{};
            defer _ = mlx.mlx_array_free(eng_b);
            try mlx.check(mlx.mlx_contiguous(&eng_b, raw_eng, false, core.stream()));
            try mlx.check(mlx.mlx_array_eval(eng_b));
            var eng_cb: A = .{};
            defer _ = mlx.mlx_array_free(eng_cb);
            try mlx.check(mlx.mlx_contiguous(&eng_cb, raw_eng_c, false, core.stream()));
            try mlx.check(mlx.mlx_array_eval(eng_cb));
            try t_std.expectEqualSlices(c_int, mlx.getShape(eng_cb), mlx.getShape(eng_b));
            const nbytes = mlx.mlx_array_size(eng_b) * mlx.mlx_array_itemsize(eng_b);
            try t_std.expectEqualSlices(u8, mlx.mlx_array_data_uint8(eng_cb).?[0..nbytes], mlx.mlx_array_data_uint8(eng_b).?[0..nbytes]);

            // Numerical parity against MLX on the same non-contiguous 3-D view.
            var f_mlx: A = .{};
            defer _ = mlx.mlx_array_free(f_mlx);
            try mlx.check(mlx.mlx_astype(&f_mlx, raw_mlx, .float32, g_s));
            try mlx.check(mlx.mlx_array_eval(f_mlx));
            var f_eng: A = .{};
            defer _ = mlx.mlx_array_free(f_eng);
            try mlx.check(mlx.mlx_astype(&f_eng, raw_eng, .float32, core.stream()));
            try mlx.check(mlx.mlx_array_eval(f_eng));
            try t_std.expectEqualSlices(c_int, mlx.getShape(f_mlx), mlx.getShape(f_eng));
            const n = mlx.mlx_array_size(f_mlx);
            const want = mlx.mlx_array_data_float32(f_mlx).?[0..n];
            const got = mlx.mlx_array_data_float32(f_eng).?[0..n];
            var ok = true;
            for (want, got) |w, g| {
                if (!(@abs(w - g) <= 0.125)) ok = false;
            }
            try t_std.expect(ok);
        }
    };
    inline for (.{ false, true }) |tr| {
        try NonContig.verify(NonContig.runAffine(tr, false), NonContig.runAffine(tr, true), &.{ base, aw.w, aw.scales, aw.biases });
        try NonContig.verify(NonContig.runMx("mxfp4", 4, tr, false), NonContig.runMx("mxfp4", 4, tr, true), &.{ base, mw4.w, mw4.scales });
        try NonContig.verify(NonContig.runMx("mxfp8", 8, tr, false), NonContig.runMx("mxfp8", 8, tr, true), &.{ base, mw8.w, mw8.scales });
    }

    // 2. float32 quantized_matmul (all affine bit widths 2/3/4/5/6/8, mxfp4, mxfp8 2-D and batched 3-D,
    //    plus 1-D and non-contiguous 3-D x): served via dequantize(f32)+exact-FP32 matmul.
    const x32 = try floatArray(4 * 256, &.{ 4, 256 }, 4, -2, .float32);
    defer _ = mlx.mlx_array_free(x32);
    inline for (.{ .{ 32, 2 }, .{ 64, 3 }, .{ 64, 4 }, .{ 32, 5 }, .{ 64, 6 }, .{ 128, 8 } }) |cfg| {
        const aw32 = try AffineWeight.make(1, 128, 256, cfg[1], cfg[0], .float32);
        defer aw32.free();
        try expectCloseF32(affineProduct(cfg[0], cfg[1]).product, &.{ x32, aw32.w, aw32.scales, aw32.biases }, 1e-3, 1e-5);
    }
    try expectCloseF32(mxProduct("mxfp4", 4).product, &.{ x32, mw4.w, mw4.scales }, 1e-3, 1e-5);
    try expectCloseF32(mxProduct("mxfp8", 8).product, &.{ x32, mw8.w, mw8.scales }, 1e-3, 1e-5);
    const x32_1d = try floatArray(256, &.{256}, 4, -2, .float32);
    defer _ = mlx.mlx_array_free(x32_1d);
    try expectCloseF32(mxProduct("mxfp8", 8).product, &.{ x32_1d, mw8.w, mw8.scales }, 1e-3, 1e-5);
    const base32 = try floatArray(3 * 5 * 256, &.{ 3, 5, 256 }, 4, -2, .float32);
    defer _ = mlx.mlx_array_free(base32);
    try expectCloseF32(NonContig.runMx("mxfp8", 8, true, false), &.{ base32, mw8.w, mw8.scales }, 1e-3, 1e-5);
    const x32b = try floatArray(4 * 3 * 256, &.{ 4, 3, 256 }, 4, -2, .float32);
    defer _ = mlx.mlx_array_free(x32b);
    const mw8b = try MxWeight.make(4, 128, 256, 8);
    defer mw8b.free();
    try expectCloseF32(mxProduct("mxfp8", 8).product, &.{ x32b, mw8b.w, mw8b.scales }, 1e-3, 1e-5);
}

test "engine quantized matmul handles 1-D through 4-D non-contiguous/broadcast x across all arms and leaks zero tensors on success or OOM" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;

    const Verify = struct {
        fn runShape(view_fn: anytype, x_src: A, w: A, sc: A, bi: A, group: c_int, bits: c_int, mode: [:0]const u8, expect_shape: []const c_int) !void {
            const g_s = mlx.gpuStream();
            defer _ = mlx.mlx_stream_free(g_s);
            const nc_eng = try view_fn(core.stream(), x_src);
            defer _ = mlx.mlx_array_free(nc_eng);
            var c_eng: A = .{};
            defer _ = mlx.mlx_array_free(c_eng);
            try mlx.check(mlx.mlx_contiguous(&c_eng, nc_eng, false, core.stream()));
            const nc_mlx = try view_fn(g_s, x_src);
            defer _ = mlx.mlx_array_free(nc_mlx);

            var out_nc: A = .{};
            defer _ = mlx.mlx_array_free(out_nc);
            var out_c: A = .{};
            defer _ = mlx.mlx_array_free(out_c);
            var out_mlx: A = .{};
            defer _ = mlx.mlx_array_free(out_mlx);
            try mlx.check(mlx.mlx_quantized_matmul(&out_nc, nc_eng, w, sc, bi, true, mlx.mlx_optional_int.some(group), mlx.mlx_optional_int.some(bits), mode, core.stream()));
            try mlx.check(mlx.mlx_quantized_matmul(&out_c, c_eng, w, sc, bi, true, mlx.mlx_optional_int.some(group), mlx.mlx_optional_int.some(bits), mode, core.stream()));
            try mlx.check(mlx.mlx_quantized_matmul(&out_mlx, nc_mlx, w, sc, bi, true, mlx.mlx_optional_int.some(group), mlx.mlx_optional_int.some(bits), mode, g_s));

            try t_std.expectEqualSlices(c_int, expect_shape, mlx.getShape(out_nc));
            try t_std.expectEqualSlices(c_int, expect_shape, mlx.getShape(out_c));
            try t_std.expectEqualSlices(c_int, expect_shape, mlx.getShape(out_mlx));

            // Engine non-contiguous output must be row-contiguous and bit-identical to contiguous input.
            const t_nc = try core.take(out_nc);
            defer core.release(t_nc);
            try t_std.expect(t_nc.rowContiguous());
            try mlx.check(mlx.mlx_array_eval(out_nc));
            try mlx.check(mlx.mlx_array_eval(out_c));
            const nbytes = mlx.mlx_array_size(out_nc) * mlx.mlx_array_itemsize(out_nc);
            try t_std.expectEqualSlices(u8, mlx.mlx_array_data_uint8(out_c).?[0..nbytes], mlx.mlx_array_data_uint8(out_nc).?[0..nbytes]);

            // Numerical parity against MLX (rejecting NaN/Inf).
            var f_mlx: A = .{};
            defer _ = mlx.mlx_array_free(f_mlx);
            var f_eng: A = .{};
            defer _ = mlx.mlx_array_free(f_eng);
            try mlx.check(mlx.mlx_astype(&f_mlx, out_mlx, .float32, g_s));
            try mlx.check(mlx.mlx_astype(&f_eng, out_nc, .float32, core.stream()));
            try mlx.check(mlx.mlx_array_eval(f_mlx));
            try mlx.check(mlx.mlx_array_eval(f_eng));
            const n = mlx.mlx_array_size(f_mlx);
            const want = mlx.mlx_array_data_float32(f_mlx).?[0..n];
            const got = mlx.mlx_array_data_float32(f_eng).?[0..n];
            var max_mag: f32 = 0;
            for (want) |wv| max_mag = @max(max_mag, @abs(wv));
            const lim = 0.25 + 0.02 * max_mag;
            var ok = true;
            var worst: f32 = 0;
            var worst_w: f32 = 0;
            for (want, got) |wv, gv| {
                const d = @abs(wv - gv);
                if (!(d <= lim)) {
                    ok = false;
                    if (!(d <= worst)) {
                        worst = d;
                        worst_w = wv;
                    }
                }
            }
            errdefer std.debug.print("runShape worst diff {e:.3} at want {e:.3} > lim {e:.3} (max_mag {e:.3})\n", .{ worst, worst_w, lim, max_mag });
            try t_std.expect(ok);
        }
        fn slice1d(s: S, x: A) !A {
            var v: A = .{};
            try mlx.check(mlx.mlx_slice(&v, x, &[_]c_int{0}, 1, &[_]c_int{512}, 1, &[_]c_int{2}, 1, s));
            return v;
        }
        fn slice1dUnaligned(s: S, x: A) !A {
            var v: A = .{};
            try mlx.check(mlx.mlx_slice(&v, x, &[_]c_int{0}, 1, &[_]c_int{384}, 1, &[_]c_int{2}, 1, s));
            return v;
        }
        fn trans2d(s: S, x: A) !A {
            var v: A = .{};
            try mlx.check(mlx.mlx_transpose_axes(&v, x, &[_]c_int{ 1, 0 }, 2, s));
            return v;
        }
        fn broadcast3d(s: S, x: A) !A {
            var v: A = .{};
            try mlx.check(mlx.mlx_broadcast_to(&v, x, &[_]c_int{ 3, 4, 128 }, 3, s));
            return v;
        }
        fn trans4d(s: S, x: A) !A {
            var v: A = .{};
            try mlx.check(mlx.mlx_transpose_axes(&v, x, &[_]c_int{ 1, 0, 2, 3 }, 4, s));
            return v;
        }
    };

    // 1-D non-contiguous (qmv_fast at K=256 and qmv at unaligned K=192)
    const x1_512 = try bf16Array(512, &.{512}, 4, -2);
    defer _ = mlx.mlx_array_free(x1_512);
    const aw256 = try AffineWeight.make(1, 128, 256, 4, 64, .bfloat16);
    defer aw256.free();
    try Verify.runShape(Verify.slice1d, x1_512, aw256.w, aw256.scales, aw256.biases, 64, 4, "affine", &.{128});
    const x1_384 = try bf16Array(384, &.{384}, 4, -2);
    defer _ = mlx.mlx_array_free(x1_384);
    const aw192 = try AffineWeight.make(1, 100, 192, 4, 64, .bfloat16);
    defer aw192.free();
    try Verify.runShape(Verify.slice1dUnaligned, x1_384, aw192.w, aw192.scales, aw192.biases, 64, 4, "affine", &.{100});

    // 2-D transposed (qmv_wide)
    const x2_src = try bf16Array(256 * 4, &.{ 256, 4 }, 4, -2);
    defer _ = mlx.mlx_array_free(x2_src);
    try Verify.runShape(Verify.trans2d, x2_src, aw256.w, aw256.scales, aw256.biases, 64, 4, "affine", &.{ 4, 128 });

    // 3-D broadcast (stride 0 on outer axis -> qmv_quad at K=128)
    const x3_src = try bf16Array(4 * 128, &.{ 1, 4, 128 }, 4, -2);
    defer _ = mlx.mlx_array_free(x3_src);
    const aw128 = try AffineWeight.make(1, 128, 128, 4, 64, .bfloat16);
    defer aw128.free();
    try Verify.runShape(Verify.broadcast3d, x3_src, aw128.w, aw128.scales, aw128.biases, 64, 4, "affine", &.{ 3, 4, 128 });

    // 4-D transposed (flattened m = 2*2*10 = 40 >= vectorLimit -> qmm_t_splitk at K=1024/N=128,
    // qmm_t_nax on NAX and qmm_t on simdOnly at K=256/N=1024).
    const x4_splitk = try bf16Array(2 * 2 * 10 * 1024, &.{ 2, 2, 10, 1024 }, 4, -2);
    defer _ = mlx.mlx_array_free(x4_splitk);
    const aw_sk = try AffineWeight.make(1, 128, 1024, 4, 64, .bfloat16);
    defer aw_sk.free();
    try Verify.runShape(Verify.trans4d, x4_splitk, aw_sk.w, aw_sk.scales, aw_sk.biases, 64, 4, "affine", &.{ 2, 2, 10, 128 });

    const x4_qmm = try bf16Array(2 * 2 * 10 * 256, &.{ 2, 2, 10, 256 }, 4, -2);
    defer _ = mlx.mlx_array_free(x4_qmm);
    const aw_big = try AffineWeight.make(1, 1024, 256, 4, 64, .bfloat16);
    defer aw_big.free();
    try Verify.runShape(Verify.trans4d, x4_qmm, aw_big.w, aw_big.scales, aw_big.biases, 64, 4, "affine", &.{ 2, 2, 10, 1024 });
    {
        const simd_scope = device.withProfile(device.simdOnly());
        defer simd_scope.end();
        try Verify.runShape(Verify.trans4d, x4_qmm, aw_big.w, aw_big.scales, aw_big.biases, 64, 4, "affine", &.{ 2, 2, 10, 1024 });
    }

    // Direct tensor lifetime, refcount, and OOM leak audit on quantizedMatmul.
    try core.sync();
    const x_c = try core.fresh(.bfloat16, &.{ 2, 3, 256 });
    defer core.release(x_c);
    const x_nc = try ops.transpose(x_c, &.{ 1, 0, 2 });
    defer core.release(x_nc);
    const x_f32 = try core.fresh(.float32, &.{ 4, 256 });
    defer core.release(x_f32);
    const w_q = try core.fresh(.uint32, &.{ 128, 32 });
    defer core.release(w_q);
    const sc_bf = try core.fresh(.bfloat16, &.{ 128, 4 });
    defer core.release(sc_bf);
    const bi_bf = try core.fresh(.bfloat16, &.{ 128, 4 });
    defer core.release(bi_bf);
    const sc_f32 = try core.fresh(.float32, &.{ 128, 4 });
    defer core.release(sc_f32);
    const bi_f32 = try core.fresh(.float32, &.{ 128, 4 });
    defer core.release(bi_f32);
    try core.sync();

    const base_asked = core.stats().pool_asked;
    const base_dbl = core.double_releases;

    // 1) Contiguous x_in: caller-owned x_c stays live with refs == 2 (x_c + x_nc); output + intermediates release cleanly.
    const out1 = try quantized.quantizedMatmul(x_c, w_q, sc_bf, bi_bf, .affine, 64, 4);
    try t_std.expect(x_c.live);
    core.release(out1);
    try core.sync();
    try t_std.expectEqual(base_asked, core.stats().pool_asked);
    try t_std.expectEqual(base_dbl, core.double_releases);
    try t_std.expectEqual(@as(usize, 2), x_c.store.refs);

    // 2) Non-contiguous x_in: freshly materialized contiguous copy is released by defer; x_nc stays live.
    const out2 = try quantized.quantizedMatmul(x_nc, w_q, sc_bf, bi_bf, .affine, 64, 4);
    try t_std.expect(x_nc.live);
    core.release(out2);
    try core.sync();
    try t_std.expectEqual(base_asked, core.stats().pool_asked);
    try t_std.expectEqual(base_dbl, core.double_releases);
    try t_std.expectEqual(@as(usize, 2), x_nc.store.refs);

    // 3) float32 fallback: deq and wt intermediates release cleanly.
    const out3 = try quantized.quantizedMatmul(x_f32, w_q, sc_f32, bi_f32, .affine, 64, 4);
    core.release(out3);
    try core.sync();
    try t_std.expectEqual(base_asked, core.stats().pool_asked);
    try t_std.expectEqual(base_dbl, core.double_releases);

    // 4) OOM error paths via core.budget: fail at 0 bytes (first alloc), at 16 KiB (after contiguousCopy
    //    for non-contig x_nc, failing on out), and at 128 KiB (after deq for x_f32, failing inside matmul)
    //    -> every intermediate releases cleanly with zero leaks and zero double-releases.
    {
        try core.sync();
        core.trim();
        try core.budget(0);
        defer _ = core.uncapped();
        try t_std.expectError(error.PoolOverBudget, quantized.quantizedMatmul(x_nc, w_q, sc_bf, bi_bf, .affine, 64, 4));
        try t_std.expectError(error.PoolOverBudget, quantized.quantizedMatmul(x_f32, w_q, sc_f32, bi_f32, .affine, 64, 4));
        try core.sync();
        try t_std.expectEqual(base_asked, core.stats().pool_asked);
        try t_std.expectEqual(base_dbl, core.double_releases);
    }
    {
        try core.sync();
        core.trim();
        try core.budget(16384);
        defer _ = core.uncapped();
        try t_std.expectError(error.PoolOverBudget, quantized.quantizedMatmul(x_nc, w_q, sc_bf, bi_bf, .affine, 64, 4));
        try core.sync();
        try t_std.expectEqual(base_asked, core.stats().pool_asked);
        try t_std.expectEqual(base_dbl, core.double_releases);
    }
    {
        try core.sync();
        core.trim();
        try core.budget(131072);
        defer _ = core.uncapped();
        try t_std.expectError(error.PoolOverBudget, quantized.quantizedMatmul(x_f32, w_q, sc_f32, bi_f32, .affine, 64, 4));
        try core.sync();
        try t_std.expectEqual(base_asked, core.stats().pool_asked);
        try t_std.expectEqual(base_dbl, core.double_releases);
    }
}

fn gatherProduct(comptime sorted: bool) type {
    return struct {
        fn product(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_gather_qmm(&o, in[0], in[1], in[2], .{}, .{}, in[3], true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(4), "mxfp4", sorted, s));
            return o;
        }
    };
}

/// `x` (`dims`, the last one k) through `e` mxfp4 experts `[e, n, k]` picked by `ids` (`id_dims`), bytes and strides
/// equal to MLX's.
fn expectGather(dims: []const c_int, e: usize, n: usize, ids: []const u32, id_dims: []const c_int, sorted: bool, dtype: mlx.mlx_dtype) !void {
    var elems: usize = 1;
    for (dims) |d| elems *= @intCast(d);
    const k: usize = @intCast(dims[dims.len - 1]);
    const x = try floatArray(elems, dims, 4, -2, dtype);
    defer _ = mlx.mlx_array_free(x);
    const wt = try MxWeight.make(e, n, k, 4);
    defer wt.free();
    const idx = hostArray(u32, ids, id_dims, .uint32);
    defer _ = mlx.mlx_array_free(idx);
    if (sorted) try expectSameLayout(gatherProduct(true).product, &.{ x, wt.w, wt.scales, idx }) else try expectSameLayout(gatherProduct(false).product, &.{ x, wt.w, wt.scales, idx });
}

/// `n` expert ids below `e`, in order when `sorted`.
fn expertIds(n: usize, e: usize, sorted: bool) ![]u32 {
    const ids = try std.testing.allocator.alloc(u32, n);
    for (ids, 0..) |*v, i| v.* = if (sorted) @intCast(i * e / n) else @intCast((i * 7 + 3) % e);
    return ids;
}

test "engine gather_qmm with an x broadcast into the sorted kernels computes every pair, where MLX computes only the first" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const a = std.testing.allocator;
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    // MLX's GatherQMM::eval_gpu gives gather_qmm_rhs `x.size() / K` of the x before its broadcast as M: one row here,
    // so MLX writes row 0 and leaves the rest as its allocator held them. The engine takes the rows after the
    // broadcast; its bytes are MLX's for the same x broadcast explicitly.
    const ids = try expertIds(64, 8, true);
    defer a.free(ids);
    const one = try bf16Array(256, &.{ 1, 1, 256 }, 4, -2);
    defer _ = mlx.mlx_array_free(one);
    var wide: A = .{};
    defer _ = mlx.mlx_array_free(wide);
    try mlx.check(mlx.mlx_broadcast_to(&wide, one, &[_]c_int{ 64, 1, 256 }, 3, gpu));
    var explicit: A = .{};
    defer _ = mlx.mlx_array_free(explicit);
    try mlx.check(mlx.mlx_contiguous(&explicit, wide, false, gpu));
    try mlx.check(mlx.mlx_array_eval(explicit));
    const wt = try MxWeight.make(8, 64, 256, 4);
    defer wt.free();
    const r = hostArray(u32, ids, &.{64}, .uint32);
    defer _ = mlx.mlx_array_free(r);
    const P = gatherProduct(true).product;
    var got: [3]A = undefined;
    for ([_]struct { s: S, x: A }{ .{ .s = core.stream(), .x = one }, .{ .s = core.stream(), .x = explicit }, .{ .s = gpu, .x = explicit } }, &got) |run, *o| {
        const built = try P(run.s, &.{ run.x, wt.w, wt.scales, r });
        defer _ = mlx.mlx_array_free(built);
        o.* = .{};
        try mlx.check(mlx.mlx_contiguous(o, built, false, run.s));
        try mlx.check(mlx.mlx_array_eval(o.*));
    }
    defer for (got) |o| {
        _ = mlx.mlx_array_free(o);
    };
    const n = mlx.mlx_array_size(got[2]) * mlx.mlx_array_itemsize(got[2]);
    for (got[0..2]) |o| try t_std.expectEqualSlices(u8, mlx.mlx_array_data_uint8(got[2]).?[0..n], mlx.mlx_array_data_uint8(o).?[0..n]);
}

test "engine gather_qmm in mxfp4 gives MLX's bytes at the routed experts' plans: the vector kernels, the tiles, the sorted kernels" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    // A decode row's gate (gather_qmv_fast) and down (gather_qmv, the default lhs over x's batch), three rows unsorted.
    const six = try expertIds(18, 8, false);
    defer a.free(six);
    try expectGather(&.{ 1, 1, 1, 5120 }, 8, 2304, six[0..6], &.{ 1, 6 }, false, .bfloat16);
    try expectGather(&.{ 1, 6, 1, 2304 }, 8, 5120, six[0..6], &.{ 1, 6 }, false, .bfloat16);
    try expectGather(&.{ 3, 1, 1, 5120 }, 8, 2304, six, &.{ 3, 6 }, false, .bfloat16);
    // The tiny fixture's widths.
    try expectGather(&.{ 1, 1, 1, 128 }, 8, 128, six[0..3], &.{ 1, 3 }, false, .bfloat16);
    // A wide chunk's sorted rows: the NAX rhs kernel at both row tiles, a narrow K, and too few rows a weight for it.
    for ([_]usize{ 64, 600 }) |rows| {
        const ids = try expertIds(rows, 8, true);
        defer a.free(ids);
        try expectGather(&.{ @intCast(rows), 1, 5120 }, 8, 2304, ids, &.{@intCast(rows)}, true, .bfloat16);
    }
    const tiny = try expertIds(48, 8, true);
    defer a.free(tiny);
    try expectGather(&.{ 48, 1, 128 }, 8, 128, tiny, &.{48}, true, .bfloat16);
    try expectGather(&.{ 48, 1, 128 }, 8, 100, tiny, &.{48}, true, .float16);
    try expectGather(&.{ 20, 1, 128 }, 8, 128, tiny[0..20], &.{20}, true, .bfloat16);
}

/// How a test's dense expert bank reaches `gather_mm`: as stored `[e, k, n]`, as the transposed view of a stored
/// `[e, n, k]`, or as that view of the second half of a stored `[e, 2n, k]` (a fused gate and up bank).
const BankView = enum { stored, transposed, half_transposed };

fn gatherMmProduct(comptime view: BankView, comptime sorted: bool) type {
    return struct {
        fn product(s: S, in: []const A) !A {
            var part: A = .{};
            defer if (part.ctx != null) {
                _ = mlx.mlx_array_free(part);
            };
            var w = in[1];
            if (view == .half_transposed) {
                const sh = mlx.getShape(in[1]);
                try mlx.check(mlx.mlx_slice(&part, in[1], &[_]c_int{ 0, @divExact(sh[1], 2), 0 }, 3, &[_]c_int{ sh[0], sh[1], sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                w = part;
            }
            var t: A = .{};
            defer if (t.ctx != null) {
                _ = mlx.mlx_array_free(t);
            };
            if (view != .stored) {
                try mlx.check(mlx.mlx_transpose_axes(&t, w, &[_]c_int{ 0, 2, 1 }, 3, s));
                w = t;
            }
            var o: A = .{};
            try mlx.check(mlx.mlx_gather_mm(&o, in[0], w, .{}, in[2], sorted, s));
            return o;
        }
    };
}

/// `x` (`dims`, the last one k) through `e` dense experts with `n` outputs, `view` as the bank reaches the product,
/// picked by `ids` (`id_dims`): bytes and strides equal to MLX's.
fn expectGatherMm(comptime view: BankView, dims: []const c_int, e: usize, n: usize, ids: []const u32, id_dims: []const c_int, dtype: mlx.mlx_dtype) !void {
    var elems: usize = 1;
    for (dims) |d| elems *= @intCast(d);
    const k: c_int = dims[dims.len - 1];
    const ec: c_int = @intCast(e);
    const nc: c_int = @intCast(n);
    const w_dims: [3]c_int = switch (view) {
        .stored => .{ ec, k, nc },
        .transposed => .{ ec, nc, k },
        .half_transposed => .{ ec, 2 * nc, k },
    };
    const w_elems: usize = @intCast(w_dims[0] * w_dims[1] * w_dims[2]);
    const x = try denseArray(elems, dims, 4, -2, dtype);
    defer _ = mlx.mlx_array_free(x);
    const w = try denseArray(w_elems, &w_dims, 0.5, -0.25, dtype);
    defer _ = mlx.mlx_array_free(w);
    const idx = hostArray(u32, ids, id_dims, .uint32);
    defer _ = mlx.mlx_array_free(idx);
    try expectSameLayout(gatherMmProduct(view, false).product, &.{ x, w, idx });
}

fn denseArray(n: usize, dims: []const c_int, scale: f32, shift: f32, dtype: mlx.mlx_dtype) !A {
    return floatArray(n, dims, scale, shift, dtype);
}

test "engine gather_mm gives MLX's bytes on every m == 1 route a dense expert bank takes: gemv_gather and gemv_t_gather" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const ids = try expertIds(18, 8, false);
    defer a.free(ids);
    // A decode row's gate and up from a fused bank, and its down over every pick (the default lhs): gemv_gather.
    try expectGatherMm(.half_transposed, &.{ 3, 1, 1, 256 }, 8, 512, ids, &.{ 3, 6 }, .bfloat16);
    try expectGatherMm(.transposed, &.{ 3, 6, 1, 256 }, 8, 512, ids, &.{ 3, 6 }, .bfloat16);
    try expectGatherMm(.transposed, &.{ 1, 1, 1, 256 }, 8, 4096, ids[0..2], &.{ 1, 2 }, .bfloat16);
    try expectGatherMm(.transposed, &.{ 2, 1, 1, 256 }, 8, 512, ids[0..4], &.{ 2, 2 }, .float16);
    try expectGatherMm(.transposed, &.{ 1, 1, 1, 128 }, 8, 3, ids[0..2], &.{ 1, 2 }, .float32);
    // A bank stored as it multiplies: gemv_t_gather, at each of its column blocks and a tiny output.
    for ([_]usize{ 3, 256, 512, 2048 }) |n| try expectGatherMm(.stored, &.{ 2, 1, 1, 256 }, 8, n, ids[0..4], &.{ 2, 2 }, .bfloat16);
    try expectGatherMm(.stored, &.{ 2, 1, 1, 256 }, 8, 512, ids[0..4], &.{ 2, 2 }, .float16);
    try expectGatherMm(.stored, &.{ 2, 1, 1, 128 }, 8, 256, ids[0..4], &.{ 2, 2 }, .float32);
}

test "engine gather_mm refuses by name sorted one-row products and multi-row (m > 1) products" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const s = core.stream();
    var buf: [512]u8 = undefined;
    _ = mlx.takeError(&buf);
    const x = try bf16Array(4 * 128, &.{ 4, 1, 128 }, 1, 0);
    defer _ = mlx.mlx_array_free(x);
    const w = try bf16Array(8 * 128 * 64, &.{ 8, 128, 64 }, 1, 0);
    defer _ = mlx.mlx_array_free(w);
    const idx = hostArray(u32, &.{ 0, 1, 1, 5 }, &.{4}, .uint32);
    defer _ = mlx.mlx_array_free(idx);
    var o: A = .{};
    defer if (o.ctx != null) {
        _ = mlx.mlx_array_free(o);
    };
    try expectRefused(mlx.mlx_gather_mm(&o, x, w, .{}, idx, true, s), "gather_mm", "sorted");

    // Multi-row (m > 1) dense gather_mm (formerly wide gather / steel_gather_mm) is refused cleanly.
    const idx2 = hostArray(u32, &.{ 0, 3 }, &.{2}, .uint32);
    defer _ = mlx.mlx_array_free(idx2);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |dt| {
        const xm = try denseArray(2 * 4 * 128, &.{ 2, 4, 128 }, 1, 0, dt);
        defer _ = mlx.mlx_array_free(xm);
        const wm = try denseArray(8 * 128 * 64, &.{ 8, 128, 64 }, 0.5, 0, dt);
        defer _ = mlx.mlx_array_free(wm);
        try expectRefused(mlx.mlx_gather_mm(&o, xm, wm, .{}, idx2, false, s), "gather_mm", "m > 1");
    }
    const x40 = try bf16Array(2 * 40 * 128, &.{ 2, 40, 128 }, 1, 0);
    defer _ = mlx.mlx_array_free(x40);
    try expectRefused(mlx.mlx_gather_mm(&o, x40, w, .{}, idx2, false, s), "gather_mm", "m > 1");
    // Unsupported non-float dtype is refused by name.
    const xi = try castByMlx(x, .int32);
    defer _ = mlx.mlx_array_free(xi);
    const wi = try castByMlx(w, .int32);
    defer _ = mlx.mlx_array_free(wi);
    try expectRefused(mlx.mlx_gather_mm(&o, xi, wi, .{}, idx, false, s), "gather_mm", "float");
    // Empty indices produce an empty output with no GPU dispatch (PR #154 `out.size() == 0` guard).
    const empty_idx = mlx.mlx_array_new_data(&[_]u32{}, &[_]c_int{0}, 1, .uint32);
    defer _ = mlx.mlx_array_free(empty_idx);
    try mlx.check(mlx.mlx_gather_mm(&o, x, w, empty_idx, empty_idx, false, s));
    try t_std.expectEqual(@as(usize, 0), mlx.mlx_array_size(o));
    try t_std.expectEqualSlices(c_int, &.{ 0, 1, 64 }, mlx.getShape(o));
}

test "engine quantized products refuse by name and reason what MLX takes and the port does not, and a negative group or width" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const s = core.stream();
    var buf: [512]u8 = undefined;
    _ = mlx.takeError(&buf);
    const x = try bf16Array(8 * 128, &.{ 8, 128 }, 1, 0);
    defer _ = mlx.mlx_array_free(x);
    const x3 = try bf16Array(8 * 128, &.{ 1, 8, 128 }, 1, 0);
    defer _ = mlx.mlx_array_free(x3);
    const x4b = try bf16Array(4 * 8 * 128, &.{ 4, 8, 128 }, 1, 0);
    defer _ = mlx.mlx_array_free(x4b);
    const x2b = try bf16Array(2 * 8 * 128, &.{ 2, 8, 128 }, 1, 0);
    defer _ = mlx.mlx_array_free(x2b);
    const x4b_f32 = try floatArray(4 * 8 * 128, &.{ 4, 8, 128 }, 1, 0, .float32);
    defer _ = mlx.mlx_array_free(x4b_f32);
    const x2b_f32 = try floatArray(2 * 8 * 128, &.{ 2, 8, 128 }, 1, 0, .float32);
    defer _ = mlx.mlx_array_free(x2b_f32);
    const x_g_f32 = try floatArray(2 * 1 * 128, &.{ 2, 1, 128 }, 1, 0, .float32);
    defer _ = mlx.mlx_array_free(x_g_f32);
    const x_g_multi = try bf16Array(2 * 4 * 128, &.{ 2, 4, 128 }, 1, 0);
    defer _ = mlx.mlx_array_free(x_g_multi);
    const wt = try MxWeight.make(1, 64, 128, 8);
    defer wt.free();
    const wt8b = try MxWeight.make(4, 64, 128, 8);
    defer wt8b.free();
    const wt4 = try MxWeight.make(4, 64, 128, 4);
    defer wt4.free();
    const aw2 = try AffineWeight.make(2, 64, 128, 4, 64, .bfloat16);
    defer aw2.free();
    const aw2_f32 = try AffineWeight.make(2, 64, 128, 4, 64, .float32);
    defer aw2_f32.free();
    const gscale = try floatArray(1, &.{1}, 1, 1, .float32);
    defer _ = mlx.mlx_array_free(gscale);
    const ids32 = hostArray(u32, &.{ 0, 1 }, &.{2}, .uint32);
    defer _ = mlx.mlx_array_free(ids32);
    const ids64 = try castByMlx(ids32, .int64);
    defer _ = mlx.mlx_array_free(ids64);
    var o: A = .{};
    defer if (o.ctx != null) {
        _ = mlx.mlx_array_free(o);
    };
    const opt = mlx.mlx_optional_int.some;
    const before = route.refusals;
    try expectRefused(mlx.mlx_quantized_matmul(&o, x, wt.w, wt.scales, .{}, false, opt(32), opt(8), "mxfp8", s), "quantized_matmul", "not transposed");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x, wt.w, wt.scales, .{}, true, opt(16), opt(4), "nvfp4", s), "quantized_matmul", "nvfp4");
    try expectRefused(mlx.mlx_dequantize(&o, wt4.w, wt4.scales, .{}, opt(16), opt(4), "nvfp4", .{}, .{}, s), "dequantize", "nvfp4");
    try expectRefused(mlx.mlx_dequantize(&o, wt4.w, wt4.scales, .{}, opt(32), opt(4), "mxfp4", gscale, .{}, s), "dequantize", "global_scale");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x, wt.w, wt.scales, .{}, true, opt(-32), opt(8), "mxfp8", s), "quantized_matmul", "group size");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x, wt.w, wt.scales, .{}, true, opt(32), opt(-8), "mxfp8", s), "quantized_matmul", "group size");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x3, wt8b.w, wt8b.scales, .{}, true, opt(32), opt(8), "mxfp8", s), "quantized_matmul", "batch axes");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x4b, wt4.w, wt4.scales, .{}, true, opt(32), opt(4), "mxfp4", s), "quantized_matmul", "mxfp8");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x2b, aw2.w, aw2.scales, aw2.biases, true, opt(64), opt(4), "affine", s), "quantized_matmul", "mxfp8");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x4b_f32, wt4.w, wt4.scales, .{}, true, opt(32), opt(4), "mxfp4", s), "quantized_matmul", "mxfp8");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x2b_f32, aw2_f32.w, aw2_f32.scales, aw2_f32.biases, true, opt(64), opt(4), "affine", s), "quantized_matmul", "mxfp8");
    try expectRefused(mlx.mlx_gather_qmm(&o, x, wt4.w, wt4.scales, .{}, .{}, ids64, true, opt(32), opt(4), "mxfp4", false, s), "gather_qmm", "int32 or uint32");
    try expectRefused(mlx.mlx_gather_qmm(&o, x_g_f32, wt4.w, wt4.scales, .{}, .{}, ids32, true, opt(32), opt(4), "mxfp4", false, s), "gather_qmm", "float32");
    try expectRefused(mlx.mlx_gather_qmm(&o, x_g_multi, wt4.w, wt4.scales, .{}, .{}, ids32, true, opt(32), opt(4), "mxfp4", false, s), "gather_qmm", "multi-row");
    const aw1 = try AffineWeight.make(1, 64, 128, 4, 64, .bfloat16);
    defer aw1.free();
    var v_ref: V = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(v_ref);
    try expectRefused(mlx.mlx_dequantize(&o, aw1.w, aw1.scales, aw1.biases, opt(16), opt(4), "affine", .{}, .{}, s), "dequantize", "group 32, 64 or 128");
    try expectRefused(mlx.mlx_dequantize(&o, aw1.w, aw1.scales, aw1.biases, opt(64), opt(7), "affine", .{}, .{}, s), "dequantize", "group 32, 64 or 128");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x, aw1.w, aw1.scales, aw1.biases, true, opt(16), opt(4), "affine", s), "quantized_matmul", "group 32, 64 or 128");
    try expectRefused(mlx.mlx_quantized_matmul(&o, x, aw1.w, aw1.scales, aw1.biases, true, opt(64), opt(7), "affine", s), "quantized_matmul", "group 32, 64 or 128");
    try expectRefused(mlx.mlx_quantize(&v_ref, x, opt(16), opt(4), "affine", .{}, s), "quantize", "group size");
    try expectRefused(mlx.mlx_quantize(&v_ref, x, opt(64), opt(7), "affine", .{}, s), "quantize", "affine bits");
    try t_std.expectEqual(before + 20, route.refusals);

    // Phase 1 searchSorted: only float32 with right=true is compiled.
    const seq_f32 = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{4});
    defer core.release(seq_f32);
    const val_f32 = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{2.5}), .float32, &.{1});
    defer core.release(val_f32);
    try t_std.expectError(error.TensorUnsupported, sorting.searchSorted(seq_f32, val_f32, false));
    const seq_i32 = try core.fromHost(std.mem.sliceAsBytes(&[_]i32{ 1, 2, 3, 4 }), .int32, &.{4});
    defer core.release(seq_i32);
    const val_i32 = try core.fromHost(std.mem.sliceAsBytes(&[_]i32{2}), .int32, &.{1});
    defer core.release(val_i32);
    try t_std.expectError(error.TensorUnsupported, sorting.searchSorted(seq_i32, val_i32, true));
}

/// A call `got` the engine refused: its latched message names `op` and the reason `why`, and the refusal is counted.
fn expectRefused(got: c_int, op: []const u8, why: []const u8) !void {
    var buf: [512]u8 = undefined;
    try t_std.expect(got != 0);
    const said = mlx.takeError(&buf).?;
    errdefer std.debug.print("refusal said: {s}\n", .{said});
    try t_std.expect(std.mem.indexOf(u8, said, op) != null);
    try t_std.expect(std.mem.indexOf(u8, said, why) != null);
}

test "engine attention gives MLX's bytes and strides at the tower's query chunks: aligned and not, a tail of 8 rows or fewer" {
    try mlx.requireGpu();
    const Build = struct {
        const heads = 16;
        const dim = 64;
        /// The tower's own chain: rotated (copied) queries and keys, a viewed value, a chunk of the queries.
        fn chunk(comptime lo: usize, comptime hi: usize) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    const n: c_int = mlx.getShape(in[0])[0];
                    var parts: [3]A = @splat(.{});
                    var made: usize = 0;
                    defer for (parts[0..made]) |p| {
                        _ = mlx.mlx_array_free(p);
                    };
                    inline for (0..3) |j| {
                        var cut: A = .{};
                        defer _ = mlx.mlx_array_free(cut);
                        try mlx.check(mlx.mlx_slice(&cut, in[0], &[_]c_int{ 0, j, 0, 0 }, 4, &[_]c_int{ n, j + 1, heads, dim }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
                        var flat: A = .{};
                        defer _ = mlx.mlx_array_free(flat);
                        try mlx.check(mlx.mlx_reshape(&flat, cut, &[_]c_int{ n, heads, dim }, 3, s));
                        var base = mlx.raw.mlx_array_new();
                        defer _ = mlx.mlx_array_free(base);
                        if (j < 2) {
                            var wide: A = .{};
                            defer _ = mlx.mlx_array_free(wide);
                            try mlx.check(mlx.mlx_astype(&wide, flat, .float32, s));
                            try mlx.check(mlx.mlx_astype(&base, wide, .bfloat16, s));
                        } else {
                            try mlx.check(mlx.mlx_array_set(&base, flat));
                        }
                        var turned: A = .{};
                        defer _ = mlx.mlx_array_free(turned);
                        try mlx.check(mlx.mlx_transpose_axes(&turned, base, &[_]c_int{ 1, 0, 2 }, 3, s));
                        try mlx.check(mlx.mlx_expand_dims(&parts[j], turned, 0, s));
                        made += 1;
                    }
                    var q: A = .{};
                    defer _ = mlx.mlx_array_free(q);
                    try mlx.check(mlx.mlx_slice(&q, parts[0], &[_]c_int{ 0, 0, lo, 0 }, 4, &[_]c_int{ 1, heads, @min(hi, n), dim }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
                    var o: A = .{};
                    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o, q, parts[1], parts[2], 0.125, "", .{}, .{}, false, s));
                    return o;
                }
            }.build;
        }
    };
    // Patch counts: whole chunks and keys of whole 32s; a last chunk of 485 rows; a tail of 8 (two passes on a Max) and of 5.
    inline for (.{ 1536, 1509, 1544, 1541 }) |n| {
        const qkv = try bf16Array(n * 3 * 16 * 64, &.{ n, 3, 16, 64 }, 4, -2);
        defer _ = mlx.mlx_array_free(qkv);
        inline for (0..4) |c| {
            if (c * 512 < n) try expectSameLayout(Build.chunk(c * 512, (c + 1) * 512), &.{qkv});
        }
    }
    // Keys under 1024: the single-pass vector kernel.
    const short = try bf16Array(520 * 3 * 16 * 64, &.{ 520, 3, 16, 64 }, 4, -2);
    defer _ = mlx.mlx_array_free(short);
    try expectSameLayout(Build.chunk(512, 1024), &.{short});
}

test "engine any over axes and argpartition give MLX's bytes: one axis or both, kept or not; kth along the last axis" {
    const Build = struct {
        fn any(comptime axes: []const c_int, comptime keep: bool) fn (S, []const A) anyerror!A {
            return struct {
                fn f(s: S, in: []const A) !A {
                    var o: A = .{};
                    try mlx.check(mlx.mlx_any_axes(&o, in[0], axes.ptr, axes.len, keep, s));
                    return o;
                }
            }.f;
        }
        fn part(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_argpartition_axis(&o, in[0], 4, -1, s));
            return o;
        }
    };
    var bs: [35]bool = undefined;
    for (&bs, 0..) |*v, i| v.* = (i * 7919) % 11 == 0;
    const b = hostArray(bool, &bs, &.{ 5, 7 }, .bool_);
    defer _ = mlx.mlx_array_free(b);
    try expectSame(Build.any(&.{0}, false), &.{b});
    try expectSame(Build.any(&.{1}, true), &.{b});
    try expectSame(Build.any(&.{ 0, 1 }, false), &.{b});
    const xs = ramp(f32, 30, 8, -4);
    const x = hostArray(f32, &xs, &.{ 3, 10 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    try expectSame(Build.part, &.{x});
}

test "engine logical and and or give MLX's bytes on bool operands, broadcast, and on float operands MLX casts to bool" {
    const Build = struct {
        fn of(comptime f: anytype) fn (S, []const A) anyerror!A {
            return struct {
                fn g(s: S, in: []const A) !A {
                    var o: A = .{};
                    try mlx.check(f(&o, in[0], in[1], s));
                    return o;
                }
            }.g;
        }
    };
    var xs: [24]bool = undefined;
    for (&xs, 0..) |*v, i| v.* = i % 3 == 0;
    var ys: [8]bool = undefined;
    for (&ys, 0..) |*v, i| v.* = i % 2 == 1;
    const x = hostArray(bool, &xs, &.{ 3, 8 }, .bool_);
    defer _ = mlx.mlx_array_free(x);
    const y = hostArray(bool, &ys, &.{8}, .bool_);
    defer _ = mlx.mlx_array_free(y);
    try expectSame(Build.of(mlx.mlx_logical_and), &.{ x, y });
    try expectSame(Build.of(mlx.mlx_logical_or), &.{ x, y });
    const fs = ramp(f32, 8, 2, -1);
    const f = hostArray(f32, &fs, &.{8}, .float32);
    defer _ = mlx.mlx_array_free(f);
    try expectSame(Build.of(mlx.mlx_logical_or), &.{ x, f });
    try expectSame(Build.of(mlx.mlx_logical_and), &.{ f, f });
}

test "engine remainder and a take without an axis give MLX's bytes: signed and float operands, a scalar divisor, an image splice's gather" {
    try mlx.requireGpu();
    const Build = struct {
        fn binary(comptime f: anytype) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var o: A = .{};
                    try mlx.check(f(&o, in[0], in[1], s));
                    return o;
                }
            }.build;
        }
        fn takeFlat(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_take(&o, in[0], in[1], s));
            return o;
        }
    };
    const xi = ramp(i32, 257, 4000, -2000);
    const yi = ramp(i32, 257, 37, 1);
    const xa = hostArray(i32, &xi, &.{257}, .int32);
    defer _ = mlx.mlx_array_free(xa);
    const ya = hostArray(i32, &yi, &.{257}, .int32);
    defer _ = mlx.mlx_array_free(ya);
    var neg_y: [257]i32 = undefined;
    for (&neg_y, yi) |*o, v| o.* = -v;
    const yn = hostArray(i32, &neg_y, &.{257}, .int32);
    defer _ = mlx.mlx_array_free(yn);
    try expectSame(Build.binary(mlx.mlx_remainder), &.{ xa, ya });
    try expectSame(Build.binary(mlx.mlx_remainder), &.{ xa, yn });
    const divisor = mlx.mlx_array_new_int(60);
    defer _ = mlx.mlx_array_free(divisor);
    try expectSame(Build.binary(mlx.mlx_remainder), &.{ xa, divisor });
    const xu = ramp(u32, 257, 4000, 0);
    const xua = hostArray(u32, &xu, &.{257}, .uint32);
    defer _ = mlx.mlx_array_free(xua);
    const yu = ramp(u32, 257, 37, 1);
    const yua = hostArray(u32, &yu, &.{257}, .uint32);
    defer _ = mlx.mlx_array_free(yua);
    try expectSame(Build.binary(mlx.mlx_remainder), &.{ xua, yua });
    const xf = ramp(f32, 257, 40, -20);
    const xfa = hostArray(f32, &xf, &.{257}, .float32);
    defer _ = mlx.mlx_array_free(xfa);
    const yf = ramp(f32, 257, 6, -3);
    const yfa = hostArray(f32, &yf, &.{257}, .float32);
    defer _ = mlx.mlx_array_free(yfa);
    try expectSame(Build.binary(mlx.mlx_remainder), &.{ xfa, yfa });
    // The splice's gather: a flat source read at indices taken modulo its size.
    const src = ramp(f32, 60, 8, -4);
    const sa = hostArray(f32, &src, &.{ 3, 4, 5 }, .float32);
    defer _ = mlx.mlx_array_free(sa);
    const idx = [_]i32{ 0, 59, 7, 7, 31, 12, 58, 1, 44 };
    const ia = hostArray(i32, &idx, &.{ 3, 3 }, .int32);
    defer _ = mlx.mlx_array_free(ia);
    try expectSame(Build.takeFlat, &.{ sa, ia });
}

test "engine abs, logaddexp and floor divide give MLX's bytes: signed zeros and infinities, the router's softplus, unsigned quotients" {
    try mlx.requireGpu();
    const Build = struct {
        fn binary(comptime f: anytype) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var o: A = .{};
                    try mlx.check(f(&o, in[0], in[1], s));
                    return o;
                }
            }.build;
        }
        fn softplus(s: S, in: []const A) !A {
            const zero = mlx.mlx_array_new_float(0);
            defer _ = mlx.mlx_array_free(zero);
            var o: A = .{};
            try mlx.check(mlx.mlx_logaddexp(&o, in[0], zero, s));
            return o;
        }
    };
    var values = ramp(f32, 64, 60, -30);
    values[0] = 0;
    values[1] = -0.0;
    values[2] = std.math.inf(f32);
    values[3] = -std.math.inf(f32);
    values[4] = 1e-30;
    values[5] = -1e-9;
    values[6] = 100;
    var others = ramp(f32, 64, 40, -20);
    others[2] = -std.math.inf(f32);
    others[3] = -std.math.inf(f32);
    others[7] = std.math.inf(f32);
    const x = hostArray(f32, &values, &.{ 8, 8 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    const y = hostArray(f32, &others, &.{ 8, 8 }, .float32);
    defer _ = mlx.mlx_array_free(y);
    const x16 = try castByMlx(x, .bfloat16);
    defer _ = mlx.mlx_array_free(x16);
    try expectSame(build1(mlx.mlx_abs), &.{x});
    try expectSame(build1(mlx.mlx_abs), &.{x16});
    try expectSame(Build.binary(mlx.mlx_logaddexp), &.{ x, y });
    try expectSame(Build.softplus, &.{x});
    const wide_values = ramp(f32, 300 * 301, 80, -40);
    const wide = hostArray(f32, &wide_values, &.{ 300, 301 }, .float32);
    defer _ = mlx.mlx_array_free(wide);
    try expectSame(Build.softplus, &.{wide});
    var numer: [48]u32 = undefined;
    for (&numer, 0..) |*v, i| v.* = @intCast(i * 7919 % 1000);
    var denom: [48]u32 = undefined;
    for (&denom, 0..) |*v, i| v.* = @intCast(1 + i % 6);
    const n = hostArray(u32, &numer, &.{ 6, 8 }, .uint32);
    defer _ = mlx.mlx_array_free(n);
    const d = hostArray(u32, &denom, &.{ 6, 8 }, .uint32);
    defer _ = mlx.mlx_array_free(d);
    try expectSame(Build.binary(mlx.mlx_floor_divide), &.{ n, d });
    try expectSame(Build.binary(mlx.mlx_floor_divide), &.{ x, y });
    // Signed: every sign pair, exact and inexact quotients, and a scalar divisor broadcast (QSA's block of a token).
    var signed_n: [48]i32 = undefined;
    for (&signed_n, 0..) |*v, i| v.* = @as(i32, @intCast(i * 7919 % 1000)) - 500;
    var signed_d: [48]i32 = undefined;
    for (&signed_d, 0..) |*v, i| v.* = (if (i % 2 == 0) @as(i32, 1) else -1) * @as(i32, @intCast(1 + i % 7));
    const sn = hostArray(i32, &signed_n, &.{ 6, 8 }, .int32);
    defer _ = mlx.mlx_array_free(sn);
    const sd = hostArray(i32, &signed_d, &.{ 6, 8 }, .int32);
    defer _ = mlx.mlx_array_free(sd);
    try expectSame(Build.binary(mlx.mlx_floor_divide), &.{ sn, sd });
    const ratio = mlx.mlx_array_new_int(4);
    defer _ = mlx.mlx_array_free(ratio);
    try expectSame(Build.binary(mlx.mlx_floor_divide), &.{ sn, ratio });
}

test "engine copy shares its input, a view included, and gives MLX's bytes" {
    try mlx.requireGpu();
    const Build = struct {
        fn viewCopy(s: S, in: []const A) !A {
            var t: A = .{};
            defer _ = mlx.mlx_array_free(t);
            try mlx.check(mlx.mlx_transpose_axes(&t, in[0], &[_]c_int{ 1, 0 }, 2, s));
            var o: A = .{};
            try mlx.check(mlx.mlx_copy(&o, t, s));
            return o;
        }
    };
    var values = ramp(f32, 6 * 7, 4, -2);
    const x = hostArray(f32, &values, &.{ 6, 7 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    const x16 = try castByMlx(x, .bfloat16);
    defer _ = mlx.mlx_array_free(x16);
    try expectSame(build1(mlx.mlx_copy), &.{x});
    try expectSame(build1(mlx.mlx_copy), &.{x16});
    try expectSame(Build.viewCopy, &.{x});
}

test "the penalties on the engine's stream give MLX's bytes: one row, verify rows" {
    try mlx.requireGpu();
    const seen_penalty = @import("../seen_penalty.zig");
    const vocab = 300;
    const rows = 5;
    const Chain = struct {
        fn one(comptime pen: seen_penalty.Penalties) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var o: A = .{};
                    try seen_penalty.apply(&o, in[0], in[1], pen, s);
                    return o;
                }
            }.build;
        }
        fn block(comptime pen: seen_penalty.Penalties) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var o: A = .{};
                    try seen_penalty.shiftRows(&o, in[0], in[2], in[1], pen, s);
                    return o;
                }
            }.build;
        }
    };
    var values = ramp(f32, rows * vocab, 12, -6);
    const logits = hostArray(f32, &values, &.{ 1, rows, vocab }, .float32);
    defer _ = mlx.mlx_array_free(logits);
    const row = hostArray(f32, values[0..vocab], &.{ 1, vocab }, .float32);
    defer _ = mlx.mlx_array_free(row);
    var counts_host: [vocab]i32 = @splat(0);
    for ([_]usize{ 3, 40, 41, 250 }, 0..) |id, i| counts_host[id] = @intCast(i + 1);
    const counts = hostArray(i32, &counts_host, &.{vocab}, .int32);
    defer _ = mlx.mlx_array_free(counts);
    const ids_host = [rows]i32{ 40, 7, 3, 7, 250 };
    const ids = hostArray(i32, &ids_host, &.{ 1, rows }, .int32);
    defer _ = mlx.mlx_array_free(ids);

    try expectSame(Chain.one(.{ .repeat = 1.3 }), &.{ row, counts });
    try expectSame(Chain.one(.{ .repeat = 1.3, .presence = 0.5, .frequency = 0.25 }), &.{ row, counts });
    try expectSame(Chain.one(.{ .presence = 0.5, .frequency = 0.25 }), &.{ row, counts });
    try expectSame(Chain.block(.{ .repeat = 1.3 }), &.{ logits, counts, ids });
    try expectSame(Chain.block(.{ .repeat = 1.3, .presence = 0.5, .frequency = 0.25 }), &.{ logits, counts, ids });
}

/// Batches multiple `expectSame` / `expectNamed` checks into two bulk `mlx_eval` calls (one MLX, one Cooler)
/// while keeping identical isOurs, dtype, shape, and byte-exact assertions.
const SameBatch = struct {
    const Entry = struct {
        label: [128]u8 = undefined,
        label_len: usize = 0,
        mlx_out: A = .{},
        eng_out: A = .{},
    };

    entries: std.ArrayList(Entry) = .empty,
    gpu: S = .{},
    was_route: bool = false,

    fn init() !SameBatch {
        try mlx.requireGpu();
        const was = route.enabled;
        route.enabled = true;
        return .{ .gpu = mlx.gpuStream(), .was_route = was };
    }

    fn deinit(self: *SameBatch, alloc: std.mem.Allocator) void {
        for (self.entries.items) |e| {
            if (e.mlx_out.ctx != null) _ = mlx.mlx_array_free(e.mlx_out);
            if (e.eng_out.ctx != null) _ = mlx.mlx_array_free(e.eng_out);
        }
        self.entries.deinit(alloc);
        if (self.gpu.ctx != null) _ = mlx.mlx_stream_free(self.gpu);
        route.enabled = self.was_route;
    }

    fn add(self: *SameBatch, alloc: std.mem.Allocator, label: []const u8, comptime build: anytype, inputs: []const A) !void {
        var e: Entry = .{};
        const n = @min(label.len, e.label.len);
        @memcpy(e.label[0..n], label[0..n]);
        e.label_len = n;
        errdefer {
            if (e.mlx_out.ctx != null) _ = mlx.mlx_array_free(e.mlx_out);
            if (e.eng_out.ctx != null) _ = mlx.mlx_array_free(e.eng_out);
        }
        const m_built = try build(self.gpu, inputs);
        defer _ = mlx.mlx_array_free(m_built);
        try mlx.check(mlx.mlx_contiguous(&e.mlx_out, m_built, false, self.gpu));
        const e_built = try build(core.stream(), inputs);
        defer _ = mlx.mlx_array_free(e_built);
        try mlx.check(mlx.mlx_contiguous(&e.eng_out, e_built, false, core.stream()));
        try self.entries.append(alloc, e);
    }

    fn flush(self: *SameBatch, record_named: bool) !void {
        return self.flushWith(record_named, false);
    }

    fn flushCloseNax(self: *SameBatch, record_named: bool) !void {
        return self.flushWith(record_named, true);
    }

    fn flushWith(self: *SameBatch, record_named: bool, close_nax: bool) !void {
        if (self.entries.items.len == 0) return;
        defer {
            for (self.entries.items) |*e| {
                if (e.mlx_out.ctx != null) _ = mlx.mlx_array_free(e.mlx_out);
                if (e.eng_out.ctx != null) _ = mlx.mlx_array_free(e.eng_out);
                e.mlx_out = .{};
                e.eng_out = .{};
            }
            self.entries.clearRetainingCapacity();
        }
        const m_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(m_vec);
        const e_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(e_vec);
        for (self.entries.items) |e| {
            try mlx.check(mlx.mlx_vector_array_append_value(m_vec, e.mlx_out));
            try mlx.check(mlx.mlx_vector_array_append_value(e_vec, e.eng_out));
        }
        try mlx.check(mlx.mlx_eval(m_vec));
        try mlx.check(mlx.mlx_eval(e_vec));
        for (self.entries.items) |e| {
            const check: ?anyerror = blk: {
                t_std.expect(!core.isOurs(e.mlx_out)) catch |err| break :blk err;
                t_std.expect(core.isOurs(e.eng_out)) catch |err| break :blk err;
                if (close_nax) {
                    expectArraysEqualOrCloseNax(e.mlx_out, e.eng_out) catch |err| break :blk err;
                } else {
                    t_std.expectEqual(mlx.mlx_array_dtype(e.mlx_out), mlx.mlx_array_dtype(e.eng_out)) catch |err| break :blk err;
                    t_std.expectEqualSlices(c_int, mlx.getShape(e.mlx_out), mlx.getShape(e.eng_out)) catch |err| break :blk err;
                    const nb = mlx.mlx_array_size(e.mlx_out) * mlx.mlx_array_itemsize(e.mlx_out);
                    if (nb > 0) {
                        t_std.expectEqualSlices(u8, mlx.mlx_array_data_uint8(e.mlx_out).?[0..nb], mlx.mlx_array_data_uint8(e.eng_out).?[0..nb]) catch |err| break :blk err;
                    }
                }
                break :blk null;
            };
            if (check) |err| {
                if (!record_named) return err;
                var said: [256]u8 = undefined;
                std.debug.print("{s}: {s} {s}\n", .{ e.label[0..e.label_len], @errorName(err), mlx.takeError(&said) orelse "" });
                named_failures += 1;
            }
        }
    }
};

fn expectNamedOrCloseNax(name: []const u8, comptime build: anytype, inputs: []const A) !void {
    expectSameOrCloseNax(build, inputs) catch |e| {
        if (e == error.SkipZigTest) return e;
        var said: [256]u8 = undefined;
        std.debug.print("{s}: {s} {s}\n", .{ name, @errorName(e), mlx.takeError(&said) orelse "" });
        named_failures += 1;
    };
}

/// `expectSame` for a table of cases: a failing one is named on stderr and counted, so one run shows them all.
var named_failures: usize = 0;
fn expectNamed(name: []const u8, comptime build: anytype, inputs: []const A) !void {
    expectSame(build, inputs) catch |e| {
        if (e == error.SkipZigTest) return e;
        var said: [256]u8 = undefined;
        std.debug.print("{s}: {s} {s}\n", .{ name, @errorName(e), mlx.takeError(&said) orelse "" });
        named_failures += 1;
    };
}

/// Every special float32 (zeros, infinities, NaNs, denormals, the ends of the range, values at the edges of exp and of
/// the integer casts), then values over every exponent and both signs.
fn edgeF32(comptime n: usize, seed: u32) [n]f32 {
    const specials = [_]u32{ 0x00000000, 0x80000000, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000, 0x7f800001, 0x00000001, 0x80000001, 0x007fffff, 0x00800000, 0x7f7fffff, 0xff7fffff, 0x3f800000, 0xbf800000, 0x42b17218, 0x42b20000, 0xc2ce0000, 0xc2d00000, 0x33800000, 0x3effffff, 0x3f000000, 0x4b000000, 0x4b000001, 0xcb000001, 0x4effffff, 0x4f000000, 0xcf000000, 0xcf000001, 0x4f800000, 0x5f000000 };
    var out: [n]f32 = undefined;
    var state: u32 = seed;
    for (&out, 0..) |*v, i| {
        if (i < specials.len) {
            v.* = @bitCast(specials[i]);
            continue;
        }
        state = state *% 1664525 +% 1013904223;
        // Exponents across the whole range, either sign.
        const e: u32 = (state >> 9) % 254 + 1;
        state = state *% 1664525 +% 1013904223;
        v.* = @bitCast((state & 0x807fffff) | (e << 23));
    }
    return out;
}

test "engine elementwise ops, casts, reductions, sorts and scans give MLX's bytes over the special floats and every exponent" {
    try mlx.requireGpu();
    named_failures = 0;
    const N = 4099;
    const xa = edgeF32(N, 0x51);
    const ya = edgeF32(N, 0x77);
    const x = hostArray(f32, &xa, &.{N}, .float32);
    defer _ = mlx.mlx_array_free(x);
    const y = hostArray(f32, &ya, &.{N}, .float32);
    defer _ = mlx.mlx_array_free(y);
    const x16 = try castByMlx(x, .bfloat16);
    defer _ = mlx.mlx_array_free(x16);
    const xh = try castByMlx(x, .float16);
    defer _ = mlx.mlx_array_free(xh);
    const B = struct {
        fn b2(comptime f: anytype) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var o: A = .{};
                    try mlx.check(f(&o, in[0], in[1], s));
                    return o;
                }
            }.build;
        }
        fn cast(comptime d: mlx.mlx_dtype) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var o: A = .{};
                    try mlx.check(mlx.mlx_astype(&o, in[0], d, s));
                    return o;
                }
            }.build;
        }
        fn red(comptime f: anytype, comptime axis: c_int) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var r: A = .{};
                    defer _ = mlx.mlx_array_free(r);
                    try mlx.check(mlx.mlx_reshape(&r, in[0], &[_]c_int{ 1, 4099 }, 2, s));
                    var o: A = .{};
                    try mlx.check(f(&o, r, axis, false, s));
                    return o;
                }
            }.build;
        }
        fn softmax(s: S, in: []const A) !A {
            var r: A = .{};
            defer _ = mlx.mlx_array_free(r);
            try mlx.check(mlx.mlx_reshape(&r, in[0], &[_]c_int{ 1, 4099 }, 2, s));
            var o: A = .{};
            try mlx.check(mlx.mlx_softmax_axis(&o, r, -1, true, s));
            return o;
        }
        fn where(s: S, in: []const A) !A {
            var c: A = .{};
            defer _ = mlx.mlx_array_free(c);
            try mlx.check(mlx.mlx_less(&c, in[0], in[1], s));
            var o: A = .{};
            try mlx.check(mlx.mlx_where(&o, c, in[0], in[1], s));
            return o;
        }
        fn sortv(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_sort_axis(&o, in[0], -1, s));
            return o;
        }
        fn argsortv(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_argsort_axis(&o, in[0], -1, s));
            return o;
        }
        fn cumsum(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_cumsum(&o, in[0], -1, false, true, s));
            return o;
        }
    };
    inline for (.{ .{ "exp", mlx.mlx_exp }, .{ "log", mlx.mlx_log }, .{ "abs", mlx.mlx_abs }, .{ "sigmoid", mlx.mlx_sigmoid }, .{ "sqrt", mlx.mlx_sqrt }, .{ "rsqrt", mlx.mlx_rsqrt }, .{ "square", mlx.mlx_square }, .{ "floor", mlx.mlx_floor }, .{ "negative", mlx.mlx_negative }, .{ "erf", mlx.mlx_erf }, .{ "cos", mlx.mlx_cos }, .{ "sin", mlx.mlx_sin }, .{ "sign", mlx.mlx_sign }, .{ "log1p", mlx.mlx_log1p }, .{ "tanh", mlx.mlx_tanh } }) |p| {
        try expectNamed("f32 " ++ p[0], build1(p[1]), &.{x});
        try expectNamed("bf16 " ++ p[0], build1(p[1]), &.{x16});
        try expectNamed("f16 " ++ p[0], build1(p[1]), &.{xh});
    }
    inline for (.{ .{ "power", mlx.mlx_power }, .{ "add", mlx.mlx_add }, .{ "subtract", mlx.mlx_subtract }, .{ "multiply", mlx.mlx_multiply }, .{ "divide", mlx.mlx_divide }, .{ "maximum", mlx.mlx_maximum }, .{ "minimum", mlx.mlx_minimum }, .{ "less", mlx.mlx_less }, .{ "less_equal", mlx.mlx_less_equal }, .{ "greater", mlx.mlx_greater }, .{ "greater_equal", mlx.mlx_greater_equal }, .{ "equal", mlx.mlx_equal }, .{ "logaddexp", mlx.mlx_logaddexp }, .{ "floor_divide", mlx.mlx_floor_divide } }) |p| {
        try expectNamed("f32 " ++ p[0], B.b2(p[1]), &.{ x, y });
    }
    try expectNamed("where", B.where, &.{ x, y });
    inline for (.{ .{ "bf16", mlx.mlx_dtype.bfloat16 }, .{ "f16", mlx.mlx_dtype.float16 }, .{ "i32", mlx.mlx_dtype.int32 }, .{ "u32", mlx.mlx_dtype.uint32 }, .{ "bool", mlx.mlx_dtype.bool_ }, .{ "u8", mlx.mlx_dtype.uint8 }, .{ "i64", mlx.mlx_dtype.int64 } }) |p| {
        try expectNamed("cast f32->" ++ p[0], B.cast(p[1]), &.{x});
    }
    try expectNamed("cast bf16->f32", B.cast(.float32), &.{x16});
    try expectNamed("cast f16->f32", B.cast(.float32), &.{xh});
    try expectNamed("cast bf16->f16", B.cast(.float16), &.{x16});
    try expectNamed("sum", B.red(mlx.mlx_sum_axis, -1), &.{x});
    try expectNamed("max", B.red(mlx.mlx_max_axis, -1), &.{x});
    try expectNamed("argmax", B.red(mlx.mlx_argmax_axis, -1), &.{x});
    try expectNamed("mean", B.red(mlx.mlx_mean_axis, -1), &.{x});
    try expectNamed("softmax", B.softmax, &.{x});
    try expectNamed("sort", B.sortv, &.{x});
    try expectNamed("argsort", B.argsortv, &.{x});
    try expectNamed("cumsum", B.cumsum, &.{x});
    // Finite values only, where the ops are well defined.
    var fa: [N]f32 = undefined;
    for (&fa, xa) |*o, v| o.* = if (std.math.isFinite(v)) std.math.clamp(v, -80, 80) else 1.5;
    const xf = hostArray(f32, &fa, &.{N}, .float32);
    defer _ = mlx.mlx_array_free(xf);
    try expectNamed("finite sum", B.red(mlx.mlx_sum_axis, -1), &.{xf});
    try expectNamed("finite softmax", B.softmax, &.{xf});
    try expectNamed("finite argmax", B.red(mlx.mlx_argmax_axis, -1), &.{xf});
    try expectNamed("finite sort", B.sortv, &.{xf});
    try expectNamed("finite argsort", B.argsortv, &.{xf});
    try expectNamed("finite cumsum", B.cumsum, &.{xf});
    try t_std.expectEqual(@as(usize, 0), named_failures);
}

test "engine binary ops, a concatenate and a where of two dtypes take MLX's promoted dtype and its bytes" {
    try mlx.requireGpu();
    named_failures = 0;
    const vals = ramp(f32, 257, 12, -6);
    const x = hostArray(f32, &vals, &.{257}, .float32);
    defer _ = mlx.mlx_array_free(x);
    const ys = ramp(f32, 257, 10, -3);
    const y = hostArray(f32, &ys, &.{257}, .float32);
    defer _ = mlx.mlx_array_free(y);
    const dtypes = [_]mlx.mlx_dtype{ .bool_, .uint8, .uint16, .uint32, .int8, .int16, .int32, .int64, .float16, .bfloat16, .float32 };
    var xs: [dtypes.len]A = undefined;
    var yv: [dtypes.len]A = undefined;
    for (dtypes, 0..) |d, i| {
        xs[i] = try castByMlx(x, d);
        yv[i] = try castByMlx(y, d);
    }
    defer for (xs ++ yv) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const B = struct {
        fn b2(comptime f: anytype) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var o: A = .{};
                    try mlx.check(f(&o, in[0], in[1], s));
                    return o;
                }
            }.build;
        }
        fn wh(s: S, in: []const A) anyerror!A {
            var cond: A = .{};
            defer _ = mlx.mlx_array_free(cond);
            try mlx.check(mlx.mlx_greater(&cond, in[0], in[1], s));
            var o: A = .{};
            try mlx.check(mlx.mlx_where(&o, cond, in[0], in[1], s));
            return o;
        }
        fn whValue(s: S, in: []const A) anyerror!A {
            var o: A = .{};
            try mlx.check(mlx.mlx_where(&o, in[0], in[0], in[1], s));
            return o;
        }
        fn cat(s: S, in: []const A) anyerror!A {
            const v = mlx.mlx_vector_array_new_data(in.ptr, in.len);
            defer _ = mlx.mlx_vector_array_free(v);
            var o: A = .{};
            try mlx.check(mlx.mlx_concatenate_axis(&o, v, 0, s));
            return o;
        }
    };
    const full_pairs = [_][2]usize{
        .{ 0, 1 },  .{ 0, 5 },  .{ 0, 9 },  .{ 1, 4 },
        .{ 2, 4 },  .{ 3, 6 },  .{ 3, 8 },  .{ 4, 7 },
        .{ 5, 2 },  .{ 6, 9 },  .{ 7, 10 }, .{ 8, 9 },
        .{ 8, 10 }, .{ 9, 10 }, .{ 10, 0 }, .{ 9, 1 },
    };
    for (dtypes, 0..) |da, i| for (dtypes, 0..) |db, j| {
        if (i == j) continue;
        var name: [64]u8 = undefined;
        const is_full = for (full_pairs) |fp| {
            if (fp[0] == i and fp[1] == j) break true;
        } else false;
        if (is_full) {
            try expectNamed(std.fmt.bufPrint(&name, "{s} concatenate {s}", .{ @tagName(da), @tagName(db) }) catch "pair", B.cat, &.{ xs[i], yv[j] });
            try expectNamed(std.fmt.bufPrint(&name, "{s} where {s}", .{ @tagName(da), @tagName(db) }) catch "pair", B.wh, &.{ xs[i], yv[j] });
            try expectNamed(std.fmt.bufPrint(&name, "where by {s} value {s}", .{ @tagName(da), @tagName(db) }) catch "pair", B.whValue, &.{ xs[i], yv[j] });
            inline for (.{ .{ "add", mlx.mlx_add }, .{ "subtract", mlx.mlx_subtract }, .{ "multiply", mlx.mlx_multiply }, .{ "divide", mlx.mlx_divide }, .{ "maximum", mlx.mlx_maximum }, .{ "minimum", mlx.mlx_minimum }, .{ "less", mlx.mlx_less }, .{ "less_equal", mlx.mlx_less_equal }, .{ "greater", mlx.mlx_greater }, .{ "greater_equal", mlx.mlx_greater_equal }, .{ "equal", mlx.mlx_equal }, .{ "logaddexp", mlx.mlx_logaddexp }, .{ "floor_divide", mlx.mlx_floor_divide }, .{ "logical_and", mlx.mlx_logical_and }, .{ "logical_or", mlx.mlx_logical_or } }) |p| {
                // An integer division by zero has no defined value: those pairs are not compared.
                const ints = ops.promoteTypes(da, db) != .float32 and ops.promoteTypes(da, db) != .float16 and ops.promoteTypes(da, db) != .bfloat16;
                const divides = comptime std.mem.eql(u8, p[0], "floor_divide");
                if (!(divides and ints)) try expectNamed(std.fmt.bufPrint(&name, "{s} {s} {s}", .{ @tagName(da), p[0], @tagName(db) }) catch "pair", B.b2(p[1]), &.{ xs[i], yv[j] });
            }
        } else switch ((i + j) % 3) {
            0 => try expectNamed(std.fmt.bufPrint(&name, "{s} concatenate {s}", .{ @tagName(da), @tagName(db) }) catch "pair", B.cat, &.{ xs[i], yv[j] }),
            1 => try expectNamed(std.fmt.bufPrint(&name, "{s} where {s}", .{ @tagName(da), @tagName(db) }) catch "pair", B.wh, &.{ xs[i], yv[j] }),
            else => try expectNamed(std.fmt.bufPrint(&name, "{s} add {s}", .{ @tagName(da), @tagName(db) }) catch "pair", B.b2(mlx.mlx_add), &.{ xs[i], yv[j] }),
        }
    };
    try t_std.expectEqual(@as(usize, 0), named_failures);
}

test "engine take_along and put_along read indices of every integer dtype, as MLX does" {
    try mlx.requireGpu();
    named_failures = 0;
    const vals = ramp(f32, 4 * 13, 4, -2);
    const table = hostArray(f32, &vals, &.{ 4, 13 }, .float32);
    defer _ = mlx.mlx_array_free(table);
    const picks = [_]i32{ 0, 12, 3, 7, 5, 1, 9, 2 };
    const idx = hostArray(i32, &picks, &.{ 4, 2 }, .int32);
    defer _ = mlx.mlx_array_free(idx);
    const upd_vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const upd = hostArray(f32, &upd_vals, &.{ 4, 2 }, .float32);
    defer _ = mlx.mlx_array_free(upd);
    const B = struct {
        fn takeAlong(s: S, in: []const A) anyerror!A {
            var o: A = .{};
            try mlx.check(mlx.mlx_take_along_axis(&o, in[0], in[1], -1, s));
            return o;
        }
        fn putAlong(s: S, in: []const A) anyerror!A {
            var o: A = .{};
            try mlx.check(mlx.mlx_put_along_axis(&o, in[0], in[1], in[2], -1, s));
            return o;
        }
    };
    for ([_]mlx.mlx_dtype{ .uint8, .uint16, .uint32, .uint64, .int8, .int16, .int32, .int64 }) |d| {
        const cast = try castByMlx(idx, d);
        defer _ = mlx.mlx_array_free(cast);
        var name: [48]u8 = undefined;
        try expectNamed(std.fmt.bufPrint(&name, "take_along by {s}", .{@tagName(d)}) catch "take_along", B.takeAlong, &.{ table, cast });
        try expectNamed(std.fmt.bufPrint(&name, "put_along by {s}", .{@tagName(d)}) catch "put_along", B.putAlong, &.{ table, cast, upd });
    }
    try t_std.expectEqual(@as(usize, 0), named_failures);
}

test "engine take reads indices of every integer dtype, as MLX does" {
    try mlx.requireGpu();
    named_failures = 0;
    const vals = ramp(f32, 9 * 13, 4, -2);
    const table = hostArray(f32, &vals, &.{ 9, 13 }, .float32);
    defer _ = mlx.mlx_array_free(table);
    const picks = [_]i32{ 0, 8, 3, 3, 7, 1 };
    const idx = hostArray(i32, &picks, &.{6}, .int32);
    defer _ = mlx.mlx_array_free(idx);
    const B = struct {
        fn take(s: S, in: []const A) anyerror!A {
            var o: A = .{};
            try mlx.check(mlx.mlx_take_axis(&o, in[0], in[1], 0, s));
            return o;
        }
    };
    for ([_]mlx.mlx_dtype{ .uint8, .uint16, .uint32, .uint64, .int8, .int16, .int32, .int64 }) |d| {
        const cast = try castByMlx(idx, d);
        defer _ = mlx.mlx_array_free(cast);
        var name: [48]u8 = undefined;
        try expectNamed(std.fmt.bufPrint(&name, "take by {s}", .{@tagName(d)}) catch "take", B.take, &.{ table, cast });
    }
    try t_std.expectEqual(@as(usize, 0), named_failures);
}

test "engine ops give MLX's bytes over a turned view, a strided slice, a slice of a slice, a broadcast and an empty view" {
    try mlx.requireGpu();
    const vals = ramp(f32, 6 * 7 * 37, 8, -4);
    const x = hostArray(f32, &vals, &.{ 6, 7, 37 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    var idx_h: [6 * 7 * 5]i32 = undefined;
    for (&idx_h, 0..) |*v, i| v.* = @as(i32, @intCast((i * 7) % 37)) - @as(i32, if (i % 3 == 0) 37 else 0);
    const idx = hostArray(i32, &idx_h, &.{ 6, 7, 5 }, .int32);
    defer _ = mlx.mlx_array_free(idx);
    const B = struct {
        fn tr(s: S, a: A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_transpose_axes(&o, a, &[_]c_int{ 2, 0, 1 }, 3, s));
            return o;
        }
        fn sl(s: S, a: A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_slice(&o, a, &[_]c_int{ 1, 0, 3 }, 3, &[_]c_int{ 6, 7, 36 }, 3, &[_]c_int{ 2, 3, 2 }, 3, s));
            return o;
        }
        fn slsl(s: S, a: A) !A {
            const first = try sl(s, a);
            defer _ = mlx.mlx_array_free(first);
            var o: A = .{};
            try mlx.check(mlx.mlx_slice(&o, first, &[_]c_int{ 1, 1, 1 }, 3, &[_]c_int{ 3, 3, 16 }, 3, &[_]c_int{ 1, 1, 3 }, 3, s));
            return o;
        }
        fn bc(s: S, a: A) !A {
            var row: A = .{};
            defer _ = mlx.mlx_array_free(row);
            try mlx.check(mlx.mlx_slice(&row, a, &[_]c_int{ 0, 2, 0 }, 3, &[_]c_int{ 1, 3, 37 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            var o: A = .{};
            try mlx.check(mlx.mlx_broadcast_to(&o, row, &[_]c_int{ 4, 3, 37 }, 3, s));
            return o;
        }
        fn empty(s: S, a: A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_slice(&o, a, &[_]c_int{ 0, 3, 0 }, 3, &[_]c_int{ 6, 3, 37 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            return o;
        }
        fn view(comptime v: anytype, comptime f: anytype) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    const t = try v(s, in[0]);
                    defer _ = mlx.mlx_array_free(t);
                    return f(s, t, in);
                }
            }.build;
        }
        fn sum(s: S, t: A, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_sum_axis(&o, t, -1, false, s));
            return o;
        }
        fn sum0(s: S, t: A, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_sum_axis(&o, t, 0, true, s));
            return o;
        }
        fn maxm(s: S, t: A, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_max_axis(&o, t, 1, false, s));
            return o;
        }
        fn amax(s: S, t: A, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_argmax_axis(&o, t, -1, false, s));
            return o;
        }
        fn amax0(s: S, t: A, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_argmax_axis(&o, t, 0, false, s));
            return o;
        }
        fn smax(s: S, t: A, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_softmax_axis(&o, t, -1, true, s));
            return o;
        }
        fn smax1(s: S, t: A, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_softmax_axis(&o, t, 1, true, s));
            return o;
        }
        fn sort(s: S, t: A, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_argsort_axis(&o, t, -1, s));
            return o;
        }
        fn sort0(s: S, t: A, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_sort_axis(&o, t, 0, s));
            return o;
        }
        fn cum(s: S, t: A, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_cumsum(&o, t, -1, false, false, s));
            return o;
        }
        fn cum1(s: S, t: A, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_cumsum(&o, t, 1, false, true, s));
            return o;
        }
        fn expf(s: S, t: A, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_exp(&o, t, s));
            return o;
        }
        fn addself(s: S, t: A, in: []const A) !A {
            _ = in;
            var o: A = .{};
            try mlx.check(mlx.mlx_add(&o, t, t, s));
            return o;
        }
        fn reshape(s: S, t: A, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_reshape(&o, t, &[_]c_int{-1}, 1, s));
            return o;
        }
        fn copy(s: S, t: A, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_copy(&o, t, s));
            return o;
        }
        fn bf(s: S, t: A, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_astype(&o, t, .bfloat16, s));
            return o;
        }
        fn cat(s: S, t: A, in: []const A) !A {
            const parts = [_]A{ t, t };
            _ = in;
            const v = mlx.mlx_vector_array_new_data(&parts, 2);
            defer _ = mlx.mlx_vector_array_free(v);
            var o: A = .{};
            try mlx.check(mlx.mlx_concatenate_axis(&o, v, -1, s));
            return o;
        }
        fn mean(s: S, t: A, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_mean_axis(&o, t, -1, true, s));
            return o;
        }
        fn pad(s: S, t: A, _: []const A) !A {
            const v = mlx.mlx_array_new_float(-7);
            defer _ = mlx.mlx_array_free(v);
            var o: A = .{};
            try mlx.check(mlx.mlx_pad(&o, t, &[_]c_int{ 0, 2 }, 2, &[_]c_int{ 1, 0 }, 2, &[_]c_int{ 2, 3 }, 2, v, "constant", s));
            return o;
        }
        fn rep(s: S, t: A, _: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_repeat_axis(&o, t, 3, 1, s));
            return o;
        }
        fn rms(s: S, t: A, _: []const A) !A {
            var w: A = .{};
            defer _ = mlx.mlx_array_free(w);
            var row: A = .{};
            defer _ = mlx.mlx_array_free(row);
            const shp = mlx.getShape(t);
            try mlx.check(mlx.mlx_slice(&row, t, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, 1, shp[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_reshape(&w, row, &[_]c_int{shp[2]}, 1, s));
            var o: A = .{};
            try mlx.check(mlx.mlx_fast_rms_norm(&o, t, w, 1e-6, s));
            return o;
        }
        fn mm(s: S, t: A, _: []const A) !A {
            var tt: A = .{};
            defer _ = mlx.mlx_array_free(tt);
            try mlx.check(mlx.mlx_transpose_axes(&tt, t, &[_]c_int{ 0, 2, 1 }, 3, s));
            var o: A = .{};
            try mlx.check(mlx.mlx_matmul(&o, t, tt, s));
            return o;
        }
    };
    const views = .{ .{ "tr", B.tr }, .{ "slice", B.sl }, .{ "slice of slice", B.slsl }, .{ "broadcast", B.bc }, .{ "empty", B.empty } };
    const opsl = .{ .{ "sum", B.sum }, .{ "sum0", B.sum0 }, .{ "max", B.maxm }, .{ "argmax", B.amax }, .{ "argmax0", B.amax0 }, .{ "softmax", B.smax }, .{ "softmax1", B.smax1 }, .{ "argsort", B.sort }, .{ "sort0", B.sort0 }, .{ "cumsum excl", B.cum }, .{ "exp", B.expf }, .{ "add", B.addself }, .{ "reshape", B.reshape }, .{ "copy", B.copy }, .{ "bf16", B.bf }, .{ "concat", B.cat }, .{ "mean", B.mean }, .{ "pad", B.pad }, .{ "repeat", B.rep }, .{ "rms", B.rms }, .{ "matmul", B.mm } };
    named_failures = 0;
    inline for (views) |v| inline for (opsl) |o| {
        const name = v[0] ++ " -> " ++ o[0];
        // MLX itself refuses these of an array with no elements, or faults: no reference to hold the engine to.
        const no_reference = comptime blk: {
            @setEvalBranchQuota(100_000);
            for ([_][]const u8{ "pad", "matmul", "max", "argmax", "argmax0", "rms" }) |op| {
                if (std.mem.eql(u8, name, "empty -> " ++ op)) break :blk true;
            }
            break :blk false;
        };
        // MLX's own sort along a broadcast axis gives the array's first element everywhere.
        const mlx_is_wrong = comptime std.mem.eql(u8, name, "broadcast -> sort0");
        // On a transposed view, axis -1 is strided in MLX (strided_scan) vs contiguous_scan here; checked below with expectCloseF32.
        const strided_float_scan = comptime std.mem.eql(u8, name, "tr -> cumsum excl");
        if (!no_reference and !mlx_is_wrong and !strided_float_scan) try expectNamed(name, B.view(v[1], o[1]), &.{x});
    };
    try t_std.expectEqual(@as(usize, 0), named_failures);
    try expectCloseF32(B.view(B.tr, B.cum), &.{x}, 1e-4, 1e-5);
    inline for (views) |v| {
        if (comptime std.mem.eql(u8, v[0], "empty")) {
            try expectSame(B.view(v[1], B.cum1), &.{x});
        } else {
            try expectCloseF32(B.view(v[1], B.cum1), &.{x}, 1e-4, 1e-5);
        }
    }

    // The engine's sort along a broadcast axis: every element along it is the same, so the rows as they were.
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    var rows: [2]A = .{ .{}, .{} };
    defer for (rows) |r| {
        _ = mlx.mlx_array_free(r);
    };
    inline for (.{ B.sort0, B.copy }, &rows) |f, *out| {
        const built = try B.view(B.bc, f)(core.stream(), &.{x});
        defer _ = mlx.mlx_array_free(built);
        try mlx.check(mlx.mlx_contiguous(out, built, false, core.stream()));
        try mlx.check(mlx.mlx_array_eval(out.*));
    }
    const n = mlx.mlx_array_size(rows[0]) * mlx.mlx_array_itemsize(rows[0]);
    try t_std.expectEqualSlices(u8, mlx.mlx_array_data_uint8(rows[1]).?[0..n], mlx.mlx_array_data_uint8(rows[0]).?[0..n]);
}

test "engine reduction over an axis of no elements into a result that has some is refused by name" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    var x: A = .{};
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 6, 0, 37 }, 3, .float32, core.stream()));
    var o: A = .{};
    defer _ = mlx.mlx_array_free(o);
    try t_std.expect(mlx.mlx_sum_axis(&o, x, 1, false, core.stream()) != 0);
    var said: [256]u8 = undefined;
    try t_std.expect(std.mem.indexOf(u8, mlx.takeError(&said) orelse "", "TensorUnsupported") != null);
}

test "a dense product whose arm is chosen for a fixed row count gives each row the bits of the zero-padded product, at every width (the router's shapes)" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    const s = core.stream();
    const T = 2048;
    // The release router (5,120 channels, 384 experts) and the tiny fixture's.
    for ([_][2]usize{ .{ 5120, 384 }, .{ 256, 8 } }) |router| {
        const k, const n = router;
        const host = try t_std.allocator.alloc(f32, (T - 1) * k + n * k);
        defer t_std.allocator.free(host);
        var state: u32 = 0x2f6e2b1;
        for (host) |*v| {
            state = state *% 1664525 +% 1013904223;
            v.* = @as(f32, @floatFromInt(state >> 8)) / 16777216.0 - 0.5;
        }
        const w = mlx.mlx_array_new_data(host[(T - 1) * k ..].ptr, &[_]c_int{ @intCast(n), @intCast(k) }, 2, .float32);
        defer _ = mlx.mlx_array_free(w);
        var wt: A = .{};
        defer _ = mlx.mlx_array_free(wt);
        try mlx.check(mlx.mlx_transpose_axes(&wt, w, &[_]c_int{ 1, 0 }, 2, s));
        for ([_]usize{ 1, 2, 17, 31, 63, 64, 65, 100, 127, 128, 129, 500, 1000, 1024, 2047 }) |rows| {
            const a = mlx.mlx_array_new_data(host.ptr, &[_]c_int{ @intCast(rows), @intCast(k) }, 2, .float32);
            defer _ = mlx.mlx_array_free(a);
            var zeros: A = .{};
            defer _ = mlx.mlx_array_free(zeros);
            try mlx.check(mlx.mlx_zeros(&zeros, &[_]c_int{ @intCast(T - rows), @intCast(k) }, 2, .float32, s));
            const parts = mlx.mlx_vector_array_new_data(&[_]A{ a, zeros }, 2);
            defer _ = mlx.mlx_vector_array_free(parts);
            var padded: A = .{};
            defer _ = mlx.mlx_array_free(padded);
            try mlx.check(mlx.mlx_concatenate_axis(&padded, parts, 0, s));
            var whole: A = .{};
            defer _ = mlx.mlx_array_free(whole);
            try mlx.check(mlx.mlx_matmul(&whole, padded, wt, s));
            var want: A = .{};
            defer _ = mlx.mlx_array_free(want);
            try mlx.check(mlx.mlx_slice(&want, whole, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(rows), @intCast(n) }, 2, &[_]c_int{ 1, 1 }, 2, s));
            var want_c: A = .{};
            defer _ = mlx.mlx_array_free(want_c);
            try mlx.check(mlx.mlx_contiguous(&want_c, want, false, s));
            var got: A = .{};
            defer _ = mlx.mlx_array_free(got);
            try mlx.check(route.matmulRowsAs(&got, a, wt, T));
            try mlx.check(mlx.mlx_array_eval(want_c));
            try mlx.check(mlx.mlx_array_eval(got));
            try t_std.expectEqualSlices(c_int, mlx.getShape(want_c), mlx.getShape(got));
            const bytes = rows * n * 4;
            try t_std.expectEqualSlices(u8, mlx.mlx_array_data_uint8(want_c).?[0..bytes], mlx.mlx_array_data_uint8(got).?[0..bytes]);
        }
    }
}

/// `expectSame`, naming the case when it fails.
fn expectSameAs(tag: []const u8, comptime build: anytype, inputs: []const A) !void {
    expectSame(build, inputs) catch |e| {
        std.debug.print("{s}\n", .{tag});
        return e;
    };
}

test "engine reductions, softmax, RMS norm, sort and scans give MLX's bytes over edge sizes, three dtypes and special values" {
    try mlx.requireGpu();
    const Build = struct {
        fn over(comptime f: anytype, comptime axis: c_int, comptime keep: bool) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var o: A = .{};
                    try mlx.check(f(&o, in[0], axis, keep, s));
                    return o;
                }
            }.build;
        }
        fn soft(s: S, in: []const A) anyerror!A {
            var o: A = .{};
            try mlx.check(mlx.mlx_softmax_axis(&o, in[0], -1, true, s));
            return o;
        }
        fn norm(s: S, in: []const A) anyerror!A {
            var o: A = .{};
            try mlx.check(mlx.mlx_fast_rms_norm(&o, in[0], in[1], 1e-6, s));
            return o;
        }
        fn scan(comptime reverse: bool, comptime inclusive: bool) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var o: A = .{};
                    try mlx.check(mlx.mlx_cumsum(&o, in[0], -1, reverse, inclusive, s));
                    return o;
                }
            }.build;
        }
    };
    const a = t_std.allocator;
    const dtypes = [_]mlx.mlx_dtype{ .float32, .bfloat16, .float16 };
    const Case = struct {
        fn run(alloc: std.mem.Allocator, n: usize, outer: usize, variant: usize, dt: mlx.mlx_dtype) !void {
            const vals = try alloc.alloc(f32, n * outer);
            defer alloc.free(vals);
            // variant 0: uniform in [-3, 3); 1: halves, so rows hold ties; 2: NaN, ±inf and -0 among them
            var state: u32 = @intCast(0x1234 + n * 31 + outer + variant);
            for (vals) |*v| {
                state = state *% 1664525 +% 1013904223;
                v.* = @as(f32, @floatFromInt(state >> 8)) / 16777216.0 * 6 - 3;
                if (variant == 1) v.* = @floor(v.* * 2) / 2;
                if (variant == 2) switch ((state >> 3) % 97) {
                    0 => v.* = std.math.nan(f32),
                    1 => v.* = std.math.inf(f32),
                    2 => v.* = -std.math.inf(f32),
                    3 => v.* = -0.0,
                    else => {},
                };
            }
            const x32 = hostArray(f32, vals, &.{ @intCast(outer), @intCast(n) }, .float32);
            defer _ = mlx.mlx_array_free(x32);
            const w32 = hostArray(f32, vals[0..n], &.{@intCast(n)}, .float32);
            defer _ = mlx.mlx_array_free(w32);
            const x = if (dt == .float32) x32 else try castByMlx(x32, dt);
            defer if (dt != .float32) {
                _ = mlx.mlx_array_free(x);
            };
            var tagbuf: [96]u8 = undefined;
            const tag = std.fmt.bufPrint(&tagbuf, "n={d} outer={d} variant={d} {t}", .{ n, outer, variant, dt }) catch "tag";
            try expectSameAs(tag, Build.over(mlx.mlx_sum_axis, -1, false), &.{x});
            try expectSameAs(tag, Build.over(mlx.mlx_max_axis, -1, true), &.{x});
            try expectSameAs(tag, Build.over(mlx.mlx_argmax_axis, -1, false), &.{x});
            try expectSameAs(tag, Build.over(mlx.mlx_mean_axis, -1, false), &.{x});
            try expectSameAs(tag, Build.over(mlx.mlx_mean_axis, 0, true), &.{x});
            try expectSameAs(tag, Build.over(mlx.mlx_sum_axis, 0, false), &.{x});
            try expectSameAs(tag, Build.over(mlx.mlx_max_axis, 0, false), &.{x});
            try expectSameAs(tag, Build.over(mlx.mlx_argmax_axis, 0, false), &.{x});
            try expectSameAs(tag, Build.soft, &.{x});
            try expectSameAs(tag, buildAxis(mlx.mlx_argsort_axis, -1), &.{x});
            try expectSameAs(tag, buildAxis(mlx.mlx_sort_axis, -1), &.{x});
            try expectSameAs(tag, Build.scan(false, true), &.{x});
            try expectSameAs(tag, Build.scan(false, false), &.{x});
            if (variant != 2) {
                const w = if (dt == .float32) w32 else try castByMlx(w32, dt);
                defer if (dt != .float32) {
                    _ = mlx.mlx_array_free(w);
                };
                try expectSameAs(tag, Build.norm, &.{ x, w });
            }
        }
    };
    const sizes = [_]usize{ 1, 2, 3, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 4095, 4096, 4097, 8193, 16385 };
    for (sizes, 0..) |n, si| try Case.run(a, n, 3, si % 3, dtypes[(si + si / 3) % dtypes.len]);
    for ([_]usize{ 1, 32, 257, 1024, 4097 }, 0..) |n, si| {
        for ([_]usize{ 1, 130 }, 0..) |outer, oi| {
            if (n * outer > 600_000) continue;
            try Case.run(a, n, outer, (si + oi) % 3, dtypes[(si + oi) % dtypes.len]);
        }
    }
    for ([_]usize{ 33, 4097 }) |n| for (0..3) |variant| for (dtypes) |dt| try Case.run(a, n, 3, variant, dt);
}

test "engine dense products give MLX's bytes over edge row, column and inner sizes in three dtypes" {
    try mlx.requireGpu();
    const Build = struct {
        fn nt(s: S, in: []const A) anyerror!A {
            var t: A = .{};
            defer _ = mlx.mlx_array_free(t);
            try mlx.check(mlx.mlx_transpose(&t, in[1], s));
            var o: A = .{};
            try mlx.check(mlx.mlx_matmul(&o, in[0], t, s));
            return o;
        }
        fn nn(s: S, in: []const A) anyerror!A {
            var o: A = .{};
            try mlx.check(mlx.mlx_matmul(&o, in[0], in[1], s));
            return o;
        }
    };
    const a = t_std.allocator;
    const all_dts = [_]mlx.mlx_dtype{ .float32, .bfloat16, .float16 };
    const Shape = struct { m: usize, n: usize, k: usize, all: bool = false };
    const shapes = [_]Shape{
        .{ .m = 1, .n = 1, .k = 8, .all = true },
        .{ .m = 2, .n = 2, .k = 16 },
        .{ .m = 3, .n = 7, .k = 24 },
        .{ .m = 7, .n = 24, .k = 40 },
        .{ .m = 8, .n = 33, .k = 100, .all = true },
        .{ .m = 9, .n = 128, .k = 128 },
        .{ .m = 16, .n = 384, .k = 136 },
        .{ .m = 17, .n = 1000, .k = 1024, .all = true },
        .{ .m = 32, .n = 33, .k = 128 },
        .{ .m = 33, .n = 128, .k = 4096, .all = true },
        .{ .m = 40, .n = 384, .k = 1024 },
        .{ .m = 64, .n = 1000, .k = 5120, .all = true },
        .{ .m = 65, .n = 1, .k = 4096 },
        .{ .m = 128, .n = 128, .k = 5120, .all = true },
        .{ .m = 129, .n = 24, .k = 1024 },
        .{ .m = 300, .n = 384, .k = 1024, .all = true },
        .{ .m = 1, .n = 1000, .k = 5120, .all = true },
        .{ .m = 16, .n = 33, .k = 4096 },
        .{ .m = 129, .n = 1000, .k = 4096, .all = true },
    };
    var prng = std.Random.DefaultPrng.init(0xc0ffee);
    const rnd = prng.random();
    var tagbuf: [96]u8 = undefined;
    for (shapes, 0..) |s, si| {
        const av = try a.alloc(f32, s.m * s.k);
        defer a.free(av);
        const bv = try a.alloc(f32, s.n * s.k);
        defer a.free(bv);
        for (av) |*v| v.* = rnd.floatNorm(f32);
        for (bv) |*v| v.* = rnd.floatNorm(f32) * 0.05;
        const a32 = hostArray(f32, av, &.{ @intCast(s.m), @intCast(s.k) }, .float32);
        defer _ = mlx.mlx_array_free(a32);
        const b32 = hostArray(f32, bv, &.{ @intCast(s.n), @intCast(s.k) }, .float32);
        defer _ = mlx.mlx_array_free(b32);
        const bkn32 = hostArray(f32, bv, &.{ @intCast(s.k), @intCast(s.n) }, .float32);
        defer _ = mlx.mlx_array_free(bkn32);
        const dts: []const mlx.mlx_dtype = if (s.all) &all_dts else all_dts[si % all_dts.len ..][0..1];
        for (dts) |dt| {
            const half = dt != .float32;
            const ad = if (half) try castByMlx(a32, dt) else a32;
            defer if (half) {
                _ = mlx.mlx_array_free(ad);
            };
            const bd = if (half) try castByMlx(b32, dt) else b32;
            defer if (half) {
                _ = mlx.mlx_array_free(bd);
            };
            const bkn = if (half) try castByMlx(bkn32, dt) else bkn32;
            defer if (half) {
                _ = mlx.mlx_array_free(bkn);
            };
            const tag = std.fmt.bufPrint(&tagbuf, "matmul m={d} n={d} k={d} {t}", .{ s.m, s.n, s.k, dt }) catch "tag";
            expectSameOrCloseNax(Build.nt, &.{ ad, bd }) catch |e| {
                std.debug.print("{s}\n", .{tag});
                return e;
            };
            expectSameOrCloseNax(Build.nn, &.{ ad, bkn }) catch |e| {
                std.debug.print("{s}\n", .{tag});
                return e;
            };
        }
    }
}

test "engine gathers at negative indices, pad, repeat, stack and concatenate give MLX's bytes" {
    try mlx.requireGpu();
    const Build = struct {
        fn takeAlong(s: S, in: []const A) anyerror!A {
            var o: A = .{};
            try mlx.check(mlx.mlx_take_along_axis(&o, in[0], in[1], -1, s));
            return o;
        }
        fn take(comptime axis: c_int) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var o: A = .{};
                    try mlx.check(mlx.mlx_take_axis(&o, in[0], in[1], axis, s));
                    return o;
                }
            }.build;
        }
        fn pad(s: S, in: []const A) anyerror!A {
            var o: A = .{};
            const v = mlx.mlx_array_new_float(-7.5);
            defer _ = mlx.mlx_array_free(v);
            try mlx.check(mlx.mlx_pad(&o, in[0], &[_]c_int{ 0, 1 }, 2, &[_]c_int{ 0, 3 }, 2, &[_]c_int{ 2, 0 }, 2, v, "constant", s));
            return o;
        }
        fn rep(comptime repeats: c_int, comptime axis: c_int) fn (S, []const A) anyerror!A {
            return struct {
                fn build(s: S, in: []const A) anyerror!A {
                    var o: A = .{};
                    try mlx.check(mlx.mlx_repeat_axis(&o, in[0], repeats, axis, s));
                    return o;
                }
            }.build;
        }
        fn stack(s: S, in: []const A) anyerror!A {
            var o: A = .{};
            const v = mlx.mlx_vector_array_new_data(in.ptr, in.len);
            defer _ = mlx.mlx_vector_array_free(v);
            try mlx.check(mlx.mlx_stack_axis(&o, v, 1, s));
            return o;
        }
        fn cat(s: S, in: []const A) anyerror!A {
            var o: A = .{};
            const v = mlx.mlx_vector_array_new_data(in.ptr, in.len);
            defer _ = mlx.mlx_vector_array_free(v);
            try mlx.check(mlx.mlx_concatenate_axis(&o, v, -1, s));
            return o;
        }
    };
    var vals: [6 * 37]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.37 - 5;
    const x = hostArray(f32, &vals, &.{ 6, 37 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    const x16 = try castByMlx(x, .bfloat16);
    defer _ = mlx.mlx_array_free(x16);
    const idx = [_]i32{ 0, -1, 36, -37, 5, -2, 12, 3, -36, 7, 7, 7 };
    const along = hostArray(i32, &idx, &.{ 6, 2 }, .int32);
    defer _ = mlx.mlx_array_free(along);
    const idx_u = [_]u32{ 0, 36, 5, 12, 3, 7 };
    const along_u = hostArray(u32, &idx_u, &.{ 6, 1 }, .uint32);
    defer _ = mlx.mlx_array_free(along_u);
    const rows = [_]i32{ 5, -1, 0, -6, 2 };
    const rows1 = hostArray(i32, &rows, &.{5}, .int32);
    defer _ = mlx.mlx_array_free(rows1);
    const rows2 = hostArray(i32, &rows, &.{ 1, 5 }, .int32);
    defer _ = mlx.mlx_array_free(rows2);
    for ([_]A{ x, x16 }) |t| {
        try expectSameAs("take_along, negative indices", Build.takeAlong, &.{ t, along });
        try expectSameAs("take_along, u32 indices", Build.takeAlong, &.{ t, along_u });
        try expectSameAs("take rows", Build.take(0), &.{ t, rows1 });
        try expectSameAs("take rows, 2-d indices", Build.take(0), &.{ t, rows2 });
        try expectSameAs("take last axis", Build.take(-1), &.{ t, rows1 });
        try expectSameAs("pad", Build.pad, &.{t});
        try expectSameAs("repeat axis 0", Build.rep(3, 0), &.{t});
        try expectSameAs("repeat last axis", Build.rep(5, -1), &.{t});
        try expectSameAs("stack", Build.stack, &.{ t, t, t });
        try expectSameAs("concatenate", Build.cat, &.{ t, t });
    }
    // As many parts as the release has routed experts: a load stacks each expert's codes into one bank.
    var parts: [256]A = undefined;
    var made: usize = 0;
    defer for (parts[0..made]) |p| {
        _ = mlx.mlx_array_free(p);
    };
    for (&parts, 0..) |*p, e| {
        var words: [2 * 3]u32 = undefined;
        for (&words, 0..) |*w, i| w.* = @intCast(e * 7919 + i);
        p.* = hostArray(u32, &words, &.{ 2, 3 }, .uint32);
        made += 1;
    }
    try expectSameAs("stack, 256 parts", Build.stack, &parts);
    try expectSameAs("concatenate, 256 parts", Build.cat, &parts);
}

test "engine: a turn to a Cooler model installs the budget that model last set, whatever another model set since" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    route.hold();
    defer @import("../arch/handle.zig").engineHoldEnd();
    defer core.budget(1 << 62) catch {};
    var made: A = .{};
    defer _ = mlx.mlx_array_free(made);
    try mlx.check(mlx.mlx_zeros(&made, &[_]c_int{64}, 1, .float32, route.stream()));
    try mlx.check(mlx.mlx_array_eval(made));
    var a: route.BudgetSlot = .{};
    var b: route.BudgetSlot = .{};
    for ([_]struct { slot: *route.BudgetSlot, bytes: u64 }{ .{ .slot = &a, .bytes = 1 << 20 }, .{ .slot = &b, .bytes = 3 << 20 } }) |m| {
        const turn = route.turnToModel(true, m.slot);
        defer turn.end();
        try route.budget(m.bytes);
    }
    try std.testing.expectEqual(@as(?u64, 1 << 20), a.cap);
    try std.testing.expectEqual(@as(?u64, 3 << 20), b.cap);
    const held = inUse();
    for ([_]struct { slot: *route.BudgetSlot, bytes: u64 }{ .{ .slot = &a, .bytes = 1 << 20 }, .{ .slot = &b, .bytes = 3 << 20 }, .{ .slot = &a, .bytes = 1 << 20 } }) |m| {
        const turn = route.turnToModel(true, m.slot);
        defer turn.end();
        try std.testing.expectEqual(held + m.bytes, core.poolLimit().?);
    }
    // The model whose cap is in force keeps what `room` added to it.
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        core.room(&.{1 << 20});
    }
    const roomy = core.poolLimit().?;
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try std.testing.expectEqual(roomy, core.poolLimit().?);
    }
    // A turn of the engine's side with no model (a load's job) records nothing.
    const job = route.turnTo(true);
    try route.budget(5 << 20);
    job.end();
    try std.testing.expectEqual(@as(?u64, 1 << 20), a.cap);
}

/// Two Cooler models' turns under one hold, each test leaving no slot or cap of its own behind.
/// What the tensors in use hold in the pool, which a budget counts from.
fn inUse() u64 {
    const st = core.stats();
    return st.pool_bytes - st.pool_free;
}

const TurnFixture = struct {
    was_enabled: bool,

    fn begin() TurnFixture {
        const was_enabled = route.enabled;
        route.hold();
        return .{ .was_enabled = was_enabled };
    }

    fn end(self: TurnFixture) void {
        route.test_hooks.turnSlotPtr().* = null;
        route.test_hooks.budgetSlotPtr().* = null;
        core.budget(1 << 62) catch {};
        @import("../arch/handle.zig").engineHoldEnd();
        @import("../test_support.zig").restoreEngine(self.was_enabled);
    }

    /// A pool tensor of `n` floats, made and run.
    fn made(n: c_int) !A {
        var out: A = .{};
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_zeros(&out, &[_]c_int{n}, 1, .float32, route.stream()));
        try mlx.check(mlx.mlx_array_eval(out));
        return out;
    }
};

test "engine: the last hold's end leaves no cap in force, whichever forward installed it" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.hold();
    defer @import("../test_support.zig").restoreEngine(was);
    const made = try TurnFixture.made(64);
    try route.budget(1 << 20);
    try std.testing.expect(core.poolLimit() != null);
    _ = mlx.mlx_array_free(made);
    @import("../arch/handle.zig").engineHoldEnd();
    try std.testing.expectEqual(@as(?u64, null), core.poolLimit());
}

test "engine: a turn inside another Cooler model's turn gives the outer model its cap back at its end, over what the tensors in use hold then" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    const base = try TurnFixture.made(64);
    defer _ = mlx.mlx_array_free(base);
    var a: route.BudgetSlot = .{};
    var b: route.BudgetSlot = .{};
    const outer = route.turnToModel(true, &a);
    defer outer.end();
    try route.budget(1 << 20);
    var inner_made: A = .{};
    defer _ = mlx.mlx_array_free(inner_made);
    {
        const inner = route.turnToModel(true, &b);
        defer inner.end();
        try route.budget(3 << 20);
        inner_made = try TurnFixture.made(16 << 10);
    }
    try std.testing.expectEqual(inUse() + (1 << 20), core.poolLimit().?);
    try std.testing.expectEqual(&a, route.test_hooks.budgetSlotPtr().*.?);
}

test "engine: a Cooler model's turn puts its pool gate in force, a turn of MLX's side, of another model or of no model opens it, and each turn's end gives back the gate it found" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    var planned: route.BudgetSlot = .{ .gate = .refuse };
    var other: route.BudgetSlot = .{};
    try std.testing.expectEqual(core.PoolGate.open, core.poolGate());
    {
        const outer = route.turnToModel(true, &planned);
        defer outer.end();
        try std.testing.expectEqual(core.PoolGate.refuse, core.poolGate());
        try std.testing.expectError(error.PoolClosed, core.fresh(.uint8, &.{64}));
        for ([_]struct { own: bool, slot: ?*route.BudgetSlot }{ .{ .own = true, .slot = &other }, .{ .own = false, .slot = &planned }, .{ .own = true, .slot = null } }) |t| {
            const inner = route.turnToModel(t.own, t.slot);
            defer inner.end();
            try std.testing.expectEqual(core.PoolGate.open, core.poolGate());
        }
        try std.testing.expectEqual(core.PoolGate.refuse, core.poolGate());
    }
    try std.testing.expectEqual(core.PoolGate.open, core.poolGate());
}

test "engine: work of no model inside a Cooler model's turn records nothing into that model's slot, and the model's cap is back at its end" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    const base = try TurnFixture.made(64);
    defer _ = mlx.mlx_array_free(base);
    var a: route.BudgetSlot = .{};
    const outer = route.turnToModel(true, &a);
    defer outer.end();
    try route.budget(1 << 20);
    {
        const job = route.turnTo(true);
        defer job.end();
        try route.budget(5 << 20);
    }
    try std.testing.expectEqual(@as(?u64, 1 << 20), a.cap);
    try std.testing.expectEqual(inUse() + (1 << 20), core.poolLimit().?);
}

test "engine: a wide forward's cap is lifted by its model's next narrow forward in a turn of no model, which runs under none, so the model's next turn installs none" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    const base = try TurnFixture.made(64);
    defer _ = mlx.mlx_array_free(base);
    var a: route.BudgetSlot = .{};
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try route.budgetWide(&a, 1 << 20);
    }
    {
        const job = route.turnTo(true);
        defer job.end();
        try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64)), core.poolLimit());
        try std.testing.expect(a.wide);
        try route.liftWide(&a, 1 << 20);
    }
    try std.testing.expectEqual(route.BudgetSlot{}, a);
    const turn = route.turnToModel(true, &a);
    defer turn.end();
    try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64)), core.poolLimit());
}

test "engine: a turn of no model runs under no cap, whichever model's was in force, and one inside another turn gives that turn's cap back at its end" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    const base = try TurnFixture.made(64);
    defer _ = mlx.mlx_array_free(base);
    var a: route.BudgetSlot = .{};
    var b: route.BudgetSlot = .{};
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try route.budget(1 << 20);
    }
    for ([_]bool{ true, false }) |own| {
        const job = route.turnTo(own);
        defer job.end();
        try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64)), core.poolLimit());
        {
            const turn = route.turnToModel(true, &b);
            defer turn.end();
            try route.budget(3 << 20);
        }
        try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64)), core.poolLimit());
    }
    const turn = route.turnToModel(true, &a);
    defer turn.end();
    {
        const job = route.turnTo(true);
        defer job.end();
        try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64)), core.poolLimit());
    }
    try std.testing.expectEqual(inUse() + (1 << 20), core.poolLimit().?);
}

test "engine: room in a turn of no model adds to no model's cap, the cap in force or the one a model left" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    const base = try TurnFixture.made(64);
    defer _ = mlx.mlx_array_free(base);
    var a: route.BudgetSlot = .{};
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try route.budget(1 << 20);
    }
    {
        const job = route.turnTo(true);
        defer job.end();
        route.room(&.{1 << 20});
        try route.budget(5 << 20);
        route.room(&.{1 << 20});
        try std.testing.expectEqual(@as(?u64, 5 << 20), route.test_hooks.noModel().cap);
    }
    try std.testing.expectEqual(@as(?u64, 1 << 20), a.cap);
}

test "engine: a model's narrow forward under another model's cap clears its own wide cap and leaves the other's in force" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    const base = try TurnFixture.made(64);
    defer _ = mlx.mlx_array_free(base);
    var a: route.BudgetSlot = .{};
    var b: route.BudgetSlot = .{};
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try route.budgetWide(&a, 1 << 20);
    }
    const turn = route.turnToModel(true, &b);
    defer turn.end();
    try route.budget(3 << 20);
    try route.liftWide(&a, 1 << 10);
    try std.testing.expectEqual(route.BudgetSlot{}, a);
    try std.testing.expectEqual(inUse() + (3 << 20), core.poolLimit().?);
}

test "engine: a Cooler model with no cap yet runs under none, never under the cap another model installed" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    const base = try TurnFixture.made(64);
    defer _ = mlx.mlx_array_free(base);
    var a: route.BudgetSlot = .{};
    var b: route.BudgetSlot = .{};
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try route.budget(1 << 20);
    }
    {
        const turn = route.turnToModel(true, &b);
        defer turn.end();
        try std.testing.expect(core.poolLimit().? > 1 << 62);
    }
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try std.testing.expectEqual(inUse() + (1 << 20), core.poolLimit().?);
    }
}

test "engine: what room adds to the cap in force is its model's, and that model's next turn after another's keeps it" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    const base = try TurnFixture.made(64);
    defer _ = mlx.mlx_array_free(base);
    var a: route.BudgetSlot = .{};
    var b: route.BudgetSlot = .{};
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try route.budget(1 << 20);
        route.room(&.{1 << 20});
        try std.testing.expectEqual(core.poolLimit().? - inUse(), a.cap.?);
    }
    {
        const turn = route.turnToModel(true, &b);
        defer turn.end();
        try route.budget(3 << 20);
    }
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try std.testing.expectEqual(inUse() + a.cap.?, core.poolLimit().?);
        try std.testing.expect(a.cap.? >= 2 << 20);
    }
}

test "engine: a model forgotten while a turn inside its own runs is no turn's slot again when that turn ends" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    var a: route.BudgetSlot = .{};
    var b: route.BudgetSlot = .{};
    const outer = route.turnToModel(true, &a);
    {
        const inner = route.turnToModel(true, &b);
        defer inner.end();
        route.forgetSlot(&a);
    }
    try std.testing.expect(route.test_hooks.turnSlotPtr().* != &a);
    outer.end();
    try std.testing.expect(route.test_hooks.turnSlotPtr().* == null and route.test_hooks.budgetSlotPtr().* != &a);
}

test "engine: a forward scope open across the last hold's end leaves the engine's scope off" {
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    route.hold();
    const scope = route.enter(route.stream());
    @import("../arch/handle.zig").engineHoldEnd();
    scope.end();
    defer route.active = false;
    try std.testing.expect(!route.active);
}

test "engine: a Cooler model's turn after another's runs under its own cap, never under buffers the other's open pass still binds" {
    try mlx.requireGpu();
    const fx = TurnFixture.begin();
    defer fx.end();
    var a: route.BudgetSlot = .{};
    var b: route.BudgetSlot = .{};
    const n: c_int = 64 << 10;
    {
        const turn = route.turnToModel(true, &a);
        defer turn.end();
        try route.budget(1 << 30);
        const x = try TurnFixture.made(n);
        var y: A = .{};
        try mlx.check(mlx.mlx_add(&y, x, x, route.stream()));
        _ = mlx.mlx_array_free(x);
        _ = mlx.mlx_array_free(y);
    }
    {
        const turn = route.turnToModel(true, &b);
        defer turn.end();
        // Room for `z`: no more.
        try route.budget(@as(u64, @intCast(n)) * 4);
        const z = try TurnFixture.made(n);
        _ = mlx.mlx_array_free(z);
    }
}

/// MLX's answer for `build` over `inputs`, from the engine too: where MLX refuses, the engine refuses; where MLX
/// answers, the engine gives its dtype, shape and bytes.
fn expectAsMlx(comptime build: anytype, inputs: []const A) !void {
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    var said: [256]u8 = undefined;
    if (build(gpu, inputs)) |o| {
        _ = mlx.mlx_array_free(o);
    } else |_| {
        _ = mlx.takeError(&said);
        const was = route.enabled;
        route.enabled = true;
        defer route.enabled = was;
        if (build(core.stream(), inputs)) |o| {
            _ = mlx.mlx_array_free(o);
            return error.EngineAnswersWhatMlxRefuses;
        } else |_| {
            _ = mlx.takeError(&said);
            return;
        }
    }
    return expectSame(build, inputs);
}

test "engine entries apply MLX's dtype rules: every unary op, sum, cumsum, slice_update and the affine product over every dtype" {
    try mlx.requireGpu();
    named_failures = 0;
    const B = struct {
        fn one(comptime f: anytype) fn (S, []const A) anyerror!A {
            return struct {
                fn run(s: S, in: []const A) !A {
                    var o: A = .{};
                    try mlx.check(f(&o, in[0], s));
                    return o;
                }
            }.run;
        }
        fn sum(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_sum_axis(&o, in[0], -1, false, s));
            return o;
        }
        fn cumsum(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_cumsum(&o, in[0], -1, false, true, s));
            return o;
        }
        fn update(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_slice_update(&o, in[0], in[1], &[_]c_int{ 0, 2 }, 2, &[_]c_int{ 2, 4 }, 2, &[_]c_int{ 1, 1 }, 2, s));
            return o;
        }
        fn pow(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_power(&o, in[0], in[1], s));
            return o;
        }
        fn qmm(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_quantized_matmul(&o, in[0], in[1], in[2], in[3], true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", s));
            return o;
        }
    };
    // Small non-negative values every dtype holds; int8 sums of 300 of them overflow int8.
    const n = 300;
    const base = try rampBuf(f32, n, 6, 0);
    defer std.testing.allocator.free(base);
    const x32 = hostArray(f32, base, &.{ 3, 100 }, .float32);
    defer _ = mlx.mlx_array_free(x32);
    const dtypes = .{ .{ "f32", mlx.mlx_dtype.float32 }, .{ "bf16", mlx.mlx_dtype.bfloat16 }, .{ "f16", mlx.mlx_dtype.float16 }, .{ "i32", mlx.mlx_dtype.int32 }, .{ "u32", mlx.mlx_dtype.uint32 }, .{ "i8", mlx.mlx_dtype.int8 }, .{ "u8", mlx.mlx_dtype.uint8 }, .{ "bool", mlx.mlx_dtype.bool_ } };
    inline for (dtypes) |d| {
        const x = if (d[1] == .float32) x32 else try castByMlx(x32, d[1]);
        defer if (d[1] != .float32) {
            _ = mlx.mlx_array_free(x);
        };
        inline for (.{ .{ "exp", mlx.mlx_exp }, .{ "log", mlx.mlx_log }, .{ "abs", mlx.mlx_abs }, .{ "sigmoid", mlx.mlx_sigmoid }, .{ "sqrt", mlx.mlx_sqrt }, .{ "rsqrt", mlx.mlx_rsqrt }, .{ "square", mlx.mlx_square }, .{ "floor", mlx.mlx_floor }, .{ "negative", mlx.mlx_negative }, .{ "erf", mlx.mlx_erf }, .{ "cos", mlx.mlx_cos }, .{ "sin", mlx.mlx_sin }, .{ "sign", mlx.mlx_sign }, .{ "log1p", mlx.mlx_log1p }, .{ "tanh", mlx.mlx_tanh } }) |p| {
            expectAsMlx(B.one(p[1]), &.{x}) catch |e| {
                std.debug.print("{s} {s}: {s}\n", .{ p[0], d[0], @errorName(e) });
                named_failures += 1;
            };
        }
        expectAsMlx(B.sum, &.{x}) catch |e| {
            std.debug.print("sum {s}: {s}\n", .{ d[0], @errorName(e) });
            named_failures += 1;
        };
        if (d[1] == .int8 or d[1] == .uint8) {
            const was_en = route.enabled;
            route.enabled = true;
            defer route.enabled = was_en;
            var co: A = .{};
            defer if (co.ctx != null) {
                _ = mlx.mlx_array_free(co);
            };
            try expectRefused(mlx.mlx_cumsum(&co, x, -1, false, true, core.stream()), "cumsum", "dtype");
        } else {
            expectAsMlx(B.cumsum, &.{x}) catch |e| {
                std.debug.print("cumsum {s}: {s}\n", .{ d[0], @errorName(e) });
                named_failures += 1;
            };
        }
        // Power by a scalar 3 of this dtype and of bf16 (the vision tower's cube), and of two full operands.
        const three32 = hostArray(f32, &.{3}, &.{}, .float32);
        defer _ = mlx.mlx_array_free(three32);
        const three = try castByMlx(three32, d[1]);
        defer _ = mlx.mlx_array_free(three);
        const three16 = try castByMlx(three32, .bfloat16);
        defer _ = mlx.mlx_array_free(three16);
        inline for (.{ .{ "power by its own scalar", 0 }, .{ "power by a bf16 scalar", 1 }, .{ "power of two full operands", 2 } }) |pc| {
            const rhs = switch (pc[1]) {
                0 => three,
                1 => three16,
                else => x,
            };
            expectAsMlx(B.pow, &.{ x, rhs }) catch |e| {
                std.debug.print("{s} {s}: {s}\n", .{ pc[0], d[0], @errorName(e) });
                named_failures += 1;
            };
        }
        // An update of this dtype into a bf16 destination and a bf16 update into one of this dtype.
        const dst16 = try castByMlx(x32, .bfloat16);
        defer _ = mlx.mlx_array_free(dst16);
        inline for (.{ .{ "into bf16", 0 }, .{ "from bf16", 1 } }) |dir| {
            const pair = if (dir[1] == 0) [_]A{ dst16, x } else [_]A{ x, dst16 };
            expectAsMlx(B.update, &pair) catch |e| {
                std.debug.print("slice_update {s} {s}: {s}\n", .{ dir[0], d[0], @errorName(e) });
                named_failures += 1;
            };
        }
    }
    // The affine product with x and the scales/biases in mixed float dtypes: MLX promotes the pair.
    // Same-dtype bf16/f16 pairs match MLX byte-for-byte; pairs that promote to f32 run via dequant+matmul.
    const codes = try rampBuf(u32, 64 * 128 * 4 / 32, 4.0e9, 0);
    defer std.testing.allocator.free(codes);
    const w = hostArray(u32, codes, &.{ 64, 128 * 4 / 32 }, .uint32);
    defer _ = mlx.mlx_array_free(w);
    const xq32 = try bf16Array(2 * 128, &.{ 2, 128 }, 4, -2);
    defer _ = mlx.mlx_array_free(xq32);
    const sc32 = try bf16Array(64 * 2, &.{ 64, 2 }, 0.02, 0.001);
    defer _ = mlx.mlx_array_free(sc32);
    const bi32 = try bf16Array(64 * 2, &.{ 64, 2 }, 2, -1);
    defer _ = mlx.mlx_array_free(bi32);
    const floats = .{ .{ "f32", mlx.mlx_dtype.float32 }, .{ "bf16", mlx.mlx_dtype.bfloat16 }, .{ "f16", mlx.mlx_dtype.float16 } };
    inline for (floats) |xd| inline for (floats) |sd| {
        const xq = try castByMlx(xq32, xd[1]);
        defer _ = mlx.mlx_array_free(xq);
        const sc = try castByMlx(sc32, sd[1]);
        defer _ = mlx.mlx_array_free(sc);
        const bi = try castByMlx(bi32, sd[1]);
        defer _ = mlx.mlx_array_free(bi);
        if (xd[1] == sd[1] and xd[1] != .float32) {
            expectAsMlx(B.qmm, &.{ xq, w, sc, bi }) catch |e| {
                std.debug.print("quantized_matmul x {s} scales {s}: {s}\n", .{ xd[0], sd[0], @errorName(e) });
                named_failures += 1;
            };
        } else {
            expectCloseF32(B.qmm, &.{ xq, w, sc, bi }, 1e-3, 1e-5) catch |e| {
                std.debug.print("quantized_matmul f32-promoted x {s} scales {s}: {s}\n", .{ xd[0], sd[0], @errorName(e) });
                named_failures += 1;
            };
        }
    };
    try t_std.expectEqual(@as(usize, 0), named_failures);
}

test "engine layer norm gives MLX's bytes: with weight and bias, either or neither, promoted dtypes, odd and looped widths" {
    try mlx.requireGpu();
    named_failures = 0;
    const B = struct {
        fn ln(comptime has_w: bool, comptime has_b: bool) fn (S, []const A) anyerror!A {
            return struct {
                fn run(s: S, in: []const A) !A {
                    var o: A = .{};
                    try mlx.check(mlx.mlx_fast_layer_norm(&o, in[0], if (has_w) in[1] else .{}, if (has_b) in[2] else .{}, 1e-6, s));
                    return o;
                }
            }.run;
        }
    };
    const forms = .{ .{ "weight and bias", true, true }, .{ "weight", true, false }, .{ "bias", false, true }, .{ "neither", false, false } };
    for ([_]usize{ 100, 1280, 7000 }) |width| {
        const rows: usize = 3;
        const xv = try rampBuf(f32, rows * width, 6, -3);
        defer std.testing.allocator.free(xv);
        const x32 = hostArray(f32, xv, &.{ @intCast(rows), @intCast(width) }, .float32);
        defer _ = mlx.mlx_array_free(x32);
        const wv = try rampBuf(f32, width, 2, 0.1);
        defer std.testing.allocator.free(wv);
        const w32 = hostArray(f32, wv, &.{@intCast(width)}, .float32);
        defer _ = mlx.mlx_array_free(w32);
        const bv = try rampBuf(f32, width, 1, -0.5);
        defer std.testing.allocator.free(bv);
        const b32 = hostArray(f32, bv, &.{@intCast(width)}, .float32);
        defer _ = mlx.mlx_array_free(b32);
        inline for (.{ .{ "f32", mlx.mlx_dtype.float32 }, .{ "bf16", mlx.mlx_dtype.bfloat16 }, .{ "f16", mlx.mlx_dtype.float16 }, .{ "i32", mlx.mlx_dtype.int32 } }) |d| {
            const x = try castByMlx(x32, d[1]);
            defer _ = mlx.mlx_array_free(x);
            // Weight and bias in x's dtype, and in f32 under a narrower x (MLX promotes the three).
            inline for (.{ .{ "own", d[1] }, .{ "f32", mlx.mlx_dtype.float32 } }) |wd| {
                const w = try castByMlx(w32, if (wd[1] == .int32) .float32 else wd[1]);
                defer _ = mlx.mlx_array_free(w);
                const b = try castByMlx(b32, if (wd[1] == .int32) .float32 else wd[1]);
                defer _ = mlx.mlx_array_free(b);
                inline for (forms) |f| {
                    expectAsMlx(B.ln(f[1], f[2]), &.{ x, w, b }) catch |e| {
                        std.debug.print("layer norm {d} wide, x {s}, {s} params, {s}: {s}\n", .{ width, d[0], wd[0], f[0], @errorName(e) });
                        named_failures += 1;
                    };
                }
            }
        }
    }
    try t_std.expectEqual(@as(usize, 0), named_failures);
}

/// An affine weight `[batch, n, k]` (batch 1 drops the axis), its scales and biases in `dtype`.
const AffineWeight = struct {
    w: A,
    scales: A,
    biases: A,

    fn make(batch: usize, n: usize, k: usize, bits: usize, group: usize, dtype: mlx.mlx_dtype) !AffineWeight {
        const codes = try rampBuf(u32, batch * n * k * bits / 32, 4.0e9, 0);
        defer std.testing.allocator.free(codes);
        var wd: [3]c_int = .{ @intCast(batch), @intCast(n), @intCast(k * bits / 32) };
        var sd: [3]c_int = .{ @intCast(batch), @intCast(n), @intCast(k / group) };
        const from: usize = if (batch == 1) 1 else 0;
        const ns = batch * n * k / group;
        const sc = try floatArray(ns, sd[from..], 0.02, 0.001, dtype);
        errdefer _ = mlx.mlx_array_free(sc);
        return .{ .w = hostArray(u32, codes, wd[from..], .uint32), .scales = sc, .biases = try floatArray(ns, sd[from..], 2, -1, dtype) };
    }

    fn free(self: AffineWeight) void {
        _ = mlx.mlx_array_free(self.w);
        _ = mlx.mlx_array_free(self.scales);
        _ = mlx.mlx_array_free(self.biases);
    }
};

/// A ramp of `n` values in `dtype`, cast by MLX.
fn floatArray(n: usize, dims: []const c_int, scale: f32, shift: f32, dtype: mlx.mlx_dtype) !A {
    if (dtype == .bfloat16) {
        const out = try std.testing.allocator.alloc(u16, n);
        defer std.testing.allocator.free(out);
        var state: u32 = 0x9e3779b9 ^ @as(u32, @truncate(n));
        for (out) |*v| {
            state = state *% 1664525 +% 1013904223;
            const x: f32 = @as(f32, @floatFromInt(state >> 8)) / 16777216.0 * scale + shift;
            const bits: u32 = @bitCast(x);
            v.* = @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
        }
        return hostArray(u16, out, dims, .bfloat16);
    }
    if (dtype == .float16) {
        const out = try std.testing.allocator.alloc(f16, n);
        defer std.testing.allocator.free(out);
        var state: u32 = 0x9e3779b9 ^ @as(u32, @truncate(n));
        for (out) |*v| {
            state = state *% 1664525 +% 1013904223;
            const x: f32 = @as(f32, @floatFromInt(state >> 8)) / 16777216.0 * scale + shift;
            v.* = @as(f16, @floatCast(x));
        }
        return hostArray(f16, out, dims, .float16);
    }
    const v = try rampBuf(f32, n, scale, shift);
    defer std.testing.allocator.free(v);
    const wide = hostArray(f32, v, dims, .float32);
    if (dtype == .float32) return wide;
    defer _ = mlx.mlx_array_free(wide);
    return castByMlx(wide, dtype);
}

fn affineGather(comptime group: c_int, comptime bits: c_int, comptime sorted: bool) type {
    return struct {
        fn product(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_gather_qmm(&o, in[0], in[1], in[2], in[3], .{}, in[4], true, mlx.mlx_optional_int.some(group), mlx.mlx_optional_int.some(bits), "affine", sorted, s));
            return o;
        }
    };
}

test "engine affine products give MLX's bytes in bits 2, 4 and 8, groups 32 and 128, f16 and bf16 x, gathered, and on both sides of this GPU's vector limit" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    named_failures = 0;
    const ids = try expertIds(64, 8, true);
    defer a.free(ids);
    const picks = try expertIds(6, 8, false);
    defer a.free(picks);
    const six = hostArray(u32, picks, &.{ 1, 6 }, .uint32);
    defer _ = mlx.mlx_array_free(six);
    const sorted = hostArray(u32, ids, &.{64}, .uint32);
    defer _ = mlx.mlx_array_free(sorted);
    var batch = try SameBatch.init();
    defer batch.deinit(a);
    inline for (.{ 2, 4, 8 }) |bits| inline for (.{ 32, 128 }) |group| {
        for ([_]mlx.mlx_dtype{ .float16, .bfloat16 }) |dt| {
            var name: [96]u8 = undefined;
            // {k, n}: the small and the large limits; m below, at and past each, then the quad's k, a k off qmv_fast's
            // alignment, and a tiled 40-row unbatched product.
            for ([_][2]usize{ .{ 1024, 1000 }, .{ 4352, 2560 } }) |kn| {
                const lim = try quantized.vectorLimitHere(kn[0], kn[1]);
                const wt = try AffineWeight.make(1, kn[1], kn[0], bits, group, dt);
                defer wt.free();
                for ([_]usize{ 1, 2, lim - 1, lim, lim + 7 }) |m| {
                    const x = try floatArray(m * kn[0], &.{ @intCast(m), @intCast(kn[0]) }, 4, -2, dt);
                    defer _ = mlx.mlx_array_free(x);
                    try batch.add(a, std.fmt.bufPrint(&name, "b{d} g{d} {s} {d}x{d}x{d}", .{ bits, group, @tagName(dt), m, kn[0], kn[1] }) catch "case", affineProduct(group, bits).product, &.{ x, wt.w, wt.scales, wt.biases });
                }
                try batch.flushCloseNax(true);
            }
            for ([_][4]usize{ .{ 1, 1, 128, 256 }, .{ 1, 1, 640, 500 }, .{ 1, 40, 384, 96 } }) |c| {
                const b, const m, const k, const n = c;
                var xd: [3]c_int = .{ @intCast(b), @intCast(m), @intCast(k) };
                const x = try floatArray(b * m * k, if (b == 1) xd[1..] else xd[0..], 4, -2, dt);
                defer _ = mlx.mlx_array_free(x);
                const wt = try AffineWeight.make(b, n, k, bits, group, dt);
                defer wt.free();
                try batch.add(a, std.fmt.bufPrint(&name, "b{d} g{d} {s} batch {d} {d}x{d}x{d}", .{ bits, group, @tagName(dt), b, m, k, n }) catch "case", affineProduct(group, bits).product, &.{ x, wt.w, wt.scales, wt.biases });
            }
            try batch.flushCloseNax(true);
            // Gathered: a decode row over six picks and the sorted rows of a wide chunk (unchanged byte-exact).
            const wt = try AffineWeight.make(8, 256, 384, bits, group, dt);
            defer wt.free();
            const one = try floatArray(384, &.{ 1, 1, 1, 384 }, 4, -2, dt);
            defer _ = mlx.mlx_array_free(one);
            try batch.add(a, std.fmt.bufPrint(&name, "gather b{d} g{d} {s} decode", .{ bits, group, @tagName(dt) }) catch "case", affineGather(group, bits, false).product, &.{ one, wt.w, wt.scales, wt.biases, six });
            const rows = try floatArray(64 * 384, &.{ 64, 1, 384 }, 4, -2, dt);
            defer _ = mlx.mlx_array_free(rows);
            try batch.add(a, std.fmt.bufPrint(&name, "gather b{d} g{d} {s} sorted", .{ bits, group, @tagName(dt) }) catch "case", affineGather(group, bits, true).product, &.{ rows, wt.w, wt.scales, wt.biases, sorted });
            try batch.flush(true);
        }
    };
    try t_std.expectEqual(@as(usize, 0), named_failures);
}

fn checkAffineFcFullMatrix(
    quant_dtypes: []const mlx.mlx_dtype,
    matmul_dtypes: []const mlx.mlx_dtype,
) !void {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const metal = @import("../metal.zig");
    const matmul = @import("matmul.zig");
    const manifest = @import("../pipeline_manifest.zig");
    const pipeline_cache = @import("pipeline_cache.zig");
    named_failures = 0;

    // Pre-specialize all Cooler affine FC PSOs in parallel across CPU cores instead of compiling
    // ~390 Metal AIR -> AGX pipelines one at a time on the test thread.
    {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const aa = arena.allocator();
        var recipes: std.ArrayList(manifest.Recipe) = .empty;
        const has_nax = (try matmul.gpu()).nax;
        const groups = [_]i32{ 32, 64, 128 };
        const all_bits = [_]i32{ 2, 3, 4, 5, 6, 8 };
        const pow2_bits = [_]i32{ 2, 4, 8 };

        const addRecipe = struct {
            fn push(
                list: *std.ArrayList(manifest.Recipe),
                alloc: std.mem.Allocator,
                function: []const u8,
                key: []const u8,
                flags: []const metal.Flag,
                ints: []const metal.IntConstant,
            ) !void {
                try list.append(alloc, .{
                    .kind = .stock_flags,
                    .function = function,
                    .key = key,
                    .flags = if (flags.len > 0) try alloc.dupe(metal.Flag, flags) else &.{},
                    .ints = if (ints.len > 0) try alloc.dupe(metal.IntConstant, ints) else &.{},
                });
            }
        }.push;

        const cName = struct {
            fn of(dt: mlx.mlx_dtype) []const u8 {
                return switch (dt) {
                    .float32 => "float",
                    .float16 => "float16_t",
                    .bfloat16 => "bfloat16_t",
                    else => unreachable,
                };
            }
        }.of;

        for (quant_dtypes) |dt| {
            const ct = cName(dt);
            for (groups) |gs| for (all_bits) |bits| {
                const gb = [_]metal.IntConstant{
                    .{ .index = stock.affine_fc_group, .value = gs },
                    .{ .index = stock.affine_fc_bits, .value = bits },
                };
                try addRecipe(&recipes, aa, try std.fmt.allocPrint(aa, "affine_quantize_fc_{s}", .{ct}), try std.fmt.allocPrint(aa, "affine_quantize_{s}_gs_{d}_b_{d}", .{ ct, gs, bits }), &.{}, &gb);
                try addRecipe(&recipes, aa, try std.fmt.allocPrint(aa, "affine_dequantize_fc_{s}", .{ct}), try std.fmt.allocPrint(aa, "affine_dequantize_{s}_gs_{d}_b_{d}", .{ ct, gs, bits }), &.{}, &gb);
            };
        }

        for (matmul_dtypes) |dt| {
            const ct = cName(dt);
            for (groups) |gs| {
                for (all_bits) |bits| {
                    const gb = [_]metal.IntConstant{
                        .{ .index = stock.affine_fc_group, .value = gs },
                        .{ .index = stock.affine_fc_bits, .value = bits },
                    };
                    for ([_][]const u8{ "qmv_fast", "qmv", "gather_qmv_fast", "gather_qmv" }) |stem| {
                        try addRecipe(&recipes, aa, try std.fmt.allocPrint(aa, "affine_{s}_fc_{s}", .{ stem, ct }), try std.fmt.allocPrint(aa, "affine_{s}_{s}_gs_{d}_b_{d}", .{ stem, ct, gs, bits }), &.{}, &gb);
                    }
                    for ([_]i32{ 2, 3, 4, 5 }) |nv| {
                        const gbn = [_]metal.IntConstant{
                            .{ .index = stock.affine_fc_group, .value = gs },
                            .{ .index = stock.affine_fc_bits, .value = bits },
                            .{ .index = stock.affine_fc_nv, .value = nv },
                        };
                        try addRecipe(&recipes, aa, try std.fmt.allocPrint(aa, "affine_qmv_wide_fc_{s}_kl_8", .{ct}), try std.fmt.allocPrint(aa, "affine_qmv_wide_{s}_gs_{d}_b_{d}_nv_{d}_kl_8", .{ ct, gs, bits, nv }), &.{}, &gbn);
                    }
                    for ([_]bool{ false, true }) |al| {
                        const fl = [_]metal.Flag{.{ .index = stock.affine_fc_aligned, .value = al }};
                        const al_s = if (al) "true" else "false";
                        try addRecipe(&recipes, aa, try std.fmt.allocPrint(aa, "affine_qmm_t_splitk_fc_{s}", .{ct}), try std.fmt.allocPrint(aa, "affine_qmm_t_splitk_{s}_gs_{d}_b_{d}_alN_{s}", .{ ct, gs, bits, al_s }), &fl, &gb);
                        if (!has_nax or gs == 32) {
                            try addRecipe(&recipes, aa, try std.fmt.allocPrint(aa, "affine_qmm_t_fc_{s}", .{ct}), try std.fmt.allocPrint(aa, "affine_qmm_t_{s}_gs_{d}_b_{d}_alN_{s}", .{ ct, gs, bits, al_s }), &fl, &gb);
                        }
                        if (has_nax) {
                            for ([_]usize{ 32, 64 }) |bm| {
                                try addRecipe(&recipes, aa, try std.fmt.allocPrint(aa, "affine_qmm_t_nax_fc_{s}_bm{d}_bn64_bk64_wm2_wn2", .{ ct, bm }), try std.fmt.allocPrint(aa, "affine_qmm_t_nax_{s}_gs_{d}_b_{d}_bm{d}_bn64_bk64_wm2_wn2_alN_{s}", .{ ct, gs, bits, bm, al_s }), &fl, &gb);
                                try addRecipe(&recipes, aa, try std.fmt.allocPrint(aa, "affine_qmm_t_splitk_nax_fc_{s}_bm{d}_bn64_bk64_wm2_wn2", .{ ct, bm }), try std.fmt.allocPrint(aa, "affine_qmm_t_splitk_nax_{s}_gs_{d}_b_{d}_bm{d}_bn64_bk64_wm2_wn2_alN_{s}", .{ ct, gs, bits, bm, al_s }), &fl, &gb);
                            }
                        }
                    }
                    if (has_nax) {
                        for ([_]usize{ 32, 64 }) |bm| for ([_]bool{ false, true }) |al_n| {
                            const fl = [_]metal.Flag{
                                .{ .index = stock.affine_fc_align_n, .value = al_n },
                                .{ .index = stock.affine_fc_align_k, .value = true },
                            };
                            try addRecipe(&recipes, aa, try std.fmt.allocPrint(aa, "affine_gather_qmm_rhs_nax_fc_nt_{s}_bm_{d}_bn_64_bk_64_wm_2_wn_2", .{ ct, bm }), try std.fmt.allocPrint(aa, "affine_gather_qmm_rhs_nax_nt_{s}_gs_{d}_b_{d}_bm_{d}_bn_64_bk_64_wm_2_wn_2_align_N_{c}_align_K_t", .{ ct, gs, bits, bm, @as(u8, if (al_n) 't' else 'n') }), &fl, &gb);
                        };
                        if (gs == 32) {
                            const fl = [_]metal.Flag{
                                .{ .index = stock.affine_fc_align_n, .value = false },
                                .{ .index = stock.affine_fc_align_k, .value = false },
                            };
                            try addRecipe(&recipes, aa, try std.fmt.allocPrint(aa, "affine_gather_qmm_rhs_nax_fc_nt_{s}_bm_32_bn_64_bk_64_wm_2_wn_2", .{ct}), try std.fmt.allocPrint(aa, "affine_gather_qmm_rhs_nax_nt_{s}_gs_{d}_b_{d}_bm_32_bn_64_bk_64_wm_2_wn_2_align_N_n_align_K_n", .{ ct, gs, bits }), &fl, &gb);
                        }
                    } else {
                        for ([_]bool{ false, true }) |al_n| {
                            const fl = [_]metal.Flag{
                                .{ .index = stock.affine_fc_align_n, .value = al_n },
                                .{ .index = stock.affine_fc_align_k, .value = true },
                            };
                            try addRecipe(&recipes, aa, try std.fmt.allocPrint(aa, "affine_gather_qmm_rhs_fc_nt_{s}_bm_16_bn_32_bk_32_wm_1_wn_2", .{ct}), try std.fmt.allocPrint(aa, "affine_gather_qmm_rhs_nt_{s}_gs_{d}_b_{d}_bm_16_bn_32_bk_32_wm_1_wn_2_align_N_{c}_align_K_t", .{ ct, gs, bits, @as(u8, if (al_n) 't' else 'n') }), &fl, &gb);
                        }
                    }
                }
                for (pow2_bits) |bits| {
                    const gbd128 = [_]metal.IntConstant{
                        .{ .index = stock.affine_fc_group, .value = gs },
                        .{ .index = stock.affine_fc_bits, .value = bits },
                        .{ .index = stock.affine_fc_d, .value = 128 },
                    };
                    try addRecipe(&recipes, aa, try std.fmt.allocPrint(aa, "affine_qmv_quad_fc_{s}", .{ct}), try std.fmt.allocPrint(aa, "affine_qmv_quad_{s}_gs_{d}_b_{d}_d_128", .{ ct, gs, bits }), &.{}, &gbd128);
                    if (gs <= 64) {
                        const gbd64 = [_]metal.IntConstant{
                            .{ .index = stock.affine_fc_group, .value = gs },
                            .{ .index = stock.affine_fc_bits, .value = bits },
                            .{ .index = stock.affine_fc_d, .value = 64 },
                        };
                        try addRecipe(&recipes, aa, try std.fmt.allocPrint(aa, "affine_qmv_quad_fc_{s}", .{ct}), try std.fmt.allocPrint(aa, "affine_qmv_quad_{s}_gs_{d}_b_{d}_d_64", .{ ct, gs, bits }), &.{}, &gbd64);
                    }
                }
            }
        }

        const n_workers: usize = @min(std.Thread.getCpuCount() catch 8, 16);
        const report = pipeline_cache.finish(try pipeline_cache.start(recipes.items, n_workers));
        try t_std.expectEqual(@as(usize, 0), report.failed);
    }

    const OpsBuilder = struct {
        fn dequant(comptime group: c_int, comptime bits: c_int) fn (S, []const A) anyerror!A {
            return struct {
                fn f(s: S, in: []const A) !A {
                    var o: A = .{};
                    try mlx.check(mlx.mlx_dequantize(&o, in[0], in[1], in[2], mlx.mlx_optional_int.some(group), mlx.mlx_optional_int.some(bits), "affine", .{}, .{}, s));
                    return o;
                }
            }.f;
        }
        fn checkQuantAllParts(label: []const u8, w_in: A, comptime group: c_int, comptime bits: c_int) !void {
            const was = route.enabled;
            route.enabled = true;
            defer route.enabled = was;
            const gpu = mlx.gpuStream();
            defer _ = mlx.mlx_stream_free(gpu);
            var vecs: [2]V = .{ mlx.mlx_vector_array_new(), mlx.mlx_vector_array_new() };
            defer for (vecs) |v| {
                _ = mlx.mlx_vector_array_free(v);
            };
            var parts: [2][3]A = .{ .{ .{}, .{}, .{} }, .{ .{}, .{}, .{} } };
            defer for (parts) |row| for (row) |arr| {
                if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
            };
            for ([_]S{ gpu, core.stream() }, 0..) |s, which| {
                try mlx.check(mlx.mlx_quantize(&vecs[which], w_in, mlx.mlx_optional_int.some(group), mlx.mlx_optional_int.some(bits), "affine", .{}, s));
                const eval_v = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(eval_v);
                inline for (0..3) |at| {
                    var raw: A = .{};
                    defer _ = mlx.mlx_array_free(raw);
                    try mlx.check(mlx.mlx_vector_array_get(&raw, vecs[which], at));
                    try mlx.check(mlx.mlx_contiguous(&parts[which][at], raw, false, s));
                    _ = mlx.mlx_vector_array_append_value(eval_v, parts[which][at]);
                }
                try mlx.check(mlx.mlx_eval(eval_v));
            }
            inline for (0..3) |at| {
                const ok = blk: {
                    t_std.expect(!core.isOurs(parts[0][at])) catch break :blk false;
                    t_std.expect(core.isOurs(parts[1][at])) catch break :blk false;
                    t_std.expectEqual(mlx.mlx_array_dtype(parts[0][at]), mlx.mlx_array_dtype(parts[1][at])) catch break :blk false;
                    t_std.expectEqualSlices(c_int, mlx.getShape(parts[0][at]), mlx.getShape(parts[1][at])) catch break :blk false;
                    const n = mlx.mlx_array_size(parts[0][at]) * mlx.mlx_array_itemsize(parts[0][at]);
                    if (n > 0) t_std.expectEqualSlices(u8, mlx.mlx_array_data_uint8(parts[0][at]).?[0..n], mlx.mlx_array_data_uint8(parts[1][at]).?[0..n]) catch break :blk false;
                    break :blk true;
                };
                if (!ok) {
                    std.debug.print("{s} part{d}: mismatch\n", .{ label, at });
                    named_failures += 1;
                }
            }
        }
    };

    var name: [128]u8 = undefined;

    // (a) Full quantize + dequantize matrix: {f32, f16, bf16} x {32, 64, 128} x {2, 3, 4, 5, 6, 8} (54 combos).
    var q_vals: [3 * 256]f32 = undefined;
    for (&q_vals, 0..) |*v, i| {
        const g = i / 32;
        const x = @as(f32, @floatFromInt((i * 37 + 11) % 251)) / 251.0;
        v.* = switch (g % 4) {
            0 => x + 0.25,
            1 => -x - 0.5,
            2 => x * 3.0 - 1.5,
            else => 0.0,
        };
    }
    const q_f32 = hostArray(f32, &q_vals, &.{ 3, 256 }, .float32);
    defer _ = mlx.mlx_array_free(q_f32);
    for (quant_dtypes) |dt| {
        const w_in = if (dt == .float32) q_f32 else try castByMlx(q_f32, dt);
        defer if (dt != .float32) {
            _ = mlx.mlx_array_free(w_in);
        };
        inline for (.{ 32, 64, 128 }) |group| inline for (.{ 2, 3, 4, 5, 6, 8 }) |bits| {
            try OpsBuilder.checkQuantAllParts(
                std.fmt.bufPrint(&name, "quantize {s} g{d} b{d}", .{ @tagName(dt), group, bits }) catch "case",
                w_in,
                group,
                bits,
            );
            const wt = try AffineWeight.make(1, 4, 256, bits, group, dt);
            defer wt.free();
            try expectNamed(
                std.fmt.bufPrint(&name, "dequantize {s} g{d} b{d}", .{ @tagName(dt), group, bits }) catch "case",
                OpsBuilder.dequant(group, bits),
                &.{ wt.w, wt.scales, wt.biases },
            );
        };
    }

    // (b) Full quantized_matmul + gather_qmm matrix: {f16, bf16} x {32, 64, 128} x {2, 3, 4, 5, 6, 8} (36 combos).
    const picks6 = try expertIds(6, 4, false);
    defer a.free(picks6);
    const ids48 = try expertIds(48, 4, true);
    defer a.free(ids48);
    const ids256 = try expertIds(256, 4, true);
    defer a.free(ids256);
    const idx_picks6 = hostArray(u32, picks6, &.{ 1, 6 }, .uint32);
    defer _ = mlx.mlx_array_free(idx_picks6);
    const idx_s48 = hostArray(u32, ids48, &.{48}, .uint32);
    defer _ = mlx.mlx_array_free(idx_s48);
    const idx_s256 = hostArray(u32, ids256, &.{256}, .uint32);
    defer _ = mlx.mlx_array_free(idx_s256);

    const m_split = @max(try quantized.vectorLimitHere(512, 64), 33);

    for (matmul_dtypes) |dt| {
        const x_1_512 = try floatArray(512, &.{ 1, 512 }, 4, -2, dt);
        defer _ = mlx.mlx_array_free(x_1_512);
        const x_1_256 = try floatArray(256, &.{ 1, 256 }, 4, -2, dt);
        defer _ = mlx.mlx_array_free(x_1_256);
        const x_1_128 = try floatArray(128, &.{ 1, 128 }, 4, -2, dt);
        defer _ = mlx.mlx_array_free(x_1_128);
        const x_1_64 = try floatArray(64, &.{ 1, 64 }, 4, -2, dt);
        defer _ = mlx.mlx_array_free(x_1_64);
        const x_split = try floatArray(m_split * 512, &.{ @intCast(m_split), 512 }, 4, -2, dt);
        defer _ = mlx.mlx_array_free(x_split);
        const x_bm32 = try floatArray(20 * 128, &.{ 20, 128 }, 4, -2, dt);
        defer _ = mlx.mlx_array_free(x_bm32);
        const x_bm64 = try floatArray(128 * 256, &.{ 128, 256 }, 4, -2, dt);
        defer _ = mlx.mlx_array_free(x_bm64);
        const x_simd = try floatArray(128 * 160, &.{ 128, 160 }, 4, -2, dt);
        defer _ = mlx.mlx_array_free(x_simd);
        const x_g_512 = try floatArray(512, &.{ 1, 1, 1, 512 }, 4, -2, dt);
        defer _ = mlx.mlx_array_free(x_g_512);
        const x_g_256 = try floatArray(256, &.{ 1, 1, 1, 256 }, 4, -2, dt);
        defer _ = mlx.mlx_array_free(x_g_256);
        const x_s48_256 = try floatArray(48 * 256, &.{ 48, 1, 256 }, 4, -2, dt);
        defer _ = mlx.mlx_array_free(x_s48_256);
        const x_s48_96 = try floatArray(48 * 96, &.{ 48, 1, 96 }, 4, -2, dt);
        defer _ = mlx.mlx_array_free(x_s48_96);
        const x_s256_128 = try floatArray(256 * 128, &.{ 256, 1, 128 }, 4, -2, dt);
        defer _ = mlx.mlx_array_free(x_s256_128);
        var x_wide: [4]A = .{ .{}, .{}, .{}, .{} };
        defer for (x_wide) |xw| {
            if (xw.ctx != null) _ = mlx.mlx_array_free(xw);
        };
        for ([_]usize{ 2, 3, 4, 5 }, 0..) |nv, wi| {
            x_wide[wi] = try floatArray(nv * 256, &.{ @intCast(nv), 256 }, 4, -2, dt);
        }

        inline for (.{ 32, 64, 128 }) |group| inline for (.{ 2, 3, 4, 5, 6, 8 }) |bits| {
            // 1. qmv_fast (m=1, k=512, n=64) + split-K aligned (m=m_split, k=512, n=64).
            {
                const wt = try AffineWeight.make(1, 64, 512, bits, group, dt);
                defer wt.free();
                try expectNamed(std.fmt.bufPrint(&name, "qmv_fast {s} g{d} b{d}", .{ @tagName(dt), group, bits }) catch "case", affineProduct(group, bits).product, &.{ x_1_512, wt.w, wt.scales, wt.biases });
                try expectNamedOrCloseNax(std.fmt.bufPrint(&name, "splitk_al {s} g{d} b{d}", .{ @tagName(dt), group, bits }) catch "case", affineProduct(group, bits).product, &.{ x_split, wt.w, wt.scales, wt.biases });
            }
            // 2. split-K unaligned (m=m_split, k=512, n=50).
            {
                const wt = try AffineWeight.make(1, 50, 512, bits, group, dt);
                defer wt.free();
                try expectNamedOrCloseNax(std.fmt.bufPrint(&name, "splitk_un {s} g{d} b{d}", .{ @tagName(dt), group, bits }) catch "case", affineProduct(group, bits).product, &.{ x_split, wt.w, wt.scales, wt.biases });
            }
            // 3. qmv slow: n=5 (< 8 boundary) and n=20 (unaligned > 8).
            for ([_]usize{ 5, 20 }) |n_slow| {
                const wt = try AffineWeight.make(1, n_slow, 256, bits, group, dt);
                defer wt.free();
                try expectNamed(std.fmt.bufPrint(&name, "qmv_slow {s} g{d} b{d} n{d}", .{ @tagName(dt), group, bits, n_slow }) catch "case", affineProduct(group, bits).product, &.{ x_1_256, wt.w, wt.scales, wt.biases });
            }
            // 4. qmv_quad (pow2 bits): D=128 (all groups) and D=64 (groups 32, 64).
            if (bits == 2 or bits == 4 or bits == 8) {
                const wt128 = try AffineWeight.make(1, 64, 128, bits, group, dt);
                defer wt128.free();
                try expectNamed(std.fmt.bufPrint(&name, "qmv_quad128 {s} g{d} b{d}", .{ @tagName(dt), group, bits }) catch "case", affineProduct(group, bits).product, &.{ x_1_128, wt128.w, wt128.scales, wt128.biases });
                if (group <= 64) {
                    const wt64 = try AffineWeight.make(1, 64, 64, bits, group, dt);
                    defer wt64.free();
                    try expectNamed(std.fmt.bufPrint(&name, "qmv_quad64 {s} g{d} b{d}", .{ @tagName(dt), group, bits }) catch "case", affineProduct(group, bits).product, &.{ x_1_64, wt64.w, wt64.scales, wt64.biases });
                }
            }
            // 5. qmv_wide: nv = 2, 3, 4, 5 (aligned n=64 + unaligned n=50 at nv=4).
            {
                const wt_al = try AffineWeight.make(1, 64, 256, bits, group, dt);
                defer wt_al.free();
                for ([_]usize{ 2, 3, 4, 5 }, 0..) |nv, wi| {
                    try expectNamed(std.fmt.bufPrint(&name, "qmv_wide {s} g{d} b{d} nv{d}", .{ @tagName(dt), group, bits, nv }) catch "case", affineProduct(group, bits).product, &.{ x_wide[wi], wt_al.w, wt_al.scales, wt_al.biases });
                }
                const wt_un = try AffineWeight.make(1, 50, 256, bits, group, dt);
                defer wt_un.free();
                try expectNamed(std.fmt.bufPrint(&name, "qmv_wide_un {s} g{d} b{d} nv4", .{ @tagName(dt), group, bits }) catch "case", affineProduct(group, bits).product, &.{ x_wide[2], wt_un.w, wt_un.scales, wt_un.biases });
            }
            // 6. qmm_t_nax bm=32 (m=20, k=128, split=1): aligned n=8256 & unaligned n=8220.
            for ([_]usize{ 8256, 8220 }) |n_bm32| {
                const wt = try AffineWeight.make(1, n_bm32, 128, bits, group, dt);
                defer wt.free();
                try expectNamed(std.fmt.bufPrint(&name, "qmm_bm32 {s} g{d} b{d} n{d}", .{ @tagName(dt), group, bits, n_bm32 }) catch "case", affineProduct(group, bits).product, &.{ x_bm32, wt.w, wt.scales, wt.biases });
            }
            // 7. qmm_t_nax bm=64 (m=128, k=256, split=1): aligned n=4160 & unaligned n=4120.
            for ([_]usize{ 4160, 4120 }) |n_bm64| {
                const wt = try AffineWeight.make(1, n_bm64, 256, bits, group, dt);
                defer wt.free();
                try expectNamed(std.fmt.bufPrint(&name, "qmm_bm64 {s} g{d} b{d} n{d}", .{ @tagName(dt), group, bits, n_bm64 }) catch "case", affineProduct(group, bits).product, &.{ x_bm64, wt.w, wt.scales, wt.biases });
            }
            // 8. SIMD qmm_t on M5 (k=160 % 64 != 0 forces non-NAX path): aligned n=4160 & unaligned n=4140.
            if (group == 32) {
                for ([_]usize{ 4160, 4140 }) |n_simd| {
                    const wt = try AffineWeight.make(1, n_simd, 160, bits, group, dt);
                    defer wt.free();
                    try expectNamed(std.fmt.bufPrint(&name, "qmm_simd {s} g{d} b{d} n{d}", .{ @tagName(dt), group, bits, n_simd }) catch "case", affineProduct(group, bits).product, &.{ x_simd, wt.w, wt.scales, wt.biases });
                }
            }
            // 9. gather_qmv_fast (unsorted) + gather_qmv (unsorted, unaligned).
            {
                const wgf = try AffineWeight.make(4, 64, 512, bits, group, dt);
                defer wgf.free();
                try expectNamed(std.fmt.bufPrint(&name, "gather_qmv_fast {s} g{d} b{d}", .{ @tagName(dt), group, bits }) catch "case", affineGather(group, bits, false).product, &.{ x_g_512, wgf.w, wgf.scales, wgf.biases, idx_picks6 });
                const wgs = try AffineWeight.make(4, 20, 256, bits, group, dt);
                defer wgs.free();
                try expectNamed(std.fmt.bufPrint(&name, "gather_qmv_slow {s} g{d} b{d}", .{ @tagName(dt), group, bits }) catch "case", affineGather(group, bits, false).product, &.{ x_g_256, wgs.w, wgs.scales, wgs.biases, idx_picks6 });
            }
            // 10. gather_qmm_rhs{_nax} sorted: bm=32 (rows=48, e=4) aligned & unaligned N (+ !align_K for gs=32).
            for ([_]usize{ 64, 50 }) |n_g| {
                const wt = try AffineWeight.make(4, n_g, 256, bits, group, dt);
                defer wt.free();
                try expectNamed(std.fmt.bufPrint(&name, "gather_rhs_bm32 {s} g{d} b{d} n{d}", .{ @tagName(dt), group, bits, n_g }) catch "case", affineGather(group, bits, true).product, &.{ x_s48_256, wt.w, wt.scales, wt.biases, idx_s48 });
            }
            if (group == 32) {
                const wt = try AffineWeight.make(4, 50, 96, bits, group, dt);
                defer wt.free();
                try expectNamed(std.fmt.bufPrint(&name, "gather_rhs_bm32_unK {s} g{d} b{d}", .{ @tagName(dt), group, bits }) catch "case", affineGather(group, bits, true).product, &.{ x_s48_96, wt.w, wt.scales, wt.biases, idx_s48 });
            }
            // 11. gather_qmm_rhs{_nax} sorted: bm=64 (rows=256, e=4) aligned & unaligned N.
            for ([_]usize{ 64, 50 }) |n_g| {
                const wt = try AffineWeight.make(4, n_g, 128, bits, group, dt);
                defer wt.free();
                try expectNamed(std.fmt.bufPrint(&name, "gather_rhs_bm64 {s} g{d} b{d} n{d}", .{ @tagName(dt), group, bits, n_g }) catch "case", affineGather(group, bits, true).product, &.{ x_s256_128, wt.w, wt.scales, wt.biases, idx_s256 });
            }
        };
    }
    try t_std.expectEqual(@as(usize, 0), named_failures);
}

test "engine affine FC full matrix matches MLX (f16, f32 quant/dequant, bits 2..8, groups 32/64/128, qmm plans, and gather_qmm)" {
    try checkAffineFcFullMatrix(&.{ .float32, .float16 }, &.{.float16});
}

test "engine affine FC full matrix matches MLX (bf16, bits 2..8, groups 32/64/128, qmm plans, and gather_qmm)" {
    try checkAffineFcFullMatrix(&.{.bfloat16}, &.{.bfloat16});
}

test "engine affine FC SIMD non-NAX kernels (qmm_t and gather_qmm_rhs) match f32 reference across all dtypes, bits, groups, and alignments" {
    try mlx.requireGpu();
    const testing = std.testing;
    const metal = @import("../metal.zig");
    const matmul = @import("matmul.zig");
    const manifest = @import("../pipeline_manifest.zig");
    const pipeline_cache = @import("pipeline_cache.zig");
    const non_nax: matmul.Gpu = .{ .class = .d, .gen = 15, .nax = false, .tf32 = false };

    // Pre-specialize all SIMD affine FC PSOs in parallel across CPU cores so cold Metal shards do not serialize 216 compiles.
    {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const aa = arena.allocator();
        var recipes: std.ArrayList(manifest.Recipe) = .empty;
        for ([_][]const u8{ "float16_t", "bfloat16_t" }) |ct| {
            for ([_]i32{ 32, 64, 128 }) |gs| for ([_]i32{ 2, 3, 4, 5, 6, 8 }) |bits| {
                const gb = try aa.dupe(metal.IntConstant, &.{
                    .{ .index = stock.affine_fc_group, .value = gs },
                    .{ .index = stock.affine_fc_bits, .value = bits },
                });
                try recipes.append(aa, .{ .kind = .stock_flags, .function = try std.fmt.allocPrint(aa, "affine_quantize_fc_{s}", .{ct}), .key = try std.fmt.allocPrint(aa, "affine_quantize_{s}_gs_{d}_b_{d}", .{ ct, gs, bits }), .ints = gb });
                try recipes.append(aa, .{ .kind = .stock_flags, .function = try std.fmt.allocPrint(aa, "affine_dequantize_fc_{s}", .{ct}), .key = try std.fmt.allocPrint(aa, "affine_dequantize_{s}_gs_{d}_b_{d}", .{ ct, gs, bits }), .ints = gb });
                for ([_]bool{ false, true }) |al| {
                    const fl = try aa.dupe(metal.Flag, &.{.{ .index = stock.affine_fc_aligned, .value = al }});
                    try recipes.append(aa, .{ .kind = .stock_flags, .function = try std.fmt.allocPrint(aa, "affine_qmm_t_fc_{s}", .{ct}), .key = try std.fmt.allocPrint(aa, "affine_qmm_t_{s}_gs_{d}_b_{d}_alN_{s}", .{ ct, gs, bits, if (al) "true" else "false" }), .flags = fl, .ints = gb });
                    const fl_g = try aa.dupe(metal.Flag, &.{
                        .{ .index = stock.affine_fc_align_n, .value = al },
                        .{ .index = stock.affine_fc_align_k, .value = true },
                    });
                    try recipes.append(aa, .{ .kind = .stock_flags, .function = try std.fmt.allocPrint(aa, "affine_gather_qmm_rhs_fc_nt_{s}_bm_16_bn_32_bk_32_wm_1_wn_2", .{ct}), .key = try std.fmt.allocPrint(aa, "affine_gather_qmm_rhs_nt_{s}_gs_{d}_b_{d}_bm_16_bn_32_bk_32_wm_1_wn_2_align_N_{c}_align_K_t", .{ ct, gs, bits, @as(u8, if (al) 't' else 'n') }), .flags = fl_g, .ints = gb });
                }
            };
        }
        const n_workers: usize = @min(std.Thread.getCpuCount() catch 8, 16);
        const report = pipeline_cache.finish(try pipeline_cache.start(recipes.items, n_workers));
        try testing.expectEqual(@as(usize, 0), report.failed);
    }

    const k: usize = 128;
    const m_qmm: usize = 64;
    const m_g: usize = 40;
    const e: usize = 4;

    var x_f32: [m_qmm * k]f32 = undefined;
    for (&x_f32, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + 5) % 17)) - 8)) * 0.25;
    const x_qmm_f32 = try core.fromHost(std.mem.sliceAsBytes(&x_f32), .float32, &.{ @intCast(m_qmm), @intCast(k) });
    defer core.release(x_qmm_f32);
    const x_g_f32 = try core.fromHost(std.mem.sliceAsBytes(x_f32[0 .. m_g * k]), .float32, &.{ @intCast(m_g), @intCast(k) });
    defer core.release(x_g_f32);

    var ids_host: [m_g]u32 = undefined;
    for (&ids_host, 0..) |*v, i| v.* = @intCast(i * e / m_g);
    const idx_t = try core.fromHost(std.mem.sliceAsBytes(&ids_host), .uint32, &.{@intCast(m_g)});
    defer core.release(idx_t);

    for ([_]core.Dtype{ .float16, .bfloat16 }) |dt| {
        const rtol: f32 = if (dt == .bfloat16) 0.015 else 0.003;
        const x_qmm = try ops.astype(x_qmm_f32, dt);
        defer core.release(x_qmm);
        const x_qmm_r = try ops.astype(x_qmm, .float32);
        defer core.release(x_qmm_r);
        const x_g_2d = try ops.astype(x_g_f32, dt);
        defer core.release(x_g_2d);
        const x_g_3d = try ops.reshape(x_g_2d, &.{ @intCast(m_g), 1, @intCast(k) });
        defer core.release(x_g_3d);
        const x_g_r = try ops.astype(x_g_2d, .float32);
        defer core.release(x_g_r);
        const xgf: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(x_g_r)));

        // 1. SIMD affine_qmm_t_fc (nax=false, m=64, n in {4160, 4140} => split=1, aligned & unaligned N).
        for ([_]usize{ 4160, 4140 }) |n_qmm| {
            const w_src = try testing.allocator.alloc(f32, n_qmm * k);
            defer testing.allocator.free(w_src);
            for (w_src, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 29 + 7) % 31)) - 15)) * 0.125;
            const wf32 = try core.fromHost(std.mem.sliceAsBytes(w_src), .float32, &.{ @intCast(n_qmm), @intCast(k) });
            defer core.release(wf32);
            const wdt = try ops.astype(wf32, dt);
            defer core.release(wdt);

            for ([_]usize{ 32, 64, 128 }) |group| for ([_]usize{ 2, 3, 4, 5, 6, 8 }) |bits| {
                const q2 = try stock.quantize(wdt, group, bits);
                defer for (q2) |t| core.release(t);
                const got_t = try quantized.quantizedMatmulForGpu(x_qmm, q2[0], q2[1], q2[2], .affine, group, bits, non_nax);
                defer core.release(got_t);
                const got_f32 = try ops.astype(got_t, .float32);
                defer core.release(got_f32);
                const deq2 = try stock.dequantize(q2[0], q2[1], q2[2], group, bits, .affine, null, .float32);
                defer core.release(deq2);
                const deq2_t = try ops.transpose(deq2, &.{ 1, 0 });
                defer core.release(deq2_t);
                const exact = matmul.exactF32();
                defer exact.end();
                const ref_t = try matmul.matmul(x_qmm_r, deq2_t);
                defer core.release(ref_t);
                const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(got_f32)));
                const want: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(ref_t)));
                try testing.expectEqual(want.len, got.len);
                for (want, got, 0..) |w, g, idx| {
                    const limit = 1e-2 + rtol * @abs(w);
                    errdefer std.debug.print("SIMD qmm_t dt={s} g={d} b={d} n={d} idx={d}: got={d} want={d}\n", .{ @tagName(dt), group, bits, n_qmm, idx, g, w });
                    try testing.expect(@abs(g - w) <= limit);
                }
            };
        }

        // 2. SIMD affine_gather_qmm_rhs_fc_nt (nax=false, rows=40, e=4, n in {64, 50}, sorted).
        for ([_]usize{ 64, 50 }) |n_g| {
            const w_src = try testing.allocator.alloc(f32, e * n_g * k);
            defer testing.allocator.free(w_src);
            for (w_src, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 29 + 7) % 31)) - 15)) * 0.125;
            const wf32 = try core.fromHost(std.mem.sliceAsBytes(w_src), .float32, &.{ @intCast(e), @intCast(n_g), @intCast(k) });
            defer core.release(wf32);
            const wdt = try ops.astype(wf32, dt);
            defer core.release(wdt);

            for ([_]usize{ 32, 64, 128 }) |group| for ([_]usize{ 2, 3, 4, 5, 6, 8 }) |bits| {
                const q3 = try stock.quantize(wdt, group, bits);
                defer for (q3) |t| core.release(t);
                const deq3 = try stock.dequantize(q3[0], q3[1], q3[2], group, bits, .affine, null, .float32);
                defer core.release(deq3);
                const wf: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(deq3)));

                const got_t = try quantized.gatherQmmForGpu(x_g_3d, q3[0], q3[1], q3[2], null, idx_t, .affine, group, bits, true, non_nax);
                defer core.release(got_t);
                const got_f32 = try ops.astype(got_t, .float32);
                defer core.release(got_f32);
                const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(got_f32)));
                for (0..m_g) |row| {
                    const exp = ids_host[row];
                    for (0..n_g) |col| {
                        var acc: f32 = 0;
                        for (0..k) |kk| acc += xgf[row * k + kk] * wf[(exp * n_g + col) * k + kk];
                        const g = got[row * n_g + col];
                        const limit = 1e-2 + rtol * @abs(acc);
                        errdefer std.debug.print("SIMD gather_qmm_rhs dt={s} g={d} b={d} n={d} ({d},{d}): got={d} want={d}\n", .{ @tagName(dt), group, bits, n_g, row, col, g, acc });
                        try testing.expect(@abs(g - acc) <= limit);
                    }
                }
            };
        }
    }
}

test "engine affine FC edge cases: qmv_quad D=128 sequential associativity, extreme odd N/M/K tails, and M1-M2 multi-row qmv" {
    try mlx.requireGpu();
    const testing = std.testing;
    const matmul = @import("matmul.zig");
    const a = testing.allocator;
    named_failures = 0;
    var name: [128]u8 = undefined;

    {
        var batch = try SameBatch.init();
        defer batch.deinit(a);
        // (a) qmv_quad D=128 sequential f32 summation order (under -fno-fast-math, splitting 0..15 + 16..31
        //     deviates from MLX's sequential left-to-right loop when lane 0 carries 4096.0 + 16 * 2^-14 and
        //     lane 1 cancels -4096.0) AND unaligned N in {1, 3, 5, 7, 17, 63, 65}.
        {
            var x_assoc: [128]f32 = @splat(0.0);
            x_assoc[0] = 4096.0;
            for (16..32) |i| x_assoc[i] = 1.0 / 16384.0; // 2^-14: exact normal f16 & bf16, 4*2^-14 = half-ULP of 4096.0f
            x_assoc[32] = -4096.0;
            const x_assoc_f32 = hostArray(f32, &x_assoc, &.{ 1, 128 }, .float32);
            defer _ = mlx.mlx_array_free(x_assoc_f32);

            for ([_]mlx.mlx_dtype{ .float16, .bfloat16 }) |dt| {
                const x_dt = try castByMlx(x_assoc_f32, dt);
                defer _ = mlx.mlx_array_free(x_dt);
                inline for (.{ 32, 64, 128 }) |group| {
                    const n_quad: usize = 7;
                    const ng = n_quad * (128 / group);
                    const zeros_f = try a.alloc(f32, ng);
                    defer a.free(zeros_f);
                    @memset(zeros_f, 0.0);
                    const ones_f = try a.alloc(f32, ng);
                    defer a.free(ones_f);
                    @memset(ones_f, 1.0);
                    const z_f32 = hostArray(f32, zeros_f, &.{ @intCast(n_quad), @intCast(128 / group) }, .float32);
                    defer _ = mlx.mlx_array_free(z_f32);
                    const o_f32 = hostArray(f32, ones_f, &.{ @intCast(n_quad), @intCast(128 / group) }, .float32);
                    defer _ = mlx.mlx_array_free(o_f32);
                    const z_dt = try castByMlx(z_f32, dt);
                    defer _ = mlx.mlx_array_free(z_dt);
                    const o_dt = try castByMlx(o_f32, dt);
                    defer _ = mlx.mlx_array_free(o_dt);

                    inline for (.{ 2, 4, 8 }) |bits| {
                        // Test both bias-sum cancellation (scales=0, biases=1) and qdot-accum cancellation (scales=1, biases=0, q=1).
                        const w_words = n_quad * 128 * bits / 32;
                        const w_ones = try a.alloc(u32, w_words);
                        defer a.free(w_ones);
                        const code_word: u32 = switch (bits) {
                            2 => 0x5555_5555,
                            4 => 0x1111_1111,
                            8 => 0x0101_0101,
                            else => unreachable,
                        };
                        @memset(w_ones, code_word);
                        const w_arr = hostArray(u32, w_ones, &.{ @intCast(n_quad), @intCast(128 * bits / 32) }, .uint32);
                        defer _ = mlx.mlx_array_free(w_arr);

                        try batch.add(a, std.fmt.bufPrint(&name, "qmv_quad128_sum_assoc {s} g{d} b{d}", .{ @tagName(dt), group, bits }) catch "case", affineProduct(group, bits).product, &.{ x_dt, w_arr, z_dt, o_dt });
                        try batch.add(a, std.fmt.bufPrint(&name, "qmv_quad128_acc_assoc {s} g{d} b{d}", .{ @tagName(dt), group, bits }) catch "case", affineProduct(group, bits).product, &.{ x_dt, w_arr, o_dt, z_dt });
                    }
                }
                try batch.flush(true);
            }
        }

        // (b) Extreme unaligned N in {1, 3, 5, 7, 17, 63, 65} and odd M in {1, 2, 3, 5, 17, 31, 33, 63, 65}
        //     + K=32 sub-block qmv in 3/5/6-bit.
        const odd_ms = [_]usize{ 1, 2, 3, 5, 17, 31, 33, 63, 65 };
        for ([_]mlx.mlx_dtype{ .float16, .bfloat16 }) |dt| {
            const x1_128 = try floatArray(128, &.{ 1, 128 }, 4, -2, dt);
            defer _ = mlx.mlx_array_free(x1_128);
            const x1_64 = try floatArray(64, &.{ 1, 64 }, 4, -2, dt);
            defer _ = mlx.mlx_array_free(x1_64);
            const x1_32 = try floatArray(32, &.{ 1, 32 }, 4, -2, dt);
            defer _ = mlx.mlx_array_free(x1_32);

            // Unaligned N across qmv_quad (D=64/128) and qmv_slow (K=32, 3/5/6-bit).
            for ([_]usize{ 1, 3, 5, 7, 17, 63, 65 }) |n_odd| {
                inline for (.{ 2, 4, 8 }) |bits| {
                    const wt128 = try AffineWeight.make(1, n_odd, 128, bits, 64, dt);
                    defer wt128.free();
                    try batch.add(a, std.fmt.bufPrint(&name, "qmv_quad128_odd {s} b{d} n{d}", .{ @tagName(dt), bits, n_odd }) catch "case", affineProduct(64, bits).product, &.{ x1_128, wt128.w, wt128.scales, wt128.biases });
                    const wt64 = try AffineWeight.make(1, n_odd, 64, bits, 32, dt);
                    defer wt64.free();
                    try batch.add(a, std.fmt.bufPrint(&name, "qmv_quad64_odd {s} b{d} n{d}", .{ @tagName(dt), bits, n_odd }) catch "case", affineProduct(32, bits).product, &.{ x1_64, wt64.w, wt64.scales, wt64.biases });
                }
                inline for (.{ 3, 5, 6 }) |bits| {
                    const wt32 = try AffineWeight.make(1, n_odd, 32, bits, 32, dt);
                    defer wt32.free();
                    try batch.add(a, std.fmt.bufPrint(&name, "qmv_k32_odd {s} b{d} n{d}", .{ @tagName(dt), bits, n_odd }) catch "case", affineProduct(32, bits).product, &.{ x1_32, wt32.w, wt32.scales, wt32.biases });
                }
            }
            try batch.flush(true);

            var xms: [odd_ms.len]A = undefined;
            var xms_made: usize = 0;
            defer for (xms[0..xms_made]) |xm| {
                _ = mlx.mlx_array_free(xm);
            };
            for (odd_ms, 0..) |m_odd, mi| {
                xms[mi] = try floatArray(m_odd * 128, &.{ @intCast(m_odd), 128 }, 4, -2, dt);
                xms_made += 1;
            }
            // Odd M in {1, 2, 3, 5, 17, 31, 33, 63, 65} with odd N in {1, 7, 63, 65} across qmv / qmv_wide / splitk / qmm_t{_nax}.
            for ([_]usize{ 1, 7, 63, 65 }) |n_odd| {
                inline for (.{ 3, 4, 5, 6 }) |bits| {
                    const wt = try AffineWeight.make(1, n_odd, 128, bits, 64, dt);
                    defer wt.free();
                    for (odd_ms, 0..) |m_odd, mi| {
                        try batch.add(a, std.fmt.bufPrint(&name, "odd_mn {s} b{d} m{d} n{d}", .{ @tagName(dt), bits, m_odd, n_odd }) catch "case", affineProduct(64, bits).product, &.{ xms[mi], wt.w, wt.scales, wt.biases });
                    }
                }
                try batch.flushCloseNax(true);
            }
            // Also verify 4-way split-K (group=32, k=128, m=33, n=65, bits=6): bit-exact on SIMD, close on NAX split-K.
            {
                const wt = try AffineWeight.make(1, 65, 128, 6, 32, dt);
                defer wt.free();
                try batch.add(a, std.fmt.bufPrint(&name, "splitk_g32_b6 {s} m33 n65", .{@tagName(dt)}) catch "case", affineProduct(32, 6).product, &.{ xms[6], wt.w, wt.scales, wt.biases });
                try batch.flushCloseNax(true);
            }
        }
        try t_std.expectEqual(@as(usize, 0), named_failures);
    }

    // (c) K=32 (!align_K, K_it=0, k_remain=32) gather_qmm_rhs{_nax} with odd N in {1, 7, 63, 65} across all
    //     bits {2, 3, 4, 5, 6, 8} on both native (NAX) and forced SIMD GPUs, verified against exact f32 reference
    //     (upstream MLX's QuantizedBlockLoader::load_safe omits the bj >= src_tile_dim.x guard and reads 1 element
    //     past scales/biases on the last row of the last expert, whereas QuantizedBlockLoaderFC guards both axes).
    {
        const m_k32: usize = 32;
        const e_k32: usize = 4;
        const k_32: usize = 32;
        var x32_f32: [m_k32 * k_32]f32 = undefined;
        for (&x32_f32, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + 5) % 17)) - 8)) * 0.25;
        const x32_host = try core.fromHost(std.mem.sliceAsBytes(&x32_f32), .float32, &.{ @intCast(m_k32), @intCast(k_32) });
        defer core.release(x32_host);
        var ids32_host: [m_k32]u32 = undefined;
        for (&ids32_host, 0..) |*v, i| v.* = @intCast(i * e_k32 / m_k32);
        const idx32_t = try core.fromHost(std.mem.sliceAsBytes(&ids32_host), .uint32, &.{@intCast(m_k32)});
        defer core.release(idx32_t);
        const native_gpu = try matmul.gpu();
        const simd_gpu: matmul.Gpu = .{ .class = .d, .gen = 15, .nax = false, .tf32 = false };

        for ([_]core.Dtype{ .float16, .bfloat16 }) |dt| {
            const rtol: f32 = if (dt == .bfloat16) 0.015 else 0.003;
            const x2d = try ops.astype(x32_host, dt);
            defer core.release(x2d);
            const x3d = try ops.reshape(x2d, &.{ @intCast(m_k32), 1, @intCast(k_32) });
            defer core.release(x3d);
            const xr = try ops.astype(x2d, .float32);
            defer core.release(xr);
            const xf: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(xr)));

            for ([_]usize{ 1, 7, 63, 65 }) |n_odd| {
                const w_src = try testing.allocator.alloc(f32, e_k32 * n_odd * k_32);
                defer testing.allocator.free(w_src);
                for (w_src, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 29 + 7) % 31)) - 15)) * 0.125;
                const wf32 = try core.fromHost(std.mem.sliceAsBytes(w_src), .float32, &.{ @intCast(e_k32), @intCast(n_odd), @intCast(k_32) });
                defer core.release(wf32);
                const wdt = try ops.astype(wf32, dt);
                defer core.release(wdt);

                for ([_]usize{ 2, 3, 4, 5, 6, 8 }) |bits| {
                    const q3 = try stock.quantize(wdt, 32, bits);
                    defer for (q3) |t| core.release(t);
                    const deq3 = try stock.dequantize(q3[0], q3[1], q3[2], 32, bits, .affine, null, .float32);
                    defer core.release(deq3);
                    const wf: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(deq3)));

                    for ([_]matmul.Gpu{ native_gpu, simd_gpu }) |gpu_cfg| {
                        const got_t = try quantized.gatherQmmForGpu(x3d, q3[0], q3[1], q3[2], null, idx32_t, .affine, 32, bits, true, gpu_cfg);
                        defer core.release(got_t);
                        const got_f32 = try ops.astype(got_t, .float32);
                        defer core.release(got_f32);
                        const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(got_f32)));
                        for (0..m_k32) |row| {
                            const exp = ids32_host[row];
                            for (0..n_odd) |col| {
                                var acc: f32 = 0;
                                for (0..k_32) |kk| acc += xf[row * k_32 + kk] * wf[(exp * n_odd + col) * k_32 + kk];
                                const g = got[row * n_odd + col];
                                try testing.expect(!std.math.isNan(g));
                                const limit = 1e-2 + rtol * @abs(acc);
                                errdefer std.debug.print("gather_rhs_k32 nax={} dt={s} b={d} n={d} ({d},{d}): got={d} want={d}\n", .{ gpu_cfg.nax, @tagName(dt), bits, n_odd, row, col, g, acc });
                                try testing.expect(@abs(g - acc) <= limit);
                            }
                        }
                    }
                }
            }
        }
    }

    // (d) Forced M1/M2 non-NAX GPU (gen=13, nax=false): multi-row qmv_fast & qmv (m=5) + odd-tail SIMD qmm_t (split=1 via k=32).
    const m1_gpu: matmul.Gpu = .{ .class = .g, .gen = 13, .nax = false, .tf32 = false };
    for ([_]core.Dtype{ .float16, .bfloat16 }) |dt| {
        const rtol: f32 = if (dt == .bfloat16) 0.015 else 0.003;
        // Multi-row qmv_fast (n=64, k=512, m=5), qmv_slow (n=1/7, k=96, m=5), and SIMD qmm_t (m=33/65, n=1/7/65, k=32 => split=1).
        for ([_]struct { m: usize, n: usize, k: usize }{
            .{ .m = 5, .n = 64, .k = 512 },
            .{ .m = 5, .n = 1, .k = 96 },
            .{ .m = 5, .n = 7, .k = 96 },
            .{ .m = 33, .n = 65, .k = 32 },
            .{ .m = 65, .n = 1, .k = 32 },
            .{ .m = 65, .n = 7, .k = 32 },
        }) |sh| {
            const x_src = try testing.allocator.alloc(f32, sh.m * sh.k);
            defer testing.allocator.free(x_src);
            for (x_src, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + 5) % 17)) - 8)) * 0.25;
            const xf32 = try core.fromHost(std.mem.sliceAsBytes(x_src), .float32, &.{ @intCast(sh.m), @intCast(sh.k) });
            defer core.release(xf32);
            const xdt = try ops.astype(xf32, dt);
            defer core.release(xdt);
            const xr = try ops.astype(xdt, .float32);
            defer core.release(xr);

            const w_src = try testing.allocator.alloc(f32, sh.n * sh.k);
            defer testing.allocator.free(w_src);
            for (w_src, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 29 + 7) % 31)) - 15)) * 0.125;
            const wf32 = try core.fromHost(std.mem.sliceAsBytes(w_src), .float32, &.{ @intCast(sh.n), @intCast(sh.k) });
            defer core.release(wf32);
            const wdt = try ops.astype(wf32, dt);
            defer core.release(wdt);

            for ([_]usize{ 3, 5, 6 }) |bits| {
                const q = try stock.quantize(wdt, 32, bits);
                defer for (q) |t| core.release(t);
                const got_t = try quantized.quantizedMatmulForGpu(xdt, q[0], q[1], q[2], .affine, 32, bits, m1_gpu);
                defer core.release(got_t);
                const got_f32 = try ops.astype(got_t, .float32);
                defer core.release(got_f32);
                const deq = try stock.dequantize(q[0], q[1], q[2], 32, bits, .affine, null, .float32);
                defer core.release(deq);
                const deq_t = try ops.transpose(deq, &.{ 1, 0 });
                defer core.release(deq_t);
                const exact = matmul.exactF32();
                defer exact.end();
                const ref_t = try matmul.matmul(xr, deq_t);
                defer core.release(ref_t);
                const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(got_f32)));
                const want: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(ref_t)));
                try testing.expectEqual(want.len, got.len);
                for (want, got, 0..) |w, g, idx| {
                    const limit = 1e-2 + rtol * @abs(w);
                    errdefer std.debug.print("M1 SIMD dt={s} b={d} m={d} n={d} k={d} idx={d}: got={d} want={d}\n", .{ @tagName(dt), bits, sh.m, sh.n, sh.k, idx, g, w });
                    try testing.expect(@abs(g - w) <= limit);
                }
            }
        }
    }
}

test "matmul: the TF32 reading takes no armed fault, which the call under test is owed" {
    try mlx.requireGpu();
    const matmul = @import("matmul.zig");
    const was = matmul.tf32_known;
    defer matmul.tf32_known = was;
    const first = try matmul.gpu();
    matmul.tf32_known = null;
    mlx.fault.arm(1);
    defer mlx.fault.disarm();
    const again = try matmul.gpu();
    try std.testing.expect(!mlx.fault.didFire());
    try std.testing.expectEqual(first.tf32, again.tf32);
}

test "matmul: under a plan, split-K asks its partials at their most partitions whatever the product's sizes, so the largest product a probe records holds every smaller one" {
    try mlx.requireGpu();
    const Ops = @import("../mlx_ops.zig").Ops;
    const plan = @import("plan/plan_api.zig");
    const al = std.testing.allocator;
    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = route.stream();
    const scope = route.enter(es);
    defer scope.end();
    const exact = @import("matmul.zig").exactF32();
    defer exact.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    // A latent's score product, 64 heads of 512 against the keys: split-K while the keys stay within the latent's width,
    // its partition count stepping with the key tiles (8 at 96 keys, 2 at 512).
    const q = try o.zeros(&.{ 64, 512 }, .float32);
    for ([_]c_int{ 96, 512 }) |keys| {
        const c = try o.zeros(&.{ 512, keys }, .float32);
        var rec = plan.Recorder.begin(al);
        defer rec.deinit();
        var driver: plan.Driver = .{ .gpa = al };
        defer driver.deinit();
        {
            try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
            defer core.endRecording() catch {};
            var y = mlx.mlx_array_new();
            try mlx.check(route.mlx_matmul(&y, q, c, es));
            _ = mlx.mlx_array_free(y);
        }
        var most: u64 = 0;
        for (rec.asks.items) |as| {
            most = @max(most, as.bytes);
        }
        try std.testing.expectEqual(32 * 64 * @as(u64, @intCast(keys)) * 4, most);
    }
}

test "matmul: under a plan, NAX split-K asks its partials at no fewer partitions than a smaller inner axis takes" {
    try mlx.requireGpu();
    if (!(try @import("matmul.zig").gpu()).nax) return error.SkipZigTest;
    const Ops = @import("../mlx_ops.zig").Ops;
    const plan = @import("plan/plan_api.zig");
    const al = std.testing.allocator;
    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = route.stream();
    const scope = route.enter(es);
    defer scope.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    // An inner axis of 513 takes 3 parts (an odd axis to 1,024 halves into 3), one of 514 to 8,192 takes 2, then
    // one a part as the GPU class cuts it: under a plan, at least 3.
    const mm = @import("matmul.zig");
    const class = (try mm.gpu()).class;
    for ([_]c_int{ 513, 514, 4097, 13000 }) |k| {
        const tp = mm.splitKNaxTileFor(class, 64, 96, @intCast(k));
        const parts: u64 = @max((@as(usize, @intCast(k)) + tp.part_size - 1) / tp.part_size, tp.plan_parts_least);
        const case = .{ .k = k, .parts = parts };
        const q = try o.zeros(&.{ 64, case.k }, .bfloat16);
        const c = try o.zeros(&.{ case.k, 96 }, .bfloat16);
        var rec = plan.Recorder.begin(al);
        defer rec.deinit();
        var driver: plan.Driver = .{ .gpa = al };
        defer driver.deinit();
        {
            try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
            defer core.endRecording() catch {};
            var y = mlx.mlx_array_new();
            try mlx.check(route.mlx_matmul(&y, q, c, es));
            _ = mlx.mlx_array_free(y);
        }
        var most: u64 = 0;
        for (rec.asks.items) |as| {
            most = @max(most, as.bytes);
        }
        try std.testing.expectEqual(case.parts * 64 * 96 * 4, most);
    }
}

test "matmul: matmulInto validates dst shape and aliasing, and matches matmul's dot path at 1x1" {
    try mlx.requireGpu();
    const Ops = @import("../mlx_ops.zig").Ops;
    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = route.stream();
    const scope = route.enter(es);
    defer scope.end();

    var o: Ops = .{ .s = es };
    defer o.deinit();

    {
        const a = try o.zeros(&.{ 2, 16 }, .float32);
        const b = try o.zeros(&.{ 16, 8 }, .float32);
        const buf = try o.zeros(&.{ 8, 2 }, .float32);
        try std.testing.expectError(error.MlxError, mlx.check(route.matmulInto(a, b, try o.transpose(buf, &.{ 1, 0 }))));
        mlx.checkError() catch {};
        try std.testing.expectError(error.MlxError, mlx.check(route.matmulInto(a, b, try o.zeros(&.{ 2, 8 }, .bfloat16))));
        mlx.checkError() catch {};
        try std.testing.expectError(error.MlxError, mlx.check(route.matmulInto(a, b, try o.zeros(&.{ 8, 2 }, .float32))));
        mlx.checkError() catch {};
        try std.testing.expectError(error.MlxError, mlx.check(route.matmulInto(a, b, try o.zeros(&.{16}, .float32))));
        mlx.checkError() catch {};
    }

    {
        const a = try o.zeros(&.{ 16, 16 }, .float32);
        const b = try o.zeros(&.{ 16, 16 }, .float32);
        try std.testing.expectError(error.MlxError, mlx.check(route.matmulInto(a, b, a)));
        mlx.checkError() catch {};
        try std.testing.expectError(error.MlxError, mlx.check(route.matmulInto(a, b, b)));
        mlx.checkError() catch {};
    }

    {
        const a = try o.zeros(&.{ 4, 1, 16 }, .float32);
        const b = try o.zeros(&.{ 16, 8 }, .float32);
        const dst = try o.slot();
        try mlx.check(route.freshArray(dst, &.{ 4, 1, 8 }, .float32));
        try mlx.check(route.matmulInto(a, b, dst.*));
        try mlx.check(mlx.mlx_array_eval(dst.*));
    }

    {
        const n = 4096;
        const av = try std.testing.allocator.alloc(f32, n);
        defer std.testing.allocator.free(av);
        const bv = try std.testing.allocator.alloc(f32, n);
        defer std.testing.allocator.free(bv);
        var prng = std.Random.DefaultPrng.init(0x1234);
        for (av, bv) |*x, *y| {
            x.* = prng.random().floatNorm(f32);
            y.* = prng.random().floatNorm(f32);
        }
        const a = try o.own(mlx.mlx_array_new_data(av.ptr, &[_]c_int{ 1, n }, 2, .float32));
        const b = try o.own(mlx.mlx_array_new_data(bv.ptr, &[_]c_int{ n, 1 }, 2, .float32));
        const want = try o.binary(.mm, a, b);
        const dst = try o.slot();
        try mlx.check(route.freshArray(dst, &.{ 1, 1 }, .float32));
        try mlx.check(route.matmulInto(a, b, dst.*));
        try mlx.check(mlx.mlx_array_eval(want));
        try mlx.check(mlx.mlx_array_eval(dst.*));
        const wf = mlx.mlx_array_data_float32(want).?[0..1];
        const gf = mlx.mlx_array_data_float32(dst.*).?[0..1];
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(wf), std.mem.sliceAsBytes(gf));
    }
}

test "engine: reduce all and strided survive tight pool budget trim and 8D shapes" {
    try mlx.requireGpu();
    const t = std.testing;
    const reduce_mod = @import("reduce.zig");

    // 1. Two-pass reduce.all (> 4096 elems) under tight budget that forces pool trim between passes.
    const n = 8192;
    const vals = try t.allocator.alloc(f32, n);
    defer t.allocator.free(vals);
    var want_sum: f32 = 0;
    for (vals, 0..) |*v, i| {
        v.* = @floatFromInt((i % 7) + 1);
        want_sum += v.*;
    }
    const x = try core.fromHost(std.mem.sliceAsBytes(vals), .float32, &.{n});
    defer core.release(x);
    const out_all = try core.fresh(.float32, &.{});
    defer core.release(out_all);

    const saved = core.uncapped();
    defer {
        _ = core.uncapped();
        core.capped(saved);
    }
    try core.budget(64 * 1024);
    try reduce_mod.all(.sum, x, out_all);
    const got_all = @as([]const f32, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(out_all))))[0];
    try t.expectApproxEqAbs(want_sum, got_all, 1e-2);

    // 2. 8-D strided reduction (including 2-pass over inner 4096) must not fail TensorShape when allocating parts.
    const x8 = try core.fromHost(std.mem.sliceAsBytes(vals), .float32, &.{ 1, 1, 1, 1, 1, 1, 4096, 2 });
    defer core.release(x8);
    const out8 = try core.fresh(.float32, &.{ 1, 1, 1, 1, 1, 1, 2 });
    defer core.release(out8);
    try reduce_mod.strided(.sum, x8, out8, 6);
    const got8 = @as([]const f32, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(out8))));
    var want_even: f32 = 0;
    var want_odd: f32 = 0;
    for (0..4096) |r| {
        want_even += vals[r * 2];
        want_odd += vals[r * 2 + 1];
    }
    try t.expectApproxEqAbs(want_even, got8[0], 1e-2);
    try t.expectApproxEqAbs(want_odd, got8[1], 1e-2);
}

test "engine: non-causal attention handles q_len greater than k_len and causal rejects it" {
    try mlx.requireGpu();
    const t = std.testing;
    const vals = ramp(f32, 1 * 4 * 16 * 64, 2, -1);
    const q32 = hostArray(f32, vals[0 .. 4 * 16 * 64], &.{ 1, 4, 16, 64 }, .float32);
    defer _ = mlx.mlx_array_free(q32);
    const k32 = hostArray(f32, vals[13 .. 13 + 4 * 8 * 64], &.{ 1, 4, 8, 64 }, .float32);
    defer _ = mlx.mlx_array_free(k32);
    const v32 = hostArray(f32, vals[29 .. 29 + 4 * 8 * 64], &.{ 1, 4, 8, 64 }, .float32);
    defer _ = mlx.mlx_array_free(v32);
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    var q: A = .{};
    defer _ = mlx.mlx_array_free(q);
    var k: A = .{};
    defer _ = mlx.mlx_array_free(k);
    var v: A = .{};
    defer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_astype(&q, q32, .bfloat16, gpu));
    try mlx.check(mlx.mlx_astype(&k, k32, .bfloat16, gpu));
    try mlx.check(mlx.mlx_astype(&v, v32, .bfloat16, gpu));
    for ([_]A{ q, k, v }) |arr| try mlx.check(mlx.mlx_array_eval(arr));

    const Build = struct {
        fn f(s: S, in: []const A) !A {
            var o: A = .{};
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o, in[0], in[1], in[2], 0.125, "", .{}, .{}, true, s));
            return o;
        }
    };
    try expectSame(Build.f, &.{ q, k, v });

    // Causal with q_len > k_len must be cleanly rejected instead of underflowing.
    const qt = try core.fromHost(std.mem.sliceAsBytes(vals[0 .. 4 * 16 * 64]), .float32, &.{ 1, 4, 16, 64 });
    defer core.release(qt);
    const kt = try core.fromHost(std.mem.sliceAsBytes(vals[13 .. 13 + 4 * 8 * 64]), .float32, &.{ 1, 4, 8, 64 });
    defer core.release(kt);
    const vt = try core.fromHost(std.mem.sliceAsBytes(vals[29 .. 29 + 4 * 8 * 64]), .float32, &.{ 1, 4, 8, 64 });
    defer core.release(vt);
    try t.expectError(error.TensorUnsupported, attention.attention(qt, kt, vt, 0.125, true));
}

test "engine: grouped split-k accum produces exact float32 float16 and bfloat16 outputs" {
    try mlx.requireGpu();
    const t = std.testing;
    const mm = @import("matmul.zig");
    const groups: usize = 2;
    const parts_n: usize = 4;
    const m: usize = 3;
    const n: usize = 5;
    const mn = m * n;

    var parts_host: [groups * parts_n * mn]f32 = undefined;
    var want: [groups * mn]f32 = @splat(0);
    for (0..groups) |g| {
        for (0..parts_n) |p| {
            for (0..mn) |idx| {
                const v: f32 = @floatFromInt(@as(i32, @intCast(g * 100 + p * 7 + idx)) - 20);
                parts_host[(g * parts_n + p) * mn + idx] = v;
                want[g * mn + idx] += v;
            }
        }
    }
    const parts = try core.fromHost(std.mem.sliceAsBytes(&parts_host), .float32, &.{ @intCast(groups * parts_n), @intCast(m), @intCast(n) });
    defer core.release(parts);

    for ([_]core.Dtype{ .float32, .float16, .bfloat16 }) |dt| {
        const out = try core.fresh(dt, &.{ @intCast(groups), @intCast(m), @intCast(n) });
        defer core.release(out);
        try mm.groupAccum(parts, out, parts_n, m, n);
        const out_f32 = try ops.astype(out, .float32);
        defer core.release(out_f32);
        const got = @as([]const f32, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(out_f32))));
        for (want, got) |w, gv| try t.expectApproxEqAbs(w, gv, 1.0);
    }
}

test "engine: axis bounds, empty tensors, slice step overflow, reinterpret alignment, item width, and stock edge guards" {
    try mlx.requireGpu();
    const t = std.testing;

    // 0. Null-weight mlx_fast_rms_norm matches MLX (runs expectSame outside engine scope).
    {
        const rms_x = hostArray(f32, &.{ 1.0, 2.0, 3.0, 4.0 }, &.{ 1, 4 }, .float32);
        defer _ = mlx.mlx_array_free(rms_x);
        const NullRms = struct {
            fn f(s: S, in: []const A) !A {
                var o: A = .{};
                try mlx.check(mlx.mlx_fast_rms_norm(&o, in[0], .{}, 1e-5, s));
                return o;
            }
        };
        try expectSame(NullRms.f, &.{rms_x});
    }

    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = route.stream();
    const scope = route.enter(es);
    defer scope.end();

    // 1. Negative out-of-range axes across ops/scan/sort/route return errors instead of panicking in ReleaseSafe.
    const mat_vals = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const mat = try core.fromHost(std.mem.sliceAsBytes(&mat_vals), .float32, &.{ 2, 3 });
    defer core.release(mat);
    const idx0 = try core.fromHost(std.mem.sliceAsBytes(&[_]i32{0}), .int32, &.{1});
    defer core.release(idx0);
    const idx2 = try core.fromHost(std.mem.sliceAsBytes(&[_]i32{ 0, 0 }), .int32, &.{ 2, 1 });
    defer core.release(idx2);
    const upd2 = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 9, 9 }), .float32, &.{ 2, 1 });
    defer core.release(upd2);

    try t.expectError(error.TensorShape, ops.take(mat, idx0, -5));
    try t.expectError(error.TensorShape, ops.takeAlong(mat, idx2, -5));
    try t.expectError(error.TensorShape, ops.putAlong(mat, idx2, upd2, -5));
    try t.expectError(error.TensorShape, ops.stack(&.{ mat, mat }, -5));
    try t.expectError(error.TensorShape, ops.concatenate(&.{ mat, mat }, -5));
    try t.expectError(error.TensorShape, ops.repeat(mat, 2, -5));
    try t.expectError(error.TensorShape, ops.expandDims(mat, -5));
    try t.expectError(error.TensorShape, ops.squeeze(mat, &.{-5}));
    try t.expectError(error.TensorShape, ops.argmax(mat, -5, false));
    try t.expectError(error.TensorShape, ops.reduce(.sum, mat, -5, false));
    try t.expectError(error.TensorShape, scan.cumsum(mat, -5, false, true));
    try t.expectError(error.TensorShape, sorting.sort(mat, -5, false));
    try t.expectError(error.TensorShape, sorting.sort(mat, -5, true));
    try t.expectError(error.TensorShape, ops.transpose(mat, &.{ 0, 0 }));
    try t.expectError(error.TensorShape, ops.reshape(mat, &.{ -2, 3 }));
    try t.expectError(error.TensorShape, ops.broadcastTo(mat, &.{ -1, 3 }));

    // 2. Empty axis guards in take/takeAlong/putAlong.
    const empty_ax = try core.fresh(.float32, &.{ 2, 0 });
    defer core.release(empty_ax);
    try t.expectError(error.TensorShape, ops.take(empty_ax, idx0, 1));
    try t.expectError(error.TensorShape, ops.takeAlong(empty_ax, idx2, 1));
    try t.expectError(error.TensorShape, ops.putAlong(empty_ax, idx2, upd2, 1));

    // 3. ops.slice with step = maxInt(c_int) must not overflow signed arithmetic.
    const sl_big = try ops.slice(mat, &.{ 0, 0 }, &.{ 2, 3 }, &.{ std.math.maxInt(c_int), std.math.maxInt(c_int) });
    defer core.release(sl_big);
    try t.expectEqualSlices(c_int, &.{ 1, 1 }, sl_big.dims());
    try t.expectEqual(@as(f32, 1), @as([]const f32, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(sl_big))))[0]);

    // 4. ops.reinterpret: rejects 0-D widening and copies unaligned byte offsets cleanly.
    const scalar_u8 = try core.fromHost(&[_]u8{42}, .uint8, &.{});
    defer core.release(scalar_u8);
    try t.expectError(error.TensorShape, ops.reinterpret(scalar_u8, .float32));

    const u16_vals = [_]u16{ 0x1111, 0x2222, 0x3333, 0x4444 };
    const u16_t = try core.fromHost(std.mem.sliceAsBytes(&u16_vals), .uint16, &.{4});
    defer core.release(u16_t);
    const u16_odd = try ops.slice(u16_t, &.{1}, &.{3}, &.{1});
    defer core.release(u16_odd);
    const re_u32 = try ops.reinterpret(u16_odd, .uint32);
    defer core.release(re_u32);
    try t.expectEqualSlices(c_int, &.{1}, re_u32.dims());
    try t.expectEqual(@as(u32, 0x3333_2222), @as([]const u32, @alignCast(std.mem.bytesAsSlice(u32, try core.hostBytes(re_u32))))[0]);

    // 5. route item width check, null host on empty array, and null-weight mlx_fast_rms_norm.
    const u8_arr = route.mlx_array_new_data(&[_]u8{7}, &.{}, 0, .uint8);
    defer _ = mlx.mlx_array_free(u8_arr);
    var bad_f32: f32 = 0;
    try t.expectError(error.MlxError, mlx.check(route.item(f32, &bad_f32, u8_arr)));
    mlx.checkError() catch {};

    const empty_null = route.mlx_array_new_data(null, &[_]c_int{ 0, 4 }, 2, .float32);
    defer _ = mlx.mlx_array_free(empty_null);
    try t.expect(empty_null.ctx != null);
    try t.expectEqualSlices(c_int, &.{ 0, 4 }, mlx.getShape(empty_null));

    // 6. Stock/quantized/gather_mm/random edge guards.
    const empty_64 = try core.fresh(.float32, &.{ 0, 64 });
    defer core.release(empty_64);
    const w64 = try core.fresh(.float32, &.{64});
    defer core.release(w64);
    const rn_empty = try stock.rmsNorm(empty_64, w64, 1e-5);
    defer core.release(rn_empty);
    try t.expectEqualSlices(c_int, &.{ 0, 64 }, rn_empty.dims());
    const ln_empty = try stock.layerNorm(empty_64, w64, w64, 1e-5);
    defer core.release(ln_empty);
    try t.expectEqualSlices(c_int, &.{ 0, 64 }, ln_empty.dims());

    const conv_in = try core.fresh(.float32, &.{ 1, 8, 4 });
    defer core.release(conv_in);
    const conv_w0 = try core.fresh(.float32, &.{ 4, 0, 1 });
    defer core.release(conv_w0);
    try t.expectError(error.TensorShape, stock.dilatedDepthwiseConv1d(conv_in, conv_w0, 1));

    const q_w = try core.fresh(.uint32, &.{ 4, 8 });
    defer core.release(q_w);
    const q_sc = try core.fresh(.float16, &.{ 4, 1 });
    defer core.release(q_sc);
    const q_bi = try core.fresh(.float16, &.{ 4, 1 });
    defer core.release(q_bi);
    try t.expectError(error.TensorUnsupported, stock.dequantize(q_w, q_sc, q_bi, 64, 7, .affine, null, .float16));

    // Quantized matmul: empty batch returns empty output; mismatched scales batch dims rejected.
    const qx_empty = try core.fresh(.float16, &.{ 0, 64 });
    defer core.release(qx_empty);
    const qmm_empty = try quantized.quantizedMatmul(qx_empty, q_w, q_sc, q_bi, .affine, 64, 4);
    defer core.release(qmm_empty);
    try t.expectEqualSlices(c_int, &.{ 0, 4 }, qmm_empty.dims());

    const qx_bad = try core.fresh(.float16, &.{ 2, 1, 64 });
    defer core.release(qx_bad);
    const qw_bad = try core.fresh(.uint32, &.{ 2, 4, 8 });
    defer core.release(qw_bad);
    const qsc_bad = try core.fresh(.float16, &.{ 3, 4, 1 });
    defer core.release(qsc_bad);
    const qbi_bad = try core.fresh(.float16, &.{ 2, 4, 1 });
    defer core.release(qbi_bad);
    try t.expectError(error.TensorShape, quantized.quantizedMatmul(qx_bad, qw_bad, qsc_bad, qbi_bad, .affine, 64, 4));

    // gatherQmm with 0 experts returns TensorShape instead of dividing by 0.
    const gw0 = try core.fresh(.uint32, &.{ 0, 4, 8 });
    defer core.release(gw0);
    const gsc0 = try core.fresh(.float16, &.{ 0, 4, 1 });
    defer core.release(gsc0);
    const gbi0 = try core.fresh(.float16, &.{ 0, 4, 1 });
    defer core.release(gbi0);
    const gx1 = try core.fresh(.float16, &.{ 1, 1, 64 });
    defer core.release(gx1);
    try t.expectError(error.TensorShape, quantized.gatherQmm(gx1, gw0, gsc0, gbi0, null, idx0, .affine, 64, 4, false));

    // gatherMm with non-empty operands and empty index tensor returns empty output cleanly.
    const gma = try core.fresh(.float32, &.{ 1, 1, 4 });
    defer core.release(gma);
    const gmb = try core.fresh(.float32, &.{ 2, 4, 3 });
    defer core.release(gmb);
    const gmi = try core.fresh(.uint32, &.{0});
    defer core.release(gmi);
    const gm_out = try gather_mm.gatherMm(gma, gmb, null, gmi, false);
    defer core.release(gm_out);
    try t.expectEqualSlices(c_int, &.{ 0, 1, 3 }, gm_out.dims());

    // random.uniform with [1, 1] low/high keeps requested 1-D output rank.
    const lo = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{0.0}), .float32, &.{ 1, 1 });
    defer core.release(lo);
    const hi = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{1.0}), .float32, &.{ 1, 1 });
    defer core.release(hi);
    const rkey = try core.fromHost(std.mem.sliceAsBytes(&[_]u32{ 1, 2 }), .uint32, &.{2});
    defer core.release(rkey);
    const u_out = try random.uniform(lo, hi, &.{4}, .float32, rkey);
    defer core.release(u_out);
    try t.expectEqualSlices(c_int, &.{4}, u_out.dims());
}

test "engine layer_norm and rms_norm allow omitted params and reject explicit rank-0 weight or bias matching MLX" {
    try mlx.requireGpu();
    const t = std.testing;

    const x = hostArray(f32, &.{ 1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.5, -3.0 }, &.{ 2, 4 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    const w1 = hostArray(f32, &.{ 1.0, 1.5, 0.5, 2.0 }, &.{4}, .float32);
    defer _ = mlx.mlx_array_free(w1);
    const b1 = hostArray(f32, &.{ 0.1, -0.2, 0.3, -0.4 }, &.{4}, .float32);
    defer _ = mlx.mlx_array_free(b1);
    const s0 = hostArray(f32, &.{1.0}, &.{}, .float32);
    defer _ = mlx.mlx_array_free(s0);
    const w2 = hostArray(f32, &.{ 1.0, 1.5, 0.5, 2.0 }, &.{ 1, 4 }, .float32);
    defer _ = mlx.mlx_array_free(w2);
    const xf16 = hostArray(f16, &.{ 1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.5, -3.0 }, &.{ 2, 4 }, .float16);
    defer _ = mlx.mlx_array_free(xf16);

    const B = struct {
        fn ln(comptime x_idx: usize, comptime w_idx: ?usize, comptime b_idx: ?usize) fn (S, []const A) anyerror!A {
            return struct {
                fn run(s: S, in: []const A) !A {
                    var o: A = .{};
                    const wa: A = if (w_idx) |i| in[i] else .{};
                    const ba: A = if (b_idx) |i| in[i] else .{};
                    try mlx.check(mlx.mlx_fast_layer_norm(&o, in[x_idx], wa, ba, 1e-5, s));
                    return o;
                }
            }.run;
        }
        fn rms(comptime w_idx: ?usize) fn (S, []const A) anyerror!A {
            return struct {
                fn run(s: S, in: []const A) !A {
                    var o: A = .{};
                    const wa: A = if (w_idx) |i| in[i] else .{};
                    try mlx.check(mlx.mlx_fast_rms_norm(&o, in[0], wa, 1e-5, s));
                    return o;
                }
            }.run;
        }
        fn expectBothRefuse(comptime build: anytype, inputs: []const A) !void {
            const gpu = mlx.gpuStream();
            defer _ = mlx.mlx_stream_free(gpu);
            var said: [256]u8 = undefined;
            if (build(gpu, inputs)) |o| {
                _ = mlx.mlx_array_free(o);
                return error.ExpectedMlxRefusal;
            } else |_| _ = mlx.takeError(&said);
            try expectAsMlx(build, inputs);
        }
    };

    const inputs = [_]A{ x, w1, b1, s0, w2, xf16 };

    // 1. Omitted (`ctx == null`) weight / bias must still succeed and match MLX byte-for-byte,
    // including MLX's weight-gated bias promotion (`x` f16 + `w` null + `b` f32 stays f16).
    try expectSame(B.ln(0, null, null), &inputs);
    try expectSame(B.ln(0, 1, null), &inputs);
    try expectSame(B.ln(0, null, 2), &inputs);
    try expectSame(B.ln(5, null, 2), &inputs);
    try expectSame(B.rms(null), &inputs);

    // 2. Explicit non-1D (rank-0 and rank-2) weight or bias must fail on MLX and Cooler alike.
    try B.expectBothRefuse(B.ln(0, 3, 2), &inputs);
    try B.expectBothRefuse(B.ln(0, 3, null), &inputs);
    try B.expectBothRefuse(B.ln(0, 1, 3), &inputs);
    try B.expectBothRefuse(B.ln(0, null, 3), &inputs);
    try B.expectBothRefuse(B.ln(0, 3, 3), &inputs);
    try B.expectBothRefuse(B.ln(0, 4, 2), &inputs);
    try B.expectBothRefuse(B.ln(0, 1, 4), &inputs);
    try B.expectBothRefuse(B.ln(0, null, 4), &inputs);
    try B.expectBothRefuse(B.rms(3), &inputs);
    try B.expectBothRefuse(B.rms(4), &inputs);

    // 3. Direct internal check: `layerNormOf` and `rmsNormOf` return `error.TensorShape` for non-1D params.
    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = route.enter(route.stream());
    defer scope.end();
    const tx = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{ 1, 4 });
    defer core.release(tx);
    const tw1 = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 1, 1, 1 }), .float32, &.{4});
    defer core.release(tw1);
    const ts0 = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{1.0}), .float32, &.{});
    defer core.release(ts0);
    const tw2 = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 1, 1, 1 }), .float32, &.{ 1, 4 });
    defer core.release(tw2);
    try t.expectError(error.TensorShape, route.test_hooks.layerNorm(tx, ts0, tw1, 1e-5));
    try t.expectError(error.TensorShape, route.test_hooks.layerNorm(tx, tw1, ts0, 1e-5));
    try t.expectError(error.TensorShape, route.test_hooks.layerNorm(tx, null, ts0, 1e-5));
    try t.expectError(error.TensorShape, route.test_hooks.layerNorm(tx, tw2, tw1, 1e-5));
    try t.expectError(error.TensorShape, route.test_hooks.layerNorm(tx, null, tw2, 1e-5));
    try t.expectError(error.TensorShape, route.test_hooks.rmsNorm(tx, ts0, 1e-5));
    try t.expectError(error.TensorShape, route.test_hooks.rmsNorm(tx, tw2, 1e-5));
}

test "sparse top-k takes the lower index on -0.0/+0.0 and NaN ties" {
    try mlx.requireGpu();
    const sparse = @import("../sparse_select.zig");
    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);

    const neg_nan: f32 = @bitCast(@as(u32, 0xffc0_0000));
    const pos_nan: f32 = @bitCast(@as(u32, 0x7fc0_0000));
    const zero_vals = [_]f32{ -1, -0.0, -2, 0.0, -3, -0.0, -4, -5 };
    const nan_vals = [_]f32{ 1.0, neg_nan, std.math.inf(f32), pos_nan, -1.0, 2.0, 3.0, 4.0 };
    for ([_]S{ gpu, core.stream() }) |s| {
        const host = if (mlx.engine.isStream(s)) mlx.engine.enter(s) else null;
        defer if (host) |h| h.end();
        {
            const x = hostArray(f32, &zero_vals, &.{ 1, 8 }, .float32);
            defer _ = mlx.mlx_array_free(x);
            const idx = try sparse.topkIndices(s, x, 1);
            defer _ = mlx.mlx_array_free(idx);
            var c: A = .{};
            defer _ = mlx.mlx_array_free(c);
            try mlx.check(mlx.mlx_contiguous(&c, idx, false, s));
            try mlx.check(mlx.mlx_array_eval(c));
            try t_std.expectEqualSlices(i32, &.{1}, mlx.mlx_array_data_int32(c).?[0..1]);
        }
        {
            const x = hostArray(f32, &nan_vals, &.{ 1, 8 }, .float32);
            defer _ = mlx.mlx_array_free(x);
            const idx = try sparse.topkIndices(s, x, 2);
            defer _ = mlx.mlx_array_free(idx);
            var c: A = .{};
            defer _ = mlx.mlx_array_free(c);
            try mlx.check(mlx.mlx_contiguous(&c, idx, false, s));
            try mlx.check(mlx.mlx_array_eval(c));
            try t_std.expectEqualSlices(i32, &.{ 1, 3 }, mlx.mlx_array_data_int32(c).?[0..2]);
        }
    }
}

fn encodeExactFloatBits(dt: mlx.mlx_dtype, v: f32) u16 {
    return switch (dt) {
        .float16 => @bitCast(@as(f16, @floatCast(v))),
        .bfloat16 => @truncate(@as(u32, @bitCast(v)) >> 16),
        else => unreachable,
    };
}

fn decodeFloatBits(dt: mlx.mlx_dtype, bits: u16) f32 {
    return switch (dt) {
        .float16 => @floatCast(@as(f16, @bitCast(bits))),
        .bfloat16 => @bitCast(@as(u32, bits) << 16),
        else => unreachable,
    };
}

test "algebraic oracle: cancellation and K-permutation prove f32 accumulation and order invariance on f16 and bf16 matmul" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);

    const M = 16;
    const K = 128;
    const N = 32;

    var a_log: [M * K]f32 = undefined;
    var b_log: [K * N]f32 = undefined;
    var ref: [M * N]i32 = @splat(0);

    for (0..M) |m| {
        a_log[m * K + 0] = 2048.0;
        a_log[m * K + (K - 1)] = -2048.0;
        for (1..K - 1) |k| {
            a_log[m * K + k] = if (((m * 31 + k * 17) & 1) == 0) 1.0 else -1.0;
        }
    }
    for (0..N) |n| {
        b_log[0 * N + n] = 1.0;
        b_log[(K - 1) * N + n] = 1.0;
        for (1..K - 1) |k| {
            b_log[k * N + n] = switch ((k * 13 + n * 7) % 3) {
                0 => -1.0,
                1 => 0.0,
                else => 1.0,
            };
        }
    }
    for (0..M) |m| for (0..N) |n| {
        var acc: i32 = 0;
        for (1..K - 1) |k| {
            const ai: i32 = @intFromFloat(a_log[m * K + k]);
            const bi: i32 = @intFromFloat(b_log[k * N + n]);
            acc += ai * bi;
        }
        ref[m * N + n] = acc;
    };

    const s = core.stream();
    for ([_]?bool{ null, false }) |force_matrix| {
        const scope = device.forceMatrix(force_matrix);
        defer scope.end();

        for ([_]mlx.mlx_dtype{ .float16, .bfloat16 }) |dt| {
            var outs: [3]A = .{ .{}, .{}, .{} };
            defer for (outs) |o| {
                if (o.ctx != null) _ = mlx.mlx_array_free(o);
            };
            const eval_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(eval_vec);
            for (0..3) |perm_id| {
                var a_bits: [M * K]u16 = undefined;
                var b_bits: [K * N]u16 = undefined;
                for (0..K) |phys_k| {
                    const log_k: usize = switch (perm_id) {
                        0 => phys_k,
                        1 => if (phys_k == 1) K - 1 else if (phys_k == K - 1) 1 else phys_k,
                        else => (phys_k + 37) % K,
                    };
                    for (0..M) |m| a_bits[m * K + phys_k] = encodeExactFloatBits(dt, a_log[m * K + log_k]);
                    for (0..N) |n| b_bits[phys_k * N + n] = encodeExactFloatBits(dt, b_log[log_k * N + n]);
                }

                const a = hostArray(u16, &a_bits, &.{ M, K }, dt);
                defer _ = mlx.mlx_array_free(a);
                const b = hostArray(u16, &b_bits, &.{ K, N }, dt);
                defer _ = mlx.mlx_array_free(b);
                var prod: A = .{};
                defer _ = mlx.mlx_array_free(prod);
                try mlx.check(mlx.mlx_matmul(&prod, a, b, s));
                try mlx.check(mlx.mlx_contiguous(&outs[perm_id], prod, false, s));
                try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, outs[perm_id]));
            }
            try mlx.check(mlx.mlx_eval(eval_vec));
            var baseline_bits: [M * N]u16 = undefined;
            for (0..3) |perm_id| {
                try t_std.expect(core.isOurs(outs[perm_id]));
                const raw_bytes = mlx.mlx_array_data_uint8(outs[perm_id]).?[0 .. M * N * 2];
                const got_bits: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw_bytes));
                for (0..M * N) |i| {
                    try t_std.expectEqual(@as(f32, @floatFromInt(ref[i])), decodeFloatBits(dt, got_bits[i]));
                }
                if (perm_id == 0) {
                    @memcpy(&baseline_bits, got_bits);
                } else {
                    try t_std.expectEqualSlices(u16, &baseline_bits, got_bits);
                }
            }
        }
    }
}

test "algebraic oracle: two-stage Walsh-Hadamard f16 matmul chain reproduces 32*X bit-for-bit" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);

    const M = 64;
    const K = 32;
    var x_vals: [M * K]f16 = undefined;
    var h_vals: [K * K]f16 = undefined;
    for (0..M) |m| for (0..K) |k| {
        const iv: i32 = @as(i32, @intCast((m * 19 + k * 7) % 29)) - 14;
        x_vals[m * K + k] = @floatFromInt(iv);
    };
    for (0..K) |i| for (0..K) |j| {
        h_vals[i * K + j] = if (@popCount(i & j) % 2 == 0) 1.0 else -1.0;
    };

    const s = core.stream();
    for ([_]?bool{ null, false }) |force_matrix| {
        const scope = device.forceMatrix(force_matrix);
        defer scope.end();

        const x = hostArray(f16, &x_vals, &.{ M, K }, .float16);
        defer _ = mlx.mlx_array_free(x);
        const h = hostArray(f16, &h_vals, &.{ K, K }, .float16);
        defer _ = mlx.mlx_array_free(h);

        var mid: A = .{};
        defer _ = mlx.mlx_array_free(mid);
        try mlx.check(mlx.mlx_matmul(&mid, x, h, s));
        var prod: A = .{};
        defer _ = mlx.mlx_array_free(prod);
        try mlx.check(mlx.mlx_matmul(&prod, mid, h, s));
        var out: A = .{};
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_contiguous(&out, prod, false, s));
        try mlx.check(mlx.mlx_array_eval(out));
        try t_std.expect(core.isOurs(out));

        const raw_bytes = mlx.mlx_array_data_uint8(out).?[0 .. M * K * 2];
        const got: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, raw_bytes));
        for (0..M * K) |i| {
            try t_std.expectEqual(x_vals[i] * 32.0, got[i]);
        }
    }
}

test "algebraic oracle: half-way .5 ties distinguish affine quantize ties-away from int8 NAX rint ties-even" {
    try mlx.requireGpu();
    const affine_nax = @import("../affine_int8_nax.zig");
    const was = route.enabled;
    route.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);

    const s = core.stream();
    const host = mlx.engine.enter(s);
    defer host.end();

    for ([_]mlx.mlx_dtype{ .float16, .bfloat16 }) |dt| {
        // 1. Cooler `mlx_quantize` ("affine", gs=64, bits=8): w_min=-128, w_max=127 -> side=true, scale=+1.0, bias=-128.0 -> Metal `round` (32/32 ties_away).
        var aff_bits: [64]u16 = @splat(encodeExactFloatBits(dt, 0.0));
        aff_bits[0] = encodeExactFloatBits(dt, -128.0);
        aff_bits[1] = encodeExactFloatBits(dt, 127.0);
        for (0..32) |i| {
            const k: i32 = @as(i32, @intCast(i)) - 16;
            aff_bits[2 + i] = encodeExactFloatBits(dt, @as(f32, @floatFromInt(k)) + 0.5);
        }
        const x_aff = hostArray(u16, &aff_bits, &.{ 1, 64 }, dt);
        defer _ = mlx.mlx_array_free(x_aff);
        var vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_quantize(&vec, x_aff, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, s));
        var q_aff: A = .{};
        defer _ = mlx.mlx_array_free(q_aff);
        try mlx.check(mlx.mlx_vector_array_get(&q_aff, vec, 0));
        var q_aff_c: A = .{};
        defer _ = mlx.mlx_array_free(q_aff_c);
        try mlx.check(mlx.mlx_contiguous(&q_aff_c, q_aff, false, s));
        try mlx.check(mlx.mlx_array_eval(q_aff_c));
        try t_std.expect(core.isOurs(q_aff_c));
        const aff_codes = mlx.mlx_array_data_uint8(q_aff_c).?[0..64];
        for (0..32) |i| {
            // `(k + 0.5 - (-128)) / 1.0 = (k + 128) + 0.5 > 0`, so `ties_away` maps all 32 to `k + 129`.
            const k: i32 = @as(i32, @intCast(i)) - 16;
            try t_std.expectEqual(@as(u8, @intCast(k + 129)), aff_codes[2 + i]);
        }

        // 2. Dynamic symmetric int8 NAX activation quantizer (`sushi_affine_int8_quant`): amax=127 -> inv=1.0 -> Metal `rint` (32/32 ties_even).
        var nax_bits: [64]u16 = @splat(encodeExactFloatBits(dt, 0.0));
        nax_bits[0] = encodeExactFloatBits(dt, 127.0);
        for (0..32) |i| {
            const k: i32 = @as(i32, @intCast(i)) - 16;
            nax_bits[1 + i] = encodeExactFloatBits(dt, @as(f32, @floatFromInt(k)) + 0.5);
        }
        const x_nax = hostArray(u16, &nax_bits, &.{ 1, 64 }, dt);
        defer _ = mlx.mlx_array_free(x_nax);
        if (try affine_nax.quantizeRows(s, x_nax, 64, false)) |qa| {
            defer qa.deinit();
            var xq_c: A = .{};
            defer _ = mlx.mlx_array_free(xq_c);
            try mlx.check(mlx.mlx_contiguous(&xq_c, qa.xq, false, s));
            try mlx.check(mlx.mlx_array_eval(xq_c));
            try t_std.expect(core.isOurs(xq_c));
            const raw_q = mlx.mlx_array_data_uint8(xq_c).?[0..64];
            try t_std.expectEqual(@as(i8, 127), @as(i8, @bitCast(raw_q[0])));
            for (0..32) |i| {
                const k: i32 = @as(i32, @intCast(i)) - 16;
                const even_k: i8 = @intCast(if (@rem(k, 2) == 0) k else k + 1);
                try t_std.expectEqual(even_k, @as(i8, @bitCast(raw_q[1 + i])));
            }
        }
    }
}

test "arena: WideFull diagnostic distinguishes narrow vs wide executions" {
    var buf: [512]u8 = undefined;
    const narrow_scratch = try route.formatWideFull(&buf, "test_op", .{
        .asked = 30755 << 10,
        .room = 13095 << 10,
        .host = false,
        .narrow = true,
    });
    try t_std.expectEqualStrings(
        "[engine] test_op: WideFull: a narrow execution's scratch reached 30755 KB past the 13095 KB the load's region holds",
        narrow_scratch,
    );

    const narrow_host = try route.formatWideFull(&buf, "test_op", .{
        .asked = 2048 << 10,
        .room = 1024 << 10,
        .host = true,
        .narrow = true,
    });
    try t_std.expectEqualStrings(
        "[engine] test_op: WideFull: a narrow execution's host ring reached 2048 KB past the 1024 KB the load's region holds",
        narrow_host,
    );

    const wide_scratch = try route.formatWideFull(&buf, "test_op", .{
        .asked = 4096 << 10,
        .room = 2048 << 10,
        .host = false,
        .narrow = false,
    });
    try t_std.expectEqualStrings(
        "[engine] test_op: WideFull: a wide execution's scratch reached 4096 KB past the 2048 KB the load's region holds",
        wide_scratch,
    );

    const wide_host = try route.formatWideFull(&buf, "test_op", .{
        .asked = 256 << 10,
        .room = 128 << 10,
        .host = true,
    });
    try t_std.expectEqualStrings(
        "[engine] test_op: WideFull: a wide execution's host ring reached 256 KB past the 128 KB the load's region holds",
        wide_host,
    );

    const bare = try route.formatWideFull(&buf, "test_op", null);
    try t_std.expectEqualStrings("[engine] test_op: WideFull", bare);
}

test "quantized NAX: warming rows=64 split-K pre-warms sibling bm32 so sealed mid-width M=28 compiles zero late pipelines" {
    try mlx.requireGpu();
    const mm = @import("matmul.zig");
    const g = try mm.gpu();
    if (!g.nax) return error.SkipZigTest;

    // K=4096, N=4096 has vectorLimit=25 on M5 Max (Class.c): standard warmup widths {1, 2, 16, 17, 64}
    // route M<=17 to qmv/qmvWide and M=64 to qmmSplitKNax(bm=64), never calling M in 25..32.
    // Warming M=64 before seal must also warm bm=32 so a sealed M=28 prompt triggers zero late pipelines.
    const k: usize = 4096;
    const n: usize = 4096;
    const w_raw = try core.fresh(.bfloat16, &.{ @intCast(n), @intCast(k) });
    defer core.release(w_raw);
    const q4 = try stock.quantize(w_raw, 64, 4);
    defer for (q4) |t| core.release(t);

    const x64 = try core.fresh(.bfloat16, &.{ 64, @intCast(k) });
    defer core.release(x64);
    const x28 = try core.fresh(.bfloat16, &.{ 28, @intCast(k) });
    defer core.release(x28);

    // Forget both bm32 and bm64 split-K NAX pipelines so this test starts cold regardless of prior tests.
    stock.forget("affine_qmm_t_splitk_nax_bfloat16_t_gs_64_b_4_bm32_bn64_bk64_wm2_wn2_alN_true");
    stock.forget("affine_qmm_t_splitk_nax_bfloat16_t_gs_64_b_4_bm64_bn64_bk64_wm2_wn2_alN_true");

    const was_sealed = core.sealed;
    defer core.sealed = was_sealed;

    core.sealed = false;
    const y64 = try quantized.quantizedMatmul(x64, q4[0], q4[1], q4[2], .affine, 64, 4);
    core.release(y64);

    core.sealed = true;
    const late_before = core.pipelines_late;
    const y28 = try quantized.quantizedMatmul(x28, q4[0], q4[1], q4[2], .affine, 64, 4);
    core.release(y28);
    try core.sync();
    try t_std.expectEqual(late_before, core.pipelines_late);
}

test "dense matmul gemvWide: warming M=2 pre-warms sibling nv3 (and non-NAX kl16/kl32) so sealed M=3 compiles zero late pipelines" {
    try mlx.requireGpu();
    const mm = @import("matmul.zig");
    const g = try mm.gpu();
    if (g.gen < 15) return error.SkipZigTest;

    const k: usize = 256;
    const n: usize = 128;
    const w = try core.fresh(.bfloat16, &.{ @intCast(n), @intCast(k) });
    defer core.release(w);
    const wt = try ops.transpose(w, &.{ 1, 0 });
    defer core.release(wt);

    const x2 = try core.fresh(.bfloat16, &.{ 2, @intCast(k) });
    defer core.release(x2);
    const x3 = try core.fresh(.bfloat16, &.{ 3, @intCast(k) });
    defer core.release(x3);

    stock.forget("gemv_wide_fc_bfloat16_kl32_nv2_nc0_axpby0");
    stock.forget("gemv_wide_fc_bfloat16_kl32_nv3_nc0_axpby0");
    stock.forget("gemv_wide_fc_bfloat16_kl32_nv4_nc0_axpby0");
    stock.forget("gemv_wide_fc_bfloat16_kl32_nv5_nc0_axpby0");
    stock.forget("gemv_wide_fc_bfloat16_kl16_nv3_nc0_axpby0");

    const was_sealed = core.sealed;
    defer core.sealed = was_sealed;

    core.sealed = false;
    const y2 = try mm.matmul(x2, wt);
    core.release(y2);

    core.sealed = true;
    const late_before = core.pipelines_late;
    const y3 = try mm.matmul(x3, wt);
    core.release(y3);
    if (!g.nax) {
        for ([_]c_int{ 4, 5, 6 }) |m| {
            const xm = try core.fresh(.bfloat16, &.{ m, @intCast(k) });
            defer core.release(xm);
            const ym = try mm.matmul(xm, wt);
            core.release(ym);
        }
    }
    try core.sync();
    try t_std.expectEqual(late_before, core.pipelines_late);
}

test "quantized qmvWide: warming M=2 pre-warms sibling nv3..nv5 so sealed M=3 and M=6 compile zero late pipelines" {
    try mlx.requireGpu();
    const mm = @import("matmul.zig");
    const g = try mm.gpu();
    if (g.gen < 15) return error.SkipZigTest;

    // K=256 (<512), N=512 keeps M=2..6 below vectorLimit on every M3/M4/M5 Max and Ultra GPU so all hit qmvWide.
    const k: usize = 256;
    const n: usize = 512;
    const w_raw = try core.fresh(.bfloat16, &.{ @intCast(n), @intCast(k) });
    defer core.release(w_raw);
    const q4 = try stock.quantize(w_raw, 64, 4);
    defer for (q4) |t| core.release(t);

    const x2 = try core.fresh(.bfloat16, &.{ 2, @intCast(k) });
    defer core.release(x2);

    stock.forget("affine_qmv_wide_bfloat16_t_gs_64_b_4_nv_2_kl_8_batch_0");
    stock.forget("affine_qmv_wide_bfloat16_t_gs_64_b_4_nv_3_kl_8_batch_0");
    stock.forget("affine_qmv_wide_bfloat16_t_gs_64_b_4_nv_4_kl_8_batch_0");
    stock.forget("affine_qmv_wide_bfloat16_t_gs_64_b_4_nv_5_kl_8_batch_0");

    const was_sealed = core.sealed;
    defer core.sealed = was_sealed;

    core.sealed = false;
    const y2 = try quantized.quantizedMatmul(x2, q4[0], q4[1], q4[2], .affine, 64, 4);
    core.release(y2);

    core.sealed = true;
    const late_before = core.pipelines_late;
    for ([_]c_int{ 3, 4, 5, 6 }) |m| {
        const xm = try core.fresh(.bfloat16, &.{ m, @intCast(k) });
        defer core.release(xm);
        const ym = try quantized.quantizedMatmul(xm, q4[0], q4[1], q4[2], .affine, 64, 4);
        core.release(ym);
    }
    try core.sync();
    try t_std.expectEqual(late_before, core.pipelines_late);
}

test "quantized gatherQmmRhs NAX: warming bm64 pre-warms sibling bm32 so sealed mid-density MoE compiles zero late pipelines" {
    try mlx.requireGpu();
    const mm = @import("matmul.zig");
    const g = try mm.gpu();
    if (!g.nax) return error.SkipZigTest;

    // E=2 experts: rows=128 -> rows/E=64 (bm=64), rows=32 -> rows/E=16 in [4, 64) (bm=32).
    const e: usize = 2;
    const k: usize = 128;
    const n: usize = 64;
    const w_raw = try core.fresh(.bfloat16, &.{ @intCast(e), @intCast(n), @intCast(k) });
    defer core.release(w_raw);
    const q4 = try stock.quantize(w_raw, 64, 4);
    defer for (q4) |t| core.release(t);

    const x128 = try core.fresh(.bfloat16, &.{ 128, 1, @intCast(k) });
    defer core.release(x128);
    const x32 = try core.fresh(.bfloat16, &.{ 32, 1, @intCast(k) });
    defer core.release(x32);

    var idx128_host: [128]u32 = undefined;
    for (&idx128_host, 0..) |*v, i| v.* = if (i < 64) 0 else 1;
    const idx128 = try core.fromHost(std.mem.sliceAsBytes(&idx128_host), .uint32, &.{128});
    defer core.release(idx128);

    var idx32_host: [32]u32 = undefined;
    for (&idx32_host, 0..) |*v, i| v.* = if (i < 16) 0 else 1;
    const idx32 = try core.fromHost(std.mem.sliceAsBytes(&idx32_host), .uint32, &.{32});
    defer core.release(idx32);

    stock.forget("affine_gather_qmm_rhs_nax_nt_bfloat16_t_gs_64_b_4_bm_32_bn_64_bk_64_wm_2_wn_2_align_N_t_align_K_t");
    stock.forget("affine_gather_qmm_rhs_nax_nt_bfloat16_t_gs_64_b_4_bm_64_bn_64_bk_64_wm_2_wn_2_align_N_t_align_K_t");

    const was_sealed = core.sealed;
    defer core.sealed = was_sealed;

    core.sealed = false;
    const y128 = try quantized.gatherQmm(x128, q4[0], q4[1], q4[2], null, idx128, .affine, 64, 4, true);
    core.release(y128);

    core.sealed = true;
    const late_before = core.pipelines_late;
    const y32 = try quantized.gatherQmm(x32, q4[0], q4[1], q4[2], null, idx32, .affine, 64, 4, true);
    core.release(y32);
    try core.sync();
    try t_std.expectEqual(late_before, core.pipelines_late);
}

test "quantized NAX: warming rows=64 non-split-K qmm pre-warms sibling bm32 so sealed mid-width M=28 compiles zero late pipelines" {
    try mlx.requireGpu();
    const mm = @import("matmul.zig");
    const g = try mm.gpu();
    if (!g.nax) return error.SkipZigTest;

    // K=64, N=4096 has vectorLimit=25 on M5 Max (12 on M5 Ultra) and k/k_align=1 so splitOfNax returns 1:
    // both M=64 (bm=64) and M=28 (bm=32) route directly to non-split-K NAX qmm.
    const k: usize = 64;
    const n: usize = 4096;
    const w_raw = try core.fresh(.bfloat16, &.{ @intCast(n), @intCast(k) });
    defer core.release(w_raw);
    const q4 = try stock.quantize(w_raw, 64, 4);
    defer for (q4) |t| core.release(t);

    const x64 = try core.fresh(.bfloat16, &.{ 64, @intCast(k) });
    defer core.release(x64);
    const x28 = try core.fresh(.bfloat16, &.{ 28, @intCast(k) });
    defer core.release(x28);

    stock.forget("affine_qmm_t_nax_bfloat16_t_gs_64_b_4_bm32_bn64_bk64_wm2_wn2_alN_true_batch_0");
    stock.forget("affine_qmm_t_nax_bfloat16_t_gs_64_b_4_bm64_bn64_bk64_wm2_wn2_alN_true_batch_0");

    const was_sealed = core.sealed;
    defer core.sealed = was_sealed;

    core.sealed = false;
    const y64 = try quantized.quantizedMatmul(x64, q4[0], q4[1], q4[2], .affine, 64, 4);
    core.release(y64);

    core.sealed = true;
    const late_before = core.pipelines_late;
    const y28 = try quantized.quantizedMatmul(x28, q4[0], q4[1], q4[2], .affine, 64, 4);
    core.release(y28);
    try core.sync();
    try t_std.expectEqual(late_before, core.pipelines_late);
}

test "engine: writeSlice updates engine freshArray in place (slice_update) and refuses non-engine destinations" {
    try mlx.requireGpu();
    const t = std.testing;
    const was = route.enabled;
    defer {
        route.close();
        route.enabled = was;
    }
    route.enabled = true;

    // Create a non-engine MLX destination outside any engine scope.
    const cpu_s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu_s);
    var foreign = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(foreign);
    try mlx.check(mlx.mlx_zeros(&foreign, &[_]c_int{ 4, 2 }, 2, .float32, cpu_s));

    const es = route.stream();
    const scope = route.enter(es);
    defer scope.end();

    var dst = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dst);
    try mlx.check(route.freshArray(&dst, &.{ 4, 2 }, .float32));

    const first = try mlx.newData(&[_]f32{ 1, 2, 3, 4 }, &.{ 2, 2 }, .float32);
    defer _ = mlx.mlx_array_free(first);
    const second = try mlx.newData(&[_]f32{ 5, 6, 7, 8 }, &.{ 2, 2 }, .float32);
    defer _ = mlx.mlx_array_free(second);

    try route.writeSlice(&dst, first, &.{ 0, 0 }, &.{ 2, 2 });
    try route.writeSlice(&dst, second, &.{ 2, 0 }, &.{ 4, 2 });
    const got = (mlx.mlx_array_data_float32(dst) orelse return error.HostRead)[0..8];
    try t.expectEqualSlices(f32, &[_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 }, got);

    // Non-engine MLX buffer must be refused by name.
    try t.expectError(error.TensorUnsupported, route.writeSlice(&foreign, first, &.{ 0, 0 }, &.{ 2, 2 }));
}

test "concatenate: adjacent contiguous slices coalesce zero-copy and non-adjacent cases fall back cleanly" {
    try mlx.requireGpu();
    const t = std.testing;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const es = route.stream();
    const scope = route.enter(es);
    defer scope.end();

    var host_in: [12 * 8]u16 = undefined;
    for (&host_in, 0..) |*dst, idx| {
        const f: f32 = @as(f32, @floatFromInt(idx)) * 0.25 - 10.0;
        const u: u32 = @bitCast(f);
        dst.* = @intCast(u >> 16);
    }
    const base = try core.fromHost(std.mem.sliceAsBytes(&host_in), .bfloat16, &.{ 1, 12, 8 });
    defer core.release(base);

    const s0 = try ops.slice(base, &.{ 0, 0, 0 }, &.{ 1, 2, 8 }, &.{ 1, 1, 1 });
    defer core.release(s0);
    const s1 = try ops.slice(base, &.{ 0, 2, 0 }, &.{ 1, 5, 8 }, &.{ 1, 1, 1 });
    defer core.release(s1);
    const s2 = try ops.slice(base, &.{ 0, 5, 0 }, &.{ 1, 9, 8 }, &.{ 1, 1, 1 });
    defer core.release(s2);
    const s3 = try ops.slice(base, &.{ 0, 9, 0 }, &.{ 1, 12, 8 }, &.{ 1, 1, 1 });
    defer core.release(s3);

    // 1. Full 4-part adjacent slices along axis 1 -> zero-copy view of base.store, 0 concat dispatches.
    const old_prof = core.kernel_prof_hook;
    core.kernel_prof_hook = true;
    defer core.kernel_prof_hook = old_prof;
    try core.sync();
    core.resetKernelProfile();
    const joined4 = try ops.concatenate(&.{ s0, s1, s2, s3 }, 1);
    defer core.release(joined4);
    try core.sync();
    for (core.kernelProfile()) |k| {
        try t.expect(std.mem.indexOf(u8, k.name, "sushi_ops_concat") == null);
    }
    try t.expectEqual(base.store, joined4.store);
    try t.expectEqual(@as(usize, 0), joined4.offset);
    try t.expectEqualSlices(c_int, &.{ 1, 12, 8 }, joined4.dims());
    try t.expect(joined4.rowContiguous());
    try t.expectEqualSlices(u8, try core.hostBytes(base), try core.hostBytes(joined4));

    // 2. Un-planned `.pool` sub-range (s1 + s2 -> rows 2..9) MUST NOT pin the parent buffer in `.off` mode.
    const joined_mid = try ops.concatenate(&.{ s1, s2 }, 1);
    defer core.release(joined_mid);
    try t.expect(joined_mid.store != base.store);
    try t.expectEqualSlices(c_int, &.{ 1, 7, 8 }, joined_mid.dims());
    try t.expectEqualSlices(u8, (try core.hostBytes(base))[2 * 8 * 2 .. 9 * 8 * 2], try core.hostBytes(joined_mid));

    // 3. Gap (s0 + s2) and reversed order (s2 + s1) MUST NOT coalesce -> fresh store with exact bytes.
    const gapped = try ops.concatenate(&.{ s0, s2 }, 1);
    defer core.release(gapped);
    try t.expect(gapped.store != base.store);
    try t.expectEqualSlices(c_int, &.{ 1, 6, 8 }, gapped.dims());
    const gb = try core.hostBytes(gapped);
    const bb = try core.hostBytes(base);
    try t.expectEqualSlices(u8, bb[0 .. 2 * 8 * 2], gb[0 .. 2 * 8 * 2]);
    try t.expectEqualSlices(u8, bb[5 * 8 * 2 .. 9 * 8 * 2], gb[2 * 8 * 2 .. 6 * 8 * 2]);

    const reversed = try ops.concatenate(&.{ s2, s1 }, 1);
    defer core.release(reversed);
    try t.expect(reversed.store != base.store);
    const rb = try core.hostBytes(reversed);
    try t.expectEqualSlices(u8, bb[5 * 8 * 2 .. 9 * 8 * 2], rb[0 .. 4 * 8 * 2]);
    try t.expectEqualSlices(u8, bb[2 * 8 * 2 .. 5 * 8 * 2], rb[4 * 8 * 2 .. 7 * 8 * 2]);

    // 4. Non-unit outer dim ([2, 4, 4] sliced along axis 1) MUST NOT coalesce.
    const outer = try core.fromHost(std.mem.sliceAsBytes(host_in[0 .. 2 * 4 * 4]), .bfloat16, &.{ 2, 4, 4 });
    defer core.release(outer);
    const o0 = try ops.slice(outer, &.{ 0, 0, 0 }, &.{ 2, 2, 4 }, &.{ 1, 1, 1 });
    defer core.release(o0);
    const o1 = try ops.slice(outer, &.{ 0, 2, 0 }, &.{ 2, 4, 4 }, &.{ 1, 1, 1 });
    defer core.release(o1);
    const joined_outer = try ops.concatenate(&.{ o0, o1 }, 1);
    defer core.release(joined_outer);
    try t.expect(joined_outer.store != outer.store);
    try t.expectEqualSlices(u8, try core.hostBytes(outer), try core.hostBytes(joined_outer));

    // 5. Oversized broadcasted shape whose element product overflows usize must return TensorShape, not panic.
    const one = try core.fromHost(std.mem.sliceAsBytes(&[_]u16{0}), .bfloat16, &.{ 1, 1, 1, 1 });
    defer core.release(one);
    const big_bc = try ops.broadcastTo(one, &.{ 1 << 22, 1 << 22, 1 << 22, 1 });
    defer core.release(big_bc);
    try t.expectError(error.TensorShape, ops.concatenate(&.{ big_bc, big_bc }, 3));

    // 6. 1-D (axis=0), 4-D (axis=last with unit outer dims), empty part, and mixed dtype promotion.
    const v1d = try core.fromHost(std.mem.sliceAsBytes(host_in[0..8]), .bfloat16, &.{8});
    defer core.release(v1d);
    const v1a = try ops.slice(v1d, &.{0}, &.{3}, &.{1});
    defer core.release(v1a);
    const v1b = try ops.slice(v1d, &.{3}, &.{8}, &.{1});
    defer core.release(v1b);
    const v1j = try ops.concatenate(&.{ v1a, v1b }, 0);
    defer core.release(v1j);
    try t.expectEqual(v1d.store, v1j.store);
    try t.expectEqualSlices(u8, try core.hostBytes(v1d), try core.hostBytes(v1j));

    const v4d = try core.fromHost(std.mem.sliceAsBytes(host_in[0..8]), .bfloat16, &.{ 1, 1, 1, 8 });
    defer core.release(v4d);
    const v4a = try ops.slice(v4d, &.{ 0, 0, 0, 0 }, &.{ 1, 1, 1, 5 }, &.{ 1, 1, 1, 1 });
    defer core.release(v4a);
    const v4b = try ops.slice(v4d, &.{ 0, 0, 0, 5 }, &.{ 1, 1, 1, 8 }, &.{ 1, 1, 1, 1 });
    defer core.release(v4b);
    const v4j = try ops.concatenate(&.{ v4a, v4b }, 3);
    defer core.release(v4j);
    try t.expectEqual(v4d.store, v4j.store);
    try t.expectEqualSlices(u8, try core.hostBytes(v4d), try core.hostBytes(v4j));

    const empty_ax = try ops.slice(v1d, &.{0}, &.{0}, &.{1});
    defer core.release(empty_ax);
    const with_empty = try ops.concatenate(&.{ empty_ax, v1d }, 0);
    defer core.release(with_empty);
    try t.expect(with_empty.store != v1d.store);
    try t.expectEqualSlices(u8, try core.hostBytes(v1d), try core.hostBytes(with_empty));

    const f32_part = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1.0, 2.0 }), .float32, &.{2});
    defer core.release(f32_part);
    const mixed = try ops.concatenate(&.{ v1a, f32_part }, 0);
    defer core.release(mixed);
    try t.expectEqual(mlx.mlx_dtype.float32, mixed.dtype);
    try t.expectEqualSlices(c_int, &.{5}, mixed.dims());

    // 7. Non-pool origins (`.held`, `.mapped.owned`, `.mlx`, `escaped`, `fillable`) must NOT coalesce.
    const held_t = try core.counterPage();
    defer core.release(held_t);
    const h0 = try ops.slice(held_t, &.{0}, &.{4}, &.{1});
    defer core.release(h0);
    const h1 = try ops.slice(held_t, &.{4}, &.{8}, &.{1});
    defer core.release(h1);
    const hj = try ops.concatenate(&.{ h0, h1 }, 0);
    defer core.release(hj);
    try t.expect(hj.store != held_t.store);

    var fake_store = base.store.*;
    fake_store.origin = .{ .mapped = .{ .payload = null, .release = undefined, .owned = true } };
    try t.expect(!core.canCoalesceStore(&fake_store, true));
    fake_store.origin = .{ .pool = 0 };
    fake_store.fillable = true;
    try t.expect(!core.canCoalesceStore(&fake_store, true));
    fake_store.fillable = false;
    fake_store.escaped = true;
    try t.expect(!core.canCoalesceStore(&fake_store, true));
    fake_store.escaped = false;
    try t.expect(!core.canCoalesceStore(&fake_store, false));
    try t.expect(core.canCoalesceStore(&fake_store, true));
}

test "mlx_matmul promotes mixed float dtypes (bf16 x f32 -> f32)" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    route.active = true;
    defer route.active = false;
    const s = core.stream();
    const af = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const bf = [_]f32{ 5.0, 6.0, 7.0, 8.0 };
    const a32 = mlx.mlx_array_new_data(&af, &.{ 2, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(a32);
    var a16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a16);
    try mlx.check(mlx.mlx_astype(&a16, a32, .bfloat16, s));
    const b32 = mlx.mlx_array_new_data(&bf, &.{ 2, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(b32);
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_matmul(&out, a16, b32, s));
    try mlx.check(mlx.mlx_array_eval(out));
    try t_std.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(out));
    try t_std.expectEqualSlices(f32, &.{ 19.0, 22.0, 43.0, 50.0 }, mlx.mlx_array_data_float32(out).?[0..4]);
}

test "mlx_fast_scaled_dot_product_attention falls back for array mask, head_dim=128 prefill, and sinks" {
    try mlx.requireGpu();
    const was = route.enabled;
    route.enabled = true;
    defer route.enabled = was;
    route.active = true;
    defer route.active = false;
    const s = core.stream();
    // 1. head_dim=128 prefill (q_len=16 > 8) with causal mask
    {
        var q = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q);
        try mlx.check(mlx.mlx_zeros(&q, &.{ 1, 2, 16, 128 }, 4, .float32, s));
        var out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out, q, q, q, 0.125, "causal", .{}, .{}, false, s));
        try mlx.check(mlx.mlx_array_eval(out));
        try t_std.expectEqualSlices(c_int, &.{ 1, 2, 16, 128 }, mlx.getShape(out));
    }
    // 2. array mask + sinks (verifies sink column shifts softmax weights downward accurately)
    {
        // q = 0, k = 0 -> scores = [0, 0]; with sink = 0 -> softmax([0, 0, 0]) = [1/3, 1/3, 1/3] -> out = (2/3) * v
        var q = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q);
        try mlx.check(mlx.mlx_zeros(&q, &.{ 1, 2, 2, 4 }, 4, .float32, s));
        var k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k);
        try mlx.check(mlx.mlx_zeros(&k, &.{ 1, 1, 2, 4 }, 4, .float32, s));
        const v_data = [_]f32{ 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0 };
        const v = mlx.mlx_array_new_data(&v_data, &.{ 1, 1, 2, 4 }, 4, .float32);
        defer _ = mlx.mlx_array_free(v);
        const m_data = [_]bool{ true, true, true, true };
        const mask = mlx.mlx_array_new_data(&m_data, &.{ 1, 1, 2, 2 }, 4, .bool_);
        defer _ = mlx.mlx_array_free(mask);
        const sink_data = [_]f32{ 0.0, 0.0 };
        const sinks = mlx.mlx_array_new_data(&sink_data, &.{2}, 1, .float32);
        defer _ = mlx.mlx_array_free(sinks);
        var out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out, q, k, v, 0.5, "array", mask, sinks, false, s));
        try mlx.check(mlx.mlx_array_eval(out));
        for (mlx.mlx_array_data_float32(out).?[0..16]) |val| {
            try t_std.expectApproxEqAbs(@as(f32, 2.0), val, 2e-3);
        }
    }
}
