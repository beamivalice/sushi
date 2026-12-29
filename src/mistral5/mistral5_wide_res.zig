//! Three FP32 residual streams per row. Read mix rounds to BF16 before RMSNorm
//! (matching `wide_residual.py` and `_all_reduce_wide_residual_cutedsl.py`).
const std = @import("std");
const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const Arr = api.Arr;
const mlp = @import("mistral5_mlp.zig");
const kernel = mlp.kernel;

pub const max_dim: c_int = 8192;

pub const fused_write_read_enabled = true;

pub const PendingWrite = struct {
    update: Arr,
    extra: ?Arr = null,
    wr: Arr,
    ret: Arr,

    pub fn deinit(self: *PendingWrite) void {
        api.free(self.update);
        if (self.extra) |e| api.free(e);
    }
};

fn sigmoid(x: f32) f32 {
    return 1 / (1 + @exp(-x));
}

/// One row, stream-major.
pub fn writeCpu(x: []f32, update: []const f32, extra: ?[]const f32, write_logits: [3]f32, retention: [3]f32) void {
    writeCpuWithForget(x, update, extra, write_logits, retention, 0.1);
}

pub fn writeCpuWithForget(x: []f32, update: []const f32, extra: ?[]const f32, write_logits: [3]f32, retention: [3]f32, max_forget: f32) void {
    const d = update.len;
    std.debug.assert(x.len == 3 * d and (extra == null or extra.?.len == d));
    for (write_logits, retention, 0..) |w, r, s| {
        const keep = @mulAdd(f32, -max_forget, sigmoid(-r), 1);
        for (x[s * d ..][0..d], update, 0..) |*v, u, i| {
            const sum = u + if (extra) |e| e[i] else 0;
            v.* = @mulAdd(f32, sum, 2 * sigmoid(w), v.* * keep);
        }
    }
}

pub fn readCpu(x: []const f32, logits: [3]f32, weight: []const f32, eps: f32, out: []f32) void {
    const d = out.len;
    std.debug.assert(d > 0 and x.len == 3 * d and weight.len == d);
    @memset(out, 0);
    for (logits, 0..) |l, s| {
        const gate = sigmoid(l);
        for (x[s * d ..][0..d], out) |v, *m| m.* = @mulAdd(f32, gate, v, m.*);
    }
    var ss: f32 = 0;
    for (out) |*v| {
        v.* = mlp.bf(v.*);
        ss += v.* * v.*;
    }
    const inv = 1 / @sqrt(ss / @as(f32, @floatFromInt(d)) + eps);
    for (out, weight) |*v, w| v.* = mlp.bf(v.* * inv * mlp.bf(w));
}

const msl = @import("msl.zig").wide_res;
pub const write_source = msl.write_source;
pub const read_source = msl.read_source;
pub const write_read_source = msl.write_read_source;
pub const write_read_spec = msl.write_read_spec;
pub const specs = msl.specs;

fn shape(x: Arr) ![2]c_int {
    const sh = api.getShape(x);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0 or sh[1] > 3 * max_dim or sh[0] > std.math.maxInt(c_int) / 768 or api.dtype(x) != .float32 or @rem(sh[1], 3) != 0 or api.size(x) > std.math.maxInt(c_int)) return error.TensorShape;
    return .{ sh[0], @divExact(sh[1], 3) };
}

fn writeConfig(rows: c_int, d: c_int) api.KernelConfig {
    const n = rows * (if (@rem(d, 4) == 0) @divExact(d, 4) else d);
    const max_tg: c_int = if (rows <= 2) 32 else if (rows <= 8) 64 else 256;
    return .{ .grid = .{ n, 1, 1 }, .group = .{ @min(max_tg, n), 1, 1 } };
}

fn readThreads(d: c_int) c_int {
    if (@rem(d, 4) != 0) return if (d > 4096) 512 else 256;
    const d4 = @divExact(d, 4);
    if (d4 <= 256) return 256;
    if (d4 <= 512) return 512;
    return 768;
}

fn readConfig(rows: c_int, d: c_int) api.KernelConfig {
    const threads = readThreads(d);
    return .{ .grid = .{ rows * threads, 1, 1 }, .group = .{ threads, 1, 1 } };
}

/// True when the Metal pipeline's granted threadgroup limit fits `readThreads(d)` for the fused
/// `sushi_mistral5_wide_write_read` kernel (e.g. false on M1 Max where `DUAL=true, D=5632` grants `576 < 768`).
pub fn fitsWriteRead(granted: usize, d: c_int) bool {
    return granted >= @as(usize, @intCast(readThreads(d)));
}

/// Largest 32-aligned threadgroup width `<= min(readThreads(d), granted)` whose tiles still cover `d`.
/// 4-aligned `d <= 3072` stays on the compile-time single-pass path (`<= 32` regs, 0 spill, `192 B` TG).
/// Returns `readThreads(d)` unchanged when `granted` already fits or is too narrow for `mixed_x[3]` / `mixed[16]`
/// (letting dispatch report `error.ThreadGroupTooLarge` rather than truncating tail columns).
pub fn clampedReadThreads(granted: usize, d: c_int) c_int {
    const want = readThreads(d);
    const want_u: usize = @intCast(want);
    if (granted >= want_u) return want;
    if (@rem(d, 4) == 0 and d <= 3072) return want;
    const min_thr: c_int = if (@rem(d, 4) == 0) blk: {
        const d4 = @divExact(d, 4);
        break :blk @divTrunc(@divTrunc(d4 + 2, 3) + 31, 32) * 32;
    } else @divTrunc(@divTrunc(d + 15, 16) + 31, 32) * 32;
    const fit: c_int = @intCast(@min(granted, want_u) & ~@as(usize, 31));
    return if (fit >= min_thr) fit else want;
}

/// Mutates [rows,3*dim] streams with default max_forget = 0.1. Both update tensors are BF16.
pub fn write(streams: Arr, update: Arr, extra: ?Arr, wr: Arr, ret: Arr) !void {
    return writeWithForget(streams, update, extra, wr, ret, 0.1);
}

pub fn writeWithForget(streams: Arr, update: Arr, extra: ?Arr, wr: Arr, ret: Arr, max_forget: f32) !void {
    if (!(max_forget >= 0 and max_forget <= 1) or !std.math.isFinite(max_forget)) return error.TensorShape;
    const rows, const d = try shape(streams);
    try mlp.check(update, .bfloat16, &.{ rows, d });
    if (extra) |e| try mlp.check(e, .bfloat16, &.{ rows, d });
    try mlp.check(wr, .float32, &.{3});
    try mlp.check(ret, .float32, &.{3});
    var cfg = writeConfig(rows, d);
    try cfg.addOutput(&.{ rows, 3 * d }, .float32);
    try cfg.addTemplate("D", .{ .int = d });
    try cfg.addTemplate("MAX_FORGET", .{ .int = @bitCast(max_forget) });
    try cfg.addTemplate("EXTRA", .{ .boolean = extra != null });
    try api.launchInPlace(try kernel(specs[0]), &.{ update, extra orelse update, wr, ret }, &cfg, &.{streams});
}

pub const Read = struct { logits: Arr, weight: Arr, eps: f32 };

/// Single/final read returns [rows,dim]. Dual returns [2,rows,dim] in mixer,shortcut order.
pub fn read(streams: Arr, first: Read, shortcut: ?Read) !Arr {
    return readRotated(streams, first, shortcut, false, false);
}

pub fn readRotated(streams: Arr, first: Read, shortcut: ?Read, rotate_first: bool, rotate_second: bool) !Arr {
    return readImpl(streams, first, shortcut, rotate_first, rotate_second, 0, false);
}

/// Bit 0 of `rot_extra` appends H128-rotated `first` after the plain output(s);
/// bit 1 (requires `shortcut != null`) appends H128-rotated `shortcut`.
pub fn readWithExtra(streams: Arr, first: Read, shortcut: ?Read, rotate_first: bool, rotate_second: bool, rot_extra: i32) !Arr {
    return readImpl(streams, first, shortcut, rotate_first, rotate_second, rot_extra, false);
}

pub fn readQuantized(streams: Arr, first: Read) !mlp.fast6.QuantizedActivation {
    return readImpl(streams, first, null, true, false, 0, true);
}

fn validateReadArgs(streams: Arr, first: Read, shortcut: ?Read, rotate_first: bool, rotate_second: bool, rot_extra: i32) !struct { rows: c_int, d: c_int, n_out: c_int, second: Read } {
    const rows, const d = try shape(streams);
    if (rot_extra < 0 or rot_extra > 3) return error.TensorShape;
    if ((rot_extra & 1) != 0 and rotate_first) return error.TensorShape;
    if ((rot_extra & 2) != 0 and (shortcut == null or rotate_second)) return error.TensorShape;
    if ((rotate_first or rotate_second or rot_extra != 0) and @rem(d, 128) != 0) return error.TensorShape;
    if (rotate_second and shortcut == null) return error.TensorShape;
    const second = shortcut orelse first;
    for ([_]Read{ first, second }) |r| {
        try mlp.check(r.logits, .float32, &.{3});
        try mlp.check(r.weight, .bfloat16, &.{d});
        if (!(r.eps > 0)) return error.TensorShape;
    }
    const n_out: c_int = (if (shortcut != null) @as(c_int, 2) else 1) +
        @as(c_int, @intFromBool((rot_extra & 1) != 0)) +
        @as(c_int, @intFromBool((rot_extra & 2) != 0));
    return .{ .rows = rows, .d = d, .n_out = n_out, .second = second };
}

fn readImpl(streams: Arr, first: Read, shortcut: ?Read, rotate_first: bool, rotate_second: bool, rot_extra: i32, comptime quant: bool) !(if (quant) mlp.fast6.QuantizedActivation else Arr) {
    if (quant and rot_extra != 0) return error.TensorShape;
    const v = try validateReadArgs(streams, first, shortcut, rotate_first, rotate_second, rot_extra);
    var cfg = readConfig(v.rows, v.d);
    if (quant)
        _ = try mlp.prepareQuantizedOutput(&cfg, v.rows, v.d)
    else
        try cfg.addOutput(if (v.n_out > 1) &.{ v.n_out, v.rows, v.d } else &.{ v.rows, v.d }, .bfloat16);
    try cfg.addTemplate("ROTATE0", .{ .boolean = rotate_first });
    try cfg.addTemplate("ROTATE1", .{ .boolean = rotate_second });
    try cfg.addTemplate("D", .{ .int = v.d });
    try cfg.addTemplate("EPS", .{ .int = @bitCast(first.eps) });
    try cfg.addTemplate("EPS2", .{ .int = @bitCast(v.second.eps) });
    try cfg.addTemplate("DUAL", .{ .boolean = shortcut != null });
    try cfg.addTemplate("ROT_EXTRA", .{ .int = rot_extra });
    const inputs = [_]Arr{ streams, first.logits, first.weight, v.second.logits, v.second.weight };
    const k = try kernel(specs[1]);
    const threads = clampedReadThreads(try api.maxThreads(k, &inputs, &cfg), v.d);
    cfg.grid = .{ v.rows * threads, 1, 1 };
    cfg.group = .{ threads, 1, 1 };
    if (quant) return mlp.launchQuantized(k, &inputs, &cfg, v.rows, v.d);
    return api.launch1(k, &inputs, &cfg);
}

/// Fused in-place stream update followed immediately by `readWithExtra` in one launch.
pub fn writeReadRotated(streams: Arr, p: PendingWrite, max_forget: f32, first: Read, shortcut: ?Read, rotate_first: bool, rotate_second: bool, rot_extra: i32) !Arr {
    if (!(max_forget >= 0 and max_forget <= 1) or !std.math.isFinite(max_forget)) return error.TensorShape;
    const v = try validateReadArgs(streams, first, shortcut, rotate_first, rotate_second, rot_extra);
    try mlp.check(p.update, .bfloat16, &.{ v.rows, v.d });
    if (p.extra) |e| try mlp.check(e, .bfloat16, &.{ v.rows, v.d });
    try mlp.check(p.wr, .float32, &.{3});
    try mlp.check(p.ret, .float32, &.{3});
    var cfg = readConfig(v.rows, v.d);
    try cfg.addOutput(&.{ v.rows, 3 * v.d }, .float32);
    const out_shape = [_]c_int{ v.n_out, v.rows, v.d };
    const out_slice = if (v.n_out > 1) out_shape[0..3] else out_shape[1..3];
    try cfg.addOutput(out_slice, .bfloat16);
    try cfg.addTemplate("ROTATE0", .{ .boolean = rotate_first });
    try cfg.addTemplate("ROTATE1", .{ .boolean = rotate_second });
    try cfg.addTemplate("D", .{ .int = v.d });
    try cfg.addTemplate("MAX_FORGET", .{ .int = @bitCast(max_forget) });
    try cfg.addTemplate("EXTRA", .{ .boolean = p.extra != null });
    try cfg.addTemplate("EPS", .{ .int = @bitCast(first.eps) });
    try cfg.addTemplate("EPS2", .{ .int = @bitCast(v.second.eps) });
    try cfg.addTemplate("DUAL", .{ .boolean = shortcut != null });
    try cfg.addTemplate("ROT_EXTRA", .{ .int = rot_extra });
    const inputs = [_]Arr{ p.update, p.extra orelse p.update, p.wr, p.ret, first.logits, first.weight, v.second.logits, v.second.weight };
    const k = try kernel(write_read_spec);
    if (!fitsWriteRead(try api.maxThreads(k, &inputs, &cfg), v.d)) {
        try writeWithForget(streams, p.update, p.extra, p.wr, p.ret, max_forget);
        return readWithExtra(streams, first, shortcut, rotate_first, rotate_second, rot_extra);
    }
    const out = api.core_mod.handle(try api.core_mod.fresh(.bfloat16, out_slice));
    errdefer api.free(out);
    try api.launchInPlace(k, &inputs, &cfg, &.{ streams, out });
    return out;
}

pub fn writeReadout(streams: Arr, p: PendingWrite, final: Read, max_forget: f32) !Arr {
    return writeReadRotated(streams, p, max_forget, final, null, false, false, 0);
}

pub fn wideResidualReadout(streams: Arr, final: Read) !Arr {
    return read(streams, final, null);
}

test "wide write includes both branches and rounds the mixed read to BF16 before RMSNorm" {
    var x = [_]f32{ 2, 0, 0, 2, -2, 0 };
    const zero: [3]f32 = @splat(0);
    writeCpu(&x, &.{ 1, 2 }, &.{ 1, -2 }, zero, zero);
    try std.testing.expectEqualSlices(f32, &.{ 3.9, 0, 2, 1.9, 0.100000024, 0 }, &x);
    var out: [2]f32 = undefined;
    readCpu(&x, .{ 1, 0, 0 }, &.{ 2, 1 }, 0.01, &out);
    const m0 = mlp.bf(3.9 * sigmoid(1) + 2.0 * 0.5 + 0.100000024 * 0.5);
    const m1 = mlp.bf(1.9 * 0.5);
    const r = 1 / @sqrt((m0 * m0 + m1 * m1) / 2 + 0.01);
    try std.testing.expectEqual(mlp.bf(m0 * r * 2), out[0]);
    try std.testing.expectEqual(mlp.bf(m1 * r), out[1]);
}

test "wide retention protects positive logits and writes independently per stream" {
    var x = [_]f32{ 10, 10, 10 };
    const log3 = @log(@as(f32, 3));
    writeCpu(&x, &.{2}, null, .{ log3, -log3, 0 }, .{ -log3, log3, 0 });
    for (x, [_]f32{ 12.25, 10.75, 11.5 }) |v, want| try std.testing.expectApproxEqAbs(want, v, 1e-6);
}

test "mistral5 wide residual launch and CPU oracle across vector and scalar widths" {
    const zero: [3]f32 = @splat(0);
    for ([_][3]c_int{ .{ 3072, 768, 768 }, .{ 5632, 1408, 768 }, .{ 7, 7, 256 }, .{ 8192, 2048, 768 } }) |case| {
        const d, const writes, const threads = case;
        const wc1 = writeConfig(1, d);
        const wc = writeConfig(2, d);
        const wc4 = writeConfig(4, d);
        const rc = readConfig(2, d);
        try std.testing.expectEqual(writes, wc1.grid[0]);
        try std.testing.expectEqual(@min(32, writes), wc1.group[0]);
        try std.testing.expectEqual(2 * writes, wc.grid[0]);
        try std.testing.expectEqual(@min(32, 2 * writes), wc.group[0]);
        try std.testing.expectEqual(4 * writes, wc4.grid[0]);
        try std.testing.expectEqual(@min(64, 4 * writes), wc4.group[0]);
        try std.testing.expectEqual(2 * threads, rc.grid[0]);
        try std.testing.expectEqual(threads, rc.group[0]);
        try std.testing.expect(fitsWriteRead(@intCast(threads), d));
        try std.testing.expect(!fitsWriteRead(@intCast(threads - 1), d));
    }
    try std.testing.expect(!fitsWriteRead(576, 5632));
    try std.testing.expect(fitsWriteRead(768, 5632));
    try std.testing.expect(fitsWriteRead(1024, 5632));
    try std.testing.expect(fitsWriteRead(576, 2048));
    // clampedReadThreads keeps 4-aligned D<=3072 on its compile-time single-pass width and steps multi-pass widths down to 32-aligned grants covering D.
    try std.testing.expectEqual(@as(c_int, 768), clampedReadThreads(1024, 3072));
    try std.testing.expectEqual(@as(c_int, 768), clampedReadThreads(576, 3072));
    try std.testing.expectEqual(@as(c_int, 768), clampedReadThreads(1024, 5632));
    try std.testing.expectEqual(@as(c_int, 640), clampedReadThreads(640, 5632));
    try std.testing.expectEqual(@as(c_int, 576), clampedReadThreads(576, 5632));
    try std.testing.expectEqual(@as(c_int, 512), clampedReadThreads(512, 5632));
    try std.testing.expectEqual(@as(c_int, 480), clampedReadThreads(480, 5632));
    try std.testing.expectEqual(@as(c_int, 768), clampedReadThreads(448, 5632));
    try std.testing.expectEqual(@as(c_int, 704), clampedReadThreads(704, 8192));
    try std.testing.expectEqual(@as(c_int, 768), clampedReadThreads(640, 8192));
    try std.testing.expectEqual(@as(c_int, 384), clampedReadThreads(384, 4097));
    try std.testing.expectEqual(@as(c_int, 512), clampedReadThreads(256, 4097));
    for ([_][3]c_int{ .{ 3072, 768, 768 }, .{ 5632, 1408, 768 }, .{ 7, 7, 256 }, .{ 8192, 2048, 768 } }) |case| {
        const d, _, _ = case;

        const n: usize = @intCast(d);
        var x: [3 * max_dim]f32 = undefined;
        var u: [max_dim]f32 = undefined;
        var w: [max_dim]f32 = undefined;
        var out: [max_dim]f32 = undefined;
        for (u[0..n], w[0..n], 0..) |*v, *weight, i| {
            v.* = if (i % 2 == 0) 0.5 else -0.5;
            weight.* = @floatFromInt(1 + i % 4);
            for (0..3) |s| x[s * n + i] = @as(f32, @floatFromInt(s)) * v.*;
        }
        writeCpuWithForget(x[0 .. 3 * n], u[0..n], null, zero, zero, 0.1);
        readCpu(x[0 .. 3 * n], zero, w[0..n], 1e-5, out[0..n]);
        for (out[0..n], 0..) |v, i| {
            for (0..3) |s| try std.testing.expectEqual(u[i] * (1 + 0.95 * @as(f32, @floatFromInt(s))), x[s * n + i]);
            try std.testing.expectEqual(2 * u[i] * w[i], v);
        }
    }
}

test "mistral5 wide dual read keeps mixer and shortcut weights distinct through the partial tile" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const d = 5632;
    var x: [2][3 * d]f32 = @splat(@splat(0));
    @memset(x[0][0..d], 2);
    @memset(x[1][0..d], -2);
    const streams = try api.newData(&x, &.{ 2, 3 * d }, .float32);
    defer api.free(streams);
    const logits = try api.zeros(&.{3}, .float32);
    defer api.free(logits);
    var weights: [2]Arr = @splat(api.none);
    defer for (weights) |weight| api.free(weight);
    var w: [d]f32 = undefined;
    inline for (0..2) |s| {
        for (&w, 0..) |*v, i| v.* = @floatFromInt(1 + 16 * s + i % 13);
        const f = try api.newData(&w, &.{d}, .float32);
        defer api.free(f);
        weights[s] = try api.astype(f, .bfloat16);
    }
    const y = try read(streams, .{ .logits = logits, .weight = weights[0], .eps = 1e-5 }, .{ .logits = logits, .weight = weights[1], .eps = 1e-5 });
    defer api.free(y);
    const yf = try api.astype(y, .float32);
    defer api.free(yf);
    try api.synchronize(api.stream());
    for (try api.data(f32, yf), 0..) |v, i| {
        const weight: f32 = @floatFromInt(1 + 16 * (i / (2 * d)) + i % d % 13);
        try std.testing.expectEqual(if (i / d % 2 == 0) weight else -weight, v);
    }
}

test "mistral5 wide H128 matches standalone Fast8 on Nano and Flash" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    inline for (.{ 3, 7 }) |t| {
        inline for (.{ 3072, 5632 }) |d| {
            var data: [t * 3 * d]f32 = undefined;
            for (&data, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i * 37 % 521)) - 260) / 31;
            const f = try api.newData(&data, &.{ t, 3 * d }, .float32);
            defer api.free(f);
            const logits = try api.zeros(&.{3}, .float32);
            defer api.free(logits);
            const norm = try api.newData(&@as([d]u16, @splat(0x3fa0)), &.{d}, .bfloat16);
            defer api.free(norm);
            const first: Read = .{ .logits = logits, .weight = norm, .eps = 1e-5 };
            const second: Read = .{ .logits = logits, .weight = norm, .eps = 0.25 };
            const plain = try read(f, first, null);
            defer api.free(plain);
            const fused = try readRotated(f, first, null, true, false);
            defer api.free(fused);
            try mlp.expectRotation(plain, fused);
            const dual = try read(f, first, second);
            defer api.free(dual);
            const rotated = try @import("../fast8_dense.zig").rotateA16Rows(api.stream(), dual, .zero);
            defer api.free(rotated);
            for ([_][2]bool{ .{ false, true }, .{ true, false }, .{ true, true } }) |rotate| {
                const result = try readRotated(f, first, second, rotate[0], rotate[1]);
                defer api.free(result);
                for (0..2) |s| {
                    const expected = if (rotate[s]) rotated else dual;
                    const start = s * t * d;
                    try std.testing.expectEqualSlices(u16, (try api.data(u16, expected))[start..][0 .. t * d], (try api.data(u16, result))[start..][0 .. t * d]);
                }
            }
        }
    }
}

test "mistral5 Fast6 producers match H128 A8 including padding and zero rows" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const n = 9;
    const d = 5632;
    var data: [n * 3 * d]f32 = undefined;
    for (&data, 0..) |*v, i| v.* = if (i < 3 * d) 0 else (@as(f32, @floatFromInt(i * 37 % 521)) - 260) / 31;
    const streams = try api.newData(&data, &.{ n, 3 * d }, .float32);
    defer api.free(streams);
    const logits = try api.zeros(&.{3}, .float32);
    defer api.free(logits);
    const norm = try api.newData(&@as([d]u16, @splat(0x3fa0)), &.{d}, .bfloat16);
    defer api.free(norm);
    const first: Read = .{ .logits = logits, .weight = norm, .eps = 1e-5 };
    const plain = try read(streams, first, null);
    defer api.free(plain);
    try expectQuantized(plain, try readQuantized(streams, first));
    const up = try api.astype(streams, .bfloat16);
    defer api.free(up);
    const act = try mlp.activateScaled(up, 7.5);
    defer api.free(act);
    try expectQuantized(act, try mlp.activateScaledQuantized(up, 7.5, .zero));
}

test "mistral5 wide read D=8192 covers 3rd vector iteration dual and quantized" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const n = 9;
    const d = 8192;
    var x: [n][3 * d]f32 = @splat(@splat(0));
    for (&x, 0..) |*row, r| @memset(row[0..d], if (r % 2 == 0) 2 else -2);
    const streams = try api.newData(&x, &.{ n, 3 * d }, .float32);
    defer api.free(streams);
    const logits = try api.zeros(&.{3}, .float32);
    defer api.free(logits);
    var weights: [2]Arr = @splat(api.none);
    defer for (weights) |weight| api.free(weight);
    var w: [d]f32 = undefined;
    inline for (0..2) |s| {
        for (&w, 0..) |*v, i| v.* = @floatFromInt(1 + 16 * s + i % 13);
        const f = try api.newData(&w, &.{d}, .float32);
        defer api.free(f);
        weights[s] = try api.astype(f, .bfloat16);
    }
    const first: Read = .{ .logits = logits, .weight = weights[0], .eps = 1e-5 };
    const second: Read = .{ .logits = logits, .weight = weights[1], .eps = 1e-5 };
    const y = try read(streams, first, second);
    defer api.free(y);
    const yf = try api.astype(y, .float32);
    defer api.free(yf);
    try api.synchronize(api.stream());
    for (try api.data(f32, yf), 0..) |v, i| {
        const weight: f32 = @floatFromInt(1 + 16 * (i / (n * d)) + i % d % 13);
        try std.testing.expectEqual(if (i / d % n % 2 == 0) weight else -weight, v);
    }
    const plain = try read(streams, first, null);
    defer api.free(plain);
    try expectQuantized(plain, try readQuantized(streams, first));
}

fn expectQuantized(plain: Arr, actual: mlp.fast6.QuantizedActivation) !void {
    defer actual.deinit();
    const expected = try mlp.fast6.quantizeRowsG1(api.stream(), plain, .zero);
    defer expected.deinit();
    for ([_]Arr{ expected.xq, expected.xs }, [_]Arr{ actual.xq, actual.xs }) |a, b| {
        try std.testing.expectEqual(api.dtype(a), api.dtype(b));
        try std.testing.expectEqualSlices(c_int, api.getShape(a), api.getShape(b));
        try std.testing.expectEqualSlices(u8, try api.data(u8, a), try api.data(u8, b));
    }
}

test "mistral5 wide_read ROT_EXTRA and write_read_spec resolve cleanly" {
    var resolved: custom.Resolved = undefined;
    try std.testing.expect(custom.resolveSpecs(
        &specs,
        "sushi_mistral5_wide_read",
        &.{
            .{ .name = "streams", .dtype = .float32 },
            .{ .name = "logits", .dtype = .float32 },
            .{ .name = "weight", .dtype = .bfloat16 },
            .{ .name = "logits2", .dtype = .float32 },
            .{ .name = "weight2", .dtype = .bfloat16 },
        },
        &.{.bfloat16},
        &.{
            .{ .name = "ROTATE0", .value = .{ .boolean = false } },
            .{ .name = "ROTATE1", .value = .{ .boolean = false } },
            .{ .name = "D", .value = .{ .int = 5632 } },
            .{ .name = "EPS", .value = .{ .int = @bitCast(@as(f32, 1e-5)) } },
            .{ .name = "EPS2", .value = .{ .int = @bitCast(@as(f32, 1e-5)) } },
            .{ .name = "DUAL", .value = .{ .boolean = true } },
            .{ .name = "ROT_EXTRA", .value = .{ .int = 3 } },
        },
        &resolved,
    ));
    const wr_specs = [_]custom.KernelSpec{write_read_spec};
    try std.testing.expect(custom.resolveSpecs(
        &wr_specs,
        "sushi_mistral5_wide_write_read",
        &.{
            .{ .name = "update", .dtype = .bfloat16 },
            .{ .name = "extra", .dtype = .bfloat16 },
            .{ .name = "wr", .dtype = .float32 },
            .{ .name = "ret", .dtype = .float32 },
            .{ .name = "logits", .dtype = .float32 },
            .{ .name = "weight", .dtype = .bfloat16 },
            .{ .name = "logits2", .dtype = .float32 },
            .{ .name = "weight2", .dtype = .bfloat16 },
        },
        &.{ .float32, .bfloat16 },
        &.{
            .{ .name = "ROTATE0", .value = .{ .boolean = true } },
            .{ .name = "ROTATE1", .value = .{ .boolean = false } },
            .{ .name = "D", .value = .{ .int = 5632 } },
            .{ .name = "EXTRA", .value = .{ .boolean = true } },
            .{ .name = "EPS", .value = .{ .int = @bitCast(@as(f32, 1e-5)) } },
            .{ .name = "EPS2", .value = .{ .int = @bitCast(@as(f32, 1e-5)) } },
            .{ .name = "DUAL", .value = .{ .boolean = true } },
            .{ .name = "ROT_EXTRA", .value = .{ .int = 2 } },
        },
        &resolved,
    ));
}

test "mistral5 wide write_read falls back to unfused write+read when pipeline maxThreads < 768 (#1607)" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const kp = api.kernel_mod.testPtrs();
    defer {
        kp.grant_cap.* = std.math.maxInt(usize);
        kp.grant_cap_name.* = "";
        kp.refused_threads.* = 0;
    }

    const rows = 2;
    const d = 5632;
    var init_streams: [rows * 3 * d]f32 = undefined;
    for (&init_streams, 0..) |*v, i| v.* = (@as(f32, @floatFromInt((i * 41 + 7) % 509)) - 254.0) / 29.0;
    var u_f32: [rows * d]f32 = undefined;
    var e_f32: [rows * d]f32 = undefined;
    for (&u_f32, &e_f32, 0..) |*u, *e, i| {
        u.* = (@as(f32, @floatFromInt((i * 19 + 3) % 251)) - 125.0) / 61.0;
        e.* = (@as(f32, @floatFromInt((i * 23 + 11) % 257)) - 128.0) / 73.0;
    }
    var w0_f32: [d]f32 = undefined;
    var w1_f32: [d]f32 = undefined;
    for (&w0_f32, &w1_f32, 0..) |*a, *b, i| {
        a.* = 0.75 + @as(f32, @floatFromInt(i % 17)) * 0.0625;
        b.* = 1.25 - @as(f32, @floatFromInt(i % 13)) * 0.03125;
    }

    const u_src = try api.newData(&u_f32, &.{ rows, d }, .float32);
    defer api.free(u_src);
    const update = try api.astype(u_src, .bfloat16);
    defer api.free(update);
    const e_src = try api.newData(&e_f32, &.{ rows, d }, .float32);
    defer api.free(e_src);
    const extra = try api.astype(e_src, .bfloat16);
    defer api.free(extra);
    const w0_src = try api.newData(&w0_f32, &.{d}, .float32);
    defer api.free(w0_src);
    const w0 = try api.astype(w0_src, .bfloat16);
    defer api.free(w0);
    const w1_src = try api.newData(&w1_f32, &.{d}, .float32);
    defer api.free(w1_src);
    const w1 = try api.astype(w1_src, .bfloat16);
    defer api.free(w1);

    const wr_vals = [_]f32{ -0.4, 0.25, 0.9 };
    const ret_vals = [_]f32{ 1.2, -0.3, 0.5 };
    const l0_vals = [_]f32{ 0.3, -0.6, 0.1 };
    const l1_vals = [_]f32{ -0.2, 0.7, -0.5 };
    const wr = try api.newData(&wr_vals, &.{3}, .float32);
    defer api.free(wr);
    const ret = try api.newData(&ret_vals, &.{3}, .float32);
    defer api.free(ret);
    const l0 = try api.newData(&l0_vals, &.{3}, .float32);
    defer api.free(l0);
    const l1 = try api.newData(&l1_vals, &.{3}, .float32);
    defer api.free(l1);

    const first: Read = .{ .logits = l0, .weight = w0, .eps = 1e-5 };
    const second: Read = .{ .logits = l1, .weight = w1, .eps = 1e-4 };

    const cases = [_]struct {
        dual: bool,
        with_extra: bool,
        rot0: bool,
        rot1: bool,
        rot_extra: i32,
    }{
        .{ .dual = true, .with_extra = false, .rot0 = false, .rot1 = false, .rot_extra = 0 },
        .{ .dual = true, .with_extra = true, .rot0 = false, .rot1 = false, .rot_extra = 3 },
        .{ .dual = true, .with_extra = true, .rot0 = true, .rot1 = false, .rot_extra = 2 },
        .{ .dual = false, .with_extra = false, .rot0 = false, .rot1 = false, .rot_extra = 0 },
    };

    for (cases) |tc| {
        const pending: PendingWrite = .{
            .update = update,
            .extra = if (tc.with_extra) extra else null,
            .wr = wr,
            .ret = ret,
        };
        const sc: ?Read = if (tc.dual) second else null;

        // 1. Reference via explicit unfused writeWithForget + readWithExtra (always 0-ULP oracle).
        const s_unfused = try api.newData(&init_streams, &.{ rows, 3 * d }, .float32);
        defer api.free(s_unfused);
        try writeWithForget(s_unfused, pending.update, pending.extra, pending.wr, pending.ret, 0.1);
        const y_unfused = try readWithExtra(s_unfused, first, sc, tc.rot0, tc.rot1, tc.rot_extra);
        defer api.free(y_unfused);

        // 2. Uncapped writeReadRotated (uses fused wide_write_read on Apple9/10 where grant >= 768).
        kp.grant_cap.* = std.math.maxInt(usize);
        kp.grant_cap_name.* = "";
        kp.refused_threads.* = 0;
        const s_uncapped = try api.newData(&init_streams, &.{ rows, 3 * d }, .float32);
        defer api.free(s_uncapped);
        const y_uncapped = if (tc.dual)
            try writeReadRotated(s_uncapped, pending, 0.1, first, sc, tc.rot0, tc.rot1, tc.rot_extra)
        else
            try writeReadout(s_uncapped, pending, first, 0.1);
        defer api.free(y_uncapped);
        try std.testing.expectEqual(@as(usize, 0), kp.refused_threads.*);

        // 3. M1 Max simulated cap: grant_cap = 576 on sushi_mistral5_wide_write_read only.
        kp.grant_cap_name.* = "sushi_mistral5_wide_write_read";
        kp.grant_cap.* = 576;
        kp.refused_threads.* = 0;
        const s_capped = try api.newData(&init_streams, &.{ rows, 3 * d }, .float32);
        defer api.free(s_capped);
        const y_capped = if (tc.dual)
            try writeReadRotated(s_capped, pending, 0.1, first, sc, tc.rot0, tc.rot1, tc.rot_extra)
        else
            try writeReadout(s_capped, pending, first, 0.1);
        defer api.free(y_capped);
        try std.testing.expectEqual(@as(usize, 0), kp.refused_threads.*);

        try api.synchronize(api.stream());
        try std.testing.expectEqualSlices(f32, try api.data(f32, s_unfused), try api.data(f32, s_capped));
        try std.testing.expectEqualSlices(u16, try api.data(u16, y_unfused), try api.data(u16, y_capped));
        try std.testing.expectEqualSlices(f32, try api.data(f32, s_uncapped), try api.data(f32, s_capped));
        try std.testing.expectEqualSlices(u16, try api.data(u16, y_uncapped), try api.data(u16, y_capped));
    }
}

test "mistral5 wide read clamps to pipeline maxThreads without refusal" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const kp = api.kernel_mod.testPtrs();
    defer {
        kp.grant_cap.* = std.math.maxInt(usize);
        kp.grant_cap_name.* = "";
        kp.refused_threads.* = 0;
    }

    const rows = 9;
    const a = std.testing.allocator;
    const l0 = try api.newData(&[_]f32{ 0.3, -0.6, 0.1 }, &.{3}, .float32);
    defer api.free(l0);
    const l1 = try api.newData(&[_]f32{ -0.2, 0.7, -0.5 }, &.{3}, .float32);
    defer api.free(l1);

    for ([_]c_int{ 3072, 5632 }) |d| {
        const du: usize = @intCast(d);
        const init_streams = try a.alloc(f32, rows * 3 * du);
        defer a.free(init_streams);
        for (init_streams, 0..) |*v, i| v.* = (@as(f32, @floatFromInt((i * 37 + 13) % 499)) - 249.0) / 31.0;
        const w0_f32 = try a.alloc(f32, du);
        defer a.free(w0_f32);
        const w1_f32 = try a.alloc(f32, du);
        defer a.free(w1_f32);
        for (w0_f32, w1_f32, 0..) |*x0, *x1, i| {
            x0.* = 0.75 + @as(f32, @floatFromInt(i % 19)) * 0.0625;
            x1.* = 1.25 - @as(f32, @floatFromInt(i % 11)) * 0.03125;
        }

        const streams = try api.newData(init_streams.ptr, &.{ rows, 3 * d }, .float32);
        defer api.free(streams);
        const w0_src = try api.newData(w0_f32.ptr, &.{d}, .float32);
        defer api.free(w0_src);
        const w0 = try api.astype(w0_src, .bfloat16);
        defer api.free(w0);
        const w1_src = try api.newData(w1_f32.ptr, &.{d}, .float32);
        defer api.free(w1_src);
        const w1 = try api.astype(w1_src, .bfloat16);
        defer api.free(w1);
        const first: Read = .{ .logits = l0, .weight = w0, .eps = 1e-5 };
        const second: Read = .{ .logits = l1, .weight = w1, .eps = 1e-4 };

        // Reference at full grant (768 threads/tg).
        kp.grant_cap.* = std.math.maxInt(usize);
        kp.grant_cap_name.* = "";
        kp.refused_threads.* = 0;
        const y_ref = try readWithExtra(streams, first, second, false, false, 3);
        defer api.free(y_ref);
        const q_ref = try readQuantized(streams, first);
        defer q_ref.deinit();

        kp.grant_cap_name.* = "sushi_mistral5_wide_read";
        if (d > 3072) {
            // Capped at 576 threads/tg on multi-pass wide_read: succeeds with 0 refusals and matches within <= 1 BF16 ULP.
            kp.grant_cap.* = 576;
            kp.refused_threads.* = 0;
            const y_cap = try readWithExtra(streams, first, second, false, false, 3);
            defer api.free(y_cap);
            const q_cap = try readQuantized(streams, first);
            defer q_cap.deinit();
            try std.testing.expectEqual(@as(usize, 0), kp.refused_threads.*);
            try api.synchronize(api.stream());

            const ref_u16 = try api.data(u16, y_ref);
            const cap_u16 = try api.data(u16, y_cap);
            try std.testing.expectEqual(ref_u16.len, cap_u16.len);
            for (ref_u16, cap_u16) |r, c| {
                const diff: u16 = if (r >= c) r - c else c - r;
                try std.testing.expect(diff <= 1);
            }
            const ref_xs = try api.data(f32, q_ref.xs);
            const cap_xs = try api.data(f32, q_cap.xs);
            for (ref_xs, cap_xs) |r, c| try std.testing.expectApproxEqRel(r, c, 1e-5);

            // Grant too small for mixed_x[3] (needs >= 480 for D=5632) refuses cleanly.
            kp.grant_cap.* = 256;
            try @import("../test_expect.zig").expectError(error.ThreadGroupTooLarge, readWithExtra(streams, first, second, false, false, 0));
        } else {
            // Single-pass D<=3072 refuses cleanly below 768 rather than truncating tail columns.
            kp.grant_cap.* = 576;
            try @import("../test_expect.zig").expectError(error.ThreadGroupTooLarge, readWithExtra(streams, first, second, false, false, 0));
        }
    }
}
