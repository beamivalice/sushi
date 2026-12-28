//! Dense and shared FFNs. All projection weights are [out, in].
const std = @import("std");
const api = @import("../tensor/api.zig");
const mm = @import("../tensor/matmul.zig");
const core = api.core_mod;
const A = api.Arr;
pub const custom = @import("../tensor/metallib_custom.zig");

pub fn input(name: []const u8, dt: custom.Dtype) custom.InputSlot {
    return .{ .name = name, .ty = .{ .fixed = dt } };
}
pub fn output(name: []const u8, dt: custom.Dtype) custom.OutputSlot {
    return .{ .name = name, .ty = .{ .fixed = dt } };
}

fn KernelCache(comptime name: []const u8) type {
    return struct {
        const tag = name;
        var def: ?api.Kernel = null;
    };
}

/// Keep the runtime bindings and the precompiled catalog in lockstep.
pub fn kernel(comptime spec: custom.KernelSpec) !api.Kernel {
    const Cache = KernelCache(spec.name);
    _ = Cache.tag;
    if (Cache.def) |d| return d;
    var ins: [spec.inputs.len][]const u8 = undefined;
    var outs: [spec.outputs.len][]const u8 = undefined;
    inline for (spec.inputs, 0..) |slot, i| ins[i] = slot.name;
    inline for (spec.outputs, 0..) |slot, i| outs[i] = slot.name;
    const d = try api.createKernel(spec.name, &ins, &outs, spec.source, spec.header, true, false);
    Cache.def = d;
    return d;
}

pub fn check(a: A, dt: api.Dtype, shape: []const c_int) !void {
    if (api.dtype(a) != dt or !std.mem.eql(c_int, api.getShape(a), shape)) return error.TensorShape;
}

pub fn rows(x: A, width: c_int) !c_int {
    const dims = api.getShape(x);
    if (dims.len != 2 or dims[0] <= 0 or dims[1] != width or api.dtype(x) != .bfloat16) return error.TensorShape;
    return dims[0];
}

pub fn linear(x: A, w: A) !A {
    if (rowsFit(x, w)) return linearRows(x, w);
    return stockLinear(x, w);
}

fn stockLinear(x: A, w: A) !A {
    const a = try core.take(x);
    defer core.release(a);
    const b = try core.take(w);
    defer core.release(b);
    if (a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]) return error.TensorShape;
    const wt = try api.ops_mod.transpose(b, &.{ 1, 0 });
    defer core.release(wt);
    const guard = mm.exactF32();
    defer guard.end();
    return core.handle(try mm.matmul(a, wt));
}

pub const fast6 = @import("../fast6_dense.zig");
pub const KGrainOffset = fast6.KGrainOffset;
const msl = @import("msl.zig").mlp;
pub const rotation_header = msl.rotation_header;
pub const producer_out = msl.producer_out;
pub const producer_type = msl.producer_type;
pub const producer_header = msl.producer_header;
pub const activation_source = msl.activation_source;
pub const linear_rows_source = msl.linear_rows_source;
pub const linear_rows6_source = msl.linear_rows6_source;
pub const linear_rows_f32_source = msl.linear_rows_f32_source;
pub const mxfp8_rows_source = msl.mxfp8_rows_source;
pub const specs = msl.specs;

pub const QuantizedOutputSpec = struct { pad: c_int, bytes: c_int };

pub fn prepareQuantizedOutput(cfg: *api.KernelConfig, n: c_int, d: c_int) !QuantizedOutputSpec {
    if (n <= 8 or d <= 0 or @rem(d, 128) != 0 or d > 16896) return error.TensorShape;
    const pad = try fast6.paddedRowsG1(n);
    const bytes = std.math.cast(c_int, @as(i64, pad) * (d + 4)) orelse return error.TensorShape;
    try cfg.addOutput(&.{bytes}, .int8);
    return .{ .pad = pad, .bytes = bytes };
}

pub fn launchQuantized(k: api.Kernel, inputs: []const A, cfg: *api.KernelConfig, n: c_int, d: c_int) !fast6.QuantizedActivation {
    const qout: QuantizedOutputSpec = if (cfg.n_out == 0)
        try prepareQuantizedOutput(cfg, n, d)
    else blk: {
        if (n <= 8 or d <= 0 or @rem(d, 128) != 0 or d > 16896) return error.TensorShape;
        const pad = try fast6.paddedRowsG1(n);
        const bytes = std.math.cast(c_int, @as(i64, pad) * (d + 4)) orelse return error.TensorShape;
        break :blk .{ .pad = pad, .bytes = bytes };
    };
    const pad = qout.pad;
    const bytes = qout.bytes;
    cfg.grid[0] = std.math.mul(c_int, pad, cfg.group[0]) catch return error.TensorShape;
    const buf = try api.launch1(k, inputs, cfg);
    defer api.free(buf);
    const q = try api.slice(buf, &.{0}, &.{pad * d}, &.{1});
    defer api.free(q);
    const scales = try api.slice(buf, &.{pad * d}, &.{bytes}, &.{1});
    defer api.free(scales);
    const t = try core.take(scales);
    defer core.release(t);
    const xs = core.handle(try api.ops_mod.reinterpret(t, .float32));
    defer api.free(xs);
    const xq = try api.reshape(q, &.{ 1, pad, d });
    errdefer api.free(xq);
    return .{ .xq = xq, .xs = try api.reshape(xs, &.{ 1, pad }), .batch = 1, .rows = n, .rpad = pad, .k = d };
}

/// Largest 32-aligned threadgroup width `<= min(default, granted)` whose `float4 rot[5]` tiles cover `d`.
/// Returns the default width when `granted` already fits or is too small to cover `d` in 5 vector passes.
pub fn relu2QuantThreads(granted: usize, d: c_int) c_int {
    const want: c_int = if (d <= 4096) 256 else if (d <= 8192) 512 else 1024;
    const want_u: usize = @intCast(want);
    if (granted >= want_u) return want;
    const min_thr: c_int = @divTrunc(@divTrunc(d + 19, 20) + 31, 32) * 32;
    const fit: c_int = @intCast(@min(granted, want_u) & ~@as(usize, 31));
    return if (fit >= min_thr) fit else want;
}

pub fn activateScaledQuantized(x: A, clamp_scale: f32, k_offset: KGrainOffset) !fast6.QuantizedActivation {
    const dims = api.getShape(x);
    if (dims.len != 2 or api.dtype(x) != .bfloat16 or !(clamp_scale > 0) or !std.math.isFinite(clamp_scale)) return error.TensorShape;
    const d = dims[1];
    if (d <= 0) return error.TensorShape;
    const k_off_i32 = k_offset.fcIntForWidth(@intCast(d)) catch return error.TensorShape;
    var cfg: api.KernelConfig = .{ .grid = .{ 1, 1, 1 }, .group = .{ 1, 1, 1 } };
    _ = try prepareQuantizedOutput(&cfg, dims[0], d);
    try cfg.addTemplate("ROTATE", .{ .boolean = true });
    try cfg.addTemplate("CLAMP", .{ .int = @bitCast(clamp_scale) });
    try cfg.addTemplate("D", .{ .int = d });
    try cfg.addTemplate("K_OFFSET", .{ .int = k_off_i32 });
    const k = try kernel(specs[0]);
    const threads = relu2QuantThreads(try api.maxThreads(k, &.{x}, &cfg), d);
    cfg.group = .{ threads, 1, 1 };
    return launchQuantized(k, &.{x}, &cfg, dims[0], d);
}

pub const rows_max: c_int = msl.rows_max;
const rows_tm: c_int = msl.rows_tm;
const rows_nsg: c_int = msl.rows_nsg;
const projections_max = msl.projections_max;

fn rowsKernelFits(x: A, w: A, w_dtype: api.Dtype) bool {
    const xs = api.getShape(x);
    const ws = api.getShape(w);
    return xs.len == 2 and ws.len == 2 and xs[0] >= 1 and xs[1] == ws[1] and @rem(xs[1], 8) == 0 and
        api.dtype(x) == .bfloat16 and api.dtype(w) == w_dtype and !@import("sushi_device").current().has(.matrix_g17);
}

fn rowsShape(x: A, w: A, w_dtype: api.Dtype) bool {
    return rowsKernelFits(x, w, w_dtype) and api.getShape(x)[0] <= rows_max;
}

/// BF16 `x [T, K]` and `w [N, K]` the rows kernels take in launches of `rows_max` rows.
pub fn rowsShapeAny(x: A, w: A) bool {
    return rowsKernelFits(x, w, .bfloat16);
}

pub fn rowsFit(x: A, w: A) bool {
    return rowsShape(x, w, .bfloat16);
}

/// `x [T, K] @ w [N, K]^T` as BF16 for `rowsFit` inputs: FP32 products and sums, one rounding.
pub fn linearRows(x: A, w: A) !A {
    return rowsLaunch(specs[2], &.{ x, w }, .bfloat16);
}

/// E4M3 codes `w [N, K]` with E8M0 `scales [N, K/32]`.
pub fn mxfp8RowsFit(x: A, w: A, scales: A) bool {
    if (!rowsShape(x, w, .uint8)) return false;
    const k = api.getShape(x)[1];
    return @rem(k, 32) == 0 and api.dtype(scales) == .uint8 and
        std.mem.eql(c_int, api.getShape(scales), &.{ api.getShape(w)[0], @divExact(k, 32) });
}

/// `linearRows` of `x` against six weights in one launch, for inputs each `rowsFit`.
pub fn linearRows6(x: A, ws: [projections_max]A) ![projections_max]A {
    const t = api.getShape(x)[0];
    const per_group = rows_tm * rows_nsg;
    var groups: c_int = 0;
    for (ws) |w| groups += @divTrunc(api.getShape(w)[0] + per_group - 1, per_group);
    var cfg: api.KernelConfig = .{ .grid = .{ groups * 32 * rows_nsg, 1, 1 }, .group = .{ 32 * rows_nsg, 1, 1 } };
    for (ws) |w| try cfg.addOutput(&.{ t, api.getShape(w)[0] }, .bfloat16);
    try cfg.addTemplate("ROWS", .{ .int = t });
    var inputs: [projections_max + 1]A = undefined;
    inputs[0] = x;
    @memcpy(inputs[1..], &ws);
    var out: [projections_max]A = undefined;
    try api.launch(try kernel(specs[4]), &inputs, &cfg, &out);
    return out;
}

/// `x [T, K] @ (codes * scale) [N, K]^T` as BF16 for `mxfp8RowsFit` inputs.
pub fn mxfp8Rows(x: A, w: A, scales: A) !A {
    return rowsLaunch(specs[3], &.{ x, w, scales }, .bfloat16);
}

/// Builds every row count's pipeline of the rows kernels (and `head`, their FP32-logits form) at load:
/// a verify, a copy round or a joined decode may reach any width up to `rows_max`.
pub fn warmRows(comptime head: custom.KernelSpec) !void {
    const k = 32;
    const w = try api.zeros(&.{ 4, k }, .bfloat16);
    defer api.free(w);
    if (!rowsShapeAny(w, w)) return;
    const codes = try api.zeros(&.{ 4, k }, .uint8);
    defer api.free(codes);
    const scales = try api.zeros(&.{ 4, 1 }, .uint8);
    defer api.free(scales);
    var t: c_int = 1;
    while (t <= rows_max) : (t += 1) {
        const x = try api.zeros(&.{ t, k }, .bfloat16);
        defer api.free(x);
        const a = try linearRows(x, w);
        defer api.free(a);
        const b = try mxfp8Rows(x, codes, scales);
        defer api.free(b);
        const c = try rowsLaunch(head, &.{ x, w }, .float32);
        defer api.free(c);
        const six = try linearRows6(x, @splat(w));
        defer for (six) |o| api.free(o);
        try api.evalAll(&.{ a, b, c, six[0] });
    }
}

pub fn rowsLaunch(comptime spec: custom.KernelSpec, inputs: []const A, out: api.Dtype) !A {
    const t = api.getShape(inputs[0])[0];
    const n = api.getShape(inputs[1])[0];
    const per_group = rows_tm * rows_nsg;
    var cfg: api.KernelConfig = .{ .grid = .{ @divTrunc(n + per_group - 1, per_group) * 32 * rows_nsg, 1, 1 }, .group = .{ 32 * rows_nsg, 1, 1 } };
    try cfg.addOutput(&.{ t, n }, out);
    try cfg.addTemplate("ROWS", .{ .int = t });
    return api.launch1(try kernel(spec), inputs, &cfg);
}

pub fn splitQkv(x: A) ![3]A {
    const shape = api.getShape(x);
    if (shape.len != 2 or shape[1] <= 512 or @rem(shape[1], 256) != 0) return error.TensorShape;
    const t = try rows(x, shape[1]);
    const q = shape[1] - 512;
    const width = @divExact(shape[1], 8);
    var cfg: api.KernelConfig = .{ .grid = .{ width, t, 1 }, .group = .{ @min(width, 64), 1, 1 } };
    try cfg.addTemplate("Q4", .{ .int = @divExact(q, 4) });
    try cfg.addOutput(&.{ t, q }, .bfloat16);
    try cfg.addOutput(&.{ t, 256 }, .bfloat16);
    try cfg.addOutput(&.{ t, 256 }, .bfloat16);
    return api.launch3(try kernel(specs[1]), &.{x}, &cfg);
}

pub fn activate(x: A) !A {
    return activateScaled(x, 16.0);
}

pub fn activateScaled(x: A, clamp_scale: f32) !A {
    return activateScaledRotated(x, clamp_scale, false, .zero);
}

pub fn activateScaledRotated(x: A, clamp_scale: f32, rotate: bool, k_offset: KGrainOffset) !A {
    if (api.dtype(x) != .bfloat16 or api.size(x) == 0 or api.size(x) > std.math.maxInt(c_int) or !(clamp_scale > 0) or !std.math.isFinite(clamp_scale)) return error.TensorShape;
    if (!rotate and !k_offset.isZero()) return error.TensorShape;
    const n: c_int = @intCast(api.size(x));
    var cfg: api.KernelConfig = .{ .grid = .{ n, 1, 1 }, .group = .{ @min(n, 256), 1, 1 } };
    var k_off_i32: i32 = 0;
    if (rotate) {
        const dims = api.getShape(x);
        if (dims.len < 2) return error.TensorShape;
        const d = dims[dims.len - 1];
        if (d <= 0 or @rem(d, 128) != 0) return error.TensorShape;
        k_off_i32 = k_offset.fcIntForWidth(@intCast(d)) catch return error.TensorShape;
        const groups = @divExact(d, 4);
        cfg.grid = .{ groups, @divExact(n, d), 1 };
        cfg.group = .{ @min(groups, 256), 1, 1 };
    } else if (@rem(n, 8) == 0) {
        const groups = @divExact(n, 8);
        cfg.grid = .{ groups, 1, 1 };
        cfg.group = .{ @min(groups, 256), 1, 1 };
        try cfg.addTemplate("D", .{ .int = 8 });
    }
    try cfg.addOutput(api.getShape(x), .bfloat16);
    try cfg.addTemplate("ROTATE", .{ .boolean = rotate });
    try cfg.addTemplate("CLAMP", .{ .int = @bitCast(clamp_scale) });
    try cfg.addTemplate("K_OFFSET", .{ .int = k_off_i32 });
    return api.launch1(try kernel(specs[0]), &.{x}, &cfg);
}

pub const Weights = struct { w1: A, w2: A };
pub fn forward(x: A, w: Weights) !A {
    const h = try linear(x, w.w1);
    defer api.free(h);
    const y = try activate(h);
    defer api.free(y);
    return linear(y, w.w2);
}

pub fn bf(x: f32) f32 {
    if (!std.math.isFinite(x)) return x;
    const b: u32 = @bitCast(x);
    return @bitCast((b +% 0x7fff +% ((b >> 16) & 1)) & 0xffff0000);
}

pub fn activationRef(x: f32, routed: bool) f32 {
    return activationRefScaled(x, 16, routed);
}

pub fn activationRefScaled(x: f32, clamp_scale: f32, routed: bool) f32 {
    const c = clamp_scale * std.math.tanh(bf(x) / clamp_scale);
    if (c < 0) return 0;
    const y = if (routed) bf(c) else c;
    return bf(y * y);
}

pub fn linearRef(x: []const f32, w: []const f32, out: []f32) void {
    std.debug.assert(w.len == x.len * out.len);
    for (out, 0..) |*v, i| {
        var acc: f32 = 0;
        for (x, w[i * x.len ..][0..x.len]) |a, b| acc += bf(a) * bf(b);
        v.* = bf(acc);
    }
}
pub fn denseRef(x: []const f32, w1: []const f32, w2: []const f32, tmp: []f32, out: []f32) void {
    linearRef(x, w1, tmp);
    for (tmp) |*v| v.* = activationRef(v.*, false);
    linearRef(tmp, w2, out);
}

test "mistral5 dense square rounds once after tanh and square" {
    try std.testing.expectEqual(@as(f32, 0.99609375), activationRef(1, false));
    try std.testing.expectEqual(@as(f32, 0), activationRef(-4, false));
    try std.testing.expectEqual(@as(f32, 256), activationRef(200, false));
    var tmp: [2]f32 = undefined;
    var out: [1]f32 = undefined;
    denseRef(&.{1}, &.{ 1, -1 }, &.{ 2, 3 }, &tmp, &out);
    try std.testing.expectEqual(@as(f32, 1.9921875), out[0]);
}

test "mistral5 FAST6 projection splits DSA rows bit exactly" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    var data: [2][1024]u16 = undefined;
    for (&data, 0..) |*row, t| for (row, 0..) |*v, c| {
        v.* = @intCast(t * 1024 + c);
    };
    const x = try api.newData(&data, &.{ 2, 1024 }, .bfloat16);
    defer api.free(x);
    const out = try splitQkv(x);
    defer for (out) |a| api.free(a);
    for (out, [_]usize{ 0, 512, 768 }, [_]usize{ 512, 256, 256 }) |a, start, width| {
        const values = try api.data(u16, a);
        for (&data, 0..) |*row, t| try std.testing.expectEqualSlices(u16, row[start..][0..width], values[t * width ..][0..width]);
    }
}

test "mistral5 splitQkv handles aligned and unaligned contiguous offsets" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const total = 2 * 1024;
    var backing: [total + 4]u16 = undefined;
    for (&backing, 0..) |*v, i| v.* = @intCast((i * 13 + 7) & 0x7fff);
    const flat = try api.newData(&backing, &.{backing.len}, .bfloat16);
    defer api.free(flat);
    for ([_]c_int{ 0, 1, 2, 4 }) |off| {
        const view = try api.slice(flat, &.{off}, &.{off + total}, &.{1});
        defer api.free(view);
        const x = try api.reshape(view, &.{ 2, 1024 });
        defer api.free(x);
        const out = try splitQkv(x);
        defer for (out) |a| api.free(a);
        const off_u: usize = @intCast(off);
        for (out, [_]usize{ 0, 512, 768 }, [_]usize{ 512, 256, 256 }) |a, start, width| {
            const values = try api.data(u16, a);
            for (0..2) |t| {
                const row_start = off_u + t * 1024 + start;
                try std.testing.expectEqualSlices(u16, backing[row_start..][0..width], values[t * width ..][0..width]);
            }
        }
    }
}

test "mistral5 activateScaled D=8 matches scalar kernel on aligned and offset views" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const clamp_scale: f32 = 7.5;
    inline for (.{ 64, 67 }) |n| {
        var backing: [n + 4]f32 = undefined;
        for (&backing, 0..) |*v, i| v.* = (@as(f32, @floatFromInt((i * 37) % 521)) - 260) / 31;
        const f = try api.newData(&backing, &.{backing.len}, .float32);
        defer api.free(f);
        const flat = try api.astype(f, .bfloat16);
        defer api.free(flat);
        for ([_]c_int{ 0, 1, 2, 4 }) |off| {
            const x = try api.slice(flat, &.{off}, &.{off + n}, &.{1});
            defer api.free(x);
            const got = try activateScaled(x, clamp_scale);
            defer api.free(got);
            var cfg: api.KernelConfig = .{ .grid = .{ n, 1, 1 }, .group = .{ @min(n, 256), 1, 1 } };
            try cfg.addOutput(&.{n}, .bfloat16);
            try cfg.addTemplate("ROTATE", .{ .boolean = false });
            try cfg.addTemplate("D", .{ .int = 0 });
            try cfg.addTemplate("CLAMP", .{ .int = @bitCast(clamp_scale) });
            const want = try api.launch1(try kernel(specs[0]), &.{x}, &cfg);
            defer api.free(want);
            try std.testing.expectEqualSlices(u16, try api.data(u16, want), try api.data(u16, got));
        }
    }
}

pub fn expectRotation(plain: A, fused: A) !void {
    try expectRotationOffset(plain, fused, .zero);
}

pub fn expectRotationOffset(plain: A, fused: A, k_offset: KGrainOffset) !void {
    const expected = try @import("../fast8_dense.zig").rotateA16Rows(api.stream(), plain, k_offset);
    defer api.free(expected);
    try std.testing.expectEqualSlices(u16, try api.data(u16, expected), try api.data(u16, fused));
}

test "mistral5 activate H128 matches standalone Fast8 on Nano and Flash" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    inline for (.{ 3, 7 }) |t| {
        inline for (.{ 2048, 3072, 5632, 16896, 17024 }) |d| {
            var data: [t * d]f32 = undefined;
            for (&data, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i * 37 % 521)) - 260) / 31;
            const f = try api.newData(&data, &.{ t, d }, .float32);
            defer api.free(f);
            const x = try api.astype(f, .bfloat16);
            defer api.free(x);
            const plain = try activateScaled(x, 7.5);
            defer api.free(plain);
            const fused = try activateScaledRotated(x, 7.5, true, .zero);
            defer api.free(fused);
            try expectRotation(plain, fused);
        }
    }
}

test "mistral5 activateScaledRotated and activateScaledQuantized KGrainOffset parity across 0, 768, 2048, 6144, 16768" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const alloc = std.testing.allocator;
    const codec_slice = @import("../tp/codec_slice.zig");
    const cases = [_]struct { rows: usize, d: usize, k_lo: u32 }{
        .{ .rows = 3, .d = 256, .k_lo = 0 },
        .{ .rows = 4, .d = 768, .k_lo = 768 }, // Nano GDP wo grain=6
        .{ .rows = 9, .d = 2048, .k_lo = 2048 }, // Nano DSA wo / shared w2 grain=16
        .{ .rows = 9, .d = 1024, .k_lo = 6144 }, // Nano Dense w2 grain=48
        .{ .rows = 9, .d = 256, .k_lo = 16768 }, // crosses extra_signs 16896 LUT boundary!
    };
    for (cases) |c| {
        const k_off = try KGrainOffset.checkedFromElements(c.k_lo);
        const data = try alloc.alloc(f32, c.rows * c.d);
        defer alloc.free(data);
        for (data, 0..) |*v, i| v.* = (@as(f32, @floatFromInt((i * 37 + c.k_lo) % 521)) - 260.0) / 31.0;
        const f = try api.newData(data.ptr, &.{ @intCast(c.rows), @intCast(c.d) }, .float32);
        defer api.free(f);
        const x = try api.astype(f, .bfloat16);
        defer api.free(x);

        const plain = try activateScaled(x, 7.5);
        defer api.free(plain);

        // 1. Fused activateScaledRotated(k_off) matches standalone rotateA16Rows(plain, k_off) bit-for-bit.
        const fused_rot = try activateScaledRotated(x, 7.5, true, k_off);
        defer api.free(fused_rot);
        try expectRotationOffset(plain, fused_rot, k_off);

        // 2. Also matches old sign_fix(plain) -> rotateA16Rows(..., .zero) bit-for-bit!
        const sf_buf = try alloc.alloc(u16, c.d);
        defer alloc.free(sf_buf);
        for (sf_buf, 0..) |*slot, j| {
            slot.* = if (codec_slice.sm64Sign(j) == codec_slice.sm64Sign(@as(usize, c.k_lo) + j)) 0x3F80 else 0xBF80;
        }
        const sf = try api.newData(sf_buf.ptr, &.{ 1, @intCast(c.d) }, .bfloat16);
        defer api.free(sf);
        var o: @import("../tensor_ops.zig").Ops = .{ .s = api.stream() };
        defer o.deinit();
        const plain_fixed = try o.binary(.mul, plain, sf);
        const old_rot = try @import("../fast8_dense.zig").rotateA16Rows(api.stream(), plain_fixed, .zero);
        defer api.free(old_rot);
        try std.testing.expectEqualSlices(u16, try api.data(u16, old_rot), try api.data(u16, fused_rot));

        // 3. For rows > 8, activateScaledQuantized(k_off) matches both quantizeRowsG1(plain, k_off)
        //    and old quantizeRowsG1(sign_fix(plain), .zero) bit-for-bit!
        if (c.rows > 8) {
            const fused_q = try activateScaledQuantized(x, 7.5, k_off);
            defer fused_q.deinit();
            const ref_q = try fast6.quantizeRowsG1(api.stream(), plain, k_off);
            defer ref_q.deinit();
            const old_q = try fast6.quantizeRowsG1(api.stream(), plain_fixed, .zero);
            defer old_q.deinit();
            try std.testing.expectEqualSlices(i8, try api.data(i8, ref_q.xq), try api.data(i8, fused_q.xq));
            try std.testing.expectEqualSlices(f32, try api.data(f32, ref_q.xs), try api.data(f32, fused_q.xs));
            try std.testing.expectEqualSlices(i8, try api.data(i8, old_q.xq), try api.data(i8, fused_q.xq));
            try std.testing.expectEqualSlices(f32, try api.data(f32, old_q.xs), try api.data(f32, fused_q.xs));
        }
    }
}

test "Fast6 producer accepts packed A8 output with H128 width and K_OFFSET" {
    var resolved: custom.Resolved = undefined;
    try std.testing.expect(custom.resolveSpecs(specs, "sushi_m5_relu2", &.{.{ .name = "x", .dtype = .bfloat16 }}, &.{.int8}, &.{
        .{ .name = "ROTATE", .value = .{ .boolean = true } },
        .{ .name = "D", .value = .{ .int = 16896 } },
    }, &resolved));
    for ([_]u32{ 0, 768, 2048, 6144, 16896 }) |k_lo| {
        const k_off = try KGrainOffset.checkedFromElements(k_lo);
        try std.testing.expect(custom.resolveSpecs(specs, "sushi_m5_relu2", &.{.{ .name = "x", .dtype = .bfloat16 }}, &.{.int8}, &.{
            .{ .name = "ROTATE", .value = .{ .boolean = true } },
            .{ .name = "D", .value = .{ .int = 6144 } },
            .{ .name = "K_OFFSET", .value = .{ .int = try k_off.fcInt() } },
        }, &resolved));
        try std.testing.expect(custom.resolveSpecs(specs, "sushi_m5_relu2", &.{.{ .name = "x", .dtype = .bfloat16 }}, &.{.bfloat16}, &.{
            .{ .name = "ROTATE", .value = .{ .boolean = true } },
            .{ .name = "K_OFFSET", .value = .{ .int = try k_off.fcInt() } },
        }, &resolved));
    }
}

test "mistral5 rows kernels match the stock products and give a row the same bits alone" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const k = 320;
    const n = 37;
    const t = rows_max;
    var rng = std.Random.DefaultPrng.init(29);
    const r = rng.random();
    var xs: [t * k]u16 = undefined;
    var wb: [n * k]u16 = undefined;
    var codes: [n * k]u8 = undefined;
    var sc: [n * k / 32]u8 = undefined;
    for (&xs) |*b| b.* = @truncate(@as(u32, @bitCast(@as(f32, @floatFromInt(r.int(i8))) / 32)) >> 16);
    for (&wb) |*b| b.* = @truncate(@as(u32, @bitCast(@as(f32, @floatFromInt(r.int(i8))) / 64)) >> 16);
    for (&codes) |*c| c.* = r.int(u8) & 0xf7;
    for (&sc) |*e| e.* = 118 + r.uintLessThan(u8, 6);
    const x = try api.newData(&xs, &.{ t, k }, .bfloat16);
    defer api.free(x);
    const w = try api.newData(&wb, &.{ n, k }, .bfloat16);
    defer api.free(w);
    const q = try api.newData(&codes, &.{ n, k }, .uint8);
    defer api.free(q);
    const s = try api.newData(&sc, &.{ n, k / 32 }, .uint8);
    defer api.free(s);
    const qt = try core.take(q);
    defer core.release(qt);
    const qw = core.handle(try api.ops_mod.reinterpret(qt, .uint32));
    defer api.free(qw);
    const pairs = [_][2]A{
        .{ try linearRows(x, w), try stockLinear(x, w) },
        .{ try mxfp8Rows(x, q, s), try api.quantizedMatmul(x, qw, s, api.none, true, 32, 8, .mxfp8) },
    };
    defer for (pairs) |p| for (p) |a| api.free(a);
    for (pairs, 0..) |p, which| {
        const got = try api.data(u16, p[0]);
        const want = try api.data(u16, p[1]);
        for (got, want) |g, h| {
            const gf: f32 = @bitCast(@as(u32, g) << 16);
            const hf: f32 = @bitCast(@as(u32, h) << 16);
            try std.testing.expect(@abs(gf - hf) <= 1e-2 * @max(1, @abs(hf)));
        }
        for (0..t) |row| {
            const xr = try api.newData(xs[row * k ..][0..k], &.{ 1, k }, .bfloat16);
            defer api.free(xr);
            const one = if (which == 0) try linearRows(xr, w) else try mxfp8Rows(xr, q, s);
            defer api.free(one);
            try std.testing.expectEqualSlices(u16, got[row * n ..][0..n], try api.data(u16, one));
        }
    }
    // Six weights of uneven heights in one launch keep each weight's own bits, at every row count.
    var ws: [6]A = undefined;
    for (&ws, [_]c_int{ 37, 1, 16, 5, 33, 24 }) |*dst, rows_n| dst.* = try api.slice(w, &.{ 0, 0 }, &.{ rows_n, k }, &.{ 1, 1 });
    defer for (ws) |a| api.free(a);
    for ([_]c_int{ 1, 3, rows_max }) |rows_t| {
        const xt = try api.slice(x, &.{ 0, 0 }, &.{ rows_t, k }, &.{ 1, 1 });
        defer api.free(xt);
        const six = try linearRows6(xt, ws);
        defer for (six) |a| api.free(a);
        for (ws, six) |wi, got| {
            const want = try linearRows(xt, wi);
            defer api.free(want);
            try std.testing.expectEqualSlices(u16, try api.data(u16, want), try api.data(u16, got));
        }
    }
}

test "mistral5 relu2QuantThreads clamps to pipeline grant when rot[5] covers width" {
    try std.testing.expectEqual(@as(c_int, 256), relu2QuantThreads(1024, 4096));
    try std.testing.expectEqual(@as(c_int, 224), relu2QuantThreads(224, 4096));
    try std.testing.expectEqual(@as(c_int, 256), relu2QuantThreads(192, 4096));
    try std.testing.expectEqual(@as(c_int, 512), relu2QuantThreads(1024, 8192));
    try std.testing.expectEqual(@as(c_int, 448), relu2QuantThreads(448, 8192));
    try std.testing.expectEqual(@as(c_int, 512), relu2QuantThreads(384, 8192));
    try std.testing.expectEqual(@as(c_int, 1024), relu2QuantThreads(1024, 12288));
    try std.testing.expectEqual(@as(c_int, 832), relu2QuantThreads(832, 12288));
    try std.testing.expectEqual(@as(c_int, 640), relu2QuantThreads(640, 12288));
    try std.testing.expectEqual(@as(c_int, 1024), relu2QuantThreads(608, 12288));
    try std.testing.expectEqual(@as(c_int, 864), relu2QuantThreads(864, 16896));
    try std.testing.expectEqual(@as(c_int, 1024), relu2QuantThreads(832, 16896));
}
