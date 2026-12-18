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

pub const activation_source =
    \\const uint i = thread_position_in_grid.x;
    \\const float sc = as_type<float>(CLAMP);
    \\const float c = sc * precise::tanh(float(x[i]) / sc);
    \\out[i] = bfloat16_t(c < 0.0f ? 0.0f : c*c);
;
pub const specs: []const custom.KernelSpec = &.{
    .{
        .name = "sushi_m5_relu2",
        .source = activation_source,
        .inputs = &.{input("x", .bfloat16)},
        .outputs = &.{output("out", .bfloat16)},
        .params = &.{.{ .name = "CLAMP", .kind = .fc_int, .default_int = @bitCast(@as(f32, 16.0)) }},
    },
    .{
        .name = "sushi_m5_split_qkv",
        .inputs = &.{input("x", .bfloat16)},
        .outputs = &.{ output("q", .bfloat16), output("k", .bfloat16), output("v", .bfloat16) },
        .params = &.{.{ .name = "Q4", .kind = .fc_int }},
        .source =
        \\const uint c = thread_position_in_grid.x;
        \\const size_t t = thread_position_in_grid.y;
        \\const ushort4 value = reinterpret_cast<const device ushort4*>(x)[t*(Q4+128)+c];
        \\if (c < uint(Q4)) reinterpret_cast<device ushort4*>(q)[t*Q4+c] = value;
        \\else if (c < uint(Q4)+64) reinterpret_cast<device ushort4*>(k)[t*64+c-Q4] = value;
        \\else reinterpret_cast<device ushort4*>(v)[t*64+c-Q4-64] = value;
        ,
    },
};

pub fn splitQkv(x: A) ![3]A {
    const shape = api.getShape(x);
    if (shape.len != 2 or shape[1] <= 512 or @rem(shape[1], 256) != 0) return error.TensorShape;
    const t = try rows(x, shape[1]);
    const q = shape[1] - 512;
    const width = @divExact(shape[1], 4);
    var cfg: api.KernelConfig = .{ .grid = .{ width, t, 1 }, .group = .{ 64, 1, 1 } };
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
    if (api.dtype(x) != .bfloat16 or api.size(x) == 0 or api.size(x) > std.math.maxInt(c_int) or !(clamp_scale > 0) or !std.math.isFinite(clamp_scale)) return error.TensorShape;
    const n: c_int = @intCast(api.size(x));
    var cfg: api.KernelConfig = .{ .grid = .{ n, 1, 1 }, .group = .{ @min(n, 256), 1, 1 } };
    try cfg.addOutput(api.getShape(x), .bfloat16);
    try cfg.addTemplate("CLAMP", .{ .int = @bitCast(clamp_scale) });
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
