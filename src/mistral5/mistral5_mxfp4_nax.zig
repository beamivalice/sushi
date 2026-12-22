//! Block-32 MXFP4 routed prefill. The only activation stored between the
//! projections is sorted INT8 plus one FP32 scale per block.
const std = @import("std");

const api = @import("../tensor/api.zig");
const mlp = @import("mistral5_mlp.zig");
const Arr = api.Arr;

pub const min_nax_rows = 16;
pub fn isAvailable(rows: usize) bool {
    return rows >= min_nax_rows and @import("sushi_device").current().has(.matrix_g17);
}

const msl = @import("msl.zig").mxfp4_nax;
pub const quant_source = msl.quant_source;
pub const sort_source = msl.sort_source;
pub const gemm_header = msl.gemm_header;
pub const gemm_source = msl.gemm_source;
pub const mix_source = msl.mix_source;
pub const specs = msl.specs;

pub fn linearConfig(count: c_int) api.KernelConfig {
    return .{ .grid = .{ count, 1, 1 }, .group = .{ @min(count, 256), 1, 1 } };
}

pub fn addNaxOutputs(cfg: *api.KernelConfig, up: bool, rows: c_int, n: c_int) !void {
    // Fixed signature for both directions. Unused outputs occupy one element each.
    try cfg.addOutput(if (up) &.{ rows, n } else &.{1}, .int8);
    try cfg.addOutput(if (up) &.{ rows, @divExact(n, 32) } else &.{1}, .float32);
    try cfg.addOutput(if (up) &.{1} else &.{ rows, n }, .float32);
}

pub fn sortRoutes(comptime spec: mlp.custom.KernelSpec, ids: Arr, experts: c_int) ![2]Arr {
    const id_shape = api.getShape(ids);
    const count = id_shape[0] * id_shape[1];
    // Each expert can waste at most 63 lanes in its final window.
    const capacity = @min(count, @divTrunc(count + 63, 64) + experts - 1);
    var cfg: api.KernelConfig = .{ .grid = .{ 512, 1, 1 }, .group = .{ 512, 1, 1 } };
    try cfg.addTemplate("EXPERTS", .{ .int = experts });
    try cfg.addOutput(id_shape, .uint32);
    try cfg.addOutput(&.{ capacity, 3 }, .uint32);
    return api.launch2(try mlp.kernel(spec), &.{ids}, &cfg);
}

pub fn quantActI8(comptime spec: mlp.custom.KernelSpec, x: Arr) ![2]Arr {
    const dims = api.getShape(x);
    var cfg = linearConfig(dims[0] * dims[1]);
    try cfg.addOutput(dims, .int8);
    try cfg.addOutput(&.{ dims[0], @divExact(dims[1], 32) }, .float32);
    return api.launch2(try mlp.kernel(spec), &.{x}, &cfg);
}

pub fn mixPairs(comptime spec: mlp.custom.KernelSpec, pairs: Arr, weights: Arr) !Arr {
    const shape = api.getShape(weights);
    const dims = [_]c_int{ shape[0], api.getShape(pairs)[1] };
    var cfg = linearConfig(dims[0] * dims[1]);
    try cfg.addTemplate("TOPK", .{ .int = shape[1] });
    try cfg.addOutput(&dims, .float32);
    return api.launch1(try mlp.kernel(spec), &.{ pairs, weights }, &cfg);
}

fn project(x: Arr, xs: Arr, w: Arr, ws: Arr, routes: [2]Arr, up: bool, limit: f32) ![3]Arr {
    const n = api.getShape(w)[1];
    const rows: c_int = @intCast(api.size(routes[0]));
    const windows = api.getShape(routes[1])[0];
    var cfg: api.KernelConfig = .{ .grid = .{ n * 4, windows, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addTemplate("TOPK", .{ .int = api.getShape(routes[0])[1] });
    try cfg.addTemplate("FUSE_ACT", .{ .boolean = up });
    try cfg.addTemplate("CLAMP", .{ .int = @bitCast(limit) });
    try addNaxOutputs(&cfg, up, rows, n);
    return api.launch3(try mlp.kernel(specs[2]), &.{ x, xs, w, ws, routes[0], routes[1] }, &cfg);
}

/// Returns [tokens, latent] f32 before the BF16 cast and latent RMS norm.
/// IDs are router-produced expert indices in [0,E). Each slot is token*top_k+rank.
pub fn forwardRoutedNax(latent_in: Arr, ids: Arr, weights: Arr, w1: Arr, w1_scale: Arr, w2: Arr, w2_scale: Arr, clamp_scale: f32) !Arr {
    const dims = api.getShape(latent_in);
    if (dims.len != 2 or dims[0] <= 0 or (api.dtype(latent_in) != .float32 and api.dtype(latent_in) != .bfloat16)) return error.TensorShape;
    const t = dims[0];
    const l = dims[1];
    const bank = api.getShape(w1);
    if (bank.len != 3 or bank[0] <= 0 or bank[0] > 512) return error.TensorShape;
    if (!(clamp_scale > 0) or !std.math.isFinite(clamp_scale)) return error.TensorShape;
    const h = bank[1];
    for ([_]c_int{ l, h }) |width| {
        if (width <= 0 or width > std.math.maxInt(c_int) / 4 or @rem(width, 64) != 0) return error.TensorShape;
    }
    const experts = bank[0];
    const id_shape = api.getShape(ids);
    if (id_shape.len != 2 or id_shape[1] <= 0 or id_shape[1] > @min(experts, 16)) return error.TensorShape;
    const topk = id_shape[1];
    if (t > @divTrunc(std.math.maxInt(c_int), l)) return error.TensorShape;
    try mlp.check(ids, .uint32, &.{ t, topk });
    try mlp.check(weights, .float32, &.{ t, topk });
    try mlp.check(w1, .uint8, &.{ experts, h, @divExact(l, 2) });
    try mlp.check(w1_scale, .uint8, &.{ experts, h, @divExact(l, 32) });
    try mlp.check(w2, .uint8, &.{ experts, l, @divExact(h, 2) });
    try mlp.check(w2_scale, .uint8, &.{ experts, l, @divExact(h, 32) });
    if (!@import("sushi_device").current().has(.matrix_g17)) return error.TensorUnsupported;

    const routes = try sortRoutes(specs[1], ids, experts);
    defer for (routes) |a| api.free(a);

    const hidden = blk: {
        const x = try quantActI8(specs[0], latent_in);
        defer for (x) |a| api.free(a);
        break :blk try project(x[0], x[1], w1, w1_scale, routes, true, clamp_scale);
    };
    const pairs = blk: {
        defer for (hidden) |a| api.free(a);
        const result = try project(hidden[0], hidden[1], w2, w2_scale, routes, false, clamp_scale);
        api.free(result[0]);
        api.free(result[1]);
        break :blk result[2];
    };
    defer api.free(pairs);
    return mixPairs(specs[3], pairs, weights);
}

const lut = [_]i8{ 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

pub fn scale(e: u8) f32 {
    return if (e == 0) 0x1p-127 else @bitCast(@as(u32, e) << 23);
}

pub fn decode(code: usize) f32 {
    const values = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    return if (code & 8 != 0) -values[code & 7] else values[code & 7];
}

pub const Block = struct { x: [32]i8, sx: f32 };

pub fn quant(x: *const [32]f32) Block {
    var peak: f32 = 0;
    for (x) |v| peak = @max(peak, @abs(v));
    var b = Block{ .x = @splat(0), .sx = peak / 127 };
    if (b.sx != 0) for (x, &b.x) |v, *q| {
        const y = v / b.sx;
        const f = @floor(y);
        const n: i32 = @intFromFloat(f);
        q.* = @intCast(n + @as(i32, @intFromBool(y - f > 0.5 or (y - f == 0.5 and n & 1 != 0))));
    };
    return b;
}

pub fn dot(x: []const Block, w: []const u8, s: []const u8) f32 {
    var acc: f32 = 0;
    for (x, s, 0..) |*b, e, k| {
        var sum: i32 = 0;
        for (w[k * 16 ..][0..16], 0..) |p, i| {
            sum += @as(i32, b.x[i * 2]) * lut[p & 15] + @as(i32, b.x[i * 2 + 1]) * lut[p >> 4];
        }
        acc = @mulAdd(f32, @floatFromInt(sum), 0.5 * b.sx * scale(e), acc);
    }
    return acc;
}

fn activate(v: f32) f32 {
    return mlp.activationRef(v, true);
}

// Generate one packed row at a time so both paths see the same bank without storing it.
fn projection(random: std.Random, x: []const f32, approx: []const f32, y: []f32, est: []f32, weight: ?f32) void {
    const f32_lut = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };
    var blocks: [7168 / 32]Block = undefined;
    const q = blocks[0 .. x.len / 32];
    for (q, 0..) |*b, i| b.* = quant(approx[i * 32 ..][0..32]);
    var packed_row: [7168 / 2]u8 = undefined;
    var scales: [7168 / 32]u8 = undefined;
    const w = packed_row[0 .. x.len / 2];
    const s = scales[0..q.len];
    for (y, est, 0..) |*ref, *got, row_idx| {
        random.bytes(w);
        random.bytes(s);
        var value: f32 = 0;
        var acc: f32 = 0;
        for (q, s, 0..) |*b, *e_slot, blk| {
            const e: u8 = 118 + (e_slot.* & 3);
            e_slot.* = e;
            const sw = scale(e);
            const x_blk = x[blk * 32 ..][0..32];
            const w_blk = w[blk * 16 ..][0..16];
            var bval: f32 = 0;
            var sum: i32 = 0;
            for (w_blk, 0..) |p, i| {
                const lo = p & 15;
                const hi = p >> 4;
                bval += x_blk[i * 2] * f32_lut[lo] + x_blk[i * 2 + 1] * f32_lut[hi];
                sum += @as(i32, b.x[i * 2]) * lut[lo] + @as(i32, b.x[i * 2 + 1]) * lut[hi];
            }
            value += bval * sw;
            acc = @mulAdd(f32, @floatFromInt(sum), 0.5 * b.sx * sw, acc);
        }
        if (row_idx == 0) std.debug.assert(acc == dot(q, w, s));
        if (weight) |p| {
            ref.* += p * value;
            got.* += p * acc;
        } else {
            ref.* = activate(value);
            got.* = activate(acc);
        }
    }
}

fn compare(comptime l: usize, comptime h: usize) !void {
    var prng = std.Random.DefaultPrng.init(1254);
    const random = prng.random();
    var x: [l]f32 = undefined;
    for (&x) |*v| v.* = mlp.bf(random.float(f32) * 2 - 1);
    var a: [h]f32 = undefined;
    var b: [h]f32 = undefined;
    var y: [l]f32 = @splat(0);
    var est: [l]f32 = @splat(0);
    for (1..11) |i| {
        projection(random, &x, &x, &a, &b, null);
        projection(random, &a, &b, &y, &est, @as(f32, @floatFromInt(i)) * 3.16 / 55);
    }
    var norm: f64 = 0;
    var other: f64 = 0;
    var cross: f64 = 0;
    var peak: f32 = 0;
    var err: f32 = 0;
    for (y, est) |v, z| {
        norm += v * v;
        other += z * z;
        cross += v * z;
        peak = @max(peak, @abs(v));
        err = @max(err, @abs(v - z));
    }
    try std.testing.expect(cross / @sqrt(norm * other) > 0.9995);
    try std.testing.expect(err / peak < 0.03);
}

test "M5 MXFP4 doubled codes across UE8M0, including signed zeros" {
    for (0..256) |e| {
        const sw = scale(@intCast(e));
        const want: f32 = if (e == 255) std.math.inf(f32) else std.math.ldexp(@as(f32, 1), @as(i32, @intCast(e)) - 127);
        try std.testing.expectEqual(want, sw);
        for (0..16) |code| {
            const a = decode(code) * want;
            const b = @as(f32, @floatFromInt(lut[code])) * 0.5 * sw;
            try std.testing.expect(a == b or (std.math.isNan(a) and std.math.isNan(b)));
        }
    }
}

test "M5 MXFP4 exact integer block, packing, zero and nearest even" {
    var x: [32]f32 = @splat(0);
    try std.testing.expectEqual(0, quant(&x).sx);
    x[0] = 127;
    x[1] = -2.5;
    const q = quant(&x);
    try std.testing.expectEqual(-2, q.x[1]);
    try std.testing.expectEqual(75.5, dot(&.{q}, &@as([16]u8, @splat(0xf1)), &.{127}));
    @memset(&x, -127);
    const wide: [32]u8 = @splat(0x22);
    try std.testing.expectEqual(125.0 / 256.0 - 32 * 127 * 16, dot(&.{ q, quant(&x) }, &wide, &.{ 119, 131 }));
    try std.testing.expectEqual(32 * 127 * 12, dot(&.{quant(&x)}, &@as([16]u8, @splat(0xff)), &.{128}));
}

test "M5 MXFP4 two projections with ten weighted routes at Nano and Flash widths" {
    try compare(768, 4096);
    try compare(1536, 7168);
}
