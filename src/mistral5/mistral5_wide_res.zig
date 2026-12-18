//! Three FP32 residual streams per row. Read mix rounds to BF16 before RMSNorm
//! (matching `wide_residual.py` and `_all_reduce_wide_residual_cutedsl.py`).
const std = @import("std");
const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const Arr = api.Arr;
const mlp = @import("mistral5_mlp.zig");
const kernel = mlp.kernel;

pub const max_dim: c_int = 8192;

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

pub const write_source =
    \\const size_t i = size_t(thread_position_in_grid.x);
    \\const size_t d = size_t(D);
    \\const size_t base = (i / d) * (3 * d) + (i % d);
    \\const float mf = as_type<float>(MAX_FORGET);
    \\float u = float(update[i]);
    \\if (EXTRA) u += float(extra[i]);
    \\for (uint s=0; s<3; ++s) {
    \\  float w = 2.f / (1.f + metal::precise::exp(-wr[s]));
    \\  float r = fma(-mf, 1.f / (1.f + metal::precise::exp(ret[s])), 1.f);
    \\  size_t j = base + size_t(s)*d;
    \\  streams[j] = fma(u,w,streams[j]*r);
    \\}
;

// Bound each thread to 16 packed BF16 pairs, including at the largest width.
// Both readers share the same FP32 stream loads and round each mixed activation to BF16 before RMSNorm.
pub const read_source =
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const size_t row = size_t(threadgroup_position_in_grid.x);
    \\const size_t d = size_t(D);
    \\threadgroup float2 partial[16];
    \\float2 g[3];
    \\for (uint s=0; s<3; ++s) {
    \\  g[s].x = 1.f / (1.f + metal::precise::exp(-logits[s]));
    \\  g[s].y = DUAL ? (1.f / (1.f + metal::precise::exp(-logits2[s]))) : 0.f;
    \\}
    \\bfloat2 mixed[16];
    \\float2 ss = float2(0.f);
    \\#pragma unroll
    \\for (uint j=0; j<16; ++j) {
    \\  uint i = tid + j*(D>4096?512:256);
    \\  if (i >= uint(D)) continue;
    \\  float2 m = float2(0.f);
    \\  for (uint s=0; s<3; ++s) m = fma(g[s],float2(streams[(3*row+s)*d+i]),m);
    \\  bfloat16_t bx = bfloat16_t(m.x);
    \\  bfloat16_t by = DUAL ? bfloat16_t(m.y) : bfloat16_t(0.f);
    \\  mixed[j] = bfloat2(bx,by);
    \\  float2 mf = float2(float(bx), float(by));
    \\  ss = fma(mf,mf,ss);
    \\}
    \\ss = simd_sum(ss);
    \\if (!lane) partial[sg] = ss;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\ss = simd_sum(lane < (D>4096?16:8) ? partial[lane] : float2(0.f));
    \\float2 inv = metal::precise::rsqrt(ss/float(D)+float2(as_type<float>(EPS),as_type<float>(EPS2)));
    \\#pragma unroll
    \\for (uint j=0; j<16; ++j) {
    \\  uint i = tid + j*(D>4096?512:256);
    \\  if (i >= uint(D)) continue;
    \\  float2 y = float2(mixed[j]) * inv;
    \\  out[row*d+i] = bfloat16_t(y.x*float(weight[i]));
    \\  if (DUAL) out[(row+size_t(streams_shape[0]))*d+i] = bfloat16_t(y.y*float(weight2[i]));
    \\}
;

pub const specs = [_]custom.KernelSpec{
    .{ .name = "sushi_mistral5_wide_write", .source = write_source, .inputs = &.{
        .{ .name = "update", .ty = .{ .fixed = .bfloat16 } }, .{ .name = "extra", .ty = .{ .fixed = .bfloat16 } },
        .{ .name = "wr", .ty = .{ .fixed = .float32 } },      .{ .name = "ret", .ty = .{ .fixed = .float32 } },
    }, .outputs = &.{.{ .name = "streams", .ty = .{ .fixed = .float32 } }}, .params = &.{
        .{ .name = "D", .kind = .fc_int },
        .{ .name = "MAX_FORGET", .kind = .fc_int, .default_int = @bitCast(@as(f32, 0.1)) },
        .{ .name = "EXTRA", .kind = .fc_bool },
    } },
    .{ .name = "sushi_mistral5_wide_read", .source = read_source, .inputs = &.{
        .{ .name = "streams", .ty = .{ .fixed = .float32 } },  .{ .name = "logits", .ty = .{ .fixed = .float32 } },
        .{ .name = "weight", .ty = .{ .fixed = .bfloat16 } },  .{ .name = "logits2", .ty = .{ .fixed = .float32 } },
        .{ .name = "weight2", .ty = .{ .fixed = .bfloat16 } },
    }, .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .bfloat16 } }}, .params = &.{ .{ .name = "D", .kind = .fc_int }, .{ .name = "EPS", .kind = .fc_int }, .{ .name = "EPS2", .kind = .fc_int }, .{ .name = "DUAL", .kind = .fc_bool } } },
};

fn shape(x: Arr) ![2]c_int {
    const sh = api.getShape(x);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0 or sh[1] > 3 * max_dim or sh[0] > std.math.maxInt(c_int) / 256 or api.dtype(x) != .float32 or @rem(sh[1], 3) != 0 or api.size(x) > std.math.maxInt(c_int)) return error.TensorShape;
    return .{ sh[0], @divExact(sh[1], 3) };
}

/// Mutates [rows,3*dim] streams with default max_forget = 0.1. Both update tensors are BF16.
pub fn write(streams: Arr, update: Arr, extra: ?Arr, wr: Arr, ret: Arr) !void {
    return writeWithForget(streams, update, extra, wr, ret, 0.1);
}

pub fn writeWithForget(streams: Arr, update: Arr, extra: ?Arr, wr: Arr, ret: Arr, max_forget: f32) !void {
    if (!(max_forget >= 0 and max_forget <= 1) or !std.math.isFinite(max_forget)) return error.TensorShape;
    const rows, const d = try shape(streams);
    const n = rows * d;
    try mlp.check(update, .bfloat16, &.{ rows, d });
    if (extra) |e| try mlp.check(e, .bfloat16, &.{ rows, d });
    try mlp.check(wr, .float32, &.{3});
    try mlp.check(ret, .float32, &.{3});
    var cfg: api.KernelConfig = .{ .grid = .{ n, 1, 1 }, .group = .{ @min(256, n), 1, 1 } };
    try cfg.addOutput(&.{ rows, 3 * d }, .float32);
    try cfg.addTemplate("D", .{ .int = d });
    try cfg.addTemplate("MAX_FORGET", .{ .int = @bitCast(max_forget) });
    try cfg.addTemplate("EXTRA", .{ .boolean = extra != null });
    try api.launchInPlace(try kernel(specs[0]), &.{ update, extra orelse update, wr, ret }, &cfg, &.{streams});
}

pub const Read = struct { logits: Arr, weight: Arr, eps: f32 };

/// Single/final read returns [rows,dim]. Dual returns [2,rows,dim] in mixer,shortcut order.
pub fn read(streams: Arr, first: Read, shortcut: ?Read) !Arr {
    const rows, const d = try shape(streams);
    const second = shortcut orelse first;
    for ([_]Read{ first, second }) |r| {
        try mlp.check(r.logits, .float32, &.{3});
        try mlp.check(r.weight, .bfloat16, &.{d});
        if (!(r.eps > 0)) return error.TensorShape;
    }
    const threads: c_int = if (d > 4096) 512 else 256;
    var cfg: api.KernelConfig = .{ .grid = .{ rows * threads, 1, 1 }, .group = .{ threads, 1, 1 } };
    try cfg.addOutput(if (shortcut != null) &.{ 2, rows, d } else &.{ rows, d }, .bfloat16);
    try cfg.addTemplate("D", .{ .int = d });
    try cfg.addTemplate("EPS", .{ .int = @bitCast(first.eps) });
    try cfg.addTemplate("EPS2", .{ .int = @bitCast(second.eps) });
    try cfg.addTemplate("DUAL", .{ .boolean = shortcut != null });
    return api.launch1(try kernel(specs[1]), &.{ streams, first.logits, first.weight, second.logits, second.weight }, &cfg);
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

test "wide residual CPU oracle supports Flash dim 5632" {
    const alloc = std.testing.allocator;
    const d = 5632;
    const x = try alloc.alloc(f32, 3 * d);
    defer alloc.free(x);
    const u = try alloc.alloc(f32, d);
    defer alloc.free(u);
    const w = try alloc.alloc(f32, d);
    defer alloc.free(w);
    const out = try alloc.alloc(f32, d);
    defer alloc.free(out);
    @memset(x, 1.0);
    @memset(u, 0.5);
    @memset(w, 1.0);
    writeCpuWithForget(x, u, null, .{ 0, 0, 0 }, .{ 0, 0, 0 }, 0.1);
    readCpu(x, .{ 0, 0, 0 }, w, 1e-5, out);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), out[0], 1e-2);
    try std.testing.expectEqual(out[0], out[d - 1]);
}
