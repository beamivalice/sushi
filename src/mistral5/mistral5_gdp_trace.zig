//! Per-token GDP checkpoints for speculative target verification.
const std = @import("std");
const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const mlp = @import("mistral5_mlp.zig");
const gdp = @import("mistral5_gdp.zig");
const Arr = api.Arr;

// The final outer block in both base kernels is the token loop. Save the initial
// registers before it and each completed prefix inside it.
fn traced(comptime base: custom.KernelSpec, comptime name: []const u8, comptime initial: []const u8, comptime store: []const u8) custom.KernelSpec {
    @setEvalBranchQuota(20000);
    const start = std.mem.indexOf(u8, base.source, "for (int t=0;") orelse @compileError("missing GDP token loop");
    const end = std.mem.lastIndexOf(u8, base.source, "\n}") orelse @compileError("missing GDP token loop");
    var spec = base;
    spec.name = base.name ++ "_trace";
    spec.source = base.source[0..start] ++ initial ++ "\n" ++ base.source[start..end] ++ "\n" ++ store ++ base.source[end..];
    spec.outputs = base.outputs ++ &[_]custom.OutputSlot{mlp.output(name, .float32)};
    return spec;
}

// Trace buffers are fresh and both channel strides and thread offsets are float4-aligned.
pub const specs = [_]custom.KernelSpec{
    traced(gdp.specs[0], "hist_seq",
        \\for (uint r=0; r<3; ++r)
        \\  *reinterpret_cast<device float4*>(hist_seq+r*ch+c)=p[r];
    ,
        \\  for (uint r=0; r<3; ++r)
        \\    *reinterpret_cast<device float4*>(hist_seq+(size_t(t + 1)*3+r)*ch+c)=p[r];
    ),
    traced(gdp.specs[1], "state_seq",
        \\*reinterpret_cast<device float4*>(state_seq+i*128+col)=s;
    ,
        \\  *reinterpret_cast<device float4*>(state_seq+(size_t(t + 1)*out_dim+i)*128+col)=s;
    ),
};

const max_rows = @import("mistral5_mtp.zig").max_rows;

fn traceShape(t: c_int, heads: c_int) !struct { state: [4]c_int, hist: [3]c_int } {
    if (t < 1 or t > max_rows) return error.TensorShape;
    const g = gdp.Geometry.init(@intCast(heads));
    return .{ .state = .{ t + 1, heads, gdp.dv, gdp.dk }, .hist = .{ t + 1, 3, @intCast(g.channels) } };
}

fn fresh(shape: []const c_int) !Arr {
    return api.core_mod.handle(try api.core_mod.fresh(.float32, shape));
}

/// Each BF16 projection must have contiguous rows.
/// Derives head count dynamically from `cache.state` (24 for Nano, 40 for Flash).
/// Each successful in-place launch transfers its trace to the caller, even on later errors.
pub fn applySeparateTrace(cache: *gdp.Cache, q: Arr, k: Arr, v: Arr, wo_gate: Arr, decay: Arr, beta: Arr, p: gdp.Params, opts: gdp.Options, out_state_seq: *Arr, out_hist_seq: *Arr) !Arr {
    return apply(cache, false, q, k, v, wo_gate, decay, beta, p, opts, out_state_seq, out_hist_seq);
}

pub fn applyProjectedTrace(cache: *gdp.Cache, qkv: Arr, gates: Arr, p: gdp.Params, opts: gdp.Options, out_state_seq: *Arr, out_hist_seq: *Arr) !Arr {
    const joined = try api.concat(&.{ qkv, gates }, 1);
    defer api.free(joined);
    return applyPackedTrace(cache, joined, p, opts, out_state_seq, out_hist_seq);
}

pub fn applyPackedTrace(cache: *gdp.Cache, packed_in: Arr, p: gdp.Params, opts: gdp.Options, out_state_seq: *Arr, out_hist_seq: *Arr) !Arr {
    return apply(cache, true, packed_in, packed_in, packed_in, packed_in, packed_in, packed_in, p, opts, out_state_seq, out_hist_seq);
}

fn apply(cache: *gdp.Cache, is_packed: bool, q: Arr, k: Arr, v: Arr, wo_gate: Arr, decay: Arr, beta: Arr, p: gdp.Params, opts: gdp.Options, out_state_seq: *Arr, out_hist_seq: *Arr) !Arr {
    std.debug.assert(out_hist_seq.ctx == null and out_state_seq.ctx == null);
    const state_shape = api.getShape(cache.state);
    if (api.dtype(cache.state) != .float32 or state_shape.len != 3 or state_shape[0] <= 0 or state_shape[0] > 128 or state_shape[1] != gdp.dv or state_shape[2] != gdp.dk) return error.TensorShape;
    const n_heads: c_int = state_shape[0];
    const g = gdp.Geometry.init(@intCast(n_heads));
    const ch: c_int = @intCast(g.channels);
    const out_dim: c_int = @intCast(g.output_dim);
    const rows = try mlp.rows(q, @intCast(if (is_packed) g.projected + g.gate_dim else g.q_dim));
    const shape = try traceShape(rows, n_heads);
    if (!(opts.eps > 0)) return error.TensorShape;
    if (!is_packed) {
        try mlp.check(k, .bfloat16, &.{ rows, @intCast(g.k_dim) });
        try mlp.check(v, .bfloat16, &.{ rows, gdp.updates * out_dim });
        try mlp.check(wo_gate, .bfloat16, &.{ rows, out_dim });
        try mlp.check(decay, .bfloat16, &.{ rows, n_heads });
        try mlp.check(beta, .bfloat16, &.{ rows, gdp.updates * n_heads });
    }
    try mlp.check(p.conv, .bfloat16, &.{ ch, 4 });
    try mlp.check(p.a_log, .float32, &.{n_heads});
    try mlp.check(p.dt_bias, .float32, &.{n_heads});
    try mlp.check(p.o_norm, .bfloat16, &.{out_dim});
    try mlp.check(cache.hist, .float32, &.{ 3, ch });
    const state_seq = try fresh(&shape.state);
    errdefer if (out_state_seq.ctx == null) api.free(state_seq);
    const hist_seq = try fresh(&shape.hist);
    errdefer if (out_hist_seq.ctx == null) api.free(hist_seq);
    const z = try fresh(&.{ rows, ch });
    defer api.free(z);
    const y = try fresh(&.{ rows, out_dim });
    defer api.free(y);
    const conv_threads = @divExact(ch, 4);
    const conv_tg: c_int = if (@rem(conv_threads, 128) == 0) 128 else 32;
    var conv: api.KernelConfig = .{ .grid = .{ conv_threads, 1, 1 }, .group = .{ conv_tg, 1, 1 } };
    try conv.addOutput(&.{ 3, ch }, .float32);
    try conv.addOutput(&.{ rows, ch }, .float32);
    try conv.addOutput(&shape.hist, .float32);
    try conv.addTemplate("HEADS", .{ .int = n_heads });
    try conv.addTemplate("COLD", .{ .boolean = cache.cold });
    try conv.addTemplate("PACKED", .{ .boolean = is_packed });
    try api.launchInPlace(try mlp.kernel(specs[0]), &.{ q, k, v, p.conv }, &conv, &.{ cache.hist, z, hist_seq });
    out_hist_seq.* = hist_seq;

    var step: api.KernelConfig = .{ .grid = .{ out_dim * 32, 1, 1 }, .group = .{ 128, 1, 1 } };
    try step.addOutput(&.{ n_heads, gdp.dv, gdp.dk }, .float32);
    try step.addOutput(&.{ rows, out_dim }, .float32);
    try step.addOutput(&shape.state, .float32);
    try step.addTemplate("HEADS", .{ .int = n_heads });
    try step.addTemplate("COLD", .{ .boolean = cache.cold });
    try step.addTemplate("BOUNDED", .{ .boolean = opts.lower_bound != null });
    try step.addTemplate("LOWER", .{ .int = @bitCast(opts.lower_bound orelse @as(f32, 0)) });
    try step.addTemplate("PACKED", .{ .boolean = is_packed });
    try api.launchInPlace(try mlp.kernel(specs[1]), &.{ z, decay, beta, p.a_log, p.dt_bias }, &step, &.{ cache.state, y, state_seq });
    out_state_seq.* = state_seq;

    cache.cold = false;
    const gate_threads = rows * @divExact(out_dim, 2);
    const gate_tg: c_int = if (@rem(gate_threads, 128) == 0) 128 else 32;
    var gate: api.KernelConfig = .{ .grid = .{ gate_threads, 1, 1 }, .group = .{ gate_tg, 1, 1 } };
    try gate.addOutput(&.{ rows, out_dim }, .bfloat16);
    try gate.addTemplate("HEADS", .{ .int = n_heads });
    try gate.addTemplate("BEFORE", .{ .boolean = opts.norm_before_gate });
    try gate.addTemplate("EPS", .{ .int = @bitCast(opts.eps) });
    try gate.addTemplate("PACKED", .{ .boolean = is_packed });
    const result = try api.launch1(try mlp.kernel(gdp.specs[2]), &.{ y, wo_gate, p.o_norm }, &gate);
    return result;
}

pub fn checkTraceShapes() !void {
    for ([_]c_int{ 24, 40 }) |heads| {
        for (1..max_rows + 1) |n| {
            const t: c_int = @intCast(n);
            const shape = try traceShape(t, heads);
            try std.testing.expectEqualSlices(c_int, &.{ t + 1, heads, 64, 128 }, &shape.state);
            try std.testing.expectEqualSlices(c_int, &.{ t + 1, 3, heads * 704 }, &shape.hist);
        }
    }
    try std.testing.expectError(error.TensorShape, traceShape(max_rows + 1, 24));
    try std.testing.expectError(error.TensorShape, traceShape(0, 40));
}

pub fn checkCpuPrefixes() !void {
    const Head = struct {
        state: [gdp.dv][gdp.dk]f32 = @splat(@splat(0.125)),
        hist: [3]f32 = .{ 1, -2, 3 },

        fn append(self: *@This(), id: u32) void {
            const z = gdp.convCpu(&self.hist, @floatFromInt(id), .{ 0.25, -0.5, 0.125, 1 });
            const q: [gdp.dk]f32 = @splat(0.01);
            const k: [3][gdp.dk]f32 = @splat(@splat(0.03));
            const values: [3][gdp.dv]f32 = @splat(@splat(z));
            _ = gdp.stepCpu(&self.state, &q, &k, &values, 0.9, .{ 0.2, 0.5, 0.8 });
        }
    };
    const ids = [_]u32{ 2, 7, 1, 4, 6, 3, 5 };
    var trace: [ids.len + 1]Head = undefined;
    var live: Head = .{};
    trace[0] = live;
    for (ids, trace[1..]) |id, *checkpoint| {
        live.append(id);
        checkpoint.* = live;
    }
    for (trace, 0..) |checkpoint, n| {
        var fresh_head: Head = .{};
        for (ids[0..n]) |id| fresh_head.append(id);
        try std.testing.expectEqualDeep(fresh_head, checkpoint);
    }
}
