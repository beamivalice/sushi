//! Speculative GDP keeps one final state and replays only a rejected round’s kept prefix.
const std = @import("std");
const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const mlp = @import("mistral5_mlp.zig");
const gdp = @import("mistral5_gdp.zig");
const expectError = @import("../test_expect.zig").expectError;
const Arr = api.Arr;

// Keep the convolution's rolling registers, omitting its final live-history store.
fn convTrace() custom.KernelSpec {
    @setEvalBranchQuota(20000);
    var spec = gdp.specs[0];
    const start = std.mem.indexOf(u8, spec.source, "for (int t=0;") orelse @compileError("missing GDP token loop");
    const end = std.mem.lastIndexOf(u8, spec.source, "\n}") orelse @compileError("missing GDP token loop");
    spec.name = spec.name ++ "_trace";
    spec.source = spec.source[0..start] ++
        \\for (uint r=0; r<3; ++r)
        \\  *reinterpret_cast<device float4*>(hist_seq+r*ch+c)=p[r];
    ++ "\n" ++ spec.source[start..end] ++ "\n" ++
        \\  for (uint r=0; r<3; ++r)
        \\    *reinterpret_cast<device float4*>(hist_seq+(size_t(t + 1)*3+r)*ch+c)=p[r];
        \\}
    ;
    spec.outputs = spec.outputs ++ &[_]custom.OutputSlot{mlp.output("hist_seq", .float32)};
    return spec;
}

pub const specs = [_]custom.KernelSpec{
    convTrace(),
    .{
        .name = "sushi_mistral5_gdp_step_trace",
        .inputs = gdp.specs[1].inputs,
        .outputs = gdp.specs[1].outputs ++ &[_]custom.OutputSlot{mlp.output("post", .float32)},
        .params = gdp.specs[1].params,
        .source = step_source,
    },
};

// Replay binds a shorter z view against the original gate rows. Both paths keep
// eight value rows per group and stage four tokens of Q/K in exactly 8 KiB.
const step_source =
    \\const uint tid = thread_position_in_threadgroup.x, lane = tid % 32;
    \\const uint i = thread_position_in_grid.x / 32, head = i / 64;
    \\const uint T = uint(z_shape[0]), heads = uint(HEADS);
    \\const bool replay = T < uint(decay_shape[0]);
    \\const uint ch = heads*704, q_dim = heads*128;
    \\threadgroup float4 tile[4][4][32];
    \\device float4* live = reinterpret_cast<device float4*>(state);
    \\float4 s = COLD ? float4(0.f) : live[i*32+lane];
    \\const float rate = -metal::precise::exp(alog[head]);
    \\for (uint t0=0; t0<T; t0+=4) {
    \\  const uint tb = min(4u,T-t0);
    \\  for (uint slot=tid; slot<tb*128; slot+=256) {
    \\    const uint dt = slot/128, plane = (slot/32)%4;
    \\    if (plane || !replay) {
    \\      const uint col = plane ? q_dim+(head*3+plane-1)*128 : head*128;
    \\      tile[dt][plane][lane] = *reinterpret_cast<const device float4*>(z+(t0+dt)*ch+col+lane*4);
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint dt=0; dt<tb; ++dt) {
    \\    const uint t = t0+dt;
    \\    const uint d = (PACKED ? t*4 : t)*heads+head;
    \\    const uint b = (PACKED ? t*4+1 : t*3)*heads+head*3;
    \\    float x = float(decay[d])+bias[head];
    \\    float g = rate*(x>20.f ? x : metal::precise::log(1.f+metal::precise::exp(x)));
    \\    if (BOUNDED) g = max(g,as_type<float>(LOWER));
    \\    s *= metal::precise::exp(g);
    \\    #pragma clang loop unroll(full)
    \\    for (uint h=0; h<3; ++h) {
    \\      float4 key = tile[dt][h+1][lane];
    \\      float v = z[t*ch+4*q_dim+(head*3+h)*64+i%64];
    \\      float gain = 1.f/(1.f+metal::precise::exp(-float(beta[b+h])));
    \\      float delta = (v-simd_sum(dot(s,key)))*gain;
    \\      s = fma(key,float4(delta),s);
    \\    }
    \\    if (!replay) {
    \\      float y = simd_sum(dot(s,tile[dt][0][lane]));
    \\      if (!lane) result[t*heads*64+i] = y;
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\if (replay) live[i*32+lane] = s;
    \\else reinterpret_cast<device float4*>(post)[i*32+lane] = s;
;

const max_rows = @import("mistral5_mtp.zig").max_rows;

fn traceShape(t: c_int, heads: c_int) !struct { state: [3]c_int, hist: [3]c_int } {
    if (t < 1 or t > max_rows) return error.TensorShape;
    const g = gdp.Geometry.init(@intCast(heads));
    return .{ .state = .{ heads, gdp.dv, gdp.dk }, .hist = .{ t + 1, 3, @intCast(g.channels) } };
}

fn fresh(shape: []const c_int) !Arr {
    return api.core_mod.handle(try api.core_mod.fresh(.float32, shape));
}

/// Each BF16 projection must have contiguous rows.
/// Derives head count dynamically from `cache.state` (24 for Nano, 40 for Flash).
/// The caller owns the history trace even if a subsequent step fails.
pub fn applySeparateTrace(cache: *gdp.Cache, q: Arr, k: Arr, v: Arr, wo_gate: Arr, decay: Arr, beta: Arr, p: gdp.Params, opts: gdp.Options, hold: *Replay, out_hist_seq: *Arr) !Arr {
    return apply(cache, false, q, k, v, wo_gate, decay, beta, p, opts, hold, out_hist_seq);
}

pub fn applyProjectedTrace(cache: *gdp.Cache, qkv: Arr, gates: Arr, p: gdp.Params, opts: gdp.Options, hold: *Replay, out_hist_seq: *Arr) !Arr {
    const joined = try api.concat(&.{ qkv, gates }, 1);
    defer api.free(joined);
    return applyPackedTrace(cache, joined, p, opts, hold, out_hist_seq);
}

pub fn applyPackedTrace(cache: *gdp.Cache, packed_in: Arr, p: gdp.Params, opts: gdp.Options, hold: *Replay, out_hist_seq: *Arr) !Arr {
    return apply(cache, true, packed_in, packed_in, packed_in, packed_in, packed_in, packed_in, p, opts, hold, out_hist_seq);
}

fn convConfig(ch: c_int) api.KernelConfig {
    // One SIMD group normalizes a full 128-channel Q/K vector.
    return .{ .grid = .{ @divExact(ch, 4), 1, 1 }, .group = .{ 32, 1, 1 } };
}

fn stepConfig(out_dim: c_int) api.KernelConfig {
    return .{ .grid = .{ out_dim * 32, 1, 1 }, .group = .{ 256, 1, 1 } };
}

fn apply(cache: *gdp.Cache, is_packed: bool, q: Arr, k: Arr, v: Arr, wo_gate: Arr, decay: Arr, beta: Arr, p: gdp.Params, opts: gdp.Options, hold: *Replay, out_hist_seq: *Arr) !Arr {
    std.debug.assert(out_hist_seq.ctx == null and hold.post.ctx == null);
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
    var saved: Replay = .{ .is_packed = is_packed, .lower_bound = opts.lower_bound };
    errdefer saved.deinit();
    saved.post = try fresh(&shape.state);
    const hist_seq = try fresh(&shape.hist);
    errdefer if (out_hist_seq.ctx == null) api.free(hist_seq);
    saved.z = try fresh(&.{ rows, ch });
    const y = try fresh(&.{ rows, out_dim });
    defer api.free(y);
    var conv = convConfig(ch);
    try conv.addOutput(&.{ 3, ch }, .float32);
    try conv.addOutput(&.{ rows, ch }, .float32);
    try conv.addOutput(&shape.hist, .float32);
    try conv.addTemplate("HEADS", .{ .int = n_heads });
    try conv.addTemplate("COLD", .{ .boolean = cache.cold });
    try conv.addTemplate("PACKED", .{ .boolean = is_packed });
    try api.launchInPlace(try mlp.kernel(specs[0]), &.{ q, k, v, p.conv }, &conv, &.{ cache.hist, saved.z, hist_seq });
    out_hist_seq.* = hist_seq;

    if (is_packed) {
        const gates = try api.slice(q, &.{ 0, 768 * n_heads }, &.{ rows, 772 * n_heads }, &.{ 1, 1 });
        defer api.free(gates);
        saved.decay = try api.copyOwned(gates);
    } else {
        saved.decay = try api.retain(decay);
        saved.beta = try api.retain(beta);
    }
    saved.alog = try api.retain(p.a_log);
    saved.bias = try api.retain(p.dt_bias);
    try saved.run(cache, saved.z, y);
    const result = try gdp.applyGate(y, wo_gate, p.o_norm, rows, n_heads, is_packed, opts);
    hold.* = saved;
    return result;
}

pub const Replay = struct {
    post: Arr = api.none,
    z: Arr = api.none,
    decay: Arr = api.none,
    beta: Arr = api.none,
    alog: Arr = api.none,
    bias: Arr = api.none,
    is_packed: bool = false,
    lower_bound: ?f32 = null,

    pub fn deinit(self: *Replay) void {
        for ([_]Arr{ self.post, self.z, self.decay, self.beta, self.alog, self.bias }) |a| api.free(a);
        self.* = .{};
    }

    fn run(self: *const Replay, cache: *gdp.Cache, z: Arr, y: Arr) !void {
        const heads = api.getShape(cache.state)[0];
        var step = stepConfig(heads * gdp.dv);
        try step.addOutput(api.getShape(cache.state), .float32);
        try step.addOutput(api.getShape(y), .float32);
        try step.addOutput(api.getShape(self.post), .float32);
        try step.addTemplate("HEADS", .{ .int = heads });
        try step.addTemplate("COLD", .{ .boolean = cache.cold });
        try step.addTemplate("BOUNDED", .{ .boolean = self.lower_bound != null });
        try step.addTemplate("LOWER", .{ .int = @bitCast(self.lower_bound orelse @as(f32, 0)) });
        try step.addTemplate("PACKED", .{ .boolean = self.is_packed });
        const beta = if (self.is_packed) self.decay else self.beta;
        try api.launchInPlace(try mlp.kernel(specs[1]), &.{ z, self.decay, beta, self.alog, self.bias }, &step, &.{ cache.state, y, self.post });
    }

    pub fn commit(self: *Replay, cache: *gdp.Cache, kept: usize, total: usize) !void {
        if (self.post.ctx == null or api.getShape(self.z)[0] != total or kept == 0 or kept > total) return error.TensorShape;
        if (kept == total) {
            std.mem.swap(Arr, &cache.state, &self.post);
        } else {
            const prefix = try api.slice(self.z, &.{ 0, 0 }, &.{ @intCast(kept), api.getShape(self.z)[1] }, &.{ 1, 1 });
            defer api.free(prefix);
            // The replay branch never writes the result slot.
            const unused = try fresh(&.{1});
            defer api.free(unused);
            try self.run(cache, prefix, unused);
        }
        cache.cold = false;
    }
};

pub fn checkTraceShapes() !void {
    for ([_]c_int{ 24, 40 }) |heads| {
        const conv = convConfig(heads * 704);
        const step = stepConfig(heads * gdp.dv);
        try std.testing.expectEqual(32, conv.group[0]);
        try std.testing.expectEqual(256, step.group[0]);
        try std.testing.expectEqual(heads * 704, conv.grid[0] * 4);
        try std.testing.expectEqual(heads * gdp.dv * 32, step.grid[0]);
        for (1..max_rows + 1) |n| {
            const t: c_int = @intCast(n);
            const shape = try traceShape(t, heads);
            try std.testing.expectEqualSlices(c_int, &.{ heads, 64, 128 }, &shape.state);
            try std.testing.expectEqualSlices(c_int, &.{ t + 1, 3, heads * 704 }, &shape.hist);
        }
    }
    try expectError(error.TensorShape, traceShape(max_rows + 1, 24));
    try expectError(error.TensorShape, traceShape(0, 40));
}

pub fn checkCpuPrefixes() !void {
    const Head = struct {
        state: [gdp.dv][gdp.dk]f32 = @splat(@splat(0.125)),
        hist: [3]f32 = .{ 1, -2, 3 },

        fn project(self: *@This(), id: u32) f32 {
            return gdp.convCpu(&self.hist, @floatFromInt(id), .{ 0.25, -0.5, 0.125, 1 });
        }

        fn step(self: *@This(), z: f32) void {
            const q: [gdp.dk]f32 = @splat(0.01);
            const k: [3][gdp.dk]f32 = @splat(@splat(0.03));
            const values: [3][gdp.dv]f32 = @splat(@splat(z));
            _ = gdp.stepCpu(&self.state, &q, &k, &values, 0.9, .{ 0.2, 0.5, 0.8 });
        }
    };
    const ids = [_]u32{ 2, 7, 1, 4, 6, 3, 5, 8 };
    var z: [ids.len]f32 = undefined;
    var hist: [ids.len + 1][3]f32 = undefined;
    const live: Head = .{};
    var post = live;
    hist[0] = live.hist;
    for (ids, &z, hist[1..]) |id, *saved, *checkpoint| {
        saved.* = post.project(id);
        post.step(saved.*);
        checkpoint.* = post.hist;
    }
    var reference = live;
    for (0..ids.len + 1) |kept| {
        var committed = live;
        if (kept == ids.len) {
            committed.state = post.state;
        } else {
            for (z[0..kept]) |saved| committed.step(saved);
        }
        committed.hist = hist[kept];
        try std.testing.expectEqualDeep(reference, committed);
        if (kept < ids.len) reference.step(reference.project(ids[kept]));
    }
}
