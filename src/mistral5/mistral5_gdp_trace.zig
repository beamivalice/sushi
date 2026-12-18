//! Speculative GDP keeps one final state and replays only a rejected round’s kept prefix.
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlp = @import("mistral5_mlp.zig");
const gdp = @import("mistral5_gdp.zig");
const expectError = @import("../test_expect.zig").expectError;
const Arr = api.Arr;
const msl = @import("msl.zig").gdp_trace;
pub const specs = msl.specs;
const wave = 8;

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

/// Batched speculative GDP verify for multiple distinct caches that share the same row width `rows`.
/// Processes up to `wave = 8` slots per kernel launch, collapsing conv_trace, step_trace, gate, and
/// packed-gate copy dispatches across slots while preserving exact per-slot `Replay` semantics.
pub fn applyPackedTraceBatch(caches: []const *gdp.Cache, packed_in: Arr, rows: c_int, p: gdp.Params, opts: gdp.Options, holds: []Replay, out_hist_seqs: []Arr) !Arr {
    return applyBatch(caches, true, rows, packed_in, packed_in, packed_in, packed_in, packed_in, packed_in, p, opts, holds, out_hist_seqs);
}

pub fn applySeparateTraceBatch(caches: []const *gdp.Cache, rows: c_int, q: Arr, k: Arr, v: Arr, wo_gate: Arr, decay: Arr, beta: Arr, p: gdp.Params, opts: gdp.Options, holds: []Replay, out_hist_seqs: []Arr) !Arr {
    return applyBatch(caches, false, rows, q, k, v, wo_gate, decay, beta, p, opts, holds, out_hist_seqs);
}

fn batchMeta(base_row: usize, cold_mask: u32, rows: c_int) [3]u32 {
    return .{ @intCast(base_row), cold_mask, @intCast(rows) };
}

fn applyBatch(
    caches: []const *gdp.Cache,
    is_packed: bool,
    rows: c_int,
    q: Arr,
    k: Arr,
    v: Arr,
    wo_gate: Arr,
    decay: Arr,
    beta: Arr,
    p: gdp.Params,
    opts: gdp.Options,
    holds: []Replay,
    out_hist_seqs: []Arr,
) !Arr {
    if (caches.len == 0 or caches.len != holds.len or caches.len != out_hist_seqs.len) return error.TensorShape;
    for (holds, out_hist_seqs) |h, hs| std.debug.assert(hs.ctx == null and h.post.ctx == null);
    const state_shape = api.getShape(caches[0].state);
    if (api.dtype(caches[0].state) != .float32 or state_shape.len != 3 or state_shape[0] <= 0 or state_shape[0] > 128 or state_shape[1] != gdp.dv or state_shape[2] != gdp.dk) return error.TensorShape;
    const n_heads: c_int = state_shape[0];
    const g = gdp.Geometry.init(@intCast(n_heads));
    const ch: c_int = @intCast(g.channels);
    const out_dim: c_int = @intCast(g.output_dim);
    const total_rows = try mlp.rows(q, @intCast(if (is_packed) g.projected + g.gate_dim else g.q_dim));
    const slot_shape = try traceShape(rows, n_heads);
    if (total_rows != @as(c_int, @intCast(caches.len)) * rows or !(opts.eps > 0)) return error.TensorShape;
    if (!is_packed) {
        try mlp.check(k, .bfloat16, &.{ total_rows, @intCast(g.k_dim) });
        try mlp.check(v, .bfloat16, &.{ total_rows, gdp.updates * out_dim });
        try mlp.check(wo_gate, .bfloat16, &.{ total_rows, out_dim });
        try mlp.check(decay, .bfloat16, &.{ total_rows, n_heads });
        try mlp.check(beta, .bfloat16, &.{ total_rows, gdp.updates * n_heads });
    }
    try mlp.check(p.conv, .bfloat16, &.{ ch, 4 });
    try mlp.check(p.a_log, .float32, &.{n_heads});
    try mlp.check(p.dt_bias, .float32, &.{n_heads});
    try mlp.check(p.o_norm, .bfloat16, &.{out_dim});
    for (caches) |cache| {
        try mlp.check(cache.state, .float32, &.{ n_heads, gdp.dv, gdp.dk });
        try mlp.check(cache.hist, .float32, &.{ 3, ch });
    }

    var assigned: usize = 0;
    errdefer for (holds[0..assigned], out_hist_seqs[0..assigned]) |*h, *hs| {
        h.deinit();
        api.free(hs.*);
        hs.* = api.none;
    };

    const z_all = try fresh(&.{ total_rows, ch });
    defer api.free(z_all);
    const y_all = try fresh(&.{ total_rows, out_dim });
    defer api.free(y_all);

    var base: usize = 0;
    while (base < caches.len) : (base += wave) {
        const slots = caches[base..][0..@min(wave, caches.len - base)];
        const count: c_int = @intCast(slots.len);
        const wave_rows: c_int = count * rows;
        const hist_all = try fresh(&.{ count * (rows + 1), 3, ch });
        defer api.free(hist_all);
        const gates_all = if (is_packed)
            api.core_mod.handle(try api.core_mod.fresh(.bfloat16, &.{ wave_rows, 4 * n_heads }))
        else
            api.core_mod.handle(try api.core_mod.fresh(.bfloat16, &.{1}));
        defer api.free(gates_all);

        var posts: [wave]Arr = @splat(api.none);
        var posts_owned: usize = 0;
        errdefer for (posts[0..posts_owned]) |post| api.free(post);
        for (0..slots.len) |s| {
            posts[s] = try fresh(&slot_shape.state);
            posts_owned = s + 1;
        }
        for (slots.len..wave) |s| posts[s] = posts[slots.len - 1];

        var conv: api.KernelConfig = .{ .grid = .{ @divExact(ch, 4), count, 1 }, .group = .{ 32, 1, 1 } };
        var step: api.KernelConfig = .{ .grid = .{ out_dim * 32, count, 1 }, .group = .{ 256, 1, 1 } };
        var conv_ins: [5 + wave]Arr = undefined;
        conv_ins[0] = q;
        conv_ins[1] = k;
        conv_ins[2] = v;
        conv_ins[3] = p.conv;
        var step_ins: [6 + wave]Arr = undefined;
        step_ins[0] = z_all;
        step_ins[1] = if (is_packed) gates_all else decay;
        step_ins[2] = if (is_packed) gates_all else beta;
        step_ins[3] = p.a_log;
        step_ins[4] = p.dt_bias;
        var step_outs: [wave + 1]Arr = undefined;
        var mask: u32 = 0;
        for (0..wave) |s| {
            const slot = slots[@min(s, slots.len - 1)];
            if (s < slots.len and slot.cold) mask |= @as(u32, 1) << @intCast(s);
            conv_ins[5 + s] = slot.hist;
            step_ins[6 + s] = slot.state;
            step_outs[s] = posts[s];
            try step.addOutput(&slot_shape.state, .float32);
        }
        step_outs[wave] = y_all;
        const meta_vals = batchMeta(base * @as(usize, @intCast(rows)), mask, rows);
        const meta = try api.newData(&meta_vals, &.{3}, .uint32);
        defer api.free(meta);
        conv_ins[4] = meta;
        step_ins[5] = meta;

        try conv.addOutput(&.{ total_rows, ch }, .float32);
        try conv.addOutput(&.{ count * (rows + 1), 3, ch }, .float32);
        try conv.addOutput(if (is_packed) &.{ wave_rows, 4 * n_heads } else &.{1}, .bfloat16);
        try conv.addTemplate("HEADS", .{ .int = n_heads });
        try conv.addTemplate("PACKED", .{ .boolean = is_packed });
        try api.launchInPlace(try mlp.kernel(specs[2]), &conv_ins, &conv, &.{ z_all, hist_all, gates_all });

        try step.addOutput(&.{ total_rows, out_dim }, .float32);
        try step.addTemplate("HEADS", .{ .int = n_heads });
        try step.addTemplate("BOUNDED", .{ .boolean = opts.lower_bound != null });
        try step.addTemplate("LOWER", .{ .int = @bitCast(opts.lower_bound orelse @as(f32, 0)) });
        try step.addTemplate("PACKED", .{ .boolean = is_packed });
        try api.launchInPlace(try mlp.kernel(specs[3]), &step_ins, &step, &step_outs);

        const base_row: c_int = @intCast(base * @as(usize, @intCast(rows)));
        for (0..slots.len) |s| {
            const si: c_int = @intCast(s);
            const z_start = base_row + si * rows;
            var saved: Replay = .{ .is_packed = is_packed, .lower_bound = opts.lower_bound };
            errdefer saved.deinit();
            saved.post = posts[s];
            posts[s] = api.none;
            if (is_packed) {
                saved.decay = try api.slice(gates_all, &.{ si * rows, 0 }, &.{ (si + 1) * rows, 4 * n_heads }, &.{ 1, 1 });
            } else {
                saved.decay = try api.slice(decay, &.{ z_start, 0 }, &.{ z_start + rows, n_heads }, &.{ 1, 1 });
                saved.beta = try api.slice(beta, &.{ z_start, 0 }, &.{ z_start + rows, gdp.updates * n_heads }, &.{ 1, 1 });
            }
            saved.alog = try api.retain(p.a_log);
            saved.bias = try api.retain(p.dt_bias);
            const hs_start = si * (rows + 1);
            out_hist_seqs[base + s] = try api.slice(hist_all, &.{ hs_start, 0, 0 }, &.{ hs_start + rows + 1, 3, ch }, &.{ 1, 1, 1 });
            holds[base + s] = saved;
            assigned = base + s + 1;
        }
        posts_owned = 0;
    }
    // Earlier slices would force a full copy on each subsequent in-place wave.
    for (holds, 0..) |*saved, i| {
        const start = @as(c_int, @intCast(i)) * rows;
        saved.z = try api.slice(z_all, &.{ start, 0 }, &.{ start + rows, ch }, &.{ 1, 1 });
    }
    return gdp.applyGate(y_all, wo_gate, p.o_norm, total_rows, n_heads, is_packed, opts);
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
    try std.testing.expectEqual(@as(usize, 4), specs.len);
    const conv_b = specs[2];
    const step_b = specs[3];
    try std.testing.expectEqualStrings("sushi_mistral5_gdp_conv_trace_batch", conv_b.name);
    try std.testing.expectEqualStrings("sushi_mistral5_gdp_step_trace_batch", step_b.name);
    try std.testing.expectEqual(@as(usize, 5 + wave), conv_b.inputs.len);
    try std.testing.expectEqual(@as(usize, 3), conv_b.outputs.len);
    try std.testing.expectEqual(@as(usize, 6 + wave), step_b.inputs.len);
    try std.testing.expectEqual(@as(usize, wave + 1), step_b.outputs.len);
    try std.testing.expectEqualSlices(u32, &.{ 0, 0b1010, 4 }, &batchMeta(0, 0b1010, 4));
    try std.testing.expectEqualSlices(u32, &.{ 32, 0b0001, 4 }, &batchMeta(32, 0b0001, 4));
    for ([_]c_int{ 24, 40 }) |heads| {
        const g = gdp.Geometry.init(@intCast(heads));
        try std.testing.expect(convConfig(@intCast(g.channels)).grid[0] >= heads);
        try std.testing.expectEqual(@as(c_int, 256), stepConfig(@intCast(g.output_dim)).group[0]);
    }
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
