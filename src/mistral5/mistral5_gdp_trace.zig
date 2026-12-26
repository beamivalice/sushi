//! Speculative GDP keeps one final state and replays only a rejected round’s kept prefix.
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlp = @import("mistral5_mlp.zig");
const gdp = @import("mistral5_gdp.zig");
const expectError = @import("../test_expect.zig").expectError;
const Arr = api.Arr;

const msl = @import("msl.zig").gdp_trace;
const types = @import("mistral5_types.zig");
const wave = gdp.wave;
pub const specs = msl.specs;

pub const max_rows: usize = 16;
pub const fused_max_rows: c_int = @intCast(max_rows);
pub const legacy_fused_max_rows: c_int = 8;
pub const tile8_min_rows: c_int = 5;
pub const tile8_env: [:0]const u8 = "SUSHI_M5_GDP_TRACE_TILE8";

comptime {
    std.debug.assert(max_rows >= types.verify_max);
    std.debug.assert(max_rows >= types.mtp_max_rows);
}

var tile8_cache: std.atomic.Value(u8) = .init(0); // 0 = unset, 1 = off, 2 = on

pub fn parseTile8Env(raw: ?[]const u8) bool {
    const v = raw orelse return true;
    const s = std.mem.trim(u8, v, " \t\r\n");
    if (s.len == 0) return true;
    return !std.mem.eql(u8, s, "0") and !std.ascii.eqlIgnoreCase(s, "false") and !std.ascii.eqlIgnoreCase(s, "off");
}

/// 8-token register-resident Trace-GDP tile for rows 5..=16 (default ON; set
/// `SUSHI_M5_GDP_TRACE_TILE8=0` / `off` / `false` to opt out for A/B testing).
pub fn tile8Enabled() bool {
    const cached = tile8_cache.load(.acquire);
    if (cached != 0) return cached == 2;
    const raw = std.c.getenv(tile8_env);
    const on = parseTile8Env(if (raw) |v| std.mem.span(v) else null);
    tile8_cache.store(if (on) 2 else 1, .release);
    return on;
}

pub fn setTile8ForTest(enabled: ?bool) u8 {
    const next: u8 = if (enabled) |on| (if (on) 2 else 1) else 0;
    return tile8_cache.swap(next, .acq_rel);
}

pub fn restoreTile8ForTest(prev: u8) void {
    tile8_cache.store(prev, .release);
}

pub const TracePath = enum {
    split,
    fused_tile4,
    fused_tile8,
};

pub fn selectTracePath(is_packed: bool, rows: c_int, tile8_on: bool) TracePath {
    if (!is_packed or rows < 1 or rows > fused_max_rows) return .split;
    if (tile8_on and rows >= tile8_min_rows) return .fused_tile8;
    if (rows <= legacy_fused_max_rows) return .fused_tile4;
    return .split;
}

fn traceShape(t: c_int, heads: c_int) !struct { state: [3]c_int, hist: [3]c_int } {
    if (t < 1 or t > fused_max_rows) return error.TensorShape;
    const g = gdp.Geometry.init(@intCast(heads));
    return .{ .state = .{ heads, gdp.dv, gdp.dk }, .hist = .{ t, 3, @intCast(g.channels) } };
}

/// Each BF16 projection must have contiguous rows.
/// Derives head count dynamically from `cache.state` (24 for Nano, 40 for Flash).
/// The caller owns the history trace even if a subsequent step fails.
pub fn applySeparateTrace(cache: *gdp.Cache, q: Arr, k: Arr, v: Arr, wo_gate: Arr, decay: Arr, beta: Arr, p: gdp.Params, opts: gdp.Options, hold: *Replay, out_hist_seq: *Arr) !Arr {
    return apply(cache, false, q, k, v, wo_gate, decay, beta, p, opts, hold, out_hist_seq);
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
    const dims = try gdp.validate(caches[0], is_packed, q, k, v, wo_gate, decay, beta, p, opts);
    const total_rows = dims.rows;
    const n_heads = dims.n_heads;
    const ch = dims.ch;
    const out_dim = dims.out_dim;
    const slot_shape = try traceShape(rows, n_heads);
    if (total_rows != @as(c_int, @intCast(caches.len)) * rows) return error.TensorShape;
    try gdp.checkCaches(caches[1..], dims);

    var assigned: usize = 0;
    errdefer for (holds[0..assigned], out_hist_seqs[0..assigned]) |*h, *hs| {
        h.deinit();
        api.free(hs.*);
        hs.* = api.none;
    };

    const z_all = try gdp.fresh(&.{ total_rows, ch });
    defer api.free(z_all);
    const y_all = try gdp.fresh(&.{ total_rows, out_dim });
    defer api.free(y_all);

    var base: usize = 0;
    while (base < caches.len) : (base += wave) {
        const slots = caches[base..][0..@min(wave, caches.len - base)];
        const count: c_int = @intCast(slots.len);
        const wave_rows: c_int = count * rows;
        const hist_all = try gdp.fresh(&.{ count * rows, 3, ch });
        defer api.free(hist_all);
        const gates_all = if (is_packed)
            api.core_mod.handle(try api.core_mod.fresh(.bfloat16, &.{ wave_rows, 4 * n_heads }))
        else
            api.core_mod.handle(try api.core_mod.fresh(.bfloat16, &.{1}));
        defer api.free(gates_all);

        var posts: [wave]Arr = @splat(api.none);
        var posts_owned: usize = 0;
        errdefer for (posts[0..posts_owned]) |post| api.free(post);
        var post_hists: [wave]Arr = @splat(api.none);
        var post_hists_owned: usize = 0;
        errdefer for (post_hists[0..post_hists_owned]) |ph| api.free(ph);
        for (0..slots.len) |s| {
            posts[s] = try gdp.fresh(&slot_shape.state);
            posts_owned = s + 1;
            post_hists[s] = try gdp.fresh(&.{ 3, ch });
            post_hists_owned = s + 1;
        }
        for (slots.len..wave) |s| {
            posts[s] = posts[slots.len - 1];
            post_hists[s] = post_hists[slots.len - 1];
        }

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
        try conv.addOutput(&.{ count * rows, 3, ch }, .float32);
        try conv.addOutput(if (is_packed) &.{ wave_rows, 4 * n_heads } else &.{1}, .bfloat16);
        var conv_outs: [3 + wave]Arr = undefined;
        conv_outs[0] = z_all;
        conv_outs[1] = hist_all;
        conv_outs[2] = gates_all;
        for (0..wave) |s| {
            conv_outs[3 + s] = post_hists[s];
            try conv.addOutput(&.{ 3, ch }, .float32);
        }
        try gdp.addConvTemplates(&conv, n_heads, null, is_packed);
        try api.launchInPlace(try mlp.kernel(specs[2]), &conv_ins, &conv, &conv_outs);

        try step.addOutput(&.{ total_rows, out_dim }, .float32);
        try gdp.addStepTemplates(&step, n_heads, null, opts.lower_bound, is_packed);
        try api.launchInPlace(try mlp.kernel(specs[3]), &step_ins, &step, &step_outs);

        const base_row: c_int = @intCast(base * @as(usize, @intCast(rows)));
        for (0..slots.len) |s| {
            const si: c_int = @intCast(s);
            const z_start = base_row + si * rows;
            var saved: Replay = .{ .is_packed = is_packed, .lower_bound = opts.lower_bound };
            errdefer saved.deinit();
            saved.post = posts[s];
            posts[s] = api.none;
            saved.post_hist = post_hists[s];
            post_hists[s] = api.none;
            if (is_packed) {
                saved.decay = try api.slice(gates_all, &.{ si * rows, 0 }, &.{ (si + 1) * rows, 4 * n_heads }, &.{ 1, 1 });
            } else {
                saved.decay = try api.slice(decay, &.{ z_start, 0 }, &.{ z_start + rows, n_heads }, &.{ 1, 1 });
                saved.beta = try api.slice(beta, &.{ z_start, 0 }, &.{ z_start + rows, gdp.updates * n_heads }, &.{ 1, 1 });
            }
            saved.alog = try api.retain(p.a_log);
            saved.bias = try api.retain(p.dt_bias);
            const hs_start = si * rows;
            out_hist_seqs[base + s] = try api.slice(hist_all, &.{ hs_start, 0, 0 }, &.{ hs_start + rows, 3, ch }, &.{ 1, 1, 1 });
            holds[base + s] = saved;
            assigned = base + s + 1;
        }
        posts_owned = 0;
        post_hists_owned = 0;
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
    const dims = try gdp.validate(cache, is_packed, q, k, v, wo_gate, decay, beta, p, opts);
    const rows = dims.rows;
    const n_heads = dims.n_heads;
    const ch = dims.ch;
    const out_dim = dims.out_dim;
    const shape = try traceShape(rows, n_heads);
    var saved: Replay = .{ .is_packed = is_packed, .lower_bound = opts.lower_bound };
    errdefer saved.deinit();
    saved.post = try gdp.fresh(&shape.state);
    saved.post_hist = try gdp.fresh(&.{ 3, ch });
    const hist_seq = try gdp.fresh(&shape.hist);
    errdefer if (out_hist_seq.ctx == null) api.free(hist_seq);
    saved.z = try gdp.fresh(&.{ rows, ch });
    const path = selectTracePath(is_packed, rows, tile8Enabled());
    if (path != .split) {
        const out = api.core_mod.handle(try api.core_mod.fresh(.bfloat16, &.{ rows, out_dim }));
        errdefer api.free(out);
        saved.decay = api.core_mod.handle(try api.core_mod.fresh(.bfloat16, &.{ rows, 4 * n_heads }));
        saved.alog = try api.retain(p.a_log);
        saved.bias = try api.retain(p.dt_bias);
        var cfg: api.KernelConfig = .{ .grid = .{ n_heads * 1024, 1, 1 }, .group = .{ 1024, 1, 1 } };
        try cfg.addOutput(&.{ rows, out_dim }, .bfloat16);
        try cfg.addOutput(&shape.state, .float32);
        try cfg.addOutput(&shape.hist, .float32);
        try cfg.addOutput(&.{ 3, ch }, .float32);
        try cfg.addOutput(&.{ rows, ch }, .float32);
        try cfg.addOutput(&.{ rows, 4 * n_heads }, .bfloat16);
        try gdp.addStepTemplates(&cfg, n_heads, cache.cold, opts.lower_bound, null);
        try cfg.addTemplate("BEFORE", .{ .boolean = opts.norm_before_gate });
        try cfg.addTemplate("EPS", .{ .int = @bitCast(opts.eps) });
        try cfg.addTemplate("TILE8", .{ .boolean = path == .fused_tile8 });
        const kf = try mlp.kernel(specs[4]);
        const inputs = [_]Arr{ q, p.conv, cache.hist, cache.state, p.a_log, p.dt_bias, p.o_norm };
        const threads = gdp.stepThreads(try api.maxThreads(kf, &inputs, &cfg));
        cfg.grid = .{ n_heads * threads, 1, 1 };
        cfg.group = .{ threads, 1, 1 };
        try api.launchInPlace(kf, &inputs, &cfg, &.{ out, saved.post, hist_seq, saved.post_hist, saved.z, saved.decay });
        out_hist_seq.* = hist_seq;
        hold.* = saved;
        return out;
    }
    const y = try gdp.fresh(&.{ rows, out_dim });
    defer api.free(y);
    var conv = convConfig(ch);
    try conv.addOutput(&.{ 3, ch }, .float32);
    try conv.addOutput(&.{ rows, ch }, .float32);
    try conv.addOutput(&shape.hist, .float32);
    try conv.addOutput(&.{ 3, ch }, .float32);
    try gdp.addConvTemplates(&conv, n_heads, cache.cold, is_packed);
    try api.launchInPlace(try mlp.kernel(specs[0]), &.{ q, k, v, p.conv }, &conv, &.{ cache.hist, saved.z, hist_seq, saved.post_hist });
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
    try runReplay(&saved, cache, saved.z, y);
    const result = try gdp.applyGate(y, wo_gate, p.o_norm, rows, n_heads, is_packed, opts);
    hold.* = saved;
    return result;
}

pub const Replay = types.GdpReplay;

fn runReplay(self: *const Replay, cache: *gdp.Cache, z: Arr, y: Arr) !void {
    const heads = api.getShape(cache.state)[0];
    var step = stepConfig(heads * gdp.dv);
    try step.addOutput(api.getShape(cache.state), .float32);
    try step.addOutput(api.getShape(y), .float32);
    try step.addOutput(api.getShape(self.post), .float32);
    try gdp.addStepTemplates(&step, heads, cache.cold, self.lower_bound, self.is_packed);
    const beta = if (self.is_packed) self.decay else self.beta;
    try api.launchInPlace(try mlp.kernel(specs[1]), &.{ z, self.decay, beta, self.alog, self.bias }, &step, &.{ cache.state, y, self.post });
}

pub fn commitReplay(self: *Replay, cache: *gdp.Cache, kept: usize, total: usize) !void {
    if (self.post.ctx == null or api.getShape(self.z)[0] != total or kept == 0 or kept > total) return error.TensorShape;
    if (kept == total) {
        std.mem.swap(Arr, &cache.state, &self.post);
        if (self.post_hist.ctx != null) std.mem.swap(Arr, &cache.hist, &self.post_hist);
    } else {
        const prefix = try api.slice(self.z, &.{ 0, 0 }, &.{ @intCast(kept), api.getShape(self.z)[1] }, &.{ 1, 1 });
        defer api.free(prefix);
        // The replay branch never writes the result slot.
        const unused = try gdp.fresh(&.{1});
        defer api.free(unused);
        try runReplay(self, cache, prefix, unused);
    }
    cache.cold = false;
}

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
            try std.testing.expectEqualSlices(c_int, &.{ t, 3, heads * 704 }, &shape.hist);
        }
    }
    try expectError(error.TensorShape, traceShape(max_rows + 1, 24));
    try expectError(error.TensorShape, traceShape(0, 40));
    try std.testing.expectEqual(@as(usize, 5), specs.len);
    try std.testing.expectEqualStrings("sushi_m5_gdp_step_trace_fused", specs[4].name);
    try std.testing.expectEqual(@as(usize, 7), specs[4].inputs.len);
    try std.testing.expectEqual(@as(usize, 6), specs[4].outputs.len);
    try std.testing.expectEqual(@as(usize, 7), specs[4].params.len);
    try std.testing.expectEqualStrings("TILE8", specs[4].params[6].name);
    try std.testing.expect(specs[4].params[6].kind == .ct_bool);
    const conv_b = specs[2];
    const step_b = specs[3];
    try std.testing.expectEqualStrings("sushi_mistral5_gdp_conv_trace_batch", conv_b.name);
    try std.testing.expectEqualStrings("sushi_mistral5_gdp_step_trace_batch", step_b.name);
    try std.testing.expectEqual(@as(usize, 4), specs[0].outputs.len);
    try std.testing.expectEqual(@as(usize, 5 + wave), conv_b.inputs.len);
    try std.testing.expectEqual(@as(usize, 3 + wave), conv_b.outputs.len);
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
    const ids = [_]u32{ 2, 7, 1, 4, 6, 3, 5, 8, 9, 3, 11, 2, 14, 5, 1, 16 };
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

test "GDP trace dispatch gate, env parsing, TILE8 spec contract, and threadgroup memory budget" {
    try std.testing.expectEqual(@as(usize, 16), max_rows);
    try std.testing.expectEqual(@as(c_int, 16), fused_max_rows);
    try std.testing.expectEqual(@as(c_int, 8), legacy_fused_max_rows);
    try std.testing.expectEqual(@as(c_int, 5), tile8_min_rows);

    // Env toggle defaults ON; 0 / off / false opt out cleanly.
    try std.testing.expect(parseTile8Env(null));
    try std.testing.expect(parseTile8Env(""));
    try std.testing.expect(parseTile8Env("1"));
    try std.testing.expect(parseTile8Env("true"));
    try std.testing.expect(parseTile8Env("on"));
    try std.testing.expect(!parseTile8Env("0"));
    try std.testing.expect(!parseTile8Env(" 0 "));
    try std.testing.expect(!parseTile8Env("off"));
    try std.testing.expect(!parseTile8Env("OFF"));
    try std.testing.expect(!parseTile8Env("false"));
    try std.testing.expect(!parseTile8Env("FALSE"));

    const prev_tile8 = setTile8ForTest(false);
    defer restoreTile8ForTest(prev_tile8);
    try std.testing.expect(!tile8Enabled());
    _ = setTile8ForTest(true);
    try std.testing.expect(tile8Enabled());

    // Unpacked trace always uses the split conv_trace + step_trace + gate path.
    for ([_]c_int{ 0, 1, 2, 4, 5, 8, 9, 12, 16, 17 }) |rows| {
        try std.testing.expectEqual(TracePath.split, selectTracePath(false, rows, false));
        try std.testing.expectEqual(TracePath.split, selectTracePath(false, rows, true));
    }

    // Out-of-range rows never route to a fused path.
    for ([_]c_int{ 0, -1, 17, 32 }) |rows| {
        try std.testing.expectEqual(TracePath.split, selectTracePath(true, rows, false));
        try std.testing.expectEqual(TracePath.split, selectTracePath(true, rows, true));
    }

    // rows 1..4 always keep the 12.1 KiB 4-token single-pass kernel for higher GPU occupancy.
    for ([_]c_int{ 1, 2, 3, 4 }) |rows| {
        try std.testing.expectEqual(TracePath.fused_tile4, selectTracePath(true, rows, false));
        try std.testing.expectEqual(TracePath.fused_tile4, selectTracePath(true, rows, true));
    }

    // rows 5..8: flag OFF keeps legacy 4-token tile; flag ON uses 8-token register-resident tile.
    for ([_]c_int{ 5, 6, 7, 8 }) |rows| {
        try std.testing.expectEqual(TracePath.fused_tile4, selectTracePath(true, rows, false));
        try std.testing.expectEqual(TracePath.fused_tile8, selectTracePath(true, rows, true));
    }

    // rows 9..16: flag OFF falls back cleanly to split trace; flag ON uses 8-token register-resident tile.
    for ([_]c_int{ 9, 10, 12, 15, 16 }) |rows| {
        try std.testing.expectEqual(TracePath.split, selectTracePath(true, rows, false));
        try std.testing.expectEqual(TracePath.fused_tile8, selectTracePath(true, rows, true));
    }

    const spec = specs[4];
    try std.testing.expectEqualStrings("sushi_m5_gdp_step_trace_fused", spec.name);
    try std.testing.expectEqual(@as(usize, 7), spec.params.len);
    try std.testing.expectEqualStrings("TILE8", spec.params[6].name);
    try std.testing.expect(spec.params[6].kind == .ct_bool);
    try std.testing.expect(std.mem.indexOf(u8, spec.source, "if constexpr (!TILE8)") != null);
    try std.testing.expect(std.mem.indexOf(u8, spec.source, "threadgroup float4 vec[8][176];") != null);
    try std.testing.expect(std.mem.indexOf(u8, spec.source, "float4 s0_reg = float4(0.f), s1_reg = float4(0.f);") != null);

    // Threadgroup memory budget on Apple Silicon (32 KiB max):
    // TILE8=false: vec[4][176]*16 + values[4][32]*8 + dec_beta[4]*16 = 12,352 B.
    // TILE8=true : vec[8][176]*16 + values[8][32]*8 + dec_beta[8]*16 = 24,704 B <= 32,768 B.
    const tile4_tg_bytes: usize = 4 * 176 * @sizeOf([4]f32) + 4 * 32 * @sizeOf([2]f32) + 4 * @sizeOf([4]f32);
    const tile8_tg_bytes: usize = 8 * 176 * @sizeOf([4]f32) + 8 * 32 * @sizeOf([2]f32) + 8 * @sizeOf([4]f32);
    try std.testing.expectEqual(@as(usize, 12_352), tile4_tg_bytes);
    try std.testing.expectEqual(@as(usize, 24_704), tile8_tg_bytes);
    try std.testing.expect(tile8_tg_bytes <= 32 * 1024);
}

fn verifyTraceAgainstSerial(
    comptime nh: u32,
    row_counts: []const c_int,
    opts: gdp.Options,
    tile8_on: bool,
    check_separate: bool,
) !void {
    const alloc = std.testing.allocator;
    const g = comptime gdp.Geometry.init(nh);
    const width: usize = g.projected + g.gate_dim;
    const state_elems: usize = @as(usize, nh) * gdp.dv * gdp.dk;
    const hist_elems: usize = 3 * @as(usize, g.channels);

    const prev_tile8 = setTile8ForTest(tile8_on);
    defer restoreTile8ForTest(prev_tile8);

    const conv_buf = try alloc.alloc(u16, @as(usize, g.channels) * 4);
    defer alloc.free(conv_buf);
    for (conv_buf, 0..) |*v, j| v.* = @intCast(0x3d00 + (j * 37) % 480 + (j % 7 % 2) * 32768);
    const conv = try api.newData(conv_buf.ptr, &.{ @intCast(g.channels), 4 }, .bfloat16);
    defer api.free(conv);
    const norm = try api.newData(conv_buf.ptr, &.{@intCast(g.output_dim)}, .bfloat16);
    defer api.free(norm);

    const a_log_buf = try alloc.alloc(f32, nh);
    defer alloc.free(a_log_buf);
    const dt_bias_buf = try alloc.alloc(f32, nh);
    defer alloc.free(dt_bias_buf);
    for (0..nh) |h| {
        a_log_buf[h] = -0.35 + 0.02 * @as(f32, @floatFromInt(h % 11));
        dt_bias_buf[h] = -0.6 + 0.15 * @as(f32, @floatFromInt(h % 9));
    }
    const a_log = try api.newData(a_log_buf.ptr, &.{@intCast(nh)}, .float32);
    defer api.free(a_log);
    const dt_bias = try api.newData(dt_bias_buf.ptr, &.{@intCast(nh)}, .float32);
    defer api.free(dt_bias);
    const p: gdp.Params = .{ .conv = conv, .a_log = a_log, .dt_bias = dt_bias, .o_norm = norm };

    const in_buf = try alloc.alloc(u16, 2 * max_rows * width);
    defer alloc.free(in_buf);
    for (in_buf, 0..) |*v, j| v.* = @intCast(0x3c80 + (j * 53 + 19) % 512 + (j % 5 % 2) * 32768);

    const ref_out = try alloc.alloc(u16, max_rows * g.output_dim);
    defer alloc.free(ref_out);
    const ref_states = try alloc.alloc(f32, (max_rows + 1) * state_elems);
    defer alloc.free(ref_states);
    const ref_hists = try alloc.alloc(f32, (max_rows + 1) * hist_elems);
    defer alloc.free(ref_hists);
    const pre_state = try alloc.alloc(f32, state_elems);
    defer alloc.free(pre_state);
    const pre_hist = try alloc.alloc(f32, hist_elems);
    defer alloc.free(pre_hist);

    for (row_counts) |rows| {
        const rows_u: usize = @intCast(rows);
        var serial = gdp.Cache{ .cold = true };
        var trace_cache = gdp.Cache{ .cold = true };
        defer serial.deinit();
        defer trace_cache.deinit();
        serial.state = try gdp.fresh(&.{ @intCast(nh), gdp.dv, gdp.dk });
        serial.hist = try gdp.fresh(&.{ 3, @intCast(g.channels) });
        trace_cache.state = try gdp.fresh(&.{ @intCast(nh), gdp.dv, gdp.dk });
        trace_cache.hist = try gdp.fresh(&.{ 3, @intCast(g.channels) });

        // Pass 0: cold cache; Pass 1: warm cache carried forward from Pass 0.
        for (0..2) |pass| {
            const init_cold = pass == 0;
            const off = pass * max_rows * width;
            const x = try api.newData(in_buf[off..].ptr, &.{ rows, @intCast(width) }, .bfloat16);
            defer api.free(x);

            if (init_cold) {
                @memset(pre_state, 0);
                @memset(pre_hist, 0);
            } else {
                @memcpy(pre_state, try api.data(f32, serial.state));
                @memcpy(pre_hist, try api.data(f32, serial.hist));
            }
            @memcpy(ref_states[0..state_elems], pre_state);
            @memcpy(ref_hists[0..hist_elems], pre_hist);

            // Reference serial step-by-step path (rows = 1 per step).
            for (0..rows_u) |t| {
                const row_x = try api.newData(in_buf[off + t * width ..].ptr, &.{ 1, @intCast(width) }, .bfloat16);
                defer api.free(row_x);
                const step_y = try gdp.applyPacked(&serial, row_x, p, opts);
                defer api.free(step_y);
                @memcpy(ref_out[t * g.output_dim ..][0..g.output_dim], try api.data(u16, step_y));
                @memcpy(ref_states[(t + 1) * state_elems ..][0..state_elems], try api.data(f32, serial.state));
                @memcpy(ref_hists[(t + 1) * hist_elems ..][0..hist_elems], try api.data(f32, serial.hist));
            }

            // Candidate trace path (packed, or separate when check_separate=true).
            var hold: Replay = .{};
            defer hold.deinit();
            var hist_seq = api.none;
            defer api.free(hist_seq);
            const got = if (!check_separate)
                try applyPackedTrace(&trace_cache, x, p, opts, &hold, &hist_seq)
            else blk: {
                var parts: [6]Arr = @splat(api.none);
                defer for (parts) |a| if (a.ctx != null) api.free(a);
                var col: c_int = 0;
                for (&parts, [_]c_int{ @intCast(g.q_dim), @intCast(g.k_dim), @intCast(3 * g.output_dim), @intCast(g.output_dim), @intCast(nh), @intCast(3 * nh) }) |*a, w| {
                    const view = try api.slice(x, &.{ 0, col }, &.{ rows, col + w }, &.{ 1, 1 });
                    defer api.free(view);
                    a.* = try api.contiguous(view);
                    col += w;
                }
                break :blk try applySeparateTrace(&trace_cache, parts[0], parts[1], parts[2], parts[3], parts[4], parts[5], p, opts, &hold, &hist_seq);
            };
            defer api.free(got);

            // 1. Live cache must stay untouched (exact kept == 0 / abortVerify parity).
            try std.testing.expectEqual(init_cold, trace_cache.cold);
            if (!init_cold) {
                try std.testing.expectEqualSlices(f32, pre_state, try api.data(f32, trace_cache.state));
                try std.testing.expectEqualSlices(f32, pre_hist, try api.data(f32, trace_cache.hist));
            }

            // 2. Bit-exact output, hist_seq[0..rows-1], post_hist, and post snapshot.
            try std.testing.expectEqualSlices(u16, ref_out[0 .. rows_u * g.output_dim], try api.data(u16, got));
            try std.testing.expectEqualSlices(f32, ref_hists[0 .. rows_u * hist_elems], try api.data(f32, hist_seq));
            try std.testing.expectEqualSlices(f32, ref_hists[rows_u * hist_elems ..][0..hist_elems], try api.data(f32, hold.post_hist));
            try std.testing.expectEqualSlices(f32, ref_states[rows_u * state_elems ..][0..state_elems], try api.data(f32, hold.post));

            // 3. Bit-exact Replay rollback at every prefix length kept = 1..rows-1 (leaves hold intact).
            for (1..rows_u) |kept| {
                var rb = gdp.Cache{ .cold = init_cold };
                defer rb.deinit();
                rb.state = try api.newData(pre_state.ptr, &.{ @intCast(nh), gdp.dv, gdp.dk }, .float32);
                rb.hist = try api.newData(pre_hist.ptr, &.{ 3, @intCast(g.channels) }, .float32);
                try commitReplay(&hold, &rb, kept, rows_u);
                try std.testing.expect(!rb.cold);
                try std.testing.expectEqualSlices(f32, ref_states[kept * state_elems ..][0..state_elems], try api.data(f32, rb.state));
                // History rollback reads hist_seq[kept].
                const hs_row = try api.slice(hist_seq, &.{ @intCast(kept), 0, 0 }, &.{ @intCast(kept + 1), 3, @intCast(g.channels) }, &.{ 1, 1, 1 });
                defer api.free(hs_row);
                try std.testing.expectEqualSlices(f32, ref_hists[kept * hist_elems ..][0..hist_elems], try api.data(f32, hs_row));
            }

            // 4. Bit-exact full accept (kept == rows) swaps post & post_hist into trace_cache for pass 1.
            try commitReplay(&hold, &trace_cache, rows_u, rows_u);
            try std.testing.expect(!trace_cache.cold);
            try std.testing.expectEqualSlices(f32, ref_states[rows_u * state_elems ..][0..state_elems], try api.data(f32, trace_cache.state));
            try std.testing.expectEqualSlices(f32, ref_hists[rows_u * hist_elems ..][0..hist_elems], try api.data(f32, trace_cache.hist));
        }
    }
}

test "mistral5 gdp trace 8-token tile matches serial step-by-step across rows 2..16 and all rollback prefixes" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const all_rows = [_]c_int{ 2, 3, 4, 5, 6, 7, 8, 9, 12, 16 };
    // Exhaustive options matrix on compact 2-head geometry across all rows 2..16 and prefixes 0..rows.
    try verifyTraceAgainstSerial(2, &all_rows, .{ .norm_before_gate = false, .lower_bound = null }, true, false);
    try verifyTraceAgainstSerial(2, &all_rows, .{ .norm_before_gate = true, .lower_bound = -20.0 }, true, false);
    // Production Nano (24h) and Flash (40h) head counts across all rows 2..16 and prefixes 0..rows.
    try verifyTraceAgainstSerial(24, &all_rows, .{ .norm_before_gate = false, .lower_bound = null }, true, false);
    try verifyTraceAgainstSerial(40, &all_rows, .{ .norm_before_gate = true, .lower_bound = -20.0 }, true, false);
}

test "mistral5 gdp trace flag-off fallback, separate trace, and batched trace support rows 9..16 bit-exact" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    // Flag OFF: rows 2..8 use legacy 4-token tile, rows 9..16 fall back cleanly to split trace.
    try verifyTraceAgainstSerial(2, &.{ 2, 4, 5, 8, 9, 12, 16 }, .{ .lower_bound = -20.0 }, false, false);
    // Separate (unpacked) trace works across rows 9..16 regardless of flag.
    try verifyTraceAgainstSerial(2, &.{ 9, 16 }, .{ .norm_before_gate = true, .lower_bound = -20.0 }, true, true);

    // Batched trace supports rows = 16 (block-16 verify across mixed cold/warm slots).
    const g = comptime gdp.Geometry.init(2);
    const width: usize = g.projected + g.gate_dim;
    const rows: c_int = 16;
    const rows_u: usize = @intCast(rows);
    const n_slots: usize = 2;
    var data: [n_slots * rows_u * width]u16 = undefined;
    for (&data, 0..) |*v, j| v.* = @intCast(0x3d00 + (j * 41) % 480 + (j % 5 % 2) * 32768);
    const x_all = try api.newData(&data, &.{ @intCast(n_slots * rows_u), @intCast(width) }, .bfloat16);
    defer api.free(x_all);
    const conv = try api.newData(&data, &.{ @intCast(g.channels), 4 }, .bfloat16);
    defer api.free(conv);
    const norm = try api.newData(&data, &.{@intCast(g.output_dim)}, .bfloat16);
    defer api.free(norm);
    const zero = try api.zeros(&.{@intCast(g.heads)}, .float32);
    defer api.free(zero);
    const p: gdp.Params = .{ .conv = conv, .a_log = zero, .dt_bias = zero, .o_norm = norm };
    const opts: gdp.Options = .{ .lower_bound = -0.5 };

    const ones: [g.heads * gdp.dv * gdp.dk]f32 = @splat(0.25);
    const ones_h: [3 * g.channels]f32 = @splat(-0.5);
    var batch: [n_slots]gdp.Cache = @splat(.{});
    defer for (&batch) |*slot| slot.deinit();
    var caches: [n_slots]*gdp.Cache = undefined;
    for (&batch, &caches, 0..) |*slot, *ptr, s| {
        ptr.* = slot;
        slot.state = try api.newData(&ones, &.{ @intCast(g.heads), gdp.dv, gdp.dk }, .float32);
        slot.hist = try api.newData(&ones_h, &.{ 3, @intCast(g.channels) }, .float32);
        slot.cold = s == 0;
    }
    var holds: [n_slots]Replay = @splat(.{});
    defer for (&holds) |*h| h.deinit();
    var histories: [n_slots]Arr = @splat(api.none);
    defer for (histories) |h| api.free(h);

    const out_batch = try applyPackedTraceBatch(&caches, x_all, rows, p, opts, &holds, &histories);
    defer api.free(out_batch);

    const prev_tile8 = setTile8ForTest(true);
    defer restoreTile8ForTest(prev_tile8);
    const batch_u16 = try api.data(u16, out_batch);
    for (0..n_slots) |s| {
        var ref_cache = gdp.Cache{ .cold = batch[s].cold };
        defer ref_cache.deinit();
        ref_cache.state = try api.copyOwned(batch[s].state);
        ref_cache.hist = try api.copyOwned(batch[s].hist);
        const x_slot = try api.newData(data[s * rows_u * width ..].ptr, &.{ rows, @intCast(width) }, .bfloat16);
        defer api.free(x_slot);
        var ref_hold: Replay = .{};
        defer ref_hold.deinit();
        var ref_hist = api.none;
        defer api.free(ref_hist);
        const ref_out = try applyPackedTrace(&ref_cache, x_slot, p, opts, &ref_hold, &ref_hist);
        defer api.free(ref_out);
        try std.testing.expectEqualSlices(u16, try api.data(u16, ref_out), batch_u16[s * rows_u * g.output_dim ..][0 .. rows_u * g.output_dim]);
        try std.testing.expectEqualSlices(f32, try api.data(f32, ref_hist), try api.data(f32, histories[s]));
        try std.testing.expectEqualSlices(f32, try api.data(f32, ref_hold.post_hist), try api.data(f32, holds[s].post_hist));
        try std.testing.expectEqualSlices(f32, try api.data(f32, ref_hold.post), try api.data(f32, holds[s].post));
    }
}

test "mistral5 gdp step1 and trace fused clamp to pipeline maxThreads without refusal" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const prev_tile8 = setTile8ForTest(true);
    defer restoreTile8ForTest(prev_tile8);
    const kp = api.kernel_mod.testPtrs();
    defer {
        kp.grant_cap.* = std.math.maxInt(usize);
        kp.grant_cap_name.* = "";
    }

    const g = comptime gdp.Geometry.init(2);
    const width: usize = g.projected + g.gate_dim;
    var data: [5 * width]u16 = undefined;
    for (&data, 0..) |*v, j| v.* = @intCast(0x3c80 + (j * 53 + 17) % 512 + (j % 5 % 2) * 32768);
    const conv = try api.newData(&data, &.{ @intCast(g.channels), 4 }, .bfloat16);
    defer api.free(conv);
    const norm = try api.newData(&data, &.{@intCast(g.output_dim)}, .bfloat16);
    defer api.free(norm);
    const a_log_vals = [_]f32{ -0.25, 0.125 };
    const dt_bias_vals = [_]f32{ 0.5, -0.75 };
    const a_log = try api.newData(&a_log_vals, &.{@intCast(g.heads)}, .float32);
    defer api.free(a_log);
    const dt_bias = try api.newData(&dt_bias_vals, &.{@intCast(g.heads)}, .float32);
    defer api.free(dt_bias);
    const p: gdp.Params = .{ .conv = conv, .a_log = a_log, .dt_bias = dt_bias, .o_norm = norm };
    const opts: gdp.Options = .{ .lower_bound = -20.0 };

    const init_s: [g.heads * gdp.dv * gdp.dk]f32 = @splat(0.125);
    const init_h: [3 * g.channels]f32 = @splat(-0.25);

    const x1 = try api.newData(&data, &.{ 1, @intCast(width) }, .bfloat16);
    defer api.free(x1);
    const x2 = try api.newData(&data, &.{ 2, @intCast(width) }, .bfloat16);
    defer api.free(x2);
    const x5 = try api.newData(&data, &.{ 5, @intCast(width) }, .bfloat16);
    defer api.free(x5);

    var ref_c1 = gdp.Cache{ .cold = false };
    defer ref_c1.deinit();
    ref_c1.state = try api.newData(&init_s, &.{ @intCast(g.heads), gdp.dv, gdp.dk }, .float32);
    ref_c1.hist = try api.newData(&init_h, &.{ 3, @intCast(g.channels) }, .float32);
    const ref_c1_slots = [_]*gdp.Cache{&ref_c1};
    const ref_y1 = try gdp.applyPackedBatch(&ref_c1_slots, x1, p, opts);
    defer api.free(ref_y1);

    var ref_c2 = gdp.Cache{ .cold = false };
    defer ref_c2.deinit();
    ref_c2.state = try api.newData(&init_s, &.{ @intCast(g.heads), gdp.dv, gdp.dk }, .float32);
    ref_c2.hist = try api.newData(&init_h, &.{ 3, @intCast(g.channels) }, .float32);
    var ref_h2: Replay = .{};
    defer ref_h2.deinit();
    var ref_hs2 = api.none;
    defer api.free(ref_hs2);
    const ref_y2 = try applyPackedTrace(&ref_c2, x2, p, opts, &ref_h2, &ref_hs2);
    defer api.free(ref_y2);

    var ref_c5 = gdp.Cache{ .cold = false };
    defer ref_c5.deinit();
    ref_c5.state = try api.newData(&init_s, &.{ @intCast(g.heads), gdp.dv, gdp.dk }, .float32);
    ref_c5.hist = try api.newData(&init_h, &.{ 3, @intCast(g.channels) }, .float32);
    var ref_h5: Replay = .{};
    defer ref_h5.deinit();
    var ref_hs5 = api.none;
    defer api.free(ref_hs5);
    const ref_y5 = try applyPackedTrace(&ref_c5, x5, p, opts, &ref_h5, &ref_hs5);
    defer api.free(ref_y5);

    kp.grant_cap_name.* = "sushi_m5_gdp_step";
    for ([_]usize{ 832, 384 }) |cap| {
        kp.grant_cap.* = cap;
        kp.refused_threads.* = 0;

        var c1 = gdp.Cache{ .cold = false };
        defer c1.deinit();
        c1.state = try api.newData(&init_s, &.{ @intCast(g.heads), gdp.dv, gdp.dk }, .float32);
        c1.hist = try api.newData(&init_h, &.{ 3, @intCast(g.channels) }, .float32);
        const y1 = try gdp.applyPacked(&c1, x1, p, opts);
        defer api.free(y1);
        try std.testing.expectEqual(@as(usize, 0), kp.refused_threads.*);
        try std.testing.expectEqualSlices(u16, try api.data(u16, ref_y1), try api.data(u16, y1));
        try std.testing.expectEqualSlices(f32, try api.data(f32, ref_c1.state), try api.data(f32, c1.state));
        try std.testing.expectEqualSlices(f32, try api.data(f32, ref_c1.hist), try api.data(f32, c1.hist));

        for ([_]struct { x: Arr, ry: Arr, rh: *const Replay, rhs: Arr }{
            .{ .x = x2, .ry = ref_y2, .rh = &ref_h2, .rhs = ref_hs2 },
            .{ .x = x5, .ry = ref_y5, .rh = &ref_h5, .rhs = ref_hs5 },
        }) |tc| {
            var ct = gdp.Cache{ .cold = false };
            defer ct.deinit();
            ct.state = try api.newData(&init_s, &.{ @intCast(g.heads), gdp.dv, gdp.dk }, .float32);
            ct.hist = try api.newData(&init_h, &.{ 3, @intCast(g.channels) }, .float32);
            var hold: Replay = .{};
            defer hold.deinit();
            var hs = api.none;
            defer api.free(hs);
            const yt = try applyPackedTrace(&ct, tc.x, p, opts, &hold, &hs);
            defer api.free(yt);
            try std.testing.expectEqual(@as(usize, 0), kp.refused_threads.*);
            try std.testing.expectEqualSlices(u16, try api.data(u16, tc.ry), try api.data(u16, yt));
            try std.testing.expectEqualSlices(f32, try api.data(f32, tc.rh.post), try api.data(f32, hold.post));
            try std.testing.expectEqualSlices(f32, try api.data(f32, tc.rh.post_hist), try api.data(f32, hold.post_hist));
            try std.testing.expectEqualSlices(f32, try api.data(f32, tc.rhs), try api.data(f32, hs));
        }
    }

    kp.grant_cap.* = 128;
    var c_low = gdp.Cache{ .cold = false };
    defer c_low.deinit();
    c_low.state = try api.newData(&init_s, &.{ @intCast(g.heads), gdp.dv, gdp.dk }, .float32);
    c_low.hist = try api.newData(&init_h, &.{ 3, @intCast(g.channels) }, .float32);
    try expectError(error.ThreadGroupTooLarge, gdp.applyPacked(&c_low, x1, p, opts));
    var h_low: Replay = .{};
    defer h_low.deinit();
    var hs_low = api.none;
    defer api.free(hs_low);
    try expectError(error.ThreadGroupTooLarge, applyPackedTrace(&c_low, x2, p, opts, &h_low, &hs_low));
}
