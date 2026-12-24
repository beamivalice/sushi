//! Test helpers for the f32-truth bars: a bank decoded once to a dense f32 twin on the host, a clamped SwiGLU expert
//! and a routed sum in f64 against which the grouped chains are scored by relative RMS.
const std = @import("std");
const host = @import("tensor_host");
const mlx = host.tensor;
const host_side = @import("host_side.zig");
const use_extern = host.unit_split.call_trellis_extern;
const kernels = if (use_extern) @import("call.zig").kernels else @import("expert_trellis_kernels.zig");
const exl3 = @import("sushi_trellis_sources").format;
const rate_groups = if (use_extern) @import("call.zig").rate_groups else @import("rate_groups.zig");
const linear = if (use_extern) @import("call.zig").linear else @import("linear.zig");
const root = @import("types.zig");

pub const LIMIT: c_int = 10;

pub fn relRms(got: []const f32, want: []const f64) f64 {
    var ss: f64 = 0;
    var ref: f64 = 0;
    for (got, want) |a, b| {
        ss += (@as(f64, a) - b) * (@as(f64, a) - b);
        ref += b * b;
    }
    return @sqrt(ss / @max(ref, 1e-30));
}

pub fn evalWords(a: mlx.mlx_array) ![]const u16 {
    try mlx.check(mlx.mlx_array_eval(a));
    return (mlx.mlx_array_data_uint16(a) orelse return error.Unreadable)[0..mlx.mlx_array_size(a)];
}

/// An f16 array's bit patterns.
pub fn evalHalves(a: mlx.mlx_array) ![]const u16 {
    try mlx.check(mlx.mlx_array_eval(a));
    const p = mlx.mlx_array_data_float16(a) orelse return error.Unreadable;
    return @as([*]const u16, @ptrCast(p))[0..mlx.mlx_array_size(a)];
}

pub fn toF32(s: mlx.mlx_stream, a: mlx.mlx_array, out: *mlx.mlx_array) ![]const f32 {
    try mlx.check(mlx.mlx_astype(out, a, .float32, s));
    try mlx.check(mlx.mlx_array_eval(out.*));
    return (mlx.mlx_array_data_float32(out.*) orelse return error.Unreadable)[0..mlx.mlx_array_size(out.*)];
}

/// `x` [rows, in] bf16 and the f32 values it holds: unit-scale rows with a few outlier channels, as a normed residual.
pub fn activations(alloc: std.mem.Allocator, rnd: std.Random, rows: usize, in: usize, scale: f32) !struct { x: mlx.mlx_array, vals: []f32 } {
    const bits = try alloc.alloc(u16, rows * in);
    const vals = try alloc.alloc(f32, rows * in);
    for (bits, vals, 0..) |*b, *v, i| {
        var f = (rnd.floatNorm(f32)) * scale;
        if (i % in % 997 == 3) f *= 30;
        const u: u32 = @bitCast(f);
        b.* = @intCast((u + 0x7fff + ((u >> 16) & 1)) >> 16);
        v.* = @bitCast(@as(u32, b.*) << 16);
    }
    return .{ .x = try host_side.made(mlx.mlx_array_new_data(bits.ptr, &[_]c_int{ @intCast(rows), @intCast(in) }, 2, .bfloat16)), .vals = vals };
}

/// y = x . W over a dense f32 `[in, out]` in f64.
pub fn matvec(w: []const f32, x: []const f32, out: usize, dst: []f64) void {
    @memset(dst, 0);
    for (x, 0..) |xv, i| {
        if (xv == 0) continue;
        const x8: @Vector(8, f64) = @splat(@as(f64, xv));
        const row = w[i * out ..][0..out];
        var j: usize = 0;
        while (j + 8 <= out) : (j += 8) {
            const wv: @Vector(8, f32) = row[j..][0..8].*;
            const wf: @Vector(8, f64) = wv;
            var d: @Vector(8, f64) = dst[j..][0..8].*;
            d += x8 * wf;
            dst[j..][0..8].* = d;
        }
        if (j + 4 <= out) {
            const x4: @Vector(4, f64) = @splat(@as(f64, xv));
            const wv: @Vector(4, f32) = row[j..][0..4].*;
            const wf: @Vector(4, f64) = wv;
            var d: @Vector(4, f64) = dst[j..][0..4].*;
            d += x4 * wf;
            dst[j..][0..4].* = d;
            j += 4;
        }
        while (j < out) : (j += 1) dst[j] += @as(f64, xv) * row[j];
    }
}

/// An expert's dense gate, up and down (f32 `[in, out]` each), decoded once.
pub const Dense = struct {
    w: [3][]f32,

    const DecodeCtx = struct {
        tr: []const u16,
        su: []const u16,
        sv: []const u16,
        dst: []f32,
        in_dim: usize,
        out_dim: usize,
        rate_n: u32,
        dec: exl3.Decode,
        err: ?anyerror = null,
    };

    pub fn of(alloc: std.mem.Allocator, bank: root.Bank, e: usize, hidden: usize, inter: usize, n: [3]u32, dec: exl3.Decode) !Dense {
        var d: Dense = undefined;
        var tr: [3][]const u16 = undefined;
        var su: [3][]const u16 = undefined;
        var sv: [3][]const u16 = undefined;
        var ins: [3]usize = undefined;
        var outs: [3]usize = undefined;
        var pers: [3]usize = undefined;
        for ([_]root.Proj{ bank.gate, bank.up, bank.down }, 0..) |p, pi| {
            const in = if (pi == 2) inter else hidden;
            const out = if (pi == 2) hidden else inter;
            tr[pi] = try evalWords(p.trellis);
            su[pi] = try evalHalves(p.suh);
            sv[pi] = try evalHalves(p.svh);
            ins[pi] = in;
            outs[pi] = out;
            pers[pi] = (in / 16) * (out / 16) * n[pi];
            d.w[pi] = try alloc.alloc(f32, in * out);
        }
        if (hidden * inter >= 262_144) {
            var ctxs: [3]DecodeCtx = undefined;
            var threads: [2]std.Thread = undefined;
            var spawned: usize = 0;
            for (0..3) |pi| {
                ctxs[pi] = .{
                    .tr = tr[pi][e * pers[pi] ..][0..pers[pi]],
                    .su = su[pi][e * ins[pi] ..][0..ins[pi]],
                    .sv = sv[pi][e * outs[pi] ..][0..outs[pi]],
                    .dst = d.w[pi],
                    .in_dim = ins[pi],
                    .out_dim = outs[pi],
                    .rate_n = n[pi],
                    .dec = dec,
                };
            }
            for (0..3) |pi| {
                if (pi == 2) {
                    runCtx(&ctxs[pi]);
                    break;
                }
                threads[spawned] = std.Thread.spawn(.{}, runCtx, .{&ctxs[pi]}) catch {
                    runCtx(&ctxs[pi]);
                    continue;
                };
                spawned += 1;
            }
            for (threads[0..spawned]) |t| t.join();
            for (ctxs) |c| if (c.err) |err| return err;
        } else {
            for (0..3) |pi| {
                try linear.decodeDense(alloc, tr[pi][e * pers[pi] ..][0..pers[pi]], su[pi][e * ins[pi] ..][0..ins[pi]], sv[pi][e * outs[pi] ..][0..outs[pi]], ins[pi], outs[pi], n[pi], dec, d.w[pi]);
            }
        }
        return d;
    }

    fn runCtx(ctx: *DecodeCtx) void {
        var w_gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .{};
        linear.decodeDense(w_gpa.allocator(), ctx.tr, ctx.su, ctx.sv, ctx.in_dim, ctx.out_dim, ctx.rate_n, ctx.dec, ctx.dst) catch |err| {
            ctx.err = err;
        };
        if (w_gpa.deinit() != .ok and ctx.err == null) ctx.err = error.MemoryLeakDetected;
    }

    /// The clamped SwiGLU expert on `x` [hidden] in f64: the reference for one routed slot.
    /// `limit > 0` clamps pre-SiLU (`silu(min(g, L)) * clamp(u, -L, L)`);
    /// `limit < 0` clamps post-SiLU (`min(silu(g), -L) * clamp(u, L, -L)`).
    pub fn run(self: Dense, alloc: std.mem.Allocator, x: []const f32, hidden: usize, inter: usize, limit: f64, dst: []f64) !void {
        const g = try alloc.alloc(f64, inter);
        defer alloc.free(g);
        const u = try alloc.alloc(f64, inter);
        defer alloc.free(u);
        const act = try alloc.alloc(f32, inter);
        defer alloc.free(act);
        self.runWithScratch(x, hidden, inter, limit, dst, g, u, act);
    }

    /// Same math as `run`, but reuses caller-provided scratch (`g`, `u` len `inter`, `act` len `inter`).
    pub fn runWithScratch(self: Dense, x: []const f32, hidden: usize, inter: usize, limit: f64, dst: []f64, g: []f64, u: []f64, act: []f32) void {
        matvec(self.w[0], x, inter, g);
        matvec(self.w[1], x, inter, u);
        for (act, g, u) |*a, gv, uv| {
            if (limit > 0) {
                const gc = @min(gv, limit);
                const uc = std.math.clamp(uv, -limit, limit);
                a.* = @floatCast(gc / (1.0 + @exp(-gc)) * uc);
            } else if (limit < 0) {
                const mag = -limit;
                const silu = @min(gv / (1.0 + @exp(-gv)), mag);
                const uc = std.math.clamp(uv, -mag, mag);
                a.* = @floatCast(silu * uc);
            } else {
                a.* = @floatCast(gv / (1.0 + @exp(-gv)) * uv);
            }
        }
        matvec(self.w[2], act, hidden, dst);
    }
};

pub fn reshaped(s: mlx.mlx_stream, a: mlx.mlx_array, shape: []const c_int) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, a, shape.ptr, shape.len, s));
    return out;
}

/// Routed sum of `rows` rows over experts (flat global ids, `topk` per row) weighted `wts`, through the grouped chain
/// at decode or prefill width, against the f64 truth: returns the relative RMS.
pub fn routedErr(
    alloc: std.mem.Allocator,
    s: mlx.mlx_stream,
    rb: *const rate_groups.Ragged,
    dense: []const Dense,
    rnd: std.Random,
    hidden: usize,
    inter: usize,
    rows: usize,
    topk: usize,
    x_scale: f32,
) !f64 {
    const act = try activations(alloc, rnd, rows, hidden, x_scale);
    defer _ = mlx.mlx_array_free(act.x);
    const ids = try alloc.alloc(u32, rows * topk);
    const wts = try alloc.alloc(f32, rows * topk);
    for (0..rows) |r| {
        var k: usize = 0;
        while (k < topk) {
            const pick = rnd.uintLessThan(u32, rb.experts);
            if (std.mem.indexOfScalar(u32, ids[r * topk ..][0..k], pick) != null) continue;
            ids[r * topk + k] = pick;
            wts[r * topk + k] = 0.05 + rnd.float(f32) * 0.25;
            k += 1;
        }
    }
    const want = try alloc.alloc(f64, rows * hidden);
    @memset(want, 0);
    const n_threads: usize = if (rows >= 2 and hidden * inter >= 262_144) @min(@as(usize, 8), rows) else 1;
    if (n_threads <= 1) {
        const tmp = try alloc.alloc(f64, hidden);
        defer alloc.free(tmp);
        const g = try alloc.alloc(f64, inter);
        defer alloc.free(g);
        const u = try alloc.alloc(f64, inter);
        defer alloc.free(u);
        const act_buf = try alloc.alloc(f32, inter);
        defer alloc.free(act_buf);
        for (0..rows) |r| for (0..topk) |k| {
            dense[ids[r * topk + k]].runWithScratch(act.vals[r * hidden ..][0..hidden], hidden, inter, LIMIT, tmp, g, u, act_buf);
            for (want[r * hidden ..][0..hidden], tmp) |*o, v| o.* += wts[r * topk + k] * v;
        };
    } else {
        const Ctx = struct {
            dense: []const Dense,
            ids: []const u32,
            wts: []const f32,
            vals: []const f32,
            want: []f64,
            hidden: usize,
            inter: usize,
            topk: usize,
            r_lo: usize,
            r_hi: usize,
            err: ?anyerror = null,
        };
        const rowWorker = struct {
            fn f(c: *Ctx) void {
                const g = std.heap.page_allocator.alloc(f64, c.inter) catch |e| {
                    c.err = e;
                    return;
                };
                defer std.heap.page_allocator.free(g);
                const u = std.heap.page_allocator.alloc(f64, c.inter) catch |e| {
                    c.err = e;
                    return;
                };
                defer std.heap.page_allocator.free(u);
                const act_buf = std.heap.page_allocator.alloc(f32, c.inter) catch |e| {
                    c.err = e;
                    return;
                };
                defer std.heap.page_allocator.free(act_buf);
                const tmp = std.heap.page_allocator.alloc(f64, c.hidden) catch |e| {
                    c.err = e;
                    return;
                };
                defer std.heap.page_allocator.free(tmp);
                var r = c.r_lo;
                while (r < c.r_hi) : (r += 1) {
                    var k: usize = 0;
                    while (k < c.topk) : (k += 1) {
                        c.dense[c.ids[r * c.topk + k]].runWithScratch(c.vals[r * c.hidden ..][0..c.hidden], c.hidden, c.inter, LIMIT, tmp, g, u, act_buf);
                        for (c.want[r * c.hidden ..][0..c.hidden], tmp) |*o, v| o.* += c.wts[r * c.topk + k] * v;
                    }
                }
            }
        }.f;
        var ctxs: [8]Ctx = undefined;
        const chunk = (rows + n_threads - 1) / n_threads;
        var threads: [8]std.Thread = undefined;
        var n_spawned: usize = 0;
        var n_active: usize = 0;
        var last_lo: usize = 0;
        for (0..n_threads) |ti| {
            const r_lo = ti * chunk;
            const r_hi = @min(r_lo + chunk, rows);
            if (r_lo >= r_hi) continue;
            ctxs[ti] = .{
                .dense = dense,
                .ids = ids,
                .wts = wts,
                .vals = act.vals,
                .want = want,
                .hidden = hidden,
                .inter = inter,
                .topk = topk,
                .r_lo = r_lo,
                .r_hi = r_hi,
            };
            n_active += 1;
            if (ti + 1 == n_threads or r_hi == rows) {
                last_lo = r_lo;
                continue;
            }
            threads[n_spawned] = std.Thread.spawn(.{}, rowWorker, .{&ctxs[ti]}) catch {
                rowWorker(&ctxs[ti]);
                continue;
            };
            n_spawned += 1;
        }
        rowWorker(&ctxs[last_lo / chunk]);
        for (threads[0..n_spawned]) |t| t.join();
        for (ctxs[0..n_active]) |c| if (c.err) |e| return e;
    }
    const slots = try host_side.made(mlx.mlx_array_new_data(ids.ptr, &[_]c_int{@intCast(rows * topk)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(slots);
    const scores = try host_side.made(mlx.mlx_array_new_data(wts.ptr, &[_]c_int{@intCast(rows * topk)}, 1, .float32));
    defer _ = mlx.mlx_array_free(scores);
    const y = if (rows <= kernels.DECODE_ROWS_MAX)
        try rate_groups.moeDecodeClamped(s, act.x, rb, slots, scores, @intCast(topk), .float32, null, null, LIMIT)
    else
        try rate_groups.moePrefillClamped(s, act.x, rb, slots, scores, @intCast(topk), LIMIT);
    defer _ = mlx.mlx_array_free(y);
    var cy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cy);
    const got = try toF32(s, y, &cy);
    for (got) |v| try std.testing.expect(std.math.isFinite(v));
    return relRms(got, want);
}
