//! Hy4.1-flash microbenches on synthetic banks (`sushi-ubench`):
//!   - `hy4.span_linears`: attention gate & `W_o` trellis banks per-span vs whole-chunk
//!   - `hy4.dfly21_lc`: DFly2.1 rank-128 `logit_correction` over `V = 120,832` comparing
//!     full `hy4_dfly21_lc_add_logits` vs fused two-stage `hy4_dfly21_lc_add_argmax`
//! Absorbs lean joined-bench scope cleanly without the deleted 619-LOC `ubench_joined.zig` harness.
//! Zero MLX imports; uses `../tensor/api.zig` and `sushi_trellis`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const hy4_dfly = @import("hy4_dfly.zig");
const report = @import("../ubench_report.zig");
const trellis = @import("sushi_trellis");

const kernels = trellis.kernels;
const Arr = api.Arr;

pub const benches = [_]report.Bench{ span_linears, dfly21_lc };

const dim = 3072;
const dfly_vocab = 120832;
const dfly_rank = 128;

const Kind = struct { name: []const u8, width: usize, span: usize };
const KINDS = [_]Kind{
    .{ .name = "sliding", .width = 64 * 256, .span = 256 },
    .{ .name = "gathered", .width = 32 * 256, .span = 32 },
};

pub const span_linears: report.Bench = .{
    .name = "hy4.span_linears",
    .scope = .shared,
    .what = "Hy4.1 attention gate (3072 -> heads x 256) and W_o through trellis banks: per-span vs whole-chunk",
    .unit = .us,
    .steps = 4,
    .axes = &.{
        .{ .name = "kind", .values = &.{ "sliding", "gathered" }, .numeric = false },
        .{ .name = "k", .values = &.{ "4", "6" } },
        .{ .name = "rows", .values = &.{ "1024", "4096" } },
    },
    .arms = &.{ "per_span", "whole" },
    .ref = "per_span",
    .run = runSpanLinears,
};

pub const dfly21_lc: report.Bench = .{
    .name = "hy4.dfly21_lc",
    .scope = .shared,
    .what = "Hy4.1 DFly2.1 rank-128 logit_correction (V=120832, BF16 out_proj): materialized add_logits vs fused add_argmax",
    .unit = .us,
    .steps = 8,
    .axes = &.{
        .{ .name = "batch", .values = &.{ "1", "4" } },
    },
    .arms = &.{ "add_logits_argmax", "fused_add_argmax" },
    .ref = "add_logits_argmax",
    .run = runDfly21Lc,
};

const Bank = struct { w: Arr, suh: Arr, svh: Arr };

fn listed(axis: []const []const u8, v: []const u8) bool {
    if (axis.len == 0) return true;
    for (axis) |item| if (std.mem.eql(u8, item, v)) return true;
    return false;
}

fn project(s: api.Stream, x: Arr, b: Bank) !Arr {
    return trellis.trunk.matmul(s, x, b.w, b.suh, b.svh, kernels.SPEC1_W15, false);
}

fn timeSpan(s: api.Stream, x0: Arr, gate: Bank, o: Bank, span: usize, per_span: bool, steps: usize) !f64 {
    const t: usize = @intCast(api.getShape(x0)[0]);
    const parts: []Arr = if (per_span) try std.heap.page_allocator.alloc(Arr, @max(1, (t + span - 1) / span)) else &.{};
    defer if (per_span) std.heap.page_allocator.free(parts);
    const io = std.Io.Threaded.global_single_threaded.io();
    const t0 = std.Io.Timestamp.now(io, .awake);
    for (0..steps) |_| {
        if (!per_span) {
            const g = try project(s, x0, gate);
            defer api.free(g);
            const y = try project(s, g, o);
            defer api.free(y);
            try api.eval(y);
        } else {
            var n: usize = 0;
            defer for (parts[0..n]) |p| api.free(p);
            var r0: usize = 0;
            while (r0 < t) : (r0 += span) {
                const xs = try api.slice(x0, &.{ @intCast(r0), 0 }, &.{ @intCast(@min(t, r0 + span)), dim }, &.{ 1, 1 });
                defer api.free(xs);
                const g = try project(s, xs, gate);
                defer api.free(g);
                parts[n] = try project(s, g, o);
                n += 1;
            }
            const y = try api.concat(parts[0..n], 0);
            defer api.free(y);
            try api.eval(y);
        }
    }
    const elapsed_ns = t0.untilNow(io, .awake).toNanoseconds();
    return @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(steps));
}

fn newBank(a: std.mem.Allocator, rnd: std.Random, in: usize, out: usize, n: u32, owned: *std.ArrayList(Arr)) !Bank {
    const words = try a.alloc(u16, (in / 16) * (out / 16) * n);
    for (words) |*w| w.* = rnd.int(u16);
    const suh_v = try a.alloc(u16, in);
    @memset(suh_v, trellis.format.f32ToF16Bits(1.0 / @sqrt(@as(f32, @floatFromInt(in)))));
    const svh_v = try a.alloc(u16, out);
    @memset(svh_v, trellis.format.f32ToF16Bits(1.0));
    const b: Bank = .{
        .w = try api.newData(words.ptr, &.{ 1, @intCast(in / 16), @intCast(out / 16), @intCast(n) }, .uint16),
        .suh = try api.newData(suh_v.ptr, &.{ 1, @intCast(in) }, .float16),
        .svh = try api.newData(svh_v.ptr, &.{ 1, @intCast(out) }, .float16),
    };
    try owned.appendSlice(a, &.{ b.w, b.suh, b.svh });
    return b;
}

fn runSpanLinears(run: *report.Run) anyerror!void {
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    var prng = std.Random.DefaultPrng.init(0x4879);
    const rnd = prng.random();
    try kernels.SPEC1_W15.requireTable();
    for (KINDS) |kind| {
        if (!listed(run.axis("kind"), kind.name)) continue;
        for (run.axis("k")) |k_text| {
            const n: u32 = if (std.mem.eql(u8, k_text, "4")) 64 else if (std.mem.eql(u8, k_text, "6")) 96 else return error.BadK;
            var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer arena.deinit();
            const a = arena.allocator();
            var owned: std.ArrayList(Arr) = .empty;
            defer for (owned.items) |x| api.free(x);
            const gate = try newBank(a, rnd, dim, kind.width, n, &owned);
            const o = try newBank(a, rnd, kind.width, dim, n, &owned);
            for (run.axis("rows")) |r_text| {
                const rows = try std.fmt.parseInt(usize, r_text, 10);
                const x_h = try a.alloc(f32, rows * dim);
                @memset(x_h, 0.01);
                const x0 = try api.newData(x_h.ptr, &.{ @intCast(rows), dim }, .float32);
                defer api.free(x0);
                const label = try std.fmt.allocPrint(run.a, "kind={s} k={s} rows={s}", .{ kind.name, k_text, r_text });
                const Ctx = struct { s: api.Stream, x0: Arr, gate: Bank, o: Bank, span: usize, steps: usize };
                try run.interleave(label, Ctx{ .s = s, .x0 = x0, .gate = gate, .o = o, .span = kind.span, .steps = run.steps(span_linears.steps) }, struct {
                    fn f(ctx: Ctx, arm: usize) anyerror!f64 {
                        return timeSpan(ctx.s, ctx.x0, ctx.gate, ctx.o, ctx.span, arm == 0, ctx.steps);
                    }
                }.f);
            }
        }
    }
}

fn runDfly21Lc(run: *report.Run) anyerror!void {
    const s = api.stream();
    if (!api.streamIsGpu(s)) return;
    const scope = api.enter(s);
    defer scope.end();
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xdf21);
    const rnd = prng.random();
    const io = std.Io.Threaded.global_single_threaded.io();

    const w_raw = try a.alloc(u16, dfly_vocab * dfly_rank);
    for (w_raw) |*w| w.* = @bitCast(rnd.int(u16) & 0x3FFF);
    const w_arr = try api.newData(w_raw.ptr, &.{ dfly_vocab, dfly_rank }, .bfloat16);
    defer api.free(w_arr);

    for (run.axis("batch")) |b_text| {
        const bs = try std.fmt.parseInt(usize, b_text, 10);
        const base_h = try a.alloc(f32, bs * dfly_vocab);
        const lc_h = try a.alloc(f32, bs * dfly_rank);
        for (base_h) |*v| v.* = rnd.float(f32) - 0.5;
        for (lc_h) |*v| v.* = (rnd.float(f32) - 0.5) * 0.25;
        const base_a = try api.newData(base_h.ptr, &.{ @intCast(bs), dfly_vocab }, .float32);
        defer api.free(base_a);
        const lc_a = try api.newData(lc_h.ptr, &.{ @intCast(bs), dfly_rank }, .float32);
        defer api.free(lc_a);

        // Warmup.
        {
            const w0 = try hy4_dfly.lcAddLogitsLaunch(s, base_a, w_arr, lc_a, .float32);
            defer api.free(w0);
            try api.eval(w0);
            const w1 = try hy4_dfly.lcAddArgmaxLaunch(s, base_a, w_arr, lc_a, null);
            defer api.free(w1);
            try api.eval(w1);
        }

        const steps = run.steps(dfly21_lc.steps);
        const label = try std.fmt.allocPrint(run.a, "batch={s}", .{b_text});
        const Ctx = struct { io: std.Io, s: api.Stream, base_a: Arr, w_arr: Arr, lc_a: Arr, steps: usize };
        try run.interleave(label, Ctx{ .io = io, .s = s, .base_a = base_a, .w_arr = w_arr, .lc_a = lc_a, .steps = steps }, struct {
            fn f(ctx: Ctx, arm: usize) anyerror!f64 {
                const t0 = std.Io.Timestamp.now(ctx.io, .awake);
                for (0..ctx.steps) |_| {
                    if (arm == 0) {
                        const logits = try hy4_dfly.lcAddLogitsLaunch(ctx.s, ctx.base_a, ctx.w_arr, ctx.lc_a, .float32);
                        defer api.free(logits);
                        const am = try api.argmaxAxis(logits, 1, false);
                        defer api.free(am);
                        try api.eval(am);
                    } else {
                        const am = try hy4_dfly.lcAddArgmaxLaunch(ctx.s, ctx.base_a, ctx.w_arr, ctx.lc_a, null);
                        defer api.free(am);
                        try api.eval(am);
                    }
                }
                return @as(f64, @floatFromInt(t0.untilNow(ctx.io, .awake).toNanoseconds())) / @as(f64, @floatFromInt(ctx.steps));
            }
        }.f);
    }
}
