//! Step-5-Preview microbenches at release geometry (`H=64, G=4, D=192`), registered for `sushi-ubench`.
//! Never carries `test` blocks (per `testsuite.md`).
const std = @import("std");
const mlx = @import("../mlx.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const step5_attn = @import("step5_attn.zig");
const fwd = @import("step5_forward.zig");
const report = @import("../ubench_report.zig");
const bench = @import("sushi_exl3_ubench").bench_util;

const Arr = mlx.mlx_array;

pub const benches = [_]report.Bench{attn_core};

const heads: c_int = 64;
const kv_heads: c_int = 4;
const head_dim: c_int = 192;
const window: c_int = 512;

pub const attn_core: report.Bench = .{
    .name = "step5.attn_core",
    .scope = .step5,
    .what = "Step-5 GQA-16 D=192 sliding attention over SWA-512 keys on Sushi Cooler's stream: fused custom kernel (NAX/SIMD) vs stock ops",
    .unit = .us,
    .steps = 2,
    .axes = &.{
        .{ .name = "rows", .values = &.{ "1", "16", "256", "1024" } },
    },
    .arms = &.{ "fused", "stock" },
    .ref = "stock",
    .run = runAttnCore,
};

const Ctx = struct {
    s: mlx.mlx_stream,
    q: Arr,
    k: Arr,
    v: Arr,
    rows: c_int,
    link_ns: f64,
};

const Arm = struct { c: *const Ctx, fused: bool };

fn stepFn(a: Arm, s: mlx.mlx_stream, _: usize, x: Arr) anyerror!Arr {
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const y = if (a.fused)
        try o.own(try step5_attn.slidingRange(s, x, a.c.k, a.c.v, window - 1, window, scale))
    else
        try fwd.slidingAttnRef(&o, std.heap.page_allocator, x, a.c.k, a.c.v, window - 1, window, scale);
    return o.result(y);
}

const Sample = struct { c: *const Ctx, steps: usize };

fn sampleFn(smp: Sample, arm: usize) anyerror!f64 {
    const ns = try bench.chainNs(smp.c.s, smp.c.q, smp.steps, Arm{ .c = smp.c, .fused = arm == 0 }, stepFn);
    return (@as(f64, @floatFromInt(ns)) - smp.c.link_ns) / @as(f64, @floatFromInt(smp.steps));
}

fn hostBf16(a: std.mem.Allocator, rnd: std.Random, shape: []const c_int) !Arr {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const v = try a.alloc(u16, n);
    for (v) |*e| e.* = @truncate(@as(u32, @bitCast(rnd.floatNorm(f32) * 0.1)) >> 16);
    return mlx.newData(v.ptr, shape, .bfloat16);
}

fn runAttnCore(run: *report.Run) anyerror!void {
    mlx.engine.enable();
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    var prng = std.Random.DefaultPrng.init(0x57e5_a77e);
    const rnd = prng.random();
    for (run.axis("rows")) |rows_text| {
        const rows = try std.fmt.parseInt(c_int, rows_text, 10);
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const kv_rows = rows + window - 1;
        var c: Ctx = .{
            .s = s,
            .q = try o.own(try hostBf16(a, rnd, &.{ rows, heads, head_dim })),
            .k = try o.own(try hostBf16(a, rnd, &.{ kv_rows, kv_heads, head_dim })),
            .v = try o.own(try hostBf16(a, rnd, &.{ kv_rows, kv_heads, head_dim })),
            .rows = rows,
            .link_ns = 0,
        };
        const steps = run.steps(2);
        var t: [5]u64 = undefined;
        for (&t) |*v| v.* = try bench.chainNs(s, c.q, steps, {}, bench.linkOnly);
        c.link_ns = bench.median(&t);
        const label = try std.fmt.allocPrint(run.a, "sliding H64 G4 D192 rows {d}", .{rows});
        try run.interleave(label, Sample{ .c = &c, .steps = steps }, sampleFn);
    }
}
