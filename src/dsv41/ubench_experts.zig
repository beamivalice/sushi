//! DSv4.1-Flash MoE experts histogram microbench at 16, 24, and 32 rows: compares sorted/windowed prefill GEMM
//! (`moePrefillClampedSharedFused`, `moePrefillClamped`) against grouped and ungrouped per-pick decode chains
//! (`moeDecodeClamped`) under correlated 8-agent Zipfian, independent Zipfian, and uniform routing.
const std = @import("std");
const mlx = @import("../tensor.zig");
const report = @import("../ubench_report.zig");
const dsv_w = @import("dsv41_weights.zig");
const sc_mod = @import("dsv41_scope.zig");
const exl3 = @import("sushi_trellis");
const kernels = exl3.kernels;
const rate_groups = exl3.rate_groups;
const linear = exl3.linear;
const trellis_bench = @import("sushi_trellis_ubench").bench_util;

pub const bench: report.Bench = .{
    .name = "dsv41.experts_hist",
    .scope = .dsv41,
    .what = "DS4.1 MoE at 16/24/32 rows with correlated 8-agent zipfian vs uniform picks: moePrefillSharedFused vs grouped per-pick decode",
    .unit = .us,
    .steps = 16,
    .axes = &.{
        .{ .name = "layout", .values = &.{ "M5", "M30", "E256" }, .numeric = false },
        .{ .name = "rows", .values = &.{ "16", "24", "32" } },
        .{ .name = "dist", .values = &.{ "zipf_8agent", "hot_zipf", "uniform" }, .numeric = false },
    },
    .arms = &.{ "prefill_fused", "prefill_split", "decode_grouped", "decode_ungrouped" },
    .ref = "prefill_fused",
    .run = runExpertsHist,
};

const HIDDEN: usize = 5120;
const INTER: usize = 2304;
const TOPK: usize = 6;
const LIMIT: c_int = 10;
const SHARED_N: u32 = 80;
const ROUTE_SETS: usize = 16;
const AGENTS: usize = 8;
const MAX_EXPERTS: usize = 512;

const Group = struct { n: [3]u32, experts: u32 };
const Layout = struct { key: []const u8, groups: []const Group };

const LAYOUTS = [_]Layout{
    // DSv4.1-Flash 2.7bpw pack layers 5 and 30 (384 experts across K3.5 / K3 / K2.5).
    .{ .key = "M5", .groups = &.{
        .{ .n = .{ 56, 56, 56 }, .experts = 12 },
        .{ .n = .{ 48, 48, 48 }, .experts = 30 },
        .{ .n = .{ 40, 40, 40 }, .experts = 342 },
    } },
    .{ .key = "M30", .groups = &.{
        .{ .n = .{ 56, 56, 56 }, .experts = 136 },
        .{ .n = .{ 48, 48, 48 }, .experts = 86 },
        .{ .n = .{ 40, 40, 40 }, .experts = 162 },
    } },
    // 256-expert active pool comparison.
    .{ .key = "E256", .groups = &.{
        .{ .n = .{ 56, 56, 56 }, .experts = 32 },
        .{ .n = .{ 48, 48, 48 }, .experts = 64 },
        .{ .n = .{ 40, 40, 40 }, .experts = 160 },
    } },
};

const Dist = enum { zipf_8agent, hot_zipf, uniform };

const RouteStats = struct {
    routed_bytes: f64,
    unique_experts: f64,
    max_mult: f64,
};

fn listed(values: []const []const u8, v: []const u8) bool {
    for (values) |x| if (std.mem.eql(u8, x, v)) return true;
    return false;
}

fn expertBytes(rb: *const rate_groups.Ragged, e: u32) f64 {
    const r = rb.rates[rb.groupOf(e)];
    const tiles: f64 = @floatFromInt((HIDDEN / 16) * (INTER / 16));
    return tiles * 2.0 * @as(f64, @floatFromInt(r[0] + r[1] + r[2]));
}

fn buildZipf(rnd: std.Random, experts: u32, perm: []u32, cdf: []f64) void {
    for (0..experts) |i| perm[i] = @intCast(i);
    rnd.shuffle(u32, perm[0..experts]);
    var sum: f64 = 0;
    for (0..experts) |i| {
        const w = 1.0 / std.math.pow(f64, @as(f64, @floatFromInt(i + 2)), 1.15);
        sum += w;
        cdf[i] = sum;
    }
    for (0..experts) |i| cdf[i] /= sum;
}

fn sampleZipf(rnd: std.Random, experts: u32, perm: []const u32, cdf: []const f64) u32 {
    const u = rnd.float(f64);
    var lo: usize = 0;
    var hi: usize = experts - 1;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        if (cdf[mid] < u) lo = mid + 1 else hi = mid;
    }
    return perm[lo];
}

fn makeRoutes(rnd: std.Random, rb: *const rate_groups.Ragged, rows: usize, dist: Dist, out: *[ROUTE_SETS]mlx.mlx_array) !RouteStats {
    const alloc = std.heap.page_allocator;
    const ids = try alloc.alloc(u32, rows * TOPK);
    defer alloc.free(ids);
    var perm: [MAX_EXPERTS]u32 = undefined;
    var cdf: [MAX_EXPERTS]f64 = undefined;
    buildZipf(rnd, rb.experts, &perm, &cdf);

    const rows_per_agent = @max(@as(usize, 1), rows / AGENTS);
    var total_bytes: f64 = 0;
    var total_unique: f64 = 0;
    var total_max: f64 = 0;
    var made: usize = 0;
    errdefer for (out[0..made]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (out) |*r| {
        var counts: [MAX_EXPERTS]u32 = @splat(0);
        for (0..rows) |row| {
            const ri = ids[row * TOPK ..][0..TOPK];
            const agent_row = row % rows_per_agent;
            const prev_ri = if (agent_row > 0) ids[(row - 1) * TOPK ..][0..TOPK] else ri;
            var k: usize = 0;
            while (k < TOPK) {
                const pick = if (dist == .zipf_8agent and agent_row > 0 and rnd.float(f64) < 0.50)
                    prev_ri[rnd.uintLessThan(usize, TOPK)]
                else if (dist == .uniform)
                    rnd.uintLessThan(u32, rb.experts)
                else
                    sampleZipf(rnd, rb.experts, &perm, &cdf);
                if (std.mem.indexOfScalar(u32, ri[0..k], pick) != null) continue;
                ri[k] = pick;
                k += 1;
                if (counts[pick] == 0) {
                    total_bytes += expertBytes(rb, pick);
                    total_unique += 1;
                }
                counts[pick] += 1;
            }
        }
        var max_c: u32 = 0;
        for (counts[0..rb.experts]) |c| max_c = @max(max_c, c);
        total_max += @floatFromInt(max_c);
        r.* = try mlx.newData(ids.ptr, &.{@intCast(rows * TOPK)}, .uint32);
        made += 1;
    }
    return .{
        .routed_bytes = total_bytes / ROUTE_SETS,
        .unique_experts = total_unique / ROUTE_SETS,
        .max_mult = total_max / ROUTE_SETS,
    };
}

const Ctx = struct {
    rb: *const rate_groups.Ragged,
    se: rate_groups.SharedExpert,
    routes: *const [ROUTE_SETS]mlx.mlx_array,
    scores: mlx.mlx_array,
    topk: c_int,
    arm: usize,
};

fn runShared(s: mlx.mlx_stream, x: mlx.mlx_array, se: rate_groups.SharedExpert) !mlx.mlx_array {
    const back = kernels.activeDecode();
    kernels.setDecodeParams(se.dec);
    defer kernels.setDecodeParams(back);
    var sc = sc_mod.Scope.plain(std.heap.page_allocator, s);
    defer sc.deinit();
    const g = try sc.keep(try linear.linear(s, x, se.bank.gate, se.dec));
    const u = try sc.keep(try linear.linear(s, x, se.bank.up, se.dec));
    const act = try sc.astype(try dsv_w.clampedSwiglu(&sc, g, u, @floatFromInt(LIMIT)), .bfloat16);
    return linear.linear(s, act, se.bank.down, se.dec);
}

fn step(c: Ctx, s: mlx.mlx_stream, i: usize, x: mlx.mlx_array) anyerror!mlx.mlx_array {
    const slots = c.routes[i % ROUTE_SETS];
    switch (c.arm) {
        0 => return (try rate_groups.moePrefillClampedSharedFused(s, x, c.rb, slots, c.scores, c.topk, LIMIT, c.se)) orelse error.SharedFuseDeclined,
        1 => {
            const routed = try rate_groups.moePrefillClamped(s, x, c.rb, slots, c.scores, c.topk, LIMIT);
            defer _ = mlx.mlx_array_free(routed);
            const sh = try runShared(s, x, c.se);
            defer _ = mlx.mlx_array_free(sh);
            var rf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rf);
            try mlx.check(mlx.mlx_astype(&rf, routed, .float32, s));
            var sf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sf);
            try mlx.check(mlx.mlx_astype(&sf, sh, .float32, s));
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_add(&out, rf, sf, s));
            return out;
        },
        2, 3 => {
            const sh = try runShared(s, x, c.se);
            defer _ = mlx.mlx_array_free(sh);
            return rate_groups.moeDecodeClamped(s, x, c.rb, slots, c.scores, c.topk, .float32, sh, null, LIMIT);
        },
        else => unreachable,
    }
}

const Sample = struct {
    s: mlx.mlx_stream,
    x0: mlx.mlx_array,
    c: Ctx,
    rows: usize,
    steps: usize,
    routed_disp: [4]u32 = @splat(0),
    total_disp: [4]u32 = @splat(0),
};

/// Custom EXL3 Metal kernel dispatches per MoE call; standalone MLX elementwise ops (clampedSwiglu / add in non-fused arms) are excluded.
fn armDispatches(arm: usize, groups: usize, rows: usize) struct { routed: u32, total: u32 } {
    const g: u32 = @intCast(groups);
    const shared_disp: u32 = if (rows <= kernels.DECODE_ROWS_MAX) 6 else 9;
    return switch (arm) {
        0 => .{ .routed = 6 + 3 * g, .total = 9 + 3 * g }, // sort(3)+prep(1)+gemm(3G)+mid(1)+reduce(1) + shared(3)
        1 => .{ .routed = 9 + 3 * g, .total = 9 + 3 * g + shared_disp }, // sort(3)+prep(2)+combine(2)+gemm(3G)+mid(1)+reduce(1) + runShared
        2, 3 => .{ .routed = 5, .total = 5 + shared_disp }, // prep(1)+pair(1)+mid(1)+down(1)+reduce(1) + runShared
        else => unreachable,
    };
}

fn sampleArm(smp: *Sample, arm: usize) anyerror!f64 {
    rate_groups.setGroupForce(if (arm == 3) 0 else null);
    defer rate_groups.setGroupForce(null);
    var ctx = smp.c;
    ctx.arm = arm;
    if (smp.total_disp[arm] == 0) {
        const d = armDispatches(arm, smp.c.rb.count, smp.rows);
        smp.routed_disp[arm] = d.routed;
        smp.total_disp[arm] = d.total;
    }
    const ns = try trellis_bench.chainNs(smp.s, smp.x0, smp.steps, ctx, step);
    const floor = try trellis_bench.chainNs(smp.s, smp.x0, smp.steps, {}, trellis_bench.linkOnly);
    return (@as(f64, @floatFromInt(ns)) - @as(f64, @floatFromInt(floor))) / @as(f64, @floatFromInt(smp.steps));
}

fn evalStorage(s: mlx.mlx_stream, arrays: []const mlx.mlx_array) !void {
    _ = s;
    const vec = mlx.mlx_vector_array_new_data(arrays.ptr, arrays.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
}

fn runExpertsHist(run: *report.Run) anyerror!void {
    const s = mlx.gpuStream();
    defer kernels.setDecodeParams(.mul1);
    var prng = std.Random.DefaultPrng.init(0xd54e);
    const rnd = prng.random();
    kernels.setDecodeParams(.{ .codebook = .pair1, .window = .w16 });

    var shared_prng = std.Random.DefaultPrng.init(0xd54f);
    var shared = try trellis_bench.makeBank(shared_prng.random(), HIDDEN, INTER, @splat(SHARED_N), 1, 0.02, 0.9);
    defer trellis_bench.freeBank(&shared);
    try evalStorage(s, &.{
        shared.gate.trellis, shared.gate.suh, shared.gate.svh,
        shared.up.trellis,   shared.up.suh,   shared.up.svh,
        shared.down.trellis, shared.down.suh, shared.down.svh,
    });
    const se: rate_groups.SharedExpert = .{ .bank = shared, .dec = kernels.SPEC1_W15 };
    const shared_bytes: f64 = @floatFromInt(HIDDEN * INTER * 3 / 128 * SHARED_N);

    for (LAYOUTS) |lay| {
        if (!listed(run.axis("layout"), lay.key)) continue;
        var banks: [8]exl3.Bank = undefined;
        var made: usize = 0;
        errdefer for (banks[0..made]) |*b| trellis_bench.freeBank(b);
        for (lay.groups, 0..) |g, i| {
            banks[i] = try trellis_bench.makeBank(rnd, HIDDEN, INTER, g.n, g.experts, 0.02, 0.9);
            made += 1;
        }
        var rb = try rate_groups.Ragged.init(s, banks[0..made]);
        defer rb.deinit();
        const st = rb.storage();
        try evalStorage(s, &st);
        for (banks[0..made]) |*b| trellis_bench.freeBank(b);
        made = 0;

        for (run.axis("rows")) |rows_text| {
            const rows = try std.fmt.parseUnsigned(usize, rows_text, 10);
            if (rows == 0) return error.BadOpt;
            const xh = try std.heap.page_allocator.alloc(u16, rows * HIDDEN);
            defer std.heap.page_allocator.free(xh);
            for (xh) |*v| v.* = @truncate(@as(u32, @bitCast((rnd.float(f32) * 2 - 1) * 0.5)) >> 16);
            const x0 = try mlx.newData(xh.ptr, &.{ @intCast(rows), @intCast(HIDDEN) }, .bfloat16);
            defer _ = mlx.mlx_array_free(x0);
            const score_count = rows * TOPK;
            const scv = try std.heap.page_allocator.alloc(f32, score_count);
            defer std.heap.page_allocator.free(scv);
            for (scv) |*v| v.* = 0.05 + rnd.float(f32) * 0.2;
            const scores = try mlx.newData(scv.ptr, &.{@intCast(score_count)}, .float32);
            defer _ = mlx.mlx_array_free(scores);

            for (run.axis("dist")) |dist_text| {
                const dist = std.meta.stringToEnum(Dist, dist_text).?;
                var routes: [ROUTE_SETS]mlx.mlx_array = undefined;
                const rs = try makeRoutes(rnd, &rb, rows, dist, &routes);
                defer for (routes) |a| {
                    _ = mlx.mlx_array_free(a);
                };

                const label = try std.fmt.allocPrint(run.a, "{s} rows {d} {s}", .{ lay.key, rows, dist_text });
                var smp: Sample = .{
                    .s = s,
                    .x0 = x0,
                    .c = .{ .rb = &rb, .se = se, .routes = &routes, .scores = scores, .topk = @intCast(TOPK), .arm = 0 },
                    .rows = rows,
                    .steps = run.steps(16),
                };
                try run.interleave(label, &smp, sampleArm);
                const read = rs.routed_bytes + shared_bytes;
                const total_picks: f64 = @floatFromInt(rows * TOPK);
                for (bench.arms, 0..) |arm, i| {
                    if (!run.hasArm(arm)) continue;
                    const us = run.lastMedianNs(arm) / 1e3;
                    try run.metric(arm, "tok/s", "tok/s", @as(f64, @floatFromInt(rows)) * 1e6 / us);
                    try run.metric(arm, "routed disp", "", @floatFromInt(smp.routed_disp[i]));
                    try run.metric(arm, "total disp", "", @floatFromInt(smp.total_disp[i]));
                    try run.metric(arm, "MB read", "MB", read / 1e6);
                    try run.metric(arm, "GB/s", "GB/s", trellis_bench.gbps(read, us));
                    try run.metric(arm, "unique experts", "", rs.unique_experts);
                    try run.metric(arm, "max mult", "", rs.max_mult);
                    try run.metric(arm, "mean mult", "", total_picks / rs.unique_experts);
                }
            }
        }
    }
}
