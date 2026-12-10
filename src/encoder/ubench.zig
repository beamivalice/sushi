//! The encoder's hot loops, timed on synthetic data: the block-LDL factor of a Hessian bank (GPU float32 against
//! the float64 CPU oracle), the scalar trellis search, and the PAIR1 per-rate search plan bench. Run by `sushi-ubench`,
//! never by a test.
const std = @import("std");
const mlx = @import("mlx_host").mlx;
const report = @import("mlx_host").report;
const format = @import("sushi_exl3").format;
const codebook_tables = @import("sushi_exl3").codebook_tables;
const encode = @import("encode.zig");
const gpu_factor = @import("gpu_factor.zig");
const metal_search = @import("metal_search.zig");
const pair_kernel = @import("pair_kernel.zig");
const quantize = @import("quantize.zig");
const stages = @import("stages.zig");

const Shape = struct { key: []const u8, n: usize, batch: usize };

/// Flash-Next's hidden width in 32-matrix banks, and a small width in 16.
const SHAPES = [_]Shape{
    .{ .key = "n512x16", .n = 512, .batch = 16 },
    .{ .key = "n2560x32", .n = 2560, .batch = 32 },
};

pub const factor: report.Bench = .{
    .name = "enc.factor",
    .scope = .enc,
    .what = "block-LDL factor of a Hessian bank: float32 on the GPU against the float64 CPU oracle, ms per matrix",
    .unit = .ms,
    .steps = 1,
    .axes = &.{
        .{ .name = "shape", .values = &.{ "n512x16", "n2560x32" }, .numeric = false },
    },
    .arms = &.{ "gpu", "cpu" },
    .ref = "cpu",
    .run = runFactor,
};

const FactorRung = struct {
    s: mlx.mlx_stream,
    n: usize,
    batch: usize,
    raw: []const f32,
    many: []const []const f32,
    means: []const f64,
    ls: [][]f32,
};

/// Nanoseconds per matrix: the whole bank on the GPU, or one matrix on the CPU.
fn factorSample(c: FactorRung, arm: usize) anyerror!f64 {
    const alloc = std.heap.page_allocator;
    const t0 = stages.nowNs();
    if (arm == 0) {
        var stats: gpu_factor.Stats = .{};
        try gpu_factor.factorBatch(alloc, c.s, c.many, c.means, c.n, .{}, &stats, c.ls);
        const dt = stages.nowNs() - t0;
        for (c.ls) |l| alloc.free(l);
        return @as(f64, @floatFromInt(dt)) / @as(f64, @floatFromInt(c.batch));
    }
    const l = try quantize.ldlFactor(alloc, c.raw, c.n);
    const dt = stages.nowNs() - t0;
    alloc.free(l);
    return @floatFromInt(dt);
}

fn runFactor(run: *report.Run) anyerror!void {
    const s = mlx.gpuStream();
    const alloc = std.heap.page_allocator;
    var prng = std.Random.DefaultPrng.init(77);
    for (SHAPES) |shape| {
        if (!listed(run.axis("shape"), shape.key)) continue;
        const raw = try gpu_factor.spdHessian(alloc, prng.random(), shape.n, 64, 0.5);
        defer alloc.free(raw);
        const damped = try alloc.dupe(f32, raw);
        defer alloc.free(damped);
        const mean = quantize.dampDiagonal(damped, shape.n);
        const many = try run.a.alloc([]const f32, shape.batch);
        @memset(many, damped);
        const means = try run.a.alloc(f64, shape.batch);
        @memset(means, mean);
        const ls = try run.a.alloc([]f32, shape.batch);
        const c: FactorRung = .{ .s = s, .n = shape.n, .batch = shape.batch, .raw = raw, .many = many, .means = means, .ls = ls };
        try run.interleave(shape.key, c, factorSample);
    }
}

const SEARCH_TILES: usize = 4096;

pub const search: report.Bench = .{
    .name = "enc.search",
    .scope = .enc,
    .what = "trellis search throughput at K2.5 (n40, MCG, window 15) over 4096 random tiles, us per tile",
    .unit = .us,
    .steps = 50,
    .arms = &.{"search"},
    .ref = "search",
    .run = runSearch,
};

const SearchRung = struct {
    s: mlx.mlx_stream,
    tiles: []const f32,
    packed_out: []u16,
    recon: []f32,
    steps: usize,
};

/// Nanoseconds per tile over `steps` back-to-back searches: a conversion keeps the GPU busy for minutes, so the
/// sample is sustained work, not one burst.
fn searchSample(c: SearchRung, _: usize) anyerror!f64 {
    const rate: format.Rate = .{ .n = 40 };
    const dec: format.Decode = .{ .codebook = .mcg, .window = .w15 };
    const t0 = stages.nowNs();
    for (0..c.steps) |_| try metal_search.encodeTiles(std.heap.page_allocator, c.s, rate, dec, c.tiles, c.packed_out, c.recon, @import("encode.zig").full_pin_pass);
    const dt = stages.nowNs() - t0;
    return @as(f64, @floatFromInt(dt)) / @as(f64, @floatFromInt(c.steps * SEARCH_TILES));
}

fn runSearch(run: *report.Run) anyerror!void {
    const alloc = std.heap.page_allocator;
    var prng = std.Random.DefaultPrng.init(4096);
    const r = prng.random();
    const tiles = try alloc.alloc(f32, SEARCH_TILES * metal_search.tile_len);
    defer alloc.free(tiles);
    for (tiles) |*v| v.* = r.floatNorm(f32);
    const packed_out = try alloc.alloc(u16, SEARCH_TILES * 40);
    defer alloc.free(packed_out);
    const recon = try alloc.alloc(f32, SEARCH_TILES * metal_search.tile_len);
    defer alloc.free(recon);
    const c: SearchRung = .{ .s = mlx.gpuStream(), .tiles = tiles, .packed_out = packed_out, .recon = recon, .steps = run.steps(50) };
    try run.interleave("K2.5 mcg w15, 4096 tiles", c, searchSample);
}

const PAIR1_DEFAULT_TILES: usize = 1024;
const PAIR1_RATES = [_][]const u8{ "24", "26", "28", "30", "32", "34", "36", "38", "40", "48", "56", "64" };

pub const pair1: report.Bench = .{
    .name = "enc.pair1",
    .scope = .enc,
    .what = "PAIR1 trellis search per rate (n24..n64, default 1024 tiles, pin 64 scalar / 32 pairs): shipped plan vs alt (--opt plan=<m,t,r>) and SPEC1 w15, us per tile",
    .unit = .us,
    .steps = 2,
    .axes = &.{
        .{ .name = "rate", .values = &PAIR1_RATES, .numeric = true },
    },
    .arms = &.{ "shipped", "alt", "spec1" },
    .ref = "shipped",
    .opts = &.{
        .{ .name = "plan", .help = "override alt arm as <tiles>,<threads>,<table_rows> (e.g. 1,512,0 or 2,128,256)" },
        .{ .name = "pin", .help = "scalar pin pass width, 16..128 in steps of 16 (default 64 = 32 pairs)" },
        .{ .name = "tiles", .help = "tiles per launch, 1..4096 (default 1024)" },
    },
    .run = runPair1,
};

fn altPair1Plan(n: u32) pair_kernel.Plan {
    return switch (n) {
        0...30 => .{ .tiles = 1, .threads = 512, .table_rows = 0 },
        32 => .{ .tiles = 2, .threads = 1024, .table_rows = 0 },
        34 => .{ .tiles = 2, .threads = 512, .table_rows = 256 },
        36, 38 => .{ .tiles = 2, .threads = 128, .table_rows = 256 },
        40...46 => .{ .tiles = 4, .threads = 256, .table_rows = 0 },
        48...62 => .{ .tiles = 4, .threads = 128, .table_rows = 0 },
        else => .{ .tiles = 2, .threads = 128, .table_rows = 256 },
    };
}

const Pair1Rung = struct {
    s: mlx.mlx_stream,
    rate: format.Rate,
    pair1_dec: format.Decode,
    spec1_dec: format.Decode,
    alt_plan: pair_kernel.Plan,
    pin_pass: u32,
    n_tiles: usize,
    tiles: []const f32,
    packed_out: []u16,
    recon: []f32,
    steps: usize,
};

fn pair1Sample(c: Pair1Rung, arm: usize) anyerror!f64 {
    defer metal_search.pair_plan_override = null;
    const dec = if (arm == 2) c.spec1_dec else c.pair1_dec;
    metal_search.pair_plan_override = if (arm == 1) c.alt_plan else null;
    const out_slice = c.packed_out[0 .. c.n_tiles * c.rate.n];
    const t0 = stages.nowNs();
    for (0..c.steps) |_| try metal_search.encodeTiles(std.heap.page_allocator, c.s, c.rate, dec, c.tiles, out_slice, c.recon, c.pin_pass);
    const dt = stages.nowNs() - t0;
    return @as(f64, @floatFromInt(dt)) / @as(f64, @floatFromInt(c.steps * c.n_tiles));
}

fn runPair1(run: *report.Run) anyerror!void {
    const alloc = std.heap.page_allocator;
    const s = mlx.gpuStream();
    const pin_pass: u32 = if (run.opt("pin")) |v| std.fmt.parseUnsigned(u32, v, 10) catch return error.BadOpt else encode.default_pin_pass;
    if (!encode.validPinPass(pin_pass)) return error.BadOpt;
    const n_tiles: usize = if (run.opt("tiles")) |v| std.fmt.parseUnsigned(usize, v, 10) catch return error.BadOpt else PAIR1_DEFAULT_TILES;
    if (n_tiles == 0 or n_tiles > 4096) return error.BadOpt;
    const plan_opt: ?pair_kernel.Plan = if (run.opt("plan")) |v| (pair_kernel.parsePlan(v) orelse return error.BadOpt) else null;

    const pair1_dec: format.Decode = .{ .codebook = .pair1, .window = .w16, .table = codebook_tables.indexOf("pair1-w16-v1") };
    const spec1_dec: format.Decode = .{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") };

    var prng = std.Random.DefaultPrng.init(0x814_2026);
    const r = prng.random();
    const tiles = try alloc.alloc(f32, n_tiles * metal_search.tile_len);
    defer alloc.free(tiles);
    for (tiles) |*v| v.* = r.floatNorm(f32);
    const packed_out = try alloc.alloc(u16, n_tiles * 64);
    defer alloc.free(packed_out);
    const recon = try alloc.alloc(f32, n_tiles * metal_search.tile_len);
    defer alloc.free(recon);

    const check_tiles = @min(n_tiles, 4);
    var check_p_ship: [4 * 64]u16 = undefined;
    var check_p_alt: [4 * 64]u16 = undefined;
    var check_r_ship: [4 * metal_search.tile_len]f32 = undefined;
    var check_r_alt: [4 * metal_search.tile_len]f32 = undefined;

    for (run.axis("rate")) |rate_s| {
        const n = std.fmt.parseUnsigned(u32, rate_s, 10) catch return error.BadOpt;
        const rate: format.Rate = .{ .n = n };
        if (format.pair1Pair(rate) == null) {
            run.invalid(try std.fmt.allocPrint(run.a, "rate n={d} is not a PAIR1 rate (even 24..64)", .{n}));
            return;
        }
        const ship = pair_kernel.planFor(n);
        const alt = plan_opt orelse altPair1Plan(n);
        if (!pair_kernel.isValidPlan(n, alt)) {
            run.invalid(try std.fmt.allocPrint(run.a, "plan ({d},{d},{d}) is invalid for PAIR1 n={d}", .{ alt.tiles, alt.threads, alt.table_rows, n }));
            return;
        }

        {
            defer metal_search.pair_plan_override = null;
            const ct = tiles[0 .. check_tiles * metal_search.tile_len];
            metal_search.pair_plan_override = null;
            try metal_search.encodeTiles(alloc, s, rate, pair1_dec, ct, check_p_ship[0 .. check_tiles * n], check_r_ship[0 .. check_tiles * metal_search.tile_len], pin_pass);
            metal_search.pair_plan_override = alt;
            try metal_search.encodeTiles(alloc, s, rate, pair1_dec, ct, check_p_alt[0 .. check_tiles * n], check_r_alt[0 .. check_tiles * metal_search.tile_len], pin_pass);
            if (!std.mem.eql(u16, check_p_ship[0 .. check_tiles * n], check_p_alt[0 .. check_tiles * n]) or
                !std.mem.eql(u8, std.mem.sliceAsBytes(check_r_ship[0 .. check_tiles * metal_search.tile_len]), std.mem.sliceAsBytes(check_r_alt[0 .. check_tiles * metal_search.tile_len])))
            {
                run.invalid(try std.fmt.allocPrint(run.a, "n={d}: alt plan ({d},{d},{d}) wrote different bytes than shipped ({d},{d},{d})", .{ n, alt.tiles, alt.threads, alt.table_rows, ship.tiles, ship.threads, ship.table_rows }));
            }
        }

        const label = try std.fmt.allocPrint(run.a, "n{d} ({d},{d},{d} vs {d},{d},{d})", .{ n, ship.tiles, ship.threads, ship.table_rows, alt.tiles, alt.threads, alt.table_rows });
        const c: Pair1Rung = .{
            .s = s,
            .rate = rate,
            .pair1_dec = pair1_dec,
            .spec1_dec = spec1_dec,
            .alt_plan = alt,
            .pin_pass = pin_pass,
            .n_tiles = n_tiles,
            .tiles = tiles,
            .packed_out = packed_out,
            .recon = recon,
            .steps = run.steps(2),
        };
        try run.interleave(label, c, pair1Sample);
    }
}

fn listed(values: []const []const u8, v: []const u8) bool {
    for (values) |x| if (std.mem.eql(u8, x, v)) return true;
    return false;
}
